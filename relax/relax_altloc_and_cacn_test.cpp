// Offline regression for altLoc filtering in omm_relax::readPdb and CA-C-N violation tolerance.
// c++ -std=c++17 -O2 -DRELAX_NONFINITE_TEST -Irelax/test_cpu relax/relax_altloc_and_cacn_test.cpp -o /tmp/relax_altloc_and_cacn_test && /tmp/relax_altloc_and_cacn_test
#include "relax.h"
#include "violations.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static omm_relax::Residue makeResidue(const std::string& name, int id,
                                      double nx, double ny, double nz,
                                      double cax, double cay, double caz,
                                      double cx, double cy, double cz) {
  omm_relax::Residue r;
  r.name = name;
  r.chain = "A";
  r.id = std::to_string(id);
  auto add = [&](const char* an, double x, double y, double z, const char* el) {
    omm_relax::Atom a;
    a.name = an; a.element = el; a.x[0] = x * 0.1; a.x[1] = y * 0.1; a.x[2] = z * 0.1;
    r.atoms.push_back(a);
  };
  add("N", nx, ny, nz, "N");
  add("CA", cax, cay, caz, "C");
  add("C", cx, cy, cz, "C");
  return r;
}

int main() {
  // 1. readPdb must select one alternate conformer per residue instead of keeping duplicate atoms.
  {
    const std::string pdb =
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N  \n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 50.00           C  \n"
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 50.00           O  \n"
        "ATOM      5  CB AALA A   1       1.986  -0.760  -1.210  0.60 50.00           C  \n"
        "ATOM      6  CB BALA A   1       1.986  -0.760   1.210  0.40 50.00           C  \n"
        "END\n";
    auto s = omm_relax::readPdb(pdb);
    assert(s.chains.size() == 1 && s.chains[0].size() == 1);
    const auto& r = s.chains[0][0];
    assert(r.atoms.size() == 5);
    assert(r.atoms[4].name == "CB" && r.atoms[4].x[2] < 0.0);
  }

  // 2. CA-C-N cosine angle violation tolerance must be 12 * V.cacn[1] (0.3732), not 12 * V.cn[2] (0.168).
  {
    const auto& V = omm_relax::violationTables();
    // Place C(1) at origin, CA(1) along +x (1.525 A), N(2) at exact C-N length (1.329 A) with
    // cos(CA-C-N) = V.cacn[0] + dev.
    auto evalDev = [&](double dev) {
      const double cosAngle = V.cacn[0] + dev;
      const double sinAngle = std::sqrt(std::max(0.0, 1.0 - cosAngle * cosAngle));
      const double cn = V.cn[0];
      const double nx2 = cn * cosAngle, ny2 = cn * sinAngle;
      // Place CA(2) at valid C-N-CA cosine angle V.cnca[0] and distance 1.458 A from N(2).
      const double ux = -cosAngle, uy = -sinAngle;  // unit vector N(2)->C(1)
      const double px = -uy, py = ux;               // perpendicular
      const double c2 = V.cnca[0], s2 = std::sqrt(1.0 - c2 * c2);
      const double cax2 = nx2 + 1.458 * (c2 * ux + s2 * px);
      const double cay2 = ny2 + 1.458 * (c2 * uy + s2 * py);

      omm_relax::Structure st;
      st.chains.push_back({
          makeResidue("GLY", 1, 2.0, -1.4, 0.0, 1.525, 0.0, 0.0, 0.0, 0.0, 0.0),
          makeResidue("GLY", 2, nx2, ny2, 0.0, cax2, cay2, 0.0, cax2 + 1.525, cay2, 0.0),
      });
      return omm_relax::findViolations(st).residues;
    };
    // 0.25 is between 12*V.cn[2] (0.168) and 12*V.cacn[1] (0.3732): must NOT violate.
    assert(evalDev(0.25) == 0);
    // 0.40 exceeds 12*V.cacn[1] (0.3732): MUST violate both adjacent residues.
    assert(evalDev(0.40) == 2);
  }

  std::cout << "Relax altLoc and CA-C-N tolerance regression tests passed\n";
  return 0;
}
