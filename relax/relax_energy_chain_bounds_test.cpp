// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Irelax relax/relax_energy_chain_bounds_test.cpp -o /tmp/relax_energy_chain_bounds_test && /tmp/relax_energy_chain_bounds_test
#include "relax.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static void initZeroNonbonded(omm_relax::System& S, int n) {
  S.n = n;
  S.q.assign(n, 0.0);
  S.sig.assign(n, 0.3);
  S.eps.assign(n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      S.exceptions.push_back({i, j, 0.0, 0.3, 0.0});
}

int main() {
  using namespace omm_relax;

  // 1. Subnormal angle leg lengths (1e-155): energyHost must match angleTerm (finite, no NaN).
  {
    System S;
    initZeroNonbonded(S, 3);
    S.angles.push_back({0, 1, 2, 1.0, 200.0});
    const double x[9] = {1e-155, 0.0, 0.0,  0.0, 0.0, 0.0,  0.0, 1e-155, 0.0};
    double fHost[9] = {}, fRef[9] = {};
    std::vector<char> restrain(3, 0);
    std::vector<double> x0(9, 0.0);

    const Energies E = energyHost(S, x, fHost, restrain, x0, 0.0);
    const double eRef = angleTerm(x, 0, 1, 2, 1.0, 200.0, fRef);
    assert(std::isfinite(E.angle) && E.angle == eRef);
    for (int i = 0; i < 9; ++i) assert(std::isfinite(fHost[i]) && fHost[i] == fRef[i]);
  }

  // 2. Subnormal torsion central bond (rkj2 = 1e-310): energyHost must match torsionTerm (finite, no NaN).
  {
    System S;
    initZeroNonbonded(S, 4);
    S.torsions.push_back({0, 1, 2, 3, 2, 0.5, 10.0});
    const double x[12] = {
        0.0, 1.0, 0.0,        // i
        0.0, 0.0, 0.0,        // j
        1e-155, 0.0, 0.0,     // l
        1e-155, 0.0, 1.0,     // m
    };
    double fHost[12] = {}, fRef[12] = {};
    std::vector<char> restrain(4, 0);
    std::vector<double> x0(12, 0.0);

    const Energies E = energyHost(S, x, fHost, restrain, x0, 0.0);
    const double eRef = torsionTerm(x, 0, 1, 2, 3, 2, 0.5, 10.0, fRef);
    assert(std::isfinite(E.torsion) && std::fabs(E.torsion - eRef) <= 1e-12);
    for (int i = 0; i < 12; ++i) assert(std::isfinite(fHost[i]) && std::fabs(fHost[i] - fRef[i]) <= 1e-12);
  }

  // 3. Normal-scale angle + torsion parity between energyHost and angleTerm / torsionTerm.
  {
    System S;
    initZeroNonbonded(S, 4);
    S.angles.push_back({0, 1, 2, 1.9, 300.0});
    S.torsions.push_back({0, 1, 2, 3, 3, 0.25, 12.5});
    const double x[12] = {
        0.1, 0.2, 0.3,
        0.25, 0.15, 0.4,
        0.4, 0.3, 0.35,
        0.55, 0.25, 0.5,
    };
    double fHost[12] = {}, fRef[12] = {};
    std::vector<char> restrain(4, 0);
    std::vector<double> x0(12, 0.0);

    const Energies E = energyHost(S, x, fHost, restrain, x0, 0.0);
    const double eAng = angleTerm(x, 0, 1, 2, 1.9, 300.0, fRef);
    const double eTor = torsionTerm(x, 0, 1, 2, 3, 3, 0.25, 12.5, fRef);
    assert(std::fabs(E.angle - eAng) <= 1e-11);
    assert(std::fabs(E.torsion - eTor) <= 1e-11);
    for (int i = 0; i < 12; ++i) assert(std::fabs(fHost[i] - fRef[i]) <= 1e-10);
  }

  // 4. readPdb & readCif with chain ID "\x01" (previously collided with lastChain sentinel -> OOB on empty chains).
  {
    const std::string pdbLine1 =
        std::string("ATOM      1  N   ALA ") + '\x01' + "   1       0.000   0.000   0.000  1.00  0.00           N\n";
    const std::string pdbLine2 =
        std::string("ATOM      2  N   GLY ") + '\x01' + "   1       1.000   0.000   0.000  1.00  0.00           N\n";
    const Structure sp = readPdb(pdbLine1 + "TER\n" + pdbLine2);
    assert(sp.chains.size() == 2);
    assert(sp.chains[0].size() == 1 && sp.chains[0][0].chain == "\x01" && sp.chains[0][0].name == "ALA");
    assert(sp.chains[1].size() == 1 && sp.chains[1][0].chain == "\x01" && sp.chains[1][0].name == "GLY");

    const std::string cif =
        "data_X\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "ATOM N N ALA \x01 1 0.0 0.0 0.0\n";
    const Structure sc = readCif(cif);
    assert(sc.chains.size() == 1);
    assert(sc.chains[0].size() == 1 && sc.chains[0][0].chain == "\x01" && sc.chains[0][0].atoms.size() == 1);
  }

  std::printf("relax_energy_chain_bounds_test: ok\n");
  return 0;
}
