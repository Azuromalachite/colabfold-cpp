// componentBounds() must give byte-for-byte what the code inside ligandTables() gave before it was
// moved out (PLUMB, colabfold-agents#8, 8151421774). The pre-move arithmetic is carried here
// verbatim as the oracle, so this is old against new on the same input rather than new against a
// recorded number - a recording would only say the two agree with whatever I wrote down.
//
// g++ -std=c++20 -O1 -g -fsanitize=address,undefined -Ifeaturise featurise/component_bounds_test.cpp
#include "bioemu2_steering.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using lf::bioemu2::tier2::Comp;
using lf::bioemu2::ComponentBounds;

// --- the oracle: the block exactly as it stood inside ligandTables before the move ---------------
struct OldBounds {
  std::vector<std::vector<double>> lower, upper;
  std::vector<std::vector<int>> topo;
};

OldBounds oldBounds(const Comp& c) {
  using namespace lf::bioemu2::tier2;
  using namespace lf;
  OldBounds out;
  const int n = (int)c.names.size();
  auto topo = topological(c.neighbours);
  std::vector<std::vector<double>> lower(n, std::vector<double>(n, 0.0)),
      upper(n, std::vector<double>(n, 1000.0));
  auto angleAt = [&](int i, int j, int k) {
    lf::bioemu2::tier2::V3 u = sub(c.xyz[i], c.xyz[j]), v = sub(c.xyz[k], c.xyz[j]);
    return jsmath::acos(std::max(-1.0, std::min(1.0, dot(u, v) / std::sqrt(dot(u, u) * dot(v, v)))));
  };
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      double d = dist(c.xyz[i], c.xyz[j]), l, h;
      if (topo[i][j] == 1) { l = d - 0.01; h = d + 0.01; }
      else if (topo[i][j] == 2) { l = d - 0.04; h = d + 0.04; }
      else if (topo[i][j] == 3) {
        int b = -1, cc = -1;
        for (int x : c.neighbours[i]) if (topo[x][j] == 2) { b = x; break; }
        if (b >= 0) for (int x : c.neighbours[j])
          if (topo[x][i] == 2 && std::find(c.neighbours[b].begin(), c.neighbours[b].end(), x) != c.neighbours[b].end()) { cc = x; break; }
        if (b < 0 || cc < 0) { l = d; h = d; }
        else {
          auto [cis, trans] = cisTrans(dist(c.xyz[i], c.xyz[b]), dist(c.xyz[b], c.xyz[cc]), dist(c.xyz[cc], c.xyz[j]),
                                       angleAt(i, b, cc), angleAt(b, cc, j));
          l = std::min(cis, trans);
          h = std::max(cis, trans);
        }
      } else {
        double vdw = rvdw(c.element[i]) + rvdw(c.element[j]);
        l = topo[i][j] == 4 ? vdw * 0.7 : vdw;
        l = std::min(l, d);
        h = 1000;
      }
      lower[i][j] = lower[j][i] = l;
      upper[i][j] = upper[j][i] = h;
    }
  for (int k = 0; k < n; ++k)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        double u = upper[i][k] + upper[k][j];
        if (u < upper[i][j]) upper[i][j] = u;
        double l = std::max(lower[i][k] - upper[k][j], lower[k][j] - upper[i][k]);
        if (l > lower[i][j]) lower[i][j] = l;
      }
  out.lower = std::move(lower);
  out.upper = std::move(upper);
  out.topo = std::move(topo);
  return out;
}

// --- the five arrays ligandTables emits, with an identity map so no Features is needed ----------
struct Five {
  std::vector<int> boundsI, boundsJ, bondMask, angleMask;
  std::vector<float> upper, lower;
};

template <class B>
Five emit(const Comp& c, const B& b) {
  Five out;
  const int n = (int)c.names.size();
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      out.boundsI.push_back(i);
      out.boundsJ.push_back(j);
      out.bondMask.push_back(b.topo[i][j] == 1);
      out.angleMask.push_back(b.topo[i][j] == 2);
      out.upper.push_back((float)b.upper[i][j]);
      out.lower.push_back((float)b.lower[i][j]);
    }
  return out;
}

int failures = 0;

void check(const char* what, const Comp& c) {
  const OldBounds o = oldBounds(c);
  const ComponentBounds n = lf::bioemu2::componentBounds(c);
  const int atoms = (int)c.names.size();
  int bad = 0;
  for (int i = 0; i < atoms; ++i)
    for (int j = 0; j < atoms; ++j) {
      // exact: the move changed no arithmetic, so a last-bit difference is a real one
      if (o.lower[i][j] != n.lower[i][j] || o.upper[i][j] != n.upper[i][j] || o.topo[i][j] != n.topo[i][j]) ++bad;
    }
  const Five fo = emit(c, o), fn = emit(c, n);
  const bool five = fo.boundsI == fn.boundsI && fo.boundsJ == fn.boundsJ &&
                    fo.bondMask == fn.bondMask && fo.angleMask == fn.angleMask &&
                    fo.upper == fn.upper && fo.lower == fn.lower;
  int cls[5] = {0, 0, 0, 0, 0};          // 1 bond, 2 angle, 3 one-four, 4+ further
  for (int i = 0; i < atoms; ++i)
    for (int j = i + 1; j < atoms; ++j) {
      const int t = n.topo[i][j];
      ++cls[t >= 1 && t <= 3 ? t : 4];
    }
  std::printf("  %-32s %3d atom(s) %4zu pair(s)  bond %3d angle %3d one-four %3d far %3d  %s %s\n",
              what, atoms, fo.boundsI.size(), cls[1], cls[2], cls[3], cls[4],
              bad == 0 ? "matrices same" : "MATRICES DIFFER", five ? "arrays same" : "ARRAYS DIFFER");
  if (bad || !five) ++failures;
}

Comp fromText(const std::string& cif) { return lf::bioemu2::tier2::component(cif); }

}  // namespace

int main() {
  std::printf("component_bounds_test: the move must change nothing\n");

  // PLUMB's four cases (8151421774)
  const std::string eoh = R"CIF(data_EOH
_chem_comp.id EOH
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N N 0.0 0.0 0.0
C2 C 0 N N 1.5 0.0 0.0
O O 0 N N 2.0 1.2 0.0
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2 SING N
C2 O SING N
#
)CIF";
  const std::string nag = R"CIF(data_NAG
_chem_comp.id NAG
_chem_comp.type 'D-saccharide, beta linking'
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N R 0.0 0.0 0.0
O1 O 0 Y N 1.4 0.0 0.0
C2 C 0 N R -0.5 1.4 0.0
O4 O 0 N N -1.9 1.4 0.0
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 O1 SING N
C1 C2 SING N
C2 O4 SING N
#
)CIF";
  const std::string sep = R"CIF(data_SEP
_chem_comp.id SEP
_chem_comp.type 'L-peptide linking'
_chem_comp.mon_nstd_parent_comp_id SER
_chem_comp.one_letter_code S
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N N 0 N N -1.4 0.0 0.0
CA C 0 N S 0.0 0.0 0.0
C C 0 N N 0.5 1.4 0.0
O O 0 N N 1.7 1.6 0.0
OXT O 0 Y N -0.3 2.4 0.0
CB C 0 N N 0.5 -0.8 1.2
OG O 0 N N 1.9 -0.8 1.2
P P 0 N N 2.7 -1.6 2.3
O1P O 0 N N 4.1 -1.6 2.0
O2P O -1 N N 2.2 -3.0 2.4
O3P O -1 N N 2.4 -0.9 3.6
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
N CA SING N
CA C SING N
C O DOUB N
C OXT SING N
CA CB SING N
CB OG SING N
OG P SING N
P O1P DOUB N
P O2P SING N
P O3P SING N
#
)CIF";
  const std::string usr = R"CIF(data_USR
_chem_comp.id USR
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
CA C 0 N S 0.0 0.0 0.0
CB C 0 N N 1.5 0.0 0.0
OG O 0 N N 2.1 1.2 0.0
N N 0 N N -0.7 1.2 0.4
C C 0 N N -0.7 -1.2 -0.4
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
CA CB SING N
CB OG SING N
CA N SING N
CA C SING N
#
)CIF";

  check("a small ligand (EOH)", fromText(eoh));
  check("a real ring, two stereocentres", fromText(R"CIF(data_RNG
_chem_comp.id RNG
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N S 1.460 0.000 0.250
C2 C 0 N N 0.730 1.264 -0.250
C3 C 0 N N -0.730 1.264 0.250
C4 C 0 N R -1.460 0.000 -0.250
C5 C 0 N N -0.730 -1.264 0.250
O5 O 0 N N 0.730 -1.264 -0.250
O1 O 0 N N 2.800 -0.100 -0.200
N4 N 0 N N -2.880 0.100 0.200
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2 SING N
C2 C3 SING N
C3 C4 SING N
C4 C5 SING N
C5 O5 SING N
O5 C1 SING N
C1 O1 SING N
C4 N4 SING N
#
)CIF"));
  check("the fixture NAG (4 atoms, no ring)", fromText(nag));
  check("a user-supplied entry (USR)", fromText(usr));
  // two different ligands in one job: each component is bounded on its own, so both must agree
  check("two ligands, first (EOH)", fromText(eoh));
  check("two ligands, second (NAG)", fromText(nag));
  // a modified residue, which the AF3 walker will meet once it covers them
  check("a modified residue (SEP)", fromText(sep));

  if (failures) {
    std::fprintf(stderr, "component_bounds_test: %d case(s) differ\n", failures);
    return 1;
  }
  std::printf("component_bounds_test: ok\n");
  return 0;
}
