// Standalone ASan/UBSan regression test for featurise/bioemu2_physicality.h:
// 1. Exact-2.25 A CYS SG pair straddling (-1e-16, 0, 0) and (2.25, 0, 0) on both allSmall and !allSmall grid paths
// 2. Direct geometry(p, c) coordinate-count mismatch guards (shorter and longer c vs p.idx)
// 3. Normal valid GLY-GLY geometry parity
#include "bioemu2_physicality.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lf::Json;
using lf::bioemu2::physicality::Point;
using lf::bioemu2::physicality::Protein;
using lf::bioemu2::physicality::Stats;
using lf::bioemu2::physicality::geometry;
using lf::input::json;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

Json makeTwoCysSgTopology() {
  // Two CYS residues on chain 0 with bonded SG atoms (0 and 1), plus a third residue with a far atom if needed.
  return json(R"({
    "names": ["SG", "SG"],
    "labels": ["CYS", "CYS"],
    "residueIdx": [0, 1],
    "atomAsym": [0, 0],
    "element": [16, 16],
    "bonds": [[0, 1]],
    "declared": [[0, 1]]
  })");
}

Json makeThreeCysSgTopology() {
  // Three CYS residues on chain 0: SG0-SG1 bonded at 2.25 A straddling cell boundary, plus SG2 far away (1e15 A)
  // to force the !allSmall exact-double-key spatial grid path.
  return json(R"({
    "names": ["SG", "SG", "SG"],
    "labels": ["CYS", "CYS", "CYS"],
    "residueIdx": [0, 1, 2],
    "atomAsym": [0, 0, 0],
    "element": [16, 16, 16],
    "bonds": [[0, 1]],
    "declared": [[0, 1]]
  })");
}

Json makeValidGlyGly() {
  return json(R"({
    "names": ["N","CA","C","O","N","CA","C","O"],
    "labels": ["GLY","GLY","GLY","GLY","GLY","GLY","GLY","GLY"],
    "residueIdx": [0,0,0,0,1,1,1,1],
    "atomAsym": [0,0,0,0,0,0,0,0],
    "element": [7,6,6,8,7,6,6,8],
    "bonds": [[0,1],[1,2],[2,3],[2,4],[4,5],[5,6],[6,7]],
    "declared": []
  })");
}

}  // namespace

int main() {
  // 1. Boundary miss on allSmall path: (-1e-16, 0, 0) vs (2.25, 0, 0) has exact d^2 == 2.25^2.
  //    With cell width 2.25, floor(-1e-16/2.25)=-1 and floor(2.25/2.25)=+1 (delta=2), dropping the pair
  //    and misreporting isolated_atoms=2 instead of 0.
  {
    const Protein p(makeTwoCysSgTopology());
    const std::vector<Point> coords = {{-1e-16, 0.0, 0.0}, {2.25, 0.0, 0.0}};
    const Stats s = geometry(p, coords);
    require(s.at("bad_bonds_sulfur") == 0, "exact 2.25 A S-S bond must be within [1.8, 2.25]");
    require(s.at("isolated_atoms") == 0, "allSmall grid must find exact-2.25 A pair straddling 0 and 2.25");
  }

  // 2. Same exact-2.25 A boundary straddle on the !allSmall fallback path (third atom at x=1e15).
  {
    const Protein p(makeThreeCysSgTopology());
    const std::vector<Point> coords = {{-1e-16, 0.0, 0.0}, {2.25, 0.0, 0.0}, {1e15, 0.0, 0.0}};
    const Stats s = geometry(p, coords);
    require(s.at("bad_bonds_sulfur") == 0, "!allSmall exact 2.25 A S-S bond must be valid");
    require(s.at("isolated_atoms") == 1, "!allSmall grid must find SG0-SG1 pair (only distant SG2 isolated)");
  }

  // 3. Mismatched coordinate vector lengths (shorter and longer than p.idx.size()) must throw std::runtime_error.
  {
    const Protein p(makeValidGlyGly());
    bool threwShort = false;
    try {
      (void)geometry(p, std::vector<Point>(p.idx.size() - 1, Point{0.0, 0.0, 0.0}));
    } catch (const std::runtime_error&) {
      threwShort = true;
    }
    require(threwShort, "geometry() with shorter coordinates must throw runtime_error");

    bool threwLong = false;
    try {
      (void)geometry(p, std::vector<Point>(p.idx.size() + 1, Point{0.0, 0.0, 0.0}));
    } catch (const std::runtime_error&) {
      threwLong = true;
    }
    require(threwLong, "geometry() with longer coordinates must throw runtime_error");
  }

  // 4. Valid normal GLY-GLY geometry parity.
  {
    const Protein p(makeValidGlyGly());
    const std::vector<Point> coords = {
        {0.0, 0.0, 0.0},   {1.45, 0.0, 0.0}, {2.8, 0.5, 0.0},  {3.0, 1.7, 0.0},
        {3.85, -0.1, 0.0}, {5.2, 0.3, 0.0},  {6.6, 0.0, 0.0},  {7.0, 1.2, 0.0},
    };
    const Stats s = geometry(p, coords);
    require(s.at("bad_bonds_backbone") == 0, "valid GLY-GLY bad_bonds_backbone == 0");
    require(s.at("bad_bonds_sidechain") == 0, "valid GLY-GLY bad_bonds_sidechain == 0");
    require(s.at("isolated_atoms") == 0, "valid GLY-GLY isolated_atoms == 0");
    require(s.at("within_residue_clashes") == 0, "valid GLY-GLY within_residue_clashes == 0");
  }

  std::printf("PASS bioemu2_physicality_grid_bounds_test\n");
  return 0;
}
