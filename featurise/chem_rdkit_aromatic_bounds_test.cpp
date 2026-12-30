// Standalone ASan/UBSan regression test for lf::chem::rdkitAromatic bounds & bond alignment.
// Build:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/chem_rdkit_aromatic_bounds_test.cpp -lzstd -lz -pthread -o /tmp/chem_rdkit_aromatic_bounds_test && /tmp/chem_rdkit_aromatic_bounds_test
#include "chem.h"
#include <cassert>
#include <cstdio>

int main() {
  // 1. smilesComponent leaves c.graph.bonds empty while populating c.bonds -> previously heap-OOB-read orders[0].
  {
    const lf::Component benz = lf::chem::smilesComponent("c1ccccc1", "LIG");
    assert(!benz.bonds.empty());
    assert(benz.graph.bonds.empty());
    const lf::Component out = lf::chem::rdkitAromatic(benz);
    assert(out.bonds.size() == benz.bonds.size());
    for (size_t k = 0; k < out.bonds.size(); ++k) assert(out.bonds[k].order == benz.bonds[k].order);
  }

  // 2. Trimmed CCD component (e.g. polymerResidue drops a leaving-atom bond from c.bonds while keeping c.graph.bonds):
  //    must match by endpoint pair with zero OOB and zero shifted bond orders.
  {
    lf::Component c;
    c.code = "BEN";
    for (int i = 0; i < 6; ++i) {
      lf::CompAtom a;
      a.name = "C" + std::to_string(i + 1);
      a.element = 6;
      c.atoms.push_back(a);
    }
    // Leaving-atom OXT attached to C1 (present in c.graph.bonds at index 0, dropped from c.bonds)
    lf::CompAtom oxt;
    oxt.name = "OXT"; oxt.element = 8; oxt.leaving = true;
    c.atoms.push_back(oxt);

    c.graph.bonds.push_back({"C1", "OXT", "SING"});
    for (int i = 0; i < 6; ++i) {
      const std::string a = "C" + std::to_string(i + 1);
      const std::string b = "C" + std::to_string(((i + 1) % 6) + 1);
      c.graph.bonds.push_back({a, b, (i % 2 == 0) ? "DOUB" : "SING"});
      if (i > 0) c.graph.bonds.push_back({a, "H" + std::to_string(i + 1), "SING"});
      c.bonds.push_back({i, (i + 1) % 6, (i % 2 == 0) ? 2 : 1});
    }
    const lf::Component out = lf::chem::rdkitAromatic(c);
    assert(out.bonds.size() == 6);
    for (const auto& b : out.bonds) {
      // Every benzene ring bond must be aromatic (4), NOT shifted to OXT's single bond (1)!
      assert(b.order == 4);
    }
  }

  std::printf("PASS chem_rdkit_aromatic_bounds_test\n");
  return 0;
}
