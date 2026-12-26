// Regression test: stereoOfParsed() must advance offset by 1 for hydrogen-only components (H2 / [H-]).
#include <cstdio>
#include <string>
#include "featurise/inchi_order.h"

int main() {
  namespace inchi = lf::chem::inchi;

  // Case 1: E/Z double bond in component 2 after an H2 component (comp.atoms empty, comp.hydrogens == 2).
  {
    const auto p = inchi::parseInchi("InChI=1S/H2.H2N2O2/c;3-1-2-4/h1H;3-4H/b;2-1+");
    const auto m = inchi::restoreParsed(p, inchi::nativeRestoreHooks());
    const auto st = inchi::stereoOfParsed(p);
    if (m.atoms.size() < 5 || m.atoms[0].z != 1 || m.atoms[1].z != 7 || m.atoms[2].z != 7) {
      std::fprintf(stderr, "FAIL case1: unexpected restored atom layout\n");
      return 1;
    }
    if (st.doubles.size() != 1 || st.doubles[0].a != 2 || st.doubles[0].b != 1 || st.doubles[0].cis) {
      std::fprintf(stderr, "FAIL case1: expected double mark (2,1,trans), got (%d,%d,cis=%d)\n",
                   st.doubles.empty() ? -1 : st.doubles[0].a,
                   st.doubles.empty() ? -1 : st.doubles[0].b,
                   st.doubles.empty() ? -1 : (int)st.doubles[0].cis);
      return 1;
    }
  }

  // Case 2: Tetrahedral stereocentre in component 2 after an H2 component.
  {
    const auto p = inchi::parseInchi("InChI=1S/H2.H3INOPS/c;1-4(2,3)5/h1H;2-3H,5H/t;4-/m.0/s1");
    const auto m = inchi::restoreParsed(p, inchi::nativeRestoreHooks());
    const auto st = inchi::stereoOfParsed(p);
    if (m.atoms.size() < 6 || m.atoms[0].z != 1 || m.atoms[4].z != 15) {
      std::fprintf(stderr, "FAIL case2: expected H at 0 and P at 4\n");
      return 1;
    }
    if (st.centres.size() != 1 || st.centres[0].atom != 4) {
      std::fprintf(stderr, "FAIL case2: expected centre at atom 4 (P), got %d\n",
                   st.centres.empty() ? -1 : st.centres[0].atom);
      return 1;
    }
  }

  // Case 3: Component without leading H2 keeps exact 0-based indices.
  {
    const auto p = inchi::parseInchi("InChI=1S/H2N2O2/c3-1-2-4/h3-4H/b2-1+");
    const auto st = inchi::stereoOfParsed(p);
    if (st.doubles.size() != 1 || st.doubles[0].a != 1 || st.doubles[0].b != 0) {
      std::fprintf(stderr, "FAIL case3: expected double mark (1,0), got (%d,%d)\n",
                   st.doubles.empty() ? -1 : st.doubles[0].a,
                   st.doubles.empty() ? -1 : st.doubles[0].b);
      return 1;
    }
  }

  std::printf("PASS inchi_h2_stereo_offset_test\n");
  return 0;
}
