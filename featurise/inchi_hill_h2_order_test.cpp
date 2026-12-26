// Regression test: hillTerms() must merge explicit "H" atoms into H count so H2 mixtures sort in standard InChI order.
#include <cstdio>
#include <string>
#include <vector>
#include "featurise/inchi_order.h"

int main() {
  namespace inchi = lf::chem::inchi;

  // Standard InChI for water + H2 is InChI=1S/H2O.H2/h1H2;1H (H2O before H2).
  {
    const auto L = inchi::inchiLayers("[H][H].O");
    if (L.components.size() != 2 ||
        L.components[0].atoms != std::vector<std::string>{"O"} ||
        L.components[1].atoms != std::vector<std::string>{"H"}) {
      std::fprintf(stderr, "FAIL H2.H2O order: first=%s second=%s\n",
                   L.components.empty() || L.components[0].atoms.empty() ? "?" : L.components[0].atoms[0].c_str(),
                   L.components.size() < 2 || L.components[1].atoms.empty() ? "?" : L.components[1].atoms[0].c_str());
      return 1;
    }
  }

  // Standard InChI for O2 + H2 is InChI=1S/O2.H2/c1-2;/h;1H (O2 before H2).
  {
    const auto L = inchi::inchiLayers("[H][H].O=O");
    if (L.components.size() != 2 ||
        L.components[0].atoms != std::vector<std::string>{"O", "O"} ||
        L.components[1].atoms != std::vector<std::string>{"H"}) {
      std::fprintf(stderr, "FAIL H2.O2 order: unexpected component ordering\n");
      return 1;
    }
  }

  // Direct hillTerms({"H"}, 1) must produce a single {"H", 2} entry, not duplicated {"H", 1}, {"H", 1}.
  {
    const auto terms = inchi::detail::hillTerms({"H"}, 1);
    if (terms.size() != 1 || terms[0].first != "H" || terms[0].second != 2) {
      std::fprintf(stderr, "FAIL hillTerms({H}, 1): size=%zu\n", terms.size());
      return 1;
    }
  }

  std::printf("PASS inchi_hill_h2_order_test\n");
  return 0;
}
