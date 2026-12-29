#include "af3_weights.h"

#include <cassert>
#include <iostream>
#include <string>

using namespace lf;

int main() {
  // The three remaining 5fd2126 featuriser-only keys (protenixTemplateSlots,
  // rdkitCcdBonds, ccdRestype) are read only by af3_export.h / featurise.h and
  // must not leak into trunk.dialect.* lines emitted by dialectWalk().
  const char* const leaked[] = {"protenixTemplateSlots", "rdkitCcdBonds", "ccdRestype"};
  for (const char* model : {"boltz2", "protenix2", "protenix1", "mol1",
                            "opendde", "opendde_v2", "nucleo1", "helico", "openbind0"}) {
    for (const auto& [k, v] : dialectWalk(dialectRow(model))) {
      for (const char* bad : leaked) {
        if (k == bad) {
          std::cerr << "leaked featuriser-only key " << k << "=" << v
                    << " for model " << model << "\n";
          return 1;
        }
      }
    }
  }
  // Ensure familyFor() still reads the true flags for featurisation.
  assert(familyFor("boltz2").rdkitCcdBonds);
  assert(familyFor("protenix2").protenixTemplateSlots);
  assert(familyFor("protenix2").ccdRestype);
  assert(familyFor("helico").protenixTemplateSlots);
  assert(!familyFor("helico").ccdRestype);
  // Ensure string_view lookups bind safely without GCC -Wdangling-reference on temporaries/literals.
  const DialectRow& aliasRow = dialectRow(std::string("af3"));
  assert(aliasRow.name == "alphafold3");
  const FamilyFlags& tmpFam = familyFor(std::string("rf3"));
  assert(tmpFam.name == "rosettafold3");
  assert(familyBase("helico") == "protenix2");

  std::cout << "dialect_featuriser_only_test: OK\n";
  return 0;
}
