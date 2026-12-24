#include "folding_input.h"
#include <cassert>
#include <cstdio>
#include <string>

int main() {
  using namespace lf;
  Json job = parseJson(R"({
    "name": "metalc_plus_crosslink",
    "modelSeeds": [1],
    "dialect": "alphafold3",
    "version": 4,
    "sequences": [
      {"protein": {"id": "A", "sequence": "ACDKAC"}},
      {"protein": {"id": "B", "sequence": "ACDKAC"}},
      {"ligand": {"id": "C", "ccdCodes": ["ZN"]}}
    ],
    "bondedAtomPairs": [
      [["A", 2, "SG"], ["C", 1, "ZN"]],
      [["B", 2, "SG"], ["C", 1, "ZN"]]
    ],
    "bondedAtomTypes": ["metalc", "metalc"],
    "bondedAtomOrders": ["sing", "sing"],
    "userCCD": "data_CUSTOM\n_chem_comp.id CUSTOM",
    "crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 4], ["B", 4]]]}]
  })");

  input::expandCrosslinks(job);

  const auto* pairs = job.get("bondedAtomPairs");
  const auto* types = job.get("bondedAtomTypes");
  const auto* orders = job.get("bondedAtomOrders");
  assert(pairs && pairs->a.size() == 4);
  assert(types && types->a.size() == 4);
  assert(orders && orders->a.size() == 4);
  assert(types->a[0].s == "metalc");
  assert(types->a[1].s == "metalc");
  assert(types->a[2].s == "covale");
  assert(types->a[3].s == "covale");
  assert(orders->a[2].s == "sing");
  assert(orders->a[3].s == "sing");

  const auto* ccd = job.get("userCCD");
  assert(ccd && ccd->kind == Json::String);
  assert(ccd->s.find("CUSTOM\ndata_") != std::string::npos);

  printf("crosslink_metalc_test: ok\n");
  return 0;
}
