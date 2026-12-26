#include "fresh.h"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace rfd4p;

int main() {
  const std::string waterOnly =
      "data_only_water\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "HETATM 1 O O HOH A . 1 0.0 0.0 0.0\n";

  const cif::Block parsed = cif::parseBlock(waterOnly);
  const cif::Block prep = fresh::prepareFreshBlock(parsed, {});
  const auto it = prep.find("atom_site");
  assert(it != prep.end());
  if (!it->second.empty()) {
    std::cerr << "expected empty atom_site category when all rows dropped, got "
              << it->second.size() << " columns\n";
    return 1;
  }

  bool threw = false;
  try {
    (void)cif::readAtomSite(prep);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);

  std::cout << "rfd4p_fresh_empty_test: OK\n";
  return 0;
}
