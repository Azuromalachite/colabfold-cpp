#include "featurise.h"
#include "chem.h"
#include "job.h"
#include <cassert>
#include <iostream>
#include <map>
#include <string>
#include <vector>

int main() {
  using namespace lf;

  // Pick a SMILES where canonical rank naming differs from AF3 element-counted naming.
  // In "CCO" (ethanol): element-counted names are C1, C2, O1; canonical ranks reorder heavy atoms.
  const std::string smiles = "CCO";
  Component af3Comp = chem::smilesComponent(smiles, "LIG");
  std::map<std::string, std::string> rename;
  Component canonComp = chem::canonicallyNamed(af3Comp, &rename);

  // Find an atom whose canonical name changed relative to AF3 element-counted name.
  std::string oldName, newName;
  for (const auto& [k, v] : rename) {
    if (k != v) {
      oldName = k;
      newName = v;
      break;
    }
  }
  assert(!oldName.empty() && oldName != newName);

  // Without remapping, featuriseProtein with canonComp and a declared bond referencing oldName fails.
  DeclaredBond bond;
  bond.from = BondEnd{0, 2, true, "SG"};
  bond.to = BondEnd{1, 1, true, oldName};

  {
    FeaturiseOptions o;
    o.ligands = {canonComp};
    o.bonds = {bond};
    bool threw = false;
    try {
      (void)featuriseProtein("ACDEF", o);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // With remapSmilesBondAtoms, the bond resolves cleanly against the canonically named SMILES ligand.
  std::vector<DeclaredBond> bonds = {bond};
  std::map<int, std::map<std::string, std::string>> renames;
  renames[0] = rename;
  remapSmilesBondAtoms(bonds, /*polymerChains=*/1, renames);
  assert(bonds[0].to.atom == newName);

  {
    FeaturiseOptions o;
    o.ligands = {canonComp};
    o.bonds = bonds;
    Batch b = featuriseProtein("ACDEF", o);
    assert(b.tokens > 5);
  }

  std::cout << "smiles_bond_remap_test: ok\n";
  return 0;
}
