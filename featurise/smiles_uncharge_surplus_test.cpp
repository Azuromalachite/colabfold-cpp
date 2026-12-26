// Regression test: uncharge() must not protonate anions when negAtoms.size() < qMatched (surplus < 0).
#include <cassert>
#include <cstdio>
#include <string>
#include "featurise/smiles_standardise.h"

static int formalChargeSum(const std::string& smiles) {
  auto g = lf::chem::parseSmiles(smiles, true);
  int total = 0;
  for (const auto& a : g.atoms) total += a.charge;
  return total;
}

int main() {
  // Bis-quaternary betaine: two permanent +1 cations (qMatched = 2) and one carboxylate [O-] (surplus = -1).
  // RDKit Uncharger preserves [O-] so net charge remains +1 (not +2).
  const std::string bisBetaine = "C[N+](C)(C)CC[N+](C)(C)CC(=O)[O-]";
  const std::string out = lf::chem::standardisedSmiles(bisBetaine);
  if (formalChargeSum(out) != 1 || out.find("[O-]") == std::string::npos) {
    std::fprintf(stderr, "FAIL bis-betaine: got '%s' (net charge %d, expected +1 with [O-])\n",
                 out.c_str(), formalChargeSum(out));
    return 1;
  }

  // Control 1 (surplus == +1 > 0): standalone acetate is neutralized to acetic acid.
  const std::string acetate = lf::chem::standardisedSmiles("CC(=O)[O-]");
  if (formalChargeSum(acetate) != 0 || acetate.find("[O-]") != std::string::npos) {
    std::fprintf(stderr, "FAIL acetate: got '%s' (net charge %d, expected 0)\n",
                 acetate.c_str(), formalChargeSum(acetate));
    return 1;
  }

  // Control 2 (surplus == 0): mono-quaternary betaine keeps its [O-].
  const std::string monoBetaine = lf::chem::standardisedSmiles("C[N+](C)(C)CC(=O)[O-]");
  if (formalChargeSum(monoBetaine) != 0 || monoBetaine.find("[O-]") == std::string::npos) {
    std::fprintf(stderr, "FAIL mono-betaine: got '%s' (net charge %d, expected 0 with [O-])\n",
                 monoBetaine.c_str(), formalChargeSum(monoBetaine));
    return 1;
  }

  // Control 3 (surplus == +1 > 0 with 1 permanent cation, 2 carboxylates): neutralizes exactly one [O-].
  const std::string dicarboxBetaine = lf::chem::standardisedSmiles("C[N+](C)(C)CC(C(=O)[O-])C(=O)[O-]");
  if (formalChargeSum(dicarboxBetaine) != 0 || dicarboxBetaine.find("[O-]") == std::string::npos) {
    std::fprintf(stderr, "FAIL dicarbox-betaine: got '%s' (net charge %d, expected 0 with one [O-])\n",
                 dicarboxBetaine.c_str(), formalChargeSum(dicarboxBetaine));
    return 1;
  }

  std::printf("PASS smiles_uncharge_surplus_test\n");
  return 0;
}
