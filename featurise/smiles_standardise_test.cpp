// smiles_standardise.h against genuine Boltz-2's standardize(), string for string: every line of
// fixtures/boltz2_standardise.tsv.gz (smiles_standardise_corpus.py writes it) must come out exactly as Boltz-2 writes it,
// or be refused where Boltz-2 refuses too. A line this port refuses and Boltz-2 does not is counted and named, never
// passed: those are the cases the header refuses by name, and the count is what to shrink.
//   c++ -std=c++17 -O2 -ffp-contract=off featurise/smiles_standardise_test.cpp -o /tmp/smiles_standardise_test -lz
//   /tmp/smiles_standardise_test featurise/fixtures/boltz2_standardise.tsv.gz
#include <zlib.h>
#include <iostream>
#include "smiles_standardise.h"

int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "usage: smiles_standardise_test <boltz2_standardise.tsv.gz>\n"; return 2; }
  gzFile in = gzopen(argv[1], "rb");
  if (!in) { std::cerr << "cannot open " << argv[1] << "\n"; return 2; }
  char buffer[1 << 16];
  int total = 0, exact = 0, bothRefuse = 0, weRefuse = 0, wrong = 0, missed = 0;
  while (gzgets(in, buffer, sizeof buffer)) {
    std::string line(buffer);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const std::string smiles = line.substr(0, tab), want = line.substr(tab + 1);
    ++total;
    std::string got;
    bool refused = false;
    try { got = lf::chem::standardisedSmiles(smiles); } catch (const std::exception& e) { got = e.what(); refused = true; }
    const bool boltzRefuses = !want.empty() && want[0] == '!';
    if (!refused && !boltzRefuses && got == want) ++exact;
    else if (refused && boltzRefuses) ++bothRefuse;
    else if (refused) { ++weRefuse; std::cout << "refused  " << smiles << "  (Boltz-2: " << want << ")  " << got << "\n"; }
    else if (boltzRefuses) { ++missed; std::cout << "MISSED   " << smiles << "  Boltz-2 refuses: " << want.substr(1) << "  ours: " << got << "\n"; }
    else { ++wrong; std::cout << "WRONG    " << smiles << "  Boltz-2: " << want << "  ours: " << got << "\n"; }
  }
  gzclose(in);
  std::cout << total << " SMILES: " << exact << " exactly Boltz-2's, " << bothRefuse << " refused by both, " << weRefuse
            << " refused here only, " << missed << " standardised here and refused by Boltz-2, " << wrong << " wrong\n";
  return wrong || missed || total == 0 ? 1 : 0;
}
