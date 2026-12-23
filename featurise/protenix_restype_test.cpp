// CPU regression for Protenix add_cano_seq_resname, using real CCD components.
// g++ -std=c++17 -O2 -pthread protenix_restype_test.cpp -o test && ./test components.cif
#include "protenix_pool.h"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
  assert(argc == 2);
  // DNA N, RNA N and a gap in the same two-row pool.
  lf::Batch pool;
  pool.tokens = 3;
  pool.sequences = 2;
  pool.isDna = {1, 0, 1};
  pool.residueOfToken = {0, 1, 2};   // (DNA columns: a free DN ligand, residue -1, keeps 30)
  pool.msa = {30, 30, 21, 26, 30, 30};
  lf::protenixMsaDnaUnknown(pool);
  assert(pool.msa == std::vector<int8_t>({31, 30, 21, 26, 30, 31}));
  struct Case { const char* code; const char* sequence; const char* kind;
                const char* letter; const char* type; int expected; };
  const Case cases[] = {
    {"PCA", "AEG", "protein", nullptr, nullptr, 5},  // CCD Q, parent GLU
    {"SEP", "ASG", "protein", nullptr, nullptr, 15},
    {"SEP", "ASG", "protein", "", nullptr, 20},
    {"TPO", "ATG", "protein", "X", nullptr, 20},
    {"SEP", "ASG", "protein", "T", nullptr, 16},
    {"SEP", "ASG", "protein", "S", "PEPTIDE-LIKE", 20},
    {"PSU", "ACG", "rna", nullptr, nullptr, 25},
    {"PSU", "ACG", "rna", "", nullptr, 30},
    {"5MC", "AAG", "dna", nullptr, nullptr, 24},
    {"5MC", "AAG", "dna", "", nullptr, 30},
    {"5CM", "AAG", "dna", nullptr, nullptr, 28},
    {"5CM", "AAG", "dna", "", nullptr, 30},
  };
  for (const auto& c : cases) {
    auto component = lf::parseCcdComponent(lf::ccdFileText(argv[1], c.code));
    if (std::string(c.code) == "PCA") component.parent = "GLU";
    std::cerr << c.code << " CCD type=" << component.type << " one-letter=" << component.oneLetter << " expected=" << c.expected << std::endl;
    if (c.letter) component.oneLetter = c.letter;
    if (c.type) component.type = c.type;
    lf::FeaturiseOptions options;
    options.chainKinds = {c.kind};
    options.modifications.push_back({0, 2, component});
    const auto before = lf::featuriseProtein(c.sequence, options);
    options.ccdRestype = true;
    const auto after = lf::featuriseProtein(c.sequence, options);
    int checked = 0;
    for (size_t t = 0; t < after.aatype.size(); ++t) {
      if (after.residueIndex[t] == 2) { assert(after.aatype[t] == c.expected); ++checked; }
      else assert(after.aatype[t] == before.aatype[t]);
    }
    assert(checked > 0);
    assert(after.msa == before.msa && after.profile == before.profile);
    assert(after.bondMatrix == before.bondMatrix);
    assert(after.refPos == before.refPos && after.refCharge == before.refCharge);
    assert(after.refAtomNameChars == before.refAtomNameChars);
    std::cout << c.code << ' ' << c.kind << " -> " << c.expected << ": " << checked << " tokens passed\n";
  }
}
