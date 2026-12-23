// c++ -std=c++17 -O2 -pthread featurise/chai_modified_base_test.cpp -o /tmp/chai_modified && /tmp/chai_modified components.cif
#include "featurise.h"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
  assert(argc == 2);
  struct Case { const char *code, *kind; int expected; };
  const Case cases[] = {{"5HC", "dna", 20}, {"5CM", "dna", 30}, {"PSU", "rna", 30}};
  for (const auto& c : cases) {
    const auto component = lf::parseCcdComponent(lf::ccdFileText(argv[1], c.code));
    lf::FeaturiseOptions opts;
    opts.chainKinds = {c.kind};
    opts.modifications.push_back({0, 2, component});
    const auto original = lf::featuriseProtein("ACG", opts);
    opts.atomizedUnknownRestype = 3;
    const auto chai = lf::featuriseProtein("ACG", opts);
    int count = 0;
    for (size_t t = 0; t < chai.aatype.size(); ++t) {
      if (chai.residueIndex[t] == 2) {
        assert(chai.aatype[t] == c.expected);
        ++count;
      } else assert(chai.aatype[t] == original.aatype[t]);
    }
    assert(count > 0);
    assert(chai.refElement == original.refElement && chai.refCharge == original.refCharge);
    assert(chai.bondMatrix == original.bondMatrix);
    std::cout << c.code << " " << count << " token types passed\n";
  }
}
