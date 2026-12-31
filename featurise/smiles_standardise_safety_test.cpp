#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "chem.h"
#include "canon_rank.h"
#include "smiles_standardise.h"

namespace {

template <class Fn>
void expectThrows(const char* name, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  std::fprintf(stderr, "FAIL: %s did not throw\n", name);
  std::exit(1);
}

}  // namespace

int main() {
  using namespace lf::chem;
  using namespace lf::chem::standardise;

  // 1. INT_MIN formatting in writer::Fragment::appendInt (used to UB negate and emit "-0")
  {
    std::string s;
    writer::Fragment::appendInt(s, INT_MIN);
    if (s != "-2147483648") {
      std::fprintf(stderr, "FAIL: appendInt(INT_MIN) got '%s'\n", s.c_str());
      return 1;
    }
    s.clear();
    writer::Fragment::appendInt(s, -1);
    if (s != "-1") {
      std::fprintf(stderr, "FAIL: appendInt(-1) got '%s'\n", s.c_str());
      return 1;
    }
    s.clear();
    writer::Fragment::appendInt(s, 0);
    if (s != "0") {
      std::fprintf(stderr, "FAIL: appendInt(0) got '%s'\n", s.c_str());
      return 1;
    }
  }

  // 2. Empty graph in writer::fragmentSmiles (used to OOB on ranks[0])
  {
    Graph empty;
    std::string sm = writer::fragmentSmiles(empty);
    if (!sm.empty()) {
      std::fprintf(stderr, "FAIL: fragmentSmiles(empty) got '%s'\n", sm.c_str());
      return 1;
    }
  }

  // 3. Out-of-range bond endpoints in RawAdj, fillBondOrderSums, bondOrderSums
  {
    Graph bad;
    Atom a;
    a.element = 6;
    bad.atoms.push_back(a);
    Bond b;
    b.from = 0;
    b.to = 5;
    b.order = 1.0;
    bad.bonds.push_back(b);

    expectThrows("RawAdj OOB bond.to", [&] { RawAdj adj(bad); (void)adj.n; });
    expectThrows("fillBondOrderSums OOB bond.to", [&] {
      double sums[1] = {0.0};
      fillBondOrderSums(bad, sums);
    });
    expectThrows("bondOrderSums OOB bond.to", [&] { (void)bondOrderSums(bad); });

    bad.bonds[0].from = -1;
    bad.bonds[0].to = 0;
    expectThrows("RawAdj negative bond.from", [&] { RawAdj adj(bad); (void)adj.n; });
    expectThrows("bondOrderSums negative bond.from", [&] { (void)bondOrderSums(bad); });
  }

  // 4. Valid canonical SMILES sanity check
  {
    Graph eth = parseSmiles("CCO");
    std::string sm = canonicalSmiles(eth);
    if (sm != "CCO") {
      std::fprintf(stderr, "FAIL: canonicalSmiles('CCO') got '%s'\n", sm.c_str());
      return 1;
    }
  }

  std::puts("PASS smiles_standardise_safety_test");
  return 0;
}
