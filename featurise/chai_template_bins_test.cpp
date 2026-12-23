// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/chai_template_bins_test.cpp -ldl -o /tmp/chai_template_bins_test
#include "templates.h"
#include <cassert>
#include <iostream>

int main() {
  // Chai-lab v0.6.1 aligns each chain separately. Chain A has a backbone
  // without a beta atom at 1, an internal gap at 2 and flanks at 0 and 4.
  using namespace lf;
  constexpr int n = 6;
  TemplateSlot t;
  t.aatype = {21, 0, 21, 0, 21, 0};
  t.atomMask.resize(n * NUM_DENSE);
  t.atomPositions.resize(n * NUM_DENSE * 3);
  for (int token : {1, 3, 5}) {
    for (int atom : {0, 1, 2}) t.atomMask[token * NUM_DENSE + atom] = 1;
    if (token != 1) t.atomMask[token * NUM_DENSE + 4] = 1;
  }
  const auto same = multichainMaskFor({1, 1, 1, 1, 1, 2}, n, nullptr, false);
  const auto g = templateGeometry(t, same, n, true);
  assert(g.pseudoBetaMask2d[1 * n + 3] == 0);
  assert(g.backboneMask2d[1 * n + 3] == 1);
  assert(g.bin[1 * n + 3] == 37);
  assert(g.bin[2 * n + 3] == 37);
  assert(g.bin[0 * n + 3] == 0);
  assert(g.bin[4 * n + 3] == 0);
  assert(g.bin[3 * n + 3] == 0);
  for (int i = 0; i < 5; ++i) assert(g.bin[i * n + 5] == 38);
  assert(templateGeometry(t, same, n, false).bin[1 * n + 3] == -1);
  std::cout << "Chai-1 template distance classes passed\n";
}
