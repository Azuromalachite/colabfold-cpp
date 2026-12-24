// Offline regression for lf::ptm::frameMask rejecting dead ligand tokens and ligands with fewer than 3 live atoms.
// c++ -std=c++17 -O2 featurise/ptm_frame_mask_test.cpp -o /tmp/ptm_frame_mask_test && /tmp/ptm_frame_mask_test
#include "ptm.h"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
  // 1. 3-atom ligand with only 2 live atoms: dead token and both live tokens must have ok == 0.
  {
    const int isLig[] = {1, 1, 1};
    const int asym[] = {1, 1, 1};
    const int res[] = {1, 1, 1};
    const float pos[] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    const char live[] = {0, 1, 1};
    const auto ok = ptm::frameMask(3, isLig, asym, res, pos, live);
    assert((ok == std::vector<char>{0, 0, 0}));
  }

  // 2. 4-atom ligand with 3 live non-collinear atoms and 1 dead atom: live tokens ok == 1, dead token ok == 0.
  {
    const int isLig[] = {1, 1, 1, 1};
    const int asym[] = {1, 1, 1, 1};
    const int res[] = {1, 1, 1, 1};
    const float pos[] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 5.f, 5.f, 5.f};
    const char live[] = {1, 1, 1, 0};
    const auto ok = ptm::frameMask(4, isLig, asym, res, pos, live);
    assert((ok == std::vector<char>{1, 1, 1, 0}));
  }

  // 3. 3-atom all-live ligand: non-collinear passes, collinear fails.
  {
    const int isLig[] = {1, 1, 1};
    const int asym[] = {1, 1, 1};
    const int res[] = {1, 1, 1};
    const float posGood[] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    const float posLine[] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 0.f, 0.f};
    const char live[] = {1, 1, 1};
    assert((ptm::frameMask(3, isLig, asym, res, posGood, live) == std::vector<char>{1, 1, 1}));
    assert((ptm::frameMask(3, isLig, asym, res, posLine, live) == std::vector<char>{0, 0, 0}));
  }

  std::cout << "ptm::frameMask dead-atom tests passed\n";
  return 0;
}
