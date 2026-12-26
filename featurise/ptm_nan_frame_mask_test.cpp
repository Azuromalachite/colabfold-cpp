// Regression test: NaN/Inf coordinates in ptm::frameMask() must not bypass collinearity guards or cause sort UB.
#include <cmath>
#include <cstdio>
#include <vector>
#include "featurise/ptm.h"

int main() {
  const float nanf = std::nanf("");
  const float inff = INFINITY;

  // 1. 3-atom ligand with 1 NaN atom -> only 2 valid atoms -> all frames must be 0.
  {
    int isLig[3] = {1, 1, 1}, asym[3] = {1, 1, 1}, res[3] = {1, 1, 1};
    char live[3] = {1, 1, 1};
    float pos[9] = {nanf, 0, 0,  1, 0, 0,  0, 1, 0};
    auto ok = ptm::frameMask(3, isLig, asym, res, pos, live);
    if (ok != std::vector<char>{0, 0, 0}) {
      std::fprintf(stderr, "FAIL case1 (NaN 3-atom): got {%d,%d,%d}\n", ok[0], ok[1], ok[2]);
      return 1;
    }
  }

  // 2. 3-atom ligand with 1 Inf atom -> all frames must be 0.
  {
    int isLig[3] = {1, 1, 1}, asym[3] = {1, 1, 1}, res[3] = {1, 1, 1};
    char live[3] = {1, 1, 1};
    float pos[9] = {inff, 0, 0,  1, 0, 0,  0, 1, 0};
    auto ok = ptm::frameMask(3, isLig, asym, res, pos, live);
    if (ok != std::vector<char>{0, 0, 0}) {
      std::fprintf(stderr, "FAIL case2 (Inf 3-atom): got {%d,%d,%d}\n", ok[0], ok[1], ok[2]);
      return 1;
    }
  }

  // 3. 4-atom ligand with 3 finite non-collinear atoms + 1 NaN atom -> {1, 1, 1, 0}.
  {
    int isLig[4] = {1, 1, 1, 1}, asym[4] = {1, 1, 1, 1}, res[4] = {1, 1, 1, 1};
    char live[4] = {1, 1, 1, 1};
    float pos[12] = {0, 0, 0,  1, 0, 0,  0, 1, 0,  nanf, 0, 0};
    auto ok = ptm::frameMask(4, isLig, asym, res, pos, live);
    if (ok != std::vector<char>{1, 1, 1, 0}) {
      std::fprintf(stderr, "FAIL case3 (4-atom + NaN): got {%d,%d,%d,%d}\n", ok[0], ok[1], ok[2], ok[3]);
      return 1;
    }
  }

  std::printf("PASS ptm_nan_frame_mask_test\n");
  return 0;
}
