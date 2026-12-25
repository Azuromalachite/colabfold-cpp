// Standalone regression test for OpenMP team-size reduction in relax/relax.h::energyHost().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fopenmp -fsanitize=address,undefined -D_USE_MATH_DEFINES -Irelax/test_cpu -Irelax relax/relax_omp_team_test.cpp relax/lbfgs/lbfgs.cpp -o relax_omp_team_test && ./relax_omp_team_test
#define RELAX_NONFINITE_TEST
#include "pipeline.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace omm_relax;

int main() {
  // Build a simple non-bonded system with n >= 512 atoms so energyHost enters the OpenMP branch.
  const int n = 600;
  System S;
  S.n = n;
  S.q.assign(n, 0.1);
  S.sig.assign(n, 0.34);
  S.eps.assign(n, 0.36);

  std::vector<double> x((size_t)n * 3, 0.0);
  for (int i = 0; i < n; ++i) {
    x[(size_t)i * 3 + 0] = 0.5 * (i % 20);
    x[(size_t)i * 3 + 1] = 0.5 * ((i / 20) % 15);
    x[(size_t)i * 3 + 2] = 0.5 * (i / 300);
  }
  std::vector<char> restrain(n, 0);
  std::vector<double> fSerial((size_t)n * 3, 0.0);

#ifdef _OPENMP
  omp_set_num_threads(1);
#endif
  Energies eSerial = energyHost(S, x.data(), fSerial.data(), restrain, x, 0.0);

#ifdef _OPENMP
  // Trigger omp_get_num_threads() < omp_get_max_threads() deterministically by calling
  // energyHost from inside an outer parallel region with nested parallelism disabled.
  omp_set_max_active_levels(1);
  omp_set_num_threads(4);
  std::vector<double> fNested((size_t)n * 3, 0.0);
  Energies eNested;
  #pragma omp parallel num_threads(2)
  {
    #pragma omp single
    {
      // Inside a non-nested parallel region, omp_get_max_threads() is 4 while an inner
      // parallel region launches a team of 1 thread.
      eNested = energyHost(S, x.data(), fNested.data(), restrain, x, 0.0);
    }
  }
  assert(std::fabs(eNested.nonbonded - eSerial.nonbonded) < 1e-9);
  for (size_t i = 0; i < fSerial.size(); ++i) {
    assert(std::fabs(fNested[i] - fSerial[i]) < 1e-9);
  }
#endif

  std::printf("relax_omp_team_test: ok\n");
  return 0;
}
