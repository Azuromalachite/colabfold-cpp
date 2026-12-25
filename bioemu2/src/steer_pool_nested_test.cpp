// Standalone regression test for nested be2steer::forParticles() deadlock in bioemu2/src/steer.h.
// Build and run from repository root:
//   g++ -O2 -std=c++20 -pthread -fsanitize=address,undefined bioemu2/src/steer_pool_nested_test.cpp -o steer_pool_nested_test && ./steer_pool_nested_test
#include "steer.h"
#include <atomic>
#include <cassert>
#include <cstdio>

int main() {
  // Nested forParticles() from worker threads must run serially without deadlocking on dispatchMu.
  std::atomic<int> count{0};
  for (int rep = 0; rep < 32; ++rep) {
    be2steer::forParticles(8, [&](int) {
      be2steer::forParticles(4, [&](int) {
        count.fetch_add(1, std::memory_order_relaxed);
      });
    });
  }
  assert(count.load() == 32 * 8 * 4);
  std::printf("steer_pool_nested_test: ok\n");
  return 0;
}
