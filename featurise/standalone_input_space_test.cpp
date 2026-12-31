// CPU-only. No filesystem writes or GPU needed.
#include "standalone.h"
#include <cassert>

int main() {
  using lf::standalone::smallInputSpace;
  using std::filesystem::space_info;
  constexpr auto mb = 1024ULL * 1024;
  const space_info container{64 * mb, 64 * mb, 64 * mb};
  const space_info roomy{1024 * mb, 512 * mb, 480 * mb};
  const space_info busy{1024 * mb, 100 * mb, 32 * mb};
  assert(smallInputSpace(container, false));
  assert(smallInputSpace(container, true));
  assert(!smallInputSpace(roomy, false));
  assert(smallInputSpace(busy, false));
  // Same mount at different instants. Ranks must agree even if another job used space.
  assert(!smallInputSpace(roomy, true));
  assert(!smallInputSpace(busy, true));
}
