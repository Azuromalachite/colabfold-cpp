// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/featurise_accum_prof_overflow_test.cpp -o /tmp/featurise_accum_prof_overflow_test && /tmp/featurise_accum_prof_overflow_test
#include "featurise.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static void runChunkedOverflowCheck(bool useAvx2) {
  constexpr int kTileW = 64;
  constexpr int kChunkRows = 250000;   // < 0x400000 so per-call rowsSinceFlush never triggers mid-call
  constexpr int kChunks = 68;          // 68 * 250,000 = 17,000,000 rows; 255 * 17e6 = 4,335,000,000 > UINT32_MAX
  std::vector<int8_t> msa((size_t)kChunkRows * kTileW, 0);
  std::vector<uint8_t> del((size_t)kChunkRows * kTileW, 255);
  for (int r = 0; r < kChunkRows; ++r) {
    for (int k = 0; k < kTileW; ++k) {
      msa[(size_t)r * kTileW + (size_t)k] = (int8_t)((r + k) % 21);
    }
  }

  uint32_t colCnt[kTileW][32] = {};
  uint32_t delInt[kTileW] = {};
  double delSum[kTileW] = {};

  for (int c = 0; c < kChunks; ++c) {
    lf::detail::accumProfBlockDual(msa.data(), del.data(), kTileW, kChunkRows, kTileW,
                                   colCnt, delInt, delSum, useAvx2);
  }

  const double expectedDel = 255.0 * (double)kChunkRows * (double)kChunks;
  for (int k = 0; k < kTileW; ++k) {
    const double totalDel = delSum[k] + (double)delInt[k];
    assert(totalDel == expectedDel);
    assert(delInt[k] == 0);
    uint64_t totalRes = 0;
    for (int q = 0; q < 21; ++q) totalRes += colCnt[k][q];
    assert(totalRes == (uint64_t)kChunkRows * (uint64_t)kChunks);
  }
}

int main() {
  runChunkedOverflowCheck(false);
  runChunkedOverflowCheck(true);
  std::printf("featurise_accum_prof_overflow_test: ok\n");
  return 0;
}
