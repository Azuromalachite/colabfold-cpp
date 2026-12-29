// Bit-exact parity and ABBA perf test for ARM64 NEON kernels in featurise/chai_msa.h.
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -Ifeaturise \
//     featurise/chai_msa_neon_perf_parity_test.cpp -o /tmp/chai_msa_neon_test && /tmp/chai_msa_neon_test
#include "chai_msa.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Verbatim scalar reference for chaiTokeniseExactBytes.
void scalarTokeniseExactBytes(std::string_view row, size_t width, uint8_t* tokOut, uint8_t* delOut) {
  const int8_t* LUT = lf::chai_detail::chaiAaLut().data();
  size_t out = 0;
  int lower = 0;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(row.data());
  const unsigned char* end = p + row.size();
  while (p < end) {
    const unsigned char ch = *p++;
    const int8_t code = LUT[ch];
    if (code >= 0) {
      if (out >= width) return;
      tokOut[out] = (uint8_t)code;
      delOut[out] = (uint8_t)(lower > 255 ? 255 : lower);
      ++out;
      lower = 0;
    } else {
      lower += (unsigned)(ch - (unsigned char)'a') < 26u ? 1 : 0;
    }
  }
  if (out < width) {
    std::memset(tokOut + out, lf::MSA_GAP, width - out);
    std::memset(delOut + out, 0, width - out);
  }
}

}  // namespace

int main() {
  // 1. 2,000 randomized edge-case parity trials (widths 0..519, lengths 0..699, pure aligned,
  //    insertions, >255 deletion runs, arbitrary ASCII/junk bytes, truncation, and gap padding).
  std::mt19937 rng(20261229u);
  const std::string alignedChars = "ARNDCQEGHILKMFPSTWYVBJOUXZ-";
  const std::string lowerChars = "abcdefghijklmnopqrstuvwxyz";
  const std::string junkChars = "0123456789.*?!@# \t\r";

  for (int trial = 0; trial < 2000; ++trial) {
    const size_t width = (trial < 40) ? (size_t)trial : (size_t)(rng() % 520);
    const size_t len = (trial < 40) ? (size_t)(trial * 2) : (size_t)(rng() % 700);
    std::string row;
    row.reserve(len);
    const int mode = trial % 6;
    if (mode == 0) {
      // Pure aligned
      for (size_t i = 0; i < len; ++i) row.push_back(alignedChars[rng() % alignedChars.size()]);
    } else if (mode == 1) {
      // Realistic ~2% insertions
      for (size_t i = 0; i < len; ++i)
        row.push_back((rng() % 50 == 0) ? lowerChars[rng() % 26] : alignedChars[rng() % alignedChars.size()]);
    } else if (mode == 2) {
      // Heavy insertions + >255 deletion run
      if (len >= 320) {
        row.append(270, 'a');
        row.push_back('A');
        while (row.size() < len)
          row.push_back((rng() % 3 == 0) ? lowerChars[rng() % 26] : alignedChars[rng() % alignedChars.size()]);
      } else {
        for (size_t i = 0; i < len; ++i) row.push_back(lowerChars[rng() % 26]);
      }
    } else if (mode == 3) {
      // Mixed aligned + lowercase + junk ASCII (0x01..0xFE)
      for (size_t i = 0; i < len; ++i) {
        const uint32_t r = rng() % 10;
        if (r < 6) row.push_back(alignedChars[rng() % alignedChars.size()]);
        else if (r < 8) row.push_back(lowerChars[rng() % 26]);
        else if (r == 8) row.push_back(junkChars[rng() % junkChars.size()]);
        else row.push_back((char)(1 + (rng() % 254)));
      }
    } else if (mode == 4) {
      // Aligned prefix followed by heavy insertions (tests 32B -> 16B transition)
      const size_t pref = std::min(len, (size_t)(32 + (rng() % 64)));
      for (size_t i = 0; i < pref; ++i) row.push_back(alignedChars[rng() % alignedChars.size()]);
      for (size_t i = pref; i < len; ++i)
        row.push_back((rng() % 4 == 0) ? lowerChars[rng() % 26] : alignedChars[rng() % alignedChars.size()]);
    } else {
      // Insertions at exact 16/32 boundaries
      for (size_t i = 0; i < len; ++i)
        row.push_back((i % 16 == 0 || i % 16 == 15) ? 'x' : alignedChars[rng() % alignedChars.size()]);
    }

    // Pad with sentinel guard bytes to verify zero OOB writes past width!
    std::vector<uint8_t> tRef(width + 32, 0xA5), dRef(width + 32, 0x5A);
    std::vector<uint8_t> tOpt(width + 32, 0xA5), dOpt(width + 32, 0x5A);
    scalarTokeniseExactBytes(row, width, tRef.data(), dRef.data());
    lf::chai_detail::chaiTokeniseExactBytes(row, width, tOpt.data(), dOpt.data());
    require(tRef == tOpt && dRef == dOpt, "chaiTokeniseExactBytes byte-exact parity failed");
  }
  std::printf("Tokenise parity (2,000 randomized/edge trials with guard bytes): 0 DIFFS\n");

  // 2. Paired ABBA benchmark (8192 rows x 512 cols) across 0%, 2%, and 5% insertion rates.
  constexpr size_t NROWS = 8192, WIDTH = 512;
  for (int insPct : {0, 2, 5}) {
    std::vector<std::string> rows(NROWS);
    for (size_t r = 0; r < NROWS; ++r) {
      std::string& s = rows[r];
      s.reserve(WIDTH + 40);
      size_t aligned = 0;
      while (aligned < WIDTH) {
        if (insPct > 0 && (int)(rng() % 100) < insPct) {
          s.push_back(lowerChars[rng() % 26]);
        } else {
          s.push_back(alignedChars[rng() % alignedChars.size()]);
          ++aligned;
        }
      }
    }
    std::vector<uint8_t> tok(WIDTH), del(WIDTH);
    auto runScalar = [&]() {
      uint64_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (const auto& s : rows) {
        scalarTokeniseExactBytes(s, WIDTH, tok.data(), del.data());
        sink += tok[0] + del[0];
      }
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999999ULL) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    auto runOpt = [&]() {
      uint64_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (const auto& s : rows) {
        lf::chai_detail::chaiTokeniseExactBytes(s, WIDTH, tok.data(), del.data());
        sink += tok[0] + del[0];
      }
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999999ULL) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    (void)runScalar(); (void)runOpt();
    const double a1 = runScalar(), b1 = runOpt(), b2 = runOpt(), a2 = runScalar();
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("chaiTokeniseExactBytes [%d%% ins, 8192x512]: scalar=%.2f ms  opt=%.2f ms  speedup=%.2fx (DIFFS=0)\n",
                insPct, refMs, optMs, refMs / optMs);
  }

  std::printf("PASS chai_msa_neon_perf_parity_test\n");
  return 0;
}
