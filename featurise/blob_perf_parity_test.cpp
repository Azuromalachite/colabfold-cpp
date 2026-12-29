// Standalone bit-exact parity and paired ABBA benchmark for featurise/blob.h.
// Compile with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise -I. featurise/blob_perf_parity_test.cpp
#include "blob.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint32_t floatBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return u;
}

uint32_t refHalfBits(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
  const uint32_t man = (uint32_t)(h & 0x3ffu);
  const float sub = (float)man * 0x1p-24f;
  uint32_t subBits = 0;
  std::memcpy(&subBits, &sub, 4);
  const uint32_t normal = ((exp == 0x1fu ? 0xffu : exp + 112u) << 23) | (man << 13);
  return sign | (exp ? normal : subBits);
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

void testHalfToFloatExhaustive() {
  // Check ALL 65,536 IEEE-754 float16 bit patterns (normals, subnormals, +-0, +-Inf, all NaN payloads).
  std::string allPayload(65536 * 2, '\0');
  for (uint32_t i = 0; i < 65536; ++i) {
    const uint16_t h = (uint16_t)i;
    const uint32_t got = floatBits(lf::halfToFloat(h));
    const uint32_t exp = refHalfBits(h);
    require(got == exp, "halfToFloat exact 32-bit parity");
    std::memcpy(&allPayload[i * 2], &h, 2);
  }
  const auto decoded = lf::blobFloats({"s", "all", "float16", {65536}, allPayload.size()}, allPayload, "all.bin.zst");
  require(decoded.size() == 65536, "blobFloats all size");
  for (uint32_t i = 0; i < 65536; ++i) {
    require(floatBits(decoded[i]) == refHalfBits((uint16_t)i), "blobFloats float16 exact 32-bit parity");
  }

  // Test tail lengths around 4-wide loop boundary.
  for (size_t n : {0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 7UL, 8UL, 9UL, 15UL}) {
    std::string p(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) {
      const uint16_t h = (uint16_t)((i * 4099u) & 0xffffu);
      std::memcpy(&p[i * 2], &h, 2);
    }
    const auto v = lf::blobFloats({"s", "tail", "float16", {(int32_t)n}, n * 2}, p, "t.bin.zst");
    require(v.size() == n, "tail size");
    for (size_t i = 0; i < n; ++i) {
      uint16_t h = 0;
      std::memcpy(&h, &p[i * 2], 2);
      require(floatBits(v[i]) == refHalfBits(h), "tail exact parity");
    }
  }
}

void testErrorsAndFloat32() {
  auto expectThrow = [](const lf::BlobRecord& r, const std::string& p, const char* needle) {
    try {
      (void)lf::blobFloats(r, p, "e.bin.zst");
    } catch (const std::runtime_error& e) {
      require(std::string(e.what()).find(needle) != std::string::npos, needle);
      return;
    }
    require(false, "expected throw");
  };
  expectThrow({"l", "w", "float32", {1}, 5}, std::string(5, 'a'), "unaligned");
  expectThrow({"l", "w", "float16", {1}, 3}, std::string(3, 'a'), "odd");
  expectThrow({"l", "w", "float32", {4}, 16}, std::string(4, 'a'), "mismatch");
  expectThrow({"l", "w", "int8", {4}, 4}, std::string(4, 'a'), "not float32 or float16");

  std::string f32(4 * 17, '\0');
  for (int i = 0; i < 17; ++i) {
    float x = (float)i * 0.25f - 2.0f;
    std::memcpy(&f32[(size_t)i * 4], &x, 4);
  }
  const auto out = lf::blobFloats({"l", "f32", "float32", {17}, f32.size()}, f32, "f.bin.zst");
  require(out.size() == 17, "float32 size");
  require(std::memcmp(out.data(), f32.data(), f32.size()) == 0, "float32 exact bits");
}

void runBench() {
  std::mt19937_64 rng(55);
  const size_t N = 4 * 1024 * 1024;  // 4M float16 elements (8 MB)
  std::string normalF16(N * 2, '\0');
  std::string mixedF16(N * 2, '\0');
  for (size_t i = 0; i < N; ++i) {
    // Realistic weight distribution: mostly normals (exp in 1..25), ~2% zeros/subnormals.
    uint16_t h;
    if ((rng() & 63) == 0) h = (uint16_t)(rng() & 0x83ffu);  // zero or subnormal
    else h = (uint16_t)(((rng() & 1) << 15) | ((1u + (rng() % 24u)) << 10) | (rng() & 0x3ffu));
    std::memcpy(&mixedF16[i * 2], &h, 2);
    uint16_t hn = (uint16_t)(((rng() & 1) << 15) | ((1u + (rng() % 24u)) << 10) | (rng() & 0x3ffu));
    std::memcpy(&normalF16[i * 2], &hn, 2);
  }
  const lf::BlobRecord rn{"scope", "norm", "float16", {(int32_t)N}, normalF16.size()};
  const lf::BlobRecord rm{"scope", "mix", "float16", {(int32_t)N}, mixedF16.size()};

  auto bench = [](const char* name, int reps, uint64_t hash, auto&& fn) {
    fn();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = Clock::now();
      fn();
      auto t1 = Clock::now();
      t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("BENCH %-28s median=%.4f ms hash=%016llx\n",
                name, t[reps / 2], (unsigned long long)hash);
  };

  {
    const auto v = lf::blobFloats(rn, normalF16, "n.bin.zst");
    bench("blobFloats_f16_norm_4M", 11, fnv1a(14695981039346656037ULL, v.data(), v.size() * 4), [&] {
      volatile float s = lf::blobFloats(rn, normalF16, "n.bin.zst")[0];
      (void)s;
    });
  }
  {
    const auto v = lf::blobFloats(rm, mixedF16, "m.bin.zst");
    bench("blobFloats_f16_mixed_4M", 11, fnv1a(14695981039346656037ULL, v.data(), v.size() * 4), [&] {
      volatile float s = lf::blobFloats(rm, mixedF16, "m.bin.zst")[0];
      (void)s;
    });
  }
  {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < 65536; ++i) {
      uint32_t b = floatBits(lf::halfToFloat((uint16_t)i));
      h = fnv1a(h, &b, 4);
    }
    bench("halfToFloat_all65k_x64", 15, h, [&] {
      uint32_t acc = 0;
      for (int rep = 0; rep < 64; ++rep) {
        for (uint32_t i = 0; i < 65536; ++i) acc ^= floatBits(lf::halfToFloat((uint16_t)i));
      }
      volatile uint32_t sink = acc; (void)sink;
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testHalfToFloatExhaustive();
  testErrorsAndFloat32();
  std::printf("blob_perf_parity_test: ok\n");
  return 0;
}
