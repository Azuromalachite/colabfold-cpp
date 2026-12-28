// Focused unit, ODR, concurrency, alignment, and PSHUFB parity test for featurise/simd_detect.h
// and all consolidated AVX2 detector wrappers / COMPACT8_LUT / POPCNT8_LUT aliases.
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/simd_detect_test.cpp -o /tmp/simd_detect_test && /tmp/simd_detect_test
//   g++ -std=c++17 -O2 -ffp-contract=off -mavx2 -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/simd_detect_test.cpp -o /tmp/simd_detect_test_avx2 && /tmp/simd_detect_test_avx2
//   g++ -std=c++17 -O2 -ffp-contract=off -mno-avx2 -Wall -Wextra -D_USE_MATH_DEFINES -pthread -I. featurise/simd_detect_test.cpp -o /tmp/simd_detect_test_noavx2 && /tmp/simd_detect_test_noavx2
// To exercise the two-object checks, build this file twice. Define
// LF_SIMD_DETECT_TEST_PEER_IMPL for the second object (a host build with
// different AVX2 flags, or an nvcc build for the disabled stub) and
// LF_SIMD_DETECT_TEST_ODR_PEER for the object with main.
#include "featurise/simd_detect.h"

using Avx2Query = bool (*)() noexcept;
#ifdef LF_SIMD_DETECT_TEST_PEER_IMPL
const void* peerCompact8LutAddr() noexcept { return &lf::detail::COMPACT8_LUT; }
const void* peerPopcnt8LutAddr() noexcept { return &lf::detail::POPCNT8_LUT; }
bool peerHasAvx2() noexcept { return lf::detail::hasAvx2(); }
bool peerCapable() noexcept { return LF_SIMD_X86_AVX2_CAPABLE != 0; }
Avx2Query peerQuery() noexcept { return &lf::detail::hasAvx2; }
#else

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "featurise/af2_export.h"
#include "featurise/af3_export.h"
#include "featurise/af3_extras.h"
#include "featurise/ccd.h"
#include "featurise/chai_msa.h"
#include "featurise/chai_pool.h"
#include "featurise/chem.h"
#include "featurise/entries.h"
#include "featurise/json.h"
#include "featurise/msa.h"
#include "featurise/msa_draw.h"
#include "featurise/protenix_pool.h"
#include "featurise/ptm.h"
#include "featurise/rf3_pool.h"
#include "featurise/species_pairing.h"
#include "featurise/templates.h"

#if LF_SIMD_X86_AVX2_CAPABLE
#include <immintrin.h>
#endif

static_assert(lf::detail::COMPACT8_LUT.size() == 256, "COMPACT8_LUT must have 256 entries");
static_assert(sizeof(lf::detail::COMPACT8_LUT) == 2048, "COMPACT8_LUT must be 2048 bytes");
static_assert(lf::detail::POPCNT8_LUT.size() == 256, "POPCNT8_LUT must have 256 entries");
static_assert(sizeof(lf::detail::POPCNT8_LUT) == 256, "POPCNT8_LUT must be 256 bytes");
static_assert(alignof(decltype(lf::detail::COMPACT8_LUT)) >= 8, "COMPACT8_LUT element alignment");
static_assert(lf::detail::COMPACT8_LUT[0] == 0x8080808080808080ULL, "mask 0 must zero all 8 lanes");
static_assert(lf::detail::COMPACT8_LUT[0xFF] == 0x0706050403020100ULL, "mask 0xFF must be identity");
static_assert(lf::detail::POPCNT8_LUT[0] == 0 && lf::detail::POPCNT8_LUT[0xFF] == 8, "POPCNT8_LUT endpoints");
static_assert(lf::chai_detail::CHAI_COMPACT8_LUT[0x55] == lf::detail::COMPACT8_LUT[0x55], "CHAI constexpr parity");
static_assert(lf::pairing::detail::COMPACT8_LUT[0xAA] == lf::detail::COMPACT8_LUT[0xAA], "pairing constexpr parity");
#if defined(__CUDACC__) || !defined(__x86_64__)
static_assert(LF_SIMD_X86_AVX2_CAPABLE == 0, "AVX2 must be disabled under __CUDACC__ or non-x86_64");
#endif

namespace {

int gChecks = 0;

void check(bool cond, const char* msg) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

#if LF_SIMD_X86_AVX2_CAPABLE
__attribute__((target("avx2")))
uint64_t compact8Avx2(uint64_t inputBytes, uint8_t mask) noexcept {
  const __m128i vIn = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&inputBytes));
  const __m128i vShuf = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&lf::detail::COMPACT8_LUT[mask]));
  const __m128i vOut = _mm_shuffle_epi8(vIn, vShuf);
  uint64_t out = 0;
  _mm_storel_epi64(reinterpret_cast<__m128i*>(&out), vOut);
  return out;
}
#endif

void testLutValuesAndAlignment() {
  const uintptr_t addrCompact = reinterpret_cast<uintptr_t>(&lf::detail::COMPACT8_LUT);
  const uintptr_t addrPopcnt = reinterpret_cast<uintptr_t>(&lf::detail::POPCNT8_LUT);
  check((addrCompact % 64u) == 0u, "COMPACT8_LUT must be 64-byte aligned");
  check((addrPopcnt % 64u) == 0u, "POPCNT8_LUT must be 64-byte aligned");

  // Zero-copy address identity across all namespace aliases.
  const void* const pCompact = &lf::detail::COMPACT8_LUT;
  const void* const pChaiCompact = &lf::chai_detail::CHAI_COMPACT8_LUT;
  const void* const pPairCompact = &lf::pairing::detail::COMPACT8_LUT;
  const void* const pPopcnt = &lf::detail::POPCNT8_LUT;
  const void* const pChaiPopcnt = &lf::chai_detail::CHAI_POPCNT8_LUT;
  const void* const pPairPopcnt = &lf::pairing::detail::POPCNT8_LUT;
  check(pChaiCompact == pCompact, "CHAI_COMPACT8_LUT must alias canonical COMPACT8_LUT");
  check(pPairCompact == pCompact, "pairing COMPACT8_LUT must alias canonical COMPACT8_LUT");
  check(pChaiPopcnt == pPopcnt, "CHAI_POPCNT8_LUT must alias canonical POPCNT8_LUT");
  check(pPairPopcnt == pPopcnt, "pairing POPCNT8_LUT must alias canonical POPCNT8_LUT");

  // Exhaustive 256-mask scalar verification.
  for (int m = 0; m < 256; ++m) {
    uint8_t expectedCnt = 0;
    uint8_t expectedBytes[8] = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) {
        expectedBytes[expectedCnt++] = static_cast<uint8_t>(b);
      }
    }
    check(lf::detail::POPCNT8_LUT[static_cast<size_t>(m)] == expectedCnt, "POPCNT8_LUT exact count");
    uint64_t expectedWord = 0;
    for (unsigned b = 0; b < 8; ++b)
      expectedWord |= static_cast<uint64_t>(expectedBytes[b]) << (8 * b);
    check(lf::detail::COMPACT8_LUT[static_cast<size_t>(m)] == expectedWord, "COMPACT8_LUT exact bytes");
  }

  // Scalar vs AVX2 PSHUFB lane compaction parity across all 256 masks.
#if LF_SIMD_X86_AVX2_CAPABLE
  if (lf::detail::hasAvx2()) {
    const uint8_t sample[8] = {0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87};
    uint64_t sampleWord = 0;
    std::memcpy(&sampleWord, sample, sizeof(sampleWord));
    for (int m = 0; m < 256; ++m) {
      uint8_t refOut[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      int outIdx = 0;
      for (int b = 0; b < 8; ++b) {
        if ((m >> b) & 1) refOut[outIdx++] = sample[b];
      }
      uint64_t refWord = 0;
      std::memcpy(&refWord, refOut, sizeof(refWord));
      const uint64_t gotWord = compact8Avx2(sampleWord, static_cast<uint8_t>(m));
      check(gotWord == refWord, "PSHUFB COMPACT8_LUT parity against scalar");
      check(outIdx == static_cast<int>(lf::detail::POPCNT8_LUT[static_cast<size_t>(m)]),
            "PSHUFB output length matches POPCNT8_LUT");
    }
  }
#endif
}

void testAllWrapperParity() {
  const bool expected = lf::detail::hasAvx2();
#if !LF_SIMD_X86_AVX2_CAPABLE
  check(!expected, "hasAvx2() must be false when LF_SIMD_X86_AVX2_CAPABLE == 0");
#else
  check(expected == (__builtin_cpu_supports("avx2") != 0), "runtime AVX2 feature bit");
#endif

#if LF_AF2_X86_AVX2
  check(lf::af2_detail::af2HasAvx2() == expected, "af2HasAvx2 parity");
#endif
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
  check(lf::af3_export_detail::hasAvx2() == expected, "af3_export_detail::hasAvx2 parity");
#endif
#if LF_AF3_EXTRAS_X86_AVX2 && !defined(__CUDACC__)
  check(lf::extras_detail::extrasHasAvx2() == expected, "extrasHasAvx2 parity");
#endif
#if LF_CCD_AVX2
  check(lf::detail::ccdHasAvx2() == expected, "ccdHasAvx2 parity when enabled");
#else
  check(!lf::detail::ccdHasAvx2(), "ccdHasAvx2 false when LF_CCD_AVX2 == 0");
#endif
#if LF_CHAI_X86_AVX2
  check(lf::chai_detail::chaiHasAvx2() == expected, "chaiHasAvx2 parity");
#endif
#if LF_CHEM_X86_AVX2
  check(lf::chem::detail::chemHasAvx2() == expected, "chemHasAvx2 parity");
#endif
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
  check(lf::entries_detail::entriesHasAvx2() == expected, "entriesHasAvx2 parity");
#endif
#if LF_MSA_X86_AVX2
  check(lf::detail::msaHasAvx2() == expected, "msaHasAvx2 parity");
#endif
#if LF_MSA_DRAW_X86_AVX2
  check(lf::msa_draw_detail::hasAvx2() == expected, "msa_draw_detail::hasAvx2 parity");
#endif
#if LF_PROTENIX_X86_AVX2
  check(lf::detail::pxHasAvx2() == expected, "pxHasAvx2 parity");
#endif
#if LF_PTM_X86_AVX2 && !defined(__CUDACC__)
  check(ptm::detail::hasAvx2() == expected, "ptm::detail::hasAvx2 parity");
#endif
#if LF_RF3_X86_AVX2
  check(lf::rf3_detail::rf3HasAvx2() == expected, "rf3HasAvx2 parity");
#endif
#if LF_PAIRING_X86_AVX2
  check(lf::pairing::detail::pairingHasAvx2() == expected, "pairingHasAvx2 parity");
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  check(lf::templatesHasAvx2() == expected, "templatesHasAvx2 parity");
#endif

  // Exercise JsonReader::jsonHasAvx2() indirectly via scanPlainString + JSON unescape (>64B).
  const std::string plain(128, 'A');
  check(lf::JsonReader::scanPlainString(plain.data(), 0, plain.size()) == plain.size(),
        "JsonReader::scanPlainString plain 128B");
  const std::string escaped = "\"" + std::string(40, 'x') + "\\n" + std::string(40, 'y') + "\"";
  const lf::Json parsed = lf::parseJson(escaped);
  check(parsed.isString() && parsed.s == std::string(40, 'x') + "\n" + std::string(40, 'y'),
        "JsonReader::unescapeStringAvx2 parity");
}

void testConcurrentDetection() {
  constexpr int kThreads = 8;
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::array<int, kThreads> results{};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      ready.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) {}
      bool acc = lf::detail::hasAvx2();
      for (int i = 0; i < 10000; ++i) {
        if (lf::detail::hasAvx2() != acc) {
          results[static_cast<size_t>(t)] = -1;
          return;
        }
#if LF_MSA_X86_AVX2
        if (lf::detail::msaHasAvx2() != acc) {
          results[static_cast<size_t>(t)] = -2;
          return;
        }
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
        if (lf::templatesHasAvx2() != acc) {
          results[static_cast<size_t>(t)] = -3;
          return;
        }
#endif
      }
      results[static_cast<size_t>(t)] = acc ? 1 : 0;
    });
  }
  while (ready.load(std::memory_order_acquire) < kThreads) {}
  go.store(true, std::memory_order_release);
  for (auto& th : threads) th.join();
  const int expected = lf::detail::hasAvx2() ? 1 : 0;
  for (int t = 0; t < kThreads; ++t) {
    check(results[static_cast<size_t>(t)] == expected, "concurrent hasAvx2 consistency");
  }
}

}  // namespace

#ifdef LF_SIMD_DETECT_TEST_ODR_PEER
extern const void* peerCompact8LutAddr() noexcept;
extern const void* peerPopcnt8LutAddr() noexcept;
extern bool peerHasAvx2() noexcept;
extern bool peerCapable() noexcept;
extern Avx2Query peerQuery() noexcept;
#endif

int main() {
  testConcurrentDetection();
  testLutValuesAndAlignment();
  testAllWrapperParity();
#ifdef LF_SIMD_DETECT_TEST_ODR_PEER
  check(peerCompact8LutAddr() == static_cast<const void*>(&lf::detail::COMPACT8_LUT),
        "2-TU ODR identity for COMPACT8_LUT");
  check(peerPopcnt8LutAddr() == static_cast<const void*>(&lf::detail::POPCNT8_LUT),
        "2-TU ODR identity for POPCNT8_LUT");
  const auto query = peerQuery();
  check(peerHasAvx2() == query(), "peer calls agree with its function pointer");
  if (!peerCapable()) {
    check(!query(), "disabled peer must always report false");
  } else if (LF_SIMD_X86_AVX2_CAPABLE) {
    check(query == &lf::detail::hasAvx2, "host objects share one query");
    check(query() == lf::detail::hasAvx2(), "host detection agrees");
  }
#endif
  std::printf("PASS: simd_detect_test (%d checks, capable=%d, avx2=%d)\n",
              gChecks, LF_SIMD_X86_AVX2_CAPABLE, lf::detail::hasAvx2() ? 1 : 0);
  return 0;
}
#endif  // LF_SIMD_DETECT_TEST_PEER_IMPL
