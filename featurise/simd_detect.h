// Shared runtime x86 SIMD feature detection and 8-bit lane compaction LUTs for featurise/ headers.
// The LUTs have one definition across host and CUDA translation units.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#undef LF_SIMD_X86_AVX2_CAPABLE
#if defined(__CUDACC__) || !defined(__x86_64__)
#  define LF_SIMD_X86_AVX2_CAPABLE 0
#elif (defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10)
#  define LF_SIMD_X86_AVX2_CAPABLE 1
#else
#  define LF_SIMD_X86_AVX2_CAPABLE 0
#endif

#undef LF_SIMD_X86_AVX512_CAPABLE
#if !LF_SIMD_X86_AVX2_CAPABLE
#  define LF_SIMD_X86_AVX512_CAPABLE 0
#elif (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10)
#  define LF_SIMD_X86_AVX512_CAPABLE 1
#else
#  define LF_SIMD_X86_AVX512_CAPABLE 0
#endif

namespace lf {
namespace detail {

#if LF_SIMD_X86_AVX2_CAPABLE
// All host wrappers name these same functions, including with -mavx2. These
// calls run after runtime startup, when the CPU feature bits are available.
inline bool hasSse42() noexcept {
  return __builtin_cpu_supports("sse4.2") != 0;
}
inline bool hasAvx2() noexcept {
  return __builtin_cpu_supports("avx2") != 0;
}
inline bool hasAvx2Popcnt() noexcept {
  return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("popcnt") != 0;
}
#else
// No SIMD wrappers are enabled here. Keep the false stubs local so an nvcc
// object cannot supply a different definition of the host predicates.
static constexpr bool hasSse42() noexcept { return false; }
static constexpr bool hasAvx2() noexcept { return false; }
static constexpr bool hasAvx2Popcnt() noexcept { return false; }
#endif

#if LF_SIMD_X86_AVX512_CAPABLE
inline bool hasAvx512F() noexcept {
  return __builtin_cpu_supports("avx512f") != 0;
}
inline bool hasAvx512Bw() noexcept {
  return __builtin_cpu_supports("avx512f") != 0 &&
         __builtin_cpu_supports("avx512bw") != 0 &&
         __builtin_cpu_supports("popcnt") != 0;
}
inline bool hasAvx512BwVl() noexcept {
  return __builtin_cpu_supports("avx512f") != 0 &&
         __builtin_cpu_supports("avx512bw") != 0 &&
         __builtin_cpu_supports("avx512vl") != 0;
}
inline bool hasAvx512BwVlPopcnt() noexcept {
  return __builtin_cpu_supports("avx512f") != 0 &&
         __builtin_cpu_supports("avx512bw") != 0 &&
         __builtin_cpu_supports("avx512vl") != 0 &&
         __builtin_cpu_supports("popcnt") != 0;
}
inline bool hasAvx512Vbmi2() noexcept {
  return __builtin_cpu_supports("avx512f") != 0 &&
         __builtin_cpu_supports("avx512bw") != 0 &&
         __builtin_cpu_supports("avx512vbmi") != 0 &&
         __builtin_cpu_supports("avx512vbmi2") != 0 &&
         __builtin_cpu_supports("popcnt") != 0;
}
#else
static constexpr bool hasAvx512F() noexcept { return false; }
static constexpr bool hasAvx512Bw() noexcept { return false; }
static constexpr bool hasAvx512BwVl() noexcept { return false; }
static constexpr bool hasAvx512BwVlPopcnt() noexcept { return false; }
static constexpr bool hasAvx512Vbmi2() noexcept { return false; }
#endif

// For each 8-bit bitmask m, lane k holds the 0-based index of the k-th set bit in m,
// and upper lanes k >= popcount(m) hold 0x80 (PSHUFB zeroing sentinel).
inline constexpr std::array<uint64_t, 256> makeCompact8Lut() noexcept {
  std::array<uint64_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint64_t word = 0x8080808080808080ULL;
    int out = 0;
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) {
        word = (word & ~(0xFFULL << (out * 8))) | ((uint64_t)b << (out * 8));
        ++out;
      }
    }
    t[(size_t)m] = word;
  }
  return t;
}

inline constexpr std::array<uint8_t, 256> makePopcnt8Lut() noexcept {
  std::array<uint8_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint8_t c = 0;
    for (int b = 0; b < 8; ++b) c += (uint8_t)((m >> b) & 1);
    t[(size_t)m] = c;
  }
  return t;
}

alignas(64) inline constexpr std::array<uint64_t, 256> COMPACT8_LUT = makeCompact8Lut();
alignas(64) inline constexpr std::array<uint8_t, 256> POPCNT8_LUT = makePopcnt8Lut();

}  // namespace detail
}  // namespace lf
