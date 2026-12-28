// Shared runtime AVX2 feature detection and 8-bit lane compaction LUTs for featurise/ headers.
// Flag-invariant COMPACT8_LUT and POPCNT8_LUT have external inline constexpr linkage so every
// TU shares a single 64-byte-aligned .rodata copy; hasAvx2() has internal linkage (static inline)
// so TUs compiled with different flags (e.g., -mavx2 host vs -D__CUDACC__ peer vs -mno-avx2)
// resolve their own mode-specific predicate with zero ODR collision regardless of link order.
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

namespace lf {
namespace detail {

// Canonical per-TU runtime AVX2 predicate (internal linkage to avoid mixed-flag ODR conflicts):
//  - Compile-time false under __CUDACC__, non-x86_64, or unsupported compilers.
//  - Compile-time true when built with -mavx2 / -march=native (zero runtime overhead).
//  - Thread-safe C++17 magic-static CPUID check on portable x86-64 builds.
static inline bool hasAvx2() noexcept {
#if !LF_SIMD_X86_AVX2_CAPABLE
  return false;
#elif defined(__AVX2__)
  return true;
#else
  static const bool supported = []() noexcept -> bool {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
#endif
}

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
