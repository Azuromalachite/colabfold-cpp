// The sampling flags every native port reads the same way: --samples=N, --seed=N and --seeds=a,b,c.
//
// Strict, so a typo is refused rather than folded under another value: decimal digits only (no sign, no whitespace, no
// hex), the whole string, in range. --samples is a positive int; --seed an unsigned 64-bit integer; --seeds a
// comma-separated list of them with no empty item. Each prints its one refusal sentence and returns false - the caller
// exits 1 (or fails the job). Before this, `--seeds=2,,3` folded seed 0 too and `--seed=7x` folded seed 7
// (colabfold-cuda #95, where af3.cu had these as statics).
#pragma once
#include <cerrno>
#include <cfenv>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace lf {

namespace detail {

// Parse strict decimal unsigned uint64 starting at s; stops at first non-digit.
inline bool parseU64Prefix(const char* s, uint64_t& out, const char*& endOut) noexcept {
  if (!s || s[0] < '0' || s[0] > '9') return false;
  uint64_t v = 0;
  const char* p = s;
  constexpr uint64_t kMaxDiv10 = UINT64_MAX / 10ULL;
  constexpr uint64_t kMaxMod10 = UINT64_MAX % 10ULL;
  for (;;) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c < '0' || c > '9') break;
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (v > kMaxDiv10 || (v == kMaxDiv10 && d > kMaxMod10)) return false;
    v = v * 10ULL + d;
    ++p;
  }
  out = v;
  endOut = p;
  return true;
}

inline bool parseUnsignedIntSpan(const char* arg, size_t len, int& value, int least, int most) noexcept {
  if (!arg || len == 0 || most < 0 || least > most || arg[0] < '0' || arg[0] > '9') return false;
  const uint64_t hi = static_cast<uint64_t>(most);
  uint64_t v = 0;
  for (size_t i = 0; i < len; ++i) {
    const unsigned char c = static_cast<unsigned char>(arg[i]);
    if (c < '0' || c > '9') return false;
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (d > hi || v > (hi - d) / 10ULL) return false;
    v = v * 10ULL + d;
  }
  if (static_cast<int>(v) < least) return false;
  value = static_cast<int>(v);
  return true;
}

inline bool parseUnsignedInt(const char* arg, size_t len, int& value, int least, int most) {
  return parseUnsignedIntSpan(arg, len, value, least, most);
}

inline bool parseNonNegativeDouble(const char* arg, size_t len, double& value, double least, bool inclusive) {
  if (!arg || len == 0 || !((arg[0] >= '0' && arg[0] <= '9') || arg[0] == '.')) return false;

  // Validate syntax in one pass and capture Clinger fast-path components (exact IEEE-754 rounding).
  size_t i = 0;
  uint64_t mant = 0;
  bool anyDigit = false;
  bool clingerOk = true;
  size_t fracDigits = 0;
  constexpr uint64_t kMaxExactMant = (1ULL << 53) - 1ULL;  // 9007199254740991
  while (i < len) {
    const unsigned char c = static_cast<unsigned char>(arg[i]);
    if (c < '0' || c > '9') break;
    anyDigit = true;
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (clingerOk) {
      if (mant > (kMaxExactMant - d) / 10ULL) clingerOk = false;
      else mant = mant * 10ULL + d;
    }
    ++i;
  }
  if (i < len && arg[i] == '.') {
    ++i;
    while (i < len) {
      const unsigned char c = static_cast<unsigned char>(arg[i]);
      if (c < '0' || c > '9') break;
      anyDigit = true;
      const uint64_t d = static_cast<uint64_t>(c - '0');
      if (clingerOk) {
        if (mant > (kMaxExactMant - d) / 10ULL) clingerOk = false;
        else { mant = mant * 10ULL + d; ++fracDigits; }
      }
      ++i;
    }
  }
  if (!anyDigit) return false;

  int exp10 = 0;
  if (i < len && (arg[i] == 'e' || arg[i] == 'E')) {
    ++i;
    bool negExp = false;
    if (i < len && (arg[i] == '+' || arg[i] == '-')) {
      negExp = (arg[i] == '-');
      ++i;
    }
    if (i >= len || arg[i] < '0' || arg[i] > '9') return false;
    int eVal = 0;
    while (i < len) {
      const unsigned char c = static_cast<unsigned char>(arg[i]);
      if (c < '0' || c > '9') break;
      if (eVal < 10000) eVal = eVal * 10 + static_cast<int>(c - '0');
      else clingerOk = false;  // A truncated exponent could cancel the decimal scale.
      ++i;
    }
    exp10 = negExp ? -eVal : eVal;
  }
  if (i != len) return false;

  double parsed = 0.0;
  bool usedFast = false;
  if (clingerOk && fracDigits <= (size_t)INT_MAX / 2 && std::fegetround() == FE_TONEAREST) {
    if (mant == 0) {
      parsed = 0.0;
      usedFast = true;
    } else {
      const int netExp = exp10 - static_cast<int>(fracDigits);
      // Exact powers of 10 in IEEE-754 double: 10^0 .. 10^22 (5^22 < 2^53).
      static constexpr double kPow10[23] = {
          1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
          1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
      if (netExp >= 0 && netExp <= 22) {
        parsed = static_cast<double>(mant) * kPow10[netExp];
        usedFast = true;
      } else if (netExp < 0 && netExp >= -22) {
        parsed = static_cast<double>(mant) / kPow10[-netExp];
        usedFast = true;
      }
    }
  }

  if (!usedFast) {
#if !defined(LF_RUN_FLAGS_USE_STRTOD) && !defined(__APPLE__) && defined(__cpp_lib_to_chars) && \
    __cpp_lib_to_chars >= 201611L
    auto r = std::from_chars(arg, arg + len, parsed, std::chars_format::general);
    if (r.ec != std::errc{} || r.ptr != arg + len) return false;
#else
    char stackBuf[64];
    std::string heapCopy;
    const char* cstr = nullptr;
    if (len < sizeof(stackBuf)) {
      std::memcpy(stackBuf, arg, len);
      stackBuf[len] = '\0';
      cstr = stackBuf;
    } else {
      heapCopy.assign(arg, len);
      cstr = heapCopy.c_str();
    }
    char* end = nullptr;
    errno = 0;
    parsed = std::strtod(cstr, &end);
    if ((errno == ERANGE && parsed == 0.0) || end != cstr + len) return false;
#endif
  }

  const bool inRange = inclusive ? (parsed >= least) : (parsed > least);
  if (std::isfinite(parsed) && inRange) {
    value = parsed;
    return true;
  }
  return false;
}

}  // namespace detail

inline bool samplesFlag(const char* arg, int& count) {
  uint64_t value = 0;
  const char* end = nullptr;
  if (detail::parseU64Prefix(arg, value, end) && *end == '\0' && value > 0 && value <= static_cast<uint64_t>(INT_MAX)) {
    count = static_cast<int>(value);
    return true;
  }
  std::fprintf(stderr, "--samples requires a positive integer\n");
  return false;
}

inline bool seedFlag(const char* arg, uint64_t& seed) {
  uint64_t value = 0;
  const char* end = nullptr;
  if (detail::parseU64Prefix(arg, value, end) && *end == '\0') {
    seed = value;
    return true;
  }
  std::fprintf(stderr, "--seed requires an unsigned integer\n");
  return false;
}

inline bool seedsFlag(const char* arg, std::vector<uint64_t>& seeds) {
  if (!arg) {
    std::fprintf(stderr, "--seeds requires a comma-separated list of unsigned integers\n");
    return false;
  }
  uint64_t stack[16];
  size_t nStack = 0;
  std::vector<uint64_t> heap;
  const char* p = arg;
  for (;;) {
    uint64_t value = 0;
    const char* end = nullptr;
    if (!detail::parseU64Prefix(p, value, end) || (*end != '\0' && *end != ',')) {
      std::fprintf(stderr, "--seeds requires a comma-separated list of unsigned integers\n");
      return false;
    }
    if (heap.empty() && nStack < 16) {
      stack[nStack++] = value;
    } else {
      if (heap.empty()) {
        heap.reserve(32);
        heap.assign(stack, stack + nStack);
      }
      heap.push_back(value);
    }
    if (*end == '\0') {
      if (heap.empty()) seeds.assign(stack, stack + nStack);
      else seeds = std::move(heap);
      return true;
    }
    p = end + 1;
  }
}

// --seed=N with an upper bound of the caller's (rfd4p keeps an int seed): the same strict reading, then the bound
inline bool seedFlag(const char* arg, uint64_t& seed, uint64_t most) {
  uint64_t value = 0;
  if (!seedFlag(arg, value)) return false;
  if (value > most) {
    std::fprintf(stderr, "--seed takes at most %llu\n", (unsigned long long)most);
    return false;
  }
  seed = value;
  return true;
}

// --samples=N with an upper bound of the caller's (ef2 takes 1 to 64): the same strict reading, then the bound in the
// sentence ef2 has always given
inline bool samplesFlag(const char* arg, int& count, int most) {
  int value = 0;
  if (!samplesFlag(arg, value)) return false;
  if (value > most) { std::fprintf(stderr, "--samples=N takes 1 <= N <= %d\n", most); return false; }
  count = value;
  return true;
}

// Generic strict non-negative integer flag (--steps=N, --passes=N, --inputs-window=N, --recycles=N):
// decimal digits only (no sign, no whitespace, no hex), the whole string, in [least, most].
inline bool intFlag(const char* name, const char* arg, int& value, int least, int most = INT_MAX) {
  const size_t len = arg ? std::strlen(arg) : 0;
  if (detail::parseUnsignedInt(arg, len, value, least, most)) return true;
  if (most < INT_MAX)
    std::fprintf(stderr, "%s takes an integer in [%d, %d], not %s\n", name, least, most, arg ? arg : "");
  else
    std::fprintf(stderr, "%s takes an integer >= %d, not %s\n", name, least, arg ? arg : "");
  return false;
}

// Generic strict float flag (--step-scale=X, --sigma-max=X, --memory=X, --recycle-tolerance=X): intFlag's rule for
// a real number - no sign, no whitespace, no hex, the whole string, finite, and >= least (or > least when
// inclusive == false). Scientific notation is allowed, since 1e2 is a number a float flag should take where
// --steps=1e2 is rightly refused as digits only. Leading digits or '.' screens out signs (including -0), whitespace,
// "inf" and "nan"; whole-string matching screens out hex ("0x10") and trailing garbage ("1,6", "1.5x")
// (colabfold-cuda #574).
inline bool doubleFlag(const char* name, const char* arg, double& value, double least, bool inclusive = true) {
  const size_t len = arg ? std::strlen(arg) : 0;
  if (detail::parseNonNegativeDouble(arg, len, value, least, inclusive)) return true;
  std::fprintf(stderr, "%s takes a number %s %g, not %s\n", name, inclusive ? ">=" : ">", least, arg ? arg : "");
  return false;
}

// --schedule-split=<A>:<steps above>: strict positive finite float A, colon, strict integer steps in [1, maxSteps].
inline bool scheduleSplitFlag(const char* arg, double& splitAt, int& splitAbove, int maxSteps = 100000) {
  const char* colon = nullptr;
  size_t kLen = 0;
  if (arg) {
    const char* p = arg;
    while (*p && *p != ':') ++p;
    if (*p == ':') {
      colon = p;
      const char* q = p + 1;
      while (*q) ++q;
      kLen = static_cast<size_t>(q - (p + 1));
    }
  }
  double a = 0;
  int k = 0;
  if (colon && detail::parseNonNegativeDouble(arg, static_cast<size_t>(colon - arg), a, 0.0, false) &&
      detail::parseUnsignedInt(colon + 1, kLen, k, 1, maxSteps)) {
    splitAt = a;
    splitAbove = k;
    return true;
  }
  std::fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", arg ? arg : "");
  return false;
}

}  // namespace lf
