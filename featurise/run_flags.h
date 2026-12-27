// The sampling flags every native port reads the same way: --samples=N, --seed=N and --seeds=a,b,c.
//
// Strict, so a typo is refused rather than folded under another value: decimal digits only (no sign, no whitespace, no
// hex), the whole string, in range. --samples is a positive int; --seed an unsigned 64-bit integer; --seeds a
// comma-separated list of them with no empty item. Each prints its one refusal sentence and returns false - the caller
// exits 1 (or fails the job). Before this, `--seeds=2,,3` folded seed 0 too and `--seed=7x` folded seed 7
// (colabfold-cuda #95, where af3.cu had these as statics).
#pragma once
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <utility>
#include <vector>

namespace lf {

inline bool samplesFlag(const char* arg, int& count) {
  const char* end = arg + std::strlen(arg);
  int value = 0;
  auto r = std::from_chars(arg, end, value);
  if (r.ec == std::errc{} && r.ptr == end && value > 0) { count = value; return true; }
  std::fprintf(stderr, "--samples requires a positive integer\n");
  return false;
}

inline bool seedFlag(const char* arg, uint64_t& seed) {
  const char* end = arg + std::strlen(arg);
  uint64_t value = 0;
  auto r = std::from_chars(arg, end, value);
  if (r.ec == std::errc{} && r.ptr == end) { seed = value; return true; }
  std::fprintf(stderr, "--seed requires an unsigned integer\n");
  return false;
}

inline bool seedsFlag(const char* arg, std::vector<uint64_t>& seeds) {
  std::vector<uint64_t> list;
  const char* end = arg + std::strlen(arg);
  for (;;) {
    uint64_t value = 0;
    auto r = std::from_chars(arg, end, value);
    if (r.ec != std::errc{} || (r.ptr != end && *r.ptr != ',')) {
      std::fprintf(stderr, "--seeds requires a comma-separated list of unsigned integers\n");
      return false;
    }
    list.push_back(value);
    if (r.ptr == end) { seeds = std::move(list); return true; }
    arg = r.ptr + 1;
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
  int parsed = 0;
  auto r = (len > 0 && arg[0] >= '0' && arg[0] <= '9')
               ? std::from_chars(arg, arg + len, parsed)
               : std::from_chars_result{arg, std::errc::invalid_argument};
  if (r.ec == std::errc{} && r.ptr == arg + len && parsed >= least && parsed <= most) {
    value = parsed;
    return true;
  }
  if (most < INT_MAX)
    std::fprintf(stderr, "%s takes an integer in [%d, %d], not %s\n", name, least, most, arg ? arg : "");
  else
    std::fprintf(stderr, "%s takes an integer >= %d, not %s\n", name, least, arg ? arg : "");
  return false;
}

// Generic strict float flag (--step-scale=X, --sigma-max=X, --memory=X, --recycle-tolerance=X): intFlag's rule for
// a real number - no sign, no whitespace, no hex, the whole string, finite, and at least `least`. Scientific notation
// is allowed, since 1e2 is a number a float flag should take where --steps=1e2 is rightly refused as digits only.
// from_chars stops at the first character it cannot use, so "0x10" and "1,6" fail the whole-string test instead of
// becoming 16 and 1 as atof made them; it also reads "inf" and "nan" in full, which is what isfinite is for
// (colabfold-cuda #574).
inline bool doubleFlag(const char* name, const char* arg, double& value, double least) {
  const size_t len = arg ? std::strlen(arg) : 0;
  double parsed = 0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  auto r = (len > 0) ? std::from_chars(arg, arg + len, parsed, std::chars_format::general)
                     : std::from_chars_result{arg, std::errc::invalid_argument};
  const bool whole = r.ec == std::errc{} && r.ptr == arg + len;
#else   // (from_chars for a double is not in every macOS the Metal port runs on: strtod, for the same characters and no others)
  bool whole = len > 0 && std::strspn(arg, "0123456789.eE+-") == len && *arg != '+';
  char* end = nullptr;
  if (whole) { parsed = std::strtod(arg, &end); whole = end == arg + len; }
#endif
  if (whole && std::isfinite(parsed) && parsed >= least) {
    value = parsed;
    return true;
  }
  std::fprintf(stderr, "%s takes a number >= %g, not %s\n", name, least, arg ? arg : "");
  return false;
}

}  // namespace lf
