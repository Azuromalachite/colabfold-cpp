// JavaScript's number semantics where the featuriser's output depends on them: String(number) (the
// exporter writes every scalar entry with it), Number.parseFloat (the CCD reader), Math.round.
#pragma once
#include <charconv>
#include <cctype>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace lf {

namespace jsnum_detail {

inline bool isAsciiWs(unsigned char c) noexcept {
  return c == ' ' || (unsigned)(c - '\t') < 5u;
}

inline bool isWs(unsigned char c) noexcept {
  return isAsciiWs(c) || (c >= 0x80u && std::isspace(c));
}

inline size_t writeU64(char* dst, uint64_t v) noexcept {
  static constexpr char kDigits[201] =
      "0001020304050607080910111213141516171819"
      "2021222324252627282930313233343536373839"
      "4041424344454647484950515253545556575859"
      "6061626364656667686970717273747576777879"
      "8081828384858687888990919293949596979899";
  char tmp[24];
  char* p = tmp + sizeof(tmp);
  while (v >= 100u) {
    const uint64_t q = v / 100u;
    const size_t r = (size_t)(v - q * 100u) * 2u;
    p -= 2;
    p[0] = kDigits[r];
    p[1] = kDigits[r + 1];
    v = q;
  }
  if (v >= 10u) {
    const size_t r = (size_t)v * 2u;
    p -= 2;
    p[0] = kDigits[r];
    p[1] = kDigits[r + 1];
  } else {
    *--p = (char)('0' + v);
  }
  const size_t len = (size_t)((tmp + sizeof(tmp)) - p);
  std::memcpy(dst, p, len);
  return len;
}

inline int parseSci(const char* buf, size_t len, char* digits, int& kOut) noexcept {
  size_t i = 0;
  int k = 0;
  while (i < len && buf[i] != 'e' && buf[i] != 'E') {
    if (buf[i] != '.') digits[k++] = buf[i];
    ++i;
  }
  kOut = k;
  if (i >= len) return 0;
  ++i;
  bool neg = false;
  if (i < len && (buf[i] == '+' || buf[i] == '-')) neg = (buf[i++] == '-');
  int exp10 = 0;
  while (i < len) {
    exp10 = exp10 * 10 + (buf[i] - '0');
    ++i;
  }
  return neg ? -exp10 : exp10;
}

// Clinger (1990) exact fast path: mantissa <= 2^53 - 1 and |decExp| <= 22 are both exact in IEEE-754 double,
// so one multiply/divide performs a single exact rounding (0-ULP vs strtod).
inline bool tryFastDecimal(bool neg, uint64_t mant, bool mantOk, bool expOk, int decExp, double& out) noexcept {
  if (!mantOk) return false;
  if (mant == 0u) {
    out = neg ? -0.0 : 0.0;
    return true;
  }
  if (!expOk || decExp < -22 || decExp > 22) return false;
  // Directed rounding can distinguish -round(x) from round(-x).
  if (decExp != 0 && std::fegetround() != FE_TONEAREST) return false;
  static constexpr double kPow10[23] = {
      1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
  };
  double v = (double)mant;
  if (decExp > 0) v *= kPow10[decExp];
  else if (decExp < 0) v /= kPow10[-decExp];
  out = neg ? -v : v;
  return true;
}

// Fast exact formatter for common 1..4 decimal-place values (e.g. PDB/mmCIF coordinates):
// for a in [minA, maxA] and d in 1..4, 10^-d >> ulp(maxA), so at most one d-decimal rounds to a.
inline bool tryFormatFixedDec(char* out, size_t& pos, double a, double minA, double maxA) noexcept {
  if (!(a >= minA && a <= maxA) || std::fegetround() != FE_TONEAREST) return false;
  static constexpr double kScales[4] = {10.0, 100.0, 1000.0, 10000.0};
  static constexpr uint64_t kIntScales[4] = {10ULL, 100ULL, 1000ULL, 10000ULL};
  for (int d = 0; d < 4; ++d) {
    const double sc = kScales[d];
    const uint64_t q = (uint64_t)(a * sc + 0.5);
    if ((double)q / sc == a) {
      const uint64_t isc = kIntScales[d];
      const uint64_t ipart = q / isc;
      uint64_t fpart = q - ipart * isc;
      if (fpart == 0u) return false;
      pos += writeU64(out + pos, ipart);
      out[pos++] = '.';
      char frac[4];
      for (int j = d; j >= 0; --j) {
        const uint64_t nq = fpart / 10u;
        frac[j] = (char)('0' + (fpart - nq * 10u));
        fpart = nq;
      }
      int flen = d + 1;
      while (flen > 0 && frac[flen - 1] == '0') --flen;
      std::memcpy(out + pos, frac, (size_t)flen);
      pos += (size_t)flen;
      return true;
    }
  }
  return false;
}

inline double strtodView(std::string_view sv) {
  if (sv.size() < 128u) {
    char tmp[128];
    std::memcpy(tmp, sv.data(), sv.size());
    tmp[sv.size()] = '\0';
    return std::strtod(tmp, nullptr);
  }
  std::string s(sv);
  return std::strtod(s.c_str(), nullptr);
}

}  // namespace jsnum_detail

// ECMAScript Number::toString(10): the shortest digits that round-trip, laid out by its rules
inline std::string jsNumber(double v) {
  if (std::isnan(v)) return "NaN";
  if (v == 0) return "0";                         // -0 too
  if (std::isinf(v)) return v < 0 ? "-Infinity" : "Infinity";
  const bool neg = v < 0;
  const double a = std::fabs(v);
  char out[64];
  size_t pos = 0;
  if (neg) out[pos++] = '-';
  // Every integer in [1, 2^53 - 1] has unit spacing in double, so its exact decimal digits are shortest and n <= 16 <= 21.
  if (a < 9007199254740992.0) {
    const double tr = std::trunc(a);
    if (tr == a) {
      pos += jsnum_detail::writeU64(out + pos, (uint64_t)tr);
      return std::string(out, pos);
    }
    if (jsnum_detail::tryFormatFixedDec(out, pos, a, 0.0001, 1000000.0)) return std::string(out, pos);
  }
  char buf[64];
  size_t sciLen = 0;
#if defined(__APPLE__) && (!defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) || \
                           __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 130300)
  // (std::to_chars for a double needs macOS 13.3's libc++, and the Metal port runs on 13.0: the fewest
  // significant digits whose correctly rounded decimal reads back as the same double - which is what
  // to_chars' shortest form is, since printf rounds to the nearest)
  for (int p = 0; p < 17; ++p) {
    const int nch = std::snprintf(buf, sizeof buf, "%.*e", p, a);
    sciLen = nch > 0 ? (size_t)nch : 0u;
    if (p == 16 || std::strtod(buf, nullptr) == a) break;
  }
#else
  auto r = std::to_chars(buf, buf + sizeof buf, a, std::chars_format::scientific);
  sciLen = (size_t)(r.ptr - buf);
#endif
  char digits[32];
  int k = 0;
  const int exp10 = jsnum_detail::parseSci(buf, sciLen, digits, k);
  const int n = exp10 + 1;                        // value = 0.digits * 10^n
  if (k <= n && n <= 21) {
    std::memcpy(out + pos, digits, (size_t)k);
    pos += (size_t)k;
    std::memset(out + pos, '0', (size_t)(n - k));
    pos += (size_t)(n - k);
  } else if (0 < n && n <= 21) {
    std::memcpy(out + pos, digits, (size_t)n);
    pos += (size_t)n;
    out[pos++] = '.';
    std::memcpy(out + pos, digits + n, (size_t)(k - n));
    pos += (size_t)(k - n);
  } else if (-6 < n && n <= 0) {
    out[pos++] = '0';
    out[pos++] = '.';
    std::memset(out + pos, '0', (size_t)(-n));
    pos += (size_t)(-n);
    std::memcpy(out + pos, digits, (size_t)k);
    pos += (size_t)k;
  } else {
    const int shown = n - 1;
    out[pos++] = digits[0];
    if (k > 1) {
      out[pos++] = '.';
      std::memcpy(out + pos, digits + 1, (size_t)(k - 1));
      pos += (size_t)(k - 1);
    }
    out[pos++] = 'e';
    out[pos++] = shown < 0 ? '-' : '+';
    pos += jsnum_detail::writeU64(out + pos, (uint64_t)(shown < 0 ? -(int64_t)shown : (int64_t)shown));
  }
  return std::string(out, pos);
}

// std::to_chars(first, last, v) for a double - the shortest digits that round-trip, written fixed or scientific,
// whichever is shorter (fixed on a tie) - as a string. On Apple it is spelled out, for jsNumber's reason above:
// the libc++ symbol needs macOS 13.3, and a call to it does not compile against an older deployment target.
inline std::string toCharsShortest(double v) {
  char buf[64];
#if defined(__APPLE__) && (!defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) || \
                           __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ < 130300)
  if (std::isnan(v)) return std::signbit(v) ? "-nan" : "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  const bool neg = std::signbit(v);
  const double a = std::fabs(v);
  if (a == 0) return neg ? "-0" : "0";
  char out[64];
  size_t pos = 0;
  if (neg) out[pos++] = '-';
  // For integers in [1, 99999], fixed notation has length <= scientific notation (e.g. "10000" vs "1e+04").
  if (a <= 99999.0 && std::trunc(a) == a) {
    pos += jsnum_detail::writeU64(out + pos, (uint64_t)a);
    return std::string(out, pos);
  }
  if (jsnum_detail::tryFormatFixedDec(out, pos, a, 0.001, 99999.0)) return std::string(out, pos);
  size_t sciLen = 0;
  for (int p = 0; p < 17; ++p) {
    const int nch = std::snprintf(buf, sizeof buf, "%.*e", p, a);
    sciLen = nch > 0 ? (size_t)nch : 0u;
    if (p == 16 || std::strtod(buf, nullptr) == a) break;
  }
  char digits[32];
  int k = 0;
  const int exp10 = jsnum_detail::parseSci(buf, sciLen, digits, k);
  const int n = exp10 + 1;                        // value = 0.digits * 10^n
  const int absExp = exp10 < 0 ? -exp10 : exp10;
  const size_t expDigits = absExp >= 100 ? 3u : 2u;
  const size_t sciOutLen = 1u + (k > 1 ? 1u + (size_t)(k - 1) : 0u) + 2u + expDigits;
  const size_t fixOutLen = (n >= k) ? (size_t)n : (n > 0 ? (size_t)k + 1u : 2u + (size_t)(-n) + (size_t)k);
  if (fixOutLen <= sciOutLen) {
    if (n >= k) {
      std::memcpy(out + pos, digits, (size_t)k);
      pos += (size_t)k;
      std::memset(out + pos, '0', (size_t)(n - k));
      pos += (size_t)(n - k);
    } else if (n > 0) {
      std::memcpy(out + pos, digits, (size_t)n);
      pos += (size_t)n;
      out[pos++] = '.';
      std::memcpy(out + pos, digits + n, (size_t)(k - n));
      pos += (size_t)(k - n);
    } else {
      out[pos++] = '0';
      out[pos++] = '.';
      std::memset(out + pos, '0', (size_t)(-n));
      pos += (size_t)(-n);
      std::memcpy(out + pos, digits, (size_t)k);
      pos += (size_t)k;
    }
  } else {
    out[pos++] = digits[0];
    if (k > 1) {
      out[pos++] = '.';
      std::memcpy(out + pos, digits + 1, (size_t)(k - 1));
      pos += (size_t)(k - 1);
    }
    out[pos++] = 'e';
    out[pos++] = exp10 < 0 ? '-' : '+';
    if (absExp < 10) {
      out[pos++] = '0';
      out[pos++] = (char)('0' + absExp);
    } else {
      pos += jsnum_detail::writeU64(out + pos, (uint64_t)absExp);
    }
  }
  return std::string(out, pos);
#else
  auto r = std::to_chars(buf, buf + sizeof buf, v);
  return std::string(buf, r.ptr);
#endif
}

// Number.parseFloat: leading whitespace, then the longest prefix that is a decimal literal (or Infinity);
// NaN where there is none
inline double jsParseFloat(const std::string& text) {
  static constexpr uint64_t kMaxExactMant = 9007199254740991ULL;  // 2^53 - 1
  const char* const d = text.data();
  const size_t sz = text.size();
  size_t i = 0;
  while (i < sz && jsnum_detail::isWs((unsigned char)d[i])) ++i;
  const size_t start = i;
  bool neg = false;
  if (i < sz && (d[i] == '+' || d[i] == '-')) neg = (d[i++] == '-');
  if (sz - i >= 8u && std::memcmp(d + i, "Infinity", 8) == 0) return neg ? -INFINITY : INFINITY;
  uint64_t mant = 0;
  bool mantOk = true;
  size_t digitsStart = i;
  while (i < sz) {
    const unsigned dg = (unsigned)(unsigned char)d[i] - (unsigned)'0';
    if (dg > 9u) break;
    if (mantOk) {
      if (mant <= (kMaxExactMant - dg) / 10u) mant = mant * 10u + dg;
      else mantOk = false;
    }
    ++i;
  }
  bool any = i > digitsStart;
  int fracDigits = 0;
  if (i < sz && d[i] == '.') {
    ++i;
    const size_t f = i;
    while (i < sz) {
      const unsigned dg = (unsigned)(unsigned char)d[i] - (unsigned)'0';
      if (dg > 9u) break;
      if (mantOk) {
        if (mant <= (kMaxExactMant - dg) / 10u) { mant = mant * 10u + dg; ++fracDigits; }
        else mantOk = false;
      }
      ++i;
    }
    any = any || i > f;
  }
  if (!any) return NAN;
  int exp = 0;
  bool expOk = true;
  if (i < sz && (d[i] == 'e' || d[i] == 'E')) {
    const size_t save = i++;
    bool eneg = false;
    if (i < sz && (d[i] == '+' || d[i] == '-')) eneg = (d[i++] == '-');
    const size_t ed = i;
    while (i < sz) {
      const unsigned dg = (unsigned)(unsigned char)d[i] - (unsigned)'0';
      if (dg > 9u) break;
      if (exp < 100000) exp = exp * 10 + (int)dg;
      else expOk = false;
      ++i;
    }
    if (i == ed) { i = save; exp = 0; expOk = true; }
    else if (eneg) exp = -exp;
  }
  double fastVal = 0.0;
  if (jsnum_detail::tryFastDecimal(neg, mant, mantOk, expOk, exp - fracDigits, fastVal)) return fastVal;
  return jsnum_detail::strtodView(std::string_view(d + start, i - start));
}

// Number.parseInt(text, 10): leading whitespace, a sign, the longest run of digits; NaN where there is none
inline double jsParseInt(const std::string& text) {
  static constexpr uint64_t kMaxExactMant = 9007199254740991ULL;  // 2^53 - 1
  const char* const d = text.data();
  const size_t sz = text.size();
  size_t i = 0;
  while (i < sz && jsnum_detail::isWs((unsigned char)d[i])) ++i;
  bool negative = false;
  if (i < sz && (d[i] == '+' || d[i] == '-')) negative = (d[i++] == '-');
  const size_t start = i;
  uint64_t mant = 0;
  bool mantOk = true;
  while (i < sz) {
    const unsigned dg = (unsigned)(unsigned char)d[i] - (unsigned)'0';
    if (dg > 9u) break;
    if (mantOk) {
      if (mant <= (kMaxExactMant - dg) / 10u) mant = mant * 10u + dg;
      else mantOk = false;
    }
    ++i;
  }
  if (i == start) return NAN;
  if (mantOk) return negative ? -(double)mant : (double)mant;
  const double v = jsnum_detail::strtodView(std::string_view(d + start, i - start));
  return negative ? -v : v;
}

// Number(text): the whole string, trimmed, must be a number - "" and blanks are 0, anything else NaN
inline double jsNumberOf(const std::string& text) {
  static constexpr uint64_t kMaxExactMant = 9007199254740991ULL;  // 2^53 - 1
  const char* const data = text.data();
  size_t a = 0, b = text.size();
  while (a < b && jsnum_detail::isAsciiWs((unsigned char)data[a])) ++a;
  while (b > a && jsnum_detail::isAsciiWs((unsigned char)data[b - 1])) --b;
  const std::string_view t(data + a, b - a);
  if (t.empty()) return 0;
  if (t.size() > 2u && t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) {
    for (size_t i = 2; i < t.size(); ++i)
      if (!std::isxdigit((unsigned char)t[i])) return NAN;
    // (past 16 hex digits std::stoull threw a raw std::out_of_range - "Error: stoull: out of range", naming no flag -
    //  where this returns a number for everything else. A hex integer is a hex float with exponent p0, which strtod
    //  rounds once, as Number() does, giving Infinity where the value is past a double, as Number() also does)
    if (t.size() < 125u) {
      char tmp[128];
      std::memcpy(tmp, t.data(), t.size());
      tmp[t.size()] = 'p';
      tmp[t.size() + 1u] = '0';
      tmp[t.size() + 2u] = '\0';
      return std::strtod(tmp, nullptr);
    }
    std::string hex(t);
    hex.append("p0");
    return std::strtod(hex.c_str(), nullptr);
  }
  size_t i = 0;
  bool neg = false;
  if (t[i] == '+' || t[i] == '-') neg = (t[i++] == '-');
  if (t.size() - i == 8u && std::memcmp(t.data() + i, "Infinity", 8) == 0) return neg ? -INFINITY : INFINITY;
  uint64_t mant = 0;
  bool mantOk = true;
  const size_t dStart = i;
  while (i < t.size()) {
    const unsigned dg = (unsigned)(unsigned char)t[i] - (unsigned)'0';
    if (dg > 9u) break;
    if (mantOk) {
      if (mant <= (kMaxExactMant - dg) / 10u) mant = mant * 10u + dg;
      else mantOk = false;
    }
    ++i;
  }
  bool any = i > dStart;
  int fracDigits = 0;
  if (i < t.size() && t[i] == '.') {
    ++i;
    const size_t f = i;
    while (i < t.size()) {
      const unsigned dg = (unsigned)(unsigned char)t[i] - (unsigned)'0';
      if (dg > 9u) break;
      if (mantOk) {
        if (mant <= (kMaxExactMant - dg) / 10u) { mant = mant * 10u + dg; ++fracDigits; }
        else mantOk = false;
      }
      ++i;
    }
    any = any || i > f;
  }
  if (!any) return NAN;
  int exp = 0;
  bool expOk = true;
  if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
    ++i;
    bool eneg = false;
    if (i < t.size() && (t[i] == '+' || t[i] == '-')) eneg = (t[i++] == '-');
    const size_t eStart = i;
    while (i < t.size()) {
      const unsigned dg = (unsigned)(unsigned char)t[i] - (unsigned)'0';
      if (dg > 9u) break;
      if (exp < 100000) exp = exp * 10 + (int)dg;
      else expOk = false;
      ++i;
    }
    if (i == eStart) return NAN;
    if (eneg) exp = -exp;
  }
  if (i != t.size()) return NAN;
  double fastVal = 0.0;
  if (jsnum_detail::tryFastDecimal(neg, mant, mantOk, expOk, exp - fracDigits, fastVal)) return fastVal;
  return jsnum_detail::strtodView(t);
}

// A flag's value, where Number()'s "" and blanks are 0 is not what a command line means: an empty
// --flag= is a value the caller meant to give and did not, so it is NaN here and each flag's own
// range check refuses it by name. Job and JSON numbers keep Number() exactly, through jsNumberOf.
inline double jsFlagNumberOf(const std::string& text) {
  return text.find_first_not_of(" \t\n\r\v\f") == std::string::npos ? NAN : jsNumberOf(text);
}

// Math.round: halves toward +Infinity
inline double jsRound(double v) { double c = std::ceil(v); return c - 0.5 <= v ? c : c - 1.0; }   // Math.round, as V8 rounds

}  // namespace lf
