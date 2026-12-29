// A JSON value and reader for the featuriser - only what an AlphaFold 3 job needs: objects keep their keys
// in the order the text gives them (JavaScript's Object.keys order for string keys, which web/job-json.js
// relies on), numbers are doubles (JSON.parse's), strings are UTF-8.
#pragma once
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if defined(__CUDACC__)
#undef LF_JSON_SIMD
#define LF_JSON_SIMD 0
#elif !defined(LF_JSON_SIMD)
#if defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#define LF_JSON_SIMD 1
#else
#define LF_JSON_SIMD 0
#endif
#endif
#if LF_JSON_SIMD && !defined(__CUDACC__)
#include <emmintrin.h>
#endif
#include "simd_detect.h"
#if !LF_SIMD_X86_AVX2_CAPABLE || !LF_JSON_SIMD
#undef LF_JSON_X86_AVX2
#define LF_JSON_X86_AVX2 0
#elif !defined(LF_JSON_X86_AVX2)
#define LF_JSON_X86_AVX2 1
#endif
#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace lf {

struct Json {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o;

  bool isNull() const { return kind == Null; }
  bool isString() const { return kind == String; }
  bool isNumber() const { return kind == Number; }
  bool isArray() const { return kind == Array; }
  bool isObject() const { return kind == Object; }
  // a key's value, or nullptr: JavaScript's `undefined`
  const Json* get(const std::string& key) const {
    if (kind != Object) return nullptr;
    for (auto& [k, v] : o)
      if (k == key) return &v;
    return nullptr;
  }
  Json* getMut(const std::string& key) {
    if (kind != Object) return nullptr;
    for (auto& [k, v] : o)
      if (k == key) return &v;
    return nullptr;
  }
  // `undefined` or `null`, which `x ?? y` treats alike
  static bool absent(const Json* v) { return v == nullptr || v->kind == Null; }
};

class JsonReader {
 public:
  explicit JsonReader(std::string_view text, bool rejectDuplicates = false) : t(text), strictKeys(rejectDuplicates) {}
  Json parse() {
    Json v = value();
    space();
    if (i != t.size()) fail("Unexpected non-whitespace character after JSON");
    return v;
  }
  std::string_view text() const noexcept { return t; }
  size_t pos() const noexcept { return i; }
  void setPos(size_t p) noexcept { i = p; }
  void skipSpace() { space(); }
  std::string readString() { return string(); }
  Json readValue() { return value(); }
  double readNumber() { return parseNumberValue(); }

 private:
  static constexpr int MAX_DEPTH = 256;
  std::string_view t;
  bool strictKeys;
  size_t i = 0;
  int depth = 0;
  struct DepthGuard {
    int& d;
    explicit DepthGuard(int& d_, JsonReader& r) : d(d_) {
      if (++d > MAX_DEPTH) r.fail("JSON nesting depth exceeds limit");
    }
    ~DepthGuard() { --d; }
  };
  [[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error(what + " at position " + std::to_string(i));
  }
  void space() {
    const char* d = t.data();
    const size_t n = t.size();
    while (i < n && (d[i] == ' ' || d[i] == '\n' || d[i] == '\r' || d[i] == '\t')) ++i;
  }
  Json value() {
    space();
    if (i >= t.size()) fail("Unexpected end of JSON input");
    char c = t[i];
    if (c == '{') return object();
    if (c == '[') return array();
    if (c == '"') { Json v; v.kind = Json::String; v.s = string(); return v; }
    if (c == 't' && t.compare(i, 4, "true") == 0) { i += 4; Json v; v.kind = Json::Bool; v.b = true; return v; }
    if (c == 'f' && t.compare(i, 5, "false") == 0) { i += 5; Json v; v.kind = Json::Bool; return v; }
    if (c == 'n' && t.compare(i, 4, "null") == 0) { i += 4; return Json{}; }
    if (c == '-' || (c >= '0' && c <= '9')) return number();
    fail(std::string("Unexpected token ") + c);
  }
  static size_t hashKey(std::string_view k) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)k.size();
    const auto* p = reinterpret_cast<const unsigned char*>(k.data());
    size_t n = k.size();
    while (n >= 8) {
      uint64_t w = 0;
      std::memcpy(&w, p, 8);
      h ^= w;
      h *= 1099511628211ULL;
      p += 8; n -= 8;
    }
    while (n--) { h ^= *p++; h *= 1099511628211ULL; }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    return (size_t)h;
  }
  Json object() {
    DepthGuard guard(depth, *this);
    Json v; v.kind = Json::Object; ++i;
    space();
    if (i < t.size() && t[i] == '}') { ++i; return v; }
    // Lazily switch from linear scan to open-addressed slot index (stores v.o index + 1)
    // once an object reaches 32 keys, avoiding O(K^2) duplicate detection with zero overhead on small objects.
    static constexpr size_t kIndexThreshold = 32;
    std::vector<size_t> keySlots;
    auto rehash = [&](size_t newCap) {
      keySlots.assign(newCap, 0);
      const size_t mask = newCap - 1;
      for (size_t idx = 0; idx < v.o.size(); ++idx) {
        size_t s = hashKey(v.o[idx].first) & mask;
        while (keySlots[s] != 0) s = (s + 1) & mask;
        keySlots[s] = idx + 1;
      }
    };
    for (;;) {
      space();
      if (i >= t.size() || t[i] != '"') fail("Expected property name");
      std::string key = string();
      space();
      if (i >= t.size() || t[i] != ':') fail("Expected ':'");
      ++i;
      Json item = value();
      // a repeated key keeps its FIRST position and its LAST value, as JSON.parse does
      if (keySlots.empty() && v.o.size() < kIndexThreshold) {
        bool replaced = false;
        for (auto& [k, existing] : v.o)
          if (k == key) {
            if (strictKeys) fail("Duplicate JSON key: " + key);
            existing = std::move(item); replaced = true; break;
          }
        if (!replaced) v.o.emplace_back(std::move(key), std::move(item));
      } else {
        if (keySlots.empty()) rehash(128);
        else if ((v.o.size() + 1) * 2 >= keySlots.size()) rehash(keySlots.size() * 2);
        const size_t mask = keySlots.size() - 1;
        size_t s = hashKey(key) & mask;
        bool replaced = false;
        while (keySlots[s] != 0) {
          const size_t idx = keySlots[s] - 1;
          if (v.o[idx].first == key) {
            if (strictKeys) fail("Duplicate JSON key: " + key);
            v.o[idx].second = std::move(item);
            replaced = true;
            break;
          }
          s = (s + 1) & mask;
        }
        if (!replaced) {
          keySlots[s] = v.o.size() + 1;
          v.o.emplace_back(std::move(key), std::move(item));
        }
      }
      space();
      if (i < t.size() && t[i] == ',') { ++i; continue; }
      if (i < t.size() && t[i] == '}') { ++i; return v; }
      fail("Expected ',' or '}'");
    }
  }
  Json array(size_t hintArrCap = 0) {
    DepthGuard guard(depth, *this);
    Json v; v.kind = Json::Array; ++i;
    if (hintArrCap > 0) v.a.reserve(hintArrCap);
    space();
    const char* d = t.data();
    const size_t n = t.size();
    if (i < n && d[i] == ']') { ++i; return v; }
    size_t childArrHint = 0;
    for (;;) {
      if (i >= n) fail("Unexpected end of JSON input");
      const char ch = d[i];
      if (ch == '-' || (ch >= '0' && ch <= '9')) {
        Json& elem = v.a.emplace_back();
        elem.kind = Json::Number;
        elem.n = parseNumberValue();
      } else if (ch == '[') {
        Json child = array(childArrHint);
        childArrHint = child.a.size();
        v.a.push_back(std::move(child));
      } else {
        v.a.push_back(value());
      }
      if (i < n && d[i] == ',') {
        ++i;
        if (i < n && (d[i] == ' ' || d[i] == '\n' || d[i] == '\r' || d[i] == '\t')) space();
        continue;
      }
      if (i < n && d[i] == ']') { ++i; return v; }
      space();
      if (i < n && d[i] == ',') { ++i; space(); continue; }
      if (i < n && d[i] == ']') { ++i; return v; }
      fail("Expected ',' or ']'");
    }
  }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
      out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    } else {
      out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
      out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    }
  }
  unsigned hex4() {
    if (i + 4 > t.size()) fail("Bad unicode escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = t[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("Bad unicode escape");
    }
    return v;
  }
#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
  static bool jsonHasAvx2() noexcept { return detail::hasAvx2(); }
  __attribute__((target("avx2")))
  static size_t scanPlainStringAvx2(const char* d, size_t i, size_t n) noexcept {
    const __m256i vQuote = _mm256_set1_epi8('"');
    const __m256i vSlash = _mm256_set1_epi8('\\');
    const __m256i vCtrlMax = _mm256_set1_epi8(0x1f);
    const __m256i vZero = _mm256_setzero_si256();
    while (i + 32 <= n) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(d + i));
      const __m256i hit = _mm256_or_si256(
          _mm256_or_si256(_mm256_cmpeq_epi8(v, vQuote), _mm256_cmpeq_epi8(v, vSlash)),
          _mm256_cmpeq_epi8(_mm256_subs_epu8(v, vCtrlMax), vZero));
      const unsigned mask = (unsigned)_mm256_movemask_epi8(hit);
      if (mask != 0u) return i + (size_t)__builtin_ctz(mask);
      i += 32;
    }
    while (i < n) {
      unsigned char uc = (unsigned char)d[i];
      if (uc == '"' || uc == '\\' || uc < 0x20) break;
      ++i;
    }
    return i;
  }
  __attribute__((target("avx2")))
  static size_t findStringEndAvx2(const char* d, size_t pos, size_t n) noexcept {
    // Scan 64 bytes/iter for '"' alone (skipping tens of thousands of '\n' escapes in A3M strings),
    // checking preceding backslash parity only on '"' hits.
    const __m256i vQuote = _mm256_set1_epi8('"');
    auto isUnescapedQuote = [&](size_t q) noexcept -> bool {
      size_t bs = 0;
      while (q > bs && d[q - 1 - bs] == '\\') ++bs;
      return (bs & 1u) == 0u;
    };
    while (pos + 64 <= n) {
      const __m256i m0 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(d + pos)), vQuote);
      const __m256i m1 = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(d + pos + 32)), vQuote);
      const unsigned b0 = (unsigned)_mm256_movemask_epi8(m0);
      const unsigned b1 = (unsigned)_mm256_movemask_epi8(m1);
      if ((b0 | b1) != 0u) {
        const size_t q = b0 ? (pos + (size_t)__builtin_ctz(b0)) : (pos + 32 + (size_t)__builtin_ctz(b1));
        if (isUnescapedQuote(q)) return q;
        pos = q + 1;
        continue;
      }
      pos += 64;
    }
    while (pos < n) {
      if (d[pos] == '"' && isUnescapedQuote(pos)) return pos;
      ++pos;
    }
    return n;
  }
  __attribute__((target("avx2")))
  std::string unescapeStringAvx2(const char* d, size_t first, size_t n) {
    // Upper bound on unescaped length (every JSON escape produces <= its input byte count).
    const size_t estEnd = findStringEndAvx2(d, i, n);
    std::string out;
    out.reserve(estEnd > first ? (estEnd - first) : 0);
    if (i > first) out.append(d + first, i - first);
    const __m256i vQuote = _mm256_set1_epi8('"');
    const __m256i vSlash = _mm256_set1_epi8('\\');
    const __m256i vCtrlMax = _mm256_set1_epi8(0x1f);
    const __m256i vZero = _mm256_setzero_si256();
    char buf[32768];
    char* dst = buf;
    char* const bufLim = buf + sizeof(buf) - 64;
    auto flush = [&]() {
      if (dst > buf) { out.append(buf, (size_t)(dst - buf)); dst = buf; }
    };
    while (i < n) {
      while (i + 32 <= n && dst < bufLim) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(d + i));
        const __m256i hit = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, vQuote), _mm256_cmpeq_epi8(v, vSlash)),
            _mm256_cmpeq_epi8(_mm256_subs_epu8(v, vCtrlMax), vZero));
        const unsigned mask = (unsigned)_mm256_movemask_epi8(hit);
        _mm256_storeu_si256((__m256i*)dst, v);
        if (mask == 0u) { i += 32; dst += 32; continue; }
        const size_t off = (size_t)__builtin_ctz(mask);
        i += off; dst += off;
        if (d[i] == '\\' && i + 1 < n && d[i + 1] == 'n') {
          *dst++ = '\n';
          i += 2;
          continue;
        }
        goto handle_special;
      }
      if (dst >= bufLim) { flush(); continue; }
      while (i < n && dst < bufLim) {
        const unsigned char uc = (unsigned char)d[i];
        if (uc == '"' || uc == '\\' || uc < 0x20) break;
        *dst++ = (char)uc;
        ++i;
      }
      if (dst >= bufLim) { flush(); continue; }
      if (i >= n) break;
    handle_special:
      const char c = d[i++];
      if (c == '"') { flush(); return out; }
      if ((unsigned char)c < 0x20) fail("Bad control character in string literal");
      if (i >= n) break;
      const char e = d[i++];
      if (e == 'n') { *dst++ = '\n'; continue; }
      switch (e) {
        case '"': *dst++ = '"'; break;
        case '\\': *dst++ = '\\'; break;
        case '/': *dst++ = '/'; break;
        case 'b': *dst++ = '\b'; break;
        case 'f': *dst++ = '\f'; break;
        case 'r': *dst++ = '\r'; break;
        case 't': *dst++ = '\t'; break;
        case 'u': {
          flush();
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < n && d[i] == '\\' && d[i + 1] == 'u') {
            size_t save = i;
            i += 2;
            unsigned low = hex4();
            if (low >= 0xDC00 && low < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            else { i = save; }
          }
          utf8(out, cp);
          break;
        }
        default: fail("Bad escaped character");
      }
    }
    fail("Unterminated string in JSON");
  }
#endif
 public:
  // A writer also stops at a possible lone UTF-16 surrogate to re-escape it.
  template <bool writing = false>
  static size_t scanPlainString(const char* d, size_t i, size_t n) noexcept {
#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
    if constexpr (!writing) if (i + 32 <= n && jsonHasAvx2()) return scanPlainStringAvx2(d, i, n);
#endif
#if LF_JSON_SIMD && !defined(__CUDACC__)
    const __m128i vQuote = _mm_set1_epi8('"');
    const __m128i vSlash = _mm_set1_epi8('\\');
    const __m128i vCtrlMax = _mm_set1_epi8(0x1f);
    const __m128i vZero = _mm_setzero_si128();
    while (i + 16 <= n) {
      const __m128i v = _mm_loadu_si128((const __m128i*)(d + i));
      __m128i hit = _mm_or_si128(
          _mm_or_si128(_mm_cmpeq_epi8(v, vQuote), _mm_cmpeq_epi8(v, vSlash)),
          _mm_cmpeq_epi8(_mm_subs_epu8(v, vCtrlMax), vZero));
      if constexpr (writing) hit = _mm_or_si128(hit, _mm_cmpeq_epi8(v, _mm_set1_epi8((char)0xed)));
      const int mask = _mm_movemask_epi8(hit);
      if (mask != 0) {
#if defined(__GNUC__) || defined(__clang__)
        return i + (size_t)__builtin_ctz((unsigned)mask);
#else
        unsigned m = (unsigned)mask;
        size_t off = 0;
        while ((m & 1u) == 0u) { m >>= 1; ++off; }
        return i + off;
#endif
      }
      i += 16;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    while (i + 16 <= n) {
      const uint8x16_t v = vld1q_u8((const unsigned char*)d + i);
      uint8x16_t hit = vorrq_u8(vceqq_u8(v, vdupq_n_u8('"')), vceqq_u8(v, vdupq_n_u8('\\')));
      hit = vorrq_u8(hit, vcltq_u8(v, vdupq_n_u8(0x20)));
      if constexpr (writing) hit = vorrq_u8(hit, vceqq_u8(v, vdupq_n_u8(0xed)));
      if (vmaxvq_u8(hit)) break;  // Find the first match in the scalar tail.
      i += 16;
    }
#endif
    while (i < n) {
      unsigned char uc = (unsigned char)d[i];
      if (uc == '"' || uc == '\\' || uc < 0x20 || (writing && uc == 0xed)) break;
      ++i;
    }
    return i;
  }

 private:
  std::string string() {
    ++i;
    const char* d = t.data();
    const size_t n = t.size();
    const size_t first = i;
    i = scanPlainString(d, i, n);
    if (i < n && d[i] == '"') {
      size_t len = i - first;
      ++i;
      return std::string(d + first, len);
    }
#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
    if (i < n && d[i] == '\\' && (n - i) >= 64 && jsonHasAvx2()) {
      return unescapeStringAvx2(d, first, n);
    }
#endif
    std::string out(d + first, i - first);
    while (i < n) {
      const size_t seg = i;
      i = scanPlainString(d, i, n);
      if (i > seg) out.append(d + seg, i - seg);
      if (i >= n) break;
      char c = d[i++];
      if (c == '"') return out;
      if ((unsigned char)c < 0x20) fail("Bad control character in string literal");
      if (i >= n) break;
      char e = d[i++];
      if (e == 'n') { out.push_back('\n'); continue; }
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < n && d[i] == '\\' && d[i + 1] == 'u') {
            size_t save = i;
            i += 2;
            unsigned low = hex4();
            if (low >= 0xDC00 && low < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            else { i = save; }
          }
          utf8(out, cp);
          break;
        }
        default: fail("Bad escaped character");
      }
    }
    fail("Unterminated string in JSON");
  }
  double parseNumberValue() {
    const char* d = t.data();
    const size_t n = t.size();
    const size_t start = i;
    bool neg = false;
    if (d[i] == '-') { neg = true; ++i; }
    uint64_t mantissa = 0;
    int sigDigits = 0;
    bool fastOk = true;
    if (i < n && d[i] == '0') {
      ++i;
    } else if (i < n && d[i] >= '1' && d[i] <= '9') {
      while (i < n && d[i] >= '0' && d[i] <= '9') {
        const unsigned dig = (unsigned)(d[i++] - '0');
        if (sigDigits < 18) { mantissa = mantissa * 10ULL + dig; ++sigDigits; }
        else fastOk = false;
      }
    } else {
      fail("No number after minus sign");
    }
    int fracDigits = 0;
    if (i < n && d[i] == '.') {
      ++i;
      if (i >= n || d[i] < '0' || d[i] > '9') fail("Unterminated fractional number");
      while (i < n && d[i] >= '0' && d[i] <= '9') {
        const unsigned dig = (unsigned)(d[i++] - '0');
        ++fracDigits;
        if (mantissa == 0 && dig == 0) continue;
        if (sigDigits < 18) { mantissa = mantissa * 10ULL + dig; ++sigDigits; }
        else fastOk = false;
      }
    }
    int expVal = 0;
    bool expNeg = false;
    if (i < n && (d[i] == 'e' || d[i] == 'E')) {
      ++i;
      if (i < n && (d[i] == '+' || d[i] == '-')) { expNeg = (d[i] == '-'); ++i; }
      if (i >= n || d[i] < '0' || d[i] > '9') fail("Exponent part is missing a number");
      while (i < n && d[i] >= '0' && d[i] <= '9') {
        const unsigned dig = (unsigned)(d[i++] - '0');
        if (expVal < 10000) expVal = expVal * 10 + (int)dig;
        else fastOk = false;
      }
    }
    // Exact IEEE-754 binary64 fast path (Clinger's theorem): integers <= 2^53 - 1 and 10^0..10^22 are exact.
    if (fastOk) {
      if (mantissa == 0) return neg ? -0.0 : 0.0;
      if (sigDigits <= 15 && mantissa <= 9007199254740991ULL) {
        const int netExp = (expNeg ? -expVal : expVal) - fracDigits;
        if (netExp >= -22 && netExp <= 22) {
          static constexpr double kPow10[23] = {
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
            1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
          };
          const double val = netExp == 0 ? (double)mantissa
                           : (netExp > 0 ? (double)mantissa * kPow10[netExp]
                                         : (double)mantissa / kPow10[-netExp]);
          return neg ? -val : val;
        }
      }
    }
    const size_t len = i - start;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    double val = 0;
    auto res = std::from_chars(d + start, d + i, val);
    if (res.ec == std::errc{} && res.ptr == d + i) {
      if (!std::isfinite(val)) fail("Non-finite number in JSON");
      return val;
    }
#endif
    double parsed = 0;
    if (len < 128) {
      char buf[128];
      std::memcpy(buf, d + start, len);
      buf[len] = '\0';
      parsed = std::strtod(buf, nullptr);
    } else {
      parsed = std::strtod(std::string(t.substr(start, len)).c_str(), nullptr);
    }
    if (!std::isfinite(parsed)) fail("Non-finite number in JSON");
    return parsed;
  }
  Json number() {
    Json v; v.kind = Json::Number;
    v.n = parseNumberValue();
    return v;
  }
};

inline Json parseJson(std::string_view text) { return JsonReader(text).parse(); }

}  // namespace lf
