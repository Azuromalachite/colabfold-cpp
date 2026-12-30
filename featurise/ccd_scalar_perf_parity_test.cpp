// Standalone cross-platform 0-ULP bit-exact parity + 10-cycle paired ABBA benchmark
// for pure-scalar optimizations in featurise/ccd.h vs verbatim 4014fd17 oracle.
//
// Compile (NO -D_USE_MATH_DEFINES):
//   g++ -O1 -std=c++20 -Wall -Wextra -Werror -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG featurise/ccd_scalar_perf_parity_test.cpp -o ccd_dbg20
//   g++ -O2 -DNDEBUG -std=c++17 -Wall -Wextra -Werror -ffp-contract=off featurise/ccd_scalar_perf_parity_test.cpp -o ccd_rel17
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off featurise/ccd_scalar_perf_parity_test.cpp -o ccd_rel20

#include <algorithm>
#include <array>
#include <cctype>
#include <cfenv>
#include <cfloat>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ccd.h"

namespace {

volatile uint64_t gBenchSink = 0;

void fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  std::exit(1);
}

void check(bool cond, const char* msg) {
  if (!cond) fail(msg);
}

uint64_t dblBits(double d) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}

bool dblBitExact(double a, double b) noexcept {
  if (std::isnan(a) && std::isnan(b)) return true;
  return dblBits(a) == dblBits(b);
}

// ============================================================================
// Verbatim 4014fd17 reference oracle (pure scalar, pre-optimization baseline)
// ============================================================================
namespace ref_ccd {

inline std::string trimWs(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}
inline std::string upper(std::string s) {
  for (auto& c : s) c = (char)std::toupper((unsigned char)c);
  return s;
}
inline std::vector<std::string> splitLines(const std::string& text) {
  std::vector<std::string> out;
  size_t start = 0;
  for (size_t i = 0; i <= text.size(); ++i) {
    if (i == text.size() || text[i] == '\n') {
      size_t end = i;
      if (end > start && text[end - 1] == '\r') --end;
      out.push_back(text.substr(start, end - start));
      start = i + 1;
    }
  }
  return out;
}
inline std::string stripQuotes(std::string v) {
  if (v.empty() || (v[0] != '\'' && v[0] != '"')) return v;
  v.erase(0, 1);
  if (!v.empty() && (v.back() == '\'' || v.back() == '"')) v.pop_back();
  return v;
}
inline std::vector<std::string> cifFields(const std::string& line) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < line.size()) {
    char c = line[i];
    if (c == '\'' || c == '"') {
      size_t close = line.find(c, i + 1);
      while (close < line.size() - 1 && !std::isspace((unsigned char)line[close + 1])) close = line.find(c, close + 1);
      if (close != std::string::npos) { out.push_back(line.substr(i, close - i + 1)); i = close + 1; continue; }
    }
    if (std::isspace((unsigned char)c)) { ++i; continue; }
    size_t j = i;
    while (j < line.size() && !std::isspace((unsigned char)line[j])) ++j;
    out.push_back(line.substr(i, j - i));
    i = j;
  }
  return out;
}
inline std::string_view stripQuotesView(std::string_view v) {
  if (v.empty() || (v[0] != '\'' && v[0] != '"')) return v;
  v.remove_prefix(1);
  if (!v.empty() && (v.back() == '\'' || v.back() == '"')) v.remove_suffix(1);
  return v;
}
inline std::vector<std::string> splitCifDataBlocks(const std::string& text) {
  std::vector<size_t> starts;
  bool inSemi = false;
  for (size_t at = 0; at < text.size();) {
    size_t nl = text.find('\n', at);
    size_t end = nl == std::string::npos ? text.size() : nl;
    bool semi = at < end && text[at] == ';';
    if (inSemi) {
      if (semi) inSemi = false;
    } else if (semi) {
      inSemi = true;
    } else {
      size_t p = at;
      while (p < end && (text[p] == ' ' || text[p] == '\t')) ++p;
      if (end - p >= 5 && lf::cif_detail::ciStartsWith(std::string_view(text).substr(p, end - p), "data_"))
        starts.push_back(at);
    }
    at = nl == std::string::npos ? text.size() : nl + 1;
  }
  std::vector<std::string> out;
  for (size_t i = 0; i < starts.size(); ++i)
    out.push_back(text.substr(starts[i], (i + 1 < starts.size() ? starts[i + 1] : text.size()) - starts[i]));
  return out;
}

inline bool ccdIsSpace(unsigned char c) { return c == ' ' || (unsigned)(c - '\t') <= 4; }
inline bool ccdIsDigit(unsigned char c) { return (unsigned)(c - '0') <= 9; }
inline char ccdToUpper(unsigned char c) { return (unsigned)(c - 'a') <= 25 ? (char)(c - 32) : (char)c; }
inline char ccdToLower(unsigned char c) { return (unsigned)(c - 'A') <= 25 ? (char)(c + 32) : (char)c; }
inline bool ccdIsWord(unsigned char c) {
  return (unsigned)(c - 'a') <= 25 || (unsigned)(c - 'A') <= 25 || (unsigned)(c - '0') <= 9 || c == '_';
}
inline double ccdPow10(int e) {
  static constexpr double kPow10[23] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
    1e20, 1e21, 1e22
  };
  return kPow10[e];
}
inline double ccdFinishDecimal(const char* begin, const char* end, bool neg,
                               uint64_t mant, bool mantExact, bool sawNonZero,
                               int exp10, bool expSafe) {
  if (!sawNonZero) return neg ? -0.0 : 0.0;
  if (mantExact && mant <= 9007199254740991ULL && expSafe && exp10 >= -22 && exp10 <= 22) {
    const double v = exp10 >= 0 ? (double)mant * ccdPow10(exp10) : (double)mant / ccdPow10(-exp10);
    return neg ? -v : v;
  }
#ifndef __APPLE__
  const char* p = (begin < end && (*begin == '+' || *begin == '-')) ? begin + 1 : begin;
  double out = 0.0;
  auto r = std::from_chars(p, end, out);
  if (r.ec == std::errc() && r.ptr == end) return neg ? -out : out;
#endif
  const size_t len = (size_t)(end - begin);
  char buf[64];
  if (len < sizeof(buf)) {
    std::memcpy(buf, begin, len);
    buf[len] = '\0';
    return std::strtod(buf, nullptr);
  }
  std::string tmp(begin, len);
  return std::strtod(tmp.c_str(), nullptr);
}
inline bool ccdParseStrictDouble(std::string_view sv, double& out) {
  const char* const data = sv.data();
  const size_t n = sv.size();
  if (n == 0) return false;
  size_t i = 0;
  bool neg = false;
  if (data[i] == '+' || data[i] == '-') { neg = (data[i] == '-'); ++i; }
  uint64_t mant = 0;
  int sigDigits = 0;
  int exp10 = 0;
  bool mantExact = true;
  bool sawNonZero = false;
  bool any = false;
  while (i < n && ccdIsDigit((unsigned char)data[i])) {
    const unsigned d = (unsigned)(data[i] - '0');
    ++i;
    any = true;
    if (d != 0 || sawNonZero) {
      sawNonZero = true;
      if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; }
      else { mantExact = false; if (exp10 < 10000) ++exp10; }
    }
  }
  if (i < n && data[i] == '.') {
    ++i;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      const unsigned d = (unsigned)(data[i] - '0');
      ++i;
      any = true;
      if (d != 0 || sawNonZero) {
        sawNonZero = true;
        if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; if (exp10 > -10000) --exp10; }
        else { mantExact = false; }
      } else if (exp10 > -10000) {
        --exp10;
      }
    }
  }
  if (!any) return false;
  bool expSafe = (exp10 > -10000 && exp10 < 10000);
  if (i < n && (data[i] == 'e' || data[i] == 'E')) {
    ++i;
    bool eNeg = false;
    if (i < n && (data[i] == '+' || data[i] == '-')) { eNeg = (data[i] == '-'); ++i; }
    const size_t ed = i;
    int eVal = 0;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      if (eVal < 10000) eVal = eVal * 10 + (data[i] - '0');
      else expSafe = false;
      ++i;
    }
    if (i == ed) return false;
    exp10 += eNeg ? -eVal : eVal;
  }
  if (i != n) return false;
  out = ccdFinishDecimal(data, data + n, neg, mant, mantExact, sawNonZero, exp10, expSafe);
  return std::isfinite(out);
}
inline bool ccdPythonFloat(std::string_view sv, double& out) {
  size_t b = 0, e = sv.size();
  while (b < e && (sv[b] == ' ' || sv[b] == '\t')) ++b;
  while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t')) --e;
  if (b == e) return false;
  return ccdParseStrictDouble(sv.substr(b, e - b), out);
}
inline int ccdParseGraphCharge(std::string_view q) {
  const size_t n = q.size();
  if (n == 0) return 0;
  if (n == 1) return ccdIsDigit((unsigned char)q[0]) ? (int)(q[0] - '0') : 0;
  if (n == 2 && (q[0] == '+' || q[0] == '-')) {
    if (!ccdIsDigit((unsigned char)q[1])) return 0;
    const int d = (int)(q[1] - '0');
    return q[0] == '-' ? -d : d;
  }
  double v = NAN;
  if (!ccdParseStrictDouble(q, v) || v < -99.0 || v > 99.0) return 0;
  return (int)std::trunc(v);
}

inline lf::CifLoopView loopViewOf(std::string_view text, std::string_view prefix) {
  lf::CifLoopView loop;
  std::vector<std::pair<std::string_view, size_t>> single;
  bool inHeader = false, inBody = false, loopHeader = false;
  const char* const data = text.data();
  const size_t n = text.size();
  const size_t plen = prefix.size();
  auto hasTagPrefix = [&](std::string_view sv) {
    return sv.size() > plen && sv[plen] == '.' && lf::cif_detail::ciStartsWith(sv, prefix);
  };
  auto isEnd = [&](std::string_view sv) {
    if (sv.empty()) return false;
    if (sv[0] == '_') return true;
    const bool end5 = sv.size() == 5 || (sv.size() > 5 && ccdIsSpace((unsigned char)sv[5]));
    const bool isGlobal = sv.size() >= 7 && lf::cif_detail::ciStartsWith(sv, "global_") &&
                          (sv.size() == 7 || ccdIsSpace((unsigned char)sv[7]));
    return lf::cif_detail::ciStartsWith(sv, "data_") || lf::cif_detail::ciStartsWith(sv, "save_") || isGlobal ||
           (lf::cif_detail::ciStartsWith(sv, "stop_") && end5) || (lf::cif_detail::ciStartsWith(sv, "loop_") && end5);
  };
  auto appendRowTokens = [&](std::string_view sv, size_t curPos) {
    const size_t ncols = loop.columns.size();
    if (!inBody && ncols > 0) {
      const size_t rem = curPos <= n ? n - curPos : 0;
      const size_t estCells = std::min<size_t>(rem / 4 + ncols, ncols * 2048);
      if (estCells > loop.cells.capacity()) loop.cells.reserve(estCells);
    }
    static constexpr uint8_t kCifDelim[256] = {
      0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,
      0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
      1,0,2,3,0,0,0,2,0,0,0,0,0,0,0,0,
    };
    size_t i = 0;
    const char* const td = sv.data();
    const size_t tn = sv.size();
    while (i < tn) {
      const uint8_t cls = kCifDelim[(unsigned char)td[i]];
      if (cls == 1) { ++i; continue; }
      if (cls == 3) break;
      if (cls == 2) {
        const char qc = td[i];
        size_t close = sv.find(qc, i + 1);
        while (close != std::string_view::npos && close + 1 < tn &&
               !ccdIsSpace((unsigned char)td[close + 1]))
          close = sv.find(qc, close + 1);
        if (close != std::string_view::npos) {
          loop.cells.push_back(stripQuotesView(sv.substr(i, close - i + 1)));
          inBody = true;
          i = close + 1;
          continue;
        }
      }
      size_t j = i + 1;
      while (j < tn && kCifDelim[(unsigned char)td[j]] != 1) ++j;
      loop.cells.push_back(stripQuotesView(sv.substr(i, j - i)));
      inBody = true;
      i = j;
    }
  };
  size_t pos = 0;
  while (pos <= n) {
    if (!inHeader && pos < n) {
      const char c0 = data[pos];
      if ((unsigned char)c0 > 32 && c0 != ';' && c0 != 'l' && c0 != 'L' && c0 != '_') {
        const void* nl = std::memchr(data + pos, '\n', n - pos);
        pos = nl ? (size_t)((const char*)nl - data) + 1 : n + 1;
        continue;
      }
    }
    const std::string_view raw = lf::cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw.front() == ';') {
      std::string block(raw.substr(1));
      if (!block.empty() && block.back() == '\r') block.pop_back();
      bool closed = false;
      std::string_view afterClose;
      size_t afterClosePos = pos;
      while (pos <= n) {
        const size_t closeStart = pos;
        const auto next = lf::cif_detail::nextRawLine(text, pos);
        if (!next.empty() && next.front() == ';') {
          closed = true;
          if (next.size() > 1 && ccdIsSpace((unsigned char)next[1])) {
            afterClose = lf::cif_detail::trimView(next.substr(1));
            afterClosePos = closeStart + 1;
          }
          break;
        }
        std::string_view part = next;
        if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
        if (!block.empty()) block += '\n';
        block.append(part.data(), part.size());
      }
      if (!closed) throw std::runtime_error(std::string(prefix) + " has an unterminated mmCIF text field");
      if (!inHeader) {
        if (!afterClose.empty() && afterClose[0] != '#' &&
            (afterClosePos >= n || text[afterClosePos] != ';'))
          pos = afterClosePos;
        continue;
      }
      if (loopHeader) {
        loop.singleStorage.push_back(trimWs(block));
        loop.cells.emplace_back(loop.singleStorage.back());
        inBody = true;
        if (!afterClose.empty() && afterClose[0] != '#') {
          if (isEnd(afterClose)) break;
          appendRowTokens(afterClose, pos);
        }
      } else {
        if (single.empty() || !lf::cif_detail::ciEq(single.back().first, loop.columns.back())) {
          loop.singleStorage.push_back(trimWs(block));
          single.emplace_back(loop.columns.back(), loop.singleStorage.size() - 1);
        }
        if (!afterClose.empty() && afterClose[0] != '#') {
          if (hasTagPrefix(afterClose)) {
            std::string_view rest = afterClose.substr(plen + 1);
            size_t colEnd = 0;
            while (colEnd < rest.size() && !ccdIsSpace((unsigned char)rest[colEnd])) ++colEnd;
            std::string_view colName = rest.substr(0, colEnd);
            if (!colName.empty()) {
              loop.columns.push_back(colName);
              size_t p = colEnd;
              while (p < rest.size() && ccdIsSpace((unsigned char)rest[p])) ++p;
              if (p < rest.size() && rest[p] != '#') {
                std::string joined;
                for (const auto& f : cifFields(std::string(rest.substr(p)))) {
                  if (f[0] == '#') break;
                  if (!joined.empty()) joined += ' ';
                  joined += f;
                }
                if (!joined.empty()) {
                  loop.singleStorage.push_back(stripQuotes(std::move(joined)));
                  single.emplace_back(colName, loop.singleStorage.size() - 1);
                }
              }
            }
          } else if (isEnd(afterClose)) {
            break;
          }
        }
      }
      continue;
    }
    std::vector<std::string_view> tags;
    size_t loopPos = pos;
    if (lf::cif_detail::loopColumns(text, raw, loopPos, tags)) {
      if (!loop.columns.empty()) break;
      if (tags.empty()) { pos = loopPos; continue; }
      if (!hasTagPrefix(tags.front())) {
        if (!lf::cif_detail::rewindEmptyLoopTrailingScalar(text, tags, pos)) pos = loopPos;
        continue;
      }
      pos = loopPos;
      loop.columns.reserve(tags.size());
      for (auto tag : tags) {
        if (!hasTagPrefix(tag)) throw std::runtime_error(std::string(prefix) + ": mixed categories in loop");
        loop.columns.push_back(tag.substr(plen + 1));
      }
      inHeader = true;
      loopHeader = true;
      continue;
    }
    const std::string_view trimmed = lf::cif_detail::trimView(raw);
    if (trimmed.empty() || trimmed[0] == '#') continue;
    if (hasTagPrefix(trimmed)) {
      if (inBody) break;
      if (!inHeader) loop.columns.reserve(16);
      std::string_view rest = trimmed.substr(plen + 1);
      size_t colEnd = 0;
      while (colEnd < rest.size() && !ccdIsSpace((unsigned char)rest[colEnd])) ++colEnd;
      std::string_view colName = rest.substr(0, colEnd);
      if (colName.empty()) continue;
      loop.columns.push_back(colName);
      loopHeader = false;
      inHeader = true;
      size_t p = colEnd;
      while (p < rest.size() && ccdIsSpace((unsigned char)rest[p])) ++p;
      if (p < rest.size() && rest[p] != '#') {
        std::string joined;
        for (const auto& f : cifFields(std::string(rest.substr(p)))) {
          if (f[0] == '#') break;
          if (!joined.empty()) joined += ' ';
          joined += f;
        }
        if (!joined.empty()) {
          single.emplace_back(colName, loop.singleStorage.size());
          loop.singleStorage.push_back(stripQuotes(std::move(joined)));
        }
      }
      continue;
    }
    if (!inHeader) continue;
    if (isEnd(trimmed)) break;
    if (!loopHeader) {
      if (!single.empty() && lf::cif_detail::ciEq(single.back().first, loop.columns.back())) continue;
      auto nextFields = cifFields(std::string(trimmed));
      if (!nextFields.empty() && nextFields[0][0] != '#') {
        single.emplace_back(loop.columns.back(), loop.singleStorage.size());
        loop.singleStorage.push_back(stripQuotes(nextFields[0]));
      }
      continue;
    }
    appendRowTokens(trimmed, pos);
  }
  if (!loop.columns.empty() && loop.cells.size() % loop.columns.size() != 0)
    throw std::runtime_error(std::string(prefix) + " row " + std::to_string(loop.numRows() + 1) +
                             " does not have one value for each of the " + std::to_string(loop.columns.size()) + " columns");
  if (loop.cells.empty() && !single.empty()) {
    loop.cells.reserve(loop.columns.size());
    for (std::string_view item : loop.columns) {
      std::string_view v;
      for (const auto& [k, idx] : single) if (lf::cif_detail::ciEq(k, item)) { v = loop.singleStorage[idx]; break; }
      loop.cells.push_back(v);
    }
  }
  return loop;
}

template <typename Fn>
inline void forEachCategoryLoop(std::string_view tv, size_t startPos, std::string_view keyPrefix, Fn&& onLoop) {
  const size_t n = tv.size();
  for (size_t pos = startPos; pos <= n; ) {
    const size_t lineStart = pos;
    const auto raw = lf::cif_detail::nextRawLine(tv, pos);
    if ((lineStart == 0 || tv[lineStart - 1] == '\n') && !raw.empty() && raw.front() == ';') {
      lf::cif_detail::skipTextField(tv, pos);
      continue;
    }
    const auto line = lf::cif_detail::trimView(raw);
    if (line.empty() || line[0] == '#') continue;
    if (lf::cif_detail::ciStartsWith(line, "loop_") && (line.size() == 5 || ccdIsSpace((unsigned char)line[5]))) {
      std::vector<std::string_view> tags;
      size_t loopPos = pos;
      lf::cif_detail::loopColumns(tv, raw, loopPos, tags);
      if (lf::cif_detail::rewindEmptyLoopTrailingScalar(tv, tags, pos)) continue;
      pos = loopPos;
      if (!tags.empty()) {
        bool allMatch = true;
        for (auto tag : tags) {
          if (!lf::cif_detail::ciStartsWith(tag, keyPrefix)) { allMatch = false; break; }
        }
        if (allMatch && onLoop(lineStart, tags)) return;
      }
    }
  }
}

inline std::string cifValue(const std::string& text, const std::string& key) {
  const std::string_view tv(text);
  const size_t dot = key.find('.');
  const std::string_view keyPrefix = (dot != std::string::npos && dot > 0 && dot + 1 < key.size())
                                         ? std::string_view(key).substr(0, dot + 1)
                                         : std::string_view();
  auto firstValue = [](std::string_view value) {
    return stripQuotes(cifFields(std::string(value)).front());
  };
  size_t firstMatchingLoopPos = std::string_view::npos;
  const size_t n = tv.size();
  for (size_t pos = 0; pos <= n; ) {
    const size_t lineStart = pos;
    const auto raw = lf::cif_detail::nextRawLine(tv, pos);
    if (!raw.empty() && raw.front() == ';') { lf::cif_detail::skipTextField(tv, pos); continue; }
    const auto line = lf::cif_detail::trimView(raw);
    if (line.empty() || line[0] == '#') continue;
    if (lf::cif_detail::ciStartsWith(line, "loop_") && (line.size() == 5 || ccdIsSpace((unsigned char)line[5]))) {
      std::vector<std::string_view> tags;
      size_t loopPos = pos;
      lf::cif_detail::loopColumns(tv, raw, loopPos, tags);
      if (lf::cif_detail::rewindEmptyLoopTrailingScalar(tv, tags, pos)) continue;
      pos = loopPos;
      if (firstMatchingLoopPos == std::string_view::npos && !keyPrefix.empty() && !tags.empty()) {
        bool allMatch = true;
        for (auto tag : tags) {
          if (!lf::cif_detail::ciStartsWith(tag, keyPrefix)) { allMatch = false; break; }
        }
        if (allMatch) firstMatchingLoopPos = lineStart;
      }
      continue;
    }
    if (line[0] != '_' || !lf::cif_detail::ciStartsWith(line, key)) continue;
    if (line.size() > key.size() && !ccdIsSpace((unsigned char)line[key.size()])) continue;
    std::string_view rest = line.substr(key.size());
    while (!rest.empty() && ccdIsSpace((unsigned char)rest.front())) rest.remove_prefix(1);
    if (!rest.empty() && rest.front() != '#') return firstValue(rest);
    while (pos <= n) {
      const size_t saved = pos;
      const auto next = lf::cif_detail::nextRawLine(tv, pos);
      if (!next.empty() && next.front() == ';') {
        std::string block(next.substr(1));
        if (!block.empty() && block.back() == '\r') block.pop_back();
        bool closed = false;
        while (pos <= n) {
          const auto nl = lf::cif_detail::nextRawLine(tv, pos);
          if (!nl.empty() && nl.front() == ';') { closed = true; break; }
          std::string_view part = nl;
          if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
          if (!block.empty()) block += '\n';
          block.append(part.data(), part.size());
        }
        if (!closed) throw std::runtime_error(key + " has an unterminated mmCIF semicolon text block");
        return trimWs(block);
      }
      const auto nextTrimmed = lf::cif_detail::trimView(next);
      if (nextTrimmed.empty() || nextTrimmed[0] == '#') continue;
      const bool nextLoop = lf::cif_detail::ciStartsWith(nextTrimmed, "loop_") &&
                            (nextTrimmed.size() == 5 || ccdIsSpace((unsigned char)nextTrimmed[5]));
      if (nextTrimmed[0] == '_' || nextLoop || lf::cif_detail::ciStartsWith(nextTrimmed, "data_")) {
        pos = saved;
        break;
      }
      return firstValue(nextTrimmed);
    }
  }
  if (firstMatchingLoopPos != std::string_view::npos) {
    const std::string_view prefix = std::string_view(key).substr(0, dot);
    const std::string_view field = std::string_view(key).substr(dot + 1);
    std::string found;
    forEachCategoryLoop(tv, firstMatchingLoopPos, keyPrefix,
                        [&](size_t loopStart, const std::vector<std::string_view>& loopTags) -> bool {
                                          bool hasField = false;
                                          for (auto tag : loopTags) {
                                            if (lf::cif_detail::ciEq(tag.substr(keyPrefix.size()), field)) {
                                              hasField = true;
                                              break;
                                            }
                                          }
                                          if (!hasField) return false;
                                          const lf::CifLoopView loop = loopViewOf(tv.substr(loopStart), prefix);
                                          if (loop.numRows() > 0) {
                                            for (size_t idx = 0; idx < loop.columns.size(); ++idx) {
                                              if (lf::cif_detail::ciEq(loop.columns[idx], field)) {
                                                found = std::string(loop.cell(0, idx));
                                                return true;
                                              }
                                            }
                                          }
                                          return false;
                                        });
    return found;
  }
  return "";
}

inline int elementNumber(const std::string& symbol) {
  static const std::array<std::array<int, 27>, 26> table = [] {
    std::array<std::array<int, 27>, 26> t{};
    const auto& s = lf::elementSymbols();
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i].size() == 1 && s[i][0] >= 'A' && s[i][0] <= 'Z') t[s[i][0] - 'A'][0] = (int)i + 1;
      else if (s[i].size() == 2 && s[i][0] >= 'A' && s[i][0] <= 'Z' && s[i][1] >= 'A' && s[i][1] <= 'Z')
        t[s[i][0] - 'A'][s[i][1] - 'A' + 1] = (int)i + 1;
    }
    return t;
  }();
  if (symbol.size() == 1 && symbol[0] >= 'A' && symbol[0] <= 'Z') return table[symbol[0] - 'A'][0];
  if (symbol.size() == 2 && symbol[0] >= 'A' && symbol[0] <= 'Z' && symbol[1] >= 'A' && symbol[1] <= 'Z')
    return table[symbol[0] - 'A'][symbol[1] - 'A' + 1];
  const auto& s = lf::elementSymbols();
  for (size_t i = 0; i < s.size(); ++i) if (s[i] == symbol) return (int)i + 1;
  return 0;
}
inline double parseFloatView(std::string_view text) {
  const char* const data = text.data();
  const size_t n = text.size();
  size_t i = 0;
  while (i < n && ccdIsSpace((unsigned char)data[i])) ++i;
  const size_t start = i;
  bool neg = false;
  if (i < n && (data[i] == '+' || data[i] == '-')) { neg = (data[i] == '-'); ++i; }
  if (n - i >= 8 && std::memcmp(data + i, "Infinity", 8) == 0) return neg ? -INFINITY : INFINITY;
  uint64_t mant = 0;
  int sigDigits = 0;
  int exp10 = 0;
  bool mantExact = true;
  bool sawNonZero = false;
  bool any = false;
  while (i < n && ccdIsDigit((unsigned char)data[i])) {
    const unsigned d = (unsigned)(data[i] - '0');
    ++i;
    any = true;
    if (d != 0 || sawNonZero) {
      sawNonZero = true;
      if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; }
      else { mantExact = false; if (exp10 < 10000) ++exp10; }
    }
  }
  if (i < n && data[i] == '.') {
    ++i;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      const unsigned d = (unsigned)(data[i] - '0');
      ++i;
      any = true;
      if (d != 0 || sawNonZero) {
        sawNonZero = true;
        if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; if (exp10 > -10000) --exp10; }
        else { mantExact = false; }
      } else if (exp10 > -10000) {
        --exp10;
      }
    }
  }
  if (!any) return NAN;
  bool expSafe = (exp10 > -10000 && exp10 < 10000);
  if (i < n && (data[i] == 'e' || data[i] == 'E')) {
    const size_t save = i++;
    bool eNeg = false;
    if (i < n && (data[i] == '+' || data[i] == '-')) { eNeg = (data[i] == '-'); ++i; }
    const size_t ed = i;
    int eVal = 0;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      if (eVal < 10000) eVal = eVal * 10 + (data[i] - '0');
      else expSafe = false;
      ++i;
    }
    if (i == ed) i = save;
    else exp10 += eNeg ? -eVal : eVal;
  }
  return ccdFinishDecimal(data + start, data + i, neg, mant, mantExact, sawNonZero, exp10, expSafe);
}
inline std::string upperView(std::string_view sv) {
  std::string out(sv);
  for (auto& c : out) c = ccdToUpper((unsigned char)c);
  return out;
}
inline int elementNumberView(std::string_view sym) {
  if (sym.size() == 1) {
    char c0 = ccdToUpper((unsigned char)sym[0]);
    if (c0 >= 'A' && c0 <= 'Z') return elementNumber(std::string(1, c0));
  } else if (sym.size() == 2) {
    char c0 = ccdToUpper((unsigned char)sym[0]), c1 = ccdToUpper((unsigned char)sym[1]);
    if (c0 >= 'A' && c0 <= 'Z' && c1 >= 'A' && c1 <= 'Z') return elementNumber(std::string({c0, c1}));
  }
  return elementNumber(upperView(sym));
}

inline lf::ChemCompMeta scanChemCompMeta(std::string_view text) {
  lf::ChemCompMeta meta;
  bool haveId = false, haveParent = false, haveType = false, haveLetter = false;
  auto checkGlycan = [&](std::string_view tv) {
    if (tv.empty() || tv == "?" || tv == ".") return;
    constexpr std::string_view kSac = "saccharide";
    if (tv.size() < kSac.size()) return;
    const size_t limit = tv.size() - kSac.size();
    for (size_t p = 0; p <= limit; ++p) {
      if (ccdToLower((unsigned char)tv[p]) != 's') continue;
      bool ok = true;
      for (size_t k = 1; k < kSac.size(); ++k)
        if (ccdToLower((unsigned char)tv[p + k]) != kSac[k]) { ok = false; break; }
      if (!ok) continue;
      const bool leftOk = (p == 0 || !ccdIsWord((unsigned char)tv[p - 1]));
      const bool rightOk = (p + kSac.size() >= tv.size() || !ccdIsWord((unsigned char)tv[p + kSac.size()]));
      if (leftOk && rightOk) { meta.glycan = true; break; }
    }
  };
  auto ciEq = [](std::string_view a, std::string_view b) {
    return a.size() == b.size() && lf::cif_detail::ciStartsWith(a, b);
  };
  auto assignField = [&](int which, std::string val) {
    if (which == 1) { haveId = true; meta.code = std::move(val); }
    else if (which == 2) { haveParent = true; meta.parent = std::move(val); }
    else if (which == 3) { haveType = true; checkGlycan(val); meta.type = std::move(val); }
    else if (which == 4) { haveLetter = true; meta.oneLetter = std::move(val); }
  };
  constexpr std::string_view kPrefix = "_chem_comp.";
  const size_t n = text.size();
  size_t firstChemCompLoopPos = std::string_view::npos;
  size_t pos = 0;
  while (pos <= n) {
    const size_t lineStart = pos;
    const std::string_view raw = lf::cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw.front() == ';') { lf::cif_detail::skipTextField(text, pos); continue; }
    std::vector<std::string_view> tags;
    size_t loopPos = pos;
    if (lf::cif_detail::loopColumns(text, raw, loopPos, tags)) {
      if (lf::cif_detail::rewindEmptyLoopTrailingScalar(text, tags, pos)) continue;
      pos = loopPos;
      if (firstChemCompLoopPos == std::string_view::npos && !tags.empty()) {
        bool allMatch = true;
        for (auto tag : tags) {
          if (!lf::cif_detail::ciStartsWith(tag, kPrefix)) { allMatch = false; break; }
        }
        if (allMatch) firstChemCompLoopPos = lineStart;
      }
      continue;
    }
    const std::string_view trimmed = lf::cif_detail::trimView(raw);
    if (trimmed.empty() || trimmed[0] != '_') continue;
    size_t kEnd = 0;
    while (kEnd < trimmed.size() && !ccdIsSpace((unsigned char)trimmed[kEnd])) ++kEnd;
    const std::string_view tag = trimmed.substr(0, kEnd);
    if (tag.size() <= kPrefix.size() || !lf::cif_detail::ciStartsWith(tag, kPrefix)) continue;
    const std::string_view suf = tag.substr(kPrefix.size());
    int which = 0;
    if (!haveId && ciEq(suf, "id")) which = 1;
    else if (!haveParent && ciEq(suf, "mon_nstd_parent_comp_id")) which = 2;
    else if (!haveType && ciEq(suf, "type")) which = 3;
    else if (!haveLetter && ciEq(suf, "one_letter_code")) which = 4;
    if (!which) continue;
    size_t vStart = kEnd;
    while (vStart < trimmed.size() && ccdIsSpace((unsigned char)trimmed[vStart])) ++vStart;
    if (vStart < trimmed.size() && trimmed[vStart] != '#') {
      std::string_view rest = trimmed.substr(vStart);
      std::string_view tok;
      if (rest[0] == '\'' || rest[0] == '"') {
        const char qc = rest[0];
        size_t close = rest.find(qc, 1);
        while (close != std::string_view::npos && close + 1 < rest.size() && !ccdIsSpace((unsigned char)rest[close + 1]))
          close = rest.find(qc, close + 1);
        if (close != std::string_view::npos) tok = rest.substr(1, close - 1);
        else {
          size_t j = 0;
          while (j < rest.size() && !ccdIsSpace((unsigned char)rest[j])) ++j;
          tok = stripQuotesView(rest.substr(0, j));
        }
      } else {
        size_t j = 0;
        while (j < rest.size() && !ccdIsSpace((unsigned char)rest[j])) ++j;
        tok = stripQuotesView(rest.substr(0, j));
      }
      assignField(which, std::string(tok));
      if (haveId && haveParent && haveType && haveLetter) break;
      continue;
    }
    while (pos <= n) {
      const size_t saved = pos;
      const auto next = lf::cif_detail::nextRawLine(text, pos);
      if (!next.empty() && next.front() == ';') {
        std::string block(next.substr(1));
        if (!block.empty() && block.back() == '\r') block.pop_back();
        bool closed = false;
        std::string_view afterClose;
        size_t afterClosePos = pos;
        while (pos <= n) {
          const size_t closeStart = pos;
          const auto nl = lf::cif_detail::nextRawLine(text, pos);
          if (!nl.empty() && nl.front() == ';') {
            closed = true;
            if (nl.size() > 1 && ccdIsSpace((unsigned char)nl[1])) {
              afterClose = lf::cif_detail::trimView(nl.substr(1));
              afterClosePos = closeStart + 1;
            }
            break;
          }
          std::string_view part = nl;
          if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
          if (!block.empty()) block += '\n';
          block.append(part.data(), part.size());
        }
        if (!closed) throw std::runtime_error("_chem_comp has an unterminated mmCIF semicolon text block");
        if (!afterClose.empty() && afterClose[0] != '#' &&
            (afterClosePos >= n || text[afterClosePos] != ';'))
          pos = afterClosePos;
        assignField(which, trimWs(block));
        break;
      }
      const auto nextTrimmed = lf::cif_detail::trimView(next);
      if (nextTrimmed.empty() || nextTrimmed[0] == '#') continue;
      const bool nextLoop = lf::cif_detail::ciStartsWith(nextTrimmed, "loop_") &&
                            (nextTrimmed.size() == 5 || ccdIsSpace((unsigned char)nextTrimmed[5]));
      if (nextTrimmed[0] == '_' || nextLoop || lf::cif_detail::ciStartsWith(nextTrimmed, "data_")) {
        pos = saved;
        break;
      }
      auto nextFields = cifFields(std::string(nextTrimmed));
      if (!nextFields.empty() && nextFields[0][0] != '#')
        assignField(which, stripQuotes(nextFields[0]));
      break;
    }
    if (haveId && haveParent && haveType && haveLetter) break;
  }
  if (firstChemCompLoopPos != std::string_view::npos && !(haveId && haveParent && haveType && haveLetter)) {
    forEachCategoryLoop(
        text, firstChemCompLoopPos, kPrefix,
        [&](size_t loopStart, const std::vector<std::string_view>& loopTags) -> bool {
          bool hasNeeded = false;
          for (auto tag : loopTags) {
            const std::string_view col = tag.substr(kPrefix.size());
            if ((!haveId && ciEq(col, "id")) ||
                (!haveParent && ciEq(col, "mon_nstd_parent_comp_id")) ||
                (!haveType && ciEq(col, "type")) ||
                (!haveLetter && ciEq(col, "one_letter_code"))) {
              hasNeeded = true;
              break;
            }
          }
          if (!hasNeeded) return false;
          const lf::CifLoopView loop = loopViewOf(text.substr(loopStart), "_chem_comp");
          if (loop.numRows() > 0) {
            for (size_t idx = 0; idx < loop.columns.size(); ++idx) {
              const std::string_view col = loop.columns[idx];
              if (!haveId && ciEq(col, "id")) assignField(1, std::string(loop.cell(0, idx)));
              else if (!haveParent && ciEq(col, "mon_nstd_parent_comp_id")) assignField(2, std::string(loop.cell(0, idx)));
              else if (!haveType && ciEq(col, "type")) assignField(3, std::string(loop.cell(0, idx)));
              else if (!haveLetter && ciEq(col, "one_letter_code")) assignField(4, std::string(loop.cell(0, idx)));
            }
          }
          return haveId && haveParent && haveType && haveLetter;
        });
  }
  return meta;
}

inline lf::Component parseCcdComponentView(std::string_view text, bool annotated = false,
                                           lf::CcdCoordinates coordinates = lf::CcdCoordinates::CentredRounded) {
  lf::ChemCompMeta meta = scanChemCompMeta(text);
  lf::CifLoopView bondLoop;
  bool haveBondLoop = false;
  if (annotated) {
    bondLoop = loopViewOf(text, "_chem_comp_bond");
    haveBondLoop = true;
    lf::rejectDeclaredCcdMetalBondsWithId(bondLoop, meta.code);
  }
  lf::Component c;
  c.code = std::move(meta.code);
  if (c.code.empty() || c.code == "?" || c.code == ".") throw std::runtime_error("this mmCIF has no _chem_comp.id");
  lf::CifLoopView atomLoop = loopViewOf(text, "_chem_comp_atom");
  const size_t nAtomRows = atomLoop.numRows();
  const int cAtomId = atomLoop.col("atom_id"), cTypeSym = atomLoop.col("type_symbol"), cCharge = atomLoop.col("charge"),
            cLeaving = atomLoop.col("pdbx_leaving_atom_flag"), cStereo = atomLoop.col("pdbx_stereo_config");
  const int cIdeal[3] = {atomLoop.col("pdbx_model_Cartn_x_ideal"), atomLoop.col("pdbx_model_Cartn_y_ideal"), atomLoop.col("pdbx_model_Cartn_z_ideal")};
  const int cModel[3] = {atomLoop.col("model_Cartn_x"), atomLoop.col("model_Cartn_y"), atomLoop.col("model_Cartn_z")};
  auto isHydrogenSym = [](std::string_view sym) {
    return sym.size() == 1 && (sym[0] == 'H' || sym[0] == 'h' || sym[0] == 'D' || sym[0] == 'd');
  };
  const bool hasIdealCols = cIdeal[0] >= 0 && cIdeal[1] >= 0 && cIdeal[2] >= 0;
  const bool hasModelCols = cModel[0] >= 0 && cModel[1] >= 0 && cModel[2] >= 0;
  const size_t nAtomCols = atomLoop.columns.size();
  const std::string_view* const atomCells = atomLoop.cells.data();

  std::vector<size_t> heavyIdx;
  heavyIdx.reserve(nAtomRows);
  for (size_t r = 0; r < nAtomRows; ++r) {
    if (cTypeSym < 0 || !isHydrogenSym(atomCells[r * nAtomCols + (size_t)cTypeSym])) heavyIdx.push_back(r);
  }
  if (heavyIdx.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  const bool monatomic = heavyIdx.size() == 1;

  bool ideal = hasIdealCols;
  bool conformerReady = false;
  std::vector<std::array<double, 3>> allCoords;
  std::vector<std::array<double, 3>> heavyCoords;
  auto tryAllRowsStrict = [&](const int cols[3]) -> bool {
    allCoords.resize(nAtomRows);
    for (size_t r = 0; r < nAtomRows; ++r) {
      const std::string_view* row = atomCells + r * nAtomCols;
      if (!ccdPythonFloat(row[cols[0]], allCoords[r][0]) ||
          !ccdPythonFloat(row[cols[1]], allCoords[r][1]) ||
          !ccdPythonFloat(row[cols[2]], allCoords[r][2])) {
        return false;
      }
    }
    return true;
  };
  const bool reuseIdeal = hasIdealCols && tryAllRowsStrict(cIdeal);
  bool reuseModel = false;
  if (reuseIdeal) {
    ideal = true;
    conformerReady = true;
  } else {
    if (hasIdealCols) {
      heavyCoords.resize(heavyIdx.size(), {NAN, NAN, NAN});
      for (size_t h = 0; h < heavyIdx.size(); ++h) {
        const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
        for (int a = 0; a < 3; ++a) {
          const double v = parseFloatView(row[cIdeal[a]]);
          heavyCoords[h][a] = v;
          if (!std::isfinite(v)) ideal = false;
        }
      }
    }
    if (!ideal) {
      if (hasModelCols && tryAllRowsStrict(cModel)) {
        reuseModel = true;
        conformerReady = true;
      } else {
        heavyCoords.resize(heavyIdx.size(), {NAN, NAN, NAN});
        for (size_t h = 0; h < heavyIdx.size(); ++h) {
          const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
          for (int a = 0; a < 3; ++a) heavyCoords[h][a] = cModel[a] >= 0 ? parseFloatView(row[cModel[a]]) : NAN;
        }
      }
    } else if (hasModelCols && tryAllRowsStrict(cModel)) {
      conformerReady = true;
    }
  }
  const bool useAllForHeavy = reuseIdeal || reuseModel;
  double centre[3] = {0, 0, 0};
  if (!monatomic) {
    if (useAllForHeavy) {
      for (size_t h = 0; h < heavyIdx.size(); ++h) {
        const auto& p = allCoords[heavyIdx[h]];
        centre[0] += p[0]; centre[1] += p[1]; centre[2] += p[2];
      }
    } else {
      for (size_t h = 0; h < heavyIdx.size(); ++h) {
        const auto& p = heavyCoords[h];
        centre[0] += p[0]; centre[1] += p[1]; centre[2] += p[2];
      }
    }
    centre[0] /= (double)heavyIdx.size();
    centre[1] /= (double)heavyIdx.size();
    centre[2] /= (double)heavyIdx.size();
  }
  auto coordinate = [&](size_t h, int axis) {
    const char* axes[3] = {"x", "y", "z"};
    const double parsed = useAllForHeavy ? allCoords[heavyIdx[h]][axis] : heavyCoords[h][axis];
    if (monatomic) return 0.0;
    const double centred = parsed - centre[axis];
    const bool fits = std::isfinite(parsed) && std::fabs(parsed) <= (double)FLT_MAX &&
                      std::isfinite(centred) && std::fabs(centred) <= (double)FLT_MAX;
    if (fits) return ideal && coordinates == lf::CcdCoordinates::RawIdeal ? parsed : lf::jsRound(centred * 1000) / 1000;
    throw std::runtime_error(c.code + " has no usable " + axes[axis] + " coordinate");
  };

  struct NameSlot { std::string_view key; int val = -1; };
  size_t mapCap = 16;
  while (mapCap < heavyIdx.size() * 2) mapCap <<= 1;
  const size_t mapMask = mapCap - 1;
  NameSlot stackMap[256];
  std::vector<NameSlot> heapMap;
  NameSlot* byNameData = stackMap;
  if (mapCap > 256) {
    heapMap.assign(mapCap, NameSlot{});
    byNameData = heapMap.data();
  } else {
    for (size_t k = 0; k < mapCap; ++k) byNameData[k].val = -1;
  }
  auto hashName = [](std::string_view sv) -> uint32_t {
    uint32_t h = 2166136261u;
    for (unsigned char ch : sv) { h ^= ch; h *= 16777619u; }
    return h;
  };

  c.atoms.reserve(heavyIdx.size());
  for (size_t h = 0; h < heavyIdx.size(); ++h) {
    const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
    lf::CompAtom a;
    const std::string_view nameView = cAtomId >= 0 ? row[cAtomId] : std::string_view();
    a.name.assign(nameView.data(), nameView.size());
    size_t slot = hashName(nameView) & mapMask;
    while (byNameData[slot].val != -1 && byNameData[slot].key != nameView) slot = (slot + 1) & mapMask;
    byNameData[slot].key = nameView;
    byNameData[slot].val = (int)c.atoms.size();
    const std::string_view symView = cTypeSym >= 0 ? row[cTypeSym] : std::string_view();
    a.element = elementNumberView(symView);
    if (annotated && !a.element && !(symView.size() == 1 && (symView[0] == 'X' || symView[0] == 'x')))
      throw std::runtime_error(c.code + ": no atomic number for element " + std::string(symView));
    double q = cCharge >= 0 ? parseFloatView(row[cCharge]) : 0.0;
    a.charge = (std::isnan(q) || q == 0) ? 0 : q;
    if (std::fabs(a.charge) > 100) throw std::runtime_error(c.code + ": no formal charge: " + std::string(row[cCharge]));
    const std::string_view lv = cLeaving >= 0 ? row[cLeaving] : std::string_view();
    a.leaving = lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y');
    const std::string_view st = cStereo >= 0 ? row[cStereo] : std::string_view();
    a.stereo = st.size() == 1 && (st[0] == 'R' || st[0] == 'r' || st[0] == 'S' || st[0] == 's');
    a.x = coordinate(h, 0); a.y = coordinate(h, 1); a.z = coordinate(h, 2);
    c.atoms.push_back(std::move(a));
  }
  if (c.atoms.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  if (!haveBondLoop) bondLoop = loopViewOf(text, "_chem_comp_bond");
  const size_t nBondRows = bondLoop.numRows();
  const size_t nBondCols = bondLoop.columns.size();
  const std::string_view* const bondCells = bondLoop.cells.data();
  const int bAtom1 = bondLoop.col("atom_id_1"), bAtom2 = bondLoop.col("atom_id_2"),
            bArom = bondLoop.col("pdbx_aromatic_flag"), bOrder = bondLoop.col("value_order"),
            bStereo = bondLoop.col("pdbx_stereo_config");
  auto lookupAtom = [&](std::string_view key) -> int {
    size_t slot = hashName(key) & mapMask;
    while (byNameData[slot].val != -1) {
      if (byNameData[slot].key == key) return byNameData[slot].val;
      slot = (slot + 1) & mapMask;
    }
    return -1;
  };
  auto bondOrderInt = [](std::string_view ord) -> int {
    if (ord.size() == 4) {
      char u[4] = {ccdToUpper((unsigned char)ord[0]), ccdToUpper((unsigned char)ord[1]),
                   ccdToUpper((unsigned char)ord[2]), ccdToUpper((unsigned char)ord[3])};
      if (std::memcmp(u, "DOUB", 4) == 0) return 2;
      if (std::memcmp(u, "TRIP", 4) == 0) return 3;
      if (std::memcmp(u, "QUAD", 4) == 0) return 4;
    }
    return 1;
  };
  if (bAtom1 >= 0 && bAtom2 >= 0) c.bonds.reserve(nBondRows);
  c.graph.bonds.reserve(nBondRows);
  c.graph.aromatic.reserve(nBondRows);
  for (size_t r = 0; r < nBondRows; ++r) {
    const std::string_view* row = bondCells + r * nBondCols;
    const std::string_view a1 = bAtom1 >= 0 ? row[bAtom1] : std::string_view();
    const std::string_view a2 = bAtom2 >= 0 ? row[bAtom2] : std::string_view();
    const std::string_view ov = bOrder >= 0 ? row[bOrder] : std::string_view("SING");
    const std::string_view av = bArom >= 0 ? row[bArom] : std::string_view();
    const bool aromatic = av.size() == 1 && (av[0] == 'Y' || av[0] == 'y');
    const std::string_view sv = bStereo >= 0 ? row[bStereo] : std::string_view();
    const char stereo = bStereo < 0 || sv.empty() || sv == "?" || sv == "." ? (char)0
                      : sv.size() == 1 && (sv[0] == 'E' || sv[0] == 'e') ? 'E'
                      : sv.size() == 1 && (sv[0] == 'Z' || sv[0] == 'z') ? 'Z' : 'N';
    if (bAtom1 >= 0 && bAtom2 >= 0) {
      const int f = lookupAtom(a1), t = lookupAtom(a2);
      if (f >= 0 && t >= 0) {
        const int o = bOrder < 0 ? 1 : bondOrderInt(ov);
        c.bonds.push_back({f, t, aromatic ? 4 : o, stereo});
      }
    }
    c.graph.bonds.push_back({std::string(a1), std::string(a2), upperView(ov)});
    c.graph.aromatic.push_back(aromatic);
  }
  if (!meta.parent.empty() && meta.parent != "?" && meta.parent != ".") {
    c.parent = upper(meta.parent.substr(0, meta.parent.find(',')));
  }
  if (!meta.type.empty() && meta.type != "?" && meta.type != ".") {
    c.type = upper(std::move(meta.type));
  }
  c.graph.fromCcd = true;
  if (conformerReady) {
    c.graph.conformer = std::move(allCoords);
    c.graph.hasConformer = true;
  }
  c.graph.names.reserve(nAtomRows);
  c.graph.elements.reserve(nAtomRows);
  c.graph.leaving.reserve(nAtomRows);
  c.graph.charges.reserve(nAtomRows);
  for (size_t r = 0; r < nAtomRows; ++r) {
    const std::string_view* row = atomCells + r * nAtomCols;
    c.graph.names.emplace_back(cAtomId >= 0 ? row[cAtomId] : std::string_view());
    c.graph.elements.emplace_back(cTypeSym >= 0 ? row[cTypeSym] : std::string_view());
    const std::string_view lv = cLeaving >= 0 ? row[cLeaving] : std::string_view();
    c.graph.leaving.push_back(lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y'));
    const std::string_view q = cCharge >= 0 ? row[cCharge] : std::string_view("0");
    c.graph.charges.push_back(ccdParseGraphCharge(q));
  }
  if (!meta.oneLetter.empty() && meta.oneLetter != "?" && meta.oneLetter != ".") {
    c.oneLetter = upper(std::move(meta.oneLetter));
  }
  c.glycan = meta.glycan;
  return c;
}

inline lf::Component ligandChain(const std::vector<lf::Component>& components) {
  if (components.size() == 1) return components[0];
  lf::Component out;
  for (auto& comp : components) {
    int from = (int)out.atoms.size();
    out.residues.push_back({comp.code, from, (int)comp.atoms.size(), comp.glycan, comp.graph, comp.type, comp.oneLetter, comp.fromUser});
    out.atoms.insert(out.atoms.end(), comp.atoms.begin(), comp.atoms.end());
    for (auto& b : comp.bonds) out.bonds.push_back({b.from + from, b.to + from, b.order, b.stereo});
    out.code += (out.code.empty() ? "" : "-") + comp.code;
    out.fromUser |= comp.fromUser;
  }
  return out;
}

inline char parentLetter(const std::string& parent, const std::string& kind) {
  if (parent.empty()) return 0;
  if (kind == "protein") {
    static const std::map<std::string, char> amino = {{"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'},
      {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'}, {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'},
      {"MET", 'M'}, {"PHE", 'F'}, {"PRO", 'P'}, {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
    auto it = amino.find(parent);
    return it == amino.end() ? 0 : it->second;
  }
  if (kind == "dna") {
    static const std::map<std::string, char> deoxy = {{"DA", 'A'}, {"DC", 'C'}, {"DG", 'G'}, {"DT", 'T'}};
    auto it = deoxy.find(parent);
    return it == deoxy.end() ? 0 : it->second;
  }
  return parent == "A" || parent == "C" || parent == "G" || parent == "U" ? parent[0] : 0;
}

inline lf::Component polymerResidue(const lf::Component& comp, bool isTerminal, const std::string& terminalAtom) {
  lf::Component out;
  out.code = comp.code;
  out.parent = comp.parent;
  out.type = comp.type;
  out.oneLetter = comp.oneLetter;
  out.graph = comp.graph; out.standard = comp.standard;
  std::vector<int> renumbered(comp.atoms.size(), -1);
  int next = 0;
  for (size_t i = 0; i < comp.atoms.size(); ++i) {
    bool keep = !comp.atoms[i].leaving || (isTerminal && comp.atoms[i].name == terminalAtom);
    if (!keep) continue;
    renumbered[i] = next++;
    lf::CompAtom a = comp.atoms[i];
    a.componentSlot = (int)i;
    out.atoms.push_back(a);
  }
  for (auto& b : comp.bonds)
    if (renumbered[b.from] >= 0 && renumbered[b.to] >= 0) out.bonds.push_back({renumbered[b.from], renumbered[b.to], b.order, b.stereo});
  return out;
}

}  // namespace ref_ccd

// ============================================================================
// Bit-exact comparators
// ============================================================================
void assertGraphEq(const lf::CompGraph& a, const lf::CompGraph& b, const std::string& ctx) {
  if (a.fromCcd != b.fromCcd || a.hasConformer != b.hasConformer ||
      a.names != b.names || a.elements != b.elements ||
      a.leaving != b.leaving || a.charges != b.charges ||
      a.bonds != b.bonds || a.aromatic != b.aromatic ||
      a.conformer.size() != b.conformer.size())
    fail(ctx + ": CompGraph metadata mismatch");
  for (size_t i = 0; i < a.conformer.size(); ++i) {
    for (int k = 0; k < 3; ++k) {
      if (!dblBitExact(a.conformer[i][k], b.conformer[i][k]))
        fail(ctx + ": CompGraph conformer bit mismatch at atom " + std::to_string(i));
    }
  }
}

void assertComponentEq(const lf::Component& a, const lf::Component& b, const std::string& ctx) {
  if (a.code != b.code || a.parent != b.parent || a.type != b.type || a.oneLetter != b.oneLetter ||
      a.smiles != b.smiles || a.smilesText != b.smilesText || a.glycan != b.glycan ||
      a.standard != b.standard || a.fromUser != b.fromUser ||
      a.atoms.size() != b.atoms.size() || a.bonds.size() != b.bonds.size() ||
      a.residues.size() != b.residues.size())
    fail(ctx + ": Component header/size mismatch");
  for (size_t i = 0; i < a.atoms.size(); ++i) {
    const auto& x = a.atoms[i];
    const auto& y = b.atoms[i];
    if (x.name != y.name || x.element != y.element || !dblBitExact(x.charge, y.charge) ||
        x.leaving != y.leaving || x.stereo != y.stereo ||
        !dblBitExact(x.x, y.x) || !dblBitExact(x.y, y.y) || !dblBitExact(x.z, y.z) ||
        x.componentSlot != y.componentSlot)
      fail(ctx + ": CompAtom bit mismatch at " + std::to_string(i));
  }
  for (size_t i = 0; i < a.bonds.size(); ++i) {
    const auto& x = a.bonds[i];
    const auto& y = b.bonds[i];
    if (x.from != y.from || x.to != y.to || x.order != y.order || x.stereo != y.stereo)
      fail(ctx + ": CompBond mismatch at " + std::to_string(i));
  }
  for (size_t i = 0; i < a.residues.size(); ++i) {
    const auto& x = a.residues[i];
    const auto& y = b.residues[i];
    if (x.code != y.code || x.from != y.from || x.count != y.count || x.glycan != y.glycan ||
        x.type != y.type || x.oneLetter != y.oneLetter || x.fromUser != y.fromUser)
      fail(ctx + ": CompPart mismatch at " + std::to_string(i));
    assertGraphEq(x.graph, y.graph, ctx + ".res" + std::to_string(i));
  }
  assertGraphEq(a.graph, b.graph, ctx);
}

void assertLoopViewEq(const lf::CifLoopView& a, const lf::CifLoopView& b, const std::string& ctx) {
  if (a.columns != b.columns || a.cells != b.cells)
    fail(ctx + ": CifLoopView mismatch");
}

void assertParseParity(std::string_view cif, bool annotated, lf::CcdCoordinates coords, const std::string& ctx) {
  bool refThrew = false, optThrew = false;
  std::string refErr, optErr;
  lf::Component refC, optC;
  try {
    refC = ref_ccd::parseCcdComponentView(cif, annotated, coords);
  } catch (const std::exception& e) {
    refThrew = true;
    refErr = e.what();
  }
  try {
    optC = lf::parseCcdComponentView(cif, annotated, coords);
  } catch (const std::exception& e) {
    optThrew = true;
    optErr = e.what();
  }
  if (refThrew != optThrew)
    fail(ctx + ": throw mismatch (ref=" + (refThrew ? refErr : "OK") + ", opt=" + (optThrew ? optErr : "OK") + ")");
  if (refThrew) {
    if (refErr != optErr)
      fail(ctx + ": error message mismatch (ref='" + refErr + "', opt='" + optErr + "')");
    return;
  }
  assertComponentEq(optC, refC, ctx);
}

std::string makeRealisticCcd(const std::string& id, int nHeavy, int nH, bool withTail) {
  std::string s;
  s.reserve((size_t)(nHeavy + nH) * 180 + (withTail ? 4096 : 256));
  s += "data_" + id + "\n#\n";
  s += "_chem_comp.id                                    " + id + "\n";
  s += "_chem_comp.name                                  \"SYNTHETIC REALISTIC COMPOUND\"\n";
  s += "_chem_comp.type                                  NON-POLYMER\n";
  s += "_chem_comp.pdbx_type                             HETAIN\n";
  s += "_chem_comp.formula                               \"C20 H30 N4 O6 S\"\n";
  s += "_chem_comp.mon_nstd_parent_comp_id               ?\n";
  s += "_chem_comp.pdbx_synonyms                         ?\n";
  s += "_chem_comp.pdbx_formal_charge                    0\n";
  s += "_chem_comp.pdbx_initial_date                     2020-01-15\n";
  s += "_chem_comp.pdbx_modified_date                    2024-06-01\n";
  s += "_chem_comp.pdbx_ambiguous_flag                   N\n";
  s += "_chem_comp.pdbx_release_status                   REL\n";
  s += "_chem_comp.formula_weight                        454.542\n";
  s += "_chem_comp.one_letter_code                       ?\n";
  s += "_chem_comp.three_letter_code                     " + id + "\n";
  s += "#\nloop_\n";
  s += "_chem_comp_atom.comp_id\n";
  s += "_chem_comp_atom.atom_id\n";
  s += "_chem_comp_atom.alt_atom_id\n";
  s += "_chem_comp_atom.type_symbol\n";
  s += "_chem_comp_atom.charge\n";
  s += "_chem_comp_atom.pdbx_align\n";
  s += "_chem_comp_atom.pdbx_aromatic_flag\n";
  s += "_chem_comp_atom.pdbx_leaving_atom_flag\n";
  s += "_chem_comp_atom.pdbx_stereo_config\n";
  s += "_chem_comp_atom.model_Cartn_x\n";
  s += "_chem_comp_atom.model_Cartn_y\n";
  s += "_chem_comp_atom.model_Cartn_z\n";
  s += "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n";
  s += "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n";
  s += "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
  s += "_chem_comp_atom.pdbx_component_atom_id\n";
  s += "_chem_comp_atom.pdbx_component_comp_id\n";
  s += "_chem_comp_atom.pdbx_ordinal\n";
  const char* elems[] = {"C", "N", "O", "S", "P", "CL", "F", "C"};
  char buf[256];
  for (int i = 0; i < nHeavy; ++i) {
    const char* el = elems[i % 8];
    const double x = (i % 13) * 1.417 - 6.231 + (i / 13) * 0.312;
    const double y = (i / 13) * 1.389 - 4.105;
    const double z = ((i * 7) % 11) * 0.523 - 2.411;
    const int q = (i == 0) ? 1 : (i == nHeavy - 1 ? -1 : 0);
    const bool quotePrime = (i % 9 == 4);
    int n = 0;
    if (quotePrime) {
      n = std::snprintf(buf, sizeof(buf),
        "%s \"%s%d'\" %s%d %s %d 1 %c %c %c %.3f %.3f %.3f %.3f %.3f %.3f \"%s%d'\" %s %d\n",
        id.c_str(), el, i + 1, el, i + 1, el, q,
        (i % 6 < 3) ? 'Y' : 'N', (i == nHeavy - 1) ? 'Y' : 'N', (i % 7 == 0) ? 'R' : 'N',
        x + 0.123, y - 0.087, z + 0.041, x, y, z, el, i + 1, id.c_str(), i + 1);
    } else {
      n = std::snprintf(buf, sizeof(buf),
        "%s %s%d %s%d %s %d 1 %c %c %c %.3f %.3f %.3f %.3f %.3f %.3f %s%d %s %d\n",
        id.c_str(), el, i + 1, el, i + 1, el, q,
        (i % 6 < 3) ? 'Y' : 'N', (i == nHeavy - 1) ? 'Y' : 'N', (i % 7 == 0) ? 'R' : 'N',
        x + 0.123, y - 0.087, z + 0.041, x, y, z, el, i + 1, id.c_str(), i + 1);
    }
    s.append(buf, (size_t)n);
  }
  for (int i = 0; i < nH; ++i) {
    const int p = i % nHeavy;
    const double x = (p % 13) * 1.417 - 5.311;
    const double y = (p / 13) * 1.389 - 3.692;
    const double z = ((p * 7) % 11) * 0.523 - 2.198;
    int n = std::snprintf(buf, sizeof(buf),
      "%s H%d H%d H 0 1 N N N %.3f %.3f %.3f %.3f %.3f %.3f H%d %s %d\n",
      id.c_str(), i + 1, i + 1, x + 0.05, y - 0.04, z + 0.03, x, y, z, i + 1, id.c_str(), nHeavy + i + 1);
    s.append(buf, (size_t)n);
  }
  s += "#\nloop_\n";
  s += "_chem_comp_bond.comp_id\n";
  s += "_chem_comp_bond.atom_id_1\n";
  s += "_chem_comp_bond.atom_id_2\n";
  s += "_chem_comp_bond.value_order\n";
  s += "_chem_comp_bond.pdbx_aromatic_flag\n";
  s += "_chem_comp_bond.pdbx_stereo_config\n";
  s += "_chem_comp_bond.pdbx_ordinal\n";
  int ord = 1;
  auto atomTok = [&](int idx) -> std::string {
    const char* el = elems[idx % 8];
    if (idx % 9 == 4) return std::string("\"") + el + std::to_string(idx + 1) + "'\"";
    return std::string(el) + std::to_string(idx + 1);
  };
  for (int i = 1; i < nHeavy; ++i) {
    const std::string a1 = atomTok(i - 1), a2 = atomTok(i);
    const char* bo = (i % 5 == 0) ? "DOUB" : (i % 17 == 0 ? "TRIP" : "SING");
    const char ar = (i % 6 < 3) ? 'Y' : 'N';
    const char st = (i % 5 == 0) ? ((i % 10 == 0) ? 'E' : 'Z') : 'N';
    int n = std::snprintf(buf, sizeof(buf), "%s %s %s %s %c %c %d\n",
      id.c_str(), a1.c_str(), a2.c_str(), bo, ar, st, ord++);
    s.append(buf, (size_t)n);
  }
  for (int i = 0; i < nH; ++i) {
    const int p = i % nHeavy;
    const std::string a1 = atomTok(p);
    int n = std::snprintf(buf, sizeof(buf), "%s %s H%d SING N N %d\n",
      id.c_str(), a1.c_str(), i + 1, ord++);
    s.append(buf, (size_t)n);
  }
  if (withTail) {
    s += "#\nloop_\n";
    s += "_pdbx_chem_comp_descriptor.comp_id\n";
    s += "_pdbx_chem_comp_descriptor.type\n";
    s += "_pdbx_chem_comp_descriptor.program\n";
    s += "_pdbx_chem_comp_descriptor.program_version\n";
    s += "_pdbx_chem_comp_descriptor.descriptor\n";
    for (int k = 0; k < 12; ++k) {
      s += id + " SMILES OpenEye 2.0.7 \"CC(=O)NC1=CC=C(C=C1)OCCC(=O)NC2=CC=CC=C2\" \n";
    }
    s += "#\nloop_\n";
    s += "_pdbx_chem_comp_identifier.comp_id\n";
    s += "_pdbx_chem_comp_identifier.type\n";
    s += "_pdbx_chem_comp_identifier.program\n";
    s += "_pdbx_chem_comp_identifier.program_version\n";
    s += "_pdbx_chem_comp_identifier.identifier\n";
    for (int k = 0; k < 8; ++k) {
      s += id + " \"SYSTEMATIC NAME\" ACDLabs 12.01 \"N-(4-hydroxyphenyl)acetamide derivative\"\n";
    }
    s += "#\nloop_\n";
    s += "_pdbx_chem_comp_audit.comp_id\n";
    s += "_pdbx_chem_comp_audit.action_type\n";
    s += "_pdbx_chem_comp_audit.date\n";
    s += "_pdbx_chem_comp_audit.processing_site\n";
    for (int k = 0; k < 6; ++k) {
      s += id + " \"Modify descriptor\" 2024-06-01 RCSB\n";
    }
  }
  s += "#\n";
  return s;
}

// ============================================================================
// Comprehensive Parity Suite (all normal, edge, fallback, rounding, refusal)
// ============================================================================
void runFloatParityAllRoundingModes() {
  const std::vector<std::string> fixed = {
    "", " ", "\t", "?", ".", "+.", "-.", "+", "-", "0", "-0", "+0", "0.0", "-0.0", "+0.0",
    "0.000", "-0.000", "000000000000000", "-00000000000000",
    "1", "-1", "+1", "12.345", "-12.345", "12.3400", "0.00120", "00001.23",
    "999999999999999", "-999999999999999", "1.2345678901234", "-1.234567890123",
    "1234567890123456", "9007199254740991", "9007199254740992", "9007199254740993",
    "0.00000000000001", "0.0000000000000000000001", "1e0", "1e5", "1.5e-3", "-2.5E+12",
    "1e308", "1e309", "-1e309", "1e-308", "1e-324", "1e-400", "1e", "1.5exyz", "1.5e+", "1.5e-",
    "Infinity", "-Infinity", "+Infinity", "InfinityExtra", "NaN", "nan", "inf",
    "  -12.345  ", "\t0.125\t", "1.5abc", "  1.5abc", ".5", "-.5", "5.", "-5.",
    "123456789012345.6789", "0.1000000000000000055511151231257827021181583404541015625",
    "1.7976931348623157e308", "2.2250738585072014e-308", "5e-324"
  };

  std::mt19937_64 rng(0xC0DEF00DULL);
  std::vector<std::string> fuzz;
  fuzz.reserve(10000);
  for (int i = 0; i < 10000; ++i) {
    std::string s;
    const int mode = (int)(rng() % 6);
    if (rng() % 4 == 0) s.push_back((rng() & 1) ? '-' : '+');
    if (mode == 0) {
      // Short decimal (1..14 chars)
      const int di = (int)(rng() % 6) + 1;
      for (int k = 0; k < di; ++k) s.push_back((char)('0' + (rng() % 10)));
      if (rng() % 4 != 0) {
        s.push_back('.');
        const int df = (int)(rng() % 7);
        for (int k = 0; k < df; ++k) s.push_back((char)('0' + (rng() % 10)));
      }
    } else if (mode == 1) {
      // Leading zero decimals
      const int lz = (int)(rng() % 5);
      for (int k = 0; k < lz; ++k) s.push_back('0');
      s.push_back('.');
      const int fz = (int)(rng() % 5);
      for (int k = 0; k < fz; ++k) s.push_back('0');
      const int sig = (int)(rng() % 8) + 1;
      for (int k = 0; k < sig; ++k) s.push_back((char)('0' + (rng() % 10)));
    } else if (mode == 2) {
      // Boundary 14..18 digits
      const int tot = 13 + (int)(rng() % 7);
      const int dot = (int)(rng() % (tot + 1));
      for (int k = 0; k < tot; ++k) {
        if (k == dot) s.push_back('.');
        s.push_back((char)('0' + (rng() % 10)));
      }
    } else if (mode == 3) {
      // Scientific
      s += std::to_string(rng() % 1000000);
      if (rng() & 1) { s.push_back('.'); s += std::to_string(rng() % 1000000); }
      s.push_back((rng() & 1) ? 'e' : 'E');
      if (rng() % 3 != 0) s.push_back((rng() & 1) ? '-' : '+');
      s += std::to_string((int)(rng() % 350));
    } else if (mode == 4) {
      // Whitespace + trailing junk
      if (rng() & 1) s = " \t" + s;
      s += std::to_string(rng() % 9999) + "." + std::to_string(rng() % 9999);
      const char* tails[] = {"", " ", "xyz", "e", "e+", "E-x", "#"};
      s += tails[rng() % 7];
    } else {
      // Random ASCII junk
      const int len = (int)(rng() % 18);
      for (int k = 0; k < len; ++k) s.push_back((char)(32 + (rng() % 95)));
    }
    fuzz.push_back(std::move(s));
  }

  const int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const int origMode = std::fegetround();
  for (int m : modes) {
    std::fesetround(m);
    auto verifyOne = [&](const std::string& s) {
      double ra = 0.0, oa = 0.0;
      const bool rb = ref_ccd::ccdParseStrictDouble(s, ra);
      const bool ob = lf::ccdParseStrictDouble(s, oa);
      if (rb != ob || (rb && !dblBitExact(ra, oa)))
        fail("ccdParseStrictDouble mismatch on '" + s + "' mode=" + std::to_string(m));

      double rpb = 0.0, opb = 0.0;
      const bool rpo = ref_ccd::ccdPythonFloat(s, rpb);
      const bool opo = lf::ccdPythonFloat(s, opb);
      if (rpo != opo || (rpo && !dblBitExact(rpb, opb)))
        fail("ccdPythonFloat mismatch on '" + s + "' mode=" + std::to_string(m));

      const double rf = ref_ccd::parseFloatView(s);
      const double of = lf::parseFloatView(s);
      if (!dblBitExact(rf, of))
        fail("parseFloatView mismatch on '" + s + "' mode=" + std::to_string(m));
    };
    for (const auto& s : fixed) verifyOne(s);
    for (const auto& s : fuzz) verifyOne(s);
  }
  std::fesetround(origMode);
}

void runElementAndParentParity() {
  // All 1-byte strings
  for (int c = 0; c < 256; ++c) {
    std::string s(1, (char)c);
    check(lf::elementNumber(s) == ref_ccd::elementNumber(s), "elementNumber 1-byte");
    check(lf::elementNumberView(s) == ref_ccd::elementNumberView(s), "elementNumberView 1-byte");
  }
  // All 2-letter combinations (upper, lower, mixed) + edge non-alpha
  const char chars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_?";
  for (size_t i = 0; i < sizeof(chars) - 1; ++i) {
    for (size_t j = 0; j < sizeof(chars) - 1; ++j) {
      char buf[2] = {chars[i], chars[j]};
      std::string s(buf, 2);
      check(lf::elementNumber(s) == ref_ccd::elementNumber(s), "elementNumber 2-byte");
      check(lf::elementNumberView(s) == ref_ccd::elementNumberView(s), "elementNumberView 2-byte");
    }
  }
  // Verify against all elementSymbols() plus >103 elements (RF..OG) & 3-char strings
  for (const auto& sym : lf::elementSymbols()) {
    check(lf::elementNumber(sym) == ref_ccd::elementNumber(sym), "elementNumber table sym");
    check(lf::elementNumberView(sym) == ref_ccd::elementNumberView(sym), "elementNumberView table sym");
  }
  for (const char* extra : {"", "RF", "OG", "UUN", "ALA", "CA2", "X", "D", "fe", "Fe", "fE", "cl", "Cl"}) {
    std::string s(extra);
    check(lf::elementNumber(s) == ref_ccd::elementNumber(s), "elementNumber extra");
    check(lf::elementNumberView(s) == ref_ccd::elementNumberView(s), "elementNumberView extra");
  }
  // parentLetter across all kinds
  const std::vector<std::string> kinds = {"protein", "dna", "rna", "other", ""};
  const std::vector<std::string> parents = {
    "", "A", "C", "G", "U", "T", "X", "DA", "DC", "DG", "DT", "DU", "DX",
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEP", "UNK", "ala", "da", "a", "AAAA"
  };
  for (const auto& k : kinds) {
    for (const auto& p : parents) {
      check(lf::parentLetter(p, k) == ref_ccd::parentLetter(p, k), "parentLetter mismatch");
    }
  }
}

void runStringAndCifValueParity() {
  const std::vector<std::string> lines = {
    "", " ", "# skip", "loop_", " LoOp_ # comment", "data_1", "Data_B", ";", ";first",
    " ;indented", "_other.tag", "_other.tag v", "_chem_comp.id", "_chem_comp.id # comment",
    "_chem_comp.id v", "  _chem_comp.id 'v v'", "_chem_comp.id2 x", "OK", "'X X'", "\"Q\"",
    "C1'", "' #", "loop_suffix", "##", std::string("a\0b", 3), "\t\r\v\f ",
    "  'C1'' \"a b\" plain  # tail", "'unclosed val", "data_FOO\r\nline1\n;data_DECOY\n;\ndata_BAR"
  };
  for (const auto& l : lines) {
    check(lf::trimWs(l) == ref_ccd::trimWs(l), "trimWs");
    check(lf::upper(l) == ref_ccd::upper(l), "upper");
    check(lf::splitLines(l) == ref_ccd::splitLines(l), "splitLines");
    check(lf::cifFields(l) == ref_ccd::cifFields(l), "cifFields");
    check(lf::splitCifDataBlocks(l) == ref_ccd::splitCifDataBlocks(l), "splitCifDataBlocks");
  }
  // Randomized multi-line CIF fuzzing for cifValue + scanChemCompMeta + splitLines + splitCifDataBlocks
  std::mt19937 rng(7791);
  for (int i = 0; i < 4000; ++i) {
    std::string text;
    const int n = (int)(rng() % 18);
    for (int j = 0; j < n; ++j) {
      text += lines[rng() % lines.size()];
      if (j + 1 < n || (rng() & 1)) text += (rng() & 1) ? "\n" : "\r\n";
    }
    check(lf::splitLines(text) == ref_ccd::splitLines(text), "fuzz splitLines");
    check(lf::splitCifDataBlocks(text) == ref_ccd::splitCifDataBlocks(text), "fuzz splitCifDataBlocks");
    for (const std::string& key : {std::string("_chem_comp.id"), std::string("_other.tag")}) {
      bool rt = false, ot = false;
      std::string rv, ov;
      try { rv = ref_ccd::cifValue(text, key); } catch (const std::exception& e) { rt = true; rv = e.what(); }
      try { ov = lf::cifValue(text, key); } catch (const std::exception& e) { ot = true; ov = e.what(); }
      if (rt != ot || rv != ov) fail("fuzz cifValue mismatch at iter " + std::to_string(i));
    }
    bool rmt = false, omt = false;
    lf::ChemCompMeta rm, om;
    std::string rme, ome;
    try { rm = ref_ccd::scanChemCompMeta(text); } catch (const std::exception& e) { rmt = true; rme = e.what(); }
    try { om = lf::scanChemCompMeta(text); } catch (const std::exception& e) { omt = true; ome = e.what(); }
    if (rmt != omt || rme != ome) fail("fuzz scanChemCompMeta throw mismatch");
    if (!rmt && (rm.code != om.code || rm.parent != om.parent || rm.type != om.type ||
                 rm.oneLetter != om.oneLetter || rm.glycan != om.glycan))
      fail("fuzz scanChemCompMeta value mismatch");
  }
}

void runComponentAndFallbackParity() {
  // 1. All 28 standard components x annotated x coordinate modes + polymerResidue + ligandChain
  const auto& stdTexts = lf::standardComponentTexts();
  check(stdTexts.size() == 28, "expected 28 standard components");
  std::vector<lf::Component> stdComps;
  for (const auto& [code, text] : stdTexts) {
    for (int ann = 0; ann < 2; ++ann) {
      for (int cm = 0; cm < 2; ++cm) {
        const auto mode = cm == 0 ? lf::CcdCoordinates::CentredRounded : lf::CcdCoordinates::RawIdeal;
        assertParseParity(text, ann != 0, mode, "std_" + code + "_" + std::to_string(ann) + "_" + std::to_string(cm));
      }
    }
    assertLoopViewEq(lf::loopViewOf(text, "_chem_comp_atom"), ref_ccd::loopViewOf(text, "_chem_comp_atom"), "std_atom_" + code);
    assertLoopViewEq(lf::loopViewOf(text, "_chem_comp_bond"), ref_ccd::loopViewOf(text, "_chem_comp_bond"), "std_bond_" + code);
    lf::Component comp = lf::parseCcdComponent(text);
    for (bool term : {false, true}) {
      assertComponentEq(lf::polymerResidue(comp, term, "OXT"),
                        ref_ccd::polymerResidue(comp, term, "OXT"),
                        "poly_" + code + "_" + std::to_string(term));
    }
    stdComps.push_back(std::move(comp));
  }
  assertComponentEq(lf::ligandChain(stdComps), ref_ccd::ligandChain(stdComps), "ligandChain_28");

  // 2. Realistic synthetic CCDs across tiny, medium, and >256-atom (heap heavyIdx & heap renumbered!)
  for (auto [nh, nhy] : std::vector<std::pair<int, int>>{{1, 0}, {8, 8}, {45, 45}, {180, 120}, {300, 100}}) {
    const std::string cif = makeRealisticCcd("LG" + std::to_string(nh), nh, nhy, true);
    for (int ann = 0; ann < 2; ++ann) {
      for (int cm = 0; cm < 2; ++cm) {
        const auto mode = cm == 0 ? lf::CcdCoordinates::CentredRounded : lf::CcdCoordinates::RawIdeal;
        assertParseParity(cif, ann != 0, mode, "synth_" + std::to_string(nh));
      }
    }
    lf::Component c = lf::parseCcdComponent(cif);
    assertComponentEq(lf::polymerResidue(c, false, "OXT"), ref_ccd::polymerResidue(c, false, "OXT"), "poly_synth");
    assertComponentEq(lf::polymerResidue(c, true, "C1"), ref_ccd::polymerResidue(c, true, "C1"), "poly_synth_term");
  }

  // 3. Explicit coverage of EVERY fallback / edge / refusal / exception-priority branch!
  struct Case { const char* name; std::string cif; };
  std::vector<Case> edgeCases = {
    {"single_row_nonloop_atom_and_bond",
      "data_S1\n_chem_comp.id S1\n_chem_comp.type NON-POLYMER\n"
      "_chem_comp_atom.atom_id ZN\n_chem_comp_atom.type_symbol ZN\n_chem_comp_atom.charge +2\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag N\n_chem_comp_atom.pdbx_stereo_config N\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal 1.0\n_chem_comp_atom.pdbx_model_Cartn_y_ideal 2.0\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal 3.0\n"},
    {"multiline_cell_inside_atom_loop",
      "data_ML1\n_chem_comp.id ML1\n_chem_comp.type\n;D-saccharide, alpha linking\n;\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      ";C1\n;\n C 0 N 0.0 0.0 0.0\nC2 C 0 N 1.5 0.0 0.0\n"},
    {"ragged_atom_after_valid_bond",
      "data_REV\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n_chem_comp_bond.pdbx_stereo_config\n"
      "C1 C2 doub Y e\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C -0 N\n"},
    {"bond_before_atom_valid",
      "data_REV2\nloop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n_chem_comp_bond.pdbx_stereo_config\n"
      "C1 C2 doub Y e\nC2 O1 trip N z\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C -0 0.0 0.0 0.0\nC2 C +1.5 1.5 0.0 0.0\nO1 O ? 2.5 1.0 0.0\n"
      "loop_\n_chem_comp.id\n_chem_comp.type\n_chem_comp.mon_nstd_parent_comp_id\n_chem_comp.one_letter_code\n"
      "REV2 'polysaccharide vs saccharide' 'ALA, GLY' a\n"},
    {"duplicate_atom_and_bond_loops_first_wins",
      "data_DUP\n_chem_comp.id DUP\n_chem_comp.type NON-POLYMER\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0.0 0.0 0.0\nC2 C 1.5 0.0 0.0\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nN99 N\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nC1 C2 SING\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nC1 C2 TRIP\n"},
    {"empty_loop_trailing_scalar_meta",
      "data_EL\nloop_\n_other.foo\n_chem_comp.id EL1\n_chem_comp.type 'L-PEPTIDE LINKING'\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "CA C 1.0 2.0 3.0\nCB C 2.0 3.0 4.0\n"},
    {"keyword_lookalike_atom_tokens_and_crlf",
      "DATA_KW1\r\n_chem_comp.id KW1\r\n_chem_comp.type NON-POLYMER\r\n"
      "LoOp_\r\n_chem_comp_atom.atom_id\r\n_chem_comp_atom.type_symbol\r\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\r\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\r\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\r\n"
      "loop_x C 0.0 0.0 0.0\r\nstop_1 C 1.5 0.0 0.0\r\nglobal_a O 2.5 1.0 0.0\r\n"
      "GLY N 3.5 0.0 0.0\r\nSER S 4.5 0.0 0.0\r\nLEU C 5.5 0.0 0.0\r\n"
      "stop_\r\n"},
    {"partial_ideal_H_missing_model_fallback_conformer",
      "data_PI1\n_chem_comp.id PI1\n_chem_comp.type NON-POLYMER\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 1.0 2.0 3.0 0.0 0.0 0.0\nC2 C 2.0 3.0 4.0 1.5 0.0 0.0\nH1 H 1.1 2.1 3.1 ? ? ?\n"},
    {"mixed_categories_atom_loop_refusal",
      "data_MX\n_chem_comp.id MX\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_bond.atom_id_1\nC1 C2\n"},
    {"ragged_atom_loop_refusal",
      "data_RG\n_chem_comp.id RG\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\nC2\n"},
    {"exception_priority_ragged_atom_plus_metal_bond",
      "data_PRI1\n_chem_comp.id PRI1\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\nRAGGED\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.pdbx_metal_coordination_flag\n_chem_comp_bond.pdbx_metal_pi_flag\n"
      "ZN N1 Y N\n"},
    {"exception_priority_no_heavy_plus_ragged_bond",
      "data_PRI2\n_chem_comp.id PRI2\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nH1 H\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\nH1\n"},
    {"unterminated_semi_in_meta_type",
      "data_UT1\n_chem_comp.id UT1\n_chem_comp.type\n;unterminated\n"},
    {"unterminated_semi_in_unrelated_name_before_atoms",
      "data_UT2\n_chem_comp.id UT2\n_chem_comp.name\n;unterminated\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\nC1 C\n"},
    {"unterminated_semi_after_complete_component",
      "data_UT3\n_chem_comp.id UT3\n_chem_comp.type NON-POLYMER\n"
      "_chem_comp.mon_nstd_parent_comp_id ?\n_chem_comp.one_letter_code ?\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 0.0 0.0 0.0\nC2 C 1.5 0.0 0.0\n"
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\nC1 C2 SING\n"
      "_pdbx_chem_comp_descriptor.text\n;unterminated_tail\n"},
    {"missing_id_refusal",
      "data_NOID\n_chem_comp.id ?\nloop_\n_chem_comp_atom.atom_id\nC1\n"},
    {"unknown_element_annotated_refusal",
      "data_UEL\n_chem_comp.id UEL\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "Q1 QZ 0.0 0.0 0.0\n"},
    {"charge_out_of_range_refusal",
      "data_CH1\n_chem_comp.id CH1\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "C1 C 101 0.0 0.0 0.0\n"},
  };
  for (const auto& tc : edgeCases) {
    for (int ann = 0; ann < 2; ++ann) {
      for (int cm = 0; cm < 2; ++cm) {
        const auto mode = cm == 0 ? lf::CcdCoordinates::CentredRounded : lf::CcdCoordinates::RawIdeal;
        assertParseParity(tc.cif, ann != 0, mode, std::string(tc.name) + "_" + std::to_string(ann));
      }
    }
  }
}

// ============================================================================
// 10-Cycle Paired ABBA Benchmark (A1, B1, B2, A2)
// ============================================================================
template <class FnA, class FnB>
void runAbba(const char* name, int iters, FnA&& fnA, FnB&& fnB) {
  using Clock = std::chrono::steady_clock;
  // Warmup
  for (int w = 0; w < 2; ++w) {
    const uint64_t a = fnA(iters / 10 > 0 ? iters / 10 : 1);
    const uint64_t b = fnB(iters / 10 > 0 ? iters / 10 : 1);
    if (a != b) fail(std::string("ABBA warmup sink mismatch on ") + name);
    gBenchSink = gBenchSink + a + b;
  }
  constexpr int kCycles = 10;
  std::vector<double> ratios;
  ratios.reserve(kCycles);
  double sumA = 0.0, sumB = 0.0;
  for (int c = 0; c < kCycles; ++c) {
    auto t0 = Clock::now();
    const uint64_t rA1 = fnA(iters);
    auto t1 = Clock::now();
    const uint64_t rB1 = fnB(iters);
    auto t2 = Clock::now();
    const uint64_t rB2 = fnB(iters);
    auto t3 = Clock::now();
    const uint64_t rA2 = fnA(iters);
    auto t4 = Clock::now();
    if (rA1 != rB1 || rB1 != rB2 || rB2 != rA2)
      fail(std::string("ABBA cycle sink mismatch on ") + name);
    gBenchSink = gBenchSink + rA1 + rB1 + rB2 + rA2;
    const double msA = std::chrono::duration<double, std::milli>((t1 - t0) + (t4 - t3)).count() * 0.5;
    const double msB = std::chrono::duration<double, std::milli>((t2 - t1) + (t3 - t2)).count() * 0.5;
    sumA += msA;
    sumB += msB;
    ratios.push_back(msA / msB);
  }
  std::sort(ratios.begin(), ratios.end());
  const double med = (ratios[4] + ratios[5]) * 0.5;
  const double meanA = sumA / kCycles;
  const double meanB = sumB / kCycles;
  std::printf("  %-30s  ref=%7.3f ms  opt=%7.3f ms  median=%5.2fx  mean=%5.2fx  [%.2fx..%.2fx]\n",
              name, meanA, meanB, med, meanA / meanB, ratios.front(), ratios.back());
}

void runBenchmarks() {
  std::printf("\n=== 10-Cycle Paired ABBA Benchmark (A=4014fd17 ref, B=optimized scalar ccd.h) ===\n");

  const std::string monoCif = makeRealisticCcd("ZN1", 1, 0, false);
  const std::string tinyCif = makeRealisticCcd("TNY", 6, 6, true);
  const std::string medCif = makeRealisticCcd("MED", 45, 45, true);
  const std::string bigCif = makeRealisticCcd("BIG", 200, 200, true);
  const auto& stdTexts = lf::standardComponentTexts();

  auto hashComp = [](const lf::Component& c) noexcept -> uint64_t {
    uint64_t h = (uint64_t)c.atoms.size() * 1315423911ULL ^ ((uint64_t)c.bonds.size() << 17);
    if (!c.atoms.empty()) {
      h ^= dblBits(c.atoms[0].x) ^ dblBits(c.atoms.back().z);
    }
    return h;
  };

  runAbba("parseCcd_tiny_monatomic", 2000,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(ref_ccd::parseCcdComponentView(monoCif, true)); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(lf::parseCcdComponentView(monoCif, true)); return acc; });

  runAbba("parseCcd_tiny_6+6_tail", 800,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(ref_ccd::parseCcdComponentView(tinyCif, true)); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(lf::parseCcdComponentView(tinyCif, true)); return acc; });

  runAbba("parseCcd_28std_all", 40,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& [k, t] : stdTexts) acc += hashComp(ref_ccd::parseCcdComponentView(t, false)); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& [k, t] : stdTexts) acc += hashComp(lf::parseCcdComponentView(t, false)); return acc; });

  runAbba("parseCcd_med_45+45_tail", 200,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(ref_ccd::parseCcdComponentView(medCif, true)); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(lf::parseCcdComponentView(medCif, true)); return acc; });

  runAbba("parseCcd_big_200+200_tail", 40,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(ref_ccd::parseCcdComponentView(bigCif, false)); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += hashComp(lf::parseCcdComponentView(bigCif, false)); return acc; });

  runAbba("loopViewOf_med_atoms", 400,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::loopViewOf(medCif, "_chem_comp_atom").cells.size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::loopViewOf(medCif, "_chem_comp_atom").cells.size(); return acc; });

  runAbba("loopViewOf_big_atoms", 80,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::loopViewOf(bigCif, "_chem_comp_atom").cells.size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::loopViewOf(bigCif, "_chem_comp_atom").cells.size(); return acc; });

  runAbba("cifValue_big_missing", 600,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::cifValue(bigCif, "_absent.tag").size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::cifValue(bigCif, "_absent.tag").size(); return acc; });

  runAbba("cifValue_med_early_id", 4000,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::cifValue(medCif, "_chem_comp.id").size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::cifValue(medCif, "_chem_comp.id").size(); return acc; });

  // Float parsing batch
  std::vector<std::string> coords;
  coords.reserve(1024);
  for (int i = 0; i < 1024; ++i) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", (i - 512) * 0.137);
    coords.emplace_back(buf);
  }
  runAbba("ccdPythonFloat_1024", 400,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& s : coords) { double v = 0; if (ref_ccd::ccdPythonFloat(s, v)) acc += dblBits(v); } return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& s : coords) { double v = 0; if (lf::ccdPythonFloat(s, v)) acc += dblBits(v); } return acc; });

  // splitLines + splitCifDataBlocks + cifFields
  std::string multiBlock;
  for (int i = 0; i < 8; ++i) multiBlock += medCif;
  runAbba("splitLines_med", 400,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::splitLines(medCif).size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::splitLines(medCif).size(); return acc; });

  runAbba("splitCifDataBlocks_8x", 200,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::splitCifDataBlocks(multiBlock).size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::splitCifDataBlocks(multiBlock).size(); return acc; });

  // polymerResidue + parentLetter + elementNumberView
  lf::Component argComp = lf::parseCcdComponent(stdTexts.at("ARG"));
  runAbba("polymerResidue_ARG", 2000,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::polymerResidue(argComp, (i & 1) != 0, "OXT").atoms.size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::polymerResidue(argComp, (i & 1) != 0, "OXT").atoms.size(); return acc; });

  const std::vector<std::string> aa = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  runAbba("parentLetter_20aa", 20000,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& p : aa) acc += (unsigned char)ref_ccd::parentLetter(p, "protein"); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& p : aa) acc += (unsigned char)lf::parentLetter(p, "protein"); return acc; });

  const std::vector<std::string> syms = {"C", "N", "O", "S", "P", "FE", "ZN", "MG", "CL", "BR", "SE", "CA", "NA", "K", "MN", "CU"};
  runAbba("elementNumberView_16el", 40000,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& s : syms) acc += (uint64_t)ref_ccd::elementNumberView(s); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) for (const auto& s : syms) acc += (uint64_t)lf::elementNumberView(s); return acc; });

  std::vector<lf::Component> chainParts;
  for (int i = 0; i < 12; ++i) chainParts.push_back(argComp);
  runAbba("ligandChain_12xARG", 400,
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += ref_ccd::ligandChain(chainParts).atoms.size(); return acc; },
    [&](int n) { uint64_t acc = 0; for (int i = 0; i < n; ++i) acc += lf::ligandChain(chainParts).atoms.size(); return acc; });
}

}  // namespace

int main(int argc, char** argv) {
  runFloatParityAllRoundingModes();
  runElementAndParentParity();
  runStringAndCifValueParity();
  runComponentAndFallbackParity();
  std::printf("PARITY OK (0-ULP bit-exact across all rounding modes, edge cases, and fallbacks)\n");
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    runBenchmarks();
  }
  return 0;
}
