// `parseConditionSpecYaml` (shared/rfd4p/pipeline/spec.js), natively: the YAML a condition spec is
// written in - block mappings and lists, flow `{...}` / `[...]`, quoted and plain scalars - read
// into the same `lf::Json` a JSON job is.
//
// 🔴 THE PAGE'S SUBSET, LINE FOR LINE, NOT A YAML LIBRARY. Upstream reads its specs with PyYAML,
// and the page with this subset; a spec both ports read must mean one thing on both, so this
// follows the page's reader exactly - including where the subset stops - and gate.py holds the
// two to the same featurised bytes on a YAML job. The page's reader still needs three changes made
// here: a list at its key's own indent, a leading `---`, and the refusal of a line left unread.
#pragma once
#include "../../featurise/json.h"
#include <array>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rfd4p {
namespace yaml {

using lf::Json;
using std::string;
using std::vector;

inline constexpr int MAX_YAML_DEPTH = 128;

namespace detail {

inline bool isWs(unsigned char c) noexcept {
  return c == ' ' || (unsigned)(c - '\t') < 5u || (c >= 0x80u && std::isspace(c));
}

inline bool isDigit(unsigned char c) noexcept {
  return (unsigned)(c - (unsigned)'0') < 10u;
}

inline std::string_view trimView(std::string_view s) noexcept {
  size_t a = 0, b = s.size();
  while (a < b && isWs((unsigned char)s[a])) ++a;
  while (b > a && isWs((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}

inline bool isUnescapedDQView(std::string_view s, size_t i) noexcept {
  size_t bs = 0;
  for (size_t j = i; j > 0 && s[j - 1] == '\\'; --j) ++bs;
  return (bs & 1u) == 0u;
}

// Byte class for fast YAML quote/delimiter scanning:
//   0 = ordinary ASCII byte (not ws, not syntax char, < 0x80)
//   1 = ASCII whitespace (' ', '\t', '\n', '\v', '\f', '\r')
//   2 = YAML syntax char ('\'', '"', '#', '[', '{', ']', '}', ',', ':', '-')
//   4 = non-ASCII byte (>= 0x80; fallback to std::isspace)
constexpr std::array<uint8_t, 256> makeYamlByteTable() noexcept {
  std::array<uint8_t, 256> t{};
  for (int c = 0x80; c < 256; ++c) t[(size_t)c] = 4u;
  t[(unsigned char)' '] = 1u;
  t[(unsigned char)'\t'] = 1u;
  t[(unsigned char)'\n'] = 1u;
  t[(unsigned char)'\v'] = 1u;
  t[(unsigned char)'\f'] = 1u;
  t[(unsigned char)'\r'] = 1u;
  t[(unsigned char)'\''] = 2u;
  t[(unsigned char)'"'] = 2u;
  t[(unsigned char)'#'] = 2u;
  t[(unsigned char)'['] = 2u;
  t[(unsigned char)'{'] = 2u;
  t[(unsigned char)']'] = 2u;
  t[(unsigned char)'}'] = 2u;
  t[(unsigned char)','] = 2u;
  t[(unsigned char)':'] = 2u;
  t[(unsigned char)'-'] = 2u;
  return t;
}
inline constexpr auto kYamlByte = makeYamlByteTable();

struct DelimStack {
  uint64_t bits = 0;  // bit k: 0 = ']', 1 = '}'
  size_t n = 0;
  std::unique_ptr<string> ovf;
  DelimStack() = default;
  DelimStack(const DelimStack&) = delete;
  DelimStack& operator=(const DelimStack&) = delete;
  DelimStack(DelimStack&&) = delete;
  DelimStack& operator=(DelimStack&&) = delete;
  // Invariant: `ovf` is only non-empty while `n == 64`.
  bool empty() const noexcept { return n == 0; }
  size_t size() const noexcept { return (n == 64u && ovf) ? n + ovf->size() : n; }
  void clear() noexcept { n = 0; bits = 0; if (ovf) ovf->clear(); }
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#endif
  void pushOverflow(char c) {
    if (!ovf) ovf = std::make_unique<string>();
    ovf->push_back(c);
  }
  void push(char c) {
    if (n < 64u) {
      const uint64_t bit = (uint64_t)(c == '}') << n;
      bits = (bits & ~(1ULL << n)) | bit;
      ++n;
      return;
    }
    pushOverflow(c);
  }
  char back() const noexcept {
    assert(n > 0);
    if (n == 64u && ovf && !ovf->empty()) return ovf->back();
    return ((bits >> (n - 1u)) & 1ULL) ? '}' : ']';
  }
  void pop() noexcept {
    assert(n > 0);
    if (n == 64u && ovf && !ovf->empty()) ovf->pop_back();
    else --n;
  }
};

struct QuoteState {
  uint8_t mode = 0;          // 0 = unquoted, 1 = single-quoted, 2 = double-quoted
  bool atTokenStart = true;
  bool allowBlockDash = true;
  bool afterQuote = false;   // true after a closing quote before any non-ws char (JSON-style key:val)
  bool inQuote() const noexcept { return mode != 0u; }
};

// Advance quote and token-start state for s[i] (fast-skipping ordinary runs and quoted spans).
// Returns true if s[i] (and any skipped run) was fully handled and needs no delimiter/separator
// inspection by the caller.
inline bool advanceQuote(std::string_view s, size_t& i, QuoteState& qs,
                         char extraSep = '\0', bool inFlow = false) noexcept {
  const char* const p = s.data();
  const size_t n = s.size();
  const char ch = p[i];
  if (qs.mode == 0u) {
    const uint8_t cls = kYamlByte[(unsigned char)ch];
    if (cls == 0u && ch != extraSep) {
      qs.atTokenStart = false;
      qs.allowBlockDash = false;
      qs.afterQuote = false;
      if (extraSep == '\0' || kYamlByte[(unsigned char)extraSep] != 0u) {
        while (i + 1 < n && kYamlByte[(unsigned char)p[i + 1]] == 0u) ++i;
      } else {
        while (i + 1 < n && kYamlByte[(unsigned char)p[i + 1]] == 0u && p[i + 1] != extraSep) ++i;
      }
      return true;
    }
    if ((cls == 1u || (cls == 4u && std::isspace((unsigned char)ch))) && ch != extraSep) {
      return true;
    }
    if (ch == '\'' && qs.atTokenStart) {
      qs.mode = 1u;
      qs.atTokenStart = false;
      qs.allowBlockDash = false;
      qs.afterQuote = false;
      while (i + 1 < n) {
        ++i;
        if (p[i] == '\'') {
          if (i + 1 < n && p[i + 1] == '\'') { ++i; continue; }
          qs.mode = 0u;
          qs.afterQuote = true;
          break;
        }
      }
      return true;
    }
    if (ch == '"' && qs.atTokenStart) {
      qs.mode = 2u;
      qs.atTokenStart = false;
      qs.allowBlockDash = false;
      qs.afterQuote = false;
      while (i + 1 < n) {
        ++i;
        if (p[i] == '\\') {
          if (i + 1 < n) ++i;
          continue;
        }
        if (p[i] == '"') {
          qs.mode = 0u;
          qs.afterQuote = true;
          break;
        }
      }
      return true;
    }
    if (ch == '[' || ch == '{' || (inFlow && ch == ',') || (extraSep != '\0' && ch == extraSep)) {
      qs.atTokenStart = true;
      qs.allowBlockDash = false;
      qs.afterQuote = false;
    } else if (ch == ':' && ((inFlow && qs.afterQuote) || i + 1 == n || isWs((unsigned char)p[i + 1]))) {
      qs.atTokenStart = true;
      qs.allowBlockDash = false;
      qs.afterQuote = false;
    } else if (!inFlow && qs.allowBlockDash && qs.atTokenStart && ch == '-' &&
               (i + 1 == n || isWs((unsigned char)p[i + 1]))) {
      qs.atTokenStart = true;
      qs.afterQuote = false;
    } else {
      qs.atTokenStart = false;
      qs.allowBlockDash = false;
      qs.afterQuote = false;
    }
    return false;
  }
  if (qs.mode == 1u) {
    for (;;) {
      if (p[i] == '\'') {
        if (i + 1 < n && p[i + 1] == '\'') {
          ++i;
          if (i + 1 >= n) break;
          ++i;
          continue;
        }
        qs.mode = 0u;
        qs.atTokenStart = false;
        qs.afterQuote = true;
        break;
      }
      if (i + 1 >= n) break;
      ++i;
    }
    return true;
  }
  for (;;) {
    if (p[i] == '"' && isUnescapedDQView(s, i)) {
      qs.mode = 0u;
      qs.atTokenStart = false;
      qs.afterQuote = true;
      break;
    }
    if (i + 1 >= n) break;
    ++i;
  }
  return true;
}

inline std::string_view stripCommentView(std::string_view line, QuoteState qs = {}, size_t flowDepth = 0) noexcept {
  if (line.empty() || !std::memchr(line.data(), '#', line.size())) return line;
  for (size_t i = 0; i < line.size(); ++i) {
    const char ch = line[i];
    if (ch == '#' && !qs.inQuote() && (i == 0 || isWs((unsigned char)line[i - 1])))
      return line.substr(0, i);
    if (advanceQuote(line, i, qs, '\0', flowDepth > 0u)) continue;
    if (ch == '[' || ch == '{') ++flowDepth;
    else if ((ch == ']' || ch == '}') && flowDepth > 0u) --flowDepth;
  }
  return line;
}

inline void splitTopLevelView(std::string_view s, char sep, vector<std::string_view>& parts) {
  parts.clear();
  size_t start = 0;
  DelimStack stack;
  QuoteState qs;
  qs.allowBlockDash = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char ch = s[i];
    if (advanceQuote(s, i, qs, stack.empty() ? sep : '\0', true)) continue;
    if (ch == '[') stack.push(']');
    else if (ch == '{') stack.push('}');
    else if (ch == ']' || ch == '}') {
      if (stack.empty() || stack.back() != ch)
        throw std::runtime_error("Mismatched YAML flow delimiter: " + string(s.substr(0, 64)));
      stack.pop();
    } else if (stack.empty() && ch == sep) {
      parts.push_back(s.substr(start, i - start));
      start = i + 1;
    }
  }
  if (qs.inQuote() || !stack.empty())
    throw std::runtime_error("Unclosed YAML flow container: " + string(s.substr(0, 64)));
  parts.push_back(s.substr(start));
}

inline long topLevelColonView(std::string_view s, bool inFlow = false) {
  DelimStack stack;
  QuoteState qs;
  if (inFlow) qs.allowBlockDash = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char ch = s[i];
    const bool afterQuote = qs.afterQuote;
    if (advanceQuote(s, i, qs, '\0', inFlow || !stack.empty())) continue;
    if (ch == '[') stack.push(']');
    else if (ch == '{') stack.push('}');
    else if (ch == ']' || ch == '}') {
      if (!stack.empty() && stack.back() == ch) stack.pop();
    } else if (ch == ':' && stack.empty() &&
               ((inFlow && afterQuote) || i + 1 == s.size() || isWs((unsigned char)s[i + 1]))) {
      return (long)i;
    }
  }
  return -1;
}

inline int flowBalanceView(std::string_view s) {
  s = trimView(s);
  const bool rooted = !s.empty() && (s.front() == '{' || s.front() == '[');
  DelimStack stack;
  QuoteState qs;
  for (size_t j = 0; j < s.size(); ++j) {
    const char c = s[j];
    if (advanceQuote(s, j, qs, '\0', !stack.empty())) continue;
    if (c == '{') stack.push('}');
    else if (c == '[') stack.push(']');
    else if (c == '}' || c == ']') {
      if (stack.empty() || stack.back() != c) return -1;
      stack.pop();
      if (rooted && stack.empty() && j + 1 < s.size()) return -1;
    }
  }
  if (qs.inQuote()) return -1;
  return (int)stack.size();
}

inline double strtodView(std::string_view sv) {
  if (sv.size() < 128u) {
    char tmp[128];
    std::memcpy(tmp, sv.data(), sv.size());
    tmp[sv.size()] = '\0';
    return std::strtod(tmp, nullptr);
  }
  string s(sv);
  return std::strtod(s.c_str(), nullptr);
}

inline size_t writeI64(char* dst, long long v) noexcept {
  char tmp[24];
  char* p = tmp + sizeof(tmp);
  const bool neg = v < 0;
  uint64_t u = neg ? (0u - (uint64_t)v) : (uint64_t)v;
  do {
    *--p = (char)('0' + (u % 10u));
    u /= 10u;
  } while (u != 0u);
  if (neg) *--p = '-';
  const size_t len = (size_t)((tmp + sizeof(tmp)) - p);
  std::memcpy(dst, p, len);
  return len;
}

}  // namespace detail

inline Json str(const string& s) { Json v; v.kind = Json::String; v.s = s; return v; }
inline Json str(std::string_view s) { Json v; v.kind = Json::String; v.s.assign(s.data(), s.size()); return v; }
inline Json strMove(string&& s) { Json v; v.kind = Json::String; v.s = std::move(s); return v; }
inline Json boolean(bool b) { Json v; v.kind = Json::Bool; v.b = b; return v; }
inline Json number(double n) { Json v; v.kind = Json::Number; v.n = n; return v; }
inline Json object() { Json v; v.kind = Json::Object; return v; }
inline Json array() { Json v; v.kind = Json::Array; return v; }
inline void put(Json& obj, const string& k, Json v) {
  for (auto& kv : obj.o) if (kv.first == k) { kv.second = std::move(v); return; }
  obj.o.emplace_back(k, std::move(v));
}
// A key as `String(parseYamlScalar(...))` spells it.
inline string keyText(const Json& v) {
  if (v.kind == Json::String) return v.s;
  if (v.kind == Json::Bool) return v.b ? "true" : "false";
  if (v.kind == Json::Null) return "null";
  char buf[64];
  if (std::isfinite(v.n) && std::fabs(v.n) < 1e15 && v.n == (double)(long long)v.n) {
    const size_t len = detail::writeI64(buf, (long long)v.n);
    return string(buf, len);
  }
  snprintf(buf, sizeof buf, "%.17g", v.n);
  return buf;
}
inline string trimmed(const string& s) {
  return string(detail::trimView(s));
}

inline bool isUnescapedDoubleQuote(const string& s, size_t i) {
  return detail::isUnescapedDQView(s, i);
}

inline string stripComment(const string& line) {
  return string(detail::stripCommentView(line));
}

inline Json scalarView(std::string_view raw) {
  const std::string_view s = detail::trimView(raw);
  if (s.empty()) return Json{};
  if (s.front() == '"' || s.front() == '\'') {
    const char q = s.front();
    string out;
    out.reserve(s.size());
    bool closed = false;
    if (q == '\'') {
      for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] == '\'') {
          if (i + 1 < s.size() && s[i + 1] == '\'') {
            out.push_back('\'');
            ++i;
            continue;
          }
          if (i != s.size() - 1) throw std::runtime_error("Trailing characters after YAML quoted string");
          closed = true;
          break;
        }
        out.push_back(s[i]);
      }
    } else {
      for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] == '\\') {
          if (i + 1 >= s.size()) throw std::runtime_error("Unclosed YAML quoted string");
          out.push_back(s[++i]);
          continue;
        }
        if (s[i] == '"') {
          if (i != s.size() - 1) throw std::runtime_error("Trailing characters after YAML quoted string");
          closed = true;
          break;
        }
        out.push_back(s[i]);
      }
    }
    if (!closed) throw std::runtime_error("Unclosed YAML quoted string");
    return strMove(std::move(out));
  }
  if (s == "true" || s == "True" || s == "TRUE") return boolean(true);
  if (s == "false" || s == "False" || s == "FALSE") return boolean(false);
  if (s == "null" || s == "Null" || s == "NULL" || s == "~") return Json{};
  // /^-?\d+$/ and /^-?\d+\.\d*(?:[eE][+-]?\d+)?$/
  static constexpr uint64_t kMaxExactMant = 9007199254740991ULL;  // 2^53 - 1
  static constexpr double kPow10[23] = {
      1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
  };
  const bool neg = s[0] == '-';
  size_t i = neg ? 1u : 0u;
  const size_t d0 = i;
  uint64_t mant = 0;
  bool mantOk = true;
  while (i < s.size()) {
    const unsigned dg = (unsigned)(unsigned char)s[i] - (unsigned)'0';
    if (dg > 9u) break;
    if (mantOk) {
      if (mant <= (kMaxExactMant - dg) / 10u) mant = mant * 10u + dg;
      else mantOk = false;
    }
    ++i;
  }
  if (i > d0 && i == s.size()) {
    if (mantOk) return number(mant == 0u ? 0.0 : (neg ? -(double)mant : (double)mant));
    return number(detail::strtodView(s));
  }
  if (i > d0 && i < s.size() && s[i] == '.') {
    size_t j = i + 1;
    int fracDigits = 0;
    while (j < s.size()) {
      const unsigned dg = (unsigned)(unsigned char)s[j] - (unsigned)'0';
      if (dg > 9u) break;
      if (mantOk) {
        if (mant <= (kMaxExactMant - dg) / 10u) { mant = mant * 10u + dg; ++fracDigits; }
        else mantOk = false;
      }
      ++j;
    }
    if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
      size_t k = j + 1;
      bool eneg = false;
      if (k < s.size() && (s[k] == '+' || s[k] == '-')) eneg = (s[k++] == '-');
      const size_t k0 = k;
      int exp = 0;
      bool expOk = true;
      while (k < s.size()) {
        const unsigned dg = (unsigned)(unsigned char)s[k] - (unsigned)'0';
        if (dg > 9u) break;
        if (exp < 100000) exp = exp * 10 + (int)dg;
        else expOk = false;
        ++k;
      }
      if (k > k0 && k == s.size()) {
        const int decExp = (eneg ? -exp : exp) - fracDigits;
        if (mantOk) {
          if (mant == 0u) return number(neg ? -0.0 : 0.0);
          if (expOk && decExp >= -22 && decExp <= 22 && std::fegetround() == FE_TONEAREST) {
            double v = (double)mant;
            if (decExp > 0) v *= kPow10[decExp];
            else if (decExp < 0) v /= kPow10[-decExp];
            return number(neg ? -v : v);
          }
        }
        return number(detail::strtodView(s));
      }
    } else if (j == s.size()) {
      if (mantOk) {
        if (mant == 0u) return number(neg ? -0.0 : 0.0);
        if (fracDigits <= 22 && std::fegetround() == FE_TONEAREST)
          return number(neg ? -((double)mant / kPow10[fracDigits]) : ((double)mant / kPow10[fracDigits]));
      }
      return number(detail::strtodView(s));
    }
  }
  return str(s);
}

inline Json scalar(const string& raw) {
  return scalarView(raw);
}

inline vector<string> splitTopLevel(const string& s, char sep) {
  vector<std::string_view> views;
  detail::splitTopLevelView(s, sep, views);
  vector<string> parts;
  parts.reserve(views.size());
  for (std::string_view v : views) parts.emplace_back(v);
  return parts;
}

inline long topLevelColon(const string& s) {
  return detail::topLevelColonView(s);
}

inline int flowBalance(const string& s) {
  return detail::flowBalanceView(s);
}

inline Json flowView(std::string_view text, int depth = 0) {
  if (depth > MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting too deep");
  const std::string_view s = detail::trimView(text);
  if (!s.empty() && (s.front() == '{' || s.front() == '[')) {
    const char close = s.front() == '{' ? '}' : ']';
    if (s.size() < 2 || s.back() != close)
      throw std::runtime_error("Unclosed YAML flow container: " + string(s.substr(0, 64)));
  }
  if (s.size() >= 2 && s.front() == '{' && s.back() == '}') {
    Json obj = object();
    const std::string_view inner = detail::trimView(s.substr(1, s.size() - 2));
    if (inner.empty()) return obj;
    vector<std::string_view> parts;
    detail::splitTopLevelView(inner, ',', parts);
    obj.o.reserve(parts.size());
    for (std::string_view part : parts) {
      const std::string_view p = detail::trimView(part);
      if (p.empty()) continue;
      const long c = detail::topLevelColonView(p, true);
      if (c < 0) throw std::runtime_error("Invalid YAML flow mapping entry: " + string(p));
      put(obj, keyText(scalarView(p.substr(0, (size_t)c))), flowView(p.substr((size_t)c + 1), depth + 1));
    }
    return obj;
  }
  if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
    Json arr = array();
    const std::string_view inner = detail::trimView(s.substr(1, s.size() - 2));
    if (inner.empty()) return arr;
    vector<std::string_view> parts;
    detail::splitTopLevelView(inner, ',', parts);
    arr.a.reserve(parts.size());
    for (std::string_view part : parts) {
      const std::string_view p = detail::trimView(part);
      if (!p.empty()) arr.a.push_back(flowView(p, depth + 1));
    }
    return arr;
  }
  return scalarView(s);
}

inline Json flow(const string& text, int depth = 0) {
  return flowView(text, depth);
}

class Reader {
 public:
  explicit Reader(const string& text) {
    auto advance = [](std::string_view s, detail::DelimStack& stack, detail::QuoteState& qs) -> bool {
      for (size_t j = 0; j < s.size(); ++j) {
        const char c = s[j];
        if (detail::advanceQuote(s, j, qs, '\0', !stack.empty())) continue;
        if (c == '{') stack.push('}');
        else if (c == '[') stack.push(']');
        else if (c == '}' || c == ']') {
          if (stack.empty() || stack.back() != c) return false;
          stack.pop();
        }
      }
      return true;
    };
    const char* const data = text.data();
    const size_t total = text.size();
    lines_.reserve(total / 24 + 8);
    size_t from = 0;
    auto nextRawLine = [&](std::string_view& out) -> bool {
      if (from > total) return false;
      const void* nl = from < total ? std::memchr(data + from, '\n', total - from) : nullptr;
      const size_t end = nl ? (size_t)((const char*)nl - data) : total;
      size_t len = end - from;
      if (len > 0 && data[from + len - 1] == '\r') --len;
      out = std::string_view(data + from, len);
      from = nl ? (end + 1) : (total + 1);
      return true;
    };
    std::string_view rawLine;
    detail::DelimStack stack;
    while (nextRawLine(rawLine)) {
      std::string_view cleaned = detail::stripCommentView(rawLine);
      while (!cleaned.empty() && detail::isWs((unsigned char)cleaned.back())) cleaned.remove_suffix(1);
      if (detail::trimView(cleaned).empty() || (lines_.empty() && cleaned == "---")) continue;
      size_t indent = 0;
      while (indent < cleaned.size() && cleaned[indent] == ' ') ++indent;
      const std::string_view firstContent = cleaned.substr(indent);
      stack.clear();
      detail::QuoteState qs;
      if (!advance(firstContent, stack, qs))
        throw std::runtime_error("Mismatched YAML flow delimiter");
      if (stack.empty()) {
        if (qs.inQuote()) throw std::runtime_error("Unclosed YAML quoted string");
        lines_.push_back({indent, string(firstContent)});
        continue;
      }
      string content(firstContent);
      while (!stack.empty() && nextRawLine(rawLine)) {
        const std::string_view next = detail::trimView(detail::stripCommentView(rawLine, qs, stack.size()));
        if (!next.empty()) {
          content.push_back(' ');
          content.append(next.data(), next.size());
          if (!advance(next, stack, qs))
            throw std::runtime_error("Mismatched YAML flow delimiter");
        }
      }
      if (!stack.empty() || qs.inQuote()) throw std::runtime_error("Unclosed YAML flow container");
      lines_.push_back({indent, std::move(content)});
    }
  }
  Json parse() {
    Json v = block(0, 0);
    // A line left over is past the subset (an anchor, a wrapped scalar): refused, not dropped with all after it.
    if (pos_ < lines_.size()) throw std::runtime_error("Unsupported YAML at: " + lines_[pos_].content);
    return v.kind == Json::Null ? object() : v;
  }

 private:
  struct Line { size_t indent; string content; };
  vector<Line> lines_;
  size_t pos_ = 0;
  static bool isItem(const string& c) noexcept {
    return !c.empty() && c[0] == '-' && (c.size() == 1u || c[1] == ' ');
  }
  static Json valueOf(std::string_view v, int depth) {
    return v[0] == '{' || v[0] == '[' ? flowView(v, depth) : scalarView(v);
  }

  Json block(size_t minIndent, int depth) {
    if (depth > MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting too deep");
    if (pos_ >= lines_.size() || lines_[pos_].indent < minIndent) return Json{};
    if (isItem(lines_[pos_].content)) {
      Json arr = array();
      const size_t listIndent = lines_[pos_].indent;
      while (pos_ < lines_.size() && lines_[pos_].indent == listIndent && isItem(lines_[pos_].content)) {
        const string& rawItem = lines_[pos_].content;
        const size_t restPos = rawItem.find_first_not_of(" \t", 1);
        const std::string_view rest = restPos == string::npos ? std::string_view{} : detail::trimView(std::string_view(rawItem).substr(restPos));
        const size_t keyIndent = restPos == string::npos ? listIndent + 2 : listIndent + restPos;
        ++pos_;
        if (rest.empty()) { arr.a.push_back(block(listIndent + 1, depth + 1)); continue; }
        if (rest[0] == '{' || rest[0] == '[') { arr.a.push_back(flowView(rest, depth + 1)); continue; }
        const long c = detail::topLevelColonView(rest);
        if (c < 0) { arr.a.push_back(scalarView(rest)); continue; }
        Json item = object();
        const string k = keyText(scalarView(rest.substr(0, (size_t)c)));
        const std::string_view v = detail::trimView(rest.substr((size_t)c + 1));
        const bool firstList = pos_ < lines_.size() && isItem(lines_[pos_].content);
        put(item, k, v.empty() ? block(firstList ? keyIndent : keyIndent + 1, depth + 1) : valueOf(v, depth + 1));
        while (pos_ < lines_.size() && lines_[pos_].indent > listIndent && !isItem(lines_[pos_].content)) {
          const string& sub = lines_[pos_].content;
          const long sc = detail::topLevelColonView(sub);
          if (sc < 0) break;
          const string sk = keyText(scalarView(std::string_view(sub).substr(0, (size_t)sc)));
          const std::string_view sv = detail::trimView(std::string_view(sub).substr((size_t)sc + 1));
          const size_t subIndent = lines_[pos_].indent;
          ++pos_;
          const bool subList = pos_ < lines_.size() && isItem(lines_[pos_].content);
          put(item, sk, sv.empty() ? block(subList ? subIndent : subIndent + 1, depth + 1) : valueOf(sv, depth + 1));
        }
        arr.a.push_back(std::move(item));
      }
      return arr;
    }
    if ((lines_[pos_].content[0] == '{' || lines_[pos_].content[0] == '[') &&
        detail::topLevelColonView(lines_[pos_].content) < 0) {
      const string& line = lines_[pos_++].content;
      return flowView(line, depth);
    }
    Json obj = object();
    const size_t mapIndent = lines_[pos_].indent;
    while (pos_ < lines_.size() && lines_[pos_].indent == mapIndent && !isItem(lines_[pos_].content)) {
      const string& line = lines_[pos_].content;
      const long c = detail::topLevelColonView(line);
      if (c < 0) throw std::runtime_error("Invalid YAML mapping line: " + line);
      const string k = keyText(scalarView(std::string_view(line).substr(0, (size_t)c)));
      const std::string_view v = detail::trimView(std::string_view(line).substr((size_t)c + 1));
      ++pos_;
      // A list may sit at its key's own indent, which is how PyYAML writes one.
      const bool list = pos_ < lines_.size() && isItem(lines_[pos_].content);
      put(obj, k, v.empty() ? block(list ? mapIndent : mapIndent + 1, depth + 1) : valueOf(v, depth + 1));
    }
    return obj;
  }
};

/** A spec file's text as JSON: JSON when it starts with `{`, else the YAML subset. */
inline Json parseSpec(const string& text) {
  const std::string_view t = detail::trimView(text);
  if (!t.empty() && t[0] == '{') {
    try {
      return lf::JsonReader(t).parse();
    } catch (const std::exception&) {
      return Reader(text).parse();
    }
  }
  return Reader(text).parse();
}

}  // namespace yaml
}  // namespace rfd4p
