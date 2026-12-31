// A BioEmu2 `--potentials` file, natively: shared/bioemu2/potentials-yaml.js's parseSimpleYaml (the YAML subset the
// vendor's preset files use, anything else refused by name) into an lf::Json tree, then potentials.js's
// potentialSpecs. Both transcribed; the refusals say the same things.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../featurise/json.h"
#include "steer.h"

namespace be2steer {

namespace potyaml_detail {

inline bool isSpace(char c) {
  const unsigned char u = static_cast<unsigned char>(c);
  return u == ' ' || (u >= '\t' && u <= '\r');
}

inline bool isDigit(char c) {
  return static_cast<unsigned char>(static_cast<unsigned char>(c) - static_cast<unsigned char>('0')) <= 9u;
}

inline std::string_view trimView(std::string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && isSpace(s[a])) ++a;
  while (b > a && isSpace(s[b - 1])) --b;
  return s.substr(a, b - a);
}

inline std::string_view lastDotTail(std::string_view s) {
  const size_t dot = s.rfind('.');
  return dot == std::string_view::npos ? s : s.substr(dot + 1);
}

inline bool isNumberView(std::string_view t) {
  size_t i = 0, n = t.size();
  if (i < n && (t[i] == '+' || t[i] == '-')) ++i;
  size_t digits = 0;
  while (i < n && isDigit(t[i])) { ++i; ++digits; }
  if (i < n && t[i] == '.') {
    ++i;
    while (i < n && isDigit(t[i])) { ++i; ++digits; }
  }
  if (digits == 0) return false;
  if (i < n && (t[i] == 'e' || t[i] == 'E')) {
    ++i;
    if (i < n && (t[i] == '+' || t[i] == '-')) ++i;
    size_t expDigits = 0;
    while (i < n && isDigit(t[i])) { ++i; ++expDigits; }
    if (expDigits == 0) return false;
  }
  return i == n;
}

// Single-pass validator + Clinger exact decimal fast path (0-ULP vs strtod, preserves -0.0).
inline bool tryParseNumberView(std::string_view t, double& out) {
  const size_t n = t.size();
  size_t i = 0;
  bool neg = false;
  if (i < n && (t[i] == '+' || t[i] == '-')) {
    neg = (t[i] == '-');
    ++i;
  }
  constexpr uint64_t kMaxExactMant = (1ULL << 53) - 1ULL;
  uint64_t mant = 0;
  bool exact = true;
  int64_t decExp = 0;
  size_t digits = 0;
  while (i < n && isDigit(t[i])) {
    const uint64_t d = static_cast<uint64_t>(t[i] - '0');
    if (exact) {
      if (mant <= (kMaxExactMant - d) / 10ULL) mant = mant * 10ULL + d;
      else exact = false;
    }
    ++i;
    ++digits;
  }
  if (i < n && t[i] == '.') {
    ++i;
    while (i < n && isDigit(t[i])) {
      const uint64_t d = static_cast<uint64_t>(t[i] - '0');
      if (exact) {
        if (mant <= (kMaxExactMant - d) / 10ULL) {
          mant = mant * 10ULL + d;
          --decExp;
        } else {
          exact = false;
        }
      }
      ++i;
      ++digits;
    }
  }
  if (digits == 0) return false;
  if (i < n && (t[i] == 'e' || t[i] == 'E')) {
    ++i;
    bool expNeg = false;
    if (i < n && (t[i] == '+' || t[i] == '-')) {
      expNeg = (t[i] == '-');
      ++i;
    }
    size_t expDigits = 0;
    int64_t expVal = 0;
    while (i < n && isDigit(t[i])) {
      if (expVal < 1000000) expVal = expVal * 10 + (t[i] - '0');
      else exact = false;
      ++i;
      ++expDigits;
    }
    if (expDigits == 0) return false;
    decExp += expNeg ? -expVal : expVal;
  }
  if (i != n) return false;
  if (exact && decExp >= -22 && decExp <= 22) {
    static constexpr double kPow10[23] = {
        1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    double v = static_cast<double>(mant);
    if (decExp > 0) v *= kPow10[decExp];
    else if (decExp < 0) v /= kPow10[-decExp];
    out = neg ? -v : v;
    return true;
  }
  if (n < 128) {
    char buf[128];
    std::memcpy(buf, t.data(), n);
    buf[n] = '\0';
    out = std::strtod(buf, nullptr);
  } else {
    std::string tmp(t);
    out = std::strtod(tmp.c_str(), nullptr);
  }
  return true;
}

inline bool isInfView(std::string_view t) {
  const size_t i = (!t.empty() && (t[0] == '+' || t[0] == '-')) ? 1 : 0;
  const std::string_view tail = t.substr(i);
  return tail.size() == 4 && tail[0] == '.' &&
         (tail == ".inf" || tail == ".Inf" || tail == ".INF");
}

inline bool isNanView(std::string_view t) {
  return t.size() == 4 && t[0] == '.' &&
         (t == ".nan" || t == ".NaN" || t == ".NAN");
}

inline size_t findColonView(std::string_view s) {
  const size_t n = s.size();
  const char* data = s.data();
  size_t pos = 0;
  // A quoted sequence item can be a scalar or the first key of a
  // mapping. Skip through its closing quote before the fast scan.
  if (!s.empty() && (s[0] == '"' || s[0] == '\'')) {
    const char q = s[0];
    ++pos;
    while (pos < s.size()) {
      if (q == '"' && s[pos] == '\\') { pos += std::min<size_t>(2, n - pos); continue; }
      if (s[pos] == q) {
        if (q == '\'' && pos + 1 < s.size() && s[pos + 1] == '\'') { pos += 2; continue; }
        ++pos;
        break;
      }
      ++pos;
    }
  }
  while (pos < n) {
    const void* hit = std::memchr(data + pos, ':', n - pos);
    if (!hit) return std::string::npos;
    const size_t i = static_cast<size_t>(static_cast<const char*>(hit) - data);
    if (i + 1 == n || isSpace(data[i + 1])) return i;
    pos = i + 1;
  }
  return std::string::npos;
}

inline size_t findFlowColonView(std::string_view part) {
  int depth = 0;
  char quote = 0;
  const size_t n = part.size();
  for (size_t i = 0; i < n; ++i) {
    const char c = part[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < n && part[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') { quote = c; continue; }
    if (c == '[' || c == '{') ++depth;
    else if (c == ']' || c == '}') --depth;
    else if (c == ':' && depth == 0) return i;
  }
  return std::string::npos;
}

inline std::string_view uncommentView(std::string_view line) {
  const size_t n = line.size();
  const char* data = line.data();
  // Fast path: no comment marker anywhere on the line.
  const void* hash = std::memchr(data, '#', n);
  if (!hash) return line;
  const size_t firstHash = static_cast<size_t>(static_cast<const char*>(hash) - data);
  const bool hasQuote = std::memchr(data, '"', firstHash) != nullptr ||
                        std::memchr(data, '\'', firstHash) != nullptr;
  if (!hasQuote) {
    if (firstHash == 0 || isSpace(data[firstHash - 1])) return line.substr(0, firstHash);
  }
  char quote = 0;
  for (size_t i = 0; i < n; ++i) {
    const char c = data[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < n && data[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') quote = c;
    else if (c == '#' && (i == 0 || isSpace(data[i - 1]))) return line.substr(0, i);
  }
  return line;
}

template <class WhereFn>
inline void splitFlowView(std::string_view inner, WhereFn&& where, bool forbidNested,
                          std::vector<std::string_view>& parts) {
  parts.clear();
  size_t start = 0;
  char quote = 0;
  char smallStack[32];
  size_t smallTop = 0;
  std::vector<char> heapStack;
  auto stackEmpty = [&]() { return heapStack.empty() && smallTop == 0; };
  auto stackBack = [&]() { return heapStack.empty() ? smallStack[smallTop - 1] : heapStack.back(); };
  auto stackPush = [&](char ch) {
    if (heapStack.empty() && smallTop < sizeof(smallStack)) smallStack[smallTop++] = ch;
    else heapStack.push_back(ch);
  };
  auto stackPop = [&]() {
    if (!heapStack.empty()) heapStack.pop_back();
    else --smallTop;
  };
  const size_t n = inner.size();
  const char* data = inner.data();
  for (size_t i = 0; i < n; ++i) {
    const char c = data[i];
    if (quote) {
      if (quote == '"' && c == '\\') {
        if (i + 1 >= n) throw std::runtime_error(where() + ": an unclosed quoted string");
        ++i;
        continue;
      }
      if (c == quote) {
        if (quote == '\'' && i + 1 < n && data[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') { quote = c; continue; }
    if (c == '[' || c == '{') {
      if (forbidNested) throw std::runtime_error(where() + ": a nested flow collection; write it as a block");
      stackPush(c);
      continue;
    }
    if (c == ']' || c == '}') {
      if (forbidNested) throw std::runtime_error(where() + ": a nested flow collection; write it as a block");
      const char expected = (c == ']') ? '[' : '{';
      if (stackEmpty() || stackBack() != expected)
        throw std::runtime_error(where() + ": unbalanced flow collection");
      stackPop();
      continue;
    }
    if (c == ',' && stackEmpty()) {
      parts.push_back(inner.substr(start, i - start));
      start = i + 1;
    }
  }
  if (quote) throw std::runtime_error(where() + ": an unclosed quoted string");
  if (!stackEmpty()) throw std::runtime_error(where() + ": unbalanced flow collection");
  const std::string_view tail = inner.substr(start);
  if (!trimView(tail).empty() || parts.empty()) parts.push_back(tail);
}

template <class WhereFn>
inline bool unquoteScalarView(std::string_view t, std::string& out, WhereFn&& where) {
  if (t.empty() || (t.front() != '"' && t.front() != '\'')) return false;
  const char q = t.front();
  const size_t n = t.size();
  const char* data = t.data();
  out.clear();
  if (q == '"') {
    for (size_t i = 1; i < n; ++i) {
      if (data[i] == '"') {
        if (i + 1 != n) throw std::runtime_error(where() + ": unexpected trailing characters after quoted string");
        out.assign(data + 1, i - 1);
        return true;
      }
      if (data[i] == '\\') {
        out.reserve(n > 2 ? n - 2 : 0);
        out.assign(data + 1, i - 1);
        for (; i < n; ++i) {
          if (data[i] == '\\') {
            if (i + 1 >= n) throw std::runtime_error(where() + ": an unclosed quoted string");
            const char next = data[++i];
            if (next == '"' || next == '\\') out.push_back(next);
            else if (next == 'n') out.push_back('\n');
            else if (next == 't') out.push_back('\t');
            else if (next == 'r') out.push_back('\r');
            else { out.push_back('\\'); out.push_back(next); }
          } else if (data[i] == '"') {
            if (i + 1 != n) throw std::runtime_error(where() + ": unexpected trailing characters after quoted string");
            return true;
          } else {
            out.push_back(data[i]);
          }
        }
        throw std::runtime_error(where() + ": an unclosed quoted string");
      }
    }
    throw std::runtime_error(where() + ": an unclosed quoted string");
  }
  const void* hit = n > 1 ? std::memchr(data + 1, '\'', n - 1) : nullptr;
  if (!hit) throw std::runtime_error(where() + ": an unclosed quoted string");
  size_t i = static_cast<size_t>(static_cast<const char*>(hit) - data);
  if (i + 1 == n) {
    out.assign(data + 1, i - 1);
    return true;
  }
  if (data[i + 1] != '\'')
    throw std::runtime_error(where() + ": unexpected trailing characters after quoted string");
  out.reserve(n > 2 ? n - 2 : 0);
  out.assign(data + 1, i - 1);
  for (; i < n; ++i) {
    if (data[i] == '\'') {
      if (i + 1 < n && data[i + 1] == '\'') {
        out.push_back('\'');
        ++i;
      } else if (i + 1 == n) {
        return true;
      } else {
        throw std::runtime_error(where() + ": unexpected trailing characters after quoted string");
      }
    } else {
      out.push_back(data[i]);
    }
  }
  throw std::runtime_error(where() + ": an unclosed quoted string");
}

inline const lf::Json* findKey(const lf::Json& obj, std::string_view key) {
  if (obj.kind != lf::Json::Object) return nullptr;
  for (const auto& kv : obj.o)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

inline constexpr int MAX_YAML_DEPTH = 128;

template <class WhereFn>
inline lf::Json yamlScalarView(std::string_view text, WhereFn&& where, int depth = 0) {
  if (depth > MAX_YAML_DEPTH) throw std::runtime_error(where() + ": YAML nesting exceeds maximum depth");
  const std::string_view t = trimView(text);
  lf::Json j;
  if (t.empty()) return j;
  const char c0 = t[0];
  if (c0 == '~' && t.size() == 1) return j;
  if (t.size() == 4) {
    if (t == "null" || t == "Null" || t == "NULL") return j;
    if (t == "true" || t == "True" || t == "TRUE") { j.kind = lf::Json::Bool; j.b = true; return j; }
    if (isInfView(t)) { j.kind = lf::Json::Number; j.n = INF; return j; }
    if (isNanView(t)) { j.kind = lf::Json::Number; j.n = std::numeric_limits<double>::quiet_NaN(); return j; }
  } else if (t.size() == 5) {
    if (t == "false" || t == "False" || t == "FALSE") { j.kind = lf::Json::Bool; j.b = false; return j; }
    if (isInfView(t)) { j.kind = lf::Json::Number; j.n = c0 == '-' ? -INF : INF; return j; }
  }
  if (isDigit(c0) || c0 == '+' || c0 == '-' || c0 == '.') {
    double num = 0.0;
    if (tryParseNumberView(t, num)) {
      j.kind = lf::Json::Number;
      j.n = num;
      return j;
    }
  }
  if (c0 == '"' || c0 == '\'') {
    j.kind = lf::Json::String;
    unquoteScalarView(t, j.s, where);
    return j;
  }
  if (c0 == '[') {
    if (t.back() != ']') throw std::runtime_error(where() + ": an unclosed flow list");
    const std::string_view inner = trimView(t.substr(1, t.size() - 2));
    j.kind = lf::Json::Array;
    if (inner.empty()) return j;
    std::vector<std::string_view> parts;
    splitFlowView(inner, where, /*forbidNested=*/false, parts);
    j.a.reserve(parts.size());
    for (std::string_view part : parts)
      j.a.push_back(yamlScalarView(part, where, depth + 1));
    return j;
  }
  if (c0 == '{') {
    if (t.back() != '}') throw std::runtime_error(where() + ": an unclosed flow mapping");
    const std::string_view inner = trimView(t.substr(1, t.size() - 2));
    j.kind = lf::Json::Object;
    if (inner.empty()) return j;
    std::vector<std::string_view> parts;
    splitFlowView(inner, where, /*forbidNested=*/true, parts);
    j.o.reserve(parts.size());
    std::unordered_set<std::string> seen;
    for (std::string_view part : parts) {
      const size_t colon = findFlowColonView(part);
      if (colon == std::string::npos)
        throw std::runtime_error(where() + ": \"" + std::string(trimView(part)) + "\" in a flow mapping is not \"key: value\"");
      const std::string_view rawKey = trimView(part.substr(0, colon));
      std::string key;
      if (!unquoteScalarView(rawKey, key, where)) key.assign(rawKey.data(), rawKey.size());
      if (j.o.size() < 32) {
        if (findKey(j, key)) throw std::runtime_error(where() + ": " + key + " given twice");
      } else {
        if (seen.empty()) {
          seen.reserve(parts.size());
          for (const auto& kv : j.o) seen.insert(kv.first);
        }
        if (seen.count(key)) throw std::runtime_error(where() + ": " + key + " given twice");
      }
      if (!seen.empty()) seen.insert(key);
      lf::Json val = yamlScalarView(part.substr(colon + 1), where, depth + 1);
      j.o.emplace_back(std::move(key), std::move(val));
    }
    return j;
  }
  if (c0 == '&' || c0 == '*' || c0 == '!' || c0 == '|' || c0 == '>')
    throw std::runtime_error(where() + ": \"" + std::string(t) + "\" is a YAML construct a potentials file does not use");
  j.kind = lf::Json::String;
  j.s.assign(t.data(), t.size());
  return j;
}

inline bool isKnownPotentialType(std::string_view kind) {
  for (const std::string& t : types())
    if (t == kind) return true;
  return false;
}

inline const char* missingRequiredParam(std::string_view kind, const Spec& s) {
  auto missing = [&](const char* name) -> const char* {
    return s.params.find(name) == s.params.end() ? name : nullptr;
  };
  if (kind == "SymmetricChainCOMPotential" || kind == "InterChainVDWOverlapPotential" ||
      kind == "IntraChainVDWOverlapPotential" || kind == "ChiralAtomPotential" ||
      kind == "StereoBondPotential" || kind == "PlanarBondPotential")
    return missing("buffer");
  if (kind == "PoseBustersPotential") {
    if (const char* m = missing("bond_buffer")) return m;
    if (const char* m = missing("angle_buffer")) return m;
    return missing("clash_buffer");
  }
  if (kind == "PolymerLocalClashPotential")
    return missing("minimum_distance");
  return nullptr;
}

}  // namespace potyaml_detail

inline std::string yamlTrim(const std::string& s) {
  const std::string_view t = potyaml_detail::trimView(s);
  return std::string(t.data(), t.size());
}
inline lf::Json yamlNumber(double v) { lf::Json j; j.kind = lf::Json::Number; j.n = v; return j; }
inline lf::Json yamlString(const std::string& v) { lf::Json j; j.kind = lf::Json::String; j.s = v; return j; }

inline bool yamlIsNumber(const std::string& t) {
  return potyaml_detail::isNumberView(t);
}
inline bool yamlIsInf(const std::string& t) {
  return potyaml_detail::isInfView(t);
}
inline bool yamlIsNan(const std::string& t) {
  return potyaml_detail::isNanView(t);
}
inline size_t yamlFindColon(const std::string& s) {
  return potyaml_detail::findColonView(s);
}

inline std::vector<std::string> yamlSplitFlow(const std::string& inner, const std::string& where, bool forbidNested) {
  std::vector<std::string_view> views;
  potyaml_detail::splitFlowView(inner, [&]() -> const std::string& { return where; }, forbidNested, views);
  std::vector<std::string> parts;
  parts.reserve(views.size());
  for (std::string_view v : views) parts.emplace_back(v.data(), v.size());
  return parts;
}

inline size_t yamlFindFlowColon(const std::string& part) {
  return potyaml_detail::findFlowColonView(part);
}

inline bool yamlUnquoteScalar(const std::string& t, std::string& out, const std::string& where) {
  return potyaml_detail::unquoteScalarView(t, out, [&]() -> const std::string& { return where; });
}

inline lf::Json yamlScalar(const std::string& text, const std::string& where, int depth = 0) {
  return potyaml_detail::yamlScalarView(text, [&]() -> const std::string& { return where; }, depth);
}

inline std::string yamlUncomment(const std::string& line) {
  const std::string_view v = potyaml_detail::uncommentView(line);
  return std::string(v.data(), v.size());
}

inline lf::Json parseSimpleYaml(const std::string& text) {
  struct Line { int indent; std::string_view text; int number; };
  std::vector<Line> lines;
  lines.reserve(text.size() / 24 + 8);
  const char* data = text.data();
  const size_t total = text.size();
  int number = 0;
  size_t at0 = 0;
  while (at0 <= total) {
    const void* nl = std::memchr(data + at0, '\n', total - at0);
    const size_t end = nl ? static_cast<size_t>(static_cast<const char*>(nl) - data) : std::string::npos;
    size_t len = (end == std::string::npos ? total : end) - at0;
    const char* rawPtr = data + at0;
    if (len > 0 && rawPtr[len - 1] == '\r') --len;
    ++number;
    if (len > 0 && std::memchr(rawPtr, '\t', len) != nullptr)
      throw std::runtime_error("line " + std::to_string(number) + ": a tab; YAML indents with spaces");
    std::string_view line = potyaml_detail::uncommentView(std::string_view(rawPtr, len));
    while (!line.empty() && potyaml_detail::isSpace(line.back())) line.remove_suffix(1);
    size_t lead = 0;
    while (lead < line.size() && potyaml_detail::isSpace(line[lead])) ++lead;
    const std::string_view trimmed = line.substr(lead);
    if (!trimmed.empty() && trimmed != "---") {
      size_t indent = 0;
      while (indent < line.size() && line[indent] == ' ') ++indent;
      lines.push_back({static_cast<int>(indent), trimmed, number});
    }
    if (end == std::string::npos) break;
    at0 = end + 1;
  }

  struct Parser {
    std::vector<Line>& lines;
    size_t at = 0;

    static std::string where(const Line& l) { return "line " + std::to_string(l.number); }
    static bool startsDash(std::string_view s) {
      return (s.size() >= 2 && s[0] == '-' && s[1] == ' ') || s == "-";
    }

    static std::pair<std::string, std::string_view> keyValue(const Line& line, std::string_view t) {
      const size_t colon = potyaml_detail::findColonView(t);
      if (colon == std::string::npos)
        throw std::runtime_error(where(line) + ": expected \"key: value\", got \"" + std::string(t) + "\"");
      const std::string_view rawKey = potyaml_detail::trimView(t.substr(0, colon));
      std::string key;
      if (!potyaml_detail::unquoteScalarView(rawKey, key, [&]() { return where(line); }))
        key.assign(rawKey.data(), rawKey.size());
      return {std::move(key), potyaml_detail::trimView(t.substr(colon + 1))};
    }

    lf::Json block(int indent, int depth) {
      if (depth > potyaml_detail::MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting exceeds maximum depth");
      if (at >= lines.size()) return lf::Json();
      const Line& first = lines[at];
      if (first.indent < indent) return lf::Json();
      if (startsDash(first.text)) return sequence(first.indent, depth + 1);
      return mapping(first.indent, depth + 1);
    }

    lf::Json mapping(int indent, int depth) {
      if (depth > potyaml_detail::MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting exceeds maximum depth");
      lf::Json out;
      out.kind = lf::Json::Object;
      std::unordered_set<std::string> seen;
      while (at < lines.size() && lines[at].indent == indent && !startsDash(lines[at].text)) {
        const Line line = lines[at];
        auto [key, rest] = keyValue(line, line.text);
        ++at;
        if (out.o.size() < 32) {
          if (potyaml_detail::findKey(out, key))
            throw std::runtime_error(where(line) + ": " + key + " given twice");
        } else {
          if (seen.empty()) {
            seen.reserve(out.o.size() * 2);
            for (const auto& kv : out.o) seen.insert(kv.first);
          }
          if (seen.count(key))
            throw std::runtime_error(where(line) + ": " + key + " given twice");
        }
        if (!seen.empty()) seen.insert(key);
        // a block below it - or a sequence at the key's own indent (`potentials:` then `- _target_: ...`), as the JavaScript reads it
        if (rest.empty()) {
          lf::Json val = at < lines.size() && lines[at].indent > indent ? block(lines[at].indent, depth + 1)
                       : at < lines.size() && lines[at].indent == indent && startsDash(lines[at].text) ? sequence(indent, depth + 1)
                                                                                                        : lf::Json();
          out.o.emplace_back(std::move(key), std::move(val));
        } else {
          lf::Json val = potyaml_detail::yamlScalarView(rest, [&]() { return where(line); }, depth + 1);
          out.o.emplace_back(std::move(key), std::move(val));
        }
      }
      if (at < lines.size() && lines[at].indent > indent)
        throw std::runtime_error(where(lines[at]) + ": unexpected indentation");
      return out;
    }

    lf::Json sequence(int indent, int depth) {
      if (depth > potyaml_detail::MAX_YAML_DEPTH) throw std::runtime_error("YAML nesting exceeds maximum depth");
      lf::Json out;
      out.kind = lf::Json::Array;
      while (at < lines.size() && lines[at].indent == indent && startsDash(lines[at].text)) {
        const Line line = lines[at];
        const std::string_view rest = line.text == "-" ? std::string_view() : potyaml_detail::trimView(line.text.substr(2));
        if (rest.empty()) {
          ++at;
          out.a.push_back(at < lines.size() && lines[at].indent > indent ? block(lines[at].indent, depth + 1) : lf::Json());
        } else if (potyaml_detail::findColonView(rest) != std::string::npos &&
                   rest[0] != '[' && rest[0] != '{') {
          const std::string_view after = line.text.substr(2);
          size_t sp = 0;
          while (sp < after.size() && after[sp] == ' ') ++sp;
          const int childIndent = indent + 2 + static_cast<int>(sp);
          lines[at] = {childIndent, rest, line.number};
          out.a.push_back(mapping(childIndent, depth + 1));
        } else {
          ++at;
          out.a.push_back(potyaml_detail::yamlScalarView(rest, [&]() { return where(line); }, depth + 1));
        }
      }
      return out;
    }
  };

  Parser parser{lines};
  lf::Json result = parser.block(0, 0);
  if (parser.at < lines.size())
    throw std::runtime_error(Parser::where(lines[parser.at]) + ": unexpected \"" + std::string(lines[parser.at].text) + "\"");
  if (result.kind == lf::Json::Null) { result.kind = lf::Json::Object; }
  return result;
}

// potentials.js potentialSpecs over the parsed file
inline std::vector<Spec> potentialSpecs(const lf::Json& raw) {
  const lf::Json* list = potyaml_detail::findKey(raw, "potentials");
  if (raw.kind != lf::Json::Object || !list) throw std::runtime_error("no potentials: list");
  if (list->kind != lf::Json::Array || list->a.empty()) throw std::runtime_error("the potentials list is empty; use the edm sampler");
  auto numberOf = [](const lf::Json& v, const char* what) {
    if (v.kind == lf::Json::Number && std::isfinite(v.n)) return v.n;
    throw std::runtime_error(std::string(what) + " must be a finite number");
  };
  auto numberOfStr = [](const lf::Json& v, const std::string& what) {
    if (v.kind == lf::Json::Number && std::isfinite(v.n)) return v.n;
    throw std::runtime_error(what + " must be a finite number");
  };
  std::vector<Spec> out;
  out.reserve(list->a.size());
  for (const auto& entry : list->a) {
    if (entry.kind != lf::Json::Object) throw std::runtime_error("each potential entry must be a mapping");
    const lf::Json* target = nullptr;
    const lf::Json* params = nullptr;
    const lf::Json* tol = nullptr;
    const std::string* unknownKey = nullptr;
    for (const auto& kv : entry.o) {
      const std::string& k = kv.first;
      if (k == "_target_") { if (!target) target = &kv.second; }
      else if (k == "parameters") { if (!params) params = &kv.second; }
      else if (k == "sigma_tolerance") { if (!tol) tol = &kv.second; }
      else if (!unknownKey) { unknownKey = &k; }
    }
    if (!target || target->kind != lf::Json::String || potyaml_detail::trimView(target->s).empty())
      throw std::runtime_error("a potential without _target_");
    const std::string_view kindView = potyaml_detail::lastDotTail(target->s);
    if (!potyaml_detail::isKnownPotentialType(kindView)) {
      std::string all;
      for (const auto& t : types()) all += (all.empty() ? "" : ",") + t;
      throw std::runtime_error(std::string(kindView) + " is not one of BioEmu2's ported potentials " + all);
    }
    Spec s;
    s.kind.assign(kindView.data(), kindView.size());
    if (params && params->kind != lf::Json::Null && params->kind != lf::Json::Object)
      throw std::runtime_error(s.kind + " parameters must be a mapping");
    if (params && params->kind == lf::Json::Object) {
      for (const auto& kv : params->o) {
        const std::string& k = kv.first;
        const lf::Json& v = kv.second;
        if (v.kind == lf::Json::Object) {
          const lf::Json* sched = potyaml_detail::findKey(v, "_target_");
          const std::string_view nameView = sched && sched->kind == lf::Json::String
              ? potyaml_detail::lastDotTail(sched->s)
              : std::string_view();
          auto arg = [&](const char* a) {
            const lf::Json* x = potyaml_detail::findKey(v, a);
            if (!x) throw std::runtime_error(std::string(nameView) + " needs " + a);
            return numberOf(*x, a);
          };
          auto listArg = [&](const char* a) {
            const lf::Json* x = potyaml_detail::findKey(v, a);
            if (!x || x->kind != lf::Json::Array) throw std::runtime_error(std::string(nameView) + " needs a list " + a);
            std::vector<double> o;
            o.reserve(x->a.size());
            for (const auto& y : x->a) o.push_back(numberOf(y, a));
            return o;
          };
          if (nameView == "ExponentialInterpolation") {
            s.params[k] = Param::exponential(arg("start"), arg("end"), arg("alpha"));
          } else if (nameView == "PiecewiseStepFunction") {
            auto thresholds = listArg("thresholds"), values = listArg("values");
            if (values.size() != thresholds.size() + 1)
              throw std::runtime_error("PiecewiseStepFunction needs values.size() == thresholds.size() + 1");
            s.params[k] = Param::piecewise(std::move(thresholds), std::move(values));
          } else if (nameView == "LinearInterpolation") {
            Param p; p.kind = Param::LINEAR; p.startT = arg("start_t"); p.endT = arg("end_t");
            p.startVal = arg("start_val"); p.endVal = arg("end_val"); s.params[k] = p;
          } else {
            throw std::runtime_error("unknown schedule " + std::string(nameView));
          }
        } else {
          const double val = v.kind == lf::Json::Number && std::isfinite(v.n)
              ? v.n
              : numberOfStr(v, s.kind + "." + k);
          if (k == "guidance_interval") {
            const double tr = std::trunc(val);
            if (tr < 1.0 || tr > (double)INT32_MAX)
              throw std::runtime_error(s.kind + ".guidance_interval must be >= 1 and <= INT32_MAX");
          }
          s.params[k] = Param::constant(val);
        }
      }
    }
    if (const char* missing = potyaml_detail::missingRequiredParam(kindView, s))
      throw std::runtime_error(s.kind + " needs parameters[" + missing + "]");
    if ((kindView == "BondLengthPotential" || kindView == "BondAnglePotential") && !tol)
      throw std::runtime_error(s.kind + " needs sigma_tolerance");
    if (tol) {
      s.sigmaTolerance = numberOf(*tol, "sigma_tolerance");
      if (!(s.sigmaTolerance >= 0.0) || !std::isfinite(s.sigmaTolerance) ||
          s.sigmaTolerance > (double)std::numeric_limits<float>::max() ||
          !std::isfinite(static_cast<float>(s.sigmaTolerance)))
        throw std::runtime_error("sigma_tolerance must be a finite nonnegative float32");
    }
    if (unknownKey) throw std::runtime_error(s.kind + " takes no " + *unknownKey);
    out.push_back(std::move(s));
  }
  return out;
}

}  // namespace be2steer
