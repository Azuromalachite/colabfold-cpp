// Filesystem boundary shared by the native CUDA and Metal request adapters.
// The existing job reader stays responsible for model semantics.
#pragma once
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include "json.h"
#include "search.h"
#include "zstd.h"
#include "../rfd4p/featurise/cif.h"

namespace lf::input {
namespace fs = std::filesystem;
using Block = rfd4p::cif::Block;
using Category = std::map<std::string, std::vector<std::string>>;

inline Json object() { Json j; j.kind = Json::Object; return j; }
inline Json array() { Json j; j.kind = Json::Array; return j; }
inline Json value(const std::string& s) { Json j; j.kind = Json::String; j.s = s; return j; }
inline Json number(double n) { Json j; j.kind = Json::Number; j.n = n; return j; }
inline Json boolean(bool b) { Json j; j.kind = Json::Bool; j.b = b; return j; }
inline Json& field(Json& j, const std::string& key) {
  if (!j.isObject()) throw std::runtime_error("Expected a JSON object for " + key);
  for (auto& [k, v] : j.o) if (k == key) return v;
  j.o.push_back({key, {}}); return j.o.back().second;
}
inline void erase(Json& j, const std::string& key) {
  j.o.erase(std::remove_if(j.o.begin(), j.o.end(), [&](const auto& p) { return p.first == key; }), j.o.end());
}
inline std::string string(const Json* j, const std::string& where) {
  if (!j || !j->isString()) throw std::runtime_error(where + " must be a string");
  return j->s;
}
inline int integer(const Json& j, const std::string& where, int minimum = 0) {
  if (!j.isNumber() || !std::isfinite(j.n) || j.n != std::floor(j.n) || j.n < minimum || j.n > INT32_MAX)
    throw std::runtime_error(where + " must be a whole number >= " + std::to_string(minimum));
  return (int)j.n;
}
inline void uniqueKeys(const Json& j) {
  std::set<std::string> keys;
  for (const auto& [k, v] : j.o) {
    if (!keys.insert(k).second) throw std::runtime_error("Duplicate folding input JSON key: " + k);
    uniqueKeys(v);
  }
  for (const auto& v : j.a) uniqueKeys(v);
}
inline Json json(const std::string& text) { return JsonReader(text, true).parse(); }
inline void keys(const Json& j, const std::set<std::string>& allowed, const std::string& where) {
  if (!j.isObject()) throw std::runtime_error(where + " must be an object");
  for (const auto& [k, v] : j.o) if (!allowed.count(k)) throw std::runtime_error(where + ": unsupported field " + k);
}
inline void dumpStringInto(const std::string& s, std::string& out) {
  out.push_back('"');
  const char* d = s.data();
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const size_t first = i;
    i = JsonReader::scanPlainString<true>(d, i, n);
    if (i > first) out.append(d + first, i - first);
    if (i == n) break;
    unsigned c = (unsigned char)d[i++];
    if (c == '"' || c == '\\') {
      out.push_back('\\'); out.push_back((char)c);
      continue;
    }
    if (c == 0xed) {
      // JsonReader preserves unpaired surrogate escapes as three internal bytes.
      // Leave valid UTF-8 (ED 80..9F xx) intact.
      if (n - i < 2 || ((unsigned char)d[i] & 0xe0) != 0xa0 || ((unsigned char)d[i + 1] & 0xc0) != 0x80) {
        out.push_back((char)c);
        continue;
      }
      c = 0xd000u | (((unsigned char)d[i] & 0x3fu) << 6) | ((unsigned char)d[i + 1] & 0x3fu);
      i += 2;
    }
    static constexpr char hex[] = "0123456789abcdef";
    const char escape[] = {'\\', 'u', hex[c >> 12], hex[(c >> 8) & 15], hex[(c >> 4) & 15], hex[c & 15]};
    out.append(escape, sizeof escape);
  }
  out.push_back('"');
}
inline void dumpInto(const Json& j, std::string& out) {
  if (j.isNull()) { out.append("null", 4); return; }
  if (j.kind == Json::Bool) { if (j.b) out.append("true", 4); else out.append("false", 5); return; }
  if (j.isNumber()) {
    if (!std::isfinite(j.n)) throw std::runtime_error("Cannot write a nonfinite JSON number");
    char buf[64];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    auto res = std::to_chars(buf, buf + sizeof buf, j.n, std::chars_format::general, 17);
    if (res.ec == std::errc{}) { out.append(buf, (size_t)(res.ptr - buf)); return; }
#endif
    int len = std::snprintf(buf, sizeof buf, "%.17g", j.n);
    out.append(buf, (size_t)len);
    return;
  }
  if (j.isString()) { dumpStringInto(j.s, out); return; }
  if (j.isArray()) {
    out.push_back('[');
    for (size_t i = 0; i < j.a.size(); ++i) {
      if (i) out.push_back(',');
      dumpInto(j.a[i], out);
    }
    out.push_back(']');
    return;
  }
  out.push_back('{');
  for (size_t i = 0; i < j.o.size(); ++i) {
    if (i) out.push_back(',');
    dumpStringInto(j.o[i].first, out);
    out.push_back(':');
    dumpInto(j.o[i].second, out);
  }
  out.push_back('}');
}
inline std::string dump(const Json& j) {
  std::string out;
  dumpInto(j, out);
  return out;
}
inline std::string read(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  // Opening a directory can succeed and yield zero bytes, just like an empty file.
  std::error_code ec; if (!f || fs::is_directory(path, ec)) throw std::runtime_error("Cannot read " + path.string());
  std::ostringstream out; out << f.rdbuf();
  if (f.bad()) throw std::runtime_error("Failed reading " + path.string());
  const auto bytes = out.str();
  if (zstd::isCompressed(bytes)) return zstd::decompress(bytes, path.string().c_str());
  const bool gzip = bytes.compare(0, 2, "\x1f\x8b") == 0;
  const bool xz = bytes.compare(0, 6, std::string("\xfd" "7zXZ\0", 6)) == 0;
  if (!gzip && !xz) return bytes;
  int status = 0;
  const auto text = search::runCapture(std::string(gzip ? "gzip" : "xz") +
      " -dc < " + search::shellQuote(path.string()), status);
  if (status) throw std::runtime_error("Cannot decompress " + path.string());
  return text;
}
inline void write(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  if (!out || !(out << text) || !out.flush()) throw std::runtime_error("Cannot write " + path.string());
  out.close();
  if (!out) throw std::runtime_error("Cannot close " + path.string());
}

// Reuse the native CIF lexer; validate syntax at this public boundary before
// passing tokens to the permissive RFD4 structure reader.
inline Block cif(const std::string& text) {
  auto tokens = rfd4p::cif::tokenize(text, true);
  size_t blocks = 0, i = 0;
  std::unordered_set<std::string_view> fields;
  auto control = [](const auto& t) {
    return !t.quoted && (t.value == "loop_" || t.value == "stop_" || t.value == "global_" ||
                        t.value.rfind("data_", 0) == 0 || t.value.rfind("save_", 0) == 0 || t.value.rfind("_", 0) == 0);
  };
  auto header = [&](const std::string& h) {
    if (h.find('.') == std::string::npos || !fields.emplace(h).second)
      throw std::runtime_error("Invalid or duplicate CIF field " + h);
  };
  while (i < tokens.size()) {
    const auto& t = tokens[i++];
    if (!t.quoted && t.value.rfind("data_", 0) == 0) { ++blocks; continue; }
    if (!blocks) throw std::runtime_error("Expected a CIF data block before " + t.value);
    if (!t.quoted && t.value == "loop_") {
      size_t width = 0;
      while (i < tokens.size() && !tokens[i].quoted && tokens[i].value.rfind("_", 0) == 0) {
        header(tokens[i++].value); ++width;
      }
      size_t count = 0;
      while (i < tokens.size() && !control(tokens[i])) { ++i; ++count; }
      if (!width || !count || count % width) throw std::runtime_error("Incomplete CIF loop");
    } else if (!t.quoted && t.value.rfind("_", 0) == 0) {
      header(t.value);
      if (i == tokens.size() || control(tokens[i])) throw std::runtime_error("Missing CIF value for " + t.value);
      ++i;
    } else throw std::runtime_error("Unexpected CIF token " + t.value);
  }
  if (blocks != 1) throw std::runtime_error("Folding input must contain exactly one CIF data block");
  return rfd4p::cif::parseBlockFromTokens(std::move(tokens));
}
inline bool isCifReservedWord(const std::string& s) {
  auto eqCI = [](const char* p, const char* target, size_t len) {
    for (size_t k = 0; k < len; ++k) {
      char c = p[k];
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
      if (c != target[k]) return false;
    }
    return true;
  };
  const size_t n = s.size();
  if (n >= 5 && s[4] == '_') {
    if (eqCI(s.data(), "data_", 5) || eqCI(s.data(), "save_", 5)) return true;
    if (n == 5 && (eqCI(s.data(), "loop_", 5) || eqCI(s.data(), "stop_", 5))) return true;
  } else if (n == 7 && eqCI(s.data(), "global_", 7)) {
    return true;
  }
  return false;
}
inline void quoteInto(const std::string& s, std::string& out) {
  if (s.empty()) { out.append("''", 2); return; }
  bool hasSpecial = (s[0] == '_' || s[0] == ';');
  bool hasNl = false, hasSq = false, hasDq = false;
  for (char c : s) {
    if (c == ' ' || c == '\t' || c == '#') hasSpecial = true;
    else if (c == '\n' || c == '\r') { hasSpecial = true; hasNl = true; }
    else if (c == '\'') { hasSpecial = true; hasSq = true; }
    else if (c == '"') { hasSpecial = true; hasDq = true; }
  }
  if (!hasSpecial && !isCifReservedWord(s)) { out.append(s); return; }
  if (!hasNl) {
    if (!hasSq) { out.push_back('\''); out.append(s); out.push_back('\''); return; }
    if (!hasDq) { out.push_back('"'); out.append(s); out.push_back('"'); return; }
  }
  if (s[0] == ';' || s.find("\n;") != std::string::npos || s.find("\r;") != std::string::npos)
    throw std::runtime_error("CIF value contains an unrepresentable semicolon delimiter");
  out.append("\n;", 2); out.append(s); out.append("\n;\n", 3);
}
inline std::string quote(const std::string& s) {
  std::string out;
  quoteInto(s, out);
  return out;
}
inline std::string serialize(const Block& block, const std::string& name = "fold") {
  size_t est = 32;
  for (const auto& [cat, columns] : block) {
    if (columns.empty()) continue;
    const size_t n = columns.begin()->second.size();
    est += columns.size() * (cat.size() + 20) + n * columns.size() * 8;
  }
  std::string out;
  out.reserve(est);
  out += "data_"; out += name; out += "\n#\n";
  std::vector<const std::vector<std::string>*> colVecs;
  for (const auto& [cat, columns] : block) {
    if (columns.empty() || columns.begin()->second.empty()) continue;
    const size_t n = columns.begin()->second.size();
    // The shared component reader uses scalar chem_comp identifiers. Atom and
    // bond categories remain loops even for a one-atom component.
    if (cat == "chem_comp" && n == 1) {
      for (const auto& [col, vals] : columns) {
        if (vals.size() != 1) throw std::runtime_error("Ragged CIF category " + cat);
        out.push_back('_'); out += cat; out.push_back('.'); out += col; out.push_back(' ');
        quoteInto(vals[0], out);
        out.push_back('\n');
      }
      out += "#\n"; continue;
    }
    out += "loop_\n";
    colVecs.clear();
    colVecs.reserve(columns.size());
    for (const auto& [col, vals] : columns) {
      if (vals.size() != n) throw std::runtime_error("Ragged CIF category " + cat);
      out.push_back('_'); out += cat; out.push_back('.'); out += col; out.push_back('\n');
      colVecs.push_back(&vals);
    }
    const size_t ncols = colVecs.size();
    for (size_t r = 0; r < n; ++r) {
      for (size_t c = 0; c < ncols; ++c) {
        quoteInto((*colVecs[c])[r], out);
        out.push_back(' ');
      }
      out.push_back('\n');
    }
    out += "#\n";
  }
  return out;
}
inline std::string at(const Category& cat, const std::string& key, size_t i, const std::string& fallback = "?") {
  auto p = cat.find(key);
  return p == cat.end() ? fallback : p->second.at(i);
}
inline bool absent(const std::string& s) { return s.empty() || s == "." || s == "?"; }

inline void fileField(Json& body, const char* inlineKey, const char* pathKey, const fs::path& source) {
  const auto* path = body.get(pathKey);
  if (!path) return;
  if (body.get(inlineKey)) throw std::runtime_error(std::string("Use only one of ") + inlineKey + "/" + pathKey);
  fs::path p = string(path, pathKey);
  if (p.is_relative()) p = source.parent_path() / p;
  const auto text = read(p);
  field(body, inlineKey) = value(text);
  erase(body, pathKey);
}
}  // namespace lf::input
