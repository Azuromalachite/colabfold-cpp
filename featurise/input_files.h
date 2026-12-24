// Filesystem boundary shared by the native CUDA and Metal request adapters.
// The existing job reader stays responsible for model semantics.
#pragma once
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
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
inline std::string dump(const Json& j) {
  if (j.isNull()) return "null";
  if (j.kind == Json::Bool) return j.b ? "true" : "false";
  if (j.isNumber()) {
    if (!std::isfinite(j.n)) throw std::runtime_error("Cannot write a nonfinite JSON number");
    std::ostringstream out; out << std::setprecision(17) << j.n; return out.str();
  }
  if (j.isString()) {
    std::string out = "\"";
    for (unsigned char c : j.s) {
      if (c == '"' || c == '\\') { out += '\\'; out += c; }
      else if (c < 32) { char b[7]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
      else out += c;
    }
    return out + '"';
  }
  std::string out = j.isArray() ? "[" : "{";
  if (j.isArray()) for (const auto& v : j.a) out += (out.size() > 1 ? "," : "") + dump(v);
  else for (const auto& [k, v] : j.o) out += (out.size() > 1 ? "," : "") + dump(value(k)) + ":" + dump(v);
  return out + (j.isArray() ? "]" : "}");
}
inline std::string read(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot read " + path.string());
  std::ostringstream out; out << f.rdbuf();
  if (f.bad()) throw std::runtime_error("Failed reading " + path.string());
  const auto bytes = out.str();
  if (zstd::isCompressed(bytes)) return zstd::decompress(bytes, path.c_str());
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
  const auto tokens = rfd4p::cif::tokenize(text, true);
  size_t blocks = 0, i = 0;
  std::set<std::string> fields;
  auto control = [](const auto& t) {
    return !t.quoted && (t.value == "loop_" || t.value == "stop_" || t.value == "global_" ||
                        t.value.rfind("data_", 0) == 0 || t.value.rfind("save_", 0) == 0 || t.value.rfind("_", 0) == 0);
  };
  auto header = [&](const std::string& h) {
    if (h.find('.') == std::string::npos || !fields.insert(h).second)
      throw std::runtime_error("Invalid or duplicate CIF field " + h);
  };
  while (i < tokens.size()) {
    const auto& t = tokens[i++];
    if (!t.quoted && t.value.rfind("data_", 0) == 0) { ++blocks; continue; }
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
  return rfd4p::cif::parseBlock(text);
}
inline std::string quote(const std::string& s) {
  if (s.empty()) return "''";
  const std::string low = rfd4p::cif::asciiLower(s);
  bool plain = s.find_first_of(" \t\r\n'\"#") == std::string::npos && s[0] != '_' && s[0] != ';' &&
               low.rfind("data_", 0) && low.rfind("save_", 0) && low != "loop_" && low != "stop_" && low != "global_";
  if (plain) return s;
  if (s.find('\n') == std::string::npos && s.find('\r') == std::string::npos) {
    if (s.find('\'') == std::string::npos) return "'" + s + "'";
    if (s.find('"') == std::string::npos) return "\"" + s + "\"";
  }
  if (s.rfind(";", 0) == 0 || s.find("\n;") != std::string::npos || s.find("\r;") != std::string::npos)
    throw std::runtime_error("CIF value contains an unrepresentable semicolon delimiter");
  return "\n;" + s + "\n;\n";
}
inline std::string serialize(const Block& block, const std::string& name = "fold") {
  std::string out = "data_" + name + "\n#\n";
  for (const auto& [cat, columns] : block) {
    if (columns.empty() || columns.begin()->second.empty()) continue;
    const size_t n = columns.begin()->second.size();
    // The shared component reader uses scalar chem_comp identifiers. Atom and
    // bond categories remain loops even for a one-atom component.
    if (cat == "chem_comp" && n == 1) {
      for (const auto& [col, vals] : columns) {
        if (vals.size() != 1) throw std::runtime_error("Ragged CIF category " + cat);
        out += "_" + cat + "." + col + " " + quote(vals[0]) + "\n";
      }
      out += "#\n"; continue;
    }
    out += "loop_\n";
    for (const auto& [col, vals] : columns) {
      if (vals.size() != n) throw std::runtime_error("Ragged CIF category " + cat);
      out += "_" + cat + "." + col + "\n";
    }
    for (size_t r = 0; r < n; ++r) {
      for (const auto& [col, vals] : columns) out += quote(vals[r]) + " ";
      out += '\n';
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
