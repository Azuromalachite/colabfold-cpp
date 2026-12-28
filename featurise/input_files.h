// Filesystem boundary shared by the native CUDA and Metal request adapters.
// The existing job reader stays responsible for model semantics.
#pragma once
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <unordered_set>
#include "json.h"
#include "msa.h"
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
inline size_t estimateDumpSize(const Json& j, int depth = 0) {
  if (j.isNull()) return 4;
  if (j.kind == Json::Bool) return j.b ? 4 : 5;
  if (j.isNumber()) return 8;
  if (j.isString()) return j.s.size() + 2;
  if (j.isArray()) {
    const size_t n = j.a.size();
    if (n == 0) return 2;
    if (j.a[0].isNumber()) return 2 + n * 8;
    if (j.a[0].isString()) {
      size_t est = 2;
      for (size_t i = 0; i < n; ++i)
        est += j.a[i].isString() ? (j.a[i].s.size() + 3) : 16;
      return est;
    }
    if (depth >= 2) return 2 + n * 16;
    size_t est = 2 + n;
    for (size_t i = 0; i < n; ++i) est += estimateDumpSize(j.a[i], depth + 1);
    return est;
  }
  size_t est = 2 + j.o.size() * 4;
  for (const auto& [k, v] : j.o) est += k.size() + estimateDumpSize(v, depth + 1);
  return est;
}

namespace detail_num {
// 32-byte aligned entry keeps exactVal + text in a single cache line for formatNumberToBuf(),
// while compact exactVal[] keeps 0..3175 (~25 KB) hot in L1 during tryParseFlatMat2D().
struct alignas(32) CentiFmtEntry {
  double exactVal;
  char text[23];
  uint8_t len;
};
struct CentiFmtTable {
  static constexpr int kMaxCenti = 10000;  // 0.00..100.00 (PAE, contact_probs, atom_plddts)
  double exactVal[kMaxCenti + 1];
  CentiFmtEntry entries[kMaxCenti + 1];
  CentiFmtTable() {
    for (int k = 0; k <= kMaxCenti; ++k) {
      const double v = (double)k / 100.0;
      exactVal[k] = v;
      entries[k].exactVal = v;
      char* buf = entries[k].text;
      std::memset(buf, 0, sizeof(entries[k].text));
      size_t len = 0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
      auto res = std::to_chars(buf, buf + sizeof(entries[k].text), v, std::chars_format::general, 17);
      if (res.ec == std::errc{}) {
        len = (size_t)(res.ptr - buf);
      } else {
        int n = std::snprintf(buf, sizeof(entries[k].text), "%.17g", v);
        len = (n > 0 && (size_t)n < sizeof(entries[k].text)) ? (size_t)n : 0;
      }
#else
      int n = std::snprintf(buf, sizeof(entries[k].text), "%.17g", v);
      len = (n > 0 && (size_t)n < sizeof(entries[k].text)) ? (size_t)n : 0;
#endif
      if (len == 0 || len >= sizeof(entries[k].text)) {
        // Defensive: disable fast hit if a non-standard runtime/locale ever overflows text[23].
        entries[k].exactVal = std::numeric_limits<double>::quiet_NaN();
        entries[k].len = 0;
      } else {
        entries[k].len = (uint8_t)len;
      }
    }
  }
};
inline const CentiFmtTable& centiFmtTable() {
  static const CentiFmtTable table;
  return table;
}
}  // namespace detail_num

// Format a finite double into `dst` (which must hold at least 64 bytes) with byte-exact %.17g parity.
inline size_t formatNumberToBuf(double v, char* dst, const detail_num::CentiFmtTable& tbl = detail_num::centiFmtTable()) {
  if (v > 0.0 && v <= 100.0) {
    const int k = (int)(v * 100.0 + 0.5);
    if ((unsigned)k <= (unsigned)detail_num::CentiFmtTable::kMaxCenti) {
      const auto& e = tbl.entries[k];
      if (v == e.exactVal) {
        if (e.len <= 20) std::memcpy(dst, e.text, 20);
        else std::memcpy(dst, e.text, e.len);
        return e.len;
      }
    }
  }
  if (!std::isfinite(v)) throw std::runtime_error("Cannot write a nonfinite JSON number");
  if (v >= -999999999999999.0 && v <= 999999999999999.0 && std::trunc(v) == v) {
    if (v == 0.0) {
      if (std::signbit(v)) { dst[0] = '-'; dst[1] = '0'; return 2; }
      dst[0] = '0';
      return 1;
    }
    int64_t iv = (int64_t)v;
    uint64_t uv = iv < 0 ? ((uint64_t)(-(iv + 1)) + 1ULL) : (uint64_t)iv;
    char tmp[24];
    char* p = tmp + sizeof(tmp);
    do { *--p = (char)('0' + (uv % 10)); uv /= 10; } while (uv != 0);
    if (iv < 0) *--p = '-';
    const size_t len = (size_t)(tmp + sizeof(tmp) - p);
    std::memcpy(dst, p, len);
    return len;
  }
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  auto res = std::to_chars(dst, dst + 64, v, std::chars_format::general, 17);
  if (res.ec == std::errc{}) return (size_t)(res.ptr - dst);
#endif
  return (size_t)std::snprintf(dst, 64, "%.17g", v);
}

inline void dumpNumberInto(double v, std::string& out) {
  char buf[64];
  const size_t len = formatNumberToBuf(v, buf);
  out.append(buf, len);
}

inline void dumpInto(const Json& j, std::string& out, bool allowParallel = false) {
  if (j.isNull()) { out.append("null", 4); return; }
  if (j.kind == Json::Bool) { if (j.b) out.append("true", 4); else out.append("false", 5); return; }
  if (j.isNumber()) { dumpNumberInto(j.n, out); return; }
  if (j.isString()) { dumpStringInto(j.s, out); return; }
  if (j.isArray()) {
    const size_t n = j.a.size();
    // Parallelize large 2D/nested arrays (such as N x N PAE matrices in confidences.json) across chunks.
    if (allowParallel && n >= 128 && j.a[0].isArray() && j.a[0].a.size() >= 128) {
      const size_t chunkRows = std::max<size_t>(32, (n + 15) / 16);
      const size_t nChunks = (n + chunkRows - 1) / chunkRows;
      std::vector<std::string> parts(nChunks);
      std::vector<std::exception_ptr> errs(nChunks);
      lf::detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t c = lo; c < hi; ++c) {
          try {
            const size_t r0 = c * chunkRows;
            const size_t r1 = std::min(n, r0 + chunkRows);
            std::string& dst = parts[c];
            size_t est = 0;
            for (size_t i = r0; i < r1; ++i) est += estimateDumpSize(j.a[i], 2) + 1;
            dst.reserve(est);
            for (size_t i = r0; i < r1; ++i) {
              if (i > 0) dst.push_back(',');
              dumpInto(j.a[i], dst, false);
            }
          } catch (...) {
            errs[c] = std::current_exception();
          }
        }
      });
      for (auto& e : errs) if (e) std::rethrow_exception(e);
      size_t addBytes = 2;
      for (const auto& s : parts) addBytes += s.size();
      out.reserve(out.size() + addBytes);
      out.push_back('[');
      for (const auto& s : parts) out.append(s);
      out.push_back(']');
      return;
    }
    out.push_back('[');
    for (size_t i = 0; i < n; ++i) {
      if (i) out.push_back(',');
      dumpInto(j.a[i], out, false);
    }
    out.push_back(']');
    return;
  }
  out.push_back('{');
  for (size_t i = 0; i < j.o.size(); ++i) {
    if (i) out.push_back(',');
    dumpStringInto(j.o[i].first, out);
    out.push_back(':');
    dumpInto(j.o[i].second, out, allowParallel);
  }
  out.push_back('}');
}
inline std::string dump(const Json& j, bool allowParallel = true) {
  std::string out;
  out.reserve(estimateDumpSize(j));
  dumpInto(j, out, allowParallel);
  return out;
}
inline std::string read(const fs::path& path) {
  const std::string pstr = path.string();
  FILE* fp = std::fopen(pstr.c_str(), "rb");
  if (!fp) throw std::runtime_error("Cannot read " + pstr);
  struct FileGuard {
    FILE* f;
    ~FileGuard() { if (f) std::fclose(f); }
  } guard{fp};
  // Opening a directory can succeed and yield zero bytes, just like an empty file.
  std::error_code ec; if (fs::is_directory(path, ec)) throw std::runtime_error("Cannot read " + pstr);
  // Match the search, BinaryCIF and Zstandard readers, including large combined jobs.
  constexpr size_t MAX_FILE_BYTES = (size_t)1ULL << 30;
  std::string bytes;
#ifdef _WIN32
  struct __stat64 st;
  const bool hasStat = (_fstat64(_fileno(fp), &st) == 0);
  const bool isReg = hasStat && ((st.st_mode & _S_IFMT) == _S_IFREG);
#else
  struct stat st;
  const bool hasStat = (::fstat(::fileno(fp), &st) == 0);
  const bool isReg = hasStat && S_ISREG(st.st_mode);
#endif
  auto failTooLarge = [&] {
    throw std::runtime_error("Input file exceeds limit (" + std::to_string(MAX_FILE_BYTES) + " bytes): " + pstr);
  };
  if (isReg && st.st_size > 0) {
    if ((uint64_t)st.st_size > (uint64_t)MAX_FILE_BYTES) failTooLarge();
    const size_t sz = (size_t)st.st_size;
    bytes.resize(sz);
    size_t got = 0;
    while (got < sz) {
      const size_t n = std::fread(&bytes[got], 1, sz - got, fp);
      got += n;
      if (n == 0 || got < sz) {
        if (std::ferror(fp)) throw std::runtime_error("Failed reading " + pstr);
        if (n == 0) { bytes.resize(got); break; }
      }
    }
    if (got == sz) {
      char extra[65536];
      for (;;) {
        const size_t n = std::fread(extra, 1, sizeof extra, fp);
        if (n > 0) {
          if (n > MAX_FILE_BYTES || bytes.size() > MAX_FILE_BYTES - n) failTooLarge();
          bytes.append(extra, n);
        }
        if (n < sizeof extra) {
          if (std::ferror(fp)) throw std::runtime_error("Failed reading " + pstr);
          break;
        }
      }
    }
  } else {
    char buf[65536];
    for (;;) {
      const size_t n = std::fread(buf, 1, sizeof buf, fp);
      if (n > 0) {
        if (n > MAX_FILE_BYTES || bytes.size() > MAX_FILE_BYTES - n) failTooLarge();
        bytes.append(buf, n);
      }
      if (n < sizeof buf) {
        if (std::ferror(fp)) throw std::runtime_error("Failed reading " + pstr);
        break;
      }
    }
  }
  if (zstd::isCompressed(bytes)) return zstd::decompress(bytes, pstr.c_str(), MAX_FILE_BYTES);
  const bool gzip = bytes.compare(0, 2, "\x1f\x8b") == 0;
  const bool xz = bytes.compare(0, 6, std::string("\xfd" "7zXZ\0", 6)) == 0;
  if (!gzip && !xz) return bytes;
  std::string().swap(bytes);   // gzip and xz read the file directly
  int status = 0;
  const auto text = search::runCapture(std::string(gzip ? "gzip" : "xz") +
      " -dc < " + search::shellQuote(pstr), status, MAX_FILE_BYTES);
  if (status) throw std::runtime_error("Cannot decompress " + pstr);
  return text;
}
inline void write(const fs::path& path, const std::string& text) {
  const std::string pstr = path.string();
  FILE* fp = std::fopen(pstr.c_str(), "wb");
  if (!fp) throw std::runtime_error("Cannot write " + pstr);
  struct WriteGuard {
    FILE* f;
    ~WriteGuard() { if (f) std::fclose(f); }
  } guard{fp};
  if ((!text.empty() && std::fwrite(text.data(), 1, text.size(), fp) != text.size()) || std::fflush(fp) != 0)
    throw std::runtime_error("Cannot write " + pstr);
  guard.f = nullptr;
  if (std::fclose(fp) != 0) throw std::runtime_error("Cannot close " + pstr);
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

inline void fileField(Json& body, const char* inlineKey, const char* pathKey, const fs::path& source,
                      bool sandboxPaths = false) {
  const auto* path = body.get(pathKey);
  if (!path) return;
  if (body.get(inlineKey)) throw std::runtime_error(std::string("Use only one of ") + inlineKey + "/" + pathKey);
  const std::string raw = string(path, pathKey);
  if (raw.empty() || raw.find('\0') != std::string::npos)
    throw std::runtime_error(std::string(pathKey) + " must be a non-empty valid path");
  const fs::path p(raw);
  fs::path target;
  if (sandboxPaths) {
    if (p.is_absolute())
      throw std::runtime_error(std::string(pathKey) + " must be a relative path within the job directory");
    const fs::path baseDir = source.parent_path().empty() ? fs::current_path() : source.parent_path();
    const fs::path base = fs::weakly_canonical(baseDir);
    const fs::path resolved = fs::weakly_canonical(base / p);
    auto baseIt = base.begin(), resIt = resolved.begin();
    for (; baseIt != base.end(); ++baseIt, ++resIt) {
      if (resIt == resolved.end() || *resIt != *baseIt)
        throw std::runtime_error(std::string(pathKey) + " escapes the job directory");
    }
    if (resIt == resolved.end())
      throw std::runtime_error(std::string(pathKey) + " must point to a file within the job directory");
    target = resolved;
  } else {
    target = p.is_absolute() ? p : (source.parent_path().empty() ? p : source.parent_path() / p);
  }
  const auto text = read(target);
  field(body, inlineKey) = value(text);
  erase(body, pathKey);
}
}  // namespace lf::input
