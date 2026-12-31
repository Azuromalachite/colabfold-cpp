// Filesystem boundary shared by the native CUDA and Metal request adapters.
// The existing job reader stays responsible for model semantics.
#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <unordered_set>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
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
  const size_t n = j.o.size();
  if (n <= 16) {
    for (size_t i = 0; i < n; ++i) {
      const std::string& k = j.o[i].first;
      for (size_t p = 0; p < i; ++p) {
        if (j.o[p].first == k) throw std::runtime_error("Duplicate folding input JSON key: " + k);
      }
      uniqueKeys(j.o[i].second);
    }
  } else {
    // Open-addressed hash table of indices preserving exact insertion-order duplicate & child recursion.
    size_t cap = 64;
    const size_t minCap = n * 2 + 4;
    while (cap < minCap) cap <<= 1;
    const size_t mask = cap - 1;
    struct Slot { uint64_t hash; size_t idxPlus1; };
    std::vector<Slot> tab(cap, {0, 0});
    for (size_t i = 0; i < n; ++i) {
      const std::string& k = j.o[i].first;
      const char* d = k.data();
      const size_t kn = k.size();
      uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t)kn * 0x9e3779b97f4a7c15ULL);
      size_t off = 0;
      while (off + 8 <= kn) {
        uint64_t w;
        std::memcpy(&w, d + off, 8);
        h = (h ^ w) * 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        off += 8;
      }
      if (off < kn) {
        uint64_t w = 0;
        std::memcpy(&w, d + off, kn - off);
        h = (h ^ w) * 0x94d049bb133111ebULL;
      }
      h ^= h >> 30;
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 27;
      size_t slot = (size_t)h & mask;
      for (;;) {
        if (tab[slot].idxPlus1 == 0) {
          tab[slot] = {h, i + 1};
          break;
        }
        if (tab[slot].hash == h && j.o[tab[slot].idxPlus1 - 1].first == k)
          throw std::runtime_error("Duplicate folding input JSON key: " + k);
        slot = (slot + 1) & mask;
      }
      uniqueKeys(j.o[i].second);
    }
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
inline constexpr char kDig2[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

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

// Ultra-compact 10 KB L1D-resident encoding of all 10,001 centi values 0.00..100.00,
// derived directly from CentiFmtTable (SSOT) and self-verified byte-for-byte at init time.
// Every %.17g rendering of k/100.0 is either exact decimal (code == 0), or prefix(k) + '0'^run + digit,
// or prefix(k-1) + '9'^run + digit with run in [12, 15] and a single trailing digit '1'..'9'.
// Bit layout (code != 0): bit 7 = is9, bits 5..4 = (run - 12), bits 3..0 = tailDigit (1..9).
struct CentiPackedTable {
  uint8_t code[CentiFmtTable::kMaxCenti + 1];
  uint8_t exactLen[CentiFmtTable::kMaxCenti + 1];  // for fast byte-size estimation
  bool valid = true;

  static inline size_t formatCode(uint16_t k, uint8_t c, char* dst) noexcept {
    static constexpr char kFill[2][16] = {
        {'0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0'},
        {'9','9','9','9','9','9','9','9','9','9','9','9','9','9','9','9'}};
    char* p = dst;
    if (c == 0) {
      if (k == 10000) {
        p[0] = '1'; p[1] = '0'; p[2] = '0';
        return 3;
      }
      const unsigned ip = (unsigned)k / 100u;
      const unsigned fp = (unsigned)k - ip * 100u;
      if (ip >= 10u) {
        std::memcpy(p, kDig2 + ip * 2u, 2);
        p += 2;
      } else {
        *p++ = (char)('0' + ip);
      }
      if (fp != 0u) {
        *p++ = '.';
        const char* f2 = kDig2 + fp * 2u;
        *p++ = f2[0];
        if (f2[1] != '0') *p++ = f2[1];
      }
      return (size_t)(p - dst);
    }
    const unsigned is9 = (unsigned)c >> 7;
    const unsigned pk = (unsigned)k - is9;
    const unsigned ip = pk / 100u;
    const unsigned fp = pk - ip * 100u;
    if (ip >= 10u) {
      std::memcpy(p, kDig2 + ip * 2u, 2);
      p += 2;
    } else {
      *p++ = (char)('0' + ip);
    }
    *p++ = '.';
    std::memcpy(p, kDig2 + fp * 2u, 2);
    p += 2;
    const unsigned run = 12u + (((unsigned)c >> 4) & 3u);
    std::memcpy(p, kFill[is9], 16);
    p += run;
    *p++ = (char)('0' + (c & 0x0Fu));
    return (size_t)(p - dst);
  }

  CentiPackedTable() {
    const auto& tbl = centiFmtTable();
    for (int k = 0; k <= CentiFmtTable::kMaxCenti; ++k) {
      const auto& e = tbl.entries[k];
      if (e.len == 0 || e.len > 22) {
        valid = false;
        break;
      }
      exactLen[k] = e.len;
      char check[32];
      // Try exact short representation first (code == 0).
      const size_t n0 = formatCode((uint16_t)k, 0, check);
      if (n0 == e.len && std::memcmp(check, e.text, e.len) == 0) {
        code[k] = 0;
        continue;
      }
      // Otherwise encode prefix + run of 12..15 zeros or nines + 1 tail digit, and round-trip verify.
      bool matched = false;
      if (e.len >= 16) {
        const char tailCh = e.text[e.len - 1];
        if (tailCh >= '1' && tailCh <= '9') {
          const char runCh = e.text[e.len - 2];
          if (runCh == '0' || runCh == '9') {
            const uint8_t is9Bit = (runCh == '9') ? 0x80u : 0x00u;
            const uint8_t tailNib = (uint8_t)(tailCh - '0');
            for (unsigned run = 12u; run <= 15u; ++run) {
              const uint8_t cand = (uint8_t)(is9Bit | ((run - 12u) << 4) | tailNib);
              const size_t nc = formatCode((uint16_t)k, cand, check);
              if (nc == e.len && std::memcmp(check, e.text, e.len) == 0) {
                code[k] = cand;
                matched = true;
                break;
              }
            }
          }
        }
      }
      if (!matched) {
        valid = false;
        break;
      }
    }
  }
};
inline const CentiPackedTable& centiPackedTable() {
  static const CentiPackedTable table;
  return table;
}
}  // namespace detail_num

// Format a finite double into `dst` (which must hold at least 64 bytes) with byte-exact %.17g parity.
inline size_t formatNumberToBuf(double v, char* dst, const detail_num::CentiFmtTable& tbl = detail_num::centiFmtTable()) {
  if (v == 0.0) {
    if (std::signbit(v)) { dst[0] = '-'; dst[1] = '0'; return 2; }
    dst[0] = '0';
    return 1;
  }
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
    int64_t iv = (int64_t)v;
    uint64_t uv = iv < 0 ? ((uint64_t)(-(iv + 1)) + 1ULL) : (uint64_t)iv;
    char tmp[24];
    char* p = tmp + sizeof(tmp);
    while (uv >= 100u) {
      const unsigned q = (unsigned)(uv % 100u);
      uv /= 100u;
      p -= 2;
      std::memcpy(p, detail_num::kDig2 + q * 2u, 2);
    }
    if (uv >= 10u) {
      p -= 2;
      std::memcpy(p, detail_num::kDig2 + (unsigned)uv * 2u, 2);
    } else {
      *--p = (char)('0' + uv);
    }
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

// Leaf helper keeps stage[4096] off recursive dumpInto frames (safe on 512 KiB stacks at deep JSON nesting).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline size_t dumpNumberRunInto(const std::vector<Json>& arr, size_t start, std::string& out) {
  const auto& tbl = detail_num::centiFmtTable();
  char stage[4096];
  size_t pos = 0;
  const size_t n = arr.size();
  size_t i = start;
  for (; i < n && arr[i].isNumber(); ++i) {
    if (pos + 80 > sizeof(stage)) { out.append(stage, pos); pos = 0; }
    if (i) stage[pos++] = ',';
    pos += formatNumberToBuf(arr[i].n, stage + pos, tbl);
  }
  if (pos) out.append(stage, pos);
  return i;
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
    if (n > 0 && j.a[0].isNumber()) {
      size_t i = 0;
      while (i < n) {
        if (j.a[i].isNumber()) {
          i = dumpNumberRunInto(j.a, i, out);
        } else {
          if (i) out.push_back(',');
          dumpInto(j.a[i], out, false);
          ++i;
        }
      }
    } else {
      for (size_t i = 0; i < n; ++i) {
        if (i) out.push_back(',');
        dumpInto(j.a[i], out, false);
      }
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
  constexpr size_t MAX_FILE_BYTES = (size_t)1ULL << 30;
  std::string bytes;
#ifdef _WIN32
  struct __stat64 st;
  const bool hasStat = (_fstat64(_fileno(fp), &st) == 0);
  const bool isDir = hasStat && ((st.st_mode & _S_IFMT) == _S_IFDIR);
  const bool isReg = hasStat && ((st.st_mode & _S_IFMT) == _S_IFREG);
#else
  struct stat st;
  const bool hasStat = (::fstat(::fileno(fp), &st) == 0);
  const bool isDir = hasStat && S_ISDIR(st.st_mode);
  const bool isReg = hasStat && S_ISREG(st.st_mode);
#endif
  if (isDir) throw std::runtime_error("Cannot read " + pstr);
  if (!hasStat) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) throw std::runtime_error("Cannot read " + pstr);
  }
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

namespace detail_io {

// Zero-copy read-only POSIX mmap view for large (>= 64 KB) regular uncompressed files,
// transparently falling back to lf::input::read() for small, non-regular, compressed, or Windows files.
class MappedReadFile {
 public:
  MappedReadFile() = default;
  MappedReadFile(const MappedReadFile&) = delete;
  MappedReadFile& operator=(const MappedReadFile&) = delete;
  MappedReadFile(MappedReadFile&& other) noexcept
      :
#if !defined(_WIN32)
        mapAddr_(other.mapAddr_),
        mapLen_(other.mapLen_),
#endif
        owned_(std::move(other.owned_)) {
#if !defined(_WIN32)
    other.mapAddr_ = nullptr;
    other.mapLen_ = 0;
#endif
  }
  MappedReadFile& operator=(MappedReadFile&& other) noexcept {
    if (this != &other) {
      reset();
#if !defined(_WIN32)
      mapAddr_ = other.mapAddr_;
      mapLen_ = other.mapLen_;
      other.mapAddr_ = nullptr;
      other.mapLen_ = 0;
#endif
      owned_ = std::move(other.owned_);
    }
    return *this;
  }
  ~MappedReadFile() { reset(); }

  std::string_view view() const noexcept {
#if !defined(_WIN32)
    if (mapAddr_) return std::string_view(static_cast<const char*>(mapAddr_), mapLen_);
#endif
    return std::string_view(owned_.data(), owned_.size());
  }

  bool isMapped() const noexcept {
#if !defined(_WIN32)
    return mapAddr_ != nullptr;
#else
    return false;
#endif
  }

  void reset() noexcept {
#if !defined(_WIN32)
    if (mapAddr_) {
      (void)::munmap(mapAddr_, mapLen_);
      mapAddr_ = nullptr;
      mapLen_ = 0;
    }
#endif
    std::string{}.swap(owned_);
  }

  static MappedReadFile open(const fs::path& path) {
    MappedReadFile res;
#if !defined(_WIN32)
    constexpr size_t MAX_FILE_BYTES = (size_t)1ULL << 30;
    constexpr size_t kMinMapBytes = 65536;
    const std::string pstr = path.string();
    struct stat st;
    // Pre-gate ::open with ::stat so FIFOs, pipes, directories, missing files, and out-of-range sizes
    // are never opened twice before falling back to lf::input::read().
    if (::stat(pstr.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
        st.st_size >= (off_t)kMinMapBytes && (uint64_t)st.st_size <= (uint64_t)MAX_FILE_BYTES) {
      int openFlags = O_RDONLY;
#ifdef O_CLOEXEC
      openFlags |= O_CLOEXEC;
#endif
      const int fd = ::open(pstr.c_str(), openFlags);
      if (fd >= 0) {
        struct FdGuard {
          int f;
          ~FdGuard() { if (f >= 0) (void)::close(f); }
        } guard{fd};
        struct stat fst;
        if (::fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode) &&
            fst.st_size >= (off_t)kMinMapBytes && (uint64_t)fst.st_size <= (uint64_t)MAX_FILE_BYTES) {
          unsigned char hdr[6] = {};
          size_t got = 0;
          while (got < sizeof hdr) {
            const ssize_t n = ::pread(fd, hdr + got, sizeof(hdr) - got, (off_t)got);
            if (n > 0) { got += (size_t)n; continue; }
            if (n < 0 && errno == EINTR) continue;
            break;
          }
          const bool isZstd = zstd::isCompressed(hdr, got);
          const bool isGzip = got >= 2 && hdr[0] == 0x1f && hdr[1] == 0x8b;
          const bool isXz = got == 6 && hdr[0] == 0xfd && hdr[1] == '7' && hdr[2] == 'z' &&
                            hdr[3] == 'X' && hdr[4] == 'Z' && hdr[5] == 0x00;
          if (got == sizeof(hdr) && !isZstd && !isGzip && !isXz) {
            const size_t sz = (size_t)fst.st_size;
            void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (addr != MAP_FAILED) {
#ifdef MADV_SEQUENTIAL
              (void)::madvise(addr, sz, MADV_SEQUENTIAL);
#endif
              res.mapAddr_ = addr;
              res.mapLen_ = sz;
              return res;
            }
          }
        }
      }
    }
#endif
    res.owned_ = read(path);
    return res;
  }

 private:
#if !defined(_WIN32)
  void* mapAddr_ = nullptr;
  size_t mapLen_ = 0;
#endif
  std::string owned_;
};

// Streaming buffered file writer using a 256 KB L2-resident staging buffer and direct POSIX ::write()
// (with portable FILE* fallback on Windows) so large JSON outputs never materialize in RAM.
class BufferedFileWriter {
 public:
  static constexpr size_t kBufCap = 262144;
  static constexpr size_t kDirectWriteThreshold = 65536;

  explicit BufferedFileWriter(const fs::path& path, size_t estBytes = 0)
      : pathStr_(path.string()), buf_(new char[kBufCap]) {
#if !defined(_WIN32)
    int flags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    fd_ = ::open(pathStr_.c_str(), flags, 0666);
    if (fd_ < 0) throw std::runtime_error("Cannot write " + pathStr_);
#if defined(__linux__) && defined(FALLOC_FL_KEEP_SIZE)
    if (estBytes >= kDirectWriteThreshold && estBytes <= (size_t)INT64_MAX) {
      (void)::fallocate(fd_, FALLOC_FL_KEEP_SIZE, 0, (off_t)estBytes);
    }
#else
    (void)estBytes;
#endif
#else
    (void)estBytes;
    fp_ = std::fopen(pathStr_.c_str(), "wb");
    if (!fp_) throw std::runtime_error("Cannot write " + pathStr_);
#endif
  }

  BufferedFileWriter(const BufferedFileWriter&) = delete;
  BufferedFileWriter& operator=(const BufferedFileWriter&) = delete;

  ~BufferedFileWriter() {
#if !defined(_WIN32)
    if (fd_ >= 0) {
      (void)::close(fd_);
      fd_ = -1;
    }
#else
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
#endif
  }

  void writeChar(char c) {
    if (len_ == kBufCap) flush();
    buf_[len_++] = c;
  }

  void writeBytes(const char* ptr, size_t n) {
    if (n == 0) return;
    if (len_ + n <= kBufCap) {
      std::memcpy(buf_.get() + len_, ptr, n);
      len_ += n;
      return;
    }
    flush();
    if (n >= kDirectWriteThreshold) {
      writeAllRaw(ptr, n);
      return;
    }
    std::memcpy(buf_.get(), ptr, n);
    len_ = n;
  }

  void flush() {
    if (len_ == 0) return;
    const size_t n = len_;
    len_ = 0;
    writeAllRaw(buf_.get(), n);
  }

  void close() {
    flush();
#if !defined(_WIN32)
    if (fd_ >= 0) {
      const int f = fd_;
      fd_ = -1;
      const int rc = ::close(f);
      if (rc != 0 && errno != EINTR) throw std::runtime_error("Cannot close " + pathStr_);
    }
#else
    if (fp_) {
      FILE* f = fp_;
      fp_ = nullptr;
      if (std::fflush(f) != 0) {
        std::fclose(f);
        throw std::runtime_error("Cannot write " + pathStr_);
      }
      if (std::fclose(f) != 0) throw std::runtime_error("Cannot close " + pathStr_);
    }
#endif
  }

 private:
  void writeAllRaw(const char* ptr, size_t n) {
#if !defined(_WIN32)
    size_t off = 0;
    while (off < n) {
      const ssize_t w = ::write(fd_, ptr + off, n - off);
      if (w > 0) { off += (size_t)w; continue; }
      if (w < 0 && errno == EINTR) continue;
      throw std::runtime_error("Cannot write " + pathStr_);
    }
#else
    if (std::fwrite(ptr, 1, n, fp_) != n) throw std::runtime_error("Cannot write " + pathStr_);
#endif
  }

  std::string pathStr_;
  std::unique_ptr<char[]> buf_;
  size_t len_ = 0;
#if !defined(_WIN32)
  int fd_ = -1;
#else
  FILE* fp_ = nullptr;
#endif
};

}  // namespace detail_io

// Reuse the native CIF lexer; validate syntax at this public boundary before
// passing tokens to the permissive RFD4 structure reader.
inline Block cif(const std::string& text) {
  return rfd4p::cif::parseBlock(text, true);
}
inline bool isCifReservedWord(const std::string& s) {
  const size_t n = s.size();
  if (n < 5) return false;
  auto eqCI = [](const char* p, const char* target, size_t len) {
    for (size_t k = 0; k < len; ++k) {
      char c = p[k];
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
      if (c != target[k]) return false;
    }
    return true;
  };
  if (s[4] == '_') {
    if (eqCI(s.data(), "data_", 5) || eqCI(s.data(), "save_", 5)) return true;
    if (n == 5 && (eqCI(s.data(), "loop_", 5) || eqCI(s.data(), "stop_", 5))) return true;
  } else if (n == 7 && eqCI(s.data(), "global_", 7)) {
    return true;
  }
  return false;
}
inline unsigned cifValueQuoteFlags(const std::string& s) {
  // Bit 0: special, bit 1: newline (\n/\r), bit 2: single quote, bit 3: double quote.
  static constexpr std::array<uint8_t, 256> kQuoteClass = [] {
    std::array<uint8_t, 256> t{};
    t[(unsigned char)' '] = 1u;
    t[(unsigned char)'\t'] = 1u;
    t[(unsigned char)'#'] = 1u;
    t[(unsigned char)'\v'] = 1u;
    t[(unsigned char)'\f'] = 1u;
    // Bit 4 means special only at the start of an unquoted value.
    for (unsigned char c : {'_', ';', '$', '[', ']'}) t[c] = 16u;
    t[(unsigned char)'\n'] = 3u;
    t[(unsigned char)'\r'] = 3u;
    t[(unsigned char)'\''] = 5u;
    t[(unsigned char)'"'] = 9u;
    return t;
  }();
  if (s.empty()) return 1u;
  const unsigned char* d = reinterpret_cast<const unsigned char*>(s.data());
  unsigned flags = kQuoteClass[d[0]] >> 4;
  for (size_t i = 0; i < s.size(); ++i) flags |= kQuoteClass[d[i]];
  return flags & 15u;
}
inline void quoteInto(const std::string& s, std::string& out) {
  const size_t n = s.size();
  if (n == 0) { out.append("''", 2); return; }
  const unsigned flags = cifValueQuoteFlags(s);
  if (!flags && (n < 5 || !isCifReservedWord(s))) { out.append(s.data(), n); return; }
  if ((flags & 2u) == 0u) {
    if ((flags & 4u) == 0u) { out.push_back('\''); out.append(s.data(), n); out.push_back('\''); return; }
    if ((flags & 8u) == 0u) { out.push_back('"'); out.append(s.data(), n); out.push_back('"'); return; }
  }
  if (s[0] == ';' || s.find("\n;") != std::string::npos || s.find("\r;") != std::string::npos)
    throw std::runtime_error("CIF value contains an unrepresentable semicolon delimiter");
  out.append("\n;", 2); out.append(s.data(), n); out.append("\n;\n", 3);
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
    if (columns.empty()) continue;
    const size_t n = columns.begin()->second.size();
    if (n == 0) {
      for (const auto& kv : columns)
        if (!kv.second.empty()) throw std::runtime_error("Ragged CIF category " + cat);
      continue;
    }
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
    const std::vector<std::string>* const* cv = colVecs.data();
    for (size_t r = 0; r < n; ++r) {
      for (size_t c = 0; c < ncols; ++c) {
        quoteInto((*cv[c])[r], out);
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
