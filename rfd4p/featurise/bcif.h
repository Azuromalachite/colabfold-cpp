// BinaryCIF, read into the same block `cif::parseBlock` returns for an mmCIF - a port of
// shared/rfd4p/pipeline/bcif.js, which says why it exists and where the format is specified.
// Every value comes back as TEXT (`.` and `?` where the mask says so), a number as the shortest
// text that reads back as the same value, so everything after the reader is the text path's.
#pragma once
#include "cif.h"
#include "../../featurise/zstd.h"
#include <cerrno>
#include <charconv>
#include <climits>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern "C" { extern char** environ; }
#endif

namespace rfd4p {
namespace bcif {

using std::string;
using std::vector;

/** A MessagePack value: the types BinaryCIF uses. */
struct Msg {
  enum K { Nil, Bool, Int, UInt, Float, Str, Bin, Arr, Map } k = Nil;
  bool b = false;
  long long i = 0;
  uint64_t u = 0;
  double f = 0;
  string s;                                  // Str and Bin
  vector<Msg> a;
  vector<std::pair<string, Msg>> m;
  const Msg* get(const string& key) const {
    for (const auto& [k2, v] : m) if (k2 == key) return &v;
    return nullptr;
  }
  double num() const { return k == Float ? f : (k == UInt ? (double)u : (double)i); }
};

class Unpacker {
 public:
  Unpacker(const string& bytes) : d_((const uint8_t*)bytes.data()), n_(bytes.size()) {}
  Msg value() {
    const uint8_t t = byte();
    Msg v;
    if (t < 0x80) { v.k = Msg::Int; v.i = t; return v; }
    if (t < 0x90) return map(t & 0x0f);
    if (t < 0xa0) return arr(t & 0x0f);
    if (t < 0xc0) return str(t & 0x1f);
    if (t >= 0xe0) { v.k = Msg::Int; v.i = (int8_t)t; return v; }
    switch (t) {
      case 0xc0: return v;
      case 0xc2: v.k = Msg::Bool; v.b = false; return v;
      case 0xc3: v.k = Msg::Bool; v.b = true; return v;
      case 0xc4: return bin(be(1));
      case 0xc5: return bin(be(2));
      case 0xc6: return bin(be(4));
      case 0xca: { uint32_t u = (uint32_t)be(4); float x; std::memcpy(&x, &u, 4); v.k = Msg::Float; v.f = x; return v; }
      case 0xcb: { uint64_t u = be(8); double x; std::memcpy(&x, &u, 8); v.k = Msg::Float; v.f = x; return v; }
      case 0xcc: v.k = Msg::Int; v.i = (long long)be(1); return v;
      case 0xcd: v.k = Msg::Int; v.i = (long long)be(2); return v;
      case 0xce: v.k = Msg::Int; v.i = (long long)be(4); return v;
      case 0xcf: v.k = Msg::UInt; v.u = be(8); return v;
      case 0xd0: v.k = Msg::Int; v.i = (int8_t)be(1); return v;
      case 0xd1: v.k = Msg::Int; v.i = (int16_t)be(2); return v;
      case 0xd2: v.k = Msg::Int; v.i = (int32_t)be(4); return v;
      case 0xd3: v.k = Msg::Int; v.i = (int64_t)be(8); return v;
      case 0xd9: return str(be(1));
      case 0xda: return str(be(2));
      case 0xdb: return str(be(4));
      case 0xdc: return arr(be(2));
      case 0xdd: return arr(be(4));
      case 0xde: return map(be(2));
      case 0xdf: return map(be(4));
      default: throw std::runtime_error("BinaryCIF: unsupported MessagePack type");
    }
  }

 private:
  static constexpr int MAX_DEPTH = 128;
  struct DepthGuard {
    int& d;
    explicit DepthGuard(int& depth) : d(depth) {
      if (++d > MAX_DEPTH) throw std::runtime_error("BinaryCIF: nesting depth limit exceeded");
    }
    ~DepthGuard() { --d; }
  };
  const uint8_t* d_;
  size_t n_, p_ = 0;
  int depth_ = 0;
  uint8_t byte() {
    if (p_ >= n_) throw std::runtime_error("BinaryCIF: truncated");
    return d_[p_++];
  }
  uint64_t be(int count) {
    const size_t c = (size_t)count;
    if (c > n_ - p_) throw std::runtime_error("BinaryCIF: truncated");
    const uint8_t* b = d_ + p_;
    p_ += c;
    uint64_t v = 0;
    for (size_t i = 0; i < c; ++i) v = (v << 8) | b[i];
    return v;
  }
  Msg str(uint64_t len) {
    if (len > n_ - p_) throw std::runtime_error("BinaryCIF: truncated");
    Msg v; v.k = Msg::Str; v.s.assign((const char*)d_ + p_, len); p_ += len; return v;
  }
  Msg bin(uint64_t len) { Msg v = str(len); v.k = Msg::Bin; return v; }
  Msg arr(uint64_t len) {
    DepthGuard guard(depth_);
    Msg v; v.k = Msg::Arr;
    if (len <= n_ - p_) v.a.reserve((size_t)len);
    for (uint64_t i = 0; i < len; ++i) v.a.push_back(value());
    return v;
  }
  Msg map(uint64_t len) {
    DepthGuard guard(depth_);
    Msg v; v.k = Msg::Map;
    if (len <= (n_ - p_) / 2) v.m.reserve((size_t)len);
    for (uint64_t i = 0; i < len; ++i) {
      Msg key = value();
      Msg val = value();
      v.m.push_back({std::move(key.s), std::move(val)});
    }
    return v;
  }
};

/** Whether these bytes are BinaryCIF: a MessagePack map, where an mmCIF starts with text. */
inline bool isBinaryCif(const string& bytes) {
  if (bytes.empty()) return false;
  const uint8_t t = (uint8_t)bytes[0];
  return (t >= 0x80 && t <= 0x8f) || t == 0xde || t == 0xdf;
}

/** A decoded column: numbers or strings. */
struct Column {
  bool strings = false;
  vector<double> num;
  vector<string> str;
};

inline Column byteArray(const string& data, int type) {
  Column c;
  size_t size = 0;
  switch (type) { case 1: case 4: size = 1; break; case 2: case 5: size = 2; break; case 3: case 6: case 32: size = 4; break; case 33: size = 8; break;
    default: throw std::runtime_error("BinaryCIF: unknown ByteArray type"); }
  if (data.size() % size != 0) throw std::runtime_error("BinaryCIF: incomplete ByteArray element");
  const size_t n = data.size() / size;
  c.num.resize(n);
  const auto* p = (const uint8_t*)data.data();
  double* dst = c.num.data();
  auto le16 = [](const uint8_t* b) -> uint16_t { return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8)); };
  auto le32 = [](const uint8_t* b) -> uint32_t {
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
  };
  auto le64 = [&](const uint8_t* b) -> uint64_t {
    return (uint64_t)le32(b) | ((uint64_t)le32(b + 4) << 32);
  };
  switch (type) {
    case 1: for (size_t i = 0; i < n; ++i) dst[i] = (int8_t)p[i]; break;
    case 2: for (size_t i = 0; i < n; ++i) dst[i] = (int16_t)le16(p + i * 2); break;
    case 3: for (size_t i = 0; i < n; ++i) dst[i] = (int32_t)le32(p + i * 4); break;
    case 4: for (size_t i = 0; i < n; ++i) dst[i] = p[i]; break;
    case 5: for (size_t i = 0; i < n; ++i) dst[i] = le16(p + i * 2); break;
    case 6: for (size_t i = 0; i < n; ++i) dst[i] = le32(p + i * 4); break;
    case 32:
      for (size_t i = 0; i < n; ++i) { uint32_t w = le32(p + i * 4); float x; std::memcpy(&x, &w, 4); dst[i] = x; }
      break;
    default:
      for (size_t i = 0; i < n; ++i) { uint64_t u = le64(p + i * 8); double x; std::memcpy(&x, &u, 8); dst[i] = x; }
      break;
  }
  return c;
}

inline const Msg& req(const Msg& m, const char* key, Msg::K expected) {
  const Msg* p = m.get(key);
  if (!p || p->k != expected) throw std::runtime_error(string("BinaryCIF: missing or invalid field ") + key);
  return *p;
}
inline double reqNum(const Msg& m, const char* key) {
  const Msg* p = m.get(key);
  if (!p || (p->k != Msg::Int && p->k != Msg::UInt && p->k != Msg::Float))
    throw std::runtime_error(string("BinaryCIF: missing or invalid numeric field ") + key);
  return p->num();
}

inline constexpr size_t MAX_DECODED_STRING_BYTES = (size_t)128ULL << 20;

/** Undo a column's encodings, last applied first (bcif.js `decode`). */
inline Column decode(const Msg& data, const Msg& encodings, int depth = 0, size_t* totalStringBytes = nullptr) {
  if (depth > 32) throw std::runtime_error("BinaryCIF: encoding nesting depth limit exceeded");
  if (encodings.k != Msg::Arr) throw std::runtime_error("BinaryCIF: encoding must be an array");
  Column v;
  bool raw = true;   // `data` still the packed bytes
  const string& bytes = data.s;
  for (size_t k = encodings.a.size(); k-- > 0;) {
    const Msg& e = encodings.a[k];
    if (e.k != Msg::Map) throw std::runtime_error("BinaryCIF: encoding entry must be a map");
    const string& kind = req(e, "kind", Msg::Str).s;
    auto num = [&](const char* key) { return reqNum(e, key); };
    auto checkSize = [&](size_t count) {
      // Validate the decoded count without requiring srcSize or allocating from it.
      const Msg* declared = e.get("srcSize");
      if (declared && ((declared->k != Msg::Int && declared->k != Msg::UInt && declared->k != Msg::Float) || declared->num() != (double)count))
        throw std::runtime_error("BinaryCIF: inconsistent " + kind + " srcSize");
    };
    if (kind == "ByteArray") {
      const double rawType = num("type");
      if (!std::isfinite(rawType) || std::floor(rawType) != rawType || rawType < 0.0 || rawType > (double)INT_MAX)
        throw std::runtime_error("BinaryCIF: invalid ByteArray type");
      v = byteArray(bytes, (int)rawType);
    } else if (kind == "FixedPoint") {
      const double factor = num("factor");
      if (!std::isfinite(factor) || factor == 0.0) throw std::runtime_error("BinaryCIF: invalid FixedPoint factor");
      for (double& x : v.num) x = x / factor;
    } else if (kind == "IntervalQuantization") {
      const double numSteps = num("numSteps");
      if (!std::isfinite(numSteps) || numSteps < 2.0) throw std::runtime_error("BinaryCIF: invalid IntervalQuantization numSteps");
      const double lo = num("min"), hi = num("max");
      if (!std::isfinite(lo) || !std::isfinite(hi)) throw std::runtime_error("BinaryCIF: non-finite IntervalQuantization bounds");
      const double denom = numSteps - 1.0;
      const double diff = hi - lo;
      const double step = std::isfinite(diff) ? diff / denom : hi / denom - lo / denom;
      if (!std::isfinite(step)) throw std::runtime_error("BinaryCIF: IntervalQuantization step overflow");
      for (double& x : v.num) {
        if (!std::isfinite(x)) throw std::runtime_error("BinaryCIF: non-finite IntervalQuantization value");
        const double y = lo + step * x;
        if (!std::isfinite(y)) throw std::runtime_error("BinaryCIF: IntervalQuantization value overflow");
        x = y;
      }
    } else if (kind == "RunLength") {
      constexpr double MAX_RUNLENGTH_TOTAL = 16e6;
      if (v.num.size() % 2 != 0) throw std::runtime_error("BinaryCIF: incomplete RunLength pair");
      size_t total = 0;
      for (size_t i = 0; i < v.num.size(); i += 2) {
        const double reps = v.num[i + 1];
        if (!std::isfinite(reps) || reps < 0.0 || reps > MAX_RUNLENGTH_TOTAL - (double)total ||
            std::floor(reps) != reps)
          throw std::runtime_error("BinaryCIF: invalid RunLength count");
        total += (size_t)reps;
      }
      checkSize(total);
      vector<double> out(total);
      double* dst = out.data();
      size_t off = 0;
      for (size_t i = 0; i < v.num.size(); i += 2) {
        const size_t cnt = (size_t)v.num[i + 1];
        std::fill_n(dst + off, cnt, v.num[i]);
        off += cnt;
      }
      v.num = std::move(out);
    } else if (kind == "Delta") {
      double acc = num("origin");
      if (!std::isfinite(acc)) throw std::runtime_error("BinaryCIF: non-finite Delta origin");
      for (double& x : v.num) {
        if (!std::isfinite(x)) throw std::runtime_error("BinaryCIF: non-finite Delta step");
        acc += x;
        if (!std::isfinite(acc)) throw std::runtime_error("BinaryCIF: Delta accumulation overflow");
        x = acc;
      }
    } else if (kind == "IntegerPacking") {
      const bool unsign = req(e, "isUnsigned", Msg::Bool).b;
      const double rawBc = num("byteCount");
      if (rawBc != 1.0 && rawBc != 2.0) throw std::runtime_error("BinaryCIF: invalid IntegerPacking byteCount");
      const int bc = (int)rawBc;
      // The upper limit continues a value, and for a signed packing the lower too.
      const double upper = unsign ? (bc == 1 ? 0xff : 0xffff) : (bc == 1 ? 0x7f : 0x7fff);
      const double lower = -upper - 1;
      auto continues = [&](double x) { return x == upper || (!unsign && x == lower); };
      if (!v.num.empty() && continues(v.num.back()))
        throw std::runtime_error("BinaryCIF: unterminated IntegerPacking value");
      // Every output consumes at least one input, so the write index never passes the read index.
      size_t written = 0;
      double acc = 0;
      for (const double x : v.num) {
        acc += x;
        if (!continues(x)) { v.num[written++] = acc; acc = 0; }
      }
      checkSize(written);
      v.num.resize(written);
    } else if (kind == "StringArray") {
      const Column offsets = decode(req(e, "offsets", Msg::Bin), req(e, "offsetEncoding", Msg::Arr), depth + 1, totalStringBytes);
      const Column indices = decode(data, req(e, "dataEncoding", Msg::Arr), depth + 1, totalStringBytes);
      const string& text = req(e, "stringData", Msg::Str).s;
      const char* txtData = text.data();
      vector<std::string_view> strings;
      if (offsets.num.size() > 1) strings.reserve(offsets.num.size() - 1);
      size_t dictBytes = 0;
      const double* offPtr = offsets.num.data();
      const size_t nOff = offsets.num.size();
      for (size_t i = 0; i + 1 < nOff; ++i) {
        const double lo = offPtr[i], hi = offPtr[i + 1];
        if (!std::isfinite(lo) || !std::isfinite(hi) || std::floor(lo) != lo || std::floor(hi) != hi ||
            lo < 0.0 || hi < lo || hi > (double)text.size())
          throw std::runtime_error("BinaryCIF: StringArray offset out of range");
        const size_t len = (size_t)(hi - lo);
        if (len > MAX_DECODED_STRING_BYTES || dictBytes > MAX_DECODED_STRING_BYTES - len)
          throw std::runtime_error("BinaryCIF: decoded string size limit exceeded");
        dictBytes += len;
        strings.emplace_back(txtData + (size_t)lo, len);
      }
      v.strings = true;
      v.str.clear();
      v.str.reserve(indices.num.size());
      size_t localBytes = 0;
      const size_t nDict = strings.size();
      for (const double ix : indices.num) {
        if (!std::isfinite(ix) || std::floor(ix) != ix)
          throw std::runtime_error("BinaryCIF: non-integer StringArray index");
        if (ix < 0.0) { v.str.emplace_back(); continue; }
        if (ix >= (double)nDict) throw std::runtime_error("BinaryCIF: StringArray index out of range");
        const std::string_view item = strings[(size_t)ix];
        if (item.size() > MAX_DECODED_STRING_BYTES || localBytes > MAX_DECODED_STRING_BYTES - item.size())
          throw std::runtime_error("BinaryCIF: decoded string size limit exceeded");
        localBytes += item.size();
        if (totalStringBytes) {
          if (item.size() > MAX_DECODED_STRING_BYTES || *totalStringBytes > MAX_DECODED_STRING_BYTES - item.size())
            throw std::runtime_error("BinaryCIF: decoded string size limit exceeded");
          *totalStringBytes += item.size();
        }
        v.str.emplace_back(item);
      }
    } else {
      throw std::runtime_error("BinaryCIF: unknown encoding " + kind);
    }
    raw = false;
  }
  (void)raw;
  return v;
}

namespace bcif_detail {
inline constexpr char kDig2[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

inline size_t formatUnsigned(uint64_t uv, char* dst) noexcept {
  char tmp[24];
  char* p = tmp + sizeof(tmp);
  while (uv >= 100u) {
    const unsigned q = (unsigned)(uv % 100u);
    uv /= 100u;
    p -= 2;
    std::memcpy(p, kDig2 + q * 2u, 2);
  }
  if (uv >= 10u) {
    p -= 2;
    std::memcpy(p, kDig2 + (unsigned)uv * 2u, 2);
  } else {
    *--p = (char)('0' + uv);
  }
  const size_t len = (size_t)(tmp + sizeof(tmp) - p);
  std::memcpy(dst, p, len);
  return len;
}

inline void pushText(vector<string>& dst, double x, bool nearest = std::fegetround() == FE_TONEAREST) {
  if (std::isfinite(x)) {
    const double ax = std::fabs(x);
    if (ax < 1e15 && x == (double)(long long)x) {
      const long long iv = (long long)x;
      char buf[32];
      size_t pos = 0;
      uint64_t uv;
      if (iv < 0) {
        buf[pos++] = '-';
        uv = (uint64_t)(-(iv + 1)) + 1ULL;
      } else {
        uv = (uint64_t)iv;
      }
      pos += formatUnsigned(uv, buf + pos);
      dst.emplace_back(buf, pos);
      return;
    }
    // Exact milli-decimal fast path (e.g. FixedPoint factor=10/100/1000 coordinates/B-factors).
    // In [0.001, 1e9), fixed <= scientific length and spacing 1e-3 is >> IEEE-754 ULP.
    if (nearest && ax >= 0.001 && ax < 1e9) {
      const long long q = std::llround(x * 1000.0);
      if ((double)q / 1000.0 == x) {
        char buf[32];
        size_t pos = 0;
        uint64_t uq;
        if (q < 0) {
          buf[pos++] = '-';
          uq = (uint64_t)(-(q + 1)) + 1ULL;
        } else {
          uq = (uint64_t)q;
        }
        const uint64_t ip = uq / 1000ULL;
        unsigned fp = (unsigned)(uq - ip * 1000ULL);
        pos += formatUnsigned(ip, buf + pos);
        if (fp != 0u) {
          buf[pos++] = '.';
          const unsigned d0 = fp / 100u;
          fp -= d0 * 100u;
          buf[pos++] = (char)('0' + d0);
          if (fp != 0u) {
            const char* f2 = kDig2 + fp * 2u;
            buf[pos++] = f2[0];
            if (f2[1] != '0') buf[pos++] = f2[1];
          }
        }
        dst.emplace_back(buf, pos);
        return;
      }
    }
  }
  dst.push_back(lf::toCharsShortest(x));
}
}  // namespace bcif_detail

/** `String(x)`: an integral value as its digits, any other as the shortest text that reads back. */
inline string text(double x) {
  if (std::isfinite(x)) {
    const double ax = std::fabs(x);
    if (ax < 1e15 && x == (double)(long long)x) {
      const long long iv = (long long)x;
      char buf[32];
      size_t pos = 0;
      uint64_t uv;
      if (iv < 0) {
        buf[pos++] = '-';
        uv = (uint64_t)(-(iv + 1)) + 1ULL;
      } else {
        uv = (uint64_t)iv;
      }
      pos += bcif_detail::formatUnsigned(uv, buf + pos);
      return string(buf, pos);
    }
  }
  return lf::toCharsShortest(x);
}

/** A BinaryCIF file's first data block, as `cif::parseBlock` shapes an mmCIF's. */
inline cif::Block parseBinaryBlock(const string& bytes) {
  Unpacker u(bytes);
  const Msg file = u.value();
  if (file.k != Msg::Map) throw std::runtime_error("BinaryCIF: root must be a map");
  const Msg* blocks = file.get("dataBlocks");
  if (!blocks || blocks->k != Msg::Arr || blocks->a.empty() || blocks->a[0].k != Msg::Map)
    throw std::runtime_error("BinaryCIF holds no data block");
  cif::Block out;
  std::unordered_map<string, std::unordered_set<string>> fields;
  size_t totalStringBytes = 0;
  for (const Msg& category : req(blocks->a[0], "categories", Msg::Arr).a) {
    if (category.k != Msg::Map) throw std::runtime_error("BinaryCIF: category must be a map");
    string name = req(category, "name", Msg::Str).s;
    if (!name.empty() && name[0] == '_') name.erase(0, 1);
    name = cif::dataName(name);
    auto& cat = out[name];
    auto& seenCols = fields[name];
    for (const Msg& column : req(category, "columns", Msg::Arr).a) {
      if (column.k != Msg::Map) throw std::runtime_error("BinaryCIF: column must be a map");
      const Msg& data = req(column, "data", Msg::Map);
      Column values = decode(req(data, "data", Msg::Bin), req(data, "encoding", Msg::Arr), 0, &totalStringBytes);
      const Msg* maskMsg = column.get("mask");
      Column mask;
      const bool masked = maskMsg && maskMsg->k == Msg::Map;
      if (masked) {
        mask = decode(req(*maskMsg, "data", Msg::Bin), req(*maskMsg, "encoding", Msg::Arr), 0, &totalStringBytes);
        if (mask.strings) throw std::runtime_error("BinaryCIF: mask column must be numeric");
      }
      const string rawCol = req(column, "name", Msg::Str).s;
      const string col = name == "msa_paths_by_chain_id" ? rawCol : cif::dataName(rawCol);
      if (!seenCols.emplace(cif::asciiLower(col)).second)
        throw std::runtime_error("Duplicate CIF field _" + name + "." + rawCol);
      vector<string>& dst = cat[col];
      if (!masked && values.strings) {
        dst = std::move(values.str);
      } else {
        const size_t n = values.strings ? values.str.size() : values.num.size();
        dst.reserve(n);
        const double* mPtr = mask.num.data();
        const size_t mSize = mask.num.size();
        const bool nearest = !values.strings && std::fegetround() == FE_TONEAREST;
        if (values.strings) {
          const size_t mLim = std::min(n, mSize);
          for (size_t i = 0; i < mLim; ++i) {
            if (mPtr[i] == 1) { dst.emplace_back("."); continue; }
            if (mPtr[i] == 2) { dst.emplace_back("?"); continue; }
            dst.push_back(std::move(values.str[i]));
          }
          for (size_t i = mLim; i < n; ++i) dst.push_back(std::move(values.str[i]));
        } else if (!masked) {
          const double* vPtr = values.num.data();
          for (size_t i = 0; i < n; ++i) bcif_detail::pushText(dst, vPtr[i], nearest);
        } else {
          const double* vPtr = values.num.data();
          const size_t mLim = std::min(n, mSize);
          for (size_t i = 0; i < mLim; ++i) {
            if (mPtr[i] == 1) { dst.emplace_back("."); continue; }
            if (mPtr[i] == 2) { dst.emplace_back("?"); continue; }
            bcif_detail::pushText(dst, vPtr[i], nearest);
          }
          for (size_t i = mLim; i < n; ++i) bcif_detail::pushText(dst, vPtr[i], nearest);
        }
      }
    }
  }
  return out;
}

/** A structure's block: BinaryCIF or mmCIF, from its (already unwrapped) bytes. */
inline cif::Block parseStructure(const string& bytes) {
  return isBinaryCif(bytes) ? parseBinaryBlock(bytes) : cif::parseBlock(bytes);
}

/**
 * A structure file's bytes, plain or unwrapped from Zstandard or gzip - upstream takes all three.
 * gzip through a `gzip -dc` child, as cpp/featurise does (no library).
 */
inline string readStructureFile(const string& path, bool* ok) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { if (ok) *ok = false; return string(); }
  struct FileGuard {
    FILE* f;
    ~FileGuard() { if (f) fclose(f); }
  } guard{f};
  constexpr size_t MAX_STRUCTURE_BYTES = (size_t)1ULL << 30;
  string bytes;
  struct stat st;
  if (::fstat(::fileno(f), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
      (uint64_t)st.st_size <= (uint64_t)MAX_STRUCTURE_BYTES) {
    bytes.reserve((size_t)st.st_size);
  }
  char buf[65536];
  size_t got;
  while ((got = fread(buf, 1, sizeof buf, f)) > 0) {
    if (got > MAX_STRUCTURE_BYTES || bytes.size() > MAX_STRUCTURE_BYTES - got)
      throw std::runtime_error(path + ": structure file exceeds limit (" + std::to_string(MAX_STRUCTURE_BYTES) + " bytes)");
    bytes.append(buf, got);
  }
  if (ferror(f)) throw std::runtime_error(path + ": failed reading structure file");
  fclose(f);
  guard.f = nullptr;
  if (ok) *ok = true;
  if (bytes.size() > 2 && (uint8_t)bytes[0] == 0x1f && (uint8_t)bytes[1] == 0x8b) {
    string().swap(bytes);   // gzip reads the file itself
    int pipefd[2];
#if defined(__linux__) && defined(_GNU_SOURCE)
    // A sibling launch must not keep this pipe open after exec.
    if (pipe2(pipefd, O_CLOEXEC) != 0) throw std::runtime_error(path + ": cannot create pipe for gzip");
#else
    if (pipe(pipefd) != 0) throw std::runtime_error(path + ": cannot create pipe for gzip");
    if (fcntl(pipefd[0], F_SETFD, FD_CLOEXEC) < 0 || fcntl(pipefd[1], F_SETFD, FD_CLOEXEC) < 0) {
      close(pipefd[0]);
      close(pipefd[1]);
      throw std::runtime_error(path + ": cannot set close-on-exec for gzip");
    }
#endif
    pid_t pid = -1;
    posix_spawn_file_actions_t actions;
    int err = posix_spawn_file_actions_init(&actions);
    if (!err) {
      // The read end may be fd 1. Close it before installing stdout. Open the file
      // last so that a literal "-" still names a file even with closed standard fds.
      err = posix_spawn_file_actions_addclose(&actions, pipefd[0]);
      if (!err) err = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
      if (!err && pipefd[1] != STDOUT_FILENO) err = posix_spawn_file_actions_addclose(&actions, pipefd[1]);
      if (!err) err = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, path.c_str(), O_RDONLY, 0);
      char arg0[] = "gzip", arg1[] = "-dc";
      char* const argv[] = {arg0, arg1, nullptr};
#ifdef __APPLE__
      char** env = *_NSGetEnviron();
#else
      char** env = ::environ;
#endif
      if (!err) err = posix_spawnp(&pid, arg0, &actions, nullptr, argv, env);
      posix_spawn_file_actions_destroy(&actions);
    }
    close(pipefd[1]);
    if (err) {
      close(pipefd[0]);
      throw std::runtime_error(path + ": gzip did not start");
    }
    struct GzipChild {
      int fd = -1;
      pid_t pid = -1;
      ~GzipChild() {
        if (fd >= 0) close(fd);
        if (pid > 0) {
          int st = 0;
          while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        }
      }
    } child{pipefd[0], pid};
    constexpr size_t MAX_DECOMPRESSED_BYTES = (size_t)1ULL << 30;
    string out;
    bool tooLarge = false;
    bool readErr = false;
    while (true) {
      const ssize_t r = read(child.fd, buf, sizeof buf);
      if (r < 0) {
        if (errno == EINTR) continue;
        readErr = true;
        break;
      }
      if (r == 0) break;
      const size_t n = (size_t)r;
      if (n > MAX_DECOMPRESSED_BYTES || out.size() > MAX_DECOMPRESSED_BYTES - n) {
        tooLarge = true;
        break;
      }
      out.append(buf, n);
    }
    close(child.fd);
    child.fd = -1;
    int status = 0;
    pid_t w = -1;
    while ((w = waitpid(child.pid, &status, 0)) < 0 && errno == EINTR) {}
    child.pid = -1;
    if (tooLarge)
      throw std::runtime_error(path + ": gzip: decompressed size exceeds limit (" + std::to_string(MAX_DECOMPRESSED_BYTES) + " bytes)");
    if (readErr || w != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      throw std::runtime_error(path + ": did not decompress as gzip");
    return out;
  }
  return lf::zstd::isCompressed(bytes) ? lf::zstd::decompress(bytes, path.c_str()) : bytes;
}

}  // namespace bcif
}  // namespace rfd4p
