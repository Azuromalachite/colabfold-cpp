// The AF3-lineage weights as af3 reads them, worked out from the bundle itself: shared/af3/weights/weights.js
// and diffusion-weights.js (trunkWeights, diffusionWeights, confidenceWeights, targetFeatureWeights, atomReference,
// OpenDDE's expander, refiner and confidence head), walked in the order af3/export-model.mjs walks their
// objects - so each native tensor gets the bundle tensor (or the slice of a stacked one) the page's loader reads
// for it, the zeros and ones the loader makes, the per-block LayerNorm scales it folds into their projections,
// every width it reads off a shape, and the family's dialect (dialect.h: dialects.inc and variants.h).
//
// 🔴 THIS REPLACED af3/maps/*.map, which were these lines written to a file by cuda/make_map.mjs from a
// float32 export - Node at every re-export, and a file per model to keep in step. The lines are the same format
// (common.cuh's loadBundle reads them): `m <name> <value>`, `b <name> <bundle tensor> <first element> <length>`,
// `z <name> <length>`, `p <name> <length> o|x ...` (ones; a scale folded into a projection) and `c <name> <values>`.
// Only names and shapes are read here, from an af3-any-model blob (LocalFold bundles are no longer read: weights_dir.h).
#pragma once
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "jsnum.h"
#include "tables.h"

namespace lf::weights {

inline long long mulChecked(long long a, long long b, const std::string& ctx) {
  if (a < 0 || b < 0) throw std::runtime_error("negative dimension in " + ctx);
  if (a > 0 && b > LLONG_MAX / a) throw std::runtime_error("shape size overflow in " + ctx);
  return a * b;
}

inline long long mulCheckedSv(long long a, long long b, std::string_view ctx) {
  if (a < 0 || b < 0) throw std::runtime_error("negative dimension in " + std::string(ctx));
  if (a > 0 && b > LLONG_MAX / a) throw std::runtime_error("shape size overflow in " + std::string(ctx));
  return a * b;
}

struct LineBuf {
  char buf[512];
  size_t len = 0;
  std::string big;
  bool useBig = false;
  void ensure(size_t extra) {
    if (!useBig && len + extra <= sizeof(buf)) return;
    if (!useBig) { big.reserve((len + extra) * 2); big.assign(buf, len); useBig = true; }
  }
  void put(char c) {
    ensure(1);
    if (!useBig) buf[len++] = c;
    else big.push_back(c);
  }
  void put(const char* s, size_t n) {
    if (n == 0) return;
    ensure(n);
    if (!useBig) { std::memcpy(buf + len, s, n); len += n; }
    else big.append(s, n);
  }
  void put(std::string_view sv) { put(sv.data(), sv.size()); }
  void putLL(long long v) {
    char tmp[24];
    char* end = tmp + sizeof(tmp);
    char* cur = end;
    unsigned long long u = (v < 0) ? (0ULL - static_cast<unsigned long long>(v)) : static_cast<unsigned long long>(v);
    do { *--cur = static_cast<char>('0' + (u % 10ULL)); u /= 10ULL; } while (u != 0);
    if (v < 0) *--cur = '-';
    put(cur, static_cast<size_t>(end - cur));
  }
  void putJsDouble(double v) {
    if (v == 0.0) { put('0'); return; }
    if (std::isfinite(v) && std::fabs(v) <= 9007199254740992.0 && std::trunc(v) == v) {
      putLL(static_cast<long long>(v));
      return;
    }
    put(jsNumber(v));
  }
  void putJsInt(long long v) {
    if (v >= -(1LL << 53) && v <= (1LL << 53)) { putLL(v); return; }
    put(jsNumber(static_cast<double>(v)));
  }
  void finish(std::vector<std::string>& lines) {
    if (!useBig) lines.emplace_back(buf, len);
    else lines.push_back(std::move(big));
  }
};

inline void appendLL(std::string& out, long long v) {
  char buf[24];
  char* end = buf + sizeof(buf);
  char* cur = end;
  unsigned long long u = (v < 0) ? (0ULL - static_cast<unsigned long long>(v)) : static_cast<unsigned long long>(v);
  do {
    *--cur = static_cast<char>('0' + (u % 10ULL));
    u /= 10ULL;
  } while (u != 0);
  if (v < 0) *--cur = '-';
  out.append(cur, static_cast<size_t>(end - cur));
}

inline uint64_t hashSv(std::string_view s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  size_t n = s.size();
  while (n >= 8) {
    uint64_t k;
    std::memcpy(&k, p, 8);
    h ^= k;
    h *= 1099511628211ULL;
    p += 8;
    n -= 8;
  }
  while (n--) {
    h ^= *p++;
    h *= 1099511628211ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

// a family's (or a variant's) conventions, read by name (dialect.h dialectRows: dialects.inc and variants.h)
struct Dialect {
  const DialectRow* t = nullptr;
  std::string_view valueView(std::string_view key) const noexcept {
    for (const auto& kv : t->values) if (kv.first == key) return kv.second;
    return {};
  }
  std::string value(const std::string& key) const { return std::string(valueView(key)); }   // "" when undefined
  bool is(std::string_view key) const noexcept { return valueView(key) == "true"; }        // dialect.key === true
  bool defined(std::string_view key) const noexcept {
    std::string_view v = valueView(key);
    return !v.empty() && v != "null";
  }
};
inline Dialect dialectNamed(const std::string& model) { return Dialect{&dialectRow(model)}; }

// a bundle's tensors: name -> shape
struct Shapes {
  std::map<std::string, std::vector<long long>> shape;
  bool has(const std::string& n) const { return shape.count(n) > 0; }
  const std::vector<long long>& dims(const std::string& n) const {
    auto it = shape.find(n);
    if (it == shape.end() || it->second.empty()) throw std::runtime_error("no shape for " + n + "; a width cannot be derived from it");
    return it->second;
  }
  long long dim(const std::string& n, size_t axis) const {
    const auto& d = dims(n);
    if (axis >= d.size())
      throw std::runtime_error(n + " has rank " + std::to_string(d.size()) + "; cannot read axis " + std::to_string(axis));
    return d[axis];
  }
  long long size(const std::string& n) const {           // (a scalar's shape is empty: one element)
    auto it = shape.find(n);
    if (it == shape.end()) throw std::runtime_error("this bundle has no " + n);
    long long s = 1;
    for (long long d : it->second) s = mulChecked(s, d, n);
    return s;
  }
  // a matrix with two rows (or, for OpenDDE's role embedding, two columns) appended from a second record: the DNA
  // unknown's, which a 449-wide target_feat reads (withDnRows). Its shape here is the joined one; `whole` writes it
  // as two views into one tensor.
  struct Appended { std::string dn; long long rows, cols; bool columns; };
  std::map<std::string, Appended> appended;
};

// Optional DN-row overlay so af3WeightLines never deep-copies Shapes::shape for targetDnClass models.
struct DnOverlay {
  struct Entry {
    std::string matrix;
    std::vector<long long> shape;
    Shapes::Appended appended;
  };
  std::vector<Entry> entries;
};

// the lines, in the walk's order
struct Walk {
  const Shapes& S;
  std::vector<std::string> lines;
  mutable std::string keyBuf_;

  struct Slot {
    std::string_view key;
    uint64_t hash = 0;
    const std::vector<long long>* dims = nullptr;
    const Shapes::Appended* appended = nullptr;
    mutable long long cachedSize = 0;
    mutable bool sizeCached = false;
  };
  std::vector<Slot> table_;
  size_t mask_ = 0;

  void insertSlot(std::string_view key, const std::vector<long long>* dims, const Shapes::Appended* app, bool overwrite) {
    const uint64_t h = hashSv(key);
    size_t i = static_cast<size_t>(h) & mask_;
    for (;;) {
      Slot& sl = table_[i];
      if (!sl.dims && !sl.appended) {
        sl.key = key; sl.hash = h; sl.dims = dims; sl.appended = app; sl.cachedSize = 0; sl.sizeCached = false;
        return;
      }
      if (sl.hash == h && sl.key == key) {
        if (overwrite) { sl.dims = dims; sl.appended = app; sl.cachedSize = 0; sl.sizeCached = false; }
        return;
      }
      i = (i + 1) & mask_;
    }
  }

  const Slot* findSlot(std::string_view key) const noexcept {
    if (mask_ == 0 && table_.empty()) return nullptr;
    const uint64_t h = hashSv(key);
    size_t i = static_cast<size_t>(h) & mask_;
    for (;;) {
      const Slot& sl = table_[i];
      if (!sl.dims && !sl.appended) return nullptr;
      if (sl.hash == h && sl.key == key) return &sl;
      i = (i + 1) & mask_;
    }
  }

  const Slot* findShapedSlot(std::string_view key) const noexcept {
    const Slot* sl = findSlot(key);
    return (sl && sl->dims) ? sl : nullptr;
  }

  void buildIndex(const DnOverlay* ov) {
    const size_t n = S.shape.size() + S.appended.size() + (ov ? ov->entries.size() : 0);
    size_t cap = 64;
    while (cap < (n + 8) * 2) cap <<= 1;
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    for (const auto& kv : S.shape) insertSlot(kv.first, &kv.second, nullptr, false);
    for (const auto& kv : S.appended) {
      if (const Slot* sl = findSlot(kv.first)) const_cast<Slot*>(sl)->appended = &kv.second;
      else insertSlot(kv.first, nullptr, &kv.second, false);
    }
    if (ov) {
      for (const auto& e : ov->entries) insertSlot(e.matrix, &e.shape, &e.appended, true);
    }
    keyBuf_.reserve(160);
    const size_t est = S.shape.size() * 12 + 64;
    lines.reserve(est > 8192 ? 8192 : est);
  }

  explicit Walk(const Shapes& s) : S(s) { buildIndex(nullptr); }
  Walk(const Shapes& s, const DnOverlay* ov) : S(s) { buildIndex(ov); }
  Walk(const Walk&) = delete;
  Walk& operator=(const Walk&) = delete;
  Walk(Walk&&) = delete;
  Walk& operator=(Walk&&) = delete;

  bool has(std::string_view n) const noexcept {
    return findShapedSlot(n) != nullptr;
  }
  const std::vector<long long>& dimsFromSlot(const Slot* sl, std::string_view n) const {
    if (!sl || !sl->dims || sl->dims->empty())
      throw std::runtime_error("no shape for " + std::string(n) + "; a width cannot be derived from it");
    return *sl->dims;
  }
  const std::vector<long long>& dims(std::string_view n) const { return dimsFromSlot(findSlot(n), n); }
  long long dim(std::string_view n, size_t axis) const {
    const auto& d = dims(n);
    if (axis >= d.size())
      throw std::runtime_error(std::string(n) + " has rank " + std::to_string(d.size()) + "; cannot read axis " + std::to_string(axis));
    return d[axis];
  }
  long long sizeFromSlot(const Slot* sl, std::string_view n) const {
    if (!sl || !sl->dims) throw std::runtime_error("this bundle has no " + std::string(n));
    if (!sl->sizeCached) {
      long long s = 1;
      for (long long d : *sl->dims) s = mulCheckedSv(s, d, n);
      sl->cachedSize = s;
      sl->sizeCached = true;
    }
    return sl->cachedSize;
  }
  long long size(std::string_view n) const { return sizeFromSlot(findSlot(n), n); }

  void num2(std::string_view p, std::string_view path, double v) {
    LineBuf lb;
    lb.put("m ", 2); lb.put(p); lb.put(path); lb.put(' '); lb.putJsDouble(v);
    lb.finish(lines);
  }
  void numInt2(std::string_view p, std::string_view path, long long v) {
    LineBuf lb;
    lb.put("m ", 2); lb.put(p); lb.put(path); lb.put(' '); lb.putJsInt(v);
    lb.finish(lines);
  }
  void numInt3(std::string_view p, std::string_view mid, std::string_view leaf, long long v) {
    LineBuf lb;
    lb.put("m ", 2); lb.put(p); lb.put(mid); lb.put(leaf); lb.put(' '); lb.putJsInt(v);
    lb.finish(lines);
  }
  void flag2(std::string_view p, std::string_view path, bool v) {
    LineBuf lb;
    lb.put("m ", 2); lb.put(p); lb.put(path); lb.put(v ? " 1" : " 0", 2);
    lb.finish(lines);
  }
  void flag3(std::string_view p, std::string_view mid, std::string_view leaf, bool v) {
    LineBuf lb;
    lb.put("m ", 2); lb.put(p); lb.put(mid); lb.put(leaf); lb.put(v ? " 1" : " 0", 2);
    lb.finish(lines);
  }
  void wholeSlot(std::string_view p, std::string_view mid, std::string_view leaf, std::string_view src, const Slot* sl) {
    if (sl && sl->appended) {
      std::string full;
      full.reserve(p.size() + mid.size() + leaf.size());
      full.append(p); full.append(mid); full.append(leaf);
      appendedWhole(full, std::string(src), *sl->appended);
      return;
    }
    const long long sz = sizeFromSlot(sl, src);
    LineBuf lb;
    lb.put("b ", 2); lb.put(p); lb.put(mid); lb.put(leaf);
    lb.put(' '); lb.put(src); lb.put(" 0 ", 3); lb.putLL(sz);
    lb.finish(lines);
  }
  void whole3(std::string_view p, std::string_view mid, std::string_view leaf, std::string_view src) {
    wholeSlot(p, mid, leaf, src, findSlot(src));
  }
  void whole2(std::string_view p, std::string_view path, std::string_view src) {
    wholeSlot(p, path, {}, src, findSlot(src));
  }
  void wholeIfPresent2(std::string_view p, std::string_view path, std::string_view src) {
    if (const Slot* sl = findShapedSlot(src)) wholeSlot(p, path, {}, src, sl);
  }
  void stackedSlot(std::string_view p, std::string_view mid, std::string_view leaf,
                   std::string_view src, const Slot* sl, long long index, int dimsArg = 1) {
    const auto& shape = dimsFromSlot(sl, src);
    if (dimsArg < 1 || shape.size() < static_cast<size_t>(dimsArg))
      throw std::runtime_error(std::string(src) + " has rank " + std::to_string(shape.size()) + "; expected at least " + std::to_string(dimsArg));
    if (index < 0) throw std::runtime_error(std::string(src) + ": negative block index " + std::to_string(index));
    const long long count = dimsArg == 2 ? mulCheckedSv(shape[0], shape[1], src) : shape[0];
    if (index >= count) throw std::runtime_error(std::string(src) + " has " + std::to_string(count) + " blocks; asked for " + std::to_string(index));
    long long stride = 1;
    for (size_t k = static_cast<size_t>(dimsArg); k < shape.size(); ++k) stride = mulCheckedSv(stride, shape[k], src);
    const long long off = mulCheckedSv(index, stride, src);
    LineBuf lb;
    lb.put("b ", 2); lb.put(p); lb.put(mid); lb.put(leaf);
    lb.put(' '); lb.put(src); lb.put(' '); lb.putLL(off); lb.put(' '); lb.putLL(stride);
    lb.finish(lines);
  }
  struct CachedSlot {
    const Slot* slot = nullptr;
    long long count = 0;
    long long stride = 0;
    bool valid = false;
  };
  CachedSlot cacheSlot(std::string_view src, int dimsArg = 1) const {
    CachedSlot c;
    c.slot = findShapedSlot(src);
    if (!c.slot || !c.slot->dims || c.slot->dims->empty()) return c;
    const auto& shape = *c.slot->dims;
    if (dimsArg < 1 || shape.size() < static_cast<size_t>(dimsArg)) return c;
    bool ok = true;
    long long count = 0;
    if (dimsArg == 2) {
      if (shape[0] < 0 || shape[1] < 0 || (shape[0] > 0 && shape[1] > LLONG_MAX / shape[0])) ok = false;
      else count = shape[0] * shape[1];
    } else {
      if (shape[0] < 0) ok = false;
      else count = shape[0];
    }
    long long stride = 1;
    for (size_t k = static_cast<size_t>(dimsArg); ok && k < shape.size(); ++k) {
      if (shape[k] < 0 || (stride > 0 && shape[k] > LLONG_MAX / stride)) ok = false;
      else stride *= shape[k];
    }
    if (ok) { c.count = count; c.stride = stride; c.valid = true; }
    return c;
  }
  void stackedFast(std::string_view p, std::string_view mid, std::string_view leaf,
                   const CachedSlot& c, std::string_view root, char sep, std::string_view sLeaf,
                   long long index, int dimsArg = 1) {
    if (c.valid && index >= 0 && index < c.count &&
        !(index > 0 && c.stride > LLONG_MAX / index)) {
      LineBuf lb;
      lb.put("b ", 2); lb.put(p); lb.put(mid); lb.put(leaf);
      lb.put(' '); lb.put(c.slot->key); lb.put(' '); lb.putLL(index * c.stride);
      lb.put(' '); lb.putLL(c.stride);
      lb.finish(lines);
      return;
    }
    keyBuf_.assign(root);
    if (sep) keyBuf_.push_back(sep);
    keyBuf_.append(sLeaf);
    stackedSlot(p, mid, leaf, keyBuf_, c.slot, index, dimsArg);
  }
  void stacked3(std::string_view p, std::string_view mid, std::string_view leaf,
                std::string_view src, long long index, int dimsArg = 1) {
    stackedSlot(p, mid, leaf, src, findSlot(src), index, dimsArg);
  }
  void stackedIfPresent3(std::string_view p, std::string_view mid, std::string_view leaf,
                         std::string_view src, long long index, int dimsArg = 1) {
    if (const Slot* sl = findShapedSlot(src)) stackedSlot(p, mid, leaf, src, sl, index, dimsArg);
  }
  void sliceLine(std::string_view p, std::string_view path, std::string_view src, long long off, long long stride) {
    LineBuf lb;
    lb.put("b ", 2); lb.put(p); lb.put(path);
    lb.put(' '); lb.put(src); lb.put(' '); lb.putLL(off); lb.put(' '); lb.putLL(stride);
    lb.finish(lines);
  }

  void num(const std::string& p, double v) { num2(p, {}, v); }
  void flag(const std::string& p, bool v) { flag2(p, {}, v); }
  void whole(const std::string& p, const std::string& src) { wholeSlot(p, {}, {}, src, findSlot(src)); }
  // [rows, cols] and the appended record ([2, cols] under the rows, or [rows, 2] beside the columns), as two `p v`
  // views of one tensor
  void appendedWhole(const std::string& p, const std::string& src, const Shapes::Appended& a) {
    if (a.rows < 0 || a.cols < 0) throw std::runtime_error("negative dimension in " + p);
    if (a.columns && a.cols > LLONG_MAX - 2) throw std::runtime_error("shape size overflow in " + p);
    if (!a.columns && a.rows > LLONG_MAX - 2) throw std::runtime_error("shape size overflow in " + p);
    const long long R = a.rows, C = a.cols;
    const long long dstCols = a.columns ? C + 2 : C;
    const long long n = a.columns ? mulChecked(R, dstCols, p) : mulChecked(R + 2, C, p);
    const long long rc = mulChecked(R, C, p);
    auto view = [&](long long r, long long c, long long dst, long long dstRow, std::string_view from, long long fromRow) {
      LineBuf lb;
      lb.put("p ", 2); lb.put(p); lb.put(' '); lb.putLL(n);
      lb.put(" v 2 ", 5); lb.putLL(r); lb.put(' '); lb.putLL(c);
      lb.put(' '); lb.putLL(dst); lb.put(' '); lb.putLL(dstRow);
      lb.put(" 1 ", 3); lb.put(from); lb.put(" 0 ", 3); lb.putLL(fromRow); lb.put(" 1", 2);
      lb.finish(lines);
    };
    if (a.columns) { view(R, C, 0, dstCols, src, C); view(R, 2, C, dstCols, a.dn, 2); }
    else { view(R, C, 0, C, src, C); view(2, C, rc, C, a.dn, C); }
  }
  void stacked(const std::string& p, const std::string& src, long long index, int dimsArg = 1) {
    stackedSlot(p, {}, {}, src, findSlot(src), index, dimsArg);
  }
  void stackedIfPresent(const std::string& p, const std::string& src, long long index, int dimsArg = 1) {
    if (const Slot* sl = findShapedSlot(src)) stackedSlot(p, {}, {}, src, sl, index, dimsArg);
  }
  void wholeIfPresent(const std::string& p, const std::string& src) {
    if (const Slot* sl = findShapedSlot(src)) wholeSlot(p, {}, {}, src, sl);
  }
  void zeros2(std::string_view p, std::string_view path, long long n) {
    LineBuf lb;
    lb.put("z ", 2); lb.put(p); lb.put(path); lb.put(' '); lb.putLL(n);
    lb.finish(lines);
  }
  void zeros(const std::string& p, long long n) { zeros2(p, {}, n); }
  void ones2(std::string_view p, std::string_view path, long long n) {
    LineBuf lb;
    lb.put("p ", 2); lb.put(p); lb.put(path); lb.put(' '); lb.putLL(n);
    lb.put(" o 1 ", 5); lb.putLL(n); lb.put(" 0 1", 4);
    lb.finish(lines);
  }
  void ones(const std::string& p, long long n) { ones2(p, {}, n); }
  // a per-block LayerNorm scale folded into its projection, one block's [C, H]: proj[c, h] * scale[c]
  void fold2(const std::string& p, long long C, long long H, const std::string& scale, long long sOff, const std::string& proj, long long pOff) {
    const long long ch = mulChecked(C, H, p);
    LineBuf lb;
    lb.put("p ", 2); lb.put(p); lb.put(' '); lb.putLL(ch);
    lb.put(" x 2 ", 5); lb.putLL(C); lb.put(' '); lb.putLL(H);
    lb.put(" 0 ", 3); lb.putLL(H); lb.put(" 1 ", 3);
    lb.put(scale); lb.put(' '); lb.putLL(sOff); lb.put(" 1 0 ", 5);
    lb.put(proj); lb.put(' '); lb.putLL(pOff); lb.put(' '); lb.putLL(H); lb.put(" 1", 2);
    lb.finish(lines);
  }
  // ...and B blocks of it packed [C, B, H]
  void fold3(const std::string& p, long long C, long long B, long long H, const std::string& scale, long long sOff, const std::string& proj,
             long long pOff) {
    const long long bh = mulChecked(B, H, p);
    const long long ch = mulChecked(C, H, p);
    const long long cbh = mulChecked(C, bh, p);
    LineBuf lb;
    lb.put("p ", 2); lb.put(p); lb.put(' '); lb.putLL(cbh);
    lb.put(" x 3 ", 5); lb.putLL(C); lb.put(' '); lb.putLL(B); lb.put(' '); lb.putLL(H);
    lb.put(" 0 ", 3); lb.putLL(bh); lb.put(' '); lb.putLL(H); lb.put(" 1 ", 3);
    lb.put(scale); lb.put(' '); lb.putLL(sOff); lb.put(" 1 ", 3); lb.putLL(C); lb.put(" 0 ", 3);
    lb.put(proj); lb.put(' '); lb.putLL(pOff); lb.put(' '); lb.putLL(H); lb.put(' '); lb.putLL(ch); lb.put(" 1", 2);
    lb.finish(lines);
  }
  void raw(const std::string& line) { lines.push_back(line); }
  void raw4(std::string_view a, std::string_view b, std::string_view c, std::string_view d) {
    LineBuf lb;
    lb.put(a); lb.put(b); lb.put(c); lb.put(d);
    lb.finish(lines);
  }
};

const std::string EVO = "diffuser/evoformer";
const std::string MSA_STACK = EVO + "/__layer_stack_no_per_layer/msa_stack";
const std::string PAIRFORMER = EVO + "/__layer_stack_no_per_layer_1/trunk_pairformer";
// Mol-1's split trunk (af3-any-model's mol1 graph): eight PairMixer blocks - pairformer blocks with no triangle
// attention, at the full pair width - take haiku's second layer stack, and the narrower pairformer the third
const std::string PAIRMIXER = EVO + "/__layer_stack_no_per_layer_1/trunk_pairmixer";
const std::string PAIRFORMER_AFTER_MIXER = EVO + "/__layer_stack_no_per_layer_2/trunk_pairformer";
const std::string TEMPLATE = EVO + "/template_embedding";
const std::string TEMPLATE_SINGLE = TEMPLATE + "/single_template_embedding";
const std::string CONFIDENCE = "diffuser/confidence_head";
const std::string CONFIDENCE_STACK = CONFIDENCE + "/__layer_stack_no_per_layer/confidence_pairformer";
const std::string TEMPLATE_STACK = TEMPLATE_SINGLE + "/__layer_stack_no_per_layer/template_embedding_iteration";
const std::string TEMPLATE_FUSED_STACK = TEMPLATE + "/__layer_stack_no_per_layer/tmpl_pairformer";
const std::string HEAD = "diffuser/~/diffusion_head";
const std::string ENCODER = HEAD + "/diffusion_atom_transformer_encoder";
const std::string DECODER = HEAD + "/diffusion_atom_transformer_decoder";
const std::string TX = HEAD + "/transformer";
const std::string STRUCTURAL_EXPANDER = "diffuser/structural_token_expander";
const std::string STRUCTURAL_REFINER = "diffuser/structural_token_refiner/trunk_pairformer";
const std::string OPENDDE_CONFIDENCE_STACK = CONFIDENCE + "/pairformer_stack/trunk_pairformer";

// stock AlphaFold 3's Fourier noise embedding: a constant of its source, frozen from a fixed seed, which DeepMind's
// af3.bin.zst does not carry - as the 9 significant digits that round-trip each float32 (cuda/make_map.mjs wrote it so)
#include "af3_fourier.inc"

struct PairTrackCache {
  Walk::CachedSlot tri[2][12];
  bool triBias[2] = {false, false};
  bool attention = false;
  const Walk::Slot* qSlot = nullptr;
  long long gridHeads = 0, gridDimension = 0;
  Walk::CachedSlot attn[2][11];
  bool attnBias[2][3] = {{false, false, false}, {false, false, false}};
  Walk::CachedSlot trans[4];
};

inline PairTrackCache buildPairTrackCache(const Walk& w, std::string_view root) {
  PairTrackCache c;
  std::string& key = w.keyBuf_;
  const size_t rootLen = root.size();
  auto cs = [&](std::string_view sDir, std::string_view sLeaf) {
    key.assign(root.data(), rootLen); key.push_back('/'); key.append(sDir); key.append(sLeaf);
    return w.cacheSlot(key, 1);
  };
  static constexpr std::string_view kTriDirs[2] = {"triangle_multiplication_outgoing/", "triangle_multiplication_incoming/"};
  static constexpr std::string_view kTriLeaves[12] = {
      "left_norm_input/scale", "left_norm_input/offset", "projection/weights", "gate/weights",
      "center_norm/scale", "center_norm/offset", "output_projection/weights", "gating_linear/weights",
      "projection/bias", "gate/bias", "output_projection/bias", "gating_linear/bias"};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 8; ++j) c.tri[i][j] = cs(kTriDirs[i], kTriLeaves[j]);
    key.assign(root.data(), rootLen); key.push_back('/'); key.append(kTriDirs[i]); key.append(kTriLeaves[8]);
    c.tri[i][8] = w.cacheSlot(key, 1);
    c.triBias[i] = (c.tri[i][8].slot != nullptr);
    if (c.triBias[i]) {
      for (int j = 9; j < 12; ++j) c.tri[i][j] = cs(kTriDirs[i], kTriLeaves[j]);
    }
  }
  key.assign(root.data(), rootLen); key.append("/pair_attention1/q_projection/weights");
  c.qSlot = w.findShapedSlot(key);
  c.attention = (c.qSlot != nullptr);
  if (c.attention && c.qSlot->dims && !c.qSlot->dims->empty() && c.qSlot->dims->size() >= 3) {
    c.gridHeads = (*c.qSlot->dims)[1];
    c.gridDimension = (*c.qSlot->dims)[2];
    static constexpr std::string_view kAttnDirs[2] = {"pair_attention1/", "pair_attention2/"};
    static constexpr std::string_view kAttnLeaves[11] = {
        "act_norm/scale", "act_norm/offset", "pair_bias_projection/weights", "q_projection/weights",
        "k_projection/weights", "v_projection/weights", "gating_query/weights", "output_projection/weights",
        "gating_query/bias", "output_projection/bias", "output_projection_transposed/weights"};
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 8; ++j) c.attn[i][j] = cs(kAttnDirs[i], kAttnLeaves[j]);
      for (int j = 0; j < 3; ++j) {
        c.attn[i][8 + j] = cs(kAttnDirs[i], kAttnLeaves[8 + j]);
        c.attnBias[i][j] = (c.attn[i][8 + j].slot != nullptr);
      }
    }
  }
  static constexpr std::string_view kTransLeaves[4] = {
      "pair_transition/input_layer_norm/scale", "pair_transition/input_layer_norm/offset",
      "pair_transition/transition1/weights", "pair_transition/transition2/weights"};
  for (int j = 0; j < 4; ++j) c.trans[j] = cs("", kTransLeaves[j]);
  return c;
}

inline void emitPairTrack(Walk& w, const std::string& p, std::string_view root, long long index, const PairTrackCache& c) {
  static constexpr std::string_view kTriMids[2] = {".triangleMultiplicationOutgoing.", ".triangleMultiplicationIncoming."};
  static constexpr std::string_view kTriOut[12] = {
      "leftNormInputScale", "leftNormInputOffset", "projection", "gate",
      "centerNormScale", "centerNormOffset", "outputProjection", "gatingLinear",
      "projectionBias", "gateBias", "outputProjectionBias", "gatingLinearBias"};
  static constexpr std::string_view kTriLeaves[12] = {
      "triangle_multiplication_outgoing/left_norm_input/scale", "triangle_multiplication_outgoing/left_norm_input/offset",
      "triangle_multiplication_outgoing/projection/weights", "triangle_multiplication_outgoing/gate/weights",
      "triangle_multiplication_outgoing/center_norm/scale", "triangle_multiplication_outgoing/center_norm/offset",
      "triangle_multiplication_outgoing/output_projection/weights", "triangle_multiplication_outgoing/gating_linear/weights",
      "triangle_multiplication_outgoing/projection/bias", "triangle_multiplication_outgoing/gate/bias",
      "triangle_multiplication_outgoing/output_projection/bias", "triangle_multiplication_outgoing/gating_linear/bias"};
  static constexpr std::string_view kTriInLeaves[12] = {
      "triangle_multiplication_incoming/left_norm_input/scale", "triangle_multiplication_incoming/left_norm_input/offset",
      "triangle_multiplication_incoming/projection/weights", "triangle_multiplication_incoming/gate/weights",
      "triangle_multiplication_incoming/center_norm/scale", "triangle_multiplication_incoming/center_norm/offset",
      "triangle_multiplication_incoming/output_projection/weights", "triangle_multiplication_incoming/gating_linear/weights",
      "triangle_multiplication_incoming/projection/bias", "triangle_multiplication_incoming/gate/bias",
      "triangle_multiplication_incoming/output_projection/bias", "triangle_multiplication_incoming/gating_linear/bias"};
  for (int i = 0; i < 2; ++i) {
    const int n = c.triBias[i] ? 12 : 8;
    const auto* srcLeaves = (i == 0) ? kTriLeaves : kTriInLeaves;
    for (int j = 0; j < n; ++j)
      w.stackedFast(p, kTriMids[i], kTriOut[j], c.tri[i][j], root, '/', srcLeaves[j], index);
  }
  if (c.attention) {
    if (!c.qSlot || !c.qSlot->dims || c.qSlot->dims->empty() || c.qSlot->dims->size() < 3) {
      w.keyBuf_.assign(root); w.keyBuf_.append("/pair_attention1/q_projection/weights");
      if (!c.qSlot || !c.qSlot->dims || c.qSlot->dims->empty()) w.dimsFromSlot(c.qSlot, w.keyBuf_);
      throw std::runtime_error(w.keyBuf_ + " has rank < 3");
    }
    static constexpr std::string_view kAttnMids[2] = {".pairAttention1.", ".pairAttention2."};
    static constexpr std::string_view kAttnOut[11] = {
        "actNormScale", "actNormOffset", "pairBiasProjection", "qProjection",
        "kProjection", "vProjection", "gatingQuery", "outputProjection",
        "gatingQueryBias", "outputProjectionBias", "outputProjectionTransposed"};
    static constexpr std::string_view kAttn1Leaves[11] = {
        "pair_attention1/act_norm/scale", "pair_attention1/act_norm/offset", "pair_attention1/pair_bias_projection/weights",
        "pair_attention1/q_projection/weights", "pair_attention1/k_projection/weights", "pair_attention1/v_projection/weights",
        "pair_attention1/gating_query/weights", "pair_attention1/output_projection/weights",
        "pair_attention1/gating_query/bias", "pair_attention1/output_projection/bias",
        "pair_attention1/output_projection_transposed/weights"};
    static constexpr std::string_view kAttn2Leaves[11] = {
        "pair_attention2/act_norm/scale", "pair_attention2/act_norm/offset", "pair_attention2/pair_bias_projection/weights",
        "pair_attention2/q_projection/weights", "pair_attention2/k_projection/weights", "pair_attention2/v_projection/weights",
        "pair_attention2/gating_query/weights", "pair_attention2/output_projection/weights",
        "pair_attention2/gating_query/bias", "pair_attention2/output_projection/bias",
        "pair_attention2/output_projection_transposed/weights"};
    for (int i = 0; i < 2; ++i) {
      w.numInt3(p, kAttnMids[i], "heads", c.gridHeads);
      w.numInt3(p, kAttnMids[i], "dimension", c.gridDimension);
      const auto* srcLeaves = (i == 0) ? kAttn1Leaves : kAttn2Leaves;
      for (int j = 0; j < 8; ++j)
        w.stackedFast(p, kAttnMids[i], kAttnOut[j], c.attn[i][j], root, '/', srcLeaves[j], index);
      for (int j = 0; j < 3; ++j)
        if (c.attnBias[i][j]) w.stackedFast(p, kAttnMids[i], kAttnOut[8 + j], c.attn[i][8 + j], root, '/', srcLeaves[8 + j], index);
    }
  }
  static constexpr std::string_view kTransOut[4] = {"inputLayerNormScale", "inputLayerNormOffset", "transition1", "transition2"};
  static constexpr std::string_view kTransLeaves[4] = {
      "pair_transition/input_layer_norm/scale", "pair_transition/input_layer_norm/offset",
      "pair_transition/transition1/weights", "pair_transition/transition2/weights"};
  for (int j = 0; j < 4; ++j)
    w.stackedFast(p, ".pairTransition.", kTransOut[j], c.trans[j], root, '/', kTransLeaves[j], index);
}

inline void pairTrack(Walk& w, const std::string& p, const std::string& root, long long index) {
  const PairTrackCache c = buildPairTrackCache(w, root);
  emitPairTrack(w, p, root, index, c);
}

inline void embedderWeights(Walk& w, const std::string& p) {
  std::string& key = w.keyBuf_;
  auto T = [&](std::string_view path, std::string_view name) {
    key.assign(EVO); key.push_back('/'); key.append(name);
    w.whole2(p, path, key);
  };
  auto has = [&](std::string_view name) {
    key.assign(EVO); key.push_back('/'); key.append(name);
    return w.has(key);
  };
  auto maybe = [&](std::string_view path, std::string_view name) {
    key.assign(EVO); key.push_back('/'); key.append(name);
    w.wholeIfPresent2(p, path, key);
  };
  const auto& rel = w.dims(EVO + "/~_relative_encoding/position_activations/weights");
  const auto& single = w.dims(EVO + "/single_activations/weights");
  const auto& tf = w.dims(EVO + "/extra_msa_target_feat/weights");
  if (rel.size() < 2 || single.size() < 2 || tf.size() < 2)
    throw std::runtime_error("embedder weight has rank < 2");
  w.numInt2(p, ".pairChannels", rel[1]); w.numInt2(p, ".singleChannels", single[1]); w.numInt2(p, ".msaChannels", tf[1]);
  w.numInt2(p, ".targetFeatWidth", tf[0]); w.numInt2(p, ".relativeWidth", rel[0]);
  T(".leftSingle", "left_single/weights"); T(".rightSingle", "right_single/weights");
  T(".prevEmbeddingNormScale", "prev_embedding_layer_norm/scale"); T(".prevEmbeddingNormOffset", "prev_embedding_layer_norm/offset");
  T(".prevEmbedding", "prev_embedding/weights"); T(".positionActivations", "~_relative_encoding/position_activations/weights");
  if (has("bond_embedding/weights")) T(".bondEmbedding", "bond_embedding/weights");
  if (has("~_relative_encoding/position_activations/bias")) {
    T(".positionActivationsBias", "~_relative_encoding/position_activations/bias");
    T(".msaActivationsBias", "msa_activations/bias");
  }
  // chai1's blob revision 3: RelativeChain/RelativeEntity rows and the trunk half of the declared-bond projection
  maybe(".chaiChainEntity", "chai1_chain_entity");
  // helico: its three-state contact table (3, C_z), added into z_init: 0 unknown, 1 no contact, 2 contact
  w.wholeIfPresent2(p, ".helicoContact", "contact_conditioning/weights");
  maybe(".chaiBondTrunk", "chai1_bond_trunk/weights");
  // ...and the trunk half of its restraint columns (af3-any-model's converter; the blob after 409646df): a job's pocket
  // and contact constraints read through it as a table (constraints.h chai1RestraintTable)
  maybe(".chaiRestraintTrunk", "chai1_restraint_trunk/weights");
  maybe(".boltz2DnMsa", "boltz2_dn_msa");     // boltz2's DN row (af3-any-model's converter)
  // ...and helixfold3's, the same row by another name (colabfold-jax HF3_DN_CLASS: added where a DNA column reads 30)
  maybe(".boltz2DnMsa", "hf3_dn_msa");
  if (has("token_bonds_type_embed/weights")) {
    T(".tokenBondsTypeEmbed", "token_bonds_type_embed/weights");
    T(".contactEncodingUnspecified", "contact_encoding_unspecified");
    T(".contactEncodingUnselected", "contact_encoding_unselected");
    // ...and the encoder a pocket or contact constraint runs through (constraints.h boltz2ContactTable)
    T(".contactFourierWeights", "contact_fourier/weights"); T(".contactFourierBias", "contact_fourier/bias");
    T(".contactEncoderWeights", "contact_encoder/weights"); T(".contactEncoderBias", "contact_encoder/bias");
  }
  T(".msaActivations", "msa_activations/weights"); T(".extraMsaTargetFeat", "extra_msa_target_feat/weights");
  T(".singleActivations", "single_activations/weights");
  T(".prevSingleEmbeddingNormScale", "prev_single_embedding_layer_norm/scale");
  T(".prevSingleEmbeddingNormOffset", "prev_single_embedding_layer_norm/offset");
  T(".prevSingleEmbedding", "prev_single_embedding/weights");
}

inline void templateWeights(Walk& w, const std::string& p, const Dialect& d) {
  bool hasFused = w.has(TEMPLATE + "/a_proj/weights");
  // nucleo1 has no protein template stack. Its optional RNA weights are read separately.
  if (const bool has = hasFused || w.has(TEMPLATE_SINGLE + "/query_embedding_norm/scale"); d.is("noTemplateEmbedder") || !has) {
    if (d.is("noTemplateEmbedder") == has)
      throw std::runtime_error(std::string("this bundle ") + (has ? "carries" : "does not carry") + " a template embedder and its dialect says otherwise");
    return;
  }
  bool fused = d.defined("fusedTemplateEmbedder") ? d.is("fusedTemplateEmbedder") : hasFused;
  if (d.defined("fusedTemplateEmbedder") && hasFused != fused)
    throw std::runtime_error(std::string("this bundle ") + (hasFused ? "carries" : "does not carry") + " template a_proj and its dialect says otherwise");
  auto T = [&](std::string_view path, std::string_view name) { w.whole2(p, path, name); };
  if (fused) {
    w.flag2(p, ".fused", true);
    w.numInt2(p, ".queryChannels", w.dims(TEMPLATE + "/z_norm/scale")[0]);
    w.numInt2(p, ".featureWidth", w.dims(TEMPLATE + "/a_proj/weights")[0]);
    w.numInt2(p, ".channels", w.dims(TEMPLATE + "/v_norm/scale")[0]);
    const PairTrackCache pt = buildPairTrackCache(w, TEMPLATE_FUSED_STACK);
    for (int b = 0; b < 2; ++b) emitPairTrack(w, p + ".blocks." + std::to_string(b), TEMPLATE_FUSED_STACK, b, pt);
    T(".queryEmbeddingNormScale", TEMPLATE + "/z_norm/scale"); T(".queryEmbeddingNormOffset", TEMPLATE + "/z_norm/offset");
    T(".zProjection", TEMPLATE + "/z_proj/weights"); T(".aProjection", TEMPLATE + "/a_proj/weights");
    T(".outputLayerNormScale", TEMPLATE + "/v_norm/scale"); T(".outputLayerNormOffset", TEMPLATE + "/v_norm/offset");
    T(".outputLinear", TEMPLATE + "/u_proj/weights");
    return;
  }
  w.flag2(p, ".fused", false);
  w.numInt2(p, ".queryChannels", w.dims(TEMPLATE_SINGLE + "/query_embedding_norm/scale")[0]);
  w.numInt2(p, ".channels", w.dims(TEMPLATE_SINGLE + "/output_layer_norm/scale")[0]);
  const PairTrackCache pt = buildPairTrackCache(w, TEMPLATE_STACK);
  for (int b = 0; b < 2; ++b) emitPairTrack(w, p + ".blocks." + std::to_string(b), TEMPLATE_STACK, b, pt);
  T(".queryEmbeddingNormScale", TEMPLATE_SINGLE + "/query_embedding_norm/scale");
  T(".queryEmbeddingNormOffset", TEMPLATE_SINGLE + "/query_embedding_norm/offset");
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 9> kTmplEmbeds = {{
      {".templatePairEmbedding8", "/template_pair_embedding_8/weights"},
      {".templatePairEmbedding2", "/template_pair_embedding_2/weights"},
      {".templatePairEmbedding3", "/template_pair_embedding_3/weights"},
      {".templatePairEmbedding0", "/template_pair_embedding_0/weights"},
      {".templatePairEmbedding1", "/template_pair_embedding_1/weights"},
      {".templatePairEmbedding4", "/template_pair_embedding_4/weights"},
      {".templatePairEmbedding5", "/template_pair_embedding_5/weights"},
      {".templatePairEmbedding6", "/template_pair_embedding_6/weights"},
      {".templatePairEmbedding7", "/template_pair_embedding_7/weights"},
  }};
  for (const auto& [path, leaf] : kTmplEmbeds) {
    w.keyBuf_.assign(TEMPLATE_SINGLE); w.keyBuf_.append(leaf);
    T(path, w.keyBuf_);
  }
  T(".outputLayerNormScale", TEMPLATE_SINGLE + "/output_layer_norm/scale");
  T(".outputLayerNormOffset", TEMPLATE_SINGLE + "/output_layer_norm/offset");
  T(".outputLinear", TEMPLATE + "/output_linear/weights");
  w.wholeIfPresent2(p, ".templateFeatureBias", TEMPLATE_SINGLE + "/template_feature_bias");
}

struct MsaStackCache {
  PairTrackCache pair;
  Walk::CachedSlot opm[8], attn[8], trans[4];
  bool hasLeftBias = false, hasRightBias = false, hasProdNorm = false;
  long long outerChannels = 0, pairChannels = 0, msaChannels = 0, heads = 0, dim = 0, groupsInt = 0;
  double groupsDbl = 0.0;
  bool groupsIsInt = true;
};

inline MsaStackCache buildMsaStackCache(const Walk& w) {
  MsaStackCache c;
  c.pair = buildPairTrackCache(w, MSA_STACK);
  std::string& key = w.keyBuf_;
  auto cs = [&](std::string_view sLeaf) {
    key.assign(MSA_STACK); key.push_back('/'); key.append(sLeaf);
    return w.cacheSlot(key, 1);
  };
  const auto& v = w.dims(MSA_STACK + "/msa_attention1/v_projection/weights");
  if (v.size() < 4) throw std::runtime_error(MSA_STACK + "/msa_attention1/v_projection/weights has rank < 4");
  c.outerChannels = w.dim(MSA_STACK + "/outer_product_mean/left_projection/weights", 2);
  c.pairChannels = w.dim(MSA_STACK + "/msa_attention1/pair_logits/weights", 1);
  c.msaChannels = v[1]; c.heads = v[2]; c.dim = v[3];
  static constexpr std::string_view kOpm[8] = {
      "outer_product_mean/layer_norm_input/scale", "outer_product_mean/layer_norm_input/offset",
      "outer_product_mean/left_projection/weights", "outer_product_mean/right_projection/weights",
      "outer_product_mean/left_projection/bias", "outer_product_mean/right_projection/bias",
      "outer_product_mean/output_w", "outer_product_mean/output_b"};
  for (int i = 0; i < 8; ++i) c.opm[i] = cs(kOpm[i]);
  c.hasLeftBias = (c.opm[4].slot != nullptr);
  c.hasRightBias = (c.opm[5].slot != nullptr);
  const auto pnScale = cs("outer_product_mean/product_norm/scale");
  c.hasProdNorm = (pnScale.slot != nullptr);
  if (c.hasProdNorm) {
    const long long prodNorm = w.dim(MSA_STACK + "/outer_product_mean/product_norm/scale", 1);
    if (prodNorm <= 0) throw std::runtime_error("invalid outer_product_mean product_norm width");
    const long long sq = mulCheckedSv(c.outerChannels, c.outerChannels, "outerChannels");
    if (sq % prodNorm == 0) { c.groupsIsInt = true; c.groupsInt = sq / prodNorm; }
    else { c.groupsIsInt = false; c.groupsDbl = static_cast<double>(sq) / prodNorm; }
  }
  static constexpr std::string_view kAttn[8] = {
      "msa_attention1/act_norm/scale", "msa_attention1/act_norm/offset",
      "msa_attention1/pair_norm/scale", "msa_attention1/pair_norm/offset",
      "msa_attention1/pair_logits/weights", "msa_attention1/v_projection/weights",
      "msa_attention1/gating_query/weights", "msa_attention1/output_projection/weights"};
  for (int i = 0; i < 8; ++i) c.attn[i] = cs(kAttn[i]);
  static constexpr std::string_view kTr[4] = {
      "msa_transition/input_layer_norm/scale", "msa_transition/input_layer_norm/offset",
      "msa_transition/transition1/weights", "msa_transition/transition2/weights"};
  for (int i = 0; i < 4; ++i) c.trans[i] = cs(kTr[i]);
  return c;
}

inline void emitMsaBlockWeights(Walk& w, const std::string& p, long long index, const MsaStackCache& c) {
  w.numInt2(p, ".pairChannels", c.pairChannels);
  w.numInt2(p, ".msaChannels", c.msaChannels);
  emitPairTrack(w, p, MSA_STACK, index, c.pair);
  static constexpr std::string_view o = ".outerProductMean.";
  w.numInt3(p, o, "outerChannels", c.outerChannels);
  w.stackedFast(p, o, "layerNormInputScale", c.opm[0], MSA_STACK, '/', "outer_product_mean/layer_norm_input/scale", index);
  w.stackedFast(p, o, "layerNormInputOffset", c.opm[1], MSA_STACK, '/', "outer_product_mean/layer_norm_input/offset", index);
  w.stackedFast(p, o, "leftProjection", c.opm[2], MSA_STACK, '/', "outer_product_mean/left_projection/weights", index);
  w.stackedFast(p, o, "rightProjection", c.opm[3], MSA_STACK, '/', "outer_product_mean/right_projection/weights", index);
  if (c.hasLeftBias) w.stackedFast(p, o, "leftProjectionBias", c.opm[4], MSA_STACK, '/', "outer_product_mean/left_projection/bias", index);
  if (c.hasRightBias) w.stackedFast(p, o, "rightProjectionBias", c.opm[5], MSA_STACK, '/', "outer_product_mean/right_projection/bias", index);
  w.stackedFast(p, o, "outputW", c.opm[6], MSA_STACK, '/', "outer_product_mean/output_w", index);
  w.stackedFast(p, o, "outputB", c.opm[7], MSA_STACK, '/', "outer_product_mean/output_b", index);
  if (c.hasProdNorm) {
    w.stacked3(p, o, "productNormScale", MSA_STACK + "/outer_product_mean/product_norm/scale", index);
    w.stacked3(p, o, "productNormOffset", MSA_STACK + "/outer_product_mean/product_norm/offset", index);
    if (c.groupsIsInt) w.numInt3(p, o, "groups", c.groupsInt);
    else w.num2(p, ".outerProductMean.groups", c.groupsDbl);
  }
  static constexpr std::string_view a = ".msaAttention1.";
  w.numInt3(p, a, "heads", c.heads); w.numInt3(p, a, "dimension", c.dim);
  static constexpr std::string_view kAttnOut[8] = {
      "actNormScale", "actNormOffset", "pairNormScale", "pairNormOffset",
      "pairLogits", "vProjection", "gatingQuery", "outputProjection"};
  static constexpr std::string_view kAttnSrc[8] = {
      "msa_attention1/act_norm/scale", "msa_attention1/act_norm/offset",
      "msa_attention1/pair_norm/scale", "msa_attention1/pair_norm/offset",
      "msa_attention1/pair_logits/weights", "msa_attention1/v_projection/weights",
      "msa_attention1/gating_query/weights", "msa_attention1/output_projection/weights"};
  for (int i = 0; i < 8; ++i) w.stackedFast(p, a, kAttnOut[i], c.attn[i], MSA_STACK, '/', kAttnSrc[i], index);
  static constexpr std::string_view t = ".msaTransition.";
  static constexpr std::string_view kTrOut[4] = {"inputLayerNormScale", "inputLayerNormOffset", "transition1", "transition2"};
  static constexpr std::string_view kTrSrc[4] = {
      "msa_transition/input_layer_norm/scale", "msa_transition/input_layer_norm/offset",
      "msa_transition/transition1/weights", "msa_transition/transition2/weights"};
  for (int i = 0; i < 4; ++i) w.stackedFast(p, t, kTrOut[i], c.trans[i], MSA_STACK, '/', kTrSrc[i], index);
}

inline void msaBlockWeights(Walk& w, const std::string& p, long long index) {
  const MsaStackCache c = buildMsaStackCache(w);
  emitMsaBlockWeights(w, p, index, c);
}

struct PairformerStackCache {
  PairTrackCache pair;
  Walk::CachedSlot slots[15];
  long long pairChannels = 0, singleChannels = 0, heads = 0, dim = 0;
};

inline PairformerStackCache buildPairformerStackCache(const Walk& w, std::string_view root) {
  PairformerStackCache c;
  std::string& key = w.keyBuf_;
  const size_t rootLen = root.size();
  key.assign(root.data(), rootLen); key.append("/single_attention_q_projection/weights");
  const auto& q = w.dims(key);
  if (q.size() < 4) throw std::runtime_error(key + " has rank < 4");
  key.assign(root.data(), rootLen); key.append("/single_pair_logits_norm/scale");
  c.pairChannels = w.dim(key, 1);
  c.singleChannels = q[1]; c.heads = q[2]; c.dim = q[3];
  c.pair = buildPairTrackCache(w, root);
  static constexpr std::string_view kLeaves[15] = {
      "single_pair_logits_norm/scale", "single_pair_logits_norm/offset", "single_pair_logits_projection/weights",
      "single_attention_layer_norm/scale", "single_attention_layer_norm/offset",
      "single_attention_q_projection/weights", "single_attention_q_projection/bias",
      "single_attention_k_projection/weights", "single_attention_v_projection/weights",
      "single_attention_gating_query/weights", "single_attention_transition2/weights",
      "single_transition/input_layer_norm/scale", "single_transition/input_layer_norm/offset",
      "single_transition/transition1/weights", "single_transition/transition2/weights"};
  for (int i = 0; i < 15; ++i) {
    key.assign(root.data(), rootLen); key.push_back('/'); key.append(kLeaves[i]);
    c.slots[i] = w.cacheSlot(key, 1);
  }
  return c;
}

// pairformerBlockWeights (the trunk's, the confidence head's, OpenDDE's refiner and confidence stacks)
inline void emitPairformerBlockWeights(Walk& w, const std::string& p, long long index, std::string_view root, const PairformerStackCache& c) {
  w.numInt2(p, ".pairChannels", c.pairChannels);
  w.numInt2(p, ".singleChannels", c.singleChannels);
  emitPairTrack(w, p, root, index, c.pair);
  static constexpr std::string_view kMids[15] = {
      ".singlePairLogitsNormScale", ".singlePairLogitsNormOffset", ".singlePairLogitsProjection",
      ".singleAttention.", ".singleAttention.", ".singleAttention.", ".singleAttention.",
      ".singleAttention.", ".singleAttention.", ".singleAttention.", ".singleAttention.",
      ".singleTransition.", ".singleTransition.", ".singleTransition.", ".singleTransition."};
  static constexpr std::string_view kOut[15] = {
      "", "", "",
      "layerNormScale", "layerNormOffset", "qProjection", "qBias",
      "kProjection", "vProjection", "gatingQuery", "outputProjection",
      "inputLayerNormScale", "inputLayerNormOffset", "transition1", "transition2"};
  static constexpr std::string_view kLeaves[15] = {
      "single_pair_logits_norm/scale", "single_pair_logits_norm/offset", "single_pair_logits_projection/weights",
      "single_attention_layer_norm/scale", "single_attention_layer_norm/offset",
      "single_attention_q_projection/weights", "single_attention_q_projection/bias",
      "single_attention_k_projection/weights", "single_attention_v_projection/weights",
      "single_attention_gating_query/weights", "single_attention_transition2/weights",
      "single_transition/input_layer_norm/scale", "single_transition/input_layer_norm/offset",
      "single_transition/transition1/weights", "single_transition/transition2/weights"};
  for (int i = 0; i < 3; ++i) w.stackedFast(p, kMids[i], kOut[i], c.slots[i], root, '/', kLeaves[i], index);
  w.numInt3(p, ".singleAttention.", "heads", c.heads);
  w.numInt3(p, ".singleAttention.", "dimension", c.dim);
  for (int i = 3; i < 15; ++i) w.stackedFast(p, kMids[i], kOut[i], c.slots[i], root, '/', kLeaves[i], index);
}

inline void pairformerBlockWeights(Walk& w, const std::string& p, long long index, const std::string& root) {
  const PairformerStackCache c = buildPairformerStackCache(w, root);
  emitPairformerBlockWeights(w, p, index, root, c);
}

// Boltz-2's affinity head: two ensembles of a pair-only pairformer stack, each block's tensors stacked along the
// leading axis of its own layer-stack root - colabfold-jax's converters/boltz2.py map_affinity, from boltz2_aff.ckpt
// (`convert --model boltz2 --affinity-checkpoint`). Its pair blocks keep the trunk's incoming a/b order, so they run
// on the trunk's own pair kernels.
const std::string AFFINITY_STACK1 = "diffuser/affinity/__layer_stack_no_per_layer/affinity_pairformer";
const std::string AFFINITY_STACK2 = "diffuser/affinity2/__layer_stack_no_per_layer/affinity_pairformer";

inline bool hasAffinity(const Shapes& S) {
  return S.has(AFFINITY_STACK1 + "/triangle_multiplication_outgoing/projection/weights");
}

// one ensemble: the stack (pairTrack per block: tri-mul out/in, the two triangle attentions, the pair
// transition), the conditioner it opens with, and the readout it ends on
inline void affinityModuleWeights(Walk& w, const std::string& p, const std::string& scope, const std::string& stack) {
  std::string& key = w.keyBuf_;
  auto M = [&](std::string_view mid, std::string_view leaf, std::string_view sLeaf) {
    key.assign(scope); key.push_back('/'); key.append(sLeaf);
    w.whole3(p, mid, leaf, key);
  };
  const auto& ln = w.dims(stack + "/triangle_multiplication_outgoing/left_norm_input/scale");
  const auto& in1 = w.dims(scope + "/s_to_z_prod_in1/weights");
  if (ln.size() < 2 || in1.size() < 2)
    throw std::runtime_error(p + ": affinity weight has rank < 2");
  const long long blocks = ln[0];
  if (blocks < 0) throw std::runtime_error(p + ": negative affinity block count");
  w.numInt2(p, ".pairChannels", ln[1]);
  if (in1[1] != ln[1]) throw std::runtime_error(p + ": s_to_z must project single onto the pair width");
  w.numInt2(p, ".singleChannels", in1[0]);
  w.numInt2(p, ".blocks", blocks);
  std::string bp; bp.reserve(p.size() + 24); bp.assign(p); bp.append(".pf.");
  const size_t bpBase = bp.size();
  const PairTrackCache pt = blocks > 0 ? buildPairTrackCache(w, stack) : PairTrackCache{};
  for (long long i = 0; i < blocks; ++i) {
    bp.resize(bpBase); appendLL(bp, i);
    emitPairTrack(w, bp, stack, i, pt);
  }
  M(".boundaries", "", "boundaries");                       // 63 learned-free bin edges, 2..22 A, equidistant
  M(".distBinEmbed", "", "dist_bin_pairwise_embed/weights");
  M(".sToZIn1", "", "s_to_z_prod_in1/weights");
  M(".sToZIn2", "", "s_to_z_prod_in2/weights");
  M(".zLinear", "", "z_linear/weights");
  M(".zNormScale", "", "z_norm/scale");
  M(".zNormOffset", "", "z_norm/offset");
  M(".condNormScale", "", "pairwise_conditioner/init_norm/scale");       // over cat[z, distogram]: 256 wide
  M(".condNormOffset", "", "pairwise_conditioner/init_norm/offset");
  M(".condProj", "", "pairwise_conditioner/init_proj/weights");           // 256 -> 128, no bias
  struct CondSet { std::string_view q, lnS, lnO, t1, t2; };
  static constexpr std::array<CondSet, 2> kCond = {{
      {".cond0", "pairwise_conditioner/transitions.0/input_layer_norm/scale",
       "pairwise_conditioner/transitions.0/input_layer_norm/offset",
       "pairwise_conditioner/transitions.0/transition1/weights",
       "pairwise_conditioner/transitions.0/transition2/weights"},
      {".cond1", "pairwise_conditioner/transitions.1/input_layer_norm/scale",
       "pairwise_conditioner/transitions.1/input_layer_norm/offset",
       "pairwise_conditioner/transitions.1/transition1/weights",
       "pairwise_conditioner/transitions.1/transition2/weights"},
  }};
  for (const auto& c : kCond) {                                       // transition()'s own names, residual included
    M(c.q, ".inputLayerNormScale", c.lnS);
    M(c.q, ".inputLayerNormOffset", c.lnO);
    M(c.q, ".transition1", c.t1);
    M(c.q, ".transition2", c.t2);
  }
  M(".outMlp0", "", "affinity_heads/out_mlp0/weights");  M(".outMlp0Bias", "", "affinity_heads/out_mlp0/bias");
  M(".outMlp1", "", "affinity_heads/out_mlp2/weights");  M(".outMlp1Bias", "", "affinity_heads/out_mlp2/bias");
  struct PredSet { std::string_view v, s, vw, vb, sw, sb; };
  static constexpr std::array<PredSet, 3> kPred = {{
      {".predValue0", ".predScore0", "affinity_heads/pred_value_0/weights", "affinity_heads/pred_value_0/bias",
       "affinity_heads/pred_score_0/weights", "affinity_heads/pred_score_0/bias"},
      {".predValue1", ".predScore1", "affinity_heads/pred_value_2/weights", "affinity_heads/pred_value_2/bias",
       "affinity_heads/pred_score_2/weights", "affinity_heads/pred_score_2/bias"},
      {".predValue2", ".predScore2", "affinity_heads/pred_value_4/weights", "affinity_heads/pred_value_4/bias",
       "affinity_heads/pred_score_4/weights", "affinity_heads/pred_score_4/bias"},
  }};
  for (const auto& pr : kPred) {
    M(pr.v, "", pr.vw);  M(pr.v, "Bias", pr.vb);
    M(pr.s, "", pr.sw);  M(pr.s, "Bias", pr.sb);
  }
  M(".logitsBinary", "", "affinity_heads/logits_binary/weights");
  M(".logitsBinaryBias", "", "affinity_heads/logits_binary/bias");
}

inline void affinityWeights(Walk& w, const std::string& p) {
  affinityModuleWeights(w, p + ".m1", "diffuser/affinity/affinity_module1", AFFINITY_STACK1);
  affinityModuleWeights(w, p + ".m2", "diffuser/affinity2/affinity_module2", AFFINITY_STACK2);
}

// The original unconditioned bundle has no RNA stack. When present, use
// the two pair-only tracks from Nucleo's RnaTemplateEmbedder.
inline void rnaTemplateWeights(Walk& w, const Dialect& d) {
  const std::string R = EVO + "/rna_template_embedding";
  if (!w.has(R + "/linear_d/weights")) return;
  if (d.t->name != "nucleo1") throw std::runtime_error("RNA template weights require the nucleo1 dialect");
  const std::string p = "trunk.rnaTemplate", stack = "/__layer_stack_no_per_layer/rna_template_pairformer";
  auto check = [&](std::string_view name, const std::vector<long long>& dims) {
    w.keyBuf_.assign(R); w.keyBuf_.append(name);
    if (w.dims(w.keyBuf_) != dims) throw std::runtime_error("unexpected RNA template shape for " + std::string(name));
  };
  auto take = [&](std::string_view path, std::string_view name, const std::vector<long long>& dims) {
    check(name, dims);
    w.keyBuf_.assign(R); w.keyBuf_.append(name);
    w.whole3(p, ".", path, w.keyBuf_);
  };
  take("sRow", "/linear_s_row/weights", {447, 128});
  take("sCol", "/linear_s_col/weights", {447, 128});
  take("linearD", "/linear_d/weights", {39, 128});
  take("linearDRaw", "/linear_d_raw/weights", {1, 128});
  take("outputLayerNormScale", "/output_layer_norm/scale", {128});
  take("outputLayerNormOffset", "/output_layer_norm/offset", {128});
  take("outputLinear", "/output_linear/weights", {128, 128});
  check(stack + "/pair_transition/transition1/weights", {2, 128, 1024});
  check(stack + "/pair_attention1/q_projection/weights", {2, 4, 32, 128});
  w.numInt2(p, ".channels", 128);
  w.numInt2(p, ".bins", 39);
  w.numInt2(p, ".blockCount", 2);
  const std::string fullStack = R + stack;
  const PairTrackCache pt = buildPairTrackCache(w, fullStack);
  for (int b = 0; b < 2; ++b) emitPairTrack(w, p + ".blocks." + std::to_string(b), fullStack, b, pt);
}

inline void distogramWeights(Walk& w, const std::string& p, const Dialect& d) {
  static constexpr std::string_view name = "diffuser/distogram_head/half_logits/weights";
  static constexpr std::string_view biasName = "diffuser/distogram_head/half_logits/bias";
  const auto& shape = w.dims(name);
  const bool present = w.has(biasName);
  if (!d.defined("distogramBias"))
    throw std::runtime_error("dialect.distogramBias has no default: stock AF3 trains no bias on half_logits and OpenDDE does");
  if (present != d.is("distogramBias"))
    throw std::runtime_error(std::string("this bundle ") + (present ? "carries" : "does not carry") + " " + std::string(biasName) + ", and its dialect says "
                             + d.value("distogramBias") + "; one of the two is wrong and the fold would be silently different either way");
  const bool mlp = d.is("mlpDistogram");
  if (shape.size() < 2) throw std::runtime_error(std::string(name) + " has rank < 2");
  w.whole2(p, ".halfLogits", name);
  w.numInt2(p, ".pairChannels", mlp ? w.dims("diffuser/distogram_head/hidden/weights")[0] : shape[0]);
  w.numInt2(p, ".bins", shape[1]);
  if (present) w.whole2(p, ".halfLogitsBias", biasName);
  if (mlp) {
    w.whole2(p, ".inputLayerNormScale", "diffuser/distogram_head/input_layer_norm/scale");
    w.whole2(p, ".inputLayerNormOffset", "diffuser/distogram_head/input_layer_norm/offset");
    w.whole2(p, ".hidden", "diffuser/distogram_head/hidden/weights");
    w.whole2(p, ".hiddenBias", "diffuser/distogram_head/hidden/bias");
    w.numInt2(p, ".hiddenWidth", shape[0]);
  }
}

inline void trunkWeights(Walk& w, const Dialect& d, bool& dialectWritten) {
  // Mol-1: the PairMixer stack before the pairformer, and the pairformer at its own width between two bias-free
  // adapters (trunk_pair_in, trunk_pair_out) - stated by the dialect and checked against the tensors
  const bool hasMixer = w.has(PAIRMIXER + "/single_attention_q_projection/bias");
  if (!d.defined("pairMixer")) throw std::runtime_error("dialect.pairMixer has no default: Mol-1 runs a PairMixer stack and a narrower trunk, no other model does");
  if (hasMixer != d.is("pairMixer"))
    throw std::runtime_error(std::string("this bundle ") + (hasMixer ? "carries" : "does not carry") + " a PairMixer stack (trunk_pairmixer) and its dialect says otherwise");
  const std::string& PF = hasMixer ? PAIRFORMER_AFTER_MIXER : PAIRFORMER;
  const long long pairformerBlocks = w.dims(PF + "/single_attention_q_projection/bias")[0];
  const long long msaBlocks = w.dims(MSA_STACK + "/outer_product_mean/output_b")[0];
  for (const auto& [k, v] : dialectWalk(*d.t)) w.raw4("m trunk.dialect.", k, " ", v);
  dialectWritten = true;
  embedderWeights(w, "trunk.embedder");
  templateWeights(w, "trunk.template", d);
  std::string bp; bp.reserve(40);
  bp = "trunk.msaBlocks.";
  const size_t msaBase = bp.size();
  if (msaBlocks > 0) {
    const MsaStackCache msc = buildMsaStackCache(w);
    for (long long i = 0; i < msaBlocks; ++i) {
      bp.resize(msaBase); appendLL(bp, i);
      emitMsaBlockWeights(w, bp, i, msc);
    }
  }
  if (hasMixer) {
    const long long mixerBlocks = w.dims(PAIRMIXER + "/single_attention_q_projection/bias")[0];
    bp = "trunk.pairMixerBlocks.";
    const size_t mixBase = bp.size();
    if (mixerBlocks > 0) {
      const PairformerStackCache mxc = buildPairformerStackCache(w, PAIRMIXER);
      for (long long i = 0; i < mixerBlocks; ++i) {
        bp.resize(mixBase); appendLL(bp, i);
        emitPairformerBlockWeights(w, bp, i, PAIRMIXER, mxc);
      }
    }
    const auto& in = w.dims(EVO + "/trunk_pair_in/weights");
    if (in.size() < 2) throw std::runtime_error(EVO + "/trunk_pair_in/weights has rank < 2");
    w.numInt2("trunk.trunkPairChannels", {}, in[1]);
    w.whole2("trunk.trunkPairIn", {}, EVO + "/trunk_pair_in/weights");
    w.whole2("trunk.trunkPairOut", {}, EVO + "/trunk_pair_out/weights");
  }
  bp = "trunk.pairformerBlocks.";
  const size_t pfBase = bp.size();
  if (pairformerBlocks > 0) {
    const PairformerStackCache pfc = buildPairformerStackCache(w, PF);
    for (long long i = 0; i < pairformerBlocks; ++i) {
      bp.resize(pfBase); appendLL(bp, i);
      emitPairformerBlockWeights(w, bp, i, PF, pfc);
    }
  }
  rnaTemplateWeights(w, d);
  distogramWeights(w, "trunk.distogram", d);
}

inline void confidenceWeights(Walk& w, const std::string& p) {
  std::string& key = w.keyBuf_;
  auto T = [&](std::string_view mid, std::string_view leaf, std::string_view name) {
    key.assign(CONFIDENCE); key.push_back('/'); key.append(name);
    w.whole3(p, mid, leaf, key);
  };
  auto has = [&](std::string_view name) {
    key.assign(CONFIDENCE); key.push_back('/'); key.append(name);
    return w.has(key);
  };
  const bool reembedScope = has("~_boltz2_reembed/left_target_feat_project/weights");
  const auto& tf = w.dims(CONFIDENCE + (reembedScope ? "/~_boltz2_reembed/left_target_feat_project/weights" : "/~_embed_features/left_target_feat_project/weights"));
  if (tf.size() < 2) throw std::runtime_error("confidence left_target_feat_project/weights has rank < 2");
  const long long singleChannels = w.dims(CONFIDENCE + (reembedScope ? "/~_boltz2_reembed/s_norm/scale" : "/plddt_logits_ln/scale"))[0];
  const long long stackBlocks = w.dims(CONFIDENCE_STACK + "/single_attention_q_projection/bias")[0];
  w.numInt2(p, ".pairChannels", tf[1]); w.numInt2(p, ".singleChannels", singleChannels); w.numInt2(p, ".targetFeatWidth", tf[0]);
  std::string bp; bp.reserve(p.size() + 24); bp.assign(p); bp.append(".blocks.");
  const size_t bpBase = bp.size();
  if (stackBlocks > 0) {
    const PairformerStackCache cfc = buildPairformerStackCache(w, CONFIDENCE_STACK);
    for (long long i = 0; i < stackBlocks; ++i) {
      bp.resize(bpBase); appendLL(bp, i);
      emitPairformerBlockWeights(w, bp, i, CONFIDENCE_STACK, cfc);
    }
  }
  if (has("~_boltz2_reembed/z_norm/scale")) {
    static constexpr std::string_view r = ".reembed.";
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 10> kReembed1 = {{
        {"sInputsNormScale", "~_boltz2_reembed/s_inputs_norm/scale"},
        {"sInputsNormOffset", "~_boltz2_reembed/s_inputs_norm/offset"},
        {"sNormScale", "~_boltz2_reembed/s_norm/scale"},
        {"sNormOffset", "~_boltz2_reembed/s_norm/offset"},
        {"sInputToS", "~_boltz2_reembed/s_input_to_s/weights"},
        {"zNormScale", "~_boltz2_reembed/z_norm/scale"},
        {"zNormOffset", "~_boltz2_reembed/z_norm/offset"},
        {"relPosProject", "~_boltz2_reembed/rel_pos_project/weights"},
        {"tokenBondsProject", "~_boltz2_reembed/token_bonds_project/weights"},
        {"tokenBondsTypeEmbed", "~_boltz2_reembed/token_bonds_type_embed/weights"},
    }};
    for (const auto& [path, name] : kReembed1) T(r, path, name);
    T(r, "contactEncodingUnspecified", "contact_encoding_unspecified");
    T(r, "contactEncodingUnselected", "contact_encoding_unselected");
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 10> kReembed2 = {{
        {"contactFourierWeights", "~_boltz2_reembed/contact_fourier/weights"},
        {"contactFourierBias", "~_boltz2_reembed/contact_fourier/bias"},
        {"contactEncoderWeights", "~_boltz2_reembed/contact_encoder/weights"},
        {"contactEncoderBias", "~_boltz2_reembed/contact_encoder/bias"},
        {"leftTargetFeatProject", "~_boltz2_reembed/left_target_feat_project/weights"},
        {"rightTargetFeatProject", "~_boltz2_reembed/right_target_feat_project/weights"},
        {"sToZProdIn1", "~_boltz2_reembed/s_to_z_prod_in1/weights"},
        {"sToZProdIn2", "~_boltz2_reembed/s_to_z_prod_in2/weights"},
        {"sToZProdOut", "~_boltz2_reembed/s_to_z_prod_out/weights"},
        {"distogramFeatProject", "~_boltz2_reembed/distogram_feat_project/weights"},
    }};
    for (const auto& [path, name] : kReembed2) T(r, path, name);
  } else {
    // chai-1 blobs converted before af3-any-model's convention 3 hold the confidence head's single->pair halves crossed:
    // chai's first half varies along i, the RIGHT projection here (sokrypton/alphafold3 1e0d7f9 - against chai at fp32
    // the crossing was the head's whole gap, pae corr 0.919 -> 0.99997). Same names and shapes, so only the record tells
    // them apart: the loader names `__meta__/__convention__` to this walk when the blob's int32 record is 3 or more. The
    // pinned blob (HF 409646d) is stamped 3 and stored STRAIGHT - its right_target_feat_project is chai-lab's
    // single_to_pair_proj first half (corr 1.0000), the half reshaped [b,n,1,c] - so it is not crossed
    const bool crossed = w.has(EVO + "/chai1_chain_entity") && !w.has("__meta__/__convention__");
    T(".leftTargetFeatProject", "", crossed ? "~_embed_features/right_target_feat_project/weights" : "~_embed_features/left_target_feat_project/weights");
    T(".rightTargetFeatProject", "", crossed ? "~_embed_features/left_target_feat_project/weights" : "~_embed_features/right_target_feat_project/weights");
    T(".distogramFeatProject", "", "~_embed_features/distogram_feat_project/weights");
    if (has("~_embed_features/distance_feat_project/weights")) T(".distanceFeatProject", "", "~_embed_features/distance_feat_project/weights");
    // rf3's two s_inputs columns our target_feat drops: zero before its whole-tensor norm and -mean/std after, so their
    // rows still reach the pair (sokrypton/alphafold3 2de3fe4; the blob from 535beb5f on)
    if (has("~_embed_features/left_target_feat_project_absent/weights")) {
      T(".leftTargetFeatProjectAbsent", "", "~_embed_features/left_target_feat_project_absent/weights");
      T(".rightTargetFeatProjectAbsent", "", "~_embed_features/right_target_feat_project_absent/weights");
    }
  }
  if (has("input_single_norm/scale")) { T(".inputSingleNormScale", "", "input_single_norm/scale"); T(".inputSingleNormOffset", "", "input_single_norm/offset"); }
  if (has("logits_ln/scale")) {
    T(".logitsLnScale", "", "logits_ln/scale"); T(".logitsLnOffset", "", "logits_ln/offset");
    T(".paeLogitsLnScale", "", "pae_logits_ln/scale"); T(".paeLogitsLnOffset", "", "pae_logits_ln/offset");
    T(".plddtLnScale", "", "plddt_logits_ln/scale"); T(".plddtLnOffset", "", "plddt_logits_ln/offset");
    if (has("experimentally_resolved_ln/scale")) {
      T(".resolvedLnScale", "", "experimentally_resolved_ln/scale"); T(".resolvedLnOffset", "", "experimentally_resolved_ln/offset");
    }
  }
  T(".leftHalfDistanceLogits", "", "left_half_distance_logits/weights");
  T(".paeLogits", "", "pae_logits/weights");
  if (has("inter_half_distance_logits/weights")) { T(".interHalfDistanceLogits", "", "inter_half_distance_logits/weights"); T(".paeInterLogits", "", "pae_inter_logits/weights"); }
  T(".plddtLogits", "", "plddt_logits/weights");
  if (has("experimentally_resolved_logits/weights")) T(".experimentallyResolvedLogits", "", "experimentally_resolved_logits/weights");
}

inline void structuralExpanderWeights(Walk& w, const std::string& p) {
  std::string& key = w.keyBuf_;
  const auto& role = w.dims(STRUCTURAL_EXPANDER + "/single_input_role_embedding");
  if (role.size() < 2) throw std::runtime_error(STRUCTURAL_EXPANDER + "/single_input_role_embedding has rank < 2");
  w.numInt2(p, ".roles", role[0]); w.numInt2(p, ".singleInputChannels", role[1]);
  w.numInt2(p, ".singleChannels", w.dim(STRUCTURAL_EXPANDER + "/single_role_embedding", 1));
  w.numInt2(p, ".pairChannels", w.dim(STRUCTURAL_EXPANDER + "/same_parent_embedding", 1));
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 17> kExp = {{
      {"singleInputRoleEmbedding", "single_input_role_embedding"}, {"singleRoleEmbedding", "single_role_embedding"},
      {"singleSplitNormScale", "single_split_norm/scale"}, {"singleSplitNormOffset", "single_split_norm/offset"},
      {"singleSplit1", "single_split_1/weights"}, {"singleSplit2", "single_split_2/weights"}, {"pairBlockProj", "pair_block_proj"},
      {"sameParentEmbedding", "same_parent_embedding"}, {"sameResidueTwinEmbedding", "same_residue_twin_embedding"},
      {"prevBbChainEmbedding", "prev_bb_chain_embedding"}, {"nextBbChainEmbedding", "next_bb_chain_embedding"},
      {"rolePairTypeEmbedding", "role_pair_type_embedding"}, {"attnBiasSameParent", "attn_bias_same_parent"},
      {"attnBiasSameResidueTwin", "attn_bias_same_residue_twin"}, {"attnBiasPrevBbChain", "attn_bias_prev_bb_chain"},
      {"attnBiasNextBbChain", "attn_bias_next_bb_chain"}, {"attnBiasRolePairType", "attn_bias_role_pair_type"},
  }};
  for (const auto& [path, name] : kExp) {
    key.assign(STRUCTURAL_EXPANDER); key.push_back('/'); key.append(name);
    w.whole3(p, ".", path, key);
  }
}

inline void openddeConfidenceWeights(Walk& w, const std::string& p) {
  std::string& key = w.keyBuf_;
  const auto& dd = w.dims(CONFIDENCE + "/linear_no_bias_d/weights");
  const auto& pl = w.dims(CONFIDENCE + "/plddt_weight");
  if (dd.size() < 2 || pl.size() < 3) throw std::runtime_error("opendde confidence weight has insufficient rank");
  w.numInt2(p, ".pairChannels", dd[1]); w.numInt2(p, ".singleChannels", pl[1]);
  w.numInt2(p, ".singleInputChannels", w.dim(CONFIDENCE + "/linear_no_bias_s1/weights", 0));
  w.numInt2(p, ".distanceBins", dd[0]); w.numInt2(p, ".paeBins", w.dim(CONFIDENCE + "/linear_no_bias_pae/weights", 1));
  w.numInt2(p, ".pdeBins", w.dim(CONFIDENCE + "/linear_no_bias_pde/weights", 1)); w.numInt2(p, ".plddtBins", pl[2]);
  w.numInt2(p, ".resolvedBins", w.dim(CONFIDENCE + "/resolved_weight", 2)); w.numInt2(p, ".denseSlots", pl[0]);
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 18> kDde = {{
      {"inputStrunkLnScale", "input_strunk_ln/scale"}, {"inputStrunkLnOffset", "input_strunk_ln/offset"},
      {"s1", "linear_no_bias_s1/weights"}, {"s2", "linear_no_bias_s2/weights"}, {"distance", "linear_no_bias_d/weights"},
      {"distanceRaw", "linear_no_bias_d_wo_onehot/weights"}, {"paeLnScale", "pae_ln/scale"}, {"paeLnOffset", "pae_ln/offset"},
      {"pae", "linear_no_bias_pae/weights"}, {"pdeLnScale", "pde_ln/scale"}, {"pdeLnOffset", "pde_ln/offset"},
      {"pde", "linear_no_bias_pde/weights"}, {"plddtLnScale", "plddt_ln/scale"}, {"plddtLnOffset", "plddt_ln/offset"},
      {"plddtWeight", "plddt_weight"}, {"resolvedLnScale", "resolved_ln/scale"}, {"resolvedLnOffset", "resolved_ln/offset"},
      {"resolvedWeight", "resolved_weight"},
  }};
  for (const auto& [path, name] : kDde) {
    key.assign(CONFIDENCE); key.push_back('/'); key.append(name);
    w.whole3(p, ".", path, key);
  }
  std::string bp; bp.reserve(p.size() + 16); bp.assign(p); bp.append(".blocks.");
  const size_t bpBase = bp.size();
  const PairformerStackCache ddc = buildPairformerStackCache(w, OPENDDE_CONFIDENCE_STACK);
  for (int i = 0; i < 4; ++i) {
    bp.resize(bpBase); appendLL(bp, i);
    emitPairformerBlockWeights(w, bp, i, OPENDDE_CONFIDENCE_STACK, ddc);
  }
}

// ---------------------------------------------------------------- diffusion-weights.js
inline std::string stackName(bool perBlock) { return perBlock ? "__layer_stack_no_per_layer" : "__layer_stack_with_per_layer"; }
inline std::string txStackFor(bool perBlock) { std::string n = stackName(perBlock); return TX + "/" + n + "/" + n + "/transformer"; }

// atomPairNorm: an atom stack's pair LayerNorm and its logits projection - once for the stack, or once a block
// (folded into each block's projection, the scales then ones) - and the fields it fills, in the encoder's order
struct PairNorm { bool perBlock; std::string scaleName, projName; long long C = 0, H = 0, blocks = 3; };
inline PairNorm atomPairNorm(const Walk& w, const std::string& stackRoot, bool perBlock) {
  PairNorm n{perBlock, stackRoot + "/pair_input_layer_norm/scale", stackRoot + "/pair_logits_projection/weights"};
  if (perBlock) {
    n.C = w.dims(n.scaleName).back();
    const long long b0 = w.dims(n.projName)[0];
    if (n.C <= 0 || b0 <= 0) throw std::runtime_error("invalid atomPairNorm dimensions");
    n.H = w.size(n.projName) / b0 / n.C;
  }
  return n;
}
inline void pairNormScale0(Walk& w, const std::string& p, const PairNorm& n) {          // scale[0]
  if (n.perBlock) w.ones(p, n.C); else w.whole(p, n.scaleName);
}
inline void pairNormProjection(Walk& w, const std::string& p, const PairNorm& n) {     // packedProjection ?? projection[0]
  if (n.perBlock) w.fold3(p, n.C, n.blocks, n.H, n.scaleName, 0, n.projName, 0); else w.whole(p, n.projName);
}
inline void pairNormScales(Walk& w, const std::string& p, const PairNorm& n) {
  std::string q; q.reserve(p.size() + 12); q.assign(p); q.push_back('.');
  const size_t base = q.size();
  for (int b = 0; b < n.blocks; ++b) {
    q.resize(base); appendLL(q, b);
    if (n.perBlock) w.ones(q, n.C); else w.whole(q, n.scaleName);
  }
}
inline void pairNormProjections(Walk& w, const std::string& p, const PairNorm& n) {
  const long long ch = n.perBlock ? mulChecked(n.C, n.H, n.projName) : 0;
  std::string q; q.reserve(p.size() + 12); q.assign(p); q.push_back('.');
  const size_t base = q.size();
  for (long long b = 0; b < n.blocks; ++b) {
    q.resize(base); appendLL(q, b);
    if (n.perBlock) w.fold2(q, n.C, n.H, n.scaleName, mulChecked(b, n.C, n.scaleName), n.projName, mulChecked(b, ch, n.projName)); else w.whole(q, n.projName);
  }
}

inline void atomBlockWith(Walk& w, const std::string& p, const std::string& root, long long index, const Dialect& d) {
  const bool chai = d.is("chaiAtomStack");
  std::string& key = w.keyBuf_;
  const size_t rootLen = root.size();
  auto at = [&](std::string_view path, std::string_view leaf) {
    key.assign(root.data(), rootLen); key.append(leaf);
    w.stacked3(p, ".", path, key, index);
  };
  auto maybe = [&](std::string_view path, std::string_view leaf) {
    key.assign(root.data(), rootLen); key.append(leaf);
    w.stackedIfPresent3(p, ".", path, key, index);
  };
  auto opt = [&](std::string_view path, std::string_view leaf) { if (chai) maybe(path, leaf); else at(path, leaf); };
  opt("qSingleCondLayerNormScale", "qsingle_cond_layer_norm/scale"); at("qSingleCondScaleWeights", "qsingle_cond_scale/weights");
  opt("qSingleCondScaleBias", "qsingle_cond_scale/bias"); at("qSingleCondBias", "qsingle_cond_bias/weights");
  opt("kSingleCondLayerNormScale", "ksingle_cond_layer_norm/scale"); at("kSingleCondScaleWeights", "ksingle_cond_scale/weights");
  opt("kSingleCondScaleBias", "ksingle_cond_scale/bias"); at("kSingleCondBias", "ksingle_cond_bias/weights");
  // helico: the adaptive LayerNorm's shift bias (its norm_s carries a bias whose shift half folds nowhere else)
  maybe("qSingleCondShift", "qsingle_cond_bias/bias"); maybe("kSingleCondShift", "ksingle_cond_bias/bias");
  maybe("ffwSingleCondShift", "ffw_single_cond_bias/bias");
  at("qProjection", "q_projection/weights"); at("qBias", "q_projection/bias"); at("kProjection", "k_projection/weights");
  at("vProjection", "v_projection/weights");
  if (chai) {
    key.assign(root.data(), rootLen); key.append("q_projection/weights");
    const auto& q = w.dims(key);
    long long n = 1;
    for (size_t k = 1; k < q.size(); ++k) n = mulCheckedSv(n, q[k], key);
    w.zeros2(p, ".gatingQuery", n);
  } else at("gatingQuery", "gating_query/weights");
  maybe("queryLayerNormScale", "query_layer_norm/scale"); maybe("queryLayerNormOffset", "query_layer_norm/offset");
  maybe("keyLayerNormScale", "key_layer_norm/scale"); maybe("keyLayerNormOffset", "key_layer_norm/offset");
  opt("Transition2", "transition2/weights"); at("AdaptiveZeroCondWeights", "adaptive_zero_cond/weights");
  at("AdaptiveZeroCondBias", "adaptive_zero_cond/bias");
  opt("ffwSingleCondLayerNormScale", "ffw_single_cond_layer_norm/scale"); at("ffwSingleCondScaleWeights", "ffw_single_cond_scale/weights");
  opt("ffwSingleCondScaleBias", "ffw_single_cond_scale/bias"); at("ffwSingleCondBias", "ffw_single_cond_bias/weights");
  at("ffwTransition1", "ffw_transition1/weights"); maybe("ffwAToB", "ffw_a_to_b/weights"); at("ffwTransition2", "ffw_transition2/weights");
  at("ffwAdaptiveZeroCondWeights", "ffw_adaptive_zero_cond/weights"); at("ffwAdaptiveZeroCondBias", "ffw_adaptive_zero_cond/bias");
  // atomBlockDialect, then chaiAtomStack (an undefined flag writes nothing)
  static constexpr std::array<std::string_view, 5> kFlags = {
      "chainedAtomLayerNorm", "keyMaskedAtomAttention", "maskAtomActPerBlock", "diffusionNoResidual", "chaiAtomStack"};
  for (std::string_view k : kFlags) {
    const std::string_view v = d.valueView(k);
    if (v == "true" || v == "false") w.flag3(p, ".", k, v == "true");
    else if (!v.empty() && v != "null") throw std::runtime_error("an atom block's flag " + std::string(k) + " is " + std::string(v));
    else if (k != "chaiAtomStack") throw std::runtime_error("an atom block's dialect flags have no defaults");
  }
}

inline void constantAtomBias(Walk& w, const std::string& p, const std::string& a, const std::string& b) {
  const Walk::Slot* sa = w.findShapedSlot(a);
  const Walk::Slot* sb = w.findShapedSlot(b);
  if (sa && sb) throw std::runtime_error("this bundle carries " + a + " and " + b + "; they are the same term and a checkpoint with both is a converter bug, not a sum");
  if (sa) w.wholeSlot(p, {}, {}, a, sa);
  else if (sb) w.wholeSlot(p, {}, {}, b, sb);
}

inline void conditioningWeights(Walk& w, const std::string& p, const Dialect& d, bool stockAf3) {
  std::string& key = w.keyBuf_;
  auto T = [&](std::string_view mid, std::string_view leaf, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.whole3(p, mid, leaf, key);
  };
  auto O = [&](std::string_view path, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.wholeIfPresent2(p, path, key);
  };
  if (!d.defined("splitPairConditioning")) throw std::runtime_error("dialect.splitPairConditioning has no default");
  const bool splitPair = d.is("splitPairConditioning");
  const bool hasSplit = w.has(HEAD + "/z_trunk_projection/weights");
  if (hasSplit != splitPair) throw std::runtime_error(std::string("this bundle ") + (hasSplit ? "carries" : "does not carry") + " z_trunk_projection and its dialect says otherwise");
  if (!d.defined("projectedRelpos"))
    throw std::runtime_error("dialect.projectedRelpos has no default: AF3 concatenates the RAW 139 relative-position features and protenix2 projects them to the pair width first");
  const bool projectedRelpos = d.is("projectedRelpos");
  const bool hasRelpe = w.has(HEAD + "/relpe_projection/weights");
  if (hasRelpe != (splitPair || projectedRelpos))
    throw std::runtime_error(std::string("this bundle ") + (hasRelpe ? "carries" : "does not carry") + " relpe_projection and its dialect says otherwise");
  const bool chaiCond = d.is("chaiDiffusionConditioning");
  const auto& pci = w.dims(HEAD + "/pair_cond_initial_projection/weights");
  const auto& sa = w.dims("diffuser/evoformer/single_activations/weights");
  if (pci.size() < 2 || sa.size() < 2) throw std::runtime_error("conditioning weight has rank < 2");
  w.numInt2(p, ".pairChannels", pci[1]);
  w.numInt2(p, ".seqChannels", w.dim(HEAD + "/single_cond_initial_projection/weights", 1));
  w.numInt2(p, ".trunkSingleChannels", sa[1]); w.numInt2(p, ".targetFeatWidth", sa[0]); w.numInt2(p, ".relativeWidth", 139);
  if (chaiCond) {
    if ((pci[0] & 1LL) == 0) w.numInt2(p, ".trunkPairChannels", pci[0] / 2);
    else w.num2(p, ".trunkPairChannels", pci[0] / 2.0);
  } else if (splitPair) {
    w.numInt2(p, ".trunkPairChannels", w.dim(HEAD + "/z_trunk_projection/weights", 0));
  } else if (projectedRelpos) {
    w.numInt2(p, ".trunkPairChannels", pci[0] - w.dim(HEAD + "/relpe_projection/weights", 1));
  } else {
    w.numInt2(p, ".trunkPairChannels", pci[0] - 139);
  }
  T(".pairCondInitialNormScale", "", "pair_cond_initial_norm/scale"); O(".pairCondInitialNormOffset", "pair_cond_initial_norm/offset");
  T(".pairCondInitialProjection", "", "pair_cond_initial_projection/weights");
  if (splitPair) {
    T(".zTrunkNormScale", "", "z_trunk_norm/scale"); O(".zTrunkNormOffset", "z_trunk_norm/offset");
    T(".zTrunkProjection", "", "z_trunk_projection/weights"); T(".relpeProjection", "", "relpe_projection/weights");
  } else if (projectedRelpos) T(".relpeProjection", "", "relpe_projection/weights");
  auto transition = [&](std::string_view q, std::string_view prefix) {
    key.assign(HEAD); key.push_back('/'); key.append(prefix); key.append("ffw_layer_norm/scale");
    w.whole3(p, q, ".ffwLayerNormScale", key);
    key.assign(HEAD); key.push_back('/'); key.append(prefix); key.append("ffw_layer_norm/offset");
    w.whole3(p, q, ".ffwLayerNormOffset", key);
    key.assign(HEAD); key.push_back('/'); key.append(prefix); key.append("ffw_transition1/weights");
    w.whole3(p, q, ".ffwTransition1", key);
    key.assign(HEAD); key.push_back('/'); key.append(prefix); key.append("ffw_transition2/weights");
    w.whole3(p, q, ".ffwTransition2", key);
  };
  transition(".pairTransitions.0", "pair_transition_0"); transition(".pairTransitions.1", "pair_transition_1");
  if (chaiCond) {
    T(".pairCondFinalNormScale", "", "pair_cond_final_norm/scale"); T(".pairCondFinalNormOffset", "", "pair_cond_final_norm/offset");
    T(".singleCondFinalNormScale", "", "single_cond_final_norm/scale"); T(".singleCondFinalNormOffset", "", "single_cond_final_norm/offset");
    w.whole2(p, ".structurePairWeights", "diffuser/chai1_structure_token_pair/weights");
    w.whole2(p, ".structurePairBias", "diffuser/chai1_structure_token_pair/bias");
    w.whole2(p, ".structureBondWeights", "diffuser/chai1_structure_bond/weights");
  }
  T(".singleCondInitialNormScale", "", "single_cond_initial_norm/scale"); O(".singleCondInitialNormOffset", "single_cond_initial_norm/offset");
  T(".singleCondInitialProjection", "", "single_cond_initial_projection/weights");
  O(".singleCondInitialProjectionBias", "single_cond_initial_projection/bias");
  transition(".singleTransitions.0", "single_transition_0"); transition(".singleTransitions.1", "single_transition_1");
  if (stockAf3) {
    w.raw4("c ", p, ".fourierWeight ", AF3_FOURIER_WEIGHT);
    w.raw4("c ", p, ".fourierBias ", AF3_FOURIER_BIAS);
  } else {
    T(".fourierWeight", "", "fourier_embedding_weight"); T(".fourierBias", "", "fourier_embedding_bias");
  }
  T(".noiseEmbeddingInitialNormScale", "", "noise_embedding_initial_norm/scale");
  O(".noiseEmbeddingInitialNormOffset", "noise_embedding_initial_norm/offset");
  T(".noiseEmbeddingInitialProjection", "", "noise_embedding_initial_projection/weights");
}

inline void diffusionWeights(Walk& w, const std::string& p, const Dialect& d, bool stockAf3) {
  std::string& key = w.keyBuf_;
  auto T = [&](std::string_view path, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.whole2(p, path, key);
  };
  auto O = [&](std::string_view path, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.wholeIfPresent2(p, path, key);
  };
  if (!d.defined("perBlockPairLayerNorm"))
    throw std::runtime_error("dialect.perBlockPairLayerNorm has no default: AF3 normalises the token transformer's pair conditioning once for the stack, OpenDDE once per block");
  const bool perBlockPair = d.is("perBlockPairLayerNorm");
  const std::string sn = stackName(perBlockPair);
  if (!d.defined("perBlockAtomPairLayerNorm")) throw std::runtime_error("dialect.perBlockAtomPairLayerNorm has no default");
  const bool atomPerBlock = d.is("perBlockAtomPairLayerNorm");
  const std::string atomStack = atomPerBlock ? "/__layer_stack_no_per_layer" : "";
  PairNorm enc = atomPairNorm(w, ENCODER + atomStack, atomPerBlock), dec = atomPairNorm(w, DECODER + atomStack, atomPerBlock);
  const std::string projectionName = perBlockPair ? TX + "/" + sn + "/" + sn + "/pair_logits_projection/weights" : TX + "/" + sn + "/pair_logits_projection/weights";
  const auto& projShape = w.dims(projectionName);
  if (projShape.size() < static_cast<size_t>(perBlockPair ? 4 : 2) || projShape[0] <= 0)
    throw std::runtime_error(projectionName + " has invalid shape for diffusion pair projection");
  const long long superBlocks = projShape[0], projectionStride = w.size(projectionName) / superBlocks;
  if (superBlocks > (LLONG_MAX - 3) / 4)
    throw std::runtime_error(projectionName + ": superBlocks overflow");
  const bool chai = d.is("chaiAtomStack");
  const std::string tx = txStackFor(perBlockPair);
  const size_t txLen = tx.size();
  // txShape
  const auto& q = w.dims(tx + "q_projection/weights");
  if (q.size() != 5) throw std::runtime_error("the token transformer's q_projection is rank " + std::to_string(q.size()) + ", not 5");
  const long long channels = q[2], heads = q[3], dimension = q[4];
  if (channels <= 0 || heads <= 0 || dimension <= 0 || mulCheckedSv(heads, dimension, "q_projection") != channels)
    throw std::runtime_error("the token transformer's heads do not make its channels");
  const long long hidden = w.dims(tx + "ffw_transition1/weights").back();
  const long long twoChannels = mulCheckedSv(channels, 2, "q_projection");
  if (hidden % twoChannels != 0) throw std::runtime_error("the token transformer's transition hidden is not a whole SwiGLU factor");
  const long long seqChannels = w.dim(HEAD + "/single_cond_initial_projection/weights", 1);
  w.numInt2(p, ".seqChannels", seqChannels); w.numInt2(p, ".perTokenChannels", 768);
  if (!chai) T(".singleCondEmbeddingNormScale", "single_cond_embedding_norm/scale");
  O(".singleCondEmbeddingNormOffset", "single_cond_embedding_norm/offset");
  T(".singleCondEmbeddingProjection", "single_cond_embedding_projection/weights");
  T(".outputNormScale", "output_norm/scale"); O(".outputNormOffset", "output_norm/offset");
  conditioningWeights(w, p + ".conditioning", d, stockAf3);
  const std::string t = p + ".transformer";
  w.numInt2(t, ".channels", channels); w.numInt2(t, ".heads", heads); w.numInt2(t, ".dimension", dimension);
  w.numInt2(t, ".blocksPerSuperBlock", q[1]); w.numInt2(t, ".transitionFactor", hidden / twoChannels);
  w.numInt2(t, ".condChannels", seqChannels);
  w.numInt2(t, ".pairChannels", perBlockPair ? w.dim(projectionName, 2) : w.dim(projectionName, 1));
  w.flag2(t, ".pairNormPerBlock", perBlockPair);
  w.flag2(t, ".noResidual", d.is("diffusionNoResidual"));
  w.flag2(t, ".chaiAdaLn", chai);
  const std::string scaleName = TX + "/" + sn + "/" + sn + "/pair_input_layer_norm/scale";
  const long long foldChannels = perBlockPair ? w.dim(scaleName, 2) : 0;
  if (perBlockPair) w.ones2(t, ".pairInputLayerNormScale", foldChannels);
  else w.whole2(t, ".pairInputLayerNormScale", TX + "/pair_input_layer_norm/scale");
  long long chaiGatingN = 1;
  if (chai) for (size_t k = 2; k < q.size(); ++k) chaiGatingN = mulCheckedSv(chaiGatingN, q[k], tx + "q_projection/weights");
  const long long foldB = perBlockPair ? w.dim(scaleName, 1) : 0;
  const long long foldBC = perBlockPair ? mulCheckedSv(foldB, foldChannels, scaleName) : 0;
  const long long foldH = perBlockPair ? projShape[3] : 0;
  const long long foldBCH = perBlockPair ? mulCheckedSv(foldBC, foldH, projectionName) : 0;
  std::string g; g.reserve(t.size() + 24); g.assign(t); g.append(".superBlocks.");
  const size_t gBase = g.size();
  std::string bp; bp.reserve(t.size() + 40);
  static constexpr std::string_view kTxLeaves[27] = {
      "single_cond_layer_norm/scale", "single_cond_scale/weights", "single_cond_scale/bias",
      "single_cond_bias/weights", "single_cond_bias/bias", "ffw_single_cond_bias/bias",
      "q_projection/weights", "q_projection/bias", "k_projection/weights", "v_projection/weights",
      "gating_query/weights", "query_layer_norm/scale", "query_layer_norm/offset",
      "key_layer_norm/scale", "key_layer_norm/offset", "transition2/weights",
      "adaptive_zero_cond/weights", "adaptive_zero_cond/bias", "ffw_single_cond_layer_norm/scale",
      "ffw_single_cond_scale/weights", "ffw_single_cond_scale/bias", "ffw_single_cond_bias/weights",
      "ffw_transition1/weights", "ffw_a_to_b/weights", "ffw_transition2/weights",
      "ffw_adaptive_zero_cond/weights", "ffw_adaptive_zero_cond/bias"};
  Walk::CachedSlot txSlots[27];
  for (int i = 0; i < 27; ++i) {
    key.assign(tx.data(), txLen); key.append(kTxLeaves[i]);
    txSlots[i] = w.cacheSlot(key, 2);
  }
  for (long long s = 0; s < superBlocks; ++s) {
    g.resize(gBase); appendLL(g, s);
    if (perBlockPair) {
      w.fold3(g + ".pairLogitsProjection", foldChannels, foldB, foldH, scaleName, mulCheckedSv(s, foldBC, scaleName),
              projectionName, mulCheckedSv(s, foldBCH, projectionName));
    } else {
      w.sliceLine(g, ".pairLogitsProjection", projectionName, mulCheckedSv(s, projectionStride, projectionName), projectionStride);
    }
    bp.assign(g); bp.append(".blocks.");
    const size_t bpBase = bp.size();
    for (int inner = 0; inner < 4; ++inner) {
      bp.resize(bpBase); appendLL(bp, inner);
      const long long index = s * 4 + inner;
      auto at = [&](std::string_view path, int slotIdx) {
        w.stackedFast(bp, ".", path, txSlots[slotIdx], tx, 0, kTxLeaves[slotIdx], index, 2);
      };
      auto maybeTx = [&](std::string_view path, int slotIdx) {
        if (txSlots[slotIdx].slot && txSlots[slotIdx].slot->dims)
          w.stackedFast(bp, ".", path, txSlots[slotIdx], tx, 0, kTxLeaves[slotIdx], index, 2);
      };
      auto opt = [&](std::string_view path, int slotIdx) { if (chai) maybeTx(path, slotIdx); else at(path, slotIdx); };
      opt("SingleCondLayerNormScale", 0); at("SingleCondScaleWeights", 1);
      opt("SingleCondScaleBias", 2); at("SingleCondBias", 3);
      maybeTx("SingleCondShift", 4); maybeTx("ffwSingleCondShift", 5);   // (helico)
      at("qProjection", 6); at("qBias", 7); at("kProjection", 8); at("vProjection", 9);
      if (chai) w.zeros2(bp, ".gatingQuery", chaiGatingN);
      else at("gatingQuery", 10);
      maybeTx("queryLayerNormScale", 11); maybeTx("queryLayerNormOffset", 12);
      maybeTx("keyLayerNormScale", 13); maybeTx("keyLayerNormOffset", 14);
      at("Transition2", 15); at("AdaptiveZeroCondWeights", 16); at("AdaptiveZeroCondBias", 17);
      opt("ffwSingleCondLayerNormScale", 18); at("ffwSingleCondScaleWeights", 19);
      opt("ffwSingleCondScaleBias", 20); at("ffwSingleCondBias", 21);
      at("ffwTransition1", 22); maybeTx("ffwAToB", 23); at("ffwTransition2", 24);
      at("ffwAdaptiveZeroCondWeights", 25); at("ffwAdaptiveZeroCondBias", 26);
    }
  }
  const std::string e = p + ".encoder";
  w.numInt2(e, ".channels", 128); w.numInt2(e, ".pairChannels", 16); w.numInt2(e, ".heads", 4); w.numInt2(e, ".dimension", 32);
  w.numInt2(e, ".perTokenChannels", 768);
  // (the trunk's widths, off the tensors: OpenDDE-v2's single is 512 where AF3's and v1's are 384)
  w.numInt2(e, ".trunkSingleChannels", w.dims(HEAD + "/diffusion_lnorm_trunk_single_cond/scale")[0]);
  w.numInt2(e, ".trunkPairChannels", w.dims(HEAD + "/diffusion_embed_trunk_pair_cond/weights")[0]);
  auto TE = [&](std::string_view path, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.whole2(e, path, key);
  };
  // (AlphaFold 3's blob carries a `_1` copy of these four, which is what its graph binds - colabfold-jax
  // ATOM_PAIR_COND_SPLIT; a blob without one binds the unsuffixed name)
  auto TEone = [&](std::string_view path, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name); key.append("_1/weights");
    if (const Walk::Slot* sl = w.findShapedSlot(key)) {
      w.wholeSlot(e, path, {}, key, sl);
    } else {
      key.resize(HEAD.size() + 1 + name.size()); key.append("/weights");
      w.whole2(e, path, key);
    }
  };
  TEone(".singleToPairCondRow", "diffusion_single_to_pair_cond_row");
  TEone(".singleToPairCondCol", "diffusion_single_to_pair_cond_col");
  if (!chai) {
    TEone(".embedPairOffsets", "diffusion_embed_pair_offsets"); TEone(".embedPairDistances", "diffusion_embed_pair_distances");
    TE(".embedPairOffsetsValid", "diffusion_embed_pair_offsets_valid/weights");
  } else {
    TE(".embedAtomPairFeat", "diffusion_embed_atom_pair_feat/weights"); TE(".embedAtomPairFeatBias", "diffusion_embed_atom_pair_feat/bias");
  }
  TE(".pairMlp1", "diffusion_pair_mlp_1/weights"); TE(".pairMlp2", "diffusion_pair_mlp_2/weights");
  if (!chai) TE(".pairMlp3", "diffusion_pair_mlp_3/weights");
  pairNormScale0(w, e + ".pairInputLayerNormScale", enc); pairNormProjection(w, e + ".pairLogitsProjection", enc);
  pairNormScales(w, e + ".pairInputLayerNormScales", enc); pairNormProjections(w, e + ".pairLogitsProjections", enc);
  w.flag2(e, ".pairNormPerBlock", enc.perBlock);
  TE(".lnormTrunkSingleCondScale", "diffusion_lnorm_trunk_single_cond/scale");
  w.wholeIfPresent2(e, ".lnormTrunkSingleCondOffset", HEAD + "/diffusion_lnorm_trunk_single_cond/offset");
  TE(".embedTrunkSingleCond", "diffusion_embed_trunk_single_cond/weights");
  TE(".lnormTrunkPairCondScale", "diffusion_lnorm_trunk_pair_cond/scale");
  w.wholeIfPresent2(e, ".lnormTrunkPairCondOffset", HEAD + "/diffusion_lnorm_trunk_pair_cond/offset");
  TE(".embedTrunkPairCond", "diffusion_embed_trunk_pair_cond/weights");
  TE(".atomPositionsToFeatures", "diffusion_atom_positions_to_features/weights");
  w.wholeIfPresent2(e, ".atomChiralToFeatures", HEAD + "/diffusion_atom_chiral_to_features/weights");
  TE(".projectAtomFeaturesForAggr", "diffusion_project_atom_features_for_aggr/weights");
  const std::string encStack = ENCODER + "/" + stackName(atomPerBlock) + "/diffusion_atom_transformer_encoder";
  for (int b = 0; b < 3; ++b) atomBlockWith(w, e + ".blocks." + std::to_string(b), encStack, b, d);
  const std::string c = p + ".decoder";
  w.numInt2(c, ".channels", 128); w.numInt2(c, ".pairChannels", 16); w.numInt2(c, ".heads", 4); w.numInt2(c, ".dimension", 32);
  w.numInt2(c, ".perTokenChannels", 768);
  pairNormScale0(w, c + ".pairInputLayerNormScale", dec); pairNormProjection(w, c + ".pairLogitsProjection", dec);
  pairNormScales(w, c + ".pairInputLayerNormScales", dec); pairNormProjections(w, c + ".pairLogitsProjections", dec);
  w.flag2(c, ".pairNormPerBlock", dec.perBlock);
  auto TD = [&](std::string_view path, std::string_view name) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.whole2(c, path, key);
  };
  TD(".projectTokenFeaturesForBroadcast", "diffusion_project_token_features_for_broadcast/weights");
  TD(".atomFeaturesLayerNormScale", "diffusion_atom_features_layer_norm/scale");
  w.wholeIfPresent2(c, ".atomFeaturesLayerNormOffset", HEAD + "/diffusion_atom_features_layer_norm/offset");
  TD(".atomFeaturesToPositionUpdate", "diffusion_atom_features_to_position_update/weights");
  if (chai) {
    TD(".postAtomCondLayerNormScale", "diffusion_post_atom_cond_layer_norm/scale");
    TD(".postAtomCondLayerNormOffset", "diffusion_post_atom_cond_layer_norm/offset");
  }
  const std::string decStack = DECODER + "/" + stackName(atomPerBlock) + "/diffusion_atom_transformer_decoder";
  for (int b = 0; b < 3; ++b) atomBlockWith(w, c + ".blocks." + std::to_string(b), decStack, b, d);
}

// HelixFold3's confidence head (colabfold-jax confidence_head._helixfold3_embed): an atom encoder of its own over the
// predicted structure (`confidence_*`, the diffusion encoder's shape, its trunk terms the RAW trunk single and pair),
// LN([token act | target_feat]) into the pair through two biased projections, a 45-bin CENTRE-atom distogram, the
// pairformer, biased PDE/PAE heads, and pLDDT and resolved PER ATOM off an atom decoder of its own
inline void hf3ConfidenceWeights(Walk& w, const std::string& p, const Dialect& d) {
  std::string& key = w.keyBuf_;
  auto T = [&](std::string_view mid, std::string_view leaf, std::string_view name) {
    key.assign(CONFIDENCE); key.push_back('/'); key.append(name);
    w.whole3(p, mid, leaf, key);
  };
  const std::string tfName = CONFIDENCE + "/left_target_feat_project/weights";
  const long long C = w.dim(tfName, 1), Cs = w.dim(CONFIDENCE + "/hf3_single_ln/scale", 0);
  const long long stackBlocks = w.dim(CONFIDENCE_STACK + "/single_attention_q_projection/bias", 0);
  w.numInt2(p, ".pairChannels", C); w.numInt2(p, ".singleChannels", Cs); w.numInt2(p, ".targetFeatWidth", w.dim(tfName, 0) - Cs);
  w.flag2(p, ".hf3", true);
  w.numInt2(p, ".maxErrorBin", 32);      // PAE / PDE bin edges linspace(0, 32, 63) (colabfold-jax HELIXFOLD3_SETTINGS)
  std::string bp; bp.reserve(p.size() + 20); bp.assign(p); bp.append(".blocks.");
  const size_t bpBase = bp.size();
  if (stackBlocks > 0) {
    const PairformerStackCache hfc = buildPairformerStackCache(w, CONFIDENCE_STACK);
    for (long long i = 0; i < stackBlocks; ++i) {
      bp.resize(bpBase); appendLL(bp, i);
      emitPairformerBlockWeights(w, bp, i, CONFIDENCE_STACK, hfc);
    }
  }
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 22> kHf3 = {{
      {"hf3SingleNormScale", "hf3_single_norm/scale"}, {"hf3SingleNormOffset", "hf3_single_norm/offset"},
      {"leftTargetFeatProject", "left_target_feat_project/weights"}, {"leftTargetFeatProjectBias", "left_target_feat_project/bias"},
      {"rightTargetFeatProject", "right_target_feat_project/weights"}, {"rightTargetFeatProjectBias", "right_target_feat_project/bias"},
      {"distogramFeatProject", "distogram_feat_project/weights"}, {"distogramFeatProjectBias", "distogram_feat_project/bias"},
      {"logitsLnScale", "logits_ln/scale"}, {"logitsLnOffset", "logits_ln/offset"},
      {"paeLogitsLnScale", "pae_logits_ln/scale"}, {"paeLogitsLnOffset", "pae_logits_ln/offset"},
      {"leftHalfDistanceLogits", "left_half_distance_logits/weights"}, {"leftHalfDistanceLogitsBias", "left_half_distance_logits/bias"},
      {"paeLogits", "pae_logits/weights"}, {"paeLogitsBias", "pae_logits/bias"},
      {"hf3SingleLnScale", "hf3_single_ln/scale"}, {"hf3SingleLnOffset", "hf3_single_ln/offset"},
      {"hf3PlddtLogits", "hf3_plddt_logits/weights"}, {"hf3PlddtLogitsBias", "hf3_plddt_logits/bias"},
      {"hf3ResolvedLogits", "hf3_resolved_logits/weights"}, {"hf3ResolvedLogitsBias", "hf3_resolved_logits/bias"},
  }};
  for (const auto& [path, name] : kHf3) T(".", path, name);
  // the encoder (the diffusion encoder's names, `confidence_` for `diffusion_`; its per-token width the trunk single's)
  const std::string R = CONFIDENCE + "/confidence_";
  const std::string e = p + ".encoder";
  w.numInt2(e, ".channels", 128); w.numInt2(e, ".pairChannels", 16); w.numInt2(e, ".heads", 4); w.numInt2(e, ".dimension", 32);
  w.numInt2(e, ".perTokenChannels", w.dim(R + "project_atom_features_for_aggr/weights", 1));
  w.numInt2(e, ".trunkSingleChannels", w.dim(R + "lnorm_trunk_single_cond/scale", 0));
  w.numInt2(e, ".trunkPairChannels", w.dim(R + "embed_trunk_pair_cond/weights", 0));
  auto TE = [&](std::string_view path, std::string_view name) {
    key.assign(R); key.append(name);
    w.whole2(e, path, key);
  };
  TE(".singleToPairCondRow", "single_to_pair_cond_row/weights"); TE(".singleToPairCondCol", "single_to_pair_cond_col/weights");
  TE(".embedPairOffsets", "embed_pair_offsets/weights"); TE(".embedPairDistances", "embed_pair_distances/weights");
  TE(".embedPairOffsetsValid", "embed_pair_offsets_valid/weights");
  TE(".pairMlp1", "pair_mlp_1/weights"); TE(".pairMlp2", "pair_mlp_2/weights"); TE(".pairMlp3", "pair_mlp_3/weights");
  TE(".lnormTrunkSingleCondScale", "lnorm_trunk_single_cond/scale");
  w.wholeIfPresent2(e, ".lnormTrunkSingleCondOffset", R + "lnorm_trunk_single_cond/offset");
  TE(".embedTrunkSingleCond", "embed_trunk_single_cond/weights");
  TE(".lnormTrunkPairCondScale", "lnorm_trunk_pair_cond/scale");
  w.wholeIfPresent2(e, ".lnormTrunkPairCondOffset", R + "lnorm_trunk_pair_cond/offset");
  TE(".embedTrunkPairCond", "embed_trunk_pair_cond/weights");
  TE(".atomPositionsToFeatures", "atom_positions_to_features/weights");
  TE(".projectAtomFeaturesForAggr", "project_atom_features_for_aggr/weights");
  const std::string encRoot = CONFIDENCE + "/confidence_atom_transformer_encoder", decRoot = CONFIDENCE + "/confidence_atom_transformer_decoder";
  PairNorm enc = atomPairNorm(w, encRoot, false), dec = atomPairNorm(w, decRoot, false);
  pairNormScale0(w, e + ".pairInputLayerNormScale", enc); pairNormProjection(w, e + ".pairLogitsProjection", enc);
  pairNormScales(w, e + ".pairInputLayerNormScales", enc); pairNormProjections(w, e + ".pairLogitsProjections", enc);
  w.flag2(e, ".pairNormPerBlock", false);
  const std::string encStack = encRoot + "/__layer_stack_with_per_layer/confidence_atom_transformer_encoder";
  for (int b = 0; b < 3; ++b) atomBlockWith(w, e + ".blocks." + std::to_string(b), encStack, b, d);
  const std::string r = p + ".reference";
  w.numInt2(r, ".channels", 128);
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 5> kHf3Ref = {{
      {"embedRefPos", "embed_ref_pos/weights"}, {"embedRefMask", "embed_ref_mask/weights"},
      {"embedRefElement", "embed_ref_element/weights"}, {"embedRefCharge", "embed_ref_charge/weights"},
      {"embedRefAtomName", "embed_ref_atom_name/weights"},
  }};
  for (const auto& [path, name] : kHf3Ref) {
    key.assign(R); key.append(name);
    w.whole3(r, ".", path, key);
  }
  constantAtomBias(w, r + ".embedAtomFeaturesBias", R + "embed_atom_features_bias", R + "conformer_embedding_bias");
  const std::string c = p + ".decoder";
  w.numInt2(c, ".channels", 128); w.numInt2(c, ".pairChannels", 16); w.numInt2(c, ".heads", 4); w.numInt2(c, ".dimension", 32);
  w.numInt2(c, ".perTokenChannels", Cs);
  pairNormScale0(w, c + ".pairInputLayerNormScale", dec); pairNormProjection(w, c + ".pairLogitsProjection", dec);
  pairNormScales(w, c + ".pairInputLayerNormScales", dec); pairNormProjections(w, c + ".pairLogitsProjections", dec);
  w.flag2(c, ".pairNormPerBlock", false);
  w.whole2(c, ".projectTokenFeaturesForBroadcast", R + "project_token_features_for_broadcast/weights");
  w.whole2(c, ".atomFeaturesLayerNormScale", R + "atom_features_layer_norm/scale");
  w.wholeIfPresent2(c, ".atomFeaturesLayerNormOffset", R + "atom_features_layer_norm/offset");
  const std::string decStack = decRoot + "/__layer_stack_with_per_layer/confidence_atom_transformer_decoder";
  for (int b = 0; b < 3; ++b) atomBlockWith(w, c + ".blocks." + std::to_string(b), decStack, b, d);
}

inline void targetFeatureWeights(Walk& w, const std::string& p, const Dialect& d) {
  std::string& key = w.keyBuf_;
  const std::string root = "diffuser/evoformer_conditioning", encoder = root + "_atom_transformer_encoder";
  if (!d.defined("perBlockAtomPairLayerNorm"))
    throw std::runtime_error("dialect.perBlockAtomPairLayerNorm has no default: AF3 normalises the atom-pair conditioning once for the stack, OpenDDE once per block");
  const bool perBlockPair = d.is("perBlockAtomPairLayerNorm"), chai = d.is("chaiAtomStack");
  const std::string stack = encoder + "/" + stackName(perBlockPair) + "/evoformer_conditioning_atom_transformer_encoder";
  const std::string stackRoot = perBlockPair ? encoder + "/__layer_stack_no_per_layer" : encoder;
  auto W = [&](std::string_view path, std::string_view leaf) {
    key.assign(root); key.push_back('_'); key.append(leaf); key.append("/weights");
    w.whole2(p, path, key);
  };
  auto Wone = [&](std::string_view path, std::string_view leaf) {
    key.assign(root); key.push_back('_'); key.append(leaf); key.append("_1/weights");
    if (const Walk::Slot* sl = w.findShapedSlot(key)) {
      w.wholeSlot(p, path, {}, key, sl);
    } else {
      key.resize(root.size() + 1 + leaf.size()); key.append("/weights");
      w.whole2(p, path, key);
    }
  };
  PairNorm pn = atomPairNorm(w, stackRoot, perBlockPair);
  static constexpr std::string_view r = ".reference";
  w.numInt3(p, r, ".channels", 128);
  W(".reference.embedRefPos", "embed_ref_pos"); W(".reference.embedRefMask", "embed_ref_mask");
  W(".reference.embedRefElement", "embed_ref_element"); W(".reference.embedRefCharge", "embed_ref_charge");
  W(".reference.embedRefAtomName", "embed_ref_atom_name");
  constantAtomBias(w, p + ".reference.embedAtomFeaturesBias", root + "_embed_atom_features_bias", root + "_conformer_embedding_bias");
  const std::string e = p + ".encoder";
  w.numInt2(e, ".channels", 128); w.numInt2(e, ".pairChannels", 16); w.numInt2(e, ".heads", 4); w.numInt2(e, ".dimension", 32);
  w.numInt2(e, ".perTokenChannels", 384);
  Wone(".encoder.singleToPairCondRow", "single_to_pair_cond_row"); Wone(".encoder.singleToPairCondCol", "single_to_pair_cond_col");
  if (!chai) {
    Wone(".encoder.embedPairOffsets", "embed_pair_offsets"); Wone(".encoder.embedPairDistances", "embed_pair_distances");
    W(".encoder.embedPairOffsetsValid", "embed_pair_offsets_valid");
  } else {
    W(".encoder.embedAtomPairFeat", "embed_atom_pair_feat"); w.whole2(e, ".embedAtomPairFeatBias", root + "_embed_atom_pair_feat/bias");
  }
  W(".encoder.pairMlp1", "pair_mlp_1"); W(".encoder.pairMlp2", "pair_mlp_2");
  if (!chai) W(".encoder.pairMlp3", "pair_mlp_3");
  pairNormScale0(w, e + ".pairInputLayerNormScale", pn); pairNormProjection(w, e + ".pairLogitsProjection", pn);
  w.flag2(e, ".pairNormPerBlock", pn.perBlock);
  pairNormScales(w, e + ".pairInputLayerNormScales", pn); pairNormProjections(w, e + ".pairLogitsProjections", pn);
  W(".encoder.projectAtomFeaturesForAggr", "project_atom_features_for_aggr");
  for (int b = 0; b < 3; ++b) atomBlockWith(w, e + ".blocks." + std::to_string(b), stack, b, d);
  if (w.has("diffuser/boltz2_res_type_encoding/weights")) {
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 6> kBoltzSum = {{
        {"resType", "diffuser/boltz2_res_type_encoding/weights"},
        {"msaProfile", "diffuser/boltz2_msa_profile_encoding/weights"},
        {"molType", "diffuser/boltz2_mol_type_conditioning/weights"},
        {"cyclic", "diffuser/boltz2_cyclic_conditioning/weights"},
        {"method", "diffuser/boltz2_method_conditioning/weights"},
        {"modified", "diffuser/boltz2_modified_conditioning/weights"},
    }};
    for (const auto& [path, name] : kBoltzSum) w.whole3(e, ".targetFeatSum.", path, name);
    // Boltz's DN rows (the DNA unknown), where the blob carries them
    w.wholeIfPresent2(e, ".targetFeatSum.dnResType", "diffuser/boltz2_dn_res_type");
    w.wholeIfPresent2(e, ".targetFeatSum.dnMsaProfile", "diffuser/boltz2_dn_msa_profile");
  }
  if (d.is("chaiTokenEmbedding")) {
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 6> kChaiTok = {{
        {"tokenFeatureWeights", "diffuser/chai1_token_feature_embedding/weights"},
        {"tokenFeatureBias", "diffuser/chai1_token_feature_embedding/bias"},
        {"msaProfileWeights", "diffuser/chai1_msa_profile_embedding/weights"},
        {"esmWeights", "diffuser/chai1_esm_embedding/weights"},
        {"singleProjInTrunk", "diffuser/chai1_single_proj_in_trunk/weights"},
        {"singleProjInStructure", "diffuser/chai1_single_proj_in_structure/weights"},
    }};
    for (const auto& [path, name] : kChaiTok) w.whole3(e, ".chaiToken.", path, name);
    w.wholeIfPresent2(e, ".chaiToken.dx", "diffuser/chai1_token_dx");
  }
  w.numInt2(e, ".trunkSingleChannels", 384); w.numInt2(e, ".trunkPairChannels", 128);
  w.zeros2(e, ".lnormTrunkSingleCondScale", 384); w.zeros2(e, ".embedTrunkSingleCond", 384 * 128);
  w.zeros2(e, ".lnormTrunkPairCondScale", 128); w.zeros2(e, ".embedTrunkPairCond", 128 * 16);
  w.zeros2(e, ".atomPositionsToFeatures", 3 * 128);
}

inline void atomReference(Walk& w, const std::string& p) {
  std::string& key = w.keyBuf_;
  w.numInt2(p, ".channels", 128);
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 5> kRef = {{
      {"embedRefPos", "diffusion_embed_ref_pos/weights"},
      {"embedRefMask", "diffusion_embed_ref_mask/weights"},
      {"embedRefElement", "diffusion_embed_ref_element/weights"},
      {"embedRefCharge", "diffusion_embed_ref_charge/weights"},
      {"embedRefAtomName", "diffusion_embed_ref_atom_name/weights"},
  }};
  for (const auto& [path, name] : kRef) {
    key.assign(HEAD); key.push_back('/'); key.append(name);
    w.whole3(p, ".", path, key);
  }
  constantAtomBias(w, p + ".embedAtomFeaturesBias", HEAD + "/diffusion_embed_atom_features_bias", HEAD + "/diffusion_conformer_embedding_bias");
}

// 🔴 THE DNA UNKNOWN'S TWO ROWS (targetDnClass: Protenix-1/2, Mol-1, OpenDDE/v2, HelixFold3). AF3 shares one unknown
// class (30) between RNA and DNA; these checkpoints keep a DNA unknown (DN) apart, so their target_feat is 449 wide:
// on a DNA token the class-30 restype and profile entries move to columns 447 and 448 (af3/atom.cuh targetFeatK,
// af3-any-model's model.hf3_dn_columns). af3-any-model's converters keep each target_feat projection's 447 rows as
// `weights` and the two DN rows beside them as `protenix_dn` / `opendde_dn` ([2, out]; OpenDDE's role embedding
// [roles, 2]), and its params.py joins them at load - as this does, so every width read off these shapes is 449.
// A blob from before those records cannot fold these families as the checkpoint was trained: refused, never
// stood in for (params.py _restore_protenix_dn_rows, _restore_opendde_dn_rows).
inline bool resolveDnRows(const Shapes& in, const Dialect& d, const std::string& family, DnOverlay& ov) {
  if (!d.is("targetDnClass")) return false;
  const bool dde = d.is("structuralTokens");
  const std::string_view record = dde ? "opendde_dn" : "protenix_dn";
  static const std::array<std::string, 4> kDdeRows = {
      EVO + "/single_activations", EVO + "/extra_msa_target_feat",
      CONFIDENCE + "/linear_no_bias_s1", CONFIDENCE + "/linear_no_bias_s2"};
  static const std::array<std::string, 6> kPxRows = {
      EVO + "/single_activations", EVO + "/left_single", EVO + "/right_single",
      EVO + "/extra_msa_target_feat",
      CONFIDENCE + "/~_embed_features/left_target_feat_project",
      CONFIDENCE + "/~_embed_features/right_target_feat_project"};
  const std::string* rowPtr = dde ? kDdeRows.data() : kPxRows.data();
  const size_t rowCount = dde ? kDdeRows.size() : kPxRows.size();
  const size_t scopeCount = dde ? rowCount + 1 : rowCount;
  std::string key;
  key.reserve(128);
  int present = 0;
  for (size_t i = 0; i < rowCount; ++i) {
    key.assign(rowPtr[i]); key.push_back('/'); key.append(record);
    present += in.has(key);
  }
  if (dde) {
    key.assign(STRUCTURAL_EXPANDER); key.push_back('/'); key.append(record);
    present += in.has(key);
  }
  // (helixfold3's converter writes its projections 449 rows wide already: nothing to join)
  // (its confidence head reads target_feat through projections of its own - confidenceWeights' hf3 branch)
  int wideRows = 0, rowsHeld = 0;
  for (size_t i = 0; i < rowCount; ++i) {
    key.assign(rowPtr[i]); key.append("/weights");
    if (in.has(key)) { ++rowsHeld; wideRows += in.dims(key)[0] == 449; }
  }
  const bool wide = rowsHeld >= 4 && wideRows == rowsHeld;
  if (present == 0 && wide) return false;
  if (present == 0)
    throw std::runtime_error(family + " reads a 449-wide target_feat and this blob has no DNA-unknown rows (" + std::string(record)
                             + "): it predates them. Fetch the current " + family + " blob from af3-any-model");
  if (present != static_cast<int>(scopeCount))
    throw std::runtime_error("this " + family + " blob has DNA-unknown rows (" + std::string(record) + ") for " + std::to_string(present) + " of its "
                             + std::to_string(scopeCount) + " target_feat projections: an incomplete conversion");
  ov.entries.clear();
  ov.entries.reserve(scopeCount);
  auto join = [&](const std::string& matrix, std::string dn, bool columns) {
    const auto& m = in.dims(matrix); const auto& x = in.dims(dn);
    const bool ok = m.size() == 2 && m[columns ? 1 : 0] == 447 && x.size() == 2
                    && (columns ? x[0] == m[0] && x[1] == 2 : x[0] == 2 && x[1] == m[1]);
    if (!ok) throw std::runtime_error(matrix + " and its " + std::string(record) + " rows have shapes a 447-wide target_feat projection does not");
    DnOverlay::Entry e;
    e.matrix = matrix;
    e.shape = columns ? std::vector<long long>{m[0], 449} : std::vector<long long>{449, m[1]};
    e.appended = {std::move(dn), m[0], m[1], columns};
    ov.entries.push_back(std::move(e));
  };
  for (size_t i = 0; i < rowCount; ++i)
    join(rowPtr[i] + "/weights", rowPtr[i] + "/" + std::string(record), false);
  if (dde) join(STRUCTURAL_EXPANDER + "/single_input_role_embedding", STRUCTURAL_EXPANDER + "/" + std::string(record), true);
  return true;
}

inline Shapes withDnRows(const Shapes& in, const Dialect& d, const std::string& family) {
  DnOverlay ov;
  if (!resolveDnRows(in, d, family, ov)) return in;
  Shapes out = in;
  for (auto& e : ov.entries) {
    out.shape[e.matrix] = std::move(e.shape);
    out.appended[e.matrix] = std::move(e.appended);
  }
  return out;
}

// every weight line of one family's bundle, in af3/export-model.mjs's order
inline std::vector<std::string> af3WeightLines(const std::string& family, const Shapes& blobShapes) {
  Dialect d = dialectNamed(family);
  const std::string& canonical = d.t->name;
  DnOverlay dnOv;
  const bool hasDnOv = resolveDnRows(blobShapes, d, family, dnOv);
  Walk w(blobShapes, hasDnOv ? &dnOv : nullptr);
  bool dialectWritten = false;
  trunkWeights(w, d, dialectWritten);
  diffusionWeights(w, "diffusion", d, canonical == "alphafold3");
  if (d.is("structuralTokens")) {
    structuralExpanderWeights(w, "expander");
    std::string bp; bp.reserve(20); bp = "refiner.blocks.";
    const size_t base = bp.size();
    const PairformerStackCache rfc = buildPairformerStackCache(w, STRUCTURAL_REFINER);
    for (int i = 0; i < 4; ++i) { bp.resize(base); appendLL(bp, i); emitPairformerBlockWeights(w, bp, i, STRUCTURAL_REFINER, rfc); }
    openddeConfidenceWeights(w, "ddeConfidence");
  } else if (w.has(CONFIDENCE + "/hf3_plddt_logits/weights")) {
    hf3ConfidenceWeights(w, "confidence", d);
  } else {
    confidenceWeights(w, "confidence");
  }
  // (boltz2's affinity head is optional: a bundle built without it folds exactly as before, and --affinity says so)
  if (family == "boltz2" && w.has(AFFINITY_STACK1 + "/triangle_multiplication_outgoing/projection/weights"))
    affinityWeights(w, "affinity");
  else w.flag2("affinity.absent", {}, true);
  targetFeatureWeights(w, "targetFeat", d);
  atomReference(w, "atomReference");
  return std::move(w.lines);
}

}  // namespace lf::weights
