// Publish native predictions using the identities and chemistry of their input.
// This never adds predicted atoms, changes coordinates, or invents model edges.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <deque>
#include <charconv>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include "folding_input.h"
#include "confidence_mode.h"
#include "bioemu2_physicality.h"
#include "msa.h"

namespace lf::input {
inline std::vector<std::string> chainIdsOf(const Json& body) {
  // a chain's ids, one or a list; an entry without one is refused rather than read through a null
  const auto* id = body.get("id");
  std::vector<std::string> ids;
  if (id && id->isArray()) for (const auto& v : id->a) ids.push_back(string(&v, "chain ID"));
  else ids.push_back(string(id, "chain ID"));
  return ids;
}
inline std::vector<std::string> orderedChains(const Json& job) {
  std::vector<std::string> polymers, ligands;
  const auto* seq = job.get("sequences");
  if (!seq || !seq->isArray()) throw std::runtime_error("Prepared job lacks sequences");
  for (const auto& e : seq->a) {
    const auto& [kind, body] = e.o.at(0);
    auto& ids = kind == "ligand" ? ligands : polymers;
    for (auto& c : chainIdsOf(body)) ids.push_back(c);
  }
  polymers.insert(polymers.end(), ligands.begin(), ligands.end());
  return polymers;
}
inline int numbered(const Json& job, const char* key, const std::string& chain, int position) {
  const auto* map = job.get(key);
  const auto* vals = map ? map->get(chain) : nullptr;
  return vals ? integer(vals->a.at(static_cast<size_t>(static_cast<int64_t>(position) - 1)), key, INT32_MIN) : position;
}
using Endpoint = std::tuple<std::string, int, std::string>;
using Edge = std::pair<Endpoint, Endpoint>;
struct EndpointHash {
  size_t operator()(const Endpoint& ep) const noexcept {
    size_t h1 = std::hash<std::string>{}(std::get<0>(ep));
    size_t h2 = std::hash<int>{}(std::get<1>(ep));
    size_t h3 = std::hash<std::string>{}(std::get<2>(ep));
    h1 ^= h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
    h1 ^= h3 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
    return h1;
  }
};
inline Edge edge(Endpoint a, Endpoint b) { return b < a ? Edge{b,a} : Edge{a,b}; }
inline Endpoint endpoint(const Category& cat, const std::string& prefix, size_t row) {
  const auto author = at(cat, prefix + "auth_seq_id", row);
  const auto label = at(cat, prefix + "label_seq_id", row);
  return {at(cat, prefix + "label_asym_id", row),
      integer(number(jsNumberOf(absent(author) ? label : author)), "output residue", INT32_MIN),
      at(cat, prefix + "label_atom_id", row)};
}

namespace out_detail {

inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline uint64_t hashSv(std::string_view sv) noexcept {
  const size_t n = sv.size();
  const char* p = sv.data();
  if (n <= 8) {
    uint64_t v = 0;
    if (n >= 4) {
      uint32_t lo = 0, hi = 0;
      std::memcpy(&lo, p, 4);
      std::memcpy(&hi, p + n - 4, 4);
      v = ((uint64_t)hi << 32) | lo;
    } else if (n > 0) {
      v = ((uint64_t)(unsigned char)p[0]) |
          ((uint64_t)(unsigned char)p[n >> 1] << 8) |
          ((uint64_t)(unsigned char)p[n - 1] << 16);
    }
    return mix64(v ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL));
  }
  return lf::detail::hashBytes(p, n);
}

inline size_t nextPow2(size_t want) noexcept {
  size_t cap = 16;
  while (cap < want) cap <<= 1;
  return cap;
}

inline bool eqAsciiCI(std::string_view a, std::string_view upperLit) noexcept {
  if (a.size() != upperLit.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char c = (unsigned char)a[i];
    if (c >= 'a' && c <= 'z') c = (unsigned char)(c - ('a' - 'A'));
    if (c != (unsigned char)upperLit[i]) return false;
  }
  return true;
}

inline bool eqLoweredTo(std::string_view s, std::string_view expected) noexcept {
  if (s.size() != expected.size()) return false;
  for (size_t i = 0; i < s.size(); ++i) {
    unsigned char c = (unsigned char)s[i];
    if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
    if (c != (unsigned char)expected[i]) return false;
  }
  return true;
}

struct PackedEp {
  uint32_t chain = UINT32_MAX, atom = UINT32_MAX;
  int res = 0;
  bool operator==(const PackedEp& o) const noexcept { return chain == o.chain && atom == o.atom && res == o.res; }
  bool operator<(const PackedEp& o) const noexcept {
    if (chain != o.chain) return chain < o.chain;
    if (res != o.res) return res < o.res;
    return atom < o.atom;
  }
};
struct PackedEpHash {
  size_t operator()(const PackedEp& e) const noexcept {
    uint64_t h = ((uint64_t)e.chain << 32) | e.atom;
    h ^= (uint64_t)(uint32_t)e.res * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return (size_t)h;
  }
};

// Arena-owning flat open-addressed string interner with 1-entry MRU run cache.
class StringInterner {
 public:
  explicit StringInterner(size_t initialCap = 64) { rehash(nextPow2(initialCap)); }

  uint32_t intern(std::string_view sv) {
    if (hasMru_ && sv == mruSv_) return mruId_;
    if ((arena.size() + 1) * 10 >= slots_.size() * 7) rehash(slots_.size() * 2);
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashSv(sv) & mask;
    for (;;) {
      Slot& sl = slots_[idx];
      if (sl.idPlus1 == 0) {
        const uint32_t id = (uint32_t)arena.size();
        arena.emplace_back(sv);
        const std::string& stored = arena.back();
        sl = {id + 1, (uint32_t)stored.size(), stored.data()};
        hasMru_ = true;
        mruSv_ = stored;
        mruId_ = id;
        return id;
      }
      if (sl.len == sv.size() && (sl.len == 0 || std::memcmp(sl.ptr, sv.data(), sl.len) == 0)) {
        const uint32_t id = sl.idPlus1 - 1;
        hasMru_ = true;
        mruSv_ = std::string_view(sl.ptr, sl.len);
        mruId_ = id;
        return id;
      }
      idx = (idx + 1) & mask;
    }
  }

  bool lookup(std::string_view sv, uint32_t& id) const noexcept {
    if (hasMru_ && sv == mruSv_) { id = mruId_; return true; }
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashSv(sv) & mask;
    for (;;) {
      const Slot& sl = slots_[idx];
      if (sl.idPlus1 == 0) return false;
      if (sl.len == sv.size() && (sl.len == 0 || std::memcmp(sl.ptr, sv.data(), sl.len) == 0)) {
        id = sl.idPlus1 - 1;
        return true;
      }
      idx = (idx + 1) & mask;
    }
  }

  uint32_t findId(std::string_view sv) const noexcept {
    uint32_t id = UINT32_MAX;
    return lookup(sv, id) ? id : UINT32_MAX;
  }

  std::deque<std::string> arena;

 private:
  struct Slot {
    uint32_t idPlus1 = 0;
    uint32_t len = 0;
    const char* ptr = nullptr;
  };
  void rehash(size_t newCap) {
    slots_.assign(newCap, Slot{});
    const size_t mask = newCap - 1;
    for (uint32_t i = 0; i < (uint32_t)arena.size(); ++i) {
      const std::string& s = arena[i];
      size_t idx = (size_t)hashSv(s) & mask;
      while (slots_[idx].idPlus1 != 0) idx = (idx + 1) & mask;
      slots_[idx] = {i + 1, (uint32_t)s.size(), s.data()};
    }
  }
  std::vector<Slot> slots_;
  std::string_view mruSv_{};
  uint32_t mruId_ = 0;
  bool hasMru_ = false;
};

// 16-byte/slot flat open-addressed map PackedEp -> size_t row index.
class FlatEpMap {
 public:
  explicit FlatEpMap(size_t expectedCount = 16) {
    slots_.assign(nextPow2(std::max<size_t>(16, expectedCount * 2)), Slot{});
  }
  bool emplace(const PackedEp& ep, size_t row) {
    if ((count_ + 1) * 10 >= slots_.size() * 7) grow();
    const size_t mask = slots_.size() - 1;
    size_t idx = PackedEpHash{}(ep) & mask;
    for (;;) {
      Slot& sl = slots_[idx];
      if (sl.rowPlus1 == 0) {
        sl = {(uint32_t)(row + 1), ep.chain, ep.atom, ep.res};
        ++count_;
        return true;
      }
      if (sl.chain == ep.chain && sl.atom == ep.atom && sl.res == ep.res) return false;
      idx = (idx + 1) & mask;
    }
  }
  bool find(const PackedEp& ep, size_t& outRow) const noexcept {
    if (ep.chain == UINT32_MAX || ep.atom == UINT32_MAX) return false;
    const size_t mask = slots_.size() - 1;
    size_t idx = PackedEpHash{}(ep) & mask;
    for (;;) {
      const Slot& sl = slots_[idx];
      if (sl.rowPlus1 == 0) return false;
      if (sl.chain == ep.chain && sl.atom == ep.atom && sl.res == ep.res) {
        outRow = (size_t)(sl.rowPlus1 - 1);
        return true;
      }
      idx = (idx + 1) & mask;
    }
  }
  bool contains(const PackedEp& ep) const noexcept {
    size_t dummy = 0;
    return find(ep, dummy);
  }
  void shiftRowsFrom(size_t pos) noexcept {
    for (auto& sl : slots_) {
      if (sl.rowPlus1 != 0 && (size_t)(sl.rowPlus1 - 1) >= pos) ++sl.rowPlus1;
    }
  }
 private:
  struct Slot {
    uint32_t rowPlus1 = 0;
    uint32_t chain = 0;
    uint32_t atom = 0;
    int res = 0;
  };
  void grow() {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(old.size() * 2, Slot{});
    const size_t mask = slots_.size() - 1;
    for (const auto& sl : old) {
      if (sl.rowPlus1 == 0) continue;
      size_t idx = PackedEpHash{}({sl.chain, sl.atom, sl.res}) & mask;
      while (slots_[idx].rowPlus1 != 0) idx = (idx + 1) & mask;
      slots_[idx] = sl;
    }
  }
  std::vector<Slot> slots_;
  size_t count_ = 0;
};

// 12-byte/slot flat open-addressed set of PackedEp.
class FlatEpSet {
 public:
  explicit FlatEpSet(size_t expectedCount = 16) {
    slots_.assign(nextPow2(std::max<size_t>(16, expectedCount * 2)), PackedEp{});
  }
  bool insert(const PackedEp& ep) {
    if ((count_ + 1) * 10 >= slots_.size() * 7) grow();
    const size_t mask = slots_.size() - 1;
    size_t idx = PackedEpHash{}(ep) & mask;
    for (;;) {
      PackedEp& sl = slots_[idx];
      if (sl.chain == UINT32_MAX) { sl = ep; ++count_; return true; }
      if (sl == ep) return false;
      idx = (idx + 1) & mask;
    }
  }
 private:
  void grow() {
    std::vector<PackedEp> old = std::move(slots_);
    slots_.assign(old.size() * 2, PackedEp{});
    const size_t mask = slots_.size() - 1;
    for (const auto& sl : old) {
      if (sl.chain == UINT32_MAX) continue;
      size_t idx = PackedEpHash{}(sl) & mask;
      while (slots_[idx].chain != UINT32_MAX) idx = (idx + 1) & mask;
      slots_[idx] = sl;
    }
  }
  std::vector<PackedEp> slots_;
  size_t count_ = 0;
};

// Lazy flat open-addressed string_view set for non-monotonic atom_site.id columns.
class FlatSvSet {
 public:
  explicit FlatSvSet(size_t expectedCount) {
    slots_.assign(nextPow2(std::max<size_t>(16, expectedCount * 2)), Slot{});
  }
  bool insert(std::string_view sv) {
    if ((count_ + 1) * 10 >= slots_.size() * 7) grow();
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashSv(sv) & mask;
    for (;;) {
      Slot& sl = slots_[idx];
      if (!sl.occupied) {
        sl = {1, (uint32_t)sv.size(), sv.data()};
        ++count_;
        return true;
      }
      if (sl.len == sv.size() && (sl.len == 0 || std::memcmp(sl.ptr, sv.data(), sl.len) == 0)) return false;
      idx = (idx + 1) & mask;
    }
  }
 private:
  struct Slot {
    uint32_t occupied = 0;
    uint32_t len = 0;
    const char* ptr = nullptr;
  };
  void grow() {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(old.size() * 2, Slot{});
    const size_t mask = slots_.size() - 1;
    for (const auto& sl : old) {
      if (!sl.occupied) continue;
      size_t idx = (size_t)hashSv(std::string_view(sl.ptr, sl.len)) & mask;
      while (slots_[idx].occupied) idx = (idx + 1) & mask;
      slots_[idx] = sl;
    }
  }
  std::vector<Slot> slots_;
  size_t count_ = 0;
};

struct PackedEdge {
  PackedEp a{}, b{};
  bool operator==(const PackedEdge& o) const noexcept { return a == o.a && b == o.b; }
};
inline PackedEdge makePackedEdge(PackedEp u, PackedEp v) noexcept {
  return v < u ? PackedEdge{v, u} : PackedEdge{u, v};
}
inline uint64_t hashPackedEdge(const PackedEdge& e) noexcept {
  return mix64((uint64_t)PackedEpHash{}(e.a) ^ ((uint64_t)PackedEpHash{}(e.b) + 0x9e3779b97f4a7c15ULL));
}

class FlatEdgeSet {
 public:
  explicit FlatEdgeSet(size_t expectedCount = 16) {
    slots_.assign(nextPow2(std::max<size_t>(16, expectedCount * 2)), PackedEdge{});
  }
  void insert(const PackedEdge& e) {
    if ((count_ + 1) * 10 >= slots_.size() * 7) grow();
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashPackedEdge(e) & mask;
    for (;;) {
      PackedEdge& sl = slots_[idx];
      if (sl.a.chain == UINT32_MAX) { sl = e; ++count_; return; }
      if (sl == e) return;
      idx = (idx + 1) & mask;
    }
  }
  bool contains(const PackedEdge& e) const noexcept {
    if (count_ == 0 || e.a.chain == UINT32_MAX || e.b.chain == UINT32_MAX ||
        e.a.atom == UINT32_MAX || e.b.atom == UINT32_MAX) return false;
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashPackedEdge(e) & mask;
    for (;;) {
      const PackedEdge& sl = slots_[idx];
      if (sl.a.chain == UINT32_MAX) return false;
      if (sl == e) return true;
      idx = (idx + 1) & mask;
    }
  }
 private:
  void grow() {
    std::vector<PackedEdge> old = std::move(slots_);
    slots_.assign(old.size() * 2, PackedEdge{});
    const size_t mask = slots_.size() - 1;
    for (const auto& sl : old) {
      if (sl.a.chain == UINT32_MAX) continue;
      size_t idx = (size_t)hashPackedEdge(sl) & mask;
      while (slots_[idx].a.chain != UINT32_MAX) idx = (idx + 1) & mask;
      slots_[idx] = sl;
    }
  }
  std::vector<PackedEdge> slots_;
  size_t count_ = 0;
};

class FlatEdgeMap {
 public:
  using Meta = std::pair<std::string, std::string>;
  void reserve(size_t expectedCount) {
    if (slots_.empty()) slots_.assign(nextPow2(std::max<size_t>(16, expectedCount * 2)), Slot{});
    vals_.reserve(expectedCount);
  }
  void setOrCheckConflict(const PackedEdge& e, Meta meta) {
    if (slots_.empty()) slots_.assign(16, Slot{});
    if ((vals_.size() + 1) * 10 >= slots_.size() * 7) grow();
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashPackedEdge(e) & mask;
    for (;;) {
      Slot& sl = slots_[idx];
      if (sl.valPlus1 == 0) {
        vals_.push_back(std::move(meta));
        sl = {e, (uint32_t)vals_.size(), 0};
        return;
      }
      if (sl.key == e) {
        if (vals_[sl.valPlus1 - 1] != meta) throw std::runtime_error("Conflicting input bond metadata");
        return;
      }
      idx = (idx + 1) & mask;
    }
  }
  const Meta* find(const PackedEdge& e) const noexcept {
    if (vals_.empty() || e.a.chain == UINT32_MAX || e.b.chain == UINT32_MAX ||
        e.a.atom == UINT32_MAX || e.b.atom == UINT32_MAX) return nullptr;
    const size_t mask = slots_.size() - 1;
    size_t idx = (size_t)hashPackedEdge(e) & mask;
    for (;;) {
      const Slot& sl = slots_[idx];
      if (sl.valPlus1 == 0) return nullptr;
      if (sl.key == e) return &vals_[sl.valPlus1 - 1];
      idx = (idx + 1) & mask;
    }
  }
  bool empty() const noexcept { return vals_.empty(); }
 private:
  struct Slot {
    PackedEdge key{};
    uint32_t valPlus1 = 0;
    uint32_t pad = 0;
  };
  void grow() {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(old.size() * 2, Slot{});
    const size_t mask = slots_.size() - 1;
    for (const auto& sl : old) {
      if (sl.valPlus1 == 0) continue;
      size_t idx = (size_t)hashPackedEdge(sl.key) & mask;
      while (slots_[idx].valPlus1 != 0) idx = (idx + 1) & mask;
      slots_[idx] = sl;
    }
  }
  std::vector<Slot> slots_;
  std::vector<Meta> vals_;
};

struct SiteCols {
  const std::vector<std::string> *authSeq = nullptr, *labelSeq = nullptr, *asym = nullptr,
                                 *atomId = nullptr, *compId = nullptr, *elem = nullptr;
  static const std::vector<std::string>* findCol(const Category& cat, const char* k) noexcept {
    auto it = cat.find(k);
    return it == cat.end() ? nullptr : &it->second;
  }
  void bind(const Category& cat) noexcept {
    authSeq = findCol(cat, "auth_seq_id");
    labelSeq = findCol(cat, "label_seq_id");
    asym = findCol(cat, "label_asym_id");
    atomId = findCol(cat, "label_atom_id");
    compId = findCol(cat, "label_comp_id");
    elem = findCol(cat, "type_symbol");
  }
  static const std::string& cell(const std::vector<std::string>* col, size_t i) {
    static const std::string kQmark = "?";
    return col ? col->at(i) : kQmark;
  }
};

inline int parseIntWithMin(const std::string& raw, const char* where, int minimum) {
  const char* p = raw.data();
  const char* e = p + raw.size();
  if (p < e && ((*p >= '0' && *p <= '9') || *p == '-')) {
    int v = 0;
    const auto r = std::from_chars(p, e, v);
    if (r.ec == std::errc{} && r.ptr == e && v >= minimum) return v;
  }
  return integer(number(jsNumberOf(raw)), where, minimum);
}

inline int parseResidueId(const std::string& raw) {
  return parseIntWithMin(raw, "output residue", INT32_MIN);
}

inline bool tryCanonicalPosInt(const std::string& s, int32_t& out) noexcept {
  const size_t n = s.size();
  if (n == 0 || n > 9) return false;
  const unsigned first = (unsigned)((unsigned char)s[0] - '1');
  if (first > 8u) return false;
  int32_t acc = (int32_t)(first + 1u);
  for (size_t i = 1; i < n; ++i) {
    const unsigned d = (unsigned)((unsigned char)s[i] - '0');
    if (d > 9u) return false;
    acc = acc * 10 + (int32_t)d;
  }
  out = acc;
  return true;
}

inline bool isFiniteJsNumberFast(const std::string& s) {
  const char* const p = s.data();
  const size_t n = s.size();
  if (n == 1 && (p[0] == '?' || p[0] == '.')) return false;
  if (n >= 1 && n <= 300) {
    size_t i = 0;
    if (p[0] == '-' || p[0] == '+') {
      if (n == 1) return false;
      i = 1;
    }
    const size_t d0 = i;
    while (i < n && (unsigned)((unsigned char)p[i] - '0') <= 9u) ++i;
    bool any = i > d0;
    if (i < n && p[i] == '.') {
      ++i;
      const size_t f0 = i;
      while (i < n && (unsigned)((unsigned char)p[i] - '0') <= 9u) ++i;
      any = any || (i > f0);
    }
    if (any && i == n) return true;
  }
  return std::isfinite(jsNumberOf(s));
}

inline double parseDoubleFastOrJs(const std::string& s) {
  const char* const cur = s.data();
  const size_t n = s.size();
  if (n >= 1 && n <= 6 && (unsigned)((unsigned char)cur[0] - '0') <= 9u) {
    const char* p = cur;
    const char* const end = cur + n;
    int ip = 0;
    if (*p == '0') {
      ++p;
      if (p < end && (unsigned)((unsigned char)*p - '0') <= 9u) ip = -1;
    } else {
      while (p < end && (unsigned)((unsigned char)*p - '0') <= 9u) ip = ip * 10 + (*p++ - '0');
      if (ip > 100) ip = -1;
    }
    if (ip >= 0) {
      int fp = 0;
      bool ok = true;
      if (p < end) {
        if (*p != '.') ok = false;
        else {
          ++p;
          if (p == end || (size_t)(end - p) > 2) ok = false;
          else {
            const unsigned d1 = (unsigned)((unsigned char)p[0] - '0');
            if (d1 > 9u) ok = false;
            else {
              fp = (int)d1 * 10;
              if (end - p == 2) {
                const unsigned d2 = (unsigned)((unsigned char)p[1] - '0');
                if (d2 > 9u) ok = false;
                else fp += (int)d2;
              }
              p = end;
            }
          }
        }
      }
      if (ok && p == end) {
        const int k = ip * 100 + fp;
        if (k <= detail_num::CentiFmtTable::kMaxCenti) return detail_num::centiFmtTable().exactVal[k];
      }
    }
  }
  bool simpleNum = n > 0 && ((cur[0] >= '0' && cur[0] <= '9') || cur[0] == '-');
  if (simpleNum) {
    for (size_t k = 1; k < n; ++k) {
      const unsigned char ch = (unsigned char)cur[k];
      if (!((ch >= '0' && ch <= '9') || ch == '.')) { simpleNum = false; break; }
    }
  }
  if (simpleNum) {
    char* end = nullptr;
    errno = 0;
    const double dv = std::strtod(s.c_str(), &end);
    return (end && *end == '\0' && end != s.c_str() && errno == 0) ? dv : jsNumberOf(s);
  }
  return jsNumberOf(s);
}

inline int numberedFromMap(const Json* map, const char* key, const std::string& chain, int position) {
  const auto* vals = map ? map->get(chain) : nullptr;
  return vals ? integer(vals->a.at(static_cast<size_t>(static_cast<int64_t>(position) - 1)), key, INT32_MIN) : position;
}

// Zero-copy semicolon-aware mmCIF `data_` block splitter matching lf::splitCifDataBlocks.
inline std::vector<std::string_view> splitCifDataBlockViews(std::string_view text) {
  std::vector<size_t> starts;
  bool inSemi = false;
  const char* const d = text.data();
  const size_t n = text.size();
  for (size_t at = 0; at < n;) {
    const void* nlPtr = std::memchr(d + at, '\n', n - at);
    const size_t end = nlPtr ? (size_t)((const char*)nlPtr - d) : n;
    const bool semi = at < end && d[at] == ';';
    if (inSemi) {
      if (semi) inSemi = false;
    } else if (semi) {
      inSemi = true;
    } else {
      size_t p = at;
      while (p < end && (d[p] == ' ' || d[p] == '\t')) ++p;
      if (end - p >= 5 && eqAsciiCI(std::string_view(d + p, 5), "DATA_")) starts.push_back(at);
    }
    at = nlPtr ? end + 1 : n;
  }
  std::vector<std::string_view> out;
  out.reserve(starts.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    const size_t next = (i + 1 < starts.size()) ? starts[i + 1] : n;
    out.push_back(text.substr(starts[i], next - starts[i]));
  }
  return out;
}

// Zero-Block pre-filter for unused userCCD blocks: returns true ONLY when rawBlock is a syntactically
// valid single-block CIF whose _chem_comp.id is absent from `present`. Any invalid or active block
// returns false so cif(std::string(rawBlock)) executes untouched with exact error/merge parity.
inline bool canSkipUnusedValidUserCcdBlock(std::string_view text,
                                           const std::unordered_set<std::string_view>& present) {
  const char* const d = text.data();
  const size_t n = text.size();
  size_t pos = 0;
  bool atLineStart = true;
  static constexpr uint8_t kWordStop[256] = {
    0,0,0,0,0,0,0,0, 0,1,1,0,0,1,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
  };
  struct Tok {
    std::string_view sv{};
    uint8_t quoted = 0;
    uint8_t ctrl = 0;  // 0=val, 1=data_, 2=save_, 3=loop_, 4=stop_, 5=global_, 6=tag('_')
  };
  auto nextTok = [&](Tok& t, bool& ok) -> bool {
    ok = true;
    while (pos < n) {
      if (atLineStart && d[pos] == ';') {
        size_t end = pos + 1;
        bool closed = false;
        while (end < n) {
          if ((d[end] == '\n' || d[end] == '\r') && end + 1 < n) {
            size_t next = end + 1;
            if (d[end] == '\r' && next < n && d[next] == '\n') ++next;
            if (next < n && d[next] == ';') {
              t = {std::string_view(d + pos + 1, end - pos - 1), 1, 0};
              pos = next + 1;
              atLineStart = false;
              closed = true;
              break;
            }
          }
          ++end;
        }
        if (!closed) { ok = false; return false; }
        return true;
      }
      const char ch = d[pos];
      if (ch == ' ' || ch == '\t') { atLineStart = false; ++pos; continue; }
      if (ch == '\n' || ch == '\r') { atLineStart = true; ++pos; continue; }
      atLineStart = false;
      if (ch == '#') {
        while (pos < n && d[pos] != '\n' && d[pos] != '\r') ++pos;
        continue;
      }
      if (ch == '\'' || ch == '"') {
        size_t j = pos + 1;
        while (j < n) {
          const char* q = (const char*)std::memchr(d + j, ch, n - j);
          if (!q) { j = n; break; }
          j = (size_t)(q - d);
          const char nx = j + 1 < n ? d[j + 1] : ' ';
          if (nx == ' ' || nx == '\t' || nx == '\n' || nx == '\r') break;
          ++j;
        }
        if (j == n) { ok = false; return false; }
        t = {std::string_view(d + pos + 1, j - pos - 1), 1, 0};
        pos = j + 1;
        return true;
      }
      size_t j = pos + 1;
      while (j < n && kWordStop[(unsigned char)d[j]] == 0) ++j;
      const std::string_view sv(d + pos, j - pos);
      uint8_t ctrl = 0;
      if (sv[0] == '_') ctrl = 6;
      else if (sv.size() >= 5 && sv[4] == '_') {
        if (eqAsciiCI(sv.substr(0, 5), "DATA_")) ctrl = 1;
        else if (eqAsciiCI(sv.substr(0, 5), "SAVE_")) ctrl = 2;
        else if (sv.size() == 5 && eqAsciiCI(sv, "LOOP_")) ctrl = 3;
        else if (sv.size() == 5 && eqAsciiCI(sv, "STOP_")) ctrl = 4;
      } else if (sv.size() == 7 && sv[6] == '_' && eqAsciiCI(sv, "GLOBAL_")) {
        ctrl = 5;
      }
      t = {sv, 0, ctrl};
      pos = j;
      return true;
    }
    return false;
  };

  std::unordered_set<std::string> lowerHeaders;
  lowerHeaders.reserve(32);
  auto checkHdr = [&](std::string_view hv, bool& isChemComp, bool& isChemCompId) -> bool {
    const size_t dot = hv.find('.');
    if (dot == std::string_view::npos) return false;
    std::string low(hv.size(), '\0');
    for (size_t k = 0; k < hv.size(); ++k) {
      unsigned char c = (unsigned char)hv[k];
      if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
      low[k] = (char)c;
    }
    if (!lowerHeaders.insert(low).second) return false;
    const std::string_view cat(low.data() + 1, dot - 1);
    const std::string_view col(low.data() + dot + 1, low.size() - dot - 1);
    isChemComp = (cat == "chem_comp");
    isChemCompId = isChemComp && (col == "id");
    return true;
  };

  size_t blocks = 0;
  bool hasChemComp = false, hasChemCompId = false;
  std::string_view id0 = "?";
  Tok cur;
  bool lexOk = true;
  bool hasCur = nextTok(cur, lexOk);
  if (!lexOk) return false;
  while (hasCur) {
    if (!cur.quoted && cur.ctrl == 1) {
      ++blocks;
      if (blocks > 1) return false;
      hasCur = nextTok(cur, lexOk);
      if (!lexOk) return false;
      continue;
    }
    if (!blocks) return false;
    if (!cur.quoted && cur.ctrl == 3) {
      hasCur = nextTok(cur, lexOk);
      if (!lexOk) return false;
      size_t ncols = 0, idCol = SIZE_MAX;
      while (hasCur && !cur.quoted && cur.ctrl == 6) {
        bool icc = false, iccid = false;
        if (!checkHdr(cur.sv, icc, iccid)) return false;
        if (icc) {
          hasChemComp = true;
          if (iccid) idCol = ncols;
        }
        ++ncols;
        hasCur = nextTok(cur, lexOk);
        if (!lexOk) return false;
      }
      if (!ncols) return false;
      size_t vals = 0;
      while (hasCur && (cur.quoted || cur.ctrl == 0)) {
        if (vals == idCol) {
          id0 = cur.sv;
          hasChemCompId = true;
          if (present.count(id0)) return false;
        }
        ++vals;
        hasCur = nextTok(cur, lexOk);
        if (!lexOk) return false;
      }
      if (vals == 0 || vals % ncols != 0) return false;
      continue;
    }
    if (!cur.quoted && cur.ctrl == 6) {
      bool icc = false, iccid = false;
      if (!checkHdr(cur.sv, icc, iccid)) return false;
      Tok val;
      if (!nextTok(val, lexOk) || !lexOk || (!val.quoted && val.ctrl != 0)) return false;
      if (icc) {
        hasChemComp = true;
        if (iccid) {
          id0 = val.sv;
          hasChemCompId = true;
          if (present.count(id0)) return false;
        }
      }
      hasCur = nextTok(cur, lexOk);
      if (!lexOk) return false;
      continue;
    }
    return false;
  }
  if (blocks != 1) return false;
  if (!hasChemComp) return true;
  if (!hasChemCompId) id0 = "?";
  return !present.count(id0);
}

// Fast buffered byte-exact CIF serializer matching lf::input::serialize(block, name).
inline void formatCifLoopRows(const std::vector<const std::string*>& colData, size_t r0, size_t r1, std::string& dst) {
  const size_t ncols = colData.size();
  const std::string* const* cols = colData.data();
  char chunk[65536];
  char* p = chunk;
  char* const chunkLimit = chunk + sizeof(chunk) - 520;
  auto flush = [&] {
    if (p > chunk) {
      dst.append(chunk, (size_t)(p - chunk));
      p = chunk;
    }
  };
  for (size_t r = r0; r < r1; ++r) {
    for (size_t c = 0; c < ncols; ++c) {
      const std::string& s = cols[c][r];
      const size_t len = s.size();
      if (len == 0) {
        if (p >= chunkLimit) flush();
        p[0] = '\''; p[1] = '\''; p[2] = ' ';
        p += 3;
        continue;
      }
      const char* const sp = s.data();
      const unsigned flags = cifValueQuoteFlags(s);
      const bool maybeReserved = (len >= 5 && sp[4] == '_') || (len == 7 && sp[6] == '_');
      if (flags == 0 && (!maybeReserved || !isCifReservedWord(s))) {
        if (len <= 500) {
          if (p >= chunkLimit) flush();
          std::memcpy(p, sp, len);
          p[len] = ' ';
          p += len + 1;
        } else {
          flush();
          dst.append(sp, len);
          dst.push_back(' ');
        }
        continue;
      }
      if ((flags & 2u) == 0 && ((flags & 4u) == 0 || (flags & 8u) == 0)) {
        const char qch = ((flags & 4u) == 0) ? '\'' : '"';
        if (len <= 500) {
          if (p >= chunkLimit) flush();
          *p++ = qch;
          std::memcpy(p, sp, len);
          p += len;
          *p++ = qch;
          *p++ = ' ';
        } else {
          flush();
          dst.push_back(qch);
          dst.append(sp, len);
          dst.push_back(qch);
          dst.push_back(' ');
        }
        continue;
      }
      if (sp[0] == ';' || s.find("\n;") != std::string::npos || s.find("\r;") != std::string::npos)
        throw std::runtime_error("CIF value contains an unrepresentable semicolon delimiter");
      flush();
      dst.append("\n;", 2);
      dst.append(sp, len);
      dst.append("\n;\n ", 4);
    }
    if (p >= chunkLimit) flush();
    *p++ = '\n';
  }
  flush();
}

inline std::string fastSerializeCif(const Block& block, const std::string& name = "fold", bool allowParallel = false) {
  size_t est = 32;
  for (const auto& [cat, columns] : block) {
    if (columns.empty()) continue;
    const size_t n = columns.begin()->second.size();
    est += columns.size() * (cat.size() + 20) + n * columns.size() * 8;
  }
  std::string out;
  out.reserve(est);
  out += "data_"; out += name; out += "\n#\n";
  std::vector<const std::string*> colData;
  for (const auto& [cat, columns] : block) {
    if (columns.empty() || columns.begin()->second.empty()) continue;
    const size_t n = columns.begin()->second.size();
    if (cat == "chem_comp" && n == 1) {
      for (const auto& [col, vals] : columns) {
        if (vals.size() != 1) throw std::runtime_error("Ragged CIF category " + cat);
        out.push_back('_'); out += cat; out.push_back('.'); out += col; out.push_back(' ');
        quoteInto(vals[0], out);
        out.push_back('\n');
      }
      out += "#\n";
      continue;
    }
    out += "loop_\n";
    colData.clear();
    colData.reserve(columns.size());
    for (const auto& [col, vals] : columns) {
      if (vals.size() != n) throw std::runtime_error("Ragged CIF category " + cat);
      out.push_back('_'); out += cat; out.push_back('.'); out += col; out.push_back('\n');
      colData.push_back(vals.data());
    }
    if (allowParallel && n >= 4096 && colData.size() >= 4) {
      const size_t nChunks = std::min<size_t>(8, (n + 1023) / 1024);
      const size_t chunkRows = (n + nChunks - 1) / nChunks;
      std::vector<std::string> parts(nChunks);
      std::vector<std::exception_ptr> errs(nChunks);
      const size_t estPerChunk = chunkRows * colData.size() * 7 + 64;
      lf::detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t ch = lo; ch < hi; ++ch) {
          const size_t r0 = ch * chunkRows;
          const size_t r1 = std::min(n, r0 + chunkRows);
          if (r0 >= r1) continue;
          try {
            parts[ch].reserve(estPerChunk);
            formatCifLoopRows(colData, r0, r1, parts[ch]);
          } catch (...) {
            errs[ch] = std::current_exception();
          }
        }
      });
      for (auto& e : errs) if (e) std::rethrow_exception(e);
      size_t totalAdd = 2;
      for (const auto& pt : parts) totalAdd += pt.size();
      if (out.capacity() < out.size() + totalAdd) out.reserve(out.size() + totalAdd);
      for (const auto& pt : parts) out.append(pt);
    } else {
      formatCifLoopRows(colData, 0, n, out);
    }
    out += "#\n";
  }
  return out;
}

}  // namespace out_detail

LF_PART_FN(4) void publishCif(Block& predicted, const Json& job, const std::map<std::string,std::string>& chains)
#if LF_PART_HAS(4)
{
  for (auto& [name, cat] : predicted) for (auto& [key, values] : cat)
    if ((key.size() >= 7 && key.compare(key.size() - 7, 7, "asym_id") == 0) || (name == "struct_asym" && key == "id")) {
      std::string_view lastFrom;
      const std::string* lastTo = nullptr;
      bool hasLast = false;
      for (auto& v : values) {
        if (!hasLast || v != lastFrom) {
          auto it = chains.find(v);
          if (it == chains.end()) throw std::runtime_error("Unexpected native output chain " + v);
          lastFrom = it->first;
          lastTo = &it->second;
          hasLast = true;
        }
        if (v != *lastTo) v = *lastTo;
      }
    }
  auto itSites = predicted.find("atom_site");
  if (itSites == predicted.end()) throw std::runtime_error("Native output has no atom sites");
  const auto& sites = itSites->second;
  auto itColId = sites.find("id");
  if (itColId == sites.end() || itColId->second.empty()) throw std::runtime_error("Native output has no atom IDs");
  const auto& colId = itColId->second;
  const size_t nAtoms = colId.size();
  const auto* pAuthSeq = out_detail::SiteCols::findCol(sites, "auth_seq_id");
  const auto* pLabelSeq = out_detail::SiteCols::findCol(sites, "label_seq_id");
  const auto* pAsym = out_detail::SiteCols::findCol(sites, "label_asym_id");
  const auto* pAtomId = out_detail::SiteCols::findCol(sites, "label_atom_id");
  const auto* pCompId = out_detail::SiteCols::findCol(sites, "label_comp_id");
  const auto* pTypeSym = out_detail::SiteCols::findCol(sites, "type_symbol");
  const auto* pX = out_detail::SiteCols::findCol(sites, "Cartn_x");
  const auto* pY = out_detail::SiteCols::findCol(sites, "Cartn_y");
  const auto* pZ = out_detail::SiteCols::findCol(sites, "Cartn_z");

  out_detail::StringInterner chainIntern(32), atomIntern(256);
  out_detail::FlatEpMap atoms(nAtoms);
  std::unique_ptr<out_detail::FlatSvSet> fallbackIds;
  int32_t prevCanonicalId = 0;

  std::unordered_map<uint64_t, int> nonpolyToNative;
  std::vector<int> nonpolyNext;
  auto packChainRes = [](uint32_t cid, int res) noexcept -> uint64_t {
    return ((uint64_t)cid << 32) | (uint32_t)res;
  };

  for (size_t i = 0; i < nAtoms; ++i) {
    const auto& author = out_detail::SiteCols::cell(pAuthSeq, i);
    const auto& label = out_detail::SiteCols::cell(pLabelSeq, i);
    const uint32_t cid = chainIntern.intern(out_detail::SiteCols::cell(pAsym, i));
    const int res = out_detail::parseResidueId(absent(author) ? label : author);
    const uint32_t aid = atomIntern.intern(out_detail::SiteCols::cell(pAtomId, i));
    const out_detail::PackedEp pk{cid, aid, res};

    bool idUnique = true;
    if (!fallbackIds) {
      int32_t curId = 0;
      if (out_detail::tryCanonicalPosInt(colId[i], curId) && curId > prevCanonicalId) {
        prevCanonicalId = curId;
      } else {
        fallbackIds = std::make_unique<out_detail::FlatSvSet>(nAtoms);
        for (size_t k = 0; k < i; ++k) (void)fallbackIds->insert(colId[k]);
        idUnique = fallbackIds->insert(colId[i]);
      }
    } else {
      idUnique = fallbackIds->insert(colId[i]);
    }
    if (!idUnique || !atoms.emplace(pk, i))
      throw std::runtime_error("Duplicate predicted atom identity");

    if (absent(label)) {
      if (cid >= nonpolyNext.size()) nonpolyNext.resize((size_t)cid + 1, 0);
      const uint64_t crKey = packChainRes(cid, res);
      if (nonpolyToNative.find(crKey) == nonpolyToNative.end())
        nonpolyToNative.emplace(crKey, ++nonpolyNext[cid]);
    }
    if (!out_detail::isFiniteJsNumberFast(out_detail::SiteCols::cell(pX, i)) ||
        !out_detail::isFiniteJsNumberFast(out_detail::SiteCols::cell(pY, i)) ||
        !out_detail::isFiniteJsNumberFast(out_detail::SiteCols::cell(pZ, i)))
      throw std::runtime_error("Native output has missing/nonfinite coordinates");
  }

  const auto* jobNumbering = job.get("residueNumbering");
  out_detail::FlatEdgeMap declared;
  if (const auto* pairs = job.get("bondedAtomPairs"); !Json::absent(pairs)) {
    declared.reserve(pairs->a.size());
    const auto *types = job.get("bondedAtomTypes"), *orders = job.get("bondedAtomOrders");
    // Only some families convert MSE. Require both the input site and the actual MET.SD
    // emitted by the exporter, so a retained selenium never aliases another atom.
    auto convertedMse = [&](const std::string& chain, int position, int residue) {
      const uint32_t cid = chainIntern.findId(chain);
      const uint32_t sdAid = atomIntern.findId("SD");
      size_t sdRow = 0;
      if (cid == UINT32_MAX || sdAid == UINT32_MAX || !atoms.find({cid, sdAid, residue}, sdRow) ||
          out_detail::SiteCols::cell(pCompId, sdRow) != "MET") return false;
      const uint32_t seAid = atomIntern.findId("SE");
      if (seAid != UINT32_MAX && atoms.contains({cid, seAid, residue})) return false;
      auto mse = [](const Json* v) {
        const auto code = v ? upper(trimWs(v->s)) : "";
        return code == "MSE" || code == "CCD_MSE";
      };
      if (const auto* seqArr = job.get("sequences"); seqArr && seqArr->isArray())
      for (const auto& entry : seqArr->a) {
        if (!entry.isObject() || entry.o.empty()) continue;
        const auto& [kind, body] = entry.o.at(0);
        const auto ids = chainIdsOf(body);
        if (std::find(ids.begin(), ids.end(), chain) == ids.end()) continue;
        if (kind == "ligand") {
          const auto* codes = body.get("ccdCodes");
          if (codes && codes->isArray()) codes = codes->a.size() == 1 ? &codes->a[0] : nullptr;
          return position == 1 && mse(codes);
        }
        if (const auto* mods = body.get("modifications")) for (const auto& mod : mods->a) {
          const auto* type = Json::absent(mod.get("ptmType")) ? mod.get("modificationType") : mod.get("ptmType");
          const auto* pos = Json::absent(mod.get("ptmPosition")) ? mod.get("basePosition") : mod.get("ptmPosition");
          if (mse(type) && jsToNumber(pos) == position) return true;
        }
      }
      return false;
    };
    for (size_t i = 0; i < pairs->a.size(); ++i) {
      auto end = [&](const Json& v) -> out_detail::PackedEp {
        auto chain = string(&v.a.at(0), "bond chain");
        const int position = integer(v.a.at(1), "bond residue", 1);
        const int residue = out_detail::numberedFromMap(jobNumbering, "residueNumbering", chain, position);
        auto atom = string(&v.a.at(2), "bond atom");
        if (atom == "SE" && convertedMse(chain, position, residue)) atom = "SD";
        return {chainIntern.intern(chain), atomIntern.intern(atom), residue};
      };
      const auto key = out_detail::makePackedEdge(end(pairs->a[i].a.at(0)), end(pairs->a[i].a.at(1)));
      std::pair<std::string,std::string> metadata{Json::absent(types) ? "covale" : types->a.at(i).s,
                                                  Json::absent(orders) ? "?" : orders->a.at(i).s};
      declared.setOrCheckConflict(key, std::move(metadata));
    }
  }
  if (auto itConn = predicted.find("struct_conn"); itConn != predicted.end()) {
    // Ordinary polymer links are implicit in the sequence. Use job positions,
    // not authored-number adjacency; nonconsecutive and cyclic links remain.
    // Structural neighbors can span crop gaps: only declared edges become implicit.
    const auto* topology = job.get("_bondsAreTopology");
    const auto* seqArr = job.get("sequences");
    size_t estBackbone = 16;
    if (seqArr && seqArr->isArray()) {
      for (const auto& entry : seqArr->a) {
        if (!entry.isObject() || entry.o.empty()) continue;
        const auto& [kind, body] = entry.o.at(0);
        if (kind != "protein" && kind != "rna" && kind != "dna") continue;
        const auto* seq = body.get("sequence");
        const auto* id = body.get("id");
        const size_t copies = (id && id->isArray()) ? id->a.size() : 1;
        if (seq && seq->isString() && seq->s.size() > 1) estBackbone += (seq->s.size() - 1) * copies;
      }
    }
    out_detail::FlatEdgeSet backbone(estBackbone);
    const uint32_t aidC = atomIntern.intern("C"), aidN = atomIntern.intern("N");
    const uint32_t aidO3p = atomIntern.intern("O3'"), aidP = atomIntern.intern("P");
    if (seqArr && seqArr->isArray())
    for (const auto& entry : seqArr->a) {
      if (!entry.isObject() || entry.o.empty()) continue;
      const auto& [kind, body] = entry.o.at(0);
      if (kind != "protein" && kind != "rna" && kind != "dna") continue;
      const auto* sequence = body.get("sequence");
      if (!sequence || !sequence->isString()) continue;
      const bool isProt = (kind == "protein");
      const uint32_t a1 = isProt ? aidC : aidO3p;
      const uint32_t a2 = isProt ? aidN : aidP;
      const size_t seqLen = sequence->s.size();
      for (const auto& chain : chainIdsOf(body)) {
        if (seqLen <= 1) continue;
        const uint32_t cid = chainIntern.intern(chain);
        const Json* chainNums = jobNumbering ? jobNumbering->get(chain) : nullptr;
        int curRes = chainNums ? integer(chainNums->a.at(0), "residueNumbering", INT32_MIN) : 1;
        for (size_t i = 1; i < seqLen; ++i) {
          const int nextRes = chainNums ? integer(chainNums->a.at(i), "residueNumbering", INT32_MIN) : (int)(i + 1);
          backbone.insert(out_detail::makePackedEdge({cid, a1, curRes}, {cid, a2, nextRes}));
          curRes = nextRes;
        }
      }
    }

    std::vector<uint8_t> chainHasExplicitNum(chainIntern.arena.size(), 0);
    if (jobNumbering) {
      for (uint32_t cid = 0; cid < (uint32_t)chainIntern.arena.size(); ++cid)
        if (jobNumbering->get(chainIntern.arena[cid])) chainHasExplicitNum[cid] = 1;
    }
    auto nativeEndpoint = [&](const out_detail::PackedEp& ep) -> out_detail::PackedEp {
      if (nonpolyToNative.empty() || (ep.chain < chainHasExplicitNum.size() && chainHasExplicitNum[ep.chain])) return ep;
      auto it = nonpolyToNative.find(packChainRes(ep.chain, ep.res));
      return it == nonpolyToNative.end() ? ep : out_detail::PackedEp{ep.chain, ep.atom, it->second};
    };

    auto& links = itConn->second;
    const size_t n = links.at("id").size();
    if (!links.count("pdbx_value_order")) links["pdbx_value_order"].assign(n, "?");
    const auto* p1Auth = out_detail::SiteCols::findCol(links, "ptnr1_auth_seq_id");
    const auto* p1Label = out_detail::SiteCols::findCol(links, "ptnr1_label_seq_id");
    const auto* p1Asym = out_detail::SiteCols::findCol(links, "ptnr1_label_asym_id");
    const auto* p1Atom = out_detail::SiteCols::findCol(links, "ptnr1_label_atom_id");
    const auto* p2Auth = out_detail::SiteCols::findCol(links, "ptnr2_auth_seq_id");
    const auto* p2Label = out_detail::SiteCols::findCol(links, "ptnr2_label_seq_id");
    const auto* p2Asym = out_detail::SiteCols::findCol(links, "ptnr2_label_asym_id");
    const auto* p2Atom = out_detail::SiteCols::findCol(links, "ptnr2_label_atom_id");
    std::vector<std::string>* connTypeCol = nullptr;
    std::vector<std::string>* valOrderCol = &links.at("pdbx_value_order");
    const uint32_t sgAid = atomIntern.findId("SG");

    std::set<std::string> kinds;
    std::vector<size_t> keep;
    keep.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const auto& auth1 = out_detail::SiteCols::cell(p1Auth, i);
      const auto& lab1 = out_detail::SiteCols::cell(p1Label, i);
      const int res1 = out_detail::parseResidueId(absent(auth1) ? lab1 : auth1);
      const out_detail::PackedEp a{
          chainIntern.findId(out_detail::SiteCols::cell(p1Asym, i)),
          atomIntern.findId(out_detail::SiteCols::cell(p1Atom, i)),
          res1};

      const auto& auth2 = out_detail::SiteCols::cell(p2Auth, i);
      const auto& lab2 = out_detail::SiteCols::cell(p2Label, i);
      const int res2 = out_detail::parseResidueId(absent(auth2) ? lab2 : auth2);
      const out_detail::PackedEp b{
          chainIntern.findId(out_detail::SiteCols::cell(p2Asym, i)),
          atomIntern.findId(out_detail::SiteCols::cell(p2Atom, i)),
          res2};

      size_t rowA = 0, rowB = 0;
      if (!atoms.find(a, rowA) || !atoms.find(b, rowB))
        throw std::runtime_error("Emitted bond refers to absent atoms");

      const out_detail::PackedEdge rawEdge = out_detail::makePackedEdge(a, b);
      const out_detail::FlatEdgeMap::Meta* declMeta = nullptr;
      if (!declared.empty()) {
        declMeta = declared.find(out_detail::makePackedEdge(nativeEndpoint(a), nativeEndpoint(b)));
        if (!declMeta) declMeta = declared.find(rawEdge);
      }
      // Resolve the endpoints first, including when the type column is also missing.
      if (!connTypeCol) connTypeCol = &links.at("conn_type_id");
      auto& type = connTypeCol->at(i);
      auto& order = valOrderCol->at(i);
      if (declMeta) {
        const auto& [kind, expected] = *declMeta;
        if (type == "covale" && kind == "metalc" && absent(order)) type = "metalc";
        if (type != kind && !(type == "disulf" && kind == "covale"))
          throw std::runtime_error("Predicted bond type conflicts with input");
        if (!absent(expected)) {
          if (!absent(order) && !out_detail::eqLoweredTo(order, expected))
            throw std::runtime_error("Predicted bond order conflicts with input");
          order = expected;
        }
      }
      if (type == "covale" && backbone.contains(rawEdge) &&
          (absent(order) || out_detail::eqAsciiCI(order, "SING")) &&
          (!topology || !topology->b || declMeta != nullptr)) continue;
      auto cysteineSulfur = [&](const out_detail::PackedEp& ep, size_t row) {
        return sgAid != UINT32_MAX && ep.atom == sgAid &&
               out_detail::SiteCols::cell(pCompId, row) == "CYS" &&
               out_detail::SiteCols::cell(pTypeSym, row) == "S";
      };
      if (type == "covale" && cysteineSulfur(a, rowA) && cysteineSulfur(b, rowB) &&
          (absent(order) || out_detail::eqAsciiCI(order, "SING")))
        type = "disulf";
      keep.push_back(i);
      kinds.insert(type);
    }
    if (keep.empty()) {
      predicted.erase(itConn);
    } else if (keep.size() < n) {
      for (auto& [name, values] : links) {
        std::vector<std::string> selected;
        selected.reserve(keep.size());
        for (size_t idx : keep) selected.push_back(std::move(values.at(idx)));
        values = std::move(selected);
      }
    } else {
      for (auto& [name, values] : links) {
        if (values.size() < n) (void)values.at(values.size());
        else if (values.size() > n) values.resize(n);
      }
    }
    // Keep any pre-existing type definitions, adding only types now present.
    if (!kinds.empty()) {
      auto& type = predicted["struct_conn_type"];
      auto& known = type["id"];
      for (const auto& k : kinds) if (std::find(known.begin(), known.end(), k) == known.end()) {
        for (auto& [col, vals] : type) if (col != "id") vals.push_back("?");
        known.push_back(k);
      }
    }
  }
  if (const auto* user = job.get("userCCD"); user && user->isString()) {
    std::unordered_set<std::string_view> present;
    const auto& compCol = sites.at("label_comp_id");
    present.reserve(compCol.size() < 64 ? compCol.size() * 2 + 1 : 128);
    std::string_view lastComp;
    bool hasLastComp = false;
    for (const auto& c : compCol) {
      if (!hasLastComp || c != lastComp) {
        present.insert(c);
        lastComp = c;
        hasLastComp = true;
      }
    }
    static constexpr std::array<const char*, 3> kCats = {"chem_comp", "chem_comp_atom", "chem_comp_bond"};
    struct PendingCat { std::string code; Category data; size_t rows; };
    std::array<std::vector<PendingCat>, 3> pending;
    std::array<std::unordered_map<std::string, size_t>, 3> lastOwner;
    std::array<std::set<std::string>, 3> extraCols;
    std::array<uint8_t, 3> touched{};
    for (const std::string_view rawView : out_detail::splitCifDataBlockViews(user->s)) {
      if (out_detail::canSkipUnusedValidUserCcdBlock(rawView, present)) continue;
      auto block = cif(std::string(rawView));
      const auto ccIt = block.find("chem_comp");
      if (ccIt == block.end()) continue;
      const auto code = at(ccIt->second, "id", 0);
      if (!present.count(code)) continue;
      if (ccIt->second.at("id").size() != 1)
        throw std::runtime_error("Expected one _chem_comp.id per userCCD block");
      for (size_t ci = 0; ci < kCats.size(); ++ci) {
        const char* cat = kCats[ci];
        auto bit = block.find(cat);
        if (bit == block.end()) continue;
        auto& replacement = bit->second;
        const char* id = ci == 0 ? "id" : "comp_id";
        // A single-component block can leave the parent ID implicit in its atom and bond loops.
        const size_t rows = replacement.begin()->second.size();
        if (!replacement.count(id)) replacement[id].assign(rows, code);
        for (const auto& owner : replacement.at(id))
          if (owner != code) throw std::runtime_error(std::string(cat) + ".comp_id conflicts with _chem_comp.id " + code);
        for (const auto& [k, v] : replacement) {
          if (v.size() != rows) throw std::runtime_error(std::string("Ragged userCCD category ") + cat);
          extraCols[ci].insert(k);
        }
        touched[ci] = 1;
        lastOwner[ci][code] = pending[ci].size();
        pending[ci].push_back({code, std::move(replacement), rows});
      }
    }
    for (size_t ci = 0; ci < kCats.size(); ++ci) {
      if (!touched[ci]) continue;
      const char* cat = kCats[ci];
      const char* id = ci == 0 ? "id" : "comp_id";
      auto& target = predicted[cat];
      std::set<std::string> columns = std::move(extraCols[ci]);
      for (const auto& [k, v] : target) columns.insert(k);
      std::vector<std::string> colNames(columns.begin(), columns.end());
      std::vector<const std::vector<std::string>*> oldCols(colNames.size(), nullptr);
      for (size_t j = 0; j < colNames.size(); ++j) {
        auto it = target.find(colNames[j]);
        if (it != target.end()) oldCols[j] = &it->second;
      }
      const auto idIt = target.find(id);
      const size_t old = idIt != target.end() ? idIt->second.size() : 0;
      const auto& owners = lastOwner[ci];
      std::vector<uint8_t> keepOld(old, 0);
      size_t totalRows = 0;
      for (size_t i = 0; i < old; ++i) {
        if (!owners.count(idIt->second[i])) { keepOld[i] = 1; ++totalRows; }
      }
      for (size_t idx = 0; idx < pending[ci].size(); ++idx) {
        if (owners.at(pending[ci][idx].code) == idx) totalRows += pending[ci][idx].rows;
      }
      Category merged;
      std::vector<std::vector<std::string>*> dstCols(colNames.size(), nullptr);
      for (size_t j = 0; j < colNames.size(); ++j) {
        auto& dst = merged[colNames[j]];
        dst.reserve(totalRows);
        dstCols[j] = &dst;
      }
      static const std::string kQmarkLocal = "?";
      for (size_t i = 0; i < old; ++i) {
        if (!keepOld[i]) continue;
        for (size_t j = 0; j < colNames.size(); ++j) {
          const auto* src = oldCols[j];
          dstCols[j]->push_back((src && i < src->size()) ? (*src)[i] : kQmarkLocal);
        }
      }
      for (size_t idx = 0; idx < pending[ci].size(); ++idx) {
        if (owners.at(pending[ci][idx].code) != idx) continue;
        const auto& rep = pending[ci][idx].data;
        const size_t rows = pending[ci][idx].rows;
        for (size_t j = 0; j < colNames.size(); ++j) {
          auto rit = rep.find(colNames[j]);
          auto* dst = dstCols[j];
          if (rit != rep.end() && rit->second.size() >= rows) {
            dst->insert(dst->end(), rit->second.begin(), rit->second.begin() + rows);
          } else {
            for (size_t i = 0; i < rows; ++i)
              dst->push_back((rit != rep.end() && i < rit->second.size()) ? rit->second[i] : kQmarkLocal);
          }
        }
      }
      target = std::move(merged);
    }
  }
}
#else
;
#endif

inline Json mean(const std::vector<const Json*>& vals, double scale = 1) {
  if (vals.empty() || !std::isfinite(scale) || scale == 0) return {};
  double sum = 0;
  for (const auto* v : vals) { if (!v || !v->isNumber() || !std::isfinite(v->n)) return {}; sum += v->n; }
  const double rounded = std::round(sum / vals.size() / scale * 10000) / 10000;
  return std::isfinite(rounded) ? number(rounded) : Json{};
}
inline void aggregate(Json& summary, const Json& full, bool hasConfidence, bool allowParallel = true) {
  std::vector<std::string> chains;
  const auto* tokVal = full.get("token_chain_ids");
  if (!tokVal || !tokVal->isArray())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  const auto& tokens = tokVal->a;
  for (const auto& c : tokens) if (std::find(chains.begin(), chains.end(), c.s) == chains.end()) chains.push_back(c.s);
  field(summary, "chain_ids") = array();
  for (const auto& c : chains) field(summary, "chain_ids").a.push_back(value(c));
  for (const auto* k : {"chain_plddt", "chain_pae", "chain_pair_pae", "overall_plddt", "overall_pae"}) field(summary, k) = {};
  if (!hasConfidence) {
    for (const auto* k : {"chain_pair_pae_min", "chain_pair_iptm", "chain_ptm", "chain_iptm"}) field(summary, k) = {};
    return;
  }
  const auto* atomChainsVal = full.get("atom_chain_ids");
  const auto* plddtsVal = full.get("atom_plddts");
  if (!atomChainsVal || !atomChainsVal->isArray() || !plddtsVal || !plddtsVal->isArray())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  const auto &atomChains = atomChainsVal->a, &plddts = plddtsVal->a;
  const auto* pae = full.get("pae");
  const size_t nTok = tokens.size();
  if (!pae || !pae->isArray() || pae->a.size() != nTok || plddts.size() != atomChains.size())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  for (size_t i = 0; i < nTok; ++i)
    if (!pae->a[i].isArray() || pae->a[i].a.size() != nTok)
      throw std::runtime_error("PAE must be a square token array");
  auto finishMean = [](double sum, size_t cnt, bool ok, double scale = 1) -> Json {
    if (!ok || cnt == 0 || !std::isfinite(scale) || scale == 0) return {};
    const double rounded = std::round(sum / (double)cnt / scale * 10000) / 10000;
    return std::isfinite(rounded) ? number(rounded) : Json{};
  };
  {
    double sum = 0; bool ok = true;
    for (const auto& p : plddts) {
      if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
      sum += p.n;
    }
    field(summary, "overall_plddt") = finishMean(sum, plddts.size(), ok, 100);
  }
  const size_t nc = chains.size();
  std::unordered_map<std::string_view, size_t> chainIdx;
  chainIdx.reserve(nc);
  for (size_t c = 0; c < nc; ++c) chainIdx[chains[c]] = c;
  std::vector<std::vector<size_t>> chainAtoms(nc), chainTokens(nc);
  {
    std::string_view lastSv;
    size_t lastC = SIZE_MAX;
    bool hasLast = false;
    for (size_t i = 0; i < atomChains.size(); ++i) {
      const std::string& s = atomChains[i].s;
      if (!hasLast || s != lastSv) {
        auto it = chainIdx.find(s);
        lastC = (it != chainIdx.end()) ? it->second : SIZE_MAX;
        lastSv = (it != chainIdx.end()) ? it->first : std::string_view{};
        hasLast = (it != chainIdx.end());
      }
      if (lastC != SIZE_MAX) chainAtoms[lastC].push_back(i);
    }
    hasLast = false;
    for (size_t i = 0; i < nTok; ++i) {
      const std::string& s = tokens[i].s;
      if (!hasLast || s != lastSv) {
        auto it = chainIdx.find(s);
        lastC = (it != chainIdx.end()) ? it->second : SIZE_MAX;
        lastSv = (it != chainIdx.end()) ? it->first : std::string_view{};
        hasLast = (it != chainIdx.end());
      }
      if (lastC != SIZE_MAX) chainTokens[lastC].push_back(i);
    }
  }
  // Exact-order parallel evaluation of overall_pae and every (ci, cj) chain pair (preserves 0-ULP summation order).
  const size_t nPairs = nc * nc;
  const size_t nTasks = 1 + nPairs;
  std::vector<Json> pairResults(nPairs);
  Json overallPae;
  auto evalTask = [&](size_t lo, size_t hi, size_t) {
    const Json* paeRows = pae->a.data();
    for (size_t task = lo; task < hi; ++task) {
      if (task == 0) {
        double sum = 0; size_t cnt = 0; bool ok = true;
        for (size_t i = 0; i < nTok && ok; ++i) {
          const Json* row = paeRows[i].a.data();
          for (size_t j = 0; j < nTok; ++j) {
            const auto& p = row[j];
            if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
            sum += p.n;
            ++cnt;
          }
        }
        overallPae = finishMean(sum, cnt, ok);
      } else {
        const size_t idx = task - 1;
        const size_t ci = idx / nc, cj = idx % nc;
        const auto& ti = chainTokens[ci];
        const auto& tj = chainTokens[cj];
        double sum = 0; size_t cnt = 0; bool ok = true;
        for (size_t i : ti) {
          const Json* paeRow = paeRows[i].a.data();
          for (size_t j : tj) {
            const auto& p = paeRow[j];
            if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
            sum += p.n;
            ++cnt;
          }
          if (!ok) break;
        }
        pairResults[idx] = finishMean(sum, cnt, ok);
      }
    }
  };
  if (allowParallel && nTok >= 256 && nTasks >= 2) lf::detail::parallelFor(nTasks, 1, evalTask);
  else evalTask(0, nTasks, 0);
  field(summary, "overall_pae") = std::move(overallPae);
  Json chainPlddt = array(), chainPae = array(), pair = array();
  for (size_t ci = 0; ci < nc; ++ci) {
    {
      double sum = 0; bool ok = true;
      for (size_t idx : chainAtoms[ci]) {
        const auto& p = plddts[idx];
        if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
        sum += p.n;
      }
      chainPlddt.a.push_back(finishMean(sum, chainAtoms[ci].size(), ok, 100));
    }
    Json row = array();
    row.a.reserve(nc);
    for (size_t cj = 0; cj < nc; ++cj) row.a.push_back(std::move(pairResults[ci * nc + cj]));
    chainPae.a.push_back(row.a[pair.a.size()]); pair.a.push_back(std::move(row));
  }
  field(summary, "chain_plddt") = std::move(chainPlddt); field(summary, "chain_pae") = std::move(chainPae); field(summary, "chain_pair_pae") = std::move(pair);
}

inline bool optionalTerminalOxt(const Block& source, size_t row, const Json& job,
                                const rfd4p::cif::AtomSite& atoms, const std::vector<rfd4p::cif::Bond>& bonds) {
  const auto& sites = source.at("atom_site");
  const auto [chain, residue, atom] = endpoint(sites, "", row);
  const auto aa = aminoAcids().find(at(sites, "label_comp_id", row));
  if (atom != "OXT" || at(sites, "type_symbol", row) != "O" || aa == aminoAcids().end() ||
      !absent(at(sites, "pdbx_PDB_ins_code", row))) return false;
  const auto* seqArr = job.get("sequences");
  if (!seqArr || !seqArr->isArray()) throw std::runtime_error("Job is missing a sequences array");
  for (const auto& entry : seqArr->a) {
    const auto* protein = entry.get("protein");
    if (!protein) continue;
    const auto* id = protein->get("id");
    if (!id || (!id->isString() && !id->isArray())) throw std::runtime_error("Protein chain lacks id");
    bool matches = id->isString() && id->s == chain;
    if (id->isArray()) for (const auto& v : id->a) matches |= v.isString() && v.s == chain;
    if (!matches) continue;
    const auto sequence = string(protein->get("sequence"), "sequence");
    const int last = (int)sequence.size();
    if (!last || sequence.back() != aa->second || numbered(job, "residueNumbering", chain, last) != residue) return false;
    if (const auto* mods = protein->get("modifications")) for (const auto& mod : mods->a) {
      const auto* position = mod.get("ptmPosition");
      if (!position) throw std::runtime_error("Modification lacks ptmPosition");
      if (integer(*position, "ptmPosition", 1) == last) return false;
    }
    if (const auto* pairs = job.get("bondedAtomPairs")) for (const auto& pair : pairs->a)
      for (int end = 0; end < 2; ++end) {
        const auto& a = pair.a.at(end).a; const auto& b = pair.a.at(1-end).a;
        if (a.at(0).s == chain && a.at(1).n == last && a.at(2).s == "OXT" &&
            (b.at(0).s != chain || b.at(1).n != last)) return false;
      }
    const auto selected = std::find(atoms.selected.begin(), atoms.selected.end(), row);
    if (selected == atoms.selected.end()) return false;
    const size_t uindex = (size_t)(selected - atoms.selected.begin());
    if (uindex > (size_t)INT32_MAX || uindex >= atoms.atomName.size() ||
        uindex >= atoms.chainId.size() || uindex >= atoms.resId.size()) return false;
    const int index = (int)uindex;
    int neighbors = 0;
    for (const auto& bond : bonds) {
      if (bond.u != index && bond.v != index) continue;
      const int other = bond.u == index ? bond.v : bond.u;
      if (other < 0 || (size_t)other >= atoms.atomName.size() ||
          (size_t)other >= atoms.chainId.size() || (size_t)other >= atoms.resId.size()) return false;
      if (bond.type != rfd4p::tables::BT_SINGLE || atoms.atomName[other] != "C" ||
          atoms.chainId[other] != atoms.chainId[index] || atoms.resId[other] != atoms.resId[index]) return false;
      ++neighbors;
    }
    return neighbors == 1;
  }
  return false;
}

inline void restoreAnnotations(Block& predicted, const Block& source, const Json& job) {
  const auto origIt = source.find("atom_site");
  if (origIt == source.end()) return;
  const auto& original = origIt->second;
  if (original.empty()) return;
  bool annotated = false;
  for (const auto& [name, vals] : original) { (void)vals; annotated |= designAnnotation(name); }
  for (const auto& [name, category] : source) { (void)category; annotated |= designAnnotation(name); }
  if (!annotated) return;
  auto& sites = predicted.at("atom_site");
  const size_t oldCount = original.begin()->second.size();
  size_t newCount = sites.at("id").size();
  // Defer expensive chemistry/bond derivation until an input atom is actually missing from predicted.
  bool haveSourceChem = false;
  rfd4p::cif::AtomSite sourceAtoms;
  std::vector<rfd4p::cif::Bond> sourceBonds;
  auto ensureSourceChem = [&] {
    if (!haveSourceChem) {
      sourceAtoms = rfd4p::cif::readAtomSite(source);
      rfd4p::cif::deriveChemistry(sourceAtoms, source);
      sourceBonds = structuralBonds(sourceAtoms, source);
      haveSourceChem = true;
    }
  };
  // A ligand uses either its authored IDs or positions 1..K in source order.
  // Choosing per atom can send both C3 atoms to residue 2 for NAG IDs [2,3].
  struct LigandChain {
    size_t length = 0;
    std::map<int, std::string> native;
    std::map<int, int> positions;
    bool exact = true, ordinal = true;
  };
  out_detail::StringInterner chainIntern(32), atomIntern(256);
  const uint32_t idCarbon = atomIntern.intern("C");
  std::map<std::string, LigandChain> ligands;
  std::unordered_map<uint32_t, LigandChain*> ligandByCid;
  if (const auto* seqs = job.get("sequences"); seqs && seqs->isArray()) {
    for (const auto& entry : seqs->a) {
      const auto& [kind, body] = entry.o.at(0);
      if (kind != "ligand") continue;
      const auto* codes = body.get("ccdCodes");
      const size_t count = codes && codes->isArray() ? codes->a.size() : 1;
      for (const auto& c : chainIdsOf(body)) {
        auto& lc = ligands[c];
        lc.length = count;
        ligandByCid[chainIntern.intern(c)] = &lc;
      }
    }
  }
  out_detail::SiteCols siteCols, origCols;
  siteCols.bind(sites);
  origCols.bind(original);
  auto readRes = [](const out_detail::SiteCols& cols, size_t i) {
    const auto& author = out_detail::SiteCols::cell(cols.authSeq, i);
    const auto& label = out_detail::SiteCols::cell(cols.labelSeq, i);
    return out_detail::parseResidueId(absent(author) ? label : author);
  };
  out_detail::FlatEpMap destination(newCount);
  const bool hasLigands = !ligandByCid.empty();
  for (size_t i = 0; i < newCount; ++i) {
    const uint32_t cid = chainIntern.intern(out_detail::SiteCols::cell(siteCols.asym, i));
    const int res = readRes(siteCols, i);
    const uint32_t aid = atomIntern.intern(out_detail::SiteCols::cell(siteCols.atomId, i));
    if (!destination.emplace({cid, aid, res}, i)) throw std::runtime_error("Duplicate predicted atom identity");
    if (!hasLigands) continue;
    auto lit = ligandByCid.find(cid);
    if (lit == ligandByCid.end()) continue;
    const auto& code = out_detail::SiteCols::cell(siteCols.compId, i);
    const auto entry = lit->second->native.emplace(res, code).first;
    if (absent(code) || entry->second != code) throw std::runtime_error("Ambiguous predicted ligand component");
  }
  if (hasLigands) for (size_t i = 0; i < oldCount; ++i) {
    uint32_t cid = 0;
    if (!chainIntern.lookup(out_detail::SiteCols::cell(origCols.asym, i), cid)) continue;
    auto lit = ligandByCid.find(cid);
    if (lit == ligandByCid.end()) continue;
    const int residue = readRes(origCols, i);
    auto& ligand = *lit->second;
    auto& positions = ligand.positions;
    const int position = positions.emplace(residue, (int)positions.size() + 1).first->second;
    const auto& code = out_detail::SiteCols::cell(origCols.compId, i);
    const auto& native = ligand.native;
    ligand.exact &= native.count(residue) && native.at(residue) == code;
    ligand.ordinal &= native.count(position) && native.at(position) == code;
  }
  for (const auto& [chain, ligand] : ligands) {
    if (ligand.positions.empty()) continue;
    if (ligand.positions.size() != ligand.length || ligand.native.size() != ligand.length ||
        (!ligand.exact && !ligand.ordinal))
      throw std::runtime_error("Ambiguous ligand residue mapping for annotations on chain " + chain);
    // With repeated components, a permutation of 1..K can fit both conventions.
    if (ligand.exact && ligand.ordinal) for (const auto& [id, position] : ligand.positions)
      if (id != position) throw std::runtime_error("Conflicting ligand numberings for annotations on chain " + chain);
  }
  out_detail::FlatEpSet seen(oldCount);
  std::vector<int> mapping(oldCount, -1);
  for (size_t i = 0; i < oldCount; ++i) {
    const uint32_t cid = chainIntern.intern(out_detail::SiteCols::cell(origCols.asym, i));
    int res = readRes(origCols, i);
    const uint32_t aid = atomIntern.intern(out_detail::SiteCols::cell(origCols.atomId, i));
    LigandChain* ligPtr = nullptr;
    if (hasLigands) {
      auto lit = ligandByCid.find(cid);
      if (lit != ligandByCid.end()) {
        ligPtr = lit->second;
        if (!ligPtr->exact) res = ligPtr->positions.at(res);
      }
    }
    const out_detail::PackedEp key{cid, aid, res};
    if (!seen.insert(key)) throw std::runtime_error("Ambiguous atom identity for annotation transport");
    size_t foundRow = 0;
    const bool hasFound = destination.find(key, foundRow);
    if (ligPtr && hasFound) {
      const auto& element = out_detail::SiteCols::cell(origCols.elem, i);
      const auto& emitted = out_detail::SiteCols::cell(siteCols.elem, foundRow);
      if (!absent(element) && !absent(emitted) && !out_detail::eqAsciiCI(element, upper(emitted)))
        throw std::runtime_error("Ligand atom element differs from prediction");
    }
    if (hasFound) {
      mapping[i] = (int)foundRow;
      continue;
    }
    ensureSourceChem();
    size_t carbonRow = 0;
    if (optionalTerminalOxt(source, i, job, sourceAtoms, sourceBonds) &&
        destination.find({key.chain, idCarbon, key.res}, carbonRow) &&
        out_detail::SiteCols::cell(siteCols.compId, carbonRow) == out_detail::SiteCols::cell(origCols.compId, i)) {
      // Preserve the annotation endpoint, not a fabricated atom prediction.
      for (const auto* name : {"B_iso_or_equiv", "occupancy"})
        if (!sites.count(name)) sites[name].assign(newCount, "?");
      size_t next = newCount + 1;
      while (std::find(sites.at("id").begin(), sites.at("id").end(), std::to_string(next)) != sites.at("id").end()) ++next;
      // Use the published residue labels/entity, which may differ from the source.
      // Keep the missing atom within that residue's contiguous atom rows.
      const size_t position = carbonRow + 1;
      for (auto& [name, values] : sites) values.insert(values.begin() + (std::ptrdiff_t)position, values.at(carbonRow));
      for (const auto* name : {"label_atom_id", "auth_atom_id", "type_symbol", "pdbx_formal_charge"})
        if (sites.count(name)) sites.at(name).at(position) = at(original, name, i);
      sites.at("id").at(position) = std::to_string(next);
      for (const auto* name : {"Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"}) sites.at(name).at(position) = "?";
      sites.at("occupancy").at(position) = "0";
      siteCols.bind(sites);
      destination.shiftRowsFrom(position);
      for (auto& index : mapping) if (index >= (int)position) ++index;
      destination.emplace(key, position);
      mapping[i] = (int)position;
      ++newCount;
    }
  }
  for (const auto& [name, vals] : original) if (designAnnotation(name)) {
    if (vals.size() != oldCount) throw std::runtime_error("Annotation column length differs from source atoms");
    auto& column = sites[name]; column.assign(newCount, "?");
    for (size_t i = 0; i < oldCount; ++i) {
      if (mapping[i] >= 0) column[(size_t)mapping[i]] = vals[i];
      else if (!absent(vals[i])) throw std::runtime_error("Annotated source atom is absent from prediction: " + name);
    }
  }
  for (const auto& [name, category] : source) if (designAnnotation(name)) {
    Category restored = category;
    bool indexed = false;
    for (auto& [key, vals] : restored) if (key.rfind("idx", 0) == 0) {
      indexed = true;
      for (auto& val : vals) {
        const int index = out_detail::parseIntWithMin(val, "annotation atom index", 0);
        if (index >= (int)oldCount || mapping[(size_t)index] < 0)
          throw std::runtime_error("Sparse annotation endpoint is absent from prediction: " + name);
        val = std::to_string(mapping[(size_t)index]);
      }
    }
    if (!indexed) throw std::runtime_error("Annotation category has no atom indices: " + name);
    predicted[name] = std::move(restored);
  }
}

inline std::map<std::string,std::string> mapChains(const std::vector<std::string>& native, const Json& job, const std::string& model) {
  const auto requested = orderedChains(job);
  if (native.size() != requested.size()) throw std::runtime_error("Native output chain count does not match the request");
  std::map<std::string,std::string> chains;
  for (size_t c = 0; c < native.size(); ++c) chains[native[c]] = model == "bioemu2" ? native[c] : requested[c];
  if (model == "bioemu2") for (const auto& id : native)
    if (std::find(requested.begin(), requested.end(), id) == requested.end()) throw std::runtime_error("Unexpected BioEmu chain ID");
  return chains;
}

namespace conf_detail {

struct FlatMat2D {
  size_t rows = 0;
  size_t cols = 0;
  std::vector<double> data;
  std::unique_ptr<uint16_t[]> centiData;
  size_t centiSize = 0;
  size_t centiCap = 0;
  bool isCenti = false;

  size_t size() const noexcept { return isCenti ? centiSize : data.size(); }
  bool empty() const noexcept { return size() == 0; }
  double at(size_t idx) const {
    if (isCenti) return detail_num::centiFmtTable().exactVal[centiData[idx]];
    return data[idx];
  }
  void clear() noexcept {
    rows = cols = 0;
    isCenti = false;
    centiSize = centiCap = 0;
    centiData.reset();
    data.clear();
  }
  void release() noexcept {
    clear();
    std::vector<double>{}.swap(data);
  }
  void ensureCentiCap(size_t needed) {
    if (needed <= centiCap) return;
    size_t newCap = centiCap ? centiCap : 256;
    while (newCap < needed) {
      if (newCap > SIZE_MAX / 2) { newCap = needed; break; }
      newCap *= 2;
    }
    std::unique_ptr<uint16_t[]> next(new uint16_t[newCap]);
    if (centiSize > 0) std::memcpy(next.get(), centiData.get(), centiSize * sizeof(uint16_t));
    centiData = std::move(next);
    centiCap = newCap;
  }
  void reserveCentiExact(size_t cap) {
    if (cap <= centiCap) return;
    std::unique_ptr<uint16_t[]> next(new uint16_t[cap]);
    if (centiSize > 0) std::memcpy(next.get(), centiData.get(), centiSize * sizeof(uint16_t));
    centiData = std::move(next);
    centiCap = cap;
  }
  void promoteToDouble(size_t validCount, size_t reserveHint = 0) {
    const auto& exact = detail_num::centiFmtTable().exactVal;
    data.clear();
    data.reserve(reserveHint > validCount ? reserveHint : (validCount + 16));
    const uint16_t* src = centiData.get();
    for (size_t i = 0; i < validCount; ++i) data.push_back(exact[src[i]]);
    centiData.reset();
    centiSize = centiCap = 0;
    isCenti = false;
  }
};

struct FastConfEntry {
  std::string key;
  bool isFlat = false;
  Json val;
  FlatMat2D mat;
};

struct FastConfDoc {
  std::vector<FastConfEntry> entries;

  FastConfEntry* find(const std::string& key) {
    for (auto& e : entries) if (e.key == key) return &e;
    return nullptr;
  }
  const FastConfEntry* find(const std::string& key) const {
    for (const auto& e : entries) if (e.key == key) return &e;
    return nullptr;
  }
  Json& fieldJson(const std::string& key) {
    if (auto* e = find(key)) {
      if (e->isFlat) { e->isFlat = false; e->mat.release(); e->val = Json{}; }
      return e->val;
    }
    entries.push_back({key, false, Json{}, {}});
    return entries.back().val;
  }
};

// Fast 0-ULP exact parser for non-negative 0..100 decimals with 0..2 fractional digits (requires cur + 7 <= end).
// Returns centi index 0..10000 and advances cur, or returns -1 to defer to JsonReader::readNumber().
inline int tryFastCentiToken(const char*& cur) noexcept {
  const char* q = cur;
  int ip = 0;
  if (*q == '0') {
    ++q;
    if ((unsigned)(*q - '0') <= 9u) return -1;
  } else {
    ip = *q++ - '0';
    if ((unsigned)(*q - '0') <= 9u) {
      ip = ip * 10 + (*q++ - '0');
      if ((unsigned)(*q - '0') <= 9u) {
        ip = ip * 10 + (*q++ - '0');
        if (ip > 100 || (unsigned)(*q - '0') <= 9u) return -1;
      }
    }
  }
  int fp = 0;
  if (*q == '.') {
    ++q;
    unsigned d1 = (unsigned)(*q - '0');
    if (d1 > 9u) return -1;
    fp = (int)d1 * 10;
    ++q;
    unsigned d2 = (unsigned)(*q - '0');
    if (d2 <= 9u) {
      fp += (int)d2;
      ++q;
      if ((unsigned)(*q - '0') <= 9u) return -1;
    }
  }
  const char endc = *q;
  const int k = ip * 100 + fp;
  if (k <= detail_num::CentiFmtTable::kMaxCenti &&
      (endc == ',' || endc == ']' || endc == ' ' || endc == '\n' || endc == '\r' || endc == '\t')) {
    cur = q;
    return k;
  }
  return -1;
}

// Try parsing a rectangular 2D array of finite JSON numbers directly into a compact uint16_t centi-index slab
// (0..10000 => 0.00..100.00, 4x smaller than double, uninitialized allocation + raw pointer writes after row 0),
// automatically promoting to std::vector<double> if any element falls outside the exact centi table.
// Returns false on any non-numeric element, ragged rows, empty array, or syntax edge so caller falls back cleanly.
inline bool tryParseFlatMat2D(JsonReader& r, FlatMat2D& out) {
  const char* const base = r.text().data();
  const size_t n = r.text().size();
  const char* const end = base + n;
  const char* p = base + r.pos();
  if (p >= end || *p != '[') return false;
  ++p;
  auto skipWs = [&] {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  };
  skipWs();
  if (p >= end || *p != '[') return false;
  out.clear();
  out.isCenti = true;
  const auto& centi = detail_num::centiFmtTable();

  for (;;) {
    if (p >= end || *p != '[') return false;
    ++p;
    skipWs();
    if (p >= end || *p == ']') return false;  // empty inner row -> fallback
    const bool firstRow = (out.rows == 0);
    if (!firstRow && (out.rows > SIZE_MAX / out.cols || out.rows * out.cols > SIZE_MAX - out.cols)) return false;
    const size_t rowBase = firstRow ? 0 : (out.rows * out.cols);
    size_t col = 0;

    // Hot path: rows >= 1 in compact uint16_t centi mode — raw pointer writes, no firstRow/isCenti branches per element.
    if (!firstRow && out.isCenti) {
      const size_t cols = out.cols;
      out.ensureCentiCap(rowBase + cols);
      uint16_t* const rowDst = out.centiData.get() + rowBase;
      for (;;) {
        if (p >= end || col >= cols) return false;
        const char ch = *p;
        if ((unsigned)(ch - '0') <= 9u && end - p >= 7) {
          const int k = tryFastCentiToken(p);
          if (k >= 0) {
            rowDst[col++] = (uint16_t)k;
            if (p < end && *p == ',') {
              ++p;
              if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
              continue;
            }
            if (p < end && *p == ']') { ++p; break; }
            skipWs();
            if (p < end && *p == ',') { ++p; skipWs(); continue; }
            if (p < end && *p == ']') { ++p; break; }
            return false;
          }
        } else if (ch != '-' && (unsigned)(ch - '0') > 9u) {
          return false;
        }
        // Slow number inside hot centi row: parse via JsonReader and stay centi if bit-exact, else promote.
        r.setPos((size_t)(p - base));
        const double val = r.readNumber();
        p = base + r.pos();
        bool staysCenti = false;
        int k = 0;
        if (!std::signbit(val) && val >= 0.0 && val <= 100.0) {
          k = (int)(val * 100.0 + 0.5);
          if ((unsigned)k <= (unsigned)detail_num::CentiFmtTable::kMaxCenti && val == centi.exactVal[k]) {
            staysCenti = true;
          }
        }
        if (staysCenti) {
          rowDst[col++] = (uint16_t)k;
        } else {
          const size_t hint = (cols > 0 && cols <= 16384 && cols * cols <= n) ? (cols * cols) : 0;
          out.promoteToDouble(rowBase + col, hint);
          out.data.push_back(val);
          ++col;
          // Finish remaining columns of this row in double mode.
          if (p < end && *p == ',') {
            ++p;
            if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
            goto continue_generic_row;
          }
          if (p < end && *p == ']') { ++p; break; }
          skipWs();
          if (p < end && *p == ',') { ++p; skipWs(); goto continue_generic_row; }
          if (p < end && *p == ']') { ++p; break; }
          return false;
        }
        if (p < end && *p == ',') {
          ++p;
          if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
          continue;
        }
        if (p < end && *p == ']') { ++p; break; }
        skipWs();
        if (p < end && *p == ',') { ++p; skipWs(); continue; }
        if (p < end && *p == ']') { ++p; break; }
        return false;
      }
      if (col != cols) return false;
      if (out.isCenti) out.centiSize = rowBase + cols;
      goto finish_row;
    }

  continue_generic_row:
    for (;;) {
      if (p >= end) return false;
      if (!firstRow && col >= out.cols) return false;
      const char ch = *p;
      int fastK = -1;
      if ((unsigned)(ch - '0') <= 9u && end - p >= 7) {
        fastK = tryFastCentiToken(p);
      } else if (ch != '-' && (unsigned)(ch - '0') > 9u) {
        return false;
      }
      if (fastK >= 0) {
        if (out.isCenti) {
          out.ensureCentiCap(col + 1);
          out.centiData[col] = (uint16_t)fastK;
          out.centiSize = col + 1;
        } else {
          out.data.push_back(centi.exactVal[fastK]);
        }
      } else {
        r.setPos((size_t)(p - base));
        const double val = r.readNumber();
        p = base + r.pos();
        if (out.isCenti) {
          bool staysCenti = false;
          int k = 0;
          if (!std::signbit(val) && val >= 0.0 && val <= 100.0) {
            k = (int)(val * 100.0 + 0.5);
            if ((unsigned)k <= (unsigned)detail_num::CentiFmtTable::kMaxCenti && val == centi.exactVal[k]) {
              staysCenti = true;
            }
          }
          if (staysCenti) {
            out.ensureCentiCap(col + 1);
            out.centiData[col] = (uint16_t)k;
            out.centiSize = col + 1;
          } else {
            out.promoteToDouble(col, 0);
            out.data.push_back(val);
          }
        } else {
          out.data.push_back(val);
        }
      }
      ++col;
      if (p < end && *p == ',') {
        ++p;
        if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
        continue;
      }
      if (p < end && *p == ']') { ++p; break; }
      skipWs();
      if (p < end && *p == ',') { ++p; skipWs(); continue; }
      if (p < end && *p == ']') { ++p; break; }
      return false;
    }
    if (firstRow) {
      out.cols = col;
      // Reserve full N*N matrix in one allocation once row 0 width is known (bounded to avoid OOM on adversarial inputs).
      if (col > 0 && col <= 16384 && col * col <= n) {
        if (out.isCenti) out.reserveCentiExact(col * col);
        else out.data.reserve(col * col);
      }
    } else if (col != out.cols) {
      return false;
    }

  finish_row:
    ++out.rows;
    if (p < end && *p == ',') {
      ++p;
      if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
      continue;
    }
    if (p < end && *p == ']') { r.setPos((size_t)(p + 1 - base)); return true; }
    skipWs();
    if (p < end && *p == ',') { ++p; skipWs(); continue; }
    if (p < end && *p == ']') { r.setPos((size_t)(p + 1 - base)); return true; }
    return false;
  }
}

// Validate and skip a rectangular 2D array of JSON numbers without converting or storing them
// (used when --confidence=summary discards unused 2D matrices like contact_probs).
inline bool trySkipFlatMat2D(JsonReader& r) {
  const char* const base = r.text().data();
  const char* const end = base + r.text().size();
  const char* p = base + r.pos();
  if (p >= end || *p != '[') return false;
  ++p;
  auto skipWs = [&] {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  };
  skipWs();
  if (p >= end || *p != '[') return false;
  size_t rows = 0, cols = 0;
  for (;;) {
    if (p >= end || *p != '[') return false;
    ++p;
    skipWs();
    if (p >= end || *p == ']') return false;
    size_t col = 0;
    for (;;) {
      if (p >= end) return false;
      const char* const numStart = p;
      size_t intDigits = 0;
      bool hasExp = false;
      if (*p == '-') { ++p; if (p >= end) return false; }
      if (*p == '0') {
        ++p;
        if (p < end && (unsigned)(*p - '0') <= 9u) return false;
      } else if ((unsigned)(*p - '1') <= 8u) {
        const char* const intStart = p;
        ++p;
        while (p < end && (unsigned)(*p - '0') <= 9u) ++p;
        intDigits = (size_t)(p - intStart);
      } else {
        return false;
      }
      if (p < end && *p == '.') {
        ++p;
        if (p >= end || (unsigned)(*p - '0') > 9u) return false;
        ++p;
        while (p < end && (unsigned)(*p - '0') <= 9u) ++p;
      }
      if (p < end && (*p == 'e' || *p == 'E')) {
        hasExp = true;
        ++p;
        if (p < end && (*p == '+' || *p == '-')) ++p;
        if (p >= end || (unsigned)(*p - '0') > 9u) return false;
        ++p;
        while (p < end && (unsigned)(*p - '0') <= 9u) ++p;
      }
      if (hasExp || intDigits > 300) {
        const size_t numLen = (size_t)(p - numStart);
        if (numLen >= 64) return false;
        char buf[64];
        std::memcpy(buf, numStart, numLen);
        buf[numLen] = '\0';
        char* endPtr = nullptr;
        const double dv = std::strtod(buf, &endPtr);
        if (endPtr != buf + numLen || !std::isfinite(dv)) return false;
      }
      ++col;
      if (p < end && *p == ',') {
        ++p;
        if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
        continue;
      }
      if (p < end && *p == ']') { ++p; break; }
      skipWs();
      if (p < end && *p == ',') { ++p; skipWs(); continue; }
      if (p < end && *p == ']') { ++p; break; }
      return false;
    }
    if (rows == 0) cols = col;
    else if (col != cols) return false;
    ++rows;
    if (p < end && *p == ',') {
      ++p;
      if (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) skipWs();
      continue;
    }
    if (p < end && *p == ']') { r.setPos((size_t)(p + 1 - base)); return true; }
    skipWs();
    if (p < end && *p == ',') { ++p; skipWs(); continue; }
    if (p < end && *p == ']') { r.setPos((size_t)(p + 1 - base)); return true; }
    return false;
  }
}

inline bool tryParseFastConfDoc(std::string_view text, FastConfDoc& doc, bool summaryOnly = false) {
  if (text.size() < 65536) return false;
  try {
    JsonReader r(text, true);
    r.skipSpace();
    const char* d = r.text().data();
    const size_t n = r.text().size();
    if (r.pos() >= n || d[r.pos()] != '{') return false;
    r.setPos(r.pos() + 1);
    r.skipSpace();
    if (r.pos() < n && d[r.pos()] == '}') {
      r.setPos(r.pos() + 1);
      r.skipSpace();
      return false;
    }
    std::unordered_set<std::string> seenKeys;
    bool anyFlat = false;
    for (;;) {
      r.skipSpace();
      if (r.pos() >= n || d[r.pos()] != '"') return false;
      std::string key = r.readString();
      if (!seenKeys.insert(key).second) return false;  // duplicate key -> fallback for exact strictKeys error
      r.skipSpace();
      if (r.pos() >= n || d[r.pos()] != ':') return false;
      r.setPos(r.pos() + 1);
      r.skipSpace();
      if (r.pos() >= n) return false;
      // Peek whether this top-level value is a 2D array "[[..."
      bool looks2D = false;
      if (d[r.pos()] == '[') {
        size_t p = r.pos() + 1;
        while (p < n && (d[p] == ' ' || d[p] == '\n' || d[p] == '\r' || d[p] == '\t')) ++p;
        if (p < n && d[p] == '[') looks2D = true;
      }
      if (looks2D) {
        const size_t savedPos = r.pos();
        if (summaryOnly && key == "contact_probs") {
          if (trySkipFlatMat2D(r)) {
            anyFlat = true;
          } else {
            r.setPos(savedPos);
            FastConfEntry entry;
            entry.key = std::move(key);
            entry.val = r.readValue();
            doc.entries.push_back(std::move(entry));
          }
        } else {
          FastConfEntry entry;
          entry.key = std::move(key);
          if (tryParseFlatMat2D(r, entry.mat)) {
            entry.isFlat = true;
            anyFlat = true;
            doc.entries.push_back(std::move(entry));
          } else {
            // Not a clean rectangular 2D numeric matrix: rewind cleanly to normal JsonReader.
            r.setPos(savedPos);
            entry.mat.release();
            entry.val = r.readValue();
            doc.entries.push_back(std::move(entry));
          }
        }
      } else {
        FastConfEntry entry;
        entry.key = std::move(key);
        entry.val = r.readValue();
        doc.entries.push_back(std::move(entry));
      }
      r.skipSpace();
      if (r.pos() < n && d[r.pos()] == ',') { r.setPos(r.pos() + 1); continue; }
      if (r.pos() < n && d[r.pos()] == '}') { r.setPos(r.pos() + 1); break; }
      return false;
    }
    r.skipSpace();
    return anyFlat && r.pos() == n;
  } catch (...) {
    return false;
  }
}

inline size_t estimateFlatMatBytes(const FlatMat2D& m) {
  const size_t R = m.rows, C = m.cols;
  if (R == 0 || C == 0) return 2;
  // Sample up to 64 values across the matrix to estimate %.17g output width accurately and avoid multi-MB reallocs.
  const size_t total = R * C;
  const size_t samples = std::min<size_t>(total, 64);
  const size_t step = std::max<size_t>(1, total / samples);
  size_t sampleBytes = 0;
  size_t taken = 0;
  if (m.isCenti && detail_num::centiPackedTable().valid) {
    const auto& packed = detail_num::centiPackedTable();
    const uint16_t* src = m.centiData.get();
    for (size_t idx = 0; idx < total && taken < samples; idx += step, ++taken) {
      sampleBytes += (size_t)packed.exactLen[src[idx]] + 1;
    }
  } else {
    char tmp[64];
    for (size_t idx = 0; idx < total && taken < samples; idx += step, ++taken) {
      const double v = m.at(idx);
      sampleBytes += std::isfinite(v) ? (formatNumberToBuf(v, tmp) + 1) : 16;
    }
  }
  const size_t avgPerElem = std::max<size_t>(2, (sampleBytes + taken - 1) / taken + 2);
  return R * (C * avgPerElem + 3) + 2;
}

inline size_t estimateFastConfDocBytes(const FastConfDoc& doc) {
  size_t est = 2 + doc.entries.size() * 4;
  for (const auto& e : doc.entries) {
    est += e.key.size() + 4;
    if (e.isFlat) est += estimateFlatMatBytes(e.mat);
    else est += estimateDumpSize(e.val);
  }
  return est;
}

// Single-source-of-truth row formatter for FlatMat2D supporting both compact uint16_t centi-index
// lookup (CentiPackedTable) and double fallback, emitting chunks to any sink(const char*, size_t).
template <class EmitFn>
inline void formatFlatMat2DRowsToSink(const FlatMat2D& m, size_t r0, size_t r1, EmitFn&& emit) {
  const size_t C = m.cols;
  char chunk[16384];
  char* p = chunk;
  char* const flushAt = chunk + sizeof(chunk) - 80;
  auto flush = [&] {
    if (p > chunk) {
      emit(chunk, (size_t)(p - chunk));
      p = chunk;
    }
  };
  if (m.isCenti && detail_num::centiPackedTable().valid) {
    const uint8_t* codes = detail_num::centiPackedTable().code;
    const uint16_t* base = m.centiData.get();
    for (size_t i = r0; i < r1; ++i) {
      if (i > 0) *p++ = ',';
      *p++ = '[';
      const uint16_t* row = base + i * C;
      for (size_t j = 0; j < C; ++j) {
        if (j > 0) *p++ = ',';
        const uint16_t k = row[j];
        if (k == 0) {
          *p++ = '0';
        } else {
          p += detail_num::CentiPackedTable::formatCode(k, codes[k], p);
        }
        if (p >= flushAt) flush();
      }
      *p++ = ']';
      if (p >= flushAt) flush();
    }
  } else {
    const auto& tbl = detail_num::centiFmtTable();
    for (size_t i = r0; i < r1; ++i) {
      if (i > 0) *p++ = ',';
      *p++ = '[';
      if (m.isCenti) {
        const uint16_t* row = m.centiData.get() + i * C;
        for (size_t j = 0; j < C; ++j) {
          if (j > 0) *p++ = ',';
          p += formatNumberToBuf(tbl.exactVal[row[j]], p, tbl);
          if (p >= flushAt) flush();
        }
      } else {
        const double* row = m.data.data() + i * C;
        for (size_t j = 0; j < C; ++j) {
          if (j > 0) *p++ = ',';
          p += formatNumberToBuf(row[j], p, tbl);
          if (p >= flushAt) flush();
        }
      }
      *p++ = ']';
      if (p >= flushAt) flush();
    }
  }
  flush();
}

inline void dumpFlatMat2DRows(const FlatMat2D& m, size_t r0, size_t r1, std::string& dst, size_t estBytes) {
  if (estBytes > 0) dst.reserve(dst.size() + estBytes);
  formatFlatMat2DRowsToSink(m, r0, r1, [&](const char* ptr, size_t len) { dst.append(ptr, len); });
}

inline void dumpFlatMat2DInto(const FlatMat2D& m, std::string& out, bool allowParallel) {
  const size_t R = m.rows, C = m.cols;
  const size_t estTotal = estimateFlatMatBytes(m);
  if (allowParallel && R >= 128 && C >= 128) {
    // Warm the lazy centi LUTs before spawning parallel workers.
    (void)detail_num::centiFmtTable();
    (void)detail_num::centiPackedTable();
    const size_t chunkRows = std::max<size_t>(32, (R + 15) / 16);
    const size_t nChunks = (R + chunkRows - 1) / chunkRows;
    const size_t estPerRow = std::max<size_t>(C * 2 + 3, estTotal / R + 1);
    std::vector<std::string> parts(nChunks);
    std::vector<std::exception_ptr> errs(nChunks);
    lf::detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t ch = lo; ch < hi; ++ch) {
        try {
          const size_t r0 = ch * chunkRows;
          const size_t r1 = std::min(R, r0 + chunkRows);
          dumpFlatMat2DRows(m, r0, r1, parts[ch], (r1 - r0) * estPerRow);
        } catch (...) {
          errs[ch] = std::current_exception();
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
  out.reserve(out.size() + estTotal);
  out.push_back('[');
  dumpFlatMat2DRows(m, 0, R, out, 0);
  out.push_back(']');
}

inline std::string dumpFastConfDoc(const FastConfDoc& doc, bool allowParallel) {
  std::string out;
  out.reserve(estimateFastConfDocBytes(doc));
  out.push_back('{');
  for (size_t k = 0; k < doc.entries.size(); ++k) {
    if (k > 0) out.push_back(',');
    dumpStringInto(doc.entries[k].key, out);
    out.push_back(':');
    if (doc.entries[k].isFlat) dumpFlatMat2DInto(doc.entries[k].mat, out, allowParallel);
    else dumpInto(doc.entries[k].val, out, allowParallel);
  }
  out.push_back('}');
  return out;
}

inline void validateJsonFinite(const Json& j) {
  if (j.isNumber()) {
    if (!std::isfinite(j.n)) throw std::runtime_error("Cannot write a nonfinite JSON number");
    return;
  }
  if (j.isArray()) {
    for (const auto& elem : j.a) validateJsonFinite(elem);
    return;
  }
  if (j.isObject()) {
    for (const auto& [k, v] : j.o) {
      (void)k;
      validateJsonFinite(v);
    }
  }
}

inline void validateFastConfDocFinite(const FastConfDoc& doc) {
  for (const auto& e : doc.entries) {
    if (e.isFlat) {
      if (e.mat.isCenti) continue;  // 0..10000 centi indices are unconditionally finite.
      for (double v : e.mat.data) {
        if (!std::isfinite(v)) throw std::runtime_error("Cannot write a nonfinite JSON number");
      }
    } else {
      validateJsonFinite(e.val);
    }
  }
}

// Stream FastConfDoc directly to disk via bounded reused stripe buffers and BufferedFileWriter,
// eliminating multi-hundred-MB output string materialization while validating finiteness before open/truncation.
inline void writeFastConfDocStreaming(const FastConfDoc& doc, const fs::path& path, bool allowParallel) {
  validateFastConfDocFinite(doc);
  // KEEP_SIZE can retain unwritten blocks past EOF. Reserve a lower bound
  // (a digit plus one delimiter per matrix element), not the stripe estimate.
  size_t minBytes = 0;
  for (const auto& e : doc.entries) if (e.isFlat) minBytes += 2 * e.mat.size();
  detail_io::BufferedFileWriter writer(path, minBytes);
  std::string scratch;
  writer.writeChar('{');
  for (size_t k = 0; k < doc.entries.size(); ++k) {
    if (k > 0) writer.writeChar(',');
    scratch.clear();
    dumpStringInto(doc.entries[k].key, scratch);
    scratch.push_back(':');
    writer.writeBytes(scratch.data(), scratch.size());
    if (doc.entries[k].isFlat) {
      const FlatMat2D& m = doc.entries[k].mat;
      const size_t R = m.rows, C = m.cols;
      writer.writeChar('[');
      if (allowParallel && R >= 128 && C >= 128) {
        (void)detail_num::centiFmtTable();
        (void)detail_num::centiPackedTable();
        const size_t nWorkers = std::min<size_t>(std::max<size_t>(1, lf::detail::maxParallelThreads()), 8);
        const size_t estMatBytes = estimateFlatMatBytes(m);
        const size_t estRowBytes = std::max<size_t>(C * 2 + 3, estMatBytes / R);
        // Target ~3 MB per worker stripe to stay bounded while minimizing parallelFor futex barriers.
        const size_t rowsPerStripe = std::clamp<size_t>((3u << 20) / estRowBytes, 64, R);
        const size_t batchRows = nWorkers * rowsPerStripe;
        std::vector<std::string> stripes(nWorkers);
        for (size_t baseRow = 0; baseRow < R; baseRow += batchRows) {
          const size_t batchEnd = std::min(R, baseRow + batchRows);
          const size_t nChunks = (batchEnd - baseRow + rowsPerStripe - 1) / rowsPerStripe;
          std::vector<std::exception_ptr> errs(nChunks);
          lf::detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
            for (size_t ch = lo; ch < hi; ++ch) {
              try {
                const size_t r0 = baseRow + ch * rowsPerStripe;
                const size_t r1 = std::min(batchEnd, r0 + rowsPerStripe);
                stripes[ch].clear();
                dumpFlatMat2DRows(m, r0, r1, stripes[ch], 0);
              } catch (...) {
                errs[ch] = std::current_exception();
              }
            }
          });
          for (auto& err : errs) if (err) std::rethrow_exception(err);
          for (size_t ch = 0; ch < nChunks; ++ch) {
            writer.writeBytes(stripes[ch].data(), stripes[ch].size());
          }
        }
      } else {
        formatFlatMat2DRowsToSink(m, 0, R, [&](const char* ptr, size_t len) { writer.writeBytes(ptr, len); });
      }
      writer.writeChar(']');
    } else {
      scratch.clear();
      dumpInto(doc.entries[k].val, scratch, false);
      writer.writeBytes(scratch.data(), scratch.size());
    }
  }
  writer.writeChar('}');
  writer.close();
}

inline void aggregateFlat(Json& summary, const FastConfDoc& doc, bool hasConfidence, bool allowParallel) {
  const auto* tokEntry = doc.find("token_chain_ids");
  if (!tokEntry || tokEntry->isFlat || !tokEntry->val.isArray())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  const auto& tokens = tokEntry->val.a;
  std::vector<std::string> chains;
  for (const auto& c : tokens) if (std::find(chains.begin(), chains.end(), c.s) == chains.end()) chains.push_back(c.s);
  field(summary, "chain_ids") = array();
  for (const auto& c : chains) field(summary, "chain_ids").a.push_back(value(c));
  for (const auto* k : {"chain_plddt", "chain_pae", "chain_pair_pae", "overall_plddt", "overall_pae"}) field(summary, k) = {};
  if (!hasConfidence) {
    for (const auto* k : {"chain_pair_pae_min", "chain_pair_iptm", "chain_ptm", "chain_iptm"}) field(summary, k) = {};
    return;
  }
  const auto* atomChainsEntry = doc.find("atom_chain_ids");
  const auto* plddtsEntry = doc.find("atom_plddts");
  if (!atomChainsEntry || atomChainsEntry->isFlat || !atomChainsEntry->val.isArray() ||
      !plddtsEntry || plddtsEntry->isFlat || !plddtsEntry->val.isArray())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  const auto& atomChains = atomChainsEntry->val.a;
  const auto& plddts = plddtsEntry->val.a;
  const auto* paeEntry = doc.find("pae");
  const size_t nTok = tokens.size();
  if (!paeEntry || !paeEntry->isFlat || paeEntry->mat.rows != nTok || plddts.size() != atomChains.size())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  if (paeEntry->mat.cols != nTok)
    throw std::runtime_error("PAE must be a square token array");
  auto finishMean = [](double sum, size_t cnt, bool ok, double scale = 1) -> Json {
    if (!ok || cnt == 0 || !std::isfinite(scale) || scale == 0) return {};
    const double rounded = std::round(sum / (double)cnt / scale * 10000) / 10000;
    return std::isfinite(rounded) ? number(rounded) : Json{};
  };
  {
    double sum = 0; bool ok = true;
    for (const auto& p : plddts) {
      if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
      sum += p.n;
    }
    field(summary, "overall_plddt") = finishMean(sum, plddts.size(), ok, 100);
  }
  const size_t nc = chains.size();
  std::unordered_map<std::string_view, size_t> chainIdx;
  chainIdx.reserve(nc);
  for (size_t c = 0; c < nc; ++c) chainIdx[chains[c]] = c;
  std::vector<std::vector<size_t>> chainAtoms(nc), chainTokens(nc);
  {
    std::string_view lastSv;
    size_t lastC = SIZE_MAX;
    bool hasLast = false;
    for (size_t i = 0; i < atomChains.size(); ++i) {
      const std::string& s = atomChains[i].s;
      if (!hasLast || s != lastSv) {
        auto it = chainIdx.find(s);
        lastC = (it != chainIdx.end()) ? it->second : SIZE_MAX;
        lastSv = (it != chainIdx.end()) ? it->first : std::string_view{};
        hasLast = (it != chainIdx.end());
      }
      if (lastC != SIZE_MAX) chainAtoms[lastC].push_back(i);
    }
    hasLast = false;
    for (size_t i = 0; i < nTok; ++i) {
      const std::string& s = tokens[i].s;
      if (!hasLast || s != lastSv) {
        auto it = chainIdx.find(s);
        lastC = (it != chainIdx.end()) ? it->second : SIZE_MAX;
        lastSv = (it != chainIdx.end()) ? it->first : std::string_view{};
        hasLast = (it != chainIdx.end());
      }
      if (lastC != SIZE_MAX) chainTokens[lastC].push_back(i);
    }
  }
  const bool paeIsCenti = paeEntry->mat.isCenti;
  const uint16_t* paeCenti = paeIsCenti ? paeEntry->mat.centiData.get() : nullptr;
  const double* paeExact = detail_num::centiFmtTable().exactVal;
  const double* paeData = paeIsCenti ? nullptr : paeEntry->mat.data.data();
  const size_t nPairs = nc * nc;
  const size_t nTasks = 1 + nPairs;
  std::vector<Json> pairResults(nPairs);
  Json overallPae;
  auto evalTask = [&](size_t lo, size_t hi, size_t) {
    for (size_t task = lo; task < hi; ++task) {
      if (task == 0) {
        double sum = 0; bool ok = true;
        const size_t total = nTok * nTok;
        if (paeIsCenti) {
          for (size_t idx = 0; idx < total; ++idx) sum += paeExact[paeCenti[idx]];
        } else {
          for (size_t idx = 0; idx < total; ++idx) {
            const double v = paeData[idx];
            if (!std::isfinite(v)) { ok = false; break; }
            sum += v;
          }
        }
        overallPae = finishMean(sum, total, ok);
      } else {
        const size_t idx = task - 1;
        const size_t ci = idx / nc, cj = idx % nc;
        const auto& ti = chainTokens[ci];
        const auto& tj = chainTokens[cj];
        double sum = 0; size_t cnt = 0; bool ok = true;
        if (paeIsCenti) {
          for (size_t i : ti) {
            const uint16_t* row = paeCenti + i * nTok;
            for (size_t j : tj) {
              sum += paeExact[row[j]];
              ++cnt;
            }
          }
        } else {
          for (size_t i : ti) {
            const double* row = paeData + i * nTok;
            for (size_t j : tj) {
              const double v = row[j];
              if (!std::isfinite(v)) { ok = false; break; }
              sum += v;
              ++cnt;
            }
            if (!ok) break;
          }
        }
        pairResults[idx] = finishMean(sum, cnt, ok);
      }
    }
  };
  if (allowParallel && nTok >= 256 && nTasks >= 2) lf::detail::parallelFor(nTasks, 1, evalTask);
  else evalTask(0, nTasks, 0);
  field(summary, "overall_pae") = std::move(overallPae);
  Json chainPlddt = array(), chainPae = array(), pair = array();
  for (size_t ci = 0; ci < nc; ++ci) {
    {
      double sum = 0; bool ok = true;
      for (size_t idx : chainAtoms[ci]) {
        const auto& p = plddts[idx];
        if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
        sum += p.n;
      }
      chainPlddt.a.push_back(finishMean(sum, chainAtoms[ci].size(), ok, 100));
    }
    Json row = array();
    row.a.reserve(nc);
    for (size_t cj = 0; cj < nc; ++cj) row.a.push_back(std::move(pairResults[ci * nc + cj]));
    chainPae.a.push_back(row.a[pair.a.size()]); pair.a.push_back(std::move(row));
  }
  field(summary, "chain_plddt") = std::move(chainPlddt);
  field(summary, "chain_pae") = std::move(chainPae);
  field(summary, "chain_pair_pae") = std::move(pair);
}

struct PreparedFile {
  fs::path path;
  std::string text;
  std::unique_ptr<FastConfDoc> fastConf;
  bool fastConfParallel = false;

  PreparedFile() = default;
  PreparedFile(fs::path p, std::string t) : path(std::move(p)), text(std::move(t)) {}
  PreparedFile(fs::path p, std::string t, std::unique_ptr<FastConfDoc> fc, bool par = false)
      : path(std::move(p)), text(std::move(t)), fastConf(std::move(fc)), fastConfParallel(par) {}
};
using PreparedSample = std::vector<PreparedFile>;

inline void commitPreparedSample(PreparedSample& sample) {
  for (auto& f : sample) {
    if (f.fastConf) {
      writeFastConfDocStreaming(*f.fastConf, f.path, f.fastConfParallel);
      f.fastConf.reset();
    } else {
      write(f.path, f.text);
      std::string{}.swap(f.text);
    }
  }
  PreparedSample{}.swap(sample);
}

}  // namespace conf_detail

LF_PART_FN(4) conf_detail::PreparedSample prepareFinalizeOne(
    const Json& job, const Block* annotationSource, const Json* bioemuRef,
    const fs::path& output, const std::string& model, const std::string& physicalityMode = "high_quality",
    bool allowInnerParallel = true, std::mutex* cifMu = nullptr, bool summaryOnly = false)
#if LF_PART_HAS(4)
{
  std::string cifRaw = read(output);
  const fs::path stem = output.parent_path() / output.stem();
  const fs::path fullPath = stem.string() + "_confidences.json", summaryPath = stem.string() + "_summary_confidences.json";
  // Zero-copy mmap large uncompressed confidence JSONs before acquiring cifMu so workers overlap numeric matrix
  // parsing with another worker's CIF tokenization; defer any read(fullPath) error until after cif(cifRaw) for
  // exact error precedence, and always unmap before returning or unlinking fullPath.
  detail_io::MappedReadFile fullMapped;
  std::exception_ptr fullReadErr;
  conf_detail::FastConfDoc fastDoc;
  bool useFastConf = false;
  try {
    fullMapped = detail_io::MappedReadFile::open(fullPath);
    useFastConf = conf_detail::tryParseFastConfDoc(fullMapped.view(), fastDoc, summaryOnly)
        && (model == "bioemu2" || (fastDoc.find("pae") != nullptr && fastDoc.find("pae")->isFlat));
    if (!useFastConf) {
      std::vector<conf_detail::FastConfEntry>{}.swap(fastDoc.entries);
    } else {
      fullMapped.reset();
    }
  } catch (...) {
    fullMapped.reset();
    std::vector<conf_detail::FastConfEntry>{}.swap(fastDoc.entries);
    fullReadErr = std::current_exception();
  }
  Block predicted;
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    predicted = cif(cifRaw);
  }
  std::string{}.swap(cifRaw);
  if (fullReadErr) std::rethrow_exception(fullReadErr);

  Json fullDom;
  if (!useFastConf) {
    fullDom = JsonReader(fullMapped.view(), true).parse();
    fullMapped.reset();
  }
  auto summary = json(read(summaryPath));
  auto& tokens = useFastConf ? fastDoc.fieldJson("token_chain_ids") : field(fullDom, "token_chain_ids");
  if (!tokens.isArray() || tokens.a.empty()) throw std::runtime_error("Native confidence output has no token identities");
  std::vector<std::string> native;
  {
    std::string_view lastId;
    bool hasLastId = false;
    for (const auto& c : tokens.a) {
      const auto id = string(&c, "token chain");
      if (hasLastId && c.s == lastId) continue;
      lastId = c.s;
      hasLastId = true;
      if (std::find(native.begin(), native.end(), id) == native.end()) native.push_back(id);
    }
  }
  const auto chains = mapChains(native, job, model);
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    publishCif(predicted, job, chains);
  }
  {
    std::string_view lastFrom;
    const std::string* lastTo = nullptr;
    bool hasLast = false;
    for (auto& c : tokens.a) {
      if (!hasLast || c.s != lastFrom) {
        auto it = chains.find(c.s);
        if (it == chains.end()) throw std::out_of_range("chains.at");
        lastFrom = it->first;
        lastTo = &it->second;
        hasLast = true;
      }
      if (c.s != *lastTo) c.s = *lastTo;
    }
  }
  auto& resids = useFastConf ? fastDoc.fieldJson("token_res_ids") : field(fullDom, "token_res_ids");
  if (!resids.isArray() || resids.a.size() != tokens.a.size()) throw std::runtime_error("Token residue identities have the wrong length");
  if (!af2(model) && model != "bioemu2") {
    const auto* byChainModel = job.get("modelResidueNumbering");
    const auto* byChainOut = job.get("residueNumbering");
    struct ChainNumCache {
      const Json* modelIds = nullptr;
      const Json* outNums = nullptr;
      std::unordered_map<int, int> idToFirstPos;
      bool hasFastMap = false;
    };
    std::unordered_map<std::string, ChainNumCache> cacheByChain;
    std::string lastChain;
    ChainNumCache* curCache = nullptr;
    for (size_t i = 0; i < resids.a.size(); ++i) {
      const auto& chain = tokens.a[i].s;
      if (!curCache || chain != lastChain) {
        auto [it, fresh] = cacheByChain.try_emplace(chain);
        if (fresh) {
          it->second.modelIds = byChainModel ? byChainModel->get(chain) : nullptr;
          it->second.outNums = byChainOut ? byChainOut->get(chain) : nullptr;
          if (it->second.modelIds && it->second.modelIds->a.size() > 16) {
            const auto& arr = it->second.modelIds->a;
            it->second.idToFirstPos.reserve(arr.size() * 2 + 1);
            for (size_t idx = 0; idx < arr.size(); ++idx) {
              const double vn = arr[idx].n;
              if (std::isfinite(vn) && vn >= (double)INT32_MIN && vn <= (double)INT32_MAX && vn == (double)(int)vn)
                it->second.idToFirstPos.try_emplace((int)vn, (int)idx + 1);
            }
            it->second.hasFastMap = true;
          }
        }
        lastChain = chain;
        curCache = &it->second;
      }
      int id = integer(resids.a[i], "token residue", INT32_MIN), position = id;
      if (const Json* modelIds = curCache->modelIds) {
        if (curCache->hasFastMap) {
          auto fit = curCache->idToFirstPos.find(id);
          if (fit == curCache->idToFirstPos.end()) throw std::runtime_error("Token residue absent from prepared input");
          position = fit->second;
        } else {
          auto p = std::find_if(modelIds->a.begin(), modelIds->a.end(), [&](const auto& v) { return v.n == id; });
          if (p == modelIds->a.end()) throw std::runtime_error("Token residue absent from prepared input");
          position = (int)(p - modelIds->a.begin()) + 1;
        }
      }
      const Json* outNums = curCache->outNums;
      resids.a[i] = number(outNums ? integer(outNums->a.at(static_cast<size_t>(static_cast<int64_t>(position) - 1)), "residueNumbering", INT32_MIN) : position);
    }
  }
  const auto& sites = predicted.at("atom_site");
  const size_t nAtoms = sites.at("id").size();
  const auto itAsym = sites.find("label_asym_id");
  const auto itBfac = sites.find("B_iso_or_equiv");
  const std::vector<std::string>* asymCol = itAsym != sites.end() ? &itAsym->second : nullptr;
  const std::vector<std::string>* bfacCol = itBfac != sites.end() ? &itBfac->second : nullptr;
  const bool isBioemu = (model == "bioemu2");
  Json atomChains = array(), plddts = array();
  atomChains.a.reserve(nAtoms);
  plddts.a.reserve(nAtoms);
  static const std::string kQMark = "?";
  for (size_t i = 0; i < nAtoms; ++i) {
    atomChains.a.push_back(value(asymCol ? asymCol->at(i) : kQMark));
    const std::string& b = bfacCol ? bfacCol->at(i) : kQMark;
    if (isBioemu || absent(b)) {
      plddts.a.emplace_back();
    } else {
      Json& pj = plddts.a.emplace_back();
      pj.kind = Json::Number;
      pj.n = out_detail::parseDoubleFastOrJs(b);
    }
  }
  if (useFastConf) {
    fastDoc.fieldJson("atom_chain_ids") = std::move(atomChains);
    fastDoc.fieldJson("atom_plddts") = std::move(plddts);
    conf_detail::aggregateFlat(summary, fastDoc, !isBioemu, allowInnerParallel);
  } else {
    field(fullDom, "atom_chain_ids") = std::move(atomChains);
    field(fullDom, "atom_plddts") = std::move(plddts);
    aggregate(summary, fullDom, !isBioemu, allowInnerParallel);
  }
  Json physicality;
  if (model == "bioemu2") {
    const auto* topology = bioemuRef ? bioemuRef->get("physicality") : nullptr;
    if (!topology) throw std::runtime_error("Native BioEmu2 input lacks expected physicality topology; rebuild its featurizer");
    out_detail::StringInterner chainIntern(32), atomIntern(128);
    out_detail::SiteCols siteCols;
    siteCols.bind(sites);
    const auto* colX = out_detail::SiteCols::findCol(sites, "Cartn_x");
    const auto* colY = out_detail::SiteCols::findCol(sites, "Cartn_y");
    const auto* colZ = out_detail::SiteCols::findCol(sites, "Cartn_z");
    const size_t nSiteAtoms = sites.at("id").size();
    out_detail::FlatEpMap emittedIdx(nSiteAtoms);
    std::vector<bioemu2::physicality::Point> emittedPts(nSiteAtoms);
    for (size_t i = 0; i < nSiteAtoms; ++i) {
      const auto& author = out_detail::SiteCols::cell(siteCols.authSeq, i);
      const auto& label = out_detail::SiteCols::cell(siteCols.labelSeq, i);
      const int res = out_detail::parseResidueId(absent(author) ? label : author);
      const out_detail::PackedEp key{
          chainIntern.intern(out_detail::SiteCols::cell(siteCols.asym, i)),
          atomIntern.intern(out_detail::SiteCols::cell(siteCols.atomId, i)),
          res};
      emittedPts[i] = {out_detail::parseDoubleFastOrJs(out_detail::SiteCols::cell(colX, i)),
                       out_detail::parseDoubleFastOrJs(out_detail::SiteCols::cell(colY, i)),
                       out_detail::parseDoubleFastOrJs(out_detail::SiteCols::cell(colZ, i))};
      (void)emittedIdx.emplace(key, i);
    }
    const auto* atomKeys = topology->get("atomKeys");
    if (!atomKeys || !atomKeys->isArray())
      throw std::runtime_error("BioEmu2 physicality topology is missing its atom keys");
    std::vector<bioemu2::physicality::Point> coordinates;
    coordinates.reserve(atomKeys->a.size());
    for (const auto& row : atomKeys->a) {
      if (!row.isArray() || row.a.size() < 3 || !row.a[0].isString() || !row.a[2].isString())
        throw std::runtime_error("BioEmu2 physicality topology has an incomplete atom key");
      const int res = integer(row.a.at(1), "physicality residue", INT32_MIN);
      uint32_t cid = 0, aid = 0;
      size_t rowIdx = 0;
      if (chainIntern.lookup(row.a[0].s, cid) && atomIntern.lookup(row.a[2].s, aid) &&
          emittedIdx.find({cid, aid, res}, rowIdx)) {
        coordinates.push_back(emittedPts[rowIdx]);
      } else {
        coordinates.push_back({NAN, NAN, NAN});
      }
    }
    physicality = bioemu2::physicality::check(*topology, coordinates, physicalityMode);
  }
  // Confidence and physicality describe predicted atoms only. An unresolved
  // canonical terminal OXT can still retain its authored annotation endpoint.
  // Validate everything before replacing any native output.
  std::string cifText;
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    if (annotationSource) restoreAnnotations(predicted, *annotationSource, job);
    cifText = out_detail::fastSerializeCif(predicted, "fold", allowInnerParallel && !cifMu);
    predicted.clear();
  }
  std::string fullText;
  std::unique_ptr<conf_detail::FastConfDoc> deferredFastConf;
  if (!summaryOnly) {
    if (useFastConf) {
      conf_detail::validateFastConfDocFinite(fastDoc);
      deferredFastConf = std::make_unique<conf_detail::FastConfDoc>(std::move(fastDoc));
    } else {
      fullText = dump(fullDom, allowInnerParallel);
    }
  }
  std::vector<conf_detail::FastConfEntry>{}.swap(fastDoc.entries);
  fullDom = Json{};
  auto summaryText = dump(summary, false);
  summary = Json{};
  conf_detail::PreparedSample out;
  out.reserve(model == "bioemu2" ? 4 : 3);
  out.push_back({output, std::move(cifText)});
  if (!summaryOnly) {
    if (deferredFastConf) out.push_back({fullPath, {}, std::move(deferredFastConf), allowInnerParallel});
    else out.push_back({fullPath, std::move(fullText)});
  }
  out.push_back({summaryPath, std::move(summaryText)});
  if (model == "bioemu2") out.push_back({stem.string() + "_physicality.json", dump(physicality, false)});
  if (summaryOnly) fs::remove(fullPath);
  return out;
}
#else
;
#endif

inline void finalizeOne(const Json& job, const Block* annotationSource, const Json* bioemuRef,
                        const fs::path& output, const std::string& model, const std::string& physicalityMode = "high_quality",
                        bool allowInnerParallel = true, std::mutex* cifMu = nullptr) {
  auto prepared = prepareFinalizeOne(job, annotationSource, bioemuRef, output, model, physicalityMode, allowInnerParallel, cifMu);
  conf_detail::commitPreparedSample(prepared);
}

// Prepare a BioEmu2 ensemble sidecar CIF (<stem>_sample-<k>.cif), which has no per-sample confidence JSON.
inline conf_detail::PreparedSample prepareFinalizeCifOnly(
    const Json& job, const Block* annotationSource, const fs::path& output, const std::string& model,
    std::mutex* cifMu = nullptr) {
  std::string cifRaw = read(output);
  std::string cifText;
  {
    std::unique_lock<std::mutex> lk;
    if (cifMu) lk = std::unique_lock<std::mutex>(*cifMu);
    auto predicted = cif(cifRaw);
    std::string{}.swap(cifRaw);
    const auto& sites = predicted.at("atom_site");
    std::vector<std::string> native;
    std::string_view lastC;
    bool hasLastC = false;
    for (const auto& c : sites.at("label_asym_id")) {
      if (hasLastC && c == lastC) continue;
      lastC = c;
      hasLastC = true;
      if (std::find(native.begin(), native.end(), c) == native.end()) native.push_back(c);
    }
    publishCif(predicted, job, mapChains(native, job, model));
    if (annotationSource) restoreAnnotations(predicted, *annotationSource, job);
    cifText = out_detail::fastSerializeCif(predicted, "fold", false);
  }
  conf_detail::PreparedSample out;
  out.push_back({output, std::move(cifText)});
  return out;
}

// Finalize a BioEmu2 ensemble sidecar CIF (<stem>_sample-<k>.cif), which has no per-sample confidence JSON.
inline void finalizeCifOnly(const Json& job, const Block* annotationSource, const fs::path& output, const std::string& model) {
  auto prepared = prepareFinalizeCifOnly(job, annotationSource, output, model);
  conf_detail::commitPreparedSample(prepared);
}

inline void finalize(const fs::path& source, const fs::path& output, const std::string& model, const std::string& physicalityMode = "high_quality") {
  const auto job = json(read(source));
  const auto annPath = source.parent_path() / "annotation_source.cif";
  Block ann;
  const Block* annPtr = nullptr;
  if (fs::exists(annPath)) { ann = cif(read(annPath)); annPtr = &ann; }
  Json bioemuRef;
  const Json* refPtr = nullptr;
  if (model == "bioemu2") { bioemuRef = json(read(source.parent_path() / "confidence.template.json")); refPtr = &bioemuRef; }
  finalizeOne(job, annPtr, refPtr, output, model, physicalityMode);
}

struct PreparedDir {
  fs::path jobPath;
  std::vector<std::string> flags;
  std::vector<int> seeds;
};

// Shared prepare-input directory writer used by both `cf-fetch prepare-input`
// and standalone port commands (`cf-af3 --job=input.cif`).
LF_PART_FN(4) PreparedDir prepareToDir(const fs::path& source, const fs::path& out, const Args& args,
                                const std::string& preparedOut = "")
#if LF_PART_HAS(4)
{
  auto prepared = prepare(source, args);
  fs::create_directories(out);
  if (!preparedOut.empty()) {
    if (auto parent = fs::path(preparedOut).parent_path(); !parent.empty()) fs::create_directories(parent);
    auto publicSource = prepared.source;
    if (publicSource.empty()) publicSource["folding_input"] = {
        {"version", {"1"}}, {"mode", {"json"}}, {"json", {dump(prepared.job)}}};
    write(preparedOut, serialize(publicSource));
  }
  PreparedDir info;
  const bool structural = !prepared.source.empty();
  const auto* seeds = prepared.job.get("modelSeeds");
  if (!seeds || !seeds->isArray()) throw std::runtime_error("Prepared job lacks modelSeeds array");
  for (const auto& s : seeds->a) info.seeds.push_back(integer(s, "model seed"));
  if (structural) info.flags.push_back("--annotated-topology");
  if (af2(args.option("family"))) {
    std::vector<std::string> unpaired, paired;
    bool hasPaired = false;
    auto& seqs = field(prepared.job, "sequences");
    if (!seqs.isArray()) throw std::runtime_error("Prepared job lacks sequences array");
    for (auto& entry : seqs.a) {
      if (!entry.isObject() || entry.o.empty() || entry.o[0].first != "protein")
        throw std::runtime_error("AlphaFold 2 folds protein chains only");
      auto& body = entry.o[0].second;
      const auto* ids = body.get("id");
      if (!ids || (!ids->isString() && !ids->isArray()))
        throw std::runtime_error("Protein chain lacks id");
      const size_t copies = ids->isArray() ? ids->a.size() : 1;
      for (size_t copy = 0; copy < copies; ++copy) {
        const auto index = unpaired.size();
        for (const char* key : {"unpairedMsa", "pairedMsa"}) {
          const auto* msa = body.get(key);
          const bool supplied = msa && msa->isString() && !msa->s.empty();
          std::string text;
          if (supplied) {
            text = msa->s;
          } else {
            const auto* seq = body.get("sequence");
            if (!seq || !seq->isString()) throw std::runtime_error("Protein chain lacks sequence");
            text = ">query\n" + seq->s + "\n";
          }
          const auto path = fs::absolute(out / (std::to_string(index) + "_" + key + ".a3m"));
          write(path, text);
          if (std::string(key) == "unpairedMsa") unpaired.push_back(path.string());
          else { paired.push_back(path.string()); hasPaired |= supplied; }
        }
      }
      erase(body, "unpairedMsa"); erase(body, "pairedMsa");
    }
    auto join = [](const std::vector<std::string>& v) {
      std::string s;
      for (const auto& p : v) {
        if (p.find(',') != std::string::npos) throw std::runtime_error("AF2 MSA paths cannot contain commas");
        s += (s.empty() ? "" : ",") + p;
      }
      return s;
    };
    info.flags.push_back("--a3m=" + join(unpaired));
    if (hasPaired) info.flags.push_back("--paired-a3m=" + join(paired));
  }
  Json flags = array();
  for (const auto& f : info.flags) flags.a.push_back(value(f));
  write(out / "featurise-flags.json", dump(flags));
  info.jobPath = out / "job.json";
  write(info.jobPath, dump(prepared.job));
  // Always overwrite the private reference, including for a later JSON job.
  write(out / "annotation_source.cif", serialize(prepared.source));
  return info;
}
#else
;
#endif

inline bool isDigits(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
}
inline bool isAf3SidecarTail(const std::string& tail) {
  if (tail.rfind("sample", 0) == 0) return isDigits(tail.substr(6));
  if (tail.rfind("seed", 0) == 0) {
    const size_t sep = tail.find("_sample", 4);
    return sep != std::string::npos && isDigits(tail.substr(4, sep - 4)) && isDigits(tail.substr(sep + 7));
  }
  return false;
}
inline bool isBioemuSidecarTail(const std::string& tail) {
  return tail.rfind("sample-", 0) == 0 && isDigits(tail.substr(7));
}

// Finalize the primary output CIF plus any multi-sample/multi-seed sidecar CIFs
// in a single pass, parsing job.json and annotation_source.cif once.
inline void finalizeAll(const fs::path& jobPath, const fs::path& output, const std::string& model,
                        const std::string& physicalityMode = "high_quality", ConfidenceMode mode = ConfidenceMode::Full) {
  const auto job = json(read(jobPath));
  const auto annPath = jobPath.parent_path() / "annotation_source.cif";
  Block ann;
  const Block* annPtr = nullptr;
  if (fs::exists(annPath)) { ann = cif(read(annPath)); annPtr = &ann; }
  Json bioemuRef;
  const Json* refPtr = nullptr;
  if (model == "bioemu2") { bioemuRef = json(read(jobPath.parent_path() / "confidence.template.json")); refPtr = &bioemuRef; }
  const bool reduced = mode != ConfidenceMode::Full;
  const auto dir = reduced ? jobPath.parent_path() / "confidence"
                           : (output.parent_path().empty() ? fs::path(".") : output.parent_path());
  const auto primary = reduced ? dir / output.filename() : output;
  const std::string prefix = output.stem().string() + "_";
  std::vector<fs::path> sidecars;
  if (fs::exists(dir)) {
    for (const auto& entry : fs::directory_iterator(dir)) {
      if (!entry.is_regular_file()) continue;
      const std::string fname = entry.path().filename().string();
      if (fname.rfind(prefix, 0) != 0 || entry.path().extension() != ".cif") continue;
      const std::string tail = fname.substr(prefix.size(), fname.size() - prefix.size() - 4);
      // (only this fold's: a sample file older than the job this fold was prepared from is a previous run's, and finalising
      // it again would renumber its residues a second time or refuse after a fold that succeeded)
      if ((model == "bioemu2" ? isBioemuSidecarTail(tail) : isAf3SidecarTail(tail))
          && (reduced || fs::last_write_time(entry.path()) >= fs::last_write_time(jobPath)))
        sidecars.push_back(entry.path());
    }
    std::sort(sidecars.begin(), sidecars.end());
  }
  const bool ranked = mode == ConfidenceMode::Summary && !ef2(model) && !sidecars.empty();
  const auto ranking = prefix + "ranking_scores.csv";
  std::vector<fs::path> extras;
  if (reduced) {
    // Check the complete set before changing even the primary result.
    auto require = [&](const fs::path& name, bool publish) {
      if (!fs::is_regular_file(fs::symlink_status(dir / name)))
        throw std::runtime_error("missing private output " + name.string());
      const auto dest = output.parent_path() / name;
      if (publish) {
        const auto status = fs::symlink_status(dest);
        if (fs::exists(status) && !fs::is_regular_file(status))
          throw std::runtime_error("expected a regular output file " + dest.string());
      }
    };
    if (ranked) require(ranking, true);
    // Optional native scores (EF2 confidence arrays and Boltz affinity) need no remapping.
    if (mode == ConfidenceMode::Summary) for (const auto& entry : fs::directory_iterator(dir)) {
      const auto name = entry.path().filename();
      if ((ef2(model) && name.extension() == ".npy" && name.string().rfind(prefix, 0) == 0) ||
          name == prefix + "affinity.json") {
        require(name, true);
        extras.push_back(name);
      }
    }
    auto check = [&](const fs::path& path) {
      require(path.filename(), true);
      if (mode == ConfidenceMode::Summary) {
        require(path.stem().string() + "_confidences.json", false);
        require(path.stem().string() + "_summary_confidences.json", true);
      }
    };
    check(primary);
    for (const auto& path : sidecars) check(path);
  } else if (sidecars.empty()) {
    finalizeOne(job, annPtr, refPtr, output, model, physicalityMode, true);
    return;
  }
  // Prepare/serialize samples in parallel batches (bounded peak RAM, zero nested parallelFor), then commit writes strictly
  // in sample order up to the first error so no sample at or after a failing sample is ever overwritten on disk.
  // On Windows, UCRT small-string heap locks contend heavily when 5+ threads tokenize CIFs concurrently;
  // serializing only the brief CIF tokenize/publish phases lets workers overlap flat PAE parse/dump cleanly.
  const size_t total = 1 + sidecars.size();
  constexpr size_t kBatchSize = 8;
#ifdef _WIN32
  std::mutex cifMu;
  std::mutex* cifMuPtr = &cifMu;
#else
  std::mutex* cifMuPtr = nullptr;
#endif
  for (size_t base = 0; base < total; base += kBatchSize) {
    const size_t count = std::min(kBatchSize, total - base);
    std::vector<conf_detail::PreparedSample> prepared(count);
    std::vector<std::exception_ptr> errs(count);
    lf::detail::parallelFor(count, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        const size_t i = base + k;
        try {
          const auto& path = i == 0 ? primary : sidecars[i - 1];
          if (mode == ConfidenceMode::None || (i != 0 && model == "bioemu2"))
            prepared[k] = prepareFinalizeCifOnly(job, annPtr, path, model, cifMuPtr);
          else
            prepared[k] = prepareFinalizeOne(job, annPtr, refPtr, path, model, physicalityMode, false, cifMuPtr,
                                             mode == ConfidenceMode::Summary);
          if (reduced)
            for (auto& file : prepared[k]) file.path = output.parent_path() / file.path.filename();
          for (auto& file : prepared[k]) if (file.fastConf) file.fastConfParallel = true;
        } catch (...) {
          errs[k] = std::current_exception();
        }
      }
    });
    for (size_t k = 0; k < count; ++k) {
      if (errs[k]) std::rethrow_exception(errs[k]);
      conf_detail::commitPreparedSample(prepared[k]);
    }
  }
  for (const auto& name : extras)
    fs::copy_file(dir / name, output.parent_path() / name, fs::copy_options::overwrite_existing);
  if (ranked) write(output.parent_path() / ranking, read(dir / ranking));
}
}  // namespace lf::input
