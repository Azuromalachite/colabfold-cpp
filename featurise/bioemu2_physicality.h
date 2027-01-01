// BioEmu2 @7846769's physicality report, matching LocalFold's
// shared/bioemu2/physicality.js. No coordinates are changed or samples removed.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include "bioemu2_steering.h"
#include "input_files.h"
#include "simd_detect.h"

#ifndef LF_BIOEMU2_PHYS_X86_AVX2
#  if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && LF_SIMD_X86_AVX2_CAPABLE
#    define LF_BIOEMU2_PHYS_X86_AVX2 1
#  else
#    define LF_BIOEMU2_PHYS_X86_AVX2 0
#  endif
#endif

#ifndef LF_BIOEMU2_PHYS_X86_AVX512
#  if LF_BIOEMU2_PHYS_X86_AVX2 && LF_SIMD_X86_AVX512_CAPABLE
#    define LF_BIOEMU2_PHYS_X86_AVX512 1
#  else
#    define LF_BIOEMU2_PHYS_X86_AVX512 0
#  endif
#endif

#if LF_BIOEMU2_PHYS_X86_AVX2
#  include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#  define LF_BIOEMU2_PHYS_NO_FMA_CONTRACT __attribute__((optimize("fp-contract=off")))
#  define LF_BIOEMU2_PHYS_RESTRICT __restrict__
#elif defined(__clang__)
#  define LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
#  define LF_BIOEMU2_PHYS_RESTRICT __restrict__
#elif defined(_MSC_VER)
#  define LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
#  define LF_BIOEMU2_PHYS_RESTRICT __restrict
#else
#  define LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
#  define LF_BIOEMU2_PHYS_RESTRICT
#endif

namespace lf::bioemu2::physicality {
using namespace lf::input;
using Pair = std::pair<int, int>;
using Window = std::pair<double, double>;
using Point = std::array<double, 3>;

inline Pair pair(int a, int b) { return std::minmax(a, b); }
inline std::pair<std::string, std::string> pair(std::string a, std::string b) { return std::minmax(a, b); }

inline const std::array<std::string_view, 20>& standards() {
  static constexpr std::array<std::string_view, 20> names = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  return names;
}
inline int standardIndex(std::string_view name) {
  const auto& s = standards();
  auto it = std::lower_bound(s.begin(), s.end(), name);
  return (it != s.end() && *it == name) ? (int)(it - s.begin()) : -1;
}
inline bool standard(std::string_view name) { return standardIndex(name) >= 0; }
inline bool isBackboneAtom(std::string_view s) { return s == "N" || s == "CA" || s == "C" || s == "O"; }
inline bool isLigandName(std::string_view s) {
  return s == "LIG" || (s.size() == 3 && s[0] == 'L' && s[1] == '0' && s[2] >= '1' && s[2] <= '9');
}

struct Reference {
  std::vector<std::string> atoms;
  std::vector<std::pair<std::string, std::string>> side;
  bool hasAtom(std::string_view name) const {
    auto it = std::lower_bound(atoms.begin(), atoms.end(), name);
    return it != atoms.end() && *it == name;
  }
};
inline const std::array<Reference, 20>& references() {
  static const auto refs = [] {
    std::array<Reference, 20> out;
    const auto& names = standards();
    for (size_t i = 0; i < names.size(); ++i) {
      const auto c = parseCcdComponent(standardComponentTexts().at(std::string(names[i])));
      auto& r = out[i];
      for (const auto& a : c.atoms) if (a.element != 1 && a.name != "OXT") r.atoms.push_back(a.name);
      std::sort(r.atoms.begin(), r.atoms.end());
      r.atoms.erase(std::unique(r.atoms.begin(), r.atoms.end()), r.atoms.end());
      for (const auto& b : c.bonds) {
        const auto& a = c.atoms.at(b.from).name;
        const auto& d = c.atoms.at(b.to).name;
        auto key = pair(a, d);
        if (r.hasAtom(a) && r.hasAtom(d) && key != pair("N", "CA") && key != pair("CA", "C") && key != pair("C", "O"))
          r.side.push_back(std::move(key));
      }
      std::sort(r.side.begin(), r.side.end());
      r.side.erase(std::unique(r.side.begin(), r.side.end()), r.side.end());
    }
    return out;
  }();
  return refs;
}

template <class T> inline Json list(const std::vector<T>& values) {
  Json out = array();
  out.a.reserve(values.size());
  for (const auto& v : values) {
    if constexpr (std::is_same_v<T, std::string>) out.a.push_back(value(v));
    else out.a.push_back(number(v));
  }
  return out;
}
inline Json pairs(const std::vector<Pair>& values) {
  Json out = array();
  out.a.reserve(values.size());
  for (auto [a, b] : values) { Json row = array(); row.a = {number(a), number(b)}; out.a.push_back(std::move(row)); }
  return out;
}

// Save the exact consumed topology before GPU execution, including atoms a
// predictor might omit. Coordinates are joined to these identities afterward.
template <class Numbering> inline Json metadata(const Features& f, const Job& job, Numbering numbering) {
  Json out = object();
  field(out, "names") = list(f.names);
  field(out, "labels") = list(f.labels);
  field(out, "residueIdx") = list(f.residueIdx);
  field(out, "atomAsym") = list(f.atomAsym);
  field(out, "element") = list(f.element);
  std::vector<int> positions;
  positions.reserve(f.atomKeys.size());
  for (size_t i = 0; i < f.atomKeys.size(); ++i) positions.push_back(modelPosition(f, i));
  if (positions != f.residueIdx) field(out, "modelResidueIdx") = list(positions);
  field(out, "bonds") = pairs(Graph::bondsOnly(f));
  Json keys = array();
  keys.a.reserve(f.atomKeys.size());
  std::map<std::tuple<std::string, int, std::string>, int> index;
  for (size_t i = 0; i < f.atomKeys.size(); ++i) {
    const auto& [chain, residue, atom] = f.atomKeys[i];
    index[f.atomKeys[i]] = (int)i;
    Json row = array();
    row.a = {value(chain), number(numbering(chain, residue)), value(atom)};
    keys.a.push_back(std::move(row));
  }
  field(out, "atomKeys") = std::move(keys);
  std::vector<Pair> declared;
  const auto rings = ringBonds(job);   // (a cyclic chain's head-to-tail bond is one more: the featuriser declared it)
  for (const auto* edges : {&job.bonds, &job.coordination, &rings})  // (every declared bond, as colabfold-jax reads bonded_atom_pairs)
    for (const auto& [a, b] : *edges) declared.push_back({index.at({a.chain, a.residue, a.atom}), index.at({b.chain, b.residue, b.atom})});
  field(out, "declared") = pairs(declared);
  return out;
}

struct Protein {
  std::vector<int> idx, res, chain, resOf, position;
  std::vector<std::string> names, labels, elements;
  std::vector<Pair> spans, bonds, declared;
  std::vector<uint8_t> isLigand, hasBackbone, atomIsLigand;
  std::vector<int8_t> stdIdx, atomStdIdx;

  explicit Protein(const Json& data) {
    auto requireArray = [&](const char* key) -> const std::vector<Json>& {
      const auto* node = data.get(key);
      if (!node || !node->isArray()) throw std::runtime_error(std::string("Missing physicality ") + key);
      return node->a;
    };
    const auto& all = requireArray("names");
    const size_t nAll = all.size();
    auto requireSameLength = [&](const char* key) -> const std::vector<Json>& {
      const auto& arr = requireArray(key);
      if (arr.size() != nAll) throw std::runtime_error(std::string("Invalid physicality ") + key + " length");
      return arr;
    };
    const auto& allAsym = requireSameLength("atomAsym");
    const auto& allRes = requireSameLength("residueIdx");
    const auto& allLabels = requireSameLength("labels");
    const auto& allElem = requireSameLength("element");
    const auto* model = data.get("modelResidueIdx");
    if (model && (!model->isArray() || model->a.size() != nAll))
      throw std::runtime_error("Invalid physicality model residue positions");
    struct ChainInfo { int firstRes = 0; uint8_t multiRes = 0, hasStd = 0; };
    std::unordered_map<int, ChainInfo> chains;
    int lastChain = 0;
    ChainInfo* lastInfo = nullptr;
    auto getChain = [&](int c) -> ChainInfo* {
      if (lastInfo && lastChain == c) return lastInfo;
      auto [it, inserted] = chains.emplace(c, ChainInfo{});
      (void)inserted;
      lastChain = c;
      lastInfo = &it->second;
      return lastInfo;
    };
    for (size_t i = 0; i < nAll; ++i) {
      if (!all[i].isString()) throw std::runtime_error("physicality atom name must be a string");
      int c = integer(allAsym[i], "physicality chain");
      int r = integer(allRes[i], "physicality residue", INT32_MIN);
      if (!allLabels[i].isString()) throw std::runtime_error("physicality residue label must be a string");
      auto it = chains.find(c);
      if (it == chains.end()) {
        ChainInfo info{r, 0, standard(allLabels[i].s) ? uint8_t{1} : uint8_t{0}};
        auto res = chains.emplace(c, info);
        lastChain = c;
        lastInfo = &res.first->second;
      } else {
        ChainInfo* info = &it->second;
        if (!info->multiRes && r != info->firstRes) info->multiRes = 1;
        if (!info->hasStd && standard(allLabels[i].s)) info->hasStd = 1;
        lastChain = c;
        lastInfo = info;
      }
    }
    std::vector<int> where(nAll, -1);
    const auto& syms = elementSymbols();
    idx.reserve(nAll); names.reserve(nAll); labels.reserve(nAll);
    res.reserve(nAll); chain.reserve(nAll); position.reserve(nAll); elements.reserve(nAll);
    for (size_t i = 0; i < nAll; ++i) {
      int c = (int)allAsym[i].n;
      const ChainInfo* info = getChain(c);
      if (!info->multiRes || !info->hasStd) continue;
      where[i] = (int)idx.size();
      idx.push_back((int)i);
      names.push_back(all[i].s);
      labels.push_back(allLabels[i].s);
      res.push_back((int)allRes[i].n);
      chain.push_back(c);
      position.push_back(model ? integer(model->a[i], "physicality model residue", INT32_MIN) : res.back());
      int z = integer(allElem[i], "physicality element");
      if (z < 0 || (size_t)z > syms.size()) throw std::runtime_error("Invalid physicality element");
      elements.push_back(z ? syms[z - 1] : "X");
    }
    auto readEdges = [&](const char* key) {
      const auto& rows = requireArray(key);
      std::vector<Pair> out;
      out.reserve(rows.size());
      for (const auto& row : rows) {
        if (!row.isArray() || row.a.size() != 2) throw std::runtime_error("Invalid physicality edge");
        int a = integer(row.a[0], "physicality atom"), b = integer(row.a[1], "physicality atom");
        if ((size_t)a >= nAll || (size_t)b >= nAll) throw std::runtime_error("Physicality edge outside topology");
        if (where[a] >= 0 && where[b] >= 0) out.push_back(pair(where[a], where[b]));
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      return out;
    };
    bonds = readEdges("bonds");
    declared = readEdges("declared");
    const int n = (int)idx.size();
    spans.reserve(n / 4 + 1);
    for (int lo = 0, k = 1; k <= n; ++k)
      if (k == n || res[k] != res[lo] || chain[k] != chain[lo]) { spans.push_back({lo, k}); lo = k; }
    resOf.resize(n);
    for (size_t k = 0; k < spans.size(); ++k)
      for (int a = spans[k].first; a < spans[k].second; ++a) resOf[a] = (int)k;
    std::vector<uint8_t> bbMask(spans.size(), 0);
    auto isNamePair = [](std::string_view a, std::string_view b, std::string_view x, std::string_view y) {
      return (a == x && b == y) || (a == y && b == x);
    };
    for (auto [a, b] : bonds) {
      if (resOf[a] != resOf[b]) continue;
      uint8_t& m = bbMask[resOf[a]];
      if (isNamePair(names[a], names[b], "N", "CA")) m |= 1;
      else if (isNamePair(names[a], names[b], "CA", "C")) m |= 2;
      else if (isNamePair(names[a], names[b], "C", "O")) m |= 4;
    }
    isLigand.assign(spans.size(), 0);
    hasBackbone.assign(spans.size(), 0);
    stdIdx.assign(spans.size(), -1);
    atomIsLigand.assign(n, 0);
    atomStdIdx.assign(n, -1);
    for (size_t k = 0; k < spans.size(); ++k) {
      const auto [lo, hi] = spans[k];
      const std::string& lbl = labels[lo];
      const int8_t si = (int8_t)standardIndex(lbl);
      const uint8_t lig = isLigandName(lbl) ? 1 : 0;
      stdIdx[k] = si;
      isLigand[k] = lig;
      hasBackbone[k] = (si >= 0 || bbMask[k] == 7) ? 1 : 0;
      for (int a = lo; a < hi; ++a) {
        if (labels[a] == lbl) { atomStdIdx[a] = si; atomIsLigand[a] = lig; }
        else { atomStdIdx[a] = (int8_t)standardIndex(labels[a]); atomIsLigand[a] = isLigandName(labels[a]) ? 1 : 0; }
      }
    }
  }
};

inline Window window(const Protein& p, int a, int b) {
  std::string_view ea = p.elements[a], eb = p.elements[b];
  if (ea > eb) std::swap(ea, eb);
  if (ea == "S" && eb == "S") return {1.8, 2.25};
  if (ea == "C") {
    if (eb == "C") return {1.1, 1.8};
    if (eb == "N") return {1.1, 1.7};
    if (eb == "O") return {1.0, 1.6};
    if (eb == "S") return {1.55, 2.1};
    if (eb == "SE") return {1.7, 2.25};
  }
  return {1.0, 1.9};
}
inline int maxValence(std::string_view el) {
  if (el.size() == 1) {
    if (el[0] == 'O') return 2;
    if (el[0] == 'S') return 6;
    if (el[0] == 'P') return 5;
  }
  return 4;
}

inline uint8_t elemCode(std::string_view el) {
  if (el.size() == 1) {
    switch (el[0]) {
      case 'C': return 1;
      case 'N': return 2;
      case 'O': return 3;
      case 'S': return 4;
      case 'P': return 6;
      default: return 0;
    }
  }
  if (el.size() == 2 && el[0] == 'S' && el[1] == 'E') return 5;
  return 0;
}
inline Window windowFromCodes(uint8_t ea, uint8_t eb) {
  if (ea == 4 && eb == 4) return {1.8, 2.25};
  if (ea > eb) std::swap(ea, eb);
  if (ea == 1) {
    switch (eb) {
      case 1: return {1.1, 1.8};
      case 2: return {1.1, 1.7};
      case 3: return {1.0, 1.6};
      case 4: return {1.55, 2.1};
      case 5: return {1.7, 2.25};
      default: break;
    }
  }
  return {1.0, 1.9};
}
inline double maxNeighborHi(uint8_t ea, uint8_t eb) {
  if (ea == 4 && eb == 4) return 2.25;
  if (ea > eb) std::swap(ea, eb);
  if (ea == 1) {
    if (eb == 4) return 2.1;
    if (eb == 5) return 2.25;
  }
  return 2.0;
}
inline int maxValenceCode(uint8_t code) {
  if (code == 3) return 2;
  if (code == 4) return 6;
  if (code == 6) return 5;
  return 4;
}
struct ChainPrev {
  std::unordered_map<int, int> map;
  int lastCh = 0;
  int lastVal = -1;
  bool hasLast = false;
  int find(int ch) const {
    if (hasLast && lastCh == ch) return lastVal;
    const auto it = map.find(ch);
    return it == map.end() ? -1 : it->second;
  }
  void set(int ch, int val) {
    map[ch] = val;
    lastCh = ch;
    lastVal = val;
    hasLast = true;
  }
  void erase(int ch) {
    map.erase(ch);
    if (hasLast && lastCh == ch) hasLast = false;
  }
};

using Stats = std::map<std::string, int>;

inline Stats topology(const Protein& p) {
  struct EdgeSlot {
    int r1 = 0, r2 = 0;
    std::string_view a1{}, a2{};
    uint8_t flags = 0;  // 0=empty, 1=expected, 2=extra current, 3=matched
  };
  auto hashView = [](std::string_view s) -> uint64_t {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ULL; }
    return h;
  };
  auto hashEdge = [&](int r1, std::string_view a1, int r2, std::string_view a2) -> size_t {
    uint64_t h = (uint64_t)(uint32_t)r1 * 0x9e3779b97f4a7c15ULL ^
                 ((uint64_t)(uint32_t)r2 * 0xbf58476d1ce4e5b9ULL) ^
                 (hashView(a1) * 0x94d049bb133111ebULL) ^
                 (hashView(a2) * 0xd6e8feb86659fd93ULL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return (size_t)h;
  };
  // Single O(B) open-addressed symmetric-difference table (no sort of expected/current).
  size_t est = p.bonds.size() + p.declared.size() + p.spans.size() * 4 + 32;
  size_t cap = 64;
  while (cap < est * 2) cap <<= 1;
  std::vector<EdgeSlot> table(cap);
  size_t used = 0;
  int expectedCount = 0, matchedCount = 0, extraCount = 0;
  auto rehash = [&]() {
    std::vector<EdgeSlot> next(cap * 2);
    const size_t nmask = next.size() - 1;
    for (const auto& s : table) {
      if (!s.flags) continue;
      size_t idx = hashEdge(s.r1, s.a1, s.r2, s.a2) & nmask;
      while (next[idx].flags) idx = (idx + 1) & nmask;
      next[idx] = s;
    }
    table.swap(next);
    cap *= 2;
  };
  auto addExpected = [&](int r1, std::string_view a1, int r2, std::string_view a2) {
    if (r1 > r2 || (r1 == r2 && a1 > a2)) { std::swap(r1, r2); std::swap(a1, a2); }
    if ((used + 1) * 2 > cap) rehash();
    const size_t mask = cap - 1;
    size_t idx = hashEdge(r1, a1, r2, a2) & mask;
    while (table[idx].flags) {
      const auto& s = table[idx];
      if (s.r1 == r1 && s.r2 == r2 && s.a1 == a1 && s.a2 == a2) return;
      idx = (idx + 1) & mask;
    }
    table[idx] = {r1, r2, a1, a2, 1};
    ++used;
    ++expectedCount;
  };
  auto addCurrent = [&](int r1, std::string_view a1, int r2, std::string_view a2, bool isStdPair) {
    if (r1 > r2 || (r1 == r2 && a1 > a2)) { std::swap(r1, r2); std::swap(a1, a2); }
    const size_t mask = cap - 1;
    size_t idx = hashEdge(r1, a1, r2, a2) & mask;
    while (table[idx].flags) {
      auto& s = table[idx];
      if (s.r1 == r1 && s.r2 == r2 && s.a1 == a1 && s.a2 == a2) {
        if (s.flags == 1) { s.flags = 3; ++matchedCount; }
        return;
      }
      idx = (idx + 1) & mask;
    }
    if (!isStdPair) return;
    if ((used + 1) * 2 > cap) {
      rehash();
      const size_t nmask = cap - 1;
      idx = hashEdge(r1, a1, r2, a2) & nmask;
      while (table[idx].flags) idx = (idx + 1) & nmask;
    }
    table[idx] = {r1, r2, a1, a2, 2};
    ++used;
    ++extraCount;
  };

  int duplicates = 0, mismatch = 0;
  std::vector<std::string_view> have;
  have.reserve(24);
  ChainPrev previous;
  const auto& refs = references();
  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    int c = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(c); continue; }
    have.clear();
    for (int a = lo; a < hi; ++a) have.push_back(p.names[a]);
    std::sort(have.begin(), have.end());
    have.erase(std::unique(have.begin(), have.end()), have.end());
    duplicates += (int)have.size() != hi - lo;
    const int si = p.stdIdx[k];
    if (si >= 0) {
      const auto& refAtoms = refs[si].atoms;
      bool eq = have.size() == refAtoms.size();
      for (size_t i = 0; eq && i < have.size(); ++i) eq = (have[i] == refAtoms[i]);
      mismatch += !eq;
    }
    if (p.hasBackbone[k]) {
      const int rk = (int)k;
      addExpected(rk, "N", rk, "CA");
      addExpected(rk, "CA", rk, "C");
      addExpected(rk, "C", rk, "O");
      if (si >= 0)
        for (const auto& [a, b] : refs[si].side) addExpected(rk, a, rk, b);
      const int prevR = previous.find(c);
      if (prevR >= 0 && p.position[lo] == p.position[p.spans[prevR].first] + 1LL)
        addExpected(prevR, "C", rk, "N");
      previous.set(c, rk);
    } else previous.erase(c);
  }
  for (auto [a, b] : p.declared)
    if (p.atomStdIdx[a] >= 0 && p.atomStdIdx[b] >= 0)
      addExpected(p.resOf[a], p.names[a], p.resOf[b], p.names[b]);
  for (auto [a, b] : p.bonds) {
    const int ra = p.resOf[a], rb = p.resOf[b];
    const bool isStdPair = p.atomStdIdx[a] >= 0 && p.atomStdIdx[b] >= 0 && !p.atomIsLigand[a] && !p.atomIsLigand[b];
    addCurrent(ra, p.names[a], rb, p.names[b], isStdPair);
  }
  const int different = (expectedCount - matchedCount) + extraCount;
  return {{"duplicate_atoms", duplicates}, {"atoms_mismatch", mismatch}, {"bonds_mismatch", different}};
}

inline double distance2(const std::vector<Point>& c, int a, int b) {
  const double dx = c[a][0] - c[b][0], dy = c[a][1] - c[b][1], dz = c[a][2] - c[b][2];
  return dx * dx + dy * dy + dz * dz;
}

namespace detail {

struct PairHit {
  int u;
  int v;
  double d;
};

using FlushHitsFn = void (*)(void*, const PairHit*, int);

struct CellI64 {
  int64_t x, y, z;
  bool operator==(const CellI64& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct SlotI64 {
  CellI64 key{0, 0, 0};
  int start = 0;
  int count = 0;
};

inline size_t hashCellI64(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ULL ^
               ((uint64_t)y * 0xbf58476d1ce4e5b9ULL) ^
               ((uint64_t)z * 0x94d049bb133111ebULL);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  return (size_t)h;
}

// Standalone noinline probe so CSE cannot reuse d0*d0 or d1*d1 across expressions.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline double probeDistSumSq2(double d0, double d1) noexcept {
  return d0 * d0 + d1 * d1;
}

// Detect whether this translation unit contracts a*b+c to FMA, and which operand
// order it chooses for dx*dx + dy*dy. Invariant across all 4 IEEE-754 rounding modes.
inline int detectDistFmaMode() noexcept {
  volatile double va = 1.0 + 0x1p-27;
  volatile double vb = 1.0 + 0x1p-27;
  volatile double vc = -(1.0 + 0x1p-26);
  const double a = va, b = vb, c = vc;
  if ((a * b + c) != 0x1p-54) return 0;
  static constexpr double kPairs[2][2] = {
      {1.0 + 0x1p-27, 0x1.4p-27},
      {1.0 + 0x1.8p-27, 0x1.8p-27}};
  for (const auto& pr : kPairs) {
    volatile double vd0 = pr[0], vd1 = pr[1];
    const double d0 = vd0, d1 = vd1;
    const double s = probeDistSumSq2(d0, d1);
    const double m1 = std::fma(d0, d0, d1 * d1);
    const double m2 = std::fma(d1, d1, d0 * d0);
    if (m1 != m2) return (s == m1) ? 1 : 2;
  }
  return 1;
}

inline int cachedDistFmaMode() noexcept {
  static const int mode = detectDistFmaMode();
  return mode;
}

// Runtime SIMD tier cap override (-1 = auto, 0 = scalar, 1 = AVX2, 2 = AVX-512F).
// Hardware CPU feature checks are always enforced: capping never enables an unsupported ISA.
inline int& cellSimdTierOverride() noexcept {
  static int cap = -1;
  return cap;
}

inline bool hasAvx2WithFma() noexcept {
#if LF_BIOEMU2_PHYS_X86_AVX2
  return lf::detail::hasAvx2() && (__builtin_cpu_supports("fma") != 0);
#else
  return false;
#endif
}

inline int cellSimdTier() noexcept {
  const int cap = cellSimdTierOverride();
  const int maxTier = (cap >= 0) ? cap : 2;
#if LF_BIOEMU2_PHYS_X86_AVX512
  if (maxTier >= 2 && lf::detail::hasAvx512F()) return 2;
#endif
#if LF_BIOEMU2_PHYS_X86_AVX2
  if (maxTier >= 1 && (cachedDistFmaMode() == 0 ? lf::detail::hasAvx2() : hasAvx2WithFma())) return 1;
#endif
  (void)maxTier;
  return 0;
}

inline const char* activeCellSimdTierName() noexcept {
  const int t = cellSimdTier();
  if (t >= 2) return "AVX-512F";
  if (t == 1) return "AVX2";
  return "scalar";
}

static constexpr int kHitBufCap = 512;

static constexpr int kFwd13[13][3] = {
    {0, 0, 1},
    {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
    {1, -1, -1}, {1, -1, 0}, {1, -1, 1},
    {1, 0, -1}, {1, 0, 0}, {1, 0, 1},
    {1, 1, -1}, {1, 1, 0}, {1, 1, 1}};

#define LF_B2P_SETUP_U_SCALAR const double ux = gx[i], uy = gy[i], uz = gz[i];
#define LF_B2P_SLICE_SCALAR_NOFMA(JBEG, JEND) do { \
  for (int _j = (JBEG); _j < (JEND); ++_j) { \
    const double _dx = ux - gx[_j], _dy = uy - gy[_j], _dz = uz - gz[_j]; \
    const double _d = (_dx * _dx + _dy * _dy) + _dz * _dz; \
    if (_d <= maxD2) { \
      if (nHits == kHitBufCap) { flush(ctx, hits, nHits); nHits = 0; } \
      hits[nHits++] = {u, gidx[_j], _d}; \
    } \
  } \
} while (0)
#define LF_B2P_SLICE_SCALAR_FMA(JBEG, JEND) do { \
  for (int _j = (JBEG); _j < (JEND); ++_j) { \
    const double _dx = ux - gx[_j], _dy = uy - gy[_j], _dz = uz - gz[_j]; \
    const double _d = std::fma(_dz, _dz, (FmaOrder == 1) ? std::fma(_dx, _dx, _dy * _dy) : std::fma(_dy, _dy, _dx * _dx)); \
    if (_d <= maxD2) { \
      if (nHits == kHitBufCap) { flush(ctx, hits, nHits); nHits = 0; } \
      hits[nHits++] = {u, gidx[_j], _d}; \
    } \
  } \
} while (0)

#define LF_B2P_DENSE_GRID_LOOP(SETUP_U, SCREEN_SLICE) do { \
  PairHit hits[kHitBufCap]; \
  int nHits = 0; \
  for (size_t oi = 0; oi < nOcc; ++oi) { \
    const uint32_t c = occCells[oi]; \
    const int s0 = cellOff[c], s1 = cellOff[c + 1]; \
    const int zEnd = cellOff[c + 2]; \
    for (int i = s0; i < s1; ++i) { \
      if (i + 1 >= zEnd) break; \
      const int u = gidx[i]; \
      SETUP_U \
      SCREEN_SLICE(i + 1, zEnd); \
    } \
    const int rBeg[4] = {cellOff[c + sy - 1], cellOff[c + sx - sy - 1], \
                         cellOff[c + sx - 1], cellOff[c + sx + sy - 1]}; \
    const int rEnd[4] = {cellOff[c + sy + 2], cellOff[c + sx - sy + 2], \
                         cellOff[c + sx + 2], cellOff[c + sx + sy + 2]}; \
    for (int r = 0; r < 4; ++r) { \
      const int n0 = rBeg[r], n1 = rEnd[r]; \
      if (n0 >= n1) continue; \
      for (int i = s0; i < s1; ++i) { \
        const int u = gidx[i]; \
        SETUP_U \
        SCREEN_SLICE(n0, n1); \
      } \
    } \
  } \
  if (nHits) flush(ctx, hits, nHits); \
} while (0)

#define LF_B2P_HASH_GRID_LOOP(SETUP_U, SCREEN_SLICE) do { \
  PairHit hits[kHitBufCap]; \
  int nHits = 0; \
  for (size_t ui = 0; ui < nUsed; ++ui) { \
    const auto& slot = table[usedSlots[ui]]; \
    const int s0 = slot.start, s1 = s0 + slot.count; \
    for (int i = s0; i < s1; ++i) { \
      if (i + 1 >= s1) break; \
      const int u = gidx[i]; \
      SETUP_U \
      SCREEN_SLICE(i + 1, s1); \
    } \
    const int64_t cx = slot.key.x, cy = slot.key.y, cz = slot.key.z; \
    for (int k = 0; k < 13; ++k) { \
      const int64_t nx = cx + kFwd13[k][0], ny = cy + kFwd13[k][1], nz = cz + kFwd13[k][2]; \
      size_t ns = hashCellI64(nx, ny, nz) & mask; \
      while (table[ns].count && !(table[ns].key.x == nx && table[ns].key.y == ny && table[ns].key.z == nz)) \
        ns = (ns + 1) & mask; \
      if (!table[ns].count) continue; \
      const int n0 = table[ns].start, n1 = n0 + table[ns].count; \
      for (int i = s0; i < s1; ++i) { \
        const int u = gidx[i]; \
        SETUP_U \
        SCREEN_SLICE(n0, n1); \
      } \
    } \
  } \
  if (nHits) flush(ctx, hits, nHits); \
} while (0)

LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenDenseGridScalarNoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const int* LF_BIOEMU2_PHYS_RESTRICT cellOff, const uint32_t* LF_BIOEMU2_PHYS_RESTRICT occCells,
    size_t nOcc, uint32_t sy, uint32_t sx, double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  LF_B2P_DENSE_GRID_LOOP(LF_B2P_SETUP_U_SCALAR, LF_B2P_SLICE_SCALAR_NOFMA);
}

template <int FmaOrder>
inline void screenDenseGridScalarFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const int* LF_BIOEMU2_PHYS_RESTRICT cellOff, const uint32_t* LF_BIOEMU2_PHYS_RESTRICT occCells,
    size_t nOcc, uint32_t sy, uint32_t sx, double maxD2, FlushHitsFn flush, void* ctx) {
  LF_B2P_DENSE_GRID_LOOP(LF_B2P_SETUP_U_SCALAR, LF_B2P_SLICE_SCALAR_FMA);
}

LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenHashGridScalarNoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const SlotI64* LF_BIOEMU2_PHYS_RESTRICT table, size_t mask,
    const uint32_t* LF_BIOEMU2_PHYS_RESTRICT usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  LF_B2P_HASH_GRID_LOOP(LF_B2P_SETUP_U_SCALAR, LF_B2P_SLICE_SCALAR_NOFMA);
}

template <int FmaOrder>
inline void screenHashGridScalarFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const SlotI64* LF_BIOEMU2_PHYS_RESTRICT table, size_t mask,
    const uint32_t* LF_BIOEMU2_PHYS_RESTRICT usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
  LF_B2P_HASH_GRID_LOOP(LF_B2P_SETUP_U_SCALAR, LF_B2P_SLICE_SCALAR_FMA);
}

LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenSliceScalarNoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  PairHit hits[kHitBufCap];
  int nHits = 0;
  LF_B2P_SLICE_SCALAR_NOFMA(jBeg, jEnd);
  if (nHits) flush(ctx, hits, nHits);
}

template <int FmaOrder>
inline void screenSliceScalarFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
  PairHit hits[kHitBufCap];
  int nHits = 0;
  LF_B2P_SLICE_SCALAR_FMA(jBeg, jEnd);
  if (nHits) flush(ctx, hits, nHits);
}

#if LF_BIOEMU2_PHYS_X86_AVX2
#define LF_B2P_SETUP_U_AVX2 \
  const __m256d vux = _mm256_set1_pd(gx[i]), vuy = _mm256_set1_pd(gy[i]), vuz = _mm256_set1_pd(gz[i]);
#define LF_B2P_SLICE_AVX2_IMPL(JBEG, JEND, COMPUTE_VD) do { \
  for (int _j = (JBEG); _j < (JEND); _j += 4) { \
    const __m256d _dx = _mm256_sub_pd(vux, _mm256_loadu_pd(gx + _j)); \
    const __m256d _dy = _mm256_sub_pd(vuy, _mm256_loadu_pd(gy + _j)); \
    const __m256d _dz = _mm256_sub_pd(vuz, _mm256_loadu_pd(gz + _j)); \
    const __m256d _vd = (COMPUTE_VD); \
    unsigned _m = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(_vd, vMaxD2, _CMP_LE_OQ)); \
    const int _rem = (JEND) - _j; \
    if (_rem < 4) _m &= (1u << _rem) - 1u; \
    if (_m) { \
      if (nHits > kHitBufCap - 4) { flush(ctx, hits, nHits); nHits = 0; } \
      alignas(32) double _dbuf[4]; \
      _mm256_store_pd(_dbuf, _vd); \
      do { \
        const int _lane = __builtin_ctz(_m); \
        _m &= _m - 1u; \
        hits[nHits++] = {u, gidx[_j + _lane], _dbuf[_lane]}; \
      } while (_m); \
    } \
  } \
} while (0)
#define LF_B2P_SLICE_AVX2_NOFMA(JBEG, JEND) LF_B2P_SLICE_AVX2_IMPL( \
    JBEG, JEND, \
    _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_dx, _dx), _mm256_mul_pd(_dy, _dy)), _mm256_mul_pd(_dz, _dz)))
#define LF_B2P_SLICE_AVX2_FMA(JBEG, JEND) LF_B2P_SLICE_AVX2_IMPL( \
    JBEG, JEND, \
    _mm256_fmadd_pd(_dz, _dz, \
                    (FmaOrder == 1) ? _mm256_fmadd_pd(_dx, _dx, _mm256_mul_pd(_dy, _dy)) \
                                    : _mm256_fmadd_pd(_dy, _dy, _mm256_mul_pd(_dx, _dx))))

__attribute__((target("avx2"), noinline)) LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenDenseGridAvx2NoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const int* LF_BIOEMU2_PHYS_RESTRICT cellOff, const uint32_t* LF_BIOEMU2_PHYS_RESTRICT occCells,
    size_t nOcc, uint32_t sy, uint32_t sx, double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  const __m256d vMaxD2 = _mm256_set1_pd(maxD2);
  LF_B2P_DENSE_GRID_LOOP(LF_B2P_SETUP_U_AVX2, LF_B2P_SLICE_AVX2_NOFMA);
}

template <int FmaOrder>
__attribute__((target("avx2,fma"), noinline))
inline void screenDenseGridAvx2Fma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const int* LF_BIOEMU2_PHYS_RESTRICT cellOff, const uint32_t* LF_BIOEMU2_PHYS_RESTRICT occCells,
    size_t nOcc, uint32_t sy, uint32_t sx, double maxD2, FlushHitsFn flush, void* ctx) {
  const __m256d vMaxD2 = _mm256_set1_pd(maxD2);
  LF_B2P_DENSE_GRID_LOOP(LF_B2P_SETUP_U_AVX2, LF_B2P_SLICE_AVX2_FMA);
}

__attribute__((target("avx2"), noinline)) LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenHashGridAvx2NoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const SlotI64* LF_BIOEMU2_PHYS_RESTRICT table, size_t mask,
    const uint32_t* LF_BIOEMU2_PHYS_RESTRICT usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  const __m256d vMaxD2 = _mm256_set1_pd(maxD2);
  LF_B2P_HASH_GRID_LOOP(LF_B2P_SETUP_U_AVX2, LF_B2P_SLICE_AVX2_NOFMA);
}

template <int FmaOrder>
__attribute__((target("avx2,fma"), noinline))
inline void screenHashGridAvx2Fma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const SlotI64* LF_BIOEMU2_PHYS_RESTRICT table, size_t mask,
    const uint32_t* LF_BIOEMU2_PHYS_RESTRICT usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
  const __m256d vMaxD2 = _mm256_set1_pd(maxD2);
  LF_B2P_HASH_GRID_LOOP(LF_B2P_SETUP_U_AVX2, LF_B2P_SLICE_AVX2_FMA);
}

__attribute__((target("avx2"), noinline)) LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenSliceAvx2NoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  PairHit hits[kHitBufCap];
  int nHits = 0;
  const __m256d vux = _mm256_set1_pd(ux), vuy = _mm256_set1_pd(uy), vuz = _mm256_set1_pd(uz);
  const __m256d vMaxD2 = _mm256_set1_pd(maxD2);
  LF_B2P_SLICE_AVX2_NOFMA(jBeg, jEnd);
  if (nHits) flush(ctx, hits, nHits);
}

template <int FmaOrder>
__attribute__((target("avx2,fma"), noinline))
inline void screenSliceAvx2Fma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
  PairHit hits[kHitBufCap];
  int nHits = 0;
  const __m256d vux = _mm256_set1_pd(ux), vuy = _mm256_set1_pd(uy), vuz = _mm256_set1_pd(uz);
  const __m256d vMaxD2 = _mm256_set1_pd(maxD2);
  LF_B2P_SLICE_AVX2_FMA(jBeg, jEnd);
  if (nHits) flush(ctx, hits, nHits);
}
#endif

#if LF_BIOEMU2_PHYS_X86_AVX512
#define LF_B2P_SETUP_U_AVX512 \
  const __m512d vux = _mm512_set1_pd(gx[i]), vuy = _mm512_set1_pd(gy[i]), vuz = _mm512_set1_pd(gz[i]);
#define LF_B2P_SLICE_AVX512_IMPL(JBEG, JEND, COMPUTE_VD) do { \
  for (int _j = (JBEG); _j < (JEND); _j += 8) { \
    const __m512d _dx = _mm512_sub_pd(vux, _mm512_loadu_pd(gx + _j)); \
    const __m512d _dy = _mm512_sub_pd(vuy, _mm512_loadu_pd(gy + _j)); \
    const __m512d _dz = _mm512_sub_pd(vuz, _mm512_loadu_pd(gz + _j)); \
    const __m512d _vd = (COMPUTE_VD); \
    unsigned _m = (unsigned)_mm512_cmp_pd_mask(_vd, vMaxD2, _CMP_LE_OQ); \
    const int _rem = (JEND) - _j; \
    if (_rem < 8) _m &= (1u << _rem) - 1u; \
    if (_m) { \
      if (nHits > kHitBufCap - 8) { flush(ctx, hits, nHits); nHits = 0; } \
      alignas(64) double _dbuf[8]; \
      _mm512_store_pd(_dbuf, _vd); \
      do { \
        const int _lane = __builtin_ctz(_m); \
        _m &= _m - 1u; \
        hits[nHits++] = {u, gidx[_j + _lane], _dbuf[_lane]}; \
      } while (_m); \
    } \
  } \
} while (0)
#define LF_B2P_SLICE_AVX512_NOFMA(JBEG, JEND) LF_B2P_SLICE_AVX512_IMPL( \
    JBEG, JEND, \
    _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(_dx, _dx), _mm512_mul_pd(_dy, _dy)), _mm512_mul_pd(_dz, _dz)))
#define LF_B2P_SLICE_AVX512_FMA(JBEG, JEND) LF_B2P_SLICE_AVX512_IMPL( \
    JBEG, JEND, \
    _mm512_fmadd_pd(_dz, _dz, \
                    (FmaOrder == 1) ? _mm512_fmadd_pd(_dx, _dx, _mm512_mul_pd(_dy, _dy)) \
                                    : _mm512_fmadd_pd(_dy, _dy, _mm512_mul_pd(_dx, _dx))))

__attribute__((target("avx512f"), noinline)) LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenDenseGridAvx512NoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const int* LF_BIOEMU2_PHYS_RESTRICT cellOff, const uint32_t* LF_BIOEMU2_PHYS_RESTRICT occCells,
    size_t nOcc, uint32_t sy, uint32_t sx, double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  const __m512d vMaxD2 = _mm512_set1_pd(maxD2);
  LF_B2P_DENSE_GRID_LOOP(LF_B2P_SETUP_U_AVX512, LF_B2P_SLICE_AVX512_NOFMA);
}

template <int FmaOrder>
__attribute__((target("avx512f"), noinline))
inline void screenDenseGridAvx512Fma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const int* LF_BIOEMU2_PHYS_RESTRICT cellOff, const uint32_t* LF_BIOEMU2_PHYS_RESTRICT occCells,
    size_t nOcc, uint32_t sy, uint32_t sx, double maxD2, FlushHitsFn flush, void* ctx) {
  const __m512d vMaxD2 = _mm512_set1_pd(maxD2);
  LF_B2P_DENSE_GRID_LOOP(LF_B2P_SETUP_U_AVX512, LF_B2P_SLICE_AVX512_FMA);
}

__attribute__((target("avx512f"), noinline)) LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenHashGridAvx512NoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const SlotI64* LF_BIOEMU2_PHYS_RESTRICT table, size_t mask,
    const uint32_t* LF_BIOEMU2_PHYS_RESTRICT usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  const __m512d vMaxD2 = _mm512_set1_pd(maxD2);
  LF_B2P_HASH_GRID_LOOP(LF_B2P_SETUP_U_AVX512, LF_B2P_SLICE_AVX512_NOFMA);
}

template <int FmaOrder>
__attribute__((target("avx512f"), noinline))
inline void screenHashGridAvx512Fma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    const SlotI64* LF_BIOEMU2_PHYS_RESTRICT table, size_t mask,
    const uint32_t* LF_BIOEMU2_PHYS_RESTRICT usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
  const __m512d vMaxD2 = _mm512_set1_pd(maxD2);
  LF_B2P_HASH_GRID_LOOP(LF_B2P_SETUP_U_AVX512, LF_B2P_SLICE_AVX512_FMA);
}

__attribute__((target("avx512f"), noinline)) LF_BIOEMU2_PHYS_NO_FMA_CONTRACT
inline void screenSliceAvx512NoFma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
#if defined(__clang__)
#  pragma clang fp contract(off)
#endif
  PairHit hits[kHitBufCap];
  int nHits = 0;
  const __m512d vux = _mm512_set1_pd(ux), vuy = _mm512_set1_pd(uy), vuz = _mm512_set1_pd(uz);
  const __m512d vMaxD2 = _mm512_set1_pd(maxD2);
  LF_B2P_SLICE_AVX512_NOFMA(jBeg, jEnd);
  if (nHits) flush(ctx, hits, nHits);
}

template <int FmaOrder>
__attribute__((target("avx512f"), noinline))
inline void screenSliceAvx512Fma(
    const double* LF_BIOEMU2_PHYS_RESTRICT gx, const double* LF_BIOEMU2_PHYS_RESTRICT gy,
    const double* LF_BIOEMU2_PHYS_RESTRICT gz, const int* LF_BIOEMU2_PHYS_RESTRICT gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
  PairHit hits[kHitBufCap];
  int nHits = 0;
  const __m512d vux = _mm512_set1_pd(ux), vuy = _mm512_set1_pd(uy), vuz = _mm512_set1_pd(uz);
  const __m512d vMaxD2 = _mm512_set1_pd(maxD2);
  LF_B2P_SLICE_AVX512_FMA(jBeg, jEnd);
  if (nHits) flush(ctx, hits, nHits);
}
#endif

inline void screenDenseGrid(
    const double* gx, const double* gy, const double* gz, const int* gidx,
    const int* cellOff, const uint32_t* occCells, size_t nOcc, uint32_t sy, uint32_t sx,
    double maxD2, FlushHitsFn flush, void* ctx) {
  const int tier = cellSimdTier();
  const int fma = cachedDistFmaMode();
#if LF_BIOEMU2_PHYS_X86_AVX512
  if (tier >= 2) {
    if (fma == 0) { screenDenseGridAvx512NoFma(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx); return; }
    if (fma == 1) { screenDenseGridAvx512Fma<1>(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx); return; }
    screenDenseGridAvx512Fma<2>(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx);
    return;
  }
#endif
#if LF_BIOEMU2_PHYS_X86_AVX2
  if (tier == 1) {
    if (fma == 0) { screenDenseGridAvx2NoFma(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx); return; }
    if (fma == 1) { screenDenseGridAvx2Fma<1>(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx); return; }
    screenDenseGridAvx2Fma<2>(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx);
    return;
  }
#endif
  (void)tier;
  if (fma == 0) { screenDenseGridScalarNoFma(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx); return; }
  if (fma == 1) { screenDenseGridScalarFma<1>(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx); return; }
  screenDenseGridScalarFma<2>(gx, gy, gz, gidx, cellOff, occCells, nOcc, sy, sx, maxD2, flush, ctx);
}

inline void screenHashGrid(
    const double* gx, const double* gy, const double* gz, const int* gidx,
    const SlotI64* table, size_t mask, const uint32_t* usedSlots, size_t nUsed,
    double maxD2, FlushHitsFn flush, void* ctx) {
  const int tier = cellSimdTier();
  const int fma = cachedDistFmaMode();
#if LF_BIOEMU2_PHYS_X86_AVX512
  if (tier >= 2) {
    if (fma == 0) { screenHashGridAvx512NoFma(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx); return; }
    if (fma == 1) { screenHashGridAvx512Fma<1>(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx); return; }
    screenHashGridAvx512Fma<2>(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx);
    return;
  }
#endif
#if LF_BIOEMU2_PHYS_X86_AVX2
  if (tier == 1) {
    if (fma == 0) { screenHashGridAvx2NoFma(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx); return; }
    if (fma == 1) { screenHashGridAvx2Fma<1>(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx); return; }
    screenHashGridAvx2Fma<2>(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx);
    return;
  }
#endif
  (void)tier;
  if (fma == 0) { screenHashGridScalarNoFma(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx); return; }
  if (fma == 1) { screenHashGridScalarFma<1>(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx); return; }
  screenHashGridScalarFma<2>(gx, gy, gz, gidx, table, mask, usedSlots, nUsed, maxD2, flush, ctx);
}

// Direct slice screening entry point (requires +8 zeroed tail padding on gx/gy/gz/gidx).
inline void screenSlice(
    const double* gx, const double* gy, const double* gz, const int* gidx,
    int jBeg, int jEnd, double ux, double uy, double uz, int u,
    double maxD2, FlushHitsFn flush, void* ctx) {
  if (jBeg >= jEnd) return;
  const int tier = cellSimdTier();
  const int fma = cachedDistFmaMode();
#if LF_BIOEMU2_PHYS_X86_AVX512
  if (tier >= 2) {
    if (fma == 0) { screenSliceAvx512NoFma(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx); return; }
    if (fma == 1) { screenSliceAvx512Fma<1>(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx); return; }
    screenSliceAvx512Fma<2>(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx);
    return;
  }
#endif
#if LF_BIOEMU2_PHYS_X86_AVX2
  if (tier == 1) {
    if (fma == 0) { screenSliceAvx2NoFma(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx); return; }
    if (fma == 1) { screenSliceAvx2Fma<1>(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx); return; }
    screenSliceAvx2Fma<2>(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx);
    return;
  }
#endif
  (void)tier;
  if (fma == 0) { screenSliceScalarNoFma(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx); return; }
  if (fma == 1) { screenSliceScalarFma<1>(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx); return; }
  screenSliceScalarFma<2>(gx, gy, gz, gidx, jBeg, jEnd, ux, uy, uz, u, maxD2, flush, ctx);
}

#undef LF_B2P_SETUP_U_SCALAR
#undef LF_B2P_SLICE_SCALAR_NOFMA
#undef LF_B2P_SLICE_SCALAR_FMA
#undef LF_B2P_DENSE_GRID_LOOP
#undef LF_B2P_HASH_GRID_LOOP
#ifdef LF_B2P_SETUP_U_AVX2
#  undef LF_B2P_SETUP_U_AVX2
#  undef LF_B2P_SLICE_AVX2_IMPL
#  undef LF_B2P_SLICE_AVX2_NOFMA
#  undef LF_B2P_SLICE_AVX2_FMA
#endif
#ifdef LF_B2P_SETUP_U_AVX512
#  undef LF_B2P_SETUP_U_AVX512
#  undef LF_B2P_SLICE_AVX512_IMPL
#  undef LF_B2P_SLICE_AVX512_NOFMA
#  undef LF_B2P_SLICE_AVX512_FMA
#endif

}  // namespace detail

inline Stats geometry(const Protein& p, const std::vector<Point>& c) {
  if (c.size() != p.idx.size())
    throw std::runtime_error("Physicality coordinates do not match the expected topology");
  int badBackbone = 0, badSidechain = 0, badSulfur = 0, withinClashes = 0, valenceExceeded = 0;
  int isolatedAtoms = 0, sameChainClashes = 0, crossChainClashes = 0, nonFinite = 0;
  auto makeStats = [&]() -> Stats {
    return {{"bad_bonds_backbone", badBackbone}, {"bad_bonds_sidechain", badSidechain},
            {"bad_bonds_sulfur", badSulfur}, {"within_residue_clashes", withinClashes},
            {"valence_exceeded", valenceExceeded}, {"isolated_atoms", isolatedAtoms},
            {"same_chain_residue_clashes", sameChainClashes},
            {"cross_chain_residue_clashes", crossChainClashes}, {"non_finite_atoms", nonFinite}};
  };
  bool allSmall = true;
  double minX = 0.0, maxX = 0.0, minY = 0.0, maxY = 0.0, minZ = 0.0, maxZ = 0.0;
  bool haveBounds = false;
  for (const auto& xyz : c) {
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) ++nonFinite;
    else {
      if (std::abs(xyz[0]) > 1e14 || std::abs(xyz[1]) > 1e14 || std::abs(xyz[2]) > 1e14) allSmall = false;
      if (!haveBounds) {
        minX = maxX = xyz[0];
        minY = maxY = xyz[1];
        minZ = maxZ = xyz[2];
        haveBounds = true;
      } else {
        if (xyz[0] < minX) minX = xyz[0];
        if (xyz[0] > maxX) maxX = xyz[0];
        if (xyz[1] < minY) minY = xyz[1];
        if (xyz[1] > maxY) maxY = xyz[1];
        if (xyz[2] < minZ) minZ = xyz[2];
        if (xyz[2] > maxZ) maxZ = xyz[2];
      }
    }
  }
  if (nonFinite) return makeStats();

  const int n = (int)c.size();
  std::vector<uint8_t> ecode(n);
  for (int a = 0; a < n; ++a) ecode[a] = elemCode(p.elements[a]);

  auto outside = [&](int a, int b, Window w) {
    double d = std::sqrt(distance2(c, a, b));
    return d < w.first || d > w.second;
  };
  const auto& refs = references();
  std::vector<uint8_t> bad(p.spans.size(), 0);
  std::vector<Pair> covered;
  covered.reserve(p.bonds.size());
  ChainPrev previous;
  std::vector<std::pair<std::string_view, int>> by;
  by.reserve(24);
  auto findBy = [&](std::string_view name) -> int {
    for (const auto& kv : by) if (kv.first == name) return kv.second;
    return -1;
  };

  for (size_t k = 0; k < p.spans.size(); ++k) {
    auto [lo, hi] = p.spans[k];
    int ch = p.chain[lo];
    if (p.isLigand[k]) { previous.erase(ch); continue; }
    by.clear();
    int iN = -1, iCA = -1, iC = -1, iO = -1, iOXT = -1;
    for (int a = lo; a < hi; ++a) {
      std::string_view nm = p.names[a];
      bool found = false;
      for (auto& kv : by) if (kv.first == nm) { kv.second = a; found = true; break; }
      if (!found) by.push_back({nm, a});
      if (nm == "N") iN = a;
      else if (nm == "CA") iCA = a;
      else if (nm == "C") iC = a;
      else if (nm == "O") iO = a;
      else if (nm == "OXT") iOXT = a;
    }
    const int si = p.stdIdx[k];
    if (si >= 0) {
      bad[k] = ((int)by.size() != hi - lo) ? 1 : 0;
      for (const auto& name : refs[si].atoms)
        if (!isBackboneAtom(name) && findBy(name) < 0) bad[k] = 1;
    }
    if (p.hasBackbone[k]) {
      auto add = [&](int a, int b, Window w) { badBackbone += outside(a, b, w); covered.push_back(pair(a, b)); };
      if (iN >= 0 && iCA >= 0) add(iN, iCA, {1.25, 1.70});
      if (iCA >= 0 && iC >= 0) add(iCA, iC, {1.35, 1.70});
      if (iC >= 0 && iO >= 0) add(iC, iO, {0.95, 1.5});
      if (iC >= 0 && iOXT >= 0) add(iC, iOXT, {0.95, 1.5});
      const int prevC = previous.find(ch);
      if (prevC >= 0 && iN >= 0 && p.position[lo] == p.position[prevC] + 1LL)
        add(prevC, iN, {1.05, 1.65});
      if (iC >= 0) previous.set(ch, iC);
      else previous.erase(ch);
    } else previous.erase(ch);
    if (si < 0) continue;
    for (const auto& [na, nb] : refs[si].side) {
      int ia = findBy(na), ib = findBy(nb);
      if (ia >= 0 && ib >= 0) {
        if (!bad[k] && outside(ia, ib, windowFromCodes(ecode[ia], ecode[ib]))) bad[k] = 1;
        covered.push_back(pair(ia, ib));
      }
    }
    for (size_t i = 0; !bad[k] && i < by.size(); ++i) {
      const int ai = by[i].second;
      const double ax = c[ai][0], ay = c[ai][1], az = c[ai][2];
      for (size_t j = i + 1; j < by.size(); ++j) {
        const int aj = by[j].second;
        const double dx = ax - c[aj][0], dy = ay - c[aj][1], dz = az - c[aj][2];
        if (dx * dx + dy * dy + dz * dz < 0.25) { bad[k] = 1; break; }
      }
    }
  }

  std::sort(covered.begin(), covered.end());
  size_t covIdx = 0;
  const size_t covEnd = covered.size();
  for (auto [a, b] : p.bonds) {
    if (ecode[a] == 4 && ecode[b] == 4) badSulfur += outside(a, b, {1.8, 2.25});
    while (covIdx < covEnd && covered[covIdx] < Pair{a, b}) ++covIdx;
    const bool isCov = covIdx < covEnd && covered[covIdx] == Pair{a, b};
    if (p.isLigand[p.resOf[a]] || p.isLigand[p.resOf[b]] || isCov) continue;
    if (outside(a, b, windowFromCodes(ecode[a], ecode[b]))) bad[p.resOf[a]] = bad[p.resOf[b]] = 1;
  }
  for (size_t k = 0; k < p.spans.size(); ++k) if (!p.isLigand[k]) badSidechain += bad[k];

  std::vector<int> bondOff(n + 1, 0);
  for (auto [a, b] : p.bonds) ++bondOff[a + 1];
  for (int i = 0; i < n; ++i) bondOff[i + 1] += bondOff[i];
  std::vector<int> bondNbr(bondOff[n]);
  {
    std::vector<int> cur(bondOff.begin(), bondOff.begin() + n);
    for (auto [a, b] : p.bonds) bondNbr[cur[a]++] = b;
  }
  auto isBonded = [&](int lo, int hi) {
    for (int i = bondOff[lo], e = bondOff[lo + 1]; i < e; ++i) if (bondNbr[i] == hi) return true;
    return false;
  };

  std::vector<uint8_t> protein(n), eligible(n), cys(n);
  std::vector<int> inferred(n, 0), neighbors(n, 0), partners(n, 0);
  std::vector<Pair> cysClashes;
  for (int a = 0; a < n; ++a) {
    const int si = p.atomStdIdx[a];
    protein[a] = !p.atomIsLigand[a];
    eligible[a] = protein[a] && !isBackboneAtom(p.names[a]) && p.names[a] != "OXT" &&
                  (si < 0 || refs[si].hasAtom(p.names[a]));
    cys[a] = (ecode[a] == 4 && p.labels[a] == "CYS" && p.names[a] == "SG") ? 1 : 0;
  }

  static constexpr double kMaxD2 = 2.25 * 2.25;
  static constexpr double kGridCell = 2.5;
  static constexpr double kCysMinD2 = 1.8 * 1.8;
  static constexpr double kInferredD2 = 1.9 * 1.9;
  const int* resOfData = p.resOf.data();
  const int* chainData = p.chain.data();
  const uint8_t* protData = protein.data();
  const uint8_t* eligData = eligible.data();
  const uint8_t* cysData = cys.data();
  const uint8_t* ecodeData = ecode.data();
  int* infData = inferred.data();
  int* nbrData = neighbors.data();
  int* partData = partners.data();

  auto handlePair = [&](int u, int v, double d) {
    if (u > v) std::swap(u, v);
    const int ru = resOfData[u], rv = resOfData[v];
    const bool pp = protData[u] && protData[v];
    const bool diffRes = ru != rv;
    const bool cysPair = diffRes && cysData[u] && cysData[v];
    if (cysPair && d >= kCysMinD2) { ++partData[u]; ++partData[v]; }
    if (d > 4.0) {
      if (!pp) return;
      const uint8_t eu = ecodeData[u], ev = ecodeData[v];
      if (eu != 4 && ev != 4 && eu != 5 && ev != 5) return;
      const double maxNeighbor = isBonded(u, v) ? maxNeighborHi(eu, ev) : 2.0;
      if (d <= maxNeighbor * maxNeighbor) { ++nbrData[u]; ++nbrData[v]; }
      return;
    }
    if (!pp && (!diffRes || d >= 4.0)) return;
    const bool bond = (d < 4.0 && diffRes) ? isBonded(u, v) : false;
    if (pp) {
      if (d < 1.0) ++withinClashes;
      if (d <= kInferredD2) { ++infData[u]; ++infData[v]; }
      ++nbrData[u]; ++nbrData[v];
    }
    if (d < 4.0 && diffRes && !bond) {
      if (cysPair && d >= kCysMinD2) { cysClashes.push_back({u, v}); }
      else if (chainData[u] == chainData[v]) { if (eligData[u] && eligData[v]) ++sameChainClashes; }
      else ++crossChainClashes;
    }
  };

  if (allSmall && n > 0) {
    struct FlushCtx { decltype(handlePair)* fn; };
    FlushCtx fctx{&handlePair};
    const detail::FlushHitsFn flushFn = [](void* raw, const detail::PairHit* hits, int count) {
      auto& fn = *static_cast<FlushCtx*>(raw)->fn;
      for (int h = 0; h < count; ++h) fn(hits[h].u, hits[h].v, hits[h].d);
    };

    const int64_t minCx = (int64_t)std::floor(minX / kGridCell);
    const int64_t maxCx = (int64_t)std::floor(maxX / kGridCell);
    const int64_t minCy = (int64_t)std::floor(minY / kGridCell);
    const int64_t maxCy = (int64_t)std::floor(maxY / kGridCell);
    const int64_t minCz = (int64_t)std::floor(minZ / kGridCell);
    const int64_t maxCz = (int64_t)std::floor(maxZ / kGridCell);
    const uint64_t gnx = (uint64_t)(maxCx - minCx) + 3ULL;
    const uint64_t gny = (uint64_t)(maxCy - minCy) + 3ULL;
    const uint64_t gnz = (uint64_t)(maxCz - minCz) + 3ULL;
    const uint64_t denseLimit = std::min<uint64_t>(524288ULL, std::max<uint64_t>(4096ULL, (uint64_t)n * 24ULL));
    bool useDense = false;
    uint64_t totalCells = 0;
    if (gnx <= denseLimit && gny <= denseLimit && gnz <= denseLimit) {
      const uint64_t xy = gnx * gny;
      if (xy <= denseLimit && xy * gnz <= denseLimit) {
        totalCells = xy * gnz;
        useDense = true;
      }
    }

    // Contiguous SoA cell bins with +8 zeroed tail padding for ASan-safe AVX-512F/AVX2 loads.
    std::vector<double> gx((size_t)n + 8, 0.0);
    std::vector<double> gy((size_t)n + 8, 0.0);
    std::vector<double> gz((size_t)n + 8, 0.0);
    std::vector<int> gidx((size_t)n + 8, 0);

    if (useDense) {
      const uint32_t sy = (uint32_t)gnz;
      const uint32_t sx = (uint32_t)(gny * gnz);
      std::vector<int> cellOff((size_t)totalCells + 1, 0);
      std::vector<uint32_t> atomCell((size_t)n);
      for (int a = 0; a < n; ++a) {
        const int64_t cx = (int64_t)std::floor(c[a][0] / kGridCell);
        const int64_t cy = (int64_t)std::floor(c[a][1] / kGridCell);
        const int64_t cz = (int64_t)std::floor(c[a][2] / kGridCell);
        const uint32_t lin = (uint32_t)(((uint64_t)(cx - minCx) + 1ULL) * sx +
                                        ((uint64_t)(cy - minCy) + 1ULL) * sy +
                                        ((uint64_t)(cz - minCz) + 1ULL));
        atomCell[a] = lin;
        ++cellOff[(size_t)lin + 1];
      }
      std::vector<uint32_t> occCells;
      occCells.reserve((size_t)n);
      int acc = 0;
      for (uint32_t lin = 0; lin < (uint32_t)totalCells; ++lin) {
        const int cnt = cellOff[(size_t)lin + 1];
        cellOff[lin] = acc;
        if (cnt) {
          occCells.push_back(lin);
          acc += cnt;
        }
      }
      cellOff[(size_t)totalCells] = acc;
      std::vector<int> cur(cellOff.begin(), cellOff.begin() + (ptrdiff_t)totalCells);
      for (int a = 0; a < n; ++a) {
        const int pos = cur[atomCell[a]]++;
        gx[pos] = c[a][0];
        gy[pos] = c[a][1];
        gz[pos] = c[a][2];
        gidx[pos] = a;
      }
      detail::screenDenseGrid(gx.data(), gy.data(), gz.data(), gidx.data(),
                              cellOff.data(), occCells.data(), occCells.size(), sy, sx,
                              kMaxD2, flushFn, &fctx);
    } else {
      // Sparse/wide-extent integer-coordinate half-shell cell list with SoA SIMD screening.
      size_t cap = 16;
      while (cap < (size_t)n * 2) cap <<= 1;
      const size_t mask = cap - 1;
      std::vector<detail::SlotI64> table(cap);
      std::vector<uint32_t> usedSlots;
      usedSlots.reserve((size_t)n);
      std::vector<uint32_t> atomSlot((size_t)n);
      for (int a = 0; a < n; ++a) {
        const int64_t cx = (int64_t)std::floor(c[a][0] / kGridCell);
        const int64_t cy = (int64_t)std::floor(c[a][1] / kGridCell);
        const int64_t cz = (int64_t)std::floor(c[a][2] / kGridCell);
        detail::CellI64 cell{cx, cy, cz};
        size_t s = detail::hashCellI64(cx, cy, cz) & mask;
        while (table[s].count && !(table[s].key == cell)) s = (s + 1) & mask;
        if (!table[s].count) { table[s].key = cell; usedSlots.push_back((uint32_t)s); }
        atomSlot[a] = (uint32_t)s;
        ++table[s].count;
      }
      int offset = 0;
      std::vector<int> cur(cap);
      for (uint32_t s : usedSlots) {
        table[s].start = offset;
        cur[s] = offset;
        offset += table[s].count;
      }
      for (int a = 0; a < n; ++a) {
        const int pos = cur[atomSlot[a]]++;
        gx[pos] = c[a][0];
        gy[pos] = c[a][1];
        gz[pos] = c[a][2];
        gidx[pos] = a;
      }
      detail::screenHashGrid(gx.data(), gy.data(), gz.data(), gidx.data(),
                             table.data(), mask, usedSlots.data(), usedSlots.size(),
                             kMaxD2, flushFn, &fctx);
    }
  } else if (!allSmall) {
    // Exact double-key fallback for extreme finite coordinates (|xyz| > 1e14).
    struct Cell {
      double x, y, z;
      bool operator==(const Cell& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    auto normZero = [](double v) { return v == 0.0 ? 0.0 : v; };
    auto hashCell = [](const Cell& k) -> size_t {
      uint64_t a, b, d;
      std::memcpy(&a, &k.x, 8); std::memcpy(&b, &k.y, 8); std::memcpy(&d, &k.z, 8);
      uint64_t h = a * 0x9e3779b97f4a7c15ULL ^ (b * 0xbf58476d1ce4e5b9ULL) ^ (d * 0x94d049bb133111ebULL);
      h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
      return (size_t)h;
    };
    size_t cap = 16;
    while (cap < (size_t)n * 4) cap <<= 1;
    const size_t mask = cap - 1;
    struct Slot { Cell key{0, 0, 0}; int head = -1; uint8_t used = 0; };
    std::vector<Slot> table(cap);
    std::vector<Cell> atomCell(n);
    std::vector<int> nextAtom(n, -1);
    for (int a = 0; a < n; ++a) {
      Cell cell{normZero(std::floor(c[a][0] / kGridCell)), normZero(std::floor(c[a][1] / kGridCell)),
                normZero(std::floor(c[a][2] / kGridCell))};
      atomCell[a] = cell;
      size_t s = hashCell(cell) & mask;
      while (table[s].used && !(table[s].key == cell)) s = (s + 1) & mask;
      if (!table[s].used) { table[s].key = cell; table[s].used = 1; }
      nextAtom[a] = table[s].head;
      table[s].head = a;
    }
    for (int a = 0; a < n; ++a) {
      const Cell& at = atomCell[a];
      double xs[3], ys[3], zs[3];
      int nx = 0, ny = 0, nz = 0;
      for (int d = -1; d <= 1; ++d) {
        double vx = normZero(at.x + d), vy = normZero(at.y + d), vz = normZero(at.z + d);
        if (!nx || vx != xs[nx - 1]) xs[nx++] = vx;
        if (!ny || vy != ys[ny - 1]) ys[ny++] = vy;
        if (!nz || vz != zs[nz - 1]) zs[nz++] = vz;
      }
      for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < ny; ++iy)
          for (int iz = 0; iz < nz; ++iz) {
            Cell near{xs[ix], ys[iy], zs[iz]};
            size_t s = hashCell(near) & mask;
            while (table[s].used && !(table[s].key == near)) s = (s + 1) & mask;
            if (!table[s].used) continue;
            for (int b = table[s].head; b != -1; b = nextAtom[b])
              if (b > a) { double d = distance2(c, a, b); if (d <= kMaxD2) handlePair(a, b, d); }
          }
    }
  }
  for (auto [u, v] : cysClashes) {
    if (partData[u] == 1 && partData[v] == 1) continue;
    if (chainData[u] == chainData[v]) { if (eligData[u] && eligData[v]) ++sameChainClashes; }
    else ++crossChainClashes;
  }
  for (int a = 0; a < n; ++a) {
    valenceExceeded += infData[a] > maxValenceCode(ecodeData[a]);
    isolatedAtoms += protData[a] && nbrData[a] == 0;
  }
  return makeStats();
}

inline Json check(const Json& data, const std::vector<Point>& coordinates, const std::string& mode) {
  static constexpr std::array<const char*, 11> checks = {
      "bad_bonds_backbone", "bad_bonds_sidechain", "bad_bonds_sulfur", "within_residue_clashes",
      "valence_exceeded", "isolated_atoms", "same_chain_residue_clashes", "cross_chain_residue_clashes",
      "duplicate_atoms", "atoms_mismatch", "bonds_mismatch"};
  static const std::map<std::string, std::array<double, 11>> presets = {
      {"no_violations", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
      {"high_quality", {5, 10, 0, 5, 10, 1, 10, 5, 0, 0, 0}},
      {"high_quality_per_residue", {.05, .1, 0, .05, .1, .01, .1, .05, 0, 0, 0}}};
  if (mode != "no_filter" && !presets.count(mode)) throw std::runtime_error("Invalid --physicality preset: " + mode);
  Json result = object();
  field(result, "status") = value("not_checked");
  field(result, "reason") = {};
  field(result, "mode") = value(mode);
  field(result, "stats") = object();
  if (mode == "no_filter") return result;
  Protein p(data);
  if (p.idx.empty()) return result;
  const auto* namesNode = data.get("names");
  if (!namesNode || !namesNode->isArray() || coordinates.size() != namesNode->a.size())
    throw std::runtime_error("Physicality coordinates do not match the expected topology");
  std::vector<Point> selected;
  selected.reserve(p.idx.size());
  for (int i : p.idx) selected.push_back(coordinates.at(i));
  auto stats = geometry(p, selected);
  const auto graph = topology(p);
  stats.insert(graph.begin(), graph.end());
  std::string reason = stats["non_finite_atoms"] ? "non_finite_atoms" : "";
  if (reason.empty()) {
    const auto& limits = presets.at(mode);
    for (size_t i = 0; i < checks.size(); ++i) {
      double v = stats.at(checks[i]);
      if (mode == "high_quality_per_residue") v /= p.spans.size();
      if (v > limits[i]) { reason = checks[i]; break; }
    }
  }
  field(result, "status") = value(reason.empty() ? "passed" : "rejected");
  if (!reason.empty()) field(result, "reason") = value(reason);
  for (const auto& [k, v] : stats) field(field(result, "stats"), k) = number(v);
  return result;
}

}  // namespace lf::bioemu2::physicality
