// shared/bioemu2/{graph,steering-tables,ligand-tables}.js and potentials.js's hostTables, natively: BioEmu2's bonded
// graph and its steering potentials' tables, byte for byte the JavaScript's (tools/check-native-bioemu2.mjs). The
// conventions are documented there; this transcribes. The integer tables are the JavaScript's arrays; the bounds its
// Float32Arrays; the references (bond_ref, angle_ref) its doubles.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "bioemu2_features.h"
#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_BIOEMU2_STEERING_X86_AVX2
#define LF_BIOEMU2_STEERING_X86_AVX2 0
#elif !defined(LF_BIOEMU2_STEERING_X86_AVX2)
#define LF_BIOEMU2_STEERING_X86_AVX2 1
#endif
#if !LF_SIMD_X86_AVX512_CAPABLE
#undef LF_BIOEMU2_STEERING_X86_AVX512
#define LF_BIOEMU2_STEERING_X86_AVX512 0
#elif !defined(LF_BIOEMU2_STEERING_X86_AVX512)
#define LF_BIOEMU2_STEERING_X86_AVX512 1
#endif
#if (LF_BIOEMU2_STEERING_X86_AVX2 || LF_BIOEMU2_STEERING_X86_AVX512) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf::bioemu2 {

constexpr int PROTEIN = 0, DNA = 1, RNA = 2, NONPOLYMER = 3;
namespace detail {
inline std::string_view tokenNameView(int t) {
  static constexpr std::string_view names[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                               "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK_PROT"};
  return t >= 2 && t <= 22 ? names[t - 2] : std::string_view();
}
inline std::string_view nucleicToCcdView(int t) {
  switch (t) { case 28: return "DA"; case 30: return "DC"; case 29: return "DG"; case 31: return "DT";
               case 23: return "A"; case 25: return "C"; case 24: return "G"; case 26: return "U"; }
  return {};
}
inline std::string_view dAminoToLView(std::string_view code) {
  static constexpr std::pair<std::string_view, std::string_view> m[] = {
      {"DAL", "ALA"}, {"DAR", "ARG"}, {"DAS", "ASP"}, {"DCY", "CYS"}, {"DGL", "GLU"}, {"DGN", "GLN"}, {"DHI", "HIS"},
      {"DIL", "ILE"}, {"DLE", "LEU"}, {"DLY", "LYS"}, {"DPN", "PHE"}, {"DPR", "PRO"}, {"DSG", "ASN"}, {"DSN", "SER"},
      {"DTH", "THR"}, {"DTR", "TRP"}, {"DTY", "TYR"}, {"DVA", "VAL"}, {"MED", "MET"}};
  auto it = std::lower_bound(std::begin(m), std::end(m), code,
                             [](const auto& kv, std::string_view k) { return kv.first < k; });
  return (it != std::end(m) && it->first == code) ? it->second : std::string_view();
}
struct StdCompBonds {
  std::string code;
  std::vector<std::pair<std::string, std::string>> pairs;  // original (atom_id_1, atom_id_2) pairs
  std::vector<std::string> uniqueAtoms;                    // deduplicated atom names
  std::vector<std::pair<uint16_t, uint16_t>> idxPairs;     // indices into uniqueAtoms
};
inline const StdCompBonds* standardCompOf(std::string_view label, int* outIdx = nullptr) {
  static const std::vector<StdCompBonds> table = [] {
    static const char* const codes[] = {
        "A", "ALA", "ARG", "ASN", "ASP", "C", "CYS", "DA", "DC", "DG", "DT", "G", "GLN", "GLU",
        "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "U", "VAL"};
    std::vector<StdCompBonds> out;
    out.reserve(sizeof(codes) / sizeof(codes[0]));
    const auto& texts = standardComponentTexts();
    for (const char* code : codes) {
      CifLoop loop = loopOf(texts.at(code), "_chem_comp_bond");
      auto c1 = std::find(loop.columns.begin(), loop.columns.end(), "atom_id_1") - loop.columns.begin();
      auto c2 = std::find(loop.columns.begin(), loop.columns.end(), "atom_id_2") - loop.columns.begin();
      StdCompBonds sc;
      sc.code = code;
      sc.pairs.reserve(loop.rows.size());
      sc.idxPairs.reserve(loop.rows.size());
      auto intern = [&](const std::string& nm) -> uint16_t {
        for (size_t i = 0; i < sc.uniqueAtoms.size(); ++i)
          if (sc.uniqueAtoms[i] == nm) return static_cast<uint16_t>(i);
        const auto id = static_cast<uint16_t>(sc.uniqueAtoms.size());
        sc.uniqueAtoms.push_back(nm);
        return id;
      };
      for (const auto& row : loop.rows) {
        const uint16_t u = intern(row[c1]);
        const uint16_t v = intern(row[c2]);
        sc.pairs.emplace_back(row[c1], row[c2]);
        sc.idxPairs.emplace_back(u, v);
      }
      out.push_back(std::move(sc));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.code < b.code; });
    return out;
  }();
  auto it = std::lower_bound(table.begin(), table.end(), label,
                             [](const auto& kv, std::string_view k) { return kv.code < k; });
  if (it != table.end() && it->code == label) {
    if (outIdx) *outIdx = static_cast<int>(it - table.begin());
    return &*it;
  }
  if (outIdx) *outIdx = -1;
  return nullptr;
}
inline const std::vector<std::pair<std::string, std::string>>* standardBondsOf(std::string_view label) {
  const auto* sc = standardCompOf(label);
  return sc ? &sc->pairs : nullptr;
}
inline int findLastAtomName(const std::vector<std::string>& names, int lo, int hi, std::string_view want) {
  for (int i = hi - 1; i >= lo; --i) if (names[i] == want) return i;
  return -1;
}
}  // namespace detail

inline std::string tokenName(int t) { return std::string(detail::tokenNameView(t)); }
inline std::string nucleicToCcd(int t) { return std::string(detail::nucleicToCcdView(t)); }
inline std::string dAminoToL(const std::string& code) { return std::string(detail::dAminoToLView(code)); }
inline bool isStandard(const std::string& label) { return detail::standardBondsOf(label) != nullptr; }
inline bool isCanonicalProtein(int t) { return t >= 2 && t <= 21; }

inline std::vector<std::pair<int, int>> residueSpans(const std::vector<int>& res) {
  std::vector<std::pair<int, int>> out;
  if (res.size() > INT32_MAX) throw std::runtime_error("BioEmu2: too many atom indices");
  int lo = 0;
  for (size_t i = 1; i <= res.size(); ++i)
    if (i == res.size() || res[i] != res[lo]) { out.push_back({lo, (int)i}); lo = (int)i; }
  return out;
}

// Dense residue IDs identify atoms within the retained structure. Model
// positions additionally preserve internal crop gaps, even for atomised tokens.
inline int modelPosition(const Features& f, size_t atom) {
  return f.ints.at("residue_index").at(f.tokenIdxAtAtom.at(atom));
}

// BioEmu2Graph
struct Graph {
  std::vector<std::pair<int, int>> bonds;          // (lower, higher), sorted
  std::set<std::pair<int, int>> bondSet;
  std::vector<std::pair<std::string, std::string>> labels;
  std::vector<std::pair<int, int>> residue;
  std::vector<int> mol;
  std::set<int> ordinaryX;
  std::vector<uint8_t> isOrdinaryX;
  std::vector<uint8_t> termFlag;                   // bit 0: chain's first residue, bit 1: chain's last residue (when L >= 2)
  std::vector<std::string_view> resLabelView, atomNameView;   // zero-copy views when constructed from a live Features
  std::map<int, std::set<int>> neighbors;          // keyed in insertion order of the JavaScript Map below
  std::vector<int> neighborOrder;                  // ...which is that order
  std::vector<int> adjHead, adjTo;                 // flat CSR adjacency (sorted ascending per atom)
  std::vector<std::array<int, 3>> angles;
  std::set<std::pair<int, int>> peptideEdges;

 private:
  using Pairs = std::vector<std::pair<int, int>>;
  static Pairs buildBonds(const Features& F, const Pairs& residues) {
    const auto& names = F.names;
    if (names.size() > INT32_MAX || F.residueIdx.size() != names.size())
      throw std::runtime_error("BioEmu2: invalid atom index count");
    if (F.labels.size() != names.size() || F.molType.size() != names.size() ||
        F.atomAsym.size() != names.size() || F.tokenIdxAtAtom.size() != names.size())
      throw std::runtime_error("BioEmu2: feature atom arrays do not match names size");
    const int n = (int)names.size();
    Pairs rawBonds;
    rawBonds.reserve((size_t)n + F.bondIndex.size() + 32);
    auto add = [&](int a, int b) { rawBonds.emplace_back(std::min(a, b), std::max(a, b)); };
    // Cache per-code atom layout within this call so repeated residues validate in O(atoms_in_res).
    struct ResLayout {
      int len = -1;
      int refLo = 0;
      std::vector<std::pair<int, int>> relBonds;
    };
    std::array<ResLayout, 28> layouts;
    const detail::StdCompBonds* cachedSc = nullptr;
    int cachedCodeIdx = -1;
    std::string_view cachedLbl;
    const auto* modelResIdx = F.ints.count("residue_index") ? &F.ints.at("residue_index") : nullptr;
    for (auto [lo, hi] : residues) {
      const std::string_view lbl = F.labels[lo];
      if (lbl != cachedLbl || lo == 0) {
        cachedLbl = lbl;
        cachedSc = detail::standardCompOf(lbl, &cachedCodeIdx);
      }
      if (!cachedSc) continue;
      const int span = hi - lo;
      if (span <= 32 && cachedCodeIdx >= 0 && cachedCodeIdx < 28) {
        ResLayout& rl = layouts[static_cast<size_t>(cachedCodeIdx)];
        if (rl.len == span) {
          bool match = true;
          const int refLo = rl.refLo;
          for (int k = 0; k < span; ++k) {
            if (names[lo + k] != names[refLo + k]) { match = false; break; }
          }
          if (match) {
            for (const auto& [du, dv] : rl.relBonds) add(lo + du, lo + dv);
            continue;
          }
        }
        const auto& uAtoms = cachedSc->uniqueAtoms;
        const size_t nUniq = uAtoms.size();
        if (nUniq <= 64) {
          int posStack[64];
          for (size_t u = 0; u < nUniq; ++u) posStack[u] = -1;
          for (int i = hi - 1; i >= lo; --i) {
            const std::string& nm = names[i];
            const size_t nmLen = nm.size();
            const char nm0 = nmLen ? nm[0] : '\0';
            for (size_t u = 0; u < nUniq; ++u) {
              if (posStack[u] >= 0) continue;
              const std::string& want = uAtoms[u];
              if (want.size() == nmLen && (!nmLen || want[0] == nm0) && want == nm) {
                posStack[u] = i;
                break;
              }
            }
          }
          const bool record = (rl.len < 0);
          if (record) { rl.len = span; rl.refLo = lo; rl.relBonds.reserve(cachedSc->idxPairs.size()); }
          for (const auto& [u, v] : cachedSc->idxPairs) {
            const int x = posStack[u], y = posStack[v];
            if (x >= 0 && y >= 0) {
              add(x, y);
              if (record) rl.relBonds.emplace_back(x - lo, y - lo);
            }
          }
          continue;
        }
      }
      if (span <= 32) {
        for (const auto& [a, b] : cachedSc->pairs) {
          const int x = detail::findLastAtomName(names, lo, hi, a);
          if (x < 0) continue;
          const int y = detail::findLastAtomName(names, lo, hi, b);
          if (y >= 0) add(x, y);
        }
      } else {
        std::unordered_map<std::string_view, int> where;
        where.reserve((size_t)span * 2);
        for (int i = lo; i < hi; ++i) where[names[i]] = i;
        for (const auto& [a, b] : cachedSc->pairs) {
          auto x = where.find(a), y = where.find(b);
          if (x != where.end() && y != where.end()) add(x->second, y->second);
        }
      }
    }
    for (auto [a, b] : F.bondIndex) {
      if (a < 0 || a >= n || b < 0 || b >= n)
        throw std::runtime_error("BioEmu2: bond endpoint outside the atom table");
      add(a, b);
    }
    std::vector<int> nucleicChains;
    for (auto [lo, hi] : residues) {
      if (F.molType[lo] == DNA || F.molType[lo] == RNA) nucleicChains.push_back(F.atomAsym[lo]);
    }
    std::sort(nucleicChains.begin(), nucleicChains.end());
    nucleicChains.erase(std::unique(nucleicChains.begin(), nucleicChains.end()), nucleicChains.end());
    std::pair<int, int> prev{-1, -1};
    for (auto [lo, hi] : residues) {
      if (prev.first >= 0 && F.atomAsym[prev.first] == F.atomAsym[lo]) {
        if (!modelResIdx) modelResIdx = &F.ints.at("residue_index");
        if (modelResIdx->at(F.tokenIdxAtAtom.at((size_t)lo)) == modelResIdx->at(F.tokenIdxAtAtom.at((size_t)prev.first)) + 1LL) {
          const int ch = F.atomAsym[lo];
          if (!nucleicChains.empty() && std::binary_search(nucleicChains.begin(), nucleicChains.end(), ch)) {
            const int o3 = detail::findLastAtomName(names, prev.first, prev.second, "O3'");
            const int p = detail::findLastAtomName(names, lo, hi, "P");
            if (o3 >= 0 && p >= 0) add(o3, p);
          }
          if (F.molType[prev.first] == PROTEIN && F.molType[lo] == PROTEIN) {
            const int pN = detail::findLastAtomName(names, prev.first, prev.second, "N");
            const int pC = detail::findLastAtomName(names, prev.first, prev.second, "C");
            const int cN = detail::findLastAtomName(names, lo, hi, "N");
            if (pN >= 0 && pC >= 0 && cN >= 0) add(pC, cN);
          }
        }
      }
      prev = {lo, hi};
    }
    // Pack non-negative (a, b) into uint64_t for single-word sort/unique matching std::pair<int,int> order.
    std::vector<uint64_t> packed;
    packed.resize(rawBonds.size());
    for (size_t i = 0; i < rawBonds.size(); ++i)
      packed[i] = (static_cast<uint64_t>(static_cast<uint32_t>(rawBonds[i].first)) << 32) |
                  static_cast<uint32_t>(rawBonds[i].second);
    std::sort(packed.begin(), packed.end());
    packed.erase(std::unique(packed.begin(), packed.end()), packed.end());
    rawBonds.resize(packed.size());
    for (size_t i = 0; i < packed.size(); ++i)
      rawBonds[i] = {static_cast<int>(packed[i] >> 32), static_cast<int>(static_cast<uint32_t>(packed[i]))};
    return rawBonds;
  }

 public:
  // Physicality metadata serializes only the sorted endpoints.
  static Pairs bondsOnly(const Features& F) {
    return buildBonds(F, residueSpans(F.residueIdx));
  }
  explicit Graph(const Features& F, bool populateSets = true) {
    if (F.names.size() > INT32_MAX || F.residueIdx.size() != F.names.size() ||
        F.labels.size() != F.names.size() || F.molType.size() != F.names.size() ||
        F.atomAsym.size() != F.names.size() || F.residueType.size() != F.names.size() ||
        F.tokenIdxAtAtom.size() != F.names.size())
      throw std::runtime_error("BioEmu2: feature atom arrays do not match names size");
    const auto residues = residueSpans(F.residueIdx);
    bonds = buildBonds(F, residues);
    const auto& names = F.names;
    const int n = (int)names.size();
    if (populateSets) {
      for (const auto& e : bonds) bondSet.emplace_hint(bondSet.end(), e);
      labels.resize(n);
    }
    residue.resize(n);
    mol = F.molType;
    isOrdinaryX.assign((size_t)n, 0);
    termFlag.assign((size_t)n, 0);
    resLabelView.resize((size_t)n);
    atomNameView.resize((size_t)n);
    // Per-chain dense residue index bounds for polymer chains so explicit head-to-tail
    // ring-closure bonds (last C -> first N for cyclic proteins, last O3' -> first P for
    // cyclic DNA/RNA) can be recognized as polymer links rather than generic bounds.
    auto isPolymer = [](int m) noexcept { return m == PROTEIN || m == DNA || m == RNA; };
    std::unordered_map<int, std::pair<int, int>> chainSpans;
    int lastCh = -1;
    std::pair<int, int>* lastSpan = nullptr;
    for (auto [lo, hi] : residues) {
      const int ch = F.atomAsym[lo];
      if (ch < 0 || !isPolymer(F.molType[lo])) continue;
      const int r = F.residueIdx[lo];
      if (lastSpan && lastCh == ch) {
        if (r < lastSpan->first) lastSpan->first = r;
        if (r > lastSpan->second) lastSpan->second = r;
      } else {
        auto [it, inserted] = chainSpans.emplace(ch, std::pair<int, int>{r, r});
        lastCh = ch;
        lastSpan = &it->second;
        if (!inserted) {
          if (r < lastSpan->first) lastSpan->first = r;
          if (r > lastSpan->second) lastSpan->second = r;
        }
      }
    }
    lastCh = -1;
    lastSpan = nullptr;
    for (auto [lo, hi] : residues) {
      bool protein = F.molType[lo] == PROTEIN;
      int token = protein ? F.residueType[lo] : -1;
      bool singleToken = true;
      const int firstTok = F.tokenIdxAtAtom[lo];
      for (int i = lo + 1; i < hi; ++i)
        if (F.tokenIdxAtAtom[i] != firstTok) { singleToken = false; break; }
      bool isX = protein && token == UNK_PROT && singleToken;
      std::string_view name = detail::nucleicToCcdView(F.residueType[lo]);
      if (name.empty()) name = detail::dAminoToLView(F.labels[lo]);
      if (name.empty()) name = F.labels[lo];
      const std::string_view rLbl = isX ? detail::tokenNameView(token) : name;
      const int ch = F.atomAsym[lo], rIdx = F.residueIdx[lo];
      uint8_t tFlag = 0;
      if (ch >= 0 && isPolymer(F.molType[lo])) {
        if (!lastSpan || lastCh != ch) {
          auto it = chainSpans.find(ch);
          lastCh = ch;
          lastSpan = it == chainSpans.end() ? nullptr : &it->second;
        }
        if (lastSpan && lastSpan->first < lastSpan->second) {
          if (rIdx == lastSpan->first) tFlag |= 1u;
          if (rIdx == lastSpan->second) tFlag |= 2u;
        }
      }
      const std::pair<int, int> resKey{ch, rIdx};
      for (int i = lo; i < hi; ++i) {
        resLabelView[i] = rLbl;
        atomNameView[i] = names[i];
        residue[i] = resKey;
        termFlag[i] = tFlag;
        if (populateSets) labels[i] = {std::string(rLbl), names[i]};
        if (isX) { isOrdinaryX[i] = 1; if (populateSets) ordinaryX.insert(i); }
      }
    }
    adjHead.assign((size_t)n + 1, 0);
    for (const auto& [i, j] : bonds) {
      ++adjHead[i + 1];
      if (j != i) ++adjHead[j + 1];
    }
    // Use each end offset as a cursor. After filling, it points past
    // the last neighbour. Count both ends in 64 bits before narrowing.
    int64_t total = 0;
    size_t angleCount = 0;
    for (int a = 0; a < n; ++a) {
      const int deg = adjHead[a + 1];
      adjHead[a + 1] = (int)total;
      total += deg;
      if (total > INT32_MAX) throw std::runtime_error("BioEmu2: too many adjacency entries");
      if (deg > 1) angleCount += (size_t)deg * (size_t)(deg - 1) / 2;
    }
    adjTo.resize((size_t)total);
    // Sorted unique pairs (i <= j) give each row its smaller neighbours
    // in order, then itself if present, then the larger ones in order.
    for (const auto& [i, j] : bonds) {
      adjTo[adjHead[i + 1]++] = j;
      if (j != i) adjTo[adjHead[j + 1]++] = i;
    }
    angles.reserve(angleCount);
    for (int c = 0; c < n; ++c)
      for (int x = adjHead[c], hi = adjHead[c + 1]; x < hi; ++x)
        for (int y = x + 1; y < hi; ++y) angles.push_back({adjTo[x], adjTo[y], c});
    if (populateSets) {
      for (auto& [i, j] : bonds) {
        if (!neighbors.count(i)) { neighbors[i]; neighborOrder.push_back(i); }
        if (!neighbors.count(j)) { neighbors[j]; neighborOrder.push_back(j); }
        neighbors[i].insert(j);
        neighbors[j].insert(i);
        if (isPeptidePair(i, j)) peptideEdges.emplace_hint(peptideEdges.end(), i, j);
      }
    }
  }
  std::string_view resOf(int i) const { return labels.empty() ? resLabelView[i] : std::string_view(labels[i].first); }
  std::string_view atomOf(int i) const { return labels.empty() ? atomNameView[i] : std::string_view(labels[i].second); }
  bool sameResidue(int i, int j) const { return residue[i] == residue[j]; }
  bool hasBond(int i, int j) const {
    const int n = (int)residue.size();
    return i >= 0 && i < n && j >= 0 && j < n
           && std::binary_search(adjTo.begin() + adjHead[i], adjTo.begin() + adjHead[i + 1], j);
  }
  bool isCyclicRingPair(int tail, int head) const {
    const int n = (int)termFlag.size();
    return tail >= 0 && tail < n && head >= 0 && head < n
           && residue[tail].first == residue[head].first
           && (termFlag[tail] & 2u) != 0 && (termFlag[head] & 1u) != 0
           && hasBond(tail, head);
  }
  bool isPeptidePair(int i, int j) const {
    const std::string_view ni = atomOf(i), nj = atomOf(j);
    if (sameResidue(i, j) || residue[i].first != residue[j].first || mol[i] != PROTEIN || mol[j] != PROTEIN || ni == nj) return false;
    if (!((ni == "C" && nj == "N") || (ni == "N" && nj == "C"))) return false;
    const int64_t diff = (int64_t)residue[i].second - (int64_t)residue[j].second;
    if (diff == 1 || diff == -1) return true;
    return ni == "C" ? isCyclicRingPair(i, j) : isCyclicRingPair(j, i);
  }
  bool hasFollowing(int i, int j, std::string& out) const {
    if (!labels.empty() ? !peptideEdges.count({std::min(i, j), std::max(i, j)}) : (!isPeptidePair(i, j) || !hasBond(i, j))) return false;
    out = std::string(atomOf(i) == "N" ? resOf(i) : resOf(j));
    return true;
  }
  bool angleFollowing(int oi, int c, int ok, std::string& out) const {
    return (sameResidue(c, ok) && hasFollowing(oi, c, out)) || (sameResidue(c, oi) && hasFollowing(c, ok, out));
  }
  // An edge can exist even when its following residue has an empty label.
  bool followingOfEdge(int i, int j, std::string_view& out) const {
    if (!isPeptidePair(i, j)) return false;
    out = atomOf(i) == "N" ? resOf(i) : resOf(j);
    return true;
  }
  bool isNaLinkBond(int i, int j) const {
    const std::string_view a = atomOf(i), b = atomOf(j);
    if (sameResidue(i, j) || mol[i] != mol[j] || (mol[i] != DNA && mol[i] != RNA) || a == b) return false;
    if (!((a == "O3'" && b == "P") || (a == "P" && b == "O3'")) || residue[i].first != residue[j].first) return false;
    const int64_t diff = (int64_t)residue[i].second - (int64_t)residue[j].second;
    if (diff == 1 || diff == -1) return true;
    return a == "O3'" ? isCyclicRingPair(i, j) : isCyclicRingPair(j, i);
  }
  bool isDisulfide(int i, int j) const {
    return mol[i] == PROTEIN && mol[j] == PROTEIN && resOf(i) == "CYS" && atomOf(i) == "SG" && resOf(j) == "CYS" && atomOf(j) == "SG";
  }
  bool isNaLinkAngle(int oi, int c, int ok) const {
    if (!(mol[oi] == mol[c] && mol[c] == mol[ok])) return false;
    return (sameResidue(c, ok) && isNaLinkBond(oi, c)) || (sameResidue(c, oi) && isNaLinkBond(ok, c));
  }
  std::vector<std::pair<int, int>> nonbondedExclusions(int maxBonds = 3) const {
    const int n = (int)residue.size();
    std::vector<std::pair<int, int>> out;
    if (maxBonds <= 0 || n <= 1) return out;
    const size_t estOut = std::max<size_t>((size_t)n * 4, bonds.size() * 8);
    out.reserve(estOut);
    const int* head = adjHead.data();
    const int* to = adjTo.data();
    std::vector<int> gt;
    gt.reserve(32);
    auto sortAndEmit = [&](int source) {
      const size_t m = gt.size();
      if (m <= 32) {
        int* g = gt.data();
        for (size_t k = 1; k < m; ++k) {
          const int v = g[k];
          size_t p = k;
          while (p > 0 && g[p - 1] > v) { g[p] = g[p - 1]; --p; }
          g[p] = v;
        }
      } else {
        std::sort(gt.begin(), gt.end());
      }
      for (int other : gt) out.emplace_back(source, other);
    };
    if (maxBonds == 3) {
      // Generation-stamped 3-hop unrolled expansion avoids depth resets and skips hop-3 <= source touches.
      std::vector<uint32_t> seen((size_t)n, 0);
      uint32_t* sp = seen.data();
      uint32_t stamp = 0;
      std::vector<int> h1, h2;
      h1.reserve(16);
      h2.reserve(32);
      for (int source = 0; source < n; ++source) {
        const int sBeg = head[source], sEnd = head[source + 1];
        if (sBeg == sEnd) continue;
        if (++stamp == 0) { std::fill(seen.begin(), seen.end(), 0u); stamp = 1; }
        sp[source] = stamp;
        gt.clear();
        h1.clear();
        h2.clear();
        for (int e1 = sBeg; e1 < sEnd; ++e1) {
          const int u = to[e1];
          if (sp[u] != stamp) {
            sp[u] = stamp;
            if (u > source) gt.push_back(u);
            h1.push_back(u);
          }
        }
        for (int u : h1) {
          for (int e2 = head[u], e2End = head[u + 1]; e2 < e2End; ++e2) {
            const int v = to[e2];
            if (sp[v] != stamp) {
              sp[v] = stamp;
              if (v > source) gt.push_back(v);
              h2.push_back(v);
            }
          }
        }
        for (int v : h2) {
          for (int e3 = head[v], e3End = head[v + 1]; e3 < e3End; ++e3) {
            const int w = to[e3];
            if (w > source && sp[w] != stamp) {
              sp[w] = stamp;
              gt.push_back(w);
            }
          }
        }
        sortAndEmit(source);
      }
      return out;
    }
    std::vector<int> depth((size_t)n, -1), queue, visited;
    queue.reserve(32);
    visited.reserve(64);
    int* dep = depth.data();
    for (int source = 0; source < n; ++source) {
      if (head[source] == head[source + 1]) continue;
      queue.clear();
      visited.clear();
      gt.clear();
      queue.push_back(source);
      visited.push_back(source);
      dep[source] = 0;
      for (size_t q = 0; q < queue.size(); ++q) {
        const int node = queue[q], nd = dep[node] + 1;
        const bool expand = nd < maxBonds;
        for (int e = head[node], ee = head[node + 1]; e < ee; ++e) {
          const int other = to[e];
          if (dep[other] < 0) {
            dep[other] = nd;
            visited.push_back(other);
            if (other > source) gt.push_back(other);
            if (expand) queue.push_back(other);
          }
        }
      }
      for (int v : visited) dep[v] = -1;
      sortAndEmit(source);
    }
    return out;
  }
};

// --- the stereochemistry tables (parseStereoTables) ------------------------------------------------------------------

inline std::string canonicalKey(const std::vector<std::string>& atoms) {
  std::vector<std::string> rev(atoms.rbegin(), atoms.rend());
  const auto& pick = atoms < rev ? atoms : rev;           // tuple comparison, element by element
  std::string out;
  for (size_t i = 0; i < pick.size(); ++i) out += (i ? "_" : "") + pick[i];
  return out;
}
inline std::vector<std::string> splitUnderscore(const std::string& s) {
  std::vector<std::string> out;
  size_t at = 0, d;
  while ((d = s.find('_', at)) != std::string::npos) { out.push_back(s.substr(at, d - at)); at = d + 1; }
  out.push_back(s.substr(at));
  return out;
}
using Reference = std::array<double, 2>;
using StereoTable = std::map<std::string, std::map<std::string, Reference>>;
struct Stereo { StereoTable bonds, angles, linkBonds, linkAngles; };

inline Stereo parseStereoTables(const std::string& text) {
  // two levels of mapping over `atom_atom: [mean, sigma]` lists - all the file holds
  Stereo out;
  std::string section, data, residue, key;
  std::vector<double> list;
  StereoTable* table = nullptr;
  auto flush = [&]() {
    if (table && !key.empty() && list.size() == 2) (*table)[residue][canonicalKey(splitUnderscore(key))] = {list[0], list[1]};
    list.clear();
  };
  for (auto& raw : splitLines(text)) {
    std::string line = trimWs(raw);
    if (line.empty() || line[0] == '#') continue;
    size_t indent = raw.find_first_not_of(' ');
    if (line.compare(0, 2, "- ") == 0) { list.push_back(std::strtod(line.c_str() + 2, nullptr)); continue; }
    flush();
    size_t colon = line.rfind(':');
    if (colon == std::string::npos) { key.clear(); continue; }
    std::string k = line.substr(0, colon);
    if (k.size() >= 2 && (k.front() == '\'' || k.front() == '"') && k.back() == k.front())
      k = k.substr(1, k.size() - 2);
    if (indent == 0) { section = k; table = nullptr; }
    else if (indent == 2) {
      data = k;
      bool link = section == "monlib_link";
      table = data == "bond_data" ? (link ? &out.linkBonds : &out.bonds) : data == "angle_data" ? (link ? &out.linkAngles : &out.angles) : nullptr;
    } else if (indent == 4) { residue = k; key.clear(); }
    else key = k;
  }
  flush();
  return out;
}

inline const Reference* lookup(const StereoTable& table, const std::string& residue, const std::vector<std::string>& atoms) {
  auto r = table.find(residue);
  if (r == table.end()) return nullptr;
  auto e = r->second.find(canonicalKey(atoms));
  return e == r->second.end() ? nullptr : &e->second;
}
inline std::string peptideLinkKey(const std::string& following) { return following == "GLY" ? "GLY" : following == "PRO" ? "PRO_TRANS" : "PEPTIDE"; }
using Ref3 = std::array<double, 3>;
inline bool pooledOf(const StereoTable& table, const std::vector<std::string>& names, bool peptide, Ref3& out) {
  std::vector<std::string> ids;
  if (peptide) ids = {"PEPTIDE", "GLY", "PRO_TRANS", "PRO_CIS"};
  else for (int t = 2; t <= 21; ++t) ids.push_back(tokenName(t));
  std::vector<Reference> entries;
  for (auto& i : ids) if (auto r = lookup(table, i, names)) entries.push_back(*r);
  if (entries.empty()) return false;
  double lo = INFINITY, hi = -INFINITY, s = -INFINITY;
  for (auto& e : entries) { lo = std::min(lo, e[0]); hi = std::max(hi, e[0]); s = std::max(s, e[1]); }
  out = {lo, hi, s};
  return true;
}

inline Ref3 bondReference(const Graph& g, int i, int j, const Stereo& t, std::map<std::string, std::pair<bool, Ref3>>& pooled) {
  static const Ref3 fallback = {1.1, 2.2, 0.03};
  const int n = (int)g.residue.size();
  if (i < 0 || i >= n || j < 0 || j >= n)
    throw std::runtime_error("BioEmu2: bondReference atom index out of bounds");
  if (g.mol.size() < (size_t)n || g.isOrdinaryX.size() < (size_t)n ||
      (g.labels.empty() ? (g.atomNameView.size() < (size_t)n || g.resLabelView.size() < (size_t)n)
                        : g.labels.size() < (size_t)n))
    throw std::runtime_error("BioEmu2: incomplete Graph arrays in bondReference");
  std::vector<std::string> names = {std::string(g.atomOf(i)), std::string(g.atomOf(j))};
  bool same = g.sameResidue(i, j);
  std::string following;
  bool hasF = g.hasFollowing(i, j, following);
  if (g.isOrdinaryX[i] != 0 || g.isOrdinaryX[j] != 0) {
    if (same || hasF) {
      std::string k = canonicalKey(names) + "|" + (hasF ? "true" : "false");
      if (!pooled.count(k)) { Ref3 r; bool ok = pooledOf(hasF ? t.linkBonds : t.bonds, names, hasF, r); pooled[k] = {ok, r}; }
      return pooled[k].first ? pooled[k].second : fallback;
    }
    return fallback;
  }
  const Reference* ref = nullptr;
  if (hasF) ref = lookup(t.linkBonds, peptideLinkKey(following), names);
  else if (g.isNaLinkBond(i, j)) ref = lookup(t.linkBonds, "NA", names);
  else if (same) ref = lookup(t.bonds, std::string(g.resOf(i)), names);
  else if (g.isDisulfide(i, j)) ref = lookup(t.linkBonds, "PEPTIDE", names);
  return ref ? Ref3{(*ref)[0], (*ref)[0], (*ref)[1]} : fallback;
}

inline Ref3 angleReference(const Graph& g, int oi, int c, int ok, const Stereo& t, std::map<std::string, std::pair<bool, Ref3>>& pooled) {
  static const Ref3 fallback = {60.0, 180.0, 3.0};
  const int n = (int)g.residue.size();
  if (oi < 0 || oi >= n || c < 0 || c >= n || ok < 0 || ok >= n)
    throw std::runtime_error("BioEmu2: angleReference atom index out of bounds");
  if (g.mol.size() < (size_t)n || g.isOrdinaryX.size() < (size_t)n ||
      (g.labels.empty() ? (g.atomNameView.size() < (size_t)n || g.resLabelView.size() < (size_t)n)
                        : g.labels.size() < (size_t)n))
    throw std::runtime_error("BioEmu2: incomplete Graph arrays in angleReference");
  std::vector<std::string> names = {std::string(g.atomOf(oi)), std::string(g.atomOf(c)), std::string(g.atomOf(ok))};
  bool same = g.sameResidue(oi, c) && g.sameResidue(c, ok);
  std::string following;
  bool peptide = g.angleFollowing(oi, c, ok, following);
  if (g.isOrdinaryX[oi] != 0 || g.isOrdinaryX[c] != 0 || g.isOrdinaryX[ok] != 0) {
    if (same || peptide) {
      std::string k = canonicalKey(names) + "|" + (peptide ? "true" : "false");
      if (!pooled.count(k)) { Ref3 r; bool ok2 = pooledOf(peptide ? t.linkAngles : t.angles, names, peptide, r); pooled[k] = {ok2, r}; }
      return pooled[k].first ? pooled[k].second : fallback;
    }
    return fallback;
  }
  const Reference* ref = nullptr;
  static const Reference disulfide = {104.2, 2.1};
  if (peptide) ref = lookup(t.linkAngles, peptideLinkKey(following), names);
  else if (g.isNaLinkAngle(oi, c, ok)) ref = lookup(t.linkAngles, "NA", names);
  else if (same) ref = lookup(t.angles, std::string(g.resOf(c)), names);
  else if (canonicalKey(names) == "CB_SG_SG" && (g.isDisulfide(c, oi) || g.isDisulfide(c, ok))) ref = &disulfide;
  return ref ? Ref3{(*ref)[0], (*ref)[0], (*ref)[1]} : fallback;
}

inline float checkedSteeringFloat(double v, const char* what) {
  if (!std::isfinite(v) || std::fabs(v) > (double)std::numeric_limits<float>::max())
    throw std::runtime_error(std::string("BioEmu2: ") + what + " is non-finite or out of float range");
  return (float)v;
}

// geometryBounds, in float32 as the vendor's torch arithmetic
inline std::pair<float, float> geometryBounds(const Ref3& reference, double tolerance, bool angle) {
  double lo = reference[0], hi = reference[1], sigma = reference[2];
  if (angle) { lo = (lo * M_PI) / 180; hi = (hi * M_PI) / 180; sigma = (sigma * M_PI) / 180; }
  const float sigmaF = checkedSteeringFloat(sigma, "geometryBounds sigma");
  const float tolF = checkedSteeringFloat(tolerance, "geometryBounds tolerance");
  const float width = checkedSteeringFloat((double)sigmaF * (double)tolF, "geometryBounds width");
  const float loF = checkedSteeringFloat(lo, "geometryBounds lower reference");
  const float hiF = checkedSteeringFloat(hi, "geometryBounds upper reference");
  const float lower = checkedSteeringFloat((double)loF - (double)width, "geometryBounds lower bound");
  const float upper = checkedSteeringFloat((double)hiF + (double)width, "geometryBounds upper bound");
  return {(float)std::max(0.0, (double)lower), (float)std::min(angle ? M_PI : INFINITY, (double)upper)};
}

// --- Tier 2 from the CCD (ligand-tables.js) --------------------------------------------------------------------------

struct LigandTables {
  std::vector<int> boundsI, boundsJ, bondMask, angleMask;
  std::vector<float> upper, lower;
  std::vector<std::array<int, 4>> chiral;
  std::vector<int> chiralOrientation;
  std::vector<std::array<int, 4>> stereo;
  std::vector<int> stereoOrientation;
  std::vector<std::array<int, 6>> planar;
};

namespace tier2 {
inline double rvdw(const std::string& e) {
  if (e.size() == 1) {
    switch (e[0]) {
      case 'H': return 1.2; case 'C': return 1.7; case 'N': return 1.6;
      case 'O': return 1.55; case 'F': return 1.5; case 'I': return 2.1;
      default: return 1.8;
    }
  }
  if (e.size() == 2) {
    if (e == "SI") return 2.1;
    if (e == "BR" || e == "SE") return 1.9;
  }
  return 1.8;
}
using V3 = std::array<double, 3>;
inline V3 sub(const V3& p, const V3& q) { return {p[0] - q[0], p[1] - q[1], p[2] - q[2]}; }
inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double dist(const V3& p, const V3& q) { return jsmath::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]); }
inline double dihedral(const V3& p0, const V3& p1, const V3& p2, const V3& p3) {
  V3 rij = sub(p0, p1), rkj = sub(p2, p1), rkl = sub(p2, p3);
  V3 n1 = cross(rij, rkj), n2 = cross(rkj, rkl);
  const double rkjNorm = std::sqrt(dot(rkj, rkj));
  if (rkjNorm == 0.0) return 0.0;
  return jsmath::atan2(dot(rkj, cross(n1, n2)) / rkjNorm, dot(n1, n2));
}
struct Comp {
  std::vector<std::string> names, element;
  std::vector<V3> xyz;
  std::vector<bool> chiral;
  struct Bond { int a, b; std::string order; bool aromatic, stereo; };
  std::vector<Bond> bonds;
  std::vector<std::vector<int>> neighbours;
};
inline Comp component(const std::string& text) {
  rejectDeclaredCcdMetalBonds(text);
  Comp c;
  CifLoop atoms = loopOf(text, "_chem_comp_atom");
  auto colOf = [](const std::vector<std::string>& cols, const char* name) {
    for (size_t i = 0; i < cols.size(); ++i) if (cols[i] == name) return (int)i;
    return -1;
  };
  auto cell = [](const std::vector<std::string>& row, int at) -> const std::string& {
    static const std::string empty;
    return at < 0 || at >= (int)row.size() ? empty : row[at];
  };
  const int cAtomId = colOf(atoms.columns, "atom_id"), cElem = colOf(atoms.columns, "type_symbol"),
            cStereo = colOf(atoms.columns, "pdbx_stereo_config");
  const int cIdeal[3] = {colOf(atoms.columns, "pdbx_model_Cartn_x_ideal"),
                         colOf(atoms.columns, "pdbx_model_Cartn_y_ideal"),
                         colOf(atoms.columns, "pdbx_model_Cartn_z_ideal")};
  const int cModel[3] = {colOf(atoms.columns, "model_Cartn_x"),
                         colOf(atoms.columns, "model_Cartn_y"),
                         colOf(atoms.columns, "model_Cartn_z")};
  bool ideal = true;
  for (const auto& r : atoms.rows) {
    for (int k = 0; k < 3; ++k) {
      const std::string& v = cell(r, cIdeal[k]);
      char* end = nullptr;
      double d = v.empty() ? NAN : std::strtod(v.c_str(), &end);
      ideal = ideal && !v.empty() && end && *end == '\0' && std::isfinite(d);
    }
    if (!ideal) break;
  }
  const int* cCoord = ideal ? cIdeal : cModel;
  const size_t nAtoms = atoms.rows.size();
  c.names.reserve(nAtoms); c.element.reserve(nAtoms); c.xyz.reserve(nAtoms); c.chiral.reserve(nAtoms);
  std::unordered_map<std::string_view, int> index;
  index.reserve(nAtoms * 2 + 8);
  for (const auto& r : atoms.rows) {
    const int idx = (int)c.names.size();
    c.names.push_back(cell(r, cAtomId));
    const std::string& e = cell(r, cElem);
    c.element.push_back(e.empty() ? "C" : upper(e));
    c.xyz.push_back({std::strtod(cell(r, cCoord[0]).c_str(), nullptr),
                     std::strtod(cell(r, cCoord[1]).c_str(), nullptr),
                     std::strtod(cell(r, cCoord[2]).c_str(), nullptr)});
    const std::string& s = cell(r, cStereo);
    c.chiral.push_back(s == "R" || s == "S");
    index[c.names.back()] = idx;
  }
  CifLoop bonds = loopOf(text, "_chem_comp_bond");
  const int bA1 = colOf(bonds.columns, "atom_id_1"), bA2 = colOf(bonds.columns, "atom_id_2"),
            bOrder = colOf(bonds.columns, "value_order"), bArom = colOf(bonds.columns, "pdbx_aromatic_flag"),
            bStereo = colOf(bonds.columns, "pdbx_stereo_config");
  c.bonds.reserve(bonds.rows.size());
  for (const auto& r : bonds.rows) {
    auto a = index.find(cell(r, bA1)), b = index.find(cell(r, bA2));
    if (a == index.end() || b == index.end() || a->second == b->second) continue;
    const std::string& ord = (bOrder < 0 || bOrder >= (int)r.size()) ? std::string("SING") : r[bOrder];
    const bool arom = bArom >= 0 && bArom < (int)r.size() && r[bArom] == "Y";
    const bool st = bStereo >= 0 && bStereo < (int)r.size() && (r[bStereo] == "E" || r[bStereo] == "Z");
    c.bonds.push_back({a->second, b->second, ord, arom, st});
  }
  c.neighbours.resize(c.names.size());
  for (auto& b : c.bonds) {
    auto& na = c.neighbours[b.a];
    if (std::find(na.begin(), na.end(), b.b) == na.end()) na.push_back(b.b);
    auto& nb = c.neighbours[b.b];
    if (std::find(nb.begin(), nb.end(), b.a) == nb.end()) nb.push_back(b.a);
  }
  return c;
}
inline std::vector<std::vector<int>> topological(const std::vector<std::vector<int>>& nb) {
  const size_t n = nb.size();
  if (n > (size_t)INT32_MAX) throw std::runtime_error("BioEmu2: too many component atoms");
  for (size_t s = 0; s < n; ++s) {
    for (int o : nb[s]) {
      if (o < 0 || (size_t)o >= n)
        throw std::runtime_error("BioEmu2: component neighbour index out of bounds");
    }
  }
  std::vector<std::vector<int>> out(n);
  std::vector<int> queue; queue.reserve(n);
  for (size_t s = 0; s < n; ++s) {
    auto& d = out[s]; d.assign(n, -1); d[s] = 0;
    queue.clear(); queue.push_back((int)s);
    for (size_t q = 0; q < queue.size(); ++q)
      for (int o : nb[queue[q]]) if (d[o] < 0) { d[o] = d[queue[q]] + 1; queue.push_back(o); }
  }
  return out;
}
inline std::pair<double, double> cisTrans(double l1, double l2, double l3, double a1, double a2) {
  V3 a = {l1 * jsmath::cos(a1), l1 * jsmath::sin(a1), 0};
  auto at = [&](double phi) { return V3{l2 - l3 * jsmath::cos(a2), l3 * jsmath::sin(a2) * jsmath::cos(phi), l3 * jsmath::sin(a2) * jsmath::sin(phi)}; };
  return {dist(a, at(0)), dist(a, at(M_PI))};
}
}  // namespace tier2

// The distance bounds a CCD component implies: bond and angle spreads, the cis/trans range for a
// 1-4 pair, a van der Waals floor beyond that, then triangle smoothing over every triple.
//
// Factored out of ligandTables so the AF3 export path can have the same numbers. It reads ONLY the
// component - c.xyz, c.neighbours, c.element - so it is the whole of the path-independent half;
// mapping local atom indices onto whatever a caller's atoms are numbered stays with the caller.
// Protenix's own builder is per residue over CCD reference structures (geometry_featurizer.py), so
// this is the same shape of fact, from the same source.
struct ComponentBounds {
  std::vector<std::vector<double>> lower, upper;
  std::vector<std::vector<int>> topo;              // 1 bond, 2 angle, 3 one-four, else further
};

namespace detail {
#if defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__)
#define BIOEMU2_RESTRICT __restrict__
#else
#define BIOEMU2_RESTRICT
#endif
// A pair of packed matrices, two pivot snapshots and 16 doubles of alignment
// slack per allocation. Above this scratch budget the original row path still
// accepts the component. Divide before multiplying and narrow only a valid pitch.
inline constexpr int boundsBlockRows = 32;
inline constexpr int boundsFlatStride(int n, bool vectorized) noexcept {
  if (!vectorized || n < 8) return 0;
  constexpr size_t budget = (16u << 20) / sizeof(double);
  const size_t padded = ((size_t)n + 7) & ~size_t(7);
  const size_t pitch = padded + ((padded & 63) == 0 ? 8 : 0);
  const size_t rows = (size_t)n + std::min(n, boundsBlockRows);
  return pitch <= (budget - 32) / 2 / rows ? (int)pitch : 0;
}

static_assert(boundsFlatStride(8, false) == 0 && boundsFlatStride(64, true) == 72);
static_assert(boundsFlatStride(1008, true) == 1008 && boundsFlatStride(1009, true) == 0);
static_assert(boundsFlatStride(INT32_MAX, true) == 0);

inline void relaxBoundsDisjoint(double* BIOEMU2_RESTRICT ui, double* BIOEMU2_RESTRICT li,
                                const double* BIOEMU2_RESTRICT uk, const double* BIOEMU2_RESTRICT lk,
                                double uik, double lik, int jLo, int jHi) {
  for (int j = jLo; j < jHi; ++j) {
    const double ukj = uk[j], u = uik + ukj;
    ui[j] = u < ui[j] ? u : ui[j];
    const double l1 = lik - ukj, l2 = lk[j] - uik, l = l1 < l2 ? l2 : l1;
    li[j] = l > li[j] ? l : li[j];
  }
}

inline void fillPivotRowK(const double* BIOEMU2_RESTRICT flatU, const double* BIOEMU2_RESTRICT flatL,
                          double* BIOEMU2_RESTRICT uk, double* BIOEMU2_RESTRICT lk,
                          int k, int n, int nPad8, int rowStride) noexcept {
  for (int m = 0; m < k; ++m) {
    uk[m] = flatU[(size_t)m * (size_t)rowStride + (size_t)k];
    lk[m] = flatL[(size_t)m * (size_t)rowStride + (size_t)k];
  }
  uk[k] = 1000.0;
  lk[k] = 0.0;
  if (k + 1 < n) {
    std::memcpy(uk + k + 1, flatU + (size_t)k * (size_t)rowStride + (size_t)(k + 1),
                (size_t)(n - k - 1) * sizeof(double));
    std::memcpy(lk + k + 1, flatL + (size_t)k * (size_t)rowStride + (size_t)(k + 1),
                (size_t)(n - k - 1) * sizeof(double));
  }
  for (int m = n; m < nPad8; ++m) { uk[m] = 1000.0; lk[m] = 0.0; }
}

// Bit-exact B-chunked register-tiled triangle smoothing for finite non-negative symmetric bounds.
// Every (i, j) pair sees k = 0, 1, ..., n-1 in exact sequential order with identical IEEE-754 +, -, <, >
// operations (zero FMA, VMINPD(nu, cu) == (nu < cu ? nu : cu), VMAXPD(b, a) == (a < b ? b : a) even on -0.0).
// Lower triangle (j <= i) and tail padding [n, nPad8) hold (U=0.0, L=+inf) and are never read or emitted.
inline void smoothFiniteFlatScalar(double* BIOEMU2_RESTRICT flatU, double* BIOEMU2_RESTRICT flatL,
                                   double* BIOEMU2_RESTRICT uk, double* BIOEMU2_RESTRICT lk,
                                   int n, int nPad8, int rowStride) noexcept {
  for (int k = 0; k < n; ++k) {
    fillPivotRowK(flatU, flatL, uk, lk, k, n, nPad8, rowStride);
    for (int i = 0; i < k; ++i) {
      relaxBoundsDisjoint(flatU + (size_t)i * (size_t)rowStride,
                          flatL + (size_t)i * (size_t)rowStride,
                          uk, lk, uk[i], lk[i], i + 1, n);
    }
    for (int i = k + 1; i < n - 1; ++i) {
      relaxBoundsDisjoint(flatU + (size_t)i * (size_t)rowStride,
                          flatL + (size_t)i * (size_t)rowStride,
                          uk, lk, uk[i], lk[i], i + 1, n);
    }
  }
}

#if LF_BIOEMU2_STEERING_X86_AVX512 && !defined(__CUDACC__)
__attribute__((target("avx512f"), noinline))
inline void smoothFiniteFlatAvx512F(double* BIOEMU2_RESTRICT flatU, double* BIOEMU2_RESTRICT flatL,
                                    double* BIOEMU2_RESTRICT snapU, double* BIOEMU2_RESTRICT snapL,
                                    int n, int nPad8, int rowStride) noexcept {
  constexpr int B = boundsBlockRows;
  for (int kb = 0; kb < n; kb += B) {
    const int kEnd = (kb + B < n) ? (kb + B) : n;
    const int bLen = kEnd - kb;
    const int jColEnd = (kEnd == n) ? nPad8 : kEnd;

    // Phase 1: advance pivot cross (col band [0,kb)x[kb,kEnd), diag+row band [kb,kEnd)x[i+1,n))
    // sequentially for k = kb..kEnd-1 while capturing exact (k)-state pivot snapshots.
    for (int t = 0; t < bLen; ++t) {
      const int k = kb + t;
      double* uk = snapU + (size_t)t * (size_t)rowStride;
      double* lk = snapL + (size_t)t * (size_t)rowStride;
      fillPivotRowK(flatU, flatL, uk, lk, k, n, nPad8, rowStride);

      for (int i = 0; i < kb; ++i) {
        double* ui = flatU + (size_t)i * (size_t)rowStride;
        double* li = flatL + (size_t)i * (size_t)rowStride;
        const __m512d vu = _mm512_set1_pd(uk[i]);
        const __m512d vl = _mm512_set1_pd(lk[i]);
        for (int j = kb; j < jColEnd; j += 8) {
          const __m512d ukj = _mm512_load_pd(uk + j);
          const __m512d lkj = _mm512_load_pd(lk + j);
          _mm512_store_pd(ui + j, _mm512_min_pd(_mm512_add_pd(vu, ukj), _mm512_load_pd(ui + j)));
          const __m512d nl = _mm512_max_pd(_mm512_sub_pd(lkj, vu), _mm512_sub_pd(vl, ukj));
          _mm512_store_pd(li + j, _mm512_max_pd(nl, _mm512_load_pd(li + j)));
        }
      }

      for (int i = kb; i < kEnd; ++i) {
        if (i == k) continue;
        double* ui = flatU + (size_t)i * (size_t)rowStride;
        double* li = flatL + (size_t)i * (size_t)rowStride;
        const __m512d vu = _mm512_set1_pd(uk[i]);
        const __m512d vl = _mm512_set1_pd(lk[i]);
        const int jStart = (i + 1) & ~7;
        for (int j = jStart; j < nPad8; j += 8) {
          const __m512d ukj = _mm512_load_pd(uk + j);
          const __m512d lkj = _mm512_load_pd(lk + j);
          _mm512_store_pd(ui + j, _mm512_min_pd(_mm512_add_pd(vu, ukj), _mm512_load_pd(ui + j)));
          const __m512d nl = _mm512_max_pd(_mm512_sub_pd(lkj, vu), _mm512_sub_pd(vl, ukj));
          _mm512_store_pd(li + j, _mm512_max_pd(nl, _mm512_load_pd(li + j)));
        }
      }
    }

    // Phase 2: 4x16 register-tiled update across the three non-pivot upper-triangle regions.
    double uikBuf[4][B], likBuf[4][B];
    for (int reg = 0; reg < 3; ++reg) {
      int iBeg, iEnd, jLimLo, jLimHi;
      if (reg == 0) { iBeg = 0; iEnd = kb; jLimLo = 0; jLimHi = kb; }
      else if (reg == 1) { if (kEnd >= n) continue; iBeg = 0; iEnd = kb; jLimLo = kEnd; jLimHi = nPad8; }
      else { if (kEnd >= n - 1) continue; iBeg = kEnd; iEnd = n - 1; jLimLo = kEnd; jLimHi = nPad8; }

      int i = iBeg;
      for (; i + 4 <= iEnd; i += 4) {
        for (int t = 0; t < bLen; ++t) {
          const double* uk = snapU + (size_t)t * (size_t)rowStride + i;
          const double* lk = snapL + (size_t)t * (size_t)rowStride + i;
          uikBuf[0][t] = uk[0]; likBuf[0][t] = lk[0];
          uikBuf[1][t] = uk[1]; likBuf[1][t] = lk[1];
          uikBuf[2][t] = uk[2]; likBuf[2][t] = lk[2];
          uikBuf[3][t] = uk[3]; likBuf[3][t] = lk[3];
        }
        double* u0 = flatU + (size_t)(i + 0) * (size_t)rowStride;
        double* u1 = flatU + (size_t)(i + 1) * (size_t)rowStride;
        double* u2 = flatU + (size_t)(i + 2) * (size_t)rowStride;
        double* u3 = flatU + (size_t)(i + 3) * (size_t)rowStride;
        double* l0 = flatL + (size_t)(i + 0) * (size_t)rowStride;
        double* l1 = flatL + (size_t)(i + 1) * (size_t)rowStride;
        double* l2 = flatL + (size_t)(i + 2) * (size_t)rowStride;
        double* l3 = flatL + (size_t)(i + 3) * (size_t)rowStride;
        int jStart = (i + 1) & ~7;
        if (jStart < jLimLo) jStart = jLimLo;
        int j = jStart;
        for (; j + 16 <= jLimHi; j += 16) {
          __m512d cu00 = _mm512_load_pd(u0 + j), cu01 = _mm512_load_pd(u0 + j + 8);
          __m512d cu10 = _mm512_load_pd(u1 + j), cu11 = _mm512_load_pd(u1 + j + 8);
          __m512d cu20 = _mm512_load_pd(u2 + j), cu21 = _mm512_load_pd(u2 + j + 8);
          __m512d cu30 = _mm512_load_pd(u3 + j), cu31 = _mm512_load_pd(u3 + j + 8);
          __m512d cl00 = _mm512_load_pd(l0 + j), cl01 = _mm512_load_pd(l0 + j + 8);
          __m512d cl10 = _mm512_load_pd(l1 + j), cl11 = _mm512_load_pd(l1 + j + 8);
          __m512d cl20 = _mm512_load_pd(l2 + j), cl21 = _mm512_load_pd(l2 + j + 8);
          __m512d cl30 = _mm512_load_pd(l3 + j), cl31 = _mm512_load_pd(l3 + j + 8);
          for (int t = 0; t < bLen; ++t) {
            const double* uk = snapU + (size_t)t * (size_t)rowStride;
            const double* lk = snapL + (size_t)t * (size_t)rowStride;
            const __m512d ukj0 = _mm512_load_pd(uk + j);
            const __m512d ukj1 = _mm512_load_pd(uk + j + 8);
            const __m512d lkj0 = _mm512_load_pd(lk + j);
            const __m512d lkj1 = _mm512_load_pd(lk + j + 8);
            #define LF_B2S_512_STEP2(CU0, CU1, CL0, CL1, R) do { \
              const __m512d vu = _mm512_set1_pd(uikBuf[R][t]); \
              const __m512d vl = _mm512_set1_pd(likBuf[R][t]); \
              CU0 = _mm512_min_pd(_mm512_add_pd(vu, ukj0), CU0); \
              CU1 = _mm512_min_pd(_mm512_add_pd(vu, ukj1), CU1); \
              CL0 = _mm512_max_pd(_mm512_max_pd(_mm512_sub_pd(lkj0, vu), _mm512_sub_pd(vl, ukj0)), CL0); \
              CL1 = _mm512_max_pd(_mm512_max_pd(_mm512_sub_pd(lkj1, vu), _mm512_sub_pd(vl, ukj1)), CL1); \
            } while (0)
            LF_B2S_512_STEP2(cu00, cu01, cl00, cl01, 0);
            LF_B2S_512_STEP2(cu10, cu11, cl10, cl11, 1);
            LF_B2S_512_STEP2(cu20, cu21, cl20, cl21, 2);
            LF_B2S_512_STEP2(cu30, cu31, cl30, cl31, 3);
            #undef LF_B2S_512_STEP2
          }
          _mm512_store_pd(u0 + j, cu00); _mm512_store_pd(u0 + j + 8, cu01);
          _mm512_store_pd(u1 + j, cu10); _mm512_store_pd(u1 + j + 8, cu11);
          _mm512_store_pd(u2 + j, cu20); _mm512_store_pd(u2 + j + 8, cu21);
          _mm512_store_pd(u3 + j, cu30); _mm512_store_pd(u3 + j + 8, cu31);
          _mm512_store_pd(l0 + j, cl00); _mm512_store_pd(l0 + j + 8, cl01);
          _mm512_store_pd(l1 + j, cl10); _mm512_store_pd(l1 + j + 8, cl11);
          _mm512_store_pd(l2 + j, cl20); _mm512_store_pd(l2 + j + 8, cl21);
          _mm512_store_pd(l3 + j, cl30); _mm512_store_pd(l3 + j + 8, cl31);
        }
        for (; j < jLimHi; j += 8) {
          __m512d cu0 = _mm512_load_pd(u0 + j), cu1 = _mm512_load_pd(u1 + j);
          __m512d cu2 = _mm512_load_pd(u2 + j), cu3 = _mm512_load_pd(u3 + j);
          __m512d cl0 = _mm512_load_pd(l0 + j), cl1 = _mm512_load_pd(l1 + j);
          __m512d cl2 = _mm512_load_pd(l2 + j), cl3 = _mm512_load_pd(l3 + j);
          for (int t = 0; t < bLen; ++t) {
            const double* uk = snapU + (size_t)t * (size_t)rowStride;
            const double* lk = snapL + (size_t)t * (size_t)rowStride;
            const __m512d ukj = _mm512_load_pd(uk + j);
            const __m512d lkj = _mm512_load_pd(lk + j);
            #define LF_B2S_512_STEP1(CU, CL, R) do { \
              const __m512d vu = _mm512_set1_pd(uikBuf[R][t]); \
              const __m512d vl = _mm512_set1_pd(likBuf[R][t]); \
              CU = _mm512_min_pd(_mm512_add_pd(vu, ukj), CU); \
              CL = _mm512_max_pd(_mm512_max_pd(_mm512_sub_pd(lkj, vu), _mm512_sub_pd(vl, ukj)), CL); \
            } while (0)
            LF_B2S_512_STEP1(cu0, cl0, 0);
            LF_B2S_512_STEP1(cu1, cl1, 1);
            LF_B2S_512_STEP1(cu2, cl2, 2);
            LF_B2S_512_STEP1(cu3, cl3, 3);
            #undef LF_B2S_512_STEP1
          }
          _mm512_store_pd(u0 + j, cu0); _mm512_store_pd(u1 + j, cu1);
          _mm512_store_pd(u2 + j, cu2); _mm512_store_pd(u3 + j, cu3);
          _mm512_store_pd(l0 + j, cl0); _mm512_store_pd(l1 + j, cl1);
          _mm512_store_pd(l2 + j, cl2); _mm512_store_pd(l3 + j, cl3);
        }
      }
      for (; i < iEnd; ++i) {
        for (int t = 0; t < bLen; ++t) {
          uikBuf[0][t] = snapU[(size_t)t * (size_t)rowStride + (size_t)i];
          likBuf[0][t] = snapL[(size_t)t * (size_t)rowStride + (size_t)i];
        }
        double* u0 = flatU + (size_t)i * (size_t)rowStride;
        double* l0 = flatL + (size_t)i * (size_t)rowStride;
        int jStart = (i + 1) & ~7;
        if (jStart < jLimLo) jStart = jLimLo;
        for (int j = jStart; j < jLimHi; j += 8) {
          __m512d cu0 = _mm512_load_pd(u0 + j);
          __m512d cl0 = _mm512_load_pd(l0 + j);
          for (int t = 0; t < bLen; ++t) {
            const __m512d ukj = _mm512_load_pd(snapU + (size_t)t * (size_t)rowStride + j);
            const __m512d lkj = _mm512_load_pd(snapL + (size_t)t * (size_t)rowStride + j);
            const __m512d vu = _mm512_set1_pd(uikBuf[0][t]);
            const __m512d vl = _mm512_set1_pd(likBuf[0][t]);
            cu0 = _mm512_min_pd(_mm512_add_pd(vu, ukj), cu0);
            cl0 = _mm512_max_pd(_mm512_max_pd(_mm512_sub_pd(lkj, vu), _mm512_sub_pd(vl, ukj)), cl0);
          }
          _mm512_store_pd(u0 + j, cu0);
          _mm512_store_pd(l0 + j, cl0);
        }
      }
    }
  }
}
#endif

#if LF_BIOEMU2_STEERING_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2"), noinline))
inline void smoothFiniteFlatAvx2(double* BIOEMU2_RESTRICT flatU, double* BIOEMU2_RESTRICT flatL,
                                 double* BIOEMU2_RESTRICT snapU, double* BIOEMU2_RESTRICT snapL,
                                 int n, int nPad8, int rowStride) noexcept {
  constexpr int B = boundsBlockRows;
  for (int kb = 0; kb < n; kb += B) {
    const int kEnd = (kb + B < n) ? (kb + B) : n;
    const int bLen = kEnd - kb;
    const int jColEnd = (kEnd == n) ? nPad8 : kEnd;

    for (int t = 0; t < bLen; ++t) {
      const int k = kb + t;
      double* uk = snapU + (size_t)t * (size_t)rowStride;
      double* lk = snapL + (size_t)t * (size_t)rowStride;
      fillPivotRowK(flatU, flatL, uk, lk, k, n, nPad8, rowStride);

      for (int i = 0; i < kb; ++i) {
        double* ui = flatU + (size_t)i * (size_t)rowStride;
        double* li = flatL + (size_t)i * (size_t)rowStride;
        const __m256d vu = _mm256_set1_pd(uk[i]);
        const __m256d vl = _mm256_set1_pd(lk[i]);
        for (int j = kb; j < jColEnd; j += 4) {
          const __m256d ukj = _mm256_load_pd(uk + j);
          const __m256d lkj = _mm256_load_pd(lk + j);
          _mm256_store_pd(ui + j, _mm256_min_pd(_mm256_add_pd(vu, ukj), _mm256_load_pd(ui + j)));
          const __m256d nl = _mm256_max_pd(_mm256_sub_pd(lkj, vu), _mm256_sub_pd(vl, ukj));
          _mm256_store_pd(li + j, _mm256_max_pd(nl, _mm256_load_pd(li + j)));
        }
      }

      for (int i = kb; i < kEnd; ++i) {
        if (i == k) continue;
        double* ui = flatU + (size_t)i * (size_t)rowStride;
        double* li = flatL + (size_t)i * (size_t)rowStride;
        const __m256d vu = _mm256_set1_pd(uk[i]);
        const __m256d vl = _mm256_set1_pd(lk[i]);
        const int jStart = (i + 1) & ~3;
        for (int j = jStart; j < nPad8; j += 4) {
          const __m256d ukj = _mm256_load_pd(uk + j);
          const __m256d lkj = _mm256_load_pd(lk + j);
          _mm256_store_pd(ui + j, _mm256_min_pd(_mm256_add_pd(vu, ukj), _mm256_load_pd(ui + j)));
          const __m256d nl = _mm256_max_pd(_mm256_sub_pd(lkj, vu), _mm256_sub_pd(vl, ukj));
          _mm256_store_pd(li + j, _mm256_max_pd(nl, _mm256_load_pd(li + j)));
        }
      }
    }

    double uikBuf[2][B], likBuf[2][B];
    for (int reg = 0; reg < 3; ++reg) {
      int iBeg, iEnd, jLimLo, jLimHi;
      if (reg == 0) { iBeg = 0; iEnd = kb; jLimLo = 0; jLimHi = kb; }
      else if (reg == 1) { if (kEnd >= n) continue; iBeg = 0; iEnd = kb; jLimLo = kEnd; jLimHi = nPad8; }
      else { if (kEnd >= n - 1) continue; iBeg = kEnd; iEnd = n - 1; jLimLo = kEnd; jLimHi = nPad8; }

      int i = iBeg;
      for (; i + 2 <= iEnd; i += 2) {
        for (int t = 0; t < bLen; ++t) {
          const double* uk = snapU + (size_t)t * (size_t)rowStride + i;
          const double* lk = snapL + (size_t)t * (size_t)rowStride + i;
          uikBuf[0][t] = uk[0]; likBuf[0][t] = lk[0];
          uikBuf[1][t] = uk[1]; likBuf[1][t] = lk[1];
        }
        double* u0 = flatU + (size_t)(i + 0) * (size_t)rowStride;
        double* u1 = flatU + (size_t)(i + 1) * (size_t)rowStride;
        double* l0 = flatL + (size_t)(i + 0) * (size_t)rowStride;
        double* l1 = flatL + (size_t)(i + 1) * (size_t)rowStride;
        int jStart = (i + 1) & ~3;
        if (jStart < jLimLo) jStart = jLimLo;
        int j = jStart;
        for (; j + 8 <= jLimHi; j += 8) {
          __m256d cu00 = _mm256_load_pd(u0 + j), cu01 = _mm256_load_pd(u0 + j + 4);
          __m256d cu10 = _mm256_load_pd(u1 + j), cu11 = _mm256_load_pd(u1 + j + 4);
          __m256d cl00 = _mm256_load_pd(l0 + j), cl01 = _mm256_load_pd(l0 + j + 4);
          __m256d cl10 = _mm256_load_pd(l1 + j), cl11 = _mm256_load_pd(l1 + j + 4);
          for (int t = 0; t < bLen; ++t) {
            const double* uk = snapU + (size_t)t * (size_t)rowStride;
            const double* lk = snapL + (size_t)t * (size_t)rowStride;
            const __m256d ukj0 = _mm256_load_pd(uk + j);
            const __m256d ukj1 = _mm256_load_pd(uk + j + 4);
            const __m256d lkj0 = _mm256_load_pd(lk + j);
            const __m256d lkj1 = _mm256_load_pd(lk + j + 4);
            const __m256d vu0 = _mm256_set1_pd(uikBuf[0][t]), vl0 = _mm256_set1_pd(likBuf[0][t]);
            cu00 = _mm256_min_pd(_mm256_add_pd(vu0, ukj0), cu00);
            cu01 = _mm256_min_pd(_mm256_add_pd(vu0, ukj1), cu01);
            cl00 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj0, vu0), _mm256_sub_pd(vl0, ukj0)), cl00);
            cl01 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj1, vu0), _mm256_sub_pd(vl0, ukj1)), cl01);
            const __m256d vu1 = _mm256_set1_pd(uikBuf[1][t]), vl1 = _mm256_set1_pd(likBuf[1][t]);
            cu10 = _mm256_min_pd(_mm256_add_pd(vu1, ukj0), cu10);
            cu11 = _mm256_min_pd(_mm256_add_pd(vu1, ukj1), cu11);
            cl10 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj0, vu1), _mm256_sub_pd(vl1, ukj0)), cl10);
            cl11 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj1, vu1), _mm256_sub_pd(vl1, ukj1)), cl11);
          }
          _mm256_store_pd(u0 + j, cu00); _mm256_store_pd(u0 + j + 4, cu01);
          _mm256_store_pd(u1 + j, cu10); _mm256_store_pd(u1 + j + 4, cu11);
          _mm256_store_pd(l0 + j, cl00); _mm256_store_pd(l0 + j + 4, cl01);
          _mm256_store_pd(l1 + j, cl10); _mm256_store_pd(l1 + j + 4, cl11);
        }
        for (; j < jLimHi; j += 4) {
          __m256d cu0 = _mm256_load_pd(u0 + j), cu1 = _mm256_load_pd(u1 + j);
          __m256d cl0 = _mm256_load_pd(l0 + j), cl1 = _mm256_load_pd(l1 + j);
          for (int t = 0; t < bLen; ++t) {
            const __m256d ukj = _mm256_load_pd(snapU + (size_t)t * (size_t)rowStride + j);
            const __m256d lkj = _mm256_load_pd(snapL + (size_t)t * (size_t)rowStride + j);
            const __m256d vu0 = _mm256_set1_pd(uikBuf[0][t]), vl0 = _mm256_set1_pd(likBuf[0][t]);
            cu0 = _mm256_min_pd(_mm256_add_pd(vu0, ukj), cu0);
            cl0 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj, vu0), _mm256_sub_pd(vl0, ukj)), cl0);
            const __m256d vu1 = _mm256_set1_pd(uikBuf[1][t]), vl1 = _mm256_set1_pd(likBuf[1][t]);
            cu1 = _mm256_min_pd(_mm256_add_pd(vu1, ukj), cu1);
            cl1 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj, vu1), _mm256_sub_pd(vl1, ukj)), cl1);
          }
          _mm256_store_pd(u0 + j, cu0); _mm256_store_pd(u1 + j, cu1);
          _mm256_store_pd(l0 + j, cl0); _mm256_store_pd(l1 + j, cl1);
        }
      }
      for (; i < iEnd; ++i) {
        for (int t = 0; t < bLen; ++t) {
          uikBuf[0][t] = snapU[(size_t)t * (size_t)rowStride + (size_t)i];
          likBuf[0][t] = snapL[(size_t)t * (size_t)rowStride + (size_t)i];
        }
        double* u0 = flatU + (size_t)i * (size_t)rowStride;
        double* l0 = flatL + (size_t)i * (size_t)rowStride;
        int jStart = (i + 1) & ~3;
        if (jStart < jLimLo) jStart = jLimLo;
        for (int j = jStart; j < jLimHi; j += 4) {
          __m256d cu0 = _mm256_load_pd(u0 + j);
          __m256d cl0 = _mm256_load_pd(l0 + j);
          for (int t = 0; t < bLen; ++t) {
            const __m256d ukj = _mm256_load_pd(snapU + (size_t)t * (size_t)rowStride + j);
            const __m256d lkj = _mm256_load_pd(snapL + (size_t)t * (size_t)rowStride + j);
            const __m256d vu0 = _mm256_set1_pd(uikBuf[0][t]), vl0 = _mm256_set1_pd(likBuf[0][t]);
            cu0 = _mm256_min_pd(_mm256_add_pd(vu0, ukj), cu0);
            cl0 = _mm256_max_pd(_mm256_max_pd(_mm256_sub_pd(lkj, vu0), _mm256_sub_pd(vl0, ukj)), cl0);
          }
          _mm256_store_pd(u0 + j, cu0);
          _mm256_store_pd(l0 + j, cl0);
        }
      }
    }
  }
}
#endif
#undef BIOEMU2_RESTRICT
}  // namespace detail

// planarRings tightens one kind of pair and is set by the AF3 guidance exporter alone: BioEmu-2
// calls this without it and its tables do not move.
//
// A one-four pair inside a ring does not rotate about its middle bond, so the cis-to-trans range
// below is far wider than the ring allows - RDKit's own bounds matrix gives benzene's para pairs
// 0.207 A where that range gives 0.902 (colabfold-agents#8, 8165369066). Where the four atoms lie
// in a ring AND sit flat in the reference conformer, the torsion is held at 0 or pi and the
// reference distance is where it stays, so the interval becomes that distance with a tolerance.
//
// Only the flat case. On a saturated ring the cis-to-trans range is already TIGHTER than RDKit's
// (cyclohexane 1.368 against 1.467, glucose 1.085-1.124 against 1.274-1.389), so those keep it.
inline ComponentBounds componentBounds(const tier2::Comp& c, bool planarRings = false) {
  using namespace tier2;
  ComponentBounds out;
  if (c.names.size() > (size_t)INT32_MAX) throw std::runtime_error("BioEmu2: too many component atoms");
  const size_t nsz = c.names.size();
  if (c.element.size() < nsz || c.xyz.size() < nsz || c.neighbours.size() != nsz)
    throw std::runtime_error("BioEmu2: component arrays do not match names size");
  const int n = (int)nsz;
  out.topo = topological(c.neighbours);
  const auto& topo = out.topo;
  out.lower.assign(n, std::vector<double>(n, 0.0));
  out.upper.assign(n, std::vector<double>(n, 1000.0));
  if (n <= 1) return out;
  // The scalar path and larger components relax the bounds in these result rows.
  auto& L = out.lower;
  auto& U = out.upper;
  std::vector<double> vdwR((size_t)n);
  for (int i = 0; i < n; ++i) vdwR[i] = rvdw(c.element[i]);
  // How far a flat one-four pair may sit from where the reference conformer puts it. RDKit's
  // matrix gives these pairs 0.153 to 0.207 A across benzene, naphthalene, caffeine and ATP's
  // adenine, so +/- 0.10 lands at the wide end of that and never inside it.
  constexpr double PLANAR_14_TOLERANCE = 0.10;
  // How far a ring atom may sit off its ring's own plane and the ring still count as flat.
  // A benzene reads about 0, a chair or boat cyclohexane over an Angstrom.
  constexpr double PLANAR_RING_FLAT = 0.10;

  // Is i-b-cc-j inside a ring whose every atom is flat?
  //
  // The WHOLE ring has to be flat, not just this torsion. A boat cyclohexane has two eclipsed
  // torsions, so testing the torsion alone calls it planar and locks a ring that in truth turns
  // over - that is what the first version of this did, and the conformer our own featuriser
  // generates for C1CCCCC1 is a boat, so it fired there. A flat ring is a real constraint; a flat
  // torsion in a puckered one is a coincidence of the reference conformer.
  std::vector<int> ringPrev, ringQueue, ringAtoms;
  if (planarRings) { ringPrev.resize((size_t)n); ringQueue.reserve((size_t)n); ringAtoms.reserve((size_t)n); }
  auto flatInRing = [&](int i, int b, int cc, int j) {
    // The ring: the shortest way back from j to i that does not use this path's three bonds.
    auto onPath = [&](int u, int v) {
      return (u == i && v == b) || (u == b && v == i) || (u == b && v == cc) ||
             (u == cc && v == b) || (u == cc && v == j) || (u == j && v == cc);
    };
    ringPrev.assign((size_t)n, -2);
    ringQueue.clear();
    ringQueue.push_back(j);
    ringPrev[(size_t)j] = -1;
    for (size_t q = 0; q < ringQueue.size() && ringPrev[(size_t)i] == -2; ++q) {
      const int cur = ringQueue[q];
      for (int nx : c.neighbours[(size_t)cur]) {
        if (onPath(cur, nx) || ringPrev[(size_t)nx] != -2) continue;
        ringPrev[(size_t)nx] = cur;
        if (nx == i) break;
        ringQueue.push_back(nx);
      }
    }
    if (ringPrev[(size_t)i] == -2) return false;                 // no way round: not a ring
    ringAtoms.clear();
    ringAtoms.push_back(i); ringAtoms.push_back(b); ringAtoms.push_back(cc); ringAtoms.push_back(j);
    for (int at = ringPrev[(size_t)i]; at != -1; at = ringPrev[(size_t)at]) {
      if (at != j) ringAtoms.push_back(at);
      if ((int)ringAtoms.size() > n) return false;                // (a malformed graph)
    }
    if (ringAtoms.size() < 5) {
      for (int at : ringAtoms) {
        const V3& p = c.xyz[(size_t)at];
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return false;
      }
      return true;                                                // (three or four finite atoms are always flat)
    }
    // Flat: every ring atom close to the plane of the first three.
    const V3 nrm = cross(sub(c.xyz[ringAtoms[1]], c.xyz[ringAtoms[0]]), sub(c.xyz[ringAtoms[2]], c.xyz[ringAtoms[0]]));
    const double len = std::sqrt(dot(nrm, nrm));
    if (!(len > 0.0) || !std::isfinite(len)) return false;
    for (int at : ringAtoms) {
      const V3 r = sub(c.xyz[at], c.xyz[ringAtoms[0]]);
      if (!(std::fabs(dot(r, nrm) / len) <= PLANAR_RING_FLAT)) return false;
    }
    return true;
  };

  auto angleAt = [&](int i, int j, int k) {
    V3 u = sub(c.xyz[i], c.xyz[j]), v = sub(c.xyz[k], c.xyz[j]);
    // (two atoms in one place have no angle: 0/0 is taken as 0 degrees, a NaN limit would reach the potentials)
    const double du = dot(u, u), dv = dot(v, v);
    const double prod = du * dv;
    if (prod > 0.0 && std::isfinite(prod)) {
      const double uv = dot(u, v);
      if (std::isfinite(uv))
        return jsmath::acos(std::max(-1.0, std::min(1.0, uv / std::sqrt(prod))));
    }
    double lu = std::sqrt(du), lv = std::sqrt(dv);
    if (!std::isfinite(lu) || !std::isfinite(lv) || !(lu > 0.0) || !(lv > 0.0)) {
      const double su = std::max({std::fabs(u[0]), std::fabs(u[1]), std::fabs(u[2])});
      const double sv = std::max({std::fabs(v[0]), std::fabs(v[1]), std::fabs(v[2])});
      if (!(su > 0.0) || !(sv > 0.0) || !std::isfinite(su) || !std::isfinite(sv)) return 0.0;
      u = {u[0] / su, u[1] / su, u[2] / su};
      v = {v[0] / sv, v[1] / sv, v[2] / sv};
      lu = std::sqrt(dot(u, u));
      lv = std::sqrt(dot(v, v));
      if (!(lu > 0.0) || !(lv > 0.0)) return 0.0;
      return jsmath::acos(std::max(-1.0, std::min(1.0, dot(u, v) / (lu * lv))));
    }
    const double cosVal = (u[0] / lu) * (v[0] / lv) + (u[1] / lu) * (v[1] / lv) + (u[2] / lu) * (v[2] / lv);
    return jsmath::acos(std::max(-1.0, std::min(1.0, cosVal)));
  };
#if LF_BIOEMU2_STEERING_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = lf::detail::hasAvx512F();
#else
  const bool useAvx512 = false;
#endif
#if LF_BIOEMU2_STEERING_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = !useAvx512 && lf::detail::hasAvx2();
#else
  const bool useAvx2 = false;
#endif
  const int rowStride = detail::boundsFlatStride(n, useAvx512 || useAvx2);
  const bool useFlat = rowStride != 0;
  const int nPad8 = useFlat ? (n + 7) & ~7 : 0;
  std::vector<double> flatBuf;
  double* flatU = nullptr;
  double* flatL = nullptr;
  const double posInf = std::numeric_limits<double>::infinity();
  if (useFlat) {
    const size_t matDoubles = (size_t)n * (size_t)rowStride;
    flatBuf.resize(2 * matDoubles + 16);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(flatBuf.data());
    flatU = reinterpret_cast<double*>((raw + 63u) & ~uintptr_t(63u));
    flatL = flatU + matDoubles;
    for (int i = 0; i < n; ++i) {
      double* ui = flatU + (size_t)i * (size_t)rowStride;
      double* li = flatL + (size_t)i * (size_t)rowStride;
      for (int j = 0; j <= i; ++j) { ui[j] = 0.0; li[j] = posInf; }
      for (int j = n; j < nPad8; ++j) { ui[j] = 0.0; li[j] = posInf; }
    }
  }
  bool allFinite = true;
  for (int i = 0; i < n; ++i) {
    double* ui = useFlat ? (flatU + (size_t)i * (size_t)rowStride) : nullptr;
    double* li = useFlat ? (flatL + (size_t)i * (size_t)rowStride) : nullptr;
    for (int j = i + 1; j < n; ++j) {
      double d = dist(c.xyz[i], c.xyz[j]), l, h;
      const int tij = topo[i][j];
      if (tij == 1) { l = d - 0.01; h = d + 0.01; }
      else if (tij == 2) { l = d - 0.04; h = d + 0.04; }
      else if (tij == 3) {
        int b = -1, cc = -1;
        for (int x : c.neighbours[i]) if (topo[x][j] == 2) { b = x; break; }
        if (b >= 0) for (int x : c.neighbours[j]) if (topo[x][i] == 2 && std::find(c.neighbours[b].begin(), c.neighbours[b].end(), x) != c.neighbours[b].end()) { cc = x; break; }
        if (b < 0 || cc < 0) { l = d; h = d; }
        else if (planarRings && flatInRing(i, b, cc, j)) {
          l = d - PLANAR_14_TOLERANCE;
          h = d + PLANAR_14_TOLERANCE;
        } else {
          auto [cis, trans] = cisTrans(dist(c.xyz[i], c.xyz[b]), dist(c.xyz[b], c.xyz[cc]), dist(c.xyz[cc], c.xyz[j]),
                                       angleAt(i, b, cc), angleAt(b, cc, j));
          l = std::min(cis, trans);
          h = std::max(cis, trans);
        }
      } else {
        double vdw = vdwR[i] + vdwR[j];
        l = tij == 4 ? vdw * 0.7 : vdw;
        l = std::min(l, d);
        h = 1000;
      }
      if (!std::isfinite(l) || !std::isfinite(h) || l < 0.0 || h < 0.0) allFinite = false;
      if (useFlat) {
        li[j] = l;
        ui[j] = h;
      } else {
        L[i][j] = L[j][i] = l;
        U[i][j] = U[j][i] = h;
      }
    }
  }
  if (allFinite) {
    if (useFlat) {
      const int snapRows = std::min(n, detail::boundsBlockRows);
      const size_t snapDoubles = (size_t)snapRows * (size_t)rowStride;
      std::vector<double> snapBuf(2 * snapDoubles + 16);
      const uintptr_t sRaw = reinterpret_cast<uintptr_t>(snapBuf.data());
      double* snapU = reinterpret_cast<double*>((sRaw + 63u) & ~uintptr_t(63u));
      double* snapL = snapU + snapDoubles;
#if LF_BIOEMU2_STEERING_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512) {
        detail::smoothFiniteFlatAvx512F(flatU, flatL, snapU, snapL, n, nPad8, rowStride);
      } else
#endif
#if LF_BIOEMU2_STEERING_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) {
        detail::smoothFiniteFlatAvx2(flatU, flatL, snapU, snapL, n, nPad8, rowStride);
      } else
#endif
      {
        detail::smoothFiniteFlatScalar(flatU, flatL, snapU, snapL, n, nPad8, rowStride);
      }
      for (int i = 0; i < n; ++i) {
        const double* ui = flatU + (size_t)i * (size_t)rowStride;
        const double* li = flatL + (size_t)i * (size_t)rowStride;
        double* outUi = U[i].data();
        double* outLi = L[i].data();
        if (i + 1 < n) {
          std::memcpy(outUi + i + 1, ui + i + 1, (size_t)(n - i - 1) * sizeof(double));
          std::memcpy(outLi + i + 1, li + i + 1, (size_t)(n - i - 1) * sizeof(double));
        }
        for (int j = i + 1; j < n; ++j) {
          L[j][i] = li[j];
          U[j][i] = ui[j];
        }
      }
    } else {
      // Non-negative symmetric finite bounds with diagonal (L=0, U=1000) keep row/col k invariant
      // at every step k, so relaxing only the upper triangle j > i is bit-identical to the full loop.
      for (int k = 0; k < n; ++k) {
        double* uk = U[k].data();
        double* lk = L[k].data();
        for (int i = 0; i < k; ++i) { uk[i] = U[i][k]; lk[i] = L[i][k]; }
        for (int i = 0; i < k; ++i) {
          double* ui = U[i].data();
          double* li = L[i].data();
          const double uik = uk[i], lik = lk[i];
          detail::relaxBoundsDisjoint(ui, li, uk, lk, uik, lik, i + 1, k);
          detail::relaxBoundsDisjoint(ui, li, uk, lk, uik, lik, k + 1, n);
        }
        for (int i = k + 1; i < n; ++i) {
          double* ui = U[i].data();
          double* li = L[i].data();
          const double uik = uk[i], lik = lk[i];
          detail::relaxBoundsDisjoint(ui, li, uk, lk, uik, lik, i + 1, n);
        }
      }
      for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
          L[j][i] = L[i][j];
          U[j][i] = U[i][j];
        }
    }
  } else {
    if (useFlat) {
      for (int i = 0; i < n; ++i) {
        const double* ui = flatU + (size_t)i * (size_t)rowStride;
        const double* li = flatL + (size_t)i * (size_t)rowStride;
        for (int j = i + 1; j < n; ++j) {
          L[i][j] = L[j][i] = li[j];
          U[i][j] = U[j][i] = ui[j];
        }
      }
    }
    for (int k = 0; k < n; ++k)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
          if (i == j) continue;
          double u = U[i][k] + U[k][j];
          if (u < U[i][j]) U[i][j] = u;
          double l = std::max(L[i][k] - U[k][j], L[k][j] - U[i][k]);
          if (l > L[i][j]) L[i][j] = l;
        }
  }
  return out;
}


inline LigandTables ligandTables(const Features& F, const CcdReader& ccd,
                                 const std::map<std::string, std::string>* userCcd = nullptr) {
  using namespace tier2;
  LigandTables out;
  const auto& names = F.names;
  if (names.size() > (size_t)INT32_MAX || F.residueIdx.size() != names.size() ||
      F.atomAsym.size() != names.size() || F.molType.size() != names.size())
    throw std::runtime_error("BioEmu2: ligandTables feature atom arrays do not match names size");
  int lo = 0;
  while (lo < (int)names.size()) {
    int hi = lo + 1;
    while (hi < (int)names.size() && F.residueIdx[hi] == F.residueIdx[lo] && F.atomAsym[hi] == F.atomAsym[lo]) ++hi;
    auto code = F.molType[lo] == NONPOLYMER ? F.ligandCcd.find(F.atomAsym[lo]) : F.ligandCcd.end();
    if (code != F.ligandCcd.end()) {
      Comp c = component(componentText(ccd, code->second, userCcd));
      std::unordered_map<std::string, int> where;
      where.reserve((size_t)(hi - lo) * 2 + 8);
      for (int k = lo; k < hi; ++k) where[trimWs(names[k])] = k;
      const int n = (int)c.names.size();
      std::vector<int> map(n, -1);
      int mappedCount = 0;
      for (int i = 0; i < n; ++i) {
        auto it = where.find(c.names[i]);
        if (it != where.end()) { map[i] = it->second; ++mappedCount; }
      }
      if (mappedCount > 0) {
        // the same bounds the AF3 path uses: one implementation, so the two cannot drift
        const ComponentBounds cb = componentBounds(c);
        const auto& topo = cb.topo;
        const auto& lower = cb.lower;
        const auto& upper = cb.upper;
        for (int i = 0; i < n; ++i) {
          if (map[i] < 0) continue;
          for (int j = i + 1; j < n; ++j) {
            if (map[j] < 0) continue;
            out.boundsI.push_back(map[i]); out.boundsJ.push_back(map[j]);
            out.bondMask.push_back(topo[i][j] == 1); out.angleMask.push_back(topo[i][j] == 2);
            out.upper.push_back(checkedSteeringFloat(upper[i][j], "ligandTables upper bound"));
            out.lower.push_back(checkedSteeringFloat(lower[i][j], "ligandTables lower bound"));
          }
        }
        auto hydrogenLast = [&](int p, int q) {
          int hp = c.element[p] == "H", hq = c.element[q] == "H";
          return hp != hq ? hp < hq : p < q;
        };
        for (int centre = 0; centre < n; ++centre) {
          int deg = (int)c.neighbours[centre].size();
          if (!c.chiral[centre] || deg > 4 || deg < 3) continue;
          std::vector<int> nb = c.neighbours[centre];
          std::stable_sort(nb.begin(), nb.end(), hydrogenLast);
          std::vector<std::array<int, 4>> tuples = {{nb[0], nb[1], nb[2], centre}};
          if (nb.size() == 4)
            for (int skip = 0; skip < 3; ++skip) {
              std::vector<int> cs;
              for (int i = 0; i < 4; ++i) if (i != skip) cs.push_back(nb[i]);
              if (skip % 2 == 0) tuples.push_back({cs[2], cs[1], cs[0], centre});
              else tuples.push_back({cs[0], cs[1], cs[2], centre});
            }
          for (auto& ids : tuples) {
            bool all = true;
            for (int i : ids) all = all && map[i] >= 0;
            if (!all) continue;
            double phi = dihedral(c.xyz[ids[0]], c.xyz[ids[1]], c.xyz[ids[2]], c.xyz[ids[3]]);
            out.chiral.push_back({map[ids[0]], map[ids[1]], map[ids[2]], map[ids[3]]});
            out.chiralOrientation.push_back(phi > 0);
          }
        }
        for (auto& bond : c.bonds) {
          if (!bond.stereo) continue;
          std::vector<int> sn, en;
          for (int x : c.neighbours[bond.a]) if (x != bond.b) sn.push_back(x);
          for (int x : c.neighbours[bond.b]) if (x != bond.a) en.push_back(x);
          std::stable_sort(sn.begin(), sn.end(), hydrogenLast);
          std::stable_sort(en.begin(), en.end(), hydrogenLast);
          std::vector<std::pair<int, int>> pairs;
          if (!sn.empty() && !en.empty()) pairs.push_back({sn[0], en[0]});
          if (sn.size() == 2 && en.size() == 2) pairs.push_back({sn[1], en[1]});
          for (auto [p, q] : pairs) {
            std::array<int, 4> ids = {p, bond.a, bond.b, q};
            bool all = true;
            for (int i : ids) all = all && map[i] >= 0;
            if (!all) continue;
            double phi = dihedral(c.xyz[ids[0]], c.xyz[ids[1]], c.xyz[ids[2]], c.xyz[ids[3]]);
            out.stereo.push_back({map[ids[0]], map[ids[1]], map[ids[2]], map[ids[3]]});
            out.stereoOrientation.push_back(std::fabs(phi) > M_PI / 2);
          }
        }
        for (auto& bond : c.bonds) {
          if (bond.order != "DOUB" || bond.aromatic) continue;
          int a = bond.a, b = bond.b;
          if (a == b || c.element[a] != "C" || c.element[b] != "C" ||
              c.neighbours[a].size() != 3 || c.neighbours[b].size() != 3) continue;
          std::vector<int> ids = {a};
          for (int x : c.neighbours[a]) if (x != b) ids.push_back(x);
          ids.push_back(b);
          for (int x : c.neighbours[b]) if (x != a) ids.push_back(x);
          if (ids.size() != 6) continue;
          bool all = true;
          for (int i : ids) all = all && map[i] >= 0;
          if (all) out.planar.push_back({map[ids[0]], map[ids[1]], map[ids[2]], map[ids[3]], map[ids[4]], map[ids[5]]});
        }
      }
    }
    lo = hi;
  }
  return out;
}

// --- steeringTables, then hostTables for the default specs (BondLength spec 8, BondAngle spec 9) --------------------

inline const std::vector<double>& vdwRadii() {
  static const std::vector<double> r = {
      1.2, 1.4, 2.2, 1.9, 1.8, 1.7, 1.6, 1.55, 1.5, 1.54, 2.4, 2.2, 2.1, 2.1, 1.95, 1.8, 1.8, 1.88, 2.8, 2.4,
      2.3, 2.15, 2.05, 2.05, 2.05, 2.05, 2.0, 2.0, 2.0, 2.1, 2.1, 2.1, 2.05, 1.9, 1.9, 2.02, 2.9, 2.55, 2.4, 2.3,
      2.15, 2.1, 2.05, 2.05, 2.0, 2.05, 2.1, 2.2, 2.2, 2.25, 2.2, 2.1, 2.1, 2.16, 3.0, 2.7, 2.5, 2.48, 2.47, 2.45,
      2.43, 2.42, 2.4, 2.38, 2.37, 2.35, 2.33, 2.32, 2.3, 2.28, 2.27, 2.25, 2.2, 2.1, 2.05, 2.0, 2.0, 2.05, 2.1, 2.05,
      2.2, 2.3, 2.3, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.4, 2.0, 2.3, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
      2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
  return r;
}

struct SteeringTables {
  std::map<std::string, std::vector<int>> ints;    // integer tables, (k, n) flattened row-major where the vendor's are 2-D
  std::map<std::string, std::vector<float>> floats;
  std::map<std::string, std::vector<double>> doubles;   // the references, which the JavaScript keeps as doubles
};

namespace detail {
struct FastStereoTable {
  struct Entry {
    Reference ref;
    float lo, hi;
  };
  struct Slot {
    uint64_t k0, k1;
    uint32_t len;
    int32_t valIdx;
    const char* ptr;
  };
  struct Bucket {
    std::vector<Slot> slots;
    std::vector<Entry> vals;
    size_t mask = 0;
  };
  static uint64_t packHash(std::string_view key, uint64_t& k0, uint64_t& k1) noexcept {
    k0 = 0; k1 = 0;
    const size_t n = key.size();
    if (n <= 16) {
      if (n <= 8) {
        if (n) std::memcpy(&k0, key.data(), n);
      } else {
        std::memcpy(&k0, key.data(), 8);
        std::memcpy(&k1, key.data() + 8, n - 8);
      }
      uint64_t h = (k0 * 0x9e3779b97f4a7c15ULL) ^ (k1 * 0xbf58476d1ce4e5b9ULL) ^ (uint64_t)n;
      return h ^ (h >> 33);
    }
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char ch : key) { h ^= ch; h *= 1099511628211ULL; }
    k0 = h;
    return h ^ (h >> 33);
  }
  std::unordered_map<std::string_view, Bucket> byRes;
  FastStereoTable(const StereoTable& src, double sigmaTolerance, bool isAngle) {
    byRes.reserve(src.size() * 2 + 8);
    for (const auto& [res, entries] : src) {
      Bucket b;
      const size_t cnt = entries.size();
      if (cnt > 0) {
        size_t cap = 8;
        while (cap < cnt * 2) cap <<= 1;
        b.mask = cap - 1;
        b.slots.assign(cap, Slot{0, 0, 0, -1, nullptr});
        b.vals.reserve(cnt);
        for (const auto& [k, ref] : entries) {
          const auto [lo, hi] = geometryBounds(Ref3{ref[0], ref[0], ref[1]}, sigmaTolerance, isAngle);
          const int32_t idx = (int32_t)b.vals.size();
          b.vals.push_back({ref, lo, hi});
          uint64_t k0, k1;
          size_t pos = (size_t)packHash(k, k0, k1) & b.mask;
          while (b.slots[pos].valIdx >= 0) pos = (pos + 1) & b.mask;
          b.slots[pos] = {k0, k1, (uint32_t)k.size(), idx, k.data()};
        }
      }
      byRes.emplace(res, std::move(b));
    }
  }
  const Bucket* bucket(std::string_view res) const { auto it = byRes.find(res); return it == byRes.end() ? nullptr : &it->second; }
  static const Entry* findIn(const Bucket* b, std::string_view key) noexcept {
    if (!b || b->slots.empty()) return nullptr;
    uint64_t k0, k1;
    const size_t n = key.size();
    size_t pos = (size_t)packHash(key, k0, k1) & b->mask;
    const Slot* sl = b->slots.data();
    const size_t msk = b->mask;
    if (n <= 16) {
      while (true) {
        const Slot& s = sl[pos];
        if (s.valIdx < 0) return nullptr;
        if (s.len == (uint32_t)n && s.k0 == k0 && s.k1 == k1) return &b->vals[(size_t)s.valIdx];
        pos = (pos + 1) & msk;
      }
    }
    while (true) {
      const Slot& s = sl[pos];
      if (s.valIdx < 0) return nullptr;
      if (s.len == (uint32_t)n && s.k0 == k0 && std::memcmp(s.ptr, key.data(), n) == 0)
        return &b->vals[(size_t)s.valIdx];
      pos = (pos + 1) & msk;
    }
  }
  bool pooled(std::string_view key, bool peptide, Ref3& out) const {
    static constexpr std::string_view pep[4] = {"PEPTIDE", "GLY", "PRO_TRANS", "PRO_CIS"};
    static constexpr std::string_view aa[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
    const std::string_view* ids = peptide ? pep : aa;
    bool any = false;
    double lo = INFINITY, hi = -INFINITY, s = -INFINITY;
    for (size_t i = 0, cnt = peptide ? 4 : 20; i < cnt; ++i)
      if (const Entry* e = findIn(bucket(ids[i]), key)) {
        any = true;
        lo = std::min(lo, e->ref[0]); hi = std::max(hi, e->ref[0]); s = std::max(s, e->ref[1]);
      }
    if (!any) return false;
    out = {lo, hi, s};
    return true;
  }
};
inline std::string_view joinCanon(std::string_view a, std::string_view mid, std::string_view b, bool hasMid, char (&buf)[64], std::string& ovf) {
  const std::string_view lo = a < b ? a : b, hi = a < b ? b : a;
  const size_t len = lo.size() + 1 + (hasMid ? mid.size() + 1 : 0) + hi.size();
  char* p = len <= sizeof(buf) ? buf : (ovf.resize(len), ovf.data());
  std::memcpy(p, lo.data(), lo.size()); p += lo.size(); *p++ = '_';
  if (hasMid) { std::memcpy(p, mid.data(), mid.size()); p += mid.size(); *p++ = '_'; }
  std::memcpy(p, hi.data(), hi.size());
  return {len <= sizeof(buf) ? buf : ovf.data(), len};
}
}  // namespace detail

inline SteeringTables steeringTables(const Features& F, const Stereo& stereo, const CcdReader* ccd, double sigmaTolerance = 10.0,
                                     const std::map<std::string, std::string>* userCcd = nullptr) {
  SteeringTables T;
  if (F.names.size() > (size_t)INT32_MAX) throw std::runtime_error("BioEmu2: atom count exceeds int32");
  const int n = (int)F.names.size(), nPad = F.atomsPadded;
  if (nPad < n) throw std::runtime_error("BioEmu2: padded atom count is too small");
  if (F.element.size() != (size_t)n || F.atomAsym.size() != (size_t)n ||
      F.labels.size() != (size_t)n || F.molType.size() != (size_t)n ||
      F.residueType.size() != (size_t)n || F.tokenIdxAtAtom.size() != (size_t)n ||
      F.residueIdx.size() != (size_t)n)
    throw std::runtime_error("BioEmu2: steering feature atom arrays do not match atom count");
  Graph g(F, /*populateSets=*/false);
  std::vector<int> chain(nPad, 0), pad(nPad, 0);
  std::vector<float> radius(nPad, 0.f);
  const auto& vdw = vdwRadii();
  for (int a = 0; a < n; ++a) {
    chain[a] = F.atomAsym[a];
    pad[a] = 1;
    if (F.element[a] < 0) throw std::runtime_error("BioEmu2: negative element atomic number in steeringTables");
    int z = std::min(F.element[a], 118);
    radius[a] = (float)(z == 0 ? 0.0 : vdw[z - 1]);
  }
  const auto& asym = F.ints.at("asym_id");
  const auto& entity = F.ints.at("entity_id");
  if (entity.size() != asym.size()) throw std::runtime_error("BioEmu2: entity_id and asym_id lengths differ");
  int nChains = 0;
  if (!asym.empty()) {
    const auto [minIt, maxIt] = std::minmax_element(asym.begin(), asym.end());
    if (*minIt < 0 || *maxIt >= INT32_MAX)
      throw std::runtime_error("BioEmu2: asym_id out of valid range in steeringTables");
    nChains = *maxIt + 1;
  }
  std::vector<int> sizes(nChains, 0);
  for (int a = 0; a < nPad; ++a) {
    if (!pad[a]) continue;
    if (chain[a] < 0 || chain[a] >= nChains)
      throw std::runtime_error("BioEmu2: atomAsym out of range in steeringTables");
    sizes[chain[a]] += 1;
  }
  T.floats["atom_vdw_radius"] = std::move(radius);
  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(asym.size());
  for (size_t t = 0; t < asym.size(); ++t) {
    if (pairs.empty() || pairs.back().first != asym[t] || pairs.back().second != entity[t])
      pairs.emplace_back(asym[t], entity[t]);
  }
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  std::vector<int> symA, symB;
  for (size_t x = 0; x < pairs.size(); ++x)
    for (size_t y = x + 1; y < pairs.size(); ++y)
      if (pairs[x].second == pairs[y].second) { symA.push_back(pairs[x].first); symB.push_back(pairs[y].first); }
  auto rows2 = [](const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> o; o.reserve(a.size() + b.size());
    o.insert(o.end(), a.begin(), a.end()); o.insert(o.end(), b.begin(), b.end());
    return o;
  };
  T.ints["symmetric_chain_index"] = rows2(symA, symB);
  auto excl = g.nonbondedExclusions();
  std::vector<int> interMask(nPad, 0);
  for (int a = 0; a < nPad; ++a) interMask[a] = pad[a] && sizes[chain[a]] > 1 ? 1 : 0;
  std::vector<int> eligible(nPad, 0);
  for (int a = 0; a < n; ++a) {
    int mol = F.molType[a], rt = F.residueType[a];
    bool protein = mol == PROTEIN && (isCanonicalProtein(rt) || g.isOrdinaryX[a]);
    bool nucleic = (mol == DNA || mol == RNA) && !detail::nucleicToCcdView(rt).empty();
    eligible[a] = protein || nucleic ? 1 : 0;
  }
  const size_t nBonds = g.bonds.size();
  std::vector<int> cross, ikey, la, lb;
  ikey.reserve(excl.size());
  const size_t estLocal = excl.size() > nBonds ? excl.size() - nBonds : 0;
  la.reserve(estLocal * 2);
  lb.reserve(estLocal);
  const auto* bondPtr = g.bonds.data();
  const int* chainPtr = chain.data();
  const int* eligPtr = eligible.data();
  const int* resPtr = F.residueIdx.data();
  size_t bc = 0;
  for (size_t e = 0, ne = excl.size(); e < ne; ++e) {
    const auto p = excl[e];
    const int a = p.first, b = p.second;
    const int64_t key = int64_t(a) * nPad + b;
    if (key > INT32_MAX) throw std::runtime_error("BioEmu2: bonded pair key exceeds the int32 steering table range");
    ikey.push_back((int)key);
    if (chainPtr[a] != chainPtr[b]) cross.push_back((int)key);
    while (bc < nBonds && bondPtr[bc] < p) ++bc;
    if (bc < nBonds && bondPtr[bc] == p) continue;
    if (eligPtr[a] && eligPtr[b] && resPtr[a] != resPtr[b]) { la.push_back(a); lb.push_back(b); }
  }
  T.ints["interchain_bonded_pair_key"] = std::move(cross);
  T.ints["atom_pad_mask"] = std::move(pad);
  T.ints["atom_chain_id"] = std::move(chain);
  T.ints["interchain_steric_atom_mask"] = std::move(interMask);
  T.ints["polymer_bonded_pair_key"] = std::move(ikey);
  T.ints["polymer_steric_atom_mask"] = std::move(eligible);
  la.insert(la.end(), lb.begin(), lb.end());
  T.ints["polymer_local_clash_index"] = std::move(la);

  const detail::FastStereoTable fBonds(stereo.bonds, sigmaTolerance, false),
      fAngles(stereo.angles, sigmaTolerance, true),
      fLinkBonds(stereo.linkBonds, sigmaTolerance, false),
      fLinkAngles(stereo.linkAngles, sigmaTolerance, true);
  const auto *lbPep = fLinkBonds.bucket("PEPTIDE"), *lbGly = fLinkBonds.bucket("GLY"), *lbPro = fLinkBonds.bucket("PRO_TRANS"), *lbNa = fLinkBonds.bucket("NA");
  const auto *laPep = fLinkAngles.bucket("PEPTIDE"), *laGly = fLinkAngles.bucket("GLY"), *laPro = fLinkAngles.bucket("PRO_TRANS"), *laNa = fLinkAngles.bucket("NA");
  std::unordered_map<std::string, std::pair<bool, Ref3>> pooled;
  auto lookupPooled = [&](const detail::FastStereoTable& tbl, std::string_view key, bool pep, const Ref3& fb) -> Ref3 {
    std::string pk(key); pk += pep ? "|true" : "|false";
    auto [it, ins] = pooled.emplace(std::move(pk), std::make_pair(false, Ref3{}));
    if (ins) it->second.first = tbl.pooled(key, pep, it->second.second);
    return it->second.first ? it->second.second : fb;
  };
  char keyBuf[64];
  std::string keyOvf;
  static constexpr Ref3 bondFb = {1.1, 2.2, 0.03}, angleFb = {60.0, 180.0, 3.0};
  const auto bondFbB = geometryBounds(bondFb, sigmaTolerance, false);
  const auto angleFbB = geometryBounds(angleFb, sigmaTolerance, true);
  static constexpr Reference disulfAng = {104.2, 2.1};
  const auto disulfAngB = geometryBounds(Ref3{disulfAng[0], disulfAng[0], disulfAng[1]}, sigmaTolerance, true);
  std::vector<double> bondRef(nBonds * 3);
  std::vector<float> bondLower(nBonds), bondUpper(nBonds);
  std::vector<int> bondIndex(nBonds * 2);
  std::string_view cachedRes;
  const detail::FastStereoTable::Bucket* cachedB = fBonds.bucket(cachedRes);
  for (size_t idx = 0; idx < nBonds; ++idx) {
    const int i = g.bonds[idx].first, j = g.bonds[idx].second;
    const std::string_view key = detail::joinCanon(g.atomOf(i), {}, g.atomOf(j), false, keyBuf, keyOvf);
    const bool same = g.sameResidue(i, j);
    Ref3 r;
    float lo2, hi2;
    if (same && !g.isOrdinaryX[i] && !g.isOrdinaryX[j]) {
      const std::string_view res = g.resOf(i);
      if (res != cachedRes) { cachedRes = res; cachedB = fBonds.bucket(res); }
      const detail::FastStereoTable::Entry* ent = detail::FastStereoTable::findIn(cachedB, key);
      if (ent) { r = {ent->ref[0], ent->ref[0], ent->ref[1]}; lo2 = ent->lo; hi2 = ent->hi; }
      else { r = bondFb; lo2 = bondFbB.first; hi2 = bondFbB.second; }
    } else {
      std::string_view fol;
      const bool hasF = !same && g.followingOfEdge(i, j, fol);
      if (g.isOrdinaryX[i] || g.isOrdinaryX[j]) {
        r = (same || hasF) ? lookupPooled(hasF ? fLinkBonds : fBonds, key, hasF, bondFb) : bondFb;
        std::tie(lo2, hi2) = geometryBounds(r, sigmaTolerance, false);
      } else {
        const detail::FastStereoTable::Entry* ent = nullptr;
        if (hasF) ent = detail::FastStereoTable::findIn(fol == "GLY" ? lbGly : fol == "PRO" ? lbPro : lbPep, key);
        else if (g.isNaLinkBond(i, j)) ent = detail::FastStereoTable::findIn(lbNa, key);
        else if (g.isDisulfide(i, j)) ent = detail::FastStereoTable::findIn(lbPep, key);
        if (ent) { r = {ent->ref[0], ent->ref[0], ent->ref[1]}; lo2 = ent->lo; hi2 = ent->hi; }
        else { r = bondFb; lo2 = bondFbB.first; hi2 = bondFbB.second; }
      }
    }
    bondRef[idx * 3] = r[0]; bondRef[idx * 3 + 1] = r[1]; bondRef[idx * 3 + 2] = r[2];
    bondLower[idx] = lo2; bondUpper[idx] = hi2;
    bondIndex[idx] = i; bondIndex[nBonds + idx] = j;
  }
  pooled.clear();
  const size_t nAngles = g.angles.size();
  std::vector<double> angleRef(nAngles * 3);
  std::vector<float> angleLower(nAngles), angleUpper(nAngles);
  std::vector<int> angleIndex(nAngles * 3);
  cachedRes = {}; cachedB = fAngles.bucket(cachedRes);
  for (size_t idx = 0; idx < nAngles; ++idx) {
    const int i = g.angles[idx][0], k = g.angles[idx][1], c = g.angles[idx][2];
    const std::string_view key = detail::joinCanon(g.atomOf(i), g.atomOf(c), g.atomOf(k), true, keyBuf, keyOvf);
    const bool sameIC = g.sameResidue(i, c), sameCK = g.sameResidue(c, k);
    const bool same = sameIC && sameCK;
    Ref3 r;
    float lo2, hi2;
    if (same && !g.isOrdinaryX[i] && !g.isOrdinaryX[c] && !g.isOrdinaryX[k]) {
      const std::string_view res = g.resOf(c);
      if (res != cachedRes) { cachedRes = res; cachedB = fAngles.bucket(res); }
      const detail::FastStereoTable::Entry* ent = detail::FastStereoTable::findIn(cachedB, key);
      if (ent) { r = {ent->ref[0], ent->ref[0], ent->ref[1]}; lo2 = ent->lo; hi2 = ent->hi; }
      else { r = angleFb; lo2 = angleFbB.first; hi2 = angleFbB.second; }
    } else {
      std::string_view fol;
      const bool pep = !same && ((sameCK && g.followingOfEdge(i, c, fol)) ||
                                 (sameIC && g.followingOfEdge(c, k, fol)));
      if (g.isOrdinaryX[i] || g.isOrdinaryX[c] || g.isOrdinaryX[k]) {
        r = (same || pep) ? lookupPooled(pep ? fLinkAngles : fAngles, key, pep, angleFb) : angleFb;
        std::tie(lo2, hi2) = geometryBounds(r, sigmaTolerance, true);
      } else {
        const detail::FastStereoTable::Entry* ent = nullptr;
        bool isDisulf = false;
        if (pep) ent = detail::FastStereoTable::findIn(fol == "GLY" ? laGly : fol == "PRO" ? laPro : laPep, key);
        else if (g.isNaLinkAngle(i, c, k)) ent = detail::FastStereoTable::findIn(laNa, key);
        else if (key == "CB_SG_SG" && (g.isDisulfide(c, i) || g.isDisulfide(c, k))) isDisulf = true;
        if (ent) { r = {ent->ref[0], ent->ref[0], ent->ref[1]}; lo2 = ent->lo; hi2 = ent->hi; }
        else if (isDisulf) { r = {disulfAng[0], disulfAng[0], disulfAng[1]}; lo2 = disulfAngB.first; hi2 = disulfAngB.second; }
        else { r = angleFb; lo2 = angleFbB.first; hi2 = angleFbB.second; }
      }
    }
    angleRef[idx * 3] = r[0]; angleRef[idx * 3 + 1] = r[1]; angleRef[idx * 3 + 2] = r[2];
    angleLower[idx] = lo2; angleUpper[idx] = hi2;
    angleIndex[idx] = i; angleIndex[nAngles + idx] = k; angleIndex[2 * nAngles + idx] = c;
  }
  T.doubles["bond_ref"] = std::move(bondRef);
  T.doubles["angle_ref"] = std::move(angleRef);
  T.ints["bond_index"] = std::move(bondIndex);
  T.floats["bond_lower.8"] = bondLower;
  T.floats["bond_upper.8"] = bondUpper;
  T.floats["bond_lower"] = std::move(bondLower);
  T.floats["bond_upper"] = std::move(bondUpper);
  T.ints["angle_index"] = std::move(angleIndex);
  T.floats["angle_lower.9"] = angleLower;
  T.floats["angle_upper.9"] = angleUpper;
  T.floats["angle_lower"] = std::move(angleLower);
  T.floats["angle_upper"] = std::move(angleUpper);
  LigandTables L;
  if (ccd && !F.ligandCcd.empty()) L = ligandTables(F, *ccd, userCcd);
  T.ints["rdkit_bounds_index"] = rows2(L.boundsI, L.boundsJ);
  T.ints["rdkit_bounds_bond_mask"] = std::move(L.bondMask);
  T.ints["rdkit_bounds_angle_mask"] = std::move(L.angleMask);
  T.floats["rdkit_upper_bounds"] = std::move(L.upper);
  T.floats["rdkit_lower_bounds"] = std::move(L.lower);
  auto rowsK = [](const auto& tuples, int k) {
    std::vector<int> out; out.reserve(tuples.size() * (size_t)k);
    for (int r = 0; r < k; ++r) for (auto& t : tuples) out.push_back(t[r]);
    return out;
  };
  T.ints["chiral_atom_index"] = rowsK(L.chiral, 4);
  T.ints["chiral_atom_orientations"] = std::move(L.chiralOrientation);
  T.ints["stereo_bond_index"] = rowsK(L.stereo, 4);
  T.ints["stereo_bond_orientations"] = std::move(L.stereoOrientation);
  T.ints["planar_bond_index"] = rowsK(L.planar, 6);
  // hostTables (the default specs): the impropers, the chain-pair filter, spec 8's and 9's bounds
  int K = (int)L.planar.size();
  static const int improper[4][2] = {{1, 4}, {2, 5}, {3, 0}, {0, 3}};
  std::vector<int> imp; imp.reserve((size_t)K * 8);
  for (int r = 0; r < 4; ++r)
    for (int k = 0; k < K; ++k)
      for (int m = 0; m < 2; ++m) imp.push_back(L.planar[k][improper[r][m]]);
  T.ints["planar_improper_index"] = std::move(imp);
  std::vector<int> pa, pb;
  for (size_t k = 0; k < symA.size(); ++k)
    if (sizes[symA[k]] > 1 && sizes[symB[k]] > 1) { pa.push_back(symA[k]); pb.push_back(symB[k]); }
  T.ints["chain_sizes"] = std::move(sizes);
  T.ints["symmetric_chain_pairs"] = rows2(pa, pb);
  return T;
}

}  // namespace lf::bioemu2
