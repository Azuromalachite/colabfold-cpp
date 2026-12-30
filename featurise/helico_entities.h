// Open-Athena/helico data.py tokenize_sequences uses the first representative with
// difflib.SequenceMatcher(None, representative, sequence).ratio() >= 0.95.
// The order matters. For example, a chain can be missing its first residues.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace lf {

namespace helico_detail {

struct Region {
  size_t a0, a1, b0, b1;
};

// Single-array generation-stamped reverse-j DP (zero cleanup pass, zero per-region allocation).
// For Pack16=true (na, nb <= 32767): CellT=uint32_t packs (gen16 << 16) | len16 (4 bytes/cell).
// For Pack16=false (nb < 2^32):      CellT=uint64_t packs (gen32 << 32) | len32 (8 bytes/cell).
template <class IdxT, class CellT, unsigned LenBits>
inline bool runMatcherRegions(std::string_view a, std::string_view b, size_t needed,
                              const IdxT (&off)[257], const IdxT* posData, CellT* dp) {
  static constexpr uint64_t kLenLimit = uint64_t(1) << LenBits;
  static constexpr uint64_t kGenMax = (uint64_t(1) << LenBits) - 1u;

  const size_t na = a.size();
  const size_t nb = b.size();
  Region inlineRegs[64];
  size_t inlineSize = 1u;
  inlineRegs[0] = {0u, na, 0u, nb};
  std::vector<Region> overflowRegs;

  auto pushRegion = [&](Region r) {
    if (inlineSize < 64u) inlineRegs[inlineSize++] = r;
    else overflowRegs.push_back(r);
  };
  auto popRegion = [&]() noexcept -> Region {
    if (!overflowRegs.empty()) {
      const Region r = overflowRegs.back();
      overflowRegs.pop_back();
      return r;
    }
    return inlineRegs[--inlineSize];
  };

  uint64_t curGen = 0u;
  size_t matches = 0u;
  size_t remMax = std::min(na, nb);
  while (inlineSize > 0u || !overflowRegs.empty()) {
    if (matches + remMax < needed) return false;
    const Region reg = popRegion();
    const size_t a0 = reg.a0, a1 = reg.a1, b0 = reg.b0, b1 = reg.b1;
    remMax -= std::min(a1 - a0, b1 - b0);
    if (a0 >= a1 || b0 >= b1) continue;

    const size_t rows = a1 - a0;
    if (curGen > kGenMax - static_cast<uint64_t>(rows) - 2u) {
      std::memset(dp, 0, (nb + 1u) * sizeof(CellT));
      curGen = 0u;
    }
    // Bump generation so row a0 never matches stale tags left by any prior region.
    ++curGen;

    size_t x = a0, y = b0, best = 0u;
    const bool fullB = (b0 == 0u && b1 == nb);
    const IdxT b0Idx = static_cast<IdxT>(b0);
    const IdxT b1Idx = static_cast<IdxT>(b1);

    // Longest contiguous block, ties by earliest position in a, then b.
    for (size_t i = a0; i < a1; ++i) {
      const unsigned char ch = static_cast<unsigned char>(a[i]);
      const size_t rBeg = static_cast<size_t>(off[ch]);
      const size_t rEnd = static_cast<size_t>(off[ch + 1u]);
      size_t sBeg = rBeg;
      size_t sEnd = rBeg;
      if (rBeg < rEnd) {
        if (fullB) {
          sEnd = rEnd;
        } else if (posData[rEnd - 1u] >= b0Idx && posData[rBeg] < b1Idx) {
          if (posData[rBeg] < b0Idx) {
            if (rEnd - rBeg <= 8u) {
              while (sBeg < rEnd && posData[sBeg] < b0Idx) ++sBeg;
            } else {
              sBeg = static_cast<size_t>(
                  std::lower_bound(posData + rBeg, posData + rEnd, b0Idx) - posData);
            }
          }
          if (posData[rEnd - 1u] < b1Idx) {
            sEnd = rEnd;
          } else if (rEnd - sBeg <= 8u) {
            sEnd = sBeg;
            while (sEnd < rEnd && posData[sEnd] < b1Idx) ++sEnd;
          } else {
            sEnd = static_cast<size_t>(
                std::lower_bound(posData + sBeg, posData + rEnd, b1Idx) - posData);
          }
        }
      }

      const CellT prevTag = static_cast<CellT>(curGen << LenBits);
      ++curGen;
      const CellT curTag = static_cast<CellT>(curGen << LenBits);
      size_t rowBest = 0u;
      size_t rowBestJ = 0u;
      // Reverse j updates dp[j + 1] in-place after dp[j + 1] has already been read;
      // '>=' on descending j breaks ties in favor of the smallest j (earliest in b).
      for (size_t p = sEnd; p-- > sBeg;) {
        const size_t j = static_cast<size_t>(posData[p]);
        const CellT diff = static_cast<CellT>(dp[j] - prevTag);
        const CellT len = (static_cast<uint64_t>(diff) < kLenLimit) ? static_cast<CellT>(diff + 1u) : CellT(1);
        dp[j + 1u] = static_cast<CellT>(curTag | len);
        if (static_cast<size_t>(len) >= rowBest) {
          rowBest = static_cast<size_t>(len);
          rowBestJ = j;
        }
      }
      if (rowBest > best) {
        best = rowBest;
        x = i + 1u - best;
        y = rowBestJ + 1u - best;
      }
      // Exact upper-bound break: any match ending after row i has length <= rowBest + (a1 - 1 - i).
      if (rowBest + (a1 - 1u - i) <= best) break;
    }

    while (x > a0 && y > b0 && a[x - 1u] == b[y - 1u]) { --x; --y; ++best; }
    while (x + best < a1 && y + best < b1 && a[x + best] == b[y + best]) ++best;
    if (!best) continue;
    matches += best;
    if (matches >= needed) return true;
    if (x > a0 && y > b0) {
      pushRegion({a0, x, b0, y});
      remMax += std::min(x - a0, y - b0);
    }
    if (x + best < a1 && y + best < b1) {
      pushRegion({x + best, a1, y + best, b1});
      remMax += std::min(a1 - (x + best), b1 - (y + best));
    }
  }
  return false;
}

// Fallback for huge sequences (nb >= 2^32 - 2 or na >= 2^32 - 2) using explicit prev/next arrays.
inline bool runMatcherRegionsLarge(std::string_view a, std::string_view b, size_t needed,
                                   const size_t (&off)[257], const size_t* posData) {
  const size_t na = a.size();
  const size_t nb = b.size();
  std::vector<size_t> prev(nb + 1u, 0u), next(nb + 1u, 0u);
  std::vector<Region> regions{{0u, na, 0u, nb}};
  size_t matches = 0u;
  size_t remMax = std::min(na, nb);
  while (!regions.empty()) {
    if (matches + remMax < needed) return false;
    const Region reg = regions.back();
    regions.pop_back();
    const size_t a0 = reg.a0, a1 = reg.a1, b0 = reg.b0, b1 = reg.b1;
    remMax -= std::min(a1 - a0, b1 - b0);
    if (a0 >= a1 || b0 >= b1) continue;
    size_t x = a0, y = b0, best = 0u;
    size_t prevSBeg = 0u, prevSEnd = 0u;
    for (size_t i = a0; i < a1; ++i) {
      const unsigned char ch = static_cast<unsigned char>(a[i]);
      const size_t rBeg = off[ch], rEnd = off[ch + 1u];
      size_t sBeg = rBeg;
      if (b0 > 0u && rBeg < rEnd && posData[rBeg] < b0) {
        sBeg = static_cast<size_t>(std::lower_bound(posData + rBeg, posData + rEnd, b0) - posData);
      }
      size_t p = sBeg;
      for (; p < rEnd; ++p) {
        const size_t j = posData[p];
        if (j >= b1) break;
        const size_t length = prev[j] + 1u;
        next[j + 1u] = length;
        if (length > best) { best = length; x = i + 1u - best; y = j + 1u - best; }
      }
      if (sBeg < p || prevSBeg < prevSEnd) {
        prev.swap(next);
        for (size_t q = prevSBeg; q < prevSEnd; ++q) next[posData[q] + 1u] = 0u;
        prevSBeg = sBeg;
        prevSEnd = p;
      }
    }
    for (size_t q = prevSBeg; q < prevSEnd; ++q) prev[posData[q] + 1u] = 0u;
    while (x > a0 && y > b0 && a[x - 1u] == b[y - 1u]) { --x; --y; ++best; }
    while (x + best < a1 && y + best < b1 && a[x + best] == b[y + best]) ++best;
    if (!best) continue;
    matches += best;
    if (matches >= needed) return true;
    if (x > a0 && y > b0) { regions.push_back({a0, x, b0, y}); remMax += std::min(x - a0, y - b0); }
    if (x + best < a1 && y + best < b1) {
      regions.push_back({x + best, a1, y + best, b1});
      remMax += std::min(a1 - (x + best), b1 - (y + best));
    }
  }
  return false;
}

template <class IdxT, class CellT, unsigned LenBits>
inline bool helicoSameEntityTyped(std::string_view a, std::string_view b, size_t needed) {
  const size_t na = a.size();
  const size_t nb = b.size();

  // Exact multiset intersection upper bound (difflib quick_ratio): total matches
  // across disjoint blocks cannot exceed sum_c min(cntA[c], cntB[c]).
  IdxT cntB[256] = {};
  for (size_t j = 0u; j < nb; ++j) ++cntB[static_cast<unsigned char>(b[j])];
  IdxT remB[256];
  std::memcpy(remB, cntB, sizeof(cntB));
  const size_t maxMiss = na - needed;
  size_t miss = 0u;
  for (size_t i = 0u; i < na; ++i) {
    IdxT& r = remB[static_cast<unsigned char>(a[i])];
    if (r > 0u) {
      --r;
    } else if (++miss > maxMiss) {
      return false;
    }
  }

  // SequenceMatcher's default autojunk excludes popular letters from the
  // start of a match. They can still extend a block, even an empty one.
  // Also skip letters absent from `a`, since their position lists are never queried.
  const size_t junkThresh = nb >= 200u ? (nb / 100u + 1u) : nb;
  IdxT off[257];
  size_t totalPos = 0u;
  for (size_t c = 0u; c < 256u; ++c) {
    off[c] = static_cast<IdxT>(totalPos);
    if (cntB[c] == remB[c] || (nb >= 200u && static_cast<size_t>(cntB[c]) > junkThresh)) {
      cntB[c] = 0u;
    } else {
      totalPos += static_cast<size_t>(cntB[c]);
    }
  }
  off[256] = static_cast<IdxT>(totalPos);

  // When every shared character is autojunk, no DP match seeds any region and only
  // the initial prefix extension from (0, 0) can produce a match.
  if (totalPos == 0u) {
    const size_t lim = std::min(na, nb);
    size_t p = 0u;
    while (p < lim && a[p] == b[p]) ++p;
    return p >= needed;
  }

  // Reuse remB as CSR write cursor (remB is dead after off[] construction).
  std::memcpy(remB, off, 256u * sizeof(IdxT));

  if constexpr (sizeof(IdxT) == 2u) {
    static constexpr size_t kStackMaxB = 4095u;
    if (nb <= kStackMaxB) {
      IdxT posStack[kStackMaxB];
      CellT dpStack[kStackMaxB + 1u];
      std::memset(dpStack, 0, (nb + 1u) * sizeof(CellT));
      for (size_t j = 0u; j < nb; ++j) {
        const unsigned char c = static_cast<unsigned char>(b[j]);
        if (cntB[c]) posStack[remB[c]++] = static_cast<IdxT>(j);
      }
      return runMatcherRegions<IdxT, CellT, LenBits>(a, b, needed, off, posStack, dpStack);
    }
  }

  std::vector<IdxT> posData(totalPos);
  for (size_t j = 0u; j < nb; ++j) {
    const unsigned char c = static_cast<unsigned char>(b[j]);
    if (cntB[c]) posData[remB[c]++] = static_cast<IdxT>(j);
  }
  std::vector<CellT> dpBuf(nb + 1u, CellT(0));
  return runMatcherRegions<IdxT, CellT, LenBits>(a, b, needed, off, posData.data(), dpBuf.data());
}

}  // namespace helico_detail

inline bool helicoSameEntity(std::string_view a, std::string_view b) {
  if (a == b) return true;
  const size_t na = a.size();
  const size_t nb = b.size();
  const uint64_t rhs = 19ULL * (static_cast<uint64_t>(na) + static_cast<uint64_t>(nb));
  const size_t needed = static_cast<size_t>((rhs + 39ULL) / 40ULL);
  if (std::min(na, nb) < needed) return false;
  if (na <= 32767u && nb <= 32767u)
    return helico_detail::helicoSameEntityTyped<uint16_t, uint32_t, 16u>(a, b, needed);
  if (na <= 0x7FFFFFFFu && nb <= 0x7FFFFFFFu)
    return helico_detail::helicoSameEntityTyped<uint32_t, uint64_t, 32u>(a, b, needed);

  size_t cntB[256] = {};
  for (size_t j = 0u; j < nb; ++j) ++cntB[static_cast<unsigned char>(b[j])];
  size_t remB[256];
  std::memcpy(remB, cntB, sizeof(cntB));
  const size_t maxMiss = na - needed;
  size_t miss = 0u;
  for (size_t i = 0u; i < na; ++i) {
    size_t& r = remB[static_cast<unsigned char>(a[i])];
    if (r > 0u) --r;
    else if (++miss > maxMiss) return false;
  }
  const size_t junkThresh = nb >= 200u ? (nb / 100u + 1u) : nb;
  size_t off[257];
  size_t totalPos = 0u;
  for (size_t c = 0u; c < 256u; ++c) {
    off[c] = totalPos;
    if (cntB[c] == remB[c] || (nb >= 200u && cntB[c] > junkThresh)) cntB[c] = 0u;
    else totalPos += cntB[c];
  }
  off[256] = totalPos;
  if (totalPos == 0u) {
    const size_t lim = std::min(na, nb);
    size_t p = 0u;
    while (p < lim && a[p] == b[p]) ++p;
    return p >= needed;
  }
  std::memcpy(remB, off, 256u * sizeof(size_t));
  std::vector<size_t> posData(totalPos);
  for (size_t j = 0u; j < nb; ++j) {
    const unsigned char c = static_cast<unsigned char>(b[j]);
    if (cntB[c]) posData[remB[c]++] = j;
  }
  return helico_detail::runMatcherRegionsLarge(a, b, needed, off, posData.data());
}
}  // namespace lf
