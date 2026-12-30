// Head-to-tail cyclic chains: colabfold-jax's cyclic_period (model_features.py), the period of each token's chain.
//
// A cyclic chain's relative-position offset i - j is wrapped modulo its period before clipping,
//   d - p * round(d / p)   (p of token j; round half to even, as jnp.round and torch.round),
// so its termini read as neighbours. The period is the chain's RESIDUE count (unique residue indices), not its token
// count: an atomised residue is many tokens at one index. 0 is "not cyclic", and a job with no cyclic chain writes no
// period at all, so every other job's model.bin is the bytes it was.
#pragma once
#include <algorithm>
#include "chai_cyclic.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lf {

namespace cyclic_detail {

struct ChainResTrack {
  int count = 0;
  int last = 0;
  size_t tokCount = 0;
  unsigned char state = 0;  // 0=empty, 1=single, 2=strictly asc, 3=strictly desc, 4=non-monotonic
};

struct RingChainState {
  int chainId = 0;
  int firstRes = 0;
  int lastRes = 0;
  size_t firstLo = 0;
  size_t firstHi = 0;
  size_t lastLo = 0;
  size_t lastHi = 0;
  bool any = false;
};

}  // namespace cyclic_detail

// chainOfToken[t]: the token's polymer chain (0-based, chains' order) or -1 (a ligand, padding); cyclic[c]: that chain
// wraps. Empty when nothing is cyclic.
inline std::vector<int> cyclicPeriods(const std::vector<int>& chainOfToken, const std::vector<int>& residueIndex,
                                      const std::vector<char>& cyclic) {
  const size_t nChains = cyclic.size();
  if (nChains == 0 || std::memchr(cyclic.data(), 1, nChains) == nullptr) return {};

  const size_t nTok = chainOfToken.size();
  const int* const cot = chainOfToken.data();
  const char* const cyc = cyclic.data();
  const size_t resSize = residueIndex.size();
  const int* const res = residueIndex.data();
  const int nChainsInt = static_cast<int>(nChains);

  // Zero-allocation O(N) monotonic fast path for <= 64 chains; flat sort+unique fallback only if non-monotonic.
  constexpr size_t kStackChains = 64;
  cyclic_detail::ChainResTrack stackTrack[kStackChains];
  std::vector<cyclic_detail::ChainResTrack> heapTrack;
  cyclic_detail::ChainResTrack* track = stackTrack;
  if (nChains > kStackChains) {
    heapTrack.resize(nChains);
    track = heapTrack.data();
  }

  bool anyNonMono = false;
  const size_t safeEnd = nTok < resSize ? nTok : resSize;
  for (size_t t = 0; t < safeEnd; ++t) {
    const int c = cot[t];
    if (c < 0 || c >= nChainsInt || !cyc[c]) continue;
    cyclic_detail::ChainResTrack& tr = track[c];
    ++tr.tokCount;
    const int r = res[t];
    const unsigned char st = tr.state;
    if (st == 2) {
      if (r > tr.last) {
        tr.last = r;
        ++tr.count;
      } else if (r != tr.last) {
        tr.state = 4;
        anyNonMono = true;
      }
    } else if (st == 0) {
      tr.last = r;
      tr.count = 1;
      tr.state = 1;
    } else if (st == 1) {
      if (r != tr.last) {
        tr.state = (r > tr.last) ? 2 : 3;
        tr.last = r;
        ++tr.count;
      }
    } else if (st == 3) {
      if (r < tr.last) {
        tr.last = r;
        ++tr.count;
      } else if (r != tr.last) {
        tr.state = 4;
        anyNonMono = true;
      }
    }
  }
  // Exact std::out_of_range parity if residueIndex is shorter than chainOfToken on any active cyclic token.
  for (size_t t = safeEnd; t < nTok; ++t) {
    const int c = cot[t];
    if (c >= 0 && c < nChainsInt && cyc[c]) (void)residueIndex.at(t);
  }

  if (anyNonMono) {
    size_t totalNm = 0;
    size_t stackOff[kStackChains];
    std::vector<size_t> heapOff;
    size_t* off = stackOff;
    if (nChains > kStackChains) {
      heapOff.resize(nChains);
      off = heapOff.data();
    }
    for (size_t c = 0; c < nChains; ++c) {
      if (track[c].state == 4) {
        off[c] = totalNm;
        totalNm += track[c].tokCount;
      } else {
        off[c] = 0;
      }
    }
    std::vector<int> nmBuf(totalNm);
    int* const nmPtr = nmBuf.data();
    for (size_t t = 0; t < safeEnd; ++t) {
      const int c = cot[t];
      if (c >= 0 && c < nChainsInt && track[c].state == 4) nmPtr[off[c]++] = res[t];
    }
    size_t cur = 0;
    for (size_t c = 0; c < nChains; ++c) {
      if (track[c].state == 4) {
        const size_t cnt = track[c].tokCount;
        int* const beg = nmPtr + cur;
        int* const end = beg + cnt;
        std::sort(beg, end);
        track[c].count = static_cast<int>(std::unique(beg, end) - beg);
        cur += cnt;
      }
    }
  }

  std::vector<int> period(nTok);
  int* const p = period.data();
  for (size_t t = 0; t < nTok; ++t) {
    const int c = cot[t];
    p[t] = (c >= 0 && c < nChainsInt) ? track[c].count : 0;
  }
  return period;
}

// RoseTTAFold3 is told of a head-to-tail protein ring twice: its offsets wrap, and the token bond matrix joins the first
// residue's N to the last residue's C, both ways (rf3/data/cyclic_transform.py AddCyclicBonds). Its ends
// still stop 3.3 A apart (SFTI-1, kalata B1), with the bond or without. A chain whose end residues do not have exactly one
// such atom each gets no bond, as there.
template <class Batch>
inline void joinRingEnds(Batch& b, const std::vector<int>& chainOfToken, const std::vector<std::string>& kinds,
                         const std::vector<char>& cyclic) {
  if (b.tokens <= 0) return;
  const size_t n = static_cast<size_t>(b.tokens);
  const size_t nChains = cyclic.size() < kinds.size() ? cyclic.size() : kinds.size();
  if (nChains == 0) return;

  constexpr size_t kStackChains = 64;
  int stackMap[kStackChains];
  std::vector<int> heapMap;
  int* chainToActive = stackMap;
  if (nChains > kStackChains) {
    heapMap.resize(nChains);
    chainToActive = heapMap.data();
  }

  size_t nActive = 0;
  for (size_t c = 0; c < nChains; ++c) {
    if (cyclic[c] && kinds[c] == "protein") {
      chainToActive[c] = static_cast<int>(nActive);
      ++nActive;
    } else {
      chainToActive[c] = -1;
    }
  }
  if (nActive == 0) return;
  if (chainOfToken.size() < n) throw std::out_of_range("joinRingEnds: chainOfToken shorter than batch tokens");

  const size_t denseU = b.dense > 0 ? static_cast<size_t>(b.dense) : static_cast<size_t>(0);
  const size_t maxSize = (std::numeric_limits<size_t>::max)();
  const bool denseMulOk = (b.dense <= 0) ||
                          (denseU <= maxSize / 4 && n <= maxSize / (denseU * 4) &&
                           b.displayAtomNameChars.size() >= n * denseU * 4);
  const bool matMulOk = (n <= maxSize / n) &&
                        (b.bondMatrix.empty() || b.bondMatrix.size() >= n * n) &&
                        (b.bondOrderMatrix.empty() || b.bondOrderMatrix.size() >= n * n);
  const bool fastOk = (chainOfToken.size() >= n) && (b.residueIndex.size() >= n) && denseMulOk && matMulOk;

  if (!fastOk) {
    // Exact per-chain fallback preserves std::out_of_range timing and partial-mutation semantics on malformed batches.
    for (size_t c = 0; c < nChains; ++c) {
      if (chainToActive[c] < 0) continue;
      int first = 0, last = 0;
      bool any = false;
      for (size_t t = 0; t < n; ++t) if (chainOfToken.at(t) == static_cast<int>(c)) {
        const int r = b.residueIndex.at(t);
        first = any ? (std::min)(first, r) : r;
        last = any ? (std::max)(last, r) : r;
        any = true;
      }
      if (!any || first == last) continue;
      auto holder = [&](int r, char name) {
        int at = -1;
        for (size_t t = 0; t < n; ++t) if (chainOfToken.at(t) == static_cast<int>(c) && b.residueIndex[t] == r)
          for (int k = 0; k < b.dense; ++k) {
            const int* s = &b.displayAtomNameChars.at((t * static_cast<size_t>(b.dense) + static_cast<size_t>(k)) * 4 + 3) - 3;
            if (s[0] != name - 32 || s[1] || s[2] || s[3]) continue;
            if (at >= 0) return -1;
            at = static_cast<int>(t);
          }
        return at;
      };
      const int head = holder(first, 'N'), tail = holder(last, 'C');
      if (head < 0 || tail < 0) continue;
      if (b.bondMatrix.empty()) b.bondMatrix.assign(n * n, 0);
      if (b.bondOrderMatrix.empty()) b.bondOrderMatrix.assign(n * n, 0);
      b.hasBonds = true;
      for (size_t at : {static_cast<size_t>(head) * n + static_cast<size_t>(tail),
                        static_cast<size_t>(tail) * n + static_cast<size_t>(head)})
        b.bondMatrix.at(at) = b.bondOrderMatrix.at(at) = 1;
    }
    return;
  }

  // With residueIndex.size() >= n and b.dense <= 0, no atom slot can match 'N' or 'C', so nothing mutates.
  if (b.dense <= 0) return;

  cyclic_detail::RingChainState stackStates[kStackChains];
  std::vector<cyclic_detail::RingChainState> heapStates;
  cyclic_detail::RingChainState* states = stackStates;
  if (nActive > kStackChains) {
    heapStates.resize(nActive);
    states = heapStates.data();
  }
  for (size_t c = 0; c < nChains; ++c) {
    const int a = chainToActive[c];
    if (a >= 0) states[a].chainId = static_cast<int>(c);
  }

  const int* const cot = chainOfToken.data();
  const int* const res = b.residueIndex.data();
  if (nActive == 1) {
    const int cid = states[0].chainId;
    bool any = false;
    int firstRes = 0, lastRes = 0;
    size_t firstLo = 0, firstHi = 0, lastLo = 0, lastHi = 0;
    for (size_t t = 0; t < n; ++t) {
      if (cot[t] != cid) continue;
      const int r = res[t];
      if (!any) {
        any = true;
        firstRes = lastRes = r;
        firstLo = firstHi = lastLo = lastHi = t;
      } else {
        if (r < firstRes) {
          firstRes = r;
          firstLo = firstHi = t;
        } else if (r == firstRes) {
          firstHi = t;
        }
        if (r > lastRes) {
          lastRes = r;
          lastLo = lastHi = t;
        } else if (r == lastRes) {
          lastHi = t;
        }
      }
    }
    states[0].any = any;
    states[0].firstRes = firstRes;
    states[0].lastRes = lastRes;
    states[0].firstLo = firstLo;
    states[0].firstHi = firstHi;
    states[0].lastLo = lastLo;
    states[0].lastHi = lastHi;
  } else {
    const int nChainsInt = static_cast<int>(nChains);
    for (size_t t = 0; t < n; ++t) {
      const int c = cot[t];
      if (c < 0 || c >= nChainsInt) continue;
      const int a = chainToActive[c];
      if (a < 0) continue;
      cyclic_detail::RingChainState& st = states[a];
      const int r = res[t];
      if (!st.any) {
        st.any = true;
        st.firstRes = r;
        st.lastRes = r;
        st.firstLo = t;
        st.firstHi = t;
        st.lastLo = t;
        st.lastHi = t;
      } else {
        if (r < st.firstRes) {
          st.firstRes = r;
          st.firstLo = t;
          st.firstHi = t;
        } else if (r == st.firstRes) {
          st.firstHi = t;
        }
        if (r > st.lastRes) {
          st.lastRes = r;
          st.lastLo = t;
          st.lastHi = t;
        } else if (r == st.lastRes) {
          st.lastHi = t;
        }
      }
    }
  }

  const int* const atomChars = b.displayAtomNameChars.data();
  const int dense = b.dense;
  const size_t tokStride = denseU * 4;
  auto findHolder = [&](int cid, int targetRes, size_t lo, size_t hi, int targetCode) -> int {
    int at = -1;
    for (size_t t = lo; t <= hi; ++t) {
      if (cot[t] != cid || res[t] != targetRes) continue;
      const int* s = atomChars + t * tokStride;
      for (int k = 0; k < dense; ++k, s += 4) {
        if (s[0] == targetCode && (s[1] | s[2] | s[3]) == 0) {
          if (at >= 0) return -1;
          at = static_cast<int>(t);
        }
      }
    }
    return at;
  };

  for (size_t a = 0; a < nActive; ++a) {
    const cyclic_detail::RingChainState& st = states[a];
    if (!st.any || st.firstRes == st.lastRes) continue;
    const int head = findHolder(st.chainId, st.firstRes, st.firstLo, st.firstHi, static_cast<int>('N') - 32);
    if (head < 0) continue;
    const int tail = findHolder(st.chainId, st.lastRes, st.lastLo, st.lastHi, static_cast<int>('C') - 32);
    if (tail < 0) continue;
    if (b.bondMatrix.empty()) b.bondMatrix.assign(n * n, 0);
    if (b.bondOrderMatrix.empty()) b.bondOrderMatrix.assign(n * n, 0);
    b.hasBonds = true;
    const size_t ht = static_cast<size_t>(head) * n + static_cast<size_t>(tail);
    const size_t th = static_cast<size_t>(tail) * n + static_cast<size_t>(head);
    b.bondMatrix[ht] = b.bondOrderMatrix[ht] = 1;
    b.bondMatrix[th] = b.bondOrderMatrix[th] = 1;
  }
}

// The wrapped offset, as a host loop or a test computes it (the kernels write the same expression).
inline int cyclicOffset(int d, int period) {
  return chaiCyclicOffset(d, period);
}

}  // namespace lf
