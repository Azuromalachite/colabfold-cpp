// Boltz-2's MSA as genuine Boltz-2 2.2.1 builds it from a ColabFold-style search, row for row, and its per-cell
// msa_paired - the input that tells the model a species pairing from a row merely laid beside another chain's. The port
// read AlphaFold 3's pool and set msa_paired on the query row alone (af3-any-model's simplification: "an unpaired MSA,
// which is all this codebase builds"), so every species-paired row of a complex read 0.
//
//   main.py compute_msa: each chain's CSV is its paired rows that are not all gaps (at most 8,192), keyed by their
//     index in the paired a3m (the query 0), then its unpaired rows - without the query when there are paired ones -
//     keyed -1, to 16,384 rows in all
//   parse/csv.py parse_csv: a sequence seen before (gaps removed, upper-cased) skipped; at most 8,192 (--max_msa_seqs)
//   featurizerv2.py construct_paired_msa: rows sharing a key across chains are laid side by side - only keys at least
//     two chains' rows carry, those covering the most chains first (a stable sort), each key's rows rolled over to its
//     deepest chain - msa_paired 1 for the chains the key holds; a chain the key lacks takes its next unused sequence
//     (msa_paired 0), or a gap once it has none; then every chain's unused sequences side by side to 16,384 rows.
//     Its `visited` set never matches ({(c, s) for c, items ... for s in items} holds (chain, (chain, seq)) pairs), so a
//     paired sequence comes round again in the unpaired rows, as in AlphaFold 3's pool. The query row is msa_paired 1
//     on every chain; a chain without an alignment (a ligand, nucleic, a protein with none) its query, then gaps
//   prepare_msa_arrays: every cell's mask on; NO deletion survives - its deletion mapping reassigns the array it
//     slices (chain_deletions = chain_deletions[del_start:del_end]), and the first slice, the query's, is empty
//   process_msa_features: the profile over every row; the deletion mean (of pi/2 arctan(d/3)) is zero.
// Its MSA module then reads 1,024 rows drawn at random (subsample_msa), which the trunk's draw does: the flag rides in
// each cell (msaPacked bit 17) so a pass's rows carry their own.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "featurise.h"
#include "chai_pool.h"   // (chaiFasta: the a3m records; chaiTokenise in chai_msa.h is the same alphabet)

namespace lf {

struct BoltzSeq { int key; std::vector<int> tokens, deletions; };

namespace boltz_detail {

inline const std::array<uint8_t, 256>& wsLut() {
  static const std::array<uint8_t, 256> t = [] {
    std::array<uint8_t, 256> a{};
    for (int i = 0; i < 256; ++i) a[i] = detail::isWsChar((unsigned char)i) ? 1 : 0;
    return a;
  }();
  return t;
}

inline const std::array<uint8_t, 256>& upperLut() {
  static const std::array<uint8_t, 256> t = [] {
    std::array<uint8_t, 256> a{};
    for (int i = 0; i < 256; ++i) a[i] = (uint8_t)std::toupper(i);
    return a;
  }();
  return t;
}

inline const std::array<int8_t, 256>& protLut() {
  static const std::array<int8_t, 256> t = [] {
    std::array<int8_t, 256> a;
    a.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) a[c] = 20;
    const char* PROTEIN = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) a[(unsigned char)PROTEIN[i]] = (int8_t)i;
    a[(unsigned char)'-'] = (int8_t)MSA_GAP;
    return a;
  }();
  return t;
}

// Fast 64-bit hash for deduplicating gap-stripped upper-cased rows.
inline uint64_t hashBytes(const char* p, size_t n) {
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (n * 0xbf58476d1ce4e5b9ULL);
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h ^= w;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  uint64_t tail = 0;
  for (size_t i = 0; i < n; ++i) tail |= (uint64_t)(unsigned char)p[i] << (i * 8);
  h ^= tail;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 32;
  return h;
}

inline bool lineHasWs(const char* p, size_t n, const std::array<uint8_t, 256>& ws) {
  for (size_t i = 0; i < n; ++i) {
    if (ws[(unsigned char)p[i]]) return true;
  }
  return false;
}

// Zero-copy streaming equivalent of chaiFasta(text) yielding only sequence payloads.
// Single-line records return a raw view into `text` (whitespace is caught lazily in the
// fused scan pass); multi-line records strip whitespace as they assemble into `scratch`.
struct RecordCursor {
  const char* data;
  size_t total;
  size_t at = 0;
  bool open = false;
  bool done = false;
  bool inScratch = false;
  std::string_view curView;
  std::string scratch;
  const std::array<uint8_t, 256>& ws;

  RecordCursor(const std::string& text, const std::array<uint8_t, 256>& wsTable)
      : data(text.data()), total(text.size()), ws(wsTable) {}

  void appendStripped(const char* p, size_t n) {
    if (!lineHasWs(p, n, ws)) {
      scratch.append(p, n);
    } else {
      scratch.reserve(scratch.size() + n);
      for (size_t k = 0; k < n; ++k) {
        const char ch = p[k];
        if (!ws[(unsigned char)ch]) scratch.push_back(ch);
      }
    }
  }

  void appendLine(const char* p, size_t n) {
    if (!inScratch) {
      scratch.clear();
      appendStripped(curView.data(), curView.size());
      inScratch = true;
    }
    appendStripped(p, n);
  }

  bool next(std::string_view& out, bool& maybeHasWs) {
    if (done) return false;
    curView = {};
    inScratch = false;
    scratch.clear();
    while (at <= total) {
      const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
      const size_t end = nl ? (size_t)((const char*)nl - data) : total;
      size_t len = end - at;
      if (len > 0 && data[at + len - 1] == '\r') --len;
      const char* line = data + at;
      at = end + 1;
      if (len > 0 && line[0] == '>') {
        if (open) {
          if (inScratch) {
            out = std::string_view(scratch.data(), scratch.size());
            maybeHasWs = false;
          } else {
            out = curView;
            maybeHasWs = true;
          }
          return true;
        }
        open = true;
        curView = {};
        inScratch = false;
        scratch.clear();
      } else if (open && len > 0) {
        if (!inScratch && curView.empty()) {
          curView = std::string_view(line, len);
        } else {
          appendLine(line, len);
        }
      }
    }
    done = true;
    if (open) {
      if (inScratch) {
        out = std::string_view(scratch.data(), scratch.size());
        maybeHasWs = false;
      } else {
        out = curView;
        maybeHasWs = true;
      }
      open = false;
      return true;
    }
    return false;
  }
};

// Arena-backed open-addressing set of deduplicated sequences (zero per-row heap allocations).
struct FlatSeqSet {
  struct Entry { size_t off, len; uint64_t hash; };
  std::vector<char> arena;
  std::vector<Entry> entries;
  std::vector<int32_t> slots;

  explicit FlatSeqSet(size_t reserveCount, size_t approxBytes) {
    const size_t cap = reserveCount ? reserveCount : 16;
    entries.reserve(cap);
    size_t nSlots = 32;
    while (nSlots < cap * 2) nSlots <<= 1;
    slots.assign(nSlots, -1);
    arena.reserve(approxBytes);
  }

  void rehash() {
    const size_t nSlots = slots.size() * 2;
    slots.assign(nSlots, -1);
    const size_t mask = nSlots - 1;
    for (size_t i = 0; i < entries.size(); ++i) {
      size_t idx = (size_t)entries[i].hash & mask;
      while (slots[idx] != -1) idx = (idx + 1) & mask;
      slots[idx] = (int32_t)i;
    }
  }

  bool insertIfAbsent(const char* p, size_t n, uint64_t h) {
    if ((entries.size() + 1) * 2 > slots.size()) rehash();
    const size_t mask = slots.size() - 1;
    size_t idx = (size_t)h & mask;
    while (slots[idx] != -1) {
      const Entry& e = entries[(size_t)slots[idx]];
      if (e.hash == h && e.len == n && (n == 0 || std::memcmp(arena.data() + e.off, p, n) == 0)) {
        return false;
      }
      idx = (idx + 1) & mask;
    }
    const size_t off = arena.size();
    if (n) arena.insert(arena.end(), p, p + n);
    slots[idx] = (int32_t)entries.size();
    entries.push_back({off, n, h});
    return true;
  }
};

// Scans a record to build gap-stripped upper-cased `flat`, counting match columns and checking
// for lowercase insertions and (optionally) embedded whitespace.
struct FlatScanResult {
  size_t flen;
  size_t cols;
  bool hasLower;
  bool foundWs;
};

inline FlatScanResult scanFlatOnly(std::string_view line, bool checkWs,
                                   std::vector<char>& flat,
                                   const std::array<uint8_t, 256>& up,
                                   const std::array<int8_t, 256>& pLut,
                                   const std::array<uint8_t, 256>& ws) {
  const size_t n = line.size();
  if (flat.size() < n + 1) flat.resize(n + 1);
  char* fDst = flat.data();
  const unsigned char* src = (const unsigned char*)line.data();
  size_t flen = 0;
  size_t cols = 0;
  uint8_t hasLower = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char ch = src[i];
    fDst[flen] = (char)up[ch];
    flen += (size_t)(ch != '-');
    const int8_t code = pLut[ch];
    if (code >= 0) {
      ++cols;
    } else if ((unsigned)(ch - 'a') < 26u) {
      hasLower = 1;
    } else if (checkWs && ws[ch]) {
      return {0, 0, false, true};
    }
  }
  return {flen, cols, hasLower != 0, false};
}

inline void tokeniseDirect(std::string_view line, size_t matchCols, bool hasLower,
                           std::vector<int>& tokens, std::vector<int>& deletions,
                           const std::array<int8_t, 256>& pLut) {
  if (matchCols == 0) return;
  tokens.resize(matchCols);
  deletions.resize(matchCols);
  int* tok = tokens.data();
  int* del = deletions.data();
  const unsigned char* src = (const unsigned char*)line.data();
  const size_t n = line.size();
  size_t col = 0;
  if (!hasLower) {
    size_t i = 0;
    while (i + 8 <= n) {
      const int8_t c0 = pLut[src[i + 0]], c1 = pLut[src[i + 1]];
      const int8_t c2 = pLut[src[i + 2]], c3 = pLut[src[i + 3]];
      const int8_t c4 = pLut[src[i + 4]], c5 = pLut[src[i + 5]];
      const int8_t c6 = pLut[src[i + 6]], c7 = pLut[src[i + 7]];
      if ((c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7) < 0) break;
      tok[col + 0] = c0; tok[col + 1] = c1; tok[col + 2] = c2; tok[col + 3] = c3;
      tok[col + 4] = c4; tok[col + 5] = c5; tok[col + 6] = c6; tok[col + 7] = c7;
      col += 8;
      i += 8;
    }
    for (; i < n; ++i) {
      const int8_t code = pLut[src[i]];
      if (code >= 0) tok[col++] = code;
    }
    return;
  }
  int lower = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char ch = src[i];
    const int8_t code = pLut[ch];
    if (code >= 0) {
      tok[col] = code;
      del[col] = lower < 255 ? lower : 255;
      ++col;
      lower = 0;
    } else if ((unsigned)(ch - 'a') < 26u) {
      ++lower;
    }
  }
}

}  // namespace boltz_detail

// one chain's sequences as parse_csv leaves them, from its paired and unpaired a3m (compute_msa's CSV, then parse_csv)
// (maxSeqs: parse_csv's --max_msa_seqs - Boltz-2's 8,192, IntelliFold-2's run_intellifold.py 16,384)
inline std::vector<BoltzSeq> boltzChainMsa(const std::string& paired, const std::string& unpaired, size_t maxSeqs = 8192) {
  const auto& ws = boltz_detail::wsLut();
  const auto& up = boltz_detail::upperLut();
  const auto& pLut = boltz_detail::protLut();

  const size_t target = maxSeqs == 0 ? 1 : maxSeqs;
  const size_t reserveCap = std::min<size_t>(target, 16384);
  boltz_detail::FlatSeqSet visited(reserveCap, std::min<size_t>(paired.size() + unpaired.size(), reserveCap * 256));

  // Source tag: 0 = paired, 1 = unpaired, 2 = wsArena (for multi-line or whitespace-stripped records).
  struct AcceptedRow {
    int key;
    uint8_t src;
    uint8_t hasLower;
    size_t off;
    size_t len;
    size_t matchCols;
  };
  std::vector<AcceptedRow> accepted;     // (key, sequence)
  accepted.reserve(reserveCap);
  std::vector<char> flat;
  flat.reserve(1024);
  std::vector<char> wsArena;

  auto scanLine = [&](std::string_view& line, bool maybeHasWs, uint8_t& srcTag,
                      size_t& outOff, size_t& outLen) -> boltz_detail::FlatScanResult {
    auto res = boltz_detail::scanFlatOnly(line, maybeHasWs, flat, up, pLut, ws);
    if (res.foundWs) {
      outOff = wsArena.size();
      wsArena.reserve(wsArena.size() + line.size());
      for (char c : line) {
        if (!ws[(unsigned char)c]) wsArena.push_back(c);
      }
      outLen = wsArena.size() - outOff;
      srcTag = 2;
      line = std::string_view(wsArena.data() + outOff, outLen);
      res = boltz_detail::scanFlatOnly(line, false, flat, up, pLut, ws);
    }
    return res;
  };

  auto acceptRow = [&](int key, uint8_t srcTag, size_t off, size_t len,
                       const boltz_detail::FlatScanResult& res) -> bool {
    const uint64_t h = boltz_detail::hashBytes(flat.data(), res.flen);
    if (!visited.insertIfAbsent(flat.data(), res.flen, h)) return false;
    accepted.push_back({key, srcTag, (uint8_t)(res.hasLower ? 1 : 0), off, len, res.cols});
    return accepted.size() >= maxSeqs;
  };

  auto captureOwned = [&](std::string_view line, bool fromScratch, uint8_t baseSrc,
                          uint8_t& srcTag, size_t& outOff, size_t& outLen) {
    if (fromScratch) {
      srcTag = 2;
      outOff = wsArena.size();
      outLen = line.size();
      wsArena.insert(wsArena.end(), line.data(), line.data() + outLen);
    } else {
      srcTag = baseSrc;
      const char* base = baseSrc == 0 ? paired.data() : unpaired.data();
      outOff = (size_t)(line.data() - base);
      outLen = line.size();
    }
  };

  size_t havePaired = 0;
  size_t totalCols = 0;
  if (!paired.empty()) {
    boltz_detail::RecordCursor pCur(paired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t pIdx = 0;
    while (pIdx < 8192 && pCur.next(line, maybeHasWs)) {
      const int key = (int)pIdx++;
      if (line.empty()) continue;
      uint8_t srcTag = 0;
      size_t off = 0, len = 0;
      const bool fromScratch = !maybeHasWs;
      if (fromScratch) captureOwned(line, true, 0, srcTag, off, len);
      else captureOwned(line, false, 0, srcTag, off, len);
      const auto res = scanLine(line, maybeHasWs, srcTag, off, len);
      if (res.flen == 0) continue;   // all '-' or pure whitespace
      ++havePaired;
      const bool full = acceptRow(key, srcTag, off, len, res);
      if (full) {
        totalCols += res.cols;
        break;
      }
      totalCols += res.cols;
    }
  }

  if (accepted.size() < target && !unpaired.empty()) {
    const size_t maxUn = 16384 - havePaired;
    boltz_detail::RecordCursor uCur(unpaired, ws);
    std::string_view line;
    bool maybeHasWs = false;
    size_t uIdx = 0;
    while (uIdx < maxUn && uCur.next(line, maybeHasWs)) {
      const size_t idx = uIdx++;
      if (havePaired && idx == 0) continue;
      if (line.empty()) continue;
      uint8_t srcTag = 1;
      size_t off = 0, len = 0;
      const bool fromScratch = !maybeHasWs;
      if (fromScratch) captureOwned(line, true, 1, srcTag, off, len);
      else captureOwned(line, false, 1, srcTag, off, len);
      const auto res = scanLine(line, maybeHasWs, srcTag, off, len);
      if (line.empty()) continue;
      const bool full = acceptRow(-1, srcTag, off, len, res);
      totalCols += res.cols;
      if (full) break;
    }
  }

  std::vector<BoltzSeq> out(accepted.size());
  auto tokWorker = [&](size_t rBegin, size_t rEnd) {
    for (size_t r = rBegin; r < rEnd; ++r) {
      const AcceptedRow& ar = accepted[r];
      const char* base = ar.src == 0 ? paired.data() : (ar.src == 1 ? unpaired.data() : wsArena.data());
      std::string_view sv(base + ar.off, ar.len);
      BoltzSeq& dst = out[r];
      dst.key = ar.key;
      boltz_detail::tokeniseDirect(sv, ar.matchCols, ar.hasLower != 0, dst.tokens, dst.deletions, pLut);
    }
  };
  const unsigned hw = std::thread::hardware_concurrency();
  const size_t nOut = accepted.size();
  const int nThreads = (nOut >= 1024 && totalCols >= 65536 && hw > 1)
      ? (int)std::min<unsigned>(std::min<unsigned>(hw, 8), (unsigned)(nOut / 512))
      : 1;
  if (nThreads <= 1) {
    tokWorker(0, nOut);
  } else {
    std::vector<std::thread> threads;
    threads.reserve((size_t)(nThreads - 1));
    for (int ti = 1; ti < nThreads; ++ti) {
      const size_t r0 = nOut * (size_t)ti / (size_t)nThreads;
      const size_t r1 = nOut * (size_t)(ti + 1) / (size_t)nThreads;
      threads.emplace_back(tokWorker, r0, r1);
    }
    tokWorker(0, nOut / (size_t)nThreads);
    for (auto& th : threads) th.join();
  }
  return out;
}

// replaces the batch's MSA with Boltz-2's joined rows (b.msaPaired per cell, packed with them); `msas` one per fold
// chain (polymer chains in order; a chain with none, empty). False, the batch untouched, when no chain has an alignment
// if2: IntelliFold-2's fork of the same featuriser (intellifold/data/feature/featurizer.py): every sequence keeps its own
// deletions (its mapping slices each sequence's own), the query row stays the featuriser's (no UNK on a ligand), the
// profile and the deletion mean (raw counts) are each chain's own over the first rows its own sequence count covers
// (prepare_msa_arrays msa_valid_depths), and its model reads no msa_paired
inline bool applyBoltzMsa(Batch& b, const std::vector<std::vector<BoltzSeq>>& msas, bool if2 = false) {
  bool any = false;
  for (auto& m : msas) if (m.size() > 1) any = true;
  if (!any) return false;
  const int T = b.tokens;
  // the chains, in token order (Boltz's unique asym ids), each with its sequences (a chain without: its query alone)
  std::vector<int> chainIds;
  chainIds.reserve(16);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) chainIds.push_back(b.asymId[t]);
  std::sort(chainIds.begin(), chainIds.end());
  chainIds.erase(std::unique(chainIds.begin(), chainIds.end()), chainIds.end());
  const int C = (int)chainIds.size();
  std::vector<int> depth(C, 1);
  std::vector<const std::vector<BoltzSeq>*> msa(C, nullptr);
  size_t totalPairedEntries = 0;
  size_t extraUnpairedCap = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t idx = (int64_t)chainIds[c] - 1;
    if (idx >= 0 && idx < (int64_t)msas.size() && !msas[(size_t)idx].empty()) {
      msa[c] = &msas[(size_t)idx];
      depth[c] = (int)msas[(size_t)idx].size();
      extraUnpairedCap += (size_t)(depth[c] - 1);
    }
  }
  // taxonomy_map: key -> (chain, seq), in the order first met; kept where two or more sequences carry it
  constexpr int DENSE_KEY_LIMIT = 65536;
  bool denseKeys = true;
  int maxDenseKey = -1;
  for (int c = 0; c < C; ++c) {
    if (!msa[c]) continue;
    const auto& vec = *msa[c];
    for (int s = 0; s < depth[c]; ++s) {
      const int key = vec[s].key;
      if (key == -1) continue;
      ++totalPairedEntries;
      if (key < 0 || key >= DENSE_KEY_LIMIT) denseKeys = false;
      else if (key > maxDenseKey) maxDenseKey = key;
    }
  }
  if (denseKeys && maxDenseKey >= 0 && (int64_t)maxDenseKey > (int64_t)totalPairedEntries * 8 + 4096) {
    denseKeys = false;
  }

  std::vector<int> groupCounts;
  std::vector<int> groupChains;
  std::vector<int> groupLastChain;
  std::vector<int> groupOff;
  std::vector<std::pair<int, int>> groupItems(totalPairedEntries);
  int numGroups = 0;

  if (totalPairedEntries > 0) {
    if (denseKeys) {
      std::vector<int> keyToGroup((size_t)maxDenseKey + 1, -1);
      groupCounts.reserve((size_t)std::min<size_t>(totalPairedEntries, (size_t)maxDenseKey + 1));
      groupChains.reserve(groupCounts.capacity());
      groupLastChain.reserve(groupCounts.capacity());
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          int g = keyToGroup[key];
          if (g < 0) {
            g = numGroups++;
            keyToGroup[key] = g;
            groupCounts.push_back(1);
            groupChains.push_back(1);
            groupLastChain.push_back(c);
          } else {
            ++groupCounts[g];
            // vec entries are grouped by ascending chain c, so distinct chain count is linear without allocations.
            if (groupLastChain[g] != c) { ++groupChains[g]; groupLastChain[g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[g + 1] = groupOff[g] + groupCounts[g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          const int g = keyToGroup[key];
          groupItems[(size_t)cursor[g]++] = {c, s};
        }
      }
    } else {
      std::unordered_map<int, int> keyToGroup;
      keyToGroup.reserve(totalPairedEntries);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          auto [it, inserted] = keyToGroup.emplace(key, numGroups);
          if (inserted) {
            ++numGroups;
            groupCounts.push_back(1);
            groupChains.push_back(1);
            groupLastChain.push_back(c);
          } else {
            const int g = it->second;
            ++groupCounts[g];
            if (groupLastChain[g] != c) { ++groupChains[g]; groupLastChain[g] = c; }
          }
        }
      }
      groupOff.resize((size_t)numGroups + 1, 0);
      for (int g = 0; g < numGroups; ++g) groupOff[g + 1] = groupOff[g] + groupCounts[g];
      std::vector<int> cursor(groupOff.begin(), groupOff.begin() + numGroups);
      for (int c = 0; c < C; ++c) {
        if (!msa[c]) continue;
        const auto& vec = *msa[c];
        for (int s = 0; s < depth[c]; ++s) {
          const int key = vec[s].key;
          if (key == -1) continue;
          const int g = keyToGroup.find(key)->second;
          groupItems[(size_t)cursor[g]++] = {c, s};
        }
      }
    }
  }

  std::vector<std::pair<int, int>> keptWithChains;
  keptWithChains.reserve((size_t)numGroups);
  for (int g = 0; g < numGroups; ++g) {
    if (groupCounts[g] <= 1) continue;
    keptWithChains.push_back({g, groupChains[g]});
  }
  std::stable_sort(keptWithChains.begin(), keptWithChains.end(),
                   [](const auto& a, const auto& b2) { return a.second > b2.second; });

  std::vector<int> availNext(C, 1);
  const size_t MAX_PAIRS = 8192, MAX_TOTAL = 16384;
  const size_t estRows = std::min<size_t>(MAX_TOTAL, 1 + extraUnpairedCap + totalPairedEntries);
  std::vector<int> pairing(C, 0);
  std::vector<uint8_t> flag(C, 1);
  pairing.reserve(estRows * (size_t)C);
  flag.reserve(estRows * (size_t)C);
  size_t numRows = 1;
  std::vector<std::vector<int>> occ(C);
  std::vector<int> occOrder;
  occOrder.reserve(C);
  for (const auto& [g, _nChains] : keptWithChains) {
    for (int c : occOrder) occ[c].clear();
    occOrder.clear();
    const int beg = groupOff[g], end = groupOff[g + 1];
    for (int idx = beg; idx < end; ++idx) {
      const auto& [c, s] = groupItems[(size_t)idx];
      if (occ[c].empty()) occOrder.push_back(c);
      occ[c].push_back(s);
    }
    size_t most = 0;
    for (int c : occOrder) most = std::max(most, occ[c].size());
    for (size_t i = 0; i < most; ++i) {
      const size_t base = numRows * (size_t)C;
      pairing.resize(base + (size_t)C, -2);
      flag.resize(base + (size_t)C, 0);
      for (int c : occOrder) {
        const auto& v = occ[c];
        pairing[base + c] = v[i % v.size()];
        flag[base + c] = 1;
      }
      for (int c = 0; c < C; ++c) {
        if (pairing[base + c] == -2) {
          if (availNext[c] < depth[c]) pairing[base + c] = availNext[c]++;
          else pairing[base + c] = -1;
        }
      }
      ++numRows;
      if (numRows >= MAX_PAIRS) break;
    }
    if (numRows >= MAX_PAIRS) break;
  }
  size_t left = 0;
  for (int c = 0; c < C; ++c) {
    if (availNext[c] < depth[c]) left = std::max(left, (size_t)(depth[c] - availNext[c]));
  }
  const size_t unpairedRows = std::min(MAX_TOTAL - std::min(MAX_TOTAL, numRows), left);   // (once, as Boltz's range)
  for (size_t r = 0; r < unpairedRows; ++r) {
    const size_t base = numRows * (size_t)C;
    pairing.resize(base + (size_t)C, -1);
    flag.resize(base + (size_t)C, 0);
    for (int c = 0; c < C; ++c) {
      if (availNext[c] < depth[c]) pairing[base + c] = availNext[c]++;
    }
    ++numRows;
    if (numRows >= MAX_TOTAL) break;
  }
  if (numRows > MAX_TOTAL) {
    numRows = MAX_TOTAL;
    pairing.resize(MAX_TOTAL * (size_t)C);
    flag.resize(MAX_TOTAL * (size_t)C);
  }
  // the cells: each token's chain and residue column; the query row the batch's own (a ligand's UNK); a chain without
  // an alignment its query and then gaps
  const int R = (int)numRows;
  std::vector<int> chainOf(T, -1);
  if (C > 0) {
    const int minId = chainIds.front(), maxId = chainIds.back();
    const bool denseIds = (minId >= 0 && (int64_t)maxId - (int64_t)minId < 4096);
    if (denseIds) {
      std::vector<int> idMap((size_t)(maxId - minId + 1), -1);
      for (int c = 0; c < C; ++c) idMap[(size_t)(chainIds[c] - minId)] = c;
      for (int t = 0; t < T; ++t) {
        const int aid = b.asymId[t];
        if (aid >= minId && aid <= maxId) chainOf[t] = idMap[(size_t)(aid - minId)];
      }
    } else {
      for (int t = 0; t < T; ++t) {
        auto it = std::lower_bound(chainIds.begin(), chainIds.end(), b.asymId[t]);
        if (it != chainIds.end() && *it == b.asymId[t]) chainOf[t] = (int)(it - chainIds.begin());
      }
    }
  }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  if (!if2) {
    const int ligN = (int)b.isLigand.size();
    for (int t = 0; t < T; ++t) if (t < ligN && b.isLigand[t] && b.seqMask[t] > 0) query[t] = 20;
  }

  // Group tokens into contiguous runs to eliminate per-cell chain/mask/residueIndex lookups.
  struct TokenRun {
    int tStart, tEnd, chain, colStart;
    bool active;
    bool contigCols;
  };
  std::vector<TokenRun> runs;
  runs.reserve((size_t)C + 4);
  bool allActive = (T > 0);
  for (int t = 0; t < T; ) {
    const int c = chainOf[t];
    const bool act = (c >= 0 && b.seqMask[t] > 0);
    if (!act) allActive = false;
    if (!act) {
      int e = t + 1;
      while (e < T && !(chainOf[e] >= 0 && b.seqMask[e] > 0)) ++e;
      runs.push_back({t, e, -1, 0, false, false});
      t = e;
    } else {
      const int64_t col0 = (int64_t)b.residueIndex[t] - 1;
      int e = t + 1;
      bool contig = (col0 >= 0 && col0 <= std::numeric_limits<int>::max());
      while (e < T && chainOf[e] == c && b.seqMask[e] > 0) {
        if (contig && (int64_t)b.residueIndex[e] - 1 != col0 + (int64_t)(e - t)) contig = false;
        ++e;
      }
      runs.push_back({t, e, c, contig ? (int)col0 : 0, true, contig});
      t = e;
    }
  }

  const size_t totalCells = (size_t)R * (size_t)T;
  const unsigned hw = std::thread::hardware_concurrency();
  const int nThreads = (totalCells >= 1000000 && R >= 64 && hw > 1)
      ? (int)std::min<unsigned>(std::min<unsigned>(hw, 8), (unsigned)((R - 1) / 32))
      : 1;

  b.sequences = R;
  b.msaPairedBits = !if2;
  b.pairedRows = 0;
  if (if2) b.msaPaired.clear();
  if (nThreads >= 3 && totalCells >= 2000000) {
    // Initialize disjoint output buffers in parallel to overlap OS page faults on deep MSAs.
    const uint8_t maskVal = allActive ? (uint8_t)1 : (uint8_t)0;
    std::thread tMsa([&] { b.msa.assign(totalCells, MSA_GAP); });
    std::thread tMask([&] { b.msaMask.assign(totalCells, maskVal); });
    std::thread tDel([&] { b.deletionMatrix.assign(totalCells, 0); });
    if (!if2) b.msaPaired.assign(totalCells, 0);
    tMsa.join();
    tMask.join();
    tDel.join();
  } else {
    b.msa.assign(totalCells, MSA_GAP);
    b.msaMask.assign(totalCells, allActive ? (uint8_t)1 : (uint8_t)0);
    b.deletionMatrix.assign(totalCells, 0);
    if (!if2) b.msaPaired.assign(totalCells, 0);
  }

  if (if2) {
    std::vector<int> chainRows(C, 0);
    for (int c = 0; c < C; ++c) chainRows[c] = std::min(depth[c], R);
    // Transposed [RESTYPES][T] counts keep per-residue-class updates contiguous and cache-friendly.
    std::vector<int> counts((size_t)RESTYPES * (size_t)T, 0);
    std::vector<uint64_t> delSums((size_t)T, 0);
    const size_t tStride = (size_t)T;

    // Row 0 (query row)
    if (R > 0) {
      int8_t* mRow = b.msa.data();
      uint8_t* mkRow = allActive ? nullptr : b.msaMask.data();
      for (int t = 0; t < T; ++t) {
        const int c = chainOf[t];
        if (c < 0) continue;
        const bool act = b.seqMask[t] > 0;
        if (act) {
          if (mkRow) mkRow[t] = 1;
          mRow[t] = query[t];
        }
        if (0 < chainRows[c]) {
          const int v = mRow[t];
          if (v >= 0 && v < RESTYPES) counts[(size_t)v * tStride + (size_t)t] += 1;
        }
      }
    }

    // Track per-chain gap rows within [1, chainRows[c]) for inactive/out-of-bounds cells.
    auto workerIf2 = [&](int rBegin, int rEnd, int* cntData, uint64_t* dsData, int* runCounted) {
      int* gapRow = cntData + (size_t)MSA_GAP * tStride;
      for (int r = rBegin; r < rEnd; ++r) {
        const int* pRow = pairing.data() + (size_t)r * C;
        const size_t rOff = (size_t)r * tStride;
        int8_t* mRow = b.msa.data() + rOff;
        uint8_t* mkRow = allActive ? nullptr : (b.msaMask.data() + rOff);
        uint8_t* dRow = b.deletionMatrix.data() + rOff;
        for (size_t ri = 0; ri < runs.size(); ++ri) {
          const TokenRun& run = runs[ri];
          if (!run.active) continue;
          const int c = run.chain;
          const int len = run.tEnd - run.tStart;
          if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
          const int s = pRow[c];
          const bool countRow = (r < chainRows[c]);
          if (s < 0 || !msa[c]) {
            if (countRow) ++runCounted[ri];
            continue;
          }
          const BoltzSeq& seq = (*msa[c])[s];
          const int tokSz = (int)seq.tokens.size();
          const int delSz = (int)seq.deletions.size();
          const int* srcTok = seq.tokens.data();
          const int* srcDel = seq.deletions.data();
          if (run.contigCols) {
            const int col0 = run.colStart;
            const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
            const int delAvail = col0 < delSz ? std::min(avail, delSz - col0) : 0;
            int8_t* mDst = mRow + run.tStart;
            uint8_t* dDst = dRow + run.tStart;
            if (!countRow) {
              for (int i = 0; i < avail; ++i) {
                mDst[i] = (int8_t)srcTok[col0 + i];
                if (i < delAvail) dDst[i] = (uint8_t)std::min(srcDel[col0 + i], 255);
              }
            } else {
              int* cntBase = cntData + (size_t)run.tStart;
              uint64_t* dsBase = dsData + (size_t)run.tStart;
              for (int i = 0; i < avail; ++i) {
                const int8_t mv = (int8_t)srcTok[col0 + i];
                mDst[i] = mv;
                if ((unsigned)(int)mv < (unsigned)RESTYPES) cntBase[(size_t)(int)mv * tStride + (size_t)i] += 1;
                if (i < delAvail) {
                  const uint8_t dv = (uint8_t)std::min(srcDel[col0 + i], 255);
                  dDst[i] = dv;
                  dsBase[i] += dv;
                }
              }
              for (int i = avail; i < len; ++i) gapRow[run.tStart + i] += 1;
            }
          } else {
            for (int t = run.tStart; t < run.tEnd; ++t) {
              const int64_t col = (int64_t)b.residueIndex[t] - 1;
              if (col >= 0 && col < (int64_t)tokSz) {
                const int8_t mv = (int8_t)srcTok[(size_t)col];
                mRow[t] = mv;
                uint8_t dv = 0;
                if (col < (int64_t)delSz) {
                  dv = (uint8_t)std::min(srcDel[(size_t)col], 255);
                  dRow[t] = dv;
                }
                if (countRow) {
                  if ((unsigned)(int)mv < (unsigned)RESTYPES) cntData[(size_t)(int)mv * tStride + (size_t)t] += 1;
                  dsData[t] += dv;
                }
              } else if (countRow) {
                gapRow[t] += 1;
              }
            }
          }
        }
      }
    };

    std::vector<int> runCounted(runs.size(), 0);
    if (nThreads <= 1) {
      workerIf2(1, R, counts.data(), delSums.data(), runCounted.data());
    } else {
      const int extra = nThreads - 1;
      std::vector<std::vector<int>> tCounts((size_t)extra, std::vector<int>(counts.size(), 0));
      std::vector<std::vector<uint64_t>> tDel((size_t)extra, std::vector<uint64_t>(delSums.size(), 0));
      std::vector<std::vector<int>> tRun((size_t)extra, std::vector<int>(runs.size(), 0));
      std::vector<std::thread> threads;
      threads.reserve((size_t)extra);
      const int span = R - 1;
      for (int ti = 1; ti < nThreads; ++ti) {
        const int r0 = 1 + (int)((int64_t)span * ti / nThreads);
        const int r1 = 1 + (int)((int64_t)span * (ti + 1) / nThreads);
        threads.emplace_back(workerIf2, r0, r1, tCounts[(size_t)(ti - 1)].data(),
                             tDel[(size_t)(ti - 1)].data(), tRun[(size_t)(ti - 1)].data());
      }
      workerIf2(1, 1 + (int)((int64_t)span / nThreads), counts.data(), delSums.data(), runCounted.data());
      for (auto& th : threads) th.join();
      for (int ti = 0; ti < extra; ++ti) {
        const int* tc = tCounts[(size_t)ti].data();
        for (size_t i = 0; i < counts.size(); ++i) counts[i] += tc[i];
        const uint64_t* td = tDel[(size_t)ti].data();
        for (size_t i = 0; i < delSums.size(); ++i) delSums[i] += td[i];
        const int* tr = tRun[(size_t)ti].data();
        for (size_t i = 0; i < runCounted.size(); ++i) runCounted[i] += tr[i];
      }
    }

    int* cntData = counts.data();
    int* gapRow = cntData + (size_t)MSA_GAP * tStride;
    // Add gap counts from skipped gap rows on active runs and from inactive tokens with chainOf[t] >= 0.
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      const TokenRun& run = runs[ri];
      if (run.active) {
        const int g = runCounted[ri];
        if (g > 0) {
          for (int t = run.tStart; t < run.tEnd; ++t) gapRow[t] += g;
        }
      } else {
        for (int t = run.tStart; t < run.tEnd; ++t) {
          const int c = chainOf[t];
          if (c >= 0 && chainRows[c] > 1) gapRow[t] += (chainRows[c] - 1);
        }
      }
    }

    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c < 0) continue;
      const int rows = chainRows[c];
      for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)cntData[(size_t)k * tStride + (size_t)t] / rows);
      b.deletionMean[t] = (float)((double)delSums[t] / rows);
    }
    return true;
  }

  // the profile over every row (a one-hot mean, the gap its own class); the deletion mean zero
  std::vector<int> counts((size_t)RESTYPES * (size_t)T, 0);
  const size_t tStride = (size_t)T;

  // Row 0 (query row)
  if (R > 0) {
    int* cntData = counts.data();
    int* gapRow = cntData + (size_t)MSA_GAP * tStride;
    int8_t* mRow = b.msa.data();
    uint8_t* mkRow = allActive ? nullptr : b.msaMask.data();
    int* prRow = b.msaPaired.data();
    const uint8_t* fRow = flag.data();
    for (int t = 0; t < T; ++t) {
      const int c = chainOf[t];
      if (c >= 0 && b.seqMask[t] > 0) {
        if (mkRow) mkRow[t] = 1;
        prRow[t] = (int)fRow[c];
        const int8_t qv = query[t];
        mRow[t] = qv;
        if ((unsigned)(int)qv < (unsigned)RESTYPES) cntData[(size_t)(int)qv * tStride + (size_t)t] += 1;
      } else {
        gapRow[t] += 1;
      }
    }
  }

  // Accumulate per-run gap row counts instead of incrementing counts on every gap cell.
  auto workerBoltz = [&](int rBegin, int rEnd, int* cntData, int* runGapRows) {
    int* gapRow = cntData + (size_t)MSA_GAP * tStride;
    for (int r = rBegin; r < rEnd; ++r) {
      const int* pRow = pairing.data() + (size_t)r * C;
      const uint8_t* fRow = flag.data() + (size_t)r * C;
      const size_t rOff = (size_t)r * tStride;
      int8_t* mRow = b.msa.data() + rOff;
      uint8_t* mkRow = allActive ? nullptr : (b.msaMask.data() + rOff);
      int* prRow = b.msaPaired.data() + rOff;
      for (size_t ri = 0; ri < runs.size(); ++ri) {
        const TokenRun& run = runs[ri];
        if (!run.active) continue;
        const int c = run.chain;
        const int len = run.tEnd - run.tStart;
        if (mkRow) std::memset(mkRow + run.tStart, 1, (size_t)len);
        const int fv = (int)fRow[c];
        if (fv) std::fill_n(prRow + run.tStart, len, fv);
        const int s = pRow[c];
        if (s < 0 || !msa[c]) {
          ++runGapRows[ri];
          continue;
        }
        const BoltzSeq& seq = (*msa[c])[s];
        const int tokSz = (int)seq.tokens.size();
        const int* srcTok = seq.tokens.data();
        if (run.contigCols) {
          const int col0 = run.colStart;
          const int avail = col0 < tokSz ? std::min(len, tokSz - col0) : 0;
          int8_t* mDst = mRow + run.tStart;
          int* cntBase = cntData + (size_t)run.tStart;
          for (int i = 0; i < avail; ++i) {
            const int8_t mv = (int8_t)srcTok[col0 + i];
            mDst[i] = mv;
            if ((unsigned)(int)mv < (unsigned)RESTYPES) cntBase[(size_t)(int)mv * tStride + (size_t)i] += 1;
          }
          for (int i = avail; i < len; ++i) gapRow[run.tStart + i] += 1;
        } else {
          for (int t = run.tStart; t < run.tEnd; ++t) {
            const int64_t col = (int64_t)b.residueIndex[t] - 1;
            if (col >= 0 && col < (int64_t)tokSz) {
              const int8_t mv = (int8_t)srcTok[(size_t)col];
              mRow[t] = mv;
              if ((unsigned)(int)mv < (unsigned)RESTYPES) cntData[(size_t)(int)mv * tStride + (size_t)t] += 1;
            } else {
              gapRow[t] += 1;
            }
          }
        }
      }
    }
  };

  std::vector<int> runGapRows(runs.size(), 0);
  if (nThreads <= 1) {
    workerBoltz(1, R, counts.data(), runGapRows.data());
  } else {
    const int extra = nThreads - 1;
    std::vector<std::vector<int>> tCounts((size_t)extra, std::vector<int>(counts.size(), 0));
    std::vector<std::vector<int>> tRun((size_t)extra, std::vector<int>(runs.size(), 0));
    std::vector<std::thread> threads;
    threads.reserve((size_t)extra);
    const int span = R - 1;
    for (int ti = 1; ti < nThreads; ++ti) {
      const int r0 = 1 + (int)((int64_t)span * ti / nThreads);
      const int r1 = 1 + (int)((int64_t)span * (ti + 1) / nThreads);
      threads.emplace_back(workerBoltz, r0, r1, tCounts[(size_t)(ti - 1)].data(),
                           tRun[(size_t)(ti - 1)].data());
    }
    workerBoltz(1, 1 + (int)((int64_t)span / nThreads), counts.data(), runGapRows.data());
    for (auto& th : threads) th.join();
    for (int ti = 0; ti < extra; ++ti) {
      const int* tc = tCounts[(size_t)ti].data();
      for (size_t i = 0; i < counts.size(); ++i) counts[i] += tc[i];
      const int* tr = tRun[(size_t)ti].data();
      for (size_t i = 0; i < runGapRows.size(); ++i) runGapRows[i] += tr[i];
    }
  }

  int* cntData = counts.data();
  int* gapRow = cntData + (size_t)MSA_GAP * tStride;
  for (size_t ri = 0; ri < runs.size(); ++ri) {
    const TokenRun& run = runs[ri];
    const int g = run.active ? runGapRows[ri] : (R - 1);
    if (g > 0) {
      for (int t = run.tStart; t < run.tEnd; ++t) gapRow[t] += g;
    }
  }

  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = (float)((double)cntData[(size_t)k * tStride + (size_t)t] / R);
    b.deletionMean[t] = 0.f;
  }
  return true;
}

}  // namespace lf
