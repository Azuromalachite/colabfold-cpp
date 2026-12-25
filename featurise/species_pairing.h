// species_pairing.h - AlphaFold-Multimer 2.3's MSA pairing of per-chain alignments by species (--pair-by=species|taxid)
//
// One A3M a chain in, each chain's paired rows (row i of every chain from one organism) and its unpaired rows out, as
// AlphaFold-Multimer's own pipeline makes them (alphafold/data: pipeline.make_msa_features, msa_pairing.
// create_paired_features and deduplicate_unpaired_sequences, feature_processing.crop_chains with MSA_CROP_SIZE 2048):
//   1. a chain's rows: '#' lines dropped, then duplicate sequences (insertions aside) dropped, the first kept;
//   2. a row's label from its header: species - the UniProt mnemonic ending RepID= in a UniRef100 header
//      ("UniRef100_<acc> ... TaxID=<n> RepID=<id>_<MNEMONIC>"), as AF_cache labels MMseqs2 hits - or taxid, the
//      TaxID=<n> of that header. The query and a row without one (an environmental hit, RepID=UPI...) are never paired;
//   3. for a label on at least two chains and on no chain more than 600 times: each chain's rows of that label by
//      descending identity to its query (the fraction of columns equal), the first min(count) of each paired in turn,
//      a chain without the label given an all-gap row;
//   4. the pairs ordered by how many chains they span, most first, then by the product of their row numbers (the
//      query's pair first), and cropped to 1024;
//   5. a chain's unpaired rows: its rows that are not among its paired ones (before that crop) (compared as AlphaFold codes them, so B is
//      D), cropped to 2048 less its paired rows that are not all gap.
//
// 🔴 TIES ARE BROKEN BY ROW ORDER, WHICH ALPHAFOLD DOES NOT PROMISE. Steps 3 and 4 sort with pandas'/numpy's quicksort,
// which is not stable and whose order among equal keys depends on numpy's version and the CPU (an 8-row sort came out
// unstable in the run behind colabfold-cuda#41's example). Here equal identities keep their alignment order - the
// better-scoring hit first - so the same input always pairs the same way. Measured on that example: every pair agrees
// with AlphaFold-Multimer's as (label, identity on each chain), 950 of 950; which of two equally similar rows is taken,
// and so the row order, can differ.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__CUDACC__)
#undef LF_PAIRING_X86_AVX2
#define LF_PAIRING_X86_AVX2 0
#elif !defined(LF_PAIRING_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_PAIRING_X86_AVX2 1
#else
#define LF_PAIRING_X86_AVX2 0
#endif
#endif
#if LF_PAIRING_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf::pairing {

struct Row {
  std::string header, text;     // the row as written (its insertions kept)
  std::string aligned;          // its aligned columns: upper case and '-', the insertions dropped
};

namespace detail {

constexpr std::array<int8_t, 256> makeHhblitsLut() {
  std::array<int8_t, 256> t{};
  for (size_t i = 0; i < 256; ++i) t[i] = -1;
  constexpr char order[] = "ACDEFGHIKLMNPQRSTVWYX-";
  for (int8_t i = 0; i < 22; ++i) t[(unsigned char)order[i]] = i;
  t[(unsigned char)'B'] = 2;
  t[(unsigned char)'Z'] = 3;
  t[(unsigned char)'U'] = 1;
  t[(unsigned char)'J'] = 20;
  t[(unsigned char)'O'] = 20;
  return t;
}

// Fused A3M character LUT:
//   -2         : insertion ('a'..'z' or '.')
//   -1         : invalid aligned column character
//   0..21      : standard injective HHblits code
//   32 + 0..20 : aliased HHblits code ('B','Z','U','J','O')
constexpr std::array<int8_t, 256> makeParseLut() {
  std::array<int8_t, 256> t{};
  for (size_t i = 0; i < 256; ++i) t[i] = -1;
  for (int c = 'a'; c <= 'z'; ++c) t[(unsigned char)c] = -2;
  t[(unsigned char)'.'] = -2;
  constexpr char order[] = "ACDEFGHIKLMNPQRSTVWYX-";
  for (int8_t i = 0; i < 22; ++i) t[(unsigned char)order[i]] = i;
  t[(unsigned char)'B'] = (int8_t)(32 + 2);
  t[(unsigned char)'Z'] = (int8_t)(32 + 3);
  t[(unsigned char)'U'] = (int8_t)(32 + 1);
  t[(unsigned char)'J'] = (int8_t)(32 + 20);
  t[(unsigned char)'O'] = (int8_t)(32 + 20);
  return t;
}

inline constexpr std::array<int8_t, 256> HHBLITS_LUT = makeHhblitsLut();
inline constexpr std::array<int8_t, 256> PARSE_LUT = makeParseLut();

inline uint64_t hashBytes(const void* data, size_t len) {
  const auto* p = (const uint8_t*)data;
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len * 0xbf58476d1ce4e5b9ULL;
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    h ^= v;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 8;
    len -= 8;
  }
  if (len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p, len);
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
  }
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h ? h : 1ULL;
}

#if LF_PAIRING_X86_AVX2
inline bool pairingHasAvx2() {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
inline int countEqualBytesAvx2(const uint8_t* a, const uint8_t* b, size_t n) {
  const __m256i vZero = _mm256_setzero_si256();
  size_t i = 0;
  int total = 0;
  while (i + 32 <= n) {
    size_t chunkEnd = i + 255 * 32;
    if (chunkEnd > n) chunkEnd = n;
    __m256i acc = vZero;
    for (; i + 32 <= chunkEnd; i += 32) {
      __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
      __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
      acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(va, vb));
    }
    __m256i sad = _mm256_sad_epu8(acc, vZero);
    __m128i lo = _mm256_castsi256_si128(sad);
    __m128i hi = _mm256_extracti128_si256(sad, 1);
    __m128i sum2 = _mm_add_epi64(lo, hi);
    __m128i hi64 = _mm_unpackhi_epi64(sum2, sum2);
    total += (int)_mm_cvtsi128_si64(_mm_add_epi64(sum2, hi64));
  }
  for (; i < n; ++i) total += (a[i] == b[i]);
  return total;
}
#endif

inline int countEqualBytes(const uint8_t* a, const uint8_t* b, size_t n, bool useAvx2) {
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && n >= 32) return countEqualBytesAvx2(a, b, n);
#else
  (void)useAvx2;
#endif
  int eq = 0;
  for (size_t i = 0; i < n; ++i) eq += (a[i] == b[i]);
  return eq;
}

inline std::string_view labelOfView(std::string_view header, bool wantTaxid) {
  if (header.size() < 10 || std::memcmp(header.data(), "UniRef100_", 10) != 0) return {};
  const size_t tax = header.find(" TaxID=", 10);
  if (tax == std::string_view::npos) return {};
  size_t end = tax + 7;
  while (end < header.size() && header[end] >= '0' && header[end] <= '9') ++end;
  if (end == tax + 7 || (end < header.size() && header[end] != ' ')) return {};
  const size_t rep = header.rfind(" RepID=");
  if (rep == std::string_view::npos || rep < end) return {};
  const std::string_view id = header.substr(rep + 7);
  const size_t under = id.rfind('_');
  if (id.find_first_of(" \t") != std::string_view::npos || under == std::string_view::npos || under == 0) return {};
  const std::string_view mnemonic = id.substr(under + 1);
  if (mnemonic.empty() || mnemonic.size() > 5) return {};
  for (char c : mnemonic) if (!std::isalnum((unsigned char)c)) return {};
  return wantTaxid ? header.substr(tax + 7, end - tax - 7) : mnemonic;
}

struct CompactRow {
  const char* hdrPtr = nullptr;
  size_t textOff = 0;
  uint32_t hdrLen = 0;
  uint32_t textLen = 0;
  bool multiLine = false;
};

// Exact step-1 aligned-sequence deduplicator with zero aligned-pool copy for non-alias rows:
// on the 22 non-alias characters, HHblits codes are a bijection with aligned characters, so kept
// non-alias rows compare directly against flat `codes`. Rows containing any alias character
// ('B','Z','U','J','O') store their exact aligned bytes in `aliasPool`.
#if LF_PAIRING_X86_AVX2
__attribute__((target("avx2")))
inline size_t decodeStdChunkAvx2(const char* src, size_t len, char* aDst, uint8_t* cDst) {
  // Exact HHblits codes for standard non-aliased uppercase A..Z ('A'..'Z' except B/J/O/U/Z) and '-'.
  // Standard non-aliased uppercase letters have PARSE_LUT in 0..20 (A=0,C=1,D=2,E=3,F=4,G=5,H=6,I=7,K=8,L=9,M=10,N=11,P=12,Q=13,R=14,S=15,T=16,V=17,W=18,Y=19,X=20)
  // Aliased letters B(1), J(9), O(14), U(20), Z(25) are marked -1 so any block containing them falls back cleanly.
  const __m256i vLutLo = _mm256_setr_epi8(
      0, -1, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, -1, 12,
      0, -1, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, -1, 12);
  const __m256i vLutHi = _mm256_setr_epi8(
      13, 14, 15, 16, -1, 17, 18, 20, 19, -1, -1, -1, -1, -1, -1, -1,
      13, 14, 15, 16, -1, 17, 18, 20, 19, -1, -1, -1, -1, -1, -1, -1);
  const __m256i vA = _mm256_set1_epi8('A');
  const __m256i vLo = _mm256_set1_epi8('A' - 1);
  const __m256i vHi = _mm256_set1_epi8('Z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vGap = _mm256_set1_epi8(21);
  const __m256i v16 = _mm256_set1_epi8(16);
  size_t i = 0;
  for (; i + 32 <= len; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    if (_mm256_movemask_epi8(_mm256_or_si256(isUp, isDash)) != -1) break;
    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
    const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
    const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
    const __m256i aaRes = _mm256_blendv_epi8(loRes, hiRes, isHi);
    const __m256i res = _mm256_blendv_epi8(aaRes, vGap, isDash);
    // Any aliased letter (B/J/O/U/Z) produces -1 (sign bit set) -> stop fast path and let scalar handle it.
    if (_mm256_movemask_epi8(res) != 0) break;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(aDst + i), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(cDst + i), res);
  }
  return i;
}
#endif

// Exception-safe RAII parallel loop helper (mirrors msa.h detail::parallelFor; zero raw std::thread leaks).
template <class Fn>
inline void pairingParallelFor(size_t total, size_t grain, Fn&& fn) {
  if (total == 0) return;
  if (grain == 0) grain = 1;
  const unsigned hw = std::thread::hardware_concurrency();
  const size_t maxW = std::min<size_t>(hw > 0 ? hw : 1, 16);
  const size_t chunks = (total + grain - 1) / grain;
  const size_t workers = std::min(maxW, chunks);
  if (workers <= 1) {
    fn(0, total);
    return;
  }
  std::atomic<size_t> next{0};
  std::mutex errMu;
  std::exception_ptr err;
  std::vector<std::thread> threads;
  threads.reserve(workers - 1);
  struct JoinGuard {
    std::vector<std::thread>& ts;
    ~JoinGuard() { for (auto& t : ts) if (t.joinable()) t.join(); }
  } guard{threads};
  auto runWorker = [&]() {
    try {
      while (true) {
        const size_t lo = next.fetch_add(grain, std::memory_order_relaxed);
        if (lo >= total) break;
        const size_t hi = std::min(total, lo + grain);
        fn(lo, hi);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(errMu);
      if (!err) err = std::current_exception();
    }
  };
  for (size_t w = 1; w < workers; ++w) threads.emplace_back(runWorker);
  runWorker();
  for (auto& t : threads) if (t.joinable()) t.join();
  if (err) std::rethrow_exception(err);
}

struct BijectiveAlignedSet {
  struct Slot {
    uint64_t hash = 0;
    uint32_t ref = 0;    // row index into codes (if !hasAlias), or index into aliasOffsets (if hasAlias)
    uint8_t hasAlias = 0;
  };
  std::vector<Slot> slots;
  std::vector<char> aliasPool;
  std::vector<size_t> aliasOffsets;
  size_t count = 0;
  size_t mask = 0;

  void init(size_t estEntries) {
    size_t cap = 64;
    while (cap < estEntries * 2) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
  }

  void rehash() {
    size_t newCap = slots.size() * 2;
    size_t newMask = newCap - 1;
    std::vector<Slot> next(newCap);
    for (const auto& s : slots) {
      if (!s.hash) continue;
      size_t idx = (size_t)s.hash & newMask;
      while (next[idx].hash) idx = (idx + 1) & newMask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = newMask;
  }

  // Checks membership using exact aligned hash + exact sequence comparison.
  // Returns slot index in `slots` if absent (caller must insert after validating), or SIZE_MAX if duplicate.
  size_t findOrPrepare(uint64_t h, const char* alignedData, const uint8_t* codeData, size_t len,
                       uint8_t hasAlias, bool hasInvalid, const std::vector<uint8_t>& codes, size_t width) {
    if ((count + 1) * 2 > slots.size()) rehash();
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h && slots[idx].hasAlias == hasAlias && !hasInvalid && len == width) {
        if (!hasAlias) {
          if (len == 0 || std::memcmp(codes.data() + (size_t)slots[idx].ref * width, codeData, len) == 0) {
            return SIZE_MAX;
          }
        } else {
          const size_t off = aliasOffsets[slots[idx].ref];
          if (len == 0 || std::memcmp(aliasPool.data() + off, alignedData, len) == 0) {
            return SIZE_MAX;
          }
        }
      }
      idx = (idx + 1) & mask;
    }
    return idx;
  }

  void commit(size_t idx, uint64_t h, uint32_t rowIndex, const char* alignedData, size_t len, uint8_t hasAlias) {
    if (!hasAlias) {
      slots[idx] = {h, rowIndex, 0};
    } else {
      const uint32_t aid = (uint32_t)aliasOffsets.size();
      aliasOffsets.push_back(aliasPool.size());
      aliasPool.insert(aliasPool.end(), alignedData, alignedData + len);
      slots[idx] = {h, aid, 1};
    }
    ++count;
  }
};

struct LabelTable {
  struct Slot {
    uint64_t hash = 0;
    uint32_t id = UINT32_MAX;
  };
  std::vector<Slot> slots;
  std::vector<std::string_view> views;
  size_t mask = 0;

  explicit LabelTable(size_t initCap = 1024) {
    size_t cap = 64;
    while (cap < initCap) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    views.reserve(cap / 2);
  }

  void rehash() {
    size_t newCap = slots.size() * 2;
    size_t newMask = newCap - 1;
    std::vector<Slot> next(newCap);
    for (const auto& s : slots) {
      if (!s.hash) continue;
      size_t idx = (size_t)s.hash & newMask;
      while (next[idx].hash) idx = (idx + 1) & newMask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = newMask;
  }

  uint32_t intern(std::string_view sv) {
    if ((views.size() + 1) * 2 > slots.size()) rehash();
    const uint64_t h = hashBytes(sv.data(), sv.size());
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h && views[slots[idx].id] == sv) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    const uint32_t id = (uint32_t)views.size();
    views.push_back(sv);
    slots[idx] = {h, id};
    return id;
  }

  uint32_t find(std::string_view sv) const {
    const uint64_t h = hashBytes(sv.data(), sv.size());
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h && views[slots[idx].id] == sv) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    return UINT32_MAX;
  }
};

struct CodeRowSet {
  struct Slot {
    uint64_t hash = 0;
    uint32_t row = 0;
  };
  const uint8_t* base = nullptr;
  size_t width = 0;
  std::vector<Slot> slots;
  size_t mask = 0;

  void init(const uint8_t* codesBase, size_t w, size_t maxEntries) {
    base = codesBase;
    width = w;
    size_t cap = 64;
    while (cap < maxEntries * 2 + 1) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
  }

  void insertRow(uint32_t r) {
    const uint8_t* ptr = base + (size_t)r * width;
    const uint64_t h = hashBytes(ptr, width);
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h &&
          (width == 0 || std::memcmp(base + (size_t)slots[idx].row * width, ptr, width) == 0)) {
        return;
      }
      idx = (idx + 1) & mask;
    }
    slots[idx] = {h, r};
  }

  bool contains(const uint8_t* ptr) const {
    const uint64_t h = hashBytes(ptr, width);
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h &&
          (width == 0 || std::memcmp(base + (size_t)slots[idx].row * width, ptr, width) == 0)) {
        return true;
      }
      idx = (idx + 1) & mask;
    }
    return false;
  }
};

}  // namespace detail

// AlphaFold's HHblits code for an aligned column (residue_constants.HHBLITS_AA_TO_ID): B is D, Z is E, U is C, J and O are X
inline int hhblitsCode(char c) {
  const int8_t v = detail::HHBLITS_LUT[(unsigned char)c];
  if (v < 0) throw std::runtime_error(std::string("an alignment column holds '") + c + "', not a residue or '-'");
  return (int)v;
}

inline std::vector<Row> readRows(const std::string& a3m) {
  std::vector<Row> rows;
  const char* base = a3m.data();
  const size_t total = a3m.size();
  size_t at = 0;
  while (at < total) {
    const char* nl = (const char*)std::memchr(base + at, '\n', total - at);
    size_t end = nl ? (size_t)(nl - base) : total;
    size_t start = at;
    at = end + 1;
    while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
    while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
    if (start == end || base[start] == '#') continue;
    if (base[start] == '>') {
      rows.push_back({std::string(base + start + 1, end - start - 1), "", ""});
      continue;
    }
    if (rows.empty()) throw std::runtime_error("an alignment has residues before its first '>' header");
    rows.back().text.append(base + start, end - start);
  }
  for (auto& r : rows) {
    r.aligned.reserve(r.text.size());
    for (char c : r.text) if ((unsigned char)(c - 'a') >= 26u && c != '.') r.aligned.push_back(c);
  }
  return rows;
}

// a row's label, or "" for none (the rule in the header comment)
inline std::string labelOf(const std::string& header, const std::string& key) {
  const std::string_view sv = detail::labelOfView(header, key == "taxid");
  return std::string(sv);
}

struct Paired {
  std::vector<std::string> paired, unpaired;   // one A3M a chain, each opening with the chain's query
  size_t pairs = 0;                            // paired rows, the query's aside
};

inline Paired pairBySpecies(const std::vector<std::string>& a3ms, const std::string& key) {
  if (key != "species" && key != "taxid") throw std::runtime_error("--pair-by takes species or taxid, not " + key);
  const size_t chains = a3ms.size();
  if (chains < 2) throw std::runtime_error("--pair-by pairs a complex's chains: give one --a3m a chain");
  const bool wantTaxid = (key == "taxid");
#if LF_PAIRING_X86_AVX2
  const bool useAvx2 = detail::pairingHasAvx2();
#else
  const bool useAvx2 = false;
#endif

  std::vector<std::vector<detail::CompactRow>> rows(chains);
  std::vector<std::string> textArenas(chains);
  std::vector<std::vector<uint8_t>> codes(chains);
  std::vector<std::string> queryAligned(chains);
  std::vector<size_t> widths(chains, 0);
  struct RawOcc {
    std::string_view label;
    int row;
  };
  std::vector<std::vector<RawOcc>> rawOcc(chains);

  // step 1
  auto parseChain = [&](size_t c) {
    const std::string& a3m = a3ms[c];
    const char* base = a3m.data();
    const size_t total = a3m.size();

    detail::BijectiveAlignedSet seen;
    seen.init(std::max<size_t>(64, total / 384));
    rows[c].reserve(std::max<size_t>(16, total / 384));
    rawOcc[c].reserve(std::max<size_t>(16, total / 384));

    std::string alignedBuf;
    std::vector<uint8_t> codeBuf;
    std::string multiBuf;

    bool hasRow = false;
    const char* curHdrPtr = nullptr;
    uint32_t curHdrLen = 0;
    size_t curTextOff = 0;
    uint32_t curTextLen = 0;
    uint8_t curTextPieces = 0;

    auto flushRow = [&]() {
      if (!hasRow) return;
      const char* txtPtr = nullptr;
      uint32_t txtLen = 0;
      const bool isMulti = (curTextPieces > 1);
      if (isMulti) {
        txtPtr = multiBuf.data();
        txtLen = (uint32_t)multiBuf.size();
      } else if (curTextPieces == 1) {
        txtPtr = base + curTextOff;
        txtLen = curTextLen;
      }
      if (alignedBuf.size() < txtLen) {
        alignedBuf.resize(txtLen);
        codeBuf.resize(txtLen);
      }
      char* aDst = alignedBuf.data();
      uint8_t* cDst = codeBuf.data();
      uint32_t i = 0;
      int8_t flags = 0;
      const int8_t* lut = detail::PARSE_LUT.data();
#if LF_PAIRING_X86_AVX2
      if (useAvx2 && txtLen >= 32) {
        while (i < txtLen) {
          if (txtLen - i >= 32) {
            const size_t done = detail::decodeStdChunkAvx2(txtPtr + i, txtLen - i, aDst, cDst);
            i += (uint32_t)done;
            aDst += done;
            cDst += done;
            if (i >= txtLen) break;
          }
          const uint32_t stop = std::min<uint32_t>(txtLen, i + 32);
          while (i < stop) {
            const char ch = txtPtr[i++];
            const int8_t v = lut[(unsigned char)ch];
            if (v == -2) continue;
            *aDst++ = ch;
            *cDst++ = (uint8_t)(v & 31);
            flags |= v;
          }
        }
      } else
#endif
      {
        for (; i < txtLen; ++i) {
          const char ch = txtPtr[i];
          const int8_t v = lut[(unsigned char)ch];
          if (v == -2) continue;
          *aDst++ = ch;
          *cDst++ = (uint8_t)(v & 31);
          flags |= v;
        }
      }
      const size_t alignedLen = (size_t)(aDst - alignedBuf.data());
      const uint8_t hasAlias = (flags & 32) ? 1 : 0;
      const bool hasInvalid = (flags < 0);
      const uint64_t h = detail::hashBytes(alignedBuf.data(), alignedLen);
      const size_t slotIdx = seen.findOrPrepare(h, alignedBuf.data(), codeBuf.data(), alignedLen,
                                                hasAlias, hasInvalid, codes[c], widths[c]);
      if (slotIdx == SIZE_MAX) return;

      if (rows[c].empty()) {
        widths[c] = alignedLen;
        queryAligned[c].assign(alignedBuf.data(), alignedLen);
        if (alignedLen > 0) {
          const size_t estRows = std::max<size_t>(16, total / (alignedLen + 32));
          codes[c].reserve(estRows * alignedLen);
        }
      } else if (alignedLen != widths[c]) {
        throw std::runtime_error("alignment " + std::to_string(c + 1) + ": a row of " + std::to_string(alignedLen) +
                                 " columns against its query's " + std::to_string(widths[c]));
      }

      if (hasInvalid) {
        for (size_t i = 0; i < alignedLen; ++i) {
          if (detail::HHBLITS_LUT[(unsigned char)alignedBuf[i]] < 0) {
            throw std::runtime_error(std::string("an alignment column holds '") + alignedBuf[i] + "', not a residue or '-'");
          }
        }
      }

      const uint32_t rowIdx = (uint32_t)rows[c].size();
      const size_t oldCodeSize = codes[c].size();
      codes[c].resize(oldCodeSize + alignedLen);
      if (alignedLen) std::memcpy(codes[c].data() + oldCodeSize, codeBuf.data(), alignedLen);
      seen.commit(slotIdx, h, rowIdx, alignedBuf.data(), alignedLen, hasAlias);

      detail::CompactRow cr;
      cr.hdrPtr = curHdrPtr;
      cr.hdrLen = curHdrLen;
      cr.multiLine = isMulti;
      if (isMulti) {
        cr.textOff = textArenas[c].size();
        cr.textLen = txtLen;
        textArenas[c].append(txtPtr, txtLen);
      } else {
        cr.textOff = curTextOff;
        cr.textLen = txtLen;
      }
      rows[c].push_back(cr);

      if (rowIdx > 0) {
        const std::string_view label = detail::labelOfView({curHdrPtr, curHdrLen}, wantTaxid);
        if (!label.empty()) rawOcc[c].push_back({label, (int)rowIdx});
      }
    };

    size_t at = 0;
    while (at < total) {
      const char* nl = (const char*)std::memchr(base + at, '\n', total - at);
      size_t end = nl ? (size_t)(nl - base) : total;
      size_t start = at;
      at = end + 1;
      while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
      while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
      if (start == end || base[start] == '#') continue;
      if (base[start] == '>') {
        flushRow();
        hasRow = true;
        curHdrPtr = base + start + 1;
        curHdrLen = (uint32_t)(end - start - 1);
        curTextOff = 0;
        curTextLen = 0;
        curTextPieces = 0;
        multiBuf.clear();
        continue;
      }
      if (!hasRow) throw std::runtime_error("an alignment has residues before its first '>' header");
      const size_t lineOff = start;
      const uint32_t lineLen = (uint32_t)(end - start);
      if (curTextPieces == 0) {
        curTextOff = lineOff;
        curTextLen = lineLen;
        curTextPieces = 1;
      } else {
        if (curTextPieces == 1) {
          multiBuf.assign(base + curTextOff, curTextLen);
          curTextPieces = 2;
        }
        multiBuf.append(base + lineOff, lineLen);
      }
    }
    flushRow();
    if (rows[c].empty()) throw std::runtime_error("alignment " + std::to_string(c + 1) + " has no rows");
  };

  size_t totalInputBytes = 0;
  for (const auto& s : a3ms) totalInputBytes += s.size();
  const unsigned hw = std::thread::hardware_concurrency();
  if (totalInputBytes >= 262144 && hw > 1) {
    std::vector<std::exception_ptr> errs(chains);
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) {
        try {
          parseChain(c);
        } catch (...) {
          errs[c] = std::current_exception();
        }
      }
    });
    for (size_t c = 0; c < chains; ++c) if (errs[c]) std::rethrow_exception(errs[c]);
  } else {
    for (size_t c = 0; c < chains; ++c) parseChain(c);
  }

  bool homomer = true;
  for (size_t c = 1; c < chains; ++c) if (queryAligned[c] != queryAligned[0]) homomer = false;
  if (homomer) throw std::runtime_error("--pair-by: every chain is the same sequence, and AlphaFold-Multimer does not pair a homomer");

  // steps 2-3: per label, each chain's rows by descending identity (ties in row order)
  struct Occ {
    uint32_t lid;
    int row;
  };
  detail::LabelTable labelTable(1024);
  std::vector<std::vector<Occ>> occ(chains);
  for (size_t c = 0; c < chains; ++c) {
    occ[c].reserve(rawOcc[c].size());
    const bool lastChain = (c + 1 == chains);
    for (const auto& ro : rawOcc[c]) {
      const uint32_t lid = lastChain ? labelTable.find(ro.label) : labelTable.intern(ro.label);
      if (lid == UINT32_MAX) continue;
      occ[c].push_back({lid, ro.row});
    }
    std::vector<RawOcc>().swap(rawOcc[c]);
  }

  const size_t numLabels = labelTable.views.size();
  std::vector<uint32_t> counts(numLabels * chains, 0);
  for (size_t c = 0; c < chains; ++c) {
    for (const auto& o : occ[c]) ++counts[(size_t)o.lid * chains + c];
  }

  std::vector<uint32_t> validLids;
  validLids.reserve(numLabels);
  for (uint32_t lid = 0; lid < numLabels; ++lid) {
    size_t present = 0;
    bool tooMany = false;
    const uint32_t* rc = counts.data() + (size_t)lid * chains;
    for (size_t c = 0; c < chains; ++c) {
      if (rc[c] == 0) continue;
      ++present;
      if (rc[c] > 600) { tooMany = true; break; }
    }
    if (present > 1 && !tooMany) validLids.push_back(lid);
  }
  std::sort(validLids.begin(), validLids.end(),
            [&](uint32_t a, uint32_t b) { return labelTable.views[a] < labelTable.views[b]; });

  const size_t numValid = validLids.size();
  std::vector<uint32_t> lidToVid(numLabels, UINT32_MAX);
  for (size_t vid = 0; vid < numValid; ++vid) lidToVid[validLids[vid]] = (uint32_t)vid;

  std::vector<std::vector<uint32_t>> offsets(chains);
  std::vector<std::vector<int>> csrRows(chains);
  auto buildAndSortChain = [&](size_t c) {
    struct ScoredRow {
      int score;
      int row;
    };
    std::vector<ScoredRow> sortBuf;
    std::vector<uint32_t> cursor(numValid);
    offsets[c].resize(numValid + 1);
    uint32_t sum = 0;
    for (size_t vid = 0; vid < numValid; ++vid) {
      offsets[c][vid] = sum;
      cursor[vid] = sum;
      sum += counts[(size_t)validLids[vid] * chains + c];
    }
    offsets[c][numValid] = sum;
    csrRows[c].resize(sum);
    for (const auto& o : occ[c]) {
      const uint32_t vid = lidToVid[o.lid];
      if (vid != UINT32_MAX) csrRows[c][cursor[vid]++] = o.row;
    }
    std::vector<Occ>().swap(occ[c]);

    const size_t width = widths[c];
    const uint8_t* cCodes = codes[c].data();
    for (size_t vid = 0; vid < numValid; ++vid) {
      const uint32_t beg = offsets[c][vid];
      const uint32_t end = offsets[c][vid + 1];
      const uint32_t len = end - beg;
      if (len <= 1) continue;
      sortBuf.resize(len);
      for (uint32_t i = 0; i < len; ++i) {
        const int r = csrRows[c][beg + i];
        const int sc = detail::countEqualBytes(cCodes, cCodes + (size_t)r * width, width, useAvx2);
        sortBuf[i] = {sc, r};
      }
      std::sort(sortBuf.begin(), sortBuf.end(), [](const ScoredRow& a, const ScoredRow& b) {
        return a.score != b.score ? a.score > b.score : a.row < b.row;
      });
      for (uint32_t i = 0; i < len; ++i) csrRows[c][beg + i] = sortBuf[i].row;
    }
  };
  if (totalInputBytes >= 262144 && hw > 1) {
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) buildAndSortChain(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) buildAndSortChain(c);
  }

  std::vector<std::vector<int>> bySpan(chains + 1);   // chains spanned -> pairs (row a chain, -1 for none)
  bySpan[chains].resize(chains, 0);                   // the query's pair
  for (size_t vid = 0; vid < numValid; ++vid) {
    size_t present = 0, take = 600;
    for (size_t c = 0; c < chains; ++c) {
      const size_t cnt = offsets[c][vid + 1] - offsets[c][vid];
      if (cnt == 0) continue;
      ++present;
      if (cnt < take) take = cnt;
    }
    if (present <= 1 || take == 0) continue;
    auto& bucket = bySpan[present];
    const size_t oldSz = bucket.size();
    bucket.resize(oldSz + take * chains, -1);
    for (size_t c = 0; c < chains; ++c) {
      const uint32_t beg = offsets[c][vid];
      if (offsets[c][vid + 1] == beg) continue;
      for (size_t i = 0; i < take; ++i) bucket[oldSz + i * chains + c] = csrRows[c][beg + i];
    }
  }

  // step 4: most chains first, then by |product of row numbers| (ties in the order made)
  size_t totalPairs = 0;
  for (size_t s = 2; s <= chains; ++s) totalPairs += bySpan[s].size() / chains;
  std::vector<int> uncropped;
  uncropped.reserve(totalPairs * chains);
  for (size_t s = chains; s >= 2; --s) {
    const auto& list = bySpan[s];
    const size_t n = list.size() / chains;
    if (n == 0) continue;
    std::vector<long long> product(n);
    for (size_t i = 0; i < n; ++i) {
      // (numpy's int64 product and abs: a product past 2^63 wraps, as np.prod's does, and abs leaves INT64_MIN negative)
      uint64_t p = 1;
      const int* rowPtr = list.data() + i * chains;
      for (size_t c = 0; c < chains; ++c) p *= (uint64_t)(int64_t)rowPtr[c];
      const long long v = (long long)p;
      product[i] = v < 0 && v != LLONG_MIN ? -v : v;
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return product[a] != product[b] ? product[a] < product[b] : a < b;
    });
    for (size_t i : order) {
      const int* rowPtr = list.data() + i * chains;
      uncropped.insert(uncropped.end(), rowPtr, rowPtr + chains);
    }
  }
  // (step 5 drops the unpaired rows that repeat ANY paired row, the crop's casualties included: AlphaFold's
  // deduplicate_unpaired_sequences runs before crop_chains)
  const size_t croppedPairs = std::min(totalPairs, (size_t)1024);      // crop_chains: MSA_CROP_SIZE / 2

  Paired out;
  out.pairs = croppedPairs - 1;
  out.paired.resize(chains);
  out.unpaired.resize(chains);

  auto emitChain = [&](size_t c) {
    const size_t width = widths[c];
    const char* a3mBase = a3ms[c].data();
    const char* arenaBase = textArenas[c].data();
    const uint8_t* cCodes = codes[c].data();
    const size_t nRows = rows[c].size();

    auto rowTextPtr = [&](const detail::CompactRow& cr) -> const char* {
      return cr.multiLine ? (arenaBase + cr.textOff) : (a3mBase + cr.textOff);
    };

    std::vector<uint8_t> isPairedRow(nRows, 0);
    detail::CodeRowSet pairedCodes;
    pairedCodes.init(cCodes, width, totalPairs);
    bool hasAllGapPaired = false;
    for (size_t p = 0; p < totalPairs; ++p) {
      const int r = uncropped[p * chains + c];
      if (r < 0) {
        hasAllGapPaired = true;
      } else if (!isPairedRow[r]) {
        isPairedRow[r] = 1;
        pairedCodes.insertRow((uint32_t)r);
      }
    }

    size_t nonGap = 0;
    size_t pairedBytes = 0;
    const size_t gapRowBytes = 5 + width + 1;
    for (size_t p = 0; p < croppedPairs; ++p) {
      const int r = uncropped[p * chains + c];
      if (r < 0) {
        pairedBytes += gapRowBytes;
      } else {
        ++nonGap;
        pairedBytes += 1 + rows[c][r].hdrLen + 1 + rows[c][r].textLen + 1;
      }
    }
    std::string& paired = out.paired[c];
    paired.reserve(pairedBytes);
    std::string gapLine;
    if (nonGap < croppedPairs) {
      gapLine.reserve(gapRowBytes);
      gapLine.append(">gap\n", 5);
      gapLine.append(width, '-');
      gapLine.push_back('\n');
    }
    for (size_t p = 0; p < croppedPairs; ++p) {
      const int r = uncropped[p * chains + c];
      if (r < 0) {
        paired.append(gapLine);
      } else {
        const auto& cr = rows[c][r];
        paired.push_back('>');
        paired.append(cr.hdrPtr, cr.hdrLen);
        paired.push_back('\n');
        paired.append(rowTextPtr(cr), cr.textLen);
        paired.push_back('\n');
      }
    }

    // step 5
    const size_t room = nonGap >= 2048 ? 0 : 2048 - nonGap;
    std::vector<size_t> keepUnpaired;
    keepUnpaired.reserve(std::min(room, nRows));
    size_t unpairedBytes = 1 + rows[c][0].hdrLen + 1 + rows[c][0].textLen + 1;
    for (size_t r = 0; r < nRows && keepUnpaired.size() < room; ++r) {
      if (isPairedRow[r]) continue;
      const uint8_t* ptr = cCodes + r * width;
      if (hasAllGapPaired) {
        bool allGap = true;
        for (size_t k = 0; k < width; ++k) {
          if (ptr[k] != 21) { allGap = false; break; }
        }
        if (allGap) continue;
      }
      if (pairedCodes.contains(ptr)) continue;
      keepUnpaired.push_back(r);
      unpairedBytes += 1 + rows[c][r].hdrLen + 1 + rows[c][r].textLen + 1;
    }

    std::string& unpaired = out.unpaired[c];
    unpaired.reserve(unpairedBytes);
    {
      const auto& q = rows[c][0];
      unpaired.push_back('>');
      unpaired.append(q.hdrPtr, q.hdrLen);
      unpaired.push_back('\n');
      unpaired.append(rowTextPtr(q), q.textLen);
      unpaired.push_back('\n');
    }
    for (size_t r : keepUnpaired) {
      const auto& cr = rows[c][r];
      unpaired.push_back('>');
      unpaired.append(cr.hdrPtr, cr.hdrLen);
      unpaired.push_back('\n');
      unpaired.append(rowTextPtr(cr), cr.textLen);
      unpaired.push_back('\n');
    }
  };
  if (totalInputBytes >= 262144 && hw > 1) {
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) emitChain(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) emitChain(c);
  }
  return out;
}

}  // namespace lf::pairing
