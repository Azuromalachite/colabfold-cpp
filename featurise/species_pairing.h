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
#if defined(__linux__) && !defined(__CUDACC__)
#include <sched.h>
#endif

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

inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline uint64_t hashBytes(const void* data, size_t len) noexcept {
  const auto* p = (const uint8_t*)data;
  constexpr uint64_t K0 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t K1 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t K2 = 0x94d049bb133111ebULL;
  constexpr uint64_t K3 = 0xd6e8feb86659fd93ULL;
  uint64_t h;
  if (len >= 32) {
    uint64_t h0 = K0 ^ (uint64_t)len * K1;
    uint64_t h1 = K1 ^ (uint64_t)len * K2;
    uint64_t h2 = K2 ^ (uint64_t)len * K3;
    uint64_t h3 = K3 ^ (uint64_t)len * K0;
    while (len >= 32) {
      uint64_t w0, w1, w2, w3;
      std::memcpy(&w0, p, 8);
      std::memcpy(&w1, p + 8, 8);
      std::memcpy(&w2, p + 16, 8);
      std::memcpy(&w3, p + 24, 8);
      h0 = (h0 ^ w0) * K1; h0 ^= h0 >> 31;
      h1 = (h1 ^ w1) * K2; h1 ^= h1 >> 31;
      h2 = (h2 ^ w2) * K3; h2 ^= h2 >> 31;
      h3 = (h3 ^ w3) * K0; h3 ^= h3 >> 31;
      p += 32;
      len -= 32;
    }
    h = mix64(h0 ^ ((h1 >> 17) | (h1 << 47))) ^ mix64(h2 ^ ((h3 >> 23) | (h3 << 41)));
    while (len >= 8) {
      uint64_t v;
      std::memcpy(&v, p, 8);
      h = (h ^ v) * K2;
      h ^= h >> 31;
      p += 8;
      len -= 8;
    }
    if (len) {
      uint64_t tail = 0;
      std::memcpy(&tail, p, len);
      h = (h ^ tail) * K1;
    }
    h = mix64(h);
  } else {
    h = K0 ^ (uint64_t)len * K1;
    while (len >= 8) {
      uint64_t v;
      std::memcpy(&v, p, 8);
      h = (h ^ v) * K2;
      h ^= h >> 31;
      p += 8;
      len -= 8;
    }
    if (len) {
      uint64_t tail = 0;
      std::memcpy(&tail, p, len);
      h = (h ^ tail) * K1;
    }
    h = mix64(h);
  }
  return h ? h : 1ULL;
}

inline void prefetchRead(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 1);
#else
  (void)p;
#endif
}

inline void prefetchWrite(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 1, 1);
#else
  (void)p;
#endif
}

inline constexpr std::array<uint64_t, 256> makeCompact8Lut() noexcept {
  std::array<uint64_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint64_t word = 0x8080808080808080ULL;
    int out = 0;
    for (int b = 0; b < 8; ++b) {
      if ((m >> b) & 1) {
        word = (word & ~(0xFFULL << (out * 8))) | ((uint64_t)b << (out * 8));
        ++out;
      }
    }
    t[(size_t)m] = word;
  }
  return t;
}

inline constexpr std::array<uint8_t, 256> makePopcnt8Lut() noexcept {
  std::array<uint8_t, 256> t{};
  for (int m = 0; m < 256; ++m) {
    uint8_t c = 0;
    for (int b = 0; b < 8; ++b) c += (uint8_t)((m >> b) & 1);
    t[(size_t)m] = c;
  }
  return t;
}

inline constexpr std::array<uint64_t, 256> COMPACT8_LUT = makeCompact8Lut();
inline constexpr std::array<uint8_t, 256> POPCNT8_LUT = makePopcnt8Lut();

inline uint64_t packLabel64(std::string_view sv) noexcept {
  uint8_t b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const size_t n = std::min<size_t>(sv.size(), 8);
  if (n > 0) std::memcpy(b, sv.data(), n);
  return ((uint64_t)b[0] << 56) | ((uint64_t)b[1] << 48) | ((uint64_t)b[2] << 40) | ((uint64_t)b[3] << 32) |
         ((uint64_t)b[4] << 24) | ((uint64_t)b[5] << 16) | ((uint64_t)b[6] << 8)  | (uint64_t)b[7];
}

// Uninitialized growable byte buffer avoiding redundant zero-fill before full overwrite.
struct RawByteSlab {
  uint8_t* ptr = nullptr;
  size_t sz = 0;
  size_t cap = 0;
  RawByteSlab() = default;
  RawByteSlab(const RawByteSlab&) = delete;
  RawByteSlab& operator=(const RawByteSlab&) = delete;
  RawByteSlab(RawByteSlab&& o) noexcept : ptr(o.ptr), sz(o.sz), cap(o.cap) { o.ptr = nullptr; o.sz = o.cap = 0; }
  RawByteSlab& operator=(RawByteSlab&& o) noexcept {
    if (this != &o) { delete[] ptr; ptr = o.ptr; sz = o.sz; cap = o.cap; o.ptr = nullptr; o.sz = o.cap = 0; }
    return *this;
  }
  ~RawByteSlab() { delete[] ptr; }
  void reserve(size_t need) {
    if (need <= cap) return;
    size_t ncap = need;
    if (cap != 0) {
      ncap = cap;
      while (ncap < need && ncap <= (SIZE_MAX >> 1)) ncap <<= 1;
      if (ncap < need) ncap = need;
    }
    uint8_t* nptr = new uint8_t[ncap];
    if (sz > 0) std::memcpy(nptr, ptr, sz);
    delete[] ptr;
    ptr = nptr;
    cap = ncap;
  }
  void ensureExtra(size_t extra) {
    if (extra > SIZE_MAX - sz) throw std::bad_alloc();
    if (sz + extra > cap) reserve(sz + extra);
  }
  uint8_t* data() noexcept { return ptr; }
  const uint8_t* data() const noexcept { return ptr; }
  size_t size() const noexcept { return sz; }
  void setSize(size_t n) noexcept { sz = n; }
};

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

__attribute__((target("avx2")))
inline bool allGapCodes21Avx2(const uint8_t* p, size_t n) noexcept {
  const __m256i v21 = _mm256_set1_epi8(21);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(p + i)), v21)) != -1) return false;
  }
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x1515151515151515ULL) return false;
  }
  for (; i < n; ++i) if (p[i] != 21) return false;
  return true;
}
#endif

inline int countEqualBytes(const uint8_t* a, const uint8_t* b, size_t n, bool useAvx2) {
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && n >= 32) return countEqualBytesAvx2(a, b, n);
#else
  (void)useAvx2;
#endif
  int eq = 0;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t wa, wb;
    std::memcpy(&wa, a + i, 8);
    std::memcpy(&wb, b + i, 8);
    const uint64_t d = wa ^ wb;
    const uint64_t eqBits = ~(((d & 0x7f7f7f7f7f7f7f7fULL) + 0x7f7f7f7f7f7f7f7fULL) | d) & 0x8080808080808080ULL;
    eq += (int)(((eqBits >> 7) * 0x0101010101010101ULL) >> 56);
  }
  for (; i < n; ++i) eq += (a[i] == b[i]);
  return eq;
}

inline bool allGapCodes21(const uint8_t* p, size_t n, bool useAvx2) noexcept {
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && n >= 32) return allGapCodes21Avx2(p, n);
#else
  (void)useAvx2;
#endif
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w != 0x1515151515151515ULL) return false;
  }
  for (; i < n; ++i) if (p[i] != 21) return false;
  return true;
}

inline std::string_view labelOfView(std::string_view header, bool wantTaxid) noexcept {
  const size_t n = header.size();
  // Minimum valid header: "UniRef100_ TaxID=0 RepID=A_B" (28 bytes).
  if (n < 28 || std::memcmp(header.data(), "UniRef100_", 10) != 0) return {};
  const char* const p = header.data();
  // Tail-first scan: RepID=<id>_<MNEMONIC> cannot contain spaces/tabs so it must be the last space-delimited token.
  size_t pos = n;
  size_t under = std::string_view::npos;
  while (pos > 10) {
    const char ch = p[pos - 1];
    if (ch == ' ') break;
    if (ch == '\t') return {};
    if (ch == '_' && under == std::string_view::npos) under = pos - 1;
    --pos;
  }
  if (pos <= 10 || n - pos < 8 || std::memcmp(p + pos, "RepID=", 6) != 0) return {};
  const size_t rep = pos - 1;       // index of " RepID="
  const size_t idStart = pos + 6;   // start of id after "RepID="
  if (under == std::string_view::npos || under <= idStart) return {};
  const size_t mnStart = under + 1;
  const size_t mnLen = n - mnStart;
  if (mnLen == 0 || mnLen > 5) return {};
  for (size_t k = mnStart; k < n; ++k) {
    const unsigned char c = (unsigned char)p[k];
    if (!((unsigned)(c - 'A') < 26u || (unsigned)(c - 'a') < 26u || (unsigned)(c - '0') < 10u)) return {};
  }
  // Locate the FIRST " TaxID=" starting at offset 10, strictly before `rep`.
  size_t searchPos = 11;
  size_t tax = std::string_view::npos;
  while (searchPos + 6 < rep) {
    const void* hit = std::memchr(p + searchPos, 'T', rep - searchPos);
    if (!hit) return {};
    const size_t t = (size_t)((const char*)hit - p);
    if (p[t - 1] == ' ' && t + 6 < rep && std::memcmp(p + t, "TaxID=", 6) == 0) {
      tax = t - 1;
      break;
    }
    searchPos = t + 1;
  }
  if (tax == std::string_view::npos) return {};
  size_t end = tax + 7;
  while (end < n && p[end] >= '0' && p[end] <= '9') ++end;
  if (end == tax + 7 || (end < n && p[end] != ' ') || rep < end) return {};
  return wantTaxid ? std::string_view(p + tax + 7, end - tax - 7)
                   : std::string_view(p + mnStart, mnLen);
}

struct CompactRow {
  const char* hdrPtr = nullptr;
  const uint8_t* codePtr = nullptr;
  uint64_t codeHash = 0;
  size_t textOff = 0;
  uint32_t hdrLen = 0;
  uint32_t textLen = 0;
  int32_t arenaChunk = -1;  // -1 => directly in a3ms[c], >= 0 => multi-line chunk arena
};

// Exact step-1 aligned-sequence deduplicator with zero aligned-pool copy for non-alias rows:
// on the 22 non-alias characters, HHblits codes are a bijection with aligned characters, so kept
// non-alias rows compare directly against flat `codes`. Rows containing any alias character
// ('B','Z','U','J','O') store their exact aligned bytes in `aliasPool`.
#if LF_PAIRING_X86_AVX2
__attribute__((target("avx2")))
inline bool decodeCodesOnlyAvx2(const char* src, size_t len, size_t maxOut, uint8_t* cDst, size_t& outLen) noexcept {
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
  const __m256i vLoa = _mm256_set1_epi8('a' - 1);
  const __m256i vHiz = _mm256_set1_epi8('z' + 1);
  const __m256i vDash = _mm256_set1_epi8('-');
  const __m256i vDot = _mm256_set1_epi8('.');
  const __m256i vGap = _mm256_set1_epi8(21);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);

  size_t i = 0;
  size_t out = 0;
  while (i + 32 <= len && out + 32 <= maxOut) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m256i isUp = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isDash = _mm256_cmpeq_epi8(v, vDash);
    const __m256i isAligned = _mm256_or_si256(isUp, isDash);
    const uint32_t aMask = (uint32_t)_mm256_movemask_epi8(isAligned);

    const __m256i idx = _mm256_sub_epi8(v, vA);
    const __m256i isHi = _mm256_cmpgt_epi8(idx, v15);
    const __m256i loRes = _mm256_shuffle_epi8(vLutLo, idx);
    const __m256i hiRes = _mm256_shuffle_epi8(vLutHi, _mm256_sub_epi8(idx, v16));
    const __m256i res = _mm256_blendv_epi8(_mm256_blendv_epi8(loRes, hiRes, isHi), vGap, isDash);

    if (aMask == 0xFFFFFFFFu) {
      // Any aliased letter (B/J/O/U/Z) produces -1 (sign bit set) -> fall back cleanly to dual-buffer decoder.
      if (_mm256_movemask_epi8(res) != 0) return false;
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(cDst + out), res);
      out += 32;
      i += 32;
      continue;
    }

    const __m256i isLower = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLoa), _mm256_cmpgt_epi8(vHiz, v));
    const __m256i isValid = _mm256_or_si256(_mm256_or_si256(isAligned, isLower), _mm256_cmpeq_epi8(v, vDot));
    if (_mm256_movemask_epi8(isValid) != -1) return false;
    // Check alias sign bit only on aligned lanes (non-aligned lanes are discarded by COMPACT8_LUT).
    if (_mm256_movemask_epi8(_mm256_and_si256(res, isAligned)) != 0) return false;

    if (aMask != 0u) {
      const __m128i lo128 = _mm256_castsi256_si128(res);
      const __m128i hi128 = _mm256_extracti128_si256(res, 1);
      const uint8_t m0 = (uint8_t)(aMask & 0xFFu);
      const uint8_t m1 = (uint8_t)((aMask >> 8) & 0xFFu);
      const uint8_t m2 = (uint8_t)((aMask >> 16) & 0xFFu);
      const uint8_t m3 = (uint8_t)((aMask >> 24) & 0xFFu);
      uint8_t* dst = cDst + out;
      // All four 8-byte stores stay strictly inside [cDst + out, cDst + out + 32) <= cDst + maxOut.
      _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(lo128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m0])));
      dst += POPCNT8_LUT[m0];
      _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(lo128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m1])));
      dst += POPCNT8_LUT[m1];
      _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(hi128, _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m2])));
      dst += POPCNT8_LUT[m2];
      _mm_storel_epi64((__m128i*)dst, _mm_shuffle_epi8(_mm_srli_si128(hi128, 8), _mm_loadl_epi64((const __m128i*)&COMPACT8_LUT[m3])));
      dst += POPCNT8_LUT[m3];
      out = (size_t)(dst - cDst);
    }
    i += 32;
  }
  const int8_t* lut = PARSE_LUT.data();
  for (; i < len; ++i) {
    const int8_t v = lut[(unsigned char)src[i]];
    if (v == -2) continue;
    if ((unsigned)v >= 32u || out >= maxOut) return false;
    cDst[out++] = (uint8_t)v;
  }
  outLen = out;
  return true;
}
#endif

// Insertion-tolerant code-only fast decoder for non-alias rows (returns false on alias/invalid/overflow -> exact fallback).
inline bool decodeCodesOnlyFast(const char* src, size_t len, size_t maxOut, uint8_t* cDst, size_t& outLen, bool useAvx2) noexcept {
#if LF_PAIRING_X86_AVX2
  if (useAvx2 && len >= 32 && maxOut >= 32) {
    return decodeCodesOnlyAvx2(src, len, maxOut, cDst, outLen);
  }
#else
  (void)useAvx2;
#endif
  const int8_t* lut = PARSE_LUT.data();
  size_t i = 0, out = 0;
  while (i + 4 <= len && out + 4 <= maxOut) {
    const int8_t v0 = lut[(unsigned char)src[i + 0]];
    const int8_t v1 = lut[(unsigned char)src[i + 1]];
    const int8_t v2 = lut[(unsigned char)src[i + 2]];
    const int8_t v3 = lut[(unsigned char)src[i + 3]];
    if (((v0 | v1 | v2 | v3) & ~31) == 0) {
      cDst[out + 0] = (uint8_t)v0;
      cDst[out + 1] = (uint8_t)v1;
      cDst[out + 2] = (uint8_t)v2;
      cDst[out + 3] = (uint8_t)v3;
      out += 4;
      i += 4;
      continue;
    }
    for (int k = 0; k < 4; ++k) {
      const int8_t v = lut[(unsigned char)src[i++]];
      if (v == -2) continue;
      if ((unsigned)v >= 32u || out >= maxOut) return false;
      cDst[out++] = (uint8_t)v;
    }
  }
  for (; i < len; ++i) {
    const int8_t v = lut[(unsigned char)src[i]];
    if (v == -2) continue;
    if ((unsigned)v >= 32u || out >= maxOut) return false;
    cDst[out++] = (uint8_t)v;
  }
  outLen = out;
  return true;
}

inline size_t pairingMaxThreads() noexcept {
  static const size_t cached = []() -> size_t {
    size_t n = 0;
#if defined(__linux__) && !defined(__CUDACC__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
      const int avail = CPU_COUNT(&set);
      if (avail > 0) n = (size_t)avail;
    }
#endif
    if (n == 0) {
      const unsigned hw = std::thread::hardware_concurrency();
      n = hw > 0 ? (size_t)hw : 1;
    }
    return std::min<size_t>(n, 16);
  }();
  return cached;
}

// Exception-safe parallel loop helper: delegates to lf::detail::parallelFor's persistent pool when msa.h is present
// (zero per-call thread spawns), and respects CPU affinity (sched_getaffinity) in standalone builds.
template <class Fn>
inline void pairingParallelFor(size_t total, size_t grain, Fn&& fn) {
  if (total == 0) return;
  if (grain == 0) grain = 1;
#if defined(LF_HAS_PARALLEL_FOR)
  if (total <= grain) {
    fn(size_t(0), total);
    return;
  }
  std::atomic<size_t> next{0};
  std::mutex errMu;
  std::exception_ptr err;
  const size_t chunks = 1 + (total - 1) / grain;
  lf::detail::parallelFor(chunks, 1, [&](size_t, size_t, size_t) {
    try {
      while (true) {
        const size_t lo = next.fetch_add(grain, std::memory_order_relaxed);
        if (lo >= total) break;
        fn(lo, std::min(total, lo + grain));
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(errMu);
      if (!err) err = std::current_exception();
    }
  });
  if (err) std::rethrow_exception(err);
#else
  const size_t maxW = pairingMaxThreads();
  const size_t chunks = 1 + (total - 1) / grain;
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
#endif
}

struct BijectiveAlignedSet {
  struct Slot {
    uint64_t hash = 0;
    uint32_t ref = 0;    // row index into rows (if !hasAlias), or index into aliasOffsets (if hasAlias)
    uint8_t hasAlias = 0;
  };
  std::vector<Slot> slots;
  std::vector<char> aliasPool;
  std::vector<size_t> aliasOffsets;
  size_t count = 0;
  size_t mask = 0;

  void init(size_t estEntries) {
    size_t cap = 64;
    const size_t need = estEntries > (SIZE_MAX >> 2) ? (estEntries + 1) : (estEntries * 2);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    count = 0;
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

  void prefetchSlot(uint64_t h) const noexcept {
    prefetchWrite(&slots[(size_t)h & mask]);
  }

  // Checks membership using exact bijective code hash (if !hasAlias) or exact aligned hash (if hasAlias) + exact byte compare.
  // Returns slot index in `slots` if absent (caller must insert after validating), or SIZE_MAX if duplicate.
  size_t findOrPrepare(uint64_t h, const char* alignedData, const uint8_t* codeData, size_t len,
                       uint8_t hasAlias, bool hasInvalid, const std::vector<CompactRow>& rows, size_t width) {
    if ((count + 1) * 2 > slots.size()) rehash();
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h && slots[idx].hasAlias == hasAlias && !hasInvalid && len == width) {
        if (!hasAlias) {
          if (len == 0 || std::memcmp(rows[slots[idx].ref].codePtr, codeData, len) == 0) {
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

struct PackedLabelTable {
  struct Slot {
    uint64_t key = 0;  // 0 = empty (valid labels are non-empty ASCII alphanumeric, so key != 0)
    uint32_t id = UINT32_MAX;
  };
  std::vector<Slot> slots;
  std::vector<uint64_t> keys;
  size_t mask = 0;

  explicit PackedLabelTable(size_t initCap = 1024) {
    size_t cap = 64;
    while (cap < initCap && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
    keys.reserve(cap / 2);
  }

  void rehash() {
    size_t newCap = slots.size() * 2;
    size_t newMask = newCap - 1;
    std::vector<Slot> next(newCap);
    for (const auto& s : slots) {
      if (!s.key) continue;
      size_t idx = (size_t)mix64(s.key) & newMask;
      while (next[idx].key) idx = (idx + 1) & newMask;
      next[idx] = s;
    }
    slots.swap(next);
    mask = newMask;
  }

  uint32_t intern(uint64_t key) {
    if ((keys.size() + 1) * 2 > slots.size()) rehash();
    size_t idx = (size_t)mix64(key) & mask;
    while (slots[idx].key) {
      if (slots[idx].key == key) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    const uint32_t id = (uint32_t)keys.size();
    keys.push_back(key);
    slots[idx] = {key, id};
    return id;
  }

  uint32_t find(uint64_t key) const noexcept {
    size_t idx = (size_t)mix64(key) & mask;
    while (slots[idx].key) {
      if (slots[idx].key == key) return slots[idx].id;
      idx = (idx + 1) & mask;
    }
    return UINT32_MAX;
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
    const uint8_t* ptr = nullptr;
  };
  size_t width = 0;
  std::vector<Slot> slots;
  size_t mask = 0;

  void init(size_t w, size_t maxEntries) {
    width = w;
    size_t cap = 64;
    const size_t need = maxEntries > (SIZE_MAX >> 2) ? (maxEntries + 1) : (maxEntries * 2 + 1);
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
  }

  void insertPtrWithHash(const uint8_t* ptr, uint64_t h) {
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h &&
          (width == 0 || std::memcmp(slots[idx].ptr, ptr, width) == 0)) {
        return;
      }
      idx = (idx + 1) & mask;
    }
    slots[idx] = {h, ptr};
  }

  bool containsWithHash(const uint8_t* ptr, uint64_t h) const noexcept {
    size_t idx = (size_t)h & mask;
    while (slots[idx].hash) {
      if (slots[idx].hash == h &&
          (width == 0 || std::memcmp(slots[idx].ptr, ptr, width) == 0)) {
        return true;
      }
      idx = (idx + 1) & mask;
    }
    return false;
  }

  void insertPtr(const uint8_t* ptr) { insertPtrWithHash(ptr, hashBytes(ptr, width)); }
  bool contains(const uint8_t* ptr) const { return containsWithHash(ptr, hashBytes(ptr, width)); }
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

  struct ChunkRec {
    const char* hdrPtr = nullptr;
    const char* labelPtr = nullptr;
    uint64_t hash = 0;
    uint64_t labelKey = 0;
    size_t textOff = 0;
    size_t codeOff = 0;
    size_t aliasOff = 0;
    uint32_t hdrLen = 0;
    uint32_t textLen = 0;
    uint32_t labelLen = 0;
    uint8_t flags = 0;  // bit 0 = multiLine, bit 1 = hasAlias, bit 2 = longLabel (>8 bytes)
  };
  struct ChainChunk {
    size_t chain = 0;
    size_t start = 0;
    size_t end = 0;
    detail::RawByteSlab codeSlab;
    std::string multiArena;
    std::vector<char> aliasArena;
    std::vector<ChunkRec> recs;
    bool hasError = false;
    bool hasLongLabel = false;
  };
  struct RawOcc {
    uint64_t labelKey = 0;
    const char* labelPtr = nullptr;
    uint32_t labelLen = 0;
    int row = 0;
  };

  std::vector<std::vector<detail::CompactRow>> rows(chains);
  std::vector<std::string> seqTextArenas(chains);
  std::vector<detail::RawByteSlab> seqCodeSlabs(chains);
  std::vector<std::vector<ChainChunk>> chainChunks(chains);
  std::vector<std::string> queryAligned(chains);
  std::vector<size_t> widths(chains, 0);
  std::vector<std::vector<RawOcc>> rawOcc(chains);
  std::vector<uint8_t> chainLongLabel(chains, 0);
  std::vector<uint8_t> chainHasAlias(chains, 0);

  // step 1: exact sequential chain parser (used for small inputs, zero-width queries, or error-precedence fallback)
  auto parseChainExact = [&](size_t c) {
    rows[c].clear();
    seqTextArenas[c].clear();
    seqCodeSlabs[c] = detail::RawByteSlab{};
    chainChunks[c].clear();
    rawOcc[c].clear();
    chainLongLabel[c] = 0;
    chainHasAlias[c] = 0;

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
    // Keep code pointers stable across slab growth by storing code offsets first, then resolving pointers.
    std::vector<size_t> codeOffs;
    codeOffs.reserve(std::max<size_t>(16, total / 384));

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

      const bool isFirst = rows[c].empty();
      size_t alignedLen = 0;
      uint8_t hasAlias = 0;
      bool hasInvalid = false;
      bool usedCodeOnly = false;

      if (!isFirst && widths[c] > 0) {
        if (codeBuf.size() < widths[c]) codeBuf.resize(widths[c]);
        if (detail::decodeCodesOnlyFast(txtPtr, txtLen, widths[c], codeBuf.data(), alignedLen, useAvx2) &&
            alignedLen == widths[c]) {
          usedCodeOnly = true;
        }
      }
      if (!usedCodeOnly) {
        if (alignedBuf.size() < txtLen) {
          alignedBuf.resize(txtLen);
          codeBuf.resize(txtLen);
        }
        char* aDst = alignedBuf.data();
        uint8_t* cDst = codeBuf.data();
        int8_t flags = 0;
        const int8_t* lut = detail::PARSE_LUT.data();
        for (uint32_t i = 0; i < txtLen; ++i) {
          const char ch = txtPtr[i];
          const int8_t v = lut[(unsigned char)ch];
          if (v == -2) continue;
          *aDst++ = ch;
          *cDst++ = (uint8_t)(v & 31);
          flags |= v;
        }
        alignedLen = (size_t)(aDst - alignedBuf.data());
        hasAlias = (flags & 32) ? 1 : 0;
        hasInvalid = (flags < 0);
      }

      // Sync pointers before lookup if seqCodeSlabs grew on previous rows.
      const uint64_t h = hasAlias ? detail::hashBytes(alignedBuf.data(), alignedLen)
                                  : detail::hashBytes(codeBuf.data(), alignedLen);
      const size_t slotIdx = seen.findOrPrepare(h, alignedBuf.data(), codeBuf.data(), alignedLen,
                                                hasAlias, hasInvalid, rows[c], widths[c]);
      if (slotIdx == SIZE_MAX) return;

      if (isFirst) {
        widths[c] = alignedLen;
        queryAligned[c].assign(alignedBuf.data(), alignedLen);
        if (alignedLen > 0) {
          const size_t estRows = std::max<size_t>(16, total / (alignedLen + 32));
          seqCodeSlabs[c].reserve(estRows * alignedLen);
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
      const size_t oldCodeSize = seqCodeSlabs[c].size();
      const uint8_t* oldBase = seqCodeSlabs[c].data();
      seqCodeSlabs[c].ensureExtra(alignedLen);
      if (seqCodeSlabs[c].data() != oldBase && !rows[c].empty()) {
        uint8_t* newBase = seqCodeSlabs[c].data();
        for (size_t r = 0; r < rows[c].size(); ++r) rows[c][r].codePtr = newBase + codeOffs[r];
      }
      if (alignedLen) std::memcpy(seqCodeSlabs[c].data() + oldCodeSize, codeBuf.data(), alignedLen);
      seqCodeSlabs[c].setSize(oldCodeSize + alignedLen);
      codeOffs.push_back(oldCodeSize);

      detail::CompactRow cr;
      cr.hdrPtr = curHdrPtr;
      cr.hdrLen = curHdrLen;
      cr.codePtr = seqCodeSlabs[c].data() + oldCodeSize;
      cr.codeHash = hasAlias ? detail::hashBytes(cr.codePtr, alignedLen) : h;
      if (hasAlias) chainHasAlias[c] = 1;
      if (isMulti) {
        cr.arenaChunk = -2;
        cr.textOff = seqTextArenas[c].size();
        cr.textLen = txtLen;
        seqTextArenas[c].append(txtPtr, txtLen);
      } else {
        cr.arenaChunk = -1;
        cr.textOff = curTextOff;
        cr.textLen = txtLen;
      }
      rows[c].push_back(cr);
      seen.commit(slotIdx, h, rowIdx, alignedBuf.data(), alignedLen, hasAlias);

      if (rowIdx > 0) {
        const std::string_view label = detail::labelOfView({curHdrPtr, curHdrLen}, wantTaxid);
        if (!label.empty()) {
          if (label.size() > 8) chainLongLabel[c] = 1;
          rawOcc[c].push_back({detail::packLabel64(label), label.data(), (uint32_t)label.size(), (int)rowIdx});
        }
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
#if defined(LF_HAS_PARALLEL_FOR)
  const size_t maxW = lf::detail::maxParallelThreads();
#else
  const size_t maxW = detail::pairingMaxThreads();
#endif
  if (totalInputBytes >= 131072 && maxW > 1) {
    // Flattened record-parallel Step 1: parse row 0 of each chain first, then split ALL chains' remaining records
    // across all cores into zero-copy code slabs (zero nested parallelFor, exact sequential fallback on any error).
    std::vector<uint8_t> useSeqFallback(chains, 0);
    std::vector<uint8_t> row0HasAlias(chains, 0);
    std::vector<uint64_t> row0Hash(chains, 0);
    std::vector<detail::CompactRow> row0Rec(chains);

    const size_t targetTotalChunks = std::min<size_t>(32, std::max<size_t>(chains, maxW * 2));
    struct ChunkRef { size_t c, k; };
    std::vector<ChunkRef> allChunkRefs;
    allChunkRefs.reserve(targetTotalChunks + chains);

    for (size_t c = 0; c < chains; ++c) {
      const std::string& a3m = a3ms[c];
      const char* base = a3m.data();
      const size_t total = a3m.size();
      size_t at = 0;
      bool found0 = false;
      const char* hdr0Ptr = nullptr;
      uint32_t hdr0Len = 0;
      size_t text0Off = 0;
      uint32_t text0Len = 0;
      uint8_t pieces0 = 0;
      std::string multi0;
      size_t row0End = total;
      bool earlyErr = false;

      while (at < total) {
        const char* nl = (const char*)std::memchr(base + at, '\n', total - at);
        size_t end = nl ? (size_t)(nl - base) : total;
        size_t start = at;
        const size_t nextAt = end + 1;
        while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
        while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
        if (start == end || base[start] == '#') { at = nextAt; continue; }
        if (base[start] == '>') {
          if (found0) { row0End = at; break; }
          found0 = true;
          hdr0Ptr = base + start + 1;
          hdr0Len = (uint32_t)(end - start - 1);
          at = nextAt;
          continue;
        }
        if (!found0) { earlyErr = true; break; }
        const uint32_t lineLen = (uint32_t)(end - start);
        if (pieces0 == 0) { text0Off = start; text0Len = lineLen; pieces0 = 1; }
        else {
          if (pieces0 == 1) { multi0.assign(base + text0Off, text0Len); pieces0 = 2; }
          multi0.append(base + start, lineLen);
        }
        at = nextAt;
      }
      if (earlyErr || !found0) { useSeqFallback[c] = 1; continue; }
      const bool isMulti0 = pieces0 > 1;
      const char* txt0 = isMulti0 ? multi0.data() : (pieces0 == 1 ? base + text0Off : nullptr);
      const uint32_t tlen0 = isMulti0 ? (uint32_t)multi0.size() : (pieces0 == 1 ? text0Len : 0);
      std::string al0;
      al0.reserve(tlen0);
      seqCodeSlabs[c].reserve(tlen0);
      uint8_t* c0Dst = seqCodeSlabs[c].data();
      int8_t flags0 = 0;
      const int8_t* lut = detail::PARSE_LUT.data();
      for (uint32_t i = 0; i < tlen0; ++i) {
        const char ch = txt0[i];
        const int8_t v = lut[(unsigned char)ch];
        if (v == -2) continue;
        al0.push_back(ch);
        c0Dst[al0.size() - 1] = (uint8_t)(v & 31);
        flags0 |= v;
      }
      if (flags0 < 0 || al0.empty()) { useSeqFallback[c] = 1; continue; }
      seqCodeSlabs[c].setSize(al0.size());
      widths[c] = al0.size();
      queryAligned[c] = std::move(al0);
      row0HasAlias[c] = (flags0 & 32) ? 1 : 0;
      row0Hash[c] = row0HasAlias[c] ? detail::hashBytes(queryAligned[c].data(), widths[c])
                                    : detail::hashBytes(seqCodeSlabs[c].data(), widths[c]);
      detail::CompactRow cr0;
      cr0.hdrPtr = hdr0Ptr;
      cr0.hdrLen = hdr0Len;
      cr0.codePtr = seqCodeSlabs[c].data();
      cr0.codeHash = row0HasAlias[c] ? detail::hashBytes(cr0.codePtr, widths[c]) : row0Hash[c];
      if (isMulti0) {
        cr0.arenaChunk = -2;
        cr0.textOff = seqTextArenas[c].size();
        cr0.textLen = tlen0;
        seqTextArenas[c].append(txt0, tlen0);
      } else {
        cr0.arenaChunk = -1;
        cr0.textOff = text0Off;
        cr0.textLen = tlen0;
      }
      row0Rec[c] = cr0;

      if (row0End < total) {
        const size_t rem = total - row0End;
        size_t nCh = std::max<size_t>(1, (targetTotalChunks * rem + totalInputBytes - 1) / totalInputBytes);
        nCh = std::min<size_t>(nCh, std::max<size_t>(1, rem / 65536));
        std::vector<size_t> splits;
        splits.reserve(nCh + 1);
        splits.push_back(row0End);
        for (size_t k = 1; k < nCh; ++k) {
          const size_t target = row0End + (rem * k) / nCh;
          if (target <= splits.back()) continue;
          const char* nl = (const char*)std::memchr(base + target, '\n', total - target);
          if (!nl) break;
          size_t p = (size_t)(nl - base) + 1;
          while (p < total) {
            const char* nl2 = (const char*)std::memchr(base + p, '\n', total - p);
            const size_t le = nl2 ? (size_t)(nl2 - base) : total;
            size_t s = p, e = le;
            while (e > s && (base[e - 1] == '\r' || base[e - 1] == ' ' || base[e - 1] == '\t')) --e;
            while (s < e && (base[s] == ' ' || base[s] == '\t')) ++s;
            if (s < e && base[s] == '>') {
              if (p > splits.back()) splits.push_back(p);
              break;
            }
            p = nl2 ? le + 1 : total;
          }
        }
        splits.push_back(total);
        const size_t actual = splits.size() - 1;
        chainChunks[c].resize(actual);
        for (size_t k = 0; k < actual; ++k) {
          chainChunks[c][k].chain = c;
          chainChunks[c][k].start = splits[k];
          chainChunks[c][k].end = splits[k + 1];
          allChunkRefs.push_back({c, k});
        }
      }
    }

    // Flattened parallel decode + hash + label extraction across all chunks of all chains.
    if (!allChunkRefs.empty()) {
      detail::pairingParallelFor(allChunkRefs.size(), 1, [&](size_t lo, size_t hi) {
        std::string alignedBuf;
        std::vector<uint8_t> codeTmp;
        std::string multiBuf;
        const int8_t* lut = detail::PARSE_LUT.data();
        for (size_t j = lo; j < hi; ++j) {
          ChainChunk& ch = chainChunks[allChunkRefs[j].c][allChunkRefs[j].k];
          const size_t c = ch.chain;
          const size_t width = widths[c];
          const char* base = a3ms[c].data();
          const size_t cStart = ch.start, cEnd = ch.end;
          const size_t estRows = (cEnd - cStart) / std::max<size_t>(64, width + 48) + 8;
          ch.recs.reserve(estRows);
          ch.codeSlab.reserve(estRows * width + 64);

          bool hasRow = false;
          const char* curHdrPtr = nullptr;
          uint32_t curHdrLen = 0;
          size_t curTextOff = 0;
          uint32_t curTextLen = 0;
          uint8_t curTextPieces = 0;

          auto flushRec = [&]() -> bool {
            if (!hasRow) return true;
            const char* txtPtr = nullptr;
            uint32_t txtLen = 0;
            const bool isMulti = curTextPieces > 1;
            if (isMulti) {
              txtPtr = multiBuf.data();
              txtLen = (uint32_t)multiBuf.size();
            } else if (curTextPieces == 1) {
              txtPtr = base + curTextOff;
              txtLen = curTextLen;
            }
            const size_t codeOff = ch.codeSlab.size();
            ch.codeSlab.ensureExtra(width);
            uint8_t* cDst = ch.codeSlab.data() + codeOff;
            size_t alignedLen = 0;
            uint8_t recFlags = isMulti ? 1u : 0u;
            uint64_t h = 0;
            size_t aliasOff = 0;
            if (detail::decodeCodesOnlyFast(txtPtr, txtLen, width, cDst, alignedLen, useAvx2) && alignedLen == width) {
              h = detail::hashBytes(cDst, width);
            } else {
              if (alignedBuf.size() < txtLen) {
                alignedBuf.resize(txtLen);
                codeTmp.resize(txtLen);
              }
              char* aDst = alignedBuf.data();
              uint8_t* ctDst = codeTmp.data();
              int8_t flags = 0;
              for (uint32_t i = 0; i < txtLen; ++i) {
                const char cc = txtPtr[i];
                const int8_t v = lut[(unsigned char)cc];
                if (v == -2) continue;
                *aDst++ = cc;
                *ctDst++ = (uint8_t)(v & 31);
                flags |= v;
              }
              alignedLen = (size_t)(aDst - alignedBuf.data());
              if (alignedLen != width || flags < 0) return false;
              std::memcpy(cDst, codeTmp.data(), width);
              if (flags & 32) {
                recFlags |= 2u;
                aliasOff = ch.aliasArena.size();
                ch.aliasArena.insert(ch.aliasArena.end(), alignedBuf.data(), alignedBuf.data() + width);
                h = detail::hashBytes(alignedBuf.data(), width);
              } else {
                h = detail::hashBytes(cDst, width);
              }
            }
            ch.codeSlab.setSize(codeOff + width);

            size_t finalTextOff = curTextOff;
            if (isMulti) {
              finalTextOff = ch.multiArena.size();
              ch.multiArena.append(txtPtr, txtLen);
            }
            const std::string_view label = detail::labelOfView({curHdrPtr, curHdrLen}, wantTaxid);
            uint64_t lKey = 0;
            if (!label.empty()) {
              lKey = detail::packLabel64(label);
              if (label.size() > 8) {
                recFlags |= 4u;
                ch.hasLongLabel = true;
              }
            }
            ch.recs.push_back(ChunkRec{curHdrPtr, label.data(), h, lKey, finalTextOff, codeOff, aliasOff,
                                       curHdrLen, txtLen, (uint32_t)label.size(), recFlags});
            return true;
          };

          size_t at = cStart;
          while (at < cEnd) {
            const char* nl = (const char*)std::memchr(base + at, '\n', cEnd - at);
            size_t end = nl ? (size_t)(nl - base) : cEnd;
            size_t start = at;
            at = end + 1;
            while (end > start && (base[end - 1] == '\r' || base[end - 1] == ' ' || base[end - 1] == '\t')) --end;
            while (start < end && (base[start] == ' ' || base[start] == '\t')) ++start;
            if (start == end || base[start] == '#') continue;
            if (base[start] == '>') {
              if (!flushRec()) { ch.hasError = true; break; }
              hasRow = true;
              curHdrPtr = base + start + 1;
              curHdrLen = (uint32_t)(end - start - 1);
              curTextOff = 0;
              curTextLen = 0;
              curTextPieces = 0;
              multiBuf.clear();
              continue;
            }
            if (!hasRow) { ch.hasError = true; break; }
            const uint32_t lineLen = (uint32_t)(end - start);
            if (curTextPieces == 0) {
              curTextOff = start;
              curTextLen = lineLen;
              curTextPieces = 1;
            } else {
              if (curTextPieces == 1) {
                multiBuf.assign(base + curTextOff, curTextLen);
                curTextPieces = 2;
              }
              multiBuf.append(base + start, lineLen);
            }
          }
          if (!ch.hasError && !flushRec()) ch.hasError = true;
        }
      });
    }

    for (size_t c = 0; c < chains; ++c) {
      if (!useSeqFallback[c]) {
        for (const auto& ch : chainChunks[c]) {
          if (ch.hasError) { useSeqFallback[c] = 1; break; }
        }
      }
    }
    // Check sequential fallback chains in ascending chain order so exact exception precedence is preserved.
    for (size_t c = 0; c < chains; ++c) {
      if (useSeqFallback[c]) parseChainExact(c);
    }

    // Parallel per-chain zero-copy prefetched dedup merge for all clean chains.
    auto mergeChain = [&](size_t c) {
      if (useSeqFallback[c]) return;
      const size_t width = widths[c];
      size_t totalRecs = 1;
      for (const auto& ch : chainChunks[c]) {
        totalRecs += ch.recs.size();
        if (ch.hasLongLabel) chainLongLabel[c] = 1;
      }
      detail::BijectiveAlignedSet seen;
      seen.init(totalRecs);
      rows[c].reserve(totalRecs);
      rawOcc[c].reserve(totalRecs);

      // Insert row 0 first.
      const size_t s0 = seen.findOrPrepare(row0Hash[c], queryAligned[c].data(), row0Rec[c].codePtr,
                                           width, row0HasAlias[c], false, rows[c], width);
      if (row0HasAlias[c]) chainHasAlias[c] = 1;
      rows[c].push_back(row0Rec[c]);
      seen.commit(s0, row0Hash[c], 0u, queryAligned[c].data(), width, row0HasAlias[c]);

      for (size_t k = 0; k < chainChunks[c].size(); ++k) {
        const auto& ch = chainChunks[c][k];
        const uint8_t* slabBase = ch.codeSlab.data();
        const char* aliasBase = ch.aliasArena.data();
        const size_t nRecs = ch.recs.size();
        for (size_t i = 0; i < nRecs; ++i) {
          if (i + 16 < nRecs) seen.prefetchSlot(ch.recs[i + 16].hash);
          const ChunkRec& rec = ch.recs[i];
          const uint8_t hasAlias = (rec.flags & 2u) ? 1u : 0u;
          const uint8_t* cPtr = slabBase + rec.codeOff;
          const char* aPtr = hasAlias ? (aliasBase + rec.aliasOff) : nullptr;
          const size_t slotIdx = seen.findOrPrepare(rec.hash, aPtr, cPtr, width, hasAlias, false, rows[c], width);
          if (slotIdx == SIZE_MAX) continue;
          const uint32_t rowIdx = (uint32_t)rows[c].size();
          if (hasAlias) chainHasAlias[c] = 1;
          detail::CompactRow cr;
          cr.hdrPtr = rec.hdrPtr;
          cr.codePtr = cPtr;
          cr.codeHash = hasAlias ? detail::hashBytes(cPtr, width) : rec.hash;
          cr.textOff = rec.textOff;
          cr.hdrLen = rec.hdrLen;
          cr.textLen = rec.textLen;
          cr.arenaChunk = (rec.flags & 1u) ? (int32_t)k : -1;
          rows[c].push_back(cr);
          seen.commit(slotIdx, rec.hash, rowIdx, aPtr, width, hasAlias);
          if (rec.labelLen > 0) {
            rawOcc[c].push_back({rec.labelKey, rec.labelPtr, rec.labelLen, (int)rowIdx});
          }
        }
        // Release per-chunk temporary vectors no longer needed (codeSlab & multiArena stay alive for pointers).
        std::vector<ChunkRec>().swap(chainChunks[c][k].recs);
        std::vector<char>().swap(chainChunks[c][k].aliasArena);
      }
    };
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) mergeChain(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) parseChainExact(c);
  }

  bool homomer = true;
  for (size_t c = 1; c < chains; ++c) if (queryAligned[c] != queryAligned[0]) homomer = false;
  if (homomer) throw std::runtime_error("--pair-by: every chain is the same sequence, and AlphaFold-Multimer does not pair a homomer");

  // steps 2-3: per label, each chain's rows by descending identity (ties in row order)
  bool anyLongLabel = false;
  for (uint8_t fl : chainLongLabel) if (fl) { anyLongLabel = true; break; }

  struct Occ {
    uint32_t lid;
    int row;
  };
  std::vector<std::vector<Occ>> occ(chains);
  size_t numLabels = 0;
  std::vector<uint32_t> counts;
  std::vector<uint32_t> validLids;

  if (!anyLongLabel) {
    size_t estLabels = 1024;
    for (size_t c = 0; c + 1 < chains; ++c) estLabels += rawOcc[c].size();
    detail::PackedLabelTable labelTable(estLabels);
    for (size_t c = 0; c < chains; ++c) {
      occ[c].reserve(rawOcc[c].size());
      const bool lastChain = (c + 1 == chains);
      for (const auto& ro : rawOcc[c]) {
        const uint32_t lid = lastChain ? labelTable.find(ro.labelKey) : labelTable.intern(ro.labelKey);
        if (lid == UINT32_MAX) continue;
        occ[c].push_back({lid, ro.row});
      }
      std::vector<RawOcc>().swap(rawOcc[c]);
    }
    numLabels = labelTable.keys.size();
    counts.assign(numLabels * chains, 0);
    for (size_t c = 0; c < chains; ++c) {
      for (const auto& o : occ[c]) ++counts[(size_t)o.lid * chains + c];
    }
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
              [&](uint32_t a, uint32_t b) { return labelTable.keys[a] < labelTable.keys[b]; });
  } else {
    detail::LabelTable labelTable(1024);
    for (size_t c = 0; c < chains; ++c) {
      occ[c].reserve(rawOcc[c].size());
      const bool lastChain = (c + 1 == chains);
      for (const auto& ro : rawOcc[c]) {
        const std::string_view sv(ro.labelPtr, ro.labelLen);
        const uint32_t lid = lastChain ? labelTable.find(sv) : labelTable.intern(sv);
        if (lid == UINT32_MAX) continue;
        occ[c].push_back({lid, ro.row});
      }
      std::vector<RawOcc>().swap(rawOcc[c]);
    }
    numLabels = labelTable.views.size();
    counts.assign(numLabels * chains, 0);
    for (size_t c = 0; c < chains; ++c) {
      for (const auto& o : occ[c]) ++counts[(size_t)o.lid * chains + c];
    }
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
  }

  const size_t numValid = validLids.size();
  std::vector<uint32_t> lidToVid(numLabels, UINT32_MAX);
  std::vector<uint32_t> takePerVid(numValid, 600);
  for (size_t vid = 0; vid < numValid; ++vid) {
    const uint32_t lid = validLids[vid];
    lidToVid[lid] = (uint32_t)vid;
    uint32_t tk = 600;
    const uint32_t* rc = counts.data() + (size_t)lid * chains;
    for (size_t c = 0; c < chains; ++c) {
      if (rc[c] > 0 && rc[c] < tk) tk = rc[c];
    }
    takePerVid[vid] = tk;
  }

  std::vector<std::vector<uint32_t>> offsets(chains);
  std::vector<std::vector<int>> csrRows(chains);
  auto buildChainCsr = [&](size_t c) {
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
  };
  if (totalInputBytes >= 131072 && maxW > 1) {
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) buildChainCsr(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) buildChainCsr(c);
  }

  // Flatten all multi-hit (chain, vid) identity scoring & partial_sort tasks across ALL cores.
  struct SortTask { size_t c; size_t vid; };
  std::vector<SortTask> sortTasks;
  size_t totalSortRows = 0;
  for (size_t c = 0; c < chains; ++c) {
    for (size_t vid = 0; vid < numValid; ++vid) {
      const uint32_t len = offsets[c][vid + 1] - offsets[c][vid];
      if (len > 1) {
        sortTasks.push_back({c, vid});
        totalSortRows += len;
      }
    }
  }
  auto runSortTasks = [&](size_t lo, size_t hi) {
    struct ScoredRow {
      int score;
      int row;
    };
    std::vector<ScoredRow> sortBuf;
    auto cmp = [](const ScoredRow& a, const ScoredRow& b) {
      return a.score != b.score ? a.score > b.score : a.row < b.row;
    };
    for (size_t t = lo; t < hi; ++t) {
      const size_t c = sortTasks[t].c;
      const size_t vid = sortTasks[t].vid;
      const uint32_t beg = offsets[c][vid];
      const uint32_t len = offsets[c][vid + 1] - beg;
      const uint32_t tk = std::min(len, takePerVid[vid]);
      const size_t width = widths[c];
      const uint8_t* qCodes = rows[c][0].codePtr;
      sortBuf.resize(len);
      for (uint32_t i = 0; i < len; ++i) {
        const int r = csrRows[c][beg + i];
        const int sc = detail::countEqualBytes(qCodes, rows[c][(size_t)r].codePtr, width, useAvx2);
        sortBuf[i] = {sc, r};
      }
      if (tk < len) std::partial_sort(sortBuf.begin(), sortBuf.begin() + tk, sortBuf.end(), cmp);
      else std::sort(sortBuf.begin(), sortBuf.end(), cmp);
      for (uint32_t i = 0; i < tk; ++i) csrRows[c][beg + i] = sortBuf[i].row;
    }
  };
  if (sortTasks.size() >= 16 && totalSortRows >= 256 && maxW > 1) {
    detail::pairingParallelFor(sortTasks.size(), 16, runSortTasks);
  } else {
    runSortTasks(0, sortTasks.size());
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
    const char* seqArenaBase = seqTextArenas[c].data();
    const size_t nRows = rows[c].size();

    auto rowTextPtr = [&](const detail::CompactRow& cr) -> const char* {
      if (cr.arenaChunk == -1) return a3mBase + cr.textOff;
      if (cr.arenaChunk == -2) return seqArenaBase + cr.textOff;
      return chainChunks[c][(size_t)cr.arenaChunk].multiArena.data() + cr.textOff;
    };

    // Zero-alias bijection bypass: when no row in chain `c` contains an aliased residue (B/Z/U/J/O),
    // HHblits codes are strictly injective on kept step-1 deduplicated rows, so no non-paired row can ever
    // equal a paired row's codes (all-gap paired rows are still checked via `hasAllGapPaired`).
    const bool needCodeSet = chainHasAlias[c] != 0;
    std::vector<uint8_t> isPairedRow(nRows, 0);
    detail::CodeRowSet pairedCodes;
    if (needCodeSet) pairedCodes.init(width, totalPairs);
    bool hasAllGapPaired = false;
    for (size_t p = 0; p < totalPairs; ++p) {
      const int r = uncropped[p * chains + c];
      if (r < 0) {
        hasAllGapPaired = true;
      } else if (!isPairedRow[(size_t)r]) {
        isPairedRow[(size_t)r] = 1;
        if (needCodeSet) pairedCodes.insertPtrWithHash(rows[c][(size_t)r].codePtr, rows[c][(size_t)r].codeHash);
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
        pairedBytes += 1 + rows[c][(size_t)r].hdrLen + 1 + rows[c][(size_t)r].textLen + 1;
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
        const auto& cr = rows[c][(size_t)r];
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
      const uint8_t* ptr = rows[c][r].codePtr;
      if (hasAllGapPaired && detail::allGapCodes21(ptr, width, useAvx2)) continue;
      if (needCodeSet && pairedCodes.containsWithHash(ptr, rows[c][r].codeHash)) continue;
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
  if (totalInputBytes >= 131072 && maxW > 1) {
    detail::pairingParallelFor(chains, 1, [&](size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; ++c) emitChain(c);
    });
  } else {
    for (size_t c = 0; c < chains; ++c) emitChain(c);
  }
  return out;
}

}  // namespace lf::pairing
