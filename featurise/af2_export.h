// af2/export_input.mjs, natively: AlphaFold 2's input for the CUDA port - the page's own features
// (shared/input/a3m-features.js makeA3mFeatures: the deduplicated alignment, a seeded choice of cluster centres and
// extra rows each pass, the masked centres, nearest-centre assignment, cluster profiles; query-only-features.js for
// the residue numbering and chain identity), one set a pass, and the atom37 template slots.
//
//   af2-featurise <out dir> --weights=<checkpoint or export dir> (--job=<AF3 job> | --sequence=A:B)
//                 [--a3m=<one or one a chain> [--paired-a3m=...] | --search] [--recycles=3] [--max-msa=512]
//                 [--max-extra=1024] [--seed=0] [--use-dropout] [--msa-mask=0.15] [--template-pad=zero|gap] [--template=<file>:<chain>[@<chain>][+...][,...]] [--template-search-chains=]
#pragma once
#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef LF_AF2_X86_AVX2
#if defined(__x86_64__) && !defined(__CUDACC__) && ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_AF2_X86_AVX2 1
#else
#define LF_AF2_X86_AVX2 0
#endif
#endif
#if LF_AF2_X86_AVX2
#include <immintrin.h>
#endif

#include "af2_seed.h"
#include "af3_export.h"
#include "checkpoint.h"
#include "weights_dir.h"
#include "jsmath.h"
#include "search.h"
#include "templates.h"

namespace lf {

// generator(seed) / randomGenerator: mulberry32
struct Mulberry {
  uint32_t state;
  explicit Mulberry(uint32_t seed) : state(seed) {}
  double operator()() {
    state += 0x6d2b79f5u;
    uint32_t v = state;
    v = (uint32_t)((int64_t)(int32_t)(v ^ (v >> 15)) * (int64_t)(int32_t)(v | 1u));
    v ^= v + (uint32_t)((int64_t)(int32_t)(v ^ (v >> 7)) * (int64_t)(int32_t)(v | 61u));
    return (double)((v ^ (v >> 14))) / 4294967296.0;
  }
};

struct Af2Pass {
  int centres = 0, extras = 0;      // msaSequences, extraSequences
  std::vector<float> msaFeat, msaMask, extraMsa, extraHasDeletion, extraDeletionValue, extraMsaMask;
};
struct Af2Features {
  int length = 0;
  std::vector<int> aatype, residueIndex, asymId, entityId, symId;
  std::vector<float> seqMask;
  bool chainAware = false;
  std::vector<Af2Pass> passes;
};

struct Af2Options {
  bool chainAware = false;
  std::vector<int> chainLengths;
  std::vector<std::string> chainSequences;
  int recycles = 3, maxMsa = 508, maxExtra = 1024;
  double seed = 0;
  double maskFraction = 0.15;         // AF2's masked_msa replace fraction (a3m-features.js: maskFraction)
  bool multimerClustering = false;    // AF-Multimer's cluster profile: tied rows split, the centre weighed 1/L
};

namespace af2_detail {

inline uint64_t hashSeq(const char* data, size_t len) {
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

#if LF_AF2_X86_AVX2
inline bool af2HasAvx2() {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2")))
inline int hsumAvx2(__m256i acc, __m256i vZero) {
  __m256i s = _mm256_sad_epu8(acc, vZero);
  __m128i lo = _mm256_castsi256_si128(s);
  __m128i hi = _mm256_extracti128_si256(s, 1);
  __m128i sum2 = _mm_add_epi64(lo, hi);
  __m128i hi64 = _mm_unpackhi_epi64(sum2, sum2);
  return (int)_mm_cvtsi128_si64(_mm_add_epi64(sum2, hi64));
}

__attribute__((target("avx2")))
inline void score2x4Avx2(const uint8_t* r0, const uint8_t* r1,
                         const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, const uint8_t* c3,
                         int stride, int out0[4], int out1[4]) {
  const __m256i vZero = _mm256_setzero_si256();
  int t00 = 0, t01 = 0, t02 = 0, t03 = 0;
  int t10 = 0, t11 = 0, t12 = 0, t13 = 0;
  int off = 0;
  while (off < stride) {
    int end = off + 255 * 32;
    if (end > stride) end = stride;
    __m256i a00 = vZero, a01 = vZero, a02 = vZero, a03 = vZero;
    __m256i a10 = vZero, a11 = vZero, a12 = vZero, a13 = vZero;
    for (; off < end; off += 32) {
      __m256i vr0 = _mm256_loadu_si256((const __m256i*)(r0 + off));
      __m256i vr1 = _mm256_loadu_si256((const __m256i*)(r1 + off));
      __m256i vc = _mm256_loadu_si256((const __m256i*)(c0 + off));
      a00 = _mm256_sub_epi8(a00, _mm256_cmpeq_epi8(vr0, vc));
      a10 = _mm256_sub_epi8(a10, _mm256_cmpeq_epi8(vr1, vc));
      vc = _mm256_loadu_si256((const __m256i*)(c1 + off));
      a01 = _mm256_sub_epi8(a01, _mm256_cmpeq_epi8(vr0, vc));
      a11 = _mm256_sub_epi8(a11, _mm256_cmpeq_epi8(vr1, vc));
      vc = _mm256_loadu_si256((const __m256i*)(c2 + off));
      a02 = _mm256_sub_epi8(a02, _mm256_cmpeq_epi8(vr0, vc));
      a12 = _mm256_sub_epi8(a12, _mm256_cmpeq_epi8(vr1, vc));
      vc = _mm256_loadu_si256((const __m256i*)(c3 + off));
      a03 = _mm256_sub_epi8(a03, _mm256_cmpeq_epi8(vr0, vc));
      a13 = _mm256_sub_epi8(a13, _mm256_cmpeq_epi8(vr1, vc));
    }
    t00 += hsumAvx2(a00, vZero); t01 += hsumAvx2(a01, vZero);
    t02 += hsumAvx2(a02, vZero); t03 += hsumAvx2(a03, vZero);
    t10 += hsumAvx2(a10, vZero); t11 += hsumAvx2(a11, vZero);
    t12 += hsumAvx2(a12, vZero); t13 += hsumAvx2(a13, vZero);
  }
  out0[0] = t00; out0[1] = t01; out0[2] = t02; out0[3] = t03;
  out1[0] = t10; out1[1] = t11; out1[2] = t12; out1[3] = t13;
}

__attribute__((target("avx2")))
inline void score1x4Avx2(const uint8_t* r0,
                         const uint8_t* c0, const uint8_t* c1, const uint8_t* c2, const uint8_t* c3,
                         int stride, int out0[4]) {
  const __m256i vZero = _mm256_setzero_si256();
  int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
  int off = 0;
  while (off < stride) {
    int end = off + 255 * 32;
    if (end > stride) end = stride;
    __m256i a0 = vZero, a1 = vZero, a2 = vZero, a3 = vZero;
    for (; off < end; off += 32) {
      __m256i vr = _mm256_loadu_si256((const __m256i*)(r0 + off));
      a0 = _mm256_sub_epi8(a0, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256((const __m256i*)(c0 + off))));
      a1 = _mm256_sub_epi8(a1, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256((const __m256i*)(c1 + off))));
      a2 = _mm256_sub_epi8(a2, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256((const __m256i*)(c2 + off))));
      a3 = _mm256_sub_epi8(a3, _mm256_cmpeq_epi8(vr, _mm256_loadu_si256((const __m256i*)(c3 + off))));
    }
    t0 += hsumAvx2(a0, vZero); t1 += hsumAvx2(a1, vZero);
    t2 += hsumAvx2(a2, vZero); t3 += hsumAvx2(a3, vZero);
  }
  out0[0] = t0; out0[1] = t1; out0[2] = t2; out0[3] = t3;
}

__attribute__((target("avx2")))
inline int score1x1Avx2(const uint8_t* r0, const uint8_t* c0, int stride) {
  const __m256i vZero = _mm256_setzero_si256();
  int total = 0;
  int off = 0;
  while (off < stride) {
    int end = off + 255 * 32;
    if (end > stride) end = stride;
    __m256i a = vZero;
    for (; off < end; off += 32) {
      __m256i vr = _mm256_loadu_si256((const __m256i*)(r0 + off));
      __m256i vc = _mm256_loadu_si256((const __m256i*)(c0 + off));
      a = _mm256_sub_epi8(a, _mm256_cmpeq_epi8(vr, vc));
    }
    total += hsumAvx2(a, vZero);
  }
  return total;
}
#endif

inline int score1x1Swar(const uint8_t* r0, const uint8_t* c0, int stride) {
  int score = 0;
  for (int off = 0; off < stride; off += 8) {
    uint64_t rw = 0, cw = 0;
    std::memcpy(&rw, r0 + off, 8);
    std::memcpy(&cw, c0 + off, 8);
    uint64_t d = cw ^ rw;
    uint64_t zeros = ~(((d & 0x7f7f7f7f7f7f7f7fULL) + 0x7f7f7f7f7f7f7f7fULL) | d) & 0x8080808080808080ULL;
    score += __builtin_popcountll(zeros);
  }
  return score;
}

}  // namespace af2_detail

inline Af2Features makeA3mFeatures(const std::string& a3mText, const Af2Options& o) {
  detail::FlatA3m flat;
  const bool usedFlat = detail::tryParseA3mFlat(a3mText, false, flat, 8);
  A3m parsed;
  if (!usedFlat) parsed = parseA3m(a3mText);
  const int rawDepth = usedFlat ? flat.depth : parsed.depth;
  const int length = usedFlat ? flat.length : parsed.length;
  // the alignment deduplicated, the query's first appearance kept
  std::vector<int> keep;
  keep.reserve((size_t)rawDepth);
  {
    struct Slot { uint64_t hash = 0; int row = -1; };
    size_t cap = 64;
    while (cap < (size_t)rawDepth * 2 + 1) cap <<= 1;
    std::vector<Slot> seen(cap);
    const size_t mask = cap - 1;
    if (usedFlat) {
      std::vector<uint64_t> rowHashes((size_t)rawDepth);
      auto hashRows = [&](size_t lo, size_t hi, size_t) {
        for (size_t row = lo; row < hi; ++row)
          rowHashes[row] = af2_detail::hashSeq(flat.rowSeq((int)row), (size_t)length);
      };
      if ((size_t)rawDepth * (size_t)length >= (size_t)512 * 1024) detail::parallelFor((size_t)rawDepth, 256, hashRows);
      else hashRows(0, (size_t)rawDepth, 0);
      for (int row = 0; row < rawDepth; ++row) {
        const char* seq = flat.rowSeq(row);
        const uint64_t h = rowHashes[(size_t)row];
        size_t idx = (size_t)h & mask;
        bool dup = false;
        while (seen[idx].hash) {
          if (seen[idx].hash == h && std::memcmp(flat.rowSeq(seen[idx].row), seq, (size_t)length) == 0) { dup = true; break; }
          idx = (idx + 1) & mask;
        }
        if (!dup) {
          seen[idx] = {h, row};
          keep.push_back(row);
        }
      }
    } else {
      for (int row = 0; row < rawDepth; ++row) {
        const std::string& seq = parsed.sequences[row];
        const uint64_t h = af2_detail::hashSeq(seq.data(), seq.size());
        size_t idx = (size_t)h & mask;
        bool dup = false;
        while (seen[idx].hash) {
          if (seen[idx].hash == h && parsed.sequences[seen[idx].row] == seq) { dup = true; break; }
          idx = (idx + 1) & mask;
        }
        if (!dup) {
          seen[idx] = {h, row};
          keep.push_back(row);
        }
      }
    }
  }
  int depth = (int)keep.size();
  const int stride = ((length + 31) / 32) * 32;
  static const std::string RESTYPES = "ARNDCQEGHILKMFPSTWYV";
  std::vector<uint8_t> encoded;
  std::vector<float> deletions;
  if ((size_t)depth * (size_t)stride >= (size_t)512 * 1024) {
    detail::parallelFor(2, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t k = lo; k < hi; ++k) {
        if (k == 0) encoded.assign((size_t)depth * stride, 254);
        else deletions.resize((size_t)depth * length);
      }
    });
  } else {
    encoded.assign((size_t)depth * stride, 254);
    deletions.resize((size_t)depth * length);
  }
  static const std::array<uint8_t, 256> CODE = [] {     // (a residue's code: '-' 21, the twenty theirs, anything else 20)
    std::array<uint8_t, 256> t; t.fill(20);
    for (size_t i = 0; i < RESTYPES.size(); ++i) t[(unsigned char)RESTYPES[i]] = (uint8_t)i;
    t['-'] = 21; return t;
  }();
  // the whole alignment's profile, float32 as the JavaScript holds it
  std::vector<float> msaProfile((size_t)length * 23, 0.0f);
  if (depth <= (1 << 24)) {
    std::vector<uint32_t> msaCounts((size_t)length * 23, 0u);
    std::mutex cntMu;
    auto encRows = [&](size_t lo, size_t hi, size_t) {
      std::vector<uint32_t> localCnt((size_t)length * 23, 0u);
      const bool flatHasOv = usedFlat && flat.hasOverflow();
      for (size_t row = lo; row < hi; ++row) {
        const int srcRow = keep[row];
        uint8_t* e = &encoded[row * (size_t)stride];
        float* d = &deletions[row * (size_t)length];
        if (usedFlat) {
          const char* seq = flat.rowSeq(srcRow);
          const uint8_t* del8 = flat.rowDel(srcRow);
          const size_t baseCell = (size_t)srcRow * (size_t)length;
          for (int r = 0; r < length; ++r) {
            const uint8_t code = CODE[(unsigned char)seq[r]];
            e[r] = code;
            const uint8_t dv = del8[r];
            d[r] = (dv == 255 && flatHasOv) ? (float)detail::lookupOverflow(flat.delOverflow, baseCell + (size_t)r) : (float)dv;
            ++localCnt[(size_t)r * 23 + code];
          }
        } else {
          const std::string& seq = parsed.sequences[srcRow];
          const std::vector<int>& del = parsed.deletions[srcRow];
          for (int r = 0; r < length; ++r) {
            const uint8_t code = CODE[(unsigned char)seq[r]];
            e[r] = code;
            d[r] = (float)del[r];
            ++localCnt[(size_t)r * 23 + code];
          }
        }
      }
      std::lock_guard<std::mutex> lk(cntMu);
      for (size_t i = 0; i < msaCounts.size(); ++i) msaCounts[i] += localCnt[i];
    };
    if ((size_t)depth * (size_t)length >= (size_t)512 * 1024) detail::parallelFor((size_t)depth, 256, encRows);
    else encRows(0, (size_t)depth, 0);
    for (size_t i = 0; i < msaProfile.size(); ++i) msaProfile[i] = (float)((double)(float)msaCounts[i] / depth);
  } else {
    for (int row = 0; row < depth; ++row) {
      const int srcRow = keep[row];
      uint8_t* e = &encoded[(size_t)row * stride]; float* d = &deletions[(size_t)row * length];
      if (usedFlat) {
        const char* seq = flat.rowSeq(srcRow);
        const uint8_t* del8 = flat.rowDel(srcRow);
        const size_t baseCell = (size_t)srcRow * (size_t)length;
        const bool flatHasOv = flat.hasOverflow();
        for (int r = 0; r < length; ++r) {
          const uint8_t code = CODE[(unsigned char)seq[r]];
          e[r] = code;
          const uint8_t dv = del8[r];
          d[r] = (dv == 255 && flatHasOv) ? (float)detail::lookupOverflow(flat.delOverflow, baseCell + (size_t)r) : (float)dv;
          msaProfile[(size_t)r * 23 + code] += 1.0f;
        }
      } else {
        const std::string& seq = parsed.sequences[srcRow];
        const std::vector<int>& del = parsed.deletions[srcRow];
        for (int r = 0; r < length; ++r) {
          const uint8_t code = CODE[(unsigned char)seq[r]];
          e[r] = code;
          d[r] = (float)del[r];
          msaProfile[(size_t)r * 23 + code] += 1.0f;
        }
      }
    }
    for (auto& v : msaProfile) v = (float)((double)v / depth);
  }
  Af2Features F;
  F.length = length;
  // makeQueryOnlyFeatures(alignment.query): the numbering and the identity
  {
    std::string query = trimWs(usedFlat ? std::string(flat.rowSeq(0), (size_t)length) : parsed.sequences[0]);
    flat = detail::FlatA3m{};
    parsed = A3m{};
    for (auto& c : query) c = (char)std::toupper((unsigned char)c);
    for (char c : query) if (c != 'X' && RESTYPES.find(c) == std::string::npos)
      throw std::runtime_error("query must contain only the 20 standard amino acids or X");
    for (char c : query) { size_t at = RESTYPES.find(c); F.aatype.push_back(at == std::string::npos ? 20 : (int)at); }
    F.seqMask.assign(length, 1);
    std::vector<int> lengths = o.chainLengths.empty() ? std::vector<int>{length} : o.chainLengths;
    int sum = 0;
    for (int l : lengths) { if (l <= 0) throw std::runtime_error("chain lengths must be positive integers"); sum += l; }
    if (sum != length) throw std::runtime_error("chain lengths sum to " + std::to_string(sum) + "; expected " + std::to_string(length));
    F.chainAware = o.chainAware && o.chainLengths.size() > 1;
    int residue = 0;
    std::vector<std::string> entities;
    std::map<int, int> copies;
    for (size_t chain = 0; chain < lengths.size(); ++chain) {
      std::string key = o.chainSequences.empty() ? "chain-" + std::to_string(chain) : o.chainSequences[chain];
      int entity = (int)(std::find(entities.begin(), entities.end(), key) - entities.begin());
      if (entity == (int)entities.size()) entities.push_back(key);
      int copy = copies[entity]++;
      for (int w = 0; w < lengths[chain]; ++w, ++residue) {
        F.residueIndex.push_back(F.chainAware ? w : residue + (int)chain * 200);
        if (F.chainAware) { F.asymId.push_back((int)chain); F.entityId.push_back(entity); F.symId.push_back(copy); }
      }
    }
  }
  auto sampleProfile = [&](int residue, double uniform) {
    double cumulative = 0;
    for (int code = 0; code < 23; ++code) {
      cumulative += msaProfile[(size_t)residue * 23 + code];
      if (uniform < cumulative) return code;
    }
    return 20;
  };
  if (o.recycles < 0 || o.recycles > 1024)
    throw std::runtime_error("AlphaFold 2 --recycles must be an integer between 0 and 1024");
  if (o.maxMsa < 1) throw std::runtime_error("AlphaFold 2 --max-msa must be at least 1");
  if (o.maxExtra < 0) throw std::runtime_error("AlphaFold 2 --max-extra must be at least 0");
  if (!std::isfinite(o.maskFraction) || o.maskFraction < 0.0 || o.maskFraction > 1.0)
    throw std::runtime_error("AlphaFold 2 --msa-mask must be a finite number in [0, 1]");
  if (!std::isfinite(o.seed)) throw std::runtime_error("AlphaFold 2 --seed must be finite");
  int maxMsa = std::min(o.maxMsa, depth);
  struct Plan { std::vector<int> centers, extras, pool; std::vector<uint8_t> centerCodes; };
  std::vector<Plan> plans;
  auto seed32 = [](double s) -> uint32_t {
    if (!std::isfinite(s) || s == 0.0) return 0u;
    double m = std::fmod(std::trunc(s), 4294967296.0);
    if (m < 0.0) m += 4294967296.0;
    return (uint32_t)m;
  };
  for (int recycle = 0; recycle <= o.recycles; ++recycle) {
    uint32_t seed = seed32(o.seed) ^ (uint32_t)((uint64_t)(uint32_t)(recycle + 1) * 0x9e3779b9u);
    Mulberry random(seed);
    auto shuffle = [&](std::vector<int>& v) {
      for (int i = (int)v.size() - 1; i > 0; --i) { int other = (int)std::floor(random() * (i + 1)); std::swap(v[i], v[other]); }
    };
    std::vector<int> remainder;
    for (int i = 1; i < depth; ++i) remainder.push_back(i);
    shuffle(remainder);
    Plan p;
    int take = std::max(0, maxMsa - 1);
    p.centers.push_back(0);
    for (int i = 0; i < std::min(take, (int)remainder.size()); ++i) p.centers.push_back(remainder[i]);
    std::vector<int> pool(remainder.begin() + std::min(take, (int)remainder.size()), remainder.end());
    shuffle(pool);
    p.extras.assign(pool.begin(), pool.begin() + std::min((int)pool.size(), o.maxExtra));
    p.pool = pool;      // the clusters are built over every row that is not a centre, as stock AF2's are
    p.centerCodes.resize(p.centers.size() * length);
    for (size_t c = 0; c < p.centers.size(); ++c)
      std::copy(encoded.begin() + (size_t)p.centers[c] * stride, encoded.begin() + (size_t)p.centers[c] * stride + length, p.centerCodes.begin() + c * length);
    for (size_t index = 0; index < p.centerCodes.size(); ++index) {
      if (random() >= o.maskFraction) continue;
      uint8_t original = p.centerCodes[index];
      double draw = random();
      if (draw < 0.7) p.centerCodes[index] = 22;
      else if (draw < 0.8) p.centerCodes[index] = (uint8_t)sampleProfile((int)(index % length), random());
      else if (draw < 0.9) p.centerCodes[index] = original;
      else p.centerCodes[index] = (uint8_t)std::floor(random() * 20);
    }
    plans.push_back(std::move(p));
  }
  auto deletionValue = [](double v) { return jsmath::atan(v / 3) * 2 / M_PI; };
  std::array<double, 64> delValLut;
  for (int i = 0; i < 64; ++i) delValLut[i] = deletionValue((double)i);
  auto fastDeletionValue = [&](double v) -> double {
    const int iv = (int)v;
    if (iv >= 0 && iv < 64 && (double)iv == v) return delValLut[iv];
    return deletionValue(v);
  };
#if LF_AF2_X86_AVX2
  const bool useAvx2 = af2_detail::af2HasAvx2();
#else
  const bool useAvx2 = false;
#endif
  F.passes.resize(plans.size());
  auto finish = [&](size_t k) {
    const Plan& p = plans[k];
    int centres = (int)p.centers.size(), extras = (int)p.extras.size(), members = (int)p.pool.size();
    const bool multimer = o.multimerClustering;
    // nearestCentres: the centre agreeing with the row at the most residues (a masked centre residue agrees with none)
    // (eight residues a 64-bit word, as paddedCodeWords lays them out: a centre's masked residue and its padding are
    // 255, a row's padding 254, so neither ever matches - and a word's matching bytes counted at once)
    std::vector<uint8_t> centrePad((size_t)centres * stride, 255);
    for (int c = 0; c < centres; ++c) {
      const uint8_t* src = p.centerCodes.data() + (size_t)c * length;
      uint8_t* dst = centrePad.data() + (size_t)c * stride;
      for (int r = 0; r < length; ++r) {
        const uint8_t code = src[r];
        if (code <= 20) dst[r] = code;
      }
    }

    // (nearestCentres' `ties`: with multimer clustering, every centre at the best score, a bit each)
    struct ExtraTie { int e; int c; };
    const int parts = std::max(1, std::min(members / 256, (int)std::thread::hardware_concurrency() / (int)plans.size()));
    const size_t partExtraCap = multimer ? (std::max<size_t>(4096u, (size_t)members * 4u) / (size_t)parts + 1u) : 0;
    std::vector<int> assignments(members);
    std::vector<int> bestScores(multimer ? members : 0, -1);
    std::vector<float> rowWeight(multimer ? members : 0, 1.0f);
    std::vector<std::vector<ExtraTie>> partExtraTies(multimer ? parts : 0);
    std::atomic<bool> tieOverflow{false};

    auto assign = [&](int partIdx, int e0, int e1) {
      std::vector<int> tied0, tied1;
      if (multimer) { tied0.reserve(16); tied1.reserve(16); }
      auto* extraOut = multimer ? &partExtraTies[partIdx] : nullptr;
      auto recordRow = [&](int e, int best, int bestScore, const std::vector<int>& tied) {
        assignments[e] = best;
        if (multimer) {
          const int cnt = (int)tied.size();
          bestScores[e] = bestScore;
          rowWeight[e] = (float)(1.0 / cnt);
          if (cnt > 1 && !tieOverflow.load(std::memory_order_relaxed)) {
            const size_t need = (size_t)(cnt - 1);
            if (need > partExtraCap || extraOut->size() > partExtraCap - need) {
              std::vector<ExtraTie>().swap(*extraOut);
              tieOverflow.store(true, std::memory_order_relaxed);
            } else {
              for (int i = 1; i < cnt; ++i) extraOut->push_back({e, tied[i]});
            }
          }
        }
      };

      int e = e0;
#if LF_AF2_X86_AVX2
      if (useAvx2) {
        for (; e + 1 < e1; e += 2) {
          const uint8_t* r0 = encoded.data() + (size_t)p.pool[e] * stride;
          const uint8_t* r1 = encoded.data() + (size_t)p.pool[e + 1] * stride;
          int best0 = 0, bestScore0 = -1;
          int best1 = 0, bestScore1 = -1;
          if (multimer) { tied0.clear(); tied1.clear(); }
          auto upd0 = [&](int c, int sc) {
            if (sc > bestScore0) {
              bestScore0 = sc; best0 = c;
              if (multimer) { tied0.clear(); tied0.push_back(c); }
            } else if (multimer && sc == bestScore0) {
              tied0.push_back(c);
            }
          };
          auto upd1 = [&](int c, int sc) {
            if (sc > bestScore1) {
              bestScore1 = sc; best1 = c;
              if (multimer) { tied1.clear(); tied1.push_back(c); }
            } else if (multimer && sc == bestScore1) {
              tied1.push_back(c);
            }
          };
          int c = 0;
          for (; c + 3 < centres; c += 4) {
            int s0[4], s1[4];
            af2_detail::score2x4Avx2(r0, r1,
                                     centrePad.data() + (size_t)c * stride,
                                     centrePad.data() + (size_t)(c + 1) * stride,
                                     centrePad.data() + (size_t)(c + 2) * stride,
                                     centrePad.data() + (size_t)(c + 3) * stride,
                                     stride, s0, s1);
            upd0(c, s0[0]); upd0(c + 1, s0[1]); upd0(c + 2, s0[2]); upd0(c + 3, s0[3]);
            upd1(c, s1[0]); upd1(c + 1, s1[1]); upd1(c + 2, s1[2]); upd1(c + 3, s1[3]);
          }
          for (; c < centres; ++c) {
            const uint8_t* cp = centrePad.data() + (size_t)c * stride;
            upd0(c, af2_detail::score1x1Avx2(r0, cp, stride));
            upd1(c, af2_detail::score1x1Avx2(r1, cp, stride));
          }
          recordRow(e, best0, bestScore0, tied0);
          recordRow(e + 1, best1, bestScore1, tied1);
        }
        for (; e < e1; ++e) {
          const uint8_t* r0 = encoded.data() + (size_t)p.pool[e] * stride;
          int best0 = 0, bestScore0 = -1;
          if (multimer) tied0.clear();
          auto upd0 = [&](int c, int sc) {
            if (sc > bestScore0) {
              bestScore0 = sc; best0 = c;
              if (multimer) { tied0.clear(); tied0.push_back(c); }
            } else if (multimer && sc == bestScore0) {
              tied0.push_back(c);
            }
          };
          int c = 0;
          for (; c + 3 < centres; c += 4) {
            int s0[4];
            af2_detail::score1x4Avx2(r0,
                                     centrePad.data() + (size_t)c * stride,
                                     centrePad.data() + (size_t)(c + 1) * stride,
                                     centrePad.data() + (size_t)(c + 2) * stride,
                                     centrePad.data() + (size_t)(c + 3) * stride,
                                     stride, s0);
            upd0(c, s0[0]); upd0(c + 1, s0[1]); upd0(c + 2, s0[2]); upd0(c + 3, s0[3]);
          }
          for (; c < centres; ++c) {
            upd0(c, af2_detail::score1x1Avx2(r0, centrePad.data() + (size_t)c * stride, stride));
          }
          recordRow(e, best0, bestScore0, tied0);
        }
        return;
      }
#endif
      (void)useAvx2;
      for (; e < e1; ++e) {
        const uint8_t* row = encoded.data() + (size_t)p.pool[e] * stride;
        int best = 0, bestScore = -1;
        if (multimer) tied0.clear();
        for (int c = 0; c < centres; ++c) {
          const int score = af2_detail::score1x1Swar(row, centrePad.data() + (size_t)c * stride, stride);
          if (score > bestScore) {
            bestScore = score; best = c;
            if (multimer) { tied0.clear(); tied0.push_back(c); }
          } else if (multimer && score == bestScore) {
            tied0.push_back(c);
          }
        }
        recordRow(e, best, bestScore, tied0);
      }
    };
    // (each row's centre its own: the rows split over this pass's share of the cores - 5,120 extra rows against 508
    // centres was most of a pass's 0.55 s at 394 residues, the passes four threads on a 30-core box)
    if (parts == 1) {
      assign(0, 0, members);
    } else {
      std::vector<std::thread> ts;
      ts.reserve((size_t)parts);
      for (int q = 0; q < parts; ++q)
        ts.emplace_back(assign, q, (int)((long long)members * q / parts), (int)((long long)members * (q + 1) / parts));
      for (auto& t : ts) t.join();
    }

    const bool denseTies = multimer && tieOverflow.load(std::memory_order_relaxed);
    std::vector<size_t> centreOffsets;
    std::vector<int> centreMembers;
    if (denseTies) {
      std::vector<std::vector<ExtraTie>>().swap(partExtraTies);
    } else {
      // Group assigned members per centre in exact ascending member order so L1-resident per-centre
      // profile/deletion sums preserve the exact float32 rounding order of the sequential scan.
      centreOffsets.assign((size_t)centres + 1, 0);
      for (int e = 0; e < members; ++e) ++centreOffsets[(size_t)assignments[e] + 1];
      if (multimer) {
        for (int q = 0; q < parts; ++q)
          for (const auto& t : partExtraTies[q]) ++centreOffsets[(size_t)t.c + 1];
      }
      for (int c = 0; c < centres; ++c) centreOffsets[(size_t)c + 1] += centreOffsets[(size_t)c];
      centreMembers.resize(centreOffsets[(size_t)centres]);
      std::vector<size_t> cursor(centreOffsets.begin(), centreOffsets.begin() + centres);
      if (!multimer) {
        for (int e = 0; e < members; ++e) centreMembers[cursor[(size_t)assignments[e]]++] = e;
      } else {
        int q = 0;
        size_t ti = 0;
        for (int e = 0; e < members; ++e) {
          centreMembers[cursor[(size_t)assignments[e]]++] = e;
          while (q < parts && ti == partExtraTies[q].size()) { ++q; ti = 0; }
          while (q < parts && partExtraTies[q][ti].e == e) {
            centreMembers[cursor[(size_t)partExtraTies[q][ti].c]++] = e;
            ++ti;
            while (q < parts && ti == partExtraTies[q].size()) { ++q; ti = 0; }
          }
        }
      }
    }

    // finishRecycle's two formulas: the monomer's (sum + centre) / (1e-6 + 1 + members), a count a position; the
    // multimer's (L * sum + centre) / (L * members + 1), its members' shares fractional over tied centres and every
    // sum float32 with one rounding a step, as the JavaScript keeps them
    Af2Pass& out = F.passes[k];
    out.centres = centres;
    out.msaFeat.assign((size_t)centres * length * 49, 0.0f);
    auto buildCentres = [&](int c0, int c1) {
      std::vector<float> prof((size_t)length * 23);
      std::vector<float> delSum((size_t)length);
      for (int c = c0; c < c1; ++c) {
        const uint8_t* cCodes = p.centerCodes.data() + (size_t)c * length;
        const float* cDels = deletions.data() + (size_t)p.centers[c] * length;
        const size_t beg = centreOffsets[(size_t)c], end = centreOffsets[(size_t)c + 1];
        std::fill(prof.begin(), prof.end(), 0.0f);
        if (!multimer) {
          float count = (float)(1 + 1e-6);
          for (int r = 0; r < length; ++r) {
            prof[(size_t)r * 23 + cCodes[r]] = 1.0f;
            delSum[r] = cDels[r];
          }
          for (size_t idx = beg; idx < end; ++idx) {
            const int row = p.pool[centreMembers[idx]];
            const uint8_t* er = encoded.data() + (size_t)row * stride;
            const float* dr = deletions.data() + (size_t)row * length;
            count = count + 1.0f;
            for (int r = 0; r < length; ++r) {
              const size_t ps = (size_t)r * 23 + er[r];
              prof[ps] = prof[ps] + 1.0f;
              delSum[r] = delSum[r] + dr[r];
            }
          }
          float* dstBase = out.msaFeat.data() + (size_t)c * length * 49;
          for (int r = 0; r < length; ++r) {
            float* o49 = dstBase + (size_t)r * 49;
            o49[cCodes[r]] = 1.0f;
            const double deletion = cDels[r];
            o49[23] = (float)std::min(deletion, 1.0);
            o49[24] = (float)fastDeletionValue(deletion);
            const float* pr = prof.data() + (size_t)r * 23;
            for (int code = 0; code < 23; ++code) {
              if (pr[code] != 0.0f) o49[25 + code] = (float)((double)pr[code] / count);
            }
            o49[48] = delSum[r] == 0.0f ? (float)delValLut[0] : (float)deletionValue((double)delSum[r] / count);
          }
        } else {
          std::fill(delSum.begin(), delSum.end(), 0.0f);
          float share = 0.0f;
          for (size_t idx = beg; idx < end; ++idx) {
            const int e = centreMembers[idx];
            const int row = p.pool[e];
            const float weight = rowWeight[e];
            const uint8_t* er = encoded.data() + (size_t)row * stride;
            const float* dr = deletions.data() + (size_t)row * length;
            share = share + weight;
            for (int r = 0; r < length; ++r) {
              const size_t ps = (size_t)r * 23 + er[r];
              prof[ps] = prof[ps] + weight;
              delSum[r] = delSum[r] + weight * dr[r];
            }
          }
          const double denominator = (double)length * share + 1;
          float* dstBase = out.msaFeat.data() + (size_t)c * length * 49;
          for (int r = 0; r < length; ++r) {
            float* o49 = dstBase + (size_t)r * 49;
            const uint8_t cc = cCodes[r];
            o49[cc] = 1.0f;
            const double deletion = cDels[r];
            o49[23] = (float)std::min(deletion, 1.0);
            o49[24] = (float)fastDeletionValue(deletion);
            const float* pr = prof.data() + (size_t)r * 23;
            for (int code = 0; code < 23; ++code) {
              if (pr[code] != 0.0f || code == cc)
                o49[25 + code] = (float)(((double)length * pr[code] + (code == cc ? 1 : 0)) / denominator);
            }
            const double num = (double)length * delSum[r] + deletion;
            o49[48] = num == 0.0 ? (float)delValLut[0] : (float)deletionValue(num / denominator);
          }
        }
      }
    };
    auto buildCentresDense = [&](int c0, int c1) {
      // Bounded-memory fallback for dense ties: stream members in exact ascending e order per centre
      // batch so float32 summation order matches the sparse/reference path bit-for-bit without retaining
      // ExtraTie or centreMembers.
      std::array<std::vector<float>, 4> prof;
      std::array<std::vector<float>, 4> delSum;
      for (int j = 0; j < 4; ++j) {
        prof[j].resize((size_t)length * 23);
        delSum[j].resize((size_t)length);
      }
      auto flushCentre = [&](int c, int j, float share) {
        const uint8_t* cCodes = p.centerCodes.data() + (size_t)c * length;
        const float* cDels = deletions.data() + (size_t)p.centers[c] * length;
        const double denominator = (double)length * share + 1;
        float* dstBase = out.msaFeat.data() + (size_t)c * length * 49;
        for (int r = 0; r < length; ++r) {
          float* o49 = dstBase + (size_t)r * 49;
          const uint8_t cc = cCodes[r];
          o49[cc] = 1.0f;
          const double deletion = cDels[r];
          o49[23] = (float)std::min(deletion, 1.0);
          o49[24] = (float)fastDeletionValue(deletion);
          const float* pr = prof[j].data() + (size_t)r * 23;
          for (int code = 0; code < 23; ++code) {
            if (pr[code] != 0.0f || code == cc)
              o49[25 + code] = (float)(((double)length * pr[code] + (code == cc ? 1 : 0)) / denominator);
          }
          const double num = (double)length * delSum[j][r] + deletion;
          o49[48] = num == 0.0 ? (float)delValLut[0] : (float)deletionValue(num / denominator);
        }
      };
      int c = c0;
      for (; c + 3 < c1; c += 4) {
        float share[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 4; ++j) {
          std::fill(prof[j].begin(), prof[j].end(), 0.0f);
          std::fill(delSum[j].begin(), delSum[j].end(), 0.0f);
        }
        const uint8_t* cp0 = centrePad.data() + (size_t)c * stride;
        const uint8_t* cp1 = centrePad.data() + (size_t)(c + 1) * stride;
        const uint8_t* cp2 = centrePad.data() + (size_t)(c + 2) * stride;
        const uint8_t* cp3 = centrePad.data() + (size_t)(c + 3) * stride;
        for (int e = 0; e < members; ++e) {
          const int row = p.pool[e];
          const uint8_t* er = encoded.data() + (size_t)row * stride;
          int s[4];
#if LF_AF2_X86_AVX2
          if (useAvx2) {
            af2_detail::score1x4Avx2(er, cp0, cp1, cp2, cp3, stride, s);
          } else
#endif
          {
            s[0] = af2_detail::score1x1Swar(er, cp0, stride);
            s[1] = af2_detail::score1x1Swar(er, cp1, stride);
            s[2] = af2_detail::score1x1Swar(er, cp2, stride);
            s[3] = af2_detail::score1x1Swar(er, cp3, stride);
          }
          const int bs = bestScores[e];
          if (s[0] != bs && s[1] != bs && s[2] != bs && s[3] != bs) continue;
          const float weight = rowWeight[e];
          const float* dr = deletions.data() + (size_t)row * length;
          for (int j = 0; j < 4; ++j) {
            if (s[j] != bs) continue;
            share[j] = share[j] + weight;
            float* pf = prof[j].data();
            float* ds = delSum[j].data();
            for (int r = 0; r < length; ++r) {
              const size_t ps = (size_t)r * 23 + er[r];
              pf[ps] = pf[ps] + weight;
              ds[r] = ds[r] + weight * dr[r];
            }
          }
        }
        for (int j = 0; j < 4; ++j) flushCentre(c + j, j, share[j]);
      }
      for (; c < c1; ++c) {
        float share = 0.0f;
        std::fill(prof[0].begin(), prof[0].end(), 0.0f);
        std::fill(delSum[0].begin(), delSum[0].end(), 0.0f);
        const uint8_t* cp0 = centrePad.data() + (size_t)c * stride;
        float* pf = prof[0].data();
        float* ds = delSum[0].data();
        for (int e = 0; e < members; ++e) {
          const int row = p.pool[e];
          const uint8_t* er = encoded.data() + (size_t)row * stride;
          int sc;
#if LF_AF2_X86_AVX2
          if (useAvx2) sc = af2_detail::score1x1Avx2(er, cp0, stride);
          else
#endif
            sc = af2_detail::score1x1Swar(er, cp0, stride);
          if (sc != bestScores[e]) continue;
          const float weight = rowWeight[e];
          const float* dr = deletions.data() + (size_t)row * length;
          share = share + weight;
          for (int r = 0; r < length; ++r) {
            const size_t ps = (size_t)r * 23 + er[r];
            pf[ps] = pf[ps] + weight;
            ds[r] = ds[r] + weight * dr[r];
          }
        }
        flushCentre(c, 0, share);
      }
    };
    const int buildParts = std::max(1, std::min(centres / 32, (int)std::thread::hardware_concurrency() / (int)plans.size()));
    if (buildParts == 1) {
      if (denseTies) buildCentresDense(0, centres);
      else buildCentres(0, centres);
    } else {
      std::vector<std::thread> ts;
      ts.reserve((size_t)buildParts);
      for (int q = 0; q < buildParts; ++q) {
        const int c0 = (int)((long long)centres * q / buildParts);
        const int c1 = (int)((long long)centres * (q + 1) / buildParts);
        if (denseTies) ts.emplace_back(buildCentresDense, c0, c1);
        else ts.emplace_back(buildCentres, c0, c1);
      }
      for (auto& t : ts) t.join();
    }
    out.msaMask.assign((size_t)centres * length, 1.0f);
    int extraSequences = std::max(1, extras);
    out.extras = extraSequences;
    out.extraMsa.assign((size_t)extraSequences * length, 0.0f);
    out.extraHasDeletion.assign((size_t)extraSequences * length, 0.0f);
    out.extraDeletionValue.assign((size_t)extraSequences * length, 0.0f);
    out.extraMsaMask.assign((size_t)extraSequences * length, 0.0f);
    for (int e = 0; e < extras; ++e) {
      const int row = p.extras[e];
      const uint8_t* er = encoded.data() + (size_t)row * stride;
      const float* dr = deletions.data() + (size_t)row * length;
      const size_t base = (size_t)e * length;
      for (int r = 0; r < length; ++r) {
        const size_t slot = base + r;
        const double deletion = dr[r];
        out.extraMsa[slot] = er[r];
        out.extraHasDeletion[slot] = (float)std::min(deletion, 1.0);
        out.extraDeletionValue[slot] = (float)fastDeletionValue(deletion);
        out.extraMsaMask[slot] = 1;
      }
    }
  };
  // each pass on a thread of its own (no pass reads another's)
  std::vector<std::thread> threads;
  for (size_t k = 0; k < plans.size(); ++k) threads.emplace_back(finish, k);
  for (auto& t : threads) t.join();
  return F;
}

struct Af2Export { Entries entries; std::vector<std::string> said; std::string searchA3m;
                   std::vector<std::string> chainIds; };   // (chain_ids.txt: af3_export.h's)

// Structural inputs carry observed topology, including the peptide bonds AF2
// already implies. Only those redundant edges may be omitted; absent backbone
// atoms do not declare a break. Model numbering still preserves crop gaps.
// A metalc bond is no peptide bond and no link: colabfold-jax leaves it out of covalent_bond_pairs, so a job carrying one
// folds as the job without it (af2_topology_test.py test_unsupported_topology_is_refused; Expanded::coordinationBonds).
// Ligands, the metals among them, are refused before this.
inline void checkAf2Bonds(const Expanded& request, const Json& job) {
  if (const auto* pairs = job.get("bondedAtomPairs"); !Json::absent(pairs) && !pairs->isArray())
    throw std::runtime_error("bondedAtomPairs must be a list");
  const auto* topology = job.get("_bondsAreTopology");
  if (!topology || topology->kind != Json::Bool || !topology->b) {
    if (!request.bonds.empty()) throw std::runtime_error("AlphaFold 2 takes no declared bond; this job has one");
    return;
  }
  if (const auto* orders = job.get("bondedAtomOrders"); !Json::absent(orders))
    for (const auto& order : orders->a) if (order.s != "sing")
      throw std::runtime_error("AlphaFold 2 requires single peptide bonds in structural topology");
  const auto model = residueNumbers(job, "modelResidueNumbering");
  for (const auto& bond : request.bonds) {
    auto from = bond.from, to = bond.to;
    if (from.residue > to.residue) std::swap(from, to);
    if (from.asym != to.asym || to.residue != from.residue + 1
        || !from.hasAtom || !to.hasAtom || from.atom != "C" || to.atom != "N")
      throw std::runtime_error("AlphaFold 2 supports only adjacent peptide bonds in structural topology");
    auto numbers = model.find(from.asym + 1);
    if (numbers != model.end() && numbers->second.at(to.residue - 1) != numbers->second.at(from.residue - 1) + 1)
      throw std::runtime_error("AlphaFold 2 structural bond crosses a model residue numbering gap");
  }
}

constexpr size_t AF2_MAX_TEMPLATES = 4;

// ColabFold reserves all four template rows even for one template. --max-msa is the
// number of cluster centres requested by the caller and takes precedence.
inline int af2MsaLimit(const Args& args, bool templated) {
  const std::string raw = args.option("max-msa", templated && args.has("defaults") ? "508" : "512");
  const double asked = jsNumberOf(raw);
  if (!std::isfinite(asked) || asked < 1 || asked > INT32_MAX || asked != std::floor(asked))
    throw std::runtime_error("AlphaFold 2 --max-msa=" + raw + ": want a whole number >= 1");
  return (int)asked;
}

inline std::vector<std::string> af2TemplateSpecs(const Args& args) {
  const std::string text = args.option("template");
  // af2-featurise also calls this exporter directly, without the standalone CLI's duplicate-flag check.
  const std::string prefix = "--template=";
  for (const auto& flag : args.list) {
    if (flag == "--template") throw std::runtime_error("--template takes a value");
    if (flag.compare(0, prefix.size(), prefix) == 0 && flag.compare(prefix.size(), std::string::npos, text) != 0)
      throw std::runtime_error("--template is given twice; use one comma-separated list");
  }
  auto specs = splitNonEmpty(text, ',');
  if (specs.size() > AF2_MAX_TEMPLATES) throw std::runtime_error("AlphaFold 2 takes at most four template slots");
  return specs;
}

inline Af2Export exportAf2(const Args& args) {
  Af2Export out;
  // af2-featurise also runs without the standalone CLI's flag checks.
  const bool dropout = args.has("use-dropout");
  long long seed = -1;
  for (const auto& flag : args.list) {
    if (flag.rfind("--use-dropout=", 0) == 0) throw std::runtime_error("--use-dropout takes no value");
    if (!dropout) continue;
    if (flag == "--seed" || (flag.rfind("--seed=", 0) == 0 && !parseAf2DropoutSeed(flag.c_str() + 7, seed)))
      throw std::runtime_error("--use-dropout takes one --seed=N between 0 and 4294967295");
  }
  // --weights= names af3-any-model's checkpoint or a float32 export (weights_dir.h; --bundle= its old name)
  std::string bundleDir, weightsDir = args.option("weights");
  if (weightsDir.empty()) throw std::runtime_error("--weights=<dir> is required");
  if (!isFloat32Export(weightsDir)) std::swap(bundleDir, weightsDir);
  bool isMultimer;
  if (!bundleDir.empty()) {
    // af3-any-model's alphafold2/<model>.bin.zst: DeepMind's checkpoint, named by its model
    const std::string name = checkpointName(bundleDir);
    if (name.compare(0, 6, "model_")) throw std::runtime_error(bundleDir + ": " + name + " is not an AlphaFold 2 checkpoint");
    isMultimer = name.find("multimer") != std::string::npos;
  } else {
    isMultimer = readFile(weightsDir + "/model.idx").find("m meta/multimer 1") != std::string::npos;
  }
  if (dropout && isMultimer) throw std::runtime_error("--use-dropout is supported only for AF2 monomers");
  std::string sequence = upper(trimWs(args.option("sequence")));
  // the templates the job carries inline, each with its mapping, lifted out before the reader sees the job
  std::vector<std::vector<JobTemplate>> jobTemplates;
  double jobSeed = 0;
  if (!args.option("job").empty()) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    const auto text = readFile(args.option("job"));
    // The shared job reader keeps up to the requested count. Read one extra so an oversized job is refused.
    Job job = jobFromJson(text, &jobTemplates, AF2_MAX_TEMPLATES + 1);
    if (jobTemplates.size() > AF2_MAX_TEMPLATES) throw std::runtime_error("AlphaFold 2 takes at most four template slots");
    for (auto& note : job.notes) out.said.push_back("job: " + note);
    Expanded request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    std::vector<std::string> other;
    for (auto& k : request.chainKinds) if (k != "protein" && std::find(other.begin(), other.end(), k) == other.end()) other.push_back(k);
    if (!other.empty()) {
      std::string list;
      for (size_t i = 0; i < other.size(); ++i) list += (i ? ", " : "") + other[i];
      throw std::runtime_error("AlphaFold 2 folds protein chains only; this job has " + list);
    }
    if (!request.ligands.empty()) throw std::runtime_error("AlphaFold 2 folds protein chains only; this job has a ligand");
    if (!request.modifications.empty()) throw std::runtime_error("AlphaFold 2 folds the standard residues only; this job has a modified residue");
    const Json document = parseJson(text);
    const Json& spec = document.isArray() ? document.a.at(0) : document;
    checkAf2Bonds(request, spec);
    // The general job reader floors fractional seeds. Do not silently change a dropout seed.
    if (dropout && seed < 0 && job.hasSeed) {
      const Json& seeds = *spec.get("modelSeeds");
      const Json& first = seeds.isArray() ? seeds.a.at(0) : seeds;
      if (!first.isNumber() || first.n != job.seed || first.n > 4294967295.)
        throw std::runtime_error("--use-dropout expects an integer seed between 0 and 4294967295");
    }
    checkConstraints(request.constraints, "", "AlphaFold 2");
    jobSeed = job.seed;
    // the page's rule (web/app.js): a job's own alignments are AlphaFold 3's and fold only with that lineage - refused
    // here as there, where they had been dropped in silence and the fold run from one row under "the file's own
    // alignments". --a3m or --search names an alignment instead, as the page's MSA dial does
    if (job.hasAlignments && args.option("a3m").empty() && !args.has("search"))
        throw std::runtime_error("the job's own alignments are AlphaFold 3's - fold it with cf-af3, or name an alignment with --a3m or --search");
    sequence = request.sequence;
  }
  const auto specs = af2TemplateSpecs(args);
  const auto searchChains = splitNonEmpty(args.option("template-search-chains"), ',');
  if (!jobTemplates.empty() && (!specs.empty() || !searchChains.empty()))
    throw std::runtime_error("the job carries its templates; --template and --template-search-chains would add others");
  std::string a3mPath = args.option("a3m");
  if (sequence.empty() && a3mPath.empty()) throw std::runtime_error("--sequence or --a3m names the input");
  if (args.has("search") && sequence.empty()) throw std::runtime_error("--search needs --sequence");
  std::vector<std::string> chains = splitNonEmpty(sequence, ':');
  std::string a3m;
  search::Hits hits;
  bool searched = false;
  if (args.has("search")) {
    if (!a3mPath.empty()) throw std::runtime_error("--search and --a3m both name the alignment");
    auto started = std::chrono::steady_clock::now();
    auto say = [&](const std::string& m) { fprintf(stderr, "search: %s\n", m.c_str()); };
    if (chains.size() == 1) { auto s = search::searchOne(chains[0], say); a3m = s.a3m; hits = s.hits; }
    else { auto s = search::searchComplex(chains, isMultimer ? "multimer" : "monomer", say); a3m = s.merged.a3m; hits = s.hits; }
    searched = true;
    char took[64];
    snprintf(took, sizeof took, "%.1f", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    out.said.push_back("search: " + std::to_string(chains.size()) + " chain(s) from api.colabfold.com in " + took + " s");
    out.searchA3m = a3m;
  } else {
    auto paths = splitNonEmpty(a3mPath, ',');
    if (paths.size() > 1 || !args.option("paired-a3m").empty()) {
      if (paths.size() != chains.size())
        throw std::runtime_error(std::to_string(paths.size()) + " alignments for " + std::to_string(chains.size()) + " chains");
      auto pairedPaths = splitOn(args.option("paired-a3m"), ',');
      std::vector<std::string> paired, chainA3ms;
      for (size_t i = 0; i < chains.size(); ++i) paired.push_back(i < pairedPaths.size() && !pairedPaths[i].empty() ? readAlignment(pairedPaths[i]) : "");
      for (auto& p : paths) chainA3ms.push_back(readAlignment(p));
      bool any = false;
      for (size_t i = 0; i < chains.size(); ++i) {
        validateA3mQuery(chainA3ms[i], chains[i]);
        if (!trimWs(paired[i]).empty()) {
          validateA3mQuery(paired[i], chains[i]);
          any = true;
        }
      }
      // Explicit A3Ms belong to chain copies, even when their query sequences match.
      a3m = search::mergeByChain(chainA3ms, isMultimer ? "multimer" : "monomer", any,
                                 [&](size_t c) -> const std::string& { return paired[c]; }).a3m;
    } else if (!a3mPath.empty()) {
      a3m = readAlignment(a3mPath);
      // ColabFold's "#<lengths>\t<copies>" line is all that tells its complex's alignment from one chain's
      int length = 0, copies = 1; char next = 0;
      if (chains.empty() && sscanf(a3m.c_str(), "#%d%c%d", &length, &next, &copies) == 3 && (next == ',' || (next == '\t' && copies > 1)))
        throw std::runtime_error("this is a ColabFold complex's alignment: add --sequence=<A>:<B> to name its chains (if a chain has "
                                 "several copies, also give one alignment per copy: --a3m=a.a3m,a.a3m)");
    } else if (chains.size() == 1) {
      a3m = ">query\n" + chains[0] + "\n";
    } else {
      // none: each chain's own row, merged as a search's (mmseqs2-api.js, singleSequenceA3m) - the monomer's copies
      // each a row of their own, as ColabFold folds a single-sequence complex
      std::vector<std::string> queryOnly;
      for (auto& c : chains) queryOnly.push_back(">101\n" + c + "\n");
      a3m = search::mergeSearchedChains(chains, queryOnly, {}, isMultimer ? "multimer" : "monomer").a3m;
    }
  }
  Af2Options o;
  if (!chains.empty()) {
    std::string query;
    for (auto& c : chains) query += c;
    validateA3mQuery(a3m, query);
  }
  if (chains.size() > 1) {
    o.chainAware = true;
    for (auto& c : chains) o.chainLengths.push_back((int)c.size());
    o.chainSequences = chains;
  }
  {
    const std::string raw = args.option("recycles", "3");
    const double v = jsNumberOf(raw);
    if (!std::isfinite(v) || v < 0 || v > 1024 || v != std::floor(v))
      throw std::runtime_error("AlphaFold 2 --recycles=" + raw + ": want an integer in 0..1024");
    o.recycles = (int)v;
  }
  const size_t slotCount = std::max({specs.size(), jobTemplates.size(), size_t(!searchChains.empty())});
  o.maxMsa = af2MsaLimit(args, slotCount != 0);
  {
    const std::string raw = args.option("max-extra", "1024");
    const double v = jsNumberOf(raw);
    if (!std::isfinite(v) || v < 0 || v > INT32_MAX || v != std::floor(v))
      throw std::runtime_error("AlphaFold 2 --max-extra=" + raw + ": want a whole number >= 0");
    o.maxExtra = (int)v;
  }
  if (dropout) {
    o.seed = seed < 0 ? jobSeed : seed;
    out.entries.m("meta/dropout_seed", o.seed);
  } else {
    const std::string raw = args.option("seed", jsNumber(jobSeed));
    const double v = jsNumberOf(raw);
    if (!std::isfinite(v)) throw std::runtime_error("AlphaFold 2 --seed=" + raw + ": want a finite number");
    o.seed = v;
  }
  {
    const std::string raw = args.option("msa-mask", "0.15");
    const double v = jsNumberOf(raw);
    if (!std::isfinite(v) || v < 0.0 || v > 1.0)
      throw std::runtime_error("AlphaFold 2 --msa-mask=" + raw + ": want a finite number in [0, 1]");
    o.maskFraction = v;
  }
  o.multimerClustering = isMultimer;    // (export_input.mjs: multimerClustering)
  Af2Features F = makeA3mFeatures(a3m, o);
  const auto numbering = readResidueNumbering(args);
  std::vector<int> outputResidueIndex;
  int at = 0;
  for (size_t chain = 0; chain < chains.size(); ++chain) {
    auto model = numbering.model.find((int)chain + 1), output = numbering.output.find((int)chain + 1);
    for (size_t local = 0; local < chains[chain].size(); ++local, ++at) {
      if (model != numbering.model.end()) F.residueIndex.at(at) = model->second.at(local) - 1;
      outputResidueIndex.push_back(output == numbering.output.end() ? (int)local : output->second.at(local) - 1);
    }
  }
  int L = F.length;
  Entries& E = out.entries;
  E.i("aatype", F.aatype);
  E.i("residue_index", F.residueIndex);
  if (!chains.empty()) E.i("output_residue_index", outputResidueIndex);   // (--a3m alone names no chains)
  E.t("seq_mask", F.seqMask);
  E.i("asym_id", F.chainAware ? F.asymId : std::vector<int>(L, 0));
  E.i("entity_id", F.chainAware ? F.entityId : std::vector<int>(L, 0));
  E.i("sym_id", F.chainAware ? F.symId : std::vector<int>(L, 0));
  for (size_t k = 0; k < F.passes.size(); ++k) {          // (each pass's arrays moved in: F is not read after)
    Af2Pass& p = F.passes[k];
    std::string f = "f" + std::to_string(k) + "/";
    E.t(f + "msa_feat", std::move(p.msaFeat));
    E.t(f + "msa_mask", std::move(p.msaMask));
    E.i(f + "extra_msa", std::vector<int>(p.extraMsa.begin(), p.extraMsa.end()));
    E.t(f + "extra_has_deletion", std::move(p.extraHasDeletion));
    E.t(f + "extra_deletion_value", std::move(p.extraDeletionValue));
    E.t(f + "extra_msa_mask", std::move(p.extraMsaMask));
  }
  // Each chain's k-th template belongs to slot k. Search hits join the first slot.
  const std::string templatePad = args.option("template-pad", "zero");
  if (templatePad != "gap" && templatePad != "zero") throw std::runtime_error("--template-pad is gap or zero, not " + templatePad);
  if (!searchChains.empty() && !searched) throw std::runtime_error("--template-search-chains needs --search: the hits come from that search");
  if (slotCount) {
    std::vector<int> offsets;
    std::string joined;
    for (const auto& chain : chains) { offsets.push_back((int)joined.size()); joined += chain; }
    std::vector<int> aatype;
    std::vector<float> positions, mask;
    aatype.reserve(slotCount * L);
    positions.reserve(slotCount * L * 37 * 3);
    mask.reserve(slotCount * L * 37);
    for (size_t k = 0; k < slotCount; ++k) {
      std::set<int> taken;
      std::vector<Built> built;
      std::string described;
      auto addPart = [&](const std::string& text, const std::string& chain, int at,
                         const std::vector<std::pair<int, int>>* mapping = nullptr) {
        if (!isMultimer && at != 0) throw std::runtime_error("AlphaFold 2's monomer takes a template on its one chain only");
        if (at < 0 || at >= (int)chains.size()) throw std::runtime_error("template " + std::to_string(k) + ": no query chain " + std::to_string(at));
        if (!taken.insert(at).second) throw std::runtime_error("template slot " + std::to_string(k) + " has two parts for query chain " + std::to_string(at));
        BuildOptions bo;
        bo.text = text;
        bo.chain = chain.empty() ? nullptr : &chain;
        bo.query = isMultimer ? chains[at] : joined;
        bo.offset = isMultimer ? offsets[at] : 0;
        bo.tokens = L;
        bo.atom37 = true;
        bo.mapping = mapping;
        built.push_back(buildTemplate(bo));
      };
      if (!specs.empty()) {
        const auto& spec = specs[k];
        described = spec;
        if (spec.find('@') != std::string::npos) {
          for (const auto& part : splitOn(spec, '+')) {
            auto pieces = splitOn(part, '@');
            const std::string& where = pieces[0];
            if (where.empty() || pieces.size() > 2)
              throw std::runtime_error("invalid --template part: " + part);
            size_t cut = where.rfind(':');
            std::string chain = cut == std::string::npos ? "" : where.substr(cut + 1);
            addPart(readFile(where.substr(0, cut)), chain, pieces.size() == 2 ? templateQueryChain(pieces[1]) : 0);
          }
        } else {
          // Shorthand: file:A+B puts A on query chain 0 and B on query chain 1.
          auto halves = splitOn(spec, ':');
          if (halves.size() > 2) throw std::runtime_error("invalid --template slot: " + spec);
          auto list = splitOn(halves.size() > 1 ? halves[1] : "", '+');
          std::string text = readFile(halves[0]);
          for (size_t at = 0; at < list.size(); ++at) addPart(text, list[at], (int)at);
        }
      }
      if (!jobTemplates.empty()) {
        for (const auto& t : jobTemplates[k]) {
          addPart(t.text, "", t.chain, t.hasMapping ? &t.mapping : nullptr);
          described += (described.empty() ? "" : " + ") + t.label + " of chain " + std::to_string(t.chain + 1);
        }
      }
      if (k == 0) for (const auto& c : searchChains) {
        int at = templateQueryChain(c);
        auto it = hits.find(at);
        if (it == hits.end() || it->second.empty()) throw std::runtime_error("the search found no template for chain " + std::to_string(at + 1));
        const search::Hit& best = it->second[0];
        auto structures = search::fetchTemplates({best.target});
        auto st = structures.find(best.id);
        if (st == structures.end()) throw std::runtime_error("no structure came back for " + best.target);
        addPart(st->second, best.chain, at);
        described += (described.empty() ? "" : " + ") + std::string("search hit ") + best.target;
      }
      TemplateSlot slot = built.size() == 1 ? std::move(built[0].slot) : mergeAtom37Templates(built, L);
      // AlphaFold-Multimer pads uncovered chains with residue type 0; --template-pad=gap leaves them gaps.
      if (templatePad == "zero" && isMultimer) {
        for (size_t at = 0; at < chains.size(); ++at)
          if (!taken.count((int)at)) std::fill_n(slot.aatype.begin() + offsets[at], chains[at].size(), 0);
      }
      std::string label = slotCount == 1 ? "template" : "template " + std::to_string(k);
      out.said.push_back(label + ": " + described + ", " + std::to_string(slot.covered) + " residues, " + std::to_string(slot.atoms) + " atoms");
      aatype.insert(aatype.end(), slot.aatype.begin(), slot.aatype.end());
      positions.insert(positions.end(), slot.atomPositions.begin(), slot.atomPositions.end());
      mask.insert(mask.end(), slot.atomMask.begin(), slot.atomMask.end());
    }
    E.i("t/aatype", std::move(aatype));
    E.t("t/positions", std::move(positions));
    E.t("t/mask", std::move(mask));
    E.m("meta/templates", slotCount);
  }
  if (!weightsDir.empty()) {
    std::string w = weightsDir;
    while (!w.empty() && w.back() == '/') w.pop_back();
    std::string base = w.substr(w.rfind('/') == std::string::npos ? 0 : w.rfind('/') + 1);
    if (base.compare(0, 8, "weights-") == 0) base = base.substr(8);
    E.text("meta/model", base);
  }
  E.m("meta/tokens", L);
  E.m("meta/msa_rows", F.passes[0].centres);
  E.m("meta/extra_rows", F.passes[0].extras);
  E.m("meta/passes", (double)F.passes.size());
  out.said.push_back(std::to_string(L) + " residues, " + std::to_string(F.passes[0].centres) + " MSA rows, " + std::to_string(F.passes[0].extras)
                     + " extra, " + std::to_string(F.passes.size()) + " passes -> " + args.positional);
  return out;
}

}  // namespace lf
