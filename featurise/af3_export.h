// af3/export-model.mjs --no-weights, natively: a job (or a sequence) in, the AF3-lineage input out - the
// batch, the family's extras, the template passes and the PDB records - byte-identical to the JavaScript exporter
// (tools/check-native-featuriser.py holds it to that).
//
//   af3-featurise <out dir> --family=<model> (--job=<AF3 job.json> | --sequence=<A:B> [--kinds= --ligands= --modify=])
//                 [--max-msa=1024] [--seed=<the job's modelSeeds[0], else 20260831>] [--a3m=<one a chain> [--paired-a3m=...]]
//                 [--wide-tokens]   (boltz2: keep a modified residue's atoms past 24, for a port that reads any batch.dense)
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "af3_extras.h"
#include "cyclic.h"
#include "ccd.h"
#include "entries.h"
#include "featurise.h"
#include "job.h"
#include "msa.h"
#include "pdb.h"
#include "tables.h"
#include "search.h"
#include "helico_contacts.h"
#include "annotated_policy.h"
#include "chai_cyclic.h"
#include "simd_detect.h"
#if LF_PART_HAS(1)
#include "af3_weights.h"     // (dialectNamed: a family's own msaDepth)
#include "bioemu2_steering.h"   // (vdwRadii: one radius table, shared with bioemu2's steering)
#include "pairwise_bounds.h"
#include "boltz_affinity.h"
#include "chai_msa.h"
#include "boltz_pool.h"
#include "boltz_method.h"
#include "rf3_pool.h"
#include "protenix_pool.h"
#include "smiles_standardise.h"
#include "nucleo_templates.h"
#endif
#if LF_PART_HAS(1) || LF_PART_HAS(5)
#include "templates.h"
#endif

#if LF_PART_HAS(5)
#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_AF3_EXPORT_X86_AVX2
#define LF_AF3_EXPORT_X86_AVX2 0
#elif !defined(LF_AF3_EXPORT_X86_AVX2)
#define LF_AF3_EXPORT_X86_AVX2 1
#endif
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#define LF_AF3_EXPORT_ARM_NEON 1
#include <arm_neon.h>
#else
#define LF_AF3_EXPORT_ARM_NEON 0
#endif
#endif

namespace lf {

#if LF_PART_HAS(5)
namespace af3_export_detail {

#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
inline bool hasAvx2() noexcept { return lf::detail::hasAvx2(); }

template <bool Stream>
__attribute__((target("avx2")))
inline void fillEmptyPairs0Avx2(int* ip, float* vp, size_t lo, size_t hi) noexcept {
  const __m256i vi = _mm256_set1_epi32(-1);
  const __m256 vf = _mm256_setzero_ps();
  size_t r = lo;
  if constexpr (Stream) {
    while (r < hi && (r & 7u) != 0u) { ip[r] = -1; vp[r] = 0.0f; ++r; }
  }
  for (; r + 8 <= hi; r += 8) {
    if constexpr (Stream) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(ip + r), vi);
      _mm256_stream_ps(vp + r, vf);
    } else {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(ip + r), vi);
      _mm256_storeu_ps(vp + r, vf);
    }
  }
  for (; r < hi; ++r) { ip[r] = -1; vp[r] = 0.0f; }
  if constexpr (Stream) {
    _mm_sfence();
  }
}

template <bool Stream>
__attribute__((target("avx2")))
inline void fillEmptyPairs1Avx2(int* ip, float* vp, size_t lo, size_t hi, int c0) noexcept {
  const __m256i vi = _mm256_set1_epi32(c0);
  const __m256 vf = _mm256_set1_ps(1.0f);
  size_t r = lo;
  if constexpr (Stream) {
    while (r < hi && (r & 7u) != 0u) { ip[r] = c0; vp[r] = 1.0f; ++r; }
  }
  for (; r + 8 <= hi; r += 8) {
    if constexpr (Stream) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(ip + r), vi);
      _mm256_stream_ps(vp + r, vf);
    } else {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(ip + r), vi);
      _mm256_storeu_ps(vp + r, vf);
    }
  }
  for (; r < hi; ++r) { ip[r] = c0; vp[r] = 1.0f; }
  if constexpr (Stream) {
    _mm_sfence();
  }
}

template <bool Stream>
__attribute__((target("avx2")))
inline void fillEmptyPairs2Avx2(int* ip, float* vp, size_t lo, size_t hi, int c0, int c1) noexcept {
  const __m256i vi = _mm256_setr_epi32(c0, c1, c0, c1, c0, c1, c0, c1);
  const __m256 vf = _mm256_set1_ps(1.0f);
  size_t r = lo;
  if constexpr (Stream) {
    while (r < hi && (r & 3u) != 0u) {
      ip[r * 2 + 0] = c0; ip[r * 2 + 1] = c1;
      vp[r * 2 + 0] = 1.0f; vp[r * 2 + 1] = 1.0f;
      ++r;
    }
  }
  for (; r + 4 <= hi; r += 4) {
    if constexpr (Stream) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(ip + r * 2), vi);
      _mm256_stream_ps(vp + r * 2, vf);
    } else {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(ip + r * 2), vi);
      _mm256_storeu_ps(vp + r * 2, vf);
    }
  }
  for (; r < hi; ++r) {
    ip[r * 2 + 0] = c0; ip[r * 2 + 1] = c1;
    vp[r * 2 + 0] = 1.0f; vp[r * 2 + 1] = 1.0f;
  }
  if constexpr (Stream) {
    _mm_sfence();
  }
}

template <bool Stream>
__attribute__((target("avx2")))
inline void coverageMaskRowsAvx2(float* dst, const float* cv, int tokens, size_t lo, size_t hi) noexcept {
  for (size_t i = lo; i < hi; ++i) {
    const float ci = cv[i];
    const __m256 vCi = _mm256_set1_ps(ci);
    float* row = dst + i * (size_t)tokens;
    int j = 0;
    if constexpr (Stream) {
      while (j < tokens && ((reinterpret_cast<uintptr_t>(row + j) & 31u) != 0u)) {
        row[j] = ci * cv[j];
        ++j;
      }
    }
    for (; j + 8 <= tokens; j += 8) {
      const __m256 prod = _mm256_mul_ps(vCi, _mm256_loadu_ps(cv + j));
      if constexpr (Stream) {
        _mm256_stream_ps(row + j, prod);
      } else {
        _mm256_storeu_ps(row + j, prod);
      }
    }
    for (; j < tokens; ++j) row[j] = ci * cv[j];
  }
  if constexpr (Stream) {
    _mm_sfence();
  }
}
#endif

#if LF_AF3_EXPORT_ARM_NEON
inline void fillEmptyPairs0Neon(int* ip, float* vp, size_t lo, size_t hi) noexcept {
  const int32x4_t vi = vdupq_n_s32(-1);
  const float32x4_t vf = vdupq_n_f32(0.0f);
  size_t r = lo;
  for (; r + 4 <= hi; r += 4) {
    vst1q_s32(ip + r, vi);
    vst1q_f32(vp + r, vf);
  }
  for (; r < hi; ++r) { ip[r] = -1; vp[r] = 0.0f; }
}

inline void fillEmptyPairs1Neon(int* ip, float* vp, size_t lo, size_t hi, int c0) noexcept {
  const int32x4_t vi = vdupq_n_s32(c0);
  const float32x4_t vf = vdupq_n_f32(1.0f);
  size_t r = lo;
  for (; r + 4 <= hi; r += 4) {
    vst1q_s32(ip + r, vi);
    vst1q_f32(vp + r, vf);
  }
  for (; r < hi; ++r) { ip[r] = c0; vp[r] = 1.0f; }
}

inline void fillEmptyPairs2Neon(int* ip, float* vp, size_t lo, size_t hi, int c0, int c1) noexcept {
  const int32_t pairArr[4] = {c0, c1, c0, c1};
  const int32x4_t vi = vld1q_s32(pairArr);
  const float32x4_t vf = vdupq_n_f32(1.0f);
  size_t r = lo;
  for (; r + 2 <= hi; r += 2) {
    vst1q_s32(ip + r * 2, vi);
    vst1q_f32(vp + r * 2, vf);
  }
  for (; r < hi; ++r) {
    ip[r * 2 + 0] = c0; ip[r * 2 + 1] = c1;
    vp[r * 2 + 0] = 1.0f; vp[r * 2 + 1] = 1.0f;
  }
}

inline void coverageMaskRowsNeon(float* dst, const float* cv, int tokens, size_t lo, size_t hi) noexcept {
  for (size_t i = lo; i < hi; ++i) {
    const float ci = cv[i];
    const float32x4_t vCi = vdupq_n_f32(ci);
    float* row = dst + i * (size_t)tokens;
    int j = 0;
    for (; j + 4 <= tokens; j += 4) {
      vst1q_f32(row + j, vmulq_f32(vCi, vld1q_f32(cv + j)));
    }
    for (; j < tokens; ++j) row[j] = ci * cv[j];
  }
}
#endif

// Reusable scratch pool for RawSparseSink's pre-compact MAX_NZ buffers across sequential template passes,
// avoiding repeated multi- tens-of-MB mmap/munmap page-fault and TLB-shootdown churn when K < MAX_NZ.
struct SparseScratchPool {
  RawWords idx;
  RawWords val;
};

struct RawSparseSink {
  RawWords idx;
  RawWords val;
  SparseScratchPool* pool = nullptr;
  void alloc(size_t count, bool) {
    if (pool && pool->idx.size() == count && pool->val.size() == count) {
      idx = std::move(pool->idx);
      val = std::move(pool->val);
      return;
    }
    idx.allocate(count);
    val.allocate(count);
  }
  void reserveForAppend(size_t) {}
  void appendTile(const int*, const float*, size_t) {}
  bool directSerial() const noexcept { return true; }
  bool canStream32() const noexcept { return idx.aligned32() && val.aligned32(); }
  int* idxPtr() noexcept { return idx.asInt(); }
  float* valPtr() noexcept { return val.asFloat(); }
  void compact(size_t rows, int maxNz, int K) {
    if (K >= maxNz) return;
    const size_t newCount = rows * (size_t)K;
    RawWords newIdx(newCount);
    RawWords newVal(newCount);
    const int* srcI = idx.asInt();
    const float* srcV = val.asFloat();
    int* dstI = newIdx.asInt();
    float* dstV = newVal.asFloat();
    auto packFixed = [&](auto kTag, size_t lo, size_t hi) {
      constexpr size_t KW = decltype(kTag)::value;
      const size_t stride = (size_t)maxNz;
      for (size_t r = lo; r < hi; ++r) {
        std::memcpy(dstI + r * KW, srcI + r * stride, KW * sizeof(int));
        std::memcpy(dstV + r * KW, srcV + r * stride, KW * sizeof(float));
      }
    };
    auto pack = [&](size_t lo, size_t hi, size_t) {
      switch (K) {
        case 1: packFixed(std::integral_constant<size_t, 1>{}, lo, hi); break;
        case 2: packFixed(std::integral_constant<size_t, 2>{}, lo, hi); break;
        case 3: packFixed(std::integral_constant<size_t, 3>{}, lo, hi); break;
        case 4: packFixed(std::integral_constant<size_t, 4>{}, lo, hi); break;
        case 5: packFixed(std::integral_constant<size_t, 5>{}, lo, hi); break;
        case 6: packFixed(std::integral_constant<size_t, 6>{}, lo, hi); break;
        case 7: packFixed(std::integral_constant<size_t, 7>{}, lo, hi); break;
        default: {
          const size_t kw = (size_t)K;
          for (size_t r = lo; r < hi; ++r) {
            std::memcpy(dstI + r * kw, srcI + r * (size_t)maxNz, kw * sizeof(int));
            std::memcpy(dstV + r * kw, srcV + r * (size_t)maxNz, kw * sizeof(float));
          }
          break;
        }
      }
    };
    if (newCount >= (size_t)65536 && rows >= 1024) detail::parallelFor(rows, (size_t)16384, pack);
    else pack(0, rows, 0);
    if (pool) {
      pool->idx = std::move(idx);
      pool->val = std::move(val);
    }
    idx = std::move(newIdx);
    val = std::move(newVal);
  }
};

struct RawGeomSink {
  RawWords pbm, bbm, uv, bin;
  void alloc(size_t pairs, bool) {
    if (pairs > std::numeric_limits<size_t>::max() / 3) throw std::bad_alloc();
    pbm.allocate(pairs);
    bbm.allocate(pairs);
    uv.allocate(pairs * 3);
    bin.allocate(pairs);
  }
  bool directSerial() const noexcept { return true; }
  float* pbmPtr() noexcept { return pbm.asFloat(); }
  float* bbmPtr() noexcept { return bbm.asFloat(); }
  float* uvPtr() noexcept { return uv.asFloat(); }
  int* binPtr() noexcept { return bin.asInt(); }
  void appendTile(const float*, const float*, const float*, const int*, int) {}
};

inline void fillEmptySparseRaw(size_t pairs, const std::vector<int>& columns,
                               RawWords& idx, RawWords& val, int& K) {
  const size_t nCols = columns.size();
  K = std::max(1, (int)nCols);
  if (pairs > std::numeric_limits<size_t>::max() / (size_t)K) throw std::bad_alloc();
  const size_t totalWords = pairs * (size_t)K;
  idx.allocate(totalWords);
  val.allocate(totalWords);
  if (pairs == 0) return;
  int* ip = idx.asInt();
  float* vp = val.asFloat();
  const bool usePar = totalWords >= (size_t)65536 && pairs >= 1024;
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = hasAvx2();
  const bool doStream = useAvx2 && totalWords >= (size_t)262144 && idx.aligned32() && val.aligned32();
#endif
  auto fillCols = [&](size_t lo, size_t hi, size_t) {
    if (nCols == 0) {
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
      if (doStream) { fillEmptyPairs0Avx2<true>(ip, vp, lo, hi); return; }
      if (useAvx2) { fillEmptyPairs0Avx2<false>(ip, vp, lo, hi); return; }
#elif LF_AF3_EXPORT_ARM_NEON
      fillEmptyPairs0Neon(ip, vp, lo, hi);
      return;
#endif
      std::fill(ip + lo, ip + hi, -1);
      std::fill(vp + lo, vp + hi, 0.0f);
    } else if (nCols == 1 && K == 1) {
      const int c0 = columns[0];
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
      if (doStream) { fillEmptyPairs1Avx2<true>(ip, vp, lo, hi, c0); return; }
      if (useAvx2) { fillEmptyPairs1Avx2<false>(ip, vp, lo, hi, c0); return; }
#elif LF_AF3_EXPORT_ARM_NEON
      fillEmptyPairs1Neon(ip, vp, lo, hi, c0);
      return;
#endif
      std::fill(ip + lo, ip + hi, c0);
      std::fill(vp + lo, vp + hi, 1.0f);
    } else if (nCols == 2 && K == 2) {
      const int c0 = columns[0], c1 = columns[1];
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
      if (doStream) { fillEmptyPairs2Avx2<true>(ip, vp, lo, hi, c0, c1); return; }
      if (useAvx2) { fillEmptyPairs2Avx2<false>(ip, vp, lo, hi, c0, c1); return; }
#elif LF_AF3_EXPORT_ARM_NEON
      fillEmptyPairs2Neon(ip, vp, lo, hi, c0, c1);
      return;
#endif
      for (size_t r = lo; r < hi; ++r) {
        ip[r * 2 + 0] = c0; ip[r * 2 + 1] = c1;
        vp[r * 2 + 0] = 1.0f; vp[r * 2 + 1] = 1.0f;
      }
    } else {
      for (size_t r = lo; r < hi; ++r) {
        for (int c = 0; c < (int)nCols; ++c) { ip[r * (size_t)K + (size_t)c] = columns[(size_t)c]; vp[r * (size_t)K + (size_t)c] = 1.0f; }
        for (int c = (int)nCols; c < K; ++c) { ip[r * (size_t)K + (size_t)c] = -1; vp[r * (size_t)K + (size_t)c] = 0.0f; }
      }
    }
  };
  if (usePar) detail::parallelFor(pairs, (size_t)16384, fillCols);
  else fillCols(0, pairs, 0);
}

inline RawWords fillChaiCoverageMaskRaw(const std::vector<float>& coverage, int tokens) {
  // Named apart on purpose: with the negative-count clause folded into the length
  // check, a negative count only reached the length check by (size_t) wraparound, so
  // a test for it could not tell the two refusals apart.
  if (tokens < 0)
    throw std::runtime_error("fillChaiCoverageMaskRaw: negative token count");
  if (coverage.size() < (size_t)tokens)
    throw std::runtime_error("fillChaiCoverageMaskRaw: coverage shorter than tokens");
  if (tokens > 0 && (size_t)tokens > std::numeric_limits<size_t>::max() / (size_t)tokens)
    throw std::runtime_error("fillChaiCoverageMaskRaw: token count squared overflows size_t");
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  RawWords mask(pairs);
  if (pairs == 0) return mask;
  float* dst = mask.asFloat();
  const float* cv = coverage.data();
  const bool usePar = pairs >= (size_t)65536 && tokens >= 32;
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = hasAvx2();
  const bool doStream = useAvx2 && pairs >= (size_t)262144 && mask.aligned32();
#endif
  auto fillCov = [&](size_t lo, size_t hi, size_t) {
#if LF_AF3_EXPORT_X86_AVX2 && !defined(__CUDACC__)
    if (doStream) { coverageMaskRowsAvx2<true>(dst, cv, tokens, lo, hi); return; }
    if (useAvx2) { coverageMaskRowsAvx2<false>(dst, cv, tokens, lo, hi); return; }
#elif LF_AF3_EXPORT_ARM_NEON
    coverageMaskRowsNeon(dst, cv, tokens, lo, hi);
    return;
#endif
    for (size_t i = lo; i < hi; ++i) {
      const float ci = cv[i];
      float* row = dst + i * (size_t)tokens;
      for (int j = 0; j < tokens; ++j) row[j] = ci * cv[j];
    }
  };
  if (usePar) detail::parallelFor((size_t)tokens, 16, fillCov);
  else fillCov(0, (size_t)tokens, 0);
  return mask;
}

}  // namespace af3_export_detail
#endif  // LF_PART_HAS(5)


struct Args {
  std::vector<std::string> list;
  std::string positional;
  explicit Args(const std::vector<std::string>& a) : list(a) {
    for (auto& s : a) if (s.compare(0, 2, "--") != 0) { positional = s; break; }
  }
  std::string option(const std::string& name, const std::string& fallback = "") const {
    std::string key = "--" + name + "=";
    for (auto& s : list) if (s.compare(0, key.size(), key) == 0) return s.substr(key.size());
    return fallback;
  }
  bool given(const std::string& name) const {      // (--name= counts: a value left empty is not a flag left out)
    const std::string key = "--" + name + "=";
    for (auto& s : list) if (s.compare(0, key.size(), key) == 0) return true;
    return false;
  }
  bool has(const std::string& flag) const {
    for (auto& s : list) if (s == "--" + flag) return true;
    return false;
  }
};

inline std::vector<std::string> splitOn(const std::string& s, char sep) {   // s.split(sep)
  std::vector<std::string> out;
  size_t start = 0, at;
  while ((at = s.find(sep, start)) != std::string::npos) { out.push_back(s.substr(start, at - start)); start = at + 1; }
  out.push_back(s.substr(start));
  return out;
}
inline std::vector<std::string> splitNonEmpty(const std::string& s, char sep) {   // .split(sep).filter(Boolean)
  std::vector<std::string> out;
  for (auto& p : splitOn(s, sep)) if (!p.empty()) out.push_back(p);
  return out;
}

inline int32_t int32Flag(const std::string& text, const char* flag) {
  int32_t value;
  const auto end = text.data() + text.size();
  auto r = std::from_chars(text.data(), end, value);
  if (r.ec != std::errc{} || r.ptr != end) throw std::runtime_error(std::string(flag) + ": expected an int32 in " + text);
  return value;
}

// one --modify entry, CODE@position[@chain]: the position from 1, the chain from 0. One that names no residue is refused
inline ChainModification modifySpec(const std::string& spec, const std::string& sequence) {
  const auto parts = splitOn(spec, '@'), chains = splitNonEmpty(sequence, ':');
  const double position = parts.size() > 1 ? jsNumberOf(parts[1]) : 0, chain = parts.size() > 2 ? jsNumberOf(parts[2]) : 0;
  if (!jsIsInteger(chain) || chain < 0 || chain > INT32_MAX || chain >= (double)chains.size() ||
      !jsIsInteger(position) || position < 1 || position > INT32_MAX || position > (double)chains[(size_t)chain].size())
    throw std::runtime_error("--modify=" + spec + " names no residue: CODE@<position, from 1>[@<chain number, from 0>]");
  return {(int)chain, position, parts[0]};
}

// the job's userCCD (each data_ block a component), then a built-in crosslinker bridge, then a local CCD when one is
// named (--ccd), else the RCSB through the cache
struct ComponentSource {
  std::map<std::string, Component> user;
  std::string file;                  // --ccd=<components.cif[.gz]>
  bool annotated = false;
  bool rdkitBonds = false;           // boltz2: the dictionary's bonds typed by RDKit's aromaticity
 private:
  mutable std::mutex resolvedMu_;
  mutable std::unordered_map<std::string, Component> resolvedCache_;
  mutable std::string cachedFile_;
  mutable bool cachedAnnotated_ = false;
  mutable bool cachedRdkit_ = false;
 public:
  explicit ComponentSource(const Args& args) : file(args.option("ccd")), annotated(args.has("annotated-topology")) {}
  void addUserCcd(const std::string& text) {
    {
      std::lock_guard<std::mutex> lk(resolvedMu_);
      resolvedCache_.clear();
    }
    for (const auto& block : splitCifDataBlocks(text)) {
      Component c = parseCcdComponent(block, annotated);
      c.fromUser = true;
      user[upper(c.code)] = std::move(c);
    }
  }
  Component get(const std::string& code) const {
    auto type = [&](Component c) {
      if (rdkitBonds) return chem::rdkitAromatic(std::move(c));
      return c;
    };
    auto it = user.find(upper(code));
    if (it != user.end()) return type(it->second);
    std::lock_guard<std::mutex> lk(resolvedMu_);
    if (cachedAnnotated_ != annotated || cachedRdkit_ != rdkitBonds || cachedFile_ != file) {
      resolvedCache_.clear();
      cachedAnnotated_ = annotated;
      cachedRdkit_ = rdkitBonds;
      cachedFile_ = file;
    }
    auto cit = resolvedCache_.find(code);
    if (cit != resolvedCache_.end()) return cit->second;
    const auto* block = crosslinkerComponent(code);
    Component resolved = type(parseCcdComponent(block ? *block :
        (file.empty() ? ccdText(code) : ccdFileText(file, code)), annotated));
    resolvedCache_.emplace(code, resolved);
    return resolved;
  }
};

// what follows a --template part's "@"
inline int templateQueryChain(const std::string& text) {
  const double chain = jsNumberOf(text);
  if (!jsIsInteger(chain) || chain < 0 || chain >= INT32_MAX)
    throw std::runtime_error("--template: \"@" + text + "\" is not a chain number, from 0 (as in a.pdb:A@0+b.pdb:A@1)");
  return (int)chain;
}

struct Af3Export {
  Entries entries;
  std::string pdb;          // template.pdb ("" when the writer could not)
  // components.txt: "<first token> <tokens> <CCD code>" for every ligand and modified residue - a PDB record has three
  // columns for its residue name, so template.pdb keeps A1J of A1J91, and the mmCIF writer takes the whole code here
  std::string components;
  std::vector<std::string> chainIds;   // chain_ids.txt: a job's chain ids in asym order (empty for a --sequence input)
  int tokens = 0;
  std::vector<std::string> said;   // what the JavaScript exporter prints (the worker reads template coverage off it)
  std::string searchA3m;           // one chain's searched alignment, as the search returned it (search.a3m)
  // a complex's searched alignment as the featuriser read it - its paired block (when there is one), its unpaired and
  // the unpaired rows its profile takes (search.paired.a3m, search.unpaired.a3m, search.profile.a3m): --searched=<dir>
  // reads them, or a monomer's search.a3m, back as the same alignment (train-rf3 re-featurises an entry per draw)
  bool searchBlocks = false, searchHasPaired = false;
  std::string searchPaired, searchUnpaired, searchProfile;
};

// The exporter's template stage: --template slots and the job's own templates, each part by buildTemplate (every
// chain's k-th in slot k, merged), rf3's stereocentres, then the embedder's passes - a repeat and an aatype each, and
// either a fused embedder's sparse feature rows or the nine-projection embedder's geometry - and their totals
// what --search found: the template hits by search chain, and which fold chain each search chain is
struct SearchState { bool searched = false; search::Hits hits; std::vector<int> proteinAt; };

struct TemplatePart { std::string text; std::shared_ptr<const std::string> sharedText; const std::string* textPtr = nullptr;
                      bool hasChain = false; std::string chain;
                      int queryChain = 0; std::string label;
                      bool hasMapping = false, coordinateTarget = false; std::vector<std::pair<int, int>> mapping; };

#if LF_PART_HAS(1) || LF_PART_HAS(5)
struct PrebuiltTemplatePart {
  size_t slotIdx = 0;
  std::optional<TemplateSlot> slot;
  std::string said;
  std::exception_ptr err;
};

inline std::optional<TemplateSlot> buildSingleTemplatePart(
    const TemplatePart& p, int k, const Batch& batch, const FamilyFlags& D,
    const std::vector<std::string>& chains,
    const std::vector<int>& tokenOfResidue,
    const std::vector<std::vector<int>>& residuesOfChain,
    std::string& saidOut) {
  const int tokens = batch.tokens;
  const bool atomisedShareTemplate = !D.rosettafold3TemplateFeatures;
  std::function<int(int)> tokenOf = [&, chain = p.queryChain](int residue) {
    if (chain < 0 || chain >= (int)residuesOfChain.size() || residue < 0 || residue >= (int)residuesOfChain[chain].size()) return -1;
    int r = residuesOfChain[chain][residue];
    return r >= 0 && r < (int)tokenOfResidue.size() ? tokenOfResidue[r] : -1;
  };
  BuildOptions o;
  if (p.sharedText) o.sharedText = p.sharedText;
  else if (p.textPtr) o.textPtr = p.textPtr;
  else o.textPtr = &p.text;
  o.chain = p.hasChain ? &p.chain : nullptr;
  o.query = p.queryChain >= 0 && p.queryChain < (int)chains.size() ? chains[p.queryChain] : "";
  o.tokens = tokens;
  o.tokenOf = &tokenOf;
  o.mapping = p.hasMapping ? &p.mapping : nullptr;
  if (D.rosettafold3TemplateFeatures) o.atomizedCenters = &batch.modifiedSpans;
  o.policy.modified = D.templateModified; o.policy.altlocFirst = D.templateAltlocFirst;
  o.policy.seqres = !D.templateResolvedOnly;   // (AF3 reads a template chain's whole sequence: an unresolved residue keeps its restype)
  // Authored coordinates bypass search-hit rewriting; OpenBind's restype policy is model-facing.
  if (p.coordinateTarget && o.policy.modified != 3) o.policy.modified = 0;
  // (Boltz-2 aligns a search hit or a job's template itself - colabfold-jax realigns every template but a coordinate target)
  o.policy.boltzOffsets = D.templateBoltzOffsets && !p.coordinateTarget;
  Built b = buildTemplate(o);
  if (b.dropped) {
    saidOut = "template " + std::to_string(k) + ": " + p.label + " dropped (" + b.dropReason + ")";
    return std::optional<TemplateSlot>();
  }
  // An atomised query residue's atom tokens all read that residue's template row: AF3 and Protenix gather template
  // features by standard_token_idxs, which repeats the residue's index for each of its atom tokens
  // (alphafold3/model/features.py:250,269; protenix/data/template/template_featurizer.py:205, the same line in
  // Mol-1 and OpenDDE). OpenFold3, IntelliFold and Chai-1 repeat it too; rf3 has its own rule (atomizedCenters).
  if (atomisedShareTemplate) for (int t = 0; t < tokens; ++t) {
    int r = batch.residueOfToken[t];
    if (r < 0 || tokenOfResidue[r] == t) continue;
    int first = tokenOfResidue[r], n = b.slot.slots;
    b.slot.aatype[t] = b.slot.aatype[first];
    std::copy_n(b.slot.atomMask.begin() + (size_t)first * n, n, b.slot.atomMask.begin() + (size_t)t * n);
    std::copy_n(b.slot.atomPositions.begin() + (size_t)first * n * 3, n * 3, b.slot.atomPositions.begin() + (size_t)t * n * 3);
  }
  saidOut = "template " + std::to_string(k) + ": " + p.label + " -> query chain " + std::to_string(p.queryChain) + ", "
            + std::to_string(b.residues) + "/" + std::to_string(b.of) + " residues"
            + (!p.hasMapping ? "" : o.policy.boltzOffsets ? " (aligned as Boltz-2 aligns it, not by the job's mapping)" : " (the job's mapping)");
  return std::optional<TemplateSlot>(std::move(b.slot));
}
// opendde_v2 (variants.h unknownMasked): OpenDDE 2.0.0's masked positions - a protein, RNA or DNA token whose residue
// is the unknown one (UNK 20, N/DN 30), not a ligand's or a modified residue's (data/inference/featurizer.py)
#endif  // LF_PART_HAS(1) || LF_PART_HAS(5)

inline std::vector<int> unknownMaskedTokens(const Batch& b) {
  if (b.tokens < 0)
    throw std::runtime_error("unknownMaskedTokens: negative token count");
  const size_t T = (size_t)b.tokens;
  if (b.isLigand.size() < T || b.isModified.size() < T || b.seqMask.size() < T ||
      b.isRna.size() < T || b.isDna.size() < T || b.aatype.size() < T)
    throw std::runtime_error("unknownMaskedTokens: token buffers shorter than tokens");
  std::vector<int> out;
  for (int t = 0; t < b.tokens; ++t) {
    if (b.isLigand[t] || b.isModified[t] || b.seqMask[t] == 0) continue;
    const bool nucleic = b.isRna[t] || b.isDna[t];
    if (nucleic ? b.aatype[t] == 30 : b.aatype[t] == UNK_AATYPE) out.push_back(t);
  }
  return out;
}
// ...and their MSA identity cleared (model_view.py sanitize_masked_external_features): every row GAP but the query's,
// which keeps its unknown; the profile rebuilt from that column, weighted by msa_mask as there; no deletions
inline void clearUnknownMsa(Batch& b, const std::vector<int>& masked) {
  if (b.tokens < 0)
    throw std::runtime_error("clearUnknownMsa: negative token count");
  if (b.sequences < 0)
    throw std::runtime_error("clearUnknownMsa: negative sequence count");
  if (masked.empty()) return;
  const size_t T = (size_t)b.tokens;
  const size_t S = (size_t)b.sequences;
  if (T > std::numeric_limits<size_t>::max() / (size_t)RESTYPES)
    throw std::runtime_error("clearUnknownMsa: profile buffer size overflow");
  if (S > 0 && T > std::numeric_limits<size_t>::max() / S)
    throw std::runtime_error("clearUnknownMsa: msa buffer size overflow");
  if (b.aatype.size() < T || b.deletionMean.size() < T)
    throw std::runtime_error("clearUnknownMsa: token buffers shorter than tokens");
  if (b.profile.size() < T * (size_t)RESTYPES)
    throw std::runtime_error("clearUnknownMsa: profile shorter than tokens * RESTYPES");
  const size_t cells = S * T;
  if (b.msa.size() < cells || b.msaMask.size() < cells || b.deletionMatrix.size() < cells)
    throw std::runtime_error("clearUnknownMsa: msa buffers shorter than sequences * tokens");
  for (int t : masked) {
    if (t < 0 || t >= b.tokens)
      throw std::runtime_error("clearUnknownMsa: masked token index out of range");
    if (b.aatype[t] < 0 || b.aatype[t] >= RESTYPES)
      throw std::runtime_error("clearUnknownMsa: aatype out of range");
  }
  for (int t : masked) {
    std::vector<float> count(RESTYPES, 0.f);
    float weight = 0;
    for (int row = 0; row < b.sequences; ++row) {
      size_t at = (size_t)row * T + (size_t)t;
      b.msa[at] = row == 0 ? (int8_t)b.aatype[t] : (int8_t)MSA_GAP;
      b.deletionMatrix[at] = 0;
      if (b.msaMask[at]) { count[(size_t)b.msa[at]] += 1.f; weight += 1.f; }
    }
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = count[k] / std::max(weight, 1.f);
    b.deletionMean[t] = 0;
  }
}

// --template-search-chains=<fold chain>,...: each index checked (exportAf3 asks before anything is searched)
inline std::vector<int> templateSearchChains(const Args& args) {
  std::vector<int> chains;
  for (auto& c : splitNonEmpty(args.option("template-search-chains"), ',')) {
    const double raw = jsNumberOf(c);
    if (!jsIsInteger(raw) || raw < 0 || raw >= INT32_MAX)
      throw std::runtime_error("--template-search-chains: invalid chain index \"" + c + "\"");
    chains.push_back((int)raw);
  }
  return chains;
}

// A flag whose value is never read - "--sandbox-paths=true" - was dropped in silence, so a job asking to be
// confined to its directory was prepared without that confinement and exited 0. templateSlots below refuses the
// mirror case, a valued flag written bare.
inline bool flagOnly(const Args& args, const std::string& name) {
  const std::string key = "--" + name + "=";
  for (const auto& s : args.list)
    if (s.compare(0, key.size(), key) == 0)
      throw std::runtime_error("--" + name + " takes no value (use --" + name + " on its own)");
  return args.has(name);
}

// --template-slots=N, as --max-msa is read: atoi took "abc" and "0x8" for 0, and the four slots a fold reads were kept
// of a job's eight, without a word
inline int templateSlots(const Args& args) {
  if (args.has("template-slots"))
    throw std::runtime_error("--template-slots expects a positive integer value (use --template-slots=<n>)");
  const int FOLD_SLOTS = 4;
  const std::string raw = args.option("template-slots");
  if (!args.given("template-slots")) return FOLD_SLOTS;   // (--template-slots= asked for a number, and said none)
  const double asked = jsFlagNumberOf(raw);
  if (!std::isfinite(asked) || asked < 1 || asked > INT32_MAX || asked != std::floor(asked))
    throw std::runtime_error("--template-slots=" + raw + ": want a whole number >= 1");
  return std::max(FOLD_SLOTS, (int)asked);
}

#if LF_PART_HAS(1) || LF_PART_HAS(5)
LF_PART_FN(5) void addTemplates(Af3Export& out, const Args& args, const Batch& batch, const FamilyFlags& D, const std::vector<std::string>& chains,
                         const std::vector<std::vector<JobTemplate>>& jobTemplates, const Expanded* request, const SearchState& found,
                         bool msaMode = false, std::vector<PrebuiltTemplatePart>* prebuiltJobParts = nullptr)
#if LF_PART_HAS(5)
{
  Entries& E = out.entries;
  // (--template-slots=N: a training entry's hits, more than the four slots a fold reads - train-of3 draws its four
  // from them a step; the divisor stays the four slots, N_TEMPLATES)
  const int N_TEMPLATES = 4;
  const int TEMPLATES = templateSlots(args);
  int tokens = batch.tokens;
  // which token each chain's residue occupies (a modified residue or ligand shifts them)
  std::vector<int> tokenOfResidue(batch.chainOfResidue.size(), -1);
  for (int t = 0; t < tokens; ++t) {
    int r = batch.residueOfToken[t];
    if (r >= 0 && tokenOfResidue[r] == -1) tokenOfResidue[r] = t;
  }
  std::vector<std::vector<int>> residuesOfChain;
  for (size_t r = 0; r < batch.chainOfResidue.size(); ++r) {
    int c = (int)batch.chainOfResidue[r];
    if ((int)residuesOfChain.size() <= c) residuesOfChain.resize(c + 1);
    residuesOfChain[c].push_back((int)r);
  }
  std::vector<float> sharedSameChainMask;
  auto ensureSharedMask = [&]() {
    if (sharedSameChainMask.empty() && tokens > 0)
      sharedSameChainMask = multichainMaskFor(batch.asymId, tokens, nullptr, false);
  };
  struct SlotMask { TemplateSlot slot; std::vector<float> ownMask; bool useSharedMask = false; };
  auto maskOf = [&](const SlotMask& sm) -> const std::vector<float>& {
    return sm.useSharedMask ? sharedSameChainMask : sm.ownMask;
  };
  std::vector<SlotMask> slots;
  auto buildPart = [&](const TemplatePart& p, int k) {
    std::string msg;
    auto res = buildSingleTemplatePart(p, k, batch, D, chains, tokenOfResidue, residuesOfChain, msg);
    if (!msg.empty()) out.said.push_back(std::move(msg));
    return res;
  };
  // --template=<file>:<chain>[@<query chain>], comma-separated slots, "+"-joined parts sharing one
  auto specs = splitNonEmpty(args.option("template"), ',');
  if ((int)specs.size() > TEMPLATES) throw std::runtime_error("at most " + std::to_string(TEMPLATES) + " template slots");
  if (!specs.empty()) {
    struct SpecPartItem {
      size_t slotIdx = 0;
      TemplatePart part;
      std::exception_ptr err;
    };
    struct SpecSlotInfo {
      bool packed = false;
      std::exception_ptr syntaxErr;
      size_t partBegin = 0, partEnd = 0;
    };
    std::vector<SpecSlotInfo> slotInfo(specs.size());
    std::vector<SpecPartItem> flatSpecs;
    std::unordered_map<std::string, std::pair<std::shared_ptr<const std::string>, std::exception_ptr>> loadedFiles;
    for (size_t k = 0; k < specs.size(); ++k) {
      // "+": one structure placing several chains, which may speak across them; "&": each chain's own template packed
      // into one slot as AF3 does, the cross-chain block masked (export-model.mjs says the same)
      bool packed = specs[k].find('&') != std::string::npos;
      slotInfo[k].packed = packed;
      slotInfo[k].partBegin = flatSpecs.size();
      if (packed && specs[k].find('+') != std::string::npos) {
        slotInfo[k].syntaxErr = std::make_exception_ptr(
            std::runtime_error("template slot " + std::to_string(k) + " joins parts with both \"+\" and \"&\""));
        slotInfo[k].partEnd = flatSpecs.size();
        continue;
      }
      for (auto& part : splitOn(specs[k], packed ? '&' : '+')) {
        auto at = part.find('@');
        std::string where = part.substr(0, at), target = at == std::string::npos ? "0" : part.substr(at + 1);
        size_t cut = where.rfind(':');
        // (as the JavaScript slices it: with no ":", the path loses its last character and the chain is all of it)
        std::string path = cut == std::string::npos ? where.substr(0, where.empty() ? 0 : where.size() - 1) : where.substr(0, cut);
        std::string chainId = cut == std::string::npos ? where : where.substr(cut + 1);
        SpecPartItem item;
        item.slotIdx = k;
        auto it = loadedFiles.find(path);
        if (it == loadedFiles.end()) {
          std::shared_ptr<const std::string> txt;
          std::exception_ptr fErr;
          try { txt = readTemplateFileCached(path); }
          catch (...) { fErr = std::current_exception(); }
          it = loadedFiles.emplace(path, std::make_pair(std::move(txt), fErr)).first;
        }
        if (it->second.second) {
          item.err = it->second.second;
        } else {
          item.part.sharedText = it->second.first;
          item.part.hasChain = !chainId.empty();
          item.part.chain = chainId;
          try {
            item.part.queryChain = templateQueryChain(target);
            // (a template aimed at a nucleic chain folded, exit 0: its protein letters were aligned to bases, A, C, G
            //  and T matching as Ala, Cys, Gly and Thr. A job's is refused in templateProblem, whose words these are)
            if (item.part.queryChain < (int)batch.chainKinds.size()
                && batch.chainKinds[(size_t)item.part.queryChain] != "protein")
              throw std::runtime_error("--template=" + part + ": Only a protein chain can take a template");
          }
          catch (...) { item.err = std::current_exception(); }
          item.part.label = path + " chain " + (item.part.hasChain ? chainId : "undefined");
        }
        flatSpecs.push_back(std::move(item));
      }
      slotInfo[k].partEnd = flatSpecs.size();
    }
    if (flatSpecs.size() >= 2) {
      std::vector<PrebuiltTemplatePart> built(flatSpecs.size());
      detail::parallelFor(flatSpecs.size(), 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t i = lo; i < hi; ++i) {
          built[i].slotIdx = flatSpecs[i].slotIdx;
          if (flatSpecs[i].err) { built[i].err = flatSpecs[i].err; continue; }
          try {
            built[i].slot = buildSingleTemplatePart(flatSpecs[i].part, (int)flatSpecs[i].slotIdx, batch, D, chains,
                                                    tokenOfResidue, residuesOfChain, built[i].said);
          } catch (...) {
            built[i].err = std::current_exception();
          }
        }
      });
      for (size_t k = 0; k < specs.size(); ++k) {
        if (slotInfo[k].syntaxErr) std::rethrow_exception(slotInfo[k].syntaxErr);
        std::vector<TemplateSlot> parts;
        for (size_t i = slotInfo[k].partBegin; i < slotInfo[k].partEnd; ++i) {
          if (built[i].err) std::rethrow_exception(built[i].err);
          if (!built[i].said.empty()) out.said.push_back(std::move(built[i].said));
          if (built[i].slot) parts.push_back(std::move(*built[i].slot));
        }
        if (parts.empty()) continue;   // (every part dropped by the model's template policy)
        TemplateSlot slot = parts.size() == 1 ? std::move(parts[0]) : mergeTemplateSlots(parts, !D.templateResolvedOnly);
        bool spanChains = parts.size() > 1 && !slotInfo[k].packed && !args.has("no-span-chains");
        if (spanChains) {
          std::vector<float> coverage = coverageOf(slot, tokens);
          slots.push_back({std::move(slot), multichainMaskFor(batch.asymId, tokens, &coverage, true), false});
        } else {
          ensureSharedMask();
          slots.push_back({std::move(slot), {}, true});
        }
      }
    } else {
      for (size_t k = 0; k < specs.size(); ++k) {
        if (slotInfo[k].syntaxErr) std::rethrow_exception(slotInfo[k].syntaxErr);
        std::vector<TemplateSlot> parts;
        for (size_t i = slotInfo[k].partBegin; i < slotInfo[k].partEnd; ++i) {
          if (flatSpecs[i].err) std::rethrow_exception(flatSpecs[i].err);
          if (auto one = buildPart(flatSpecs[i].part, (int)k)) parts.push_back(std::move(*one));
        }
        if (parts.empty()) continue;   // (every part dropped by the model's template policy)
        TemplateSlot slot = parts.size() == 1 ? std::move(parts[0]) : mergeTemplateSlots(parts, !D.templateResolvedOnly);
        bool spanChains = parts.size() > 1 && !slotInfo[k].packed && !args.has("no-span-chains");
        if (spanChains) {
          std::vector<float> coverage = coverageOf(slot, tokens);
          slots.push_back({std::move(slot), multichainMaskFor(batch.asymId, tokens, &coverage, true), false});
        } else {
          ensureSharedMask();
          slots.push_back({std::move(slot), {}, true});
        }
      }
    }
  }
  // a job's own templates: every chain's k-th in slot k, each with the job's mapping where it gives one
  std::vector<std::vector<TemplatePart>> extra;
  if (!jobTemplates.empty()) {
    if (!specs.empty()) throw std::runtime_error("the job carries its templates; --template would replace them");
    for (auto& list : jobTemplates) {
      std::vector<TemplatePart> parts;
      for (auto& t : list) {
        TemplatePart p;
        p.textPtr = &t.text; p.queryChain = t.chain; p.label = t.label; p.hasMapping = t.hasMapping; p.mapping = t.mapping;
        p.coordinateTarget = t.coordinateTarget;
        parts.push_back(p);
      }
      extra.push_back(parts);
    }
  }
  if (request)
    for (auto& [chain, t] : request->templates)
      if (t.kind != "upload" && !args.has("search-templates"))
        throw std::runtime_error("chain " + std::to_string(chain) + ": the job asks for a template search - run with --search-templates,"
                                 " or give the structure with --template=<file>:<chain>@<query chain>");
  // --search-templates: each protein chain's best four hits from the same search, every chain's k-th in slot k
  if (args.has("search-templates")) {
    if (!specs.empty() || !extra.empty()) throw std::runtime_error("--search-templates and other templates both name the slots");
    std::vector<std::pair<int, std::vector<search::Hit>>> perChain;
    std::vector<std::string> targets;
    for (auto& [at, hits] : found.hits) {
      std::vector<search::Hit> best(hits.begin(), hits.begin() + std::min<size_t>(TEMPLATES, hits.size()));
      perChain.push_back({at < (int)found.proteinAt.size() ? found.proteinAt[at] : at, best});
      for (auto& h : best) targets.push_back(h.target);
    }
    auto structures = search::fetchTemplates(targets);
    for (int k = 0; k < TEMPLATES; ++k) {
      std::vector<TemplatePart> parts;
      for (auto& [chain, hits] : perChain) {
        if (k >= (int)hits.size()) continue;
        auto it = structures.find(hits[k].id);
        if (it == structures.end()) throw std::runtime_error("no structure came back for " + hits[k].target);
        TemplatePart p;
        p.text = it->second; p.hasChain = true; p.chain = hits[k].chain; p.queryChain = chain; p.label = "search hit " + hits[k].target;
        parts.push_back(p);
      }
      if (!parts.empty()) extra.push_back(parts);
    }
    if (extra.empty()) out.said.push_back("search: no template hits");
  }
  // --template-search-chains: the page's "from the MSA search" - each listed chain's BEST hit, every chain's in ONE slot as AF3
  // packs a chain's first template (web/af3-model.js packTemplateSlots; a slot a chain refused six copies of a homomer)
  const std::vector<int> searchChains = templateSearchChains(args);
  if (!searchChains.empty()) {
    if (!found.searched) throw std::runtime_error("--template-search-chains needs --search: the hits come from that search");
    std::map<int, std::vector<search::Hit>> byChain;
    for (auto& [at, hits] : found.hits) byChain[at < (int)found.proteinAt.size() ? found.proteinAt[at] : at] = hits;
    std::vector<TemplatePart> parts;
    for (int chain : searchChains) {
      auto it = byChain.find(chain);
      if (it == byChain.end() || it->second.empty()) throw std::runtime_error("the search found no template for chain " + std::to_string(chain + 1));
      const search::Hit& best = it->second[0];
      auto structures = search::fetchTemplates({best.target});
      auto st = structures.find(best.id);
      if (st == structures.end()) throw std::runtime_error("no structure came back for " + best.target);
      TemplatePart p;
      p.text = st->second; p.hasChain = true; p.chain = best.chain; p.queryChain = chain; p.label = "search hit " + best.target;
      parts.push_back(p);
    }
    extra.push_back(parts);
  }
  if (prebuiltJobParts && !prebuiltJobParts->empty() && specs.empty() && !args.has("search-templates") && searchChains.empty()) {
    // Consume templates built concurrently during msaPacked allocation, preserving exact slot/part order & exception precedence.
    std::vector<std::vector<TemplateSlot>> bySlot(jobTemplates.size());
    for (auto& pb : *prebuiltJobParts) {
      if (pb.err) std::rethrow_exception(pb.err);
      if (!pb.said.empty()) out.said.push_back(std::move(pb.said));
      if (pb.slot) bySlot[pb.slotIdx].push_back(std::move(*pb.slot));
    }
    for (size_t k = 0; k < bySlot.size(); ++k) {
      auto& parts = bySlot[k];
      if (parts.empty()) continue;
      TemplateSlot slot = parts.size() == 1 ? std::move(parts[0]) : mergeTemplateSlots(parts, !D.templateResolvedOnly);
      ensureSharedMask();
      slots.push_back({std::move(slot), {}, true});
    }
  } else {
    struct FlatExtra { size_t slotIdx; const TemplatePart* part; };
    std::vector<FlatExtra> flat;
    for (size_t k = 0; k < extra.size(); ++k)
      for (const auto& p : extra[k]) flat.push_back({k, &p});
    const bool buildMaskTask = sharedSameChainMask.empty() && tokens > 0 && !flat.empty()
                               && (flat.size() >= 2 || (size_t)tokens * (size_t)tokens < (size_t)262144)
                               && flat.size() < detail::maxParallelThreads();
    if (flat.size() >= 2 || buildMaskTask) {
      std::vector<PrebuiltTemplatePart> built(flat.size());
      std::vector<float> preSharedMask;
      const size_t totalTasks = flat.size() + (buildMaskTask ? 1 : 0);
      detail::parallelFor(totalTasks, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t i = lo; i < hi; ++i) {
          if (i == flat.size()) {
            preSharedMask = multichainMaskFor(batch.asymId, tokens, nullptr, false);
            continue;
          }
          built[i].slotIdx = flat[i].slotIdx;
          try {
            built[i].slot = buildSingleTemplatePart(*flat[i].part, (int)flat[i].slotIdx, batch, D, chains,
                                                    tokenOfResidue, residuesOfChain, built[i].said);
          } catch (...) {
            built[i].err = std::current_exception();
          }
        }
      });
      std::vector<std::vector<TemplateSlot>> bySlot(extra.size());
      for (auto& pb : built) {
        if (pb.err) std::rethrow_exception(pb.err);
        if (!pb.said.empty()) out.said.push_back(std::move(pb.said));
        if (pb.slot) bySlot[pb.slotIdx].push_back(std::move(*pb.slot));
      }
      for (size_t k = 0; k < bySlot.size(); ++k) {
        auto& parts = bySlot[k];
        if (parts.empty()) continue;
        TemplateSlot slot = parts.size() == 1 ? std::move(parts[0]) : mergeTemplateSlots(parts, !D.templateResolvedOnly);
        if (!preSharedMask.empty() && sharedSameChainMask.empty()) sharedSameChainMask = std::move(preSharedMask);
        ensureSharedMask();
        slots.push_back({std::move(slot), {}, true});
      }
    } else {
      for (size_t k = 0; k < extra.size(); ++k) {
        std::vector<TemplateSlot> parts;
        for (auto& p : extra[k]) if (auto one = buildPart(p, (int)k)) parts.push_back(std::move(*one));
        if (parts.empty()) continue;
        TemplateSlot slot = parts.size() == 1 ? std::move(parts[0]) : mergeTemplateSlots(parts, !D.templateResolvedOnly);
        ensureSharedMask();
        slots.push_back({std::move(slot), {}, true});
      }
    }
  }
  int minAsym = 0, maxAsym = -1;
  for (int t = 0; t < tokens; ++t) {
    const int a = batch.asymId[t];
    if (t == 0 || a < minAsym) minAsym = a;
    if (t == 0 || a > maxAsym) maxAsym = a;
  }
  const bool fastAsym = minAsym >= 0 && maxAsym >= 0 && maxAsym < 4096;
  auto zeroUncoveredChains = [&](std::vector<int>& aatype) {
    if (fastAsym) {
      uint8_t stackCov[256];
      std::vector<uint8_t> heapCov;
      uint8_t* cov = nullptr;
      if (maxAsym < 256) {
        std::memset(stackCov, 0, (size_t)maxAsym + 1);
        cov = stackCov;
      } else {
        heapCov.assign((size_t)maxAsym + 1, 0);
        cov = heapCov.data();
      }
      for (int t = 0; t < tokens; ++t) if (aatype[t] != GAP_AATYPE) cov[batch.asymId[t]] = 1;
      for (int t = 0; t < tokens; ++t) if (!cov[batch.asymId[t]]) aatype[t] = 0;
    } else {
      std::unordered_set<int> coveredChains;
      for (int t = 0; t < tokens; ++t) if (aatype[t] != GAP_AATYPE) coveredChains.insert(batch.asymId[t]);
      for (int t = 0; t < tokens; ++t) if (!coveredChains.count(batch.asymId[t])) aatype[t] = 0;
    }
  };
  // Protenix (and Mol-1, OpenDDE: the same TemplateFeatureAssemblyLine) pads each CHAIN's templates to max_templates
  // before concatenating chains: a chain with no template is one GAP slot then zero (ALA) slots, and a chain with k
  // templates has zero slots after its k-th (protenix/data/template/template_featurizer.py:150-195,
  // template_utils.py:178-186; mol/data/template/template_featurizer.py:190; opendde ...:110)
  if (D.protenixTemplateSlots) for (size_t k = 1; k < slots.size(); ++k) {
    zeroUncoveredChains(slots[k].slot.aatype);
  }
  // opendde_v2: no template atoms at a masked position, and a template's restype UNK at a protein one - in its empty
  // slots too (2.0.0 sanitises after its dummy templates are built)
  const std::vector<int> masked = D.unknownMasked ? unknownMaskedTokens(batch) : std::vector<int>{};
  for (auto& sm : slots)
    for (int t : masked) {
      std::fill(sm.slot.atomMask.begin() + (size_t)t * sm.slot.slots, sm.slot.atomMask.begin() + (size_t)(t + 1) * sm.slot.slots, 0.f);
      std::fill(sm.slot.atomPositions.begin() + (size_t)t * sm.slot.slots * 3,
                sm.slot.atomPositions.begin() + (size_t)(t + 1) * sm.slot.slots * 3, 0.f);
      if (!batch.isRna[t] && !batch.isDna[t]) sm.slot.aatype[t] = UNK_AATYPE;
    }
  if (D.chiralCentres) addChiralCentres(E, batch);

  bool fused = D.fusedDistogramBins > 0 || D.boltz2TemplateFeatures || D.rosettafold3TemplateFeatures || D.hf3TemplateFeatures;
  int width = D.boltz2TemplateFeatures ? 109 : D.rosettafold3TemplateFeatures ? 66 : D.hf3TemplateFeatures ? 108
            : D.fusedDistogramBins > 0 ? D.fusedDistogramBins + 1 + 2 * D.fusedRestypes + 4 : 0;
  if ((int)slots.size() > TEMPLATES)
    throw std::runtime_error(std::to_string(slots.size()) + " template slots; every family folds with at most " + std::to_string(TEMPLATES));
  // a real slot's dense feature rows (fusedTemplateFeatures with a template)
  auto rowsFor = [&](const SlotMask& sm) {
    const auto& m = maskOf(sm);
    if (D.boltz2TemplateFeatures) return boltz2Rows(sm.slot, m, tokens);
    if (D.rosettafold3TemplateFeatures) return rosettafold3Rows(sm.slot, m, tokens);
    if (D.fusedDistogramBins <= 0) throw std::runtime_error("dialect.fusedTemplateLayout has no default");
    return protenixRows(sm.slot, m, tokens, D.fusedDistogramBins, D.fusedRestypes, width);
  };
  // the columns an empty slot sets (emptyTemplateColumns)
  auto emptyColumns = [&](bool useGap) {
    std::vector<int> columns;
    if (useGap) {
      if (D.emptyColumnsState != 2) throw std::runtime_error("dialect.emptyTemplateRestypeColumns has no default");
      columns = D.emptyColumns;
    } else if (D.fusedDistogramBins > 0 && D.emptyColumnsState != 1) {
      columns = {D.fusedDistogramBins + 1, D.fusedDistogramBins + 1 + D.fusedRestypes};
    }
    return columns;
  };
  struct Pass { int repeat; bool real = false; size_t slot = 0; int emptyAatype = 0; bool mean = false; };
  std::vector<Pass> passes;
  std::vector<size_t> meanPresent;            // rf3's one pass, every slot merged: dense, float32 as the JavaScript holds it
  size_t pairs = (size_t)tokens * tokens;
  if (D.templateFeatureMeanOnePass) {
    for (size_t k = 0; k < slots.size(); ++k)
      for (float v : slots[k].slot.atomMask) if (v > 0) { meanPresent.push_back(k); break; }
    passes.push_back({N_TEMPLATES, false, 0, 0, true});
  } else {
    for (size_t k = 0; k < slots.size(); ++k) passes.push_back({1, true, k, 0, false});
    int empty = N_TEMPLATES - (int)slots.size();
    if (empty > 0 && D.templateGapWhereNoAtoms) passes.push_back({empty, false, 0, 21, false});   // (openbind0: every empty slot GAP)
    // helixfold3: its no-MSA mode builds GAP-typed mock templates, every slot; its MSA pipeline (an alignment or a
    // template given) pads with AF3's zero slots, every non-protein token GAP (below)
    else if (slots.empty() && D.hf3EmptyTemplates && !msaMode) passes.push_back({empty, false, 0, 21, false});
    else if (slots.empty() && D.emptyTemplateGapAll) passes.push_back({empty, false, 0, 21, false});   // (opendde_v2: no template, all GAP)
    else if (empty > 0 && D.emptyTemplateAatype >= 0 && (slots.empty() || !D.protenixTemplateSlots)) {
      passes.push_back({1, false, 0, D.emptyTemplateAatype, false});
      if (empty > 1) passes.push_back({empty - 1, false, 0, 0, false});
    } else if (empty > 0) passes.push_back({empty, false, 0, 0, false});
  }
  // (helixfold3's MSA mode: a real RNA, DNA or ligand token reads GAP in every slot - pipeline_aa_utils
  // mock_msa_template_if_nonexist; colabfold-jax model_features.py empty_template_gap 'no_msa')
  auto hf3NonProtein = [&](int t) { return (batch.isRna[t] || batch.isDna[t] || batch.isLigand[t]) && batch.seqMask[t] > 0; };
  const bool geomEps = D.name == "intellifold2" || familyBase(D.name) == "opendde";
  struct BuiltPass {
    int repeatVal = 0;
    std::vector<int> aatype;
    bool hasFused = false;
    bool useVecFallback = false;
    af3_export_detail::RawSparseSink rawSink;
    std::vector<int> vecIdx;
    std::vector<float> vecVal;
    int K = 1;
    bool hasGeom = false;
    af3_export_detail::RawGeomSink rawGeom;
    bool hasChaiCov = false;
    RawWords chaiCov;
    std::exception_ptr err;
  };
  std::vector<BuiltPass> builtPasses(passes.size());
  size_t heavyPasses = 0;
  for (const auto& p : passes) if (fused || p.real) ++heavyPasses;
  auto computeOnePass = [&](size_t k, af3_export_detail::SparseScratchPool* scratchPool) {
    const Pass& p = passes[k];
    BuiltPass& bp = builtPasses[k];
    const bool covered = !((D.templateVisibilityByCoverage || D.chaiTemplates) && !p.real && !p.mean);
    bp.repeatVal = covered ? p.repeat : 0;
    if (p.real) {
      const TemplateSlot& slot = slots[p.slot].slot;
      bp.aatype = slot.aatype;
      if (!D.templateUncoveredChainGap) {
        // AF3 pads a chain this template does not cover with zeros (empty_template_features, _pad_to), not the gap; an
        // unaligned residue of a covered chain stays the gap. IntelliFold pads the same way
        zeroUncoveredChains(bp.aatype);
      }
      if (D.chaiTemplates || D.templateGapWhereNoAtoms)
        for (int t = 0; t < tokens; ++t) {
          bool any = false;
          for (int a = 0; a < batch.dense; ++a) if (slot.atomMask[(size_t)t * batch.dense + a] > 0) { any = true; break; }
          if (!any) bp.aatype[t] = 21;
        }
      if (D.hf3EmptyTemplates && msaMode) for (int t = 0; t < tokens; ++t) if (hf3NonProtein(t)) bp.aatype[t] = 21;
    } else {
      bp.aatype.assign(tokens, p.mean ? 0 : p.emptyAatype);
      for (int t : masked) if (!batch.isRna[t] && !batch.isDna[t]) bp.aatype[t] = UNK_AATYPE;
      if (D.hf3EmptyTemplates && msaMode) for (int t = 0; t < tokens; ++t) if (hf3NonProtein(t)) bp.aatype[t] = 21;
    }
    if (fused) {
      bp.hasFused = true;
      bp.rawSink.pool = scratchPool;
      if (D.hf3TemplateFeatures) {
        static const std::vector<float> none;
        sparseHf3RowsWithSink(p.real ? &slots[p.slot].slot : nullptr, bp.aatype, p.real ? maskOf(slots[p.slot]) : none, tokens, bp.rawSink, bp.K);
      } else if (p.mean) {
        if (meanPresent.empty()) {
          std::vector<int> columns = emptyColumns(false);
          std::sort(columns.begin(), columns.end());
          af3_export_detail::fillEmptySparseRaw(pairs, columns, bp.rawSink.idx, bp.rawSink.val, bp.K);
        } else if (D.rosettafold3TemplateFeatures) {
          std::vector<const TemplateSlot*> pSlots;
          std::vector<const std::vector<float>*> pMasks;
          pSlots.reserve(meanPresent.size());
          pMasks.reserve(meanPresent.size());
          for (size_t idxS : meanPresent) { pSlots.push_back(&slots[idxS].slot); pMasks.push_back(&maskOf(slots[idxS])); }
          sparseRosettafold3MeanRowsWithSink(pSlots, pMasks, tokens, bp.rawSink, bp.K);
        } else {
          bp.useVecFallback = true;
          std::vector<float> meanFeatures(pairs * (size_t)width, 0.0f);
          std::vector<float> row((size_t)width);
          for (size_t at = 0; at < meanPresent.size(); ++at) {
            FusedRows rows = rowsFor(slots[meanPresent[at]]);
            for (size_t r = 0; r < pairs; ++r) {
              if (meanFeatures[r * (size_t)width + 64] > 0) continue;
              std::fill(row.begin(), row.end(), 0.0f);
              rows.fill((int)(r / tokens), (int)(r % tokens), row);
              std::copy(row.begin(), row.end(), meanFeatures.begin() + r * (size_t)width);
            }
          }
          sparseRows([&](size_t r, std::vector<float>& d) { std::copy(meanFeatures.begin() + r * (size_t)width, meanFeatures.begin() + (r + 1) * (size_t)width, d.begin()); },
                     pairs, width, bp.vecIdx, bp.vecVal, bp.K);
        }
      } else if (p.real) {
        const auto& sm = slots[p.slot];
        const auto& m = maskOf(sm);
        if (D.boltz2TemplateFeatures) sparseBoltz2RowsWithSink(sm.slot, m, tokens, bp.rawSink, bp.K);
        else if (D.rosettafold3TemplateFeatures) sparseRosettafold3RowsWithSink(sm.slot, m, tokens, bp.rawSink, bp.K);
        else if (D.fusedDistogramBins <= 0) throw std::runtime_error("dialect.fusedTemplateLayout has no default");
        else sparseProtenixRowsWithSink(sm.slot, m, tokens, D.fusedDistogramBins, D.fusedRestypes, bp.rawSink, bp.K);
      } else {
        std::vector<int> columns = emptyColumns(p.emptyAatype != 0);
        std::sort(columns.begin(), columns.end());
        af3_export_detail::fillEmptySparseRaw(pairs, columns, bp.rawSink.idx, bp.rawSink.val, bp.K);
      }
      bp.rawSink.pool = nullptr;
    } else if (p.real) {
      bp.hasGeom = true;
      std::optional<TemplateSlot> modifiedRead;
      const TemplateSlot* readPtr = &slots[p.slot].slot;
      if (D.templateModified == 3) {
        modifiedRead = slots[p.slot].slot;   // (openbind0: a modified residue is typed UNK, its N, CA, C and CB in ALA's slots)
        std::replace(modifiedRead->aatype.begin(), modifiedRead->aatype.end(), UNK_AATYPE, 0);
        readPtr = &*modifiedRead;
      }
      templateGeometryWithSink(*readPtr, maskOf(slots[p.slot]), tokens, D.chaiTemplates, geomEps, bp.rawGeom);
      if (D.chaiTemplates) {
        // chai-1 masks each template's stack output by template_mask_i & template_mask_j (its trunk: template_input_masks
        // & token_pair_mask), template_mask = restype != gap - a resolved, aligned residue, the CB or not, and NO chain
        // term (the same-chain factor is only in its mask FEATURES). Resolved = has atoms here, as chai's own hit
        // sequence leaves the unresolved residues out.
        const auto coverage = coverageOf(slots[p.slot].slot, tokens);
        bp.hasChaiCov = true;
        bp.chaiCov = af3_export_detail::fillChaiCoverageMaskRaw(coverage, tokens);
      }
    }
  };
  if (pairs < (size_t)262144 && heavyPasses >= 2 && pairs > 0) {
    detail::parallelFor(passes.size(), 1, [&](size_t lo, size_t hi, size_t) {
      af3_export_detail::SparseScratchPool localPool;
      for (size_t k = lo; k < hi; ++k) {
        try { computeOnePass(k, &localPool); }
        catch (...) { builtPasses[k].err = std::current_exception(); }
      }
    });
  } else {
    af3_export_detail::SparseScratchPool sharedPool;
    for (size_t k = 0; k < passes.size(); ++k) computeOnePass(k, &sharedPool);
  }
  for (size_t k = 0; k < passes.size(); ++k) {
    BuiltPass& bp = builtPasses[k];
    if (bp.err) std::rethrow_exception(bp.err);
    std::string q = "template." + std::to_string(k);
    E.m(q + ".repeat", bp.repeatVal);
    E.i(q + ".aatype", std::move(bp.aatype));
    if (bp.hasFused) {
      if (bp.useVecFallback) {
        E.i(q + ".featuresIdx", std::move(bp.vecIdx));
        E.t(q + ".featuresVal", std::move(bp.vecVal));
      } else {
        E.iRaw(q + ".featuresIdx", std::move(bp.rawSink.idx));
        E.tRaw(q + ".featuresVal", std::move(bp.rawSink.val));
      }
      E.m(q + ".featuresK", bp.K);
    } else if (bp.hasGeom) {
      E.iRaw(q + ".distogramBin", std::move(bp.rawGeom.bin));
      E.m(q + ".distogramBins", 39);
      E.tRaw(q + ".pseudoBetaMask2d", std::move(bp.rawGeom.pbm));
      E.tRaw(q + ".unitVector", std::move(bp.rawGeom.uv));
      E.tRaw(q + ".backboneMask2d", std::move(bp.rawGeom.bbm));
      if (bp.hasChaiCov) E.tRaw(q + ".coverageMask2d", std::move(bp.chaiCov));
    }
  }
  E.m("template.passes", (double)passes.size());
  // the template term's divisor: AF3 divides by every slot; chai-1 and boltz2 by the templates they have (boltz2's
  // template_mask.any(...).sum().clamp(min=1), its empty slots weighed zero) - by four, boltz2's one template reached the
  // trunk at a quarter of native's amplitude (export-model.mjs)
  // chai-1 counts a slot only if it carries a template atom (as the JAX reference's `present`, from the atom mask): a
  // supplied template that aligns no resolved residue adds nothing and must not dilute the mean
  int live = 0;
  for (auto& sm : slots) live += std::any_of(sm.slot.atomMask.begin(), sm.slot.atomMask.end(), [](float a) { return a > 0; });
  E.m("template.templates", D.chaiTemplates ? std::max(1, std::min(N_TEMPLATES, live))
                          : D.templateVisibilityByCoverage ? std::max(1, std::min(N_TEMPLATES, (int)slots.size())) : N_TEMPLATES);
  E.m("template.featureWidth", width);
  E.flag("template.outerResidual", D.templateStackOuterResidual);
}
#else
;
#endif
#endif  // LF_PART_HAS(1) || LF_PART_HAS(5)

using ResidueNumbers = std::map<int, std::vector<int>>;

// Model positions and authored output labels are separate. JSON bonds/templates
// always address sequence positions; the shared adapter supplies topology-aware
// model positions without making author-label gaps imply missing residues.
inline ResidueNumbers residueNumbers(const Json& job, const std::string& field) {
  const Json* numbering = job.get(field);
  if (Json::absent(numbering)) return {};
  if (!numbering->isObject()) throw std::runtime_error(field + " must map chain IDs to residue numbers");
  const bool modelField = field == "modelResidueNumbering";
  std::map<int, std::vector<int>> byAsym;
  std::unordered_set<std::string> known;  // (a ligand's numbers are passed over, as before; a chain the job lacks is a mistake)
  int asym = 0;
  const Json* sequences = job.get("sequences");
  if (!sequences || !sequences->isArray()) throw std::runtime_error(field + ": expected sequences");
  for (auto& entry : sequences->a) {
    if (!entry.isObject() || entry.o.empty()) throw std::runtime_error(field + ": expected sequence entry object");
    const auto& kind = entry.o[0].first;
    const auto& body = entry.o[0].second;
    if (!body.isObject()) throw std::runtime_error(field + ": expected polymer body object");
    const Json* id = body.get("id");
    if (kind != "protein" && kind != "rna" && kind != "dna") {
      if (!Json::absent(id)) {
        if (id->isArray()) {
          for (const auto& chain : id->a) if (chain.isString()) known.insert(chain.s);
        } else if (id->isString()) {
          known.insert(id->s);
        }
      }
      continue;
    }
    if (Json::absent(id)) throw std::runtime_error(field + ": polymer entry is missing id");
    const Json* sequence = body.get("sequence");
    if (!sequence || !sequence->isString()) throw std::runtime_error(field + ": missing polymer sequence");
    const size_t residueCount = cleanSequence(sequence->s).size();
    const Json* singlePtr[1] = {id};
    const size_t nIds = id->isArray() ? id->a.size() : 1;
    for (size_t idIdx = 0; idIdx < nIds; ++idIdx) {
      const Json& chain = id->isArray() ? id->a[idIdx] : *singlePtr[0];
      if (!chain.isString()) throw std::runtime_error(field + ": polymer id must be a string");
      known.insert(chain.s);
      ++asym;
      const Json* values = numbering->get(chain.s);
      if (Json::absent(values)) continue;
      if (!values->isArray() || values->a.size() != residueCount)
        throw std::runtime_error(field + " length differs from sequence for " + chain.s);
      auto& numbers = byAsym[asym];
      numbers.reserve(values->a.size());
      std::unordered_set<int> seen;
      if (!modelField) seen.reserve(values->a.size());
      for (auto& value : values->a) {
        if (!value.isNumber() || !jsIsInteger(value.n))
          throw std::runtime_error(field + " must contain integers");
        if (modelField) {
          if (value.n < 1 || value.n > 99999)
            throw std::runtime_error(field + " must contain increasing integers in 1..99999");
          const int v = (int)value.n;
          if (!numbers.empty() && v <= numbers.back())
            throw std::runtime_error(field + " must contain increasing integers in 1..99999");
          numbers.push_back(v);
        } else {
          if (value.n < -9999 || value.n > 99999)
            throw std::runtime_error(field + " must contain distinct integers in -9999..99999");
          const int v = (int)value.n;
          if (!seen.insert(v).second)
            throw std::runtime_error(field + " must contain distinct integers in -9999..99999");
          numbers.push_back(v);
        }
      }
    }
  }
  for (const auto& [chainId, _] : numbering->o)
    if (!known.count(chainId)) throw std::runtime_error(field + ": no chain \"" + chainId + "\" in this job");
  return byAsym;
}

struct ResidueNumbering { ResidueNumbers model, output; };

inline ResidueNumbering readResidueNumbering(const Json& document, const Args& args) {
  if (document.isArray() && document.a.empty()) throw std::runtime_error("job JSON array is empty");
  const Json& job = document.isArray() ? document.a[0] : document;
  if (!job.isObject()) throw std::runtime_error("job JSON must be an object");
  if (job.get("_bondsAreTopology") && !args.has("annotated-topology"))
    throw std::runtime_error("_bondsAreTopology is reserved for prepare-input; use its featurise-flags.json");
  return {residueNumbers(job, "modelResidueNumbering"), residueNumbers(job, "residueNumbering")};
}

inline ResidueNumbering readResidueNumbering(const Args& args) {
  if (args.option("job").empty()) return {};
  return readResidueNumbering(parseJobJson(readFile(args.option("job"))), args);
}

// af3MsaFromA3m's checks of an alignment - every record's header, characters and width (parseA3m's), the first one the query -
// with nothing kept: used when af3MsaFromA3m is skipped because a family-native MSA pool replaces the AF3 MSA.
inline void validateAlignment(const Alignment& alignment, const std::vector<std::string>* columnKinds,
                                   const std::string& expectedQuery) {
  static const std::array<uint8_t, 256> RESIDUE = [] {
    std::array<uint8_t, 256> t{};
    for (char c : std::string("ACDEFGHIKLMNPQRSTVWYX-")) t[(unsigned char)c] = 1;
    return t;
  }();
  static const std::array<uint8_t, 256> ANY_RESIDUE = [] {
    std::array<uint8_t, 256> t{};
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = 1;
    t[(unsigned char)'-'] = 1;
    return t;
  }();
  const auto& allowedTbl = columnKinds != nullptr ? ANY_RESIDUE : RESIDUE;
  auto codeOf = [&](char ch, int column) {
    if (columnKinds == nullptr || (*columnKinds)[column] == "protein" ||
        ((*columnKinds)[column] != "rna" && (*columnKinds)[column] != "dna")) {
      int c = af3MsaCode(ch);
      return c >= 0 ? c : 20;
    }
    int c = nucleicMsaCode((*columnKinds)[column], ch);
    return c >= 0 ? c : 30;
  };
  auto checkBlock = [&](bool has, const std::string& text) {
    if (!has || trimWs(text).empty()) return;
    std::string firstSeq;
    std::string_view desc;
    size_t rows = 0, width = 0, letters = 0;     // (the record being read: its aligned columns, and all its characters)
    auto endRecord = [&]() {
      if (rows == 0) return;
      if (letters == 0) throw std::runtime_error("A3M sequence " + std::string(desc) + " is empty");
      if (rows == 1) {
        if (firstSeq.empty() || firstSeq.find('-') != std::string::npos)
          throw std::runtime_error("the first A3M sequence must be a non-empty, ungapped query");
      } else if (width != firstSeq.size()) {
        throw std::runtime_error("A3M row " + std::string(desc) + " has aligned length " + std::to_string(width) + "; expected " +
                                 std::to_string(firstSeq.size()));
      }
    };
    const char* data = text.data();
    for (size_t pos = 0; pos <= text.size();) {
      const void* nl = pos < text.size() ? std::memchr(data + pos, '\n', text.size() - pos) : nullptr;
      size_t s = pos, e = nl ? (size_t)((const char*)nl - data) : text.size();
      pos = e + 1;
      while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
      while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
      if (s == e || data[s] == '#') continue;
      if (data[s] == '>') {
        endRecord();
        ++s;
        while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
        if (s == e) throw std::runtime_error("A3M contains an empty FASTA header");
        desc = std::string_view(data + s, e - s);
        ++rows; width = letters = 0;
        continue;
      }
      if (rows == 0) throw std::runtime_error("A3M sequence data appears before the first FASTA header");
      letters += e - s;
      const char* p = data + s;
      const char* pe = data + e;
      while (p < pe) {
        const char* runEnd = detail::scanValidAlignedRun(p, pe, columnKinds != nullptr);
        const size_t runLen = (size_t)(runEnd - p);
        if (runLen > 0) {
          if (rows == 1) firstSeq.append(p, runLen);
          width += runLen;
          p = runEnd;
          if (p == pe) break;
        }
        unsigned char u = (unsigned char)*p++;
        if (u >= 'a' && u <= 'z') continue;
        if (u == '.') continue;   // Stockholm/Infernal insertion-column gap marker
        if (!columnKinds) {
          unsigned char to = u == 'B' ? 'D' : u == 'Z' ? 'E' : u == 'U' ? 'C' : (u == 'J' || u == 'O') ? 'X' : 0;
          if (to) u = to;
        }
        if (!allowedTbl[u]) {
          if (detail::isWsChar(u)) throw std::runtime_error("A3M sequence " + std::string(desc) + " contains whitespace");
          throw std::runtime_error("A3M sequence " + std::string(desc) + " contains invalid residue \"" + std::string(1, (char)u) + "\"");
        }
        if (rows == 1) firstSeq += (char)u;
        ++width;
      }
    }
    endRecord();
    if (rows == 0) throw std::runtime_error("A3M contains no sequences");
    if (columnKinds && firstSeq.size() != columnKinds->size())
      throw std::runtime_error("the alignment is " + std::to_string(firstSeq.size()) + " columns and its chains " + std::to_string(columnKinds->size()));
    if (firstSeq.size() != expectedQuery.size()) throw std::runtime_error("MSA query has wrong aligned length");
    for (size_t c = 0; c < firstSeq.size(); ++c)
      if (codeOf(firstSeq[c], (int)c) != codeOf(expectedQuery[c], (int)c)) throw std::runtime_error("MSA query is not its sequence");
  };
  if (alignment.blocks) {
    checkBlock(alignment.hasPaired, alignment.paired);
    checkBlock(alignment.hasUnpaired, alignment.unpaired);
    checkBlock(alignment.hasUnpairedProfile, alignment.unpairedProfile);
  } else {
    checkBlock(true, alignment.single);
  }
}

inline std::vector<int> numberedResidues(const Batch& batch, const ResidueNumbers& byAsym) {
  const auto& aid = batch.outputAsymId.empty() ? batch.asymId : batch.outputAsymId;
  if (batch.tokens < 0)
    throw std::runtime_error("numberedResidues: negative token count");
  if ((size_t)batch.tokens > aid.size() || (size_t)batch.tokens > batch.residueIndex.size())
    throw std::runtime_error("numberedResidues: batch token count exceeds asymId or residueIndex");
  auto numbers = batch.residueIndex;
  if (byAsym.empty()) return numbers;
  const int maxKey = byAsym.rbegin()->first;
  if (byAsym.begin()->first >= 0 && maxKey < 4096) {
    std::vector<const std::vector<int>*> flat((size_t)maxKey + 1, nullptr);
    for (const auto& [k, v] : byAsym) flat[(size_t)k] = &v;
    for (int t = 0; t < batch.tokens; ++t) {
      const int a = aid[t];
      if (a >= 0 && a <= maxKey && flat[(size_t)a]) {
        const int r = batch.residueIndex[t];
        if (r < 1 || (size_t)(r - 1) >= flat[(size_t)a]->size())
          throw std::runtime_error("numberedResidues: residueIndex out of range");
        numbers[t] = (*flat[(size_t)a])[(size_t)(r - 1)];
      }
    }
  } else {
    for (int t = 0; t < batch.tokens; ++t) {
      auto it = byAsym.find(aid[t]);
      if (it != byAsym.end()) {
        const int r = batch.residueIndex[t];
        if (r < 1 || (size_t)(r - 1) >= it->second.size())
          throw std::runtime_error("numberedResidues: residueIndex out of range");
        numbers[t] = it->second[(size_t)(r - 1)];
      }
    }
  }
  return numbers;
}

inline void applyOutputResidueNumbering(Batch& batch, Expanded& request, const ResidueNumbers& byAsym) {
  if (byAsym.empty()) return;
  batch.residueIndex = numberedResidues(batch, byAsym);
  for (auto& bond : request.bonds) for (auto* end : {&bond.from, &bond.to}) {
    if (end->asym == INT32_MAX)
      throw std::runtime_error("applyOutputResidueNumbering: bond asym overflows int32");
    auto it = byAsym.find(end->asym + 1);
    if (it != byAsym.end()) {
      if (end->residue < 1)
        throw std::runtime_error("applyOutputResidueNumbering: bond residue must be >= 1");
      if ((size_t)(end->residue - 1) >= it->second.size())
        throw std::runtime_error("applyOutputResidueNumbering: bond residue out of range");
      end->residue = it->second[(size_t)(end->residue - 1)];
    }
  }
}

#if LF_PART_HAS(1)
namespace detail {

// Validate a merged multi-chain A3M before chaiSplitMerged so ragged rows, interior whitespace,
// invalid characters, or an all-gap query row are never silently stripped or dropped with gap slices.
inline void validateMergedA3m(const std::string& text, size_t expectedCols) {
  const char* data = text.data();
  const size_t n = text.size();
  auto validateRange = [&](size_t rangeStart, size_t rangeEnd, bool checkFirstNonGap,
                           size_t& recCountOut, std::string& errOut) {
    bool inRec = false, hasNonGap = false;
    std::string_view desc;
    size_t rawLen = 0, cols = 0, records = 0;
    auto finish = [&]() -> bool {
      if (!inRec) return true;
      if (rawLen == 0) {
        errOut = "A3M sequence " + std::string(desc) + " is empty";
        return false;
      }
      if (cols != expectedCols) {
        errOut = "A3M row " + std::string(desc) + " has aligned length " + std::to_string(cols)
                 + "; expected " + std::to_string(expectedCols);
        return false;
      }
      if (checkFirstNonGap && records == 1 && !hasNonGap) {
        errOut = "A3M query row " + std::string(desc) + " contains only gaps";
        return false;
      }
      return true;
    };
    for (size_t pos = rangeStart; pos < rangeEnd;) {
      const void* nl = std::memchr(data + pos, '\n', rangeEnd - pos);
      const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : rangeEnd;
      size_t s = pos, e = lineEnd;
      if (s < e && isWsChar((unsigned char)data[s])) {
        while (s < e && isWsChar((unsigned char)data[s])) ++s;
      }
      if (e > s && isWsChar((unsigned char)data[e - 1])) {
        while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
      }
      pos = lineEnd < rangeEnd ? lineEnd + 1 : rangeEnd;
      if (s == e || data[s] == '#') continue;
      if (data[s] == '>') {
        if (!finish()) { recCountOut = records; return; }
        size_t ds = s + 1;
        while (ds < e && isWsChar((unsigned char)data[ds])) ++ds;
        if (ds == e) {
          errOut = "A3M contains an empty FASTA header";
          recCountOut = records;
          return;
        }
        desc = std::string_view(data + ds, e - ds);
        inRec = true;
        hasNonGap = false;
        rawLen = 0;
        cols = 0;
        ++records;
        continue;
      }
      if (!inRec) {
        errOut = "A3M sequence data appears before the first FASTA header";
        recCountOut = records;
        return;
      }
      const char* p = data + s;
      const char* const pe = data + e;
      while (p < pe) {
        const char* runEnd = detail::scanValidAlignedRun(p, pe, true);
        const size_t runLen = (size_t)(runEnd - p);
        if (runLen > 0) {
          cols += runLen;
          if (checkFirstNonGap && records == 1 && !hasNonGap) {
            for (const char* q = p; q < runEnd; ++q) {
              if (*q != '-') { hasNonGap = true; break; }
            }
          }
          p = runEnd;
          if (p == pe) break;
        }
        const char ch = *p++;
        if ((ch >= 'a' && ch <= 'z') || ch == '.') continue;
        if (isWsChar((unsigned char)ch)) {
          errOut = "A3M sequence " + std::string(desc) + " contains whitespace";
        } else {
          errOut = "A3M sequence " + std::string(desc) + " contains invalid residue \"" + std::string(1, ch) + "\"";
        }
        recCountOut = records;
        return;
      }
      rawLen += e - s;
    }
    (void)finish();
    recCountOut = records;
  };

  std::vector<size_t> cuts = chai_detail::partitionFastaChunks(data, n, 131072);
  if (!cuts.empty()) {
    // Reject non-comment data before the first '>' record.
    for (size_t pos = 0; pos < cuts[0];) {
      const void* nl = std::memchr(data + pos, '\n', cuts[0] - pos);
      const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : cuts[0];
      size_t s = pos, e = lineEnd;
      while (s < e && isWsChar((unsigned char)data[s])) ++s;
      while (e > s && isWsChar((unsigned char)data[e - 1])) --e;
      pos = lineEnd < cuts[0] ? lineEnd + 1 : cuts[0];
      if (s < e && data[s] != '#') throw std::runtime_error("A3M sequence data appears before the first FASTA header");
    }
    const size_t nChunks = cuts.size() - 1;
    std::vector<std::string> chunkErr(nChunks);
    detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t c = lo; c < hi; ++c) {
        size_t ignoredRecs = 0;
        validateRange(cuts[c], cuts[c + 1], c == 0, ignoredRecs, chunkErr[c]);
      }
    });
    for (const auto& err : chunkErr) {
      if (!err.empty()) throw std::runtime_error(err);
    }
    return;
  }

  size_t totalRecords = 0;
  std::string err;
  validateRange(0, n, true, totalRecords, err);
  if (!err.empty()) throw std::runtime_error(err);
  if (totalRecords == 0) throw std::runtime_error("A3M contains no sequences");
}

}  // namespace detail

inline std::string a3mQuery(const std::string& text) {
  bool inFirst = false;
  std::string query;
  const char* data = text.data();
  const size_t n = text.size();
  for (size_t pos = 0; pos < n;) {
    const void* nl = std::memchr(data + pos, '\n', n - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
    size_t s = pos, e = lineEnd;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd < n ? lineEnd + 1 : n;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      if (inFirst) break;
      size_t ds = s + 1;
      while (ds < e && detail::isWsChar((unsigned char)data[ds])) ++ds;
      if (ds == e) return {};
      inFirst = true;
      continue;
    }
    if (!inFirst) break;
    for (size_t k = s; k < e; ++k) {
      const char ch = data[k];
      if ((ch >= 'A' && ch <= 'Z') || ch == '-') query.push_back(ch);
      else if ((ch >= 'a' && ch <= 'z') || ch == '.') continue;
      else return {};
    }
  }
  return query;
}

namespace detail {

inline bool hasAtLeastTwoFasta(const std::string& text) {
  const char* d = text.data();
  const size_t n = text.size();
  int count = 0;
  for (size_t at = 0; at < n;) {
    const void* nl = std::memchr(d + at, '\n', n - at);
    const size_t end = nl ? (size_t)((const char*)nl - d) : n;
    size_t s = at;
    while (s < end && isWsChar((unsigned char)d[s])) ++s;
    if (s < end && d[s] == '>') {
      if (++count >= 2) return true;
    }
    if (!nl) break;
    at = end + 1;
  }
  return false;
}

// True iff line 0 is a strict ColabFold complex header: `#<posint>(,<posint>)*\t<posint>(,<posint>)*`
// with matching comma-separated counts and optional trailing CR/whitespace.
inline bool isColabFoldHeaderLine(const std::string& text, size_t* nextPosOut = nullptr) {
  const char* data = text.data();
  const size_t n = text.size();
  if (n < 4 || data[0] != '#') return false;
  const void* nl = std::memchr(data, '\n', n);
  const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
  size_t e = lineEnd;
  while (e > 0 && isWsChar((unsigned char)data[e - 1])) --e;
  auto parsePosIntList = [&](size_t& k, size_t limit, size_t& countOut) -> bool {
    countOut = 0;
    while (true) {
      size_t digits = 0;
      bool nonZero = false;
      while (k < limit && data[k] >= '0' && data[k] <= '9') {
        if (data[k] != '0') nonZero = true;
        ++digits;
        ++k;
      }
      if (digits == 0 || !nonZero) return false;
      ++countOut;
      if (k < limit && data[k] == ',') { ++k; continue; }
      return true;
    }
  };
  size_t k = 1, nLen = 0, nCopy = 0;
  if (!parsePosIntList(k, e, nLen)) return false;
  if (k >= e || data[k] != '\t') return false;
  ++k;
  if (!parsePosIntList(k, e, nCopy)) return false;
  if (k != e || nLen != nCopy) return false;
  if (nextPosOut) {
    if (!nl) return false;
    *nextPosOut = lineEnd + 1;
  }
  return true;
}

}  // namespace detail

// ColabFold's complex A3M ("#<lengths>\t<copies>", the paired block, then from ">101" each chain's own rows, padded with
// gaps) as that block and one alignment a chain. False, and nothing changed, for any other file. A file with no ">101"
// block is the paired block alone, each chain's own alignment its query (ColabFold's unserialize_msa reads it so): read
// as one unpaired text, each chain's rows were deduplicated apart and the pairing shifted (colabfold-a3m.js twin)
inline bool splitColabFoldA3m(std::vector<std::string>& unpaired, std::vector<std::string>& paired, const std::vector<std::string>& proteins) {
  if (unpaired.empty() || unpaired[0].empty()) return false;
  const std::string& text = unpaired[0];
  const char* data = text.data();
  const size_t n = text.size();
  // Line 0 must be a strict ColabFold #<lengths>\t<copies> header followed by a newline.
  size_t pos = 0;
  if (!detail::isColabFoldHeaderLine(text, &pos)) return false;
  // First non-blank, non-comment line after the '#' header must be the paired block header ">101\t102" (or ">101\t102\t...").
  bool foundPairedHeader = false;
  while (pos < n) {
    const void* nl = std::memchr(data + pos, '\n', n - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
    size_t s = pos, e = lineEnd;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd < n ? lineEnd + 1 : n;
    if (s == e || data[s] == '#') continue;
    const std::string_view sv(data + s, e - s);
    if (sv == ">101\t102" || (sv.size() > 8 && sv.substr(0, 9) == ">101\t102\t")) foundPairedHeader = true;
    break;
  }
  if (!foundPairedHeader) return false;
  // Locate the start of the unpaired per-chain block (first trimmed line equal to ">101").
  size_t ownStart = n;
  while (pos < n) {
    const size_t lineStart = pos;
    const void* nl = std::memchr(data + pos, '\n', n - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
    size_t s = pos, e = lineEnd;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd < n ? lineEnd + 1 : n;
    if (e - s == 4 && std::memcmp(data + s, ">101", 4) == 0) { ownStart = lineStart; break; }
  }
  const std::string query = a3mQuery(text);
  size_t totalProteinCols = 0;
  for (const auto& p : proteins) totalProteinCols += p.size();
  if (query.empty()) {
    detail::validateMergedA3m(text, totalProteinCols);
    throw std::runtime_error("ColabFold paired A3M query is empty");
  }
  if (query.find('-') != std::string::npos) {
    throw std::runtime_error("ColabFold paired A3M query contains gaps");
  }
  std::vector<int> lengths, ids;      // the chains that it covers (not the header's lengths, which a trimmed file may keep)
  size_t columns = 0;
  for (size_t c = 0; c < proteins.size() && columns < query.size(); ++c) {
    lengths.push_back((int)proteins[c].size()); ids.push_back((int)c + 1);
    columns += proteins[c].size();
  }
  if (columns != query.size()) return false;
  detail::validateMergedA3m(text, columns);
  std::string pairedBlock;
  if (ownStart < n) {
    pairedBlock = text.substr(0, ownStart);
  } else {
    pairedBlock = text;
    if (!pairedBlock.empty() && pairedBlock.back() != '\n') pairedBlock.push_back('\n');
  }
  std::string unpMerged;
  unpMerged.reserve(8 + query.size() + (n - ownStart));
  unpMerged.append(">query\n", 7);
  unpMerged.append(query);
  unpMerged.push_back('\n');
  if (ownStart < n) unpMerged.append(data + ownStart, n - ownStart);
  paired = {std::move(pairedBlock)};
  unpaired = chaiSplitMerged(unpMerged, lengths, ids);
  return true;
}

// the chains that a ColabFold A3M holds: each distinct one once, if that is its width (else all, for the query check to judge)
inline std::vector<std::string> colabFoldChains(const std::string& text, const std::vector<std::string>& proteins) {
  std::vector<std::string> distinct;
  size_t columns = 0;
  for (auto& p : proteins) if (!std::count(distinct.begin(), distinct.end(), p)) { distinct.push_back(p); columns += p.size(); }
  return detail::isColabFoldHeaderLine(text) && a3mQuery(text).size() == columns ? distinct : proteins;
}

// drop a merged split's leading all-gap record (another chain's query), preserving downstream query mismatch checks
inline std::string dropLeadingGapRow(const std::string& a3m, const std::string& sequence) {
  const char* data = a3m.data();
  const size_t n = a3m.size();
  bool inFirst = false, hasGap = false;
  size_t nextRecPos = n;
  for (size_t pos = 0; pos < n;) {
    const size_t lineStart = pos;
    const void* nl = std::memchr(data + pos, '\n', n - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
    size_t s = pos, e = lineEnd;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd < n ? lineEnd + 1 : n;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      if (inFirst) { nextRecPos = lineStart; break; }
      size_t ds = s + 1;
      while (ds < e && detail::isWsChar((unsigned char)data[ds])) ++ds;
      if (ds == e) return a3m;
      inFirst = true;
      continue;
    }
    if (!inFirst) return a3m;
    for (size_t k = s; k < e; ++k) {
      const char ch = data[k];
      if (ch == '-') hasGap = true;
      else if ((ch >= 'a' && ch <= 'z') || ch == '.') continue;
      else return a3m;
    }
  }
  if (!inFirst || !hasGap) return a3m;
  if (nextRecPos >= n) return ">query\n" + sequence + "\n";
  // Only prepend ">query\n<sequence>\n" when rest's first record has ambiguity-normalized aligned
  // columns matching sequence AND contains [a-z.] insertions (an insertion-bearing homolog whose
  // insertions would otherwise be dropped as row 0). A mismatched or gapped record is returned
  // as-is so downstream query validation (a3mQueryMatches / validateA3mQuery) rejects it instead
  // of fabricating a query.
  auto normProt = [](unsigned char c) -> char {
    const uint8_t to = detail::AMBIG_LUT[c];
    return to ? (char)to : (char)c;
  };
  std::string seqNorm;
  seqNorm.reserve(sequence.size());
  for (unsigned char c : sequence) seqNorm.push_back(normProt(c));
  std::string nextAligned;
  bool inNext = false, nextValid = true, nextHasIns = false;
  for (size_t pos = nextRecPos; pos < n;) {
    const void* nl = std::memchr(data + pos, '\n', n - pos);
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
    size_t s = pos, e = lineEnd;
    while (s < e && detail::isWsChar((unsigned char)data[s])) ++s;
    while (e > s && detail::isWsChar((unsigned char)data[e - 1])) --e;
    pos = lineEnd < n ? lineEnd + 1 : n;
    if (s == e || data[s] == '#') continue;
    if (data[s] == '>') {
      if (inNext) break;
      size_t ds = s + 1;
      while (ds < e && detail::isWsChar((unsigned char)data[ds])) ++ds;
      if (ds == e) { nextValid = false; break; }
      inNext = true;
      continue;
    }
    if (!inNext) { nextValid = false; break; }
    for (size_t k = s; k < e; ++k) {
      const unsigned char ch = (unsigned char)data[k];
      if ((ch >= 'A' && ch <= 'Z') || ch == '-') nextAligned.push_back(normProt(ch));
      else if ((ch >= 'a' && ch <= 'z') || ch == '.') nextHasIns = true;
      else { nextValid = false; break; }
    }
    if (!nextValid) break;
  }
  const std::string rest = a3m.substr(nextRecPos);
  if (nextValid && nextHasIns && nextAligned == seqNorm) return ">query\n" + sequence + "\n" + rest;
  return rest;
}

// the held chains' alignments (merged, or one each) as one for each protein chain: a copy takes its own chain's rows
inline void spreadOverCopies(std::vector<std::string>& a3ms, const std::vector<std::string>& held,
                             const std::vector<std::string>& proteins, bool keepGapRows = false,
                             bool alreadyValidated = false) {
  if (a3ms.empty() || held == proteins) return;
  if (held.empty()) throw std::runtime_error("spreadOverCopies: held chains must not be empty");
  if (a3ms.size() != 1 && a3ms.size() != held.size())
    throw std::runtime_error("spreadOverCopies: expected 1 merged A3M or one per held chain");
  std::vector<int> lengths, ids;
  size_t totalCols = 0;
  for (auto& p : held) { lengths.push_back((int)p.size()); ids.push_back((int)lengths.size()); totalCols += p.size(); }
  if (!alreadyValidated && a3ms.size() != held.size()) detail::validateMergedA3m(a3ms[0], totalCols);
  std::vector<std::string> own = a3ms.size() == held.size() ? a3ms : chaiSplitMerged(a3ms[0], lengths, ids, keepGapRows);
  if (own.size() != held.size())
    throw std::runtime_error("spreadOverCopies: split alignment count does not match held chains");
  if (!keepGapRows && a3ms.size() != held.size()) {
    for (size_t k = 0; k < own.size(); ++k) own[k] = dropLeadingGapRow(own[k], held[k]);
  }
  std::vector<std::string> expanded;
  expanded.reserve(proteins.size());
  for (auto& p : proteins) {
    const auto it = std::find(held.begin(), held.end(), p);
    if (it == held.end()) throw std::runtime_error("spreadOverCopies: protein chain not found in held chains");
    expanded.push_back(own[(size_t)(it - held.begin())]);
  }
  a3ms = std::move(expanded);
}

#if LF_PHYS_GUIDE
// The inter-chain covalent bonds the two models' samplers hold together: Boltz-2's
// ConnectionsPotential (boltz/model/potentials/potentials.py) and Protenix-2's
// InterchainBondPotential (protenix/tfg/potentials.py) agree on the term -
//
//   E = k * max(0, d - buffer),  k = 1,  buffer = 2.0 A
//
// a LINEAR flat bottom with an upper bound only, no lower bound, no union grouping and no
// negation, so each pair stands alone. Boltz keeps only bonds whose ends are in different
// chains (featurizerv2.py: `if connection["chain_1"] == connection["chain_2"]: continue`) and
// Protenix's interchain_bond_index is built the same way, so SAME-CHAIN BONDS ARE NOT STEERED -
// the models leave intra-chain geometry to the network.
//
// Emitted as dense atom slots, two a pair, the order boltz2ForcePairs above uses.
inline void interchainBondPairs(Batch& batch, const std::vector<DeclaredBond>& bonds, Af3Export& out) {
  auto& pairs = batch.connectedPairs;
  pairs.clear();
  if (std::none_of(bonds.begin(), bonds.end(), [](const DeclaredBond& b) { return b.from.asym != b.to.asym; })) return;
  const auto t = constraintTokens(batch);
  const int dense = batch.dense;
  const auto& nameChars = batch.refAtomNameChars;
  // Pack <= 4 non-zero AF3 atom-name chars (ord(c) - 32 in 1..255) into a uint32_t to avoid per-slot std::string allocs.
  auto packEndAtom4 = [](const std::string& s, uint32_t& packed) noexcept -> bool {
    if (s.empty() || s.size() > 4) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < s.size(); ++k) {
      const int c = (int)(unsigned char)s[k] - 32;
      if (c <= 0 || c > 255) return false;
      v |= ((uint32_t)c << (k * 8));
    }
    packed = v;
    return true;
  };
  auto packSlot4 = [&](int slot) noexcept -> uint32_t {
    const size_t base = (size_t)slot * 4;
    uint32_t v = 0;
    unsigned shift = 0;
    for (size_t k = 0; k < 4 && base + k < nameChars.size(); ++k) {
      const int c = nameChars[base + k];
      if (c > 0) {
        v |= ((uint32_t)(c & 0xff) << shift);
        shift += 8;
      }
    }
    return v;
  };
  auto packKey = [](int asym, int res) noexcept -> uint64_t {
    return ((uint64_t)(uint32_t)asym << 32) | (uint32_t)res;
  };
  std::unordered_map<uint64_t, size_t> firstModSpan;
  firstModSpan.reserve(batch.modifiedSpans.size());
  for (size_t idx = 0; idx < batch.modifiedSpans.size(); ++idx) {
    const auto& span = batch.modifiedSpans[idx];
    if (span.from < 0 || (size_t)span.from >= batch.asymId.size() || (size_t)span.from >= t.residue.size()) continue;
    firstModSpan.try_emplace(packKey(batch.asymId[span.from] - 1, t.residue[span.from]), idx);
  }
  std::unordered_map<uint64_t, int> firstTokByKey;
  const int safeTok = (int)std::min<size_t>((size_t)std::max(0, t.tokens),
                                            std::min(t.asym.size(), t.residue.size()));
  firstTokByKey.reserve((size_t)safeTok);
  for (int i = 0; i < safeTok; ++i) {
    if (t.asym[i] >= 0) firstTokByKey.try_emplace(packKey(t.asym[i], t.residue[i]), i);
  }
  // the dense slot an end names, or -1: its chain and residue pick the token, its name the slot
  auto slotOfEnd = [&](const BondEnd& e) {
    if (!e.hasAtom || e.atom.empty() || dense <= 0) return -1;
    const size_t uDense = (size_t)dense;
    const size_t maskSize = batch.refMask.size();
    // The model stores just four characters. A1234 and A123 collide in that
    // field. Use the original names for both layouts of a modified residue.
    auto mit = firstModSpan.find(packKey(e.asym, e.residue));
    if (mit != firstModSpan.end()) {
      const auto& span = batch.modifiedSpans[mit->second];
      const int count = span.oneToken ? dense : span.count;
      if (span.from < 0 || count <= 0 || (size_t)span.from > maskSize / uDense) return -1;
      const size_t base = (size_t)span.from * uDense;
      for (int k = 0; k < count && (size_t)k < span.atoms.size(); ++k) {
        const size_t uk = (size_t)k;
        if (!span.oneToken && uk > (maskSize - base) / uDense) break;
        const size_t slot = base + (span.oneToken ? uk : uk * uDense);
        if (slot >= maskSize || slot > (size_t)INT_MAX) break;
        if (batch.refMask[slot] && span.atoms[k].name == e.atom) return (int)slot;
      }
      return -1;
    }
    auto tit = firstTokByKey.find(packKey(e.asym, e.residue));
    if (tit == firstTokByKey.end()) return -1;
    uint32_t wantPacked = 0;
    const bool hasPacked = packEndAtom4(e.atom, wantPacked);
    for (int i = tit->second; i < safeTok; ++i) {
      if (t.asym[i] != e.asym || t.residue[i] != e.residue) continue;
      if ((size_t)i > maskSize / uDense) break;
      const size_t base = (size_t)i * uDense;
      if ((size_t)i < t.ligandAtom.size() && !t.ligandAtom[i].empty()) {
        if (t.ligandAtom[i] == e.atom && base < maskSize && base <= (size_t)INT_MAX && batch.refMask[base])
          return (int)base;
        continue;
      }
      if (!hasPacked) continue;
      for (int s = 0; s < dense; ++s) {
        const size_t slot = base + (size_t)s;
        if (slot >= maskSize || slot > (size_t)INT_MAX) break;
        if (batch.refMask[slot] && packSlot4((int)slot) == wantPacked) return (int)slot;
      }
    }
    return -1;
  };
  auto label = [&](const BondEnd& e) {
    const std::string chain = e.asym >= 0 && (size_t)e.asym < out.chainIds.size() && !out.chainIds[e.asym].empty()
        ? out.chainIds[e.asym] : "#" + std::to_string((long long)e.asym + 1);
    return chain + "/" + std::to_string(e.residue) + "/" + (e.hasAtom ? e.atom : "?");
  };
  for (const auto& b : bonds) {
    if (b.from.asym == b.to.asym) continue;          // (the models steer across chains alone)
    const int a = slotOfEnd(b.from), c = slotOfEnd(b.to);
    if (a < 0 || c < 0) {
      out.said.push_back("Skipped physical guidance for bond " + label(b.from) + " to " + label(b.to)
                         + " because the batch lacks a matching atom.");
      continue;
    }
    pairs.push_back((float)a); pairs.push_back((float)c);
  }
}
#endif

// Stereocentres and the handedness their reference conformer takes.
//
// 🔴 THERE IS A SECOND SOURCE FOR THESE FACTS. bioemu2_steering.h ligandTables() already builds
// chiral_atom_index / chiral_atom_orientations, stereo_bond_index / stereo_bond_orientations and
// planar_bond_index for BioEmu-2's steering, under Boltz's own names. It is not used here, by
// PLUMB's call (colabfold-agents#8, 8147025358): refPos covers every residue and ligand where
// ligandTables covers CCD ligands alone, and two paths would drift. Noted so the next person
// finds it rather than rediscovering it as I did. The two agree where they overlap - ligandTables
// marks a stereo bond trans by |phi| > pi/2, which is the rule below and the one Boltz's bounds
// imply.
//
// boltz/model/potentials/potentials.py ChiralAtomPotential and protenix/tfg/potentials.py's of
// the same name: a flat bottom on the SIGNED dihedral phi, bounded [buffer, +inf) where the
// reference sign is positive and (-inf, -buffer] where it is negative, k = 1. Boltz's buffer is
// 0.52360 rad. Protenix uses a projection with buffer 0.6155 and zero gradient weight.
//
// Boltz takes the first usable key per centre. Protenix receives one key per distinct sorted
// neighbour triple and wants the centre last. Measure the sign after this permutation.
//
// The orientation is measured on refPos, the reference conformer: the sign the dihedral takes
// there is the sign to keep. Boltz indexes from RDKit's chiral tags instead, so this is an
// equivalent constraint rather than the same table - it means "keep the reference handedness",
// which is what the potential is for.
inline void chiralGuidance(const std::vector<int>& chiralKeys, const std::vector<float>& refPos,
                           std::vector<float>& index, std::vector<float>& orient, bool protenix = false) {
  index.clear(); orient.clear();
#if LF_PHYS_GUIDE
  auto at = [&](int slot, int c) { return (double)refPos[(size_t)slot * 3 + (size_t)c]; };
  // the signed dihedral about the j-k axis, as DihedralPotential measures it
  auto phi = [&](const int* q) {
    double rij[3], rkj[3], rkl[3];
    for (int c = 0; c < 3; ++c) {
      rij[c] = at(q[0], c) - at(q[1], c);
      rkj[c] = at(q[2], c) - at(q[1], c);
      rkl[c] = at(q[2], c) - at(q[3], c);
    }
    auto cross = [](const double* a, const double* b, double* o) {
      o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
    };
    auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    double nijk[3], njkl[3], cr[3];
    cross(rij, rkj, nijk); cross(rkj, rkl, njkl); cross(nijk, njkl, cr);
    const double na = std::sqrt(dot(nijk, nijk)), nb = std::sqrt(dot(njkl, njkl));
    if (!(na > 0) || !(nb > 0)) return 0.0;
    double cosine = dot(nijk, njkl) / (na * nb);
    cosine = cosine < -1.0 + 1e-8 ? -1.0 + 1e-8 : (cosine > 1.0 - 1e-8 ? 1.0 - 1e-8 : cosine);
    const double sign = dot(rkj, cr) < 0 ? -1.0 : 1.0;
    return sign * std::acos(cosine);
  };
  int lastCentre = -1;
  for (size_t k = 0; k + 3 < chiralKeys.size(); k += 4) {
    const int* key = &chiralKeys[k];
    if (!protenix && key[0] == lastCentre) continue;
    const int centreLast[4] = {key[1], key[2], key[3], key[0]};
    const int* q = protenix ? centreLast : key;
    bool inRange = true;
    const size_t maxSlot = refPos.size() / 3;
    for (int c = 0; c < 4; ++c)
      if (q[c] < 0 || (size_t)q[c] >= maxSlot) inRange = false;
    if (!inRange) continue;
    const double p = phi(q);
    // A flat centre names no handedness, and it can read either 0 OR pi: both are the planar
    // arrangement, seen from the two sides (NOS, colabfold-agents#8, 8149785240).
    constexpr double LF_PI = 3.14159265358979323846;
    if (!(std::fabs(p) > 0.1)) continue;              // (an ideal centre measures 0.6155)
    if (std::fabs(std::fabs(p) - LF_PI) <= 0.1) continue;
    lastCentre = key[0];
    for (int c = 0; c < 4; ++c) index.push_back((float)q[c]);
    orient.push_back(p > 0 ? 1.f : -1.f);
  }
#else
  (void)chiralKeys; (void)refPos; (void)protenix;
#endif
}

// The stereo double bonds Boltz-2 holds cis or trans, with the geometry their reference
// conformer takes. boltz/model/potentials/potentials.py StereoBondPotential and
// protenix/tfg/potentials.py's of the same name: a flat bottom on |phi|, held in
// [pi - buffer, +inf) where the reference is trans and (-inf, buffer] where it is cis, k = 1.
// Both models use a 0.52360 rad buffer on this term.
//
// A ligand span and a modified span carry their own atom-level bonds, so the quadruple is found
// there: a double bond j=k, a substituent i on j and l on k, by lowest index so the choice is
// deterministic. The bond must be a BRIDGE - removing it separates j from k - which leaves out
// ring and aromatic double bonds, whose geometry is planarity rather than cis or trans.
//
// Both references use RDKit stereo tags. CompBond carries order alone, so this bridge rule
// remains an approximation, even when the orientation of a selected quadruple agrees.
inline void stereoGuidance(const Batch& batch, std::vector<float>& index, std::vector<float>& orient,
                           bool protenix = false) {
  index.clear(); orient.clear();
#if LF_PHYS_GUIDE
  const int dense = batch.dense;
  if (dense <= 0 || batch.refPos.empty()) return;
  const size_t maxSlot = batch.refPos.size() / 3;
  auto at = [&](size_t slot, int c) { return (double)batch.refPos[slot * 3 + (size_t)c]; };
  auto absPhi = [&](size_t a, size_t b2, size_t c2, size_t d) {
    double rij[3], rkj[3], rkl[3];
    for (int c = 0; c < 3; ++c) {
      rij[c] = at(a, c) - at(b2, c); rkj[c] = at(c2, c) - at(b2, c); rkl[c] = at(c2, c) - at(d, c);
    }
    auto cross = [](const double* u, const double* v, double* o) {
      o[0] = u[1] * v[2] - u[2] * v[1]; o[1] = u[2] * v[0] - u[0] * v[2]; o[2] = u[0] * v[1] - u[1] * v[0];
    };
    auto dot = [](const double* u, const double* v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; };
    double nijk[3], njkl[3];
    cross(rij, rkj, nijk); cross(rkj, rkl, njkl);
    const double na = std::sqrt(dot(nijk, nijk)), nb = std::sqrt(dot(njkl, njkl));
    if (!(na > 0) || !(nb > 0)) return -1.0;
    double cosine = dot(nijk, njkl) / (na * nb);
    cosine = cosine < -1.0 + 1e-8 ? -1.0 + 1e-8 : (cosine > 1.0 - 1e-8 ? 1.0 - 1e-8 : cosine);
    return std::acos(cosine);                       // (|phi|: AbsDihedralPotential's variable)
  };

  // Reusable scratch buffers across spans (0 per-span or per-bond heap allocations).
  std::vector<std::vector<int>> nb;
  std::vector<char> seen;
  std::vector<int> stack, ni, nl;
  // one span's double bonds, its atoms living at tokens [from, from + count), an atom a token
  auto spanBonds = [&](int from, int count, const std::vector<CompBond>& bonds) {
    if (bonds.empty() || count <= 0 || from < 0) return;
    if (protenix) {
      // geometry_featurizer.py skips the entire component if any element belongs to
      // METAL_ATOMIC_NUMBERS. This exclusion applies to residue geometry only.
      for (int k = 0; k < count; ++k) {
        const size_t slot = ((size_t)from + (size_t)k) * (size_t)dense;
        if (slot >= batch.refElement.size()) return;
        if (protenixGeometryMetal(batch.refElement[slot])) return;
      }
    }
    if (nb.size() < (size_t)count) nb.resize((size_t)count);
    for (int a = 0; a < count; ++a) nb[(size_t)a].clear();
    for (const auto& b : bonds) {
      if (b.from < 0 || b.to < 0 || b.from >= count || b.to >= count) continue;
      nb[(size_t)b.from].push_back(b.to); nb[(size_t)b.to].push_back(b.from);
    }
    for (const auto& b : bonds) {
      if (b.order != 2 || b.from < 0 || b.to < 0 || b.from >= count || b.to >= count) continue;
      if (protenix && b.stereo == 'N') continue;
      const int j = b.from, k = b.to;
      // a bridge: without this bond, is k still reachable from j? if so it is a ring bond
      seen.assign((size_t)count, 0);
      stack.clear();
      stack.push_back(j);
      seen[(size_t)j] = 1;
      bool ring = false;
      while (!stack.empty() && !ring) {
        const int cur = stack.back(); stack.pop_back();
        for (int n : nb[(size_t)cur]) {
          if ((cur == j && n == k) || (cur == k && n == j)) continue;   // (not across the bond itself)
          if (n == k) { ring = true; break; }
          if (!seen[(size_t)n]) { seen[(size_t)n] = 1; stack.push_back(n); }
        }
      }
      if (ring) continue;
      // the substituents either side, lowest index first, as both models order them
      ni.clear(); nl.clear();
      for (int n : nb[(size_t)j]) if (n != k) ni.push_back(n);
      for (int n : nb[(size_t)k]) if (n != j) nl.push_back(n);
      if (ni.empty() || nl.empty()) continue;       // (a terminal double bond names no geometry)
      std::sort(ni.begin(), ni.end());
      std::sort(nl.begin(), nl.end());
      const size_t quartets = (protenix && ni.size() == 2 && nl.size() == 2) ? 2 : 1;
      constexpr double halfPi = 1.5707963267948966;
      for (size_t q = 0; q < quartets; ++q) {
        const int i = ni[q], l = nl[q];
        const size_t si = ((size_t)from + (size_t)i) * (size_t)dense;
        const size_t sj = ((size_t)from + (size_t)j) * (size_t)dense;
        const size_t sk = ((size_t)from + (size_t)k) * (size_t)dense;
        const size_t sl = ((size_t)from + (size_t)l) * (size_t)dense;
        if (si >= maxSlot || sj >= maxSlot || sk >= maxSlot || sl >= maxSlot) continue;
        const double phi = absPhi(si, sj, sk, sl);
        if (phi < 0) continue;
        index.push_back((float)si); index.push_back((float)sj);
        index.push_back((float)sk); index.push_back((float)sl);
        orient.push_back((protenix ? phi >= halfPi : phi > halfPi) ? 1.f : 0.f);
      }
    }
  };
  for (const auto& sp : batch.ligandSpans) spanBonds(sp.from, sp.count, sp.bonds);
  for (const auto& sp : batch.modifiedSpans) if (!sp.oneToken) spanBonds(sp.from, sp.count, sp.bonds);
#else
  (void)batch; (void)index; (void)orient; (void)protenix;
#endif
}

// boltz2's PlanarBondPotential: the six atoms about a planar double bond, in [N, 6] order.
//
// Boltz finds them with an RDKit SMARTS, [C;X3;^2](*)(*)=[C;X3;^2](*)(*) (mmcif_with_constraints.py
// compute_flatness_constraints), and the potential builds two impropers from each match by index -
// [1,2,3,0] and [4,5,0,3] - then holds |dihedral| under 15 degrees. The order of the six atoms is
// therefore part of the constraint, not a presentation detail: on a twisted bond the eight possible
// orderings of one match give |dihedral| anywhere from 0.02 to 1.86 rad, against a 0.26 rad bound.
//
// There is no SMARTS engine here, so the match is reproduced from the component graph:
//
//   - a double bond whose two atoms are both carbon, neither aromatic (uppercase C in SMARTS is
//     the aliphatic one: a carbon in an aromatic ring is NOT matched, even across an exocyclic
//     double bond), each with exactly three connections and two other neighbours;
//   - the six atoms all distinct, as a match maps six distinct pattern atoms;
//   - the lower-indexed carbon first, and each carbon's two substituents in the order its bonds
//     appear, which is the order RDKit enumerates neighbours in.
//
// Hybridisation is not tested: ^2 follows from the rest on every CCD component, so nothing here has
// to perceive it. Checked against Boltz's own SMARTS over all 45,227 components of the dictionary -
// 1,229 carry a planar double bond. The export below omits components with unsupported elements.
inline void planarGuidance(const Batch& batch, std::vector<float>& index) {
  index.clear();
#if LF_PHYS_GUIDE
  const int dense = batch.dense;
  if (dense <= 0 || batch.refElement.empty()) return;

  static constexpr uint8_t kPlanarAllowedZ[54] = {
    0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1
  };
  const size_t maxSlot = batch.refPos.size() / 3;
  std::vector<std::vector<int>> nb;
  std::vector<char> aromatic;
  std::vector<int> ni, nl;
  auto spanBonds = [&](int from, int count, const std::vector<CompBond>& bonds) {
    if (bonds.empty() || count <= 0 || from < 0) return;
    // Whether a carbon is aromatic decides the match, and for boltz2 the dictionary's bonds are
    // re-typed by RDKit's perception first (chem::rdkitAromatic). That gives up on a component
    // holding anything but the organic elements, falling back to the CCD's own pdbx_aromatic_flag,
    // which is a different judgement: on HEM it marks one more double bond than RDKit does, and the
    // term would hold a bond flat that Boltz leaves alone. So such a component is left out whole.
    for (int k = 0; k < count; ++k) {
      const size_t slot = ((size_t)from + (size_t)k) * (size_t)dense;
      if (slot >= batch.refElement.size()) return;
      const int z = batch.refElement[slot];
      if (z < 1 || z > 53 || !kPlanarAllowedZ[z]) return;
    }
    if (nb.size() < (size_t)count) nb.resize((size_t)count);
    for (int a = 0; a < count; ++a) nb[(size_t)a].clear();
    aromatic.assign((size_t)count, 0);
    for (const auto& b : bonds) {
      if (b.from < 0 || b.to < 0 || b.from >= count || b.to >= count) continue;
      nb[(size_t)b.from].push_back(b.to); nb[(size_t)b.to].push_back(b.from);
      if (b.order == 4) { aromatic[(size_t)b.from] = 1; aromatic[(size_t)b.to] = 1; }
    }
    auto carbon = [&](int a) {
      const size_t slot = ((size_t)from + (size_t)a) * (size_t)dense;
      return slot < batch.refElement.size() && batch.refElement[slot] == 6;
    };
    for (const auto& b : bonds) {
      if (b.order != 2 || b.from < 0 || b.to < 0 || b.from >= count || b.to >= count) continue;
      const int j = b.from < b.to ? b.from : b.to, k = b.from < b.to ? b.to : b.from;
      if (!carbon(j) || !carbon(k)) continue;
      if (aromatic[(size_t)j] || aromatic[(size_t)k]) continue;   // (SMARTS C is aliphatic carbon)
      if (nb[(size_t)j].size() != 3 || nb[(size_t)k].size() != 3) continue;    // (X3)
      ni.clear(); nl.clear();
      for (int n : nb[(size_t)j]) if (n != k) ni.push_back(n);
      for (int n : nb[(size_t)k]) if (n != j) nl.push_back(n);
      if (ni.size() != 2 || nl.size() != 2) continue;
      const int six[6] = {j, ni[0], ni[1], k, nl[0], nl[1]};
      bool distinct = true;                                        // (a match maps six distinct atoms)
      for (int p = 0; p < 6 && distinct; ++p)
        for (int q = p + 1; q < 6; ++q) if (six[p] == six[q]) { distinct = false; break; }
      if (!distinct) continue;
      size_t slot[6];
      bool placed = true;
      for (int p = 0; p < 6; ++p) {
        slot[p] = ((size_t)from + (size_t)six[p]) * (size_t)dense;
        if (slot[p] >= maxSlot) { placed = false; break; }
      }
      if (!placed) continue;
      for (int p = 0; p < 6; ++p) index.push_back((float)slot[p]);
    }
  };
  for (const auto& sp : batch.ligandSpans) spanBonds(sp.from, sp.count, sp.bonds);
  for (const auto& sp : batch.modifiedSpans) if (!sp.oneToken) spanBonds(sp.from, sp.count, sp.bonds);
  if (!index.empty())
    std::printf("planar bonds: %zu double bond(s) held flat\n", index.size() / 6);
#else
  (void)batch; (void)index;
#endif
}

// Each dense slot's van der Waals radius, for boltz2's steric overlap term.
//
// boltz/model/potentials/potentials.py VDWOverlapPotential holds every cross-chain atom pair at or
// beyond (r_a + r_b) * (1 - 0.225), k = 1, weight 0.125 over the last 40% of the schedule and 0
// before, every fifth iteration. Protenix's VinaStericPotential is a different function on the same
// pairs - two Gaussians and a quadratic - so the two do NOT agree here, unlike the inter-chain bond.
//
// The radii are the port's own table, bioemu2_steering.h vdwRadii(), which already carries exactly
// Boltz's values (H 1.2, C 1.7, N 1.6, O 1.55, P 1.95, S 1.8). Reusing it keeps one source.
inline void vdwGuidance(const Batch& batch, std::vector<float>& radius) {
  radius.clear();
#if LF_PHYS_GUIDE
  if (batch.tokens <= 0 || batch.dense <= 0) return;
  if ((size_t)batch.tokens > std::numeric_limits<size_t>::max() / (size_t)batch.dense) return;
  const size_t slots = (size_t)batch.tokens * (size_t)batch.dense;
  if (batch.refElement.size() < slots || batch.refMask.size() < slots) return;
  const auto& table = bioemu2::vdwRadii();
  radius.assign(slots, 0.f);
  for (size_t s = 0; s < slots; ++s) {
    if (batch.refMask[s] == 0) continue;                 // (a padding slot holds no atom)
    const int z = batch.refElement[s];
    if (z >= 1 && z <= (int)table.size()) radius[s] = (float)table[(size_t)z - 1];
  }
#else
  (void)batch; (void)radius;
#endif
}

// boltz2's SymmetricChainCOMPotential: the chains that are copies of one entity, as pairs of the
// asym IDs the batch carries, in [2, P] order. Boltz pairs chain i with chain j, i < j, whenever
// their entity_id matches (featurizer.py), and the potential then holds the two centroids apart.
//
// A chain whose tokens disagree about their entity is left out rather than guessed at: Boltz's
// chains carry one entity each, so there is no matching pair for such a chain to belong to.
inline void symmetricChainGuidance(const Batch& batch, std::vector<float>& index) {
  index.clear();
#if LF_PHYS_GUIDE
  const int tokens = batch.tokens;
  if (tokens <= 0 || batch.asymId.size() < (size_t)tokens || batch.entityId.size() < (size_t)tokens) return;
  int minA = batch.asymId[0], maxA = batch.asymId[0];
  for (int t = 1; t < tokens; ++t) {
    const int a = batch.asymId[t];
    if (a < minA) minA = a;
    if (a > maxA) maxA = a;
  }
  std::vector<float> first, second;
  if (minA >= 0 && maxA < 4096) {
    std::vector<uint8_t> state((size_t)maxA + 1, 0);   // 0 unseen, 1 seen, 2 conflict
    std::vector<int> ent((size_t)maxA + 1, 0);
    for (int t = 0; t < tokens; ++t) {
      const int a = batch.asymId[t], e = batch.entityId[t];
      if (state[(size_t)a] == 0) {
        state[(size_t)a] = 1;
        ent[(size_t)a] = e;
      } else if (state[(size_t)a] == 1 && ent[(size_t)a] != e) {
        state[(size_t)a] = 2;
      }
    }
    for (int i = minA; i <= maxA; ++i) {
      if (state[(size_t)i] != 1 || ent[(size_t)i] < 0) continue;
      const int ei = ent[(size_t)i];
      for (int j = i + 1; j <= maxA; ++j)
        if (state[(size_t)j] == 1 && ent[(size_t)j] == ei) { first.push_back((float)i); second.push_back((float)j); }
    }
  } else {
    std::map<int, int> entityOf;
    for (int t = 0; t < tokens; ++t) {
      const auto it = entityOf.find(batch.asymId[t]);
      if (it == entityOf.end()) entityOf.emplace(batch.asymId[t], batch.entityId[t]);
      else if (it->second != batch.entityId[t]) it->second = -1;
    }
    for (auto i = entityOf.begin(); i != entityOf.end(); ++i) {
      if (i->second < 0) continue;
      for (auto j = std::next(i); j != entityOf.end(); ++j)
        if (j->second == i->second) { first.push_back((float)i->first); second.push_back((float)j->first); }
    }
  }
  if (first.empty()) return;                   // (nothing is a copy of anything: no pair to hold apart)
  index = std::move(first);
  index.insert(index.end(), second.begin(), second.end());
  std::printf("symmetric chains: %zu pair(s) of copies held apart\n", index.size() / 2);
#else
  (void)batch; (void)index;
#endif
}

// Protenix pairwise guidance: the distance interval every pair of atoms inside one component is
// held to. The sampler applies the preset buffers and the separate VDW clamp once per job.
//
// Three sources, each with its own walker below and all of them sharing emitPairwiseBounds:
// atomised CCD ligand spans, modified polymer residues, and SMILES ligands. A metal anywhere in a
// component takes the whole component out, as Protenix's own featuriser does.
inline void pairwiseGuidance(const Batch& batch, const ComponentSource& components,
                             std::vector<float>& index, std::vector<float>& lower,
                             std::vector<float>& upperBound, std::vector<float>& isBond,
                             std::vector<float>& isAngle) {
  index.clear(); lower.clear(); upperBound.clear(); isBond.clear(); isAngle.clear();
#if LF_PHYS_GUIDE
  if (batch.dense <= 0 || batch.tokens <= 0) return;
  auto isTrimmed = [](const std::string& s) noexcept {
    return !s.empty() && !detail::isWsChar((unsigned char)s.front()) && !detail::isWsChar((unsigned char)s.back());
  };
  // Cache only the component. Each occurrence has its own retained atoms and dense slot numbers.
  struct Source {
    std::unordered_map<std::string, size_t> atom;
    std::vector<int> element;
    bioemu2::tier2::Comp c;
    std::optional<bioemu2::ComponentBounds> bounds;
    bool metal = false;
    bool valid = false;
  };
  std::unordered_map<std::string, Source> cache;
  auto prepare = [&](const std::string& code, Source& src) {
    Component comp;
    try { comp = components.get(code); }
    catch (const std::runtime_error& e) {
      std::fprintf(stderr, "pairwise distances skipped %s (%s)\n", code.c_str(), e.what());
      return;
    }
    const auto& symbols = elementSymbols();
    auto& c = src.c;
    src.atom.reserve(comp.atoms.size());
    src.element.reserve(comp.atoms.size());
    c.names.reserve(comp.atoms.size());
    c.element.reserve(comp.atoms.size());
    c.xyz.reserve(comp.atoms.size());
    for (const auto& a : comp.atoms) {
      if (protenixGeometryMetal(a.element)) { src.metal = true; return; }
      const std::string name = isTrimmed(a.name) ? a.name : trimWs(a.name);
      if (name.empty() || !src.atom.emplace(name, c.names.size()).second ||
          a.element < 1 || (size_t)a.element > symbols.size()) return;
      src.element.push_back(a.element);
      c.names.push_back(name);
      c.element.push_back(upper(symbols[(size_t)a.element - 1]));
      c.xyz.push_back({a.x, a.y, a.z});
    }
    c.neighbours.resize(c.names.size());
    for (const auto& b : comp.bonds) {
      if ((size_t)b.from >= c.names.size() || (size_t)b.to >= c.names.size() || b.from == b.to) return;
      c.neighbours[(size_t)b.from].push_back(b.to);
      c.neighbours[(size_t)b.to].push_back(b.from);
    }
    src.valid = true;
  };

  struct ModCached {
    std::vector<CompAtom> refAtoms;
    std::vector<CompBond> refBonds;
    bioemu2::tier2::Comp c;
    std::optional<bioemu2::ComponentBounds> bounds;
    bool metal = false;
    bool valid = false;
  };
  auto sameModGraph = [](const ModCached& mc, const ModifiedSpan& sp) noexcept -> bool {
    if (mc.refAtoms.size() != sp.atoms.size() || mc.refBonds.size() != sp.bonds.size()) return false;
    for (size_t i = 0; i < sp.atoms.size(); ++i) {
      const auto &x = mc.refAtoms[i], &y = sp.atoms[i];
      if (x.element != y.element || x.name != y.name ||
          std::memcmp(&x.x, &y.x, sizeof(double)) != 0 ||
          std::memcmp(&x.y, &y.y, sizeof(double)) != 0 ||
          std::memcmp(&x.z, &y.z, sizeof(double)) != 0)
        return false;
    }
    for (size_t i = 0; i < sp.bonds.size(); ++i) {
      if (mc.refBonds[i].from != sp.bonds[i].from || mc.refBonds[i].to != sp.bonds[i].to) return false;
    }
    return true;
  };
  // Both queues point into these buckets until emission. Appending a new
  // geometry for the same code must preserve references to earlier ones.
  std::unordered_map<std::string, std::deque<ModCached>> modCache;

  struct SmilesEntry {
    bioemu2::tier2::Comp c;
    std::optional<bioemu2::ComponentBounds> bounds;
  };
  std::vector<SmilesEntry> smilesEntries;
  smilesEntries.reserve(batch.ligandSpans.size());

  struct EmitItem {
    const bioemu2::tier2::Comp* comp = nullptr;
    const std::optional<bioemu2::ComponentBounds>* bounds = nullptr;
    std::vector<int> slot;
  };
  struct BoundsTask {
    const bioemu2::tier2::Comp* comp = nullptr;
    std::optional<bioemu2::ComponentBounds>* out = nullptr;
  };
  std::vector<EmitItem> emitQueue;
  emitQueue.reserve(batch.ligandSpans.size() + batch.modifiedSpans.size());
  std::vector<BoundsTask> boundsTasks;

  size_t bounded = 0, smiles = 0, skipped = 0, metals = 0;
  std::vector<std::string> smilesNames;
  // A SMILES ligand has no dictionary entry to measure, so its bounds come from refPos, the
  // reference conformer the batch generated for it - the same conformer the chirality and stereo
  // tables above are read from, by PLUMB's call in colabfold-agents#8 (8147025358). Its bond graph
  // is the span's own.
  auto queueSmilesBounds = [&](const LigandSpan& span) {
    if (span.count < 2 || span.from < 0 || span.count > batch.tokens - span.from) return false;
    SmilesEntry se;
    auto& c = se.c;
    std::vector<int> slot((size_t)span.count, -1);
    const auto& symbols = elementSymbols();
    c.names.reserve((size_t)span.count);
    c.element.reserve((size_t)span.count);
    c.xyz.reserve((size_t)span.count);
    for (int k = 0; k < span.count; ++k) {
      const size_t flat = (size_t)(span.from + k) * batch.dense;
      if (flat >= batch.refMask.size() || flat >= batch.refElement.size() ||
          (flat * 3 + 2) >= batch.refPos.size()) return false;
      const int el = batch.refElement[flat];
      if (!batch.refMask[flat] || el < 1 || (size_t)el > symbols.size()) return false;
      if (protenixGeometryMetal(el)) return false;                 // (a metal takes the whole ligand out)
      if (flat > (size_t(1) << 24)) throw std::runtime_error("pairwise atom index exceeds float precision");
      c.names.push_back(std::to_string(k));
      c.element.push_back(upper(symbols[(size_t)el - 1]));
      c.xyz.push_back({(double)batch.refPos[flat * 3], (double)batch.refPos[flat * 3 + 1],
                       (double)batch.refPos[flat * 3 + 2]});
      slot[(size_t)k] = (int)flat;
    }
    c.neighbours.resize(c.names.size());
    for (const auto& b : span.bonds) {
      if (b.from < 0 || b.to < 0 || (size_t)b.from >= c.names.size() ||
          (size_t)b.to >= c.names.size() || b.from == b.to) return false;
      c.neighbours[(size_t)b.from].push_back(b.to);
      c.neighbours[(size_t)b.to].push_back(b.from);
    }
    smilesEntries.push_back(std::move(se));
    SmilesEntry& stored = smilesEntries.back();
    boundsTasks.push_back({&stored.c, &stored.bounds});
    emitQueue.push_back({&stored.c, &stored.bounds, std::move(slot)});
    return true;
  };

  for (const auto& span : batch.ligandSpans) {
    if (span.smiles || span.code.empty()) {
      if (queueSmilesBounds(span)) ++bounded;
      else { ++smiles; smilesNames.push_back(span.code.empty() ? "(unnamed)" : span.code); }
      continue;
    }
    if (span.count < 2) continue;
    auto [it, inserted] = cache.try_emplace(span.code);
    Source& src = it->second;
    if (inserted) prepare(span.code, src);
    if (src.metal) { ++metals; continue; }
    // Map every placed atom once. Unplaced dictionary atoms (e.g. leaving groups) are legal.
    std::vector<int> slot(src.element.size(), -1);
    bool ok = src.valid && span.from >= 0 && span.count <= batch.tokens - span.from &&
              span.atomNames.size() == (size_t)span.count;
    for (int k = 0; ok && k < span.count; ++k) {
      const std::string& rawName = span.atomNames[(size_t)k];
      auto a = isTrimmed(rawName) ? src.atom.find(rawName) : src.atom.find(trimWs(rawName));
      const size_t flat = (size_t)(span.from + k) * batch.dense;
      if (a == src.atom.end() || slot[a->second] >= 0 || flat >= batch.refMask.size() ||
          flat >= batch.refElement.size() || !batch.refMask[flat] ||
          batch.refElement[flat] != src.element[a->second]) { ok = false; break; }
      if (flat > (size_t(1) << 24)) throw std::runtime_error("pairwise atom index exceeds float precision");
      slot[a->second] = (int)flat;
    }
    if (!ok) {
      ++skipped;
      std::fprintf(stderr, "pairwise distances skipped %s at token %d (component or atom mismatch)\n",
                   span.code.c_str(), span.from);
      continue;
    }

    if (!src.bounds) {
      src.bounds.emplace();
      boundsTasks.push_back({&src.c, &src.bounds});
    }
    emitQueue.push_back({&src.c, &src.bounds, std::move(slot)});
    ++bounded;
  }
  // Non-standard polymer residues. Memoized across identical modified-residue graphs (e.g. repeated SEP/TPO/HYP).
  size_t modified = 0, modSkipped = 0, modMetals = 0;
  std::vector<std::string> modNames;
  for (const auto& span : batch.modifiedSpans) {
    if (span.standard) continue;
    ++modified;
    const int count = span.oneToken ? 1 : span.count;
    const bool spanInRange = span.from >= 0 && count > 0 && count <= batch.tokens - span.from && !span.atoms.empty();
    ModCached* mcPtr = nullptr;
    if (spanInRange) {
      auto& bucket = modCache[span.code];
      for (auto& entry : bucket) {
        if (sameModGraph(entry, span)) { mcPtr = &entry; break; }
      }
      if (!mcPtr) {
        bucket.emplace_back();
        ModCached& mc = bucket.back();
        mc.refAtoms = span.atoms;
        mc.refBonds = span.bonds;
        const auto& symbols = elementSymbols();
        std::unordered_map<std::string, size_t> byName;
        byName.reserve(span.atoms.size());
        mc.c.names.reserve(span.atoms.size());
        mc.c.element.reserve(span.atoms.size());
        mc.c.xyz.reserve(span.atoms.size());
        bool graphOk = true;
        for (const auto& a : span.atoms) {
          if (protenixGeometryMetal(a.element)) { mc.metal = true; break; }
          const std::string name = isTrimmed(a.name) ? a.name : trimWs(a.name);
          if (name.empty() || !byName.emplace(name, mc.c.names.size()).second ||
              a.element < 1 || (size_t)a.element > symbols.size()) { graphOk = false; break; }
          mc.c.names.push_back(name);
          mc.c.element.push_back(upper(symbols[(size_t)a.element - 1]));
          mc.c.xyz.push_back({a.x, a.y, a.z});
        }
        if (graphOk && !mc.metal) {
          mc.c.neighbours.resize(mc.c.names.size());
          for (const auto& b : span.bonds) {
            if ((size_t)b.from >= mc.c.names.size() || (size_t)b.to >= mc.c.names.size() || b.from == b.to) {
              graphOk = false; break;
            }
            mc.c.neighbours[(size_t)b.from].push_back(b.to);
            mc.c.neighbours[(size_t)b.to].push_back(b.from);
          }
        }
        mc.valid = graphOk && !mc.metal;
        mcPtr = &mc;
      }
    }
    const bool metal = spanInRange && mcPtr && mcPtr->metal;
    bool ok = spanInRange && mcPtr && mcPtr->valid;
    std::vector<int> slot;
    if (ok) {
      slot.assign(mcPtr->c.names.size(), -1);
      for (size_t i = 0; i < mcPtr->c.names.size() && ok; ++i) {
        if ((int)i >= (span.oneToken ? batch.dense : count)) break;
        const size_t flat = span.oneToken ? (size_t)span.from * batch.dense + i
                                          : (size_t)(span.from + (int)i) * batch.dense;
        if (flat >= batch.refMask.size() || flat >= batch.refElement.size() || !batch.refMask[flat]) continue;
        if (batch.refElement[flat] != span.atoms[i].element) { ok = false; break; }
        if (flat > (size_t(1) << 24)) throw std::runtime_error("pairwise atom index exceeds float precision");
        slot[i] = (int)flat;
      }
    }
    if (metal) { ++modMetals; modNames.push_back(span.code); continue; }
    if (!ok) {
      ++modSkipped;
      modNames.push_back(span.code);
      std::fprintf(stderr, "pairwise distances skipped modified residue %s at token %d (component or atom mismatch)\n",
                   span.code.c_str(), span.from);
      continue;
    }
    size_t placed = 0;
    for (int s : slot) if (s >= 0) ++placed;
    if (placed < 2) { ++modSkipped; modNames.push_back(span.code); continue; }
    if (!mcPtr->bounds) {
      mcPtr->bounds.emplace();
      boundsTasks.push_back({&mcPtr->c, &mcPtr->bounds});
    }
    emitQueue.push_back({&mcPtr->c, &mcPtr->bounds, std::move(slot)});
    ++bounded;
  }

  if (boundsTasks.size() >= 2) {
    std::vector<std::exception_ptr> bErrs(boundsTasks.size());
    detail::parallelFor(boundsTasks.size(), 1, [&](size_t lo, size_t hi, size_t) {
      for (size_t t = lo; t < hi; ++t) {
        try { *boundsTasks[t].out = bioemu2::componentBounds(*boundsTasks[t].comp, /*planarRings=*/true); }
        catch (...) { bErrs[t] = std::current_exception(); }
      }
    });
    for (auto& e : bErrs) if (e) std::rethrow_exception(e);
  } else {
    for (auto& bt : boundsTasks) *bt.out = bioemu2::componentBounds(*bt.comp, /*planarRings=*/true);
  }

  std::vector<float> second;
  size_t classes[4] = {};  // bit 0 bond, bit 1 angle. A three-membered ring sets both.
  for (const auto& item : emitQueue) {
    emitPairwiseBounds(**item.bounds, *item.comp, item.slot, index, second, lower, upperBound,
                       isBond, isAngle, classes);
  }
  index.insert(index.end(), second.begin(), second.end());
  if (bounded || smiles || skipped || metals || modified) {
    std::printf("pairwise distances %zu pairs in %zu spans (%zu bond only, %zu angle only, %zu both, %zu clash), "
                "omitted %zu SMILES/unnamed, %zu unmatched, %zu metal, %zu modified residue(s)\n",
                lower.size(), bounded, classes[1], classes[2], classes[3], classes[0], smiles, skipped, metals,
                modSkipped + modMetals);
    auto byName = [](const char* what, const std::vector<std::string>& v) {
      if (v.empty()) return;
      std::string names;
      for (const auto& n : v) names += (names.empty() ? "" : ", ") + n;
      std::printf("pairwise distances left out these %s: %s\n", what, names.c_str());
    };
    byName("modified residue(s)", modNames);
    byName("SMILES ligand(s)", smilesNames);
  }
#else
  (void)batch; (void)components;
#endif
}

#endif  // LF_PART_HAS(1)

LF_PART_FN(1) Af3Export exportAf3(const Args& args)
#if LF_PART_HAS(1)
{
  Af3Export out;
  Entries& E = out.entries;
  if (!args.has("no-weights")) throw std::runtime_error("the native featuriser writes the input alone: pass --no-weights");
  std::string familyName = args.option("family");
  if (familyName.empty()) throw std::runtime_error("--family=<model> names the dialect (a native export reads no manifest)");
  const FamilyFlags& D = familyFor(familyName);
  const std::optional<int> methodId = boltzMethodOption(args.list, D.name);
#if LF_PHYS_GUIDE
  // Only boltz2 and protenix2 ship inference-time guidance. Anywhere else the flag would be taken
  // and do nothing at all - no tables, no banner - so it is refused here, as other flags a model
  // cannot honour are. The same predicate chooses the keys and writes the tables below, so a model
  // can never be refused the flag and then given the tables, or the reverse.
  if (args.has("physical-guidance") && !guidanceFamily(D))
    throw std::runtime_error("--physical-guidance: " + familyName +
                             " has no inference-time guidance of its own; boltz2 and protenix2 do");
#endif

  std::string sequence = upper(trimWs(args.option("sequence")));
  // (an empty piece - A::B, A: - is no chain: featuriseProtein drops it, and the alignment code below, which counted it
  // as one, wrote one query row where --sequence=A has two. Dropped once, here)
  if (args.option("job").empty()) { std::string kept; for (auto& c : splitNonEmpty(sequence, ':')) kept += (kept.empty() ? "" : ":") + c; sequence = kept; }
  bool haveJob = !args.option("job").empty();
  Expanded request;
  std::set<int> affinityCyclicChains;  // whole-chain periods survive an affinity crop
  std::optional<HelicoContacts> helicoContacts;
  std::vector<RnaTemplateSpec> rnaSpecs;
  std::vector<RnaTemplateSlot> rnaSlots;
  std::vector<bool> topologyCovalentBonds, topologySingleBonds;
  std::vector<std::vector<JobTemplate>> jobTemplates;
  ComponentSource components(args);
  components.rdkitBonds = D.rdkitCcdBonds;
  Alignment alignment;
  bool annotated = args.has("annotated-topology");
  bool jobAlignment = false;
  bool trainingHits = false;                              // a training entry's UniProt hits: paired by species at any depths
  std::vector<std::string> chainUnpaired, chainPaired;   // a job's own alignments, one a polymer chain (chai-1's route)
  std::vector<std::string> msaColumnKinds;
  std::set<std::string> noMsa;                           // the protein chains the job folds with no alignment
  bool familyNativeMsa = D.familyMsa == "boltz2" || D.familyMsa == "intellifold2"
                      || D.familyMsa == "protenix" || D.familyMsa == "nucleo" || D.familyMsa == "rosettafold3"
                      || D.chaiMsaFeatures;
  std::optional<Json> jobDoc;
  std::vector<std::string> jobOrigUnpaired, jobOrigPaired;
  bool jobAnyLetter = false;
  bool hasDirectUnp = false, hasDirectPair = false;
  detail::FlatA3m directUnp, directPair;
  // the conformers' seed: --seed, else the job's own modelSeeds[0] (as af2_export.h takes it, and as the page draws
  // them from the fold's seed), else a fixed one - a job folded at its modelSeeds and the same job at --seed=<that> are
  // one fold, as AlphaFold 3 has them
  std::string conformerSeed = "20260831";             // (and Helico's predicted contacts' seed, --contacts=mfold)
  if (haveJob) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    const std::string jobPath = args.option("job");
    {
      detail::MappedReadFile mapped;
      if (mapped.open(jobPath)) {
        try { jobDoc = parseJobJson(mapped.view()); }
        catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
      } else {
        std::string text = readFile(jobPath);
        try { jobDoc = parseJobJson(text); }
        catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
      }
    }
    const std::string slots = args.option("template-slots");
    const std::filesystem::path jp(jobPath);
    const std::string jobDir = jp.has_parent_path() ? jp.parent_path().string() : ".";
    Job job = jobFromJson(*jobDoc, &jobTemplates, (size_t)templateSlots(args), jobDir, true);
    // every modelSeed, where the page folds the first: af3 runs each (--seeds)
    std::vector<double> seeds;
    {
      const Json& raw = *jobDoc;
      const Json* first = raw.isArray() ? (raw.a.empty() ? nullptr : &raw.a[0]) : &raw;
      if (first) {
        helicoContacts = helicoContactsFromJob(*first, familyName);
        rnaSpecs = rnaTemplatesFromJob(*first, familyName, jobDir);
      }
      const Json* ms = first ? first->get("modelSeeds") : nullptr;
      if (ms != nullptr && !ms->isNull()) {
        if (ms->isArray()) for (auto& v : ms->a) seeds.push_back(jsToNumber(&v));
        else seeds.push_back(jsToNumber(ms));
      }
      // The annotated-CIF bridge opts in explicitly; ordinary JSON retains its existing bond policy.
      const Json* topology = first ? first->get("_bondsAreTopology") : nullptr;
      if (topology != nullptr) {
        if (topology->kind != Json::Bool) throw std::runtime_error("_bondsAreTopology must be boolean");
        if (topology->b) {
          annotated = components.annotated = true;
          const Json* pairs = first->get("bondedAtomPairs");
          const size_t count = Json::absent(pairs) ? 0 : pairs->a.size();
          const Json* orders = first->get("bondedAtomOrders");
          const Json* types = first->get("bondedAtomTypes");
          // jobFromJson already validates typed-bond metadata - and keeps a metalc pair out of the expanded bonds
          // (Expanded::coordinationBonds), so these run over the covalent ones, in order
          topologyCovalentBonds.clear();
          topologySingleBonds.clear();
          for (size_t i = 0; i < count; ++i) {
            if (!Json::absent(types) && types->a[i].s == "metalc") continue;
            std::string order = Json::absent(orders) ? std::string("sing") : orders->a[i].s;
            for (auto& c : order) c = (char)std::tolower((unsigned char)c);
            topologyCovalentBonds.push_back(true);
            topologySingleBonds.push_back(order == "sing");
          }
        }
      }
    }
    for (double s : seeds) if (!jsIsInteger(s) || s < 0) throw std::runtime_error("modelSeeds: " + jsNumber(s) + " is not a seed");
    for (auto& note : job.notes) {
      if (seeds.size() > 1 && note.find("seeds in the file; folding the first") != std::string::npos)
        out.said.push_back("job: " + std::to_string(seeds.size()) + " seeds, each folded");
      else out.said.push_back("job: " + note);
    }
    if (seeds.size() > 1) {
      E.m("job.seeds.count", (double)seeds.size());
      for (size_t i = 0; i < seeds.size(); ++i) E.m("job.seeds." + std::to_string(i), seeds[i]);
    }
    request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    if (topologyCovalentBonds.size() > request.bonds.size())
      throw std::runtime_error("Topology bond metadata exceeds the expanded bond graph");
    if (!job.userCcd.empty()) components.addUserCcd(job.userCcd);
    sequence = request.sequence;
    for (size_t i = 0; i < request.chains.size(); ++i)
      if (request.chainKinds[i] == "protein" && job.unpaired[i].present && job.unpaired[i].text.empty()) noMsa.insert(request.chains[i]);
    if (job.hasAlignments) {
      // mergeJobAlignments (shared/input/chains.js)
      if (job.unpaired.size() != request.chains.size() || job.paired.size() != request.chains.size())
        throw std::runtime_error("the job's alignments name " + std::to_string(job.unpaired.size()) + " chains and the fold has "
                                 + std::to_string(request.chains.size()));
      bool anyLetter = false;
      for (auto& k : request.chainKinds) if (k != "protein") anyLetter = true;
      int jobUCount = 0, jobPCount = 0;
      for (auto& t : job.unpaired) if (t.present && !t.text.empty()) ++jobUCount;
      for (auto& t : job.paired) if (t.present && !t.text.empty()) ++jobPCount;
      alignment.present = true;
      alignment.blocks = true;
      {
        const bool nucleoDropMisfit = D.familyMsa == "nucleo";
        struct ValTask { const std::string* text; const std::string* seq; bool any; size_t chain; bool isPaired; };
        std::vector<ValTask> vTasks;
        std::vector<uint8_t> dropPaired(request.chains.size(), 0);
        size_t vBytes = 0;
        for (size_t i = 0; i < request.chains.size(); ++i) {
          const bool any = request.chainKinds[i] != "protein";
          if (job.unpaired[i].present && !job.unpaired[i].text.empty()) {
            vTasks.push_back({&job.unpaired[i].text, &request.chains[i], any, i, false});
            vBytes += job.unpaired[i].text.size();
          }
          if (job.paired[i].present && !job.paired[i].text.empty()) {
            vTasks.push_back({&job.paired[i].text, &request.chains[i], any, i, true});
            vBytes += job.paired[i].text.size();
          }
        }
        auto runVal = [&](const ValTask& vt) {
          if (nucleoDropMisfit && vt.isPaired) {
            // Nucleo drops a paired block whose first row does not match the chain sequence (paired_msa_misfit);
            // malformed or ragged A3M rows still throw inside parseA3m.
            if (!a3mQueryMatches(*vt.text, *vt.seq, vt.any)) dropPaired[vt.chain] = 1;
          } else {
            validateA3mQuery(*vt.text, *vt.seq, vt.any);
          }
        };
        if (vTasks.size() >= 2 && vBytes >= (size_t)32 * 1024) {
          std::vector<std::exception_ptr> vErrs(vTasks.size());
          detail::parallelFor(vTasks.size(), 1, [&](size_t lo, size_t hi, size_t) {
            for (size_t t = lo; t < hi; ++t) {
              try { runVal(vTasks[t]); }
              catch (...) { vErrs[t] = std::current_exception(); }
            }
          });
          for (auto& e : vErrs) if (e) std::rethrow_exception(e);
        } else {
          for (const auto& vt : vTasks) runVal(vt);
        }
        if (nucleoDropMisfit) {
          for (size_t i = 0; i < request.chains.size(); ++i) if (dropPaired[i]) {
            job.paired[i].present = false;
            job.paired[i].text.clear();
            --jobPCount;
          }
        }
      }
      if (D.familyMsa == "protenix") {
        for (size_t i = 0; i < request.chains.size(); ++i)
          if (request.chainKinds[i] == "dna" &&
              ((job.unpaired[i].present && !job.unpaired[i].text.empty()) ||
               (job.paired[i].present && !job.paired[i].text.empty()))) {
            familyNativeMsa = false;
            break;
          }
      }
      alignment.hasUnpaired = jobUCount > 0;
      alignment.hasPaired = jobPCount > 0;
      if (D.familyMsa == "nucleo") alignment.present = alignment.hasUnpaired || alignment.hasPaired;
      jobAnyLetter = anyLetter;
      chainUnpaired.reserve(request.chains.size());
      chainPaired.reserve(request.chains.size());
      for (size_t i = 0; i < request.chains.size(); ++i) {
        chainUnpaired.push_back(job.unpaired[i].present ? std::move(job.unpaired[i].text) : std::string());
        chainPaired.push_back(job.paired[i].present ? std::move(job.paired[i].text) : std::string());
      }
      if (!familyNativeMsa && alignment.hasUnpaired) {
        std::vector<const std::string*> uPtrs(chainUnpaired.size(), nullptr);
        for (size_t i = 0; i < chainUnpaired.size(); ++i) if (!chainUnpaired[i].empty()) uPtrs[i] = &chainUnpaired[i];
        hasDirectUnp = detail::buildMergedFlatA3m(uPtrs, request.chains, anyLetter, directUnp);
        if (!hasDirectUnp) {
          std::vector<std::string> filled;
          for (size_t i = 0; i < chainUnpaired.size(); ++i)
            filled.push_back(!chainUnpaired[i].empty() ? chainUnpaired[i] : ">query\n" + request.chains[i] + "\n");
          alignment.unpaired = filled.size() == 1 ? filled[0] : mergeRowAlignedChainA3ms(filled, anyLetter);
        }
      }
      // a pairedMsa naming UniProt species (AF3's own pipeline) is paired by species (pairA3msBySpecies);
      // nucleo1 runs its own pre-dedup + species pairing directly on chainPaired inside applyProtenixMsa.
      bool pairedBySpecies = false;
      if (alignment.hasPaired && chainPaired.size() > 1 && D.familyMsa != "nucleo") {
        std::vector<std::string> filled;
        std::vector<bool> pairable;
        for (size_t i = 0; i < chainPaired.size(); ++i) {
          filled.push_back(!chainPaired[i].empty() ? chainPaired[i] : ">query\n" + request.chains[i] + "\n");
          pairable.push_back(request.chainKinds[i] == "protein");
        }
        std::vector<std::vector<int>> picked;
        if (!familyNativeMsa) {
          if (pairA3msBySpeciesFlat(filled, anyLetter, pairable, directPair, &picked)) {
            hasDirectPair = true;
            pairedBySpecies = true;
            trainingHits = !slots.empty();   // (--template-slots: a training entry)
            // (af3 and openbind0 read that block; the other families' pools read each chain's own rows)
            if (familyBase(familyName) != "alphafold3" && D.mainMsaCap <= 0 &&
                rowAlignBySpecies(picked, D.protenixUnpairedMsa, trainingHits, chainPaired, chainUnpaired, nullptr, nullptr))
              out.said.push_back("job: the pairedMsa hits were not row-aligned; " + std::to_string(picked.size() - 1) + " rows paired by species");
          }
        } else {
          std::string bySpecies;
          if (pairA3msBySpecies(filled, anyLetter, pairable, bySpecies, &picked)) {
            alignment.paired = std::move(bySpecies);
            pairedBySpecies = true;
            trainingHits = !slots.empty();   // (--template-slots: a training entry)
            // (af3 and openbind0 read that block; the other families' pools read each chain's own rows)
            if (familyBase(familyName) != "alphafold3" && D.mainMsaCap <= 0 &&
                rowAlignBySpecies(picked, D.protenixUnpairedMsa, trainingHits, chainPaired, chainUnpaired,
                                  &jobOrigPaired, &jobOrigUnpaired))
              out.said.push_back("job: the pairedMsa hits were not row-aligned; " + std::to_string(picked.size() - 1) + " rows paired by species");
          }
        }
      }
      if (!familyNativeMsa && alignment.hasPaired && !pairedBySpecies) {
        std::vector<const std::string*> pPtrs(chainPaired.size(), nullptr);
        for (size_t i = 0; i < chainPaired.size(); ++i) if (!chainPaired[i].empty()) pPtrs[i] = &chainPaired[i];
        hasDirectPair = detail::buildMergedFlatA3m(pPtrs, request.chains, anyLetter, directPair);
        if (!hasDirectPair) {
          std::vector<std::string> filled;
          for (size_t i = 0; i < chainPaired.size(); ++i)
            filled.push_back(!chainPaired[i].empty() ? chainPaired[i] : ">query\n" + request.chains[i] + "\n");
          alignment.paired = filled.size() == 1 ? filled[0] : mergeRowAlignedChainA3ms(filled, anyLetter);
        }
      }
      for (size_t i = 0; i < request.chains.size(); ++i)
        for (size_t r = 0; r < request.chains[i].size(); ++r) msaColumnKinds.push_back(request.chainKinds[i]);
      jobAlignment = true;
      out.said.push_back("job: inline alignments for " + std::to_string(jobUCount) + " chains (unpaired), " + std::to_string(jobPCount) + " (paired)");
    }
    if (job.hasSeed) { E.m("job.seed", job.seed); conformerSeed = jsNumber(job.seed); }
  }
  // (a job of ligands alone was read: naming --job as missing would send its author after the wrong thing)
  if (sequence.empty() && !annotated && !request.ligands.empty())
    throw std::runtime_error("this job has ligands and no protein, RNA or DNA chain, which this featuriser does not fold from a plain job JSON");
  if (sequence.empty() && !(annotated && !request.ligands.empty()))
    throw std::runtime_error("the native featuriser needs --job or --sequence (a batch dump is the JavaScript exporter's)");

  const std::vector<std::string> allChains = splitNonEmpty(sequence, ':');
  const auto ligandCodes = splitNonEmpty(args.option("ligands"), ',');
  // (each piece trimmed, the way job.h takes a job's: parseSmiles trims, so the graph was already the same, but the
  //  conformer seed is hashOf the piece as written and "one name a distinct SMILES" below compared them as written)
  std::vector<std::string> ligandSmiles = splitNonEmpty(args.option("smiles"), '|');
  for (auto& piece : ligandSmiles) piece = trimWs(piece);
  appendChainIds(out.chainIds, ligandCodes.size() + ligandSmiles.size());   // (after the job's own chains, as they are built)
  // Resolve the binder before search or chemistry, in the order we build the chains below. Both passes
  // standardise exactly this ligand, and the second uses the same output asym for the crop and mask.
  const std::string secondBinder = args.option("affinity-binder");
  const std::string binderChain = secondBinder.empty() ? args.option("affinity") : secondBinder;
  int affinityAsym = 0;
  // (the binder is resolved for boltz2 alone, so any other family took --affinity=<anything> unchecked - a chain the
  //  input does not have included - and featuriseAf3Into recorded affinity.args beside an input no affinity head reads.
  //  The second pass below has always said so, for --affinity-coords)
  if (familyName != "boltz2" && !binderChain.empty())
    throw std::runtime_error("only boltz2 predicts affinity (--affinity)");
  if (familyName == "boltz2" && !binderChain.empty()) {
    const int ligands = (int)(request.ligands.size() + ligandCodes.size() + ligandSmiles.size());
    affinityAsym = affinityChainAsym(binderChain, out.chainIds, (int)allChains.size(), ligands);
    out.said.push_back("affinity: binder chain " + binderChain + " (asym " + std::to_string(affinityAsym) + ")");
  }
  std::vector<std::string> allKinds = haveJob ? request.chainKinds : splitNonEmpty(args.option("kinds"), ',');
  allKinds.resize(allChains.size(), "protein");
  for (const auto& argument : args.list) if (argument == "--cyclic-chains" || argument == "--cyclic-chains=")
    throw std::runtime_error("--cyclic-chains takes a comma-separated list of chain numbers from 0");
  const std::string cyclicSpec = args.option("cyclic-chains");
  if (!cyclicSpec.empty()) for (const auto& entry : splitOn(cyclicSpec, ',')) {
    const std::string index = trimWs(entry);
    if (index.empty() || index.find_first_not_of("0123456789") != std::string::npos)
      throw std::runtime_error("--cyclic-chains takes a comma-separated list of chain numbers from 0");
    double value = jsNumberOf(index);
    if (!jsIsInteger(value) || value >= (double)allChains.size())
      throw std::runtime_error("--cyclic-chains: no polymer chain " + index);
    request.polymerCyclic.resize(allChains.size(), 0);
    request.polymerCyclic[(size_t)value] = 1;
  }
  // --a3m / --paired-a3m: one path a chain, merged row by row; a single path is a monomer's (or a complex's merged A3M)
  {
    std::vector<std::string> proteins;
    std::string allQuery, proteinQuery;
    size_t allLength = 0;
    for (size_t i = 0; i < allChains.size(); ++i) {
      allLength += allChains[i].size();
      allQuery += allChains[i];
      if (allKinds[i] == "protein") {
        proteins.push_back(allChains[i]);
        proteinQuery += allChains[i];
      }
    }
    auto readList = [&](const std::string& spec, bool& has) {
      std::vector<std::string> list;
      has = !spec.empty();
      if (!has) return list;
      const auto rawPaths = splitOn(spec, ',');
      list.resize(rawPaths.size());
      if (rawPaths.size() >= 2) {
        std::vector<std::exception_ptr> errs(rawPaths.size());
        detail::parallelFor(rawPaths.size(), 1, [&](size_t lo, size_t hi, size_t) {
          for (size_t i = lo; i < hi; ++i) {
            try { list[i] = readAlignment(trimWs(rawPaths[i])); }
            catch (...) { errs[i] = std::current_exception(); }
          }
        });
        for (auto& e : errs) if (e) std::rethrow_exception(e);
      } else {
        for (size_t i = 0; i < rawPaths.size(); ++i) list[i] = readAlignment(trimWs(rawPaths[i]));
      }
      return list;
    };
    bool hasU, hasP;
    auto unpaired = readList(args.option("a3m"), hasU), paired = readList(args.option("paired-a3m"), hasP);
    // a complex's saved search (<out>.a3m): its paired block, then from ">query_unpaired" its unpaired one
    if (const size_t at = !hasP && unpaired.size() == 1 ? unpaired[0].find("\n>query_unpaired\n") : std::string::npos; at != std::string::npos) {
      paired.push_back(unpaired[0].substr(0, at + 1)); unpaired[0].erase(0, at + 1); hasP = true;
    }
    if (jobAlignment && (hasU || hasP)) throw std::runtime_error("the job carries its alignments; --a3m would replace them");
    if (!jobAlignment && (hasU || hasP) && D.msaFree) {
      alignment.present = true;
    } else if (!jobAlignment && (hasU || hasP)) {
      const bool isNucleo = D.familyMsa == "nucleo";
      const bool hasNonProtein = proteins.size() < allChains.size();
      bool coversAllChains = false;
      bool unpairedMergedAll = false, pairedMergedAll = false;
      if (hasNonProtein) {
        if (unpaired.size() == 1 && !trimWs(unpaired[0]).empty() && a3mQuery(unpaired[0]).size() == allLength)
          unpairedMergedAll = true;
        if (paired.size() == 1 && !trimWs(paired[0]).empty()) {
          if (isNucleo) pairedMergedAll = a3mQueryMatches(paired[0], allQuery, true);
          else pairedMergedAll = a3mQuery(paired[0]).size() == allLength;
        }
        if (proteins.empty() || unpaired.size() == allChains.size() || paired.size() == allChains.size() ||
            unpairedMergedAll || pairedMergedAll)
          coversAllChains = true;
      }
      auto validateList = [&](std::vector<std::string>& list, bool isPaired, bool isMergedAll) {
        if (list.empty()) return;
        if (list.size() == 1) {
          if (isPaired && isNucleo) {
            if (trimWs(list[0]).empty()) { list[0].clear(); return; }
            if (coversAllChains) {
              if (isMergedAll) return;
              if (allChains.size() == 1) {
                if (!a3mQueryMatches(list[0], allChains[0], allKinds[0] != "protein")) list[0].clear();
              } else if (proteins.size() == 1) {
                if (!a3mQueryMatches(list[0], proteins[0], false)) list[0].clear();
              } else if (proteins.size() >= 2 && a3mQueryMatches(list[0], proteinQuery, false)) {
                std::vector<int> pLen, pIds;
                for (size_t p = 0; p < proteins.size(); ++p) { pLen.push_back((int)proteins[p].size()); pIds.push_back((int)p + 1); }
                list = chaiSplitMerged(list[0], pLen, pIds, true);
              } else {
                list[0].clear();
              }
            } else {
              if (!a3mQueryMatches(list[0], proteinQuery, false)) list[0].clear();
            }
          } else if (coversAllChains && allChains.size() > 1 && !isMergedAll && proteins.size() == 1) {
            if (trimWs(list[0]).empty()) list[0].clear();
            else validateA3mQuery(list[0], proteins[0], false);
          }
          return;
        }
        if (coversAllChains) {
          if (list.size() == allChains.size()) {
            for (size_t c = 0; c < allChains.size(); ++c) {
              if (trimWs(list[c]).empty()) { list[c].clear(); continue; }
              if (isPaired && isNucleo) {
                if (!a3mQueryMatches(list[c], allChains[c], allKinds[c] != "protein")) list[c].clear();
              } else {
                validateA3mQuery(list[c], allChains[c], allKinds[c] != "protein");
              }
            }
            return;
          }
          if (list.size() == proteins.size()) {
            size_t at = 0;
            for (size_t c = 0; c < allChains.size(); ++c) if (allKinds[c] == "protein") {
              if (trimWs(list[at]).empty()) { list[at].clear(); ++at; continue; }
              if (isPaired && isNucleo) {
                if (!a3mQueryMatches(list[at], allChains[c], false)) list[at].clear();
              } else {
                validateA3mQuery(list[at], allChains[c], false);
              }
              ++at;
            }
            return;
          }
          throw std::runtime_error(proteins.empty() ? "one MSA is required per chain" : "one MSA is required per protein chain");
        }
        size_t at = 0;
        for (size_t c = 0; c < allChains.size(); ++c) if (allKinds[c] == "protein") {
          if (at >= list.size()) throw std::runtime_error("one MSA is required per protein chain");
          if (isPaired && isNucleo) {
            if (trimWs(list[at]).empty() || !a3mQueryMatches(list[at], allChains[c], false)) list[at].clear();
          } else {
            validateA3mQuery(list[at], allChains[c]);
          }
          ++at;
        }
        if (at != list.size()) throw std::runtime_error("one MSA is required per protein chain");
      };
      validateList(unpaired, false, unpairedMergedAll);
      validateList(paired, true, pairedMergedAll);
      if (hasP && isNucleo) {
        bool anyP = false;
        for (auto& s : paired) if (!trimWs(s).empty()) anyP = true;
        hasP = anyP;
        if (!hasP) paired.clear();
      }
      if (!coversAllChains && !hasP && unpaired.size() == 1 && !trimWs(unpaired[0]).empty() && proteins.size() > 1) {
        const std::vector<std::string> held = colabFoldChains(unpaired[0], proteins);
        hasP = splitColabFoldA3m(unpaired, paired, held);
        if (!hasP && held == proteins && detail::isColabFoldHeaderLine(unpaired[0])) {
          size_t totalCols = 0;
          for (const auto& p : held) totalCols += p.size();
          const std::string q = a3mQuery(unpaired[0]);
          if (q.size() == totalCols && q.find('-') != std::string::npos) {
            detail::validateMergedA3m(unpaired[0], totalCols);
            std::vector<int> lengths, ids;
            for (const auto& p : held) { lengths.push_back((int)p.size()); ids.push_back((int)lengths.size()); }
            unpaired = chaiSplitMerged(unpaired[0], lengths, ids, false);
            for (size_t k = 0; k < unpaired.size(); ++k) unpaired[k] = dropLeadingGapRow(unpaired[k], held[k]);
          }
        }
        spreadOverCopies(unpaired, held, proteins, false);
        spreadOverCopies(paired, held, proteins, true, hasP);
      }
      if (coversAllChains) {
        for (size_t i = 0; i < allChains.size(); ++i)
          for (size_t r = 0; r < allChains[i].size(); ++r) msaColumnKinds.push_back(allKinds[i]);
        auto expandProteinList = [&](std::vector<std::string>& list, bool has, bool isMergedAll) {
          if (!has || list.empty() || isMergedAll) return;
          if (list.size() == proteins.size() && list.size() != allChains.size()) {
            std::vector<std::string> expanded(allChains.size());
            size_t at = 0;
            for (size_t c = 0; c < allChains.size(); ++c)
              expanded[c] = allKinds[c] == "protein" ? list[at++] : "";
            list = std::move(expanded);
          }
        };
        expandProteinList(unpaired, hasU, unpairedMergedAll);
        expandProteinList(paired, hasP, pairedMergedAll);
        auto finalizeAllChains = [&](std::vector<std::string>& list, bool& has, std::vector<std::string>& chainOut) {
          if (!has) return;
          bool any = false;
          for (auto& s : list) if (!trimWs(s).empty()) any = true;
          has = any;
          if (!has) { list.clear(); return; }
          if (list.size() == allChains.size()) {
            chainOut = list;
            for (size_t c = 0; c < allChains.size(); ++c)
              if (trimWs(list[c]).empty()) list[c] = ">query\n" + allChains[c] + "\n";
          }
        };
        finalizeAllChains(unpaired, hasU, chainUnpaired);
        finalizeAllChains(paired, hasP, chainPaired);
        if (!isNucleo && !hasU && !hasP) throw std::runtime_error("A3M contains no sequences");
      } else if (isNucleo) {
        auto finalizeProteins = [&](std::vector<std::string>& list, bool& has, std::vector<std::string>& chainOut) {
          if (!has) return;
          bool any = false;
          for (auto& s : list) if (!trimWs(s).empty()) any = true;
          has = any;
          if (!has) { list.clear(); return; }
          if (list.size() == proteins.size()) {
            chainOut.assign(allChains.size(), "");
            size_t at = 0;
            for (size_t c = 0; c < allChains.size(); ++c) if (allKinds[c] == "protein") {
              chainOut[c] = list[at];
              if (trimWs(list[at]).empty()) list[at] = ">query\n" + allChains[c] + "\n";
              ++at;
            }
          }
        };
        finalizeProteins(unpaired, hasU, chainUnpaired);
        finalizeProteins(paired, hasP, chainPaired);
      }
      const bool anyLetter = coversAllChains;
      alignment.present = isNucleo ? (hasU || hasP) : true;
      if (alignment.present) {
        if (!hasP && unpaired.size() == 1) {
          alignment.single = std::move(unpaired[0]);
        } else {
          alignment.blocks = true;
          alignment.hasPaired = hasP; alignment.hasUnpaired = hasU;
          const auto& fbSeqs = coversAllChains ? allChains : proteins;
          if (hasP) {
            if (paired.size() == 1) {
              alignment.paired = std::move(paired[0]);
            } else if (!familyNativeMsa && paired.size() == fbSeqs.size()) {
              std::vector<const std::string*> pPtrs(paired.size(), nullptr);
              for (size_t i = 0; i < paired.size(); ++i) if (!paired[i].empty()) pPtrs[i] = &paired[i];
              hasDirectPair = detail::buildMergedFlatA3m(pPtrs, fbSeqs, anyLetter, directPair);
              if (!hasDirectPair) alignment.paired = mergeRowAlignedChainA3ms(paired, anyLetter);
            } else {
              alignment.paired = mergeRowAlignedChainA3ms(paired, anyLetter);
            }
          }
          if (hasU) {
            if (unpaired.size() == 1) {
              alignment.unpaired = std::move(unpaired[0]);
            } else if (!familyNativeMsa && unpaired.size() == fbSeqs.size()) {
              std::vector<const std::string*> uPtrs(unpaired.size(), nullptr);
              for (size_t i = 0; i < unpaired.size(); ++i) if (!unpaired[i].empty()) uPtrs[i] = &unpaired[i];
              hasDirectUnp = detail::buildMergedFlatA3m(uPtrs, fbSeqs, anyLetter, directUnp);
              if (!hasDirectUnp) alignment.unpaired = mergeRowAlignedChainA3ms(unpaired, anyLetter);
            } else {
              alignment.unpaired = mergeRowAlignedChainA3ms(unpaired, anyLetter);
            }
          }
        }
      }
    }
  }
  // msaFree (helico): an alignment would be read by nothing - the profile is zeroed and the MSA module skipped - so one
  // handed in is refused rather than dropped (and a search would send the sequences to a server for nothing)
  if (D.msaFree && (alignment.present || jobAlignment || args.has("search") || !args.option("searched").empty()))
    throw std::runtime_error(familyName + " reads no alignment (it was trained without one): drop --search/--a3m, and give it --contacts=");
  // Nucleo uses explicit C1' slots, never AF3's protein templates. Fail before search.
  if (D.noTemplateEmbedder) {
    bool protein = args.has("search-templates") || !args.option("template-search-chains").empty() || (haveJob && !request.templates.empty());
    for (const auto& list : jobTemplates) protein = protein || !list.empty();
    if (protein) throw std::runtime_error("nucleo1 takes RNA templates alone (--template or nucleo.templates)");
    if (args.has("no-span-chains") && (!rnaSpecs.empty() || !args.option("template").empty()))
      throw std::runtime_error("nucleo1 does not support --no-span-chains; give independent RNA chains separate template slots");
    for (auto& spec : rnaTemplateSpecs(args.option("template"))) rnaSpecs.push_back(std::move(spec));
    if (rnaSpecs.size() > MAX_RNA_TEMPLATE_SLOTS) throw std::runtime_error("Nucleo supports at most 4 RNA template slots");
    for (const auto& spec : rnaSpecs) rnaSlots.push_back(mapRnaTemplate(spec, allChains, allKinds, out.chainIds));
    rnaSpecs.clear();
  }
  // --searched=<dir>: a search an earlier featurisation saved there (featuriseAf3Into), read back as that search set it
  if (!args.option("searched").empty()) {
    if (alignment.present || jobAlignment || args.has("search") || args.has("search-templates"))
      throw std::runtime_error("--searched and another alignment both name the MSA");
    const std::string dir = args.option("searched");
    alignment.present = true;
    std::ifstream probe(dir + "/search.unpaired.a3m");
    if (!probe) alignment.single = readFile(dir + "/search.a3m");
    else {
      alignment.blocks = true;
      alignment.hasPaired = std::ifstream(dir + "/search.paired.a3m").good();
      if (alignment.hasPaired) alignment.paired = readFile(dir + "/search.paired.a3m");
      alignment.hasUnpaired = true; alignment.unpaired = readFile(dir + "/search.unpaired.a3m");
      alignment.hasUnpairedProfile = true; alignment.unpairedProfile = readFile(dir + "/search.profile.a3m");
    }
  }
  // --search: the protein chains' alignments from the ColabFold MMseqs2 server, the page's client and merge
  SearchState found;
  (void)templateSearchChains(args);
  if (args.has("search") || args.has("search-templates")) {
    if (alignment.present) throw std::runtime_error("--search and an alignment both name the MSA");
    std::vector<std::string> proteins;
    for (size_t i = 0; i < allChains.size(); ++i)
      if (i < allKinds.size() && allKinds[i] == "protein") { proteins.push_back(allChains[i]); found.proteinAt.push_back((int)i); }
    if (proteins.empty()) throw std::runtime_error("--search: no protein chain to search for");
    // (where the job marks every chain so, the flag overrides it, as for AlphaFold 2)
    if (std::all_of(proteins.begin(), proteins.end(), [&](auto& p) { return noMsa.count(p); })) noMsa.clear();
    const bool wantHits = args.has("search-templates") || !args.option("template-search-chains").empty();
    auto started = std::chrono::steady_clock::now();
    auto say = [&](const std::string& m) { fprintf(stderr, "search: %s\n", m.c_str()); };
    alignment.present = true;
    if (proteins.size() == 1) {
      search::Searched one = search::searchOne(proteins[0], say);
      alignment.single = one.a3m;
      found.hits = one.hits;
      out.searchA3m = one.a3m;
    } else {
      search::ComplexSearched many = search::searchComplex(proteins, "af3", say, noMsa, wantHits);
      alignment.blocks = true;
      alignment.hasPaired = many.merged.hasPaired; alignment.paired = many.merged.paired;
      alignment.hasUnpaired = true; alignment.unpaired = many.merged.unpaired;
      alignment.hasUnpairedProfile = true; alignment.unpairedProfile = many.merged.unpairedProfile;
      found.hits = many.hits;
      out.searchA3m = many.merged.a3m;      // (a complex's merged alignment, paired block first, as the page keeps it)
      if (many.merged.hasPaired)            // (the blocks told apart, so that --a3m reads them back as they were)
        out.searchA3m = many.merged.paired + ">query_unpaired" + many.merged.unpairedProfile.substr(many.merged.unpairedProfile.find('\n'));
      out.searchBlocks = true; out.searchHasPaired = many.merged.hasPaired;
      out.searchPaired = many.merged.paired; out.searchUnpaired = many.merged.unpaired; out.searchProfile = many.merged.unpairedProfile;
    }
    found.searched = true;
    char took[64];
    snprintf(took, sizeof took, "%.1f", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    out.said.push_back("search: " + std::to_string(proteins.size()) + " protein chain(s) from api.colabfold.com in " + took + " s");
  }

  // the components: the request's (the page's own resolution), then --ligands / --modify
  const DialectRow* dRowPtr = &dialectRow(familyName);
  const DialectRow& dRow = *dRowPtr;
  FeaturiseOptions o;
  if (D.atomizeLigandBonded) o.chainIds = out.chainIds;
  std::string kinds = args.option("kinds");
  if (haveJob) {
    std::string k;
    for (size_t i = 0; i < request.chainKinds.size(); ++i) k += (i ? "," : "") + request.chainKinds[i];
    kinds = std::move(k);
  }
  if (!kinds.empty()) o.chainKinds = splitOn(kinds, ',');
  for (auto& k : msaColumnKinds) if (k != "protein") { o.msaCoversNucleic = true; break; }

  std::set<std::string> proteinSeqs;
  for (size_t c = 0; c < allChains.size(); ++c)
    if ((c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein") proteinSeqs.insert(allChains[c]);

  std::vector<int> chainOfColumn;
  std::string msaQuery;
  if (alignment.present) {
    size_t qReserve = 0;
    for (size_t c = 0; c < allChains.size(); ++c) {
      const bool protein = (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein";
      if (!msaColumnKinds.empty() || protein) qReserve += allChains[c].size();
    }
    chainOfColumn.reserve(qReserve);
    msaQuery.reserve(qReserve);
    for (size_t c = 0; c < allChains.size(); ++c) {
      const bool protein = (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein";
      if (!msaColumnKinds.empty() || protein) {
        chainOfColumn.insert(chainOfColumn.end(), allChains[c].size(), (int)c);
        msaQuery += allChains[c];
      }
    }
  }

  // Prepare optional concurrent MSA build state so single-SMILES 3D ETKDG/BFGS conformer embedding
  // can overlap on 1 spare thread while the main thread runs ParallelPool MSA assembly.
  const bool if2Msa = D.familyMsa == "intellifold2";
  static const std::string EMPTY_A3M;
  bool prebuiltAf3Msa = false;
  bool preValidatedAlignment = false;
  FlatMsaRows preAf3Rows;
  std::exception_ptr preMsaErr;

  bool prebuiltBoltzTables = false;
  std::vector<std::string> preBoltzSplitP, preBoltzSplitU;
  std::vector<FlatBoltzMsa> preBoltzMsas;
  std::exception_ptr preFamMsaErr;

  bool prebuiltChaiTables = false;
  std::vector<ChaiChain> preChaiChains;
  std::vector<std::string> preChaiSplitOwn, preChaiSplitPairedOwn, preChaiSynthPaired;
  std::vector<ChaiFlatTable> preChaiTables;

  auto runPreBoltzTables = [&]() {
    std::vector<int> lengths, ids;
    for (size_t c = 0; c < allChains.size(); ++c)
      if (o.msaCoversNucleic || (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein") {
        lengths.push_back((int)allChains[c].size()); ids.push_back((int)c + 1);
      }
    const std::vector<std::string>* Pptr = &chainPaired;
    const std::vector<std::string>* Uptr = &chainUnpaired;
    if (chainUnpaired.empty() || chainPaired.empty()) {
      auto split = [&](const std::string& text, bool keepGapRows) {
        std::vector<std::string> per = chaiSplitMerged(text, lengths, ids, keepGapRows), res(allChains.size());
        for (size_t k = 0; k < ids.size(); ++k) res[ids[k] - 1] = std::move(per[k]);
        return res;
      };
      if (chainUnpaired.empty()) {
        preBoltzSplitU = split(!alignment.blocks ? alignment.single : alignment.hasUnpairedProfile ? alignment.unpairedProfile
                           : alignment.hasUnpaired ? alignment.unpaired : "", false);
        Uptr = &preBoltzSplitU;
      }
      if (chainPaired.empty()) {
        preBoltzSplitP = alignment.blocks && alignment.hasPaired ? split(alignment.paired, true) : std::vector<std::string>(allChains.size());
        Pptr = &preBoltzSplitP;
      }
    }
    const auto& P = *Pptr;
    const auto& U = *Uptr;
    preBoltzMsas.resize(allChains.size());
    std::vector<size_t> activeChains;
    size_t activeBytes = 0, maxChainBytes = 0;
    for (size_t c = 0; c < allChains.size(); ++c) {
      const bool protein = (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein";
      const std::string& up = c < U.size() ? U[c] : EMPTY_A3M;
      const std::string& pp = c < P.size() ? P[c] : EMPTY_A3M;
      if (protein && (!up.empty() || !pp.empty())) {
        const size_t cb = up.size() + pp.size();
        activeChains.push_back(c);
        activeBytes += cb;
        if (cb > maxChainBytes) maxChainBytes = cb;
      }
    }
    const int boltzCap = if2Msa ? 16384 : 8192;
    const bool parChains = activeBytes >= (size_t)32 * 1024 &&
                           (activeChains.size() >= 4 || (activeChains.size() >= 2 && maxChainBytes * 3 <= activeBytes * 2));
    if (parChains) {
      std::vector<std::exception_ptr> bErrs(activeChains.size());
      detail::parallelFor(activeChains.size(), 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t i = lo; i < hi; ++i) {
          const size_t c = activeChains[i];
          const std::string& up = c < U.size() ? U[c] : EMPTY_A3M;
          const std::string& pp = c < P.size() ? P[c] : EMPTY_A3M;
          try { preBoltzMsas[c] = boltzChainMsaFlat(pp, up, boltzCap, if2Msa, false); }
          catch (...) { bErrs[i] = std::current_exception(); }
        }
      });
      for (auto& e : bErrs) if (e) std::rethrow_exception(e);
    } else {
      for (size_t c : activeChains) {
        const std::string& up = c < U.size() ? U[c] : EMPTY_A3M;
        const std::string& pp = c < P.size() ? P[c] : EMPTY_A3M;
        preBoltzMsas[c] = boltzChainMsaFlat(pp, up, boltzCap, if2Msa, true);
      }
    }
    prebuiltBoltzTables = true;
  };

  auto runPreChaiTables = [&]() {
    std::vector<int> lengths, ids;
    preChaiChains.reserve(allChains.size());
    for (size_t c = 0; c < allChains.size(); ++c) {
      ChaiChain one{allChains[c], c < o.chainKinds.size() ? o.chainKinds[c] : "protein"};
      preChaiChains.push_back(one);
      if (o.msaCoversNucleic || one.kind == "protein") { lengths.push_back((int)one.sequence.size()); ids.push_back((int)lengths.size()); }
    }
    const std::vector<std::string>* ownPtr = &chainUnpaired;
    if (chainUnpaired.empty()) {
      const std::string& text = !alignment.blocks ? alignment.single
        : alignment.hasUnpairedProfile ? alignment.unpairedProfile : alignment.hasUnpaired ? alignment.unpaired : alignment.paired;
      std::vector<std::string> split = chaiSplitMerged(text, lengths, ids);
      preChaiSplitOwn.reserve(preChaiChains.size());
      for (size_t c = 0, at = 0; c < preChaiChains.size(); ++c)
        preChaiSplitOwn.push_back(o.msaCoversNucleic || preChaiChains[c].kind == "protein" ? std::move(split[at++]) : "");
      ownPtr = &preChaiSplitOwn;
    }
    const std::vector<std::string>* pairedOwnPtr = &chainPaired;
    if (chainPaired.empty() && alignment.blocks && alignment.hasPaired) {
      std::vector<std::string> split = chaiSplitMerged(alignment.paired, lengths, ids, true);
      preChaiSplitPairedOwn.reserve(preChaiChains.size());
      for (size_t c = 0, at = 0; c < preChaiChains.size(); ++c)
        preChaiSplitPairedOwn.push_back(o.msaCoversNucleic || preChaiChains[c].kind == "protein" ? std::move(split[at++]) : "");
      pairedOwnPtr = &preChaiSplitPairedOwn;
    }
    const auto& own = *ownPtr;
    const auto& pairedOwn = *pairedOwnPtr;
    bool serverRoute = false;
    for (size_t c = 0; c < pairedOwn.size(); ++c)
      if (c < preChaiChains.size() && preChaiChains[c].kind == "protein" && detail::hasAtLeastTwoFasta(pairedOwn[c])) { serverRoute = true; break; }
    preChaiTables.resize(preChaiChains.size());
    preChaiSynthPaired.resize(preChaiChains.size());
    std::vector<size_t> activeChai;
    size_t activeChaiBytes = 0, maxChaiBytes = 0;
    for (size_t c = 0; c < preChaiChains.size() && c < own.size(); ++c) {
      if (preChaiChains[c].kind != "protein") continue;
      if (own[c].empty() && (c >= pairedOwn.size() || !detail::hasAtLeastTwoFasta(pairedOwn[c]))) continue;
      const size_t cb = own[c].size() + (c < pairedOwn.size() ? pairedOwn[c].size() : 0);
      activeChai.push_back(c);
      activeChaiBytes += cb;
      if (cb > maxChaiBytes) maxChaiBytes = cb;
    }
    const bool parChai = activeChaiBytes >= (size_t)32 * 1024 &&
                         (activeChai.size() >= 4 || (activeChai.size() >= 2 && maxChaiBytes * 3 <= activeChaiBytes * 2));
    auto buildChaiOne = [&](size_t c) {
      if (!serverRoute) { preChaiTables[c] = chaiA3mTableFlat(own[c]); return; }
      if (c < pairedOwn.size() && !pairedOwn[c].empty()) {
        preChaiTables[c] = chaiServerTableFlat(pairedOwn[c], own[c], !parChai);
      } else {
        preChaiSynthPaired[c] = ">query\n" + preChaiChains[c].sequence + "\n";
        preChaiTables[c] = chaiServerTableFlat(preChaiSynthPaired[c], own[c], !parChai);
      }
    };
    if (parChai) {
      std::vector<std::exception_ptr> chaiErrs(activeChai.size());
      detail::parallelFor(activeChai.size(), 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t i = lo; i < hi; ++i) {
          try { buildChaiOne(activeChai[i]); }
          catch (...) { chaiErrs[i] = std::current_exception(); }
        }
      });
      for (auto& e : chaiErrs) if (e) std::rethrow_exception(e);
    } else {
      for (size_t c : activeChai) buildChaiOne(c);
    }
    prebuiltChaiTables = true;
  };

  auto runOverlapMsaWork = [&]() {
    if (!alignment.present || D.msaFree) return;
    if (!familyNativeMsa) {
      try {
        if (hasDirectUnp != hasDirectPair && !alignment.hasUnpairedProfile) {
          auto fromText = [&](bool has, bool& direct, const std::string& text, detail::FlatA3m& a) {
            if (direct || !has || detail::isBlankView(text)) return;
            a = detail::flatOf(parseA3m(text, !msaColumnKinds.empty())); direct = true;
          };
          fromText(alignment.hasPaired, hasDirectPair, alignment.paired, directPair);
          fromText(alignment.hasUnpaired, hasDirectUnp, alignment.unpaired, directUnp);
        }
        const bool directReady = (hasDirectUnp || hasDirectPair) && !alignment.hasUnpairedProfile
                                 && (!alignment.hasUnpaired || hasDirectUnp) && (!alignment.hasPaired || hasDirectPair);
        if (directReady) {
          preAf3Rows = af3MsaFromPreparsedFlat(hasDirectPair, std::move(directPair), hasDirectUnp, std::move(directUnp),
                                               false, detail::FlatA3m{}, msaColumnKinds.empty() ? nullptr : &msaColumnKinds,
                                               D.mainMsaCap, &chainOfColumn, D.protenixUnpairedMsa, D.rf3ProfileMsa, D.if2ProfileMsa,
                                               proteinSeqs.size() > 1 ? 1 : 0, &msaQuery, D.mainMsaKeepRepeats, D.dedupeUnpairedMsa);
        } else {
          preAf3Rows = af3MsaFromA3mFlat(alignment, msaColumnKinds.empty() ? nullptr : &msaColumnKinds, D.mainMsaCap, &chainOfColumn,
                                         D.protenixUnpairedMsa, D.rf3ProfileMsa, D.if2ProfileMsa, proteinSeqs.size() > 1 ? 1 : 0, &msaQuery,
                                         D.mainMsaKeepRepeats, D.dedupeUnpairedMsa);
        }
        prebuiltAf3Msa = true;
      } catch (...) {
        preMsaErr = std::current_exception();
      }
      return;
    }
    if (!jobAlignment) {
      try {
        validateAlignment(alignment, msaColumnKinds.empty() ? nullptr : &msaColumnKinds, msaQuery);
        preValidatedAlignment = true;
      } catch (...) { preMsaErr = std::current_exception(); return; }
    }
    if (D.familyMsa == "boltz2" || if2Msa) {
      try { runPreBoltzTables(); }
      catch (...) { preFamMsaErr = std::current_exception(); }
    } else if (D.chaiMsaFeatures) {
      try { runPreChaiTables(); }
      catch (...) { preFamMsaErr = std::current_exception(); }
    }
  };

  std::map<int, std::map<std::string, std::string>> smilesRenames;
  auto embedSmilesBatch = [&](const std::vector<std::pair<std::string, std::string>>& items,
                              std::vector<Component>& compsOut,
                              std::vector<std::map<std::string, std::string>>& renamesOut) {
    compsOut = chem::smilesComponentsBatch(items);
    if (D.canonicalSmilesNames) {
      renamesOut.resize(compsOut.size());
      for (size_t k = 0; k < compsOut.size(); ++k)
        compsOut[k] = chem::canonicallyNamed(std::move(compsOut[k]), &renamesOut[k]);
    }
  };

  if (haveJob) {
    const size_t nReqLig = request.ligands.size();
    o.ligands.resize(nReqLig);
    std::vector<std::pair<std::string, std::string>> smilesRun;
    std::vector<size_t> smilesSlotIdx;
    std::vector<std::string> deferredSaid;
    std::exception_ptr firstNonBatchErr;
    size_t stopAtIdx = nReqLig;
    for (size_t li = 0; li < nReqLig; ++li) {
      auto& l = request.ligands[li];
      if (l.kind == LigandRef::Smiles) {
        std::string sm = l.smiles;
        const std::string code = l.code.empty() ? "LIG" : l.code;
        const size_t idxAsym = allChains.size() + li + 1;
        if ((int)idxAsym == affinityAsym) {
          const std::string written = sm;
          try {
            sm = chem::standardisedSmiles(sm);
          } catch (...) {
            firstNonBatchErr = std::current_exception();
            stopAtIdx = li;
            break;
          }
          if (sm != written)
            deferredSaid.push_back("affinity: the binder standardised as Boltz-2 does, " + written + " -> " + sm);
        }
        smilesRun.emplace_back(std::move(sm), code);
        smilesSlotIdx.push_back(li);
      } else {
        try {
          if (l.kind == LigandRef::Code) o.ligands[li] = components.get(l.code);
          else {
            std::vector<Component> parts;
            parts.reserve(l.codes.size());
            for (auto& c : l.codes) parts.push_back(components.get(c));
            o.ligands[li] = ligandChain(parts);
          }
        } catch (...) {
          firstNonBatchErr = std::current_exception();
          stopAtIdx = li;
          break;
        }
      }
    }
    if (!smilesRun.empty()) {
      std::vector<Component> builtComps;
      std::vector<std::map<std::string, std::string>> builtRenames;
      std::exception_ptr smilesErr;
      const bool canOverlap = !firstNonBatchErr && smilesRun.size() == 1 && alignment.present && !D.msaFree
                              && detail::maxParallelThreads() >= 2
                              && (!familyNativeMsa || !jobAlignment || D.familyMsa == "boltz2" || if2Msa || D.chaiMsaFeatures);
      if (canOverlap) {
        std::thread chemThr([&] {
          try { embedSmilesBatch(smilesRun, builtComps, builtRenames); }
          catch (...) { smilesErr = std::current_exception(); }
        });
        struct JoinGuard { std::thread& t; ~JoinGuard() { if (t.joinable()) t.join(); } } jg{chemThr};
        runOverlapMsaWork();
      } else {
        try { embedSmilesBatch(smilesRun, builtComps, builtRenames); }
        catch (...) { smilesErr = std::current_exception(); }
      }
      if (smilesErr) std::rethrow_exception(smilesErr);
      for (auto& msg : deferredSaid) out.said.push_back(std::move(msg));
      for (size_t k = 0; k < smilesSlotIdx.size(); ++k) {
        const size_t li = smilesSlotIdx[k];
        o.ligands[li] = std::move(builtComps[k]);
        if (D.canonicalSmilesNames) smilesRenames[(int)li] = std::move(builtRenames[k]);
      }
    }
    if (firstNonBatchErr) {
      o.ligands.resize(stopAtIdx);
      std::rethrow_exception(firstNonBatchErr);
    }
    o.modifications.reserve(request.modifications.size());
    for (auto& m : request.modifications) o.modifications.push_back({m.chain, (int)m.position, components.get(m.code)});
  }
  for (auto& code : ligandCodes) o.ligands.push_back(components.get(code));
  if (!ligandSmiles.empty()) {
    std::vector<std::string> seen;
    std::vector<std::pair<std::string, std::string>> smilesRun;
    std::vector<std::string> deferredSaid;
    std::exception_ptr stdErr;
    for (size_t si = 0; si < ligandSmiles.size(); ++si) {        // nameSmilesLigands: one name a distinct SMILES
      const auto& s = ligandSmiles[si];
      size_t at = std::find(seen.begin(), seen.end(), s) - seen.begin();
      if (at == seen.size()) seen.push_back(s);
      std::string sm = s;
      const size_t idxAsym = allChains.size() + o.ligands.size() + smilesRun.size() + 1;
      if ((int)idxAsym == affinityAsym) {
        const std::string written = sm;
        try { sm = chem::standardisedSmiles(sm); }
        catch (...) { stdErr = std::current_exception(); break; }
        if (sm != written)
          deferredSaid.push_back("affinity: the binder standardised as Boltz-2 does, " + written + " -> " + sm);
      }
      smilesRun.emplace_back(std::move(sm), ligandName(at));
    }
    if (!smilesRun.empty()) {
      std::vector<Component> builtComps;
      std::vector<std::map<std::string, std::string>> builtRenames;
      std::exception_ptr smilesErr;
      const bool alreadyOverlapped = prebuiltAf3Msa || prebuiltBoltzTables || prebuiltChaiTables || preMsaErr || preFamMsaErr;
      const bool canOverlap = !stdErr && !alreadyOverlapped && seen.size() == 1 && alignment.present && !D.msaFree
                              && detail::maxParallelThreads() >= 2
                              && (!familyNativeMsa || !jobAlignment || D.familyMsa == "boltz2" || if2Msa || D.chaiMsaFeatures);
      if (canOverlap) {
        std::thread chemThr([&] {
          try { embedSmilesBatch(smilesRun, builtComps, builtRenames); }
          catch (...) { smilesErr = std::current_exception(); }
        });
        struct JoinGuard { std::thread& t; ~JoinGuard() { if (t.joinable()) t.join(); } } jg{chemThr};
        runOverlapMsaWork();
      } else {
        try { embedSmilesBatch(smilesRun, builtComps, builtRenames); }
        catch (...) { smilesErr = std::current_exception(); }
      }
      if (smilesErr) std::rethrow_exception(smilesErr);
      for (auto& msg : deferredSaid) out.said.push_back(std::move(msg));
      for (size_t k = 0; k < builtComps.size(); ++k) {
        o.ligands.push_back(std::move(builtComps[k]));
        if (D.canonicalSmilesNames) smilesRenames[(int)o.ligands.size() - 1] = std::move(builtRenames[k]);
      }
    }
    if (stdErr) std::rethrow_exception(stdErr);
  }
  // (--modify on the wrong parent residue: TPO on a serine folded, exit 0. A job's is refused in modificationProblem,
  //  whose words these are, and its userCCD codes go with it as entityProblem sends them)
  std::vector<std::string> modifyUserCodes;
  modifyUserCodes.reserve(components.user.size());
  for (const auto& entry : components.user) modifyUserCodes.push_back(entry.first);
  // (two --modify entries on one residue: the later replaced the earlier in silence. A job's are refused in entityProblem)
  const size_t modifyFrom = o.modifications.size();
  for (auto& spec : splitNonEmpty(args.option("modify"), ',')) {
    const ChainModification m = modifySpec(spec, sequence);
    for (size_t k = modifyFrom; k < o.modifications.size(); ++k)
      if (o.modifications[k].chain == m.chain && o.modifications[k].position == (int)m.position)
        throw std::runtime_error("--modify=" + spec + ": two modifications on residue " + jsNumber(m.position)
                                 + " of chain " + std::to_string(m.chain));
    const Component component = components.get(m.code);   // (first: an unknown code keeps ccd.h's own message)
    const std::string kind = (size_t)m.chain < o.chainKinds.size() ? o.chainKinds[m.chain] : "protein";
    if (const auto problem = modificationProblem({m.code, m.position}, allChains[m.chain], modifyUserCodes, kind))
      throw std::runtime_error("--modify=" + spec + ": " + *problem);
    o.modifications.push_back({m.chain, (int)m.position, component});
  }
  if (haveJob) {
    resolveBondAtoms(request, (int)allChains.size(), o, smilesRenames);
    o.bonds = request.bonds;
    o.coordinationBonds = request.coordinationBonds;
  }
  // (UNK on an X, as a job made from an mmCIF may list it, modifies nothing: the labs' code reads it as the plain X)
  const auto& typed = allChains;
  o.modifications.erase(std::remove_if(o.modifications.begin(), o.modifications.end(), [&](const FeaturiseOptions::Mod& m) {
    for (auto& bond : o.bonds)   // (unless a bond names its CB or CG, which an X may lack)
      for (const BondEnd* e : {&bond.from, &bond.to})
        if (e->asym == m.chain && e->residue == m.position && (e->atom == "CB" || e->atom == "CG")) return false;
    return m.component.code == "UNK" && typed.at(m.chain).at(m.position - 1) == 'X' && !D.unknownMasked;   // (opendde_v2 masks an X)
  }), o.modifications.end());
  // helixfold3: what is held to colabfold-jax's featurisation is a protein, DNA or RNA chain of standard residues, an
  // alignment, a template, and a CCD ligand. The rest of its featuriser (a modified residue's kept leaving atoms and unknown restype,
  // MSE as atoms, the CCD UNK, a SMILES ligand's shared name, a free standard residue as one token, its chain order:
  // protein, RNA, DNA, ligand) is not written here, so such an input is refused by name rather than featurised as AF3
  if (dRow.name == "helixfold3") {
    auto refuse = [&](const std::string& what, const std::string& fix = "") {
      throw std::runtime_error("helixfold3 does not take " + what + " yet (that part of its featuriser is not ported)"
                               + (fix.empty() ? "" : ": " + fix));
    };
    if (!o.modifications.empty()) refuse("a modified residue or base");
    for (const auto& seq : typed) {
      if (seq.find('X') != std::string::npos) refuse("an unknown residue (X)");
    }
    const auto rank = [](const std::string& kind) { return kind == "protein" ? 0 : kind == "rna" ? 1 : kind == "dna" ? 2 : 3; };
    for (size_t c = 1; c < typed.size(); ++c) {
      const std::string a = c - 1 < o.chainKinds.size() ? o.chainKinds[c - 1] : "protein";
      const std::string b = c < o.chainKinds.size() ? o.chainKinds[c] : "protein";
      if (rank(a) > rank(b)) refuse("chains out of its order", "list its protein chains, then RNA, then DNA");
    }
    {   // (its protein and RNA chains regrouped so identical sequences sit together, in order of first appearance)
      std::set<std::string> seen;
      std::string last;
      for (size_t c = 0; c < typed.size(); ++c) {
        const std::string kind = c < o.chainKinds.size() ? o.chainKinds[c] : "protein";
        if (kind != "protein" && kind != "rna") continue;
        const std::string key = kind + ":" + typed[c];
        if (key != last && seen.count(key)) refuse("identical chains apart from each other", "list copies of a chain together");
        seen.insert(key); last = key;
      }
    }
    for (const auto& l : o.ligands) {
      if (l.smiles) refuse("a SMILES ligand");
      if (l.code == "MSE" || standardComponentTexts().count(l.code)) refuse("a free standard residue (" + l.code + ") as a ligand");
    }
  }
  // OpenFold's tokenizer atomizes both residues linked by a non-peptide/non-
  // phosphodiester bond before retaining only fully atomized token bonds.
  o.atomizedTopologyBonds = annotatedPolicy(familyBase(familyName)).atomizeLinks && !topologyCovalentBonds.empty();
  if (o.atomizedTopologyBonds) for (size_t i = 0; i < topologyCovalentBonds.size(); ++i) {
    if (!topologyCovalentBonds[i]) continue;
    const auto& bond = o.bonds[i];
    if (bond.from.asym == bond.to.asym && bond.from.residue == bond.to.residue) continue;
    // Skip only a canonical linear single polymer backbone bond (matching featurise.h linearPolymerBackbone):
    // cyclic/reversed/inter-chain/non-single/non-canonical peptide or phosphodiester links need atomized endpoints.
    if (i < topologySingleBonds.size() && topologySingleBonds[i]
        && bond.from.asym == bond.to.asym && bond.from.asym >= 0 && bond.from.asym < (int)allChains.size()
        && bond.from.hasAtom && bond.to.hasAtom) {
      const BondEnd& earlier = bond.from.residue < bond.to.residue ? bond.from : bond.to;
      const BondEnd& later = bond.from.residue < bond.to.residue ? bond.to : bond.from;
      const auto& kind = allKinds[bond.from.asym];
      const bool canonicalBackbone = later.residue == earlier.residue + 1
          && (kind == "protein" ? earlier.atom == "C" && later.atom == "N"
                                : (kind == "dna" || kind == "rna") && earlier.atom == "O3'" && later.atom == "P");
      if (canonicalBackbone) continue;
    }
    for (const auto* end : {&bond.from, &bond.to})
      if (end->asym >= 0 && end->asym < (int)allChains.size()
          && end->residue >= 1 && end->residue <= (int)allChains[end->asym].size()
          && !standardCode(allKinds[end->asym], allChains[end->asym][end->residue - 1]).empty())
        o.atomize.push_back({end->asym, end->residue});
  }
  // --atomize=<position>@<chain>,...: rf3's training atomises standard residues at random (train-rf3)
  if (args.has("atomize")) throw std::runtime_error("--atomize: expected position[@chain]");
  for (const auto& flag : args.list) if (flag.rfind("--atomize=", 0) == 0) {
    for (const auto& spec : splitOn(flag.substr(sizeof("--atomize=") - 1), ',')) {
      if (!D.atomizeLigandBonded) throw std::runtime_error("--atomize: " + familyName + " does not atomise a standard residue");
      auto parts = splitOn(spec, '@');
      if (parts.size() > 2) throw std::runtime_error("--atomize: expected position[@chain] in " + spec);
      const int32_t pos = int32Flag(parts[0], "--atomize");
      const int32_t ch = parts.size() == 2 ? int32Flag(parts[1], "--atomize") : 0;
      if (pos < 1 || ch < 0) throw std::runtime_error("--atomize: expected position >= 1 and chain >= 0 in " + spec);
      o.atomize.push_back({(int)ch, (int)pos});
    }
  }

  // af3BatchFromA3m: the rows (AF3's whole pool: the trunk draws a pass's own - msa_draw.h), then featuriseProtein with
  // the dialect's conventions. AF3 pairs only when more than one distinct protein sequence is present - which also
  // decides its query-only alignment below
  bool skippedAf3Msa = false;
  if (alignment.present) {
    // 🔴 OpenBind-0 (OpenFold3 v0.5.0) REFUSES a job whose precomputed paired alignments are not one row-aligned block:
    // each representative's (each distinct protein sequence's) paired file is cut at max_rows_paired 8,191 and every one
    // must then be the same depth (sample_processing/msa.py create_paired_from_precomputed raises, and the inference
    // dataset marks the sample invalid and folds nothing). CASP17's 9yw4 job carries per-chain files of 5,344 / 6,443 /
    // 1 / 9,944 / 4,272 rows: where this port padded them into one block and folded, OpenFold3 refuses - so does this.
    if (D.mainMsaCap > 0 && proteinSeqs.size() > 1 && !chainPaired.empty() && !trainingHits) {
      std::map<std::string, int> depthOf;   // (a representative: its sequence; a homomer's copies share one file)
      for (size_t i = 0; i < chainPaired.size() && i < request.chains.size(); ++i) {
        if (request.chainKinds[i] != "protein" || trimWs(chainPaired[i]).empty()) continue;
        int records = 0;
        for (size_t at = 0; (at = chainPaired[i].find('>', at)) != std::string::npos; ++at)
          if (at == 0 || chainPaired[i][at - 1] == '\n') ++records;
        depthOf[request.chains[i]] = std::min(records, 8191);
      }
      bool uniform = true;
      for (auto& kv : depthOf) uniform = uniform && kv.second == depthOf.begin()->second;
      if (!uniform) {
        std::string list;
        for (size_t i = 0; i < request.chains.size(); ++i)
          if (depthOf.count(request.chains[i])) {
            list += (list.empty() ? "" : ", ") + std::string("chain ") + std::to_string(i + 1) + " " + std::to_string(depthOf[request.chains[i]]);
            depthOf.erase(request.chains[i]);
          }
        throw std::runtime_error(D.name + " takes a job's paired alignments as one row-aligned block, as OpenFold3 does, and "
                                 "these are not: after its cut at 8,191 rows the chains' pairedMsa are " + list +
                                 " rows deep (OpenFold3 refuses such a job too: give every chain's pairedMsa the same rows, "
                                 "or none and let the search pair them)");
      }
    }
    if (preMsaErr) std::rethrow_exception(preMsaErr);
    if (familyNativeMsa) {
      // Skip building the AF3 MSA pool here; the family-native MSA builder below replaces it completely.
      // If the family-native builder returns false (e.g. query-only alignment), we fall back to af3MsaFromA3m below.
      if (!jobAlignment && !preValidatedAlignment && !prebuiltBoltzTables && !prebuiltChaiTables)
        validateAlignment(alignment, msaColumnKinds.empty() ? nullptr : &msaColumnKinds, msaQuery);
      o.hasUnpairedFrom = true; o.unpairedFrom = 0;
      skippedAf3Msa = true;
    } else if (prebuiltAf3Msa) {
      o.hasUnpairedFrom = true; o.unpairedFrom = preAf3Rows.unpairedFrom;
      o.useFlatMsa = true; o.flatMsa = std::move(preAf3Rows);
    } else {
      FlatMsaRows rows;
      // (where only one of the two blocks could be taken directly, the other is read from its merged text: the direct
      // one's text was never written, and the route below would take it for a missing alignment)
      if (hasDirectUnp != hasDirectPair && !alignment.hasUnpairedProfile) {
        auto fromText = [&](bool has, bool& direct, const std::string& text, detail::FlatA3m& a) {
          if (direct || !has || detail::isBlankView(text)) return;
          a = detail::flatOf(parseA3m(text, !msaColumnKinds.empty())); direct = true;
        };
        fromText(alignment.hasPaired, hasDirectPair, alignment.paired, directPair);
        fromText(alignment.hasUnpaired, hasDirectUnp, alignment.unpaired, directUnp);
      }
      const bool directReady = (hasDirectUnp || hasDirectPair) && !alignment.hasUnpairedProfile
                               && (!alignment.hasUnpaired || hasDirectUnp) && (!alignment.hasPaired || hasDirectPair);
      if (directReady) {
        rows = af3MsaFromPreparsedFlat(hasDirectPair, std::move(directPair), hasDirectUnp, std::move(directUnp),
                                       false, detail::FlatA3m{}, msaColumnKinds.empty() ? nullptr : &msaColumnKinds,
                                       D.mainMsaCap, &chainOfColumn, D.protenixUnpairedMsa, D.rf3ProfileMsa, D.if2ProfileMsa,
                                       proteinSeqs.size() > 1 ? 1 : 0, &msaQuery, D.mainMsaKeepRepeats, D.dedupeUnpairedMsa);
      } else {
        rows = af3MsaFromA3mFlat(alignment, msaColumnKinds.empty() ? nullptr : &msaColumnKinds, D.mainMsaCap, &chainOfColumn,
                                 D.protenixUnpairedMsa, D.rf3ProfileMsa, D.if2ProfileMsa, proteinSeqs.size() > 1 ? 1 : 0, &msaQuery,
                                 D.mainMsaKeepRepeats, D.dedupeUnpairedMsa);
      }
      o.hasUnpairedFrom = true; o.unpairedFrom = rows.unpairedFrom;
      o.useFlatMsa = true; o.flatMsa = std::move(rows);
    }
  } else {
    o.hasUnpairedFrom = true; o.unpairedFrom = 0;
  }
  o.symmetriseBonds = D.symmetriseBonds; o.centreRefConformers = D.centreRefConformers;
  o.needChiralKeys = D.chiralCentres;
#if LF_PHYS_GUIDE
  // RF3 reads the keys as features. Boltz and Protenix need them only for requested guidance.
  if (args.has("physical-guidance") && guidanceFamily(D)) {
    o.needChiralKeys = true;
    o.protenixChiralKeys = D.name == "protenix2";
  }
#endif
  o.annotated = annotated;
  o.topologyCovalentBonds = topologyCovalentBonds;
  o.topologySingleBonds = topologySingleBonds;
  o.annotatedPolymerBonds = annotatedPolicy(familyBase(familyName)).polymerLinks;
  o.rawLastConformer = D.rawLastConformer; o.declaredPolymerBonds = D.declaredPolymerBonds;
  const auto numbering = jobDoc ? readResidueNumbering(*jobDoc, args) : ResidueNumbering{};
  jobDoc.reset();
  o.modelResidueNumbers = numbering.model;
  o.ccdUnknownResidue = D.ccdUnknownResidue; o.declaredBondFeature = D.declaredBondFeature; o.chaiConformers = D.chaiConformers;
  o.protenixConformers = D.protenixConformers; o.boltz2ConformerSets = D.boltz2ConformerSets;
  o.intellifold2Conformers = D.intellifold2Conformers; o.helixfold3Conformers = D.helixfold3Conformers; o.hf3Features = D.hf3Features;
  o.ccdIdealConformers = D.ccdIdealConformers;
  o.declaredBondLeavingAtoms = D.declaredBondLeavingAtoms; o.keepLigandLeavingAtoms = D.keepLigandLeavingAtoms;
  o.dnaGapMsa = D.dnaGapMsa; o.modifiedLeavingAtEnds = D.modifiedLeavingAtEnds;
  o.modifiedNucleotideKeepsOp3 = D.modifiedNucleotideKeepsOp3; o.modifiedProteinLetter = D.modifiedProteinLetter;
  { // the Protenix lineage's CCD restype and CCD-ligand caps (featurise.h ccdRestype, isCcdLigandEnd)
    o.ccdRestype = D.ccdRestype;
    o.ccdLigandBackboneBonds = familyFor(familyBase(familyName)).ccdRestype;  // Helico keeps caps despite unknown restypes.
    o.typedQueryRow = o.ccdRestype;   // verified against OpenDDE 2.0.0: same as opendde v1
    // Both OpenDDE releases read ligand identity from the CCD. The v2 mask
    // only concerns unknown polymer residues (e.g. a ligand A3P is RNA A).
    o.ccdLigandRestype = o.ccdRestype && args.option("template-slots").empty();   // (--template-slots: a training entry)
  }
  o.unresolvedLeavingAtoms = D.unresolvedLeavingAtoms; o.ligandMsaUnk = D.ligandMsaUnk;
  o.ligandResidueRestype = D.ligandResidueRestype; o.mseResidue = D.mseResidue;
  o.atomizeLigandBonded = D.atomizeLigandBonded; o.declaredBondCharge = D.declaredBondCharge;
  o.proteinOnlyMsa = D.proteinOnlyMsa; o.zeroDeletions = D.zeroDeletions; o.profileOverAllRows = D.profileOverAllRows;
  o.translateConformers = D.translateConformers;
  {
    const std::string rawSeed = args.option("seed", conformerSeed);
    const double seedVal = jsFlagNumberOf(rawSeed);
    if (!std::isfinite(seedVal)) throw std::runtime_error("--seed=" + rawSeed + ": want a finite number");
    o.conformerSeed = seedVal;
  }
  o.paddedAtomKeys = D.paddedAtomKeys; o.qblockAtomKeys = D.qblockAtomKeys;
  o.atomizedElementNames = D.atomizedElementNames; o.atomizedUnknownRestype = D.atomizedUnknownRestype;
  o.atomizedUnknownMsa = D.atomizedUnknownMsa; o.atomizedBackboneBonds = D.atomizedBackboneBonds;
  o.modifiedAsOneToken = D.modifiedAsOneToken; o.entityKey = D.entityKey;
  o.nucleicUnknownRepC1 = D.nucleicUnknownRepC1;
  o.terminalAtoms = D.dropTerminalAtoms;
  // AlphaFold 3's query-only alignment (alphafold3/model/features.py:510-572): every chain's unpaired MSA is its query,
  // and so is its "paired" one; a monomer or homomer keeps both (no deduplication without pairing), a heteromer pairs
  // and deduplicate_unpaired_sequences drops the unpaired copy - one row - and a ligand-only job has its gap row alone
  // Protenix v2.0.0 and Mol-1 keep the paired and unpaired
  // queries until cleanup_unpaired_features runs for distinct proteins.
  const auto& base = D.base.empty() ? D.name : D.base;
  const bool pairDistinct = base == "alphafold3" || base == "protenix2" || base == "mol1";
  o.duplicateQueryRow = D.dedupeSelfMsa == 0 && (!pairDistinct || (!sequence.empty() && proteinSeqs.size() <= 1));
  o.queryOnce = D.dedupeSelfMsa == 1;
  o.nativeNonproteinMsa = D.nativeNonproteinMsa;
  o.wideTokens = args.has("wide-tokens");
  // opendde_v2: OpenDDE 2.0.0 tokenises a free UNK, N or DN as one masked design position - UNK's backbone alone, a
  // nucleotide without its OP3 - which is not written here: refused rather than folded with 1.1.0's atoms
  if (D.unknownMasked && o.ccdLigandRestype) {
    const int polymerCount = (int)allChains.size();
    for (size_t k = 0; k < o.ligands.size(); ++k) {
      const Component& l = o.ligands[k];
      if (!l.residues.empty() || l.smiles || (l.code != "UNK" && l.code != "N" && l.code != "DN")) continue;
      bool bonded = false;
      for (auto& bond : o.bonds) bonded = bonded || bond.from.asym == polymerCount + (int)k || bond.to.asym == polymerCount + (int)k;
      if (!bonded) throw std::runtime_error(D.name + " takes no free " + l.code + " ligand yet: OpenDDE 2.0.0 makes it a masked "
                                            "design position, which is not written");
    }
  }
  RawWords prepackedAf3Msa;
  const bool canPrepackAf3 = !familyNativeMsa && o.useFlatMsa && o.flatMsa.profileRows > 0
                             && !D.unknownMasked && !D.protenixDnClass && !D.msaFree && !D.chaiMsaFeatures
                             && args.option("affinity-coords").empty() && familyBase(familyName) != "opendde";
  std::function<int*(size_t)> allocAf3Packed;
  if (canPrepackAf3) {
    allocAf3Packed = [&](size_t n) -> int* {
      prepackedAf3Msa.allocate(n);
      return prepackedAf3Msa.asInt();
    };
  }
  Batch batch = featuriseProtein(sequence, o, haveJob ? &request.bonds : nullptr, allocAf3Packed);
  // Boltz-2's affinity pass: the first fold's best structure cropped around the binder, before any MSA rows are built
  // (boltz_affinity.h), and no templates (Boltz replaces them with empty ones there)
  const bool affinity = !args.option("affinity-coords").empty();
  if (affinity != !secondBinder.empty())
    throw std::runtime_error("--affinity-coords and --affinity-binder go together");
  std::vector<int> affinityCropKeep;
  if (affinity) {
    if (familyName != "boltz2") throw std::runtime_error("only boltz2 predicts affinity (--affinity)");
    if (!args.option("template").empty() || args.has("search-templates") || !args.option("template-search-chains").empty())
      throw std::runtime_error("Boltz-2's affinity pass folds without templates: give it none");
    const int before = batch.tokens;
    affinityCropKeep = boltzAffinityCrop(batch, readAffinityCoords(args.option("affinity-coords")), affinityAsym);
    for (size_t c = 0; c < request.polymerCyclic.size(); ++c)
      if (request.polymerCyclic[c]) affinityCyclicChains.insert((int)c);
    addBoltzAffinityCyclicChains(batch, allChains, affinityCyclicChains);
    cropBatch(batch, affinityCropKeep, o.paddedAtomKeys, o.qblockAtomKeys);
    out.said.push_back("affinity: " + std::to_string(batch.tokens) + " of " + std::to_string(before) + " tokens around chain " +
                       binderChain + ", " + std::to_string(batch.atomCount) + " atoms");
    for (auto& list : jobTemplates) list.clear();
  }
  // chai-1: with no alignment, or one holding nothing but each chain's query (ColabFold ebbd90d), an all-gap one; with
  // one, its own profile, single-sequence context and row deduplication (chai_msa.h)
  // Boltz-2 (and IntelliFold-2, its fork): their own MSA rows - and Boltz-2's per-cell msa_paired - as genuine Boltz-2 and
  // IntelliFold build them (boltz_pool.h)
  // (D.familyMsa: a variant's MSA is its family's - variants.h)
  bool familyMsaApplied = false;
  bool prepackedProtenixDnaDone = false;
  RawWords prepackedBoltzMsa;
  if ((D.familyMsa == "boltz2" || if2Msa) && alignment.present) {
    if (preFamMsaErr) std::rethrow_exception(preFamMsaErr);
    if (!prebuiltBoltzTables) runPreBoltzTables();
    const bool canPrepackBoltz = !D.unknownMasked && !D.protenixDnClass && !D.msaFree && !D.chaiMsaFeatures;
    std::function<int*(size_t)> allocPacked;
    if (canPrepackBoltz) {
      allocPacked = [&](size_t n) -> int* {
        prepackedBoltzMsa.allocate(n);
        return prepackedBoltzMsa.asInt();
      };
    }
    familyMsaApplied = applyBoltzMsaFlat(batch, preBoltzMsas, if2Msa, allocPacked);
  }
  // Protenix-2, Mol-1 and OpenDDE: their own MSA rows, as genuine Protenix builds them (Mol-1's and OpenDDE's MSA code
  // is Protenix's, line for line) - species pairing, msa_pair_as_unpair (protenix_pool.h)
  // Nucleo's is Protenix's with an RNA-only alignment read, its own paired merge, and FeatureAssemblyLine run even
  // without an alignment (protenix_pool.h, `nucleo`: two query rows when <= 1 distinct protein chain, one when >= 2)
  if ((D.familyMsa == "protenix" && alignment.present) || (D.familyMsa == "nucleo" && !sequence.empty())) {
    const auto& seqs = allChains;
    std::vector<int> lengths, ids;
    for (size_t c = 0; c < seqs.size(); ++c)
      if (o.msaCoversNucleic || (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein") {
        lengths.push_back((int)seqs[c].size()); ids.push_back((int)c + 1);
      }
    std::vector<std::string> splitP, splitU;
    const bool fromChainU = !chainUnpaired.empty();
    const bool fromChainP = !chainPaired.empty();
    if (alignment.present && (!fromChainU || !fromChainP)) {
      auto split = [&](const std::string& text, bool keepGapRows) {
        std::vector<std::string> per = chaiSplitMerged(text, lengths, ids, keepGapRows), out(seqs.size());
        for (size_t k = 0; k < ids.size(); ++k) out[ids[k] - 1] = std::move(per[k]);
        return out;
      };
      if (!fromChainU) {
        splitU = split(!alignment.blocks ? alignment.single : alignment.hasUnpairedProfile ? alignment.unpairedProfile
                   : alignment.hasUnpaired ? alignment.unpaired : "", false);
      }
      if (!fromChainP) {
        splitP = alignment.blocks && alignment.hasPaired ? split(alignment.paired, true) : std::vector<std::string>(seqs.size());
        // (a chain with no hit at all has only padding in the paired block, which would count in its profile as a row)
        const auto& Uref = fromChainU ? chainUnpaired : splitU;
        auto queryOnly = [](const std::string& a3m) { return !detail::hasAtLeastTwoFasta(a3m); };
        std::vector<std::string> pairedHits;
        for (size_t c = 0; c < splitP.size(); ++c) {
          if (queryOnly(splitP[c]) || (c < Uref.size() && !queryOnly(Uref[c]))) continue;
          if (pairedHits.empty()) pairedHits = split(alignment.paired, false);
          if (queryOnly(pairedHits[c])) splitP[c].clear();
        }
      }
    }
    auto& P = fromChainP ? chainPaired : splitP;
    auto& U = fromChainU ? chainUnpaired : splitU;
    std::vector<PxChain> chains;
    chains.reserve(seqs.size());
    for (size_t c = 0; c < seqs.size(); ++c)
      chains.push_back({seqs[c], c < o.chainKinds.size() ? o.chainKinds[c] : "protein",
                        c < P.size() ? std::move(P[c]) : std::string(),
                        c < U.size() ? std::move(U[c]) : std::string()});
    const bool canPrepackPx = !D.unknownMasked && !D.msaFree && !D.chaiMsaFeatures && !affinity &&
                              !(familyBase(familyName) == "opendde" && !alignment.present && args.option("template-slots").empty());
    std::function<int*(size_t)> allocPx;
    if (canPrepackPx) {
      allocPx = [&](size_t n) -> int* {
        prepackedBoltzMsa.allocate(n);
        return prepackedBoltzMsa.asInt();
      };
    }
    const bool pxDnaTo31 = canPrepackPx && D.protenixDnClass;
    familyMsaApplied = applyProtenixMsa(batch, chains, D.familyMsa == "nucleo", allocPx, pxDnaTo31);
    prepackedProtenixDnaDone = familyMsaApplied && pxDnaTo31 && !prepackedBoltzMsa.empty();
    if (!familyMsaApplied && (fromChainP || fromChainU)) {
      for (size_t c = 0; c < chains.size(); ++c) {
        if (fromChainP && c < chainPaired.size()) chainPaired[c] = std::move(chains[c].paired);
        if (fromChainU && c < chainUnpaired.size()) chainUnpaired[c] = std::move(chains[c].unpaired);
      }
    }
  }
  // RoseTTAFold3: its own MSA rows and residue_is_paired, as atomworks builds them (rf3_pool.h)
  if (D.familyMsa == "rosettafold3" && alignment.present) {
    const auto& seqs = allChains;
    std::vector<std::string> kinds;
    std::vector<int> lengths, ids;
    for (size_t c = 0; c < seqs.size(); ++c) {
      kinds.push_back(c < o.chainKinds.size() ? o.chainKinds[c] : "protein");
      if (o.msaCoversNucleic || kinds.back() == "protein") { lengths.push_back((int)seqs[c].size()); ids.push_back((int)c + 1); }
    }
    std::vector<std::string> splitP, splitU;
    const std::vector<std::string>* Pptr = &chainPaired;
    const std::vector<std::string>* Uptr = &chainUnpaired;
    if (chainUnpaired.empty() || chainPaired.empty()) {
      auto split = [&](const std::string& text, bool keepGapRows) {
        std::vector<std::string> per = chaiSplitMerged(text, lengths, ids, keepGapRows), out(seqs.size());
        for (size_t k = 0; k < ids.size(); ++k) out[ids[k] - 1] = std::move(per[k]);
        return out;
      };
      if (chainUnpaired.empty()) {
        splitU = split(!alignment.blocks ? alignment.single : alignment.hasUnpairedProfile ? alignment.unpairedProfile
                   : alignment.hasUnpaired ? alignment.unpaired : "", false);
        Uptr = &splitU;
      }
      if (chainPaired.empty()) {
        splitP = alignment.blocks && alignment.hasPaired ? split(alignment.paired, true) : std::vector<std::string>(seqs.size());
        Pptr = &splitP;
      }
    }
    const bool canPrepackRf3 = !D.unknownMasked && !D.protenixDnClass && !D.msaFree && !D.chaiMsaFeatures && !affinity;
    std::function<int*(size_t)> allocRf3;
    if (canPrepackRf3) {
      allocRf3 = [&](size_t n) -> int* {
        prepackedBoltzMsa.allocate(n);
        return prepackedBoltzMsa.asInt();
      };
    }
    familyMsaApplied = applyRf3Msa(batch, seqs, kinds, *Pptr, *Uptr, rf3ModificationKeys(o.modifications, seqs.size()), allocRf3);
  }
  RawWords prepackedChaiMsa, prepackedChaiSource, prepackedChaiPaired;
  if (D.chaiMsaFeatures) {
    bool applied = false;
    if (alignment.present) {
      if (preFamMsaErr) std::rethrow_exception(preFamMsaErr);
      if (!prebuiltChaiTables) runPreChaiTables();
      chai_detail::ChaiPrepackAlloc chaiPrepack;
      if (!D.unknownMasked && !D.protenixDnClass && !D.msaFree && !affinity && !batch.msaPairedBits) {
        chaiPrepack.allocPacked = [&](size_t n) { prepackedChaiMsa.allocate(n); return prepackedChaiMsa.asInt(); };
        chaiPrepack.allocSource = [&](size_t n) { prepackedChaiSource.allocate(n); return prepackedChaiSource.asInt(); };
        chaiPrepack.allocPaired = [&](size_t n) { prepackedChaiPaired.allocate(n); return prepackedChaiPaired.asInt(); };
      }
      applied = applyChaiMsaFlat(batch, preChaiChains, preChaiTables, o.msaCoversNucleic, chaiPrepack);
      familyMsaApplied = applied;
    }
    if (!applied && !skippedAf3Msa) {
      std::fill(batch.msaMask.begin(), batch.msaMask.end(), 0.0f);
      std::fill(batch.profile.begin(), batch.profile.end(), 0.0f);
      std::fill(batch.deletionMean.begin(), batch.deletionMean.end(), 0.0f);
    }
  }
  // Fallback when af3MsaFromA3m was skipped for a family-native MSA dialect, but the family builder declined to replace
  // the batch (e.g. a query-only or RNA-only alignment): rebuild via the exact AF3 MSA path so outputs stay byte-identical.
  if (skippedAf3Msa && !familyMsaApplied) {
    if (jobAlignment) {
      auto materialize = [&](const std::vector<std::string>& list, bool has, std::string& text) {
        if (!has || !text.empty()) return;
        std::vector<std::string> filled;
        for (size_t i = 0; i < list.size(); ++i)
          filled.push_back(!list[i].empty() ? list[i] : ">query\n" + request.chains[i] + "\n");
        text = filled.size() == 1 ? filled[0] : mergeRowAlignedChainA3ms(filled, jobAnyLetter);
      };
      materialize(!jobOrigUnpaired.empty() ? jobOrigUnpaired : chainUnpaired, alignment.hasUnpaired, alignment.unpaired);
      materialize(!jobOrigPaired.empty() ? jobOrigPaired : chainPaired, alignment.hasPaired, alignment.paired);
    }
    FlatMsaRows rows = af3MsaFromA3mFlat(alignment, msaColumnKinds.empty() ? nullptr : &msaColumnKinds, D.mainMsaCap, &chainOfColumn,
                                         D.protenixUnpairedMsa, D.rf3ProfileMsa, D.if2ProfileMsa, proteinSeqs.size() > 1 ? 1 : 0, &msaQuery,
                                         D.mainMsaKeepRepeats);
    o.hasUnpairedFrom = true; o.unpairedFrom = rows.unpairedFrom;
    o.useFlatMsa = true; o.flatMsa = std::move(rows);
    batch = featuriseProtein(sequence, o, haveJob ? &request.bonds : nullptr);
    if (affinity) cropBatch(batch, affinityCropKeep, o.paddedAtomKeys, o.qblockAtomKeys);
    if (D.chaiMsaFeatures) {
      std::fill(batch.msaMask.begin(), batch.msaMask.end(), 0.0f);
      std::fill(batch.profile.begin(), batch.profile.end(), 0.0f);
      std::fill(batch.deletionMean.begin(), batch.deletionMean.end(), 0.0f);
    }
  }
  // the job's pocket and contact constraints, built on the finished batch as the family's own featuriser builds them
  // (constraints.h; shared/af3/featurise/batch.js applyConstraints), or refused by a family trained on neither
  if (haveJob && !request.constraints.empty()) {
    const std::string family = D.constraintFamily;
    checkConstraints(request.constraints, family, familyName);
    const bool forced = std::any_of(request.constraints.begin(), request.constraints.end(), [](const Constraint& c) { return c.force; });
    ConstraintTokens t = constraintTokens(batch, forced);
    if (family == "boltz2") {
      std::vector<int> classes;
      boltz2ConstraintFeatures(t, request.constraints, classes, batch.contactThreshold);
      batch.contactConditioning.assign(classes.begin(), classes.end());
      // ...and the forced rows for the sampler, beside the conditioning every row writes (empty without `force`)
      boltz2ForcePairs(t, request.constraints, batch.forcePairs, batch.forcePairThreshold, batch.forcePairGroup,
                       batch.forcePairNegation);
    } else {
      chai1ConstraintFeatures(t, request.constraints, batch.tokenDistanceRestraint, batch.tokenPairPocketRestraint);
    }
  }
#if LF_PHYS_GUIDE
  // Boltz runs these terms under its physical_guidance_update argument, and --physical-guidance is that argument here.
  // The tables are exported only when it is given: a job that does not ask carries none, so an asked job and an unasked
  // one stay apart in a batch or on a server.
  if (args.has("physical-guidance") && guidanceFamily(D)) {
    // (declared bonds, not constraints: this runs whether or not the job carries a constraint)
    if (haveJob) interchainBondPairs(batch, request.bonds, out);
    chiralGuidance(batch.chiralKeys, batch.refPos, batch.chiralIndex, batch.chiralOrient, D.name == "protenix2");
    stereoGuidance(batch, batch.stereoIndex, batch.stereoOrient, D.name == "protenix2");
    vdwGuidance(batch, batch.vdwRadius);
    // Both models restrain these: Protenix's PairwiseDistancePotential and Boltz's
    // PoseBustersPotential read the same RDKit intervals with the same bond and angle flags, and
    // each applies its own buffers and penalty to them in the sampler.
    pairwiseGuidance(batch, components, batch.pairwiseIndex, batch.pairwiseLower,
                     batch.pairwiseUpper, batch.pairwiseIsBond, batch.pairwiseIsAngle);
    // Protenix's registry has a SymmetricChainPotential of its own, but its shipped term list is
    // configuration rather than code, so only Boltz's is claimed here.
    if (D.constraintFamily == "boltz2") {
      symmetricChainGuidance(batch, batch.symmetricChains);
      planarGuidance(batch, batch.planarIndex);
    }
    // 0 boltz2, 1 protenix2. The sampler cannot tell them apart otherwise.
    batch.guidanceModel.assign(1, D.name == "protenix2" ? 1.f : 0.f);
  }
#endif
  // OpenDDE's make_dummy_feature copies the final restype into both the
  // query and profile, including ligands. Real alignments use the MSA pool.
  if (familyBase(familyName) == "opendde" && !alignment.present && args.option("template-slots").empty()) {
    for (int t = 0; t < batch.tokens; ++t) {
      batch.msa[t] = batch.aatype[t];
      auto row = batch.profile.begin() + (size_t)t * RESTYPES;
      std::fill_n(row, RESTYPES, 0.f);
      row[batch.aatype[t]] = 1.f;
    }
  }
  if (D.unknownMasked) clearUnknownMsa(batch, unknownMaskedTokens(batch));   // (after every family's own MSA rows)
  // Protenix, Mol-1, and both OpenDDE releases remap DNA unknown (class 30) to
  // MSA alphabet slot 31, leaving the 31-class profile and RNA unknowns at 30
  // (protenixDnClass: af3-any-model's PROTENIX_DN_CLASS, evoformer.protenix_msa_rows).
  // Run after OpenDDE's single-sequence fill and unknownMasked query rewrite.
  if (!D.msaFree && D.protenixDnClass && !prepackedProtenixDnaDone) protenixMsaDnaUnknown(batch);
  // helico (msaFree): trained with no alignment by any route - the port skips the MSA module, and s_inputs' profile and
  // deletion mean are zero whatever the job's alignment held (Helico's model/features.py build_s_inputs, use_msa=False)
  if (D.msaFree) {
    std::fill(batch.profile.begin(), batch.profile.end(), 0.0f);
    std::fill(batch.deletionMean.begin(), batch.deletionMean.end(), 0.0f);
  }
  // (--contacts-top=: a value left empty is a value the caller meant to give and did not. helicoContactState reads the
  //  count from a string and cannot tell a blank from an absent one - it would quietly keep the default top - so the
  //  blank is refused by name here, ahead of all three paths below, rather than inside helico_contacts.h)
  if (args.given("contacts-top") && args.option("contacts-top").empty())
    throw std::runtime_error("--contacts-top=: want a count of pairs");
  // (the --mfold flags are cf-mfold's, read for --contacts=mfold alone: beside a --contacts file, or with no --contacts
  //  at all, --mfold-out=<file> wrote no file and --mfold-ensemble=banana was never parsed, each exiting 0 - as
  //  --contacts-top without a map is refused below. And --mfold-ensemble= is a count left empty, where
  //  predictedContacts would quietly keep its 8)
  for (const char* n : {"mfold", "mfold-weights", "mfold-ensemble", "mfold-out"})
    if (args.given(n) && args.option("contacts") != "mfold")
      throw std::runtime_error(std::string("--") + n + " is cf-mfold's, read for --contacts=mfold, and there is none");
  if (args.given("mfold-ensemble") && args.option("mfold-ensemble").empty())
    throw std::runtime_error("--mfold-ensemble=: want a count of realisations");
  // helico's contact map (helico_contacts.h), which no other family reads: refused for them rather than dropped
  if (helicoContacts) {
    if (!args.option("contacts").empty() || !args.option("contacts-top").empty())
      throw std::runtime_error("helicoContacts and --contacts/--contacts-top cannot be combined");
    out.said.push_back(helicoContactState(batch, *helicoContacts));
  } else if (!args.option("contacts").empty()) {
    if (dRow.name != "helico")
      throw std::runtime_error("--contacts is Helico's contact map (--model=helico); " + familyName + " reads none");
    if (args.option("contacts") == "mfold") {      // (predicted here, by cf-mfold: helico_contacts.h predictedContacts)
      std::string from;
      auto seed32 = [](double s) -> uint64_t {
        if (!std::isfinite(s) || s == 0.0) return 0u;
        double m = std::fmod(std::trunc(s), 4294967296.0);
        if (m < 0.0) m += 4294967296.0;
        return (uint64_t)(uint32_t)m;
      };
      const std::string text = predictedContacts(batch, args.option("mfold"), args.option("mfold-weights"),
                                                 args.option("mfold-ensemble"), seed32(o.conformerSeed), from);
      out.said.push_back(from);
      if (!args.option("mfold-out").empty()) {      // (--mfold-out=<file>: the predicted map kept, for a page to draw)
        std::ofstream keep(args.option("mfold-out"), std::ios::binary);
        if (!(keep << text)) throw std::runtime_error("--mfold-out=" + args.option("mfold-out") + ": cannot write it");
      }
      out.said.push_back(helicoContactState(batch, "cf-mfold", text, args.option("contacts-top")));
    } else {
      out.said.push_back(helicoContactState(batch, args.option("contacts"), readFile(args.option("contacts")), args.option("contacts-top")));
    }
  } else if (!args.option("contacts-top").empty()) {
    throw std::runtime_error("--contacts-top cuts a --contacts file, and there is none");
  }
  // the trunk's rows a pass, drawn afresh each (msa_draw.h): AF3's num_msa 1024, or the family's own (dialect msaDepth:
  // OpenDDE's msa_depth 1280, config/data.py)
  const std::string stated = dRow.value("msaDepth");
  const std::string depth = stated == "null" ? "1024" : stated;
  {
    if (args.has("max-msa"))
      throw std::runtime_error("--max-msa expects a positive integer value (use --max-msa=<n>)");
    const std::string rawMsa = args.option("max-msa", depth);
    const double asked = jsFlagNumberOf(rawMsa);
    if (!std::isfinite(asked) || asked < 1 || asked > INT32_MAX || asked != std::floor(asked))
      throw std::runtime_error("--max-msa=" + rawMsa + ": want a whole number >= 1");
    batch.numMsa = (int)asked;
  }
  // Build after the flat-MSA fallback, which can replace the entire batch. IDs before RF3
  // regroups atoms are the ones in the request. An affinity crop writes full periods below.
  if (std::find(request.polymerCyclic.begin(), request.polymerCyclic.end(), (char)1) != request.polymerCyclic.end()) {
    if (!affinity) {
      std::vector<int> chainOfToken(batch.tokens);
      for (int t = 0; t < batch.tokens; ++t) chainOfToken[t] = batch.outputAsymId[t] - 1;
      batch.cyclicPeriod = cyclicPeriods(chainOfToken, batch.residueIndex, request.polymerCyclic);
      if (familyName == "rosettafold3") joinRingEnds(batch, chainOfToken, allKinds, request.polymerCyclic);
      // Like bond-inferred rings and the affinity crop, Boltz-2 wraps in model numbering.
      if (familyName == "boltz2" && !numbering.model.empty()) {
        for (int t = 0; t < batch.tokens; ++t) if (batch.cyclicPeriod[t] > 0) {
          const int c = chainOfToken[t];
          batch.cyclicPeriod[t] = boltzAffinityCyclicPeriod(c + 1, (int)allChains.at(c).size(), numbering.model);
        }
      }
    }
    // HelixFold3 gates its residue-offset bins on an EQUAL residue index (relposSameResidue), so it is told no offset
    // between two residues at all: a ring has nothing to wrap there, and folding it would quietly fold a linear chain
    if (familyName == "helixfold3")
      throw std::runtime_error("HelixFold3 reads no residue offset between residues (its relative position is gated on an "
                               "equal residue index), so it cannot be told a chain is cyclic: fold it with another model");
    int n = 0;
    for (char c : request.polymerCyclic) n += c != 0;
    out.said.push_back("job: " + std::to_string(n) + " cyclic chain" + (n == 1 ? "" : "s") + ", head to tail");
  }
  const bool hasModelNumbering = !numbering.model.empty();
  std::vector<int> sequencePositions;
  if (hasModelNumbering) {
    sequencePositions = batch.residueIndex;
    batch.residueIndex = numberedResidues(batch, numbering.model);
  }
  const auto& chains = allChains;
  E.list.reserve(E.list.size() + 128 + batch.ligandSpans.size() * 8 + batch.modifiedSpans.size() * 32);
  RawWords* prepackedMsaPtr = !prepackedChaiMsa.empty() ? &prepackedChaiMsa
                             : !prepackedBoltzMsa.empty() ? &prepackedBoltzMsa
                             : !prepackedAf3Msa.empty() ? &prepackedAf3Msa : nullptr;
  addBatchConsume(E, batch, !D.chaiTokenEmbedding, D.structuralTokens, nullptr, prepackedMsaPtr,
                  prepackedChaiSource.empty() ? nullptr : &prepackedChaiSource,
                  prepackedChaiPaired.empty() ? nullptr : &prepackedChaiPaired);
  if (methodId && !affinity) {
    E.m("batch.method", *methodId);
    out.said.push_back("Boltz-2 method conditioning: " + args.option("method") + " (id " + std::to_string(*methodId) + ")");
  }
  if (affinity) {   // the affinity head's own inputs (boltz_affinity.h), and the pass's method: "other"
    std::vector<int> binder(batch.tokens, 0);
    for (int t = 0; t < batch.tokens; ++t) binder[t] = batch.outputAsymId[t] == affinityAsym ? 1 : 0;
    E.i("batch.affinityBinder", std::move(binder));
    E.t("batch.affinityProfile", affinityProfile(batch));
    E.m("batch.method", 4);
  }
  // Release consumed raw MSA byte buffers before subsequent structural/template allocations.
  std::vector<int8_t>{}.swap(batch.msa);
  std::vector<uint8_t>{}.swap(batch.deletionMatrix);
  std::vector<uint8_t>{}.swap(batch.msaMask);
  if (!affinityCyclicChains.empty()) {
    std::vector<int> periods(batch.tokens, 0);
    for (int t = 0; t < batch.tokens; ++t) {
      const int chain = batch.outputAsymId[t] - 1;  // batch asym IDs start at 1; input selectors start at 0
      if (affinityCyclicChains.count(chain)) {
        const int length = (int)allChains[chain].size();
        periods[t] = boltzAffinityCyclicPeriod(chain + 1, length, numbering.model);
      }
    }
    E.i("batch.features.cyclicPeriod", std::move(periods));
  }
  E.i("batch.outputAsymId", batch.outputAsymId);
  if (D.chaiTokenEmbedding) addEsm2Inputs(E, batch, o, request);
  E.i("batch.contactClasses", af3ContactClasses(batch));
  if (D.structuralTokens) addStructural(E, batch);
  out.tokens = batch.tokens;
  if (hasModelNumbering) batch.residueIndex = std::move(sequencePositions);

  // the template slots (templates.h, each part by the page's buildTemplate), rf3's stereocentres, then the embedder's
  // passes - in the exporter's order
  // helico: its template embedder never reads a template - it always builds Protenix's four dummy slots (Helico's
  // model/template.py) - so one handed in would be taken by weights that never saw one: refused, never folded
  if (dRow.name == "helico") {
    bool any = !args.option("template").empty() || args.has("search-templates") || !args.option("template-search-chains").empty();
    for (auto& list : jobTemplates) any = any || !list.empty();
    if (any) throw std::runtime_error("helico takes no template (its weights only ever saw empty slots); give it --contacts=");
  }
  bool msaMode = alignment.present || jobAlignment || args.has("search") || args.has("search-templates")
                 || !args.option("template").empty() || !args.option("template-search-chains").empty();
  for (auto& list : jobTemplates) msaMode = msaMode || !list.empty();
  if (D.noTemplateEmbedder) {
    E.m("template.passes", 0);
    nucleoTemplates(E, out.said, batch, rnaSlots);
  } else addTemplates(out, args, batch, D, chains, jobTemplates, haveJob ? &request : nullptr, found, msaMode);
  // (the job's declared bonds as LINK records, as export-model.mjs passes them to toPdb)
  batch.asymId = std::move(batch.outputAsymId);
  applyOutputResidueNumbering(batch, request, numbering.output);
  // helixfold3 predicts every polymer residue's OXT and OP3 (dropTerminalAtoms "s:all") and WRITES an OXT only at a chain's
  // last residue and an OP3 only at its first (its output label mask, helixfold/infer_scripts; colabfold-jax
  // confidences.helixfold3_written_atoms): filter directly on Batch asymId and sequence position so 5-digit/non-monotonic
  // residue labels and >62 wrapped PDB chain letters keep exact terminal atoms.
  const bool hf3TerminalOnly = dRow.name == "helixfold3";
  try { out.pdb = pdbTemplateText(batch, haveJob ? &request.bonds : nullptr, &out.chainIds, hf3TerminalOnly); }
  catch (const std::exception& e) { out.said.push_back(std::string("no PDB template (") + e.what() + "); the native writer will name residues itself"); }
  const size_t nCompSpans = batch.ligandSpans.size() + batch.modifiedSpans.size();
  if (nCompSpans > 0) {
    out.components.reserve(nCompSpans * 16);
    auto appendSpanLine = [&](int from, int count, const std::string& code) {
      char numBuf[32];
      auto r1 = std::to_chars(numBuf, numBuf + sizeof(numBuf), from);
      out.components.append(numBuf, (size_t)(r1.ptr - numBuf));
      out.components.push_back(' ');
      auto r2 = std::to_chars(numBuf, numBuf + sizeof(numBuf), count);
      out.components.append(numBuf, (size_t)(r2.ptr - numBuf));
      out.components.push_back(' ');
      out.components.append(code);
      out.components.push_back('\n');
    };
    for (auto& sp : batch.ligandSpans) appendSpanLine(sp.from, sp.count, sp.code);
    for (auto& sp : batch.modifiedSpans) appendSpanLine(sp.from, sp.count, sp.code);
  }
  return out;
}
#else
;
#endif

}  // namespace lf
