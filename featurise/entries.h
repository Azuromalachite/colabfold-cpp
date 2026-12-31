// The exporters' output: <dir>/model.bin (raw little-endian 4-byte elements) and <dir>/model.idx, one line an
// entry - `t <name> <offset> <length>` float32, `i ...` int32, `m <name> <value>` a number - written in the order
// af3/export-model.mjs's walk writes them (its `add`: a typed array always, a plain number array as float32 -
// an EMPTY array of anything as a float32 entry of length 0 - a number with JavaScript's String(), a boolean 0/1,
// strings skipped, an object's keys in their insertion order). The index goes last and atomically, since a binary
// may be waiting for it.
#pragma once
#include "feat_parts.h"
#include <cerrno>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "featurise.h"
#include "jsnum.h"
#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_ENTRIES_X86_AVX2
#define LF_ENTRIES_X86_AVX2 0
#elif !defined(LF_ENTRIES_X86_AVX2)
#define LF_ENTRIES_X86_AVX2 1
#endif
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf {

// 64-byte-aligned, zero-init-free RAII word buffer for large flat tensors handed directly to Entries.
// Avoids std::vector's single-threaded zero-fill pass before parallel full-buffer writes and enables
// 32-byte-aligned AVX2 non-temporal streaming stores.
struct RawWords {
  static_assert(sizeof(int) == 4 && sizeof(float) == 4 && sizeof(uint32_t) == 4,
                "RawWords requires 32-bit int, float, and uint32_t");
  static constexpr size_t ALIGN = 64;

 private:
  enum class AllocKind : uint8_t { New = 0, Calloc = 1, Mmap = 2 };
  void* ptr_ = nullptr;
  size_t count_ = 0;
  AllocKind allocKind_ = AllocKind::New;

  bool tryMmapHuge(size_t n) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
    (void)n;
    return false;
#endif
#endif
    if (n > std::numeric_limits<size_t>::max() / 4) return false;
    const size_t rawBytes = n * 4;
    if (rawBytes < (size_t)2 * 1024 * 1024) return false;
    void* p = ::mmap(nullptr, rawBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    (void)::madvise(p, rawBytes, MADV_HUGEPAGE);
    ptr_ = p; count_ = n; allocKind_ = AllocKind::Mmap;
    return true;
#else
    (void)n;
    return false;
#endif
  }

 public:
  RawWords() noexcept = default;
  explicit RawWords(size_t n) { allocate(n); }
  ~RawWords() noexcept { reset(); }
  RawWords(RawWords&& o) noexcept : ptr_(o.ptr_), count_(o.count_), allocKind_(o.allocKind_) {
    o.ptr_ = nullptr; o.count_ = 0; o.allocKind_ = AllocKind::New;
  }
  RawWords& operator=(RawWords&& o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = o.ptr_; count_ = o.count_; allocKind_ = o.allocKind_;
      o.ptr_ = nullptr; o.count_ = 0; o.allocKind_ = AllocKind::New;
    }
    return *this;
  }
  RawWords(const RawWords& o) {
    if (o.count_) { allocate(o.count_); std::memcpy(ptr_, o.ptr_, o.count_ * 4); }
  }
  RawWords& operator=(const RawWords& o) {
    if (this != &o) { RawWords tmp(o); *this = std::move(tmp); }
    return *this;
  }
  void allocate(size_t n) {
    reset();
    if (n == 0) return;
    if (n > (std::numeric_limits<size_t>::max() - (ALIGN - 1)) / 4) throw std::bad_alloc();
    if (tryMmapHuge(n)) return;
    const size_t rawBytes = n * 4;
#if defined(__cpp_aligned_new) && __cpp_aligned_new >= 201606L
    const size_t allocBytes = (rawBytes + (ALIGN - 1)) & ~(ALIGN - 1);
    ptr_ = ::operator new(allocBytes, std::align_val_t{ALIGN});
#else
    ptr_ = ::operator new(rawBytes);
#endif
    count_ = n; allocKind_ = AllocKind::New;
  }
  // Zero-initialized 4-byte word buffer (mmap+MADV_HUGEPAGE for >= 2 MB on Linux, calloc otherwise).
  void allocateZeroed(size_t n) {
    reset();
    if (n == 0) return;
    if (n > std::numeric_limits<size_t>::max() / 4) throw std::bad_alloc();
    if (tryMmapHuge(n)) return;
    ptr_ = std::calloc(n, 4);
    if (!ptr_) throw std::bad_alloc();
    count_ = n; allocKind_ = AllocKind::Calloc;
  }
  static RawWords zeroed(size_t n) { RawWords r; r.allocateZeroed(n); return r; }
  void reset() noexcept {
    if (ptr_) {
      if (allocKind_ == AllocKind::Mmap) {
#if defined(__linux__)
        (void)::munmap(ptr_, count_ * 4);
#endif
      } else if (allocKind_ == AllocKind::Calloc) {
        std::free(ptr_);
      } else {
#if defined(__cpp_aligned_new) && __cpp_aligned_new >= 201606L
        ::operator delete(ptr_, std::align_val_t{ALIGN});
#else
        ::operator delete(ptr_);
#endif
      }
      ptr_ = nullptr;
    }
    count_ = 0; allocKind_ = AllocKind::New;
  }
  void* data() noexcept { return ptr_; }
  const void* data() const noexcept { return ptr_; }
  int* asInt() noexcept { return static_cast<int*>(ptr_); }
  const int* asInt() const noexcept { return static_cast<const int*>(ptr_); }
  float* asFloat() noexcept { return static_cast<float*>(ptr_); }
  const float* asFloat() const noexcept { return static_cast<const float*>(ptr_); }
  uint32_t* asU32() noexcept { return static_cast<uint32_t*>(ptr_); }
  const uint32_t* asU32() const noexcept { return static_cast<const uint32_t*>(ptr_); }
  size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }
  bool aligned32() const noexcept { return ptr_ != nullptr && (reinterpret_cast<uintptr_t>(ptr_) & 31u) == 0u; }
};

namespace entries_detail {

struct FileGuard {
  FILE* f_ = nullptr;
  explicit FileGuard(FILE* f) noexcept : f_(f) {}
  FileGuard(const FileGuard&) = delete;
  FileGuard& operator=(const FileGuard&) = delete;
  ~FileGuard() noexcept { if (f_) { const int saved = errno; std::fclose(f_); errno = saved; } }
  FILE* get() const noexcept { return f_; }
  explicit operator bool() const noexcept { return f_ != nullptr; }
  int close() noexcept { FILE* f = f_; f_ = nullptr; return f ? std::fclose(f) : 0; }
};

}  // namespace entries_detail

struct Entries {
  // Backing tensor storage is encapsulated inside a single std::variant so callers cannot read an inactive
  // buffer when an exporter moves a vector vs RawWords; large float32/int32 arrays move in without copying.
  struct E {
    char kind;
    std::string name;
    std::string value;

   private:
    friend struct Entries;
    struct ZeroWords { size_t n = 0; };
    using Payload = std::variant<std::monostate, std::vector<float>, std::vector<int>, RawWords, ZeroWords>;
    Payload payload_;

    E(char k, std::string nm, std::string val, Payload p = {}) noexcept
        : kind(k), name(std::move(nm)), value(std::move(val)), payload_(std::move(p)) {}

   public:
    E(const E&) = default;
    E(E&&) noexcept = default;
    E& operator=(E&&) noexcept = default;
    E& operator=(const E& o) { if (this != &o) { E tmp(o); *this = std::move(tmp); } return *this; }

    bool isMeta() const noexcept { return kind == 'm'; }
    bool isFloat() const noexcept { return kind == 't'; }
    bool isInt() const noexcept { return kind == 'i'; }
    bool isZero() const noexcept { return payload_.index() == 4; }
    size_t size() const noexcept {
      switch (payload_.index()) {
        case 1: return std::get<1>(payload_).size();
        case 2: return std::get<2>(payload_).size();
        case 3: return std::get<3>(payload_).size();
        case 4: return std::get<4>(payload_).n;
        default: return 0;
      }
    }
    size_t bytes() const {
      const size_t n = size();
      if (n > std::numeric_limits<size_t>::max() / 4) throw std::overflow_error("Entries::E::bytes overflow");
      return n * 4;
    }
    const void* data() const noexcept {
      switch (payload_.index()) {
        case 1: { const auto& v = std::get<1>(payload_); return v.empty() ? nullptr : v.data(); }
        case 2: { const auto& v = std::get<2>(payload_); return v.empty() ? nullptr : v.data(); }
        case 3: return std::get<3>(payload_).data();
        default: return nullptr;
      }
    }
    const float* asFloat() const noexcept {
      if (kind != 't') return nullptr;
      if (const auto* v = std::get_if<std::vector<float>>(&payload_)) return v->empty() ? nullptr : v->data();
      if (const auto* r = std::get_if<RawWords>(&payload_)) return r->asFloat();
      return nullptr;
    }
    const int* asInt() const noexcept {
      if (kind != 'i') return nullptr;
      if (const auto* v = std::get_if<std::vector<int>>(&payload_)) return v->empty() ? nullptr : v->data();
      if (const auto* r = std::get_if<RawWords>(&payload_)) return r->asInt();
      return nullptr;
    }
  };

#ifndef _GLIBCXX_DEBUG
  static_assert(sizeof(E) <= 112, "Entries::E must remain compact (<= 112 bytes)");
#else
  static_assert(sizeof(E) <= 160, "Entries::E must remain compact under _GLIBCXX_DEBUG (<= 160 bytes)");
#endif
  static_assert(std::is_nothrow_move_constructible_v<E>, "Entries::E must be nothrow move-constructible");
  static_assert(std::is_nothrow_move_assignable_v<E>, "Entries::E must be nothrow move-assignable");

  std::vector<E> list;
  void m(const std::string& name, double v) { list.push_back(E('m', name, jsNumber(v))); }
  void flag(const std::string& name, bool v) { list.push_back(E('m', name, v ? "1" : "0")); }
  void text(const std::string& name, const std::string& v) { list.push_back(E('m', name, v)); }   // AF2's meta/model
  void t(const std::string& name, const std::vector<float>& v) {
    RawWords rw(v.size());
    if (!v.empty()) std::memcpy(rw.data(), v.data(), v.size() * 4);
    list.push_back(E('t', name, {}, std::move(rw)));
  }
  void t(const std::string& name, std::vector<float>&& v) { list.push_back(E('t', name, {}, std::move(v))); }
  void i(const std::string& name, std::vector<int>&& v) { list.push_back(E('i', name, {}, std::move(v))); }
  void tRaw(const std::string& name, RawWords&& r) { list.push_back(E('t', name, {}, std::move(r))); }
  void iRaw(const std::string& name, RawWords&& r) { list.push_back(E('i', name, {}, std::move(r))); }
  void t(const std::string& name, const std::vector<double>& v) { t(name, std::vector<float>(v.begin(), v.end())); }   // a JS number array: Float32Array.from
  void i(const std::string& name, const std::vector<int>& v) {
    RawWords rw(v.size());
    if (!v.empty()) std::memcpy(rw.data(), v.data(), v.size() * 4);
    list.push_back(E('i', name, {}, std::move(rw)));
  }
  void empty(const std::string& name) { list.push_back(E('t', name, {})); }   // [] -> a float32 entry of length 0
  void zeroFloat(const std::string& name, size_t n) { list.push_back(E('t', name, {}, E::ZeroWords{n})); }
  void zeroInt(const std::string& name, size_t n) { list.push_back(E('i', name, {}, E::ZeroWords{n})); }

  void write(const std::string& dir) const {
    if (dir.empty()) throw std::runtime_error("cannot create " + dir);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec)) throw std::runtime_error("cannot create " + dir);
    // (a folder used before: its index goes first, or a failure below leaves it beside another job's bytes)
    if (std::remove((dir + "/model.idx").c_str()) != 0 && errno != ENOENT)
      throw std::runtime_error("cannot replace " + dir + "/model.idx");
    std::string idx;
    idx.reserve(list.size() * 48);
    {
      entries_detail::FileGuard bin(std::fopen((dir + "/model.bin").c_str(), "wb"));
      if (!bin) throw std::runtime_error("cannot write " + dir + "/model.bin");
      size_t offset = 0;
      for (const auto& e : list) {
        if (e.kind == 'm') { idx += "m "; idx += e.name; idx.push_back(' '); idx += e.value; idx.push_back('\n'); continue; }
        const size_t sz = e.size();
        if (sz > std::numeric_limits<size_t>::max() - offset) throw std::overflow_error("model.bin offset overflow");
        idx.push_back(e.kind); idx.push_back(' '); idx += e.name; idx.push_back(' ');
        idx += std::to_string(offset); idx.push_back(' '); idx += std::to_string(sz); idx.push_back('\n');
        if (sz) {
          if (!e.isZero()) {
            if (std::fwrite(e.data(), 4, sz, bin.get()) != sz) throw std::runtime_error("short write to " + dir + "/model.bin");
          } else {
            static constexpr size_t kZeroChunkWords = 65536;
            static const uint32_t kZeroChunk[kZeroChunkWords]{};
            size_t rem = sz;
            while (rem > 0) {
              const size_t take = std::min(rem, kZeroChunkWords);
              if (std::fwrite(kZeroChunk, 4, take, bin.get()) != take)
                throw std::runtime_error("short write to " + dir + "/model.bin");
              rem -= take;
            }
          }
        }
        offset += sz;
      }
      if (bin.close() != 0) throw std::runtime_error("cannot write " + dir + "/model.bin");      // (a full disk shows at the close)
    }
    const std::string tmp = dir + "/model.idx.tmp";
    {
      entries_detail::FileGuard f(std::fopen(tmp.c_str(), "wb"));
      if (!f) throw std::runtime_error("cannot write " + tmp);
      const bool whole = idx.empty() || std::fwrite(idx.data(), 1, idx.size(), f.get()) == idx.size();
      if (f.close() != 0 || !whole) { std::remove(tmp.c_str()); throw std::runtime_error("cannot write " + tmp); }
    }
    if (std::rename(tmp.c_str(), (dir + "/model.idx").c_str()) != 0) {
      std::remove(tmp.c_str());
      throw std::runtime_error("cannot rename " + tmp);
    }
  }
  size_t words() const noexcept { size_t n = 0; for (const auto& e : list) n += e.size(); return n; }
};

inline void addGather(Entries& e, const std::string& name, const Gather& g) {
  e.i(name + ".indices", g.indices);
  e.t(name + ".mask", g.mask);
  e.m(name + ".count", g.count);
}

inline void addGather(Entries& e, const std::string& name, Gather&& g) {
  e.i(name + ".indices", std::move(g.indices));
  e.t(name + ".mask", std::move(g.mask));
  e.m(name + ".count", g.count);
}

inline void addBonds(Entries& e, const std::string& name, const std::vector<CompBond>& bonds) {
  if (bonds.empty()) { e.empty(name); return; }
  for (size_t j = 0; j < bonds.size(); ++j) {
    std::string p = name + "." + std::to_string(j);
    e.m(p + ".from", bonds[j].from); e.m(p + ".to", bonds[j].to); e.m(p + ".order", bonds[j].order);
  }
}

namespace entries_detail {

#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
inline bool entriesHasAvx2() noexcept { return lf::detail::hasAvx2(); }

template <bool StreamStores>
__attribute__((target("avx2")))
inline void packMsaCellsAvx2Impl(const int8_t* msa, const uint8_t* del, const uint8_t* msk, const int* prd,
                                 int* dst, size_t lo, size_t hi) noexcept {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vBit16 = _mm256_set1_epi32(1 << 16);
  size_t k = lo;
  if (!prd) {
    if constexpr (StreamStores) {
      while (k < hi && ((reinterpret_cast<uintptr_t>(dst + k) & 31u) != 0u)) {
        dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16);
        ++k;
      }
    }
    for (; k + 8 <= hi; k += 8) {
      const __m256i vMsa = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msa + k)));
      const __m256i vDel = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(del + k))), 8);
      const __m256i vMsk = _mm256_andnot_si256(
          _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msk + k))), vZero), vBit16);
      const __m256i res = _mm256_or_si256(_mm256_or_si256(vMsa, vDel), vMsk);
      if constexpr (StreamStores) _mm256_stream_si256((__m256i*)(dst + k), res);
      else _mm256_storeu_si256((__m256i*)(dst + k), res);
    }
    for (; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16);
  } else {
    const __m256i vBit17 = _mm256_set1_epi32(1 << 17);
    if constexpr (StreamStores) {
      while (k < hi && ((reinterpret_cast<uintptr_t>(dst + k) & 31u) != 0u)) {
        dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16) | (prd[k] ? (1 << 17) : 0);
        ++k;
      }
    }
    for (; k + 8 <= hi; k += 8) {
      const __m256i vMsa = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msa + k)));
      const __m256i vDel = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(del + k))), 8);
      const __m256i vMsk = _mm256_andnot_si256(
          _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(msk + k))), vZero), vBit16);
      const __m256i vPrd = _mm256_andnot_si256(
          _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(prd + k)), vZero), vBit17);
      const __m256i res = _mm256_or_si256(_mm256_or_si256(vMsa, vDel), _mm256_or_si256(vMsk, vPrd));
      if constexpr (StreamStores) _mm256_stream_si256((__m256i*)(dst + k), res);
      else _mm256_storeu_si256((__m256i*)(dst + k), res);
    }
    for (; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16) | (prd[k] ? (1 << 17) : 0);
  }
  if constexpr (StreamStores) _mm_sfence();
}
#endif

inline void packMsaCellsScalar(const int8_t* msa, const uint8_t* del, const uint8_t* msk, const int* prd,
                               int* dst, size_t lo, size_t hi) noexcept {
  if (!prd) {
    for (size_t k = lo; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16);
  } else {
    for (size_t k = lo; k < hi; ++k)
      dst[k] = (msa[k] & 0xff) | ((int)del[k] << 8) | ((msk[k] != 0 ? 1 : 0) << 16) | (prd[k] ? (1 << 17) : 0);
  }
}

inline void validateMsaBuffers(const Batch& b) {
  const size_t n = b.msa.size();
  if (b.deletionMatrix.size() != n || b.msaMask.size() != n)
    throw std::runtime_error("MSA buffer sizes do not match msa");
  if (b.msaPairedBits && b.msaPaired.size() != n)
    throw std::runtime_error("msaPaired size does not match msa");
}

inline void packMsaCellsPtr(const Batch& b, int* dst, bool allowStream) {
  validateMsaBuffers(b);
  const size_t n = b.msa.size();
  if (n == 0) return;
  const int8_t* msa = b.msa.data();
  const uint8_t* del = b.deletionMatrix.data();
  const uint8_t* msk = b.msaMask.data();
  const int* prd = b.msaPairedBits ? b.msaPaired.data() : nullptr;
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = entriesHasAvx2();
  const bool useStream = useAvx2 && allowStream && n >= (size_t)512 * 1024;
#else
  (void)allowStream;
#endif
  auto run = [&](size_t lo, size_t hi, size_t) {
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
    if (useStream) { packMsaCellsAvx2Impl<true>(msa, del, msk, prd, dst, lo, hi); return; }
    if (useAvx2) { packMsaCellsAvx2Impl<false>(msa, del, msk, prd, dst, lo, hi); return; }
#endif
    packMsaCellsScalar(msa, del, msk, prd, dst, lo, hi);
  };
  if (n >= (size_t)512 * 1024) detail::parallelFor(n, (size_t)128 * 1024, run);
  else run(0, n, 0);
}

}  // namespace entries_detail

// Packs batch MSA cells into `packed` (safe in-place when `&packed == &b.msaPaired`).
inline void packMsaCellsInto(const Batch& b, std::vector<int>& packed) {
  entries_detail::validateMsaBuffers(b);
  const size_t n = b.msa.size();
  if (packed.size() != n) packed.resize(n);
  if (n == 0) return;
  const bool inPlace = b.msaPairedBits && (packed.data() == b.msaPaired.data());
  entries_detail::packMsaCellsPtr(b, packed.data(), !inPlace);
}

inline RawWords packMsaCellsRaw(const Batch& b) {
  entries_detail::validateMsaBuffers(b);
  RawWords packed(b.msa.size());
  if (!packed.empty()) entries_detail::packMsaCellsPtr(b, packed.asInt(), packed.aligned32());
  return packed;
}

inline std::vector<int> packMsaCells(const Batch& b) {
  std::vector<int> packed(b.msa.size());
  packMsaCellsInto(b, packed);
  return packed;
}

namespace entries_detail {

struct BatchConsumeOptions {
  bool withBondMatrix = true;
  bool keepStructural = false;
  std::vector<int>* preallocPacked = nullptr;
  RawWords* prepackedMsa = nullptr;
  RawWords* prepackedSource = nullptr;
  RawWords* prepackedPaired = nullptr;
};

inline size_t expectedMsaCells(const Batch& b, const char* errMsg) {
  if (b.sequences < 0 || b.tokens < 0) throw std::runtime_error(errMsg);
  const size_t rows = static_cast<size_t>(b.sequences);
  const size_t cols = static_cast<size_t>(b.tokens);
  if (cols > 0 && rows > std::numeric_limits<size_t>::max() / cols) throw std::runtime_error(errMsg);
  return rows * cols;
}

// Single source of truth for Batch serialization (`withBondMatrix` false: chai-1's `delete batch.bondMatrix`).
// When `Consume` is true, moves large vectors that no post-addBatch stage reads directly into Entries.
template <bool Consume, class BatchT>
inline void addBatchImpl(Entries& e, BatchT& b, const BatchConsumeOptions& opts) {
  const std::string p = "batch.";
  auto emitF = [&](const std::string& name, auto& vec, bool canMove = true) {
    if constexpr (Consume) { if (canMove) { e.t(name, std::move(vec)); return; } }
    (void)canMove;
    e.t(name, vec);
  };
  auto emitI = [&](const std::string& name, auto& vec, bool canMove = true) {
    if constexpr (Consume) { if (canMove) { e.i(name, std::move(vec)); return; } }
    (void)canMove;
    e.i(name, vec);
  };
  auto emitGather = [&](const std::string& name, auto& g) {
    if constexpr (Consume) addGather(e, name, std::move(g));
    else addGather(e, name, g);
  };
  auto emitPrepacked = [&](const std::string& name, auto& vec, RawWords* pre, const char* err) {
    if constexpr (Consume) {
      if (pre) {
        if (pre->size() != expectedMsaCells(b, err)) throw std::runtime_error(err);
        if (!pre->empty()) e.iRaw(name, std::move(*pre));
        return;
      }
    }
    (void)pre; (void)err;
    if (!vec.empty()) emitI(name, vec);
  };

  emitF(p + "chainLengths", b.chainLengths);
  e.m(p + "tokens", b.tokens); e.m(p + "dense", b.dense); e.m(p + "subsets", b.subsets);
  e.m(p + "atomCount", b.atomCount); e.m(p + "sequences", b.sequences); e.m(p + "pairedRows", b.pairedRows);
  e.m(p + "shape.tokens", b.tokens); e.m(p + "shape.dense", b.dense); e.m(p + "shape.subsets", b.subsets);
  e.m(p + "shape.queries", QUERIES); e.m(p + "shape.keys", b.keys);
  e.i(p + "aatype", b.aatype); emitF(p + "profile", b.profile); emitF(p + "deletionMean", b.deletionMean);
  // The MSA pool packed, an int32 a cell: code | deletion << 8 | mask << 16 (shared/af3/msa-draw.js packMsa)
  if constexpr (Consume) {
    if (opts.prepackedMsa) {
      if (opts.prepackedMsa->size() != expectedMsaCells(b, "the packed alignment is not rows x tokens"))
        throw std::runtime_error("the packed alignment is not rows x tokens");
      e.iRaw(p + "msaPacked", std::move(*opts.prepackedMsa));
    } else if (b.msaPairedBits && b.msaPaired.size() == b.msa.size()) {
      // Boltz-2's msaPaired rides in bit 17 of msaPacked and is never emitted separately: pack in-place to skip a 60 MB alloc.
      packMsaCellsInto(b, b.msaPaired);
      e.i(p + "msaPacked", std::move(b.msaPaired));
    } else if (opts.preallocPacked && opts.preallocPacked->size() == b.msa.size()) {
      packMsaCellsInto(b, *opts.preallocPacked);
      e.i(p + "msaPacked", std::move(*opts.preallocPacked));
    } else {
      e.iRaw(p + "msaPacked", packMsaCellsRaw(b));
    }
  } else {
    e.iRaw(p + "msaPacked", packMsaCellsRaw(b));
  }
  if (b.msaPairedBits) e.m(p + "msaPairedBits", 1);   // (Boltz-2's msa_paired, bit 17 of each cell: boltz_pool.h)
  e.i(p + "residueIndex", b.residueIndex); e.i(p + "tokenIndex", b.tokenIndex); e.i(p + "asymId", b.asymId);
  e.i(p + "entityId", b.entityId); e.i(p + "symId", b.symId); e.t(p + "seqMask", b.seqMask);
  e.t(p + "refPos", b.refPos); e.t(p + "refMask", b.refMask); e.i(p + "refElement", b.refElement);
  const bool dropStruct = !opts.keepStructural;
  emitF(p + "refCharge", b.refCharge, dropStruct);
  emitI(p + "refAtomNameChars", b.refAtomNameChars, dropStruct);
  emitI(p + "refSpaceUid", b.refSpaceUid, dropStruct);
  e.i(p + "displayAtomNameChars", b.displayAtomNameChars); e.t(p + "predDenseAtomMask", b.predDenseAtomMask);
  if (b.hasBonds) {
    if (opts.withBondMatrix) emitF(p + "bondMatrix", b.bondMatrix, dropStruct);
    emitF(p + "bondOrderMatrix", b.bondOrderMatrix);
  }
  if (!b.declaredBondMatrix.empty()) emitF(p + "declaredBondMatrix", b.declaredBondMatrix);
  if (!b.contactConditioning.empty()) {
    emitF(p + "contactConditioning", b.contactConditioning); emitF(p + "contactThreshold", b.contactThreshold);
  }
  if (!b.forcePairs.empty()) {
    emitF(p + "forcePairs", b.forcePairs); emitF(p + "forcePairThreshold", b.forcePairThreshold);
    emitF(p + "forcePairGroup", b.forcePairGroup); emitF(p + "forcePairNegation", b.forcePairNegation);
  }
#if LF_PHYS_GUIDE
  if (!b.connectedPairs.empty()) emitF(p + "connectedPairs", b.connectedPairs);
  if (!b.chiralIndex.empty()) { emitF(p + "chiralIndex", b.chiralIndex); emitF(p + "chiralOrient", b.chiralOrient); }
  if (!b.stereoIndex.empty()) { emitF(p + "stereoIndex", b.stereoIndex); emitF(p + "stereoOrient", b.stereoOrient); }
  if (!b.vdwRadius.empty()) emitF(p + "vdwRadius", b.vdwRadius);
  if (!b.guidanceModel.empty()) emitF(p + "guidanceModel", b.guidanceModel);
  if (!b.pairwiseIndex.empty()) emitF(p + "pairwiseIndex", b.pairwiseIndex);
  if (!b.pairwiseLower.empty()) emitF(p + "pairwiseLower", b.pairwiseLower);
  if (!b.pairwiseUpper.empty()) emitF(p + "pairwiseUpper", b.pairwiseUpper);
  if (!b.pairwiseIsBond.empty()) emitF(p + "pairwiseIsBond", b.pairwiseIsBond);
  if (!b.pairwiseIsAngle.empty()) emitF(p + "pairwiseIsAngle", b.pairwiseIsAngle);
  if (!b.symmetricChains.empty()) emitF(p + "symmetricChains", b.symmetricChains);
  if (!b.planarIndex.empty()) emitF(p + "planarIndex", b.planarIndex);
#endif
  if (!b.contactState.empty()) emitF(p + "contactState", b.contactState);
  if (!b.tokenDistanceRestraint.empty()) {
    emitF(p + "tokenDistanceRestraint", b.tokenDistanceRestraint);
    emitF(p + "tokenPairPocketRestraint", b.tokenPairPocketRestraint);
  }
  if (b.ligandSpans.empty()) e.empty(p + "ligandSpans");
  for (size_t k = 0; k < b.ligandSpans.size(); ++k) {
    const auto& s = b.ligandSpans[k];
    std::string q = p + "ligandSpans." + std::to_string(k);
    e.m(q + ".from", s.from); e.m(q + ".count", s.count);
    addBonds(e, q + ".bonds", s.bonds);
  }
  if (b.modifiedSpans.empty()) e.empty(p + "modifiedSpans");
  for (size_t k = 0; k < b.modifiedSpans.size(); ++k) {
    const auto& s = b.modifiedSpans[k];
    std::string q = p + "modifiedSpans." + std::to_string(k);
    e.m(q + ".from", s.from); e.m(q + ".count", s.count); e.m(q + ".residue", s.residue);
    if (s.atoms.empty()) e.empty(q + ".atoms");
    for (size_t j = 0; j < s.atoms.size(); ++j) {
      const auto& a = s.atoms[j];
      std::string r = q + ".atoms." + std::to_string(j);
      e.m(r + ".element", a.element); e.m(r + ".charge", a.charge); e.flag(r + ".leaving", a.leaving);
      e.m(r + ".x", a.x); e.m(r + ".y", a.y); e.m(r + ".z", a.z);
      if (a.componentSlot >= 0) e.m(r + ".componentSlot", a.componentSlot);
    }
    addBonds(e, q + ".bonds", s.bonds);
    if (s.oneToken) e.flag(q + ".oneToken", true);
    if (s.standard) e.flag(q + ".standard", true);
  }
  e.i(p + "residueOfToken", b.residueOfToken); e.t(p + "chainOfResidue", b.chainOfResidue);
  e.i(p + "isDna", b.isDna); e.i(p + "isRna", b.isRna); e.i(p + "isLigand", b.isLigand); e.i(p + "isModified", b.isModified);
  emitGather(p + "tokenAtomsToQueries", b.tokenAtomsToQueries);
  emitGather(p + "queriesToKeys", b.queriesToKeys);
  emitGather(p + "queriesToTokenAtoms", b.queriesToTokenAtoms);
  emitGather(p + "tokensToQueries", b.tokensToQueries);
  emitGather(p + "tokensToKeys", b.tokensToKeys);
  emitGather(p + "tokenAtomsToPseudoBeta", b.tokenAtomsToPseudoBeta);
  e.i(p + "features.residueIndex", b.residueIndex); emitI(p + "features.tokenIndex", b.tokenIndex);
  e.i(p + "features.asymId", b.asymId);
  emitI(p + "features.entityId", b.entityId, dropStruct); emitI(p + "features.symId", b.symId, dropStruct);
  if (!b.cyclicPeriod.empty()) e.i(p + "features.cyclicPeriod", b.cyclicPeriod);   // (only a job with a cyclic chain)
  emitPrepacked(p + "msaSource", b.msaSource, opts.prepackedSource, "the packed msaSource is not rows x tokens");
  if (!b.msaPairedBits)
    emitPrepacked(p + "msaPaired", b.msaPaired, opts.prepackedPaired, "the packed msaPaired is not rows x tokens");
  if (b.numMsa > 0) e.m(p + "numMsa", b.numMsa);                    // (af3BatchFromA3m sets it after that)
}

}  // namespace entries_detail

// featuriseProtein's returned object, walked (`withBondMatrix` false: chai-1's `delete batch.bondMatrix`)
inline void addBatch(Entries& e, const Batch& b, bool withBondMatrix = true) {
  entries_detail::addBatchImpl<false>(e, b, {withBondMatrix, false, nullptr, nullptr, nullptr, nullptr});
}

// Ownership-transfer twin of addBatch for exportAf3: moves large vectors that no post-addBatch stage reads directly into Entries.
LF_PART_FN(7) void addBatchConsume(Entries& e, Batch& b, bool withBondMatrix = true, bool keepStructural = false,
                            std::vector<int>* preallocPacked = nullptr, RawWords* prepackedMsa = nullptr,
                            RawWords* prepackedSource = nullptr, RawWords* prepackedPaired = nullptr)
#if LF_PART_HAS(7)
{
  entries_detail::addBatchImpl<true>(
      e, b, {withBondMatrix, keepStructural, preallocPacked, prepackedMsa, prepackedSource, prepackedPaired});
}
#else
;
#endif

}  // namespace lf
