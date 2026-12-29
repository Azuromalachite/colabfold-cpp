// The whole generation: noise in, a structure out. Drives `trunk.cuh` over the flow schedule in
// `sampler.cuh`, decodes the last step's clean estimate with `decoder.cuh`, and writes a PDB.
//
// 🔴 ONLY 35 OF THE 897 SEQUENCE COLUMNS MOVE BETWEEN STEPS - `xt_bb_ca` at offset 0 and
// `xt_local_latents` at offset 3 - so the features are exported once and those columns are
// overwritten on the device. The pair track's first 30 columns are its CA distance bins, refilled
// the same way. Everything else about a step is the conditioning, which depends on t alone and is
// exported for every step.
#pragma once
#if defined(__CUDACC__) && !defined(RFD4P_GENERATE_HOST_ONLY)
#include "../../../rfd4p/src/decoder.cuh"
#include "../../../rfd4p/src/sampler.cuh"
#endif
#include "superpose.h"
#include "assign.h"
#include "../featurise/tables.inc"
#include "../../featurise/jsmath.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace rfd4p {

#if defined(__CUDACC__) && !defined(RFD4P_GENERATE_HOST_ONLY)
// x_t into the sequence features: the three CA columns and the thirty-two latent columns.
__global__ void writeStateK(float* __restrict__ feats, const float* __restrict__ bb,
                            const float* __restrict__ ll, int n, int fdim, int latent) {
  const int i = blockIdx.x;
  if (i >= n) return;
  float* row = feats + (size_t)i * fdim;
  for (int c = threadIdx.x; c < 3 + latent; c += blockDim.x) {
    row[c] = c < 3 ? bb[i * 3 + c] : ll[(size_t)i * latent + (c - 3)];
  }
}

// `xt_bb_ca_pair_dists`: a one-hot over `dim` buckets of the CA-CA distance, bucketed right-open
// against `limits[k] = min + (max - min) * k / (dim - 2)`, which is `torch.bucketize(right=False)`.
//
// 🔴 A PADDED TOKEN'S PAIR IS LEFT ALONE, NOT BINNED. The reference skips a row or a column whose
// `padding_mask` is clear, so those thirty columns stay zero where this kernel would have written
// a one-hot of a distance between two positions that are not there. It is inert on an input with
// no padding - which is every case measured here - and that is exactly why it is worth writing
// down rather than discovering on the first padded batch.
__global__ void pairDistBinsK(float* __restrict__ pair, const float* __restrict__ caNm,
                              const float* __restrict__ mask, int n, int pdim, int dim, float mn,
                              float mx) {
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= (size_t)n * n) return;
  const int i = (int)(p / n), j = (int)(p % n);
  if (mask[i] == 0.f || mask[j] == 0.f) return;
  const float dx = caNm[i * 3] - caNm[j * 3];
  const float dy = caNm[i * 3 + 1] - caNm[j * 3 + 1];
  const float dz = caNm[i * 3 + 2] - caNm[j * 3 + 2];
  const float r = sqrtf(dx * dx + dy * dy + dz * dz);
  int bin = 0;
  while (bin < dim - 1 && mn + (mx - mn) * bin / (float)(dim - 2) < r) ++bin;
  float* row = pair + p * pdim;
  for (int c = 0; c < dim; ++c) row[c] = 0.f;
  row[bin] = 1.f;
}

// The emit masks applied to the trunk's two predictions, as `flowEmitMasks` does.
__global__ void maskEmitK(float* __restrict__ x, const float* __restrict__ emit, size_t rows,
                          int dim) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * (size_t)dim && emit[i / dim] == 0.f) x[i] = 0.f;
}
#endif

struct GenOut {
  std::vector<float> coors;      // [n, 37, 3] in Angstrom
  std::vector<uint8_t> atomMask; // [n, 37]
  std::vector<int> residueType;  // [n], -1 where nothing was emitted
};

/**
 * `_format_sample_local_latents`: the decoder's three heads into a structure. Per token, so it runs
 * on the host - the arrays are [n, 147] and [n, 111] and the work is an argmax and a table lookup.
 */
inline GenOut postprocess(int n, int nTypes, const std::vector<float>& logits,
                          const std::vector<float>& coorsFlat, const std::vector<float>& presence,
                          const std::vector<float>& caNm, const std::vector<int>& seq,
                          const std::vector<int>& tokenType, const std::vector<int>& coordGroup,
                          const std::vector<int>& allowed, const std::vector<int>& legal,
                          const std::vector<float>& emit, const std::vector<float>& pad,
                          bool absCoors = false, int nTokenTypes = 7) {
  GenOut out;
  out.coors.assign((size_t)n * 111, 0.f);
  out.atomMask.assign((size_t)n * 37, 0);
  out.residueType.assign(n, -1);
  // `allowed` is a row-major [tableTokenTypes, allowedStride] mask table.
  // Prefer `allowed.size() / nTokenTypes` when evenly divisible (covers both custom
  // [nTokenTypes, stride] tables such as 21x49 and the built-in 7x147 table with nTypes <= 147),
  // falling back to 147 for the built-in 1029-entry table when nTokenTypes exceeds 7.
  constexpr int kBuiltinAllowedTokenTypes = 7;
  constexpr int kBuiltinAllowedStride = (int)(tables::ALLOWED_RESIDUE_TYPES.size() / kBuiltinAllowedTokenTypes);
  const int allowedStride =
      (nTokenTypes > 0 && allowed.size() % (size_t)nTokenTypes == 0)
          ? (int)(allowed.size() / (size_t)nTokenTypes)
          : (allowed.size() == tables::ALLOWED_RESIDUE_TYPES.size() ? kBuiltinAllowedStride : nTypes);
  const int tableTokenTypes =
      allowedStride > 0 && allowed.size() % (size_t)allowedStride == 0
          ? (int)(allowed.size() / (size_t)allowedStride)
          : 0;
  const int maxTokenType = std::max(0, std::min(nTokenTypes, tableTokenTypes) - 1);
  const size_t allowedSize = allowed.size();
  const size_t logitsSize = logits.size();
  const size_t legalSize = legal.size();
  const int* allowedPtr = allowed.data();
  const float* logitsPtr = logits.data();
  const int* legalPtr = legal.data();
  const int* cgPtr = coordGroup.data();
  const float* presPtr = presence.data();
  const float* cfPtr = coorsFlat.data();
  const float* caPtr = caNm.data();
  float* outCoorsPtr = out.coors.data();
  uint8_t* outMaskPtr = out.atomMask.data();
  for (int i = 0; i < n; ++i) {
    const size_t i3 = (size_t)i * 3;
    const size_t i37 = (size_t)i * 37;
    const size_t i111 = (size_t)i * 111;
    if (emit[i] == 0.f) {
      // Not emitted: no residue, but a padded token still carries the sampled CA in slot 1.
      if (pad[i] != 0.f) {
        outMaskPtr[i37 + 1] = 1;
        outCoorsPtr[i111 + 3] = caPtr[i3] * 10.f;
        outCoorsPtr[i111 + 4] = caPtr[i3 + 1] * 10.f;
        outCoorsPtr[i111 + 5] = caPtr[i3 + 2] * 10.f;
      }
      continue;
    }
    int rt = seq[i];
    if (rt == 0) {
      const int tt = std::max(0, std::min(maxTokenType, tokenType[i]));
      int best = 0;
      float bestV = -3.4028234663852886e38f;
      if (tt < tableTokenTypes && allowedStride > 0 && nTypes > 0) {
        const size_t aBase = (size_t)tt * (size_t)allowedStride;
        const size_t lBase = (size_t)i * (size_t)nTypes;
        if (aBase < allowedSize && lBase < logitsSize) {
          const size_t rMax = std::min<size_t>(
              std::min<size_t>((size_t)nTypes, (size_t)allowedStride),
              std::min<size_t>(allowedSize - aBase, logitsSize - lBase));
          const int* aRow = allowedPtr + aBase;
          const float* lRow = logitsPtr + lBase;
          for (size_t r = 0; r < rMax; ++r) {
            if (aRow[r]) {
              const float v = lRow[r];
              if (v > bestV) { bestV = v; best = (int)r; }
            }
          }
        }
      }
      rt = best;    // 0 is `<M>`
    }
    out.residueType[i] = rt;
    if (rt < 0) continue;
    const size_t legBase = (size_t)rt * 37;
    if (legBase >= legalSize) continue;
    const int aMax = (int)std::min<size_t>(37u, legalSize - legBase);
    const int* legRow = legalPtr + legBase;
    const int* cgRow = cgPtr + i37;
    const float* presRow = presPtr + i37;
    const float* cfRow = cfPtr + i111;
    uint8_t* maskRow = outMaskPtr + i37;
    float* outRow = outCoorsPtr + i111;
    const float ca0 = caPtr[i3], ca1 = caPtr[i3 + 1], ca2 = caPtr[i3 + 2];
    for (int a = 0; a < aMax; ++a) {
      if (!legRow[a]) continue;
      if (!(a == 1 || presRow[a] > 0.f || cgRow[a] >= 0)) continue;
      maskRow[a] = 1;
      const size_t a3 = (size_t)a * 3;
      if (a == 1) {
        outRow[a3] = ca0 * 10.f;
        outRow[a3 + 1] = ca1 * 10.f;
        outRow[a3 + 2] = ca2 * 10.f;
      } else if (absCoors) {
        outRow[a3] = cfRow[a3] * 10.f;
        outRow[a3 + 1] = cfRow[a3 + 1] * 10.f;
        outRow[a3 + 2] = cfRow[a3 + 2] * 10.f;
      } else {
        outRow[a3] = (cfRow[a3] + ca0) * 10.f;
        outRow[a3 + 1] = (cfRow[a3 + 1] + ca1) * 10.f;
        outRow[a3 + 2] = (cfRow[a3 + 2] + ca2) * 10.f;
      }
    }
  }
  return out;
}

/**
 * The per-token naming an INPUT structure supplies: its own residue numbers and chain letters.
 *
 * 🔴 EMPTY FOR A CONTIG, AND THAT IS NOT A MISSING CASE. A pure design job has no input, so the
 * token index IS the residue number and the chain letters are the ones this port assigned -
 * which is what `chainName` spells. A job with an input must keep what the file said, or a
 * motif comes out renumbered and no longer superposes on the target it was built against.
 */
// What the page's writer reads off the INPUT atoms (`processSampleToAtoms`), as the featuriser's
// `outputTables` packs it: per token from its first atom, and per input atom keyed by its slot in
// the token's OWN atom37 layout. Empty for a job with no input structure.
struct OutTables {
  std::vector<int> atomize, hetero, entity, insCode, resName, srcComp;   // per token
  std::vector<int> inName, inElem, inCharge, inB, inOcc;                 // per token x 37 (B, occ x2)
  bool present() const { return !inName.empty(); }
};

/** `packString`'s inverse: `words` little-endian ints back to the string, stopping at a zero. */
inline std::string unpackString(const int* w, int words) {
  if (words <= 0) return std::string();
  if (words <= 8) {
    char buf[32];
    size_t len = 0;
    for (int wi = 0; wi < words; ++wi) {
      uint32_t u = (uint32_t)w[wi];
      for (int b = 0; b < 4; ++b) {
        const char c = (char)(u & 0xffu);
        if (!c) return std::string(buf, len);
        buf[len++] = c;
        u >>= 8;
      }
    }
    return std::string(buf, len);
  }
  std::string out;
  out.reserve((size_t)words * 4);
  for (int wi = 0; wi < words; ++wi) {
    uint32_t u = (uint32_t)w[wi];
    for (int b = 0; b < 4; ++b) {
      const char c = (char)(u & 0xffu);
      if (!c) return out;
      out += c;
      u >>= 8;
    }
  }
  return out;
}
inline double unpackDouble(const int* w) {
  const uint64_t bits = (uint64_t)(uint32_t)w[0] | ((uint64_t)(uint32_t)w[1] << 32);
  double v;
  memcpy(&v, &bits, 8);
  return v;
}

namespace gen_detail {

struct Packed4Query {
  uint32_t target = 0;
  uint32_t mask = 0;
  bool valid = false;
};

inline Packed4Query makePacked4Query(const char* s, size_t len) noexcept {
  Packed4Query q;
  if (len > 4) return q;
  uint32_t t = 0;
  for (size_t k = 0; k < len; ++k) {
    const unsigned char c = (unsigned char)s[k];
    if (c == 0) return q;
    t |= (uint32_t)c << (8u * k);
  }
  q.target = t;
  q.mask = (len >= 3) ? 0xffffffffu : ((1u << (8u * (len + 1u))) - 1u);
  q.valid = true;
  return q;
}

inline bool eqPacked4(int w, const char* s, size_t len) noexcept {
  const Packed4Query q = makePacked4Query(s, len);
  return q.valid && (((uint32_t)w & q.mask) == q.target);
}

// 1-to-1 non-zero key for strings of length <= 7 (including embedded NULs); 0 for length > 7.
inline uint64_t packShortKey(const std::string& s) noexcept {
  const size_t n = s.size();
  if (n > 7) return 0;
  uint64_t k = (uint64_t)(n + 1u) << 56;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  for (size_t i = 0; i < n; ++i) k |= (uint64_t)p[i] << (8u * i);
  return k;
}

inline uint32_t hashKeyedString(const std::string& s, uint64_t packed) noexcept {
  if (packed != 0) {
    uint64_t x = packed;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x;
  }
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < s.size(); ++i) {
    h ^= p[i];
    h *= 16777619u;
  }
  h ^= h >> 16;
  return h;
}

// Bit-exact unrolled 3-argument V8 Math.hypot (identical IEEE-754 ops to lf::jsmath::hypot({a,b,c})).
inline double hypot3Exact(double a, double b, double c) noexcept {
  const double ax = std::fabs(a);
  const double ay = std::fabs(b);
  const double az = std::fabs(c);
  double max = 0.0;
  bool nan = false;
  if (std::isnan(a)) nan = true;
  else if (ax > max) max = ax;
  if (std::isnan(b)) nan = true;
  else if (ay > max) max = ay;
  if (std::isnan(c)) nan = true;
  else if (az > max) max = az;
  if (max == INFINITY) return INFINITY;
  if (nan) return NAN;
  if (max == 0.0) return 0.0;
  const double n0 = ax / max;
  const double sum0 = n0 * n0;
  const double n1 = ay / max;
  const double summand1 = n1 * n1;
  const double sum1 = sum0 + summand1;
  const double comp1 = (sum1 - sum0) - summand1;
  const double n2 = az / max;
  const double summand2 = n2 * n2 - comp1;
  const double sum2 = sum1 + summand2;
  return std::sqrt(sum2) * max;
}

// Strict order-preserving bijection with chainFromCode(code) over all 2^32 int values.
inline uint16_t canonicalChainKey(int code) noexcept {
  const uint32_t b0 = (uint32_t)code & 0xffu;
  const uint32_t b1 = ((uint32_t)code >> 8) & 0xffu;
  const uint32_t c0 = b0 != 0u ? b0 : b1;
  const uint32_t c1 = b0 != 0u ? b1 : 0u;
  return (uint16_t)((c0 << 8) | c1);
}

inline const char* inferElementNoRes(const std::string& atomName) noexcept {
  size_t lo = 0, hi = atomName.size();
  while (lo < hi && isspace((unsigned char)atomName[lo])) ++lo;
  while (hi > lo && isspace((unsigned char)atomName[hi - 1])) --hi;
  if (lo == hi || (hi - lo == 1 && toupper((unsigned char)atomName[lo]) == 'X')) return "C";
  size_t k = lo;
  while (k < hi && isdigit((unsigned char)atomName[k])) ++k;
  if (k == hi) return "C";
  const unsigned char c0 = (unsigned char)toupper((unsigned char)atomName[k]);
  const unsigned char c1 = k + 1 < hi ? (unsigned char)toupper((unsigned char)atomName[k + 1]) : 0;
  if (c0 == 'C' && c1 == 'L') return "CL";
  if (c0 == 'B' && c1 == 'R') return "BR";
  static constexpr const char* kSingle[26] = {
      nullptr, "B", "C", nullptr, nullptr, "F", nullptr, "H", "I", nullptr, "K", nullptr, nullptr,
      "N", "O", "P", nullptr, nullptr, "S", nullptr, nullptr, "V", "W", nullptr, "Y", nullptr};
  if (c0 >= 'A' && c0 <= 'Z' && kSingle[c0 - 'A']) return kSingle[c0 - 'A'];
  return "C";
}

inline char* formatUInt(char* dst, uint64_t v) noexcept {
  char tmp[24];
  char* p = tmp;
  do { *p++ = (char)('0' + (v % 10u)); v /= 10u; } while (v != 0u);
  while (p != tmp) *dst++ = *--p;
  return dst;
}

inline char* formatInt(char* dst, int64_t v) noexcept {
  if (v < 0) {
    *dst++ = '-';
    return formatUInt(dst, ~(uint64_t)v + 1u);
  }
  return formatUInt(dst, (uint64_t)v);
}

inline char* formatScaledInt(char* dst, uint64_t kept, bool neg, int digits) noexcept {
  if (neg) *dst++ = '-';
  const uint64_t p = digits == 1 ? 10u : (digits == 2 ? 100u : 1000u);
  dst = formatUInt(dst, kept / p);
  *dst++ = '.';
  const uint64_t rem = kept % p;
  if (digits == 3) {
    dst[0] = (char)('0' + (rem / 100u));
    dst[1] = (char)('0' + ((rem / 10u) % 10u));
    dst[2] = (char)('0' + (rem % 10u));
    return dst + 3;
  }
  if (digits == 2) {
    dst[0] = (char)('0' + (rem / 10u));
    dst[1] = (char)('0' + (rem % 10u));
    return dst + 2;
  }
  dst[0] = (char)('0' + rem);
  return dst + 1;
}

// Fast exact path for jsToFixed(x, digits) when |x| < 1e8 and digits in [1,3].
// Uses std::fma residual on near-halfway values so ties match snprintf("%.60f") bit-for-bit.
inline char* formatJsToFixedFast(char* dst, double x, int digits) noexcept {
  if (digits < 1 || digits > 3 || !std::isfinite(x)) return nullptr;
  const double ax = std::fabs(x);
  if (!(ax < 1e8)) return nullptr;
  const double p = digits == 1 ? 10.0 : (digits == 2 ? 100.0 : 1000.0);
  const double scaled = ax * p;
  const double fl = std::floor(scaled);
  const double frac = scaled - fl;
  const bool up = std::fabs(frac - 0.5) <= 1e-4
                      ? ((frac - 0.5) + std::fma(ax, p, -scaled)) >= 0.0
                      : (frac >= 0.5);
  const uint64_t kept = (uint64_t)(up ? fl + 1.0 : fl);
  return formatScaledInt(dst, kept, x < 0.0, digits);
}

inline char* formatCifCoordFast(char* dst, float v, double& roundedOut) noexcept {
  const double scaled = (double)v * 1000.0;
  const double fl = std::floor(scaled);
  const double diff = scaled - fl;
  const double rounded = std::fabs(diff - 0.5) < 1e-6
                             ? (std::fmod(fl, 2.0) == 0.0 ? fl : fl + 1.0)
                             : std::floor(scaled + 0.5);
  roundedOut = rounded;
  if (!std::isfinite(rounded) || !(std::fabs(rounded) < 1e12)) return nullptr;
  const int64_t iv = (int64_t)rounded;
  return formatScaledInt(dst, iv < 0 ? (uint64_t)(-iv) : (uint64_t)iv, iv < 0, 3);
}

struct OutBuf {
  std::string& out;
  char buf[4096];
  char* p = buf;
  explicit OutBuf(std::string& s) : out(s) {}
  void flush() { if (p > buf) { out.append(buf, (size_t)(p - buf)); p = buf; } }
  void ensure(size_t n) { if ((size_t)(buf + sizeof(buf) - p) < n) flush(); }
  void put(char c) { ensure(1); *p++ = c; }
  void put(const char* s, size_t n) {
    if (n >= sizeof(buf)) { flush(); out.append(s, n); return; }
    ensure(n);
    std::memcpy(p, s, n);
    p += n;
  }
  void put(const std::string& s) { put(s.data(), s.size()); }
  void putSpaces(size_t n) {
    while (n > 0) {
      ensure(1);
      const size_t chunk = std::min(n, (size_t)(buf + sizeof(buf) - p));
      std::memset(p, ' ', chunk);
      p += chunk;
      n -= chunk;
    }
  }
  void putPadL(const char* s, size_t n, size_t w) {
    if (n < w) putSpaces(w - n);
    put(s, n);
  }
};

}  // namespace gen_detail

/** `inferElementSymbol` (shared/rfd4p/encoding.js), on its own element table. */
inline std::string inferElement(const std::string& atomName, const std::string& resName = "") {
  if (resName.empty()) return std::string(gen_detail::inferElementNoRes(atomName));
  auto upper = [](std::string v) {
    while (!v.empty() && isspace((unsigned char)v.front())) v.erase(v.begin());
    while (!v.empty() && isspace((unsigned char)v.back())) v.pop_back();
    for (char& c : v) c = (char)toupper((unsigned char)c);
    return v;
  };
  const std::string clean = upper(atomName), res = upper(resName);
  if (clean.empty() || clean == "X") return "C";
  if (clean == res && tables::INFER_ELEMENTS.count(clean)) return clean;
  size_t k = 0;
  while (k < clean.size() && isdigit((unsigned char)clean[k])) ++k;
  const std::string stripped = clean.substr(k);
  auto starts = [&](const char* p) { return stripped.compare(0, strlen(p), p) == 0; };
  if (starts("SE") && (res == "SEC" || res == "MSE" || res == "SEB")) return "SE";
  if (starts("CL")) return "CL";
  if (starts("BR")) return "BR";
  if (starts("AS") && (res == "CAS" || res == "CAF")) return "AS";
  if (!stripped.empty() && tables::INFER_ELEMENTS.count(stripped.substr(0, 1))) return stripped.substr(0, 1);
  return "C";
}

/** A residue token's own atom37 slot name (`token_atoms`), which is NOT one table for all. */
inline std::string tokenAtomName(int rt, int slot) {
  if (rt < 0 || rt >= tables::N_TOKENS || slot < 0 || slot >= 37) return std::string();
  return tables::TOKEN_ATOMS[rt][slot];
}

struct OutNaming {
  OutTables in;
  std::vector<int> resId;    // per token, the input's own
  std::vector<int> chain;    // per token, up to two characters packed little-endian
  // 🔴 AN UNINDEXED TOKEN IS NOT WRITTEN AT ALL. It is in-context conditioning that the
  // sampler never generated, and the reference emits only the INDEXED tokens - the unindexed
  // motif reaches the output by being grafted onto one of them. Writing them produced 40
  // spurious `UNK` residues on `motif_unidx_1prw`, which the fold's own count did not report
  // because it counts tokens with a known residue type and these have none.
  std::vector<uint8_t> emit;
  bool skip(int i) const { return !emit.empty() && i < (int)emit.size() && !emit[i]; }
  bool empty() const { return resId.empty(); }
};

/** A packed chain code back to its letters; `chainName(idx)` where there is none. */
inline std::string chainFromCode(int code) {
  std::string out;
  for (int k = 0; k < 2; ++k) {
    const char c = (char)((code >> (8 * k)) & 0xff);
    if (c) out += c;
  }
  return out;
}

/**
 * `annotate_unindexed_insertion`: where each unindexed motif token is grafted.
 *
 * 🔴 AN UNINDEXED MOTIF IS NEVER EMITTED, SO IT HAS TO BE PUT SOMEWHERE. It is in-context
 * conditioning - the sampler does not write it - so the design comes out without it, and the
 * motif's conditioned coordinates reach the output only by being TRANSFERRED onto a generated
 * token. Which token is the insertion head's Hungarian assignment, and a wrong one is a
 * plausible structure with the motif in the wrong place.
 */
struct Insertion {
  std::vector<int> target;   // per unindexed token, the generated token it maps onto, or -1
  std::vector<int> source;   // the unindexed tokens, in order
};

/**
 * `_get_target_indices_corresponding_to_inserted`: the motif's atoms onto the target's.
 *
 * 🔴 BY NAME FIRST, THEN BY ELEMENT AND DISTANCE - and it REFUSES rather than guessing. A name
 * that the target does not have falls through to a Hungarian over the unmatched pairs, where a
 * different element is an infinite cost; if any source atom is left unmatched, or the chosen
 * cell was one of those infinities, the whole mapping is rejected and the caller falls back.
 * Returning a partial match would graft half a residue.
 */
inline bool matchInsertedAtoms(const std::vector<std::string>& srcName,
                               const std::vector<std::string>& srcElem,
                               const std::vector<std::array<double, 3>>& srcPos,
                               const std::vector<std::string>& tgtName,
                               const std::vector<std::string>& tgtElem,
                               const std::vector<std::array<double, 3>>& tgtPos,
                               std::vector<int>& outIdx) {
  const size_t nSrc = srcName.size(), nTgt = tgtName.size();
  if (nSrc == 0) {
    outIdx.clear();
    return true;
  }
  outIdx.assign(nSrc, -1);
  if (nTgt == 0) return false;

  uint8_t usedStack[64];
  std::vector<uint8_t> usedHeap;
  uint8_t* used = usedStack;
  if (nTgt <= 64) {
    std::memset(usedStack, 0, nTgt);
  } else {
    usedHeap.assign(nTgt, 0);
    used = usedHeap.data();
  }

  int unmatchedSrcStack[64];
  std::vector<int> unmatchedSrcHeap;
  int* unmatchedSrc = unmatchedSrcStack;
  size_t nUnSrc = 0;
  if (nSrc > 64) {
    unmatchedSrcHeap.resize(nSrc);
    unmatchedSrc = unmatchedSrcHeap.data();
  }

  if (nTgt <= 12) {
    // Reverse linear scan finds the LAST target of a name, matching `Map.set`.
    uint64_t tgtKeys[12];
    for (size_t t = 0; t < nTgt; ++t) tgtKeys[t] = gen_detail::packShortKey(tgtName[t]);
    for (size_t s = 0; s < nSrc; ++s) {
      const std::string& sn = srcName[s];
      const uint64_t sk = gen_detail::packShortKey(sn);
      int found = -1;
      if (sk != 0) {
        for (size_t t = nTgt; t-- > 0;) {
          if (tgtKeys[t] == sk) { found = (int)t; break; }
        }
      } else {
        for (size_t t = nTgt; t-- > 0;) {
          if (tgtKeys[t] == 0 && tgtName[t] == sn) { found = (int)t; break; }
        }
      }
      if (found >= 0 && !used[found]) {
        outIdx[s] = found;
        used[found] = 1;
      } else {
        unmatchedSrc[nUnSrc++] = (int)s;
      }
    }
  } else {
    // Flat open-addressing map keeping the LAST target of each name (zero RB-tree allocations).
    struct NameSlot {
      uint64_t packed;
      uint32_t hash;
      int idx;
    };
    size_t cap = 32;
    while (cap < nTgt * 2) cap <<= 1;
    const size_t mask = cap - 1;
    NameSlot stackTbl[128];
    std::vector<NameSlot> heapTbl;
    NameSlot* tbl = stackTbl;
    if (cap <= 128) {
      for (size_t i = 0; i < cap; ++i) stackTbl[i].idx = -1;
    } else {
      heapTbl.resize(cap);
      for (size_t i = 0; i < cap; ++i) heapTbl[i].idx = -1;
      tbl = heapTbl.data();
    }
    for (size_t t = 0; t < nTgt; ++t) {
      const std::string& tn = tgtName[t];
      const uint64_t pk = gen_detail::packShortKey(tn);
      const uint32_t h = gen_detail::hashKeyedString(tn, pk);
      size_t pos = (size_t)h & mask;
      for (;;) {
        NameSlot& sl = tbl[pos];
        if (sl.idx < 0) {
          sl.packed = pk;
          sl.hash = h;
          sl.idx = (int)t;
          break;
        }
        if ((pk != 0 && sl.packed == pk) ||
            (pk == 0 && sl.packed == 0 && sl.hash == h && tgtName[sl.idx] == tn)) {
          sl.idx = (int)t;
          break;
        }
        pos = (pos + 1) & mask;
      }
    }
    for (size_t s = 0; s < nSrc; ++s) {
      const std::string& sn = srcName[s];
      const uint64_t pk = gen_detail::packShortKey(sn);
      const uint32_t h = gen_detail::hashKeyedString(sn, pk);
      size_t pos = (size_t)h & mask;
      int found = -1;
      for (;;) {
        const NameSlot& sl = tbl[pos];
        if (sl.idx < 0) break;
        if ((pk != 0 && sl.packed == pk) ||
            (pk == 0 && sl.packed == 0 && sl.hash == h && tgtName[sl.idx] == sn)) {
          found = sl.idx;
          break;
        }
        pos = (pos + 1) & mask;
      }
      if (found >= 0 && !used[found]) {
        outIdx[s] = found;
        used[found] = 1;
      } else {
        unmatchedSrc[nUnSrc++] = (int)s;
      }
    }
  }

  if (nUnSrc == 0) return true;
  int unmatchedTgtStack[64];
  std::vector<int> unmatchedTgtHeap;
  int* unmatchedTgt = unmatchedTgtStack;
  size_t nUnTgt = 0;
  if (nTgt > 64) {
    unmatchedTgtHeap.resize(nTgt);
    unmatchedTgt = unmatchedTgtHeap.data();
  }
  for (size_t t = 0; t < nTgt; ++t) {
    if (!used[t]) unmatchedTgt[nUnTgt++] = (int)t;
  }
  if (nUnSrc > nUnTgt) return false;

  uint64_t tgtElemKeysStack[64];
  std::vector<uint64_t> tgtElemKeysHeap;
  uint64_t* tgtElemKeys = tgtElemKeysStack;
  if (nUnTgt > 64) {
    tgtElemKeysHeap.resize(nUnTgt);
    tgtElemKeys = tgtElemKeysHeap.data();
  }
  for (size_t c = 0; c < nUnTgt; ++c) {
    tgtElemKeys[c] = gen_detail::packShortKey(tgtElem[unmatchedTgt[c]]);
  }

  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> dist(nUnSrc * nUnTgt);
  for (size_t r = 0; r < nUnSrc; ++r) {
    const int s = unmatchedSrc[r];
    const std::string& se = srcElem[s];
    const uint64_t sek = gen_detail::packShortKey(se);
    const double sx = srcPos[s][0], sy = srcPos[s][1], sz = srcPos[s][2];
    double* row = dist.data() + r * nUnTgt;
    if (sek != 0) {
      for (size_t c = 0; c < nUnTgt; ++c) {
        if (tgtElemKeys[c] != sek) {
          row[c] = inf;
        } else {
          const int tt = unmatchedTgt[c];
          row[c] = gen_detail::hypot3Exact(sx - tgtPos[tt][0], sy - tgtPos[tt][1],
                                           sz - tgtPos[tt][2]);
        }
      }
    } else {
      for (size_t c = 0; c < nUnTgt; ++c) {
        const int tt = unmatchedTgt[c];
        if (tgtElemKeys[c] != 0 || se != tgtElem[tt]) {
          row[c] = inf;
        } else {
          row[c] = gen_detail::hypot3Exact(sx - tgtPos[tt][0], sy - tgtPos[tt][1],
                                           sz - tgtPos[tt][2]);
        }
      }
    }
  }
  const assign::Assignment a = assign::minimize(dist, (int)nUnSrc, (int)nUnTgt);
  for (size_t k = 0; k < a.row.size(); ++k) {
    const size_t cell = (size_t)a.row[k] * nUnTgt + (size_t)a.col[k];
    if (!std::isfinite(dist[cell])) return false;
    outIdx[unmatchedSrc[a.row[k]]] = unmatchedTgt[a.col[k]];
  }
  for (size_t s = 0; s < nSrc; ++s) if (outIdx[s] < 0) return false;
  return true;
}

/**
 * `align_atom_array_to_input_frame`, with `insert_internal_coord_conditioned_groups` before it.
 *
 * 🔴 AND IT IS A 0.12 A REFINEMENT, NOT A RESCUE - measured, against the guess. The obvious
 * reading is that the sampler works in a centred frame and the output therefore arrives
 * somewhere arbitrary; it does not. The conditioning pins the coordinates DURING sampling, so
 * the generated structure is already in the conditioned frame and this corrects a median of
 * 0.118 A (max 0.133) on `ppi_pdl1` with its target conditioned. It is here because it is the
 * reference's and because the residual is real, not because it saves a misplaced design.
 *
 * 🔴 AND THE FRAME IT ALIGNS ONTO IS THE CENTRED ONE, NOT THE DEPOSITED ONE. `condition_
 * coordinate_1_atom` is shifted by `centerAndFeaturizeCentroid` along with the structure, so a
 * job whose input sits at (100, -50, 25) still comes out near the origin. Reading "input frame"
 * as "where the file put it" is what made the first test of this look like a 229 A failure.
 *
 * 🔴 AND AN INTERNAL-COORDINATE GROUP IS PLACED ONTO WHERE THE MODEL PUT IT, NOT THE OTHER WAY
 * ROUND: the group's own rigid geometry is the MOBILE set and the generated coordinates are
 * FIXED, so the ligand keeps its shape and takes the position the model chose. It writes into
 * the reference coordinates and NOT into the anchors - a group that is also coordinate
 * conditioned contributes its superposed geometry to the frame, and a group that is not
 * contributes nothing to it.
 */
/**
 * True when token `tk` is unindexed (any atom37 slot carries `condIndex == 0`).
 *
 * `featurise.cpp` fills `conditionIndex[n, 37]` with `1` and writes `0` only on slots present
 * in the token; a side-chain-only tip motif lacking `CA` therefore leaves slot 1 at `1`.
 */
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex || tk < 0) return false;
  const int* row = condIndex + (size_t)tk * 37;
  for (int s = 0; s < 37; ++s) if (row[s] == 0) return true;
  return false;
}

/**
 * `buildPredictedInsertionMapping`: the model's own answer, from the insertion head.
 *
 * 🔴 THE HEAD IS ASKED ONLY ON THE LAST STEP, and that is the one whose logits mean anything:
 * a mapping captured at t = 0 is noise. `trunk.cuh` already passes `s == steps - 1`.
 *
 * 🔴 AND THE SCORE IS READ AT THE TOKEN'S OWN INDEX IN AN n x n MATRIX, not at its position in
 * the unindexed list: row `uPos`, column `iPos`, both absolute. Compacting either axis first
 * gives a matrix of the right shape and the wrong entries.
 */
inline Insertion predictedInsertionMapping(int n, const float* logits, const int* condIndex,
                                           const std::vector<uint8_t>& emitted,
                                           const std::vector<int>& chain) {
  Insertion out;
  if (!logits || !condIndex || n <= 0) return out;
  const size_t chainSize = chain.size();
  const bool checkEmitted = !emitted.empty();
  std::vector<int> unidx, idx;
  std::vector<uint16_t> unidxKey, idxKey;
  unidx.reserve((size_t)std::min(n, 64));
  idx.reserve((size_t)n);
  uint16_t firstUnidxKey = 0;
  bool singleChain = true;
  for (int tk = 0; tk < n; ++tk) {
    const uint16_t ck = (size_t)tk < chainSize ? gen_detail::canonicalChainKey(chain[tk]) : 0u;
    if (tokenIsUnindexed(condIndex, tk)) {
      if (unidx.empty()) firstUnidxKey = ck;
      else if (ck != firstUnidxKey) singleChain = false;
      unidx.push_back(tk);
      unidxKey.push_back(ck);
    } else if (!checkEmitted || emitted[tk]) {
      idx.push_back(tk);
      idxKey.push_back(ck);
    }
  }
  if (unidx.empty() || idx.empty()) return out;
  const size_t nUnidx = unidx.size();
  out.source = unidx;
  out.target.assign(nUnidx, -1);

  // 🔴 ONE ASSIGNMENT PER CHAIN, as upstream solves it: an unindexed token maps onto a distinct
  // generated token of its OWN chain, never across chains - chains in sorted order, and one
  // with no generated token left unmapped.
  if (singleChain) {
    std::vector<int> cols;
    cols.reserve(idx.size());
    for (size_t j = 0; j < idx.size(); ++j) {
      if (idxKey[j] == firstUnidxKey) cols.push_back(idx[j]);
    }
    if (cols.empty()) return out;
    const size_t nCols = cols.size();
    std::vector<double> score(nUnidx * nCols);
    for (size_t r = 0; r < nUnidx; ++r) {
      const float* rowLogits = logits + (size_t)unidx[r] * (size_t)n;
      double* sRow = score.data() + r * nCols;
      for (size_t k = 0; k < nCols; ++k) sRow[k] = (double)rowLogits[cols[k]];
    }
    const assign::Assignment a = assign::maximize(score, (int)nUnidx, (int)nCols);
    for (size_t k = 0; k < a.row.size(); ++k) out.target[a.row[k]] = cols[a.col[k]];
    return out;
  }

  std::vector<uint16_t> uniqChains = unidxKey;
  std::sort(uniqChains.begin(), uniqChains.end());
  uniqChains.erase(std::unique(uniqChains.begin(), uniqChains.end()), uniqChains.end());
  const size_t nChains = uniqChains.size();
  auto findBucket = [&](uint16_t ck) -> size_t {
    if (nChains <= 8) {
      for (size_t b = 0; b < nChains; ++b) if (uniqChains[b] == ck) return b;
      return nChains;
    }
    auto it = std::lower_bound(uniqChains.begin(), uniqChains.end(), ck);
    return (it != uniqChains.end() && *it == ck) ? (size_t)(it - uniqChains.begin()) : nChains;
  };

  std::vector<size_t> rowCount(nChains, 0), colCount(nChains, 0);
  std::vector<size_t> unidxBucket(nUnidx);
  for (size_t r = 0; r < nUnidx; ++r) {
    const size_t b = findBucket(unidxKey[r]);
    unidxBucket[r] = b;
    ++rowCount[b];
  }
  const size_t nIdx = idx.size();
  std::vector<size_t> idxBucket(nIdx);
  size_t totalCols = 0;
  for (size_t j = 0; j < nIdx; ++j) {
    const size_t b = findBucket(idxKey[j]);
    idxBucket[j] = b;
    if (b < nChains) {
      ++colCount[b];
      ++totalCols;
    }
  }
  if (totalCols == 0) return out;

  std::vector<size_t> rowOff(nChains + 1, 0), colOff(nChains + 1, 0);
  for (size_t b = 0; b < nChains; ++b) {
    rowOff[b + 1] = rowOff[b] + rowCount[b];
    colOff[b + 1] = colOff[b] + colCount[b];
  }
  std::vector<int> allRows(nUnidx), allCols(totalCols);
  std::vector<size_t> rowCur = rowOff, colCur = colOff;
  for (size_t r = 0; r < nUnidx; ++r) allRows[rowCur[unidxBucket[r]]++] = (int)r;
  for (size_t j = 0; j < nIdx; ++j) {
    const size_t b = idxBucket[j];
    if (b < nChains) allCols[colCur[b]++] = idx[j];
  }

  std::vector<double> score;
  for (size_t b = 0; b < nChains; ++b) {
    const size_t r0 = rowOff[b], nRows = rowCount[b];
    const size_t c0 = colOff[b], nCols = colCount[b];
    if (nCols == 0) continue;
    score.resize(nRows * nCols);
    const int* rowsPtr = allRows.data() + r0;
    const int* colsPtr = allCols.data() + c0;
    for (size_t r = 0; r < nRows; ++r) {
      const float* rowLogits = logits + (size_t)unidx[rowsPtr[r]] * (size_t)n;
      double* sRow = score.data() + r * nCols;
      for (size_t k = 0; k < nCols; ++k) sRow[k] = (double)rowLogits[colsPtr[k]];
    }
    const assign::Assignment a = assign::maximize(score, (int)nRows, (int)nCols);
    for (size_t k = 0; k < a.row.size(); ++k) out.target[rowsPtr[a.row[k]]] = colsPtr[a.col[k]];
  }
  return out;
}

/**
 * The transfer: a mapped motif's conditioned coordinates onto the token it was grafted to.
 *
 * 🔴 IT WRITES INTO THE ANCHOR SET, WHICH IS THE WHOLE POINT. An unindexed token's conditioned
 * coordinates never reach the output otherwise - the token is not emitted - so without this the
 * alignment has no anchors from the motif at all and the design is placed by the rest of the
 * conditioning alone.
 */
inline void applyInsertion(const GenOut& g, int n, const Insertion& ins, const OutNaming& naming,
                           const int* resType, const float* coords, float* condCoord,
                           float* condIntCrd, int* coordGroup,
                           std::vector<uint8_t>& isInsertion, std::vector<int>* crdSource = nullptr,
                           bool dryRun = false, bool* allMatched = nullptr,
                           std::vector<int>* srcAt = nullptr) {
  if (!dryRun) isInsertion.assign((size_t)n * 37, 0);
  if (crdSource && !dryRun) crdSource->assign((size_t)n * 37, -1);
  if (srcAt && !dryRun) srcAt->assign((size_t)n * 37, -1);
  if (allMatched) *allMatched = true;
  if (ins.source.empty()) {
    if (allMatched) *allMatched = false;
    return;
  }
  if (dryRun && !allMatched) return;
  const OutTables& in = naming.in;
  const bool inPresent = in.present();
  auto finite3 = [](const float* p, size_t at) {
    return p && std::isfinite(p[at * 3]) && std::isfinite(p[at * 3 + 1]) && std::isfinite(p[at * 3 + 2]);
  };
  // An input atom of token `tk` by NAME, as the page's `inByName` finds it: its slot in the
  // token's own layout, or -1.
  auto inputSlot = [&](int tk, const char* name, size_t nameLen) {
    if (!inPresent) return -1;
    if (nameLen == 3 &&
        ((name[0] == 'U' && name[1] == 'N' && name[2] == 'K') ||
         (name[0] == 'O' && name[1] == 'X' && name[2] == 'T') ||
         (name[0] == 'O' && name[1] == 'P' && name[2] == '3'))) {
      return -1;
    }
    const gen_detail::Packed4Query pq = gen_detail::makePacked4Query(name, nameLen);
    if (!pq.valid) return -1;
    const int* row = &in.inName[(size_t)tk * 37];
    for (int s = 0; s < 37; ++s) {
      const uint32_t w = (uint32_t)row[s];
      if (w && (w & pq.mask) == pq.target) return s;
    }
    return -1;
  };
  std::vector<std::string> sn, se, tn, te;
  std::vector<std::array<double, 3>> sp, tp;
  std::vector<int> sSlot, tSlot, matched;
  sn.reserve(37); se.reserve(37); sp.reserve(37); sSlot.reserve(37);
  tn.reserve(37); te.reserve(37); tp.reserve(37); tSlot.reserve(37);
  matched.reserve(37);
  for (size_t k = 0; k < ins.source.size(); ++k) {
    const int u = ins.source[k], tgt = ins.target[k];
    if (tgt < 0) continue;
    sn.clear(); se.clear(); sp.clear(); sSlot.clear();
    tn.clear(); te.clear(); tp.clear(); tSlot.clear();
    // 🔴 THE SOURCE IS THE MOTIF AS THE INPUT HAD IT - its own atoms, names and elements, where
    // this took the GLOBAL atom37 slot name for every residue and the first letter as the
    // element. For a protein motif the two agree; for a nucleotide C1' was matched as `CA`.
    for (int s = 0; s < 37; ++s) {
      const size_t at = (size_t)u * 37 + s;
      std::string nm, el;
      if (inPresent) {
        if (!in.inName[at]) continue;
        nm = unpackString(&in.inName[at], 1);
        if (in.inElem[at]) el = unpackString(&in.inElem[at], 1);
        if (el.empty()) el = gen_detail::inferElementNoRes(nm);
      } else {
        if (!g.atomMask[at] && !finite3(condCoord, at)) continue;
        nm = tokenAtomName(resType ? resType[u] : -1, s);
        el = gen_detail::inferElementNoRes(nm);
      }
      // 🔴 `OXT` AND `OP3` ARE DROPPED FROM THE SOURCE, as the reference drops them: a leaving
      // atom has no counterpart in a generated residue and would make every match fail.
      if (nm.empty() || nm == "OXT" || nm == "OP3") continue;
      sn.push_back(std::move(nm));
      se.push_back(std::move(el));
      std::array<double, 3> pos{0, 0, 0};
      const float* src = finite3(coords, at) ? coords : finite3(condCoord, at) ? condCoord : nullptr;
      if (src) for (int c = 0; c < 3; ++c) pos[c] = (double)src[at * 3 + c];
      sp.push_back(pos);
      sSlot.push_back(s);
    }
    // The target in its records' order, named by ITS OWN residue's layout.
    const int rt = g.residueType[tgt];
    if (rt >= 0 && rt < tables::N_TOKENS) {
      for (const int s : tables::TOKEN_ATOM_ORDER()[rt]) {
        const size_t at = (size_t)tgt * 37 + s;
        if (!g.atomMask[at]) continue;
        const char* nmPtr = tables::TOKEN_ATOMS[rt][s];
        const size_t nmLen = std::strlen(nmPtr);
        if (nmLen == 0) continue;
        const int is = inputSlot(tgt, nmPtr, nmLen);
        std::string nm(nmPtr, nmLen);
        std::string el = is >= 0 && in.inElem[(size_t)tgt * 37 + is]
                             ? unpackString(&in.inElem[(size_t)tgt * 37 + is], 1) : std::string();
        if (el.empty() || el == "X") el = gen_detail::inferElementNoRes(nm);
        tn.push_back(std::move(nm));
        te.push_back(std::move(el));
        tp.push_back({(double)g.coors[(size_t)tgt * 111 + s * 3],
                      (double)g.coors[(size_t)tgt * 111 + s * 3 + 1],
                      (double)g.coors[(size_t)tgt * 111 + s * 3 + 2]});
        tSlot.push_back(s);
      }
    }
    if (sn.empty() || !matchInsertedAtoms(sn, se, sp, tn, te, tp, matched)) {
      // 🔴 ONE PAIR THAT CANNOT BE MATCHED REJECTS THE WHOLE MAPPING, which is what makes the
      // fallback a fallback: the reference validates every pair before applying any, and a
      // half-applied mapping would graft some motifs and silently drop others.
      if (allMatched) *allMatched = false;
      if (dryRun) break;
      continue;
    }
    if (dryRun) continue;
    for (int s : tSlot) isInsertion[(size_t)tgt * 37 + s] = 1;
    for (size_t m = 0; m < matched.size(); ++m) {
      const size_t from = (size_t)u * 37 + sSlot[m];
      const size_t to = (size_t)tgt * 37 + tSlot[matched[m]];
      if (coordGroup && coordGroup[from] != -1) coordGroup[to] = coordGroup[from];
      const bool crd = finite3(condCoord, from), intCrd = finite3(condIntCrd, from);
      if (crd) for (int c = 0; c < 3; ++c) condCoord[to * 3 + c] = condCoord[from * 3 + c];
      if (intCrd) for (int c = 0; c < 3; ++c) condIntCrd[to * 3 + c] = condIntCrd[from * 3 + c];
      if (crdSource && (crd || intCrd)) (*crdSource)[to] = u;
      if (srcAt) (*srcAt)[to] = (int)from;
    }
  }
}

/**
 * The model's mapping, if every pair of it can be grafted; otherwise none.
 *
 * 🔴 ALL OR NOTHING, AND NOTHING IN ITS PLACE. Upstream builds the head's mapping, and
 * `annotate_unindexed_insertion` either applies all of it or - one pair whose atoms cannot be
 * matched - none, warning and writing the design without the motif's annotations. Both ports
 * used to substitute a GEOMETRIC mapping of their own at that point, which upstream has never
 * had: a structure upstream writes without a grafted motif came out here with one, from a rule
 * nobody had checked against anything. Validated before anything is written, so a motif is
 * never grafted half by one pass and half by another.
 */
inline Insertion resolveInsertion(const GenOut& g, int n, const float* insertionLogits,
                                  const int* condIndex, const int* resType, const float* coords,
                                  const float* condCoord, const float* condIntCrd,
                                  const std::vector<uint8_t>& emitted, const OutNaming& naming) {
  std::vector<uint8_t> scratchFlags;
  const Insertion predicted =
      predictedInsertionMapping(n, insertionLogits, condIndex, emitted, naming.chain);
  if (predicted.source.empty()) return predicted;
  bool ok = false;
  applyInsertion(g, n, predicted, naming, resType, coords, const_cast<float*>(condCoord),
                 const_cast<float*>(condIntCrd), nullptr, scratchFlags, nullptr, true, &ok);
  return ok ? predicted : Insertion{};
}

/**
 * `align_atom_array_to_input_frame`, and then back out of the centred frame.
 *
 * 🔴 THE SECOND HALF WAS MISSING FROM BOTH PORTS AND IS WHY NEITHER WRITER MATCHED THE PAGE'S.
 * `centerAndFeaturizeCentroid` subtracts a centroid from everything the model is conditioned on, so a design
 * aligned onto those coordinates lands in the CENTRED frame - a binder a centroid away from the target the
 * reader loaded. `processSampleToAtoms` adds it back (shared/rfd4p/output.js, upstream's `3a7cda9d`) and
 * nothing here did, because the featuriser computed that centroid and exported nothing: a motif design
 * differed from the page's text on 337 of 612 lines. It exports `meta/centerShift*` now and `centerShift` is
 * those three numbers, or null for a work directory written before that.
 *
 * 🔴 AND IT IS ADDED ON THE ANCHOR COUNT, NOT ON THE FIT. One or two anchors do not fix a frame so the
 * rotation below declines them - and the translation still applies, as the reference's own
 * `if (anchorIndices.length && ...)` has it. So the shift is added wherever there is an anchor at all, past
 * the early return that the fit takes.
 */
inline void alignToInputFrame(GenOut& g, int n, const float* condCoord, const float* condIntCrd,
                              const int* coordGroup, const OutNaming& naming,
                              const double* centerShift = nullptr) {
  // 🔴 ...AND WITH NO CONDITIONING THERE IS NO FRAME TO RETURN TO EITHER. A contig's design is the model's own
  // frame and the centroid was taken over every atom rather than a conditioned subset; the reference gates its
  // add-back on having anchors, which a job with no `condCoord` cannot have.
  if (!condCoord || n <= 0) return;
  const size_t slots = (size_t)n * 37;
  const uint8_t* maskPtr = g.atomMask.data();
  float* coorsPtr = g.coors.data();
  const bool checkGroups = (condIntCrd != nullptr && coordGroup != nullptr);

  // 🔴 ONLY WHAT IS WRITTEN TAKES PART. The reference builds its records first and aligns those,
  // so an UNINDEXED motif token - never written, its coordinates grafted elsewhere - is no anchor.
  // Its conditioned coordinates were anchors here, on every unindexed job, and moved the whole
  // design by a few tenths of an angstrom against the page's.
  // Only anchor coordinates are ever read from `cwi` during the final fit, so collect anchors and
  // internal-coordinate group memberships in one pass without allocating a dense [slots, 3] table.
  struct GroupMember {
    int gid;
    int slot;
    int anchorIdx;
  };
  std::vector<int> anchors;
  std::vector<GroupMember> groupMembers;
  bool anyAnchorInGroup = false;
  bool groupsSorted = true;
  int prevGid = 0;
  for (int i = 0; i < n; ++i) {
    if (naming.skip(i)) continue;
    const size_t base = (size_t)i * 37;
    for (size_t a = 0; a < 37; ++a) {
      const size_t s = base + a;
      if (!maskPtr[s]) continue;
      const size_t s3 = s * 3;
      const bool has = std::isfinite(condCoord[s3]) && std::isfinite(condCoord[s3 + 1]) &&
                       std::isfinite(condCoord[s3 + 2]);
      int aIdx = -1;
      if (has) {
        aIdx = (int)anchors.size();
        anchors.push_back((int)s);
      }
      if (checkGroups) {
        const int gid = coordGroup[s];
        if (gid > 0 && std::isfinite(condIntCrd[s3]) && std::isfinite(condIntCrd[s3 + 1]) &&
            std::isfinite(condIntCrd[s3 + 2])) {
          if (!groupMembers.empty() && gid < prevGid) groupsSorted = false;
          prevGid = gid;
          groupMembers.push_back({gid, (int)s, aIdx});
          if (aIdx >= 0) anyAnchorInGroup = true;
        }
      }
    }
  }

  // ...and back out of the centred frame, on any anchor at all (see the note above).
  const bool shiftIt = !anchors.empty() && centerShift &&
                       (centerShift[0] != 0.0 || centerShift[1] != 0.0 || centerShift[2] != 0.0);
  auto shiftOnly = [&]() {
    if (!shiftIt) return;
    const double sx = centerShift[0], sy = centerShift[1], sz = centerShift[2];
    for (size_t s = 0; s < slots; ++s) {
      if (!maskPtr[s]) continue;
      float* c = coorsPtr + s * 3;
      c[0] = (float)((double)c[0] + sx);
      c[1] = (float)((double)c[1] + sy);
      c[2] = (float)((double)c[2] + sz);
    }
  };
  // Three anchors or none for the ROTATION, as upstream's `anchor_mask.sum() < 3` (output.js has the note).
  if (anchors.size() < 3) {
    shiftOnly();
    return;
  }

  const size_t nAnchors = anchors.size();
  std::vector<double> fixed(nAnchors * 3), mobile(nAnchors * 3);
  for (size_t idx = 0; idx < nAnchors; ++idx) {
    const size_t s3 = (size_t)anchors[idx] * 3;
    fixed[idx * 3 + 0] = (double)condCoord[s3 + 0];
    fixed[idx * 3 + 1] = (double)condCoord[s3 + 1];
    fixed[idx * 3 + 2] = (double)condCoord[s3 + 2];
    mobile[idx * 3 + 0] = (double)coorsPtr[s3 + 0];
    mobile[idx * 3 + 1] = (double)coorsPtr[s3 + 1];
    mobile[idx * 3 + 2] = (double)coorsPtr[s3 + 2];
  }

  if (anyAnchorInGroup) {
    if (!groupsSorted) {
      std::sort(groupMembers.begin(), groupMembers.end(), [](const GroupMember& a, const GroupMember& b) {
        return a.gid != b.gid ? a.gid < b.gid : a.slot < b.slot;
      });
    }
    std::vector<double> gFixed, gMobile;
    const size_t totalG = groupMembers.size();
    for (size_t lo = 0; lo < totalG;) {
      const int gid = groupMembers[lo].gid;
      size_t hi = lo;
      bool runHasAnchor = false;
      while (hi < totalG && groupMembers[hi].gid == gid) {
        if (groupMembers[hi].anchorIdx >= 0) runHasAnchor = true;
        ++hi;
      }
      if (runHasAnchor) {
        const size_t mCount = hi - lo;
        gFixed.resize(mCount * 3);
        gMobile.resize(mCount * 3);
        for (size_t k = 0; k < mCount; ++k) {
          const size_t s3 = (size_t)groupMembers[lo + k].slot * 3;
          gFixed[k * 3 + 0] = (double)coorsPtr[s3 + 0];
          gFixed[k * 3 + 1] = (double)coorsPtr[s3 + 1];
          gFixed[k * 3 + 2] = (double)coorsPtr[s3 + 2];
          gMobile[k * 3 + 0] = (double)condIntCrd[s3 + 0];
          gMobile[k * 3 + 1] = (double)condIntCrd[s3 + 1];
          gMobile[k * 3 + 2] = (double)condIntCrd[s3 + 2];
        }
        const superpose::Fit gf = superpose::superimpose(gFixed, gMobile);
        if (gf.ok) {
          for (size_t k = 0; k < mCount; ++k) {
            const int aIdx = groupMembers[lo + k].anchorIdx;
            if (aIdx < 0) continue;
            const double m0 = gMobile[k * 3 + 0] - gf.mobileCenter[0];
            const double m1 = gMobile[k * 3 + 1] - gf.mobileCenter[1];
            const double m2 = gMobile[k * 3 + 2] - gf.mobileCenter[2];
            const size_t dst = (size_t)aIdx * 3;
            fixed[dst + 0] = (float)(m0 * gf.R[0] + m1 * gf.R[1] + m2 * gf.R[2] + gf.fixedCenter[0]);
            fixed[dst + 1] = (float)(m0 * gf.R[3] + m1 * gf.R[4] + m2 * gf.R[5] + gf.fixedCenter[1]);
            fixed[dst + 2] = (float)(m0 * gf.R[6] + m1 * gf.R[7] + m2 * gf.R[8] + gf.fixedCenter[2]);
          }
        }
      }
      lo = hi;
    }
  }

  const superpose::Fit f = superpose::superimpose(fixed, mobile);
  if (!f.ok) {
    shiftOnly();
    return;
  }
  // 🔴 ROUNDED TO FLOAT AT EACH COMPONENT, as the reference's `Math.fround` is - the writer
  // prints three decimals and a double carried to the print rounds differently in the last place.
  const double mc0 = f.mobileCenter[0], mc1 = f.mobileCenter[1], mc2 = f.mobileCenter[2];
  const double fc0 = f.fixedCenter[0], fc1 = f.fixedCenter[1], fc2 = f.fixedCenter[2];
  const double r00 = f.R[0], r01 = f.R[1], r02 = f.R[2];
  const double r10 = f.R[3], r11 = f.R[4], r12 = f.R[5];
  const double r20 = f.R[6], r21 = f.R[7], r22 = f.R[8];
  if (shiftIt) {
    const double sx = centerShift[0], sy = centerShift[1], sz = centerShift[2];
    for (size_t s = 0; s < slots; ++s) {
      if (!maskPtr[s]) continue;
      float* c = coorsPtr + s * 3;
      const double m0 = (double)c[0] - mc0;
      const double m1 = (double)c[1] - mc1;
      const double m2 = (double)c[2] - mc2;
      const float x = (float)(m0 * r00 + m1 * r01 + m2 * r02 + fc0);
      const float y = (float)(m0 * r10 + m1 * r11 + m2 * r12 + fc1);
      const float z = (float)(m0 * r20 + m1 * r21 + m2 * r22 + fc2);
      c[0] = (float)((double)x + sx);
      c[1] = (float)((double)y + sy);
      c[2] = (float)((double)z + sz);
    }
  } else {
    for (size_t s = 0; s < slots; ++s) {
      if (!maskPtr[s]) continue;
      float* c = coorsPtr + s * 3;
      const double m0 = (double)c[0] - mc0;
      const double m1 = (double)c[1] - mc1;
      const double m2 = (double)c[2] - mc2;
      c[0] = (float)(m0 * r00 + m1 * r01 + m2 * r02 + fc0);
      c[1] = (float)(m0 * r10 + m1 * r11 + m2 * r12 + fc1);
      c[2] = (float)(m0 * r20 + m1 * r21 + m2 * r22 + fc2);
    }
  }
}

/** A chain index as mmCIF/PDB names them: A..Z, then AA, BB, ... as the reference's own does. */
inline std::string chainName(int idx) {
  if (idx < 26) return std::string(1, (char)('A' + idx));
  const int k = idx - 26;
  return std::string(k / 26 + 2, (char)('A' + k % 26));
}

// ---------------------------------------------------------------- the records
//
// `processSampleToAtoms` (shared/rfd4p/output.js) to the letter, so the two writers agree as TEXT
// - rfd4p/check-writer.mjs holds this file to the page's on the same sample.

struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp = ".";
  int resId = 1, entity = 0, charge = 0;
  double b = NAN, occ = 1.0;
  float x = 0, y = 0, z = 0;
  // What the design metrics read the input through (metrics.h; `inputIndex`, `condSource` and
  // `tokenInputIndex` in shared/rfd4p/output.js): the token, the input atom this one is (token *
  // 37 + its input slot, or -1 where the generated residue added it), the input atom its 1-body
  // conditions come from (the motif atom a grafted one was grafted from, else `inAt`), the token
  // its residue-level ones come from, and its coordinate conditioning.
  int token = -1, inAt = -1, condAt = -1, resTok = -1;
  bool atomized = false, crd = false, internal = false;
  // ...and for the motif RMSDs: whether the atom was grafted, its live coordinate group, the
  // input atoms its C_CRD and C_INTCRD values come from (-1 for none), and its own residue's
  // source component (`srcComp` above is the coordinate-conditioned region's, a grafted motif's).
  bool grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};

inline std::vector<AtomRecord> buildRecords(const GenOut& g, int n, const std::vector<int>& chainOf,
                                            const OutNaming& naming, const float* condCoord,
                                            const float* condIntCrd,
                                            const std::vector<uint8_t>& isInsertion,
                                            const std::vector<int>& crdSource,
                                            const std::vector<int>& srcAt = {},
                                            const int* coordGroup = nullptr) {
  const OutTables& in = naming.in;
  auto group = [&](int at) { return coordGroup && at >= 0 ? coordGroup[at] : -1; };
  std::vector<AtomRecord> out;
  out.reserve(std::min<size_t>((size_t)std::max(n, 0) * 8, g.atomMask.size()));
  auto finite3 = [](const float* p, size_t at) {
    return p && std::isfinite(p[at * 3]) && std::isfinite(p[at * 3 + 1]) && std::isfinite(p[at * 3 + 2]);
  };
  auto srcCompOf = [&](int tk) {
    return in.present() ? unpackString(&in.srcComp[(size_t)tk * 4], 4) : std::string(".");
  };
  for (int i = 0; i < n; ++i) {
    if (naming.skip(i)) continue;
    AtomRecord base;
    base.chain = i < (int)naming.chain.size() ? chainFromCode(naming.chain[i])
                                              : chainName(i < (int)chainOf.size() ? chainOf[i] : 0);
    if (base.chain.empty()) base.chain = "A";
    base.resId = i < (int)naming.resId.size() ? naming.resId[i] : i + 1;
    if (in.present()) {
      base.insCode = unpackString(&in.insCode[i], 1);
      base.entity = in.entity[i];
    }
    auto place = [&](AtomRecord& r, int slot) {
      r.x = g.coors[(size_t)i * 111 + slot * 3];
      r.y = g.coors[(size_t)i * 111 + slot * 3 + 1];
      r.z = g.coors[(size_t)i * 111 + slot * 3 + 2];
      if (!isInsertion.empty() && isInsertion[(size_t)i * 37 + slot]) r.unindexedInsertion = true;
    };
    // 🔴 AN ATOMISED TOKEN IS ONE ATOM, AND IT IS THE INPUT'S: its own name, residue, element and
    // HETATM flag, at the token's sampled position. This wrote `UNK CA`, element C, `ATOM`.
    if (in.present() && in.atomize[i]) {
      const size_t at = (size_t)i * 37 + 1;
      AtomRecord r = base;
      r.atomName = unpackString(&in.inName[at], 1);
      r.resName = unpackString(&in.resName[(size_t)i * 2], 2);
      const std::string el = in.inElem[at] ? unpackString(&in.inElem[at], 1) : std::string();
      r.element = el.empty() ? inferElement(r.atomName) : el;
      r.het = in.hetero[i] != 0;
      r.b = unpackDouble(&in.inB[at * 2]);
      r.occ = 1.0;
      r.charge = in.inCharge[at];
      if (finite3(condCoord, at) || finite3(condIntCrd, at)) r.srcComp = srcCompOf(i);
      r.token = r.resTok = i;
      r.inAt = r.condAt = (int)at;
      r.atomized = true;
      r.crd = finite3(condCoord, at);
      r.internal = group((int)at) != -1 && group((int)at) != 0;
      r.group = group((int)at);
      r.crdAt = finite3(condCoord, at) ? (int)at : -1;
      r.intAt = finite3(condIntCrd, at) ? (int)at : -1;
      r.ownSrc = srcCompOf(i);
      place(r, 1);
      out.push_back(std::move(r));
      continue;
    }
    const int rt = g.residueType[i];
    if (rt < 0 || rt >= tables::N_TOKENS) continue;
    const std::string inRes = in.present() ? unpackString(&in.resName[(size_t)i * 2], 2) : "<M>";
    const bool wasMasked = inRes == "<M>" || inRes == "UNK";
    const std::string srcResidue = wasMasked ? "." : srcCompOf(i);
    const int* inNameRow = in.present() ? &in.inName[(size_t)i * 37] : nullptr;
    for (const int slot : tables::TOKEN_ATOM_ORDER()[rt]) {
      const size_t at = (size_t)i * 37 + slot;
      if (!g.atomMask[at]) continue;
      AtomRecord r = base;
      r.atomName = tables::TOKEN_ATOMS[rt][slot];
      r.resName = tables::TOKENS[rt];
      int is = -1;
      if (inNameRow && r.atomName != "UNK" && r.atomName != "OXT" && r.atomName != "OP3") {
        const gen_detail::Packed4Query pq =
            gen_detail::makePacked4Query(r.atomName.data(), r.atomName.size());
        if (pq.valid) {
          for (int s2 = 0; s2 < 37; ++s2) {
            const uint32_t w = (uint32_t)inNameRow[s2];
            if (w && (w & pq.mask) == pq.target) {
              is = s2;
              break;
            }
          }
        }
      }
      const size_t ia = (size_t)i * 37 + (is < 0 ? 0 : is);
      const bool crd = is >= 0 && (finite3(condCoord, ia) || finite3(condIntCrd, ia));
      r.het = wasMasked ? false : (in.present() && in.hetero[i] != 0);
      if (is >= 0) {
        r.b = unpackDouble(&in.inB[ia * 2]);
        const double occ = unpackDouble(&in.inOcc[ia * 2]);
        r.occ = !wasMasked && occ > 0 ? occ : 1.0;
        r.charge = in.inCharge[ia];
      }
      if (is >= 0 && in.inElem[ia]) {
        r.element = unpackString(&in.inElem[ia], 1);
        if (r.element.empty() || r.element == "X") r.element = gen_detail::inferElementNoRes(r.atomName);
      } else {
        r.element = gen_detail::inferElementNoRes(r.atomName);
      }
      if (crd) r.srcComp = srcResidue;
      // A grafted motif atom names the motif it came from.
      if (!crdSource.empty() && crdSource[at] >= 0) r.srcComp = srcCompOf(crdSource[at]);
      const int from = srcAt.empty() ? -1 : srcAt[at];
      r.token = i;
      r.inAt = is >= 0 ? (int)ia : -1;
      r.condAt = from >= 0 ? from : r.inAt;
      r.resTok = from >= 0 ? from / 37 : i;
      r.crd = (is >= 0 && finite3(condCoord, ia)) || (from >= 0 && finite3(condCoord, from));
      const int cg = from >= 0 && group(from) != -1 ? group(from) : group(r.inAt);
      r.internal = cg != -1 && cg != 0;
      r.grafted = from >= 0;
      r.group = cg;
      r.crdAt = from >= 0 && finite3(condCoord, from) ? from : (is >= 0 && finite3(condCoord, ia) ? (int)ia : -1);
      r.intAt = from >= 0 && finite3(condIntCrd, from) ? from : (is >= 0 && finite3(condIntCrd, ia) ? (int)ia : -1);
      r.ownSrc = srcResidue;
      place(r, slot);
      out.push_back(std::move(r));
    }
  }
  return out;
}

/** JavaScript's `Number.prototype.toFixed`: the nearest decimal, a tie going UP, on the exact value. */
inline std::string jsToFixed(double x, int digits) {
  if (!std::isfinite(x)) return x != x ? "NaN" : (x > 0 ? "Infinity" : "-Infinity");
  char fastBuf[32];
  if (char* end = gen_detail::formatJsToFixedFast(fastBuf, x, digits)) return std::string(fastBuf, end);
  char buf[512];
  snprintf(buf, sizeof buf, "%.60f", std::fabs(x));   // the binary value, exactly
  std::string s = buf;
  const size_t dot = s.find('.');
  std::string intPart = s.substr(0, dot), frac = s.substr(dot + 1);
  const bool up = frac.size() > (size_t)digits && frac[digits] >= '5';
  std::string kept = intPart + frac.substr(0, digits);
  if (up) {
    int k = (int)kept.size() - 1;
    while (k >= 0 && kept[k] == '9') kept[k--] = '0';
    if (k < 0) kept.insert(kept.begin(), '1');
    else ++kept[k];
  }
  const std::string ip = kept.substr(0, kept.size() - digits), fp = kept.substr(kept.size() - digits);
  // The sign of a NEGATIVE value survives rounding to zero - `(-0.0003).toFixed(3)` is "-0.000" -
  // where negative zero itself prints "0.000".
  std::string out = (x < 0 ? "-" : "") + ip;
  if (digits > 0) out += "." + fp;
  return out;
}

/** JavaScript's `String(number)` for a finite double: the shortest form that round-trips. */
inline std::string jsNumber(double x) {
  if (x == 0) return "0";
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, x);
  return std::string(buf, r.ptr);
}

/** `_atom_site.label_atom_id`: a name with a quote or a space in it is quoted. */
inline std::string cifAtomName(const std::string& name) {
  if (name.empty()) return ".";
  if (name.find('\'') != std::string::npos || name.find_first_of(" \t") != std::string::npos) {
    return "\"" + name + "\"";
  }
  return name;
}

/**
 * `Cartn_x` and its two neighbours: the float, scaled, rounded half to even on an exact half
 * (`formatCifCoord`, which is NumPy's and Biotite's) and printed with `toFixed(3)`.
 */
inline std::string cifCoord(float v) {
  char buf[32];
  double rounded = 0.0;
  if (char* end = gen_detail::formatCifCoordFast(buf, v, rounded)) return std::string(buf, end);
  return jsToFixed(rounded / 1000.0, 3);
}

/** The records as mmCIF (`toCifString`), which is the format RFD4-Proteina itself writes. */
inline std::string toCif(const std::vector<AtomRecord>& atoms) {
  static const char* COLUMNS[] = {
      "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
      "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "auth_seq_id",
      "auth_comp_id", "auth_asym_id", "auth_atom_id", "B_iso_or_equiv", "occupancy",
      "pdbx_formal_charge", "is_unindexed_insertion",
      "annotation_src-coordinate-conditioned-region_1_atom", "Cartn_x", "Cartn_y", "Cartn_z",
      "pdbx_PDB_model_num"};
  std::string out;
  if (atoms.size() <= (std::numeric_limits<size_t>::max() - 640u) / 96u) out.reserve(640u + atoms.size() * 96u);
  gen_detail::OutBuf ob(out);
  ob.put("data_rfd4p_design\n#\nloop_\n", 26);
  for (const char* c : COLUMNS) { ob.put("_atom_site.", 11); ob.put(c, std::strlen(c)); ob.put('\n'); }
  char buf[64], resBuf[24];
  auto putAtomId = [&](const std::string& nm, bool quote) {
    if (nm.empty()) { ob.put('.'); return; }
    if (quote) { ob.put('"'); ob.put(nm); ob.put('"'); }
    else ob.put(nm);
  };
  auto putCoord = [&](float v) {
    double rounded = 0.0;
    if (char* end = gen_detail::formatCifCoordFast(buf, v, rounded)) ob.put(buf, (size_t)(end - buf));
    else ob.put(jsToFixed(rounded / 1000.0, 3));
  };
  for (size_t i = 0; i < atoms.size(); ++i) {
    const AtomRecord& a = atoms[i];
    const bool quoteId = !a.atomName.empty() &&
                         (a.atomName.find('\'') != std::string::npos ||
                          a.atomName.find_first_of(" \t") != std::string::npos);
    const char* comp = a.resName.empty() ? "UNK" : a.resName.data();
    const size_t compLen = a.resName.empty() ? 3 : a.resName.size();
    const char* asym = a.chain.empty() ? "A" : a.chain.data();
    const size_t asymLen = a.chain.empty() ? 1 : a.chain.size();
    ob.put(a.het ? "HETATM " : "ATOM ", a.het ? 7 : 5);
    ob.put(buf, (size_t)(gen_detail::formatUInt(buf, (uint64_t)i + 1u) - buf));
    ob.put(' ');
    if (a.element.empty()) { const char* e = gen_detail::inferElementNoRes(a.atomName); ob.put(e, std::strlen(e)); }
    else ob.put(a.element);
    ob.put(' '); putAtomId(a.atomName, quoteId); ob.put(" . ", 3);
    ob.put(comp, compLen); ob.put(' '); ob.put(asym, asymLen); ob.put(' ');
    ob.put(buf, (size_t)(gen_detail::formatInt(buf, a.entity) - buf)); ob.put(' ');
    const size_t resLen = (size_t)(gen_detail::formatInt(resBuf, a.resId) - resBuf);
    ob.put(resBuf, resLen); ob.put(' ');
    if (a.insCode.empty()) ob.put('.'); else ob.put(a.insCode);
    ob.put(' '); ob.put(resBuf, resLen); ob.put(' ');
    ob.put(comp, compLen); ob.put(' '); ob.put(asym, asymLen); ob.put(' ');
    putAtomId(a.atomName, quoteId); ob.put(' ');
    if (!std::isfinite(a.b)) ob.put("nan", 3);
    else if (a.b == 0.0) ob.put('0');
    else { const auto r = std::to_chars(buf, buf + sizeof buf, a.b); ob.put(buf, (size_t)(r.ptr - buf)); }
    ob.put(' ');
    if (!std::isfinite(a.occ)) ob.put("1.0", 3);
    else if (char* end = gen_detail::formatJsToFixedFast(buf, a.occ, 1)) ob.put(buf, (size_t)(end - buf));
    else ob.put(jsToFixed(a.occ, 1));
    ob.put(' ');
    if (a.charge == 0) ob.put('?');
    else { if (a.charge > 0) ob.put('+'); ob.put(buf, (size_t)(gen_detail::formatInt(buf, a.charge) - buf)); }
    ob.put(a.unindexedInsertion ? " True " : " False ", a.unindexedInsertion ? 6 : 7);
    if (a.srcComp.empty()) ob.put('.'); else ob.put(a.srcComp);
    ob.put(' '); putCoord(a.x); ob.put(' '); putCoord(a.y); ob.put(' '); putCoord(a.z);
    ob.put(" 1\n", 3);
  }
  ob.put("#\n", 2);
  ob.flush();
  return out;
}

/** `formatPdbAtomField`: columns 13-16, a one-letter element's name starting one column in. */
inline std::string pdbAtomField(const std::string& rawName, const std::string& element) {
  std::string name = rawName.empty() ? "CA" : rawName;
  if (name.size() >= 4) return name.substr(0, 4);
  std::string el = element.empty() ? inferElement(name) : element;
  for (char& c : el) c = (char)toupper((unsigned char)c);
  auto pad = [](std::string v, size_t w) { while (v.size() < w) v += ' '; return v; };
  if (el.size() == 1 && name.compare(0, 1, el) == 0) return " " + pad(name, 3);
  return pad(name, 4);
}

/** The records as PDB (`toPdbString`), TER between chains and after the last. */
inline std::string toPdb(const std::vector<AtomRecord>& atoms) {
  std::string out;
  if (atoms.size() <= (std::numeric_limits<size_t>::max() - 128u) / 84u) out.reserve(128u + atoms.size() * 84u);
  gen_detail::OutBuf ob(out);
  ob.put("HEADER    DE NOVO DESIGN                          01-JAN-26   RFD4\n"
         "TITLE     RFD4-Proteina Design\n", 98);
  char prevChain = '\0';
  bool havePrev = false, prevHet = false;
  char buf[64];
  auto putFixedPad = [&](double x, int digits, size_t width) {
    if (char* end = gen_detail::formatJsToFixedFast(buf, x, digits)) {
      ob.putPadL(buf, (size_t)(end - buf), width);
    } else {
      const std::string fb = jsToFixed(x, digits);
      ob.putPadL(fb.data(), fb.size(), width);
    }
  };
  for (size_t i = 0; i < atoms.size(); ++i) {
    const AtomRecord& a = atoms[i];
    const char chain = a.chain.empty() ? 'A' : a.chain[0];
    if (havePrev && prevChain != chain && !prevHet) ob.put("TER\n", 4);
    prevChain = chain;
    prevHet = a.het;
    havePrev = true;
    const char* elSrc = a.element.empty() ? gen_detail::inferElementNoRes(a.atomName) : a.element.data();
    const size_t elLen = a.element.empty() ? std::strlen(elSrc) : a.element.size();
    const char el0 = (char)toupper((unsigned char)elSrc[0]);
    const char el1 = elLen > 1 ? (char)toupper((unsigned char)elSrc[1]) : '\0';
    ob.put(a.het ? "HETATM" : "ATOM  ", 6);
    ob.putPadL(buf, (size_t)(gen_detail::formatUInt(buf, ((uint64_t)i + 1u) % 100000u) - buf), 5);
    ob.put(' ');
    const char* nm = a.atomName.empty() ? "CA" : a.atomName.data();
    const size_t nmLen = a.atomName.empty() ? 2 : a.atomName.size();
    if (nmLen >= 4) {
      ob.put(nm, 4);
    } else if (elLen == 1 && nm[0] == el0) {
      ob.put(' '); ob.put(nm, nmLen);
      if (nmLen < 3) ob.putSpaces(3 - nmLen);
    } else {
      ob.put(nm, nmLen); ob.putSpaces(4 - nmLen);
    }
    ob.put(' ');
    const char* res = a.resName.empty() ? "UNK" : a.resName.data();
    ob.putPadL(res, a.resName.empty() ? 3 : std::min<size_t>(3, a.resName.size()), 3);
    ob.put(' '); ob.put(chain);
    char* seqEnd = gen_detail::formatInt(buf, a.resId);
    size_t seqLen = (size_t)(seqEnd - buf);
    const char* seqPtr = buf;
    if (seqLen > 4) { seqPtr = seqEnd - 4; seqLen = 4; }
    ob.putPadL(seqPtr, seqLen, 4);
    ob.put(a.insCode.empty() ? ' ' : a.insCode[0]);
    ob.put("   ", 3);
    putFixedPad((double)a.x, 3, 8);
    putFixedPad((double)a.y, 3, 8);
    putFixedPad((double)a.z, 3, 8);
    putFixedPad(std::isfinite(a.occ) ? a.occ : 1.0, 2, 6);
    putFixedPad(std::isfinite(a.b) ? a.b : 0.0, 2, 6);
    ob.put("          ", 10);
    if (elLen == 1) { ob.put(' '); ob.put(el0); }
    else { ob.put(el0); ob.put(el1); }
    ob.put("  \n", 3);
  }
  ob.put("TER\nEND\n", 8);
  ob.flush();
  return out;
}

}  // namespace rfd4p
