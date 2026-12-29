// Standalone 0-ULP / SHA-256 byte-exact parity, boundary, and error-message regression test
// for featurise/af2_export.h (ARM64 NEON 128-centre & x86-64 AVX-512 512-centre / AVX2 256-centre
// Harley-Seal CSA, SIMD ASCII->code encoding, untied multimer integer/LUT cluster profiles,
// single-parse --job JSON, and zero-copy parallel multi-slot template building).
//
// Compile & run (add -D_USE_MATH_DEFINES on MinGW/MSVC):
//   c++ -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -pthread -Ifeaturise featurise/af2_export_perf_parity_test.cpp -o af2_export_perf_parity_test && ./af2_export_perf_parity_test
#include "af2_export.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDirGuard {
  fs::path dir;
  ~TempDirGuard() {
    if (!dir.empty()) {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  }
};

static void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static void requireThrowsContaining(const std::function<void()>& fn, const char* needle, const char* label) {
  bool ok = false;
  std::string got;
  try {
    fn();
  } catch (const std::exception& e) {
    got = e.what();
    ok = got.find(needle) != std::string::npos;
  }
  if (!ok) {
    std::fprintf(stderr, "FAIL [%s]: expected exception containing \"%s\", got \"%s\"\n", label, needle, got.c_str());
    std::exit(1);
  }
}

// Self-contained FIPS 180-4 SHA-256 for byte-exact verification of tensors and exported files.
struct Sha256 {
  uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf[64] = {};
  uint64_t bytes = 0;

  static uint32_t rotr(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

  void transform(const uint8_t blk[64]) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
             ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d;
    s[4] += e; s[5] += f; s[6] += g; s[7] += h;
  }

  void update(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t idx = (size_t)(bytes & 63u);
    bytes += len;
    if (idx > 0 && idx + len >= 64) {
      std::memcpy(buf + idx, p, 64 - idx);
      transform(buf);
      p += 64 - idx;
      len -= 64 - idx;
      idx = 0;
    }
    while (len >= 64) {
      transform(p);
      p += 64;
      len -= 64;
    }
    if (len > 0) std::memcpy(buf + idx, p, len);
  }

  std::string hex() {
    const uint64_t bitLen = bytes * 8ULL;
    const uint8_t one = 0x80u, zero = 0x00u;
    update(&one, 1);
    while ((bytes & 63u) != 56u) update(&zero, 1);
    uint8_t lenBe[8];
    for (int i = 0; i < 8; ++i) lenBe[i] = (uint8_t)(bitLen >> ((7 - i) * 8));
    update(lenBe, 8);
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", s[i]);
    return std::string(out, 64);
  }
};

// Direct scalar reference matching shared/input/a3m-features.js bit-for-bit.
static lf::Af2Features referenceMakeA3mFeatures(const std::string& a3mText, const lf::Af2Options& o) {
  lf::A3m parsed = lf::parseA3m(a3mText);
  std::vector<int> keep;
  {
    std::set<std::string> seen;
    for (int row = 0; row < parsed.depth; ++row)
      if (seen.insert(parsed.sequences[row]).second) keep.push_back(row);
  }
  const int length = parsed.length, depth = (int)keep.size();
  static const std::string RESTYPES = "ARNDCQEGHILKMFPSTWYV";
  std::vector<uint8_t> encoded((size_t)depth * (size_t)length);
  std::vector<float> deletions((size_t)depth * (size_t)length);
  static const std::array<uint8_t, 256> CODE = [] {
    std::array<uint8_t, 256> t;
    t.fill(20);
    for (size_t i = 0; i < RESTYPES.size(); ++i) t[(unsigned char)RESTYPES[i]] = (uint8_t)i;
    t['-'] = 21;
    return t;
  }();
  for (int row = 0; row < depth; ++row) {
    const std::string& seq = parsed.sequences[keep[row]];
    const std::vector<int>& del = parsed.deletions[keep[row]];
    uint8_t* e = &encoded[(size_t)row * (size_t)length];
    float* d = &deletions[(size_t)row * (size_t)length];
    for (int r = 0; r < length; ++r) {
      e[r] = CODE[(unsigned char)seq[r]];
      d[r] = (float)del[r];
    }
  }
  lf::Af2Features F;
  F.length = length;
  {
    std::string query = lf::trimWs(parsed.sequences[0]);
    for (auto& c : query) c = (char)std::toupper((unsigned char)c);
    for (char c : query)
      if (c != 'X' && RESTYPES.find(c) == std::string::npos)
        throw std::runtime_error("query must contain only the 20 standard amino acids or X");
    for (char c : query) {
      size_t at = RESTYPES.find(c);
      F.aatype.push_back(at == std::string::npos ? 20 : (int)at);
    }
    F.seqMask.assign(length, 1.0f);
    std::vector<int> lengths = o.chainLengths.empty() ? std::vector<int>{length} : o.chainLengths;
    int sum = 0;
    for (int l : lengths) sum += l;
    require(sum == length, "ref chainLengths sum");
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
        if (F.chainAware) {
          F.asymId.push_back((int)chain);
          F.entityId.push_back(entity);
          F.symId.push_back(copy);
        }
      }
    }
  }
  std::vector<float> msaProfile((size_t)length * 23, 0.0f);
  for (int row = 0; row < depth; ++row)
    for (int r = 0; r < length; ++r)
      msaProfile[(size_t)r * 23 + encoded[(size_t)row * (size_t)length + r]] += 1.0f;
  for (auto& v : msaProfile) v = (float)((double)v / depth);
  auto sampleProfile = [&](int residue, double uniform) {
    double cumulative = 0;
    for (int code = 0; code < 23; ++code) {
      cumulative += msaProfile[(size_t)residue * 23 + code];
      if (uniform < cumulative) return code;
    }
    return 20;
  };
  const int maxMsa = std::min(o.maxMsa, depth);
  auto seed32 = [](double s) -> uint32_t {
    if (!std::isfinite(s) || s == 0.0) return 0u;
    double m = std::fmod(std::trunc(s), 4294967296.0);
    if (m < 0.0) m += 4294967296.0;
    return (uint32_t)m;
  };
  auto deletionValue = [](double v) { return lf::jsmath::atan(v / 3) * 2 / M_PI; };
  F.passes.resize((size_t)o.recycles + 1);
  for (int recycle = 0; recycle <= o.recycles; ++recycle) {
    const uint32_t seed = seed32(o.seed) ^ (uint32_t)((uint64_t)(uint32_t)(recycle + 1) * 0x9e3779b9u);
    lf::Mulberry random(seed);
    auto shuffle = [&](std::vector<int>& v) {
      for (int i = (int)v.size() - 1; i > 0; --i) {
        int other = (int)std::floor(random() * (i + 1));
        std::swap(v[i], v[other]);
      }
    };
    std::vector<int> remainder;
    for (int i = 1; i < depth; ++i) remainder.push_back(i);
    shuffle(remainder);
    std::vector<int> centers{0};
    int take = std::max(0, maxMsa - 1);
    for (int i = 0; i < std::min(take, (int)remainder.size()); ++i) centers.push_back(remainder[i]);
    std::vector<int> pool(remainder.begin() + std::min(take, (int)remainder.size()), remainder.end());
    shuffle(pool);
    std::vector<int> extrasVec(pool.begin(), pool.begin() + std::min((int)pool.size(), o.maxExtra));
    const int centres = (int)centers.size(), extras = (int)extrasVec.size(), members = (int)pool.size();
    std::vector<uint8_t> centerCodes((size_t)centres * (size_t)length);
    for (int c = 0; c < centres; ++c)
      std::memcpy(centerCodes.data() + (size_t)c * (size_t)length,
                  encoded.data() + (size_t)centers[c] * (size_t)length, (size_t)length);
    for (size_t index = 0; index < centerCodes.size(); ++index) {
      if (random() >= o.maskFraction) continue;
      uint8_t original = centerCodes[index];
      double draw = random();
      if (draw < 0.7) centerCodes[index] = 22;
      else if (draw < 0.8) centerCodes[index] = (uint8_t)sampleProfile((int)(index % (size_t)length), random());
      else if (draw < 0.9) centerCodes[index] = original;
      else centerCodes[index] = (uint8_t)std::floor(random() * 20);
    }

    std::vector<std::vector<int>> tiedCentres((size_t)members);
    std::vector<int> assigned((size_t)members, 0);
    for (int e = 0; e < members; ++e) {
      const uint8_t* er = encoded.data() + (size_t)pool[e] * (size_t)length;
      int best = 0, bestScore = -1;
      for (int c = 0; c < centres; ++c) {
        const uint8_t* cc = centerCodes.data() + (size_t)c * (size_t)length;
        int sc = 0;
        for (int r = 0; r < length; ++r)
          if (cc[r] <= 20 && cc[r] == er[r]) ++sc;
        if (sc > bestScore) {
          bestScore = sc;
          best = c;
          if (o.multimerClustering) { tiedCentres[e].clear(); tiedCentres[e].push_back(c); }
        } else if (o.multimerClustering && sc == bestScore) {
          tiedCentres[e].push_back(c);
        }
      }
      assigned[e] = best;
    }

    lf::Af2Pass& out = F.passes[(size_t)recycle];
    const int extraSequences = std::max(1, extras);
    out.centres = centres;
    out.extras = extraSequences;
    out.msaFeat.assign((size_t)centres * (size_t)length * 49, 0.0f);
    out.msaMask.assign((size_t)centres * (size_t)length, 1.0f);
    out.extraMsa.assign((size_t)extraSequences * (size_t)length, 0.0f);
    out.extraHasDeletion.assign((size_t)extraSequences * (size_t)length, 0.0f);
    out.extraDeletionValue.assign((size_t)extraSequences * (size_t)length, 0.0f);
    out.extraMsaMask.assign((size_t)extraSequences * (size_t)length, extras > 0 ? 1.0f : 0.0f);

    if (!o.multimerClustering) {
      std::vector<float> counts((size_t)centres, (float)(1 + 1e-6));
      std::vector<float> prof((size_t)centres * (size_t)length * 23, 0.0f);
      std::vector<float> delSum((size_t)centres * (size_t)length, 0.0f);
      for (int c = 0; c < centres; ++c) {
        const uint8_t* cc = centerCodes.data() + (size_t)c * (size_t)length;
        const float* cd = deletions.data() + (size_t)centers[c] * (size_t)length;
        for (int r = 0; r < length; ++r) {
          prof[((size_t)c * (size_t)length + (size_t)r) * 23 + cc[r]] += 1.0f;
          delSum[(size_t)c * (size_t)length + (size_t)r] += cd[r];
        }
      }
      for (int e = 0; e < members; ++e) {
        const int c = assigned[e];
        counts[c] = counts[c] + 1.0f;
        const uint8_t* er = encoded.data() + (size_t)pool[e] * (size_t)length;
        const float* ed = deletions.data() + (size_t)pool[e] * (size_t)length;
        for (int r = 0; r < length; ++r) {
          prof[((size_t)c * (size_t)length + (size_t)r) * 23 + er[r]] += 1.0f;
          delSum[(size_t)c * (size_t)length + (size_t)r] += ed[r];
        }
      }
      for (int c = 0; c < centres; ++c) {
        const uint8_t* cc = centerCodes.data() + (size_t)c * (size_t)length;
        const float* cd = deletions.data() + (size_t)centers[c] * (size_t)length;
        for (int r = 0; r < length; ++r) {
          float* o49 = out.msaFeat.data() + ((size_t)c * (size_t)length + (size_t)r) * 49;
          o49[cc[r]] = 1.0f;
          o49[23] = (float)std::min((double)cd[r], 1.0);
          o49[24] = (float)deletionValue(cd[r]);
          for (int code = 0; code < 23; ++code)
            o49[25 + code] = (float)((double)prof[((size_t)c * (size_t)length + (size_t)r) * 23 + code] / (double)counts[c]);
          o49[48] = (float)deletionValue((double)delSum[(size_t)c * (size_t)length + (size_t)r] / (double)counts[c]);
        }
      }
    } else {
      std::vector<float> shares((size_t)centres, 0.0f);
      std::vector<float> prof((size_t)centres * (size_t)length * 23, 0.0f);
      std::vector<float> delSum((size_t)centres * (size_t)length, 0.0f);
      for (int e = 0; e < members; ++e) {
        const float w = (float)(1.0 / (double)tiedCentres[e].size());
        const uint8_t* er = encoded.data() + (size_t)pool[e] * (size_t)length;
        const float* ed = deletions.data() + (size_t)pool[e] * (size_t)length;
        for (int c : tiedCentres[e]) {
          shares[c] = shares[c] + w;
          for (int r = 0; r < length; ++r) {
            prof[((size_t)c * (size_t)length + (size_t)r) * 23 + er[r]] += w;
            delSum[(size_t)c * (size_t)length + (size_t)r] += w * ed[r];
          }
        }
      }
      for (int c = 0; c < centres; ++c) {
        const double denom = (double)length * (double)shares[c] + 1.0;
        const uint8_t* cc = centerCodes.data() + (size_t)c * (size_t)length;
        const float* cd = deletions.data() + (size_t)centers[c] * (size_t)length;
        for (int r = 0; r < length; ++r) {
          float* o49 = out.msaFeat.data() + ((size_t)c * (size_t)length + (size_t)r) * 49;
          o49[cc[r]] = 1.0f;
          o49[23] = (float)std::min((double)cd[r], 1.0);
          o49[24] = (float)deletionValue(cd[r]);
          for (int code = 0; code < 23; ++code) {
            o49[25 + code] = (float)(((double)length * (double)prof[((size_t)c * (size_t)length + (size_t)r) * 23 + code] +
                                      (code == cc[r] ? 1.0 : 0.0)) / denom);
          }
          o49[48] = (float)deletionValue(((double)length * (double)delSum[(size_t)c * (size_t)length + (size_t)r] + (double)cd[r]) / denom);
        }
      }
    }

    for (int e = 0; e < extras; ++e) {
      const int row = extrasVec[e];
      const uint8_t* er = encoded.data() + (size_t)row * (size_t)length;
      const float* ed = deletions.data() + (size_t)row * (size_t)length;
      for (int r = 0; r < length; ++r) {
        out.extraMsa[(size_t)e * (size_t)length + (size_t)r] = (float)er[r];
        out.extraHasDeletion[(size_t)e * (size_t)length + (size_t)r] = ed[r] > 0.0f ? 1.0f : 0.0f;
        out.extraDeletionValue[(size_t)e * (size_t)length + (size_t)r] = (float)deletionValue(ed[r]);
      }
    }
  }
  return F;
}

static std::string hashFeatures(const lf::Af2Features& F) {
  Sha256 sha;
  sha.update(&F.length, sizeof(F.length));
  sha.update(&F.chainAware, sizeof(F.chainAware));
  auto vecI = [&](const std::vector<int>& v) {
    size_t n = v.size(); sha.update(&n, sizeof(n));
    if (n) sha.update(v.data(), n * sizeof(int));
  };
  auto vecF = [&](const std::vector<float>& v) {
    size_t n = v.size(); sha.update(&n, sizeof(n));
    if (n) sha.update(v.data(), n * sizeof(float));
  };
  vecI(F.aatype); vecI(F.residueIndex); vecI(F.asymId); vecI(F.entityId); vecI(F.symId);
  vecF(F.seqMask);
  size_t np = F.passes.size();
  sha.update(&np, sizeof(np));
  for (const auto& p : F.passes) {
    sha.update(&p.centres, sizeof(p.centres));
    sha.update(&p.extras, sizeof(p.extras));
    vecF(p.msaFeat); vecF(p.msaMask); vecF(p.extraMsa);
    vecF(p.extraHasDeletion); vecF(p.extraDeletionValue); vecF(p.extraMsaMask);
  }
  return sha.hex();
}

static std::string hashRawAsFeatures(const lf::Af2RawFeatures& R) {
  Sha256 sha;
  sha.update(&R.length, sizeof(R.length));
  sha.update(&R.chainAware, sizeof(R.chainAware));
  auto vecI = [&](const std::vector<int>& v) {
    size_t n = v.size(); sha.update(&n, sizeof(n));
    if (n) sha.update(v.data(), n * sizeof(int));
  };
  auto vecF = [&](const std::vector<float>& v) {
    size_t n = v.size(); sha.update(&n, sizeof(n));
    if (n) sha.update(v.data(), n * sizeof(float));
  };
  auto rawF = [&](const lf::RawWords& w) {
    size_t n = w.size(); sha.update(&n, sizeof(n));
    if (n) sha.update(w.data(), n * sizeof(float));
  };
  vecI(R.aatype); vecI(R.residueIndex); vecI(R.asymId); vecI(R.entityId); vecI(R.symId);
  vecF(R.seqMask);
  size_t np = R.passes.size();
  sha.update(&np, sizeof(np));
  for (const auto& p : R.passes) {
    sha.update(&p.centres, sizeof(p.centres));
    sha.update(&p.extras, sizeof(p.extras));
    rawF(p.msaFeat); rawF(p.msaMask);
    // extraMsa in RawOut holds int32 codes; convert to float32 to verify 0-ULP identity vs Af2Features
    std::vector<float> em(p.extraMsa.size());
    const int* src = p.extraMsa.asInt();
    for (size_t i = 0; i < em.size(); ++i) em[i] = (float)src[i];
    vecF(em);
    rawF(p.extraHasDeletion); rawF(p.extraDeletionValue); rawF(p.extraMsaMask);
  }
  return sha.hex();
}

static std::string makeSyntheticA3m(int L, int nrows, int mutMod, bool withNonStd, bool withOverflowDel, uint32_t seed) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
  static const char NONSTD[] = "BJOUXZ";
  uint32_t s = seed;
  auto nextU = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
  std::string q((size_t)L, 'A');
  for (int i = 0; i < L; ++i) q[(size_t)i] = (withNonStd && i == L / 2) ? 'X' : AA[nextU() % 20u];
  std::string a3m = ">query\n" + q + "\n";
  for (int r = 1; r < nrows; ++r) {
    a3m += ">h" + std::to_string(r) + "\n";
    if (r % 13 == 0) { a3m += q + "\n"; continue; }  // exact duplicate
    for (int i = 0; i < L; ++i) {
      if (withOverflowDel && (r == 1 || r == nrows / 2) && i == L / 3) {
        a3m.append(305, (char)('a' + (r % 20)));
      } else if ((nextU() % 29u) == 0u) {
        a3m.append(1 + (nextU() % 4u), (char)('a' + (nextU() % 20u)));
      }
      const uint32_t u = nextU() % (uint32_t)std::max(2, mutMod);
      if (u == 0u) a3m.push_back('-');
      else if (u == 1u) a3m.push_back(withNonStd && (nextU() % 7u == 0u) ? NONSTD[nextU() % 6u] : AA[nextU() % 20u]);
      else a3m.push_back(q[(size_t)i]);
    }
    a3m.push_back('\n');
  }
  return a3m;
}

}  // namespace

int main() {
  // 1. Differential SHA-256 bit-exact checks across tail lengths, centre block boundaries (64/256/512+),
  //    maskFraction=0/0.15/1.0, untied multimer, sparse ties, dense ties, non-standard letters, and >255 insertions.
  struct CaseCfg {
    int L, nrows, maxMsa, maxExtra, mutMod;
    double mask;
    bool multimer, nonStd, ovDel;
  };
  const std::vector<CaseCfg> cases = {
      {1, 5, 4, 4, 3, 0.15, false, false, false},
      {15, 40, 16, 16, 4, 0.0, true, true, false},
      {16, 90, 64, 32, 4, 0.15, false, true, true},
      {17, 95, 65, 32, 5, 1.0, true, false, true},
      {31, 300, 255, 64, 4, 0.15, false, true, false},
      {32, 310, 256, 64, 5, 0.15, true, true, true},
      {33, 340, 257, 64, 4, 0.15, true, false, false},
      {65, 620, 508, 128, 4, 0.15, true, true, true},
      {48, 650, 512, 128, 5, 0.15, false, false, true},
      {49, 680, 513, 128, 5, 0.15, true, false, false},
      {64, 420, 300, 128, 40, 0.15, true, false, true},  // conserved -> dense multimer ties
      {24, 1, 16, 16, 4, 0.15, true, false, false},      // single-row A3M (extras == 0)
  };

  int checked = 0;
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& c = cases[ci];
    const std::string a3m = makeSyntheticA3m(c.L, c.nrows, c.mutMod, c.nonStd, c.ovDel, 1000u + (uint32_t)ci * 97u);
    lf::Af2Options o;
    o.recycles = 2;
    o.maxMsa = c.maxMsa;
    o.maxExtra = c.maxExtra;
    o.seed = (double)(ci * 17);
    o.maskFraction = c.mask;
    o.multimerClustering = c.multimer;
    if (c.multimer && c.L >= 4) {
      o.chainAware = true;
      o.chainLengths = {c.L / 2, c.L - c.L / 2};
    }
    const std::string refSha = hashFeatures(referenceMakeA3mFeatures(a3m, o));
    const std::string gotSha = hashFeatures(lf::makeA3mFeatures(a3m, o));
    const std::string rawSha = hashRawAsFeatures(lf::makeA3mFeaturesRaw(a3m, o));
    if (gotSha != refSha || rawSha != refSha) {
      std::fprintf(stderr, "SHA-256 mismatch on case %zu (L=%d nrows=%d maxMsa=%d multimer=%d)\n  ref=%s\n  got=%s\n  raw=%s\n",
                   ci, c.L, c.nrows, c.maxMsa, (int)c.multimer, refSha.c_str(), gotSha.c_str(), rawSha.c_str());
      return 1;
    }
    checked += 2;
  }

  // 2. End-to-end exportAf2 verification: --job JSON, residue numbering, topology bonds + metalc,
  //    4-slot multi-chain templates (--template and inline job templates), --use-dropout, and refusals.
#ifdef _WIN32
  const auto pidVal = ::_getpid();
#else
  const auto pidVal = ::getpid();
#endif
  const fs::path tmp = fs::temp_directory_path() / ("af2_export_parity_" + std::to_string(pidVal));
  TempDirGuard tmpGuard{tmp};
  fs::create_directories(tmp / "w_mono");
  fs::create_directories(tmp / "w_multi");
  {
    std::ofstream(tmp / "w_mono/model.idx", std::ios::binary) << "";
    std::ofstream(tmp / "w_mono/model.bin", std::ios::binary) << "";
    std::ofstream(tmp / "w_multi/model.idx", std::ios::binary) << "m meta/multimer 1\n";
    std::ofstream(tmp / "w_multi/model.bin", std::ios::binary) << "";
  }

  const std::string cifAB =
      "data_t\nloop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "N ALA A 1 0.0 0.0 0.0\nCA ALA A 1 1.4 0.0 0.0\nC ALA A 1 2.0 1.2 0.0\nO ALA A 1 1.5 2.3 0.0\n"
      "N GLY A 2 3.3 1.0 0.0\nCA GLY A 2 4.1 2.1 0.0\nC GLY A 2 5.5 1.8 0.0\nO GLY A 2 6.0 0.7 0.0\n"
      "N SER B 1 0.0 5.0 0.0\nCA SER B 1 1.4 5.0 0.0\nC SER B 1 2.0 6.2 0.0\nO SER B 1 1.5 7.3 0.0\n"
      "N THR B 2 3.3 6.0 0.0\nCA THR B 2 4.1 7.1 0.0\nC THR B 2 5.5 6.8 0.0\nO THR B 2 6.0 5.7 0.0\n#\n";
  for (int k = 0; k < 4; ++k) {
    std::string ck = cifAB;
    // Make each slot distinct so all 4 slots carry distinct coordinates
    const size_t pos = ck.find("1.4 0.0 0.0");
    ck.replace(pos, 3, std::to_string(1 + k) + ".4");
    std::ofstream(tmp / ("t" + std::to_string(k) + ".cif"), std::ios::binary) << ck;
  }

  // Verify 4-slot multimer --template shorthand equals stacking each single slot's t/* tensors byte-for-byte
  {
    std::vector<lf::Af2Export> singles;
    for (int k = 0; k < 4; ++k) {
      std::string spec = (tmp / ("t" + std::to_string(k) + ".cif")).string() + ":A+B";
      singles.push_back(lf::exportAf2(lf::Args({(tmp / "o").string(), "--weights=" + (tmp / "w_multi").string(),
                                                "--sequence=AG:ST", "--recycles=0", "--template=" + spec})));
    }
    std::string all4;
    for (int k = 0; k < 4; ++k) {
      if (k) all4 += ",";
      all4 += (tmp / ("t" + std::to_string(k) + ".cif")).string() + ":A+B";
    }
    const auto stacked = lf::exportAf2(lf::Args({(tmp / "o").string(), "--weights=" + (tmp / "w_multi").string(),
                                                 "--sequence=AG:ST", "--recycles=0", "--template=" + all4}));
    auto findEntry = [](const lf::Entries& e, const std::string& name) -> const lf::Entries::E& {
      for (const auto& item : e.list) if (item.name == name) return item;
      throw std::runtime_error("missing entry " + name);
    };
    for (const char* tname : {"t/aatype", "t/positions", "t/mask"}) {
      std::vector<uint8_t> concatBytes;
      for (int k = 0; k < 4; ++k) {
        const auto& se = findEntry(singles[(size_t)k].entries, tname);
        const auto* p = static_cast<const uint8_t*>(se.data());
        concatBytes.insert(concatBytes.end(), p, p + se.size() * 4);
      }
      const auto& me = findEntry(stacked.entries, tname);
      require(me.size() * 4 == concatBytes.size(), "4-slot template byte size match");
      require(std::memcmp(me.data(), concatBytes.data(), concatBytes.size()) == 0, "4-slot template byte-exact match");
    }
    ++checked;
  }

  // Verify --job JSON with _bondsAreTopology + covale + metalc + modelResidueNumbering + empty cyclicChains succeeds
  {
    const fs::path jf = tmp / "ok_job.json";
    std::ofstream(jf, std::ios::binary) << R"({
      "name": "ok_topo",
      "modelSeeds": [42],
      "_bondsAreTopology": true,
      "cyclicChains": [],
      "modelResidueNumbering": {"A": [10, 11, 12]},
      "residueNumbering": {"A": [100, 101, 102]},
      "sequences": [{"protein": {"id": "A", "sequence": "ACG"}}],
      "bondedAtomPairs": [[["A", 1, "C"], ["A", 2, "N"]], [["A", 1, "SG"], ["A", 3, "N"]]],
      "bondedAtomTypes": ["covale", "metalc"],
      "bondedAtomOrders": ["sing", "sing"]
    })";
    const auto out = lf::exportAf2(lf::Args({(tmp / "oj").string(), "--weights=" + (tmp / "w_mono").string(),
                                             "--job=" + jf.string(), "--annotated-topology", "--recycles=0", "--use-dropout"}));
    bool sawResIdx = false, sawOutIdx = false, sawDrop = false;
    for (const auto& item : out.entries.list) {
      if (item.name == "residue_index") {
        const int* p = static_cast<const int*>(item.data());
        require(item.size() == 3 && p[0] == 9 && p[1] == 10 && p[2] == 11, "modelResidueNumbering applied");
        sawResIdx = true;
      } else if (item.name == "output_residue_index") {
        const int* p = static_cast<const int*>(item.data());
        require(item.size() == 3 && p[0] == 99 && p[1] == 100 && p[2] == 101, "residueNumbering applied");
        sawOutIdx = true;
      } else if (item.name == "meta/dropout_seed") {
        require(item.value == "42", "dropout seed from job");
        sawDrop = true;
      }
    }
    require(sawResIdx && sawOutIdx && sawDrop, "job entries present");
    ++checked;
  }

  // Verify sequential error ordering across template slots: slot 0 buildTemplate error must win over slot 1 missing file
  {
    const std::string badSlot0 = (tmp / "t0.cif").string() + ":NO_SUCH_CHAIN";
    const std::string badSlot1 = (tmp / "missing_file.cif").string() + ":A";
    requireThrowsContaining([&] {
      (void)lf::exportAf2(lf::Args({(tmp / "oe").string(), "--weights=" + (tmp / "w_mono").string(),
                                    "--sequence=AG", "--recycles=0", "--template=" + badSlot0 + "," + badSlot1}));
    }, "no chain NO_SUCH_CHAIN", "slot 0 buildTemplate error precedes slot 1 file error");
    ++checked;
  }

  // A cyclic chain is taken; a topology bond across a numbering gap is refused
  {
    const fs::path jf = tmp / "cyc_job.json";
    std::ofstream(jf, std::ios::binary)
        << R"({"name":"cyc","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACG"}}],"cyclicChains":["A"]})";
    const auto cyc = lf::exportAf2(lf::Args({(tmp / "oc").string(), "--weights=" + (tmp / "w_mono").string(), "--job=" + jf.string()}));
    require(std::any_of(cyc.said.begin(), cyc.said.end(), [](const std::string& s) { return s.rfind("cyclic chains:", 0) == 0; }),
            "a cyclic chain is taken");

    std::ofstream(jf, std::ios::binary) << R"({
      "name":"gap_bond","modelSeeds":[1],"_bondsAreTopology":true,
      "modelResidueNumbering":{"A":[1, 5]},
      "sequences":[{"protein":{"id":"A","sequence":"AG"}}],
      "bondedAtomPairs":[[["A",1,"C"],["A",2,"N"]]],
      "bondedAtomTypes":["covale"],"bondedAtomOrders":["sing"]
    })";
    requireThrowsContaining([&] {
      (void)lf::exportAf2(lf::Args({(tmp / "og").string(), "--weights=" + (tmp / "w_mono").string(),
                                    "--job=" + jf.string(), "--annotated-topology"}));
    }, "numbering gap", "topology bond crossing numbering gap refused");
    checked += 2;
  }

  std::printf("PASS: af2_export_perf_parity_test (%d SHA-256 & regression checks)\n", checked);
  return 0;
}
