// Standalone 0-ULP bit-exact differential fuzzer, edge-case, and error-parity test
// for bit-sliced Harley-Seal CSA nearest-centre clustering, compact DelStore, LPT
// column-parallel cluster profiles, and vectorized extra-MSA assembly in featurise/af2_export.h.
//
// Compile & run:
//   g++ -O2 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -Ifeaturise featurise/af2_bitplane_perf_parity_test.cpp -o af2_bitplane_test && ./af2_bitplane_test
//   g++ -O3 -mno-avx2 -DLF_AF2_X86_AVX2=0 -std=c++20 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread -Ifeaturise featurise/af2_bitplane_perf_parity_test.cpp -o af2_bitplane_scalar && ./af2_bitplane_scalar
#include "af2_export.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

// Exact unoptimized scalar reference matching shared/input/a3m-features.js bit-for-bit.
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
    F.seqMask.assign(length, 1);
    std::vector<int> lengths = o.chainLengths.empty() ? std::vector<int>{length} : o.chainLengths;
    int sum = 0;
    for (int l : lengths) {
      if (l <= 0) throw std::runtime_error("chain lengths must be positive integers");
      sum += l;
    }
    if (sum != length)
      throw std::runtime_error("chain lengths sum to " + std::to_string(sum) + "; expected " + std::to_string(length));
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
  if (o.recycles < 0 || o.recycles > 1024)
    throw std::runtime_error("AlphaFold 2 --recycles must be an integer between 0 and 1024");
  if (o.maxMsa < 1) throw std::runtime_error("AlphaFold 2 --max-msa must be at least 1");
  if (o.maxExtra < 0) throw std::runtime_error("AlphaFold 2 --max-extra must be at least 0");
  if (!std::isfinite(o.maskFraction) || o.maskFraction < 0.0 || o.maskFraction > 1.0)
    throw std::runtime_error("AlphaFold 2 --msa-mask must be a finite number in [0, 1]");
  if (!std::isfinite(o.seed)) throw std::runtime_error("AlphaFold 2 --seed must be finite");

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
    out.centres = centres;
    out.msaFeat.assign((size_t)centres * (size_t)length * 49, 0.0f);
    for (int c = 0; c < centres; ++c) {
      const uint8_t* cCodes = centerCodes.data() + (size_t)c * (size_t)length;
      const float* cDels = deletions.data() + (size_t)centers[c] * (size_t)length;
      std::vector<float> prof((size_t)length * 23, 0.0f);
      std::vector<float> delSum((size_t)length, 0.0f);
      if (!o.multimerClustering) {
        float count = (float)(1 + 1e-6);
        for (int r = 0; r < length; ++r) {
          prof[(size_t)r * 23 + cCodes[r]] = 1.0f;
          delSum[r] = cDels[r];
        }
        for (int e = 0; e < members; ++e) {
          if (assigned[e] != c) continue;
          const uint8_t* er = encoded.data() + (size_t)pool[e] * (size_t)length;
          const float* dr = deletions.data() + (size_t)pool[e] * (size_t)length;
          count = count + 1.0f;
          for (int r = 0; r < length; ++r) {
            prof[(size_t)r * 23 + er[r]] += 1.0f;
            delSum[r] += dr[r];
          }
        }
        for (int r = 0; r < length; ++r) {
          float* o49 = out.msaFeat.data() + ((size_t)c * (size_t)length + (size_t)r) * 49;
          o49[cCodes[r]] = 1.0f;
          o49[23] = (float)std::min((double)cDels[r], 1.0);
          o49[24] = (float)deletionValue(cDels[r]);
          for (int code = 0; code < 23; ++code)
            if (prof[(size_t)r * 23 + code] != 0.0f) o49[25 + code] = (float)((double)prof[(size_t)r * 23 + code] / count);
          o49[48] = delSum[r] == 0.0f ? (float)deletionValue(0.0) : (float)deletionValue((double)delSum[r] / count);
        }
      } else {
        float share = 0.0f;
        for (int e = 0; e < members; ++e) {
          const auto& tc = tiedCentres[e];
          if (std::find(tc.begin(), tc.end(), c) == tc.end()) continue;
          const float w = (float)(1.0 / (double)tc.size());
          const uint8_t* er = encoded.data() + (size_t)pool[e] * (size_t)length;
          const float* dr = deletions.data() + (size_t)pool[e] * (size_t)length;
          share = share + w;
          for (int r = 0; r < length; ++r) {
            prof[(size_t)r * 23 + er[r]] += w;
            delSum[r] += w * dr[r];
          }
        }
        const double denom = (double)length * share + 1.0;
        for (int r = 0; r < length; ++r) {
          float* o49 = out.msaFeat.data() + ((size_t)c * (size_t)length + (size_t)r) * 49;
          const uint8_t cc = cCodes[r];
          o49[cc] = 1.0f;
          o49[23] = (float)std::min((double)cDels[r], 1.0);
          o49[24] = (float)deletionValue(cDels[r]);
          for (int code = 0; code < 23; ++code)
            if (prof[(size_t)r * 23 + code] != 0.0f || code == cc)
              o49[25 + code] = (float)(((double)length * prof[(size_t)r * 23 + code] + (code == cc ? 1 : 0)) / denom);
          const double num = (double)length * delSum[r] + cDels[r];
          o49[48] = num == 0.0 ? (float)deletionValue(0.0) : (float)deletionValue(num / denom);
        }
      }
    }
    out.msaMask.assign((size_t)centres * (size_t)length, 1.0f);
    int extraSequences = std::max(1, extras);
    out.extras = extraSequences;
    out.extraMsa.assign((size_t)extraSequences * (size_t)length, 0.0f);
    out.extraHasDeletion.assign((size_t)extraSequences * (size_t)length, 0.0f);
    out.extraDeletionValue.assign((size_t)extraSequences * (size_t)length, 0.0f);
    out.extraMsaMask.assign((size_t)extraSequences * (size_t)length, 0.0f);
    for (int e = 0; e < extras; ++e) {
      const uint8_t* er = encoded.data() + (size_t)extrasVec[e] * (size_t)length;
      const float* dr = deletions.data() + (size_t)extrasVec[e] * (size_t)length;
      for (int r = 0; r < length; ++r) {
        const size_t slot = (size_t)e * (size_t)length + (size_t)r;
        out.extraMsa[slot] = er[r];
        out.extraHasDeletion[slot] = (float)std::min((double)dr[r], 1.0);
        out.extraDeletionValue[slot] = (float)deletionValue(dr[r]);
        out.extraMsaMask[slot] = 1.0f;
      }
    }
  }
  return F;
}

template <class T>
static void requireVecBitExact(const std::vector<T>& a, const std::vector<T>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
        std::fprintf(stderr, "FAIL [%s]: bit mismatch at index %zu\n", label, i);
        std::exit(1);
      }
    }
  }
}

static void verifyExact(const std::string& a3m, const lf::Af2Options& o, const char* label) {
  lf::Af2Features got = lf::makeA3mFeatures(a3m, o);
  lf::Af2Features ref = referenceMakeA3mFeatures(a3m, o);
  require(got.length == ref.length, label);
  require(got.chainAware == ref.chainAware, label);
  requireVecBitExact(got.aatype, ref.aatype, label);
  requireVecBitExact(got.residueIndex, ref.residueIndex, label);
  requireVecBitExact(got.asymId, ref.asymId, label);
  requireVecBitExact(got.entityId, ref.entityId, label);
  requireVecBitExact(got.symId, ref.symId, label);
  requireVecBitExact(got.seqMask, ref.seqMask, label);
  require(got.passes.size() == ref.passes.size(), label);
  for (size_t k = 0; k < got.passes.size(); ++k) {
    require(got.passes[k].centres == ref.passes[k].centres, label);
    require(got.passes[k].extras == ref.passes[k].extras, label);
    requireVecBitExact(got.passes[k].msaFeat, ref.passes[k].msaFeat, label);
    requireVecBitExact(got.passes[k].msaMask, ref.passes[k].msaMask, label);
    requireVecBitExact(got.passes[k].extraMsa, ref.passes[k].extraMsa, label);
    requireVecBitExact(got.passes[k].extraHasDeletion, ref.passes[k].extraHasDeletion, label);
    requireVecBitExact(got.passes[k].extraDeletionValue, ref.passes[k].extraDeletionValue, label);
    requireVecBitExact(got.passes[k].extraMsaMask, ref.passes[k].extraMsaMask, label);
  }
}

static std::string makeRandomA3m(int L, int N, uint32_t seed, bool wrapLines, bool withBigIns, bool blockGaps, bool forceTies) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
  uint32_t x = seed ? seed : 1u;
  auto nxt = [&]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
  std::string q(L, 'A');
  for (int i = 0; i < L; ++i) q[i] = AA[nxt() % 20];
  std::string out = ">query\n";
  if (wrapLines && L > 4) {
    out += q.substr(0, L / 2) + "\n" + q.substr(L / 2) + "\n";
  } else {
    out += q + "\n";
  }
  for (int r = 1; r < N; ++r) {
    out += ">h" + std::to_string(r) + "\n";
    std::string row;
    row.reserve((size_t)L + 32);
    for (int i = 0; i < L; ++i) {
      if (forceTies) {
        // Produce many rows that differ only in a single position or are mostly gaps to trigger massive ties.
        if (i == (r % L)) row.push_back(AA[(r / std::max(1, L)) % 20]);
        else row.push_back('-');
        continue;
      }
      if (blockGaps && ((r % 3 == 0 && i >= L / 2) || (r % 3 == 1 && i < L / 2))) {
        row.push_back('-');
        continue;
      }
      uint32_t v = nxt();
      if (withBigIns && r <= 3 && i == (r % L)) {
        const int ins = (r == 1) ? 254 : (r == 2) ? 255 : 310;
        row.append((size_t)ins, 'a');
      } else if ((v & 15) == 0) {
        row.append((size_t)(1 + (v >> 4) % 3), 'b');
      }
      if (((v >> 8) & 7) == 0) row.push_back('-');
      else if (((v >> 11) & 3) == 0) row.push_back(q[i]);
      else if (((v >> 13) & 63) == 0) row.push_back('X');
      else row.push_back(AA[(v >> 19) % 20]);
    }
    if (wrapLines && row.size() > 7) {
      out += row.substr(0, row.size() / 2) + "\n" + row.substr(row.size() / 2) + "\n";
    } else {
      out += row + "\n";
    }
  }
  return out;
}

template <class Fn>
static void expectExactError(Fn&& fn, const std::string& expected, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (expected != e.what()) {
      std::fprintf(stderr, "FAIL [%s]: expected error '%s', got '%s'\n", label, expected.c_str(), e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL [%s]: expected throw '%s'\n", label, expected.c_str());
  std::exit(1);
}

}  // namespace

int main() {
  int checked = 0;

  // 1. Boundary sweep over length L (around 16, 32, 64, 256, 512) and centre counts (around 1, 64, 256).
  const int testLengths[] = {1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257, 513};
  for (int li = 0; li < (int)(sizeof(testLengths) / sizeof(testLengths[0])); ++li) {
    const int L = testLengths[li];
    const bool wrap = (li % 3 == 0);
    const bool bigIns = (li % 2 == 0);
    const std::string a3m = makeRandomA3m(L, 40, 100u + (uint32_t)li, wrap, bigIns, li % 2 == 1, false);
    for (bool multimer : {false, true}) {
      for (int maxMsa : {1, 8, 20, 40}) {
        lf::Af2Options o;
        o.recycles = 1;
        o.maxMsa = maxMsa;
        o.maxExtra = (maxMsa == 1) ? 0 : 12;
        o.maskFraction = (li == 0) ? 1.0 : (li == 1 ? 0.0 : 0.15);
        o.seed = 17.0 + li;
        o.multimerClustering = multimer;
        verifyExact(a3m, o, "length_boundary");
        ++checked;
      }
    }
  }

  // 2. Centre-count boundaries crossing 64 (scalar->AVX2 dispatch boundary) and 256 (multi-block boundary).
  {
    const std::string a3m = makeRandomA3m(73, 380, 9001u, false, true, true, false);
    for (int maxMsa : {63, 64, 65, 128, 255, 256, 257, 300}) {
      for (bool multimer : {false, true}) {
        lf::Af2Options o;
        o.recycles = 1;
        o.maxMsa = maxMsa;
        o.maxExtra = 45;
        o.seed = 1234;
        o.multimerClustering = multimer;
        o.chainAware = multimer;
        if (multimer) o.chainLengths = {30, 43};
        verifyExact(a3m, o, "centre_boundary");
        ++checked;
      }
    }
  }

  // 3. Single-row MSA (depth == 1, members == 0, extras == 0), all-gap rows, and 100%-masked centres.
  {
    lf::Af2Options o;
    o.recycles = 2;
    o.maxMsa = 512;
    o.maxExtra = 1024;
    o.seed = 0;
    for (bool multimer : {false, true}) {
      o.multimerClustering = multimer;
      verifyExact(">q\nACDEFGHIKLMNPQRSTVWY\n", o, "single_row");
      ++checked;
      std::string allGaps = ">q\nACDEFGHIKLMNPQRSTVWY\n";
      for (int r = 1; r <= 30; ++r) {
        allGaps += ">g" + std::to_string(r) + "\n";
        allGaps += std::string(20, '-') + "\n";
      }
      verifyExact(allGaps, o, "all_gap_dedup");
      ++checked;
      o.maskFraction = 1.0;
      const std::string masked = makeRandomA3m(35, 90, 4242u, false, false, false, false);
      verifyExact(masked, o, "mask_100pct");
      ++checked;
      o.maskFraction = 0.15;
    }
  }

  // 4. Dense-tie multimer triggering tieOverflow -> eqBitplanes + buildDenseBlock (both <= 64 and > 256 centres).
  {
    const std::string tieA3m = makeRandomA3m(37, 600, 7777u, false, true, false, true);
    for (int maxMsa : {60, 260}) {
      lf::Af2Options o;
      o.recycles = 1;
      o.maxMsa = maxMsa;
      o.maxExtra = 32;
      o.maskFraction = 0.2;
      o.seed = 99;
      o.multimerClustering = true;
      verifyExact(tieA3m, o, "dense_ties_multimer");
      ++checked;
    }
    // Partial/distinct dense ties (many distinct equivalence classes > 4 & > 8, plus overflow deletions >= 255)
    // to exercise both 8-wide AVX2 & 4-wide scalar cross-centre dense accumulation with packed & direct strips.
    {
      static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
      const int L = 70, N = 500;
      std::string pA3m = ">q\n" + std::string(L, 'A') + "\n";
      for (int i = 1; i < N; ++i) {
        pA3m += ">s" + std::to_string(i) + "\n";
        if (i == 7 || i == 113) pA3m += std::string(260, 'a');
        else if ((i & 3) == 0) pA3m += "ab";
        std::string s(L, '-');
        s[i % L] = AA[(i / L + 1) % 20];
        pA3m += s + "\n";
      }
      for (int maxMsa : {12, 70}) {
        lf::Af2Options o;
        o.recycles = 1;
        o.maxMsa = maxMsa;
        o.maxExtra = 32;
        o.maskFraction = 0.15;
        o.seed = 123;
        o.multimerClustering = true;
        verifyExact(pA3m, o, "dense_ties_partial_distinct");
        ++checked;
      }
    }
  }

  // 5. Large skewed cluster (keep multi-cluster case below gate, plus exact column-range split gate coverage).
  {
    const std::string skewA3m = makeRandomA3m(300, 420, 5555u, false, true, false, false);
    for (bool multimer : {false, true}) {
      lf::Af2Options o;
      o.recycles = 1;
      o.maxMsa = 5;  // cWork <= 416 * 300 = 124,800 < 262,144 (exercises unsplit medium-cluster path)
      o.maxExtra = 100;
      o.seed = 7;
      o.multimerClustering = multimer;
      verifyExact(skewA3m, o, "skewed_column_split");
      ++checked;
    }
    // Exact column-split gate: maxMsa=1 with 512 distinct rows including query -> numMembers=511 (numMembers+1=512).
    // L=511 -> cWork=261,632 (<262,144, unsplit); L=512 -> 262,144 (exact, 4 ranges 0/128/256/384);
    // L=513 -> 262,656 (above, 4 ranges 0/128/256/384 with 129-wide tail).
    // Places deletion counts 254, 255, and 310 at 0-based columns 127, 128, and L-1 (510/511/512)
    // to exercise both normal and overflow row-base offsets beyond the first split.
    auto makeColumnSplitA3m = [](int L, bool withOverflow) -> std::string {
      static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
      constexpr int N = 512;
      std::string out = ">q\n" + std::string((size_t)L, 'A') + "\n";
      for (int r = 1; r < N; ++r) {
        std::string seq((size_t)L, 'A');
        // Guarantee all 512 rows are distinct (unique base-20 encoding in columns 0..2).
        seq[0] = AA[r % 20];
        seq[1] = AA[(r / 20) % 20];
        seq[2] = AA[(r / 400) % 20];
        out += ">m" + std::to_string(r) + "\n";
        std::string row;
        row.reserve((size_t)L + 400);
        for (int c = 0; c < L; ++c) {
          if (withOverflow) {
            if (r == 1 && c == 127) row.append(254, 'a');
            else if (r == 2 && c == 128) row.append(255, 'a');
            else if (r == 3 && c == L - 1) row.append(310, 'a');
          } else {
            if (r == 1 && c == 127) row.append(254, 'a');
            else if (r == 2 && c == 128) row.append(254, 'a');
            else if (r == 3 && c == L - 1) row.append(254, 'a');
          }
          row.push_back(seq[(size_t)c]);
        }
        out += row + "\n";
      }
      return out;
    };
    for (int L : {511, 512, 513}) {
      const std::string splitA3m = makeColumnSplitA3m(L, true);
      const lf::A3m parsed = lf::parseA3m(splitA3m);
      require(parsed.depth == 512 && parsed.length == L, "column_split_dims");
      require(parsed.deletions[1][127] == 254, "column_split_del_127");
      require(parsed.deletions[2][128] == 255, "column_split_del_128");
      require(parsed.deletions[3][L - 1] == 310, "column_split_del_end");
      for (bool multimer : {false, true}) {
        lf::Af2Options o;
        o.recycles = 1;
        o.maxMsa = 1;
        o.maxExtra = 64;
        o.seed = 19;
        o.multimerClustering = multimer;
        verifyExact(splitA3m, o, "column_split_gate_ov");
        ++checked;
      }
    }
    {
      const std::string splitNoOvA3m = makeColumnSplitA3m(513, false);
      const lf::A3m parsed = lf::parseA3m(splitNoOvA3m);
      require(parsed.depth == 512 && parsed.length == 513, "column_split_no_ov_dims");
      require(parsed.deletions[1][127] == 254, "column_split_no_ov_127");
      require(parsed.deletions[2][128] == 254, "column_split_no_ov_128");
      require(parsed.deletions[3][512] == 254, "column_split_no_ov_512");
      for (bool multimer : {false, true}) {
        lf::Af2Options o;
        o.recycles = 1;
        o.maxMsa = 1;
        o.maxExtra = 64;
        o.seed = 23;
        o.multimerClustering = multimer;
        verifyExact(splitNoOvA3m, o, "column_split_gate_no_ov");
        ++checked;
      }
    }
  }

  // 6. Exact error-message parity on invalid options and malformed queries.
  {
    const std::string okA3m = ">q\nACDE\n>h1\nACDF\n";
    expectExactError([&] {
      lf::Af2Options o; o.recycles = -1;
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "AlphaFold 2 --recycles must be an integer between 0 and 1024", "err_neg_recycles");
    expectExactError([&] {
      lf::Af2Options o; o.recycles = 1025;
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "AlphaFold 2 --recycles must be an integer between 0 and 1024", "err_big_recycles");
    expectExactError([&] {
      lf::Af2Options o; o.maxMsa = 0;
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "AlphaFold 2 --max-msa must be at least 1", "err_max_msa");
    expectExactError([&] {
      lf::Af2Options o; o.maxExtra = -1;
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "AlphaFold 2 --max-extra must be at least 0", "err_max_extra");
    expectExactError([&] {
      lf::Af2Options o; o.maskFraction = 1.1;
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "AlphaFold 2 --msa-mask must be a finite number in [0, 1]", "err_mask");
    expectExactError([&] {
      lf::Af2Options o; o.seed = std::numeric_limits<double>::quiet_NaN();
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "AlphaFold 2 --seed must be finite", "err_seed");
    expectExactError([&] {
      lf::Af2Options o; o.chainLengths = {2, 0, 2};
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "chain lengths must be positive integers", "err_chain_zero");
    expectExactError([&] {
      lf::Af2Options o; o.chainLengths = {2, 3};
      (void)lf::makeA3mFeatures(okA3m, o);
    }, "chain lengths sum to 5; expected 4", "err_chain_sum");
    expectExactError([&] {
      lf::Af2Options o;
      (void)lf::makeA3mFeatures(">q\nAC-E\n", o);
    }, "the first A3M sequence must be a non-empty, ungapped query", "err_query_gap");
    expectExactError([&] {
      lf::Af2Options o;
      (void)lf::makeA3mFeatures(">q\nACDE\n>h1\nAC\n", o);
    }, "A3M row h1 has aligned length 2; expected 4", "err_row_len");
    {
      lf::Af2Options o; o.recycles = 1; o.maxMsa = 4; o.maxExtra = 4; o.seed = 3;
      verifyExact(">q\nACBEZUJO\n>h1\nACDEACXX\n", o, "ambig_query_aa");
      ++checked;
    }
  }

  // 7. AVX2 floatToIntAvx2 parity on arbitrary lengths (including non-multiple-of-8 tails).
#if LF_AF2_X86_AVX2
  if (lf::af2_detail::af2HasAvx2()) {
    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(9), size_t(31), size_t(33), size_t(1025)}) {
      std::vector<float> src(n);
      for (size_t i = 0; i < n; ++i) src[i] = (float)(i % 23);
      std::vector<int> dst(n, -999);
      lf::af2_detail::floatToIntAvx2(src.data(), dst.data(), n);
      for (size_t i = 0; i < n; ++i) {
        if (dst[i] != (int)src[i]) {
          std::fprintf(stderr, "FAIL [floatToIntAvx2] n=%zu i=%zu got=%d exp=%d\n", n, i, dst[i], (int)src[i]);
          return 1;
        }
      }
    }
  }
#endif

  std::printf("PASS: af2_bitplane_perf_parity_test (%d differential 0-ULP checks + 10 error parity checks)\n", checked);
  return 0;
}
