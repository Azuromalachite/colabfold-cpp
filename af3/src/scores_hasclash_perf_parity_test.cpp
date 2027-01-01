// Standalone 0-ULP bit-exact parity (all 4 IEEE-754 rounding modes), adversarial
// edge-case suite, and benchmark harness for af3/src/scores.cuh hasClash and
// hasClashChainPairs SIMD acceleration.
//
// Compile & run:
//   g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread -Iaf3/src af3/src/scores_hasclash_perf_parity_test.cpp -o test
//   ./test
//   ./test --ref-digest <hex>
//   ./test --bench
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__clang__) || defined(_MSC_VER)
#pragma STDC FENV_ACCESS ON
#endif

// Minimal host stubs required by af3/src/scores.cuh
struct {
  int meta(const char*) const { return 0; }
  bool flag(const char*) const { return false; }
  bool has(const char*) const { return false; }
  const int* i(const char*) const { return nullptr; }
  const float* f(const char*) const { return nullptr; }
} M;
std::string DATA_DIR;
#define LF_TLS thread_local
inline std::vector<size_t> writePdb(const std::string&, const std::vector<float>&, const float*) { return {}; }

#include "scores.cuh"

namespace {

static void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
__attribute__((optimize("fp-contract=off")))
#endif
inline bool hasClashExactOracle(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                const float* x) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  std::vector<size_t> chainTotal(chains.size(), 0);
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    size_t cnt = 0;
    for (const auto& r : chains[c].residues) {
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        const size_t sl = a.slot * 3;
        pts.push_back({ pdbRound(x[sl]), pdbRound(x[sl + 1]), pdbRound(x[sl + 2]), (int)c, a.seq });
        ++cnt;
      }
    }
    chainTotal[c] = cnt;
  }
  if (pts.empty()) return false;
  const double R2 = (double)1.1f * 1.1f;
  std::vector<size_t> chainClash(chains.size(), 0);
  for (size_t i = 0; i < pts.size(); ++i) {
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    for (size_t j = 0; j < pts.size(); ++j) {
      if (!std::isfinite(pts[j].x) || !std::isfinite(pts[j].y) || !std::isfinite(pts[j].z)) continue;
      if (pts[i].chain == pts[j].chain && std::abs((int64_t)pts[i].seq - (int64_t)pts[j].seq) <= 1) continue;
      const double ex = (double)pts[i].x - (double)pts[j].x;
      const double ey = (double)pts[i].y - (double)pts[j].y;
      const double ez = (double)pts[i].z - (double)pts[j].z;
      if ((ex * ex + ey * ey) + ez * ez <= R2) {
        const size_t cnt = ++chainClash[(size_t)pts[i].chain];
        if (cnt > 100 || (double)cnt / (double)chainTotal[(size_t)pts[i].chain] > 0.5) return true;
        break;
      }
    }
  }
  return false;
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
__attribute__((optimize("fp-contract=off")))
#endif
inline bool hasClashChainPairsExactOracle(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                          const float* x, bool inclusive = false, int rf3Samples = 0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  struct P { float x, y, z; int chain; };
  std::vector<P> pts;
  std::vector<size_t> sizes;
  for (const auto& c : chains) {
    if (!c.polymer) continue;
    const int ci = (int)sizes.size();
    size_t k = 0;
    for (const auto& r : c.residues) {
      for (size_t i : r.atoms) {
        const size_t sl = atoms[i].slot * 3;
        pts.push_back({ pdbRound(x[sl]), pdbRound(x[sl + 1]), pdbRound(x[sl + 2]), ci });
        ++k;
      }
    }
    sizes.push_back(k);
  }
  const int nc = (int)sizes.size();
  if (nc < 2) return false;
  std::vector<uint64_t> close((size_t)nc * nc, 0);
  const double R2 = 1.1 * 1.1;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    for (size_t j = 0; j < pts.size(); ++j) {
      if (pts[j].chain <= pts[i].chain) continue;
      if (!std::isfinite(pts[j].x) || !std::isfinite(pts[j].y) || !std::isfinite(pts[j].z)) continue;
      const double ex = (double)pts[i].x - (double)pts[j].x;
      const double ey = (double)pts[i].y - (double)pts[j].y;
      const double ez = (double)pts[i].z - (double)pts[j].z;
      if ((ex * ex + ey * ey) + ez * ez < R2) {
        const uint64_t c = ++close[(size_t)pts[i].chain * nc + pts[j].chain];
        if (rf3Samples > 0) {
          if (c > 100 || (double)c / (rf3Samples + 1e-6) > 0.5) return true;
        } else {
          const double ratio = (double)c / (double)std::min(sizes[pts[i].chain], sizes[pts[j].chain]);
          if (inclusive ? (c >= 100 || ratio >= 0.5) : (c > 100 || ratio > 0.5)) return true;
        }
      }
    }
  }
  return false;
}

void makeComplex(int nChains, int nAtomsTarget, bool addClash, int seed,
                 std::vector<ScoreAtom>& atoms, std::vector<float>& coords) {
  static const char* AA3[] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                              "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  static const char* ANAME[] = {"N","CA","C","O","CB","CG","CD","CE"};
  static const char* AELEM[] = {"N","C","C","O","C","C","C","C"};
  atoms.clear();
  coords.clear();
  const int resPerChain = std::max(1, nAtomsTarget / (nChains * 8));
  const int totalRes = nChains * resPerChain;
  const int side = (int)std::ceil(std::cbrt((double)totalRes));
  const float pitch = 4.8f;
  const float loc[8][3] = {
    {0.0f, 0.0f, 0.0f}, {1.4f, 0.0f, 0.0f}, {2.8f, 0.0f, 0.0f}, {2.8f, 1.4f, 0.0f},
    {1.4f, 1.4f, 0.0f}, {1.4f, 2.8f, 0.0f}, {0.0f, 1.4f, 1.4f}, {1.4f, 1.4f, 1.4f}
  };
  std::mt19937 rng((uint32_t)seed);
  std::uniform_real_distribution<float> jit(-0.15f, 0.15f);
  int resIdx = 0;
  for (int c = 0; c < nChains; ++c) {
    std::string ch(1, (char)('A' + (c % 26)));
    for (int r = 1; r <= resPerChain; ++r) {
      const int gx = resIdx % side;
      const int gy = (resIdx / side) % side;
      const int gz = resIdx / (side * side);
      ++resIdx;
      const float bx = gx * pitch, by = gy * pitch, bz = gz * pitch;
      const char* res = AA3[(r + c * 7 + seed) % 20];
      for (int a = 0; a < 8; ++a) {
        ScoreAtom sa;
        sa.slot = atoms.size();
        sa.chain = ch; sa.res = res; sa.comp = res;
        sa.name = ANAME[a]; sa.element = AELEM[a];
        sa.seq = r; sa.icode = ' '; sa.het = false; sa.molecule = 1;
        atoms.push_back(std::move(sa));
        coords.push_back(bx + loc[a][0] + jit(rng));
        coords.push_back(by + loc[a][1] + jit(rng));
        coords.push_back(bz + loc[a][2] + jit(rng));
      }
    }
  }
  if (addClash && atoms.size() >= 250) {
    const size_t c1Start = (size_t)resPerChain * 8;
    for (size_t k = 0; k < 110 && c1Start + k < atoms.size(); ++k) {
      const size_t dst = atoms.size() - 1 - k;
      const size_t src = k;
      coords[dst * 3 + 0] = coords[src * 3 + 0] + 0.5f;
      coords[dst * 3 + 1] = coords[src * 3 + 1];
      coords[dst * 3 + 2] = coords[src * 3 + 2];
    }
  }
}

void evalAndCheckCase(const std::vector<ScoreAtom>& atoms, const std::vector<float>& coords,
                      bool runOracle, const char* label, uint64_t& digest, size_t& diffs) {
  const auto chains = scoreChains(atoms);
  const bool hc = hasClash(atoms, chains, coords.data());
  const bool hcp = hasClashChainPairs(atoms, chains, coords.data(), false, 0);
  const bool hcpInc = hasClashChainPairs(atoms, chains, coords.data(), true, 0);
  const bool hcpRf1 = hasClashChainPairs(atoms, chains, coords.data(), false, 1);
  const bool hcpRf5 = hasClashChainPairs(atoms, chains, coords.data(), false, 5);
  const bool hcpRf200 = hasClashChainPairs(atoms, chains, coords.data(), false, 200);

  uint64_t bits = ((uint64_t)hc) | ((uint64_t)hcp << 1) | ((uint64_t)hcpInc << 2) |
                  ((uint64_t)hcpRf1 << 3) | ((uint64_t)hcpRf5 << 4) | ((uint64_t)hcpRf200 << 5);
  digest = fnvMix(digest, bits);

  if (runOracle) {
    const bool oHc = hasClashExactOracle(atoms, chains, coords.data());
    const bool oHcp = hasClashChainPairsExactOracle(atoms, chains, coords.data(), false, 0);
    const bool oHcpInc = hasClashChainPairsExactOracle(atoms, chains, coords.data(), true, 0);
    const bool oHcpRf1 = hasClashChainPairsExactOracle(atoms, chains, coords.data(), false, 1);
    const bool oHcpRf5 = hasClashChainPairsExactOracle(atoms, chains, coords.data(), false, 5);
    const bool oHcpRf200 = hasClashChainPairsExactOracle(atoms, chains, coords.data(), false, 200);
    if (hc != oHc || hcp != oHcp || hcpInc != oHcpInc ||
        hcpRf1 != oHcpRf1 || hcpRf5 != oHcpRf5 || hcpRf200 != oHcpRf200) {
      std::fprintf(stderr, "ORACLE DIFF [%s]: hc=%d/%d hcp=%d/%d inc=%d/%d rf1=%d/%d rf5=%d/%d rf200=%d/%d\n",
                   label, (int)hc, (int)oHc, (int)hcp, (int)oHcp, (int)hcpInc, (int)oHcpInc,
                   (int)hcpRf1, (int)oHcpRf1, (int)hcpRf5, (int)oHcpRf5, (int)hcpRf200, (int)oHcpRf200);
      ++diffs;
    }
  }
}

#ifdef LF_SCORES_HASCLASH_SIMD
void testInternalSimdHelpers(int modeIdx, size_t& diffs) {
  bool hasAvx2 = false, hasAvx512F = false;
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  hasAvx2 = scores_detail::scoresHasAvx2();
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  hasAvx512F = scores_detail::scoresHasAvx512F() && hasAvx2;
#endif
  (void)hasAvx2;
  (void)hasAvx512F;
  std::mt19937 rng(0xC1A54u + (uint32_t)modeIdx * 7919u);
  std::uniform_real_distribution<float> coordDist(-50.0f, 50.0f);
  std::uniform_int_distribution<int> chDist(0, 4);
  std::uniform_int_distribution<int> seqDist(1, 20);

  // 1. pdbRoundArray parity across lengths 0..64 including specials
  const float specials[] = {
    0.0f, -0.0f, 1e-40f, -1e-40f, 0.0005f, -0.0005f, 0.0015f, -0.0015f, 1.099f, 1.100f, 1.101f,
    2.2f, -2.2f, 999999.9995f, 1e6f, -1e6f, 1000001.25f, 8388608.0f, 1e12f, 1e30f, 1e38f,
    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
    std::numeric_limits<float>::quiet_NaN()
  };
  for (int len = 0; len <= 64; ++len) {
    std::vector<float> src((size_t)len);
    for (int i = 0; i < len; ++i) {
      src[(size_t)i] = (i % 3 == 0) ? specials[(i + modeIdx) % (sizeof(specials) / sizeof(specials[0]))]
                                    : coordDist(rng);
    }
    std::vector<float> ref = src;
    scores_detail::pdbRoundArrayScalar(ref.data(), len);
    auto eqBits = [&](const std::vector<float>& got) {
      for (int i = 0; i < len; ++i) {
        if (std::isnan(ref[(size_t)i]) && std::isnan(got[(size_t)i])) continue;
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &ref[(size_t)i], 4);
        std::memcpy(&b, &got[(size_t)i], 4);
        if (a != b) ++diffs;
      }
    };
    (void)eqBits;
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
    if (hasAvx2) {
      std::vector<float> g2 = src;
      scores_detail::pdbRoundArrayAvx2(g2.data(), len);
      eqBits(g2);
    }
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
    if (hasAvx512F) {
      std::vector<float> g5 = src;
      scores_detail::pdbRoundArrayAvx512(g5.data(), len);
      eqBits(g5);
    }
#endif
  }

  // 2. gridFloorCoords parity across lengths 0..64 including 2.2 boundaries, outliers, NaN/Inf
  for (int len = 0; len <= 64; ++len) {
    std::vector<float> px((size_t)len), py((size_t)len), pz((size_t)len);
    for (int i = 0; i < len; ++i) {
      if (i % 11 == 0) {
        px[(size_t)i] = 2.2f * (float)((i % 5) - 2);
        py[(size_t)i] = std::nextafter(2.2f, 0.0f);
        pz[(size_t)i] = std::nextafter(-2.2f, -10.0f);
      } else if (i % 17 == 1) {
        px[(size_t)i] = 1e13f; py[(size_t)i] = 0.0f; pz[(size_t)i] = 0.0f;
      } else if (i % 19 == 2) {
        px[(size_t)i] = std::numeric_limits<float>::quiet_NaN(); py[(size_t)i] = 0.0f; pz[(size_t)i] = 0.0f;
      } else if (i % 23 == 3) {
        px[(size_t)i] = 5e10f; py[(size_t)i] = -5e10f; pz[(size_t)i] = 2.2f;
      } else {
        px[(size_t)i] = coordDist(rng); py[(size_t)i] = coordDist(rng); pz[(size_t)i] = coordDist(rng);
      }
    }
    std::vector<int64_t> cx0((size_t)len, 0), cy0((size_t)len, 0), cz0((size_t)len, 0);
    std::vector<uint8_t> ig0((size_t)len, 0);
    std::vector<int> out0;
    int64_t minX0 = INT64_MAX, maxX0 = INT64_MIN, minY0 = minX0, maxY0 = maxX0, minZ0 = minX0, maxZ0 = maxX0;
    const int ng0 = scores_detail::gridFloorCoordsScalar(px.data(), py.data(), pz.data(), len, 2.2,
                                                         cx0.data(), cy0.data(), cz0.data(), ig0.data(), out0,
                                                         minX0, maxX0, minY0, maxY0, minZ0, maxZ0);
    (void)ng0;
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
    if (hasAvx2) {
      std::vector<int64_t> cx2((size_t)len, 0), cy2((size_t)len, 0), cz2((size_t)len, 0);
      std::vector<uint8_t> ig2((size_t)len, 0);
      std::vector<int> out2;
      int64_t minX2 = INT64_MAX, maxX2 = INT64_MIN, minY2 = minX2, maxY2 = maxX2, minZ2 = minX2, maxZ2 = maxX2;
      const int ng2 = scores_detail::gridFloorCoordsAvx2(px.data(), py.data(), pz.data(), len, 2.2,
                                                         cx2.data(), cy2.data(), cz2.data(), ig2.data(), out2,
                                                         minX2, maxX2, minY2, maxY2, minZ2, maxZ2);
      if (ng0 != ng2 || ig0 != ig2 || out0 != out2 || cx0 != cx2 || cy0 != cy2 || cz0 != cz2 ||
          minX0 != minX2 || maxX0 != maxX2 || minY0 != minY2 || maxY0 != maxY2 || minZ0 != minZ2 || maxZ0 != maxZ2)
        ++diffs;
    }
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
    if (hasAvx512F) {
      std::vector<int64_t> cx5((size_t)len, 0), cy5((size_t)len, 0), cz5((size_t)len, 0);
      std::vector<uint8_t> ig5((size_t)len, 0);
      std::vector<int> out5;
      int64_t minX5 = INT64_MAX, maxX5 = INT64_MIN, minY5 = minX5, maxY5 = maxX5, minZ5 = minX5, maxZ5 = maxX5;
      const int ng5 = scores_detail::gridFloorCoordsAvx512(px.data(), py.data(), pz.data(), len, 2.2,
                                                           cx5.data(), cy5.data(), cz5.data(), ig5.data(), out5,
                                                           minX5, maxX5, minY5, maxY5, minZ5, maxZ5);
      if (ng0 != ng5 || ig0 != ig5 || out0 != out5 || cx0 != cx5 || cy0 != cy5 || cz0 != cz5 ||
          minX0 != minX5 || maxX0 != maxX5 || minY0 != minY5 || maxY0 != maxY5 || minZ0 != minZ5 || maxZ0 != maxZ5)
        ++diffs;
    }
#endif
  }

  // 3. hasClashSlab and hasClashChainPairsSlab parity across lengths 0..64 (BOTH exact unpadded & padded!)
  const double R2hc = (double)1.1f * 1.1f;
  const double R2cp = 1.1 * 1.1;
  std::uniform_real_distribution<float> localDist(-2.0f, 2.0f);
  for (int padded : {0, 8}) {
    for (int len = 0; len <= 64; ++len) {
      const int cap = len + padded;
      std::vector<float> ox((size_t)cap, 0.f), oy((size_t)cap, 0.f), oz((size_t)cap, 0.f);
      std::vector<int> och((size_t)cap, 0), osq((size_t)cap, 0);
      for (int i = 0; i < len; ++i) {
        if (i == len - 1) {
          ox[(size_t)i] = (len % 3 == 0) ? 1.1f : (len % 3 == 1) ? 1.099f : 1.101f;
          oy[(size_t)i] = 0.0f;
          oz[(size_t)i] = 0.0f;
        } else {
          ox[(size_t)i] = localDist(rng);
          oy[(size_t)i] = localDist(rng);
          oz[(size_t)i] = localDist(rng);
        }
        och[(size_t)i] = chDist(rng);
        osq[(size_t)i] = seqDist(rng);
      }
      const double ax = 0.0, ay = 0.0, az = 0.0;
      const int ach = 1, asq = 10;
      const bool refHc = scores_detail::hasClashSlabScalar(ox.data(), oy.data(), oz.data(),
                                                           och.data(), osq.data(), 0, len,
                                                           ax, ay, az, ach, asq, R2hc);
      const int nc = 5;
      const std::vector<size_t> sizes = {200, 200, 200, 200, 200};
      std::vector<uint64_t> cl0((size_t)nc * nc, 0);
      const bool refCp = scores_detail::hasClashChainPairsSlabScalar(ox.data(), oy.data(), oz.data(),
                                                                     och.data(), 0, len,
                                                                     ax, ay, az, ach, R2cp,
                                                                     cl0.data(), nc, sizes.data(), false, 0);
      (void)refHc;
      (void)refCp;
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
      if (hasAvx2) {
        const bool g2 = scores_detail::hasClashSlabAvx2(ox.data(), oy.data(), oz.data(),
                                                        och.data(), osq.data(), 0, len, cap,
                                                        ax, ay, az, ach, asq, R2hc, true);
        if (g2 != refHc) ++diffs;
        std::vector<uint64_t> cl2((size_t)nc * nc, 0);
        const bool cp2 = scores_detail::hasClashChainPairsSlabAvx2(ox.data(), oy.data(), oz.data(),
                                                                   och.data(), 0, len, cap,
                                                                   ax, ay, az, ach, R2cp,
                                                                   cl2.data(), nc, sizes.data(), false, 0);
        if (cp2 != refCp || cl2 != cl0) ++diffs;
      }
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
      if (hasAvx512F) {
        const bool g5 = scores_detail::hasClashSlabAvx512(ox.data(), oy.data(), oz.data(),
                                                          och.data(), osq.data(), 0, len, cap,
                                                          ax, ay, az, ach, asq, R2hc, true);
        if (g5 != refHc) ++diffs;
        std::vector<uint64_t> cl5((size_t)nc * nc, 0);
        const bool cp5 = scores_detail::hasClashChainPairsSlabAvx512(ox.data(), oy.data(), oz.data(),
                                                                     och.data(), 0, len, cap,
                                                                     ax, ay, az, ach, R2cp,
                                                                     cl5.data(), nc, sizes.data(), false, 0);
        if (cp5 != refCp || cl5 != cl0) ++diffs;
      }
#endif
    }
  }
}
#endif

double runSingleBench(int nAtoms, bool addClash, bool chainPairs, int reps) {
  std::vector<ScoreAtom> atoms;
  std::vector<float> coords;
  makeComplex(4, nAtoms, addClash, 42, atoms, coords);
  const auto chains = scoreChains(atoms);
  volatile int sink = 0;
  for (int w = 0; w < 2; ++w) {
    sink += chainPairs ? (int)hasClashChainPairs(atoms, chains, coords.data())
                       : (int)hasClash(atoms, chains, coords.data());
  }
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) {
    sink += chainPairs ? (int)hasClashChainPairs(atoms, chains, coords.data())
                       : (int)hasClash(atoms, chains, coords.data());
  }
  auto t1 = std::chrono::steady_clock::now();
  (void)sink;
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)reps;
}

}  // namespace

int main(int argc, char** argv) {
  std::string refDigestHex;
  bool doBench = false;
  bool singleBench = false;
  int sbN = 0, sbClash = 0, sbPairs = 0, sbReps = 10;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigestHex = argv[++i];
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
    } else if (std::strcmp(argv[i], "--bench-one") == 0 && i + 4 < argc) {
      singleBench = true;
      sbN = std::atoi(argv[++i]);
      sbClash = std::atoi(argv[++i]);
      sbPairs = std::atoi(argv[++i]);
      sbReps = std::atoi(argv[++i]);
    }
  }

  if (singleBench) {
    const double ms = runSingleBench(sbN, sbClash != 0, sbPairs != 0, sbReps);
    std::printf("%.6f\n", ms);
    return 0;
  }

  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"TONEAREST", "UPWARD", "DOWNWARD", "TOWARDZERO"};
  uint64_t digest = 14695981039346656037ULL;
  size_t diffs = 0;

  for (int mi = 0; mi < 4; ++mi) {
    require(std::fesetround(modes[mi]) == 0, "fesetround failed");

#ifdef LF_SCORES_HASCLASH_SIMD
    testInternalSimdHelpers(mi, diffs);
#endif

    // 1. Empty, ligand-only, single-atom
    evalAndCheckCase({}, {}, true, "empty", digest, diffs);
    {
      ScoreAtom lig{0, "L", "ATP", "C1", "C", "ATP", 1, ' ', true, 4};
      evalAndCheckCase({lig}, {1.f, 2.f, 3.f}, true, "ligand-only", digest, diffs);
      ScoreAtom one{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1};
      evalAndCheckCase({one}, {0.f, 0.f, 0.f}, true, "single-atom", digest, diffs);
    }

    // 2. Exact 1.1 A & 2.2 A cell-boundary thresholds (axis-aligned & 3D diagonal)
    for (float base : {-4.4f, -2.2f, 0.0f, 2.199f, 2.2f, 2.201f, 4.4f}) {
      for (float dist : {1.099f, 1.100f, 1.101f}) {
        std::vector<ScoreAtom> atoms = {
          {0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1},
          {1, "B", "ALA", "CA", "C", "ALA", 1, ' ', false, 1},
        };
        std::vector<float> coords = {base, base, base, base + dist, base, base};
        evalAndCheckCase(atoms, coords, true, "boundary-1.1-2.2", digest, diffs);
      }
      // 3D diagonal (0.6, 0.6, 0.7) -> 0.36 + 0.36 + 0.49 = 1.21 exact!
      for (float dz : {0.699f, 0.700f, 0.701f}) {
        std::vector<ScoreAtom> atoms = {
          {0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1},
          {1, "B", "ALA", "CA", "C", "ALA", 1, ' ', false, 1},
        };
        std::vector<float> coords = {base, base, base, base + 0.6f, base + 0.6f, base + dz};
        evalAndCheckCase(atoms, coords, true, "boundary-3d-diag", digest, diffs);
      }
    }

    // 3. Extreme osq (INT_MIN / INT_MAX wraparound guard)
    {
      // INT_MIN vs INT_MAX on same chain at 0.5 A -> MUST clash!
      std::vector<ScoreAtom> atoms = {
        {0, "A", "ALA", "CA", "C", "ALA", INT_MIN, ' ', false, 1},
        {1, "A", "ALA", "CB", "C", "ALA", INT_MAX, ' ', false, 1},
      };
      std::vector<float> coords = {0.f, 0.f, 0.f, 0.5f, 0.f, 0.f};
      evalAndCheckCase(atoms, coords, true, "seq-intmin-intmax-clash", digest, diffs);
      require(hasClash(atoms, scoreChains(atoms), coords.data()), "INT_MIN vs INT_MAX must clash");

      // INT_MIN vs INT_MIN+1 on same chain at 0.5 A -> MUST NOT clash!
      atoms[1].seq = INT_MIN + 1;
      evalAndCheckCase(atoms, coords, true, "seq-intmin-adj-noclash", digest, diffs);
      require(!hasClash(atoms, scoreChains(atoms), coords.data()), "INT_MIN vs INT_MIN+1 must not clash");

      // INT_MAX vs INT_MAX-1 on same chain at 0.5 A -> MUST NOT clash!
      atoms[0].seq = INT_MAX;
      atoms[1].seq = INT_MAX - 1;
      evalAndCheckCase(atoms, coords, true, "seq-intmax-adj-noclash", digest, diffs);
      require(!hasClash(atoms, scoreChains(atoms), coords.data()), "INT_MAX vs INT_MAX-1 must not clash");

      // INT_MIN vs INT_MIN+2 -> MUST clash!
      atoms[0].seq = INT_MIN;
      atoms[1].seq = INT_MIN + 2;
      evalAndCheckCase(atoms, coords, true, "seq-intmin-plus2-clash", digest, diffs);
      require(hasClash(atoms, scoreChains(atoms), coords.data()), "INT_MIN vs INT_MIN+2 must clash");
    }

    // 4. NaN, +/-Inf, extreme finite outliers (|coord| > 1e12, 1e36/1e38), and sparse hash fallback
    {
      std::vector<ScoreAtom> atoms;
      std::vector<float> coords;
      makeComplex(3, 192, false, 77 + mi, atoms, coords);
      coords[0] = std::numeric_limits<float>::quiet_NaN();
      coords[3] = std::numeric_limits<float>::infinity();
      coords[6] = -std::numeric_limits<float>::infinity();
      coords[9] = 1e13f; coords[10] = 1e13f; coords[11] = 1e13f;
      coords[12] = 1e13f + 0.5f; coords[13] = 1e13f; coords[14] = 1e13f;
      coords[15] = 1e36f; coords[18] = 1e38f;
      evalAndCheckCase(atoms, coords, true, "nan-inf-outliers", digest, diffs);

      // Sparse hash fallback (huge bbox > 131072 cells)
      makeComplex(3, 192, false, 99 + mi, atoms, coords);
      coords[0] = 50000.f; coords[1] = -40000.f; coords[2] = 30000.f;
      evalAndCheckCase(atoms, coords, true, "sparse-hash", digest, diffs);
    }

    // 5. Dense multi-chain threshold tests (99, 100, 101 clashing pairs across chains)
    for (int nClose : {99, 100, 101}) {
      std::vector<ScoreAtom> atoms;
      std::vector<float> coords;
      makeComplex(2, 600, false, 123 + nClose, atoms, coords);
      const size_t half = atoms.size() / 2;
      for (int k = 0; k < nClose; ++k) {
        coords[(half + (size_t)k) * 3 + 0] = coords[(size_t)k * 3 + 0] + 0.5f;
        coords[(half + (size_t)k) * 3 + 1] = coords[(size_t)k * 3 + 1];
        coords[(half + (size_t)k) * 3 + 2] = coords[(size_t)k * 3 + 2];
      }
      evalAndCheckCase(atoms, coords, true, "threshold-99-100-101", digest, diffs);
    }

    // 6. Realistic multi-chain complexes at N = 4000, 10000, 20000 (both clean and clashing!)
    for (int nAtoms : {4000, 10000, 20000}) {
      for (int cl : {0, 1}) {
        std::vector<ScoreAtom> atoms;
        std::vector<float> coords;
        makeComplex(4, nAtoms, cl != 0, 42 + mi, atoms, coords);
        evalAndCheckCase(atoms, coords, false, "large-complex", digest, diffs);
      }
    }

    if (diffs != 0) {
      std::fprintf(stderr, "FAIL: rounding mode %s had %zu diffs\n", modeNames[mi], diffs);
      return 1;
    }
  }
  require(std::fesetround(FE_TONEAREST) == 0, "restore FE_TONEAREST failed");

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof hexBuf, "%016llx", (unsigned long long)digest);
  std::printf("PARITY DIFFS=%zu DIGEST=%s (all 4 rounding modes)\n", diffs, hexBuf);
  if (!refDigestHex.empty() && refDigestHex != hexBuf) {
    std::fprintf(stderr, "FAIL: digest mismatch expected=%s got=%s\n", refDigestHex.c_str(), hexBuf);
    return 1;
  }

  if (doBench) {
    for (int nAtoms : {4000, 10000, 20000}) {
      for (int cl : {0, 1}) {
        const int reps = (nAtoms >= 20000) ? 10 : 20;
        const double hcMs = runSingleBench(nAtoms, cl != 0, false, reps);
        const double cpMs = runSingleBench(nAtoms, cl != 0, true, reps);
        std::printf("BENCH N=%-5d %-5s hasClash=%.3f ms  hasClashChainPairs=%.3f ms\n",
                    nAtoms, cl ? "clash" : "clean", hcMs, cpMs);
      }
    }
  }
  return 0;
}
