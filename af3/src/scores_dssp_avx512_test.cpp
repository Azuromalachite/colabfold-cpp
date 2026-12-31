// Pure-CPU 0-ULP parity (all 4 IEEE-754 rounding modes) and warm ABBA benchmark
// for af3/src/scores.cuh runtime AVX-512F DSSP paths (gatherDsspSliceAvx512 + countFreeDotsAvx512).
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

bool candsEqual(const std::vector<scores_detail::DsspCand>& a,
                const std::vector<scores_detail::DsspCand>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(scores_detail::DsspCand)) != 0) return false;
  }
  return true;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size();
  return (m & 1) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
  }

  bool hasAvx2 = false, hasAvx512F = false;
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  hasAvx2 = scores_detail::scoresHasAvx2();
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  hasAvx512F = scores_detail::scoresHasAvx512F();
#endif
  std::printf("Active comparisons: AVX2=%d AVX512F=%d\n", (int)hasAvx2, (int)hasAvx512F);
  const int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"TONEAREST", "DOWNWARD", "UPWARD", "TOWARDZERO"};
  const float radii[5] = {1.65f + 1.4f, 1.87f + 1.4f, 1.76f + 1.4f, 1.4f + 1.4f, 1.8f + 1.4f};

  size_t totalDiffs = 0;
  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "Cannot set rounding mode %s\n", modeNames[mi]);
      return 1;
    }
    std::mt19937 rng(0x51C0DEu + (uint32_t)mi * 1337u);
    std::uniform_real_distribution<float> posDist(-6.0f, 6.0f);
    std::uniform_int_distribution<int> radDist(0, 4);

    // 1. Gather parity across slice sizes 0..64
    for (int len = 0; len <= 64; ++len) {
      std::vector<float> ox(len), oy(len), oz(len), orw(len), orw2(len);
      for (int i = 0; i < len; ++i) {
        ox[i] = posDist(rng);
        oy[i] = posDist(rng);
        oz[i] = posDist(rng);
        const float r = radii[radDist(rng)];
        orw[i] = r;
        orw2[i] = r * r;
      }
      const float ax = 0.25f, ay = -0.5f, az = 0.125f, arw = radii[1];
      std::vector<scores_detail::DsspCand> nSc, fSc;
      scores_detail::gatherDsspSliceScalar(ox.data(), oy.data(), oz.data(), orw.data(), orw2.data(),
                                           0, len, ax, ay, az, arw, nSc, fSc);
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
      if (hasAvx2) {
        std::vector<scores_detail::DsspCand> n2, f2;
        scores_detail::gatherDsspSliceAvx2(ox.data(), oy.data(), oz.data(), orw.data(), orw2.data(),
                                           0, len, ax, ay, az, arw, n2, f2);
        if (!candsEqual(nSc, n2) || !candsEqual(fSc, f2)) ++totalDiffs;
      }
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
      if (hasAvx512F) {
        std::vector<scores_detail::DsspCand> n5, f5;
        scores_detail::gatherDsspSliceAvx512(ox.data(), oy.data(), oz.data(), orw.data(), orw2.data(),
                                             0, len, ax, ay, az, arw, n5, f5);
        if (!candsEqual(nSc, n5) || !candsEqual(fSc, f5)) ++totalDiffs;
      }
#endif
    }

    // 2. countFreeDots parity across 500 synthetic neighborhood trials (surface, partial, buried)
    for (int tr = 0; tr < 500; ++tr) {
      const int radIdx = tr % 5;
      const int nCands = (tr % 4 == 0) ? 0 : (1 + (tr % 48));
      std::vector<scores_detail::DsspCand> cands;
      cands.reserve((size_t)nCands);
      for (int c = 0; c < nCands; ++c) {
        const float x = posDist(rng) * 0.7f;
        const float y = posDist(rng) * 0.7f;
        const float z = posDist(rng) * 0.7f;
        const float r = radii[radDist(rng)];
        const float d2 = x * x + y * y + z * z;
        cands.push_back({x, y, z, r, r * r, d2});
      }
      const int ref = scores_detail::countFreeDotsScalar(radIdx, cands.data(), (int)cands.size());
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
      if (hasAvx2) {
        const int a2 = scores_detail::countFreeDotsAvx2(radIdx, cands.data(), (int)cands.size());
        if (a2 != ref) ++totalDiffs;
      }
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
      if (hasAvx512F) {
        const int a5 = scores_detail::countFreeDotsAvx512(radIdx, cands.data(), (int)cands.size());
        if (a5 != ref) ++totalDiffs;
      }
#endif
    }
    if (totalDiffs != 0) {
      std::fprintf(stderr, "FAIL: mode %s had %zu diffs\n", modeNames[mi], totalDiffs);
      return 1;
    }
  }
  if (std::fesetround(FE_TONEAREST) != 0) return 1;
  if (!hasAvx2 && !hasAvx512F) {
    std::printf("Scalar smoke only. Skipping SIMD parity and timing.\n");
    return 0;
  }
  std::printf("PARITY DIFFS=%zu (all 4 rounding modes)\n", totalDiffs);

  if (doBench && !(hasAvx2 && hasAvx512F)) {
    std::printf("Skipping ABBA timing. It requires both AVX2 and AVX-512F.\n");
    return 0;
  }
  if (doBench) {
    // Build realistic packed protein-like sphere of 4000 atoms (500 residues x 8 heavy atoms)
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const int nAtoms = 4000;
    std::vector<float> ax(nAtoms), ay(nAtoms), az(nAtoms), arw(nAtoms), arw2(nAtoms);
    std::vector<uint8_t> arad(nAtoms);
    for (int i = 0; i < nAtoms; ++i) {
      // Globular ball of radius ~22 A (~8 atoms/residue)
      float x, y, z;
      do { x = u(rng); y = u(rng); z = u(rng); } while (x * x + y * y + z * z > 1.0f);
      ax[i] = x * 22.0f; ay[i] = y * 22.0f; az[i] = z * 22.0f;
      arad[i] = (uint8_t)(i % 5);
      arw[i] = radii[arad[i]];
      arw2[i] = arw[i] * arw[i];
    }
    // Pre-gather neighbor lists per atom (matching dsspAccessibility workload)
    std::vector<std::vector<scores_detail::DsspCand>> lists(nAtoms);
    for (int i = 0; i < nAtoms; ++i) {
      std::vector<scores_detail::DsspCand> nearC, farC;
      scores_detail::gatherDsspSliceScalar(ax.data(), ay.data(), az.data(), arw.data(), arw2.data(),
                                           0, nAtoms, ax[i], ay[i], az[i], arw[i], nearC, farC);
      std::sort(nearC.begin(), nearC.end(), [](const auto& a, const auto& b) { return a.d2 < b.d2; });
      nearC.insert(nearC.end(), farC.begin(), farC.end());
      lists[i] = std::move(nearC);
    }

    auto benchDots = [&](int mode) -> double {
      volatile int sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      int sum = 0;
      for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < nAtoms; ++i) {
          if (mode == 0) sum += scores_detail::countFreeDotsScalar(arad[i], lists[i].data(), (int)lists[i].size());
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
          else if (mode == 1) sum += scores_detail::countFreeDotsAvx2(arad[i], lists[i].data(), (int)lists[i].size());
#endif
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
          else if (mode == 2) sum += scores_detail::countFreeDotsAvx512(arad[i], lists[i].data(), (int)lists[i].size());
#endif
        }
      }
      auto t1 = std::chrono::steady_clock::now();
      sink = sum;
      (void)sink;
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (int w = 0; w < 2; ++w) { (void)benchDots(1); (void)benchDots(2); }
    std::vector<double> avx2Ms, avx512Ms, scalarMs;
    for (int r = 0; r < 9; ++r) {
      avx2Ms.push_back(benchDots(1));
      avx512Ms.push_back(benchDots(2));
      avx512Ms.push_back(benchDots(2));
      avx2Ms.push_back(benchDots(1));
    }
    for (int r = 0; r < 3; ++r) scalarMs.push_back(benchDots(0));
    const double mSc = median(scalarMs), m2 = median(avx2Ms), m5 = median(avx512Ms);
    std::printf("ABBA countFreeDots (4000 atoms x 3): scalar=%.3f ms  avx2=%.3f ms  avx512=%.3f ms  vs_avx2=%.2fx  vs_scalar=%.2fx\n",
                mSc, m2, m5, m2 / m5, mSc / m5);
  }
  return 0;
}
