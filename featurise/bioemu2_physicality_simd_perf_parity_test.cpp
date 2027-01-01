// Standalone 0-ULP bit-exact parity (across all 4 IEEE-754 rounding modes) and
// warm benchmark driver for featurise/bioemu2_physicality.h (13-neighbor half-shell
// cell-list SoA SIMD pair screening).
//
// Compiles cleanly against both unpatched base and patched headers:
//   g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Ifeaturise
//       featurise/bioemu2_physicality_simd_perf_parity_test.cpp -o /tmp/b2p_simd_test
//   /tmp/b2p_simd_test                      # 4-rounding-mode + edge-case parity
//   /tmp/b2p_simd_test --ref-digest 0x...   # assert exact cross-build digest match
//   /tmp/b2p_simd_test --tier avx2          # cap SIMD tier (auto|avx2|scalar)
//   /tmp/b2p_simd_test --bench              # print warm geometry() timings + tier
#include "bioemu2_physicality.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace be = lf::bioemu2;
namespace ph = be::physicality;

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void fnvMix(uint64_t& h, const void* p, size_t n) noexcept {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

template <class T>
void fnvVal(uint64_t& h, const T& v) noexcept {
  fnvMix(h, &v, sizeof(T));
}

void fnvStr(uint64_t& h, const std::string& s) noexcept {
  const size_t n = s.size();
  fnvVal(h, n);
  if (n) fnvMix(h, s.data(), n);
}

void fnvStats(uint64_t& h, const ph::Stats& st) noexcept {
  fnvVal(h, st.size());
  for (const auto& [k, v] : st) {
    fnvStr(h, k);
    const int64_t vi = static_cast<int64_t>(v);
    fnvVal(h, vi);
  }
}

std::string makeSeq(int n, int seed) {
  static constexpr const char* kAA = "ACDEFGHIKLMNPQRSTVWY";
  std::string s;
  s.reserve(static_cast<size_t>(n));
  uint32_t x = static_cast<uint32_t>(seed * 2654435761u + 12345u);
  for (int i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    s.push_back(kAA[(x >> 24) % 20]);
  }
  return s;
}

struct ProteinFixture {
  lf::Json meta;
  ph::Protein protein;
  std::vector<ph::Point> allCoords;
  std::vector<ph::Point> selCoords;
};

std::vector<ph::Point> makeGlobularSelected(const ph::Protein& p, int seed, double densityScale) {
  const int n = static_cast<int>(p.idx.size());
  std::vector<ph::Point> c(static_cast<size_t>(n));
  std::mt19937 rng(static_cast<uint32_t>(seed));
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const double resVol = 135.0 / densityScale;
  const int nRes = static_cast<int>(p.spans.size());
  const double side = std::cbrt(static_cast<double>(nRes) * resVol);
  const int grid = std::max(1, static_cast<int>(std::ceil(std::cbrt(static_cast<double>(nRes)))));
  const double step = side / static_cast<double>(grid);
  for (int k = 0; k < nRes; ++k) {
    const int gx = k % grid;
    const int gy = (k / grid) % grid;
    const int gz = k / (grid * grid);
    const double bx = gx * step + u(rng) * 0.5;
    const double by = gy * step + u(rng) * 0.5;
    const double bz = gz * step + u(rng) * 0.5;
    const auto [lo, hi] = p.spans[static_cast<size_t>(k)];
    for (int a = lo; a < hi; ++a) {
      const int off = a - lo;
      const double ang = static_cast<double>(off) * 1.1;
      const double r = 0.8 + static_cast<double>(off % 4) * 0.7;
      c[static_cast<size_t>(a)] = {bx + r * std::cos(ang), by + r * std::sin(ang),
                                   bz + static_cast<double>(off / 4) * 1.1};
    }
  }
  return c;
}

ProteinFixture makeProteinFixture(int nRes, int seed, double densityScale, bool forceCys = false) {
  be::Job job;
  const int nChains = std::max(1, nRes / 500);
  const int perChain = std::max(2, nRes / nChains);
  for (int ci = 0; ci < nChains; ++ci) {
    be::Chain ch;
    ch.id = std::string(1, static_cast<char>('A' + ci));
    ch.kind = "protein";
    ch.sequence = forceCys ? std::string(static_cast<size_t>(perChain), 'C')
                           : makeSeq(perChain, seed + ci * 17);
    job.chains.push_back(std::move(ch));
  }
  const auto f = be::featurise(job, {}, "structure", nullptr, {});
  lf::Json meta = ph::metadata(f, job, [](const auto&, int r) { return r; });
  ph::Protein p(meta);
  auto sel = makeGlobularSelected(p, seed, densityScale);
  std::vector<ph::Point> all(static_cast<size_t>(f.atoms), {0.0, 0.0, 0.0});
  for (size_t a = 0; a < p.idx.size(); ++a) all[static_cast<size_t>(p.idx[a])] = sel[a];
  return ProteinFixture{std::move(meta), std::move(p), std::move(all), std::move(sel)};
}

lf::Json makeChainCysSgJson(int nAtoms) {
  using namespace lf::input;
  lf::Json out = object();
  lf::Json names = array(), labels = array(), resIdx = array(), asym = array(), elem = array();
  lf::Json bonds = array(), declared = array();
  for (int i = 0; i < nAtoms; ++i) {
    names.a.push_back(value("SG"));
    labels.a.push_back(value("CYS"));
    resIdx.a.push_back(number(i));
    asym.a.push_back(number((nAtoms >= 4 && i >= nAtoms / 2) ? 1 : 0));
    elem.a.push_back(number(16));
    if (i > 0 && (i % 3 == 0)) {
      lf::Json e = array();
      e.a = {number(i - 1), number(i)};
      bonds.a.push_back(e);
      declared.a.push_back(std::move(e));
    }
  }
  field(out, "names") = std::move(names);
  field(out, "labels") = std::move(labels);
  field(out, "residueIdx") = std::move(resIdx);
  field(out, "atomAsym") = std::move(asym);
  field(out, "element") = std::move(elem);
  field(out, "bonds") = std::move(bonds);
  field(out, "declared") = std::move(declared);
  return out;
}

// Compute a deterministic 64-bit FNV-1a digest over all geometry() and check()
// outputs across realistic, dense, sparse-hash, extreme, empty/tail, NaN/Inf,
// and exact/prev/next boundary distance cases under one IEEE-754 rounding mode.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
uint64_t computeModeDigest(int roundMode, const ProteinFixture& glob120, const ProteinFixture& dense80,
                           const ProteinFixture& cys60) {
  require(std::fesetround(roundMode) == 0, "fesetround failed");
  std::atomic_signal_fence(std::memory_order_seq_cst);
  uint64_t h = 14695981039346656037ULL;

  // 1. Realistic globular, dense, and CYS-rich fixtures + full check() JSON
  for (const ProteinFixture* fx : {&glob120, &dense80, &cys60}) {
    fnvStats(h, ph::geometry(fx->protein, fx->selCoords));
    for (const char* m : {"no_violations", "high_quality", "high_quality_per_residue"}) {
      fnvStr(h, lf::input::dump(ph::check(fx->meta, fx->allCoords, m)));
    }
  }

  // 2. Sparse/wide-extent allSmall fixture (forces hash-table fallback path with SoA SIMD)
  {
    std::vector<ph::Point> sparse = glob120.selCoords;
    if (sparse.size() >= 2) {
      sparse[0] = {-2.0e6, -2.0e6, -2.0e6};
      sparse[1] = {2.0e6, 2.0e6, 2.0e6};
    }
    fnvStats(h, ph::geometry(glob120.protein, sparse));
  }

  // 3. Extreme finite coordinates (|xyz| > 1e14 -> !allSmall double-key fallback)
  {
    std::vector<ph::Point> ext = dense80.selCoords;
    for (size_t i = 0; i < ext.size(); ++i) {
      ext[i][0] += 1.0001e14;
      ext[i][1] -= 1.0001e14;
    }
    fnvStats(h, ph::geometry(dense80.protein, ext));
  }

  // 4. Empty, 1-atom, small, exact-4, exact-8, and tail cell occupancies (0..17, 33)
  //    in both single-cell and 13-neighbor cross-cell configurations.
  {
    const lf::Json emptyTopo = lf::input::json(R"({
      "names":[], "labels":[], "residueIdx":[], "atomAsym":[],
      "element":[], "bonds":[], "declared":[]
    })");
    const ph::Protein emptyP(emptyTopo);
    fnvStats(h, ph::geometry(emptyP, {}));

    const int counts[] = {2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33};
    for (int cnt : counts) {
      const lf::Json j = makeChainCysSgJson(cnt);
      const ph::Protein p(j);
      // All in one cell [0, 2.5)^3
      std::vector<ph::Point> oneCell(static_cast<size_t>(cnt));
      for (int i = 0; i < cnt; ++i) {
        oneCell[static_cast<size_t>(i)] = {0.1 + 0.06 * i, 0.2 + 0.05 * (i % 5), 0.3 + 0.04 * (i % 7)};
      }
      fnvStats(h, ph::geometry(p, oneCell));

      // Split across adjacent cells in x, y, z (exercising self + all 5 forward dense slices)
      std::vector<ph::Point> multiCell(static_cast<size_t>(cnt));
      for (int i = 0; i < cnt; ++i) {
        const int bx = (i % 3) - 1;
        const int by = ((i / 3) % 3) - 1;
        const int bz = ((i / 9) % 3) - 1;
        multiCell[static_cast<size_t>(i)] = {bx * 2.1 + 0.07 * (i % 4),
                                             by * 2.1 + 0.06 * ((i + 1) % 4),
                                             bz * 2.1 + 0.05 * ((i + 2) % 4)};
      }
      fnvStats(h, ph::geometry(p, multiCell));
    }
  }

  // 5. Exact / prev / next boundary distances around kMaxD2 (2.25^2 = 5.0625),
  //    kInferredD2 (1.9^2), kCysMinD2 (1.8^2), 4.0, and 1.0, plus 3D FMA-sensitive
  //    boundary pairs straddling kMaxD2 by 1 ULP.
  {
    const lf::Json j = makeChainCysSgJson(26);
    const ph::Protein p(j);
    std::vector<ph::Point> bnd(26);
    const double dExact = 2.25;
    const double dPrev = std::nextafter(dExact, 0.0);
    const double dNext = std::nextafter(dExact, 10.0);
    // Pair (0,1): prev of 2.25 straddling x=0; (2,3): exact 2.25; (4,5): next of 2.25
    bnd[0] = {-1e-16, 0.0, 0.0};     bnd[1] = {dPrev - 1e-16, 0.0, 0.0};
    bnd[2] = {20.0 - 1e-16, 0.0, 0.0}; bnd[3] = {20.0 + dExact, 0.0, 0.0};
    bnd[4] = {40.0, 0.0, 0.0};       bnd[5] = {40.0 + dNext, 0.0, 0.0};
    // 1.8 A boundary (prev / exact / next)
    bnd[6] = {60.0, 0.0, 0.0};       bnd[7] = {60.0 + std::nextafter(1.8, 0.0), 0.0, 0.0};
    bnd[8] = {80.0, 0.0, 0.0};       bnd[9] = {80.0 + 1.8, 0.0, 0.0};
    bnd[10] = {100.0, 0.0, 0.0};     bnd[11] = {100.0 + std::nextafter(1.8, 5.0), 0.0, 0.0};
    // 2.0 A boundary (prev / exact / next)
    bnd[12] = {120.0, 0.0, 0.0};     bnd[13] = {120.0 + std::nextafter(2.0, 0.0), 0.0, 0.0};
    bnd[14] = {140.0, 0.0, 0.0};     bnd[15] = {140.0 + 2.0, 0.0, 0.0};
    bnd[16] = {160.0, 0.0, 0.0};     bnd[17] = {160.0 + std::nextafter(2.0, 5.0), 0.0, 0.0};
    // 3D diagonal FMA-sensitive probes right around d^2 == 5.0625 (= 2.25^2)
    // Choose dx = 1.5 + 2^-26, dy = 1.5 - 2^-26, dz = sqrt(5.0625 - dx^2 - dy^2)
    const double dx0 = 1.5 + 0x1p-26;
    const double dy0 = 1.5 - 0x1p-26;
    const double dz0 = std::sqrt(5.0625 - dx0 * dx0 - dy0 * dy0);
    bnd[18] = {200.0, 0.1, -0.2};    bnd[19] = {200.0 + dx0, 0.1 + dy0, -0.2 + dz0};
    bnd[20] = {220.0, 0.1, -0.2};    bnd[21] = {220.0 + dx0, 0.1 + dy0, -0.2 + std::nextafter(dz0, 0.0)};
    bnd[22] = {240.0, 0.1, -0.2};    bnd[23] = {240.0 + dx0, 0.1 + dy0, -0.2 + std::nextafter(dz0, 5.0)};
    // Negative-zero coordinates
    bnd[24] = {-0.0, -0.0, -0.0};    bnd[25] = {0.0, 1.0, 0.0};
    fnvStats(h, ph::geometry(p, bnd));
  }

  // 6. NaN and +/-Inf coordinate early-exit paths
  {
    const lf::Json j = makeChainCysSgJson(4);
    const ph::Protein p(j);
    std::vector<ph::Point> nanC = {{0, 0, 0}, {1, 0, 0}, {std::numeric_limits<double>::quiet_NaN(), 0, 0}, {2, 0, 0}};
    fnvStats(h, ph::geometry(p, nanC));
    std::vector<ph::Point> infC = {{0, 0, 0}, {1, 0, 0}, {std::numeric_limits<double>::infinity(), 0, 0}, {-std::numeric_limits<double>::infinity(), 0, 0}};
    fnvStats(h, ph::geometry(p, infC));
  }

  return h;
}

#ifdef LF_BIOEMU2_PHYS_X86_AVX2
// Direct byte-exact check of detail::screenSlice across scalar, AVX2, and AVX-512F
// on NaN, +/-Inf, prev/exact/next of kMaxD2, FMA-sensitive triples, and lengths 0..17, 600.
void verifyDirectScreenSliceParity() {
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const double maxD2 = 2.25 * 2.25;
  const int savedCap = ph::detail::cellSimdTierOverride();

  auto runSlice = [&](int cap, const std::vector<double>& gx, const std::vector<double>& gy,
                      const std::vector<double>& gz, const std::vector<int>& gidx,
                      int jBeg, int jEnd, double ux, double uy, double uz) {
    ph::detail::cellSimdTierOverride() = cap;
    std::vector<ph::detail::PairHit> out;
    auto flushFn = [](void* raw, const ph::detail::PairHit* hits, int count) {
      auto* vec = static_cast<std::vector<ph::detail::PairHit>*>(raw);
      vec->insert(vec->end(), hits, hits + count);
    };
    ph::detail::screenSlice(gx.data(), gy.data(), gz.data(), gidx.data(),
                            jBeg, jEnd, ux, uy, uz, 42, maxD2, flushFn, &out);
    return out;
  };

  for (int rm : modes) {
    require(std::fesetround(rm) == 0, "fesetround failed in screenSlice test");
    std::atomic_signal_fence(std::memory_order_seq_cst);

    // Crafted array with NaN, +Inf, -Inf, prev/exact/next of 2.25, FMA-sensitive points, and >kHitBufCap hits
    const int n = 600;
    std::vector<double> gx(static_cast<size_t>(n + 8), 0.0);
    std::vector<double> gy(static_cast<size_t>(n + 8), 0.0);
    std::vector<double> gz(static_cast<size_t>(n + 8), 0.0);
    std::vector<int> gidx(static_cast<size_t>(n + 8), 0);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double dx0 = 1.5 + 0x1p-26;
    const double dy0 = 1.5 - 0x1p-26;
    const double dz0 = std::sqrt(maxD2 - dx0 * dx0 - dy0 * dy0);
    std::mt19937 rng(2026u + static_cast<uint32_t>(rm));
    std::uniform_real_distribution<double> u(-2.5, 2.5);
    for (int i = 0; i < n; ++i) {
      gidx[static_cast<size_t>(i)] = 1000 + i;
      gx[static_cast<size_t>(i)] = u(rng);
      gy[static_cast<size_t>(i)] = u(rng);
      gz[static_cast<size_t>(i)] = u(rng);
    }
    // Place special values across every 8-lane alignment
    gx[0] = qnan; gy[0] = 0.0; gz[0] = 0.0;
    gx[1] = pinf; gy[1] = 0.0; gz[1] = 0.0;
    gx[2] = -pinf; gy[2] = 0.0; gz[2] = 0.0;
    gx[3] = std::nextafter(2.25, 0.0); gy[3] = 0.0; gz[3] = 0.0;
    gx[4] = 2.25; gy[4] = 0.0; gz[4] = 0.0;
    gx[5] = std::nextafter(2.25, 10.0); gy[5] = 0.0; gz[5] = 0.0;
    gx[6] = dx0; gy[6] = dy0; gz[6] = dz0;
    gx[7] = dx0; gy[7] = dy0; gz[7] = std::nextafter(dz0, 0.0);
    gx[8] = dx0; gy[8] = dy0; gz[8] = std::nextafter(dz0, 5.0);
    gx[9] = 0.0; gy[9] = qnan; gz[9] = 0.0;
    gx[10] = 0.0; gy[10] = 0.0; gz[10] = pinf;
    gx[11] = -0.0; gy[11] = -0.0; gz[11] = -0.0;

    const int lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 600};
    for (int len : lens) {
      const auto ref = runSlice(0, gx, gy, gz, gidx, 0, len, 0.0, 0.0, 0.0);
      for (int cap : {1, -1}) {
        const auto got = runSlice(cap, gx, gy, gz, gidx, 0, len, 0.0, 0.0, 0.0);
        require(got.size() == ref.size(), "screenSlice hit count mismatch across SIMD tiers");
        for (size_t k = 0; k < ref.size(); ++k) {
          require(got[k].u == ref[k].u && got[k].v == ref[k].v, "screenSlice hit ordering mismatch");
          uint64_t rb = 0, gb = 0;
          std::memcpy(&rb, &ref[k].d, 8);
          std::memcpy(&gb, &got[k].d, 8);
          require(rb == gb, "screenSlice hit distance bit mismatch (non-0-ULP)");
        }
      }
    }
  }
  require(std::fesetround(FE_TONEAREST) == 0, "restore FE_TONEAREST failed");
  ph::detail::cellSimdTierOverride() = savedCap;
}
#endif

const char* activeTierName() {
#ifdef LF_BIOEMU2_PHYS_X86_AVX2
  return ph::detail::activeCellSimdTierName();
#else
  return "unpatched";
#endif
}

void setTierFromString(const char* name) {
#ifdef LF_BIOEMU2_PHYS_X86_AVX2
  if (std::strcmp(name, "auto") == 0) ph::detail::cellSimdTierOverride() = -1;
  else if (std::strcmp(name, "scalar") == 0) ph::detail::cellSimdTierOverride() = 0;
  else if (std::strcmp(name, "avx2") == 0) ph::detail::cellSimdTierOverride() = 1;
  else if (std::strcmp(name, "avx512") == 0) ph::detail::cellSimdTierOverride() = 2;
  else {
    std::fprintf(stderr, "Unknown --tier: %s\n", name);
    std::exit(2);
  }
#else
  (void)name;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  bool haveRef = false;
  uint64_t refDigest = 0;
  const char* tierArg = "auto";
  const char* onlyCase = nullptr;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      bench = true;
    } else if (std::strcmp(argv[i], "--tier") == 0 && i + 1 < argc) {
      tierArg = argv[++i];
    } else if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
      onlyCase = argv[++i];
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      haveRef = true;
      refDigest = std::strtoull(argv[++i], nullptr, 0);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 2;
    }
  }

  setTierFromString(tierArg);

  if (bench) {
    struct BenchSpec {
      const char* name;
      int nRes;
      int seed;
      double density;
      int iters;
      bool sparse;
    };
    const BenchSpec specs[] = {
        {"glob500_1x", 500, 1, 1.0, 60, false},
        {"glob1500_1x", 1500, 2, 1.0, 24, false},
        {"glob4000_1x", 4000, 3, 1.0, 10, false},
        {"dense500_4x", 500, 4, 4.0, 40, false},
        {"dense1500_4x", 1500, 5, 4.0, 16, false},
        {"dense4000_4x", 4000, 6, 4.0, 6, false},
        {"sparse1500_1x", 1500, 7, 1.0, 16, true},
    };
    for (const auto& sp : specs) {
      if (onlyCase && std::strcmp(onlyCase, sp.name) != 0) continue;
      auto fx = makeProteinFixture(sp.nRes, sp.seed, sp.density);
      if (sp.sparse && fx.selCoords.size() >= 2) {
        fx.selCoords[0] = {-2.0e6, -2.0e6, -2.0e6};
        fx.selCoords[1] = {2.0e6, 2.0e6, 2.0e6};
      }
      // Warmup
      const auto st0 = ph::geometry(fx.protein, fx.selCoords);
      uint64_t h = 14695981039346656037ULL;
      fnvStats(h, st0);
      volatile uint64_t sink = h;
      const auto t0 = Clock::now();
      for (int it = 0; it < sp.iters; ++it) {
        const auto st = ph::geometry(fx.protein, fx.selCoords);
        sink ^= static_cast<uint64_t>(st.at("same_chain_residue_clashes") + st.at("isolated_atoms"));
      }
      const double msPerCall = elapsedMs(t0, Clock::now()) / static_cast<double>(sp.iters);
      std::printf("BENCH %-14s tier=%-9s nRes=%4d nAtom=%5zu ms=%.4f digest=0x%016llx\n",
                  sp.name, activeTierName(), sp.nRes, fx.selCoords.size(), msPerCall,
                  static_cast<unsigned long long>(h));
    }
    return 0;
  }

  const auto glob120 = makeProteinFixture(120, 11, 1.0);
  const auto dense80 = makeProteinFixture(80, 22, 4.0);
  const auto cys60 = makeProteinFixture(60, 33, 1.0, true);

  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  auto runAllModes = [&]() -> uint64_t {
    uint64_t combined = 14695981039346656037ULL;
    for (int rm : modes) {
      const uint64_t mh = computeModeDigest(rm, glob120, dense80, cys60);
      fnvVal(combined, mh);
    }
    require(std::fesetround(FE_TONEAREST) == 0, "restore FE_TONEAREST failed");
    return combined;
  };

  const uint64_t digest = runAllModes();
  std::printf("PARITY tier=%s digest=0x%016llx\n", activeTierName(), static_cast<unsigned long long>(digest));

  if (haveRef && digest != refDigest) {
    std::fprintf(stderr, "FAIL: digest mismatch got=0x%016llx want=0x%016llx (tier=%s)\n",
                 static_cast<unsigned long long>(digest), static_cast<unsigned long long>(refDigest),
                 activeTierName());
    return 1;
  }

#ifdef LF_BIOEMU2_PHYS_X86_AVX2
  // Cross-check all runtime tier caps (scalar, AVX2, auto) against the same digest.
  if (std::strcmp(tierArg, "auto") == 0) {
    for (const char* capName : {"scalar", "avx2", "auto"}) {
      setTierFromString(capName);
      const uint64_t td = runAllModes();
      std::printf("TIER_CHECK req=%-6s active=%-9s digest=0x%016llx diffs=%d\n",
                  capName, activeTierName(), static_cast<unsigned long long>(td), td == digest ? 0 : 1);
      require(td == digest, "runtime tier cap produced different digest");
    }
    verifyDirectScreenSliceParity();
    std::printf("SLICE_PARITY OK (NaN/Inf/boundary/tail 0-ULP across scalar/AVX2/auto and 4 rounding modes)\n");
  }
#endif

  std::printf("bioemu2_physicality_simd_perf_parity_test: PASS\n");
  return 0;
}
