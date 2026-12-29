// Standalone bit-exact parity, edge-case fuzz, and ABBA benchmark for af3/src/scores.cuh
// (pdbRound, maxAccessible, hasClash, hasClashChainPairs, dsspAccessibility, fractionDisordered).
//
// Compile & run (default / -D_GLIBCXX_DEBUG / C++17 / scalar fallback -DLF_SCORES_X86_AVX2=0):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -D_USE_MATH_DEFINES -pthread af3/src/scores_perf_parity_test.cpp -o scores_test && ./scores_test
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

// Minimal host stubs required by af3/src/scores.cuh (same pattern as structure_empty_polymer_test.cpp).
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

// Reference baseline implementations (exact original algorithm with 64-bit grid keys to avoid LLP64 shift UB).
namespace ref {

inline float pdbRoundRef(float v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.3f", (double)v);
  return std::strtof(b, nullptr);
}

inline float maxAccessibleRef(char aa) {
  static const std::map<char, float> m = {
    {'A', 106}, {'R', 248}, {'N', 157}, {'D', 163}, {'C', 135}, {'Q', 198}, {'E', 194}, {'G', 84}, {'H', 184},
    {'I', 169}, {'L', 164}, {'K', 205}, {'M', 188}, {'F', 197}, {'P', 136}, {'S', 130}, {'T', 142}, {'W', 227},
    {'Y', 222}, {'V', 142}};
  auto it = m.find(aa);
  return it == m.end() ? 106.f : it->second;
}

// Exact O(N^2) clash reference (handles arbitrary/extreme coordinates without grid wrap-around).
inline bool hasClashExact(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (const auto& r : chains[c].residues) {
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        pts.push_back({ pdbRoundRef(x[a.slot * 3]), pdbRoundRef(x[a.slot * 3 + 1]), pdbRoundRef(x[a.slot * 3 + 2]), (int)c, a.seq });
      }
    }
  }
  if (pts.empty()) return false;
  const double R2 = (double)1.1f * 1.1f;
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (size_t i = 0; i < pts.size(); ++i) {
    auto& v = perChain[pts[i].chain];
    ++v.first;
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    for (size_t j = 0; j < pts.size(); ++j) {
      if (!std::isfinite(pts[j].x) || !std::isfinite(pts[j].y) || !std::isfinite(pts[j].z)) continue;
      if (pts[i].chain == pts[j].chain && std::abs((int64_t)pts[i].seq - (int64_t)pts[j].seq) <= 1) continue;
      const double ex = (double)pts[i].x - pts[j].x, ey = (double)pts[i].y - pts[j].y, ez = (double)pts[i].z - pts[j].z;
      if (ex * ex + ey * ey + ez * ez <= R2) { ++v.second; break; }
    }
  }
  for (const auto& kv : perChain)
    if (kv.second.second > 100 || (double)kv.second.second / (double)kv.second.first > 0.5) return true;
  return false;
}

inline bool hasClashChainPairsExact(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x,
                                    bool inclusive = false, int rf3Samples = 0) {
  struct P { float x, y, z; int chain; };
  std::vector<P> pts;
  std::vector<size_t> sizes;
  for (const auto& c : chains) {
    if (!c.polymer) continue;
    const int ci = (int)sizes.size();
    size_t k = 0;
    for (const auto& r : c.residues) {
      for (size_t i : r.atoms) {
        const size_t sl = atoms[i].slot;
        pts.push_back({ pdbRoundRef(x[sl * 3]), pdbRoundRef(x[sl * 3 + 1]), pdbRoundRef(x[sl * 3 + 2]), ci });
        ++k;
      }
    }
    sizes.push_back(k);
  }
  const int nc = (int)sizes.size();
  if (nc < 2) return false;
  std::vector<double> close((size_t)nc * nc, 0.0);
  for (size_t i = 0; i < pts.size(); ++i) {
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    for (size_t j = 0; j < pts.size(); ++j) {
      if (pts[j].chain <= pts[i].chain) continue;
      if (!std::isfinite(pts[j].x) || !std::isfinite(pts[j].y) || !std::isfinite(pts[j].z)) continue;
      const double ex = (double)pts[i].x - pts[j].x, ey = (double)pts[i].y - pts[j].y, ez = (double)pts[i].z - pts[j].z;
      if (ex * ex + ey * ey + ez * ez < 1.1 * 1.1) close[(size_t)pts[i].chain * nc + pts[j].chain] += 1.0;
    }
  }
  for (int a = 0; a + 1 < nc; ++a)
    for (int b = a + 1; b < nc; ++b) {
      const double c = close[(size_t)a * nc + b];
      if (rf3Samples > 0) { if (c > 100 || c / (rf3Samples + 1e-6) > 0.5) return true; continue; }
      const double ratio = c / (double)std::min(sizes[a], sizes[b]);
      if (inclusive ? c >= 100 || ratio >= 0.5 : c > 100 || ratio > 0.5) return true;
    }
  return false;
}

inline std::vector<int> dsspExact(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain, const float* x) {
  const float kWater = 1.4f;
  static const std::vector<float> dots = [] {
    std::vector<float> d;
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2, kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      d.insert(d.end(), { std::sin(lon) * std::cos(lat), std::cos(lon) * std::cos(lat), std::sin(lat) });
    }
    return d;
  }();
  const float weight = (4 * 3.141592653589793238462643383279502884f) / 401;
  struct A { float x, y, z, r; int res; };
  std::vector<A> pts;
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRoundRef(x[a.slot * 3]), pdbRoundRef(x[a.slot * 3 + 1]), pdbRoundRef(x[a.slot * 3 + 2]), r, (int)ri });
    }
  std::vector<float> acc(chain.residues.size(), 0.f);
  struct Cand { float x, y, z, r2, d; };
  std::vector<Cand> cands;
  for (size_t i = 0; i < pts.size(); ++i) {
    const A& a = pts[i];
    cands.clear();
    if (std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z)) {
      for (size_t j = 0; j < pts.size(); ++j) {
        const A& b = pts[j];
        if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z)) continue;
        float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z, d2 = ex * ex + ey * ey + ez * ez;
        float test = (a.r + kWater) + (b.r + kWater);
        test *= test;
        if (d2 < test && d2 > 0.0001f) cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
      }
      std::sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) { return p.d < q.d; });
    }
    float radius = a.r + kWater, s = 0;
    for (size_t k = 0; k < dots.size(); k += 3) {
      float px = dots[k] * radius, py = dots[k + 1] * radius, pz = dots[k + 2] * radius;
      bool free = true;
      for (size_t c = 0; free && c < cands.size(); ++c) {
        float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
        free = cands[c].r2 < ex * ex + ey * ey + ez * ez;
      }
      if (free) s += weight;
    }
    acc[(size_t)a.res] += s * radius * radius;
  }
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

// Baseline grid implementation (exact 64-bit key) for ABBA performance comparison.
inline bool hasClashGridBaseline(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (const auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      pts.push_back({ pdbRoundRef(x[a.slot * 3]), pdbRoundRef(x[a.slot * 3 + 1]), pdbRoundRef(x[a.slot * 3 + 2]), (int)c, a.seq });
    }
  }
  if (pts.empty()) return false;
  const float R = 1.1f;
  auto cell = [&](float v) { return (int64_t)std::floor(v / R); };
  std::unordered_map<int64_t, std::vector<int>> grid;
  auto key = [](int64_t a, int64_t b, int64_t c) {
    return (int64_t)((((uint64_t)a & 0x1FFFFFULL) << 42) | (((uint64_t)b & 0x1FFFFFULL) << 21) | ((uint64_t)c & 0x1FFFFFULL));
  };
  for (int i = 0; i < (int)pts.size(); ++i) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);
  std::vector<char> clash(pts.size(), 0);
  for (int i = 0; i < (int)pts.size(); ++i) {
    int64_t cx = cell(pts[i].x), cy = cell(pts[i].y), cz = cell(pts[i].z);
    for (int64_t dx = -1; dx <= 1 && !clash[i]; ++dx)
      for (int64_t dy = -1; dy <= 1 && !clash[i]; ++dy)
        for (int64_t dz = -1; dz <= 1 && !clash[i]; ++dz) {
          auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (int j : it->second) {
            double ex = (double)pts[i].x - pts[j].x, ey = (double)pts[i].y - pts[j].y, ez = (double)pts[i].z - pts[j].z;
            if (ex * ex + ey * ey + ez * ez > (double)R * R) continue;
            if (std::abs((int64_t)pts[i].seq - (int64_t)pts[j].seq) > 1 || pts[i].chain != pts[j].chain) { clash[i] = 1; break; }
          }
        }
  }
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (size_t i = 0; i < pts.size(); ++i) { auto& v = perChain[pts[i].chain]; v.first++; v.second += clash[i]; }
  for (const auto& kv : perChain)
    if (kv.second.second > 100 || (double)kv.second.second / (double)kv.second.first > 0.5) return true;
  return false;
}

inline bool hasClashPairsGridBaseline(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain; };
  std::vector<P> pts;
  std::vector<size_t> sizes;
  for (const auto& c : chains) {
    if (!c.polymer) continue;
    const int ci = (int)sizes.size(); size_t k = 0;
    for (const auto& r : c.residues) for (size_t i : r.atoms) {
      const size_t sl = atoms[i].slot;
      pts.push_back({ pdbRoundRef(x[sl * 3]), pdbRoundRef(x[sl * 3 + 1]), pdbRoundRef(x[sl * 3 + 2]), ci }); ++k;
    }
    sizes.push_back(k);
  }
  const int nc = (int)sizes.size();
  if (nc < 2) return false;
  const float R = 1.1f;
  auto cell = [&](float v) { return (int64_t)std::floor(v / R); };
  auto key = [](int64_t a, int64_t b, int64_t c) {
    return (int64_t)((((uint64_t)a & 0x1FFFFFULL) << 42) | (((uint64_t)b & 0x1FFFFFULL) << 21) | ((uint64_t)c & 0x1FFFFFULL));
  };
  std::unordered_map<int64_t, std::vector<int>> grid;
  for (int i = 0; i < (int)pts.size(); ++i) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);
  std::vector<double> close((size_t)nc * nc, 0.0);
  for (int i = 0; i < (int)pts.size(); ++i) {
    const P& p = pts[i];
    int64_t cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
    for (int64_t dx = -1; dx <= 1; ++dx) for (int64_t dy = -1; dy <= 1; ++dy) for (int64_t dz = -1; dz <= 1; ++dz) {
      auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
      if (it == grid.end()) continue;
      for (int j : it->second) {
        const P& q = pts[j];
        if (q.chain <= p.chain) continue;
        const double ex = (double)p.x - q.x, ey = (double)p.y - q.y, ez = (double)p.z - q.z;
        if (ex * ex + ey * ey + ez * ez < 1.1 * 1.1) close[(size_t)p.chain * nc + q.chain] += 1;
      }
    }
  }
  for (int a = 0; a + 1 < nc; ++a)
    for (int b = a + 1; b < nc; ++b) {
      const double c = close[(size_t)a * nc + b];
      if (c > 100 || c / (double)std::min(sizes[a], sizes[b]) > 0.5) return true;
    }
  return false;
}

inline std::vector<int> dsspGridBaseline(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain, const float* x) {
  const float kWater = 1.4f;
  static const std::vector<float> dots = [] {
    std::vector<float> d;
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2, kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      d.insert(d.end(), { std::sin(lon) * std::cos(lat), std::cos(lon) * std::cos(lat), std::sin(lat) });
    }
    return d;
  }();
  const float weight = (4 * 3.141592653589793238462643383279502884f) / 401;
  struct A { float x, y, z, r; int res; };
  std::vector<A> pts;
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRoundRef(x[a.slot * 3]), pdbRoundRef(x[a.slot * 3 + 1]), pdbRoundRef(x[a.slot * 3 + 2]), r, (int)ri });
    }
  std::vector<float> acc(chain.residues.size(), 0.f);
  const float cellW = 2 * (1.87f + kWater);
  auto cell = [&](float v) { return (int64_t)std::floor(v / cellW); };
  std::unordered_map<int64_t, std::vector<int>> grid;
  auto key = [](int64_t a, int64_t b, int64_t c) {
    return (int64_t)((((uint64_t)a & 0x1FFFFFULL) << 42) | (((uint64_t)b & 0x1FFFFFULL) << 21) | ((uint64_t)c & 0x1FFFFFULL));
  };
  for (int i = 0; i < (int)pts.size(); ++i) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);
  std::vector<float> surface(pts.size(), 0.f);
  auto work = [&](int lo, int hi) {
    struct Cand { float x, y, z, r2, d; };
    std::vector<Cand> cands;
    for (int i = lo; i < hi; ++i) {
      const A& a = pts[i];
      cands.clear();
      int64_t cx = cell(a.x), cy = cell(a.y), cz = cell(a.z);
      for (int64_t dx = -1; dx <= 1; ++dx) for (int64_t dy = -1; dy <= 1; ++dy) for (int64_t dz = -1; dz <= 1; ++dz) {
        auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
        if (it == grid.end()) continue;
        for (int j : it->second) {
          const A& b = pts[j];
          float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z, d2 = ex * ex + ey * ey + ez * ez;
          float test = (a.r + kWater) + (b.r + kWater); test *= test;
          if (d2 < test && d2 > 0.0001f) cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
        }
      }
      std::sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) { return p.d < q.d; });
      float radius = a.r + kWater, s = 0;
      for (size_t k = 0; k < dots.size(); k += 3) {
        float px = dots[k] * radius, py = dots[k + 1] * radius, pz = dots[k + 2] * radius;
        bool free = true;
        for (size_t c = 0; free && c < cands.size(); ++c) {
          float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          free = cands[c].r2 < ex * ex + ey * ey + ez * ez;
        }
        if (free) s += weight;
      }
      surface[i] = s * radius * radius;
    }
  };
  int nt = std::max(1, std::min((int)std::thread::hardware_concurrency(), (int)(pts.size() / 128) + 1));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t) th.emplace_back(work, (int)(pts.size() * t / nt), (int)(pts.size() * (t + 1) / nt));
  for (auto& t : th) t.join();
  for (size_t i = 0; i < pts.size(); ++i) acc[(size_t)pts[i].res] += surface[i];
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

}  // namespace ref

void makeStructure(int nChains, int resPerChain, int seed, float volPerRes, bool addHAndLig,
                   std::vector<ScoreAtom>& atoms, std::vector<float>& coords) {
  static const char* AA3[] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","UNK"};
  static const char* ANAME[] = {"N","CA","C","O","CB","CG","CD","CE","H","D"};
  static const char* AELEM[] = {"N","C","C","O","C","C","C","C","H","D"};
  atoms.clear();
  coords.clear();
  std::mt19937 rng((uint32_t)seed);
  std::uniform_real_distribution<float> jitter(-0.35f, 0.35f);
  const float R = std::cbrt((float)std::max(1, nChains * resPerChain) * volPerRes / (4.0f / 3.0f * 3.14159f));
  for (int c = 0; c < nChains; ++c) {
    std::string ch(1, (char)('A' + (c % 26)));
    for (int r = 1; r <= resPerChain; ++r) {
      const int idx = c * resPerChain + (r - 1);
      const float frac = (float)(idx + 0.5f) / (float)std::max(1, nChains * resPerChain);
      const float rad = R * std::cbrt(frac);
      const float theta = 2.3999632f * idx;
      const float z = rad * (1.0f - 2.0f * std::fmod(frac * 13.7f, 1.0f));
      const float xy = std::sqrt(std::max(0.0f, rad * rad - z * z));
      const float rx = xy * std::cos(theta), ry = xy * std::sin(theta), rz = z;
      const char* res = AA3[(r + c * 7 + seed) % 21];
      const int na = addHAndLig ? 10 : 8;
      for (int a = 0; a < na; ++a) {
        ScoreAtom sa;
        sa.slot = atoms.size();
        sa.chain = ch; sa.res = res; sa.comp = res;
        sa.name = ANAME[a]; sa.element = AELEM[a];
        sa.seq = r; sa.icode = ' '; sa.het = false; sa.molecule = 1;
        atoms.push_back(std::move(sa));
        coords.push_back(rx + 1.55f * (a % 3) + jitter(rng));
        coords.push_back(ry + 1.55f * ((a / 3) % 3) + jitter(rng));
        coords.push_back(rz + 1.55f * (a / 6) + jitter(rng));
      }
    }
  }
  if (addHAndLig) {
    for (int k = 0; k < 4; ++k) {
      ScoreAtom lig;
      lig.slot = atoms.size();
      lig.chain = "Z"; lig.res = "ATP"; lig.comp = "ATP";
      lig.name = "C" + std::to_string(k + 1); lig.element = "C";
      lig.seq = 1; lig.icode = ' '; lig.het = true; lig.molecule = 4;
      atoms.push_back(std::move(lig));
      coords.push_back(0.5f * k); coords.push_back(0.2f * k); coords.push_back(-0.3f * k);
    }
  }
}

void testDsspRanges() {
  for (int fail : {-1, 0, 1, 2, 3}) {
    std::array<int, 4> done{};
    int caught = -1;
    try {
      scores_detail::dsspRanges(40, 4, [&](int lo, int hi) {
        const int k = lo / 10;
        if (k == fail) throw k;
        done[k] = hi - lo;
      });
    } catch (int k) { caught = k; }
    require(caught == fail, "DSSP range exception");
    for (int k = 0; k < 4; ++k)
      require(done[k] == (k == fail ? 0 : 10), "DSSP sibling range completion");
  }
}

void testPdbRoundAndMaxAccessible() {
  for (int c = -128; c <= 127; ++c) {
    require(maxAccessible((char)c) == ref::maxAccessibleRef((char)c), "maxAccessible mismatch");
  }
  int diffs = 0;
  auto checkFloat = [&](float v) {
    const float r = ref::pdbRoundRef(v);
    const float g = pdbRound(v);
    if (std::isnan(r) && std::isnan(g)) return;
    uint32_t rb = 0, gb = 0;
    std::memcpy(&rb, &r, 4);
    std::memcpy(&gb, &g, 4);
    if (rb != gb) {
      if (diffs < 10)
        std::fprintf(stderr, "pdbRound DIFF for %.9g: ref=%.9g (0x%08x) got=%.9g (0x%08x)\n", v, r, rb, g, gb);
      ++diffs;
    }
  };
  const float specials[] = {
    0.f, -0.f, 1e-40f, -1e-40f, 1e-7f, -1e-7f, 0.0004999f, -0.0004999f, 0.0005f, -0.0005f,
    0.0005001f, -0.0005001f, 0.0015f, -0.0015f, 0.0025f, -0.0025f, 12.3455f, -12.3455f,
    999999.999f, -999999.999f, 999999.9995f, -999999.9995f, 1e6f, -1e6f, 1000000.5f, -1000000.5f,
    std::nextafter(8388608.0f, 0.f), -std::nextafter(8388608.0f, 0.f), 8388608.0f, -8388608.0f,
    1e7f, -1e7f, 1e12f, -1e12f, 1e20f, -1e20f,
    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
    std::numeric_limits<float>::quiet_NaN()
  };
  for (float v : specials) checkFloat(v);
  // Extreme finite floats (|v| >= 1e27f) previously truncated char b[32] in snprintf("%.3f"),
  // collapsing 1e30..3.4e38 onto ~1e30..1e31 and causing false clashes in hasClash / hasClashChainPairs.
  for (float v : {8388608.0f, -8388608.0f, 1e27f, -1e27f, 1e30f, -1e30f, 1e32f, -1e32f,
                  1e36f, -1e36f, 1e38f, -1e38f, std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max()}) {
    const float g = pdbRound(v);
    uint32_t vb = 0, gb = 0;
    std::memcpy(&vb, &v, 4);
    std::memcpy(&gb, &g, 4);
    require(vb == gb, "pdbRound extreme finite float must be exact identity");
  }
  {
    std::vector<ScoreAtom> atoms = {
        {0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1},
        {1, "B", "ALA", "CA", "C", "ALA", 1, ' ', false, 1},
    };
    const auto chains = scoreChains(atoms);
    const float x1[6] = {1e36f, 0.f, 0.f, 1e38f, 0.f, 0.f};
    const float x2[6] = {1e30f, 0.f, 0.f, 1e32f, 0.f, 0.f};
    require(!hasClash(atoms, chains, x1) && !hasClashChainPairs(atoms, chains, x1),
            "no false clash between chains at 1e36f and 1e38f");
    require(!hasClash(atoms, chains, x2) && !hasClashChainPairs(atoms, chains, x2),
            "no false clash between chains at 1e30f and 1e32f");
  }
  for (int k = -100000; k <= 100000; ++k) {
    const float base = (float)k * 0.0005f;
    checkFloat(base);
    checkFloat(std::nextafter(base, 1e9f));
    checkFloat(std::nextafter(base, -1e9f));
  }
  std::mt19937 rng(20261228u);
  std::uniform_real_distribution<float> d1(-5000.f, 5000.f);
  std::uniform_real_distribution<float> d2(-1e6f, 1e6f);
  for (int i = 0; i < 400000; ++i) checkFloat(d1(rng));
  for (int i = 0; i < 100000; ++i) checkFloat(d2(rng));
  require(diffs == 0, "pdbRound bit-exact parity failed");
}

void verifyCase(const std::vector<ScoreAtom>& atoms, const std::vector<float>& coords, const char* label) {
  const auto chains = scoreChains(atoms);
  const bool cRef = ref::hasClashExact(atoms, chains, coords.data());
  const bool cGot = hasClash(atoms, chains, coords.data());
  if (cRef != cGot) {
    std::fprintf(stderr, "FAIL [%s]: hasClash ref=%d got=%d\n", label, (int)cRef, (int)cGot);
    std::exit(1);
  }
  // chai-1's inclusive limits, and RoseTTAFold3's over the samples drawn together (colabfold-cpp #413)
  require(ref::hasClashChainPairsExact(atoms, chains, coords.data(), true) == hasClashChainPairs(atoms, chains, coords.data(), true), "chai-1 clash rule");
  for (int samples : { 1, 2, 5, 200 })
    require(ref::hasClashChainPairsExact(atoms, chains, coords.data(), false, samples) == hasClashChainPairs(atoms, chains, coords.data(), false, samples), "RoseTTAFold3 clash rule");
  const bool pRef = ref::hasClashChainPairsExact(atoms, chains, coords.data());
  const bool pGot = hasClashChainPairs(atoms, chains, coords.data());
  if (pRef != pGot) {
    std::fprintf(stderr, "FAIL [%s]: hasClashChainPairs ref=%d got=%d\n", label, (int)pRef, (int)pGot);
    std::exit(1);
  }
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].protein) continue;
    const auto dRef = ref::dsspExact(atoms, chains[c], coords.data());
    const auto dGot = dsspAccessibility(atoms, chains[c], coords.data());
    if (dRef != dGot) {
      std::fprintf(stderr, "FAIL [%s]: dsspAccessibility chain %zu mismatch (size %zu vs %zu)\n",
                   label, c, dRef.size(), dGot.size());
      for (size_t r = 0; r < std::min(dRef.size(), dGot.size()); ++r) {
        if (dRef[r] != dGot[r]) {
          std::fprintf(stderr, "  first diff at res %zu: ref=%d got=%d\n", r, dRef[r], dGot[r]);
          break;
        }
      }
      std::exit(1);
    }
  }
  // Also verify fractionDisordered determinism (two back-to-back runs identical bits)
  const double fd1 = fractionDisordered(atoms, chains, coords.data());
  const double fd2 = fractionDisordered(atoms, chains, coords.data());
  uint64_t b1 = 0, b2 = 0;
  std::memcpy(&b1, &fd1, 8); std::memcpy(&b2, &fd2, 8);
  require(b1 == b2, "fractionDisordered non-deterministic");
}

void testAdversarialAndFuzz() {
  // 1. Empty & ligand-only & 1-atom
  verifyCase({}, {}, "empty");
  {
    ScoreAtom lig{0, "L", "GOL", "C1", "C", "GOL", 1, ' ', true, 4};
    verifyCase({lig}, {1.f, 2.f, 3.f}, "ligand-only");
    ScoreAtom one{0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1};
    verifyCase({one}, {0.f, 0.f, 0.f}, "single-atom");
  }

  // 2. Exact 1.1 A boundary: hasClash uses <= 1.1, hasClashChainPairs uses < 1.1!
  for (float dist : {1.099f, 1.100f, 1.101f}) {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    // 2 chains of 1 atom each so 1 clash > 0.5 -> triggers both hasClash and hasClashChainPairs precisely!
    atoms.push_back({0, "A", "ALA", "CA", "C", "ALA", 1, ' ', false, 1});
    coords.insert(coords.end(), {0.f, 0.f, 0.f});
    atoms.push_back({1, "B", "ALA", "CA", "C", "ALA", 1, ' ', false, 1});
    coords.insert(coords.end(), {dist, 0.f, 0.f});
    verifyCase(atoms, coords, "exact-1.1A-boundary");
  }

  // 3. Sparse hash fallback (huge bbox > 131072 cells) + exact clash + DSSP across scattered clusters
  {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    makeStructure(2, 18, 77, 150.f, true, atoms, coords);
    // Move one atom 50,000 A away so denseBboxFits returns false and sparse hash table runs!
    coords[0] = 50000.f; coords[1] = -40000.f; coords[2] = 30000.f;
    verifyCase(atoms, coords, "sparse-hash-fallback");
  }

  // 4. Extreme finite outlier coordinates (|coord| > 1e12) + non-finite NaN/Inf + INT_MIN/INT_MAX seq
  {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    makeStructure(2, 12, 99, 180.f, false, atoms, coords);
    atoms[0].seq = INT_MIN;
    atoms[8].seq = INT_MAX;
    coords[0] = 1e13f; coords[1] = 1e13f; coords[2] = 1e13f;
    coords[3] = 1e13f; coords[4] = 1e13f; coords[5] = 1e13f;
    coords[6] = std::numeric_limits<float>::quiet_NaN();
    coords[9] = std::numeric_limits<float>::infinity();
    coords[12] = -std::numeric_limits<float>::infinity();
    verifyCase(atoms, coords, "outliers-nan-inf-intmin");
  }

  // 5. Duplicate/overlapping atoms (d2 == 0 and d2 == 0.000121 > 0.0001) + homomer cache
  {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    makeStructure(2, 20, 55, 160.f, false, atoms, coords);
    // Make chain B identical sequence to chain A (tests fractionDisordered bySequence cache)
    for (size_t i = 0; i < 20 * 8; ++i) {
      atoms[20 * 8 + i].res = atoms[i].res;
      atoms[20 * 8 + i].comp = atoms[i].comp;
    }
    // Exact duplicate coord & 0.011 A offset
    coords[3] = coords[0]; coords[4] = coords[1]; coords[5] = coords[2];
    coords[6] = coords[0] + 0.011f; coords[7] = coords[1]; coords[8] = coords[2];
    verifyCase(atoms, coords, "duplicates-and-homomer");
  }

  // 6. Randomized diff-fuzz across 20 varied protein/complex shapes (monomer..4 chains, compact/medium/sparse)
  for (int tc = 0; tc < 20; ++tc) {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    const int nc = (tc % 4) + 1;
    const int res = 15 + (tc * 7) % 65;
    const float vol = (tc % 3 == 0) ? 120.f : (tc % 3 == 1) ? 200.f : 450.f;
    makeStructure(nc, res, 1000 + tc * 17, vol, (tc % 2) == 0, atoms, coords);
    verifyCase(atoms, coords, "random-fuzz");
  }
}

void runAbbaBench() {
  using Clock = std::chrono::steady_clock;
  auto ms = [](Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };

  std::printf("\n=== Interleaved ABBA Benchmark (scores.cuh optimized vs 64-bit-key baseline) ===\n");
  for (int N : {400, 1000, 2000}) {
    std::vector<ScoreAtom> atoms;
    std::vector<float> coords;
    // Use vol=200 (realistic folded density, non-clashing inter-chain pairs so full scan runs!)
    makeStructure(2, N / 2, 42, 200.f, false, atoms, coords);
    const auto chains = scoreChains(atoms);
    // Warmup
    volatile int sink = 0;
    sink += (int)hasClash(atoms, chains, coords.data());
    sink += (int)hasClashChainPairs(atoms, chains, coords.data());
    sink += dsspAccessibility(atoms, chains[0], coords.data())[0];

    const bool clVal = hasClash(atoms, chains, coords.data());
    const bool clpVal = hasClashChainPairs(atoms, chains, coords.data());
    require(clVal == ref::hasClashGridBaseline(atoms, chains, coords.data()), "bench clash parity");
    require(clpVal == ref::hasClashPairsGridBaseline(atoms, chains, coords.data()), "bench pairs parity");
    require(dsspAccessibility(atoms, chains[0], coords.data()) == ref::dsspGridBaseline(atoms, chains[0], coords.data()),
            "bench dssp parity");

    const int reps = (N == 2000 ? 2 : 3);
    double cBase = 0, cOpt = 0, pBase = 0, pOpt = 0, dBase = 0, dOpt = 0;
    for (int r = 0; r < reps; ++r) {
      auto t0 = Clock::now(); sink += ref::hasClashGridBaseline(atoms, chains, coords.data()); cBase += ms(t0);
      auto t1 = Clock::now(); sink += hasClash(atoms, chains, coords.data()); cOpt += ms(t1);
      auto t2 = Clock::now(); sink += hasClash(atoms, chains, coords.data()); cOpt += ms(t2);
      auto t3 = Clock::now(); sink += ref::hasClashGridBaseline(atoms, chains, coords.data()); cBase += ms(t3);

      auto t4 = Clock::now(); sink += ref::hasClashPairsGridBaseline(atoms, chains, coords.data()); pBase += ms(t4);
      auto t5 = Clock::now(); sink += hasClashChainPairs(atoms, chains, coords.data()); pOpt += ms(t5);
      auto t6 = Clock::now(); sink += hasClashChainPairs(atoms, chains, coords.data()); pOpt += ms(t6);
      auto t7 = Clock::now(); sink += ref::hasClashPairsGridBaseline(atoms, chains, coords.data()); pBase += ms(t7);

      auto t8 = Clock::now(); for (const auto& ch : chains) sink += ref::dsspGridBaseline(atoms, ch, coords.data())[0]; dBase += ms(t8);
      auto t9 = Clock::now(); for (const auto& ch : chains) sink += dsspAccessibility(atoms, ch, coords.data())[0]; dOpt += ms(t9);
      auto ta = Clock::now(); for (const auto& ch : chains) sink += dsspAccessibility(atoms, ch, coords.data())[0]; dOpt += ms(ta);
      auto tb = Clock::now(); for (const auto& ch : chains) sink += ref::dsspGridBaseline(atoms, ch, coords.data())[0]; dBase += ms(tb);
    }
    const double div = 2.0 * reps;
    std::printf("N=%-4d (%5zu atoms, clash=%d, pairs=%d):\n", N, atoms.size(), (int)clVal, (int)clpVal);
    std::printf("  hasClash:           %6.2f ms -> %5.2f ms  (%5.2fx)\n", cBase / div, cOpt / div, cBase / cOpt);
    std::printf("  hasClashChainPairs: %6.2f ms -> %5.2f ms  (%5.2fx)\n", pBase / div, pOpt / div, pBase / pOpt);
    std::printf("  dsspAccessibility:  %6.2f ms -> %5.2f ms  (%5.2fx)\n", dBase / div, dOpt / div, dBase / dOpt);
    std::printf("  TOTAL (clash+DSSP): %6.2f ms -> %5.2f ms  (%5.2fx)\n",
                (cBase + dBase) / div, (cOpt + dOpt) / div, (cBase + dBase) / (cOpt + dOpt));
    (void)sink;
  }
}

}  // namespace

int main(int argc, char** argv) {
  testDsspRanges();
  testPdbRoundAndMaxAccessible();
  testAdversarialAndFuzz();
  std::printf("scores_perf_parity_test: ALL PARITY & ADVERSARIAL CHECKS PASSED (DIFFS=0, AVX2=%d)\n",
              (int)LF_SCORES_X86_AVX2);
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) runAbbaBench();
  }
  return 0;
}
