// The two structure terms of AlphaFold 3's ranking score (alphafold3/model/confidences.py), on the
// atoms this port writes - checked against AF3's own functions by scores_oracle.py:
//
//   has_clash: some polymer chain has more than 100 atoms, or more than half its atoms, within
//     1.1 A of another polymer atom that is not its own residue or a sequence neighbour's;
//   fraction_disordered: the fraction of protein residues whose relative solvent accessibility,
//     DSSP's (each protein chain alone) averaged over a 25-residue window, exceeds 0.581.
//
//   ranking_score = 0.8 ipTM + 0.2 pTM (pTM alone for one chain) + 0.5 disordered - 100 clash
//
// The accessibility is DSSP's own method (Kabsch & Sander's dot surface as mkdssp computes it): 401
// golden-spiral dots on each atom's sphere grown by a 1.4 A probe, DSSP's radii (N 1.65, CA 1.87,
// C 1.76, O 1.4, every other heavy atom 1.8), float arithmetic, and the residue's total rounded to
// an integer before it is divided by the residue's maximum (Sander & Rost 1994).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__)
#undef LF_SCORES_X86_AVX2
#define LF_SCORES_X86_AVX2 0
#undef LF_SCORES_X86_AVX512
#define LF_SCORES_X86_AVX512 0
#else
#if !defined(LF_SCORES_X86_AVX2)
#if defined(__x86_64__) && ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define LF_SCORES_X86_AVX2 1
#else
#define LF_SCORES_X86_AVX2 0
#endif
#endif
#if !LF_SCORES_X86_AVX2
#undef LF_SCORES_X86_AVX512
#define LF_SCORES_X86_AVX512 0
#elif !defined(LF_SCORES_X86_AVX512)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
     (defined(__clang__) && __clang_major__ >= 10))
#define LF_SCORES_X86_AVX512 1
#else
#define LF_SCORES_X86_AVX512 0
#endif
#endif
#endif
#if (LF_SCORES_X86_AVX2 || LF_SCORES_X86_AVX512) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

#include "../../structure.h"

inline std::vector<ScoreAtom> scoreAtoms(const std::string& dataDir) {
  std::vector<ScoreAtom> out;
  std::ifstream tf(heldPath(dataDir + "/template.pdb"));
  if (tf) {
    // 🔴 THE CHAIN FROM THE BATCH, NOT THE PDB's ONE CHARACTER: past 62 chains (26 before) the PDB
    // wraps, and two chains sharing a letter were scored - and written to the mmCIF - as one
    out = pdbAtoms(tf, nullptr);
    const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"); int dense = (int)M.meta("batch.dense");
    const int *residue = M.i("batch.residueOfToken"), *isDna = M.i("batch.isDna"), *isRna = M.i("batch.isRna");
    const int tokens = (int)M.meta("batch.tokens");
    if (tokens <= 0 || dense <= 0) throw std::runtime_error("template.pdb needs a positive number of atom slots");
    const size_t slots = (size_t)tokens * dense;
    for (auto& a : out) {
      if (a.slot >= slots) throw std::runtime_error("template.pdb slot " + std::to_string(a.slot) + " is outside the batch");
      int token = a.slot / dense;
      a.chain = chainLabel(asym[token]);
      a.molecule = residue[token] < 0 ? 4 : isDna[token] ? 2 : isRna[token] ? 3 : 1;   // (a one-token free amino acid is not isLigand)
    }
    // ...and each ligand's and modified residue's whole code from the featuriser's components.txt (A1J91, which the
    // PDB's three columns keep as A1J); absent from an older featuriser's directory, the three columns stand
    std::ifstream cf(heldPath(dataDir + "/components.txt"));
    std::map<int, std::string> codeOf;
    for (int from, count; cf >> from >> count;) { std::string code; cf >> code; for (int k = 0; k < count; ++k) codeOf[from + k] = code; }
    for (auto& a : out) {
      auto c = codeOf.find((int)(a.slot / dense));
      if (c != codeOf.end() && c->second.compare(0, a.res.size(), a.res) == 0) a.comp = c->second;
    }
    return out;
  }
  static const char* RES[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const int* aatype = M.i("batch.aatype"); const int* names = M.i("batch.refAtomNameChars");
  const int* elem = M.i("batch.refElement"); const float* mask = M.f("batch.predDenseAtomMask");
  // (the chains as written: rf3's batch.asymId numbers its units by their ids as text, so asym N is not the Nth
  // chain of the job when its ids are out of order - batch.outputAsymId is)
  const int* chain = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"); const int* resIdx = M.i("batch.residueIndex");
  for (int t = 0; t < n; ++t) for (int k = 0; k < dense; ++k) {
    size_t i = (size_t)t * dense + k;
    if (!mask[i]) continue;
    ScoreAtom a;
    a.slot = i; a.het = false; a.icode = ' ';
    for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) a.name += (char)(ch + 32); }
    a.res = aatype[t] >= 0 && aatype[t] < 20 ? RES[aatype[t]] : "UNK"; a.comp = a.res;
    a.chain = chainLabel(chain[t]); a.seq = resIdx[t];
    a.element = elem[i] == 1 ? "H" : "C";
    out.push_back(a);
  }
  return out;
}

// Sander & Rost's maximum accessible areas (AF3's table; anything else counts as alanine)
inline float maxAccessible(char aa) {
  switch (aa) {
    case 'A': return 106.f; case 'R': return 248.f; case 'N': return 157.f; case 'D': return 163.f;
    case 'C': return 135.f; case 'Q': return 198.f; case 'E': return 194.f; case 'G': return 84.f;
    case 'H': return 184.f; case 'I': return 169.f; case 'L': return 164.f; case 'K': return 205.f;
    case 'M': return 188.f; case 'F': return 197.f; case 'P': return 136.f; case 'S': return 130.f;
    case 'T': return 142.f; case 'W': return 227.f; case 'Y': return 222.f; case 'V': return 142.f;
    default: return 106.f;
  }
}

namespace scores_detail {

// Join every started thread before propagating a launch or range failure.
template<class Work>
inline void dsspRanges(int n, int nt, const Work& work) {
  if (nt <= 1 || n < 4) { work(0, n); return; }
  std::vector<std::exception_ptr> errors(nt);
  auto run = [&](int k) {
    try { work((int)((int64_t)n * k / nt), (int)((int64_t)n * (k + 1) / nt)); }
    catch (...) { errors[k] = std::current_exception(); }
  };
  {
    struct Joined {
      std::vector<std::thread> threads;
      ~Joined() { for (auto& t : threads) t.join(); }
    } workers;
    workers.threads.reserve(nt - 1);
    for (int k = 1; k < nt; ++k) workers.threads.emplace_back(run, k);
    run(0);
  }
  for (const auto& e : errors) if (e) std::rethrow_exception(e);
}

inline int ctz32(uint32_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(m);
#else
  int c = 0;
  while ((m & 1u) == 0u) { m >>= 1; ++c; }
  return c;
#endif
}

inline int ctz64(uint64_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(m);
#else
  int c = 0;
  while ((m & 1ULL) == 0ULL) { m >>= 1; ++c; }
  return c;
#endif
}

inline int popcnt32(uint32_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(m);
#else
  int c = 0;
  while (m) { m &= m - 1u; ++c; }
  return c;
#endif
}

inline bool inGridRange(float x, float y, float z) noexcept {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
         x >= -1e12f && x <= 1e12f && y >= -1e12f && y <= 1e12f && z >= -1e12f && z <= 1e12f;
}

inline bool denseBboxFits(int64_t minX, int64_t maxX, int64_t minY, int64_t maxY, int64_t minZ, int64_t maxZ,
                          size_t maxCells, int& nx, int& ny, int& nz) noexcept {
  if (minX > maxX || minY > maxY || minZ > maxZ) return false;
  const uint64_t dx = (uint64_t)maxX - (uint64_t)minX;
  const uint64_t dy = (uint64_t)maxY - (uint64_t)minY;
  const uint64_t dz = (uint64_t)maxZ - (uint64_t)minZ;
  if (dx >= maxCells || dy >= maxCells || dz >= maxCells) return false;
  const uint64_t ux = dx + 1, uy = dy + 1, uz = dz + 1;
  if (ux > maxCells / uy) return false;
  const uint64_t uxy = ux * uy;
  if (uz > maxCells / uxy) return false;
  nx = (int)ux; ny = (int)uy; nz = (int)uz;
  return true;
}

struct CellKey {
  int64_t x = std::numeric_limits<int64_t>::min();
  int64_t y = 0;
  int64_t z = 0;
};

inline uint32_t hashCell(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ULL;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ULL;
  h ^= (uint64_t)z * 0x94d049bb133111ebULL;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return (uint32_t)h;
}

// Precomputed spatially-clustered DSSP dot tables (50 x 8-dot patches + 1 tail dot = 401 golden-spiral dots)
// pre-scaled for each of DSSP's 5 atom radii, plus exact `s += weight` prefix sums.
struct DsspTables {
  static constexpr int kNumDots = 401;
  static constexpr int kNumPatches = 50;
  static constexpr int kPadPatches = 64;
  static constexpr float kWater = 1.4f;
  static constexpr float kRadii[5] = { 1.65f, 1.87f, 1.76f, 1.4f, 1.8f };

  alignas(64) float px[5][416]{};
  alignas(64) float py[5][416]{};
  alignas(64) float pz[5][416]{};
  alignas(64) float patchCx[5][kPadPatches]{};
  alignas(64) float patchCy[5][kPadPatches]{};
  alignas(64) float patchCz[5][kPadPatches]{};
  alignas(64) float patchRad[5][kPadPatches]{};
  float sumWeight[kNumDots + 1]{};

  DsspTables() {
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2, kPI = 3.141592653589793238462643383279502884f;
    std::array<float, kNumDots> ux{}, uy{}, uz{};
    for (int i = -N; i <= N; ++i) {
      const int idx = i + N;
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      ux[idx] = std::sin(lon) * std::cos(lat);
      uy[idx] = std::cos(lon) * std::cos(lat);
      uz[idx] = std::sin(lat);
    }
    std::array<uint8_t, kNumDots> used{};
    std::array<int, kNumDots> order{};
    int outIdx = 0;
    for (int g = 0; g < kNumPatches; ++g) {
      int seed = -1;
      float minZ = 1e9f;
      for (int i = 0; i < kNumDots; ++i) {
        if (!used[i] && uz[i] < minZ) { minZ = uz[i]; seed = i; }
      }
      used[seed] = 1;
      order[outIdx++] = seed;
      const float sx = ux[seed], sy = uy[seed], sz = uz[seed];
      for (int k = 1; k < 8; ++k) {
        int best = -1;
        float bestD2 = 1e9f;
        for (int i = 0; i < kNumDots; ++i) {
          if (used[i]) continue;
          const float dx = ux[i] - sx, dy = uy[i] - sy, dz = uz[i] - sz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < bestD2) { bestD2 = d2; best = i; }
        }
        used[best] = 1;
        order[outIdx++] = best;
      }
    }
    for (int i = 0; i < kNumDots; ++i) if (!used[i]) order[outIdx++] = i;

    for (int r = 0; r < 5; ++r) {
      const float radius = kRadii[r] + kWater;
      for (int i = 0; i < kNumDots; ++i) {
        const int orig = order[i];
        px[r][i] = ux[orig] * radius;
        py[r][i] = uy[orig] * radius;
        pz[r][i] = uz[orig] * radius;
      }
      for (int g = 0; g < kNumPatches; ++g) {
        float mx = 0.f, my = 0.f, mz = 0.f;
        for (int k = 0; k < 8; ++k) { mx += px[r][g * 8 + k]; my += py[r][g * 8 + k]; mz += pz[r][g * 8 + k]; }
        mx *= 0.125f; my *= 0.125f; mz *= 0.125f;
        float maxD2 = 0.f;
        for (int k = 0; k < 8; ++k) {
          const float dx = px[r][g * 8 + k] - mx, dy = py[r][g * 8 + k] - my, dz = pz[r][g * 8 + k] - mz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > maxD2) maxD2 = d2;
        }
        patchCx[r][g] = mx; patchCy[r][g] = my; patchCz[r][g] = mz;
        // Conservative safety margin (>1000x float32 rounding error) guarantees 0-ULP exact culling.
        patchRad[r][g] = std::sqrt(maxD2) + 1e-3f;
      }
      for (int g = kNumPatches; g < kPadPatches; ++g) {
        patchCx[r][g] = 0.f; patchCy[r][g] = 0.f; patchCz[r][g] = 0.f; patchRad[r][g] = 0.f;
      }
    }
    const float weight = (4 * 3.141592653589793238462643383279502884f) / 401;
    float s = 0.f;
    sumWeight[0] = 0.f;
    for (int i = 1; i <= kNumDots; ++i) { s += weight; sumWeight[i] = s; }
  }
};

inline const DsspTables& dsspTables() {
  static const DsspTables tbl;
  return tbl;
}

struct DsspCand { float x, y, z, r, r2, d2; };

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define LF_SCORES_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define LF_SCORES_NO_CONTRACT
#endif

LF_SCORES_NO_CONTRACT
inline void gatherDsspSliceScalar(const float* ox, const float* oy, const float* oz,
                                  const float* orw, const float* orw2,
                                  int bBeg, int bEnd, float ax, float ay, float az, float arw,
                                  std::vector<DsspCand>& nearC, std::vector<DsspCand>& farC) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int j = bBeg; j < bEnd; ++j) {
    const float ex = ox[j] - ax, ey = oy[j] - ay, ez = oz[j] - az;
    const float d2 = ex * ex + ey * ey + ez * ez;
    const float test = arw + orw[j];
    if (d2 < test * test && d2 > 0.0001f)
      (d2 < 16.0f ? nearC : farC).push_back({ ex, ey, ez, orw[j], orw2[j], d2 });
  }
}

LF_SCORES_NO_CONTRACT
inline int countFreeDotsScalar(int radIdx, const DsspCand* cands, int nCands) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const DsspTables& T = dsspTables();
  if (nCands == 0) return DsspTables::kNumDots;
  const float* dx = T.px[radIdx];
  const float* dy = T.py[radIdx];
  const float* dz = T.pz[radIdx];
  const float* pcx = T.patchCx[radIdx];
  const float* pcy = T.patchCy[radIdx];
  const float* pcz = T.patchCz[radIdx];
  const float* prad = T.patchRad[radIdx];

  uint8_t alive[DsspTables::kNumPatches];
  std::memset(alive, 0xFF, sizeof alive);
  uint64_t active = (1ULL << DsspTables::kNumPatches) - 1ULL;
  bool tailFree = true;
  const float tx = dx[400], ty = dy[400], tz = dz[400];

  for (int ci = 0; ci < nCands && (active != 0ULL || tailFree); ++ci) {
    const DsspCand& c = cands[ci];
    const float cx = c.x, cy = c.y, cz = c.z, cr = c.r, cr2 = c.r2;
    if (tailFree) {
      const float ex = tx - cx, ey = ty - cy, ez = tz - cz;
      tailFree = cr2 < ex * ex + ey * ey + ez * ez;
    }
    uint64_t rem = active;
    while (rem) {
      const int g = ctz64(rem);
      rem &= rem - 1ULL;
      const float exm = pcx[g] - cx, eym = pcy[g] - cy, ezm = pcz[g] - cz;
      const float dm2 = exm * exm + eym * eym + ezm * ezm;
      const float delta = prad[g];
      const float farR = cr + delta;
      if (dm2 > farR * farR) continue;
      const float nearR = cr - delta;
      if (nearR > 0.f && dm2 < nearR * nearR) {
        alive[g] = 0;
        active &= ~(1ULL << g);
        continue;
      }
      uint32_t m = alive[g];
      uint32_t nextM = m;
      const int base = g * 8;
      while (m) {
        const int bit = ctz32(m);
        m &= m - 1u;
        const int idx = base + bit;
        const float ex = dx[idx] - cx, ey = dy[idx] - cy, ez = dz[idx] - cz;
        if (!(cr2 < ex * ex + ey * ey + ez * ez)) nextM &= ~(1u << bit);
      }
      alive[g] = (uint8_t)nextM;
      if (nextM == 0u) active &= ~(1ULL << g);
    }
  }
  int freeCount = tailFree ? 1 : 0;
  uint64_t rem = active;
  while (rem) {
    const int g = ctz64(rem);
    rem &= rem - 1ULL;
    freeCount += popcnt32((uint32_t)alive[g]);
  }
  return freeCount;
}

#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
inline bool scoresHasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}

__attribute__((target("avx2"))) LF_SCORES_NO_CONTRACT
inline void gatherDsspSliceAvx2(const float* ox, const float* oy, const float* oz,
                                const float* orw, const float* orw2,
                                int bBeg, int bEnd, float ax, float ay, float az, float arw,
                                std::vector<DsspCand>& nearC, std::vector<DsspCand>& farC) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256 vax = _mm256_set1_ps(ax), vay = _mm256_set1_ps(ay), vaz = _mm256_set1_ps(az);
  const __m256 varw = _mm256_set1_ps(arw), vMin = _mm256_set1_ps(0.0001f);
  int j = bBeg;
  for (; j + 8 <= bEnd; j += 8) {
    const __m256 ex = _mm256_sub_ps(_mm256_loadu_ps(ox + j), vax);
    const __m256 ey = _mm256_sub_ps(_mm256_loadu_ps(oy + j), vay);
    const __m256 ez = _mm256_sub_ps(_mm256_loadu_ps(oz + j), vaz);
    const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
    const __m256 test = _mm256_add_ps(varw, _mm256_loadu_ps(orw + j));
    const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(test, test), _CMP_LT_OQ),
                                    _mm256_cmp_ps(d2, vMin, _CMP_GT_OQ));
    uint32_t m = (uint32_t)_mm256_movemask_ps(ok);
    while (m) {
      const int lane = ctz32(m);
      m &= m - 1u;
      const int k = j + lane;
      const float dx = ox[k] - ax, dy = oy[k] - ay, dz = oz[k] - az;
      const float dd = dx * dx + dy * dy + dz * dz;
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[k], orw2[k], dd });
    }
  }
  for (; j < bEnd; ++j) {
    const float dx = ox[j] - ax, dy = oy[j] - ay, dz = oz[j] - az;
    const float dd = dx * dx + dy * dy + dz * dz;
    const float test = arw + orw[j];
    if (dd < test * test && dd > 0.0001f)
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[j], orw2[j], dd });
  }
}

// target("avx2") with fp-contract=off ensures mulps + addps matches scalar IEEE-754 rounding bit-for-bit.
__attribute__((target("avx2"))) LF_SCORES_NO_CONTRACT
inline int countFreeDotsAvx2(int radIdx, const DsspCand* cands, int nCands) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const DsspTables& T = dsspTables();
  if (nCands == 0) return DsspTables::kNumDots;
  const float* dx = T.px[radIdx];
  const float* dy = T.py[radIdx];
  const float* dz = T.pz[radIdx];
  const float* pcx = T.patchCx[radIdx];
  const float* pcy = T.patchCy[radIdx];
  const float* pcz = T.patchCz[radIdx];
  const float* prad = T.patchRad[radIdx];

  alignas(32) uint32_t aliveMask[DsspTables::kNumPatches * 8];
  std::memset(aliveMask, 0xFF, sizeof aliveMask);
  uint64_t active = (1ULL << DsspTables::kNumPatches) - 1ULL;
  bool tailFree = true;
  const float tx = dx[400], ty = dy[400], tz = dz[400];
  const __m256 vZero = _mm256_setzero_ps();

  for (int ci = 0; ci < nCands && (active != 0ULL || tailFree); ++ci) {
    const DsspCand& c = cands[ci];
    const float cx = c.x, cy = c.y, cz = c.z, cr = c.r, cr2 = c.r2;
    if (tailFree) {
      const float ex = tx - cx, ey = ty - cy, ez = tz - cz;
      tailFree = cr2 < ex * ex + ey * ey + ez * ez;
    }
    if (active == 0ULL) continue;
    const __m256 vcx = _mm256_set1_ps(cx), vcy = _mm256_set1_ps(cy), vcz = _mm256_set1_ps(cz);
    const __m256 vcr = _mm256_set1_ps(cr), vcr2 = _mm256_set1_ps(cr2);
    uint64_t killBits = 0ULL, hitBits = 0ULL;
    for (int blk = 0; blk < 7; ++blk) {
      const uint32_t blkAct = (uint32_t)((active >> (blk * 8)) & 0xFFu);
      if (blkAct == 0u) continue;
      const int g0 = blk * 8;
      const __m256 ex = _mm256_sub_ps(_mm256_load_ps(pcx + g0), vcx);
      const __m256 ey = _mm256_sub_ps(_mm256_load_ps(pcy + g0), vcy);
      const __m256 ez = _mm256_sub_ps(_mm256_load_ps(pcz + g0), vcz);
      const __m256 dm2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
      const __m256 pr = _mm256_load_ps(prad + g0);
      const __m256 farR = _mm256_add_ps(vcr, pr);
      const uint32_t hit = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(dm2, _mm256_mul_ps(farR, farR), _CMP_LE_OQ)) & blkAct;
      if (hit == 0u) continue;
      const __m256 nearR = _mm256_max_ps(_mm256_sub_ps(vcr, pr), vZero);
      const uint32_t kill = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(dm2, _mm256_mul_ps(nearR, nearR), _CMP_LT_OQ)) & hit;
      killBits |= (uint64_t)kill << (blk * 8);
      hitBits |= (uint64_t)(hit & ~kill) << (blk * 8);
    }
    active &= ~killBits;
    while (hitBits) {
      const int g = ctz64(hitBits);
      hitBits &= hitBits - 1ULL;
      const int base = g * 8;
      const __m256 ex = _mm256_sub_ps(_mm256_load_ps(dx + base), vcx);
      const __m256 ey = _mm256_sub_ps(_mm256_load_ps(dy + base), vcy);
      const __m256 ez = _mm256_sub_ps(_mm256_load_ps(dz + base), vcz);
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
      const __m256 next = _mm256_and_ps(_mm256_load_ps((const float*)(aliveMask + base)), _mm256_cmp_ps(vcr2, d2, _CMP_LT_OQ));
      if (_mm256_testz_ps(next, next)) active &= ~(1ULL << g);
      else _mm256_store_ps((float*)(aliveMask + base), next);
    }
  }
  int freeCount = tailFree ? 1 : 0;
  uint64_t rem = active;
  while (rem) {
    const int g = ctz64(rem);
    rem &= rem - 1ULL;
    freeCount += popcnt32((uint32_t)_mm256_movemask_ps(_mm256_load_ps((const float*)(aliveMask + g * 8))));
  }
  return freeCount;
}
#endif

#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
inline bool scoresHasAvx512F() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx512f") != 0;
  }();
  return yes;
}

__attribute__((target("avx512f"))) LF_SCORES_NO_CONTRACT
inline void gatherDsspSliceAvx512(const float* ox, const float* oy, const float* oz,
                                  const float* orw, const float* orw2,
                                  int bBeg, int bEnd, float ax, float ay, float az, float arw,
                                  std::vector<DsspCand>& nearC, std::vector<DsspCand>& farC) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512 vax = _mm512_set1_ps(ax), vay = _mm512_set1_ps(ay), vaz = _mm512_set1_ps(az);
  const __m512 varw = _mm512_set1_ps(arw), vMin = _mm512_set1_ps(0.0001f);
  int j = bBeg;
  for (; j + 16 <= bEnd; j += 16) {
    const __m512 ex = _mm512_sub_ps(_mm512_loadu_ps(ox + j), vax);
    const __m512 ey = _mm512_sub_ps(_mm512_loadu_ps(oy + j), vay);
    const __m512 ez = _mm512_sub_ps(_mm512_loadu_ps(oz + j), vaz);
    const __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
    const __m512 test = _mm512_add_ps(varw, _mm512_loadu_ps(orw + j));
    uint32_t m = (uint32_t)(_mm512_cmp_ps_mask(d2, _mm512_mul_ps(test, test), _CMP_LT_OQ) &
                            _mm512_cmp_ps_mask(d2, vMin, _CMP_GT_OQ));
    while (m) {
      const int lane = ctz32(m);
      m &= m - 1u;
      const int k = j + lane;
      const float dx = ox[k] - ax, dy = oy[k] - ay, dz = oz[k] - az;
      const float dd = dx * dx + dy * dy + dz * dz;
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[k], orw2[k], dd });
    }
  }
  const int rem = bEnd - j;
  if (rem >= 4) {
    const __mmask16 km = (uint16_t)((1u << rem) - 1u);
    const __m512 ex = _mm512_sub_ps(_mm512_maskz_loadu_ps(km, ox + j), vax);
    const __m512 ey = _mm512_sub_ps(_mm512_maskz_loadu_ps(km, oy + j), vay);
    const __m512 ez = _mm512_sub_ps(_mm512_maskz_loadu_ps(km, oz + j), vaz);
    const __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
    const __m512 test = _mm512_add_ps(varw, _mm512_maskz_loadu_ps(km, orw + j));
    uint32_t m = (uint32_t)(_mm512_mask_cmp_ps_mask(km, d2, _mm512_mul_ps(test, test), _CMP_LT_OQ) &
                            _mm512_mask_cmp_ps_mask(km, d2, vMin, _CMP_GT_OQ));
    while (m) {
      const int lane = ctz32(m);
      m &= m - 1u;
      const int k = j + lane;
      const float dx = ox[k] - ax, dy = oy[k] - ay, dz = oz[k] - az;
      const float dd = dx * dx + dy * dy + dz * dz;
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[k], orw2[k], dd });
    }
    return;
  }
  for (; j < bEnd; ++j) {
    const float dx = ox[j] - ax, dy = oy[j] - ay, dz = oz[j] - az;
    const float dd = dx * dx + dy * dy + dz * dz;
    const float test = arw + orw[j];
    if (dd < test * test && dd > 0.0001f)
      (dd < 16.0f ? nearC : farC).push_back({ dx, dy, dz, orw[j], orw2[j], dd });
  }
}

// 16-wide AVX-512F patch & dot culling using compact 50-byte uint16_t[25] alive masks.
__attribute__((target("avx512f"))) LF_SCORES_NO_CONTRACT
inline int countFreeDotsAvx512(int radIdx, const DsspCand* cands, int nCands) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const DsspTables& T = dsspTables();
  if (nCands == 0) return DsspTables::kNumDots;
  const float* dx = T.px[radIdx];
  const float* dy = T.py[radIdx];
  const float* dz = T.pz[radIdx];
  const float* pcx = T.patchCx[radIdx];
  const float* pcy = T.patchCy[radIdx];
  const float* pcz = T.patchCz[radIdx];
  const float* prad = T.patchRad[radIdx];

  static_assert(DsspTables::kNumPatches == 50 && DsspTables::kPadPatches == 64 &&
                DsspTables::kNumDots == 401, "AVX-512 uses 25 dot pairs and one scalar tail");
  uint16_t alivePair[DsspTables::kNumPatches / 2];
  std::memset(alivePair, 0xFF, sizeof alivePair);
  uint64_t active = (1ULL << DsspTables::kNumPatches) - 1ULL;
  bool tailFree = true;
  const float tx = dx[400], ty = dy[400], tz = dz[400];
  const __m512 vZero = _mm512_setzero_ps();

  for (int ci = 0; ci < nCands && (active != 0ULL || tailFree); ++ci) {
    const DsspCand& c = cands[ci];
    const float cx = c.x, cy = c.y, cz = c.z, cr = c.r, cr2 = c.r2;
    if (tailFree) {
      const float ex = tx - cx, ey = ty - cy, ez = tz - cz;
      tailFree = cr2 < ex * ex + ey * ey + ez * ez;
    }
    if (active == 0ULL) continue;
    const __m512 vcx = _mm512_set1_ps(cx), vcy = _mm512_set1_ps(cy), vcz = _mm512_set1_ps(cz);
    const __m512 vcr = _mm512_set1_ps(cr), vcr2 = _mm512_set1_ps(cr2);
    uint64_t killBits = 0ULL, hitBits = 0ULL;
    for (int blk = 0; blk < 4; ++blk) {
      const uint32_t blkAct = (uint32_t)((active >> (blk * 16)) & 0xFFFFu);
      if (blkAct == 0u) continue;
      const int g0 = blk * 16;
      const __m512 ex = _mm512_sub_ps(_mm512_load_ps(pcx + g0), vcx);
      const __m512 ey = _mm512_sub_ps(_mm512_load_ps(pcy + g0), vcy);
      const __m512 ez = _mm512_sub_ps(_mm512_load_ps(pcz + g0), vcz);
      const __m512 dm2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
      const __m512 pr = _mm512_load_ps(prad + g0);
      const __m512 farR = _mm512_add_ps(vcr, pr);
      const uint32_t hit = (uint32_t)_mm512_mask_cmp_ps_mask((__mmask16)blkAct, dm2, _mm512_mul_ps(farR, farR), _CMP_LE_OQ);
      if (hit == 0u) continue;
      const __m512 nearR = _mm512_max_ps(_mm512_sub_ps(vcr, pr), vZero);
      const uint32_t kill = (uint32_t)_mm512_mask_cmp_ps_mask((__mmask16)hit, dm2, _mm512_mul_ps(nearR, nearR), _CMP_LT_OQ);
      killBits |= (uint64_t)kill << (blk * 16);
      hitBits |= (uint64_t)(hit & ~kill) << (blk * 16);
    }
    if (killBits) {
      active &= ~killBits;
      uint64_t kb = killBits;
      while (kb) {
        const int g = ctz64(kb);
        kb &= kb - 1ULL;
        const int p = g >> 1;
        alivePair[p] &= (g & 1) ? 0x00FFu : 0xFF00u;
      }
    }
    while (hitBits) {
      const int g = ctz64(hitBits);
      const int p = g >> 1;
      hitBits &= ~(3ULL << (p * 2));
      const int base = p * 16;
      const __m512 ex = _mm512_sub_ps(_mm512_load_ps(dx + base), vcx);
      const __m512 ey = _mm512_sub_ps(_mm512_load_ps(dy + base), vcy);
      const __m512 ez = _mm512_sub_ps(_mm512_load_ps(dz + base), vcz);
      const __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
      const uint16_t prev = alivePair[p];
      const uint16_t next = (uint16_t)_mm512_mask_cmp_ps_mask((__mmask16)prev, vcr2, d2, _CMP_LT_OQ);
      alivePair[p] = next;
      if ((next & 0x00FFu) == 0u) active &= ~(1ULL << (p * 2));
      if ((next & 0xFF00u) == 0u) active &= ~(1ULL << (p * 2 + 1));
    }
  }
  int freeCount = tailFree ? 1 : 0;
  uint64_t rem = active;
  while (rem) {
    const int g = ctz64(rem);
    const int p = g >> 1;
    rem &= ~(3ULL << (p * 2));
    freeCount += popcnt32((uint32_t)alivePair[p]);
  }
  return freeCount;
}
#endif

#undef LF_SCORES_NO_CONTRACT

inline int evalDsspCands(uint8_t radIdx, std::vector<DsspCand>& nearC, const std::vector<DsspCand>& farC,
                         bool useAvx2, bool useAvx512 = false) noexcept {
  // nearest first, as DSSP (partitioned at d2 < 16 so nearest occluders kill buried patches first)
  if (nearC.size() > 1) {
    for (size_t a = 1; a < nearC.size(); ++a) {
      const DsspCand key = nearC[a];
      size_t b = a;
      while (b > 0 && nearC[b - 1].d2 > key.d2) { nearC[b] = nearC[b - 1]; --b; }
      nearC[b] = key;
    }
  }
  nearC.insert(nearC.end(), farC.begin(), farC.end());
  if (nearC.empty()) return DsspTables::kNumDots;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  if (useAvx512) return countFreeDotsAvx512(radIdx, nearC.data(), (int)nearC.size());
#else
  (void)useAvx512;
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2) return countFreeDotsAvx2(radIdx, nearC.data(), (int)nearC.size());
#else
  (void)useAvx2;
#endif
  return countFreeDotsScalar(radIdx, nearC.data(), (int)nearC.size());
}

#define LF_SCORES_HASCLASH_SIMD 1
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define LF_SCORES_CLASH_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define LF_SCORES_CLASH_NO_CONTRACT
#endif
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define LF_SCORES_CLASH_INLINE __attribute__((always_inline)) inline
#else
#define LF_SCORES_CLASH_INLINE inline
#endif

LF_SCORES_CLASH_NO_CONTRACT
inline float pdbRoundFallback(float v) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (!std::isfinite(v) || std::fabs(v) >= 8388608.0f) return v;
  char b[32];
  std::snprintf(b, sizeof b, "%.3f", (double)v);
  return std::strtof(b, nullptr);
}

LF_SCORES_CLASH_NO_CONTRACT
inline float pdbRoundScalarFast(float v) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (!std::isfinite(v) || std::fabs(v) >= 8388608.0f) return v;
  const double dv = (double)v;
  if (dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 1000.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const double n = frac > 0.5 ? fl + 1.0 : fl;
      const float r = (float)(n / 1000.0);
      return std::signbit(dv) ? -r : r;
    }
  }
  char b[32];
  std::snprintf(b, sizeof b, "%.3f", dv);
  return std::strtof(b, nullptr);
}

inline void pdbRoundArrayScalar(float* dst, int n) {
  for (int i = 0; i < n; ++i) dst[i] = pdbRoundScalarFast(dst[i]);
}

LF_SCORES_CLASH_NO_CONTRACT
inline double distSqNoContract(double ax, double ay, double az, float bx, float by, float bz) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const double ex = ax - (double)bx;
  const double ey = ay - (double)by;
  const double ez = az - (double)bz;
  return (ex * ex + ey * ey) + ez * ez;
}

LF_SCORES_CLASH_NO_CONTRACT
inline int gridFloorCoordsScalar(const float* px, const float* py, const float* pz, int n, double cellW,
                                 int64_t* cx, int64_t* cy, int64_t* cz, uint8_t* inGrid,
                                 std::vector<int>& outliers,
                                 int64_t& minX, int64_t& maxX,
                                 int64_t& minY, int64_t& maxY,
                                 int64_t& minZ, int64_t& maxZ) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  int nGrid = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i])) continue;
    if (!inGridRange(px[i], py[i], pz[i])) { outliers.push_back(i); continue; }
    const int64_t x0 = (int64_t)std::floor((double)px[i] / cellW);
    const int64_t y0 = (int64_t)std::floor((double)py[i] / cellW);
    const int64_t z0 = (int64_t)std::floor((double)pz[i] / cellW);
    cx[i] = x0; cy[i] = y0; cz[i] = z0; inGrid[i] = 1; ++nGrid;
    if (x0 < minX) minX = x0;
    if (x0 > maxX) maxX = x0;
    if (y0 < minY) minY = y0;
    if (y0 > maxY) maxY = y0;
    if (z0 < minZ) minZ = z0;
    if (z0 > maxZ) maxZ = z0;
  }
  return nGrid;
}

inline bool recordClashChainPair(uint64_t* close, int nc, const size_t* sizes,
                                 bool inclusive, int rf3Samples, int a, int b) noexcept {
  const uint64_t c = ++close[(size_t)a * (size_t)nc + (size_t)b];
  if (rf3Samples > 0) return c > 100 || (double)c / (rf3Samples + 1e-6) > 0.5;
  const double ratio = (double)c / (double)std::min(sizes[a], sizes[b]);
  return inclusive ? (c >= 100 || ratio >= 0.5) : (c > 100 || ratio > 0.5);
}

LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashSlabScalar(const float* ox, const float* oy, const float* oz,
                               const int* och, const int* osq,
                               int bBeg, int bEnd,
                               double ax, double ay, double az,
                               int ach, int asq, double R2) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int j = bBeg; j < bEnd; ++j) {
    if (ach == och[j] && std::abs((int64_t)asq - (int64_t)osq[j]) <= 1) continue;
    const double ex = ax - (double)ox[j];
    const double ey = ay - (double)oy[j];
    const double ez = az - (double)oz[j];
    if ((ex * ex + ey * ey) + ez * ez <= R2) return true;
  }
  return false;
}

LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashChainPairsSlabScalar(const float* ox, const float* oy, const float* oz,
                                         const int* och, int bBeg, int bEnd,
                                         double ax, double ay, double az,
                                         int ach, double R2,
                                         uint64_t* close, int nc, const size_t* sizes,
                                         bool inclusive, int rf3Samples) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int j = bBeg; j < bEnd; ++j) {
    const int bch = och[j];
    if (bch <= ach) continue;
    const double ex = ax - (double)ox[j];
    const double ey = ay - (double)oy[j];
    const double ez = az - (double)oz[j];
    if ((ex * ex + ey * ey) + ez * ez < R2 &&
        recordClashChainPair(close, nc, sizes, inclusive, rf3Samples, ach, bch))
      return true;
  }
  return false;
}

LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashDenseScalar(int nx, int ny, int nz, const int* off,
                                const float* ox, const float* oy, const float* oz,
                                const int* och, const int* osq,
                                double R2, size_t* chainClash, const size_t* chainTotal) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int ix = 0; ix < nx; ++ix) {
    const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
    for (int iy = 0; iy < ny; ++iy) {
      const int rowBase = (ix * ny + iy) * nz;
      if (off[rowBase] == off[rowBase + nz]) continue;
      const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
      for (int iz = 0; iz < nz; ++iz) {
        const int aBeg = off[rowBase + iz], aEnd = off[rowBase + iz + 1];
        if (aBeg == aEnd) continue;
        const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
        int slices[9][2];
        int nSlices = 0;
        {
          const int bBeg = off[rowBase + z0], bEnd = off[rowBase + z1 + 1];
          if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
        }
        for (int jx = x0; jx <= x1; ++jx) {
          for (int jy = y0; jy <= y1; ++jy) {
            if (jx == ix && jy == iy) continue;
            const int bBase = (jx * ny + jy) * nz;
            const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
            if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
          }
        }
        for (int i = aBeg; i < aEnd; ++i) {
          const double ax = (double)ox[i], ay = (double)oy[i], az = (double)oz[i];
          const int ach = och[i], asq = osq[i];
          bool cl = false;
          for (int s = 0; s < nSlices; ++s) {
            if (hasClashSlabScalar(ox, oy, oz, och, osq, slices[s][0], slices[s][1], ax, ay, az, ach, asq, R2)) {
              cl = true;
              break;
            }
          }
          if (cl) {
            const size_t cnt = ++chainClash[(size_t)ach];
            if (cnt > 100 || (double)cnt / (double)chainTotal[(size_t)ach] > 0.5) return true;
          }
        }
      }
    }
  }
  return false;
}

LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashChainPairsDenseScalar(int nx, int ny, int nz, const int* off,
                                          const int* cellMinCh, const int* cellMaxCh,
                                          const float* ox, const float* oy, const float* oz,
                                          const int* och, double R2,
                                          uint64_t* close, int nc, const size_t* sizes,
                                          bool inclusive, int rf3Samples) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int ix = 0; ix < nx; ++ix) {
    const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
    for (int iy = 0; iy < ny; ++iy) {
      const int rowBase = (ix * ny + iy) * nz;
      if (off[rowBase] == off[rowBase + nz]) continue;
      const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
      for (int iz = 0; iz < nz; ++iz) {
        const int cell = rowBase + iz;
        const int aBeg = off[cell], aEnd = off[cell + 1];
        if (aBeg == aEnd) continue;
        const int cMinCh = cellMinCh[cell];
        if (cMinCh >= nc - 1) continue;
        const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
        int slices[9][3];
        int nSlices = 0;
        for (int jx = x0; jx <= x1; ++jx) {
          for (int jy = y0; jy <= y1; ++jy) {
            const int bBase = (jx * ny + jy) * nz;
            const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
            if (bBeg == bEnd) continue;
            int slabMax = -1;
            for (int kz = z0; kz <= z1; ++kz) {
              const int cm = cellMaxCh[bBase + kz];
              if (cm > slabMax) slabMax = cm;
            }
            if (slabMax <= cMinCh) continue;
            slices[nSlices][0] = bBeg;
            slices[nSlices][1] = bEnd;
            slices[nSlices][2] = slabMax;
            ++nSlices;
          }
        }
        if (nSlices == 0) continue;
        for (int i = aBeg; i < aEnd; ++i) {
          const int ach = och[i];
          if (ach >= nc - 1) continue;
          const double ax = (double)ox[i], ay = (double)oy[i], az = (double)oz[i];
          for (int s = 0; s < nSlices; ++s) {
            if (slices[s][2] <= ach) continue;
            if (hasClashChainPairsSlabScalar(ox, oy, oz, och, slices[s][0], slices[s][1],
                                             ax, ay, az, ach, R2, close, nc, sizes, inclusive, rf3Samples))
              return true;
          }
        }
      }
    }
  }
  return false;
}

#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline void pdbRoundArrayAvx2(float* dst, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vAbs64 = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  const __m256d vMaxFast = _mm256_set1_pd(1e6);
  const __m256d v1000 = _mm256_set1_pd(1000.0);
  const __m256d vHalf = _mm256_set1_pd(0.5);
  const __m256d vEps = _mm256_set1_pd(1e-5);
  const __m256d vOne = _mm256_set1_pd(1.0);
  const __m128i vSign32 = _mm_set1_epi32((int)0x80000000u);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m128 vf = _mm_loadu_ps(dst + i);
    const __m256d dv = _mm256_cvtps_pd(vf);
    const __m256d absDv = _mm256_and_pd(dv, vAbs64);
    const __m256d inRange = _mm256_cmp_pd(absDv, vMaxFast, _CMP_LE_OQ);
    const __m256d scaled = _mm256_mul_pd(absDv, v1000);
    const __m256d fl = _mm256_floor_pd(scaled);
    const __m256d frac = _mm256_sub_pd(scaled, fl);
    const __m256d diffHalf = _mm256_and_pd(_mm256_sub_pd(frac, vHalf), vAbs64);
    const __m256d fastVec = _mm256_and_pd(inRange, _mm256_cmp_pd(diffHalf, vEps, _CMP_GE_OQ));
    const uint32_t fast = (uint32_t)_mm256_movemask_pd(fastVec);
    const __m256d gtHalf = _mm256_cmp_pd(frac, vHalf, _CMP_GT_OQ);
    const __m256d vn = _mm256_add_pd(fl, _mm256_and_pd(gtHalf, vOne));
    const __m128 vr = _mm256_cvtpd_ps(_mm256_div_pd(vn, v1000));
    const __m128i res = _mm_or_si128(_mm_castps_si128(vr), _mm_and_si128(_mm_castps_si128(vf), vSign32));
    if (fast == 0xFu) {
      _mm_storeu_ps(dst + i, _mm_castsi128_ps(res));
    } else {
      alignas(16) float orig[4];
      _mm_store_ps(orig, vf);
      _mm_storeu_ps(dst + i, _mm_castsi128_ps(res));
      uint32_t slow = (~fast) & 0xFu;
      while (slow) {
        const int lane = ctz32(slow);
        slow &= slow - 1u;
        dst[i + lane] = pdbRoundFallback(orig[lane]);
      }
    }
  }
  for (; i < n; ++i) dst[i] = pdbRoundScalarFast(dst[i]);
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline int gridFloorCoordsAvx2(const float* px, const float* py, const float* pz, int n, double cellW,
                               int64_t* cx, int64_t* cy, int64_t* cz, uint8_t* inGrid,
                               std::vector<int>& outliers,
                               int64_t& minX, int64_t& maxX,
                               int64_t& minY, int64_t& maxY,
                               int64_t& minZ, int64_t& maxZ) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vAbs64 = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  const __m256d vLim32 = _mm256_set1_pd(1e9);
  const __m256d vCellW = _mm256_set1_pd(cellW);
  __m128i vMinX = _mm_set1_epi32(std::numeric_limits<int>::max());
  __m128i vMaxX = _mm_set1_epi32(std::numeric_limits<int>::min());
  __m128i vMinY = vMinX, vMaxY = vMaxX, vMinZ = vMinX, vMaxZ = vMaxX;
  bool anySimd = false;
  int nGrid = 0;
  int i = 0;
  const uint32_t ones4 = 0x01010101u;
  for (; i + 4 <= n; i += 4) {
    const __m256d dx = _mm256_cvtps_pd(_mm_loadu_ps(px + i));
    const __m256d dy = _mm256_cvtps_pd(_mm_loadu_ps(py + i));
    const __m256d dz = _mm256_cvtps_pd(_mm_loadu_ps(pz + i));
    const __m256d ok = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(_mm256_and_pd(dx, vAbs64), vLim32, _CMP_LE_OQ),
                      _mm256_cmp_pd(_mm256_and_pd(dy, vAbs64), vLim32, _CMP_LE_OQ)),
        _mm256_cmp_pd(_mm256_and_pd(dz, vAbs64), vLim32, _CMP_LE_OQ));
    if (_mm256_movemask_pd(ok) == 0xF) {
      const __m128i ix = _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_div_pd(dx, vCellW)));
      const __m128i iy = _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_div_pd(dy, vCellW)));
      const __m128i iz = _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_div_pd(dz, vCellW)));
      vMinX = _mm_min_epi32(vMinX, ix); vMaxX = _mm_max_epi32(vMaxX, ix);
      vMinY = _mm_min_epi32(vMinY, iy); vMaxY = _mm_max_epi32(vMaxY, iy);
      vMinZ = _mm_min_epi32(vMinZ, iz); vMaxZ = _mm_max_epi32(vMaxZ, iz);
      _mm256_storeu_si256((__m256i*)(cx + i), _mm256_cvtepi32_epi64(ix));
      _mm256_storeu_si256((__m256i*)(cy + i), _mm256_cvtepi32_epi64(iy));
      _mm256_storeu_si256((__m256i*)(cz + i), _mm256_cvtepi32_epi64(iz));
      std::memcpy(inGrid + i, &ones4, 4);
      nGrid += 4;
      anySimd = true;
    } else {
      for (int k = i; k < i + 4; ++k) {
        if (!std::isfinite(px[k]) || !std::isfinite(py[k]) || !std::isfinite(pz[k])) continue;
        if (!inGridRange(px[k], py[k], pz[k])) { outliers.push_back(k); continue; }
        const int64_t x0 = (int64_t)std::floor((double)px[k] / cellW);
        const int64_t y0 = (int64_t)std::floor((double)py[k] / cellW);
        const int64_t z0 = (int64_t)std::floor((double)pz[k] / cellW);
        cx[k] = x0; cy[k] = y0; cz[k] = z0; inGrid[k] = 1; ++nGrid;
        if (x0 < minX) minX = x0;
        if (x0 > maxX) maxX = x0;
        if (y0 < minY) minY = y0;
        if (y0 > maxY) maxY = y0;
        if (z0 < minZ) minZ = z0;
        if (z0 > maxZ) maxZ = z0;
      }
    }
  }
  if (anySimd) {
    alignas(16) int tmp[4];
    _mm_store_si128((__m128i*)tmp, vMinX); for (int k = 0; k < 4; ++k) if (tmp[k] < minX) minX = tmp[k];
    _mm_store_si128((__m128i*)tmp, vMaxX); for (int k = 0; k < 4; ++k) if (tmp[k] > maxX) maxX = tmp[k];
    _mm_store_si128((__m128i*)tmp, vMinY); for (int k = 0; k < 4; ++k) if (tmp[k] < minY) minY = tmp[k];
    _mm_store_si128((__m128i*)tmp, vMaxY); for (int k = 0; k < 4; ++k) if (tmp[k] > maxY) maxY = tmp[k];
    _mm_store_si128((__m128i*)tmp, vMinZ); for (int k = 0; k < 4; ++k) if (tmp[k] < minZ) minZ = tmp[k];
    _mm_store_si128((__m128i*)tmp, vMaxZ); for (int k = 0; k < 4; ++k) if (tmp[k] > maxZ) maxZ = tmp[k];
  }
  for (; i < n; ++i) {
    if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i])) continue;
    if (!inGridRange(px[i], py[i], pz[i])) { outliers.push_back(i); continue; }
    const int64_t x0 = (int64_t)std::floor((double)px[i] / cellW);
    const int64_t y0 = (int64_t)std::floor((double)py[i] / cellW);
    const int64_t z0 = (int64_t)std::floor((double)pz[i] / cellW);
    cx[i] = x0; cy[i] = y0; cz[i] = z0; inGrid[i] = 1; ++nGrid;
    if (x0 < minX) minX = x0;
    if (x0 > maxX) maxX = x0;
    if (y0 < minY) minY = y0;
    if (y0 > maxY) maxY = y0;
    if (z0 < minZ) minZ = z0;
    if (z0 > maxZ) maxZ = z0;
  }
  return nGrid;
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
LF_SCORES_CLASH_INLINE bool hasClashSlabAvx2Impl(const float* ox, const float* oy, const float* oz,
                                                 const int* och, const int* osq,
                                                 int bBeg, int bEnd, int safeCap,
                                                 double ax, double ay, double az,
                                                 int ach, int asq, double R2, bool safeSeq32 = true) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (!safeSeq32) return hasClashSlabScalar(ox, oy, oz, och, osq, bBeg, bEnd, ax, ay, az, ach, asq, R2);
  const __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
  const __m256d vR2 = _mm256_set1_pd(R2);
  const __m128i vach = _mm_set1_epi32(ach), vasq = _mm_set1_epi32(asq);
  const __m128i vTwo = _mm_set1_epi32(2);
  int j = bBeg;
  for (; j + 4 <= bEnd; j += 4) {
    const __m128i vch = _mm_loadu_si128((const __m128i*)(och + j));
    const __m128i vsq = _mm_loadu_si128((const __m128i*)(osq + j));
    const __m128i same = _mm_cmpeq_epi32(vach, vch);
    const __m128i adj = _mm_cmpgt_epi32(vTwo, _mm_abs_epi32(_mm_sub_epi32(vasq, vsq)));
    const uint32_t valid = (~(uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_and_si128(same, adj)))) & 0xFu;
    if (valid == 0u) continue;
    const __m256d ex = _mm256_sub_pd(vax, _mm256_cvtps_pd(_mm_loadu_ps(ox + j)));
    const __m256d ey = _mm256_sub_pd(vay, _mm256_cvtps_pd(_mm_loadu_ps(oy + j)));
    const __m256d ez = _mm256_sub_pd(vaz, _mm256_cvtps_pd(_mm_loadu_ps(oz + j)));
    const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey)), _mm256_mul_pd(ez, ez));
    if (((uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d2, vR2, _CMP_LE_OQ)) & valid) != 0u) return true;
  }
  const int rem = bEnd - j;
  if (rem > 0) {
    if (j + 4 <= safeCap) {
      const uint32_t tailMask = (1u << rem) - 1u;
      const __m128i vch = _mm_loadu_si128((const __m128i*)(och + j));
      const __m128i vsq = _mm_loadu_si128((const __m128i*)(osq + j));
      const __m128i same = _mm_cmpeq_epi32(vach, vch);
      const __m128i adj = _mm_cmpgt_epi32(vTwo, _mm_abs_epi32(_mm_sub_epi32(vasq, vsq)));
      const uint32_t valid = (~(uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_and_si128(same, adj)))) & tailMask;
      if (valid != 0u) {
        const __m256d ex = _mm256_sub_pd(vax, _mm256_cvtps_pd(_mm_loadu_ps(ox + j)));
        const __m256d ey = _mm256_sub_pd(vay, _mm256_cvtps_pd(_mm_loadu_ps(oy + j)));
        const __m256d ez = _mm256_sub_pd(vaz, _mm256_cvtps_pd(_mm_loadu_ps(oz + j)));
        const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey)), _mm256_mul_pd(ez, ez));
        if (((uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d2, vR2, _CMP_LE_OQ)) & valid) != 0u) return true;
      }
      return false;
    }
    return hasClashSlabScalar(ox, oy, oz, och, osq, j, bEnd, ax, ay, az, ach, asq, R2);
  }
  return false;
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashSlabAvx2(const float* ox, const float* oy, const float* oz,
                             const int* och, const int* osq,
                             int bBeg, int bEnd, int safeCap,
                             double ax, double ay, double az,
                             int ach, int asq, double R2, bool safeSeq32 = true) noexcept {
  return hasClashSlabAvx2Impl(ox, oy, oz, och, osq, bBeg, bEnd, safeCap, ax, ay, az, ach, asq, R2, safeSeq32);
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
LF_SCORES_CLASH_INLINE bool hasClashChainPairsSlabAvx2Impl(const float* ox, const float* oy, const float* oz,
                                                           const int* och, int bBeg, int bEnd, int safeCap,
                                                           double ax, double ay, double az,
                                                           int ach, double R2,
                                                           uint64_t* close, int nc, const size_t* sizes,
                                                           bool inclusive, int rf3Samples) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
  const __m256d vR2 = _mm256_set1_pd(R2);
  const __m128i vach = _mm_set1_epi32(ach);
  int j = bBeg;
  for (; j + 4 <= bEnd; j += 4) {
    const __m128i vch = _mm_loadu_si128((const __m128i*)(och + j));
    const uint32_t valid = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(vch, vach)));
    if (valid == 0u) continue;
    const __m256d ex = _mm256_sub_pd(vax, _mm256_cvtps_pd(_mm_loadu_ps(ox + j)));
    const __m256d ey = _mm256_sub_pd(vay, _mm256_cvtps_pd(_mm_loadu_ps(oy + j)));
    const __m256d ez = _mm256_sub_pd(vaz, _mm256_cvtps_pd(_mm_loadu_ps(oz + j)));
    const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey)), _mm256_mul_pd(ez, ez));
    uint32_t hit = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d2, vR2, _CMP_LT_OQ)) & valid;
    while (hit) {
      const int lane = ctz32(hit);
      hit &= hit - 1u;
      if (recordClashChainPair(close, nc, sizes, inclusive, rf3Samples, ach, och[j + lane])) return true;
    }
  }
  const int rem = bEnd - j;
  if (rem > 0) {
    if (j + 4 <= safeCap) {
      const uint32_t tailMask = (1u << rem) - 1u;
      const __m128i vch = _mm_loadu_si128((const __m128i*)(och + j));
      const uint32_t valid = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(vch, vach))) & tailMask;
      if (valid != 0u) {
        const __m256d ex = _mm256_sub_pd(vax, _mm256_cvtps_pd(_mm_loadu_ps(ox + j)));
        const __m256d ey = _mm256_sub_pd(vay, _mm256_cvtps_pd(_mm_loadu_ps(oy + j)));
        const __m256d ez = _mm256_sub_pd(vaz, _mm256_cvtps_pd(_mm_loadu_ps(oz + j)));
        const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey)), _mm256_mul_pd(ez, ez));
        uint32_t hit = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d2, vR2, _CMP_LT_OQ)) & valid;
        while (hit) {
          const int lane = ctz32(hit);
          hit &= hit - 1u;
          if (recordClashChainPair(close, nc, sizes, inclusive, rf3Samples, ach, och[j + lane])) return true;
        }
      }
      return false;
    }
    return hasClashChainPairsSlabScalar(ox, oy, oz, och, j, bEnd, ax, ay, az, ach, R2,
                                        close, nc, sizes, inclusive, rf3Samples);
  }
  return false;
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashChainPairsSlabAvx2(const float* ox, const float* oy, const float* oz,
                                       const int* och, int bBeg, int bEnd, int safeCap,
                                       double ax, double ay, double az,
                                       int ach, double R2,
                                       uint64_t* close, int nc, const size_t* sizes,
                                       bool inclusive, int rf3Samples) noexcept {
  return hasClashChainPairsSlabAvx2Impl(ox, oy, oz, och, bBeg, bEnd, safeCap, ax, ay, az, ach, R2,
                                        close, nc, sizes, inclusive, rf3Samples);
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashDenseAvx2(int nx, int ny, int nz, const int* off,
                              const float* ox, const float* oy, const float* oz,
                              const int* och, const int* osq, int safeCap,
                              double R2, bool safeSeq32,
                              size_t* chainClash, const size_t* chainTotal) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (!safeSeq32) return hasClashDenseScalar(nx, ny, nz, off, ox, oy, oz, och, osq, R2, chainClash, chainTotal);
  for (int ix = 0; ix < nx; ++ix) {
    const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
    for (int iy = 0; iy < ny; ++iy) {
      const int rowBase = (ix * ny + iy) * nz;
      if (off[rowBase] == off[rowBase + nz]) continue;
      const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
      for (int iz = 0; iz < nz; ++iz) {
        const int aBeg = off[rowBase + iz], aEnd = off[rowBase + iz + 1];
        if (aBeg == aEnd) continue;
        const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
        int slices[9][2];
        int nSlices = 0;
        {
          const int bBeg = off[rowBase + z0], bEnd = off[rowBase + z1 + 1];
          if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
        }
        for (int jx = x0; jx <= x1; ++jx) {
          for (int jy = y0; jy <= y1; ++jy) {
            if (jx == ix && jy == iy) continue;
            const int bBase = (jx * ny + jy) * nz;
            const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
            if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
          }
        }
        for (int i = aBeg; i < aEnd; ++i) {
          const double ax = (double)ox[i], ay = (double)oy[i], az = (double)oz[i];
          const int ach = och[i], asq = osq[i];
          bool cl = false;
          for (int s = 0; s < nSlices; ++s) {
            if (hasClashSlabAvx2Impl(ox, oy, oz, och, osq, slices[s][0], slices[s][1], safeCap,
                                     ax, ay, az, ach, asq, R2, true)) {
              cl = true;
              break;
            }
          }
          if (cl) {
            const size_t cnt = ++chainClash[(size_t)ach];
            if (cnt > 100 || (double)cnt / (double)chainTotal[(size_t)ach] > 0.5) return true;
          }
        }
      }
    }
  }
  return false;
}

__attribute__((target("avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashChainPairsDenseAvx2(int nx, int ny, int nz, const int* off,
                                        const int* cellMinCh, const int* cellMaxCh,
                                        const float* ox, const float* oy, const float* oz,
                                        const int* och, int safeCap, double R2,
                                        uint64_t* close, int nc, const size_t* sizes,
                                        bool inclusive, int rf3Samples) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int ix = 0; ix < nx; ++ix) {
    const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
    for (int iy = 0; iy < ny; ++iy) {
      const int rowBase = (ix * ny + iy) * nz;
      if (off[rowBase] == off[rowBase + nz]) continue;
      const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
      for (int iz = 0; iz < nz; ++iz) {
        const int cell = rowBase + iz;
        const int aBeg = off[cell], aEnd = off[cell + 1];
        if (aBeg == aEnd) continue;
        const int cMinCh = cellMinCh[cell];
        if (cMinCh >= nc - 1) continue;
        const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
        int slices[9][3];
        int nSlices = 0;
        for (int jx = x0; jx <= x1; ++jx) {
          for (int jy = y0; jy <= y1; ++jy) {
            const int bBase = (jx * ny + jy) * nz;
            const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
            if (bBeg == bEnd) continue;
            int slabMax = -1;
            for (int kz = z0; kz <= z1; ++kz) {
              const int cm = cellMaxCh[bBase + kz];
              if (cm > slabMax) slabMax = cm;
            }
            if (slabMax <= cMinCh) continue;
            slices[nSlices][0] = bBeg;
            slices[nSlices][1] = bEnd;
            slices[nSlices][2] = slabMax;
            ++nSlices;
          }
        }
        if (nSlices == 0) continue;
        for (int i = aBeg; i < aEnd; ++i) {
          const int ach = och[i];
          if (ach >= nc - 1) continue;
          const double ax = (double)ox[i], ay = (double)oy[i], az = (double)oz[i];
          for (int s = 0; s < nSlices; ++s) {
            if (slices[s][2] <= ach) continue;
            if (hasClashChainPairsSlabAvx2Impl(ox, oy, oz, och, slices[s][0], slices[s][1], safeCap,
                                               ax, ay, az, ach, R2, close, nc, sizes, inclusive, rf3Samples))
              return true;
          }
        }
      }
    }
  }
  return false;
}
#endif

#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline void pdbRoundArrayAvx512(float* dst, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512i vAbs64 = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
  const __m512d vMaxFast = _mm512_set1_pd(1e6);
  const __m512d v1000 = _mm512_set1_pd(1000.0);
  const __m512d vHalf = _mm512_set1_pd(0.5);
  const __m512d vEps = _mm512_set1_pd(1e-5);
  const __m512d vOne = _mm512_set1_pd(1.0);
  const __m256i vSign32 = _mm256_set1_epi32((int)0x80000000u);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 vf = _mm256_loadu_ps(dst + i);
    const __m512d dv = _mm512_cvtps_pd(vf);
    const __m512d absDv = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dv), vAbs64));
    const __mmask8 inRange = _mm512_cmp_pd_mask(absDv, vMaxFast, _CMP_LE_OQ);
    const __m512d scaled = _mm512_mul_pd(absDv, v1000);
    const __m512d fl = _mm512_roundscale_pd(scaled, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512d frac = _mm512_sub_pd(scaled, fl);
    const __m512d diffHalf = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(_mm512_sub_pd(frac, vHalf)), vAbs64));
    const __mmask8 fast = _mm512_mask_cmp_pd_mask(inRange, diffHalf, vEps, _CMP_GE_OQ);
    const __mmask8 gtHalf = _mm512_cmp_pd_mask(frac, vHalf, _CMP_GT_OQ);
    const __m512d vn = _mm512_mask_add_pd(fl, gtHalf, fl, vOne);
    const __m256 vr = _mm512_cvtpd_ps(_mm512_div_pd(vn, v1000));
    const __m256i res = _mm256_or_si256(_mm256_castps_si256(vr), _mm256_and_si256(_mm256_castps_si256(vf), vSign32));
    if (fast == 0xFFu) {
      _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(res));
    } else {
      alignas(32) float orig[8];
      _mm256_store_ps(orig, vf);
      _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(res));
      uint32_t slow = (~(uint32_t)fast) & 0xFFu;
      while (slow) {
        const int lane = ctz32(slow);
        slow &= slow - 1u;
        dst[i + lane] = pdbRoundFallback(orig[lane]);
      }
    }
  }
  for (; i < n; ++i) dst[i] = pdbRoundScalarFast(dst[i]);
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline int gridFloorCoordsAvx512(const float* px, const float* py, const float* pz, int n, double cellW,
                                 int64_t* cx, int64_t* cy, int64_t* cz, uint8_t* inGrid,
                                 std::vector<int>& outliers,
                                 int64_t& minX, int64_t& maxX,
                                 int64_t& minY, int64_t& maxY,
                                 int64_t& minZ, int64_t& maxZ) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512i vAbs64 = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
  const __m512d vLim32 = _mm512_set1_pd(1e9);
  const __m512d vCellW = _mm512_set1_pd(cellW);
  __m256i vMinX = _mm256_set1_epi32(std::numeric_limits<int>::max());
  __m256i vMaxX = _mm256_set1_epi32(std::numeric_limits<int>::min());
  __m256i vMinY = vMinX, vMaxY = vMaxX, vMinZ = vMinX, vMaxZ = vMaxX;
  bool anySimd = false;
  int nGrid = 0;
  int i = 0;
  const uint64_t ones8 = 0x0101010101010101ULL;
  for (; i + 8 <= n; i += 8) {
    const __m512d dx = _mm512_cvtps_pd(_mm256_loadu_ps(px + i));
    const __m512d dy = _mm512_cvtps_pd(_mm256_loadu_ps(py + i));
    const __m512d dz = _mm512_cvtps_pd(_mm256_loadu_ps(pz + i));
    const __m512d adx = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dx), vAbs64));
    const __m512d ady = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dy), vAbs64));
    const __m512d adz = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dz), vAbs64));
    const __mmask8 ok = (uint8_t)(_mm512_cmp_pd_mask(adx, vLim32, _CMP_LE_OQ) &
                                  _mm512_cmp_pd_mask(ady, vLim32, _CMP_LE_OQ) &
                                  _mm512_cmp_pd_mask(adz, vLim32, _CMP_LE_OQ));
    if (ok == 0xFFu) {
      const __m256i ix = _mm512_cvttpd_epi32(_mm512_roundscale_pd(_mm512_div_pd(dx, vCellW), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
      const __m256i iy = _mm512_cvttpd_epi32(_mm512_roundscale_pd(_mm512_div_pd(dy, vCellW), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
      const __m256i iz = _mm512_cvttpd_epi32(_mm512_roundscale_pd(_mm512_div_pd(dz, vCellW), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
      vMinX = _mm256_min_epi32(vMinX, ix); vMaxX = _mm256_max_epi32(vMaxX, ix);
      vMinY = _mm256_min_epi32(vMinY, iy); vMaxY = _mm256_max_epi32(vMaxY, iy);
      vMinZ = _mm256_min_epi32(vMinZ, iz); vMaxZ = _mm256_max_epi32(vMaxZ, iz);
      _mm512_storeu_si512((void*)(cx + i), _mm512_cvtepi32_epi64(ix));
      _mm512_storeu_si512((void*)(cy + i), _mm512_cvtepi32_epi64(iy));
      _mm512_storeu_si512((void*)(cz + i), _mm512_cvtepi32_epi64(iz));
      std::memcpy(inGrid + i, &ones8, 8);
      nGrid += 8;
      anySimd = true;
    } else {
      for (int k = i; k < i + 8; ++k) {
        if (!std::isfinite(px[k]) || !std::isfinite(py[k]) || !std::isfinite(pz[k])) continue;
        if (!inGridRange(px[k], py[k], pz[k])) { outliers.push_back(k); continue; }
        const int64_t x0 = (int64_t)std::floor((double)px[k] / cellW);
        const int64_t y0 = (int64_t)std::floor((double)py[k] / cellW);
        const int64_t z0 = (int64_t)std::floor((double)pz[k] / cellW);
        cx[k] = x0; cy[k] = y0; cz[k] = z0; inGrid[k] = 1; ++nGrid;
        if (x0 < minX) minX = x0;
        if (x0 > maxX) maxX = x0;
        if (y0 < minY) minY = y0;
        if (y0 > maxY) maxY = y0;
        if (z0 < minZ) minZ = z0;
        if (z0 > maxZ) maxZ = z0;
      }
    }
  }
  if (anySimd) {
    alignas(32) int tmp[8];
    _mm256_store_si256((__m256i*)tmp, vMinX); for (int k = 0; k < 8; ++k) if (tmp[k] < minX) minX = tmp[k];
    _mm256_store_si256((__m256i*)tmp, vMaxX); for (int k = 0; k < 8; ++k) if (tmp[k] > maxX) maxX = tmp[k];
    _mm256_store_si256((__m256i*)tmp, vMinY); for (int k = 0; k < 8; ++k) if (tmp[k] < minY) minY = tmp[k];
    _mm256_store_si256((__m256i*)tmp, vMaxY); for (int k = 0; k < 8; ++k) if (tmp[k] > maxY) maxY = tmp[k];
    _mm256_store_si256((__m256i*)tmp, vMinZ); for (int k = 0; k < 8; ++k) if (tmp[k] < minZ) minZ = tmp[k];
    _mm256_store_si256((__m256i*)tmp, vMaxZ); for (int k = 0; k < 8; ++k) if (tmp[k] > maxZ) maxZ = tmp[k];
  }
  for (; i < n; ++i) {
    if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(pz[i])) continue;
    if (!inGridRange(px[i], py[i], pz[i])) { outliers.push_back(i); continue; }
    const int64_t x0 = (int64_t)std::floor((double)px[i] / cellW);
    const int64_t y0 = (int64_t)std::floor((double)py[i] / cellW);
    const int64_t z0 = (int64_t)std::floor((double)pz[i] / cellW);
    cx[i] = x0; cy[i] = y0; cz[i] = z0; inGrid[i] = 1; ++nGrid;
    if (x0 < minX) minX = x0;
    if (x0 > maxX) maxX = x0;
    if (y0 < minY) minY = y0;
    if (y0 > maxY) maxY = y0;
    if (z0 < minZ) minZ = z0;
    if (z0 > maxZ) maxZ = z0;
  }
  return nGrid;
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
LF_SCORES_CLASH_INLINE bool hasClashSlabAvx512Impl(const float* ox, const float* oy, const float* oz,
                                                   const int* och, const int* osq,
                                                   int bBeg, int bEnd, int safeCap,
                                                   double ax, double ay, double az,
                                                   int ach, int asq, double R2, bool safeSeq32 = true) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (!safeSeq32) return hasClashSlabScalar(ox, oy, oz, och, osq, bBeg, bEnd, ax, ay, az, ach, asq, R2);
  const __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
  const __m512d vR2 = _mm512_set1_pd(R2);
  const __m256i vach = _mm256_set1_epi32(ach), vasq = _mm256_set1_epi32(asq);
  const __m256i vTwo = _mm256_set1_epi32(2);
  int j = bBeg;
  for (; j + 8 <= bEnd; j += 8) {
    const __m256i vch = _mm256_loadu_si256((const __m256i*)(och + j));
    const __m256i vsq = _mm256_loadu_si256((const __m256i*)(osq + j));
    const __m256i same = _mm256_cmpeq_epi32(vach, vch);
    const __m256i adj = _mm256_cmpgt_epi32(vTwo, _mm256_abs_epi32(_mm256_sub_epi32(vasq, vsq)));
    const uint32_t valid = (~(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(same, adj)))) & 0xFFu;
    if (valid == 0u) continue;
    const __m512d ex = _mm512_sub_pd(vax, _mm512_cvtps_pd(_mm256_loadu_ps(ox + j)));
    const __m512d ey = _mm512_sub_pd(vay, _mm512_cvtps_pd(_mm256_loadu_ps(oy + j)));
    const __m512d ez = _mm512_sub_pd(vaz, _mm512_cvtps_pd(_mm256_loadu_ps(oz + j)));
    const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ex, ex), _mm512_mul_pd(ey, ey)), _mm512_mul_pd(ez, ez));
    if (_mm512_mask_cmp_pd_mask((__mmask8)valid, d2, vR2, _CMP_LE_OQ) != 0) return true;
  }
  const int rem = bEnd - j;
  if (rem > 0) {
    const uint32_t tailMask = (1u << rem) - 1u;
    if (j + 8 <= safeCap) {
      const __m256i vch = _mm256_loadu_si256((const __m256i*)(och + j));
      const __m256i vsq = _mm256_loadu_si256((const __m256i*)(osq + j));
      const __m256i same = _mm256_cmpeq_epi32(vach, vch);
      const __m256i adj = _mm256_cmpgt_epi32(vTwo, _mm256_abs_epi32(_mm256_sub_epi32(vasq, vsq)));
      const uint32_t valid = (~(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(same, adj)))) & tailMask;
      if (valid != 0u) {
        const __m512d ex = _mm512_sub_pd(vax, _mm512_cvtps_pd(_mm256_loadu_ps(ox + j)));
        const __m512d ey = _mm512_sub_pd(vay, _mm512_cvtps_pd(_mm256_loadu_ps(oy + j)));
        const __m512d ez = _mm512_sub_pd(vaz, _mm512_cvtps_pd(_mm256_loadu_ps(oz + j)));
        const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ex, ex), _mm512_mul_pd(ey, ey)), _mm512_mul_pd(ez, ez));
        if (_mm512_mask_cmp_pd_mask((__mmask8)valid, d2, vR2, _CMP_LE_OQ) != 0) return true;
      }
      return false;
    }
    const __mmask16 km16 = (uint16_t)tailMask;
    const __m256i vch = _mm512_castsi512_si256(_mm512_maskz_loadu_epi32(km16, och + j));
    const __m256i vsq = _mm512_castsi512_si256(_mm512_maskz_loadu_epi32(km16, osq + j));
    const __m256i same = _mm256_cmpeq_epi32(vach, vch);
    const __m256i adj = _mm256_cmpgt_epi32(vTwo, _mm256_abs_epi32(_mm256_sub_epi32(vasq, vsq)));
    const uint32_t valid = (~(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(same, adj)))) & tailMask;
    if (valid != 0u) {
      const __m512d ex = _mm512_sub_pd(vax, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(km16, ox + j))));
      const __m512d ey = _mm512_sub_pd(vay, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(km16, oy + j))));
      const __m512d ez = _mm512_sub_pd(vaz, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(km16, oz + j))));
      const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ex, ex), _mm512_mul_pd(ey, ey)), _mm512_mul_pd(ez, ez));
      if (_mm512_mask_cmp_pd_mask((__mmask8)valid, d2, vR2, _CMP_LE_OQ) != 0) return true;
    }
  }
  return false;
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashSlabAvx512(const float* ox, const float* oy, const float* oz,
                               const int* och, const int* osq,
                               int bBeg, int bEnd, int safeCap,
                               double ax, double ay, double az,
                               int ach, int asq, double R2, bool safeSeq32 = true) noexcept {
  return hasClashSlabAvx512Impl(ox, oy, oz, och, osq, bBeg, bEnd, safeCap, ax, ay, az, ach, asq, R2, safeSeq32);
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
LF_SCORES_CLASH_INLINE bool hasClashChainPairsSlabAvx512Impl(const float* ox, const float* oy, const float* oz,
                                                             const int* och, int bBeg, int bEnd, int safeCap,
                                                             double ax, double ay, double az,
                                                             int ach, double R2,
                                                             uint64_t* close, int nc, const size_t* sizes,
                                                             bool inclusive, int rf3Samples) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
  const __m512d vR2 = _mm512_set1_pd(R2);
  const __m256i vach = _mm256_set1_epi32(ach);
  int j = bBeg;
  for (; j + 8 <= bEnd; j += 8) {
    const __m256i vch = _mm256_loadu_si256((const __m256i*)(och + j));
    const uint32_t valid = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vch, vach)));
    if (valid == 0u) continue;
    const __m512d ex = _mm512_sub_pd(vax, _mm512_cvtps_pd(_mm256_loadu_ps(ox + j)));
    const __m512d ey = _mm512_sub_pd(vay, _mm512_cvtps_pd(_mm256_loadu_ps(oy + j)));
    const __m512d ez = _mm512_sub_pd(vaz, _mm512_cvtps_pd(_mm256_loadu_ps(oz + j)));
    const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ex, ex), _mm512_mul_pd(ey, ey)), _mm512_mul_pd(ez, ez));
    uint32_t hit = (uint32_t)_mm512_mask_cmp_pd_mask((__mmask8)valid, d2, vR2, _CMP_LT_OQ);
    while (hit) {
      const int lane = ctz32(hit);
      hit &= hit - 1u;
      if (recordClashChainPair(close, nc, sizes, inclusive, rf3Samples, ach, och[j + lane])) return true;
    }
  }
  const int rem = bEnd - j;
  if (rem > 0) {
    const uint32_t tailMask = (1u << rem) - 1u;
    if (j + 8 <= safeCap) {
      const __m256i vch = _mm256_loadu_si256((const __m256i*)(och + j));
      const uint32_t valid = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vch, vach))) & tailMask;
      if (valid != 0u) {
        const __m512d ex = _mm512_sub_pd(vax, _mm512_cvtps_pd(_mm256_loadu_ps(ox + j)));
        const __m512d ey = _mm512_sub_pd(vay, _mm512_cvtps_pd(_mm256_loadu_ps(oy + j)));
        const __m512d ez = _mm512_sub_pd(vaz, _mm512_cvtps_pd(_mm256_loadu_ps(oz + j)));
        const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ex, ex), _mm512_mul_pd(ey, ey)), _mm512_mul_pd(ez, ez));
        uint32_t hit = (uint32_t)_mm512_mask_cmp_pd_mask((__mmask8)valid, d2, vR2, _CMP_LT_OQ);
        while (hit) {
          const int lane = ctz32(hit);
          hit &= hit - 1u;
          if (recordClashChainPair(close, nc, sizes, inclusive, rf3Samples, ach, och[j + lane])) return true;
        }
      }
      return false;
    }
    const __mmask16 km16 = (uint16_t)tailMask;
    const __m256i vch = _mm512_castsi512_si256(_mm512_maskz_loadu_epi32(km16, och + j));
    const uint32_t valid = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vch, vach))) & tailMask;
    if (valid != 0u) {
      const __m512d ex = _mm512_sub_pd(vax, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(km16, ox + j))));
      const __m512d ey = _mm512_sub_pd(vay, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(km16, oy + j))));
      const __m512d ez = _mm512_sub_pd(vaz, _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_maskz_loadu_ps(km16, oz + j))));
      const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(ex, ex), _mm512_mul_pd(ey, ey)), _mm512_mul_pd(ez, ez));
      uint32_t hit = (uint32_t)_mm512_mask_cmp_pd_mask((__mmask8)valid, d2, vR2, _CMP_LT_OQ);
      while (hit) {
        const int lane = ctz32(hit);
        hit &= hit - 1u;
        if (recordClashChainPair(close, nc, sizes, inclusive, rf3Samples, ach, och[j + lane])) return true;
      }
    }
  }
  return false;
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashChainPairsSlabAvx512(const float* ox, const float* oy, const float* oz,
                                         const int* och, int bBeg, int bEnd, int safeCap,
                                         double ax, double ay, double az,
                                         int ach, double R2,
                                         uint64_t* close, int nc, const size_t* sizes,
                                         bool inclusive, int rf3Samples) noexcept {
  return hasClashChainPairsSlabAvx512Impl(ox, oy, oz, och, bBeg, bEnd, safeCap, ax, ay, az, ach, R2,
                                          close, nc, sizes, inclusive, rf3Samples);
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashDenseAvx512(int nx, int ny, int nz, const int* off,
                                const float* ox, const float* oy, const float* oz,
                                const int* och, const int* osq, int safeCap,
                                double R2, bool safeSeq32,
                                size_t* chainClash, const size_t* chainTotal) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (!safeSeq32) return hasClashDenseScalar(nx, ny, nz, off, ox, oy, oz, och, osq, R2, chainClash, chainTotal);
  for (int ix = 0; ix < nx; ++ix) {
    const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
    for (int iy = 0; iy < ny; ++iy) {
      const int rowBase = (ix * ny + iy) * nz;
      if (off[rowBase] == off[rowBase + nz]) continue;
      const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
      for (int iz = 0; iz < nz; ++iz) {
        const int aBeg = off[rowBase + iz], aEnd = off[rowBase + iz + 1];
        if (aBeg == aEnd) continue;
        const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
        int slices[9][2];
        int nSlices = 0;
        {
          const int bBeg = off[rowBase + z0], bEnd = off[rowBase + z1 + 1];
          if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
        }
        for (int jx = x0; jx <= x1; ++jx) {
          for (int jy = y0; jy <= y1; ++jy) {
            if (jx == ix && jy == iy) continue;
            const int bBase = (jx * ny + jy) * nz;
            const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
            if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
          }
        }
        for (int i = aBeg; i < aEnd; ++i) {
          const double ax = (double)ox[i], ay = (double)oy[i], az = (double)oz[i];
          const int ach = och[i], asq = osq[i];
          bool cl = false;
          for (int s = 0; s < nSlices; ++s) {
            if (hasClashSlabAvx512Impl(ox, oy, oz, och, osq, slices[s][0], slices[s][1], safeCap,
                                       ax, ay, az, ach, asq, R2, true)) {
              cl = true;
              break;
            }
          }
          if (cl) {
            const size_t cnt = ++chainClash[(size_t)ach];
            if (cnt > 100 || (double)cnt / (double)chainTotal[(size_t)ach] > 0.5) return true;
          }
        }
      }
    }
  }
  return false;
}

__attribute__((target("avx512f,avx2"))) LF_SCORES_CLASH_NO_CONTRACT
inline bool hasClashChainPairsDenseAvx512(int nx, int ny, int nz, const int* off,
                                          const int* cellMinCh, const int* cellMaxCh,
                                          const float* ox, const float* oy, const float* oz,
                                          const int* och, int safeCap, double R2,
                                          uint64_t* close, int nc, const size_t* sizes,
                                          bool inclusive, int rf3Samples) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int ix = 0; ix < nx; ++ix) {
    const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
    for (int iy = 0; iy < ny; ++iy) {
      const int rowBase = (ix * ny + iy) * nz;
      if (off[rowBase] == off[rowBase + nz]) continue;
      const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
      for (int iz = 0; iz < nz; ++iz) {
        const int cell = rowBase + iz;
        const int aBeg = off[cell], aEnd = off[cell + 1];
        if (aBeg == aEnd) continue;
        const int cMinCh = cellMinCh[cell];
        if (cMinCh >= nc - 1) continue;
        const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
        int slices[9][3];
        int nSlices = 0;
        for (int jx = x0; jx <= x1; ++jx) {
          for (int jy = y0; jy <= y1; ++jy) {
            const int bBase = (jx * ny + jy) * nz;
            const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
            if (bBeg == bEnd) continue;
            int slabMax = -1;
            for (int kz = z0; kz <= z1; ++kz) {
              const int cm = cellMaxCh[bBase + kz];
              if (cm > slabMax) slabMax = cm;
            }
            if (slabMax <= cMinCh) continue;
            slices[nSlices][0] = bBeg;
            slices[nSlices][1] = bEnd;
            slices[nSlices][2] = slabMax;
            ++nSlices;
          }
        }
        if (nSlices == 0) continue;
        for (int i = aBeg; i < aEnd; ++i) {
          const int ach = och[i];
          if (ach >= nc - 1) continue;
          const double ax = (double)ox[i], ay = (double)oy[i], az = (double)oz[i];
          for (int s = 0; s < nSlices; ++s) {
            if (slices[s][2] <= ach) continue;
            if (hasClashChainPairsSlabAvx512Impl(ox, oy, oz, och, slices[s][0], slices[s][1], safeCap,
                                                 ax, ay, az, ach, R2, close, nc, sizes, inclusive, rf3Samples))
              return true;
          }
        }
      }
    }
  }
  return false;
}
#endif

#undef LF_SCORES_CLASH_NO_CONTRACT
#undef LF_SCORES_CLASH_INLINE

}  // namespace scores_detail

// coordinates as the PDB carries them (three decimals), which is what AF3 scores
inline float pdbRound(float v) {
  // Every finite binary32 float with |v| >= 2^23 (8388608.0f) already has ULP >= 1.0 (exact integer,
  // zero fractional digits), so 3-decimal rounding is the exact identity; returning early also avoids
  // char b[32] snprintf("%.3f") truncation for |v| >= 1e27f.
  if (!std::isfinite(v) || std::fabs(v) >= 8388608.0f) return v;
  // Exact equivalent of snprintf("%.3f") + strtof for |v| <= 1e6 away from half-way ties:
  // for 0 <= n <= 1e9, n/1000 is either an exact dyadic rational (125 | n) or >= 1/(125*2^25) > 2^-32
  // away from every float32 midpoint, so casting (double)n / 1000.0 to float cannot double-round.
  const double dv = (double)v;
  if (dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 1000.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const double n = frac > 0.5 ? fl + 1.0 : fl;
      const float r = (float)(n / 1000.0);
      return std::signbit(dv) ? -r : r;
    }
  }
  char b[32];
  std::snprintf(b, sizeof b, "%.3f", dv);
  return std::strtof(b, nullptr);
}

inline bool hasClash(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  std::vector<float> px, py, pz;
  std::vector<int> pch, psq;
  px.reserve(atoms.size());
  py.reserve(atoms.size());
  pz.reserve(atoms.size());
  pch.reserve(atoms.size());
  psq.reserve(atoms.size());
  std::vector<size_t> chainTotal(chains.size(), 0);
  int minSeq = std::numeric_limits<int>::max();
  int maxSeq = std::numeric_limits<int>::min();
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    size_t cnt = 0;
    for (const auto& r : chains[c].residues) {
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        const size_t sl = a.slot * 3;
        px.push_back(x[sl]);
        py.push_back(x[sl + 1]);
        pz.push_back(x[sl + 2]);
        pch.push_back((int)c);
        psq.push_back(a.seq);
        if (a.seq < minSeq) minSeq = a.seq;
        if (a.seq > maxSeq) maxSeq = a.seq;
        ++cnt;
      }
    }
    chainTotal[c] = cnt;
  }
  const int n = (int)px.size();
  if (n == 0) return false;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = scores_detail::scoresHasAvx512F() && scores_detail::scoresHasAvx2();
#else
  const bool useAvx512 = false;
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = !useAvx512 && scores_detail::scoresHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  (void)useAvx512;
  (void)useAvx2;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  if (useAvx512) {
    scores_detail::pdbRoundArrayAvx512(px.data(), n);
    scores_detail::pdbRoundArrayAvx512(py.data(), n);
    scores_detail::pdbRoundArrayAvx512(pz.data(), n);
  } else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2) {
    scores_detail::pdbRoundArrayAvx2(px.data(), n);
    scores_detail::pdbRoundArrayAvx2(py.data(), n);
    scores_detail::pdbRoundArrayAvx2(pz.data(), n);
  } else
#endif
  {
    scores_detail::pdbRoundArrayScalar(px.data(), n);
    scores_detail::pdbRoundArrayScalar(py.data(), n);
    scores_detail::pdbRoundArrayScalar(pz.data(), n);
  }
  const float R = 1.1f;
  const double R2 = (double)R * R;
  const double cellW = 2.2;
  std::vector<int64_t> cx(n), cy(n), cz(n);
  std::vector<uint8_t> inGrid(n, 0);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  if (useAvx512) {
    nGrid = scores_detail::gridFloorCoordsAvx512(px.data(), py.data(), pz.data(), n, cellW,
                                                 cx.data(), cy.data(), cz.data(), inGrid.data(), outliers,
                                                 minX, maxX, minY, maxY, minZ, maxZ);
  } else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2) {
    nGrid = scores_detail::gridFloorCoordsAvx2(px.data(), py.data(), pz.data(), n, cellW,
                                               cx.data(), cy.data(), cz.data(), inGrid.data(), outliers,
                                               minX, maxX, minY, maxY, minZ, maxZ);
  } else
#endif
  {
    nGrid = scores_detail::gridFloorCoordsScalar(px.data(), py.data(), pz.data(), n, cellW,
                                                 cx.data(), cy.data(), cz.data(), inGrid.data(), outliers,
                                                 minX, maxX, minY, maxY, minZ, maxZ);
  }
  std::vector<size_t> chainClash(chains.size(), 0);      // chain -> (atoms, clashing)
  auto recordClash = [&](int c) -> bool {
    const size_t cnt = ++chainClash[(size_t)c];
    return cnt > 100 || (double)cnt / (double)chainTotal[(size_t)c] > 0.5;
  };
  if (nGrid > 0) {
    int nx = 0, ny = 0, nz = 0;
    if (scores_detail::denseBboxFits(minX, maxX, minY, maxY, minZ, maxZ, 131072, nx, ny, nz)) {
      const int nCells = nx * ny * nz;
      std::vector<int> off(nCells + 1, 0);
      std::vector<int> cellOf(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int c = ((int)(cx[i] - minX) * ny + (int)(cy[i] - minY)) * nz + (int)(cz[i] - minZ);
        cellOf[i] = c;
        ++off[c + 1];
      }
      for (int c = 0; c < nCells; ++c) off[c + 1] += off[c];
      const int safeCap = nGrid + 8;
      std::vector<float> ox(safeCap, 0.f), oy(safeCap, 0.f), oz(safeCap, 0.f);
      std::vector<int> och(safeCap, 0), osq(safeCap, 0);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = px[i]; oy[p] = py[i]; oz[p] = pz[i];
        och[p] = pch[i]; osq[p] = psq[i];
      }
      const bool safeSeq32 = ((int64_t)maxSeq - (int64_t)minSeq) <= (int64_t)std::numeric_limits<int>::max();
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512 && safeSeq32) {
        if (scores_detail::hasClashDenseAvx512(nx, ny, nz, off.data(), ox.data(), oy.data(), oz.data(),
                                               och.data(), osq.data(), safeCap, R2, true,
                                               chainClash.data(), chainTotal.data()))
          return true;
      } else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && safeSeq32) {
        if (scores_detail::hasClashDenseAvx2(nx, ny, nz, off.data(), ox.data(), oy.data(), oz.data(),
                                             och.data(), osq.data(), safeCap, R2, true,
                                             chainClash.data(), chainTotal.data()))
          return true;
      } else
#endif
      {
        (void)safeCap;
        (void)safeSeq32;
        if (scores_detail::hasClashDenseScalar(nx, ny, nz, off.data(), ox.data(), oy.data(), oz.data(),
                                               och.data(), osq.data(), R2,
                                               chainClash.data(), chainTotal.data()))
          return true;
      }
    } else {
      size_t hSize = 16;
      while (hSize < (size_t)nGrid * 2) hSize <<= 1;
      const uint32_t hMask = (uint32_t)(hSize - 1);
      const int64_t kEmptyX = std::numeric_limits<int64_t>::min();
      std::vector<scores_detail::CellKey> keys(hSize);
      std::vector<int> head(hSize, -1), next(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        uint32_t h = scores_detail::hashCell(cx[i], cy[i], cz[i]) & hMask;
        while (keys[h].x != kEmptyX && (keys[h].x != cx[i] || keys[h].y != cy[i] || keys[h].z != cz[i])) h = (h + 1) & hMask;
        if (keys[h].x == kEmptyX) keys[h] = { cx[i], cy[i], cz[i] };
        next[i] = head[h]; head[h] = i;
      }
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const double ax = (double)px[i], ay = (double)py[i], az = (double)pz[i];
        const int ach = pch[i], asq = psq[i];
        bool cl = false;
        for (int64_t dx = -1; dx <= 1 && !cl; ++dx)
          for (int64_t dy = -1; dy <= 1 && !cl; ++dy)
            for (int64_t dz = -1; dz <= 1 && !cl; ++dz) {
              const int64_t qx = cx[i] + dx, qy = cy[i] + dy, qz = cz[i] + dz;
              uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
              while (keys[h].x != kEmptyX && (keys[h].x != qx || keys[h].y != qy || keys[h].z != qz)) h = (h + 1) & hMask;
              if (keys[h].x == kEmptyX) continue;
              for (int j = head[h]; j != -1; j = next[j]) {
                if (ach == pch[j] && std::abs((int64_t)asq - (int64_t)psq[j]) <= 1) continue;
                if (scores_detail::distSqNoContract(ax, ay, az, px[j], py[j], pz[j]) <= R2) { cl = true; break; }    // query_ball_point: distance <= r
              }
            }
        if (cl && recordClash(ach)) return true;
      }
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  for (int i : outliers) {
    const double ax = (double)px[i], ay = (double)py[i], az = (double)pz[i];
    const int ach = pch[i], asq = psq[i];
    bool cl = false;
    for (int j = 0; j < n; ++j) {
      if (ach == pch[j] && std::abs((int64_t)asq - (int64_t)psq[j]) <= 1) continue;
      if (scores_detail::distSqNoContract(ax, ay, az, px[j], py[j], pz[j]) <= R2) { cl = true; break; }
    }
    if (cl && recordClash(ach)) return true;
  }
  return false;
}

// DSSP's accessibility of every residue of one chain (the chain alone), rounded as DSSP prints it
inline std::vector<int> dsspAccessibility(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain, const float* x) {
  const scores_detail::DsspTables& T = scores_detail::dsspTables();
  constexpr float kWater = scores_detail::DsspTables::kWater;
  // DSSP's MSurfaceDots(200): 401 points on the unit sphere (built once, thread-safely: samples score in parallel)
  struct A { float x, y, z, rw, rw2; int res; uint8_t radIdx; uint8_t inGrid; uint8_t finite; };
  std::vector<A> pts;
  pts.reserve(chain.residues.size() * 8);
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      uint8_t radIdx = 4;
      if (a.name.size() == 1) {
        if (a.name[0] == 'N') radIdx = 0;
        else if (a.name[0] == 'C') radIdx = 2;
        else if (a.name[0] == 'O') radIdx = 3;
      } else if (a.name == "CA") {
        radIdx = 1;
      }
      const float rw = scores_detail::DsspTables::kRadii[radIdx] + kWater;
      const size_t sl = a.slot * 3;
      const float px = pdbRound(x[sl]), py = pdbRound(x[sl + 1]), pz = pdbRound(x[sl + 2]);
      const uint8_t fin = (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) ? 1 : 0;
      const uint8_t ig = (fin && scores_detail::inGridRange(px, py, pz)) ? 1 : 0;
      pts.push_back({ px, py, pz, rw, rw * rw, (int)ri, radIdx, ig, fin });
    }
  const int n = (int)pts.size();
  std::vector<int> out(chain.residues.size(), 0);
  if (n == 0) return out;
  std::vector<float> acc(chain.residues.size(), 0.f);
  // neighbours through a grid of cells as wide as the largest interaction distance
  const double cellW = 2.0 * (double)(1.87f + kWater);
  std::vector<int64_t> cxArr(n), cyArr(n), czArr(n);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
  std::vector<float> surface(n, 0.f);
  for (int i = 0; i < n; ++i) {
    if (!pts[i].finite) {
      surface[i] = T.sumWeight[scores_detail::DsspTables::kNumDots] * pts[i].rw * pts[i].rw;
      continue;
    }
    if (!pts[i].inGrid) { outliers.push_back(i); continue; }
    const int64_t cx = (int64_t)std::floor((double)pts[i].x / cellW);
    const int64_t cy = (int64_t)std::floor((double)pts[i].y / cellW);
    const int64_t cz = (int64_t)std::floor((double)pts[i].z / cellW);
    cxArr[i] = cx; cyArr[i] = cy; czArr[i] = cz; ++nGrid;
    minX = std::min(minX, cx); maxX = std::max(maxX, cx);
    minY = std::min(minY, cy); maxY = std::max(maxY, cy);
    minZ = std::min(minZ, cz); maxZ = std::max(maxZ, cz);
  }
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = scores_detail::scoresHasAvx512F();
#else
  const bool useAvx512 = false;
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = !useAvx512 && scores_detail::scoresHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  if (nGrid > 0) {
    int nx = 0, ny = 0, nz = 0;
    if (scores_detail::denseBboxFits(minX, maxX, minY, maxY, minZ, maxZ, 131072, nx, ny, nz)) {
      const int nCells = nx * ny * nz;
      std::vector<int> off(nCells + 1, 0);
      std::vector<int> cellOf(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        const int c = ((int)(cxArr[i] - minX) * ny + (int)(cyArr[i] - minY)) * nz + (int)(czArr[i] - minZ);
        cellOf[i] = c;
        ++off[c + 1];
      }
      for (int c = 0; c < nCells; ++c) off[c + 1] += off[c];
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid), orw(nGrid), orw2(nGrid);
      std::vector<int> origIdx(nGrid);
      std::vector<uint8_t> orad(nGrid);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z;
        orw[p] = pts[i].rw; orw2[p] = pts[i].rw2;
        origIdx[p] = i; orad[p] = pts[i].radIdx;
      }
      std::vector<int> occCells;
      occCells.reserve((size_t)std::min(nCells, nGrid));
      for (int c = 0; c < nCells; ++c) if (off[c] < off[c + 1]) occCells.push_back(c);

      auto workCells = [&](int cLo, int cHi) {
        std::vector<scores_detail::DsspCand> nearC, farC;
        nearC.reserve(32); farC.reserve(96);
        const float* oxp = ox.data(); const float* oyp = oy.data(); const float* ozp = oz.data();
        const float* orwp = orw.data(); const float* orw2p = orw2.data();
        const int* offp = off.data();
        int slices[9][2];
        for (int ci = cLo; ci < cHi; ++ci) {
          const int c = occCells[(size_t)ci];
          const int iz = c % nz;
          const int tmp = c / nz;
          const int iy = tmp % ny;
          const int ix = tmp / ny;
          const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
          const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
          const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
          int nSlices = 0;
          for (int jx = x0; jx <= x1; ++jx) {
            for (int jy = y0; jy <= y1; ++jy) {
              const int bBase = (jx * ny + jy) * nz;
              const int bBeg = offp[bBase + z0], bEnd = offp[bBase + z1 + 1];
              if (bBeg < bEnd) { slices[nSlices][0] = bBeg; slices[nSlices][1] = bEnd; ++nSlices; }
            }
          }
          const int aBeg = offp[c], aEnd = offp[c + 1];
          for (int p = aBeg; p < aEnd; ++p) {
            nearC.clear(); farC.clear();
            const float ax = oxp[p], ay = oyp[p], az = ozp[p], arw = orwp[p];
            for (int s = 0; s < nSlices; ++s) {
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
              if (useAvx512) scores_detail::gatherDsspSliceAvx512(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
              else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
              if (useAvx2) scores_detail::gatherDsspSliceAvx2(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
              else
#endif
                scores_detail::gatherDsspSliceScalar(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
            }
            const int freeCount = scores_detail::evalDsspCands(orad[p], nearC, farC, useAvx2, useAvx512);
            surface[(size_t)origIdx[p]] = T.sumWeight[freeCount] * arw * arw;
          }
        }
      };
      // (128 atoms a thread: 5CAJ's 2,106 took 5 threads at 512, and each atom is independent - summed in order
      // below, so the count cannot change the answer; 512 again with the patches took twice as long: DAYLIT)
      const int nOcc = (int)occCells.size();
      const int nt = nGrid < 128 ? 1 : std::max(1, std::min((int)std::thread::hardware_concurrency(), nGrid / 128 + 1));
      scores_detail::dsspRanges(nOcc, nt, workCells);
    } else {
      // Sparse CSR flat hash table fallback for huge/scattered coordinate spans
      size_t hSize = 16;
      while (hSize < (size_t)nGrid * 2) hSize <<= 1;
      const uint32_t hMask = (uint32_t)(hSize - 1);
      const int64_t kEmptyX = std::numeric_limits<int64_t>::min();
      struct CellSlot { scores_detail::CellKey key; int beg = 0, end = 0; };
      std::vector<CellSlot> table(hSize);
      std::vector<uint32_t> atomSlot(n, 0);
      std::vector<uint32_t> usedSlots;
      usedSlots.reserve(std::min<size_t>((size_t)nGrid, hSize));
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        uint32_t h = scores_detail::hashCell(cxArr[i], cyArr[i], czArr[i]) & hMask;
        while (table[h].key.x != kEmptyX &&
               (table[h].key.x != cxArr[i] || table[h].key.y != cyArr[i] || table[h].key.z != czArr[i]))
          h = (h + 1) & hMask;
        if (table[h].key.x == kEmptyX) { table[h].key = { cxArr[i], cyArr[i], czArr[i] }; usedSlots.push_back(h); }
        ++table[h].end;
        atomSlot[i] = h;
      }
      int posAcc = 0;
      for (uint32_t h : usedSlots) {
        table[h].beg = posAcc;
        posAcc += table[h].end;
        table[h].end = table[h].beg;
      }
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid), orw(nGrid), orw2(nGrid);
      std::vector<int> origIdx(nGrid);
      std::vector<uint8_t> orad(nGrid);
      for (int i = 0; i < n; ++i) {
        if (!pts[i].inGrid) continue;
        const int p = table[atomSlot[i]].end++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z;
        orw[p] = pts[i].rw; orw2[p] = pts[i].rw2;
        origIdx[p] = i; orad[p] = pts[i].radIdx;
      }
      auto workSparse = [&](int sLo, int sHi) {
        std::vector<scores_detail::DsspCand> nearC, farC;
        nearC.reserve(32); farC.reserve(96);
        const float* oxp = ox.data(); const float* oyp = oy.data(); const float* ozp = oz.data();
        const float* orwp = orw.data(); const float* orw2p = orw2.data();
        const CellSlot* tbl = table.data();
        int slices[27][2];
        for (int si = sLo; si < sHi; ++si) {
          const CellSlot& slot = tbl[usedSlots[(size_t)si]];
          const int64_t cx = slot.key.x, cy = slot.key.y, cz = slot.key.z;
          int nSlices = 0;
          for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
              for (int64_t dz = -1; dz <= 1; ++dz) {
                const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
                while (tbl[h].key.x != kEmptyX && (tbl[h].key.x != qx || tbl[h].key.y != qy || tbl[h].key.z != qz))
                  h = (h + 1) & hMask;
                if (tbl[h].key.x != kEmptyX && tbl[h].beg < tbl[h].end) {
                  slices[nSlices][0] = tbl[h].beg; slices[nSlices][1] = tbl[h].end; ++nSlices;
                }
              }
          for (int p = slot.beg; p < slot.end; ++p) {
            nearC.clear(); farC.clear();
            const float ax = oxp[p], ay = oyp[p], az = ozp[p], arw = orwp[p];
            for (int s = 0; s < nSlices; ++s) {
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
              if (useAvx512) scores_detail::gatherDsspSliceAvx512(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
              else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
              if (useAvx2) scores_detail::gatherDsspSliceAvx2(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
              else
#endif
                scores_detail::gatherDsspSliceScalar(oxp, oyp, ozp, orwp, orw2p, slices[s][0], slices[s][1], ax, ay, az, arw, nearC, farC);
            }
            const int freeCount = scores_detail::evalDsspCands(orad[p], nearC, farC, useAvx2, useAvx512);
            surface[(size_t)origIdx[p]] = T.sumWeight[freeCount] * arw * arw;
          }
        }
      };
      const int nUsed = (int)usedSlots.size();
      const int nt = nGrid < 128 ? 1 : std::max(1, std::min((int)std::thread::hardware_concurrency(), nGrid / 128 + 1));
      scores_detail::dsspRanges(nUsed, nt, workSparse);
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  if (!outliers.empty()) {
    std::vector<scores_detail::DsspCand> nearC, farC;
    for (int i : outliers) {
      nearC.clear(); farC.clear();
      const A& a = pts[i];
      for (int j = 0; j < n; ++j) {
        if (!pts[j].finite) continue;
        const float ex = pts[j].x - a.x, ey = pts[j].y - a.y, ez = pts[j].z - a.z;
        const float d2 = ex * ex + ey * ey + ez * ez;
        const float test = a.rw + pts[j].rw;
        if (d2 < test * test && d2 > 0.0001f)
          (d2 < 16.0f ? nearC : farC).push_back({ ex, ey, ez, pts[j].rw, pts[j].rw2, d2 });
      }
      const int freeCount = scores_detail::evalDsspCands(a.radIdx, nearC, farC, useAvx2, useAvx512);
      surface[i] = T.sumWeight[freeCount] * a.rw * a.rw;
    }
  }
  for (int i = 0; i < n; ++i) acc[(size_t)pts[i].res] += surface[i];
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

// AF3's windowed rASA of one chain: DSSP accessibility over the residue's maximum (capped at 1),
// then the mean over a 25-residue window, the ends padded by reflection (numpy's 'reflect')
inline std::vector<double> windowedRasa(const std::vector<int>& acc, const ScoreChain& chain) {
  size_t L = acc.size();
  std::vector<double> rasa(L), out(L);
  for (size_t r = 0; r < L; ++r) rasa[r] = std::min(1.0, (double)acc[r] / maxAccessible(chain.residues[r].aa));
  const int window = 25, hw = (window - 1) / 2;
  auto at = [&](long i) -> double {
    if (L == 1) return rasa[0];
    long period = 2 * ((long)L - 1);
    long j = ((i % period) + period) % period;
    return rasa[j < (long)L ? j : period - j];
  };
  for (size_t r = 0; r < L; ++r) {
    double s = 0;
    for (long k = -hw; k <= hw; ++k) s += at((long)r + k);
    out[r] = s / window;
  }
  return out;
}

inline double fractionDisordered(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  std::vector<double> all;
  std::map<std::string, std::vector<double>> bySequence;    // identical chains share it, as in AF3
  for (auto& c : chains) {
    if (!c.protein) continue;
    std::string seq; for (auto& r : c.residues) seq += r.aa;
    auto it = bySequence.find(seq);
    if (it == bySequence.end()) {
      it = bySequence.emplace(seq, windowedRasa(dsspAccessibility(atoms, c, x), c)).first;
    }
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  if (all.empty()) return 0.0;
  size_t over = 0; for (double v : all) over += v > 0.581;
  return (double)over / all.size();
}

// the input's atoms and chains, built once a fold rather than once a sample: they are the input's, not the
// coordinates', and reading them re-parsed template.pdb (af3.cu bumps the generation at each fold - a serve
// job's input directory is reused with new contents)
inline LF_TLS int SCORE_ATOMS_GEN = 0;
struct FoldAtoms { std::vector<ScoreAtom> atoms; std::vector<ScoreChain> chains; };
inline const FoldAtoms& foldAtoms() {
  static LF_TLS FoldAtoms cached; static LF_TLS int gen = -1; static LF_TLS std::string dir;
  if (gen != SCORE_ATOMS_GEN || dir != DATA_DIR) {
    cached.atoms = scoreAtoms(DATA_DIR); cached.chains = scoreChains(cached.atoms); gen = SCORE_ATOMS_GEN; dir = DATA_DIR;
  }
  return cached;
}

// The Protenix family's own summary scores (dialect protenixScores: protenix2, mol1 - protenix/model/sample_confidence.py,
// af3-any-model 5d02965): a single chain's ipTM is 0 where AF3's is undefined, the ranking 0.8 ipTM + 0.2 pTM - 100
// has_clash with no disorder term, and the clash test over polymer chain PAIRS below
// (OpenDDE too - structuralTokens: native OpenDDE v1 is built on Protenix and scores as it does, sample_confidence.py:
// ranking_score = 0.8 iptm + 0.2 ptm + 0.5 * disorder(= 0) - 100 has_clash, calculate_iptm 0 for one chain, the same
// af3_clash; with AF3's +0.5 x disorder its near-tied samples were ranked by disorder alone)
inline bool protenixScores() { return M.flag("trunk.dialect.protenixScores") || M.flag("trunk.dialect.structuralTokens"); }
// helixfold3's (helixfold/model/utils.py, colabfold-jax model.py): ipTM 0 without an interface, the chain-pair clash
// test below, and its ranking_confidence 0.8 ipTM + 0.2 pTM - has_clash (no disorder term, a clash costs 1)
inline bool hf3Scores() { return M.flag("confidence.hf3"); }
// chai-1's (chai_lab 0.6.1 ranking/rank.py, ptm.py, clashes.py): aggregate_score 0.2 complex pTM + 0.8 interface pTM - 100
// has_inter_chain_clashes, no disorder term; one chain's interface pTM is 0 (its key mask is empty); the clash test the
// chain-pair one below with INCLUSIVE thresholds (>= 100 pairs, or >= half the smaller chain's atoms). Its dialect is the
// one chai-1 alone carries, its confidence head's
inline bool chaiScores() { return M.flag("trunk.dialect.chaiConfidence"); }
// RoseTTAFold3's (foundry rf3/inference_engines/rf3.py compute_ranking_score, metrics/predicted_error.py,
// metrics/clashing_chains.py): ranking 0.8 ipTM + 0.2 pTM - 100 has_clash, no disorder term; one chain's ipTM is 0
// (ComputeIPTM over an empty interface mask), so a single chain ranks 0.2 pTM; its clash test is hasClashRf3 below. Its
// dialect is the one rf3 alone carries, its confidence head's CA distogram
inline bool rf3Scores() { return M.flag("trunk.dialect.confidenceCaDgram"); }
inline double familyIptm(double iptm) {
  return (protenixScores() || hf3Scores() || chaiScores() || rf3Scores()) && std::isnan(iptm) ? 0.0 : iptm;
}
// Protenix's clash test (af3-any-model has_clash_helixfold3, HelixFold3's get_has_clash): over polymer atoms only, a
// pair of chains clashes when more than 100 atom PAIRS sit closer than 1.1 A, or more than half the smaller chain's
// atom count; one polymer chain never clashes
// (chai-1's: the same over >= 100 pairs or >= half the smaller chain. RoseTTAFold3's, foundry CountClashingChains: more
// than 100 pairs, or the count over max(chain_i.coord.shape[0], chain_j.coord.shape[0]) + 1e-6 above 0.5 - an
// AtomArrayStack's coords are [D, atoms, 3], so that is D, the samples drawn together, and the test reads count > D / 2;
// reproduced as written, since it is the verdict rf3's ranking carries: rf3Samples > 0 selects it)
inline bool hasClashChainPairs(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x,
                               bool inclusive = false, int rf3Samples = 0) {
  // (the close pairs counted through a grid of 1.1 A cells - each pair of chains' count the same as every-atom-against-every-
  // atom's, the same rounded coordinates and the same double test - where the all-pairs loop was 222 ms a sample at 2,278
  // tokens; merge review R55)
  std::vector<float> px, py, pz;
  std::vector<int> pch;
  px.reserve(atoms.size());
  py.reserve(atoms.size());
  pz.reserve(atoms.size());
  pch.reserve(atoms.size());
  std::vector<size_t> sizes;
  sizes.reserve(chains.size());
  for (const auto& c : chains) {
    if (!c.polymer) continue;
    const int ci = (int)sizes.size(); size_t k = 0;
    for (const auto& r : c.residues) for (size_t i : r.atoms) {
      const size_t sl = atoms[i].slot * 3;
      px.push_back(x[sl]);
      py.push_back(x[sl + 1]);
      pz.push_back(x[sl + 2]);
      pch.push_back(ci);
      ++k;
    }
    sizes.push_back(k);
  }
  const int nc = (int)sizes.size();
  if (nc < 2) return false;
  const int n = (int)px.size();
  if (n == 0) return false;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = scores_detail::scoresHasAvx512F() && scores_detail::scoresHasAvx2();
#else
  const bool useAvx512 = false;
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = !useAvx512 && scores_detail::scoresHasAvx2();
#else
  const bool useAvx2 = false;
#endif
  (void)useAvx512;
  (void)useAvx2;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  if (useAvx512) {
    scores_detail::pdbRoundArrayAvx512(px.data(), n);
    scores_detail::pdbRoundArrayAvx512(py.data(), n);
    scores_detail::pdbRoundArrayAvx512(pz.data(), n);
  } else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2) {
    scores_detail::pdbRoundArrayAvx2(px.data(), n);
    scores_detail::pdbRoundArrayAvx2(py.data(), n);
    scores_detail::pdbRoundArrayAvx2(pz.data(), n);
  } else
#endif
  {
    scores_detail::pdbRoundArrayScalar(px.data(), n);
    scores_detail::pdbRoundArrayScalar(py.data(), n);
    scores_detail::pdbRoundArrayScalar(pz.data(), n);
  }
  const double R2 = 1.1 * 1.1;
  const double cellW = 2.2;
  std::vector<int64_t> cx(n), cy(n), cz(n);
  std::vector<uint8_t> inGrid(n, 0);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
  if (useAvx512) {
    nGrid = scores_detail::gridFloorCoordsAvx512(px.data(), py.data(), pz.data(), n, cellW,
                                                 cx.data(), cy.data(), cz.data(), inGrid.data(), outliers,
                                                 minX, maxX, minY, maxY, minZ, maxZ);
  } else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2) {
    nGrid = scores_detail::gridFloorCoordsAvx2(px.data(), py.data(), pz.data(), n, cellW,
                                               cx.data(), cy.data(), cz.data(), inGrid.data(), outliers,
                                               minX, maxX, minY, maxY, minZ, maxZ);
  } else
#endif
  {
    nGrid = scores_detail::gridFloorCoordsScalar(px.data(), py.data(), pz.data(), n, cellW,
                                                 cx.data(), cy.data(), cz.data(), inGrid.data(), outliers,
                                                 minX, maxX, minY, maxY, minZ, maxZ);
  }
  std::vector<uint64_t> close((size_t)nc * nc, 0);
  if (nGrid > 0) {
    int nx = 0, ny = 0, nz = 0;
    if (scores_detail::denseBboxFits(minX, maxX, minY, maxY, minZ, maxZ, 131072, nx, ny, nz)) {
      const int nCells = nx * ny * nz;
      std::vector<int> off(nCells + 1, 0);
      std::vector<int> cellMinCh(nCells, nc), cellMaxCh(nCells, -1);
      std::vector<int> cellOf(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int c = ((int)(cx[i] - minX) * ny + (int)(cy[i] - minY)) * nz + (int)(cz[i] - minZ);
        cellOf[i] = c;
        ++off[c + 1];
        const int ch = pch[i];
        if (ch < cellMinCh[c]) cellMinCh[c] = ch;
        if (ch > cellMaxCh[c]) cellMaxCh[c] = ch;
      }
      for (int c = 0; c < nCells; ++c) off[c + 1] += off[c];
      const int safeCap = nGrid + 8;
      std::vector<float> ox(safeCap, 0.f), oy(safeCap, 0.f), oz(safeCap, 0.f);
      std::vector<int> och(safeCap, 0);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = px[i]; oy[p] = py[i]; oz[p] = pz[i]; och[p] = pch[i];
      }
#if LF_SCORES_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512) {
        if (scores_detail::hasClashChainPairsDenseAvx512(nx, ny, nz, off.data(), cellMinCh.data(), cellMaxCh.data(),
                                                         ox.data(), oy.data(), oz.data(), och.data(), safeCap, R2,
                                                         close.data(), nc, sizes.data(), inclusive, rf3Samples))
          return true;
      } else
#endif
#if LF_SCORES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) {
        if (scores_detail::hasClashChainPairsDenseAvx2(nx, ny, nz, off.data(), cellMinCh.data(), cellMaxCh.data(),
                                                       ox.data(), oy.data(), oz.data(), och.data(), safeCap, R2,
                                                       close.data(), nc, sizes.data(), inclusive, rf3Samples))
          return true;
      } else
#endif
      {
        (void)safeCap;
        if (scores_detail::hasClashChainPairsDenseScalar(nx, ny, nz, off.data(), cellMinCh.data(), cellMaxCh.data(),
                                                         ox.data(), oy.data(), oz.data(), och.data(), R2,
                                                         close.data(), nc, sizes.data(), inclusive, rf3Samples))
          return true;
      }
    } else {
      size_t hSize = 16;
      while (hSize < (size_t)nGrid * 2) hSize <<= 1;
      const uint32_t hMask = (uint32_t)(hSize - 1);
      const int64_t kEmptyX = std::numeric_limits<int64_t>::min();
      std::vector<scores_detail::CellKey> keys(hSize);
      std::vector<int> head(hSize, -1), next(n, -1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        uint32_t h = scores_detail::hashCell(cx[i], cy[i], cz[i]) & hMask;
        while (keys[h].x != kEmptyX && (keys[h].x != cx[i] || keys[h].y != cy[i] || keys[h].z != cz[i])) h = (h + 1) & hMask;
        if (keys[h].x == kEmptyX) keys[h] = { cx[i], cy[i], cz[i] };
        next[i] = head[h]; head[h] = i;
      }
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int ach = pch[i];
        if (ach == nc - 1) continue;
        const double ax = (double)px[i], ay = (double)py[i], az = (double)pz[i];
        for (int64_t dx = -1; dx <= 1; ++dx)
          for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int64_t qx = cx[i] + dx, qy = cy[i] + dy, qz = cz[i] + dz;
              uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
              while (keys[h].x != kEmptyX && (keys[h].x != qx || keys[h].y != qy || keys[h].z != qz)) h = (h + 1) & hMask;
              if (keys[h].x == kEmptyX) continue;
              for (int j = head[h]; j != -1; j = next[j]) {
                const int bch = pch[j];
                if (bch <= ach) continue;                // (each pair once, chain a before chain b)
                if (scores_detail::distSqNoContract(ax, ay, az, px[j], py[j], pz[j]) < R2 &&
                    scores_detail::recordClashChainPair(close.data(), nc, sizes.data(), inclusive, rf3Samples, ach, bch))
                  return true;
              }
            }
      }
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  for (int i : outliers) {
    const double ax = (double)px[i], ay = (double)py[i], az = (double)pz[i];
    const int ach = pch[i];
    for (int j = 0; j < n; ++j) {
      if (!std::isfinite(px[j]) || !std::isfinite(py[j]) || !std::isfinite(pz[j])) continue;
      if (pch[j] == ach) continue;
      // Avoid double-counting pairs between two outliers.
      if (!inGrid[j] && j <= i) continue;
      const int a = ach < pch[j] ? ach : pch[j];
      const int b = ach < pch[j] ? pch[j] : ach;
      if (scores_detail::distSqNoContract(ax, ay, az, px[j], py[j], pz[j]) < R2 &&
          scores_detail::recordClashChainPair(close.data(), nc, sizes.data(), inclusive, rf3Samples, a, b))
        return true;
    }
  }
  return false;
}
struct StructureScores { bool clash; double disordered; };
// samples: the samples a seed draws together (rf3's clash test reads it, above)
inline StructureScores structureScores(const std::vector<float>& x, int samples) {
  const FoldAtoms& fa = foldAtoms();
  const bool clash = rf3Scores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data(), false, std::max(1, samples))
                   : chaiScores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data(), true)
                   : protenixScores() || hf3Scores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data())
                   : hasClash(fa.atoms, fa.chains, x.data());
  return { clash, fractionDisordered(fa.atoms, fa.chains, x.data()) };
}
inline double rankingScore(double ptm, double iptm, const StructureScores& s) {
  if (protenixScores() || chaiScores() || rf3Scores()) return 0.8 * familyIptm(iptm) + 0.2 * ptm - 100.0 * (s.clash ? 1 : 0);
  if (hf3Scores()) return 0.8 * familyIptm(iptm) + 0.2 * ptm - 1.0 * (s.clash ? 1 : 0);
  double base = std::isnan(iptm) ? ptm : 0.8 * iptm + 0.2 * ptm;
  return base + 0.5 * s.disordered - 100.0 * (s.clash ? 1 : 0);
}

// Mol-1's written C-termini (dialect rebuildCterminalOxygens; mol/runner/inference.py fix_cterminal_carboxyl_oxygens,
// af3-any-model mol1_rebuild_cterminal_oxygens): each chain's LAST residue with C, CA, O and OXT keeps the oxygen nearer
// C as O, and OXT becomes its reflection across the C->CA axis - after the confidences, on the coordinates written.
// OpenDDE's (structuralTokens; OpenDDE 1.1.1 and 2.0.0 opendde/data/utils.py:242-362 _repair_terminal_oxt_coordinates,
// thresholds :26-32): only a PROTEIN chain's terminal OXT (mol_type "protein", :258-259 - a ligand entity, a free amino
// acid included, is "ligand": data/core/parser.py:1196-1199), never O, and only when it is invalid (C-OXT outside
// 1.0-1.7 A or O-OXT under 1.8, :312-322); skipped when C, O or OXT has a bond outside the residue (:272-286), when a
// reference atom is masked or not finite (:296-302), or when the predicted C-CA (1.3-1.7) or C-O (1.0-1.5) is unsound (:324-338).
// The OXT is the REFERENCE conformer's C->OXT vector rotated from the reference's C/CA/O frame into the prediction's
// (:340-360, the frame _local_coordinate_frame :218-239), the reference's own C-OXT and O-OXT held to the same bounds (:345-354)
inline std::vector<float> writtenCoordinates(const std::vector<float>& x) {
  const bool opendde = M.flag("trunk.dialect.structuralTokens");
  if (!opendde && !M.flag("trunk.dialect.rebuildCterminalOxygens")) return x;
  std::vector<float> y = x;
  const FoldAtoms& fa = foldAtoms();
  using V = std::array<double, 3>;
  auto sub = [](const V& p, const V& q) { return V{ p[0] - q[0], p[1] - q[1], p[2] - q[2] }; };
  auto dot = [](const V& p, const V& q) { return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]; };
  auto dist = [&](const V& p, const V& q) { const V d = sub(p, q); return std::sqrt(dot(d, d)); };
  // the columns (CA axis, O axis orthogonalised against it, their cross product), or none when either is degenerate
  auto frame = [&](const V& c, const V& ca, const V& o, V (&f)[3]) {
    V u = sub(ca, c); const double un = std::sqrt(dot(u, u));
    if (!std::isfinite(un) || un < 1e-6) return false;
    for (auto& e : u) e /= un;
    V w = sub(o, c); const double wu = dot(w, u);
    for (int k = 0; k < 3; ++k) w[k] -= wu * u[k];
    const double wn = std::sqrt(dot(w, w));
    if (!std::isfinite(wn) || wn < 1e-6) return false;
    for (auto& e : w) e /= wn;
    f[0] = u; f[1] = w; f[2] = V{ u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0] };
    return true;
  };
  std::vector<std::pair<size_t, size_t>> links;
  const float *refPos = nullptr, *refMask = nullptr;
  if (opendde) {
    links = pdbLinks(heldPath(DATA_DIR + "/template.pdb"));     // (declared bonds; a C terminus has no peptide bond onward)
    if (M.has("batch.refPos")) refPos = M.f("batch.refPos");
    if (M.has("batch.refMask")) refMask = M.f("batch.refMask");
    if (!refPos) return y;
  }
  for (auto& c : fa.chains) {
    if (c.residues.empty() || (opendde && !c.protein)) continue;
    const auto& last = c.residues.back().atoms;
    std::map<std::string, size_t> at, idx;
    for (size_t i : last) if (at.emplace(fa.atoms[i].name, fa.atoms[i].slot).second) idx[fa.atoms[i].name] = i; else idx.erase(fa.atoms[i].name);
    if (!at.count("C") || !at.count("CA") || !at.count("O") || !at.count("OXT")) continue;
    auto P = [&](const char* n) { const size_t sl = at[n]; return V{ x[sl * 3], x[sl * 3 + 1], x[sl * 3 + 2] }; };
    const V a = P("C"), ca = P("CA"), o = P("O"), oxt = P("OXT");
    if (opendde) {
      if (!idx.count("C") || !idx.count("CA") || !idx.count("O") || !idx.count("OXT")) continue;   // (exactly one of each)
      bool external = false;
      for (const char* n : { "C", "O", "OXT" })
        for (auto& l : links) {
          const size_t i = idx[n];
          if (l.first != i && l.second != i) continue;
          const size_t j = l.first == i ? l.second : l.first;
          if (std::find(last.begin(), last.end(), j) == last.end()) external = true;
        }
      if (external) continue;
      const char* names[4] = { "C", "CA", "O", "OXT" };
      V r[4]; bool usable = true;
      for (int k = 0; k < 4; ++k) {
        const size_t sl = at[names[k]];
        if (refMask && !refMask[sl]) usable = false;
        r[k] = V{ refPos[sl * 3], refPos[sl * 3 + 1], refPos[sl * 3 + 2] };
        for (double e : r[k]) if (!std::isfinite(e)) usable = false;
      }
      for (const V* p : { &a, &ca, &o }) for (double e : *p) if (!std::isfinite(e)) usable = false;
      if (!usable) continue;
      const double cOxt = dist(oxt, a), oOxt = dist(oxt, o);
      if (std::isfinite(cOxt) && cOxt >= 1.0 && cOxt <= 1.7 && std::isfinite(oOxt) && oOxt >= 1.8) continue;   // sound
      const double cCa = dist(ca, a), cO = dist(o, a);
      if (!(cCa >= 1.3 && cCa <= 1.7 && cO >= 1.0 && cO <= 1.5)) continue;
      V pf[3], rf[3];
      if (!frame(a, ca, o, pf) || !frame(r[0], r[1], r[2], rf)) continue;
      const V v = sub(r[3], r[0]);
      const double rcOxt = std::sqrt(dot(v, v)), roOxt = dist(r[3], r[2]);
      if (!(rcOxt >= 1.0 && rcOxt <= 1.7 && roOxt >= 1.8)) continue;
      // rotation = pred_frame @ ref_frame.T, both with the axes as columns: OXT = C + sum_m pf[m] (rf[m] . v)
      V out = a;
      for (int m = 0; m < 3; ++m) { const double t = dot(rf[m], v); for (int k = 0; k < 3; ++k) out[k] += pf[m][k] * t; }
      for (int k = 0; k < 3; ++k) y[at["OXT"] * 3 + k] = (float)out[k];
      continue;
    }
    const auto b = dist(o, a) <= dist(oxt, a) ? o : oxt;
    const double len = std::max(dist(ca, a), 1e-8);
    V u, v; double vu = 0;
    for (int k = 0; k < 3; ++k) { u[k] = (ca[k] - a[k]) / len; v[k] = b[k] - a[k]; vu += v[k] * u[k]; }
    for (int k = 0; k < 3; ++k) {
      y[at["O"] * 3 + k] = (float)b[k];
      y[at["OXT"] * 3 + k] = (float)(a[k] + 2.0 * vu * u[k] - v[k]);
    }
  }
  return y;
}

// af3 --score-pdb=FILE: the two terms for any PDB (the oracle's input, without a fold)
inline int scorePdbMain(const std::string& path) {
  std::ifstream in(path);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
  std::vector<float> x;
  std::vector<ScoreAtom> atoms;
  try {
    atoms = pdbAtoms(in, &x, true);
  } catch (const std::runtime_error& e) {
    fprintf(stderr, "%s: %s\n", path.c_str(), e.what());
    return 1;
  }
  std::vector<ScoreChain> chains = scoreChains(atoms);
  printf("%s: fraction_disordered %.6f  has_clash %d\n", path.c_str(), fractionDisordered(atoms, chains, x.data()),
         (int)hasClash(atoms, chains, x.data()));
  return 0;
}

inline std::vector<size_t> writeStructure(const std::string& path, const std::vector<float>& x, const float* bfactors) {
  const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
  if (x.size() < slots * 3) {
    fprintf(stderr, "the structure to write has %zu coordinates where %zu atom slots want %zu\n", x.size(), slots, slots * 3);
    exit(1);
  }
  const std::vector<float> written = writtenCoordinates(x);
  return cifPath(path) ? writeCif(path, written, bfactors, foldAtoms().atoms, pdbLinks(heldPath(DATA_DIR + "/template.pdb"))) : writePdb(path, written, bfactors);
}
