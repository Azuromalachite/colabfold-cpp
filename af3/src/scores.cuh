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
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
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
  const int n = (int)pts.size();
  if (n == 0) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  const double cellW = 2.2;
  std::vector<int64_t> cx(n), cy(n), cz(n);
  std::vector<uint8_t> inGrid(n, 0);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    if (!scores_detail::inGridRange(pts[i].x, pts[i].y, pts[i].z)) { outliers.push_back(i); continue; }
    const int64_t x0 = (int64_t)std::floor((double)pts[i].x / cellW);
    const int64_t y0 = (int64_t)std::floor((double)pts[i].y / cellW);
    const int64_t z0 = (int64_t)std::floor((double)pts[i].z / cellW);
    cx[i] = x0; cy[i] = y0; cz[i] = z0; inGrid[i] = 1; ++nGrid;
    minX = std::min(minX, x0); maxX = std::max(maxX, x0);
    minY = std::min(minY, y0); maxY = std::max(maxY, y0);
    minZ = std::min(minZ, z0); maxZ = std::max(maxZ, z0);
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
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid);
      std::vector<int> och(nGrid), osq(nGrid);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z;
        och[p] = pts[i].chain; osq[p] = pts[i].seq;
      }
      for (int ix = 0; ix < nx; ++ix) {
        const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
        for (int iy = 0; iy < ny; ++iy) {
          const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
          const int rowBase = (ix * ny + iy) * nz;
          if (off[rowBase] == off[rowBase + nz]) continue;
          for (int iz = 0; iz < nz; ++iz) {
            const int aBeg = off[rowBase + iz], aEnd = off[rowBase + iz + 1];
            if (aBeg == aEnd) continue;
            const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
            for (int i = aBeg; i < aEnd; ++i) {
              const float ax = ox[i], ay = oy[i], az = oz[i];
              const int ach = och[i], asq = osq[i];
              bool cl = false;
              for (int jx = x0; jx <= x1 && !cl; ++jx) {
                for (int jy = y0; jy <= y1 && !cl; ++jy) {
                  const int bBase = (jx * ny + jy) * nz;
                  const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
                  for (int j = bBeg; j < bEnd; ++j) {
                    if (ach == och[j] && std::abs((int64_t)asq - (int64_t)osq[j]) <= 1) continue;
                    const double ex = (double)ax - ox[j], ey = (double)ay - oy[j], ez = (double)az - oz[j];
                    if (ex * ex + ey * ey + ez * ez <= R2) { cl = true; break; }    // query_ball_point: distance <= r
                  }
                }
              }
              if (cl && recordClash(ach)) return true;
            }
          }
        }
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
        const P& pi = pts[i];
        bool cl = false;
        for (int64_t dx = -1; dx <= 1 && !cl; ++dx)
          for (int64_t dy = -1; dy <= 1 && !cl; ++dy)
            for (int64_t dz = -1; dz <= 1 && !cl; ++dz) {
              const int64_t qx = cx[i] + dx, qy = cy[i] + dy, qz = cz[i] + dz;
              uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
              while (keys[h].x != kEmptyX && (keys[h].x != qx || keys[h].y != qy || keys[h].z != qz)) h = (h + 1) & hMask;
              if (keys[h].x == kEmptyX) continue;
              for (int j = head[h]; j != -1; j = next[j]) {
                const P& pj = pts[j];
                if (pi.chain == pj.chain && std::abs((int64_t)pi.seq - (int64_t)pj.seq) <= 1) continue;
                const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
                if (ex * ex + ey * ey + ez * ez <= R2) { cl = true; break; }    // query_ball_point: distance <= r
              }
            }
        if (cl && recordClash(pi.chain)) return true;
      }
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  for (int i : outliers) {
    const P& pi = pts[i];
    bool cl = false;
    for (int j = 0; j < n; ++j) {
      const P& pj = pts[j];
      if (pi.chain == pj.chain && std::abs((int64_t)pi.seq - (int64_t)pj.seq) <= 1) continue;
      const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
      if (ex * ex + ey * ey + ez * ez <= R2) { cl = true; break; }
    }
    if (cl && recordClash(pi.chain)) return true;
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
  struct P { float x, y, z; int chain; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
  std::vector<size_t> sizes;
  sizes.reserve(chains.size());
  for (const auto& c : chains) {
    if (!c.polymer) continue;
    const int ci = (int)sizes.size(); size_t k = 0;
    for (const auto& r : c.residues) for (size_t i : r.atoms) {
      const size_t sl = atoms[i].slot * 3;
      pts.push_back({ pdbRound(x[sl]), pdbRound(x[sl + 1]), pdbRound(x[sl + 2]), ci }); ++k;
    }
    sizes.push_back(k);
  }
  const int nc = (int)sizes.size();
  if (nc < 2) return false;
  const int n = (int)pts.size();
  const double R2 = 1.1 * 1.1;
  const double cellW = 2.2;
  std::vector<int64_t> cx(n), cy(n), cz(n);
  std::vector<uint8_t> inGrid(n, 0);
  std::vector<int> outliers;
  int64_t minX = std::numeric_limits<int64_t>::max(), maxX = std::numeric_limits<int64_t>::min();
  int64_t minY = minX, maxY = maxX, minZ = minX, maxZ = maxX;
  int nGrid = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y) || !std::isfinite(pts[i].z)) continue;
    if (!scores_detail::inGridRange(pts[i].x, pts[i].y, pts[i].z)) { outliers.push_back(i); continue; }
    const int64_t x0 = (int64_t)std::floor((double)pts[i].x / cellW);
    const int64_t y0 = (int64_t)std::floor((double)pts[i].y / cellW);
    const int64_t z0 = (int64_t)std::floor((double)pts[i].z / cellW);
    cx[i] = x0; cy[i] = y0; cz[i] = z0; inGrid[i] = 1; ++nGrid;
    minX = std::min(minX, x0); maxX = std::max(maxX, x0);
    minY = std::min(minY, y0); maxY = std::max(maxY, y0);
    minZ = std::min(minZ, z0); maxZ = std::max(maxZ, z0);
  }
  std::vector<uint64_t> close((size_t)nc * nc, 0);
  auto recordPair = [&](int a, int b) -> bool {
    const uint64_t c = ++close[(size_t)a * nc + b];
    if (rf3Samples > 0) return c > 100 || (double)c / (rf3Samples + 1e-6) > 0.5;
    const double ratio = (double)c / (double)std::min(sizes[a], sizes[b]);
    return inclusive ? c >= 100 || ratio >= 0.5 : c > 100 || ratio > 0.5;    // (each rule only grows with c: the first yes is the verdict)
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
      std::vector<float> ox(nGrid), oy(nGrid), oz(nGrid);
      std::vector<int> och(nGrid);
      std::vector<int> cur(off.begin(), off.end() - 1);
      for (int i = 0; i < n; ++i) {
        if (!inGrid[i]) continue;
        const int p = cur[cellOf[i]]++;
        ox[p] = pts[i].x; oy[p] = pts[i].y; oz[p] = pts[i].z; och[p] = pts[i].chain;
      }
      for (int ix = 0; ix < nx; ++ix) {
        const int x0 = ix > 0 ? ix - 1 : 0, x1 = ix + 1 < nx ? ix + 1 : nx - 1;
        for (int iy = 0; iy < ny; ++iy) {
          const int y0 = iy > 0 ? iy - 1 : 0, y1 = iy + 1 < ny ? iy + 1 : ny - 1;
          const int rowBase = (ix * ny + iy) * nz;
          if (off[rowBase] == off[rowBase + nz]) continue;
          for (int iz = 0; iz < nz; ++iz) {
            const int aBeg = off[rowBase + iz], aEnd = off[rowBase + iz + 1];
            if (aBeg == aEnd) continue;
            const int z0 = iz > 0 ? iz - 1 : 0, z1 = iz + 1 < nz ? iz + 1 : nz - 1;
            for (int i = aBeg; i < aEnd; ++i) {
              const int ach = och[i];
              if (ach == nc - 1) continue;                // (each pair once, chain a before chain b)
              const float ax = ox[i], ay = oy[i], az = oz[i];
              for (int jx = x0; jx <= x1; ++jx) {
                for (int jy = y0; jy <= y1; ++jy) {
                  const int bBase = (jx * ny + jy) * nz;
                  const int bBeg = off[bBase + z0], bEnd = off[bBase + z1 + 1];
                  for (int j = bBeg; j < bEnd; ++j) {
                    const int bch = och[j];
                    if (bch <= ach) continue;
                    const double ex = (double)ax - ox[j], ey = (double)ay - oy[j], ez = (double)az - oz[j];
                    if (ex * ex + ey * ey + ez * ez < R2 && recordPair(ach, bch)) return true;
                  }
                }
              }
            }
          }
        }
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
        const P& p = pts[i];
        if (p.chain == nc - 1) continue;
        for (int64_t dx = -1; dx <= 1; ++dx)
          for (int64_t dy = -1; dy <= 1; ++dy)
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int64_t qx = cx[i] + dx, qy = cy[i] + dy, qz = cz[i] + dz;
              uint32_t h = scores_detail::hashCell(qx, qy, qz) & hMask;
              while (keys[h].x != kEmptyX && (keys[h].x != qx || keys[h].y != qy || keys[h].z != qz)) h = (h + 1) & hMask;
              if (keys[h].x == kEmptyX) continue;
              for (int j = head[h]; j != -1; j = next[j]) {
                const P& q = pts[j];
                if (q.chain <= p.chain) continue;                // (each pair once, chain a before chain b)
                const double ex = (double)p.x - q.x, ey = (double)p.y - q.y, ez = (double)p.z - q.z;
                if (ex * ex + ey * ey + ez * ez < R2 && recordPair(p.chain, q.chain)) return true;
              }
            }
      }
    }
  }
  // Exact fallback for extreme finite coordinates outside |coord| <= 1e12.
  for (int i : outliers) {
    const P& p = pts[i];
    for (int j = 0; j < n; ++j) {
      if (!std::isfinite(pts[j].x) || !std::isfinite(pts[j].y) || !std::isfinite(pts[j].z)) continue;
      if (pts[j].chain == p.chain) continue;
      // Avoid double-counting pairs between two outliers.
      if (!inGrid[j] && j <= i) continue;
      const int a = p.chain < pts[j].chain ? p.chain : pts[j].chain;
      const int b = p.chain < pts[j].chain ? pts[j].chain : p.chain;
      const double ex = (double)p.x - pts[j].x, ey = (double)p.y - pts[j].y, ez = (double)p.z - pts[j].z;
      if (ex * ex + ey * ey + ez * ez < R2 && recordPair(a, b)) return true;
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
