// Bit-exact 0-ULP parity and warm ABBA benchmark test for OFold's SIMD _template_geometry
// (SoA active-token packing + runtime-dispatched AVX2 4-wide / AVX-512F 8-wide row kernels).
//
// Build & run parity (all 4 IEEE rounding modes, edge cases, end-to-end featurise):
//   g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -pthread
//       -I. -Ifeaturise featurise/ofold_template_geometry_perf_parity_test.cpp -o /tmp/ofold_tgeom_test
//   /tmp/ofold_tgeom_test
//   /tmp/ofold_tgeom_test --digest
//   /tmp/ofold_tgeom_test --ref-digest=<hex>
//   /tmp/ofold_tgeom_test --bench
#include "ofold_features.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

uint64_t gDiffs = 0;

inline uint32_t f2u(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline uint64_t fnv1aBytes(uint64_t h, const void* data, size_t nbytes) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

void checkExactVec(const std::vector<float>& got, const std::vector<float>& want, const char* label,
                   bool allowNanSignDiff = false) {
  if (got.size() != want.size()) {
    std::fprintf(stderr, "MISMATCH %s: size got=%zu want=%zu\n", label, got.size(), want.size());
    ++gDiffs;
    return;
  }
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const uint32_t ug = f2u(got[i]), uw = f2u(want[i]);
    if (ug != uw) {
      if (allowNanSignDiff && std::isnan(got[i]) && std::isnan(want[i])) continue;
      if (bad < 5) {
        std::fprintf(stderr, "MISMATCH %s[%zu]: got=%g (0x%08x) want=%g (0x%08x)\n",
                     label, i, (double)got[i], ug, (double)want[i], uw);
      }
      ++bad;
      ++gDiffs;
    }
  }
  if (bad > 5) {
    std::fprintf(stderr, "MISMATCH %s: %zu total bit diffs\n", label, bad);
  }
}

void initDistogramBounds(float lower[39], float upper[39]) noexcept {
  const double step = (50.75 - 3.25) / 38.0;
  for (int i = 0; i < 39; ++i) {
    const float v = (float)(i == 38 ? 50.75 : (double)i * step + 3.25);
    lower[i] = v * v;
  }
  for (int i = 0; i < 38; ++i) upper[i] = lower[i + 1];
  upper[38] = 1e8f;
}

// Stock reference row kernel (AoS scalar, exact original ofold_features.h math).
struct RefActiveTok {
  int j, frame;
  double pbm, bbm;
  double pb0, pb1, pb2;
  double a0, a1, a2;
};

void stockGeometryRow(
    size_t nAct, const RefActiveTok* actPtr, int fi,
    double ai0, double ai1, double ai2,
    double pbi0, double pbi1, double pbi2,
    double pbmi, double bbmi,
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
    const float lower[39], const float upper[39],
    float* distRow, float* pbmRow, float* bbmRow, float* unitRow) noexcept {
  for (size_t ajIdx = 0; ajIdx < nAct; ++ajIdx) {
    const RefActiveTok& at = actPtr[ajIdx];
    const size_t j = (size_t)at.j;
    const bool same = at.frame == fi;
    const double pb2 = same ? pbmi * at.pbm : 0.0;
    const double bb2 = same ? bbmi * at.bbm : 0.0;
    if (pb2 != 0.0) {
      pbmRow[j] = (float)pb2;
      const double dx = pbi0 - at.pb0;
      const double dy = pbi1 - at.pb1;
      const double dz = pbi2 - at.pb2;
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > (double)lower[0] && d2 < (double)upper[38]) {
        const float d2f = (float)d2;
        if (d2f > lower[0] && d2f < upper[38]) {
          if (d2f > lower[38]) {
            distRow[j * 39 + 38] = (float)pb2;
          } else {
            int lo = 0, hi = 38;
            int mid = 19; if (d2f >= lower[mid]) lo = mid; else hi = mid;
            mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
            mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
            mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
            mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
            if (d2f >= lower[lo + 1]) ++lo;
            if (d2f > lower[lo] && d2f < upper[lo]) distRow[j * 39 + lo] = (float)pb2;
          }
        }
      }
    }
    const double df0 = at.a0 - ai0, df1 = at.a1 - ai1, df2 = at.a2 - ai2;
    const double l0 = r00 * df0 + r01 * df1 + r02 * df2;
    const double l1 = r10 * df0 + r11 * df1 + r12 * df2;
    const double l2 = r20 * df0 + r21 * df1 + r22 * df2;
    float* const u = unitRow + j * 3;
    if (bb2 != 0.0) {
      bbmRow[j] = (float)bb2;
      const double ln = std::sqrt(l0 * l0 + l1 * l1 + l2 * l2) + 1e-06;
      u[0] = (float)(l0 / ln * bb2);
      u[1] = (float)(l1 / ln * bb2);
      u[2] = (float)(l2 / ln * bb2);
    } else {
      if (std::signbit(l0)) u[0] = -0.0f;
      if (std::signbit(l1)) u[1] = -0.0f;
      if (std::signbit(l2)) u[2] = -0.0f;
    }
  }
}

struct SplitMix64 {
  uint64_t s;
  uint64_t next() noexcept {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform(double lo, double hi) noexcept {
    return lo + (hi - lo) * ((double)(next() >> 11) * (1.0 / 9007199254740992.0));
  }
};

// Build a minimal self-contained CCD text for GLY, ALA, VAL, CYS, SER (no external fixture dependency).
std::string buildMiniCcd() {
  struct AtomDef { const char* id; const char* sym; double x, y, z; };
  struct BondDef { const char* a; const char* b; const char* ord; };
  auto emit = [](const char* code, const char* type, const std::vector<AtomDef>& atoms,
                 const std::vector<BondDef>& bonds) {
    std::ostringstream s;
    s << "data_" << code << "\n"
      << "_chem_comp.id " << code << "\n"
      << "_chem_comp.type \"" << type << "\"\n"
      << "loop_\n"
      << "_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      << "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      << "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      << "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
    for (const auto& a : atoms) {
      const char* leave = (std::strcmp(a.id, "OXT") == 0) ? "Y" : "N";
      s << code << " " << a.id << " " << a.sym << " 0 " << leave << " "
        << a.x << " " << a.y << " " << a.z << "\n";
    }
    s << "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      << "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n";
    for (const auto& b : bonds) {
      s << code << " " << b.a << " " << b.b << " " << b.ord << " N\n";
    }
    return s.str();
  };
  std::string out;
  out += emit("GLY", "L-peptide linking",
              {{"N", "N", -1.45, 0.0, 0.0}, {"CA", "C", 0.0, 0.0, 0.0},
               {"C", "C", 0.55, 1.42, 0.0}, {"O", "O", 1.76, 1.62, 0.0},
               {"OXT", "O", -0.35, 2.40, 0.0}},
              {{"N", "CA", "SING"}, {"CA", "C", "SING"}, {"C", "O", "DOUB"}, {"C", "OXT", "SING"}});
  out += emit("ALA", "L-peptide linking",
              {{"N", "N", -1.45, 0.0, 0.0}, {"CA", "C", 0.0, 0.0, 0.0},
               {"C", "C", 0.55, 1.42, 0.0}, {"O", "O", 1.76, 1.62, 0.0},
               {"CB", "C", 0.52, -0.75, 1.21}, {"OXT", "O", -0.35, 2.40, 0.0}},
              {{"N", "CA", "SING"}, {"CA", "C", "SING"}, {"C", "O", "DOUB"},
               {"CA", "CB", "SING"}, {"C", "OXT", "SING"}});
  out += emit("VAL", "L-peptide linking",
              {{"N", "N", -1.45, 0.0, 0.0}, {"CA", "C", 0.0, 0.0, 0.0},
               {"C", "C", 0.55, 1.42, 0.0}, {"O", "O", 1.76, 1.62, 0.0},
               {"CB", "C", 0.52, -0.75, 1.21}, {"CG1", "C", 2.04, -0.75, 1.21},
               {"CG2", "C", -0.02, -2.18, 1.21}, {"OXT", "O", -0.35, 2.40, 0.0}},
              {{"N", "CA", "SING"}, {"CA", "C", "SING"}, {"C", "O", "DOUB"},
               {"CA", "CB", "SING"}, {"CB", "CG1", "SING"}, {"CB", "CG2", "SING"}, {"C", "OXT", "SING"}});
  return out;
}

std::string makeTemplateCif(int L, double offX, double offY, double offZ, bool adversarial) {
  std::ostringstream s;
  s << "data_T\n"
    << "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n";
  for (int i = 0; i < L; ++i) {
    const char* res = (i % 5 == 0) ? "GLY" : ((i % 3 == 0) ? "VAL" : "ALA");
    s << "1 " << (i + 1) << " " << res << "\n";
  }
  s << "loop_\n"
    << "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
    << "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
    << "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
    << "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
    << "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
    << "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int id = 1;
  for (int i = 0; i < L; ++i) {
    const char* res = (i % 5 == 0) ? "GLY" : ((i % 3 == 0) ? "VAL" : "ALA");
    const double t = i * 0.25;
    double cx = offX + 18.0 * std::cos(t) + 0.12 * i;
    double cy = offY + 18.0 * std::sin(t) - 0.08 * i;
    double cz = offZ + 0.45 * i;
    if (adversarial && i == 2) { cx = -0.0; cy = -0.0; cz = -0.0; }
    if (adversarial && i == 7) { cx = -12.5; cy = -3.25; cz = -4.5; }
    auto put = [&](const char* el, const char* nm, double x, double y, double z) {
      s << "ATOM " << id++ << " " << el << " " << nm << " . " << res << " A 1 " << (i + 1)
        << " " << x << " " << y << " " << z << " 1.0 20.0 " << (i + 1) << " A 1\n";
    };
    const bool dropN = adversarial && (i % 11 == 3);
    const bool dropCB = adversarial && (i % 9 == 4);
    if (!dropN) put("N", "N", cx - 1.2, cy + 0.4, cz - 0.3);
    put("C", "CA", cx, cy, cz);
    put("C", "C", cx + 1.3, cy - 0.2, cz + 0.5);
    if (i % 5 != 0 && !dropCB) {
      double bx = cx + 0.2, by = cy + 1.4, bz = cz - 0.6;
      if (adversarial && i == 1) { bx = 0.0; by = 0.0; bz = 0.0; }
      if (adversarial && i == 4) { bx = 3.25; by = 0.0; bz = 0.0; }       // exact lower[0] from res 1
      if (adversarial && i == 6) { bx = 50.75; by = 0.0; bz = 0.0; }      // exact lower[38] from res 1
      if (adversarial && i == 8) { bx = 10000.0; by = 0.0; bz = 0.0; }    // exact upper[38] = 1e8 from res 1
      put("C", "CB", bx, by, bz);
    }
  }
  return s.str();
}

lf::ofold::Input buildEndToEndInput(int lenA, int lenB, bool adversarial) {
  lf::ofold::Input in;
  auto makeChain = [&](const std::string& id, int L, double baseOff) {
    lf::ofold::Chain ch;
    ch.kind = "protein";
    ch.id = id;
    ch.codes.reserve((size_t)L);
    for (int i = 0; i < L; ++i) ch.codes.push_back((i % 5 == 0) ? "GLY" : ((i % 3 == 0) ? "VAL" : "ALA"));
    std::vector<std::pair<int, int>> mp;
    for (int i = 0; i < L; ++i) {
      if (adversarial && (i == 0 || i == L - 1 || i % 13 == 5)) continue;  // exercise nAct < T and gaps
      mp.push_back({i, i});
    }
    for (int slot = 0; slot < 4; ++slot) {
      ch.templates.push_back({makeTemplateCif(L, baseOff + slot * 3.1 - 5.0, slot * -2.7 + 4.0, slot * 1.9, adversarial), mp});
    }
    return ch;
  };
  in.chains.push_back(makeChain("A", lenA, 0.0));
  if (lenB > 0) in.chains.push_back(makeChain("B", lenB, -25.0));
  return in;
}

uint64_t hashTemplateOutputs(const lf::ofold::Features& F, uint64_t h = 14695981039346656037ULL) noexcept {
  h = fnv1aBytes(h, F.distogram.data(), F.distogram.size() * sizeof(float));
  h = fnv1aBytes(h, F.pseudoBetaMask.data(), F.pseudoBetaMask.size() * sizeof(float));
  h = fnv1aBytes(h, F.unitVector.data(), F.unitVector.size() * sizeof(float));
  h = fnv1aBytes(h, F.backboneFrameMask.data(), F.backboneFrameMask.size() * sizeof(float));
  return h;
}

// Compute canonical cross-build digest across ALL 4 IEEE rounding modes on adversarial multi-chain featurise().
uint64_t computeCrossBuildDigest() {
  const std::string ccdText = buildMiniCcd();
  lf::Args emptyArgs({});
  lf::ofold::CcdSource ccd(emptyArgs);
  ccd.addUser(ccdText);
  const lf::ofold::Input inAdv = buildEndToEndInput(45, 29, true);
  const lf::ofold::Input inDense = buildEndToEndInput(37, 0, false);

  const int origRound = std::fegetround();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  uint64_t digest = 14695981039346656037ULL;
  for (int m : modes) {
    if (std::fesetround(m) != 0) {
      std::fprintf(stderr, "fesetround(%d) failed\n", m);
      ++gDiffs;
    }
    const lf::ofold::Features fAdv = lf::ofold::featurise(inAdv, ccd, 64);
    digest = hashTemplateOutputs(fAdv, digest);
    const lf::ofold::Features fDense = lf::ofold::featurise(inDense, ccd, 64);
    digest = hashTemplateOutputs(fDense, digest);
  }
  std::fesetround(origRound);
  return digest;
}

// Direct row-kernel differential fuzzing: Scalar vs AVX2 vs AVX-512F vs Stock across all 4 rounding modes,
// NaN/Inf/-0.0/exact-boundary/tie/scattered-j/all-tail-lengths edge cases.
void testRowKernelsAllRoundingModes() {
  float lower[39], upper[39];
  initDistogramBounds(lower, upper);

  const int origRound = std::fegetround();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};

  const std::vector<size_t> tailSizes = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 33, 64, 71};
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "fesetround failed for %s\n", modeNames[mi]);
      ++gDiffs;
      continue;
    }
    SplitMix64 rng{0x123456789ABCDEF0ULL ^ (uint64_t)(mi * 0x9e3779b9ULL)};

    // A) Exhaustive boundary / tie / NaN / Inf / -0.0 / mixed-mask row tests
    for (int pattern = 0; pattern < 4; ++pattern) {
      // pattern 0: contiguous j, exact boundaries & neighbors
      // pattern 1: scattered j (gaps of 1..3), exact boundaries & neighbors
      // pattern 2: contiguous j, NaN/Inf/-0.0/mixed bb2 & pb2 & frames
      // pattern 3: scattered j, non-unit / negative / -0.0 masks + zero distances
      std::vector<RefActiveTok> refToks;
      lf::ofold::detail::ActiveTemplateSoa soa;
      int curJ = (pattern & 1) ? 2 : 0;
      auto pushTok = [&](int frame, double pbm, double bbm, double pb0, double pb1, double pb2,
                         double a0, double a1, double a2) {
        refToks.push_back({curJ, frame, pbm, bbm, pb0, pb1, pb2, a0, a1, a2});
        soa.j.push_back(curJ);
        soa.frame.push_back(frame);
        soa.pbm.push_back(pbm);
        soa.bbm.push_back(bbm);
        soa.pb0.push_back(pb0);
        soa.pb1.push_back(pb1);
        soa.pb2.push_back(pb2);
        soa.a0.push_back(a0);
        soa.a1.push_back(a1);
        soa.a2.push_back(a2);
        curJ += (pattern & 1) ? (1 + (int)(rng.next() % 3)) : 1;
      };

      if (pattern <= 1) {
        // Exact boundary distances along x-axis from pbi=(0,0,0)
        for (int k = 0; k < 39; ++k) {
          const double edge = std::sqrt((double)lower[k]);
          const double loEdge = std::sqrt((double)std::nextafter(lower[k], -INFINITY));
          const double hiEdge = std::sqrt((double)std::nextafter(lower[k], INFINITY));
          pushTok(0, 1.0, 1.0, loEdge, 0.0, 0.0, -edge, 0.0, 0.0);
          pushTok(0, 1.0, 1.0, edge, 0.0, 0.0, 0.0, -edge, 0.0);
          pushTok(0, 1.0, 1.0, hiEdge, 0.0, 0.0, 0.0, 0.0, -edge);
          // Halfway double between lower[k] and nextafter(lower[k], +inf) -> rounding-mode sensitive!
          const double halfUp = 0.5 * ((double)lower[k] + (double)std::nextafter(lower[k], INFINITY));
          pushTok(0, 1.0, 0.0, std::sqrt(halfUp), 0.0, 0.0, -1.0, -2.0, -3.0);
        }
        // upper[38] = 1e8f boundary + 0 distance + negative zeros
        pushTok(0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        pushTok(0, 1.0, 0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0);
        pushTok(0, 1.0, 1.0, std::sqrt((double)std::nextafter(1e8f, 0.f)), 0.0, 0.0, 1.0, 2.0, 3.0);
        pushTok(0, 1.0, 1.0, 10000.0, 0.0, 0.0, -1.0, 2.0, -3.0);
        pushTok(0, 1.0, 1.0, 10001.0, 0.0, 0.0, 1.0, -2.0, 3.0);
        pushTok(1, 1.0, 1.0, 10.0, 0.0, 0.0, -5.0, -6.0, -7.0);  // different frame
      } else if (pattern == 2) {
        const double specialCoords[] = {0.0, -0.0, 1.0, -1.0, 3.25, 50.75, 1e4, 1e19, -1e19, inf, -inf, qnan};
        for (int idx = 0; idx < 64; ++idx) {
          const int fr = (idx % 7 == 0) ? 1 : 0;
          const double pbm = (idx % 5 == 0) ? 0.0 : 1.0;
          const double bbm = (idx % 3 == 0) ? 0.0 : 1.0;
          const double c0 = specialCoords[idx % 12];
          const double c1 = specialCoords[(idx * 5 + 3) % 12];
          const double c2 = specialCoords[(idx * 7 + 1) % 12];
          pushTok(fr, pbm, bbm, c0, c1, c2, c2, c0, c1);
        }
      } else {
        const double maskVals[] = {0.0, -0.0, 1.0, 0.5, -1.0, 2.25, qnan};
        for (int idx = 0; idx < 63; ++idx) {
          const int fr = (idx / 5) % 2;
          const double pbm = maskVals[idx % 7];
          const double bbm = maskVals[(idx * 3 + 1) % 7];
          pushTok(fr, pbm, bbm, rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0),
                  rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0), rng.uniform(-60.0, 60.0));
        }
      }

      const size_t T = (size_t)curJ + 4;
      const double ai0 = (pattern <= 1) ? 0.0 : -1.25;
      const double ai1 = (pattern <= 1) ? 0.0 : 2.5;
      const double ai2 = (pattern <= 1) ? 0.0 : -0.75;
      const double pbi0 = 0.0, pbi1 = 0.0, pbi2 = 0.0;
      const double pbmi = (pattern == 3) ? 0.75 : 1.0;
      const double bbmi = (pattern == 3) ? 0.5 : 1.0;
      // Orthonormal rotation matrix with all non-zero entries for pattern==2 (avoids IEEE-unspecified
      // NaN+NaN sign-bit commutativity when 0*Inf adds to +qNaN), and zero-entry rotation otherwise.
      const double r00 = (pattern == 2) ?  0.36 : 0.36;
      const double r01 = (pattern == 2) ?  0.48 : 0.48;
      const double r02 = (pattern == 2) ? -0.80 : -0.8;
      const double r10 = (pattern == 2) ? -0.48 : -0.8;
      const double r11 = (pattern == 2) ?  0.80 : 0.6;
      const double r12 = (pattern == 2) ?  0.36 : 0.0;
      const double r20 = (pattern == 2) ?  0.80 : 0.48;
      const double r21 = (pattern == 2) ?  0.36 : 0.64;
      const double r22 = (pattern == 2) ?  0.48 : 0.6;

      std::vector<float> refD(T * 39, 0.f), refP(T, 0.f), refB(T, 0.f), refU(T * 3, 0.f);
      stockGeometryRow(refToks.size(), refToks.data(), 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
                       r00, r01, r02, r10, r11, r12, r20, r21, r22, lower, upper,
                       refD.data(), refP.data(), refB.data(), refU.data());

      const bool nanPattern = (pattern >= 2);
      auto verifyKernel = [&](const char* kname, auto fn) {
        std::vector<float> d(T * 39, 0.f), p(T, 0.f), b(T, 0.f), u(T * 3, 0.f);
        fn(d.data(), p.data(), b.data(), u.data());
        std::string tag = std::string(modeNames[mi]) + "/pat" + std::to_string(pattern) + "/" + kname;
        checkExactVec(d, refD, (tag + "/dist").c_str(), nanPattern);
        checkExactVec(p, refP, (tag + "/pbm").c_str(), nanPattern);
        checkExactVec(b, refB, (tag + "/bbm").c_str(), nanPattern);
        checkExactVec(u, refU, (tag + "/unit").c_str(), nanPattern);
      };

      verifyKernel("scalar", [&](float* d, float* p, float* b, float* u) {
        lf::ofold::detail::templateGeometryRowScalar(
            0, soa.j.size(), 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
            soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
            soa.a0.data(), soa.a1.data(), soa.a2.data(), lower, upper, d, p, b, u);
      });
#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
      if (lf::detail::hasAvx2()) {
        verifyKernel("avx2", [&](float* d, float* p, float* b, float* u) {
          lf::ofold::detail::templateGeometryRowAvx2(
              soa.j.size(), 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
              r00, r01, r02, r10, r11, r12, r20, r21, r22,
              soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
              soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
              soa.a0.data(), soa.a1.data(), soa.a2.data(), lower, upper, d, p, b, u);
        });
      }
#endif
#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
      if (lf::detail::hasAvx512F()) {
        verifyKernel("avx512", [&](float* d, float* p, float* b, float* u) {
          lf::ofold::detail::templateGeometryRowAvx512(
              soa.j.size(), 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
              r00, r01, r02, r10, r11, r12, r20, r21, r22,
              soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
              soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
              soa.a0.data(), soa.a1.data(), soa.a2.data(), lower, upper, d, p, b, u);
        });
      }
#endif
    }

    // B) All tail lengths (contiguous and scattered, all-same/all-diff/mixed frames & masks)
    for (size_t nAct : tailSizes) {
      for (int scattered = 0; scattered < 2; ++scattered) {
        std::vector<RefActiveTok> refToks;
        lf::ofold::detail::ActiveTemplateSoa soa;
        int curJ = scattered ? 1 : 0;
        for (size_t k = 0; k < nAct; ++k) {
          const int fr = (rng.next() % 5 == 0) ? 1 : 0;
          const double pbm = (rng.next() % 6 == 0) ? 0.0 : 1.0;
          const double bbm = (rng.next() % 5 == 0) ? 0.0 : 1.0;
          const double pb0 = rng.uniform(-40.0, 40.0);
          const double pb1 = rng.uniform(-40.0, 40.0);
          const double pb2 = rng.uniform(-40.0, 40.0);
          const double a0 = rng.uniform(-40.0, 40.0);
          const double a1 = rng.uniform(-40.0, 40.0);
          const double a2 = rng.uniform(-40.0, 40.0);
          refToks.push_back({curJ, fr, pbm, bbm, pb0, pb1, pb2, a0, a1, a2});
          soa.j.push_back(curJ);
          soa.frame.push_back(fr);
          soa.pbm.push_back(pbm);
          soa.bbm.push_back(bbm);
          soa.pb0.push_back(pb0);
          soa.pb1.push_back(pb1);
          soa.pb2.push_back(pb2);
          soa.a0.push_back(a0);
          soa.a1.push_back(a1);
          soa.a2.push_back(a2);
          curJ += scattered ? (1 + (int)(rng.next() % 3)) : 1;
        }
        const size_t T = (size_t)curJ + 2;
        const double ai0 = 3.1, ai1 = -4.2, ai2 = 5.3;
        const double pbi0 = -1.7, pbi1 = 2.8, pbi2 = -3.9;
        const double r00 = 0.28, r01 = -0.96, r02 = 0.0;
        const double r10 = 0.96, r11 = 0.28, r12 = 0.0;
        const double r20 = 0.0, r21 = 0.0, r22 = 1.0;

        std::vector<float> refD(T * 39, 0.f), refP(T, 0.f), refB(T, 0.f), refU(T * 3, 0.f);
        stockGeometryRow(refToks.size(), refToks.data(), 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, 1.0, 1.0,
                         r00, r01, r02, r10, r11, r12, r20, r21, r22, lower, upper,
                         refD.data(), refP.data(), refB.data(), refU.data());
#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
        if (lf::detail::hasAvx2()) {
          std::vector<float> d(T * 39, 0.f), p(T, 0.f), b(T, 0.f), u(T * 3, 0.f);
          lf::ofold::detail::templateGeometryRowAvx2(
              nAct, 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, 1.0, 1.0,
              r00, r01, r02, r10, r11, r12, r20, r21, r22,
              soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
              soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
              soa.a0.data(), soa.a1.data(), soa.a2.data(), lower, upper, d.data(), p.data(), b.data(), u.data());
          checkExactVec(d, refD, "tail/avx2/dist");
          checkExactVec(p, refP, "tail/avx2/pbm");
          checkExactVec(b, refB, "tail/avx2/bbm");
          checkExactVec(u, refU, "tail/avx2/unit");
        }
#endif
#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
        if (lf::detail::hasAvx512F()) {
          std::vector<float> d(T * 39, 0.f), p(T, 0.f), b(T, 0.f), u(T * 3, 0.f);
          lf::ofold::detail::templateGeometryRowAvx512(
              nAct, 0, ai0, ai1, ai2, pbi0, pbi1, pbi2, 1.0, 1.0,
              r00, r01, r02, r10, r11, r12, r20, r21, r22,
              soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
              soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
              soa.a0.data(), soa.a1.data(), soa.a2.data(), lower, upper, d.data(), p.data(), b.data(), u.data());
          checkExactVec(d, refD, "tail/avx512/dist");
          checkExactVec(p, refP, "tail/avx512/pbm");
          checkExactVec(b, refB, "tail/avx512/bbm");
          checkExactVec(u, refU, "tail/avx512/unit");
        }
#endif
      }
    }
  }
  std::fesetround(origRound);
}

double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void runBench() {
  using Clock = std::chrono::steady_clock;
  auto msSince = [](Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  float lower[39], upper[39];
  initDistogramBounds(lower, upper);

  const int NT = 4;
  for (int T : {512, 1024}) {
    // Build synthetic geometry arrays matching realistic NT=4 protein templates
    std::vector<RefActiveTok> refSlots[4];
    lf::ofold::detail::ActiveTemplateSoa soaSlots[4];
    std::vector<double> aiArr((size_t)NT * T * 3), pbiArr((size_t)NT * T * 3);
    std::vector<double> pbmArr((size_t)NT * T), bbmArr((size_t)NT * T);
    std::vector<std::array<double, 9>> rotArr((size_t)NT * T);
    for (int s = 0; s < NT; ++s) {
      refSlots[s].reserve((size_t)T);
      soaSlots[s].reserve((size_t)T);
      for (int i = 0; i < T; ++i) {
        const size_t si = (size_t)s * T + (size_t)i;
        const double ang = i * 0.25 + s * 0.3;
        const double ax = 18.0 * std::cos(ang) + 0.12 * i + s * 1.3;
        const double ay = 18.0 * std::sin(ang) - 0.08 * i - s * 0.9;
        const double az = 0.45 * i + s * 0.7;
        const double px = ax + 0.2, py = ay + 1.4, pz = az - 0.6;
        aiArr[si * 3 + 0] = ax; aiArr[si * 3 + 1] = ay; aiArr[si * 3 + 2] = az;
        pbiArr[si * 3 + 0] = px; pbiArr[si * 3 + 1] = py; pbiArr[si * 3 + 2] = pz;
        pbmArr[si] = 1.0;
        bbmArr[si] = 1.0;
        const double c = std::cos(ang * 0.7), sn = std::sin(ang * 0.7);
        rotArr[si] = {c, -sn, 0.0, sn, c, 0.0, 0.0, 0.0, 1.0};
        refSlots[s].push_back({i, 0, 1.0, 1.0, px, py, pz, ax, ay, az});
        soaSlots[s].j.push_back(i);
        soaSlots[s].frame.push_back(0);
        soaSlots[s].pbm.push_back(1.0);
        soaSlots[s].bbm.push_back(1.0);
        soaSlots[s].pb0.push_back(px); soaSlots[s].pb1.push_back(py); soaSlots[s].pb2.push_back(pz);
        soaSlots[s].a0.push_back(ax); soaSlots[s].a1.push_back(ay); soaSlots[s].a2.push_back(az);
      }
    }

    // Pre-allocate buffers once to isolate _template_geometry kernel compute+store (no mmap page-fault noise)
    std::vector<float> dist((size_t)NT * T * T * 39, 0.f);
    std::vector<float> pbm((size_t)NT * T * T, 0.f);
    std::vector<float> bbm((size_t)NT * T * T, 0.f);
    std::vector<float> unit((size_t)NT * T * T * 3, 0.f);

    auto runKernel = [&](int mode) -> double {
      // mode: 0 = stock AoS scalar, 1 = AVX2, 2 = AVX-512F, 3 = runtime dispatch
      const auto t0 = Clock::now();
      for (int s = 0; s < NT; ++s) {
        const auto& soa = soaSlots[s];
        const size_t nAct = soa.j.size();
        for (int i = 0; i < T; ++i) {
          const size_t si = (size_t)s * T + (size_t)i;
          const size_t rowBase = si * (size_t)T;
          const auto& r = rotArr[si];
          float* const distRow = dist.data() + rowBase * 39;
          float* const pbmRow = pbm.data() + rowBase;
          float* const bbmRow = bbm.data() + rowBase;
          float* const unitRow = unit.data() + rowBase * 3;
          if (mode == 0) {
            stockGeometryRow(nAct, refSlots[s].data(), 0,
                             aiArr[si * 3], aiArr[si * 3 + 1], aiArr[si * 3 + 2],
                             pbiArr[si * 3], pbiArr[si * 3 + 1], pbiArr[si * 3 + 2],
                             pbmArr[si], bbmArr[si],
                             r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                             lower, upper, distRow, pbmRow, bbmRow, unitRow);
          }
#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
          else if (mode == 1) {
            lf::ofold::detail::templateGeometryRowAvx2(
                nAct, 0, aiArr[si * 3], aiArr[si * 3 + 1], aiArr[si * 3 + 2],
                pbiArr[si * 3], pbiArr[si * 3 + 1], pbiArr[si * 3 + 2],
                pbmArr[si], bbmArr[si],
                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
                soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
                soa.a0.data(), soa.a1.data(), soa.a2.data(),
                lower, upper, distRow, pbmRow, bbmRow, unitRow);
          }
#endif
#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
          else if (mode == 2) {
            lf::ofold::detail::templateGeometryRowAvx512(
                nAct, 0, aiArr[si * 3], aiArr[si * 3 + 1], aiArr[si * 3 + 2],
                pbiArr[si * 3], pbiArr[si * 3 + 1], pbiArr[si * 3 + 2],
                pbmArr[si], bbmArr[si],
                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                soa.j.data(), soa.frame.data(), soa.pbm.data(), soa.bbm.data(),
                soa.pb0.data(), soa.pb1.data(), soa.pb2.data(),
                soa.a0.data(), soa.a1.data(), soa.a2.data(),
                lower, upper, distRow, pbmRow, bbmRow, unitRow);
          }
#endif
        }
      }
      return msSince(t0);
    };

    const int bestMode =
#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
        lf::detail::hasAvx512F() ? 2 :
#endif
#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
        lf::detail::hasAvx2() ? 1 :
#endif
        0;

    // Warmup
    (void)runKernel(0);
    if (bestMode != 0) (void)runKernel(bestMode);

    // Warm ABBA (4 ABBA quads = 8 samples per arm)
    std::vector<double> baseTimes, optTimes;
    for (int q = 0; q < 4; ++q) {
      baseTimes.push_back(runKernel(0));
      optTimes.push_back(runKernel(bestMode));
      optTimes.push_back(runKernel(bestMode));
      baseTimes.push_back(runKernel(0));
    }
    const double baseMed = medianOf(baseTimes);
    const double optMed = medianOf(optTimes);
    std::printf("BENCH_KERNEL T=%d NT=%d (%s): base_med=%.2f ms  opt_med=%.2f ms  speedup=%.2fx (chk=%.3f)\n",
                T, NT, bestMode == 2 ? "AVX512F" : (bestMode == 1 ? "AVX2" : "scalar"),
                baseMed, optMed, baseMed / optMed,
                (double)dist[39 + 5] + (double)unit[3]);

#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
    if (bestMode == 2 && lf::detail::hasAvx2()) {
      std::vector<double> b2, a2;
      (void)runKernel(1);
      for (int q = 0; q < 3; ++q) {
        b2.push_back(runKernel(0));
        a2.push_back(runKernel(1));
        a2.push_back(runKernel(1));
        b2.push_back(runKernel(0));
      }
      std::printf("BENCH_KERNEL T=%d NT=%d (AVX2):    base_med=%.2f ms  opt_med=%.2f ms  speedup=%.2fx\n",
                  T, NT, medianOf(b2), medianOf(a2), medianOf(b2) / medianOf(a2));
    }
#endif
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool printDigest = false;
  bool doBench = false;
  bool hasRefDigest = false;
  uint64_t refDigest = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--digest") printDigest = true;
    else if (arg == "--bench") doBench = true;
    else if (arg.rfind("--ref-digest=", 0) == 0) {
      hasRefDigest = true;
      refDigest = std::strtoull(arg.substr(13).c_str(), nullptr, 16);
    } else if (arg == "--ref-digest" && i + 1 < argc) {
      hasRefDigest = true;
      refDigest = std::strtoull(argv[++i], nullptr, 16);
    }
  }

  testRowKernelsAllRoundingModes();
  const uint64_t digest = computeCrossBuildDigest();
  if (hasRefDigest && digest != refDigest) {
    std::fprintf(stderr, "DIGEST MISMATCH: got=%016llx want=%016llx\n",
                 (unsigned long long)digest, (unsigned long long)refDigest);
    ++gDiffs;
  }
  if (printDigest) {
    std::printf("DIGEST=%016llx\n", (unsigned long long)digest);
  }
  std::printf("ofold_template_geometry_perf_parity_test: DIFFS=%llu DIGEST=%016llx\n",
              (unsigned long long)gDiffs, (unsigned long long)digest);
  if (gDiffs != 0) return 1;
  if (doBench) runBench();
  return 0;
}
