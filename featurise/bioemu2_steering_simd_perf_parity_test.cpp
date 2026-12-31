// Standalone 0-ULP bit-exact parity (across all 4 IEEE-754 rounding modes) and
// warm benchmark driver for featurise/bioemu2_steering.h (componentBounds,
// steeringTables, Graph, nonbondedExclusions, ligandTables).
//
// Compiles cleanly against both unpatched base and patched headers:
//   g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES
//       -Ifeaturise featurise/bioemu2_steering_simd_perf_parity_test.cpp -o /tmp/b2s_simd_test
//   /tmp/b2s_simd_test                    # record four rounding modes and edge cases
//   /tmp/b2s_simd_test --ref-digest 0x... # assert exact cross-build digest match
//   /tmp/b2s_simd_test --bench            # print warm componentBounds & steeringTables timings
#include "bioemu2_steering.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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

void hashStr(uint64_t& h, const std::string& s) noexcept {
  const size_t n = s.size();
  fnvVal(h, n);
  if (n) fnvMix(h, s.data(), n);
}

void hashComponentBounds(uint64_t& h, const lf::bioemu2::ComponentBounds& cb) noexcept {
  const size_t n = cb.lower.size();
  fnvVal(h, n);
  for (size_t i = 0; i < n; ++i) {
    if (!cb.lower[i].empty()) fnvMix(h, cb.lower[i].data(), cb.lower[i].size() * sizeof(double));
    if (!cb.upper[i].empty()) fnvMix(h, cb.upper[i].data(), cb.upper[i].size() * sizeof(double));
    if (!cb.topo[i].empty()) fnvMix(h, cb.topo[i].data(), cb.topo[i].size() * sizeof(int));
  }
}

void hashSteeringTables(uint64_t& h, const lf::bioemu2::SteeringTables& T) noexcept {
  fnvVal(h, T.ints.size());
  for (const auto& [k, v] : T.ints) {
    hashStr(h, k);
    fnvVal(h, v.size());
    if (!v.empty()) fnvMix(h, v.data(), v.size() * sizeof(int));
  }
  fnvVal(h, T.floats.size());
  for (const auto& [k, v] : T.floats) {
    hashStr(h, k);
    fnvVal(h, v.size());
    if (!v.empty()) fnvMix(h, v.data(), v.size() * sizeof(float));
  }
  fnvVal(h, T.doubles.size());
  for (const auto& [k, v] : T.doubles) {
    hashStr(h, k);
    fnvVal(h, v.size());
    if (!v.empty()) fnvMix(h, v.data(), v.size() * sizeof(double));
  }
}

lf::bioemu2::tier2::Comp makeLigandComp(int nAtoms, uint32_t seed, bool withPlanarRings = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-0.4, 0.4);
  static const char* els[] = {"C", "N", "O", "S", "P", "F", "CL", "BR", "I", "SI", "SE", "B", "H", "ZN"};
  lf::bioemu2::tier2::Comp c;
  c.names.resize((size_t)nAtoms);
  c.element.resize((size_t)nAtoms);
  c.xyz.resize((size_t)nAtoms);
  c.chiral.assign((size_t)nAtoms, false);
  c.neighbours.resize((size_t)nAtoms);
  for (int i = 0; i < nAtoms; ++i) {
    c.names[(size_t)i] = "A" + std::to_string(i + 1);
    c.element[(size_t)i] = els[(i + (int)seed) % 14];
    if (withPlanarRings && i < 6) {
      const double th = (2.0 * M_PI * i) / 6.0;
      c.xyz[(size_t)i] = {1.4 * std::cos(th), 1.4 * std::sin(th), 0.0};
    } else {
      c.xyz[(size_t)i] = {i * 1.15 + u(rng), std::sin(i * 0.7) * 2.3 + u(rng),
                          std::cos(i * 0.7) * 2.3 + u(rng)};
    }
    if (i > 0) {
      c.bonds.push_back({i - 1, i, "SING", false, false});
      c.neighbours[(size_t)(i - 1)].push_back(i);
      c.neighbours[(size_t)i].push_back(i - 1);
    }
    if (withPlanarRings && i == 5) {
      c.bonds.push_back({0, 5, "AROM", true, false});
      c.neighbours[0].push_back(5);
      c.neighbours[5].push_back(0);
    } else if (i >= 5 && (i % 5 == 0)) {
      c.bonds.push_back({i - 4, i, "SING", false, false});
      c.neighbours[(size_t)(i - 4)].push_back(i);
      c.neighbours[(size_t)i].push_back(i - 4);
    }
  }
  return c;
}

std::string makeStereoYaml() {
  static const char* aas[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  std::string y = "monlib_residue:\n  bond_data:\n";
  for (int i = 0; i < 20; ++i) {
    y += "    " + std::string(aas[i]) + ":\n";
    y += "      CA_N:\n      - 1.458\n      - 0.019\n";
    y += "      CA_C:\n      - 1.525\n      - 0.021\n";
    y += "      O_C:\n      - 1.231\n      - 0.020\n";
    y += "      CB_CA:\n      - 1.530\n      - 0.020\n";
    y += "      CG_CB:\n      - 1.520\n      - 0.022\n";
    y += "      CD_CG:\n      - 1.520\n      - 0.022\n";
    y += "      CG_CD1:\n      - 1.390\n      - 0.020\n";
    y += "      CG_CD2:\n      - 1.390\n      - 0.020\n";
    y += "      SG_CB:\n      - 1.808\n      - 0.016\n";
    y += "      LONG_ATOM_NAME_1_LONG_ATOM_NAME_2:\n      - 1.420\n      - 0.025\n";
  }
  y += "    A:\n      O3'_C3':\n      - 1.425\n      - 0.020\n      P_OP1:\n      - 1.485\n      - 0.020\n";
  y += "    DA:\n      O3'_C3':\n      - 1.425\n      - 0.020\n";
  y += "  angle_data:\n";
  for (int i = 0; i < 20; ++i) {
    y += "    " + std::string(aas[i]) + ":\n";
    y += "      N_CA_C:\n      - 111.2\n      - 2.8\n";
    y += "      O_C_CA:\n      - 120.8\n      - 1.7\n";
    y += "      CB_CA_N:\n      - 110.5\n      - 1.7\n";
    y += "      C_CA_CB:\n      - 110.1\n      - 1.9\n";
    y += "      CA_CB_CG:\n      - 113.8\n      - 2.0\n";
    y += "      CA_CB_SG:\n      - 114.4\n      - 1.6\n";
    y += "      LONG_ATOM_NAME_1_CA_LONG_ATOM_NAME_2:\n      - 109.5\n      - 2.1\n";
  }
  y += "monlib_link:\n  bond_data:\n";
  y += "    PEPTIDE:\n      C_N:\n      - 1.329\n      - 0.014\n      SG_SG:\n      - 2.031\n      - 0.020\n";
  y += "    GLY:\n      C_N:\n      - 1.326\n      - 0.013\n";
  y += "    PRO_TRANS:\n      C_N:\n      - 1.341\n      - 0.016\n";
  y += "    PRO_CIS:\n      C_N:\n      - 1.338\n      - 0.018\n";
  y += "    NA:\n      O3'_P:\n      - 1.607\n      - 0.015\n";
  y += "  angle_data:\n";
  y += "    PEPTIDE:\n      CA_C_N:\n      - 116.2\n      - 2.0\n      O_C_N:\n      - 123.0\n      - 1.6\n      C_N_CA:\n      - 121.7\n      - 1.8\n";
  y += "    GLY:\n      CA_C_N:\n      - 116.4\n      - 2.1\n      O_C_N:\n      - 122.6\n      - 1.5\n      C_N_CA:\n      - 120.6\n      - 1.7\n";
  y += "    PRO_TRANS:\n      CA_C_N:\n      - 116.9\n      - 1.5\n      O_C_N:\n      - 122.0\n      - 1.4\n      C_N_CA:\n      - 122.6\n      - 5.0\n";
  y += "    NA:\n      C3'_O3'_P:\n      - 120.0\n      - 2.5\n      O3'_P_OP1:\n      - 108.0\n      - 2.0\n";
  return y;
}

lf::bioemu2::Features makeProteinFeatures(int nChains, int lenPerChain) {
  static const std::string aaStr = "ARNDCEQGHILKMFPSTWYV";
  lf::bioemu2::Job job;
  for (int c = 0; c < nChains; ++c) {
    lf::bioemu2::Chain ch;
    ch.kind = "protein";
    ch.id = std::string(1, (char)('A' + c));
    ch.sequence.reserve((size_t)lenPerChain);
    for (int i = 0; i < lenPerChain; ++i) ch.sequence.push_back(aaStr[(size_t)((i * 7 + c * 3) % 20)]);
    job.chains.push_back(std::move(ch));
  }
  lf::bioemu2::CcdReader ccd = [](const std::string& code) -> std::string {
    auto& st = lf::standardComponentTexts();
    auto it = st.find(code);
    return it != st.end() ? it->second : "";
  };
  return lf::bioemu2::featurise(job, ccd, "structure", nullptr, {}, 32);
}

// Compute a deterministic FNV-1a digest over all parity cases under one IEEE rounding mode.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
uint64_t computeModeDigest(int roundMode, const lf::bioemu2::Stereo& st, double tol) {
  using namespace lf::bioemu2;
  require(std::fesetround(roundMode) == 0, "fesetround failed");
  std::atomic_signal_fence(std::memory_order_seq_cst);
  uint64_t h = 14695981039346656037ULL;

  // 1. componentBounds across small, odd, power-of-2, and >B sizes (both planarRings=false and true)
  const int sizes[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 96, 100};
  for (int n : sizes) {
    auto comp = makeLigandComp(n, 1000u + (uint32_t)n, /*withPlanarRings=*/n >= 6);
    hashComponentBounds(h, componentBounds(comp, false));
    hashComponentBounds(h, componentBounds(comp, true));
  }

  // 2. Signed-zero (-0.0 via d=0.01 -> d-0.01 in FE_DOWNWARD), exact d=0.04, extreme coordinates, NaN, Inf
  {
    auto sz = makeLigandComp(19, 2026u);
    sz.xyz[0] = {0.0, 0.0, 0.0};
    sz.xyz[1] = {0.01, 0.0, 0.0};    // bond d=0.01 -> l = 0.01 - 0.01 = +/-0.0
    sz.xyz[2] = {0.05, 0.0, 0.0};    // angle d=0.04 -> l = 0.04 - 0.04 = +/-0.0
    sz.xyz[3] = {-0.0, -0.0, -0.0};
    hashComponentBounds(h, componentBounds(sz, false));
    hashComponentBounds(h, componentBounds(sz, true));

    // Huge finite d > 1000 (ensures no invalid assumption that upper <= 1000)
    auto huge = makeLigandComp(35, 3030u);
    huge.xyz[0] = {-0.0, 0.0, 0.0};
    huge.xyz[1] = {2500.0, 0.0, 0.0};
    hashComponentBounds(h, componentBounds(huge, false));

    // Degenerate coincident atoms (l < 0 -> triggers !allFinite fallback)
    auto coinc = makeLigandComp(18, 4040u);
    coinc.xyz[4] = coinc.xyz[3];
    hashComponentBounds(h, componentBounds(coinc, false));

    // NaN & +Inf coordinate paths (triggers !allFinite fallback & preserves #719 guards)
    auto nanC = makeLigandComp(17, 5050u, true);
    nanC.xyz[5] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    hashComponentBounds(h, componentBounds(nanC, true));
    auto infC = makeLigandComp(17, 6060u);
    infC.xyz[6][1] = std::numeric_limits<double>::infinity();
    hashComponentBounds(h, componentBounds(infC, false));
  }

  // 3. Rich multi-entity steeringTables + nonbondedExclusions (depths 0..4) + long (>16-char) keys
  {
    const std::string ligCif = R"CIF(data_LGX
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
LGX C1 C 0 R 0.000 0.000 0.000
LGX C2 C 0 N 1.500 0.000 0.000
LGX C3 C 0 N 2.200 1.200 0.000
LGX N1 N 0 N -0.500 1.200 0.500
LGX O1 O 0 N -0.500 -1.000 0.800
LGX CL1 CL 0 N -0.500 -0.200 -1.300
LGX C4 C 0 N 3.600 1.200 0.100
LGX F1 F 0 N 1.800 2.400 0.000
LGX BR1 BR 0 N 4.300 2.400 0.100
LGX SI1 SI 0 N 4.300 0.000 0.100
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
LGX C1 C2 SING N N
LGX C1 N1 SING N N
LGX C1 O1 SING N N
LGX C1 CL1 SING N N
LGX C2 C3 SING N N
LGX C3 C4 DOUB N E
LGX C3 F1 SING N N
LGX C4 BR1 SING N N
LGX C4 SI1 SING N N
)CIF";
    Job job;
    { Chain c; c.kind = "protein"; c.id = "A"; c.sequence = "ACGPXWYCDEFHIKLMNQRSTV"; job.chains.push_back(c); }
    { Chain c; c.kind = "protein"; c.id = "B"; c.sequence = "ACGPXWYCDEFHIKLMNQRSTV"; job.chains.push_back(c); }
    { Chain c; c.kind = "rna"; c.id = "C"; c.sequence = "ACGUACGU"; job.chains.push_back(c); }
    { Chain c; c.kind = "dna"; c.id = "D"; c.sequence = "ACGTACGT"; job.chains.push_back(c); }
    { Chain c; c.kind = "ligand"; c.id = "L"; c.ccdCodes = {"LGX"}; job.chains.push_back(c); }
    job.bonds.push_back({{"A", 2, "SG"}, {"A", 8, "SG"}});
    job.bonds.push_back({{"A", 2, "SG"}, {"B", 2, "SG"}});
    std::map<std::string, std::string> userCcd = {{"LGX", ligCif}};
    CcdReader ccd = [&](const std::string& code) -> std::string {
      if (code == "LGX") return ligCif;
      auto& s = lf::standardComponentTexts();
      auto it = s.find(code);
      return it != s.end() ? it->second : "";
    };
    Features F = featurise(job, ccd, "structure", nullptr, {}, 32);
    Graph g(F, false);
    for (int d : {0, 1, 2, 3, 4}) {
      const auto ex = g.nonbondedExclusions(d);
      fnvVal(h, ex.size());
      for (const auto& [a, b] : ex) { fnvVal(h, a); fnvVal(h, b); }
    }
    hashSteeringTables(h, steeringTables(F, st, &ccd, tol, &userCcd));

    // Long (>16-char) key lookup test inside FastStereoTable
    Features fl;
    fl.names = {"LONG_ATOM_NAME_1", "CA", "LONG_ATOM_NAME_2"};
    fl.labels = {"ALA", "ALA", "ALA"};
    fl.residueIdx = {0, 0, 0};
    fl.atomAsym = {0, 0, 0};
    fl.molType = {PROTEIN, PROTEIN, PROTEIN};
    fl.residueType = {2, 2, 2};
    fl.tokenIdxAtAtom = {0, 0, 0};
    fl.element = {6, 6, 6};
    fl.atoms = fl.atomsPadded = 3;
    fl.ints["asym_id"] = {0};
    fl.ints["entity_id"] = {0};
    fl.ints["residue_index"] = {0};
    fl.bondIndex = {{0, 2}, {0, 1}, {1, 2}};
    hashSteeringTables(h, steeringTables(fl, st, nullptr, tol));
  }

  std::atomic_signal_fence(std::memory_order_seq_cst);
  return h;
}

void runBench(const lf::bioemu2::Stereo& st) {
  using namespace lf::bioemu2;
  std::fesetround(FE_TONEAREST);

  // Realistic workloads:
  // 1. componentBounds on medium/large macrocycle & multi-domain ligands (N = 128, 256, 384)
  for (int N : {128, 256, 384}) {
    auto comp = makeLigandComp(N, 42u, true);
    // Warmup
    double sink = componentBounds(comp, false).upper[0][(size_t)(N - 1)];
    const int reps = (N <= 128) ? 16 : ((N <= 256) ? 6 : 3);
    const auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
      auto cb = componentBounds(comp, false);
      sink += cb.upper[0][(size_t)(N - 1)] + cb.lower[0][(size_t)(N - 1)];
    }
    const double ms = elapsedMs(t0, Clock::now()) / reps;
    std::printf("BENCH componentBounds_N%d MS=%.4f SINK=%.4f\n", N, ms, sink);
  }

  // 2. steeringTables on large multi-chain protein complex (L=2000, ~16,700 atoms)
  {
    Features F = makeProteinFeatures(4, 500);
    (void)steeringTables(F, st, nullptr);  // warmup
    const int reps = 8;
    size_t sink = 0;
    const auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
      auto T = steeringTables(F, st, nullptr);
      sink += T.ints["bond_index"].size() + T.ints["angle_index"].size() +
              T.ints["polymer_local_clash_index"].size();
    }
    const double ms = elapsedMs(t0, Clock::now()) / reps;
    std::printf("BENCH steeringTables_L2000 MS=%.4f SINK=%zu\n", ms, sink);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  bool hasRef = false;
  uint64_t refDigest = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      std::string_view hex(argv[++i]);
      if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex.remove_prefix(2);
      const auto res = std::from_chars(hex.data(), hex.data() + hex.size(), refDigest, 16);
      if (res.ec != std::errc{} || res.ptr != hex.data() + hex.size()) {
        std::fprintf(stderr, "invalid --ref-digest\n");
        return 2;
      }
      hasRef = true;
    } else {
      std::fprintf(stderr, "usage: %s [--ref-digest 0xHEX] [--bench]\n", argv[0]);
      return 2;
    }
  }

  const lf::bioemu2::Stereo st = lf::bioemu2::parseStereoTables(makeStereoYaml());
  const int savedRound = std::fegetround();
  const struct { int mode; const char* name; } modes[] = {
      {FE_TONEAREST, "FE_TONEAREST"},
      {FE_UPWARD, "FE_UPWARD"},
      {FE_DOWNWARD, "FE_DOWNWARD"},
      {FE_TOWARDZERO, "FE_TOWARDZERO"},
  };
  uint64_t combined = 14695981039346656037ULL;
  volatile double tolV = 10.0;
  for (const auto& m : modes) {
    const uint64_t d = computeModeDigest(m.mode, st, tolV);
    fnvVal(combined, d);
    std::printf("MODE %-13s DIGEST=0x%016llx\n", m.name, (unsigned long long)d);
  }
  std::fesetround(savedRound);
  std::atomic_signal_fence(std::memory_order_seq_cst);

  std::printf("COMBINED_DIGEST=0x%016llx\n", (unsigned long long)combined);
  if (hasRef && combined != refDigest) {
    std::fprintf(stderr, "FAIL bioemu2_steering_simd_perf_parity_test expected=0x%016llx got=0x%016llx\n",
                 (unsigned long long)refDigest, (unsigned long long)combined);
    return 1;
  }
  if (doBench) runBench(st);
  std::printf("%s bioemu2_steering_simd_perf_parity_test\n", hasRef ? "PASS" : "DIGEST ONLY");
  return 0;
}
