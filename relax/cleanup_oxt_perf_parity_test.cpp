// Standalone 0-ULP parity (all 4 IEEE rounding modes), edge-case, and benchmark suite
// for relax/cleanup.h OXT L-BFGS soft() SIMD optimization.
//
// Build from repo root (stage this file outside the repo when testing an unpatched snapshot via -I):
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -D_USE_MATH_DEFINES -Irelax/test_cpu -I<snap>/relax
//       relax/cleanup_oxt_perf_parity_test.cpp <snap>/relax/lbfgs/lbfgs.cpp -o cleanup_oxt_test
#define RELAX_NONFINITE_TEST
#include <cleanup.h>

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace omm_relax;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(2);
    }
}

uint64_t fnvMix(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t fnvStr(uint64_t h, const std::string& s) {
    const uint64_t len = s.size();
    h = fnvMix(h, &len, sizeof(len));
    return fnvMix(h, s.data(), s.size());
}

// Hash exact IEEE-754 bit patterns (preserving -0.0 vs +0.0) for strict 0-ULP verification.
uint64_t hashStructureExactBits(const Structure& s, const CleanInfo& info) {
    uint64_t h = 14695981039346656037ULL;
    const int vals[4] = {info.oxt, info.hydrogens, info.disulfides, info.removedChains};
    h = fnvMix(h, vals, sizeof(vals));
    const uint64_t nhis = info.histidines.size();
    h = fnvMix(h, &nhis, sizeof(nhis));
    for (const auto& hv : info.histidines) h = fnvStr(h, hv);
    const uint64_t nc = s.chains.size();
    h = fnvMix(h, &nc, sizeof(nc));
    for (const auto& ch : s.chains) {
        const uint64_t nr = ch.size();
        h = fnvMix(h, &nr, sizeof(nr));
        for (const auto& R : ch) {
            h = fnvStr(h, R.name);
            h = fnvStr(h, R.chain);
            h = fnvStr(h, R.id);
            const uint64_t na = R.atoms.size();
            h = fnvMix(h, &na, sizeof(na));
            for (const auto& a : R.atoms) {
                h = fnvStr(h, a.name);
                h = fnvStr(h, a.element);
                h = fnvMix(h, &a.bfactor, sizeof(a.bfactor));
                for (int m = 0; m < 3; ++m) {
                    uint64_t bits = 0;
                    std::memcpy(&bits, &a.x[m], sizeof(bits));
                    h = fnvMix(h, &bits, sizeof(bits));
                }
            }
        }
    }
    return h;
}

Atom mkAtom(const char* name, const char* el, double x, double y, double z, double bf = 50.0) {
    Atom a;
    a.name = name;
    a.element = el;
    a.x[0] = x;
    a.x[1] = y;
    a.x[2] = z;
    a.bfactor = bf;
    return a;
}

Residue makeResidue(const char* name, const char* chain, int id,
                    double ox, double oy, double oz, double flipY = 1.0) {
    Residue R;
    R.name = name;
    R.chain = chain;
    R.id = std::to_string(id);
    R.atoms.push_back(mkAtom("N",  "N", ox + 0.000, oy + 0.000 * flipY, oz + 0.000));
    R.atoms.push_back(mkAtom("CA", "C", ox + 0.146, oy + 0.000 * flipY, oz + 0.000));
    R.atoms.push_back(mkAtom("C",  "C", ox + 0.200, oy + 0.142 * flipY, oz + 0.000));
    R.atoms.push_back(mkAtom("O",  "O", ox + 0.125, oy + 0.240 * flipY, oz + 0.000));
    const std::string rn(name);
    if (rn == "GLY") return R;
    R.atoms.push_back(mkAtom("CB", "C", ox + 0.200, oy - 0.075 * flipY, oz + 0.120));
    if (rn == "ALA") return R;
    if (rn == "SER") {
        R.atoms.push_back(mkAtom("OG", "O", ox + 0.340, oy - 0.075 * flipY, oz + 0.120));
    } else if (rn == "CYS") {
        R.atoms.push_back(mkAtom("SG", "S", ox + 0.380, oy - 0.075 * flipY, oz + 0.120));
    } else if (rn == "VAL") {
        R.atoms.push_back(mkAtom("CG1", "C", ox + 0.350, oy - 0.075 * flipY, oz + 0.120));
        R.atoms.push_back(mkAtom("CG2", "C", ox + 0.150, oy - 0.200 * flipY, oz + 0.180));
    } else if (rn == "LEU") {
        R.atoms.push_back(mkAtom("CG",  "C", ox + 0.350, oy - 0.075 * flipY, oz + 0.120));
        R.atoms.push_back(mkAtom("CD1", "C", ox + 0.420, oy - 0.200 * flipY, oz + 0.120));
        R.atoms.push_back(mkAtom("CD2", "C", ox + 0.420, oy + 0.040 * flipY, oz + 0.200));
    } else if (rn == "HIS") {
        R.atoms.push_back(mkAtom("CG",  "C", ox + 0.200, oy - 0.075 * flipY, oz + 0.270));
        R.atoms.push_back(mkAtom("ND1", "N", ox + 0.312, oy - 0.075 * flipY, oz + 0.352));
        R.atoms.push_back(mkAtom("CD2", "C", ox + 0.095, oy - 0.075 * flipY, oz + 0.356));
        R.atoms.push_back(mkAtom("CE1", "C", ox + 0.274, oy - 0.075 * flipY, oz + 0.480));
        R.atoms.push_back(mkAtom("NE2", "N", ox + 0.144, oy - 0.075 * flipY, oz + 0.484));
    }
    return R;
}

// Compute the exact initial OXT position that cleanProtein places on a residue.
void predictInitialOxt(const Residue& R, double out[3]) {
    const int ca = R.find("CA"), c = R.find("C"), o = R.find("O");
    double dco[3], dcc[3], nn = 0.0, dd = 0.0;
    for (int m = 0; m < 3; ++m) {
        dco[m] = R.atoms[o].x[m] - R.atoms[ca].x[m];
        dcc[m] = R.atoms[c].x[m] - R.atoms[ca].x[m];
        nn += dcc[m] * dcc[m];
    }
    nn = std::sqrt(nn);
    for (int m = 0; m < 3; ++m) {
        dcc[m] /= nn;
        dd += dcc[m] * dco[m];
    }
    for (int m = 0; m < 3; ++m) {
        const double v = dco[m] - dcc[m] * dd;
        out[m] = R.atoms[o].x[m] + 2.0 * v;
    }
}

// Build a compact multi-chain complex with configurable chains, residues/chain,
// optional steric clashes near each C-terminal OXT (driving many L-BFGS evals),
// optional pre-existing OXT mask, and optional signed-zero coordinates.
Structure makeComplex(int nChains, int resPerChain, bool clashOxt,
                      int existingOxtMask = 0, bool injectNegZero = false) {
    static const char* kSeq[] = {"ALA", "LEU", "SER", "VAL", "GLY", "CYS", "ALA", "LEU"};
    constexpr int kSeqLen = 8;
    Structure s;
    s.chains.reserve(static_cast<size_t>(nChains));
    for (int c = 0; c < nChains; ++c) {
        std::vector<Residue> chain;
        chain.reserve(static_cast<size_t>(resPerChain));
        const std::string cid(1, static_cast<char>('A' + (c % 26)));
        const double zBase = c * 1.1;
        for (int r = 0; r < resPerChain; ++r) {
            const int layer = r / 100;
            const int inLayer = r % 100;
            const int row = inLayer / 10;
            const int col = inLayer % 10;
            double ox = col * 0.39 + 0.017 * ((c + r) % 5);
            double oy = row * 0.62 + 0.013 * ((c * 3 + r) % 7);
            double oz = zBase + layer * 0.95 + (row % 2) * 0.21;
            if (injectNegZero && r == 0) {
                ox = (c % 2 == 0) ? 0.0 : -0.0;
                oy = -0.0;
                oz = (c % 2 == 0) ? -0.0 : 0.0;
            }
            const double flipY = (r % 2 == 0) ? 1.0 : -1.0;
            const char* rn = (r + 1 == resPerChain) ? "ALA" : kSeq[(r + c * 3) % kSeqLen];
            Residue R = makeResidue(rn, cid.c_str(), r + 1, ox, oy, oz, flipY);
            if (r + 1 == resPerChain && ((existingOxtMask >> c) & 1)) {
                double p[3];
                predictInitialOxt(R, p);
                R.atoms.push_back(mkAtom("OXT", "O", p[0], p[1], p[2]));
            }
            chain.push_back(std::move(R));
        }
        s.chains.push_back(std::move(chain));
    }

    if (clashOxt && nChains >= 1 && resPerChain >= 4) {
        // Apply realistic slight C-terminal O twist (typical of raw neural predictions) and
        // nudge an early non-excluded residue's CB close to each chain's initial OXT placement
        // so OXT L-BFGS encounters genuine bonded + soft repulsion gradients across iterations.
        for (int c = 0; c < nChains; ++c) {
            if ((existingOxtMask >> c) & 1) continue;
            Residue& lastR = s.chains[c].back();
            const int oIdx = lastR.find("O");
            if (oIdx >= 0) {
                lastR.atoms[oIdx].x[0] += 0.015 + 0.002 * (c % 3);
                lastR.atoms[oIdx].x[1] -= 0.012;
                lastR.atoms[oIdx].x[2] += 0.024 - 0.003 * (c % 2);
            }
            double oxt0[3];
            predictInitialOxt(lastR, oxt0);
            Residue& clasher = s.chains[c][0];
            const int cb = clasher.find("CB");
            if (cb >= 0) {
                clasher.atoms[cb].x[0] = oxt0[0] + 0.08 + 0.01 * (c % 3);
                clasher.atoms[cb].x[1] = oxt0[1] - 0.07;
                clasher.atoms[cb].x[2] = oxt0[2] + 0.06;
            }
        }
        // For multi-chain complexes, also bring chains' C-termini closer in pairs so OXT-OXT
        // mobile-partner interactions are non-trivial.
        if (nChains >= 2) {
            double oxt0[3];
            predictInitialOxt(s.chains[0].back(), oxt0);
            Residue& r1 = s.chains[1].back();
            double oxt1[3];
            predictInitialOxt(r1, oxt1);
            const double shiftX = (oxt0[0] + 0.19) - oxt1[0];
            const double shiftY = (oxt0[1] + 0.04) - oxt1[1];
            const double shiftZ = (oxt0[2] + 0.05) - oxt1[2];
            for (Atom& a : r1.atoms) {
                a.x[0] += shiftX;
                a.x[1] += shiftY;
                a.x[2] += shiftZ;
            }
        }
    }
    return s;
}

int countHeavyAtoms(const Structure& s) {
    int n = 0;
    for (const auto& ch : s.chains)
        for (const auto& R : ch) n += static_cast<int>(R.atoms.size());
    return n;
}

// Construct a complex with target total heavy atoms nh across nChains chains.
Structure makeComplexTargetNh(int nChains, int targetNh, bool clashOxt) {
    // Average ~5.875 heavy atoms/residue with our kSeq mix.
    const int resPerChain = std::max(4, static_cast<int>(std::round(static_cast<double>(targetNh) / (nChains * 5.875))));
    return makeComplex(nChains, resPerChain, clashOxt);
}

struct RoundingModeSpec {
    int mode;
    const char* name;
};

static constexpr RoundingModeSpec kRoundingModes[] = {
    {FE_TONEAREST,  "RN"},
    {FE_UPWARD,     "RU"},
    {FE_DOWNWARD,   "RD"},
    {FE_TOWARDZERO, "RZ"},
};

void runParityCase(const char* label, const Structure& s, unsigned seed, int expectedOxt) {
    for (const auto& rm : kRoundingModes) {
        check(std::fesetround(rm.mode) == 0, "fesetround");
        CleanInfo info;
        Structure out = cleanProtein(s, seed, info);
        check(info.oxt == expectedOxt, "expected oxt count");
        const uint64_t h = hashStructureExactBits(out, info);
        std::printf("CASE %-24s %s %016llx oxt=%d h=%d\n",
                    label, rm.name, static_cast<unsigned long long>(h), info.oxt, info.hydrogens);
    }
    std::fesetround(FE_TONEAREST);
}

#ifdef OMM_CLEANUP_X86_AVX2
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void refIndirectSoftFixed(const int* partners, size_t cnt, const double* x,
                          double xo, double yo, double zo,
                          double& E, double& fxo, double& fyo, double& fzo) {
    constexpr double inv0016 = 1.0 / 0.0016;
    for (size_t idx = 0; idx < cnt; ++idx) {
        const int j = partners[idx];
        const double d0 = xo - x[3 * j], d1 = yo - x[3 * j + 1], d2 = zo - x[3 * j + 2];
        const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
        const double u = r2 * r2 * inv0016, den = u + 1.0;
        const double invDen = 1.0 / den;
        E += invDen;
        const double c = 4.0 * (invDen * invDen) * r2 * inv0016;
        fxo += c * d0; fyo += c * d1; fzo += c * d2;
    }
}
#endif

void runParity(bool includeLarge) {
#ifdef OMM_CLEANUP_X86_AVX2
    // Direct unrounded 0-ULP kernel audit: verifies exact 64-bit IEEE-754 identity of
    // (E, fxo, fyo, fzo) BEFORE cleanProtein's 0.001 A PDB rounding across all 4 rounding modes,
    // all tail lengths 0..33, multi-run splits, clashes, signed zeros, and large N=4096.
    {
        auto bitsEq = [](double a, double b) -> bool {
            uint64_t ua = 0, ub = 0;
            std::memcpy(&ua, &a, 8);
            std::memcpy(&ub, &b, 8);
            return ua == ub;
        };
        const int simdLvl = cleanup_detail::oxtSimdLevel();
        const int fmaMode = cleanup_detail::detectSoftFmaMode();
        constexpr int kMaxN = 4096;
        std::vector<double> aos(3 * kMaxN), px(kMaxN), py(kMaxN), pz(kMaxN);
        std::vector<int> idxAll(kMaxN);
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        auto nextU = [&]() -> double {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0) * 4.0 - 2.0;
        };
        for (int i = 0; i < kMaxN; ++i) {
            idxAll[i] = i;
            px[i] = (i == 3) ? -0.0 : ((i == 7) ? 0.0 : nextU());
            py[i] = (i == 3) ? 0.0 : ((i == 7) ? -0.0 : nextU());
            pz[i] = (i == 5) ? 0.1000001 : nextU();
            aos[3 * i] = px[i]; aos[3 * i + 1] = py[i]; aos[3 * i + 2] = pz[i];
        }
        const double xo = 0.1, yo = -0.2, zo = 0.15;
        for (const auto& rm : kRoundingModes) {
            check(std::fesetround(rm.mode) == 0, "kernel fesetround");
            // 1. Tail sweep n = 0..33
            for (int n = 0; n <= 33; ++n) {
                double eRef = 0.125, fxRef = 0.0, fyRef = 0.0, fzRef = 0.0;
                refIndirectSoftFixed(idxAll.data(), static_cast<size_t>(n), aos.data(), xo, yo, zo,
                                     eRef, fxRef, fyRef, fzRef);
                double eGot = 0.125, fxGot = 0.0, fyGot = 0.0, fzGot = 0.0;
                cleanup_detail::OxtFixedRun run{0, n};
                cleanup_detail::oxtFixedRunsEval(simdLvl, fmaMode, px.data(), py.data(), pz.data(),
                                                 &run, n > 0 ? 1u : 0u, xo, yo, zo,
                                                 eGot, fxGot, fyGot, fzGot);
                check(bitsEq(eRef, eGot) && bitsEq(fxRef, fxGot) &&
                      bitsEq(fyRef, fyGot) && bitsEq(fzRef, fzGot),
                      "unrounded 0-ULP kernel tail mismatch");
            }
            // 2. Multi-run split across N=4096 with unaligned starts (lo % 8 != 0)
            const cleanup_detail::OxtFixedRun runs[] = {
                {0, 17}, {21, 513}, {519, 1029}, {1034, 2501}, {2506, 4096}
            };
            std::vector<int> splitIdx;
            splitIdx.reserve(kMaxN);
            for (const auto& r : runs)
                for (int j = r.lo; j < r.hi; ++j) splitIdx.push_back(j);
            double eRef = 0.5, fxRef = 0.0, fyRef = 0.0, fzRef = 0.0;
            refIndirectSoftFixed(splitIdx.data(), splitIdx.size(), aos.data(), xo, yo, zo,
                                 eRef, fxRef, fyRef, fzRef);
            double eGot = 0.5, fxGot = 0.0, fyGot = 0.0, fzGot = 0.0;
            cleanup_detail::oxtFixedRunsEval(simdLvl, fmaMode, px.data(), py.data(), pz.data(),
                                             runs, 5u, xo, yo, zo, eGot, fxGot, fyGot, fzGot);
            check(bitsEq(eRef, eGot) && bitsEq(fxRef, fxGot) &&
                  bitsEq(fyRef, fyGot) && bitsEq(fzRef, fzGot),
                  "unrounded 0-ULP kernel multi-run N=4096 mismatch");
        }
        std::fesetround(FE_TONEAREST);
    }
#endif
    // 1. Tail-length sweep on 1 chain (resPerChain = 2..11 covers every nh mod 8 and mod 4).
    for (int r = 2; r <= 11; ++r) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "c1_tail_r%d", r);
        Structure s = makeComplex(1, r, r >= 4, 0, r == 5);
        runParityCase(buf, s, 100u + static_cast<unsigned>(r), 1);
    }

    // 2. Multi-chain complexes C = 1, 2, 4, 8 with OXT clashes + OXT-OXT mobile pairs.
    runParityCase("c1_clash_r25",   makeComplex(1, 25, true),  11u, 1);
    runParityCase("c2_clash_r20",   makeComplex(2, 20, true),  22u, 2);
    runParityCase("c4_clash_r16",   makeComplex(4, 16, true),  33u, 4);
    runParityCase("c8_clash_r12",   makeComplex(8, 12, true),  44u, 8);

    // 3. Existing OXT (all no-op, and partial mix where only subset of chains need OXT).
    runParityCase("c4_all_existing_oxt", makeComplex(4, 10, false, 0xF), 55u, 0);
    runParityCase("c4_mix_oxt_1010",     makeComplex(4, 10, true,  0x5), 66u, 2);

    // 4. Signed-zero (-0.0 / +0.0) coordinates + multi-chain clashes.
    runParityCase("c4_negzero_clash", makeComplex(4, 14, true, 0, true), 77u, 4);

    // 5. Large complexes (nh ~= 3000, 6000, 12000).
    if (includeLarge) {
        struct LargeSpec { const char* name; int chains; int targetNh; };
        const LargeSpec specs[] = {
            {"large_c2_nh3000",  2, 3000},
            {"large_c4_nh6000",  4, 6000},
            {"large_c8_nh12000", 8, 12000},
        };
        for (const auto& sp : specs) {
            Structure s = makeComplexTargetNh(sp.chains, sp.targetNh, true);
            runParityCase(sp.name, s, 888u, sp.chains);
        }
    }
}

void runBench(int warmups, int iters) {
    struct BenchSpec { const char* name; int chains; int targetNh; };
    const BenchSpec specs[] = {
        {"c2_nh3000",  2, 3000},
        {"c4_nh3000",  4, 3000},
        {"c4_nh6000",  4, 6000},
        {"c8_nh6000",  8, 6000},
        {"c4_nh12000", 4, 12000},
        {"c8_nh12000", 8, 12000},
    };
    volatile uint64_t sink = 0;
    for (const auto& sp : specs) {
        const Structure s = makeComplexTargetNh(sp.chains, sp.targetNh, true);
        const int nh = countHeavyAtoms(s);
        for (int w = 0; w < warmups; ++w) {
            CleanInfo info;
            Structure out = cleanProtein(s, 777u, info);
            sink = hashStructureExactBits(out, info);
        }
        std::vector<double> times;
        times.reserve(static_cast<size_t>(iters));
        uint64_t lastHash = 0;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            CleanInfo info;
            Structure out = cleanProtein(s, 777u, info);
            const auto t1 = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            lastHash = hashStructureExactBits(out, info);
            sink = lastHash;
        }
        std::sort(times.begin(), times.end());
        const double med = times[times.size() / 2];
        const double best = times.front();
        std::printf("BENCH %-12s nh=%5d C=%d med=%8.3f ms best=%8.3f ms hash=%016llx\n",
                    sp.name, nh, sp.chains, med, best, static_cast<unsigned long long>(lastHash));
    }
    (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
    bool doBench = false;
    bool includeLarge = true;
    int warmups = 2;
    int iters = 7;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
        else if (std::strcmp(argv[i], "--no-large") == 0) includeLarge = false;
        else if (std::strcmp(argv[i], "--warmups") == 0 && i + 1 < argc) warmups = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    if (doBench) {
        runBench(warmups, iters);
        return 0;
    }
    runParity(includeLarge);
    std::printf("cleanup_oxt_perf_parity_test: OK\n");
    return 0;
}
