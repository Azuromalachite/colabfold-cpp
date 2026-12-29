// Standalone parity, edge-case, and paired ABBA benchmark for relax/cleanup.h.
// Build from repo root (use -I to select snapshot):
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -D_USE_MATH_DEFINES -Irelax/test_cpu -I<snap>/relax relax/cleanup_perf_parity_test.cpp <snap>/relax/lbfgs/lbfgs.cpp -o bench
#define RELAX_NONFINITE_TEST
#include <cleanup.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omm_relax;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(2);
    }
}

static uint64_t fnvMix(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnvStr(uint64_t h, const std::string& s) {
    const uint64_t len = s.size();
    h = fnvMix(h, &len, sizeof(len));
    return fnvMix(h, s.data(), s.size());
}

static uint64_t hashStructure(const Structure& s, const CleanInfo& info) {
    uint64_t h = 14695981039346656037ULL;
    const int vals[4] = {info.oxt, info.hydrogens, info.disulfides, info.removedChains};
    h = fnvMix(h, vals, sizeof(vals));
    const uint64_t nh = info.histidines.size();
    h = fnvMix(h, &nh, sizeof(nh));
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
                for (int m = 0; m < 3; m++) {
                    const double v = (a.x[m] == 0.0) ? 0.0 : a.x[m];
                    h = fnvMix(h, &v, sizeof(v));
                }
            }
        }
    }
    return h;
}

static Atom mkAtom(const char* name, const char* el, double x, double y, double z, double bf = 50.0) {
    Atom a;
    a.name = name;
    a.element = el;
    a.x[0] = x;
    a.x[1] = y;
    a.x[2] = z;
    a.bfactor = bf;
    return a;
}

static Residue makeResidue(const char* name, const char* chain, int id, double ox, double oy, double oz, double flipY = 1.0) {
    Residue R;
    R.name = name;
    R.chain = chain;
    R.id = std::to_string(id);
    // Standard peptide backbone geometry in nm (extended along +x).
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
    } else if (rn == "HIS") {
        // Approximate planar imidazole ring.
        R.atoms.push_back(mkAtom("CG",  "C", ox + 0.200, oy - 0.075 * flipY, oz + 0.270));
        R.atoms.push_back(mkAtom("ND1", "N", ox + 0.312, oy - 0.075 * flipY, oz + 0.352));
        R.atoms.push_back(mkAtom("CD2", "C", ox + 0.095, oy - 0.075 * flipY, oz + 0.356));
        R.atoms.push_back(mkAtom("CE1", "C", ox + 0.274, oy - 0.075 * flipY, oz + 0.480));
        R.atoms.push_back(mkAtom("NE2", "N", ox + 0.144, oy - 0.075 * flipY, oz + 0.484));
    }
    return R;
}

static Structure makeComplexProtein(int nChains, int resPerChain, bool includeSingleChain = false, bool keepLastOxt = false) {
    Structure s;
    static const char* kSeq[] = {"ALA", "HIS", "SER", "CYS", "GLY", "HIS", "ALA", "SER", "CYS", "GLY"};
    constexpr int kSeqLen = 10;
    for (int c = 0; c < nChains; c++) {
        std::vector<Residue> chain;
        const std::string cid(1, static_cast<char>('A' + (c % 26)));
        const double zBase = c * 1.4;
        for (int r = 0; r < resPerChain; r++) {
            // Pack into a compact 3D grid of helix-like strips so spatial grid & contacts are exercised.
            const int row = r / 10;
            const int col = r % 10;
            const double ox = col * 0.38;
            const double oy = row * 0.65;
            const double oz = zBase + (row % 2) * 0.25;
            const double flipY = (r % 2 == 0) ? 1.0 : -1.0;
            const char* rn = (r + 1 == resPerChain) ? "ALA" : kSeq[(r + c * 3) % kSeqLen];
            Residue R = makeResidue(rn, cid.c_str(), r + 1, ox, oy, oz, flipY);
            if (r + 1 == resPerChain && keepLastOxt) {
                R.atoms.push_back(mkAtom("OXT", "O", ox + 0.320, oy + 0.150 * flipY, oz + 0.020));
            }
            chain.push_back(std::move(R));
        }
        s.chains.push_back(std::move(chain));
    }
    if (includeSingleChain) {
        std::vector<Residue> single;
        single.push_back(makeResidue("ALA", "Z", 1, 5.0, 5.0, 5.0, 1.0));
        s.chains.push_back(std::move(single));
    }
    return s;
}

// Construct a protein containing BOTH a disulfide CYS-CYS pair and a HIS that H-bonds via NE2 (HIE) and one that is HID.
static Structure makeFeatureRichCase() {
    Structure s;
    std::vector<Residue> a;
    a.push_back(makeResidue("CYS", "A", 1, 0.00, 0.00, 0.00, 1.0));
    // Place second CYS so SG-SG < 0.30 nm.
    Residue cys2 = makeResidue("CYS", "A", 2, 0.38, 0.00, 0.00, 1.0);
    for (auto& at : cys2.atoms) {
        if (at.name == "SG") { at.x[0] = 0.56; at.x[1] = -0.075; at.x[2] = 0.12; }
    }
    a.push_back(cys2);
    // HIS 3 whose NE2 points straight at an acceptor O in chain B (0.28 nm from NE2 along +z).
    Residue hisHie = makeResidue("HIS", "A", 3, 1.20, 0.00, 0.00, 1.0);
    a.push_back(hisHie);
    // HIS 4 with no acceptor nearby -> HID.
    Residue hisHid = makeResidue("HIS", "A", 4, 3.20, 0.00, 0.00, 1.0);
    a.push_back(hisHid);
    a.push_back(makeResidue("SER", "A", 5, 4.00, 0.00, 0.00, 1.0));
    a.push_back(makeResidue("GLY", "A", 6, 4.40, 0.00, 0.00, 1.0));
    s.chains.push_back(std::move(a));

    std::vector<Residue> b;
    // Place carbonyl O directly along the NE2 outward bisector of HIS 3 so HIE is selected.
    Residue b1 = makeResidue("ALA", "B", 1, 1.20, 0.00, 0.90, 1.0);
    for (auto& at : b1.atoms) {
        if (at.name == "O") { at.x[0] = 1.320; at.x[1] = -0.075; at.x[2] = 0.770; }
    }
    b.push_back(b1);
    Residue b2 = makeResidue("ALA", "B", 2, 1.60, 0.00, 0.90, 1.0);
    b2.atoms.push_back(mkAtom("OXT", "O", 1.92, 0.15, 0.92));
    b.push_back(b2);
    s.chains.push_back(std::move(b));

    // Single-residue chain to be removed.
    std::vector<Residue> single;
    single.push_back(makeResidue("CYS", "C", 1, 0.38, 0.00, 0.12, 1.0));
    s.chains.push_back(std::move(single));
    return s;
}

static bool throwsMsg(const std::function<void()>& fn, const char* substr) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(substr) != std::string::npos;
    }
    return false;
}

template <class Fn>
static std::pair<double, double> benchMs(int warmups, int iters, Fn&& fn) {
    for (int i = 0; i < warmups; i++) fn();
    std::vector<double> t;
    t.reserve(iters);
    for (int i = 0; i < iters; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front()};
}

static void dumpParity() {
    // 1. Direct API checks: heavyBonds & hydrogensOn
    static const std::string kRes[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU", "GLY", "HID", "HIE", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
    static const char kStates[] = {'N', 'M', 'C'};
    static const std::string kParents[] = {"N", "CA", "CB", "CG", "CD", "CE", "NZ", "OG", "OG1", "SG", "ND1", "NE2", "OH", "C", "O"};
    uint64_t hApi = 14695981039346656037ULL;
    for (const auto& r : kRes) {
        for (char st : kStates) {
            const auto& hb = heavyBonds(r, st);
            const uint64_t sz = hb.size();
            hApi = fnvMix(hApi, &sz, sizeof(sz));
            for (const auto& b : hb) {
                const int p[4] = {b.first.first, b.first.second, b.second.first, b.second.second};
                hApi = fnvMix(hApi, p, sizeof(p));
            }
        }
        for (const auto& p : kParents) {
            const auto& hs = hydrogensOn(r, p);
            const uint64_t sz = hs.size();
            hApi = fnvMix(hApi, &sz, sizeof(sz));
            for (const HydrogenDef* hd : hs) {
                hApi = fnvStr(hApi, hd->name);
                hApi = fnvStr(hApi, hd->variants);
                hApi = fnvStr(hApi, hd->terminal);
                hApi = fnvMix(hApi, &hd->maxph, sizeof(hd->maxph));
            }
        }
    }
    check(throwsMsg([] { (void)heavyBonds("ALA", 'Q'); }, "no template"), "heavyBonds missing key");
    check(hydrogensOn("ZZZ", "CA").empty(), "hydrogensOn missing key");
    std::printf("api_tables %016llx\n", static_cast<unsigned long long>(hApi));

    // 2. All single-residue chains -> empty output
    {
        Structure empty;
        empty.chains.push_back({makeResidue("ALA", "A", 1, 0, 0, 0)});
        CleanInfo info;
        Structure out = cleanProtein(empty, 7, info);
        check(out.chains.empty() && info.removedChains == 1, "all single chains removed");
        std::printf("all_single %016llx\n", static_cast<unsigned long long>(hashStructure(out, info)));
    }

    // 3. Feature-rich case (disulfide, HIE/HID, OXT placed & preserved, single chain removed)
    {
        Structure s = makeFeatureRichCase();
        CleanInfo info;
        Structure out = cleanProtein(s, 42, info);
        check(info.removedChains == 1, "removed single chain");
        check(info.oxt == 1, "placed 1 OXT");
        check(info.disulfides == 1, "detected 1 disulfide");
        check(info.histidines.size() == 2, "2 histidines");
        std::printf("rich %016llx oxt=%d h=%d ss=%d his=%s,%s\n",
                    static_cast<unsigned long long>(hashStructure(out, info)),
                    info.oxt, info.hydrogens, info.disulfides,
                    info.histidines[0].c_str(), info.histidines[1].c_str());
    }

    // 4. Multi-chain medium protein (2 chains x 40 res)
    {
        Structure s = makeComplexProtein(2, 40, true, false);
        CleanInfo info;
        Structure out = cleanProtein(s, 123, info);
        std::printf("p80 %016llx oxt=%d h=%d ss=%d rem=%d\n",
                    static_cast<unsigned long long>(hashStructure(out, info)),
                    info.oxt, info.hydrogens, info.disulfides, info.removedChains);
    }

    // 5. Larger HIS-rich protein (4 chains x 50 res = 200 res, keepLastOxt=true on parity dump)
    {
        Structure s = makeComplexProtein(4, 50, false, true);
        CleanInfo info;
        Structure out = cleanProtein(s, 999, info);
        std::printf("p200_oxt %016llx oxt=%d h=%d ss=%d his=%zu\n",
                    static_cast<unsigned long long>(hashStructure(out, info)),
                    info.oxt, info.hydrogens, info.disulfides, info.histidines.size());
    }

    // 6. Error paths: non-finite & duplicate atom
    {
        Structure bad = makeFeatureRichCase();
        bad.chains[0][0].atoms[0].x[0] = std::numeric_limits<double>::quiet_NaN();
        check(throwsMsg([&] { CleanInfo i; (void)cleanProtein(bad, 0, i); }, "non-finite"), "non-finite check");
    }
    {
        Structure dup = makeFeatureRichCase();
        dup.chains[0][0].atoms.push_back(mkAtom("SG", "S", 0.39, -0.075, 0.12));
        check(throwsMsg([&] { CleanInfo i; (void)cleanProtein(dup, 0, i); }, "duplicate atom SG"), "dup atom check");
    }
}

static void runBench() {
    static const std::string kRes[] = {"ALA", "CYS", "HIE", "SER", "GLY", "ASP", "LYS", "LEU", "TYR", "VAL"};
    static const char kStates[] = {'N', 'M', 'C'};
    static const std::string kParents[] = {"N", "CA", "CB", "OG", "SG", "ND1", "NE2", "C", "O"};

    volatile uint64_t sink = 0;
    auto [mApi, bApi] = benchMs(2, 11, [&] {
        uint64_t acc = 0;
        for (int it = 0; it < 2000; it++) {
            for (const auto& r : kRes) {
                acc += heavyBonds(r, kStates[it % 3]).size();
                for (const auto& p : kParents) acc += hydrogensOn(r, p).size();
            }
        }
        sink = acc;
    });
    std::printf("%-34s med=%7.3f ms  best=%7.3f ms  sink=%016llx\n",
                "heavyBonds+hydrogensOn (200k)", mApi, bApi, static_cast<unsigned long long>(sink));

    const Structure p80 = makeComplexProtein(2, 40, true, false);
    auto [m80, b80] = benchMs(2, 11, [&] {
        CleanInfo info;
        Structure out = cleanProtein(p80, 123, info);
        sink = hashStructure(out, info);
    });
    std::printf("%-34s med=%7.3f ms  best=%7.3f ms  sink=%016llx\n",
                "cleanProtein (80 res, 2ch+OXT)", m80, b80, static_cast<unsigned long long>(sink));

    const Structure p200 = makeComplexProtein(4, 50, false, true);
    auto [m200, b200] = benchMs(2, 9, [&] {
        CleanInfo info;
        Structure out = cleanProtein(p200, 999, info);
        sink = hashStructure(out, info);
    });
    std::printf("%-34s med=%7.3f ms  best=%7.3f ms  sink=%016llx\n",
                "cleanProtein (200 res, 4ch)", m200, b200, static_cast<unsigned long long>(sink));
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        runBench();
        return 0;
    }
    dumpParity();
    std::printf("cleanup_perf_parity_test: OK\n");
    return 0;
}
