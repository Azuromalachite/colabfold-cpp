// omm's relax: AlphaFold2's find_structural_violations (alphafold/model/folding.py, all_atom.py) on a structure's heavy
// atoms, as the relax calls it (violation tolerance factor 12, clash overlap tolerance 1.5 A): which residues have a
// violation - a C-N bond or C-N angle to the next residue off by 12 standard deviations, an atom clashing (by 1.5 A
// inside the sum of van der Waals radii) with one of a residue of higher number, a within-residue distance out of
// its bounds. Residues are numbered as the PDB numbers them, across chains, as AlphaFold's protein.from_pdb_string
// reads them: two residues are neighbours when their numbers differ by one, whichever chains they are on.
#pragma once
#include "relax.h"
#include "relax_backend.h"   // (the backend's: README.md, "A backend")
#include <array>
#include <cerrno>
#include <cfenv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include "af2_violations.inc"

namespace omm_relax {

struct ViolationTables {
    std::map<std::string, double> vdw; double cn[4], cacn[2], cnca[2];
    std::map<std::string, std::array<std::string, 14>> names;
    std::map<std::string, std::array<float, 14>> vdwRadius;
    std::map<std::string, std::array<std::array<double, 14>, 14>> lo, hi;
};
inline const ViolationTables& violationTables() {
    static const ViolationTables V = [] {
    ViolationTables V;
    auto skipWs = [](const char*& p, const char* end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    };
    auto nextTok = [&](const char*& p, const char* end, const char*& tb, const char*& te) -> bool {
        skipWs(p, end);
        if (p >= end) return false;
        tb = p;
        while (p < end && *p != ' ' && *p != '\t' && *p != '\r') ++p;
        te = p;
        return true;
    };
    auto nextStr = [&](const char*& p, const char* end) -> std::string {
        const char *tb = nullptr, *te = nullptr;
        return nextTok(p, end, tb, te) ? std::string(tb, (size_t)(te - tb)) : std::string();
    };
    auto nextDouble = [&](const char*& p, const char* end) -> double {
        skipWs(p, end);
        char* ep = nullptr;
        double v = std::strtod(p, &ep);
        if (ep > p) p = ep;
        return v;
    };
    auto tokEq = [](const char* tb, const char* te, const char* lit) -> bool {
        size_t i = 0;
        while (lit[i] && tb + i < te) { if (tb[i] != lit[i]) return false; ++i; }
        return lit[i] == '\0' && tb + i == te;
    };
    const char* curLine = AF2_VIOLATION_TABLE;
    std::string cur;
    std::array<std::array<double, 14>, 14>* curLo = nullptr;
    std::array<std::array<double, 14>, 14>* curHi = nullptr;
    int row = 0;
    while (*curLine) {
        const char* eol = curLine;
        while (*eol && *eol != '\n') ++eol;
        const char* p = curLine;
        curLine = (*eol == '\n') ? eol + 1 : eol;
        const char *tb = nullptr, *te = nullptr;
        if (!nextTok(p, eol, tb, te)) continue;
        if (tokEq(tb, te, "LO")) { for (auto& v : (*curLo)[row]) v = nextDouble(p, eol); }
        else if (tokEq(tb, te, "HI")) { for (auto& v : (*curHi)[row]) v = nextDouble(p, eol); row++; }
        else if (tokEq(tb, te, "RES")) {
            cur = nextStr(p, eol);
            auto& a = V.names[cur];
            auto& rad = V.vdwRadius[cur];
            for (int k = 0; k < 14; k++) {
                a[k] = nextStr(p, eol);
                if (a[k] == "-") { a[k].clear(); rad[k] = -1.f; }
                else rad[k] = (float)V.vdw.at(a[k].substr(0, 1));
            }
            curLo = &V.lo[cur];
            curHi = &V.hi[cur];
            row = 0;
        } else if (tokEq(tb, te, "VDW")) { std::string e = nextStr(p, eol); V.vdw[e] = nextDouble(p, eol); }
        else if (tokEq(tb, te, "CN")) { for (int k = 0; k < 4; k++) V.cn[k] = nextDouble(p, eol); }
        else if (tokEq(tb, te, "CACN")) { V.cacn[0] = nextDouble(p, eol); V.cacn[1] = nextDouble(p, eol); }
        else if (tokEq(tb, te, "CNCA")) { V.cnca[0] = nextDouble(p, eol); V.cnca[1] = nextDouble(p, eol); }
    }
    return V;
    }();
    return V;
}

namespace viol_detail {

inline uint32_t packName4(const std::string& s) {
    const size_t n = s.size();
    if (n == 0 || n > 4) return 0u;
    uint32_t p = 0;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == 0u) return 0u;
        p |= static_cast<uint32_t>(c) << (i * 8u);
    }
    return p;
}

inline uint32_t hashPack(uint32_t pk) {
    return (pk * 2654435761u) >> 27;   // 5-bit slot in [0, 31]
}

struct ResFast {
    std::string name;
    bool isPro = false;
    bool symmetric = false;
    bool allShort = true;
    int nAtoms = 0;
    uint16_t validMask = 0;
    uint32_t atomPack[14]{};
    uint32_t hashKey[32]{};
    int8_t hashSlot[32]{};
    const std::array<std::string, 14>* names = nullptr;
    const std::array<float, 14>* radii = nullptr;
    const std::array<std::array<double, 14>, 14>* lo = nullptr;
    const std::array<std::array<double, 14>, 14>* hi = nullptr;
    std::array<std::array<double, 14>, 14> lo2Safe{};
    std::array<std::array<double, 14>, 14> hi2Safe{};
};

struct FastTables {
    bool nearest = std::fegetround() == FE_TONEAREST;
    std::vector<ResFast> entries;
    std::array<int, 20> stdIdx{};
    const ResFast* find(const std::string& name) const {
        if (name.size() == 3) {
            const uint32_t k = (static_cast<uint32_t>(static_cast<unsigned char>(name[0])) << 16) |
                               (static_cast<uint32_t>(static_cast<unsigned char>(name[1])) << 8) |
                                static_cast<uint32_t>(static_cast<unsigned char>(name[2]));
            int slot = -1;
            switch (k) {
                case 0x414C41u: slot = 0; break;   // ALA
                case 0x415247u: slot = 1; break;   // ARG
                case 0x41534Eu: slot = 2; break;   // ASN
                case 0x415350u: slot = 3; break;   // ASP
                case 0x435953u: slot = 4; break;   // CYS
                case 0x474C4Eu: slot = 5; break;   // GLN
                case 0x474C55u: slot = 6; break;   // GLU
                case 0x474C59u: slot = 7; break;   // GLY
                case 0x484953u: slot = 8; break;   // HIS
                case 0x494C45u: slot = 9; break;   // ILE
                case 0x4C4555u: slot = 10; break;  // LEU
                case 0x4C5953u: slot = 11; break;  // LYS
                case 0x4D4554u: slot = 12; break;  // MET
                case 0x504845u: slot = 13; break;  // PHE
                case 0x50524Fu: slot = 14; break;  // PRO
                case 0x534552u: slot = 15; break;  // SER
                case 0x544852u: slot = 16; break;  // THR
                case 0x545250u: slot = 17; break;  // TRP
                case 0x545952u: slot = 18; break;  // TYR
                case 0x56414Cu: slot = 19; break;  // VAL
                default: break;
            }
            if (slot >= 0 && stdIdx[slot] >= 0) return &entries[static_cast<size_t>(stdIdx[slot])];
        }
        for (const ResFast& e : entries)
            if (e.name == name) return &e;
        return nullptr;
    }
};

inline const FastTables& fastTables() {
    static const FastTables F = [] {
        const ViolationTables& V = violationTables();
        FastTables F;
        F.stdIdx.fill(-1);
        F.entries.reserve(V.names.size());
        static constexpr uint32_t kStdCodes[20] = {
            0x414C41u, 0x415247u, 0x41534Eu, 0x415350u, 0x435953u,
            0x474C4Eu, 0x474C55u, 0x474C59u, 0x484953u, 0x494C45u,
            0x4C4555u, 0x4C5953u, 0x4D4554u, 0x504845u, 0x50524Fu,
            0x534552u, 0x544852u, 0x545250u, 0x545952u, 0x56414Cu};
        const double inf = std::numeric_limits<double>::infinity();
        for (const auto& kv : V.names) {
            ResFast e;
            e.name = kv.first;
            e.isPro = (kv.first == "PRO");
            e.names = &kv.second;
            e.radii = &V.vdwRadius.at(kv.first);
            e.lo = &V.lo.at(kv.first);
            e.hi = &V.hi.at(kv.first);
            std::memset(e.hashSlot, -1, sizeof(e.hashSlot));
            for (int a = 0; a < 14; ++a) {
                const std::string& an = kv.second[a];
                if (an.empty()) continue;
                e.validMask = static_cast<uint16_t>(e.validMask | (1u << a));
                e.nAtoms = a + 1;
                const uint32_t pk = packName4(an);
                if (pk == 0u) e.allShort = false;
                e.atomPack[a] = pk;
                if (pk != 0u) {
                    uint32_t h = hashPack(pk);
                    while (e.hashSlot[h] >= 0) h = (h + 1u) & 31u;
                    e.hashKey[h] = pk;
                    e.hashSlot[h] = static_cast<int8_t>(a);
                }
            }
            bool sym = true;
            for (int a = 0; a < 14; ++a) {
                for (int b = 0; b < 14; ++b) {
                    const double lo = (*e.lo)[a][b], hi = (*e.hi)[a][b];
                    if (lo != (*e.lo)[b][a] || hi != (*e.hi)[b][a]) sym = false;
                    // Conservative squared bounds so d2 in [lo2Safe, hi2Safe] strictly implies sqrt(d2) in [lo, hi].
                    if (!F.nearest || !(std::isfinite(lo) && std::isfinite(hi) && lo <= hi)) {
                        e.lo2Safe[a][b] = 1.0;
                        e.hi2Safe[a][b] = 0.0;
                        continue;
                    }
                    double l2 = 0.0;
                    if (lo > 0.0) {
                        l2 = lo * lo * (1.0 + 1e-11);
                        if (std::isfinite(l2) && l2 > 0.0) {
                            while (std::sqrt(l2) < lo) l2 = std::nextafter(l2, inf);
                        } else {
                            l2 = inf;
                        }
                    }
                    double h2 = -1.0;
                    if (hi >= 0.0) {
                        h2 = hi * hi * (1.0 - 1e-11);
                        if (std::isfinite(h2) && h2 > 0.0) {
                            while (std::sqrt(h2) > hi) h2 = std::nextafter(h2, 0.0);
                        } else {
                            h2 = 0.0;
                        }
                    }
                    e.lo2Safe[a][b] = l2;
                    e.hi2Safe[a][b] = h2;
                }
            }
            e.symmetric = sym;
            const int idx = static_cast<int>(F.entries.size());
            if (e.name.size() == 3) {
                const uint32_t k = (static_cast<uint32_t>(static_cast<unsigned char>(e.name[0])) << 16) |
                                   (static_cast<uint32_t>(static_cast<unsigned char>(e.name[1])) << 8) |
                                    static_cast<uint32_t>(static_cast<unsigned char>(e.name[2]));
                for (int s = 0; s < 20; ++s)
                    if (kStdCodes[s] == k) { F.stdIdx[s] = idx; break; }
            }
            F.entries.push_back(std::move(e));
        }
        return F;
    }();
    return F;
}

inline int parseResidueId(const std::string& id) {
    const size_t n = id.size();
    if (n > 0 && n <= 11) {
        size_t i = 0;
        bool neg = false;
        if (id[0] == '+' || id[0] == '-') {
            neg = (id[0] == '-');
            i = 1;
        }
        if (i < n) {
            int64_t v = 0;
            bool ok = true;
            for (; i < n; ++i) {
                const unsigned char d = static_cast<unsigned char>(id[i]) - static_cast<unsigned char>('0');
                if (d > 9u) { ok = false; break; }
                v = v * 10 + d;
            }
            if (ok) {
                if (neg) v = -v;
                if (v >= INT_MIN && v <= INT_MAX) return static_cast<int>(v);
            }
        }
    }
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(id.c_str(), &end, 10);
    if (end == id.c_str() || errno == ERANGE || v < INT_MIN || v > INT_MAX)
        fail("invalid residue id in findViolations: " + id);
    return static_cast<int>(v);
}

}  // namespace viol_detail

struct ViolationReport { std::vector<char> perResidue; int residues = 0; double fraction = 0; };
inline ViolationReport findViolations(const Structure& s) {
    const ViolationTables& V = violationTables();
    const viol_detail::FastTables& F = viol_detail::fastTables();
    size_t totalN = 0;
    for (const auto& ch : s.chains) totalN += ch.size();
    struct R14 {
        double x[14][3];
        uint16_t exMask = 0;
        bool isPro = false;
        int index = 0;
        const viol_detail::ResFast* rf = nullptr;
    };
    std::vector<R14> rs;
    rs.reserve(totalN);
    ViolationReport out;
    out.perResidue.reserve(totalN);
    std::vector<float> hx(totalN * 14 * 4);
    std::vector<int> hidx;
    hidx.reserve(totalN);

    for (const auto& ch : s.chains) for (const Residue& R : ch) {
        const size_t ri = rs.size();
        char bad = 0;
        R14 r;
        r.exMask = 0;
        r.index = viol_detail::parseResidueId(R.id);
        const viol_detail::ResFast* rf = F.find(R.name);
        if (!rf) fail("no atom14 names for " + R.name);
        r.isPro = rf->isPro;
        r.rf = rf;
        const uint16_t validMask = rf->validMask;
        const int nAtoms = rf->nAtoms;
        if (rf->allShort) {
            int hint = 0;
            for (const Atom& a : R.atoms) {
                if (!finiteCoordinates(a)) bad = 1;
                if (r.exMask == validMask) continue;
                const uint32_t pk = viol_detail::packName4(a.name);
                if (pk == 0u) continue;
                int slot = -1;
                if (hint < nAtoms && rf->atomPack[hint] == pk && !(r.exMask & (1u << hint))) {
                    slot = hint++;
                } else {
                    uint32_t h = viol_detail::hashPack(pk);
                    while (rf->hashSlot[h] >= 0) {
                        if (rf->hashKey[h] == pk) {
                            const int cand = rf->hashSlot[h];
                            if (!(r.exMask & (1u << cand))) {
                                slot = cand;
                                hint = cand + 1;
                            }
                            break;
                        }
                        h = (h + 1u) & 31u;
                    }
                }
                if (slot >= 0) {
                    r.exMask = static_cast<uint16_t>(r.exMask | (1u << slot));
                    r.x[slot][0] = a.x[0] * 10;
                    r.x[slot][1] = a.x[1] * 10;
                    r.x[slot][2] = a.x[2] * 10;
                }
            }
        } else {
            for (const Atom& a : R.atoms) if (!finiteCoordinates(a)) bad = 1;
            const auto& names = *rf->names;
            for (int a = 0; a < nAtoms; ++a) {
                if (names[a].empty()) continue;
                const int k = R.find(names[a]);
                if (k < 0) continue;
                r.exMask = static_cast<uint16_t>(r.exMask | (1u << a));
                r.x[a][0] = R.atoms[k].x[0] * 10;
                r.x[a][1] = R.atoms[k].x[1] * 10;
                r.x[a][2] = R.atoms[k].x[2] * 10;
            }
        }
        const auto& rad = *rf->radii;
        constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
        float* qBase = &hx[ri * 56];
        for (int a = 0; a < 14; ++a) {
            float* q = qBase + a * 4;
            if (r.exMask & (1u << a)) {
                const bool okFloat = std::isfinite(r.x[a][0]) && std::isfinite(r.x[a][1]) && std::isfinite(r.x[a][2]) &&
                                     std::fabs(r.x[a][0]) <= kFltMax && std::fabs(r.x[a][1]) <= kFltMax &&
                                     std::fabs(r.x[a][2]) <= kFltMax;
                if (okFloat) {
                    q[0] = static_cast<float>(r.x[a][0]);
                    q[1] = static_cast<float>(r.x[a][1]);
                    q[2] = static_cast<float>(r.x[a][2]);
                    q[3] = rad[a];
                } else {
                    bad = 1;
                    q[0] = 0.f;
                    q[1] = 0.f;
                    q[2] = 0.f;
                    q[3] = -1.f;
                }
            } else {
                q[0] = 0.f;
                q[1] = 0.f;
                q[2] = 0.f;
                q[3] = -1.f;
            }
        }
        out.perResidue.push_back(bad);
        hidx.push_back(r.index);
        rs.push_back(r);
    }

    const int N = static_cast<int>(rs.size());
    auto dist2 = [](const double* a, const double* b, double eps) {
        double sum = eps;
        for (int m = 0; m < 3; ++m) {
            const double d = a[m] - b[m];
            sum += d * d;
        }
        return sum;
    };
    auto dist = [&](const double* a, const double* b, double eps) {
        return std::sqrt(dist2(a, b, eps));
    };
    // between residues: the peptide bond and its two angles (all_atom.between_residue_bond_loss; the CA-C-N angle's
    // tolerance is the C-N bond's standard deviation, as AlphaFold has it)
    for (int i = 0; i + 1 < N; i++) {
        if (out.perResidue[i] && out.perResidue[i + 1]) continue;
        const R14 &a = rs[i], &b = rs[i + 1];
        if ((int64_t)b.index - (int64_t)a.index != 1) continue;
        if (!(a.exMask & (1u << 2)) || !(b.exMask & (1u << 0))) continue;
        const double gl = b.isPro ? V.cn[1] : V.cn[0], gs = b.isPro ? V.cn[3] : V.cn[2];
        const double cn = dist(a.x[2], b.x[0], 1e-6);
        bool viol = !(std::sqrt(1e-6 + (cn - gl) * (cn - gl)) <= 12 * gs);
        const bool needCacn = !viol && ((a.exMask & (1u << 1)) != 0);
        const bool needCnca = !viol && ((b.exMask & (1u << 1)) != 0);
        if (needCacn || needCnca) {
            const double cnv0 = (b.x[0][0] - a.x[2][0]) / cn;
            const double cnv1 = (b.x[0][1] - a.x[2][1]) / cn;
            const double cnv2 = (b.x[0][2] - a.x[2][2]) / cn;
            if (needCacn) {
                const double cac = dist(a.x[1], a.x[2], 1e-6);
                const double cca0 = (a.x[1][0] - a.x[2][0]) / cac;
                const double cca1 = (a.x[1][1] - a.x[2][1]) / cac;
                const double cca2 = (a.x[1][2] - a.x[2][2]) / cac;
                const double c1 = cca0 * cnv0 + cca1 * cnv1 + cca2 * cnv2;
                if (!(std::sqrt(1e-6 + (c1 - V.cacn[0]) * (c1 - V.cacn[0])) <= 12 * V.cn[2])) viol = true;
            }
            if (!viol && needCnca) {
                const double nca = dist(b.x[0], b.x[1], 1e-6);
                const double ncav0 = (b.x[1][0] - b.x[0][0]) / nca;
                const double ncav1 = (b.x[1][1] - b.x[0][1]) / nca;
                const double ncav2 = (b.x[1][2] - b.x[0][2]) / nca;
                const double c2 = -(cnv0 * ncav0 + cnv1 * ncav1 + cnv2 * ncav2);
                if (!(std::sqrt(1e-6 + (c2 - V.cnca[0]) * (c2 - V.cnca[0])) <= 12 * V.cnca[1])) viol = true;
            }
        }
        if (viol) out.perResidue[i] = out.perResidue[i + 1] = 1;
    }
    // between residues: clashes, every atom pair of residues i < j (by number), but the C(i)-N(i+1) bond and CYS SG-SG
    // (on the device: the backend's deviceClashes, a residue pair a thread, in float)
    {
        const std::vector<char> hit = deviceClashes(N, hx, hidx);
        for (int i = 0; i < N; i++) if (hit[i]) out.perResidue[i] = 1;
    }
    // Directed rounding can change both the cached bounds and |a-b| vs |b-a|.
    const bool nearest = std::fegetround() == FE_TONEAREST;
    const bool useSquared = nearest && F.nearest;
    // within residues: every atom pair against its bounds
    for (int i = 0; i < N; i++) {
        if (out.perResidue[i]) continue;
        const R14& r = rs[i];
        const viol_detail::ResFast& rf = *r.rf;
        const auto &L = *rf.lo, &H = *rf.hi;
        const auto &L2 = rf.lo2Safe, &H2 = rf.hi2Safe;
        const int nAtoms = rf.nAtoms;
        const uint16_t exMask = r.exMask;
        bool viol = false;
        if (nearest && rf.symmetric) {
            for (int a = 0; a < nAtoms && !viol; a++) {
                if (!(exMask & (1u << a))) continue;
                const double* xa = r.x[a];
                for (int b = a + 1; b < nAtoms; b++) {
                    if (!(exMask & (1u << b))) continue;
                    const double* xb = r.x[b];
                    const double d2s = dist2(xa, xb, 1e-10);
                    if (useSquared && d2s >= L2[a][b] && d2s <= H2[a][b]) continue;
                    const double d = std::sqrt(d2s);
                    if (!(d >= L[a][b] && d <= H[a][b])) { viol = true; break; }
                }
            }
        } else {
            for (int a = 0; a < nAtoms && !viol; a++) {
                if (!(exMask & (1u << a))) continue;
                const double* xa = r.x[a];
                for (int b = 0; b < nAtoms; b++) {
                    if (a == b || !(exMask & (1u << b))) continue;
                    const double* xb = r.x[b];
                    const double d2s = dist2(xa, xb, 1e-10);
                    if (useSquared && d2s >= L2[a][b] && d2s <= H2[a][b]) continue;
                    const double d = std::sqrt(d2s);
                    if (!(d >= L[a][b] && d <= H[a][b])) { viol = true; break; }
                }
            }
        }
        if (viol) out.perResidue[i] = 1;
    }
    for (char v : out.perResidue) out.residues += v;
    out.fraction = N ? (double)out.residues / N : 0;
    return out;
}

}  // namespace omm_relax
