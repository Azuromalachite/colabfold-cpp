// omm's relax: the structure as AlphaFold2's clean_protein leaves it (alphafold/relax/cleanup.py: PDBFixer's
// addMissingAtoms and addMissingHydrogens(pH 7)), on a prediction's heavy atoms.
//   - drop single-residue chains first so they cannot affect the retained residues
//   - OXT on each chain's last residue, where PDBFixer puts it: O + 2 v, v the part of CA->O across CA->C, then moved
//     in PDBFixer's soft force field with every other heavy atom fixed (liblbfgs, below)
//   - the heavy-atom bonds (the templates', C-N between residues, SG-SG under 0.3 nm: Topology.createDisulfideBonds)
//   - each residue's variant (Modeller.addHydrogens): CYX for a CYS in a disulfide; a HIS at pH 7 HIE if a hydrogen on
//     NE2 would H-bond an acceptor of another residue and one on ND1 would not, else HID; the rest by pH 7 against
//     each hydrogen's maxph
//   - the hydrogens after their parents, each started 0.1 nm from it along the sum of its bonds, with Modeller's random
//     tilt (seeded here, unseeded there), then moved alone in Modeller's force field (100/(r/0.1)^4 between every pair
//     within 1 nm, H-X bonds at 0.1 nm, k 1e5; the X-O-H angles of hydroxyls) by L-BFGS, tolerance 1, 50 iterations
//     (the force field and the minimizer on the device: the backend's DeviceHydrogens and DeviceLbfgs, relax_backend.h)
//   - positions rounded to 0.001 A (AlphaFold writes the cleaned structure as PDB text and reads it back)
#pragma once
#include "relax_backend.h"   // (the backend's: README.md, "A backend")
#include "lbfgs/lbfgs.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <string_view>
#include <unordered_map>

namespace omm_relax {

namespace cleanup_detail {
struct VarKey {
    std::string_view var;
    char state;
    bool operator==(const VarKey& o) const { return state == o.state && var == o.var; }
};
struct VarKeyHash {
    size_t operator()(const VarKey& k) const {
        const size_t h = std::hash<std::string_view>{}(k.var);
        return h ^ (static_cast<size_t>(static_cast<unsigned char>(k.state)) * 0x9e3779b97f4a7c15ULL);
    }
};
struct PairView {
    std::string_view a, b;
    bool operator==(const PairView& o) const { return a == o.a && b == o.b; }
};
struct PairViewHash {
    size_t operator()(const PairView& k) const {
        const size_t ha = std::hash<std::string_view>{}(k.a);
        const size_t hb = std::hash<std::string_view>{}(k.b);
        return ha ^ (hb + 0x9e3779b97f4a7c15ULL + (ha << 6) + (ha >> 2));
    }
};
inline bool hasCsvToken(std::string_view list, std::string_view tok) {
    if (tok.empty() || list == "-") return false;
    size_t pos = 0;
    while (pos <= list.size()) {
        const size_t comma = list.find(',', pos);
        const size_t end = (comma == std::string_view::npos) ? list.size() : comma;
        if (list.substr(pos, end - pos) == tok) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}
inline unsigned char elemCode(const std::string& e) {
    if (e.size() != 1) return 0;
    if (e[0] == 'O') return 1;
    if (e[0] == 'H') return 2;
    if (e[0] == 'N') return 3;
    return 0;
}
inline const std::string& heavyVariantRef(const std::string& rn) {
    static const std::string kHie = "HIE";
    return rn == "HIS" ? kHie : rn;
}
}  // namespace cleanup_detail

struct CleanInfo { int oxt = 0, hydrogens = 0, disulfides = 0, removedChains = 0; std::vector<std::string> histidines; };

// heavy-atom bonds of a residue in a chain position, from its template's bonds and constraints: (offset, name id) pairs
using HeavyBond = std::pair<std::pair<int, int>, std::pair<int, int>>;
inline const std::vector<HeavyBond>& heavyBonds(const std::string& var, char state) {
    static const std::unordered_map<cleanup_detail::VarKey, std::vector<HeavyBond>, cleanup_detail::VarKeyHash> cache = [] {
        std::unordered_map<cleanup_detail::VarKey, std::vector<HeavyBond>, cleanup_detail::VarKeyHash> m;
        const Tables& T = tables();
        m.reserve(T.var.size() * 2);
        for (const auto& [k, v] : T.var) {
            if (k.size() < 2 || k[k.size() - 2] != ' ') continue;
            std::vector<HeavyBond>& out = m[{std::string_view(k.data(), k.size() - 2), k.back()}];
            for (const TermDef& t : v.terms) {
                if (t.kind != 'B' && t.kind != 'C') continue;
                if (t.at[0].second[0] == 'H' || t.at[1].second[0] == 'H') continue;
                out.push_back({{t.at[0].first, t.nid[0]}, {t.at[1].first, t.nid[1]}});
            }
        }
        return m;
    }();
    auto c = cache.find({var, state});
    if (c == cache.end()) fail("no template " + var + " " + state);
    return c->second;
}

// the hydrogen definitions on a residue's atom, in the tables' order
inline const std::vector<const HydrogenDef*>& hydrogensOn(const std::string& res, const std::string& parent) {
    static const std::unordered_map<cleanup_detail::PairView, std::vector<const HydrogenDef*>, cleanup_detail::PairViewHash> by = [] {
        std::unordered_map<cleanup_detail::PairView, std::vector<const HydrogenDef*>, cleanup_detail::PairViewHash> m;
        const auto& hs = tables().hydrogens;
        m.reserve(hs.size());
        for (const HydrogenDef& h : hs) m[{h.res, h.parent}].push_back(&h);
        return m;
    }();
    static const std::vector<const HydrogenDef*> none;
    auto it = by.find({res, parent});
    return it == by.end() ? none : it->second;
}
inline std::string heavyVariant(const std::string& rn) { return rn == "HIS" ? "HIE" : rn; }   // (the heavy atoms and bonds are a residue's whatever its variant)

inline Structure cleanProtein(Structure s, unsigned seed, CleanInfo& info) {
    for (const auto& ch : s.chains) for (const Residue& R : ch) for (const Atom& a : R.atoms)
        if (!finiteCoordinates(a)) fail("non-finite coordinate in cleanProtein: " + R.name + " " + R.id + " " + a.name);
    const Tables& T = tables();
    // No template covers both termini. Remove these chains before they can take a disulfide partner.
    const auto keptEnd = std::remove_if(s.chains.begin(), s.chains.end(), [](const auto& ch) { return ch.size() <= 1; });
    info.removedChains += s.chains.end() - keptEnd;
    s.chains.erase(keptEnd, s.chains.end());
    if (s.chains.empty()) return s;
    // OXT (only where it is missing: a structure that has one - a relax pass's output - keeps it where it is)
    std::vector<char> newOxt(s.chains.size(), 0);
    for (size_t ci = 0; ci < s.chains.size(); ci++) {
        Residue& R = s.chains[ci].back();
        if (R.find("OXT") >= 0) continue;
        newOxt[ci] = 1;
        const int ca = R.find("CA"), c = R.find("C"), o = R.find("O");
        if (ca < 0 || c < 0 || o < 0) fail("residue " + R.name + " " + R.id + ": no CA, C and O to put an OXT by");
        double dco[3], dcc[3], v[3], nn = 0, dd = 0;
        for (int m = 0; m < 3; m++) { dco[m] = R.atoms[o].x[m] - R.atoms[ca].x[m]; dcc[m] = R.atoms[c].x[m] - R.atoms[ca].x[m]; nn += dcc[m] * dcc[m]; }
        nn = std::sqrt(nn);
        if (!(nn > 0 && std::isfinite(nn))) fail("invalid CA-C distance for OXT placement");
        // An exactly zero cross product can leave a small projection residual after normalizing CA-C.
        const bool collinear = dcc[0] * dco[1] == dcc[1] * dco[0] && dcc[1] * dco[2] == dcc[2] * dco[1] &&
                               dcc[2] * dco[0] == dcc[0] * dco[2];
        for (int m = 0; m < 3; m++) { dcc[m] /= nn; dd += dcc[m] * dco[m]; }
        Atom a; a.name = "OXT"; a.element = "O"; a.bfactor = R.atoms[o].bfactor;
        for (int m = 0; m < 3; m++) { v[m] = dco[m] - dcc[m] * dd; a.x[m] = R.atoms[o].x[m] + 2 * v[m]; }
        const double v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (collinear || !(v2 > 0 && std::isfinite(v2)) || !finiteCoordinates(a)) fail("degenerate CA-C-O geometry for OXT placement");
        R.atoms.push_back(a); info.oxt++;
    }
    // flat heavy atoms and their bonds
    static const int kNId = nameId("N"), kCaId = nameId("CA"), kCId = nameId("C"), kOId = nameId("O"), kCbId = nameId("CB");
    static const int kSgId = nameId("SG"), kNd1Id = nameId("ND1"), kNe2Id = nameId("NE2"), kOxtId = nameId("OXT");
    auto fastNameId = [&](const std::string& nm) -> int {
        const size_t len = nm.size();
        if (len == 1) {
            const char c0 = nm[0];
            if (c0 == 'N') return kNId;
            if (c0 == 'C') return kCId;
            if (c0 == 'O') return kOId;
        } else if (len == 2) {
            if (nm[0] == 'C') {
                if (nm[1] == 'A') return kCaId;
                if (nm[1] == 'B') return kCbId;
            } else if (nm[0] == 'S' && nm[1] == 'G') {
                return kSgId;
            }
        } else if (len == 3) {
            if (nm[0] == 'N' && nm[1] == 'D' && nm[2] == '1') return kNd1Id;
            if (nm[0] == 'N' && nm[1] == 'E' && nm[2] == '2') return kNe2Id;
            if (nm[0] == 'O' && nm[1] == 'X' && nm[2] == 'T') return kOxtId;
        }
        return nameId(nm);
    };
    struct Ref { int c, r, a; };
    size_t totalRes = 0, totalAtoms = 0;
    for (const auto& ch : s.chains) {
        totalRes += ch.size();
        for (const auto& R : ch) totalAtoms += R.atoms.size();
    }
    std::vector<Ref> flat;
    std::vector<std::array<double, 3>> heavyX;
    std::vector<int> atomNameIds;
    std::vector<unsigned char> heavyElem;
    std::vector<std::vector<int>> resOf(s.chains.size());
    std::vector<int> resAtomOff;
    flat.reserve(totalAtoms);
    heavyX.reserve(totalAtoms);
    atomNameIds.reserve(totalAtoms);
    heavyElem.reserve(totalAtoms);
    resAtomOff.reserve(totalRes);
    int maxNameId = -1;
    for (int c = 0; c < (int)s.chains.size(); c++) {
        resOf[c].reserve(s.chains[c].size());
        for (int r = 0; r < (int)s.chains[c].size(); r++) {
            resOf[c].push_back((int)resAtomOff.size());
            resAtomOff.push_back((int)flat.size());
            const auto& atoms = s.chains[c][r].atoms;
            for (int a = 0; a < (int)atoms.size(); a++) {
                const int id = fastNameId(atoms[a].name);
                if (id > maxNameId) maxNameId = id;
                atomNameIds.push_back(id);
                heavyElem.push_back(cleanup_detail::elemCode(atoms[a].element));
                heavyX.push_back({atoms[a].x[0], atoms[a].x[1], atoms[a].x[2]});
                flat.push_back({c, r, a});
            }
        }
    }
    const int nh = (int)flat.size();
    // nameId is process-wide. Keep common IDs dense and store only the
    // high IDs present in this call, even in a long-running server.
    const int lutStride = std::min(maxNameId, 63) + 1;
    std::vector<int> lut;
    if (lutStride && totalRes > lut.max_size() / (size_t)lutStride) fail("too many residues");
    lut.assign(totalRes * (size_t)lutStride, -1);
    std::unordered_map<std::uint64_t, int> extra;
    auto key = [](int row, int id) {
        return (std::uint64_t(row) << 32) | std::uint32_t(id);
    };
    for (int i = 0; i < nh; i++) {
        const Ref& f = flat[i];
        const int row = resOf[f.c][f.r];
        const int id = atomNameIds[i];
        int& slot = id < lutStride ? lut[(size_t)row * lutStride + id]
                                   : extra.emplace(key(row, id), -1).first->second;
        if (slot >= 0) {
            const Residue& R = s.chains[f.c][f.r];
            fail("duplicate atom " + R.atoms[f.a].name + " in residue " + R.name + " " + R.id);
        }
        slot = i;
    }
    auto find = [&](int c, int r, int id) -> int {
        if (r < 0 || r >= (int)s.chains[c].size() || id < 0 || id > maxNameId) return -1;
        const int row = resOf[c][r];
        if (id < lutStride) return lut[(size_t)row * lutStride + id];
        auto it = extra.find(key(row, id));
        return it == extra.end() ? -1 : it->second;
    };
    auto findName = [&](int c, int r, const std::string& n) { return find(c, r, fastNameId(n)); };
    auto X = [&](int i) -> double* { const Ref& f = flat[i]; return s.chains[f.c][f.r].atoms[f.a].x; };
    std::vector<std::pair<int, int>> heavyEdges;
    heavyEdges.reserve(totalAtoms * 2);
    for (int c = 0; c < (int)s.chains.size(); c++) {
        const int nResC = (int)s.chains[c].size();
        for (int r = 0; r < nResC; r++) {
            const char st = r == 0 ? 'N' : (r + 1 == nResC ? 'C' : 'M');
            const std::string& hv = cleanup_detail::heavyVariantRef(s.chains[c][r].name);
            for (const auto& [a, b] : heavyBonds(hv, st)) {
                const int ia = find(c, r + a.first, a.second), ib = find(c, r + b.first, b.second);
                if (ia < 0 || ib < 0) continue;
                heavyEdges.push_back({ia, ib});
            }
        }
    }
    // disulfides
    std::vector<int> sg;
    for (int i = 0; i < nh; i++) {
        const Ref& f = flat[i];
        if (atomNameIds[i] == kSgId && s.chains[f.c][f.r].name == "CYS") sg.push_back(i);
    }
    std::vector<char> inSS(nh, 0);
    for (auto [a, b] : disulfidePairs(sg.size(), [&](int k) { return heavyX[sg[k]].data(); })) {
        inSS[sg[a]] = inSS[sg[b]] = 1;
        heavyEdges.push_back({sg[a], sg[b]});
        info.disulfides++;
    }
    // Build flat CSR adjacency list preserving exact neighbor order (heavy bonds, then disulfides).
    std::vector<int> bondOff(nh + 1, 0);
    for (const auto& [ia, ib] : heavyEdges) {
        bondOff[ia + 1]++;
        bondOff[ib + 1]++;
    }
    for (int i = 0; i < nh; i++) bondOff[i + 1] += bondOff[i];
    std::vector<int> bondData(heavyEdges.size() * 2);
    {
        std::vector<int> cursor(bondOff.begin(), bondOff.end() - 1);
        for (const auto& [ia, ib] : heavyEdges) {
            bondData[cursor[ia]++] = ib;
            bondData[cursor[ib]++] = ia;
        }
    }
    // the OXTs moved as PDBFixer's addMissingAtoms moves them: its soft force field (bonded terms from soft.xml, and
    // C / ((r / 0.2)^4 + 1), C = 1, between an OXT and every atom not within two bonds), everything else fixed, by
    // L-BFGS at OpenMM's default tolerance (10) and no iteration limit - on every coordinate, as OpenMM's does
    {
        struct OT { char kind; std::vector<int> a; double p[3]; };
        std::vector<OT> ot;
        std::vector<int> oxts;
        std::vector<std::vector<int>> excl;
        for (int c = 0; c < (int)s.chains.size(); c++) {
            if (!newOxt[c]) continue;
            const int r = (int)s.chains[c].size() - 1;
            auto it = T.oxtSoft.find(s.chains[c][r].name);
            if (it == T.oxtSoft.end()) fail("no soft terms for a C-terminal " + s.chains[c][r].name);
            const int o = find(c, r, kOxtId);
            if (o < 0) fail("residue " + s.chains[c][r].name + " " + s.chains[c][r].id + " has no OXT");
            oxts.push_back(o);
            std::vector<int> ex;
            ex.reserve(it->second.size() + 1);
            ex.push_back(o);
            for (const TermDef& t : it->second) {
                OT q;
                q.kind = t.kind;
                q.a.reserve(t.at.size());
                for (auto& [off, n] : t.at) {
                    const int f = findName(c, r + off, n);
                    if (f < 0) fail("soft OXT term: no atom " + n);
                    q.a.push_back(f);
                }
                for (int k = 0; k < 3; k++) q.p[k] = t.p[k];
                if (t.kind == 'B') ex.push_back(q.a[0] == o ? q.a[1] : q.a[0]);
                if (t.kind == 'A') {
                    if (q.a[0] == o) ex.push_back(q.a[2]);
                    if (q.a[2] == o) ex.push_back(q.a[0]);
                }
                ot.push_back(std::move(q));
            }
            excl.push_back(std::move(ex));
        }
        if (oxts.empty()) goto softDone;
        {
        // Precompute non-excluded partner lists and reusable force buffer so soft() does zero heap allocs or std::set lookups.
        std::vector<char> isMob(nh, 0);
        for (int o : oxts) isMob[o] = 1;
        std::vector<int> exclStamp(nh, -1);
        std::vector<std::vector<int>> fixedPartners(oxts.size()), mobPartners(oxts.size());
        for (size_t k = 0; k < oxts.size(); k++) {
            const int o = oxts[k];
            const int stamp = (int)k;
            for (int e : excl[k]) exclStamp[e] = stamp;
            fixedPartners[k].reserve((size_t)nh);
            for (int j = 0; j < nh; j++) {
                if (exclStamp[j] == stamp || (isMob[j] && j < o)) continue;   // (two OXTs: the pair once)
                if (isMob[j]) mobPartners[k].push_back(j);
                else fixedPartners[k].push_back(j);
            }
        }
        std::vector<char> isTouched(nh, 0);
        std::vector<int> touched;
        auto markTouched = [&](int a) {
            if (!isTouched[a]) { isTouched[a] = 1; touched.push_back(a); }
        };
        for (int o : oxts) markTouched(o);
        for (const OT& t : ot) for (int a : t.a) markTouched(a);
        struct SD { std::vector<OT>* ot; std::vector<int>* oxts; std::vector<std::vector<int>>* fixedPartners; std::vector<std::vector<int>>* mobPartners; std::vector<int>* touched; std::vector<double> f; };
        SD sd{&ot, &oxts, &fixedPartners, &mobPartners, &touched, std::vector<double>((size_t)3 * nh, 0.0)};
        auto soft = [](void* inst, const lbfgsfloatval_t* x, lbfgsfloatval_t* g, const int n, const lbfgsfloatval_t) -> lbfgsfloatval_t {
            SD& D = *(SD*)inst;
            double* f = D.f.data();
            for (int a : *D.touched) { f[3 * a] = 0.0; f[3 * a + 1] = 0.0; f[3 * a + 2] = 0.0; }
            double E = 0.0;
            for (const OT& t : *D.ot) {
                if (t.kind == 'B') {
                    const double d0 = x[3 * t.a[0]] - x[3 * t.a[1]];
                    const double d1 = x[3 * t.a[0] + 1] - x[3 * t.a[1] + 1];
                    const double d2 = x[3 * t.a[0] + 2] - x[3 * t.a[1] + 2];
                    const double r = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2), dr = r - t.p[0];
                    E += 0.5 * t.p[1] * dr * dr;
                    const double c = t.p[1] * dr / r;
                    f[3 * t.a[0]] -= c * d0; f[3 * t.a[0] + 1] -= c * d1; f[3 * t.a[0] + 2] -= c * d2;
                    f[3 * t.a[1]] += c * d0; f[3 * t.a[1] + 1] += c * d1; f[3 * t.a[1] + 2] += c * d2;
                }
                else if (t.kind == 'A') E += angleTerm(x, t.a[0], t.a[1], t.a[2], t.p[0], t.p[1], f);
                else E += torsionTerm(x, t.a[0], t.a[1], t.a[2], t.a[3], (int)t.p[0], t.p[1], t.p[2], f);
            }
            constexpr double inv0016 = 1.0 / 0.0016;
            for (size_t k = 0; k < D.oxts->size(); k++) {
                const int o = (*D.oxts)[k];
                const double xo = x[3 * o], yo = x[3 * o + 1], zo = x[3 * o + 2];
                double fxo = 0.0, fyo = 0.0, fzo = 0.0;
                for (int j : (*D.fixedPartners)[k]) {
                    const double d0 = xo - x[3 * j], d1 = yo - x[3 * j + 1], d2 = zo - x[3 * j + 2];
                    const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                    const double u = r2 * r2 * inv0016, den = u + 1.0;
                    const double invDen = 1.0 / den;
                    E += invDen;
                    const double c = 4.0 * (invDen * invDen) * r2 * inv0016;
                    fxo += c * d0; fyo += c * d1; fzo += c * d2;
                }
                for (int j : (*D.mobPartners)[k]) {
                    const double d0 = xo - x[3 * j], d1 = yo - x[3 * j + 1], d2 = zo - x[3 * j + 2];
                    const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                    const double u = r2 * r2 * inv0016, den = u + 1.0;
                    const double invDen = 1.0 / den;
                    E += invDen;
                    const double c = 4.0 * (invDen * invDen) * r2 * inv0016;
                    const double gx = c * d0, gy = c * d1, gz = c * d2;
                    fxo += gx; fyo += gy; fzo += gz;
                    f[3 * j] -= gx; f[3 * j + 1] -= gy; f[3 * j + 2] -= gz;
                }
                f[3 * o] += fxo; f[3 * o + 1] += fyo; f[3 * o + 2] += fzo;
            }
            std::fill(g, g + n, 0.0);
            for (int o : *D.oxts) {
                g[3 * o] = -f[3 * o]; g[3 * o + 1] = -f[3 * o + 1]; g[3 * o + 2] = -f[3 * o + 2];
            }
            return E;
        };
        lbfgsfloatval_t* x = lbfgs_malloc(3 * nh); double norm = 0;
        for (int i = 0; i < nh; i++) for (int m = 0; m < 3; m++) { x[3 * i + m] = heavyX[i][m]; norm += heavyX[i][m] * heavyX[i][m]; }
        norm /= nh; norm = norm < 1 ? 1 : std::sqrt(norm);
        lbfgs_parameter_t prm; lbfgs_parameter_init(&prm); prm.max_iterations = 0; prm.linesearch = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE; prm.epsilon = 10.0 / norm; prm.xtol = 1e-7;
        lbfgsfloatval_t fx; const int status = lbfgs(3 * nh, x, &fx, soft, nullptr, &sd, &prm);
        for (int o : oxts) for (int m = 0; m < 3; m++) { heavyX[o][m] = x[3 * o + m]; X(o)[m] = x[3 * o + m]; }
        lbfgs_free(x);
        if (status == LBFGSERR_UNKNOWNERROR || !std::isfinite(fx)) fail("non-finite energy or gradient in OXT minimization");
        for (int o : oxts) for (int m = 0; m < 3; m++)
            if (!std::isfinite(heavyX[o][m])) fail("non-finite OXT coordinate");
        }
        softDone:;
    }
    // acceptors (O and N) for the histidines' H-bond test, built lazily with a conservative 3D spatial grid
    struct AccRef { int idx, c, r; };
    bool accBuilt = false, accUseGrid = false;
    std::vector<AccRef> acc;
    std::vector<int> accHead, accNext;
    double accMinX = 0, accMinY = 0, accMinZ = 0, accMaxX = 0, accMaxY = 0, accMaxZ = 0;
    double accInvCell = 1.0;
    int accNx = 0, accNy = 0, accNz = 0;
    constexpr double kHbDist = 0.35;
    constexpr double kHbDist2 = kHbDist * kHbDist;
    constexpr double kHbAngle = 50.0 * M_PI / 180.0;
    auto buildAcceptors = [&]() {
        accBuilt = true;
        acc.reserve((size_t)nh / 2);
        for (int i = 0; i < nh; i++) {
            const unsigned char ec = heavyElem[i];
            if (ec == 1 || ec == 3) {
                const Ref& f = flat[i];
                acc.push_back({i, f.c, f.r});
            }
        }
        if (acc.size() < 64) return;
        const auto& p0 = heavyX[acc[0].idx];
        accMinX = accMaxX = p0[0];
        accMinY = accMaxY = p0[1];
        accMinZ = accMaxZ = p0[2];
        for (size_t k = 1; k < acc.size(); k++) {
            const auto& p = heavyX[acc[k].idx];
            if (p[0] < accMinX) accMinX = p[0];
            if (p[0] > accMaxX) accMaxX = p[0];
            if (p[1] < accMinY) accMinY = p[1];
            if (p[1] > accMaxY) accMaxY = p[1];
            if (p[2] < accMinZ) accMinZ = p[2];
            if (p[2] > accMaxZ) accMaxZ = p[2];
        }
        const double cell = kHbDist * (1.0 + 1e-6);
        const double invCell = 1.0 / cell;
        const double dnx = std::floor((accMaxX - accMinX) * invCell) + 1.0;
        const double dny = std::floor((accMaxY - accMinY) * invCell) + 1.0;
        const double dnz = std::floor((accMaxZ - accMinZ) * invCell) + 1.0;
        if (!(dnx >= 1.0 && dny >= 1.0 && dnz >= 1.0 && dnx <= 512.0 && dny <= 512.0 && dnz <= 512.0 && dnx * dny * dnz <= 262144.0)) return;
        accNx = (int)dnx; accNy = (int)dny; accNz = (int)dnz;
        accInvCell = invCell;
        accHead.assign((size_t)accNx * (size_t)accNy * (size_t)accNz, -1);
        accNext.resize(acc.size());
        for (int k = 0; k < (int)acc.size(); k++) {
            const auto& p = heavyX[acc[k].idx];
            const int cx = std::min(accNx - 1, std::max(0, (int)std::floor((p[0] - accMinX) * invCell)));
            const int cy = std::min(accNy - 1, std::max(0, (int)std::floor((p[1] - accMinY) * invCell)));
            const int cz = std::min(accNz - 1, std::max(0, (int)std::floor((p[2] - accMinZ) * invCell)));
            const int bi = (cz * accNy + cy) * accNx + cx;
            accNext[k] = accHead[bi];
            accHead[bi] = k;
        }
        accUseGrid = true;
    };
    auto hbondFrom = [&](int d, int c, int r) {   // does a hydrogen on d, along its bonds' sum, H-bond an acceptor of another residue
        if (!accBuilt) buildAcceptors();
        const auto& xd = heavyX[d];
        double del[3] = {0, 0, 0};
        for (int e = bondOff[d]; e < bondOff[d + 1]; e++) {
            const auto& xo = heavyX[bondData[e]];
            for (int m = 0; m < 3; m++) del[m] += xd[m] - xo[m];
        }
        double n = 0;
        for (int m = 0; m < 3; m++) n += del[m] * del[m];
        n = std::sqrt(n);
        if (!(n > 0)) return false;
        double h[3], dh[3], l2 = 0;
        for (int m = 0; m < 3; m++) {
            h[m] = xd[m] + 0.1 * del[m] / n;
            dh[m] = h[m] - xd[m];
            l2 += dh[m] * dh[m];
        }
        if (!(l2 > 0)) return false;
        auto checkAcc = [&](const AccRef& ar) -> bool {
            if (ar.c == c && ar.r == r) return false;
            const auto& xa = heavyX[ar.idx];
            double l1 = 0, l3 = 0, dt = 0;
            for (int m = 0; m < 3; m++) {
                const double da = xd[m] - xa[m];
                const double ha = xa[m] - h[m];
                l1 += da * da;
                l3 += ha * ha;
                dt += dh[m] * ha;
            }
            if (l1 > kHbDist2 || !(l3 > 0)) return false;
            return std::acos(std::max(-1.0, std::min(1.0, dt / std::sqrt(l2 * l3)))) < kHbAngle;
        };
        if (accUseGrid) {
            const double pad = kHbDist + 1e-9 * (1.0 + std::max({std::abs(xd[0]), std::abs(xd[1]), std::abs(xd[2])}));
            if (xd[0] < accMinX - pad || xd[0] > accMaxX + pad ||
                xd[1] < accMinY - pad || xd[1] > accMaxY + pad ||
                xd[2] < accMinZ - pad || xd[2] > accMaxZ + pad) return false;
            auto clampCell = [](double v, int lim) -> int {
                const double f = std::floor(v);
                if (!(f > 0.0)) return 0;
                if (f >= (double)lim) return lim;
                return (int)f;
            };
            const int cx0 = clampCell((xd[0] - pad - accMinX) * accInvCell, accNx - 1);
            const int cx1 = clampCell((xd[0] + pad - accMinX) * accInvCell, accNx - 1);
            const int cy0 = clampCell((xd[1] - pad - accMinY) * accInvCell, accNy - 1);
            const int cy1 = clampCell((xd[1] + pad - accMinY) * accInvCell, accNy - 1);
            const int cz0 = clampCell((xd[2] - pad - accMinZ) * accInvCell, accNz - 1);
            const int cz1 = clampCell((xd[2] + pad - accMinZ) * accInvCell, accNz - 1);
            for (int cz = cz0; cz <= cz1; cz++) {
                for (int cy = cy0; cy <= cy1; cy++) {
                    const int rowOff = (cz * accNy + cy) * accNx;
                    for (int cx = cx0; cx <= cx1; cx++) {
                        for (int k = accHead[rowOff + cx]; k >= 0; k = accNext[k]) {
                            if (checkAcc(acc[k])) return true;
                        }
                    }
                }
            }
            return false;
        }
        for (const AccRef& ar : acc) if (checkAcc(ar)) return true;
        return false;
    };
    // variants and hydrogens: the new structure, each hydrogen after its parent, started as Modeller starts it
    std::mt19937 rng(seed); std::uniform_real_distribution<double> U(0.0, 1.0);
    Structure out; out.chains.resize(s.chains.size());
    std::vector<std::pair<int, int>> hParent;                 // (new flat index of a hydrogen, new flat index of its parent)
    std::vector<char> mobile;
    std::vector<std::array<double, 3>> pos;
    std::vector<unsigned char> elemKind;
    std::vector<int> oldOf;
    const size_t estAtoms = totalAtoms * 2;
    hParent.reserve(totalAtoms);
    mobile.reserve(estAtoms);
    pos.reserve(estAtoms);
    elemKind.reserve(estAtoms);
    oldOf.reserve(estAtoms);
    for (int c = 0; c < (int)s.chains.size(); c++) {
        const int nResC = (int)s.chains[c].size();
        out.chains[c].reserve((size_t)nResC);
        for (int r = 0; r < nResC; r++) {
            Residue& R = s.chains[c][r];
            const bool nTerm = r == 0, cTerm = r + 1 == nResC;
            std::string_view variant;
            if (R.name == "CYS") {
                const int k = find(c, r, kSgId);
                if (k < 0) fail("residue " + R.name + " " + R.id + " has no SG");
                if (inSS[k]) variant = "CYX";
            }
            if (R.name == "HIS") {
                const int nd1 = find(c, r, kNd1Id), ne2 = find(c, r, kNe2Id);
                if (nd1 < 0 || ne2 < 0) fail("HIS " + R.id + " without ND1 and NE2");
                const bool b1 = hbondFrom(nd1, c, r), b2 = !b1 && hbondFrom(ne2, c, r);
                variant = (b2 && !b1) ? "HIE" : "HID";
                info.histidines.emplace_back(variant);
            }
            const int baseOld = resAtomOff[resOf[c][r]];
            Residue N;
            N.name = std::move(R.name);
            N.chain = std::move(R.chain);
            N.id = std::move(R.id);
            N.atoms.reserve(R.atoms.size() + 16);
            for (int a = 0; a < (int)R.atoms.size(); a++) {
                const int old = baseOld + a;
                const unsigned char ec = heavyElem[old];
                const double bf = R.atoms[a].bfactor;
                const int me = (int)pos.size();
                const int meLocal = (int)N.atoms.size();
                N.atoms.push_back(std::move(R.atoms[a]));
                const auto& xold = heavyX[old];
                pos.push_back(xold);
                mobile.push_back(0);
                elemKind.push_back(ec);
                oldOf.push_back(old);
                const auto& hDefs = hydrogensOn(N.name, N.atoms[meLocal].name);
                for (const HydrogenDef* hp : hDefs) {
                    const HydrogenDef& h = *hp;
                    const bool anyVar = h.variants.size() == 1 && h.variants[0] == '-';
                    const bool inVariant = !anyVar && cleanup_detail::hasCsvToken(h.variants, variant);
                    const bool keep = ((variant.empty() || anyVar) && 7.0 <= h.maxph) || inVariant;
                    if (!keep) continue;
                    const bool termOk = h.terminal == "-" || (nTerm && h.terminal.find('N') != std::string::npos) || (cTerm && h.terminal.find('C') != std::string::npos) ||
                                        (!nTerm && !cTerm && h.terminal.find('-') != std::string::npos);
                    if (!termOk) continue;
                    double d[3] = {0, 0, 0}, n = 0;
                    if (bondOff[old] != bondOff[old + 1]) {
                        for (int e = bondOff[old]; e < bondOff[old + 1]; e++) {
                            const auto& xo = heavyX[bondData[e]];
                            for (int m = 0; m < 3; m++) d[m] += xold[m] - xo[m];
                        }
                    } else {
                        for (int m = 0; m < 3; m++) d[m] = U(rng);
                    }
                    for (int m = 0; m < 3; m++) n += d[m] * d[m];
                    n = std::sqrt(n);
                    // If the bonds cancel, the usual three random offsets supply the direction.
                    if (n > 0 && std::isfinite(n)) for (int m = 0; m < 3; m++) d[m] *= 0.1 / n;
                    for (int m = 0; m < 3; m++) d[m] += 0.05 * U(rng);
                    n = 0; for (int m = 0; m < 3; m++) n += d[m] * d[m]; n = std::sqrt(n);
                    if (!(n > 0 && std::isfinite(n))) {
                        if (n != 0) fail("non-finite hydrogen direction");
                        d[0] = 1; d[1] = d[2] = 0; n = 1;
                    }
                    Atom H; H.name = h.name; H.element = "H"; H.bfactor = bf;
                    for (int m = 0; m < 3; m++) H.x[m] = xold[m] + d[m] * 0.1 / n;
                    N.atoms.push_back(H);
                    hParent.push_back({(int)pos.size(), me});
                    pos.push_back({H.x[0], H.x[1], H.x[2]});
                    mobile.push_back(1);
                    elemKind.push_back(2);
                    oldOf.push_back(-1);
                    info.hydrogens++;
                }
            }
            out.chains[c].push_back(std::move(N));
        }
    }
    // Modeller's hydrogen force field and 50 iterations of L-BFGS on the hydrogens
    const int na = (int)pos.size();
    std::vector<int> oDeg(na, 0), oNb0(na, -1), oNb1(na, -1);
    auto addONb = [&](int u, int v) {
        if (elemKind[u] != 1) return;
        const int d = oDeg[u]++;
        if (d == 0) oNb0[u] = v;
        else if (d == 1) oNb1[u] = v;
    };
    {
        std::vector<int> newOf(nh, -1);
        for (int i = 0; i < na; i++) if (oldOf[i] >= 0) newOf[oldOf[i]] = i;
        for (int i = 0; i < nh; i++) {
            const int u = newOf[i];
            if (elemKind[u] != 1) continue;
            for (int e = bondOff[i]; e < bondOff[i + 1]; e++) addONb(u, newOf[bondData[e]]);
        }
        for (auto [h, p] : hParent) addONb(p, h);
    }
    std::vector<std::array<int, 3>> angles;   // X-O-H, an oxygen with two bonded atoms one of them a hydrogen (within its residue)
    for (int i = 0; i < na; i++) {
        if (elemKind[i] == 1 && oDeg[i] == 2 && (elemKind[oNb0[i]] == 2 || elemKind[oNb1[i]] == 2))
            angles.push_back({oNb0[i], i, oNb1[i]});
    }
    // (on the GPU: every pair with a hydrogen, the 1/r^4 term cut at 1 nm, as Modeller's CutoffNonPeriodic force is)
    std::vector<Bond> hb; for (auto [h, p] : hParent) hb.push_back({h, p, 0.1, 1e5});
    std::vector<Angle> ha; for (auto& a : angles) ha.push_back({a[0], a[1], a[2], 1.894, 460.24});
    {
        std::vector<double> x(3 * na); double norm = 0;
        for (int i = 0; i < na; i++) for (int m = 0; m < 3; m++) { x[3 * i + m] = pos[i][m]; norm += pos[i][m] * pos[i][m]; }
        norm /= na; norm = norm < 1 ? 1 : std::sqrt(norm);
        if (!std::isfinite(norm)) fail("non-finite position norm before hydrogen minimization");
        DeviceHydrogens G; G.setup(mobile, hb, ha, x);
        DeviceLbfgs lb(G); int evals = 0; const int status = lb.run(1.0 / norm, 50, evals);   // (the fixed atoms' gradient zero: they do not move)
        G.getX(x.data());
        if (status == LBFGSERR_UNKNOWNERROR) fail("non-finite energy or gradient in hydrogen minimization");
        for (double v : x) if (!std::isfinite(v)) fail("non-finite coordinate after hydrogen minimization");
        int k = 0; for (auto& ch : out.chains) for (auto& R : ch) for (auto& a : R.atoms) { if (mobile[k]) for (int m = 0; m < 3; m++) a.x[m] = x[3 * k + m]; k++; }
    }
    // the PDB text round trip: 0.001 A
    for (auto& ch : out.chains) for (auto& R : ch) for (auto& a : R.atoms) for (int m = 0; m < 3; m++) a.x[m] = std::round(a.x[m] * 1e4) / 1e4;
    return out;
}

}  // namespace omm_relax
