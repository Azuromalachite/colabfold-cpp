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
#include <cmath>
#include <random>
#include <functional>

namespace omm_relax {

struct CleanInfo { int oxt = 0, hydrogens = 0, disulfides = 0, removedChains = 0; std::vector<std::string> histidines; };

// heavy-atom bonds of a residue in a chain position, from its template's bonds and constraints: (offset, name id) pairs
using HeavyBond = std::pair<std::pair<int, int>, std::pair<int, int>>;
inline const std::vector<HeavyBond>& heavyBonds(const std::string& var, char state) {
    static const std::map<std::string, std::vector<HeavyBond>> cache = [] {
        std::map<std::string, std::vector<HeavyBond>> m;
        const Tables& T = tables();
        for (const auto& [k, v] : T.var) {
            std::vector<HeavyBond>& out = m[k];
            for (const TermDef& t : v.terms) {
                if (t.kind != 'B' && t.kind != 'C') continue;
                if (t.at[0].second[0] == 'H' || t.at[1].second[0] == 'H') continue;
                out.push_back({{t.at[0].first, t.nid[0]}, {t.at[1].first, t.nid[1]}});
            }
        }
        return m;
    }();
    const std::string key = var + " " + state;
    auto c = cache.find(key);
    if (c == cache.end()) fail("no template " + key);
    return c->second;
}

// the hydrogen definitions on a residue's atom, in the tables' order
inline const std::vector<const HydrogenDef*>& hydrogensOn(const std::string& res, const std::string& parent) {
    static const std::map<std::string, std::vector<const HydrogenDef*>> by = [] {
        std::map<std::string, std::vector<const HydrogenDef*>> m;
        for (const HydrogenDef& h : tables().hydrogens) m[h.res + " " + h.parent].push_back(&h);
        return m;
    }();
    static const std::vector<const HydrogenDef*> none; auto it = by.find(res + " " + parent); return it == by.end() ? none : it->second;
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
    struct Ref { int c, r, a; };
    std::vector<Ref> flat; std::vector<std::vector<int>> resOf(s.chains.size()), lut;   // (chain, residue) -> flat residue; its atoms by name id
    for (int c = 0; c < (int)s.chains.size(); c++) for (int r = 0; r < (int)s.chains[c].size(); r++) {
        resOf[c].push_back(lut.size()); lut.emplace_back();
        for (int a = 0; a < (int)s.chains[c][r].atoms.size(); a++) {
            const int id = nameId(s.chains[c][r].atoms[a].name); auto& L = lut.back(); if (id >= (int)L.size()) L.resize(id + 1, -1);
            if (L[id] >= 0) fail("duplicate atom " + s.chains[c][r].atoms[a].name + " in residue " + s.chains[c][r].name + " " + s.chains[c][r].id);
            L[id] = flat.size(); flat.push_back({c, r, a});
        }
    }
    auto find = [&](int c, int r, int id) { if (r < 0 || r >= (int)s.chains[c].size()) return -1; const auto& L = lut[resOf[c][r]]; return id < (int)L.size() ? L[id] : -1; };
    auto findName = [&](int c, int r, const std::string& n) { return find(c, r, nameId(n)); };
    auto need = [&](int c, int r, const std::string& n) { const int k = findName(c, r, n); if (k < 0) fail("residue " + s.chains[c][r].name + " " + s.chains[c][r].id + " has no " + n); return k; };
    auto X = [&](int i) { const Ref& f = flat[i]; return s.chains[f.c][f.r].atoms[f.a].x; };
    std::vector<std::vector<int>> bonded(flat.size());
    for (int c = 0; c < (int)s.chains.size(); c++) for (int r = 0; r < (int)s.chains[c].size(); r++) {
        const char st = r == 0 ? 'N' : (r + 1 == (int)s.chains[c].size() ? 'C' : 'M');
        const std::string hv = heavyVariant(s.chains[c][r].name);
        for (const auto& [a, b] : heavyBonds(hv, st)) {
            const int ia = find(c, r + a.first, a.second), ib = find(c, r + b.first, b.second);
            if (ia < 0 || ib < 0) continue;
            bonded[ia].push_back(ib); bonded[ib].push_back(ia);
        }
    }
    // disulfides
    std::vector<int> sg; for (size_t i = 0; i < flat.size(); i++) { const Ref& f = flat[i]; if (s.chains[f.c][f.r].name == "CYS" && s.chains[f.c][f.r].atoms[f.a].name == "SG") sg.push_back(i); }
    std::vector<char> inSS(flat.size(), 0);
    for (auto [a, b] : disulfidePairs(sg.size(), [&](int k) { return X(sg[k]); })) { inSS[sg[a]] = inSS[sg[b]] = 1; bonded[sg[a]].push_back(sg[b]); bonded[sg[b]].push_back(sg[a]); info.disulfides++; }
    // the OXTs moved as PDBFixer's addMissingAtoms moves them: its soft force field (bonded terms from soft.xml, and
    // C / ((r / 0.2)^4 + 1), C = 1, between an OXT and every atom not within two bonds), everything else fixed, by
    // L-BFGS at OpenMM's default tolerance (10) and no iteration limit - on every coordinate, as OpenMM's does
    {
        struct OT { char kind; std::vector<int> a; double p[3]; };
        std::vector<OT> ot; std::vector<int> oxts; std::vector<std::set<int>> excl;
        for (int c = 0; c < (int)s.chains.size(); c++) {
            if (!newOxt[c]) continue;
            const int r = s.chains[c].size() - 1; auto it = T.oxtSoft.find(s.chains[c][r].name);
            if (it == T.oxtSoft.end()) fail("no soft terms for a C-terminal " + s.chains[c][r].name);
            const int o = need(c, r, "OXT"); oxts.push_back(o); std::set<int> ex{o};
            for (const TermDef& t : it->second) {
                OT q; q.kind = t.kind; for (auto& [off, n] : t.at) { const int f = findName(c, r + off, n); if (f < 0) fail("soft OXT term: no atom " + n); q.a.push_back(f); }
                for (int k = 0; k < 3; k++) q.p[k] = t.p[k];
                if (t.kind == 'B') ex.insert(q.a[0] == o ? q.a[1] : q.a[0]);
                if (t.kind == 'A') { if (q.a[0] == o) ex.insert(q.a[2]); if (q.a[2] == o) ex.insert(q.a[0]); }
                ot.push_back(q);
            }
            excl.push_back(ex);
        }
        const int nh = (int)flat.size();
        // Precompute non-excluded partner lists and reusable force buffer so soft() does zero heap allocs or std::set lookups.
        std::vector<char> isMob(nh, 0);
        for (int o : oxts) isMob[o] = 1;
        std::vector<std::vector<int>> fixedPartners(oxts.size()), mobPartners(oxts.size());
        for (size_t k = 0; k < oxts.size(); k++) {
            const int o = oxts[k];
            fixedPartners[k].reserve((size_t)nh);
            for (int j = 0; j < nh; j++) {
                if (excl[k].count(j) || (isMob[j] && j < o)) continue;   // (two OXTs: the pair once)
                if (isMob[j]) mobPartners[k].push_back(j);
                else fixedPartners[k].push_back(j);
            }
        }
        std::vector<int> touched;
        for (int o : oxts) touched.push_back(o);
        for (const OT& t : ot) for (int a : t.a) touched.push_back(a);
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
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
        if (oxts.empty()) goto softDone;
        {
        lbfgsfloatval_t* x = lbfgs_malloc(3 * nh); double norm = 0;
        for (int i = 0; i < nh; i++) for (int m = 0; m < 3; m++) { x[3 * i + m] = X(i)[m]; norm += X(i)[m] * X(i)[m]; }
        norm /= nh; norm = norm < 1 ? 1 : std::sqrt(norm);
        lbfgs_parameter_t prm; lbfgs_parameter_init(&prm); prm.max_iterations = 0; prm.linesearch = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE; prm.epsilon = 10.0 / norm; prm.xtol = 1e-7;
        lbfgsfloatval_t fx; const int status = lbfgs(3 * nh, x, &fx, soft, nullptr, &sd, &prm);
        for (int o : oxts) for (int m = 0; m < 3; m++) X(o)[m] = x[3 * o + m];
        lbfgs_free(x);
        if (status == LBFGSERR_UNKNOWNERROR || !std::isfinite(fx)) fail("non-finite energy or gradient in OXT minimization");
        for (int o : oxts) for (int m = 0; m < 3; m++)
            if (!std::isfinite(X(o)[m])) fail("non-finite OXT coordinate");
        }
        softDone:;
    }
    // acceptors (O and N) for the histidines' H-bond test
    std::vector<int> acc; for (size_t i = 0; i < flat.size(); i++) { const Ref& f = flat[i]; const std::string& e = s.chains[f.c][f.r].atoms[f.a].element; if (e == "O" || e == "N") acc.push_back(i); }
    auto hbondFrom = [&](int d, int c, int r) {   // does a hydrogen on d, along its bonds' sum, H-bond an acceptor of another residue
        double h[3], del[3] = {0, 0, 0}, n = 0;
        for (int o : bonded[d]) for (int m = 0; m < 3; m++) del[m] += X(d)[m] - X(o)[m];
        for (int m = 0; m < 3; m++) n += del[m] * del[m];
        n = std::sqrt(n);
        if (!(n > 0)) return false;
        for (int m = 0; m < 3; m++) h[m] = X(d)[m] + 0.1 * del[m] / n;
        for (int a : acc) {
            if (flat[a].c == c && flat[a].r == r) continue;
            double da[3], dh[3], ha[3], l1 = 0, l2 = 0, l3 = 0, dt = 0;
            for (int m = 0; m < 3; m++) { da[m] = X(d)[m] - X(a)[m]; dh[m] = h[m] - X(d)[m]; ha[m] = X(a)[m] - h[m]; l1 += da[m] * da[m]; l2 += dh[m] * dh[m]; l3 += ha[m] * ha[m]; }
            if (l1 > 0.35 * 0.35 || !(l2 > 0 && l3 > 0)) continue;
            for (int m = 0; m < 3; m++) dt += dh[m] * ha[m];
            if (std::acos(std::max(-1.0, std::min(1.0, dt / std::sqrt(l2 * l3)))) < 50 * M_PI / 180) return true;
        }
        return false;
    };
    // variants and hydrogens: the new structure, each hydrogen after its parent, started as Modeller starts it
    std::mt19937 rng(seed); std::uniform_real_distribution<double> U(0.0, 1.0);
    Structure out; out.chains.resize(s.chains.size());
    std::vector<std::pair<int, int>> hParent;                 // (new flat index of a hydrogen, new flat index of its parent)
    std::vector<char> mobile; std::vector<std::array<double, 3>> pos; std::vector<std::string> element; std::vector<int> oldOf;
    for (int c = 0; c < (int)s.chains.size(); c++) {
        for (int r = 0; r < (int)s.chains[c].size(); r++) {
            const Residue& R = s.chains[c][r];
            const bool nTerm = r == 0, cTerm = r + 1 == (int)s.chains[c].size();
            std::string variant = "";
            if (R.name == "CYS") { const int k = need(c, r, "SG"); if (inSS[k]) variant = "CYX"; }
            if (R.name == "HIS") {
                const int nd1 = findName(c, r, "ND1"), ne2 = findName(c, r, "NE2");
                if (nd1 < 0 || ne2 < 0) fail("HIS " + R.id + " without ND1 and NE2");
                const bool b1 = hbondFrom(nd1, c, r), b2 = !b1 && hbondFrom(ne2, c, r);
                variant = (b2 && !b1) ? "HIE" : "HID"; info.histidines.push_back(variant);
            }
            Residue N; N.name = R.name; N.chain = R.chain; N.id = R.id;
            for (int a = 0; a < (int)R.atoms.size(); a++) {
                const int old = find(c, r, nameId(R.atoms[a].name));
                N.atoms.push_back(R.atoms[a]); const int me = pos.size();
                pos.push_back({R.atoms[a].x[0], R.atoms[a].x[1], R.atoms[a].x[2]}); mobile.push_back(0); element.push_back(R.atoms[a].element); oldOf.push_back(old);
                for (const HydrogenDef* hp : hydrogensOn(R.name, R.atoms[a].name)) {
                    const HydrogenDef& h = *hp;
                    const bool inVariant = h.variants != "-" && !variant.empty() && ("," + h.variants + ",").find("," + variant + ",") != std::string::npos;
                    const bool keep = (variant.empty() && 7.0 <= h.maxph) || (h.variants == "-" && 7.0 <= h.maxph) || inVariant;
                    if (!keep) continue;
                    const bool termOk = h.terminal == "-" || (nTerm && h.terminal.find('N') != std::string::npos) || (cTerm && h.terminal.find('C') != std::string::npos) ||
                                        (!nTerm && !cTerm && h.terminal.find('-') != std::string::npos);
                    if (!termOk) continue;
                    double d[3] = {0, 0, 0}, n = 0;
                    if (!bonded[old].empty()) { for (int o : bonded[old]) for (int m = 0; m < 3; m++) d[m] += X(old)[m] - X(o)[m]; }
                    else for (int m = 0; m < 3; m++) d[m] = U(rng);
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
                    Atom H; H.name = h.name; H.element = "H"; H.bfactor = R.atoms[a].bfactor;
                    for (int m = 0; m < 3; m++) H.x[m] = X(old)[m] + d[m] * 0.1 / n;
                    N.atoms.push_back(H); hParent.push_back({(int)pos.size(), me});
                    pos.push_back({H.x[0], H.x[1], H.x[2]}); mobile.push_back(1); element.push_back("H"); oldOf.push_back(-1);
                    info.hydrogens++;
                }
            }
            out.chains[c].push_back(N);
        }
    }
    // Modeller's hydrogen force field and 50 iterations of L-BFGS on the hydrogens
    const int na = pos.size();
    std::vector<std::vector<int>> nbNew(na);
    for (size_t i = 0; i < flat.size(); i++) {}
    { std::vector<int> newOf(flat.size(), -1); for (int i = 0; i < na; i++) if (oldOf[i] >= 0) newOf[oldOf[i]] = i;
      for (size_t i = 0; i < flat.size(); i++) for (int j : bonded[i]) nbNew[newOf[i]].push_back(newOf[j]);
      for (auto [h, p] : hParent) { nbNew[h].push_back(p); nbNew[p].push_back(h); } }
    std::vector<std::array<int, 3>> angles;   // X-O-H, an oxygen with two bonded atoms one of them a hydrogen (within its residue)
    for (int i = 0; i < na; i++) if (element[i] == "O" && nbNew[i].size() == 2 && (element[nbNew[i][0]] == "H" || element[nbNew[i][1]] == "H")) angles.push_back({nbNew[i][0], i, nbNew[i][1]});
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
