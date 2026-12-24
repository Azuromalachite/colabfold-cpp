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
#include <cmath>
#include "af2_violations.inc"

namespace omm_relax {

struct ViolationTables {
    std::map<std::string, double> vdw; double cn[4], cacn[2], cnca[2];
    std::map<std::string, std::array<std::string, 14>> names; std::map<std::string, std::array<std::array<double, 14>, 14>> lo, hi;
};
inline const ViolationTables& violationTables() {
    static ViolationTables V; static bool done = false; if (done) return V;
    std::istringstream in(AF2_VIOLATION_TABLE); std::string line, cur; int row = 0;
    while (std::getline(in, line)) {
        std::istringstream ls(line); std::string tag; if (!(ls >> tag)) continue;
        if (tag == "VDW") { std::string e; double r; ls >> e >> r; V.vdw[e] = r; }
        else if (tag == "CN") ls >> V.cn[0] >> V.cn[1] >> V.cn[2] >> V.cn[3];
        else if (tag == "CACN") ls >> V.cacn[0] >> V.cacn[1];
        else if (tag == "CNCA") ls >> V.cnca[0] >> V.cnca[1];
        else if (tag == "RES") { ls >> cur; auto& a = V.names[cur]; for (auto& n : a) { ls >> n; if (n == "-") n.clear(); } row = 0; }
        else if (tag == "LO") { for (auto& v : V.lo[cur][row]) ls >> v; }
        else if (tag == "HI") { for (auto& v : V.hi[cur][row]) ls >> v; row++; }
    }
    done = true; return V;
}

struct ViolationReport { std::vector<char> perResidue; int residues = 0; double fraction = 0; };
inline ViolationReport findViolations(const Structure& s) {
    const ViolationTables& V = violationTables();
    struct R14 { double x[14][3]; bool ex[14]; std::string name; int index; };
    std::vector<R14> rs;
    ViolationReport out;
    for (const auto& ch : s.chains) for (const Residue& R : ch) {
        out.perResidue.push_back(0);
        for (const Atom& a : R.atoms) if (!finiteCoordinates(a)) out.perResidue.back() = 1;   // includes atoms outside atom14, e.g. OXT
        R14 r{}; r.name = R.name; r.index = std::stoi(R.id);
        auto it = V.names.find(R.name); if (it == V.names.end()) fail("no atom14 names for " + R.name);
        for (int a = 0; a < 14; a++) { r.ex[a] = false; if (it->second[a].empty()) continue; const int k = R.find(it->second[a]); if (k < 0) continue; r.ex[a] = true; for (int m = 0; m < 3; m++) r.x[a][m] = R.atoms[k].x[m] * 10; }
        rs.push_back(r);
    }
    const int N = rs.size();
    auto dist = [](const double* a, const double* b, double eps) { double s = eps; for (int m = 0; m < 3; m++) s += (a[m] - b[m]) * (a[m] - b[m]); return std::sqrt(s); };
    // between residues: the peptide bond and its two angles (all_atom.between_residue_bond_loss; the CA-C-N angle's
    // tolerance is the C-N bond's standard deviation, as AlphaFold has it)
    for (int i = 0; i + 1 < N; i++) {
        const R14 &a = rs[i], &b = rs[i + 1];
        if (b.index - a.index != 1) continue;
        const bool pro = b.name == "PRO"; const double gl = pro ? V.cn[1] : V.cn[0], gs = pro ? V.cn[3] : V.cn[2];
        bool viol = false;
        const double cn = dist(a.x[2], b.x[0], 1e-6);
        if (a.ex[2] && b.ex[0] && !(std::sqrt(1e-6 + (cn - gl) * (cn - gl)) <= 12 * gs)) viol = true;
        const double cac = dist(a.x[1], a.x[2], 1e-6), nca = dist(b.x[0], b.x[1], 1e-6);
        double cca[3], cnv[3], ncav[3]; for (int m = 0; m < 3; m++) { cca[m] = (a.x[1][m] - a.x[2][m]) / cac; cnv[m] = (b.x[0][m] - a.x[2][m]) / cn; ncav[m] = (b.x[1][m] - b.x[0][m]) / nca; }
        const double c1 = cca[0] * cnv[0] + cca[1] * cnv[1] + cca[2] * cnv[2];
        if (a.ex[1] && a.ex[2] && b.ex[0] && !(std::sqrt(1e-6 + (c1 - V.cacn[0]) * (c1 - V.cacn[0])) <= 12 * V.cn[2])) viol = true;
        const double c2 = -(cnv[0] * ncav[0] + cnv[1] * ncav[1] + cnv[2] * ncav[2]);
        if (a.ex[2] && b.ex[0] && b.ex[1] && !(std::sqrt(1e-6 + (c2 - V.cnca[0]) * (c2 - V.cnca[0])) <= 12 * V.cnca[1])) viol = true;
        if (viol) out.perResidue[i] = out.perResidue[i + 1] = 1;
    }
    // between residues: clashes, every atom pair of residues i < j (by number), but the C(i)-N(i+1) bond and CYS SG-SG
    // (on the device: the backend's deviceClashes, a residue pair a thread, in float)
    auto radius = [&](const std::string& n) { return V.vdw.at(n.substr(0, 1)); };
    {
        std::vector<float> hx((size_t)N * 14 * 4); std::vector<int> hidx(N);
        for (int i = 0; i < N; i++) {
            hidx[i] = rs[i].index;
            for (int a = 0; a < 14; a++) { float* q = &hx[((size_t)i * 14 + a) * 4]; for (int m = 0; m < 3; m++) q[m] = (float)rs[i].x[a][m]; q[3] = rs[i].ex[a] ? (float)radius(V.names.at(rs[i].name)[a]) : -1.f; }
        }
        const std::vector<char> hit = deviceClashes(N, hx, hidx);
        for (int i = 0; i < N; i++) if (hit[i]) out.perResidue[i] = 1;
    }
    // within residues: every atom pair against its bounds
    for (int i = 0; i < N; i++) {
        const auto &L = V.lo.at(rs[i].name), &H = V.hi.at(rs[i].name);
        for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) {
            if (a == b || !rs[i].ex[a] || !rs[i].ex[b]) continue;
            const double d = dist(rs[i].x[a], rs[i].x[b], 1e-10);
            if (!(d >= L[a][b] && d <= H[a][b])) out.perResidue[i] = 1;
        }
    }
    for (char v : out.perResidue) out.residues += v;
    out.fraction = N ? (double)out.residues / N : 0;
    return out;
}

}  // namespace omm_relax
