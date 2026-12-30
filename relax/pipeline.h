// omm's relax: AlphaFold2's amber relax as run_alphafold.py runs it (alphafold/relax/relax.py, amber_minimize.py's
// run_pipeline): the prediction cleaned; then up to max_outer passes of a restrained minimization (heavy atoms
// restrained to the cleaned positions at 10 kcal/mol/A^2, but those of residues with a violation so far; L-BFGS at
// 2.39 kcal/mol/nm, no iteration limit), each followed by AlphaFold's violation check on the minimized heavy atoms and
// a fresh cleaning of them (place_hydrogens_every_iteration), until a pass leaves no violation. The output is the
// last pass's minimized structure, hydrogens included, every atom's B-factor its residue's CA B-factor in the
// prediction (utils.overwrite_b_factors).
#pragma once
#include "cleanup.h"
#include "minimize.h"
#include "violations.h"
#include <cmath>

namespace omm_relax {

// tolerance: the minimizer's, kJ/mol/nm - AlphaFold's 2.39 kcal/mol (every release, and its main since the 2025-09-02 unit
// fix: 2.39 kcal/mol/nm); ColabFold's fork of the relax converts it per A, 10x looser (100)
struct RelaxOptions { int maxOuter = 3; double stiffness = 10.0 /* kcal/mol/A^2 */, tolerance = 2.39 * 4.184 /* kJ/mol/nm */; int maxIterations = 0; unsigned seed = 0; };
struct RelaxResult {
    Structure relaxed;                      // hydrogens included
    double einit = 0, efinal = 0, rmsd = 0; // kcal/mol (the last pass's), A (all atoms, its start to its end)
    int passes = 0, evaluations = 0, violatingResidues = 0, excluded = 0;
    std::vector<char> violations;           // per residue, after the last pass
};

// the heavy atoms of a structure as AlphaFold's protein.from_pdb_string keeps them (hydrogens dropped; OXT kept)
inline Structure heavyOnly(const Structure& s) {
    Structure h;
    h.chains.resize(s.chains.size());
    for (size_t ci = 0; ci < s.chains.size(); ci++) {
        const auto& srcChain = s.chains[ci];
        auto& dstChain = h.chains[ci];
        dstChain.resize(srcChain.size());
        for (size_t ri = 0; ri < srcChain.size(); ri++) {
            const Residue& src = srcChain[ri];
            Residue& dst = dstChain[ri];
            dst.name = src.name;
            dst.chain = src.chain;
            dst.id = src.id;
            dst.atoms.reserve(src.atoms.size());
            for (const Atom& a : src.atoms) {
                if (a.element.size() != 1 || a.element[0] != 'H') dst.atoms.push_back(a);
            }
        }
    }
    return h;
}
inline void roundPdb(Structure& s) { for (auto& ch : s.chains) for (auto& R : ch) for (auto& a : R.atoms) for (int m = 0; m < 3; m++) a.x[m] = std::round(a.x[m] * 1e4) / 1e4; }

// cleanProtein copies the prediction's heavy atoms but drops single-residue chains.
// Read each surviving residue's own CA (or first atom) before overwriting its atoms.
inline void setResidueBFactors(Structure& s) {
    for (auto& ch : s.chains) for (auto& R : ch) {
        if (R.atoms.empty()) continue;
        size_t pick = 0;
        for (size_t k = 0; k < R.atoms.size(); k++) {
            if (R.atoms[k].name == "CA") { pick = k; break; }
        }
        const double b = R.atoms[pick].bfactor;
        for (auto& a : R.atoms) a.bfactor = b;
    }
}

inline RelaxResult relaxProtein(const Structure& prediction, const RelaxOptions& opt) {
    for (const auto& ch : prediction.chains) for (const Residue& R : ch) {
        if (R.atoms.empty()) fail("residue " + R.name + " " + R.id + " has no atoms: AlphaFold's relax takes only well-defined residues");
        for (const Atom& a : R.atoms) if (!finiteCoordinates(a)) fail("non-finite coordinate in relaxProtein: " + R.name + " " + R.id + " " + a.name);
    }
    RelaxResult out; CleanInfo ci;
    Structure clean = cleanProtein(prediction, opt.seed, ci);
    if (clean.chains.empty()) return out;   // all chains removed: no atoms to minimize or compute RMSD over
    std::vector<unsigned char> excludeMask;
    int excludeCount = 0;
    double violations = 1e30; unsigned seed = opt.seed;
    const double kR = opt.stiffness * 4.184 * 100, tol = opt.tolerance;   // kJ/mol/nm^2, kJ/mol/nm
    for (int iter = 0; violations > 0 && iter < opt.maxOuter; iter++) {
        System S = buildSystem(clean);
        std::vector<char> rs(S.n);
        for (int i = 0; i < S.n; i++) {
            const int r = S.resOf[i];
            const bool ex = r >= 0 && (size_t)r < excludeMask.size() && excludeMask[(size_t)r];
            rs[i] = S.heavy[i] && !ex;
        }
        DeviceSystem G; G.setup(S, rs, S.x, kR);
        std::vector<double> x = S.x, f(3 * S.n);
        auto evaluate = [&](const char* stage) {
            const double energy = G.evaluate(x.data(), f.data()) / 4.184;
            if (!std::isfinite(energy)) fail(std::string("non-finite energy in ") + stage + " evaluation");
            for (size_t i = 0; i < x.size(); i++) {
                if (!std::isfinite(x[i])) fail(std::string("non-finite coordinate in ") + stage + " evaluation");
                if (!std::isfinite(f[i])) fail(std::string("non-finite force in ") + stage + " evaluation");
            }
            return energy;
        };
        out.einit = evaluate("initial");
        MinimizeStats st; minimize(S, G, x, tol, opt.maxIterations, st); out.evaluations += st.evaluations;
        out.efinal = evaluate("final");
        double r2 = 0; for (int i = 0; i < 3 * S.n; i++) r2 += (x[i] - S.x[i]) * (x[i] - S.x[i]); out.rmsd = std::sqrt(r2 / S.n) * 10;
        if (!std::isfinite(out.rmsd)) fail("non-finite RMSD in relaxProtein");
        Structure minimized = std::move(clean); { int k = 0; for (auto& ch : minimized.chains) for (auto& R : ch) for (auto& a : R.atoms) { for (int m = 0; m < 3; m++) a.x[m] = x[3 * k + m]; k++; } }
        roundPdb(minimized);   // (AlphaFold reads the minimized structure back from PDB text)
        out.relaxed = std::move(minimized); out.passes = iter + 1;
        Structure prot = heavyOnly(out.relaxed);
        ViolationReport v = findViolations(prot);
        out.violations = v.perResidue; out.violatingResidues = v.residues; violations = v.fraction;
        if (v.perResidue.size() > excludeMask.size()) excludeMask.resize(v.perResidue.size(), 0);
        for (size_t r = 0; r < v.perResidue.size(); r++) {
            if (v.perResidue[r] && !excludeMask[r]) { excludeMask[r] = 1; ++excludeCount; }
        }
        out.excluded = excludeCount;
        if (violations > 0 && iter + 1 < opt.maxOuter) { CleanInfo c2; clean = cleanProtein(prot, ++seed, c2); }   // (fresh hydrogens, as AlphaFold places them every pass)
    }
    setResidueBFactors(out.relaxed);
    return out;
}

// the relaxed structure as PDB text (hydrogens included, B-factors per residue); a one-line summary into `summary` (a
// backend's library unit wraps this as relaxPdbText, which cf-af2 --relax calls)
inline std::string relaxToPdbText(const std::string& pdb, int maxOuter, int maxIterations, unsigned seed, std::string& summary) {
    RelaxOptions o; o.maxOuter = maxOuter; o.maxIterations = maxIterations; o.seed = seed;
    RelaxResult r = relaxProtein(readPdb(pdb), o);
    if (r.relaxed.chains.empty())
        fail("--relax requires at least one protein chain with at least 2 residues");
    char b[256];
    snprintf(b, sizeof b, "energy %.1f -> %.1f kcal/mol, rmsd %.3f A, %d pass%s, %d residues with violations", r.einit, r.efinal, r.rmsd, r.passes, r.passes == 1 ? "" : "es", r.violatingResidues);
    summary = b;
    return writePdb(r.relaxed);
}

}  // namespace omm_relax
