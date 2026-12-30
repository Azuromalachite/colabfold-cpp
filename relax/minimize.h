// omm's relax: OpenMM's LocalEnergyMinimizer as its CPU and Reference platforms run it (ReferenceMinimize.cpp, OpenMM
// 8.6), on the backend's DeviceSystem. L-BFGS (liblbfgs's, run on the device by the backend's DeviceLbfgs (lbfgs_run.h): strong-Wolfe backtracking, epsilon = tolerance over the positions' RMS, xtol
// 1e-7 as for a platform without double precision) on the energy plus each constraint as a spring k (r - d)^2 / 2,
// k = 100 / the working tolerance (max(1e-4, the integrator's 1e-5)); after each pass, if a constraint is still off by
// more than that tolerance, k ten times stiffer and again (from the start if one was off by more than 100x), until they
// hold or stop improving; then the constraints applied exactly at the integrator's tolerance (SHAKE, mass-weighted).
#pragma once
#include "relax_backend.h"   // (the backend's: README.md, "A backend")
#include "lbfgs/lbfgs.h"
#include <cmath>
#include <cstdint>
#include <limits>

namespace omm_relax {

// the constraints made to hold, |r - d| / d < tol, by SHAKE (mass-weighted along the bonds as they are)
inline void applyConstraints(const System& S, std::vector<double>& x, double tol) {
    if (S.n < 0) fail("negative atom count in SHAKE");
    if (!std::isfinite(tol) || tol <= 0.0) fail("invalid tolerance in SHAKE");
    for (double v : x) if (!std::isfinite(v)) fail("non-finite coordinate before SHAKE");
    const size_t xAtoms = x.size() / 3;
    for (const Constraint& c : S.cons) {
        if (c.i < 0 || c.j < 0 || (size_t)c.i >= (size_t)S.n || (size_t)c.j >= (size_t)S.n ||
            (size_t)c.i >= S.mass.size() || (size_t)c.j >= S.mass.size() ||
            (size_t)c.i >= xAtoms || (size_t)c.j >= xAtoms)
            fail("constraint atom index out of range in SHAKE");
        if (!std::isfinite(c.d) || c.d <= 0.0) fail("non-positive constraint distance in SHAKE");
        if (!std::isfinite(S.mass[c.i]) || S.mass[c.i] <= 0.0 || !std::isfinite(S.mass[c.j]) || S.mass[c.j] <= 0.0)
            fail("non-finite coordinate in SHAKE update");
    }
    if (S.cons.empty()) return;
    const std::vector<double> ref = x;
    double* xp = x.data();
    const double* rp = ref.data();
    const double* mp = S.mass.data();
    for (int it = 0; it < 1000; it++) {
        double worst = 0;
        for (const Constraint& c : S.cons) {
            const size_t i3 = (size_t)c.i * 3, j3 = (size_t)c.j * 3;
            double d[3], r[3], r2 = 0, dot = 0;
            for (int m = 0; m < 3; m++) { d[m] = xp[i3 + m] - xp[j3 + m]; r[m] = rp[i3 + m] - rp[j3 + m]; r2 += d[m] * d[m]; }
            const double err = std::fabs(std::sqrt(r2) - c.d) / c.d;
            for (int m = 0; m < 3; m++) dot += d[m] * r[m];
            if (!std::isfinite(r2) || !std::isfinite(dot) || !std::isfinite(err) || dot == 0)
                fail("non-finite or singular constraint in SHAKE");
            worst = std::max(worst, err);
            const double wi = 1 / mp[c.i], wj = 1 / mp[c.j], g = (c.d * c.d - r2) / (2 * (wi + wj) * dot);
            for (int m = 0; m < 3; m++) {
                xp[i3 + m] += g * wi * r[m]; xp[j3 + m] -= g * wj * r[m];
                if (!std::isfinite(xp[i3 + m]) || !std::isfinite(xp[j3 + m])) fail("non-finite coordinate in SHAKE update");
            }
        }
        if (worst < tol) return;
    }
    fail("the constraints did not converge in 1000 SHAKE iterations");
}
inline double constraintError(const System& S, const double* x, size_t xLen = (size_t)-1) {
    if (S.n < 0) return std::numeric_limits<double>::quiet_NaN();
    const size_t xAtoms = xLen == (size_t)-1 ? (size_t)S.n : xLen / 3;
    double worst = 0;
    for (const Constraint& c : S.cons) {
        if (c.i < 0 || c.j < 0 || (size_t)c.i >= (size_t)S.n || (size_t)c.j >= (size_t)S.n ||
            (size_t)c.i >= S.mass.size() || (size_t)c.j >= S.mass.size() ||
            (size_t)c.i >= xAtoms || (size_t)c.j >= xAtoms)
            return std::numeric_limits<double>::quiet_NaN();
        if (!std::isfinite(c.d) || c.d <= 0.0) return std::numeric_limits<double>::quiet_NaN();
        const size_t i3 = (size_t)c.i * 3, j3 = (size_t)c.j * 3;
        const double a0 = x[i3], b0 = x[j3];
        const double a1 = x[i3 + 1], b1 = x[j3 + 1];
        const double a2 = x[i3 + 2], b2 = x[j3 + 2];
        if (!std::isfinite(a0) || !std::isfinite(b0) ||
            !std::isfinite(a1) || !std::isfinite(b1) ||
            !std::isfinite(a2) || !std::isfinite(b2))
            return std::numeric_limits<double>::quiet_NaN();
        double r2 = 0;
        r2 += std::pow(a0 - b0, 2);
        r2 += std::pow(a1 - b1, 2);
        r2 += std::pow(a2 - b2, 2);
        const double err = std::fabs(std::sqrt(r2) - c.d) / c.d;
        if (!std::isfinite(err)) return std::numeric_limits<double>::quiet_NaN();
        worst = std::max(worst, err);
    }
    return worst;
}

struct MinimizeStats { int evaluations = 0, passes = 0; int status = 0; };
inline void minimize(const System& S, DeviceSystem& G, std::vector<double>& x, double tolerance, int maxIterations, MinimizeStats& st, double constraintTol = 1e-5) {
    const int n = S.n;
    if (n < 0) fail("negative atom count in minimize");
    if ((size_t)n > SIZE_MAX / 3 || x.size() != (size_t)n * 3)
        fail("position vector size mismatch in minimize");
    if (!std::isfinite(tolerance) || tolerance < 0.0) fail("invalid tolerance in minimize");
    if (maxIterations < 0) fail("negative maxIterations in minimize");
    if (!std::isfinite(constraintTol) || constraintTol <= 0.0) fail("invalid constraint tolerance in minimize");
    if (n == 0) return;
    const double workingTol = std::max(1e-4, constraintTol);
    double k = 100 / workingTol;
    if (!std::isfinite(k)) fail("constraint stiffness overflow in minimize");
    applyConstraints(S, x, workingTol);
    const std::vector<double> initial = x;
    double norm = 0; for (double v : x) norm += v * v; norm /= n; norm = norm < 1 ? 1 : std::sqrt(norm);
    if (!std::isfinite(norm)) fail("non-finite initial position norm in minimize");
    DeviceLbfgs lb(G);   // (the positions on the device throughout; back to the host after each pass for the constraints' test)
    G.putX(x.data());
    double prev1 = 1e10, prev2 = 1e10;
    while (true) {
        G.setConstraintK(k); st.status = lb.run(tolerance / norm, maxIterations, st.evaluations); st.passes++;
        G.getX(x.data());
        if (st.status == LBFGSERR_UNKNOWNERROR) fail("non-finite energy or gradient in minimize");
        for (double v : x) if (!std::isfinite(v)) fail("non-finite coordinate after L-BFGS in minimize");
        const double err = constraintError(S, x.data(), x.size());
        if (!std::isfinite(err)) fail("non-finite constraint error in minimize");
        if (err <= workingTol) break;
        if (err >= prev2) break;
        prev2 = prev1; prev1 = err;
        const double nextK = k * 10;
        if (!std::isfinite(nextK)) fail("constraint stiffness overflow in minimize");
        k = nextK;
        if (err > 100 * workingTol) G.putX(initial.data());
    }
    G.setConstraintK(0);
    if (constraintTol < workingTol) applyConstraints(S, x, constraintTol);
}

}  // namespace omm_relax
