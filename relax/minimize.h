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
#include <limits>

namespace omm_relax {

// the constraints made to hold, |r - d| / d < tol, by SHAKE (mass-weighted along the bonds as they are)
inline void applyConstraints(const System& S, std::vector<double>& x, double tol) {
    for (double v : x) if (!std::isfinite(v)) fail("non-finite coordinate before SHAKE");
    const std::vector<double> ref = x;
    for (int it = 0; it < 1000; it++) {
        double worst = 0;
        for (const Constraint& c : S.cons) {
            double d[3], r[3], r2 = 0, dot = 0;
            for (int m = 0; m < 3; m++) { d[m] = x[3 * c.i + m] - x[3 * c.j + m]; r[m] = ref[3 * c.i + m] - ref[3 * c.j + m]; r2 += d[m] * d[m]; }
            const double err = std::fabs(std::sqrt(r2) - c.d) / c.d;
            for (int m = 0; m < 3; m++) dot += d[m] * r[m];
            if (!std::isfinite(r2) || !std::isfinite(dot) || !std::isfinite(err) || dot == 0)
                fail("non-finite or singular constraint in SHAKE");
            worst = std::max(worst, err);
            const double wi = 1 / S.mass[c.i], wj = 1 / S.mass[c.j], g = (c.d * c.d - r2) / (2 * (wi + wj) * dot);
            for (int m = 0; m < 3; m++) {
                x[3 * c.i + m] += g * wi * r[m]; x[3 * c.j + m] -= g * wj * r[m];
                if (!std::isfinite(x[3 * c.i + m]) || !std::isfinite(x[3 * c.j + m])) fail("non-finite coordinate in SHAKE update");
            }
        }
        if (worst < tol) return;
    }
    fail("the constraints did not converge in 1000 SHAKE iterations");
}
inline double constraintError(const System& S, const double* x) {
    double worst = 0;
    for (const Constraint& c : S.cons) {
        double r2 = 0;
        for (int m = 0; m < 3; m++) {
            const double a = x[3 * c.i + m], b = x[3 * c.j + m];
            if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<double>::quiet_NaN();
            r2 += std::pow(a - b, 2);
        }
        const double err = std::fabs(std::sqrt(r2) - c.d) / c.d;
        if (!std::isfinite(err)) return std::numeric_limits<double>::quiet_NaN();
        worst = std::max(worst, err);
    }
    return worst;
}

struct MinimizeStats { int evaluations = 0, passes = 0; int status = 0; };
inline void minimize(const System& S, DeviceSystem& G, std::vector<double>& x, double tolerance, int maxIterations, MinimizeStats& st, double constraintTol = 1e-5) {
    const int n = S.n; const double workingTol = std::max(1e-4, constraintTol); double k = 100 / workingTol;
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
        const double err = constraintError(S, x.data());
        if (!std::isfinite(err)) fail("non-finite constraint error in minimize");
        if (err <= workingTol) break;
        if (err >= prev2) break;
        prev2 = prev1; prev1 = err; k *= 10;
        if (err > 100 * workingTol) G.putX(initial.data());
    }
    G.setConstraintK(0);
    if (constraintTol < workingTol) applyConstraints(S, x, constraintTol);
}

}  // namespace omm_relax
