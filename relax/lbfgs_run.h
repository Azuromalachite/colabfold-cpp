// omm's relax: liblbfgs's L-BFGS control flow (lbfgs/lbfgs.cpp: m = 6, the backtracking line search to the strong
// Wolfe conditions, ftol 1e-4, wolfe 0.9, 40 trials, steps 1e-20..1e20; convergence |g| / max(1, |x|) <= epsilon)
// over a backend's device vectors. The host keeps only this control flow and its scalars; a backend's DeviceLbfgs
// (relax_backend.h) does every vector operation on the device and hands back the sums, as Ops:
//   double start(double& xnorm, double& gnorm)   the energy at x (xp = x, d = 0, a trial of step 0), then xp = x,
//                                                gp = g and |x|, |g|; returns the energy
//   void steepest(double s)                      d = -s g
//   double trial(double step, double& dg)        x = xp + step d: the energy there, g, g.d
//   double updateTrial(int end, int bound, double& xnorm, double& gnorm, double& dginit, double& dg)
//                                                an iteration's update (s, y into slot `end`; the two-loop recursion
//                                                over `bound` pairs into d; |x|, |g|, g.d) and the next line search's
//                                                first trial at step 1, ahead of knowing whether there is one
//   void revert()                                x, g back to xp, gp (a speculative trial taken back)
//   void idle()                                  the device finished (every return leaves it idle)
// The dot products sum in a different order from liblbfgs's serial loops, and the recursion is taken through them -
// the same algorithm, rounded differently.
#pragma once
#include "lbfgs/lbfgs.h"   // (its status codes)
#include <cmath>

namespace omm_relax {

constexpr int LBFGS_M = 6;   // liblbfgs's m: the pairs the recursion keeps

template <class Ops> int lbfgsRun(Ops& o, double epsilon, int maxIterations, int& evaluations) {
    if (!std::isfinite(epsilon) || epsilon < 0.0) { o.idle(); return LBFGSERR_INVALID_EPSILON; }
    if (maxIterations < 0) { o.idle(); return LBFGSERR_INVALIDPARAMETERS; }
    const double ftol = 1e-4, wolfe = 0.9, minStep = 1e-20, maxStep = 1e20; const int maxLinesearch = 40;
    double xnorm, gnorm; double fx = o.start(xnorm, gnorm); evaluations++;
    if (!std::isfinite(fx) || !std::isfinite(xnorm) || !std::isfinite(gnorm) || xnorm < 0.0 || gnorm < 0.0) { o.idle(); return LBFGSERR_UNKNOWNERROR; }
    if (xnorm < 1.0) xnorm = 1.0;
    if (gnorm == 0.0 || gnorm / xnorm <= epsilon) { o.idle(); return LBFGS_ALREADY_MINIMIZED; }
    const double invGnorm = 1.0 / gnorm;
    if (!std::isfinite(invGnorm)) { o.idle(); return LBFGSERR_UNKNOWNERROR; }
    o.steepest(invGnorm);   // (d = -g / |g|, so g.d = -|g|)
    double dginit = -gnorm, step = 1.0, f1 = 0, dg1 = 0, dg = 0; int k = 1, end = 0; bool first = false;   // (first: the step-1 trial already run)
    for (;;) {
        // the line search (xp, gp: the current point, set by start or the update)
        if (!std::isfinite(dginit)) { if (first) o.revert(); else o.idle(); return LBFGSERR_UNKNOWNERROR; }
        if (dginit >= 0.0) { if (first) o.revert(); else o.idle(); return LBFGSERR_INCREASEGRADIENT; }
        if (first) evaluations++;
        const double finit = fx, dgtest = ftol * dginit; int count = 0, ls = 0;
        bool lastNonFinite = false;   // distinguish a search ending on non-finite trials from a finite search limit
        for (;;) {
            if (first) { fx = f1; dg = dg1; first = false; } else { fx = o.trial(step, dg); evaluations++; }
            count++;
            double width;
            lastNonFinite = !std::isfinite(fx) || !std::isfinite(dg);
            if (lastNonFinite) width = 0.5;
            else if (fx > finit + step * dgtest) width = 0.5;
            else if (dg < wolfe * dginit) width = 2.1;
            else if (dg > -wolfe * dginit) width = 0.5;
            else { ls = count; break; }
            if (step < minStep) { ls = LBFGSERR_MINIMUMSTEP; break; }
            if (step > maxStep) { ls = LBFGSERR_MAXIMUMSTEP; break; }
            if (maxLinesearch <= count) { ls = LBFGSERR_MAXIMUMLINESEARCH; break; }
            step *= width;
        }
        if (ls < 0) { o.revert(); return lastNonFinite ? LBFGSERR_UNKNOWNERROR : ls; }   // (back to the previous point)
        // the norms, and (ahead of liblbfgs's tests - taken back if one stops it) the next direction and its first trial
        const int bound = LBFGS_M <= k ? LBFGS_M : k;
        f1 = o.updateTrial(end, bound, xnorm, gnorm, dginit, dg1); first = true;
        if (!std::isfinite(xnorm) || !std::isfinite(gnorm) || xnorm < 0.0 || gnorm < 0.0) { o.revert(); return LBFGSERR_UNKNOWNERROR; }
        if (xnorm < 1.0) xnorm = 1.0;
        if (gnorm / xnorm <= epsilon) { o.revert(); return LBFGS_SUCCESS; }
        if (maxIterations != 0 && maxIterations < k + 1) { o.revert(); return LBFGSERR_MAXIMUMITERATION; }
        ++k; end = (end + 1) % LBFGS_M; step = 1.0;
    }
}

}  // namespace omm_relax
