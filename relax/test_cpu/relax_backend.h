// Test-only backend for relax_nonfinite_test.cpp. Only that target adds test_cpu/ to its include path.
#pragma once
#ifndef RELAX_NONFINITE_TEST
#error "Use the port's relax_backend.h for production builds"
#endif
#include "../relax.h"
#include "../lbfgs/lbfgs.h"
#include <array>
#include <functional>

namespace omm_relax {

struct CpuPositions {
    std::vector<double> x;
    static inline std::function<void(double*)> onReadback;
    void putX(const double* p) { std::copy_n(p, x.size(), x.begin()); }
    void getX(double* p) const { std::copy(x.begin(), x.end(), p); if (onReadback) onReadback(p); }
};

inline double spring(const double* x, double* f, int i, int j, double length, double k) {
    double d[3], r2 = 0;
    for (int m = 0; m < 3; m++) { d[m] = x[3*i+m] - x[3*j+m]; r2 += d[m] * d[m]; }
    const double r = std::sqrt(r2), dr = r - length;
    for (int m = 0; m < 3; m++) {
        const double v = k * dr / r * d[m];
        f[3*i+m] -= v; f[3*j+m] += v;
    }
    return 0.5 * k * dr * dr;
}

struct DeviceSystem : CpuPositions {
    const System* s;
    std::vector<char> restrain;
    std::vector<double> x0;
    double kR, k = 0;
    static inline std::function<void(double, double&, double*)> onEvaluate;
    void setup(const System& system, const std::vector<char>& rs, const std::vector<double>& start, double stiffness) {
        s = &system; restrain = rs; x = x0 = start; kR = stiffness;
    }
    void setConstraintK(double stiffness) { k = stiffness; }
    double evaluate(const double* p, double* f) {
        double e = energyHost(*s, p, f, restrain, x0, kR).total();
        if (k) for (const auto& c : s->cons) e += spring(p, f, c.i, c.j, c.d, k);
        if (onEvaluate) onEvaluate(k, e, f);
        return e;
    }
};

struct DeviceHydrogens : CpuPositions {
    std::vector<char> mobile;
    std::vector<Bond> bonds;
    std::vector<Angle> angles;
    void setup(const std::vector<char>& mask, const std::vector<Bond>& b, const std::vector<Angle>& a, const std::vector<double>& start) {
        mobile = mask; bonds = b; angles = a; x = start;
    }
    double evaluate(const double* p, double* f) {
        std::fill_n(f, x.size(), 0.);
        double e = 0;
        for (const auto& b : bonds) e += spring(p, f, b.i, b.j, b.r0, b.k);
        for (const auto& a : angles) e += angleTerm(p, a.i, a.j, a.l, a.th0, a.k, f);
        const int n = mobile.size();
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
            if (!mobile[i] && !mobile[j]) continue;
            double d[3], r2 = 0;
            for (int m = 0; m < 3; m++) { d[m] = p[3*i+m] - p[3*j+m]; r2 += d[m] * d[m]; }
            if (r2 >= 1) continue;
            const double repulsion = 0.01 / (r2 * r2);
            e += repulsion;
            for (int m = 0; m < 3; m++) {
                const double v = 4 * repulsion / r2 * d[m];
                f[3*i+m] += v; f[3*j+m] -= v;
            }
        }
        for (int i = 0; i < n; i++) if (!mobile[i]) std::fill_n(f + 3*i, 3, 0.);
        return e;
    }
};

// Use the bundled serial minimizer here. The device control flow is exercised separately with scripted Ops.
struct DeviceLbfgs {
    std::vector<double>& x;
    int calls = 0;
    std::function<double(const double*, double*)> evaluate;
    template<class Model> explicit DeviceLbfgs(Model& model) : x(model.x),
        evaluate([&model](const double* p, double* f) { return model.evaluate(p, f); }) {}
    int run(double epsilon, int maxIterations, int& evaluations) {
        lbfgs_parameter_t param; lbfgs_parameter_init(&param);
        param.epsilon = epsilon; param.max_iterations = maxIterations;
        param.linesearch = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE;
        calls = 0;
        auto callback = [](void* ctx, const double* p, double* g, int n, double) {
            auto& self = *static_cast<DeviceLbfgs*>(ctx);
            ++self.calls;
            const double e = self.evaluate(p, g);
            for (int i = 0; i < n; i++) g[i] = -g[i];
            return e;
        };
        double fx;
        const int status = lbfgs(x.size(), x.data(), &fx, callback, nullptr, this, &param);
        evaluations += calls;
        return status;
    }
};

inline std::vector<char> deviceClashes(int n, const std::vector<float>& x, const std::vector<int>& index) {
    std::vector<char> hit(n);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (index[i] < index[j]) {
        for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) {
            if ((index[i]+1 == index[j] && a == 2 && b == 0) || (a == 5 && b == 5)) continue;
            const float *u = &x[56*i+4*a], *v = &x[56*j+4*b];
            if (u[3] < 0 || v[3] < 0) continue;
            float d2 = 1e-10f;
            for (int m = 0; m < 3; m++) d2 += (u[m] - v[m]) * (u[m] - v[m]);
            if (std::sqrt(d2) < u[3] + v[3] - 1.5f) hit[i] = hit[j] = 1;
        }
    }
    return hit;
}

}  // namespace omm_relax
