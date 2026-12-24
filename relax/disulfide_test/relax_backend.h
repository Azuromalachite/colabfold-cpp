// CPU backend for relax_disulfide_test.cpp only. Keep it off the ports' include paths.
#pragma once
#include <array>
#include "relax.h"
#include "lbfgs/lbfgs.h"

namespace omm_relax {

struct CpuModel {
    std::vector<double> x;
    virtual ~CpuModel() = default;
    void putX(const double* p) { std::copy_n(p, x.size(), x.begin()); }
    void getX(double* p) const { std::copy(x.begin(), x.end(), p); }
    virtual double evaluate(const double* p, double* f) const = 0;
};

struct DeviceSystem : CpuModel {
    System s;
    std::vector<char> restrained;
    double k = 0;
    size_t bondCount = 0;
    void setup(const System& system, const std::vector<char>& mask, const std::vector<double>& x0, double strength) {
        s = system; x = s.x = x0; restrained = mask; k = strength; bondCount = s.bonds.size();
    }
    void setConstraintK(double spring) {
        s.bonds.resize(bondCount);
        if (spring) for (const auto& c : s.cons) s.bonds.push_back({c.i, c.j, c.d, spring});
    }
    double evaluate(const double* p, double* f) const override {
        return energyHost(s, p, f, restrained, s.x, k).total();
    }
};

struct DeviceHydrogens : CpuModel {
    std::vector<char> mobile;
    std::vector<Bond> bonds;
    std::vector<Angle> angles;
    void setup(const std::vector<char>& m, const std::vector<Bond>& b, const std::vector<Angle>& a, const std::vector<double>& p) {
        mobile = m; bonds = b; angles = a; x = p;
    }
    double evaluate(const double* p, double* f) const override {
        std::fill_n(f, x.size(), 0.);
        double e = 0;
        auto pair = [&](int i, int j, const Bond* bond) {
            double d[3], r2 = 0;
            for (int m = 0; m < 3; m++) { d[m] = p[3*i+m] - p[3*j+m]; r2 += d[m] * d[m]; }
            double scale;
            if (bond) {
                const double r = std::sqrt(r2), dr = r - bond->r0;
                e += 0.5 * bond->k * dr * dr;
                scale = -bond->k * dr / r;
            } else {
                if (r2 >= 1) return;
                const double repulsion = 0.01 / (r2 * r2);
                e += repulsion;
                scale = 4 * repulsion / r2;
            }
            for (int m = 0; m < 3; m++) { f[3*i+m] += scale * d[m]; f[3*j+m] -= scale * d[m]; }
        };
        for (const auto& b : bonds) pair(b.i, b.j, &b);
        for (const auto& a : angles) e += angleTerm(p, a.i, a.j, a.l, a.th0, a.k, f);
        for (size_t i = 0; i < mobile.size(); i++) for (size_t j = 0; j < i; j++)
            if (mobile[i] || mobile[j]) pair(i, j, nullptr);
        for (size_t i = 0; i < mobile.size(); i++) if (!mobile[i]) std::fill_n(f + 3*i, 3, 0.);
        return e;
    }
};

struct DeviceLbfgs {
    CpuModel& model;
    explicit DeviceLbfgs(CpuModel& m) : model(m) {}
    int run(double epsilon, int limit, int& evaluations) {
        struct Context { CpuModel& model; int& count; } ctx{model, evaluations};
        auto eval = [](void* data, const double* x, double* g, int n, double) {
            auto& c = *static_cast<Context*>(data);
            ++c.count;
            const double e = c.model.evaluate(x, g);
            for (int i = 0; i < n; i++) g[i] = -g[i];
            return e;
        };
        lbfgs_parameter_t prm;
        lbfgs_parameter_init(&prm);
        prm.epsilon = epsilon; prm.max_iterations = limit; prm.xtol = 1e-7;
        prm.linesearch = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE;
        double fx;
        return lbfgs(model.x.size(), model.x.data(), &fx, eval, nullptr, &ctx, &prm);
    }
};

// A single outer pass ends before clash flags could affect any coordinates.
inline std::vector<char> deviceClashes(int n, const std::vector<float>&, const std::vector<int>&) {
    return std::vector<char>(n);
}

}  // namespace omm_relax
