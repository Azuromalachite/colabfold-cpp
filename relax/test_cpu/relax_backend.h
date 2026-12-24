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
    std::vector<int> mobileIds;
    std::vector<int> cellHead, cellNext;
    void setup(const std::vector<char>& mask, const std::vector<Bond>& b, const std::vector<Angle>& a, const std::vector<double>& start) {
        mobile = mask; bonds = b; angles = a; x = start;
        mobileIds.clear();
        for (int i = 0; i < (int)mobile.size(); i++) if (mobile[i]) mobileIds.push_back(i);
    }
    double evaluate(const double* p, double* f) {
        std::fill_n(f, x.size(), 0.);
        double e = 0;
        for (const auto& b : bonds) e += spring(p, f, b.i, b.j, b.r0, b.k);
        for (const auto& a : angles) e += angleTerm(p, a.i, a.j, a.l, a.th0, a.k, f);
        const int n = (int)mobile.size();
        // 1.0 nm cutoff: use a 3D spatial cell grid (cell size 1.0 nm) when coordinates are bounded & finite,
        // falling back to exact all-pairs if coordinates are non-finite or hugely spread.
        bool useGrid = (n >= 64);
        double minx = 0, miny = 0, minz = 0, maxx = 0, maxy = 0, maxz = 0;
        if (useGrid) {
            minx = maxx = p[0]; miny = maxy = p[1]; minz = maxz = p[2];
            for (int i = 0; i < n; i++) {
                const double xi = p[3 * i], yi = p[3 * i + 1], zi = p[3 * i + 2];
                if (!std::isfinite(xi) || !std::isfinite(yi) || !std::isfinite(zi)) { useGrid = false; break; }
                if (xi < minx) minx = xi;
                if (xi > maxx) maxx = xi;
                if (yi < miny) miny = yi;
                if (yi > maxy) maxy = yi;
                if (zi < minz) minz = zi;
                if (zi > maxz) maxz = zi;
            }
        }
        int nx = 0, ny = 0, nz = 0;
        long long nCells = 0;
        if (useGrid) {
            const double spanX = maxx - minx, spanY = maxy - miny, spanZ = maxz - minz;
            if (!(spanX <= 200.0 && spanY <= 200.0 && spanZ <= 200.0)) {
                useGrid = false;
            } else {
                nx = (int)std::floor(spanX) + 1;
                ny = (int)std::floor(spanY) + 1;
                nz = (int)std::floor(spanZ) + 1;
                nCells = (long long)nx * ny * nz;
                if (nCells <= 0 || nCells > 262144) useGrid = false;
            }
        }
        if (useGrid) {
            cellHead.assign((size_t)nCells, -1);
            cellNext.resize((size_t)n);
            const int strideY = nx, strideZ = nx * ny;
            for (int i = 0; i < n; i++) {
                int cx = (int)std::floor(p[3 * i] - minx); if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
                int cy = (int)std::floor(p[3 * i + 1] - miny); if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
                int cz = (int)std::floor(p[3 * i + 2] - minz); if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;
                const int cid = cx + cy * strideY + cz * strideZ;
                cellNext[i] = cellHead[cid];
                cellHead[cid] = i;
            }
            for (int i : mobileIds) {
                const double xi = p[3 * i], yi = p[3 * i + 1], zi = p[3 * i + 2];
                int cx = (int)std::floor(xi - minx); if (cx < 0) cx = 0; else if (cx >= nx) cx = nx - 1;
                int cy = (int)std::floor(yi - miny); if (cy < 0) cy = 0; else if (cy >= ny) cy = ny - 1;
                int cz = (int)std::floor(zi - minz); if (cz < 0) cz = 0; else if (cz >= nz) cz = nz - 1;
                const int x0 = std::max(0, cx - 1), x1 = std::min(nx - 1, cx + 1);
                const int y0 = std::max(0, cy - 1), y1 = std::min(ny - 1, cy + 1);
                const int z0 = std::max(0, cz - 1), z1 = std::min(nz - 1, cz + 1);
                double fxi = 0, fyi = 0, fzi = 0;
                for (int zz = z0; zz <= z1; zz++) {
                    const int zOff = zz * strideZ;
                    for (int yy = y0; yy <= y1; yy++) {
                        const int yzOff = zOff + yy * strideY;
                        for (int xx = x0; xx <= x1; xx++) {
                            for (int j = cellHead[yzOff + xx]; j >= 0; j = cellNext[j]) {
                                if (mobile[j] && j <= i) continue;   // mobile-mobile once; mobile-fixed always
                                const double d0 = xi - p[3 * j], d1 = yi - p[3 * j + 1], d2 = zi - p[3 * j + 2];
                                const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                                if (r2 >= 1.0) continue;
                                const double ir2 = 1.0 / r2;
                                const double repulsion = 0.01 * ir2 * ir2;
                                e += repulsion;
                                const double c = 4.0 * repulsion * ir2;
                                const double v0 = c * d0, v1 = c * d1, v2 = c * d2;
                                fxi += v0; fyi += v1; fzi += v2;
                                if (mobile[j]) { f[3 * j] -= v0; f[3 * j + 1] -= v1; f[3 * j + 2] -= v2; }
                            }
                        }
                    }
                }
                f[3 * i] += fxi; f[3 * i + 1] += fyi; f[3 * i + 2] += fzi;
            }
        } else {
            for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
                if (!mobile[i] && !mobile[j]) continue;
                const double d0 = p[3 * i] - p[3 * j], d1 = p[3 * i + 1] - p[3 * j + 1], d2 = p[3 * i + 2] - p[3 * j + 2];
                const double r2 = d0 * d0 + d1 * d1 + d2 * d2;
                if (r2 >= 1.0) continue;
                const double ir2 = 1.0 / r2;
                const double repulsion = 0.01 * ir2 * ir2;
                e += repulsion;
                const double c = 4.0 * repulsion * ir2;
                f[3 * i] += c * d0; f[3 * i + 1] += c * d1; f[3 * i + 2] += c * d2;
                f[3 * j] -= c * d0; f[3 * j + 1] -= c * d1; f[3 * j + 2] -= c * d2;
            }
        }
        for (int i = 0; i < n; i++) if (!mobile[i]) std::fill_n(f + 3 * i, 3, 0.);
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
    std::vector<char> hit(n, 0);
    // Per-residue bounding sphere (center + max distance + max vdw radius) for exact clash pruning
    struct Sphere { float cx = 0, cy = 0, cz = 0, r = 0; int count = 0; int atoms[14]; };
    std::vector<Sphere> sp(n);
    for (int i = 0; i < n; i++) {
        Sphere& s = sp[i];
        float sx = 0, sy = 0, sz = 0;
        for (int a = 0; a < 14; a++) {
            const float* u = &x[56 * i + 4 * a];
            if (u[3] < 0) continue;
            s.atoms[s.count++] = a;
            sx += u[0]; sy += u[1]; sz += u[2];
        }
        if (s.count == 0) continue;
        const float inv = 1.0f / s.count;
        s.cx = sx * inv; s.cy = sy * inv; s.cz = sz * inv;
        float maxR = 0;
        for (int k = 0; k < s.count; k++) {
            const float* u = &x[56 * i + 4 * s.atoms[k]];
            const float dx = u[0] - s.cx, dy = u[1] - s.cy, dz = u[2] - s.cz;
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz) + u[3];
            if (d > maxR) maxR = d;
        }
        s.r = maxR + 0.01f;   // conservative padding so no borderline clash can ever be skipped
    }
    for (int i = 0; i < n; i++) {
        if (sp[i].count == 0) continue;
        const Sphere& si = sp[i];
        for (int j = 0; j < n; j++) {
            if (!(index[i] < index[j]) || sp[j].count == 0) continue;
            const Sphere& sj = sp[j];
            const float cdx = si.cx - sj.cx, cdy = si.cy - sj.cy, cdz = si.cz - sj.cz;
            const float rsum = si.r + sj.r;
            if (cdx * cdx + cdy * cdy + cdz * cdz > rsum * rsum) continue;
            const bool adj = (index[i] + 1 == index[j]);
            bool clash = false;
            for (int ka = 0; ka < si.count && !clash; ka++) {
                const int a = si.atoms[ka];
                const float* u = &x[56 * i + 4 * a];
                for (int kb = 0; kb < sj.count; kb++) {
                    const int b = sj.atoms[kb];
                    if ((adj && a == 2 && b == 0) || (a == 5 && b == 5)) continue;
                    const float* v = &x[56 * j + 4 * b];
                    const float d0 = u[0] - v[0], d1 = u[1] - v[1], d2 = u[2] - v[2];
                    const float d2s = 1e-10f + d0 * d0 + d1 * d1 + d2 * d2;
                    const float thr = u[3] + v[3] - 1.5f;
                    if (thr > 0 && d2s <= thr * thr * 1.00001f && std::sqrt(d2s) < thr) { hit[i] = hit[j] = 1; clash = true; break; }
                }
            }
        }
    }
    return hit;
}

}  // namespace omm_relax
