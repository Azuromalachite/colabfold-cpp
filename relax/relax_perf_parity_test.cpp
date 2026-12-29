// Standalone numerical parity and edge-case test for optimized relax/ (relax.h, cleanup.h, violations.h, test_cpu/relax_backend.h).
// Build and run from the repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Irelax/test_cpu -Irelax relax/relax_perf_parity_test.cpp relax/lbfgs/lbfgs.cpp -o relax_perf_parity_test && ./relax_perf_parity_test
#define RELAX_NONFINITE_TEST
#include "pipeline.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace omm_relax;

// Reference unoptimized energyHost for side-by-side double-precision parity verification.
static Energies referenceEnergyHost(const System& S, const double* x, double* f,
                                    const std::vector<char>& restrain, const std::vector<double>& x0, double kRestraint) {
    Energies E;
    std::fill(f, f + 3 * S.n, 0.0);
    auto d3 = [&](int i, int j, double* d) { for (int m = 0; m < 3; m++) d[m] = x[3 * i + m] - x[3 * j + m]; };
    for (const Bond& b : S.bonds) {
        double d[3]; d3(b.i, b.j, d);
        const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - b.r0;
        E.bond += 0.5 * b.k * dr * dr;
        const double g = b.k * dr / r;
        for (int m = 0; m < 3; m++) { f[3 * b.i + m] -= g * d[m]; f[3 * b.j + m] += g * d[m]; }
    }
    for (const Angle& a : S.angles) {
        double u[3], v[3]; d3(a.i, a.j, u); d3(a.l, a.j, v);
        const double ru = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        const double rv = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        double c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (ru * rv);
        c = std::max(-1.0, std::min(1.0, c));
        const double th = std::acos(c), dth = th - a.th0;
        E.angle += 0.5 * a.k * dth * dth;
        const double s = std::max(1e-12, std::sqrt(1 - c * c)), g = -a.k * dth / s;
        for (int m = 0; m < 3; m++) {
            const double dci = (v[m] / (ru * rv) - c * u[m] / (ru * ru));
            const double dcl = (u[m] / (ru * rv) - c * v[m] / (rv * rv));
            f[3 * a.i + m] -= g * dci; f[3 * a.l + m] -= g * dcl; f[3 * a.j + m] += g * (dci + dcl);
        }
    }
    for (const Torsion& t : S.torsions) {
        auto cross = [](const double* a, const double* b, double* o) {
            o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
        };
        auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        double rij[3], rkj[3], rkl[3]; d3(t.i, t.j, rij); d3(t.l, t.j, rkj); d3(t.l, t.m, rkl);
        double mv[3], nv[3]; cross(rij, rkj, mv); cross(rkj, rkl, nv);
        const double m2 = dot(mv, mv), n2 = dot(nv, nv), rkjn = std::sqrt(dot(rkj, rkj));
        double c = dot(mv, nv) / std::sqrt(m2 * n2); c = std::max(-1.0, std::min(1.0, c));
        const double phi = (dot(rij, nv) < 0 ? -1.0 : 1.0) * std::acos(c);
        E.torsion += t.k * (1 + std::cos(t.per * phi - t.phase));
        const double dV = -t.k * t.per * std::sin(t.per * phi - t.phase);
        const double p_ = dot(rij, rkj) / (rkjn * rkjn), q_ = dot(rkl, rkj) / (rkjn * rkjn);
        for (int m = 0; m < 3; m++) {
            const double fi = -dV * rkjn / m2 * mv[m], fl = dV * rkjn / n2 * nv[m];
            f[3 * t.i + m] += fi; f[3 * t.m + m] += fl;
            f[3 * t.j + m] += -fi + p_ * fi - q_ * fl; f[3 * t.l + m] += -fl - p_ * fi + q_ * fl;
        }
    }
    std::set<std::pair<int, int>> ex;
    for (const Exception& e : S.exceptions) ex.insert({std::min(e.i, e.j), std::max(e.i, e.j)});
    auto pair = [&](int i, int j, double qq, double sg, double ep) {
        double d[3]; d3(i, j, d);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], ir2 = 1 / r2, ir = std::sqrt(ir2);
        const double s6 = std::pow(sg * sg * ir2, 3);
        E.nonbonded += ONE_4PI_EPS0 * qq * ir + 4 * ep * (s6 * s6 - s6);
        const double g = (ONE_4PI_EPS0 * qq * ir + 24 * ep * (2 * s6 * s6 - s6)) * ir2;
        for (int m = 0; m < 3; m++) { f[3 * i + m] += g * d[m]; f[3 * j + m] -= g * d[m]; }
    };
    for (int i = 0; i < S.n; i++)
        for (int j = i + 1; j < S.n; j++)
            if (!ex.count({i, j})) pair(i, j, S.q[i] * S.q[j], 0.5 * (S.sig[i] + S.sig[j]), std::sqrt(S.eps[i] * S.eps[j]));
    for (const Exception& e : S.exceptions) if (e.qq != 0 || e.eps != 0) pair(e.i, e.j, e.qq, e.sig, e.eps);
    for (int i = 0; i < S.n; i++) if (restrain[i]) {
        double d[3]; for (int m = 0; m < 3; m++) d[m] = x[3 * i + m] - x0[3 * i + m];
        E.restraint += 0.5 * kRestraint * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int m = 0; m < 3; m++) f[3 * i + m] -= kRestraint * d[m];
    }
    return E;
}

static std::vector<char> referenceDeviceClashes(int n, const std::vector<float>& x, const std::vector<int>& index) {
    std::vector<char> hit(n, 0);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (index[i] < index[j]) {
        for (int a = 0; a < 14; a++) for (int b = 0; b < 14; b++) {
            if ((index[i] + 1 == index[j] && a == 2 && b == 0) || (a == 5 && b == 5)) continue;
            const float *u = &x[56 * i + 4 * a], *v = &x[56 * j + 4 * b];
            if (u[3] < 0 || v[3] < 0) continue;
            float d2 = 1e-10f;
            for (int m = 0; m < 3; m++) d2 += (u[m] - v[m]) * (u[m] - v[m]);
            if (std::sqrt(d2) < u[3] + v[3] - 1.5f) hit[i] = hit[j] = 1;
        }
    }
    return hit;
}

struct Vec3 {
    double x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
static double dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 norm3(const Vec3& a) { return a * (1.0 / std::sqrt(dot3(a, a))); }
static Vec3 nerf(const Vec3& A, const Vec3& B, const Vec3& C, double r, double th, double ph) {
    Vec3 bc = norm3(C - B), n = norm3(cross3(B - A, bc)), m = cross3(n, bc);
    return C + bc * (-r * std::cos(th)) + m * (r * std::sin(th) * std::cos(ph)) + n * (r * std::sin(th) * std::sin(ph));
}
static void frameOf(const Vec3& N, const Vec3& CA, const Vec3& C, Vec3& e1, Vec3& e2, Vec3& e3) {
    e1 = norm3(C - CA); Vec3 u = N - CA; e2 = norm3(u - e1 * dot3(u, e1)); e3 = cross3(e1, e2);
}

static Structure makeTestChain(int L, char chainChar, double xOff = 0.0) {
    struct LA { std::string nm, el; Vec3 loc; };
    struct TS { std::string rn; std::vector<LA> sc; };
    auto ext = [](const char* rn, Vec3 N, Vec3 CA, Vec3 C, std::initializer_list<std::pair<const char*, Vec3>> ex) {
        Vec3 e1, e2, e3; frameOf(N, CA, C, e1, e2, e3);
        TS ts{rn, {}};
        for (auto& kv : ex) {
            Vec3 d = kv.second - CA; std::string sn(kv.first);
            ts.sc.push_back({sn, sn.substr(0, 1), {dot3(d, e1), dot3(d, e2), dot3(d, e3)}});
        }
        return ts;
    };
    const TS tpl[5] = {
        ext("GLY", {-.525, 1.363, 0}, {0, 0, 0}, {1.525, 0, 0}, {}),
        ext("ALA", {5.293, -.865, -.878}, {5.959, -1.202, -2.133}, {7.261, -1.956, -1.881}, {{"CB", {6.228, .061, -2.953}}}),
        ext("SER", {7.534, -2.963, -2.704}, {8.760, -3.746, -2.578}, {9.711, -3.470, -3.737}, {{"CB", {8.436, -5.240, -2.502}}, {"OG", {9.622, -6.012, -2.379}}}),
        ext("HIS", {11.003, -3.383, -3.439}, {12.013, -3.143, -4.465}, {12.873, -4.382, -4.692},
            {{"CB", {12.893, -1.951, -4.084}}, {"CG", {13.953, -1.654, -5.102}}, {"ND1", {13.826, -.817, -6.171}},
             {"CE1", {15.007, -.820, -6.852}}, {"NE2", {15.865, -1.659, -6.204}}, {"CD2", {15.213, -2.175, -5.123}}}),
        ext("CYS", {-.924, 3.426, -2.073}, {-.579, 2.021, -1.867}, {-1.624, 1.103, -2.490}, {{"CB", {-.429, 1.718, -.374}}, {"SG", {0, 0, 0}}}),
    };
    const double deg = M_PI / 180.0;
    Structure s; s.chains.emplace_back(); auto& ch = s.chains.back();
    Vec3 pN = {-0.525 + xOff, 1.363, 0}, pCA = {xOff, 0, 0}, pC = {1.525 + xOff, 0, 0};
    for (int i = 0; i < L; ++i) {
        Vec3 N = pN, CA = pCA, C = pC;
        if (i > 0) {
            const bool turn = (i % 25 >= 22);
            N = nerf(pN, pCA, pC, 1.329, 116.2 * deg, (turn ? 130.0 : -47.0) * deg);
            CA = nerf(pCA, pC, N, 1.458, 121.7 * deg, 180.0 * deg);
            C = nerf(pC, N, CA, 1.525, 111.2 * deg, (turn ? -80.0 : -57.0) * deg);
        }
        Vec3 O = nerf(N, CA, C, 1.231, 120.8 * deg, (i % 25 >= 22 ? -50.0 : 133.0) * deg);
        const TS& ts = tpl[(i == 0) ? 1 : (i % 5)];
        Residue R; R.name = ts.rn; R.chain = std::string(1, chainChar);
        char buf[16]; std::snprintf(buf, sizeof buf, "%4d ", i + 1); R.id = buf;
        auto push = [&](const std::string& nm, const std::string& el, Vec3 p) {
            R.atoms.push_back({nm, el, {p.x * 0.1, p.y * 0.1, p.z * 0.1}, 80.0});
        };
        push("N", "N", N); push("CA", "C", CA); push("C", "C", C); push("O", "O", O);
        Vec3 e1, e2, e3; frameOf(N, CA, C, e1, e2, e3);
        for (const auto& la : ts.sc) push(la.nm, la.el, CA + e1 * la.loc.x + e2 * la.loc.y + e3 * la.loc.z);
        ch.push_back(std::move(R));
        pN = N; pCA = CA; pC = C;
    }
    return s;
}

static void checkEnergyParity(const char* label, const System& S, const std::vector<double>& x) {
    std::vector<char> rs(S.n);
    for (int i = 0; i < S.n; ++i) rs[i] = S.heavy[i];
    std::vector<double> fRef((size_t)3 * S.n), fOpt((size_t)3 * S.n);
    const Energies eRef = referenceEnergyHost(S, x.data(), fRef.data(), rs, S.x, 4184.0);
    const Energies eOpt = energyHost(S, x.data(), fOpt.data(), rs, S.x, 4184.0);
    auto relErr = [](double a, double b) { return std::fabs(a - b) / std::max(1.0, std::fabs(b)); };
    const double eb = relErr(eOpt.bond, eRef.bond);
    const double ea = relErr(eOpt.angle, eRef.angle);
    const double et = relErr(eOpt.torsion, eRef.torsion);
    const double en = relErr(eOpt.nonbonded, eRef.nonbonded);
    const double er = relErr(eOpt.restraint, eRef.restraint);
    const double etot = relErr(eOpt.total(), eRef.total());
    double num = 0, den = 0, maxRel = 0;
    for (size_t k = 0; k < fRef.size(); ++k) {
        const double d = fOpt[k] - fRef[k];
        num += d * d; den += fRef[k] * fRef[k];
        const double r = std::fabs(d) / std::max(1.0, std::fabs(fRef[k]));
        if (r > maxRel) maxRel = r;
    }
    const double fRms = std::sqrt(num / std::max(1e-30, den));
    std::printf("  [%s] N=%d: relErr(E)=%.3e (b=%.2e a=%.2e t=%.2e nb=%.2e r=%.2e) | relRMS(f)=%.3e maxRel(f)=%.3e\n",
                label, S.n, etot, eb, ea, et, en, er, fRms, maxRel);
    assert(eb < 1e-13 && ea < 1e-13 && et < 1e-13 && en < 1e-12 && er < 1e-13 && etot < 1e-12);
    assert(fRms < 1e-11 && maxRel < 1e-10);
}

int main() {
    // Reuse the same storage and change one cache input at a time. Even a
    // same-size change must be visible to the independent scalar reference.
    {
        System s;
        s.n = 4;
        s.x = {0,0,0, 0.5,0,0, 0,0.6,0, 0,0,0.7};
        s.heavy.assign(s.n, 0);
        s.q = {0.5, -0.5, 0.25, 0.75};
        s.sig.assign(s.n, 0.3);
        s.eps.assign(s.n, 0.2);
        s.exceptions.push_back({0, 2, 0, 1, 0});
        checkEnergyParity("cache_seed", s, s.x);
        s.q[0] += 0.25;
        checkEnergyParity("cache_q", s, s.x);
        s.sig[0] += 0.05;
        checkEnergyParity("cache_sig", s, s.x);
        s.eps[0] *= 2;
        checkEnergyParity("cache_eps", s, s.x);
        s.exceptions[0].qq = 0.125;
        checkEnergyParity("cache_ex_value", s, s.x);
        s.exceptions[0].j = 3;
        checkEnergyParity("cache_ex_index", s, s.x);
    }

    // 1. Odd/even atom counts, multi-chain close-C-termini (2 interacting OXTs), OpenMP threshold (N >= 512)
    for (int L : {11, 20, 100}) {
        Structure raw = makeTestChain(L, 'A');
        if (L == 11) {
            // Place chain B close enough that both chains' C-terminal OXTs interact during soft OXT minimization.
            Structure c2 = makeTestChain(11, 'B', 3.5);
            raw.chains.push_back(c2.chains[0]);
        }
        CleanInfo ci;
        Structure clean = cleanProtein(raw, 42, ci);
        assert(ci.oxt == (int)raw.chains.size());
        // PDB round-trip parity via fast writePdb
        const std::string pdb = writePdb(clean);
        const System S = buildSystem(clean);
        const System Srt = buildSystem(readPdb(pdb));
        assert(S.n == Srt.n && S.bonds.size() == Srt.bonds.size() && S.torsions.size() == Srt.torsions.size());

        std::vector<double> xPert = S.x;
        for (size_t k = 0; k < xPert.size(); ++k) xPert[k] += 0.002 * std::sin((double)k * 0.7);
        char lbl[64]; std::snprintf(lbl, sizeof lbl, "L=%d%s", L, L == 11 ? "+2chains" : "");
        checkEnergyParity(lbl, S, xPert);

        // Unsorted + reversed-index S.exceptions path
        if (L == 20) {
            System Sshuf = S;
            std::reverse(Sshuf.exceptions.begin(), Sshuf.exceptions.end());
            for (size_t k = 0; k < Sshuf.exceptions.size(); k += 2) std::swap(Sshuf.exceptions[k].i, Sshuf.exceptions[k].j);
            checkEnergyParity("L=20_unsorted_ex", Sshuf, xPert);
        }

        // DeviceHydrogens 3D spatial grid vs brute-force all-pairs + huge-spread fallback + deviceClashes parity
        if (L == 100) {
            std::vector<char> mob(S.n);
            for (int i = 0; i < S.n; ++i) mob[i] = !S.heavy[i];
            auto checkHyd = [&](const char* tag, const std::vector<double>& coords) {
                DeviceHydrogens dh;
                dh.setup(mob, {}, {}, coords);
                std::vector<double> fGrid((size_t)3 * S.n, 0.0), fBrute((size_t)3 * S.n, 0.0);
                const double eGrid = dh.evaluate(coords.data(), fGrid.data());
                double eBrute = 0.0;
                for (int i = 0; i < S.n; ++i) for (int j = i + 1; j < S.n; ++j) {
                    if (!mob[i] && !mob[j]) continue;
                    double d[3], r2 = 0;
                    for (int m = 0; m < 3; ++m) { d[m] = coords[3 * i + m] - coords[3 * j + m]; r2 += d[m] * d[m]; }
                    if (r2 >= 1.0) continue;
                    const double rep = 0.01 / (r2 * r2);
                    eBrute += rep;
                    for (int m = 0; m < 3; ++m) { const double v = 4.0 * rep / r2 * d[m]; fBrute[3 * i + m] += v; fBrute[3 * j + m] -= v; }
                }
                for (int i = 0; i < S.n; ++i) if (!mob[i]) std::fill_n(fBrute.begin() + 3 * i, 3, 0.0);
                double fn = 0, fd = 0;
                for (size_t k = 0; k < fGrid.size(); ++k) { fn += (fGrid[k] - fBrute[k]) * (fGrid[k] - fBrute[k]); fd += fBrute[k] * fBrute[k]; }
                const double eErr = std::fabs(eGrid - eBrute) / std::max(1.0, std::fabs(eBrute));
                const double fErr = std::sqrt(fn / std::max(1e-30, fd));
                std::printf("  [DeviceHydrogens %s]: relErr(E)=%.3e relRMS(f)=%.3e\n", tag, eErr, fErr);
                assert(eErr < 1e-13 && fErr < 1e-13);
            };
            checkHyd("grid_L100", xPert);

            std::vector<double> xSpread = xPert;
            xSpread[0] += 500.0;  // > 200 nm span forces exact all-pairs fallback
            checkHyd("spread_fallback", xSpread);

            // deviceClashes bounding-sphere pruning vs exact brute force (with injected clashes & borderline pairs)
            const int N = 100;
            const ViolationTables& V = violationTables();
            Structure prot = heavyOnly(clean);
            std::vector<float> hx((size_t)N * 14 * 4, -1.f);
            std::vector<int> hidx(N);
            for (int i = 0; i < N; ++i) {
                const Residue& R = prot.chains[0][i];
                hidx[i] = i + 1;
                const auto& nm = V.names.at(R.name);
                const auto& rad = V.vdwRadius.at(R.name);
                for (int a = 0; a < 14; ++a) {
                    float* q = &hx[((size_t)i * 14 + a) * 4];
                    if (nm[a].empty()) { q[3] = -1.f; continue; }
                    const int k = R.find(nm[a]);
                    if (k < 0) { q[3] = -1.f; continue; }
                    for (int m = 0; m < 3; ++m) q[m] = (float)(R.atoms[k].x[m] * 10.0);
                    q[3] = rad[a];
                }
            }
            // Inject an explicit steric clash between residue 10 CA and residue 50 CA
            hx[(50 * 14 + 1) * 4 + 0] = hx[(10 * 14 + 1) * 4 + 0] + 0.8f;
            hx[(50 * 14 + 1) * 4 + 1] = hx[(10 * 14 + 1) * 4 + 1];
            hx[(50 * 14 + 1) * 4 + 2] = hx[(10 * 14 + 1) * 4 + 2];
            const auto hitOpt = deviceClashes(N, hx, hidx);
            const auto hitRef = referenceDeviceClashes(N, hx, hidx);
            assert(hitOpt == hitRef && hitOpt[10] == 1 && hitOpt[50] == 1);

            const ViolationReport vr = findViolations(prot);
            assert(vr.perResidue.size() == (size_t)N);

            // 0-ULP cache hit + in-place mutation invalidation + long-range disulfide exception across L1D blocks
            std::vector<char> rs(S.n);
            for (int i = 0; i < S.n; ++i) rs[i] = S.heavy[i];
            std::vector<double> f1((size_t)3 * S.n), f2((size_t)3 * S.n);
            const Energies e1 = energyHost(S, xPert.data(), f1.data(), rs, S.x, 4184.0);
            const Energies e2 = energyHost(S, xPert.data(), f2.data(), rs, S.x, 4184.0);
            assert(std::memcmp(&e1, &e2, sizeof(Energies)) == 0);
            assert(std::memcmp(f1.data(), f2.data(), f1.size() * sizeof(double)) == 0);
            System Smut = S;
            (void)energyHost(Smut, xPert.data(), f1.data(), rs, Smut.x, 4184.0);
            Smut.exceptions.push_back({7, S.n - 5, -0.15, 0.32, 0.21});
            checkEnergyParity("L=100_mutated_long_ex", Smut, xPert);
            System SmutFresh = Smut;
            const Energies eMut = energyHost(Smut, xPert.data(), f1.data(), rs, Smut.x, 4184.0);
            System Sdummy; Sdummy.n = 2; Sdummy.x = {0, 0, 0, 1, 0, 0}; Sdummy.q = {1, -1}; Sdummy.sig = {.3, .3}; Sdummy.eps = {.1, .1};
            double fdummy[6]; (void)energyHost(Sdummy, Sdummy.x.data(), fdummy, {0, 0}, Sdummy.x, 0.0);
            const Energies eFresh = energyHost(SmutFresh, xPert.data(), f2.data(), rs, SmutFresh.x, 4184.0);
            assert(std::memcmp(&eMut, &eFresh, sizeof(Energies)) == 0);
            assert(std::memcmp(f1.data(), f2.data(), f1.size() * sizeof(double)) == 0);
        }
    }
    std::printf("relax_perf_parity_test: ok\n");
    return 0;
}
