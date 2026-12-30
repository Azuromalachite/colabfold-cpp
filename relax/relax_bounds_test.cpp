// Standalone regression test for bounds and parameter guards in relax/pipeline.h and relax/minimize.h.
// Build & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer
//       -Irelax/test_cpu relax/relax_bounds_test.cpp relax/lbfgs/lbfgs.cpp -o /tmp/relax_bounds_test
//   /tmp/relax_bounds_test
#ifndef RELAX_NONFINITE_TEST
#define RELAX_NONFINITE_TEST
#endif
#include "pipeline.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omm_relax;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++gFailed;
    }
}

void expectThrow(const char* label, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return;
    }
    std::fprintf(stderr, "FAIL (%s): expected std::runtime_error but succeeded\n", label);
    ++gFailed;
}

Atom makeAtom(const char* name, const char* elem, double x, double y, double z, double bfactor) {
    return {name, elem, {x, y, z}, bfactor};
}

}  // namespace

int main() {
    // 1. setResidueBFactors must skip empty residues (e.g. hydrogen-only residue stripped by heavyOnly).
    {
        Structure s;
        s.chains.push_back({
            {"GLY", "A", "   1 ", {makeAtom("H1", "H", 0, 0, 0, 10.0)}},
            {"GLY", "A", "   2 ", {
                makeAtom("N", "N", 0, 0, 0, 12.0),
                makeAtom("CA", "C", 0.1, 0, 0, 77.5),
                makeAtom("C", "C", 0.2, 0, 0, 34.0),
            }},
        });
        Structure h = heavyOnly(s);
        check(h.chains[0][0].atoms.empty(), "heavyOnly produces empty residue");
        h.chains[0][0].atoms.shrink_to_fit();
        setResidueBFactors(h);
        check(h.chains[0][0].atoms.empty(), "empty residue stays empty");
        for (const Atom& a : h.chains[0][1].atoms) {
            check(a.bfactor == 77.5, "populated residue B-factors match CA");
        }
        // Also test a freshly constructed empty residue (null data pointer).
        Structure sEmpty;
        sEmpty.chains.push_back({{"GLY", "A", "   1 ", {}}});
        setResidueBFactors(sEmpty);
        check(sEmpty.chains[0][0].atoms.empty(), "fresh empty residue stays empty");
    }

    // 2. applyConstraints must reject non-finite or non-positive tolerances even when S.cons is empty or non-empty.
    {
        System emptyCons;
        emptyCons.n = 2;
        emptyCons.mass = {1.0, 12.0};
        std::vector<double> x = {0, 0, 0, 0.1, 0, 0};
        for (double badTol : {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity(),
                              0.0, -1e-5}) {
            expectThrow("applyConstraints bad tol (empty cons)", [&] {
                std::vector<double> xc = x;
                applyConstraints(emptyCons, xc, badTol);
            });
        }
        System withCons = emptyCons;
        withCons.cons = {{0, 1, 0.1}};
        std::vector<double> stretched = {0, 0, 0, 0.15, 0, 0};
        expectThrow("applyConstraints +Inf tol", [&] {
            std::vector<double> xc = stretched;
            applyConstraints(withCons, xc, std::numeric_limits<double>::infinity());
        });
    }

    // 3. minimize parameter & position vector size guards.
    {
        System s;
        s.n = 2;
        s.mass = {12.0, 12.0};
        s.x = {0, 0, 0, 0.2, 0, 0};
        DeviceSystem g;
        g.setup(s, {1, 1}, s.x, 1.0);
        MinimizeStats st;

        // 3a. Negative atom count must fail rather than silently returning.
        expectThrow("minimize negative n", [&] {
            System neg = s;
            neg.n = -1;
            std::vector<double> xm = s.x;
            minimize(neg, g, xm, 1.0, 10, st);
        });

        // 3b. Position vector length mismatch (too short -> would heap-OOB in putX, or too long).
        expectThrow("minimize short x", [&] {
            std::vector<double> shortX(3, 0.0);
            minimize(s, g, shortX, 1.0, 10, st);
        });
        expectThrow("minimize long x", [&] {
            std::vector<double> longX(9, 0.0);
            minimize(s, g, longX, 1.0, 10, st);
        });

        // 3c. Invalid tolerance (NaN, +Inf, negative).
        for (double badTol : {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(),
                              -1.0}) {
            expectThrow("minimize bad tolerance", [&] {
                std::vector<double> xm = s.x;
                minimize(s, g, xm, badTol, 10, st);
            });
        }

        // 3d. Negative maxIterations.
        expectThrow("minimize negative maxIterations", [&] {
            std::vector<double> xm = s.x;
            minimize(s, g, xm, 1.0, -1, st);
        });

        // 3e. Positive controls: tolerance == 0.0 and maxIterations == 0 remain valid; n == 0 with empty x is valid.
        {
            System s1;
            s1.n = 1;
            s1.mass = {12.0};
            s1.x = {0, 0, 0};
            DeviceSystem g1;
            g1.setup(s1, {1}, s1.x, 1.0);
            std::vector<double> x1 = {1.0, 0, 0};
            MinimizeStats st1;
            minimize(s1, g1, x1, 0.0, 0, st1);
            check(st1.passes >= 1 && std::isfinite(x1[0]), "tolerance==0 and maxIterations==0 valid");

            System s0;
            s0.n = 0;
            std::vector<double> x0;
            MinimizeStats st0;
            minimize(s0, g1, x0, 0.0, 0, st0);
            check(st0.passes == 0, "n==0 with empty x succeeds cleanly");
        }
    }

    // 4. Stiffness k * 10 overflow guard in minimize.
    {
        System s;
        s.n = 2;
        s.mass = {12.0, 12.0};
        s.q = {0.0, 0.0};
        s.sig = {0.3, 0.3};
        s.eps = {0.0, 0.0};
        s.x = {0, 0, 0, 0.1, 0, 0};
        s.cons = {{0, 1, 0.1}};
        DeviceSystem g;
        g.setup(s, {0, 0}, s.x, 0.0);
        MinimizeStats st;
        int pass = 0;
        DeviceSystem::onEvaluate = [](double, double& e, double* f) {
            e = 0.0;
            for (int i = 0; i < 6; ++i) f[i] = 0.0;
        };
        CpuPositions::onReadback = [&](double* p) {
            ++pass;
            p[0] = 0.0; p[1] = 0.0; p[2] = 0.0;
            // Strictly decreasing error > 1e-4 on every pass so minimize keeps multiplying k by 10.
            const double relErr = 5e-3 / (1.0 + 0.001 * pass);
            p[3] = 0.1 * (1.0 + relErr);
            p[4] = 0.0; p[5] = 0.0;
        };
        bool threw = false;
        std::string msg;
        try {
            std::vector<double> xm = s.x;
            minimize(s, g, xm, 1e-3, 1, st, 1e-4);
        } catch (const std::runtime_error& e) {
            threw = true;
            msg = e.what();
        }
        DeviceSystem::onEvaluate = nullptr;
        CpuPositions::onReadback = nullptr;
        check(threw, "stiffness overflow in minimize must throw");
        check(msg.find("stiffness overflow") != std::string::npos,
              "stiffness overflow diagnostic must mention stiffness overflow");
    }

    if (gFailed != 0) {
        std::fprintf(stderr, "relax_bounds_test: %d check(s) failed\n", gFailed);
        return 1;
    }
    std::puts("relax_bounds_test passed");
    return 0;
}
