// Standalone offline concurrency regression test for cpp/relax ({relax,cleanup,violations}.h).
// Exercises the exact concurrent relaxProtein() / tables() / nameId() / heavyBonds() / hydrogensOn() /
// violationTables() paths hit by multi-lane servers (`cf-af2 --multi ... --relax`).
//
// Build & run from repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -Irelax/test_cpu -Irelax relax/relax_thread_safety_test.cpp relax/lbfgs/lbfgs.cpp -o relax_thread_safety_test && ./relax_thread_safety_test
#ifndef RELAX_NONFINITE_TEST
#define RELAX_NONFINITE_TEST
#endif
#include "pipeline.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace omm_relax;

namespace {

struct Site { const char* name; double x, y, z; };

Residue makeRes(char chain, int number, const char* name, std::initializer_list<Site> sites) {
    const int id = 10 * (chain - 'A') + number;
    Residue r{name, std::string(1, chain), std::to_string(id) + " ", {}};
    for (const auto& s : sites) {
        r.atoms.push_back({s.name, std::string(1, s.name[0]), {s.x / 10.0, s.y / 10.0, s.z / 10.0},
                           std::string(s.name) == "CA" ? 50.0 + id : 7.25});
    }
    return r;
}

Structure makePeptide() {
    Structure s;
    s.chains.push_back({
        makeRes('A', 1, "GLY", {{"N", -.525, 1.363, 0}, {"CA", 0, 0, 0}, {"C", 1.525, 0, 0}, {"O", 2.155, .810, -.680}}),
        makeRes('A', 2, "PRO", {{"N", 2.125, -.919, .771}, {"CA", 3.579, -1.032, .838}, {"C", 4.162, -1.456, -.507},
                                {"O", 3.598, -2.303, -1.199}, {"CB", 3.820, -2.107, 1.900}, {"CG", 2.403, -2.329, 2.280},
                                {"CD", 1.299, -1.340, 1.915}}),
        makeRes('A', 3, "ALA", {{"N", 5.293, -.865, -.878}, {"CA", 5.959, -1.202, -2.133}, {"C", 7.261, -1.956, -1.881},
                                {"O", 8.008, -1.632, -.958}, {"CB", 6.228, .061, -2.953}}),
        makeRes('A', 4, "SER", {{"N", 7.534, -2.963, -2.704}, {"CA", 8.760, -3.746, -2.578}, {"C", 9.711, -3.470, -3.737},
                                {"O", 9.285, -3.338, -4.885}, {"CB", 8.436, -5.240, -2.502}, {"OG", 9.622, -6.012, -2.379}}),
        makeRes('A', 5, "HIS", {{"N", 11.003, -3.383, -3.439}, {"CA", 12.013, -3.143, -4.465}, {"C", 12.873, -4.382, -4.692},
                                {"O", 13.239, -5.078, -3.745}, {"CB", 12.893, -1.951, -4.084}, {"CG", 13.953, -1.654, -5.102},
                                {"ND1", 13.826, -.817, -6.171}, {"CE1", 15.007, -.820, -6.852}, {"NE2", 15.865, -1.659, -6.204},
                                {"CD2", 15.213, -2.175, -5.123}}),
        makeRes('A', 6, "GLY", {{"N", 13.197, -4.659, -5.951}, {"CA", 14.034, -5.806, -6.294},
                                {"C", 15.409, -5.360, -6.781}, {"O", 15.529, -4.380, -7.517}}),
    });
    return readPdb(writePdb(s));
}

}  // namespace

int main() {
    constexpr int kThreads = 8;
    const Structure input = makePeptide();

    // Phase 1: cold-start simultaneous initialization of tables(), violationTables(),
    // hydrogensOn(), heavyBonds(), nameId(), and tableClsId().
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::exception_ptr> errs(kThreads);
    std::vector<size_t> varCounts(kThreads, 0), hydCounts(kThreads, 0), impCounts(kThreads, 0);
    std::vector<size_t> violNames(kThreads, 0), alaHyds(kThreads, 0);
    std::vector<std::vector<int>> customNameIds(kThreads), customClsIds(kThreads);

    static const char* kVars[] = {
        "ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU", "GLY", "HID",
        "HIE", "HIP", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
        "TRP", "TYR", "VAL"
    };
    static const char kStates[] = {'N', 'M', 'C'};

    {
        std::vector<std::thread> ts;
        ts.reserve(kThreads);
        for (int tid = 0; tid < kThreads; ++tid) {
            ts.emplace_back([&, tid] {
                try {
                    ready.fetch_add(1, std::memory_order_acq_rel);
                    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();

                    const Tables& T = tables();
                    const ViolationTables& V = violationTables();
                    varCounts[tid] = T.var.size();
                    hydCounts[tid] = T.hydrogens.size();
                    impCounts[tid] = T.impropers.size();
                    violNames[tid] = V.names.size();
                    alaHyds[tid] = hydrogensOn("ALA", "N").size();

                    // Interleave heavyBonds() queries across every (variant, state) pair.
                    const size_t nVars = sizeof(kVars) / sizeof(kVars[0]);
                    for (size_t k = 0; k < nVars * 3; ++k) {
                        const size_t idx = (k + (size_t)tid * 7) % (nVars * 3);
                        const std::string var(kVars[idx / 3]);
                        const auto& hb = heavyBonds(var, kStates[idx % 3]);
                        if (hb.empty()) fail("empty heavyBonds");
                    }

                    // Stress concurrent insertions and rehashes in nameId() and tableClsId().
                    customNameIds[tid].resize(128);
                    customClsIds[tid].resize(128);
                    for (int k = 0; k < 128; ++k) {
                        const std::string nm = "X_TS_" + std::to_string(tid) + "_" + std::to_string(k);
                        const std::string cl = "C_TS_" + std::to_string(tid) + "_" + std::to_string(k);
                        customNameIds[tid][k] = nameId(nm);
                        customClsIds[tid][k] = tableClsId(cl);
                    }
                    // Also race on shared keys across threads.
                    for (int k = 0; k < 64; ++k) {
                        const std::string shared = "X_SHARED_" + std::to_string(k);
                        (void)nameId(shared);
                        (void)tableClsId(shared);
                    }
                } catch (...) {
                    errs[tid] = std::current_exception();
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < kThreads) std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto& t : ts) t.join();
    }

    for (int tid = 0; tid < kThreads; ++tid) {
        if (errs[tid]) std::rethrow_exception(errs[tid]);
    }

    // Verify all tables have consistent, uncorrupted counts across every thread.
    const Tables& refT = tables();
    const ViolationTables& refV = violationTables();
    assert(refT.var.size() > 0 && refT.hydrogens.size() > 0 && refT.impropers.size() > 0);
    assert(refT.var.at("ALA M").atoms.size() == 10);
    for (int tid = 0; tid < kThreads; ++tid) {
        assert(varCounts[tid] == refT.var.size());
        assert(hydCounts[tid] == refT.hydrogens.size());
        assert(impCounts[tid] == refT.impropers.size());
        assert(violNames[tid] == refV.names.size());
        assert(alaHyds[tid] == hydrogensOn("ALA", "N").size());
        assert(alaHyds[tid] > 0);
    }
    // Verify no duplicate entries were appended into tables().hydrogens by racy tables() init.
    {
        std::unordered_set<std::string> seenHyd;
        for (const auto& h : refT.hydrogens) {
            const std::string key = h.res + "|" + h.name + "|" + h.parent + "|" + h.variants + "|" + h.terminal;
            assert(seenHyd.insert(key).second && "duplicate HydrogenDef from racy tables() init");
        }
    }
    // Verify every thread's custom nameId / tableClsId is unique and stable on re-lookup.
    {
        std::unordered_set<int> seenNames, seenCls;
        for (int tid = 0; tid < kThreads; ++tid) {
            for (int k = 0; k < 128; ++k) {
                const std::string nm = "X_TS_" + std::to_string(tid) + "_" + std::to_string(k);
                const std::string cl = "C_TS_" + std::to_string(tid) + "_" + std::to_string(k);
                assert(nameId(nm) == customNameIds[tid][k]);
                assert(tableClsId(cl) == customClsIds[tid][k]);
                assert(seenNames.insert(customNameIds[tid][k]).second);
                assert(seenCls.insert(customClsIds[tid][k]).second);
            }
        }
    }

    // Phase 2: concurrent end-to-end relaxProtein() matching `cf-af2 --multi --relax`.
    RelaxOptions opt;
    opt.maxOuter = 1;
    opt.maxIterations = 10;
    opt.seed = 7;

    constexpr int kRelaxThreads = 6;
    std::vector<std::string> pdbs(kRelaxThreads);
    std::vector<double> einits(kRelaxThreads, 0.0), efinals(kRelaxThreads, 0.0);
    std::vector<std::exception_ptr> rerrs(kRelaxThreads);
    std::atomic<int> rready{0};
    std::atomic<bool> rgo{false};
    {
        std::vector<std::thread> ts;
        ts.reserve(kRelaxThreads);
        for (int tid = 0; tid < kRelaxThreads; ++tid) {
            ts.emplace_back([&, tid] {
                try {
                    rready.fetch_add(1, std::memory_order_acq_rel);
                    while (!rgo.load(std::memory_order_acquire)) std::this_thread::yield();
                    RelaxResult res = relaxProtein(input, opt);
                    pdbs[tid] = writePdb(res.relaxed);
                    einits[tid] = res.einit;
                    efinals[tid] = res.efinal;
                } catch (...) {
                    rerrs[tid] = std::current_exception();
                }
            });
        }
        while (rready.load(std::memory_order_acquire) < kRelaxThreads) std::this_thread::yield();
        rgo.store(true, std::memory_order_release);
        for (auto& t : ts) t.join();
    }
    for (int tid = 0; tid < kRelaxThreads; ++tid) {
        if (rerrs[tid]) std::rethrow_exception(rerrs[tid]);
    }
    const RelaxResult refRes = relaxProtein(input, opt);
    const std::string refPdb = writePdb(refRes.relaxed);
    for (int tid = 0; tid < kRelaxThreads; ++tid) {
        assert(pdbs[tid] == refPdb);
        assert(einits[tid] == refRes.einit);
        assert(efinals[tid] == refRes.efinal);
    }

    std::printf("relax_thread_safety_test PASS (vars=%zu hyds=%zu imps=%zu)\n",
                refT.var.size(), refT.hydrogens.size(), refT.impropers.size());
    return 0;
}
