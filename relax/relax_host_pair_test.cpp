// C++17, include relax/test_cpu and relax, link relax/lbfgs/lbfgs.cpp.
// Run without arguments for the regressions. For an A/B comparison, run each build with
// --bench heavy.pdb and compare stdout byte for byte. Timing goes to stderr.
#define RELAX_NONFINITE_TEST
#include <pipeline.h>
#include <chrono>
#include <fstream>
#include <iterator>

using namespace omm_relax;

static void loneParticle() {
    System s;
    s.n = 1;
    s.x = {1, 2, 3};
    // No pairs exist, so q, sig and eps are intentionally absent.
    const double x[] = {1.5, 1.75, 3.125};
    double f[3] = {};
    const auto e = energyHost(s, x, f, {1}, s.x, 8);
    if (e.nonbonded != 0 || e.restraint != 1.3125 || e.total() != e.restraint ||
        f[0] != -4 || f[1] != 2 || f[2] != -1)
        fail("incorrect single-particle restraint");
    if (energyHost(s, x, f, {0}, s.x, 8).total() != 0 || f[0] != 0 || f[1] != 0 || f[2] != 0)
        fail("unrestrained particle retained a force or energy");
}

static void pairSums() {
    // The first two atoms both have contributions before and after the last exclusion.
    System s;
    s.n = 11;
    s.sig.resize(s.n);
    s.eps.resize(s.n);
    for (int i = 0; i < s.n; ++i) {
        s.x.insert(s.x.end(), {0.25 * i, 0., 0.});
        s.q.push_back(i % 2 ? -0.5 : 1.);
    }
    s.exceptions = {{0, 2, 0, 1, 0}, {1, 3, 0, 1, 0}};
    double expected = 0;
    std::vector<double> force(s.x.size()), reference(s.x.size());
    for (int i = 0; i < s.n; ++i) for (int j = i + 1; j < s.n; ++j) {
        if ((i == 0 && j == 2) || (i == 1 && j == 3)) continue;
        const double r = 0.25 * (j - i);
        const double energy = ONE_4PI_EPS0 * s.q[i] * s.q[j] / r;
        expected += energy;
        reference[3 * i] -= energy / r;
        reference[3 * j] += energy / r;
    }
    const auto e = energyHost(s, s.x.data(), force.data(), std::vector<char>(s.n), s.x, 0);
    if (!(std::abs(e.total() - expected) < 1e-10)) fail("pair energy mismatch");
    for (size_t i = 0; i < force.size(); ++i)
        if (!(std::abs(force[i] - reference[i]) < 1e-10)) fail("pair force mismatch");
}

int main(int argc, char** argv) {
    if (argc == 1) {
        pairSums();
        loneParticle();
        std::puts("Host pair and single-particle checks passed");
        return 0;
    }
    if (argc != 3 || std::string(argv[1]) != "--bench") fail("expected --bench heavy.pdb");
    std::ifstream input(argv[2]);
    if (!input) fail("cannot open input structure");
    const auto s = readPdb(std::string(std::istreambuf_iterator<char>(input), {}));
    RelaxOptions opt;
    opt.seed = 42;
    const auto start = std::chrono::steady_clock::now();
    const auto r = relaxProtein(s, opt);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    if (!r.passes || !r.evaluations) fail("no minimization ran");
    std::fprintf(stderr, "%.6f ms\n", std::chrono::duration<double, std::milli>(elapsed).count());
    std::printf("%a %a %a %d %d %d %d\n", r.einit, r.efinal, r.rmsd, r.passes,
                r.evaluations, r.violatingResidues, r.excluded);
    for (char v : r.violations) std::putchar(v ? '1' : '0');
    std::putchar('\n');
    std::fputs(writePdb(r.relaxed).c_str(), stdout);
    return 0;
}
