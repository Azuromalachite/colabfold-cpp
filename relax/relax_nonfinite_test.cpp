// Build and run from the repository root
//   clang++ -std=c++17 -O2 -ffp-contract=off -Werror=c++20-extensions -Irelax/test_cpu relax/relax_nonfinite_test.cpp relax/lbfgs/lbfgs.cpp -o /tmp/nonfinite
//   /tmp/nonfinite
// Compare cleaning and relaxation with the original sources using the same compiler and flags
//   base=$(mktemp -d)
//   for f in $(git ls-tree -r --name-only 8ac497b relax); do mkdir -p "$base/$(dirname "$f")"; git show "8ac497b:$f" > "$base/$f"; done
//   cp -R relax/test_cpu relax/relax_nonfinite_test.cpp "$base/relax/"
//   (cd "$base" && clang++ -std=c++17 -O2 -ffp-contract=off -Werror=c++20-extensions -Irelax/test_cpu relax/relax_nonfinite_test.cpp relax/lbfgs/lbfgs.cpp -o original && ./original --emit > original.pdb)
//   /tmp/nonfinite --compare "$base/original.pdb"
#ifndef RELAX_NONFINITE_TEST
#define RELAX_NONFINITE_TEST
#endif
#include "lbfgs_run.h"
#include "pipeline.h"
#include <fstream>
#include <iterator>
#include <sys/wait.h>
#include <unistd.h>

using namespace omm_relax;

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::exit(2); }
}

// A failure must be fail()'s std::runtime_error with the right diagnostic, never a crash, timeout, or PDB.
static void expectFailure(const char* reason, const std::function<void()>& run) {
    int fd[2];
    check(pipe(fd) == 0, "pipe");
    std::fflush(nullptr);
    const pid_t child = fork();
    check(child >= 0, "fork");
    if (child == 0) {
        close(fd[0]);
        if (dup2(fd[1], STDOUT_FILENO) < 0 || dup2(fd[1], STDERR_FILENO) < 0) _exit(3);
        close(fd[1]);
        alarm(5);
        try {
            run();
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "%s\n", e.what());
            std::fflush(nullptr);
            _exit(1);
        }
        std::fflush(nullptr);
        _exit(0);
    }
    close(fd[1]);
    std::string output;
    char buf[1024];
    ssize_t n;
    while ((n = read(fd[0], buf, sizeof buf)) > 0) output.append(buf, n);
    close(fd[0]);
    int status = 0;
    check(n == 0 && waitpid(child, &status, 0) == child, "read/waitpid");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 1 || output.find(std::string("omm relax: ") + reason) != 0 ||
        output.find('\n') != output.size() - 1 || output.find("ATOM  ") != std::string::npos) {
        std::fprintf(stderr, "child status %d, output %s\n", status, output.c_str());
        check(false, reason);
    }
}

// Script the scalars returned by the device, including the speculative step from updateTrial.
struct Ops {
    double fx = 1, xn = 1, gn = 1, trialFx = 0, slope = 0, nextX = 1, nextG = 0, dginit = -1, nextFx = 0, nextTrialFx = 0;
    bool recover = false, reverted = false, idleCalled = false, useNextTrialFx = false;
    int updates = 0;
    std::vector<double> steps;
    double start(double& x, double& g) { x = xn; g = gn; return fx; }
    void idle() { idleCalled = true; }
    void steepest(double) {}
    double trial(double step, double& dg) {
        check(steps.size() < 41, "unbounded lbfgsRun trials");
        steps.push_back(step);
        if (recover && step == .5) { dg = 0; return 0; }
        dg = slope; return (updates > 0 && useNextTrialFx) ? nextTrialFx : trialFx;
    }
    double updateTrial(int, int, double& x, double& g, double& initial, double& dg) {
        check(++updates <= 2, "unbounded lbfgsRun updates");
        x = nextX; g = nextG; initial = dginit; dg = 0;
        return nextFx;
    }
    void revert() { reverted = true; }
    int run(int limit = 0) {
        int evaluations = 0;
        return lbfgsRun(*this, 1e-5, limit, evaluations);
    }
};

static void deviceTests() {
    for (int i = 0; i < 3; i++) {
        Ops o; o.gn = 0;
        if (i == 0) o.fx = NAN;
        if (i == 1) o.xn = INFINITY;
        if (i == 2) o.gn = NAN;
        check(o.run() == LBFGSERR_UNKNOWNERROR && o.idleCalled && o.steps.empty(), "lbfgsRun start");
    }
    for (bool gradient : {false, true}) {
        Ops o;
        (gradient ? o.slope : o.trialFx) = NAN;
        Ops retry = o; retry.recover = true;
        check(o.run() == LBFGSERR_UNKNOWNERROR && o.reverted && !o.updates && o.steps.size() == 40,
              "lbfgsRun failed search");
        check(retry.run() == LBFGS_SUCCESS && retry.steps == std::vector<double>{1, .5}, "lbfgsRun finite retry");
        Ops post;
        (gradient ? post.nextG : post.nextX) = NAN;
        check(post.run() == LBFGSERR_UNKNOWNERROR && post.reverted, "lbfgsRun update norms");
    }
    Ops direction; direction.nextG = 1; direction.dginit = NAN;
    check(direction.run() == LBFGSERR_UNKNOWNERROR && direction.reverted, "lbfgsRun initial derivative");
    Ops uphillDir; uphillDir.nextG = 1; uphillDir.dginit = 1;
    check(uphillDir.run() == LBFGSERR_INCREASEGRADIENT && uphillDir.reverted, "lbfgsRun finite uphill direction");
    Ops speculative; speculative.nextG = 1; speculative.nextFx = -INFINITY; speculative.trialFx = .5;
    speculative.useNextTrialFx = true; speculative.nextTrialFx = NAN;
    check(speculative.run() == LBFGSERR_UNKNOWNERROR && speculative.reverted && speculative.updates == 1 &&
          speculative.steps.size() == 40 && speculative.steps[1] == .5, "lbfgsRun speculative trial");
    Ops transientInf; transientInf.nextG = 1; transientInf.nextFx = INFINITY; transientInf.trialFx = .5;
    check(transientInf.run() == LBFGSERR_MAXIMUMLINESEARCH && transientInf.reverted && transientInf.updates == 1 &&
          transientInf.steps.size() == 40 && transientInf.steps[1] == .5, "lbfgsRun transient inf reverts cleanly");
    Ops limit; limit.nextG = 1;
    check(limit.run(1) == LBFGSERR_MAXIMUMITERATION && limit.reverted, "finite iteration limit");
    Ops uphill; uphill.trialFx = 2;
    check(uphill.run() == LBFGSERR_MAXIMUMLINESEARCH && uphill.reverted, "finite line search limit");
}

struct Objective {
    double x[2] = {1, 0}, f0 = 1, g0 = 1, f1 = 0, g1 = 0, other = 0;
    bool recover = false;
    std::vector<double> steps;
    int run(int method = LBFGS_LINESEARCH_BACKTRACKING_STRONG_WOLFE) {
        lbfgs_parameter_t p; lbfgs_parameter_init(&p);
        p.max_iterations = 0; p.epsilon = 0; p.linesearch = method;
        auto eval = [](void* ctx, const double*, double* g, int, double step) {
            auto& obj = *static_cast<Objective*>(ctx);
            check(obj.steps.size() < 42, "unbounded libLBFGS evaluations");
            obj.steps.push_back(step);
            g[1] = 0;
            if (step == 0) { g[0] = obj.g0; return obj.f0; }
            if (obj.recover && step == .5) { g[0] = 0; return 0.; }
            g[0] = obj.g1; g[1] = obj.other; return obj.f1;
        };
        return lbfgs(2, x, nullptr, eval, nullptr, this, &p);
    }
};

static void serialTests() {
    for (int i = 0; i < 3; i++) {
        Objective o; o.g0 = 0;
        if (i == 0) o.f0 = NAN;
        if (i == 1) o.x[0] = NAN;
        if (i == 2) o.g0 = NAN;
        check(o.run() == LBFGSERR_UNKNOWNERROR && o.steps.size() == 1, "libLBFGS start");
    }
    for (bool gradient : {false, true}) {
        Objective o;
        (gradient ? o.g1 : o.f1) = NAN;
        Objective retry = o; retry.recover = true;
        check(o.run() == LBFGSERR_UNKNOWNERROR && o.x[0] == 1 && o.steps.size() == 41, "libLBFGS rollback");
        check(retry.run() == LBFGS_SUCCESS && retry.steps == std::vector<double>{0, 1, .5} && retry.x[0] == .5,
              "libLBFGS finite retry");
    }
    Objective armijo; armijo.g1 = NAN;
    check(armijo.run(LBFGS_LINESEARCH_BACKTRACKING_ARMIJO) < 0 && armijo.steps.size() == 41, "Armijo gradient");
    Objective norm; norm.other = 1e200;   // finite directional derivative, overflowing gradient norm
    check(norm.run() == LBFGSERR_UNKNOWNERROR && norm.x[0] == 1 && norm.steps.size() == 2, "libLBFGS post-step norm");
    Objective direction; direction.x[0] = 1e100; direction.g1 = .5;   // x - 1 == x, so y.s == 0 -> NaN dginit
    check(direction.run() == LBFGSERR_UNKNOWNERROR && direction.steps.size() == 2, "libLBFGS initial derivative");
}

static Atom atom(const char* name, double x, double y, double z) {
    return {name, std::string(1, name[0]), {x, y, z}, 81.25};
}

// Synthetic heavy atoms in nm. The first two residues also serve as a GLY-GLY control.
static Structure peptide(std::string middle = "GLY") {
    Structure s;
    s.chains.push_back({
        {"GLY", "A", "   1 ", {atom("N", -.135, .050, -.010), atom("CA", 0, 0, 0),
                             atom("C", .055, .143, 0), atom("O", -.017, .240, .010)}},
        {middle, "A", "   2 ", {atom("N", .187, .156, .001), atom("CA", .254, .284, .020),
                              atom("C", .402, .260, 0), atom("O", .450, .148, -.012)}}
    });
    auto& ch = s.chains.front();
    auto& r = ch.back().atoms;
    if (middle != "GLY") r.push_back(atom("CB", .210, .360, .145));
    if (middle == "CYS") r.push_back(atom("SG", .154, .270, .290));
    if (middle == "PRO") {
        r.push_back(atom("CG", .135, .250, .225)); r.push_back(atom("CD", .140, .139, .143));
    }
    if (middle == "HIS") {
        r.push_back(atom("CG", .210, .500, .150)); r.push_back(atom("ND1", .103, .580, .150));
        r.push_back(atom("CE1", .155, .700, .150)); r.push_back(atom("NE2", .287, .700, .150));
        r.push_back(atom("CD2", .320, .568, .150));
    }
    if (middle != "GLY") ch.push_back({"ALA", "A", "   3 ", {atom("N", .470, .369, .010),
        atom("CA", .614, .370, 0), atom("C", .670, .504, .020), atom("O", .600, .604, .026), atom("CB", .657, .312, -.135)}});
    return s;
}

static void secondChain(Structure& s, std::string middle, double dx, double dy, double dz) {
    s.chains.push_back(peptide(middle).chains[0]);
    for (auto& r : s.chains.back()) {
        r.chain = "B";
        for (auto& a : r.atoms) { a.x[0] += dx; a.x[1] = dy - a.x[1]; a.x[2] = dz - a.x[2]; }
    }
}

static std::string pdb(const Structure& s) {
    check(!s.chains.empty(), "empty structure");
    for (const auto& ch : s.chains) for (const auto& r : ch) for (const auto& a : r.atoms)
        for (double v : a.x) check(std::isfinite(v), "non-finite output coordinate");
    return writePdb(s);
}

static std::string ordinary() {
    std::string bytes;
    auto run = [&](const char* name, const Structure& s, const std::string& variant, bool retry = false) {
        RelaxOptions opt; opt.seed = 17;
        if (retry) opt.maxIterations = 1;
        CleanInfo info;
        const Structure clean = cleanProtein(s, opt.seed, info);
        check(info.oxt == (int)s.chains.size() && info.hydrogens > 0, "ordinary cleaning");
        check(variantOf(clean.chains[0][1]) == variant, name);
        if (variant == "CYX") check(info.disulfides == 1 && variantOf(clean.chains[1][1]) == "CYX", "paired CYX");
        const auto result = relaxProtein(s, opt);
        check(result.passes >= (retry ? 2 : 1) && result.evaluations > 0, name);
        check(std::isfinite(result.einit) && std::isfinite(result.efinal) && std::isfinite(result.rmsd), name);
        std::fprintf(stderr, "%s: %d pass(es), %d evaluations\n", name, result.passes, result.evaluations);
        bytes += pdb(clean);
        bytes += pdb(result.relaxed);
    };
    run("GLY-PRO-ALA", peptide("PRO"), "PRO");
    run("HID", peptide("HIS"), "HID");
    Structure hie = peptide("HIS");
    secondChain(hie, "GLY", .465, 1.160, .160);  // an acceptor along NE2-H
    run("HIE", hie, "HIE");
    Structure ss = peptide("CYS");
    secondChain(ss, "CYS", 0, .540, .783);       // 0.203 nm between SG atoms
    run("CYX", ss, "CYX");
    Structure multi = peptide();
    secondChain(multi, "GLY", 0, 1.030, .250);
    run("multi-chain", multi, "GLY");
    Structure stretched = peptide();
    for (auto& a : stretched.chains[0][1].atoms) a.x[0] += .110;
    run("stretched C-N", stretched, "GLY", true);
    return bytes;
}

static void symmetricGly() {
    Structure s = peptide();
    auto& a = s.chains[0][0].atoms;
    // Exactly opposite CA bonds before the PDB round trip, using binary fractions.
    a[0] = atom("N", -.09375, -.109375, 0);
    a[1] = atom("CA", -.015625, .015625, 0);
    a[2] = atom("C", .0625, .140625, 0);
    for (int m = 0; m < 3; m++)
        check(a[1].x[m] - a[0].x[m] == a[2].x[m] - a[1].x[m], "symmetric GLY");
    CleanInfo info;
    const auto clean = cleanProtein(s, 0, info);
    check(info.hydrogens == 8 && clean.chains[0][0].find("HA2") >= 0, "GLY hydrogens");
    pdb(clean);
    const auto result = relaxProtein(s, {});
    check(result.passes > 0 && std::isfinite(result.efinal), "symmetric GLY relaxation");
    pdb(result.relaxed);
}

static void geometryTests() {
    System s; s.n = 2; s.mass = {1, 12}; s.cons = {{0, 1, .1}};
    std::vector<double> x(6);
    expectFailure("non-finite or singular constraint in SHAKE", [&] { applyConstraints(s, x, 1e-5); });
    x[5] = NAN;
    expectFailure("non-finite coordinate before SHAKE", [&] { applyConstraints(s, x, 1e-5); });
    check(std::isnan(constraintError(s, x.data())), "NaN constrained coordinate");
    x[5] = 1e200;
    check(std::isnan(constraintError(s, x.data())), "overflowed constraint error");
    x[5] = .1;
    check(constraintError(s, x.data()) == 0, "satisfied constraint");
    expectFailure("non-finite coordinate in SHAKE update", [&] { s.mass[0] = 0; applyConstraints(s, x, 1e-5); });
    s.mass[0] = 1;
    {
        System shortMass = s; shortMass.mass.resize(1);
        expectFailure("constraint atom index out of range in SHAKE", [&] { applyConstraints(shortMass, x, 1e-5); });
        check(std::isnan(constraintError(shortMass, x.data(), x.size())), "short mass constraintError");
        std::vector<double> shortX(3);
        expectFailure("constraint atom index out of range in SHAKE", [&] { applyConstraints(s, shortX, 1e-5); });
        check(std::isnan(constraintError(s, shortX.data(), shortX.size())), "short x constraintError");
        DeviceSystem g;
        MinimizeStats st;
        for (double badTol : {(double)NAN, 0.0, -1.0}) {
            expectFailure("invalid constraint tolerance in minimize", [&] {
                std::vector<double> xm = x;
                minimize(s, g, xm, 10.0, 10, st, badTol);
            });
        }
    }

    Structure p = peptide();
    auto& ch = p.chains[0];
    ch[0].atoms = {atom("C", 0, 0, 0)};
    ch[1].atoms = {atom("N", .133, 0, 0)};
    check(findViolations(p).residues == 0, "finite C-N");
    ch[0].atoms[0].x[1] = NAN;
    check(findViolations(p).residues == 2, "NaN peptide bond must flag both residues");
    ch[0].atoms[0].x[1] = 0;
    ch[1].atoms.push_back(atom("OXT", 0, 0, NAN));
    const auto v = findViolations(p);
    check(v.perResidue == std::vector<char>{0, 1} && v.residues == 1 && v.fraction == .5, "NaN outside atom14");

    Structure bad = peptide();
    CleanInfo info;
    auto& a = bad.chains[0].back().atoms;
    a[1] = atom("CA", 0, 0, 0); a[2] = atom("C", .15, 0, 0); a[3] = atom("O", .27, 0, 0);
    expectFailure("degenerate CA-C-O", [&] { cleanProtein(bad, 0, info); });
    a[2] = atom("C", .0625, .09375, .125); a[3] = atom("O", .125, .1875, .25);
    expectFailure("degenerate CA-C-O", [&] { cleanProtein(bad, 0, info); });
    a[2] = atom("C", 0, 0, 0);
    expectFailure("invalid CA-C distance", [&] { cleanProtein(bad, 0, info); });
    expectFailure("non-finite energy or gradient in OXT", [&] {
        auto huge = peptide();
        huge.chains[0][0].atoms[0].x[0] = 1e200;
        cleanProtein(huge, 0, info);
    });

    // A missing donor direction or a zero H-to-acceptor vector must not pass the angle test.
    auto his = peptide("HIS");
    secondChain(his, "GLY", .465, 1.160, .160);
    auto& ring = his.chains[0][1];
    ring.atoms[ring.find("CG")] = atom("CG", .1875, .500, .125);
    ring.atoms[ring.find("ND1")] = atom("ND1", .1875, .625, .125);
    ring.atoms[ring.find("CE1")] = atom("CE1", .1875, .750, .125);
    his.chains[0][0].atoms[3] = atom("O", .045, .470, .135);
    check(variantOf(cleanProtein(his, 0, info).chains[0][1]) == "HIE", "symmetric ND1");

    auto coincident = peptide("HIS");
    auto& r = coincident.chains[0][1];
    r.atoms[r.find("NE2")] = atom("NE2", .250, .625, .125);
    r.atoms[r.find("CD2")] = atom("CD2", .250, .500, .125);
    r.atoms[r.find("CE1")] = atom("CE1", .125, .750, .125);
    coincident.chains[0][0].atoms[3] = atom("O", .350, .625, .125);
    check(variantOf(cleanProtein(coincident, 0, info).chains[0][1]) == "HID", "coincident HE2 and acceptor");
}

static void finiteLimits() {
    System s; s.n = 1; s.x = {0, 0, 0};
    DeviceSystem g; g.setup(s, {1}, s.x, 1);
    std::vector<double> x = {2, 0, 0};
    MinimizeStats st;
    minimize(s, g, x, 0, 1, st);
    check(st.status == LBFGSERR_MAXIMUMITERATION && x[0] == 1, "keep finite iteration");
    DeviceSystem::onEvaluate = [](double, double& e, double*) { e = 0; };  // no strict decrease possible
    minimize(s, g, x, 0, 0, st);
    DeviceSystem::onEvaluate = nullptr;
    check(st.status == LBFGSERR_MAXIMUMLINESEARCH && x[0] == 1, "keep finite rollback");
}

static void pipelineTests() {
    Structure s = peptide();
    auto& a = s.chains[0][0].atoms[0];
    a.x[2] = NAN;
    expectFailure("non-finite coordinate in cleanProtein", [&] { CleanInfo info; cleanProtein(s, 0, info); });
    expectFailure("non-finite coordinate in relaxProtein", [&] { relaxProtein(s, {}); });
    expectFailure("non-finite coordinate in writePdb", [&] { writePdb(s); });
    a.x[2] = -.010; a.bfactor = INFINITY;
    expectFailure("non-finite coordinate in writePdb", [&] { writePdb(s); });
    a.bfactor = 81.25;

    auto relaxAndWrite = [&] {
        const auto output = writePdb(relaxProtein(s, {}).relaxed);
        std::fputs(output.c_str(), stdout);
    };
    for (int stage : {1, 2}) for (bool force : {false, true}) {
        const char* reason = stage == 1 ? (force ? "non-finite force in initial" : "non-finite energy in initial")
                                        : (force ? "non-finite force in final" : "non-finite energy in final");
        expectFailure(reason, [&] {
            int calls = 0;
            DeviceSystem::onEvaluate = [&](double k, double& e, double* f) {
                if (k == 0 && ++calls == stage) (force ? f[5] : e) = NAN;
            };
            relaxAndWrite();
        });
    }
    expectFailure("non-finite energy or gradient in minimize", [&] {
        DeviceSystem::onEvaluate = [](double k, double&, double* f) { if (k) f[5] = NAN; };
        relaxAndWrite();
    });
    expectFailure("non-finite energy or gradient in minimize", [&] {
        int calls = 0;
        DeviceSystem::onEvaluate = [&](double k, double& e, double*) { if (k && ++calls > 1) e = NAN; };
        relaxAndWrite();
    });
    for (int stage : {1, 2}) {
        expectFailure(stage == 1 ? "non-finite coordinate after hydrogen" : "non-finite coordinate after L-BFGS", [&] {
            int reads = 0;
            CpuPositions::onReadback = [&](double* p) { if (++reads == stage) p[0] = NAN; };
            relaxAndWrite();
        });
    }
}

int main(int argc, char** argv) {
    alarm(90);
    const std::string bytes = ordinary();
    if (argc == 2 && std::string(argv[1]) == "--emit") {
        check(std::fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size(), "write reference bytes");
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--compare") {
        std::ifstream f(argv[2], std::ios::binary);
        check(f.good(), "open reference bytes");
        const std::string reference((std::istreambuf_iterator<char>(f)), {});
        check(bytes == reference, "cleaned and relaxed PDBs differ from reference");
        std::printf("12 PDBs byte-identical (%zu bytes)\n", bytes.size());
    } else check(argc == 1, "usage: nonfinite [--emit | --compare reference.pdb]");
    alarm(5);   // bound regressions even when max_iterations is zero
    deviceTests();
    serialTests();
    alarm(90);
    geometryTests();
    finiteLimits();
    pipelineTests();
    symmetricGly();
    std::puts("relax non-finite checks passed");
    return 0;
}
