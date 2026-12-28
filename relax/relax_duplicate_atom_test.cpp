// Build and run from the repository root:
//   c++ -std=c++17 -O2 -fsanitize=address,undefined -Irelax/test_cpu relax/relax_duplicate_atom_test.cpp relax/lbfgs/lbfgs.cpp -o /tmp/relax_duplicate_atom_test
//   /tmp/relax_duplicate_atom_test
#define RELAX_NONFINITE_TEST
#include "cleanup.h"
#include "relax.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using namespace omm_relax;

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::exit(2); }
}

static void expectFailure(const char* prefix, const std::function<void()>& run) {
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
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 1 || output.find(prefix) == std::string::npos) {
        std::fprintf(stderr, "expected exit(1) containing '%s', got status=%d output='%s'\n", prefix, status, output.c_str());
        std::exit(2);
    }
}

static Atom makeAtom(const char* name, const char* el, double x, double y, double z) {
    Atom a;
    a.name = name;
    a.element = el;
    a.x[0] = x; a.x[1] = y; a.x[2] = z;
    a.bfactor = 50.0;
    return a;
}

static Structure makeValidCysGly() {
    Structure s;
    std::vector<Residue> chain;
    Residue r1; r1.name = "CYS"; r1.chain = "A"; r1.id = "1";
    r1.atoms = {
        makeAtom("N",  "N", 0.000, 0.000, 0.000),
        makeAtom("CA", "C", 0.146, 0.000, 0.000),
        makeAtom("C",  "C", 0.200, 0.142, 0.000),
        makeAtom("O",  "O", 0.125, 0.240, 0.000),
        makeAtom("CB", "C", 0.200, -0.075, 0.120),
        makeAtom("SG", "S", 0.380, -0.075, 0.120),
    };
    Residue r2; r2.name = "GLY"; r2.chain = "A"; r2.id = "2";
    r2.atoms = {
        makeAtom("N",  "N", 0.332, 0.155, 0.000),
        makeAtom("CA", "C", 0.395, 0.285, 0.000),
        makeAtom("C",  "C", 0.546, 0.270, 0.000),
        makeAtom("O",  "O", 0.610, 0.165, 0.000),
    };
    chain.push_back(r1);
    chain.push_back(r2);
    s.chains.push_back(chain);
    return s;
}

int main() {
    // 1. Control: a clean CYS-GLY dipeptide cleans and builds a system cleanly.
    const Structure valid = makeValidCysGly();
    CleanInfo okInfo;
    const Structure cleaned = cleanProtein(valid, 0, okInfo);
    const System okSys = buildSystem(cleaned);
    check(okSys.n > 0 && !okSys.bonds.empty(), "valid dipeptide builds system");

    // 2. Duplicate SG in CYS (e.g. altloc A/B): previously paired into a self-disulfide
    //    and indexed nbNew[newOf[k1]] == nbNew[(size_t)-1], crashing with heap OOB write.
    Structure dupSg = valid;
    dupSg.chains[0][0].atoms.push_back(makeAtom("SG", "S", 0.385, -0.075, 0.120));
    expectFailure("omm relax: duplicate atom SG in residue CYS 1", [&]() {
        CleanInfo info;
        (void)cleanProtein(dupSg, 0, info);
    });

    // 3. Duplicate atom replacing a missing template atom in buildSystem: same atom count
    //    as the template, previously bypassed size/name checks and silently dropped bonds.
    Structure dupInSystem = cleaned;
    const int cbIdx = dupInSystem.chains[0][0].find("CB");
    check(cbIdx >= 0, "cleaned CYS has CB");
    dupInSystem.chains[0][0].atoms[cbIdx].name = "CA";
    expectFailure("omm relax: duplicate atom CA in residue CYS 1", [&]() {
        (void)buildSystem(dupInSystem);
    });

    std::printf("PASS: relax duplicate atom names rejected cleanly in cleanProtein and buildSystem\n");
    return 0;
}
