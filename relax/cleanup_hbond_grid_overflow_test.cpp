/* Regression test for float-cast-overflow UB in relax/cleanup.h hbondFrom()
 * spatial grid query when coordinates have large magnitude (e.g. z = 1e18)
 * inside a compact acceptor bounding box with >= 64 acceptors (accUseGrid=true).
 *
 * Build & run from repo root:
 *   c++ -std=c++17 -O1 -ffp-contract=off -Wall -Wextra -Werror -D_USE_MATH_DEFINES \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Irelax/test_cpu -Irelax \
 *     relax/cleanup_hbond_grid_overflow_test.cpp -o /tmp/cln_ovf && /tmp/cln_ovf
 */
#define RELAX_NONFINITE_TEST
#include <cleanup.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace omm_relax;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

Atom mkAtom(const char* name, const char* elem, double x, double y, double z) {
    Atom a;
    a.name = name;
    a.element = elem;
    a.x[0] = x;
    a.x[1] = y;
    a.x[2] = z;
    a.bfactor = 50.0;
    return a;
}

Residue mkAla(const char* chain, int id, double ox, double oy, double oz,
              double oAccX, double oAccY, double oAccZ) {
    Residue r;
    r.name = "ALA";
    r.chain = chain;
    r.id = std::to_string(id);
    r.atoms.push_back(mkAtom("N", "N", ox - 0.145, oy, oz));
    r.atoms.push_back(mkAtom("CA", "C", ox, oy, oz));
    r.atoms.push_back(mkAtom("C", "C", ox + 0.152, oy, oz));
    r.atoms.push_back(mkAtom("O", "O", oAccX, oAccY, oAccZ));
    r.atoms.push_back(mkAtom("CB", "C", ox, oy + 0.153, oz));
    return r;
}

Residue mkHis(const char* chain, int id, double hx, double hy, double hz) {
    Residue h;
    h.name = "HIS";
    h.chain = chain;
    h.id = std::to_string(id);
    h.atoms.push_back(mkAtom("N", "N", hx - 0.145, hy, hz));
    h.atoms.push_back(mkAtom("CA", "C", hx, hy, hz));
    h.atoms.push_back(mkAtom("C", "C", hx + 0.152, hy, hz));
    h.atoms.push_back(mkAtom("O", "O", hx + 0.152, hy - 0.123, hz));
    h.atoms.push_back(mkAtom("CB", "C", hx, hy + 0.15, hz));
    h.atoms.push_back(mkAtom("CG", "C", hx, hy + 0.25, hz));
    h.atoms.push_back(mkAtom("ND1", "N", hx - 0.11, hy + 0.30, hz));
    h.atoms.push_back(mkAtom("CD2", "C", hx + 0.11, hy + 0.26, hz));
    h.atoms.push_back(mkAtom("CE1", "C", hx, hy + 0.37, hz));
    h.atoms.push_back(mkAtom("NE2", "N", hx + 0.11, hy + 0.35, hz));
    return h;
}

Structure buildCompactGridChain(double zShift) {
    Structure s;
    std::vector<Residue> ch;
    // ALA(1):O positioned at (0.39, 0.35, zShift) to H-bond HIS:NE2 -> selects HIE.
    ch.push_back(mkAla("A", 1, -0.50, 0.0, zShift, 0.39, 0.35, zShift));
    // 34 additional ALAs in a compact XY box -> 35*2 + 4 = 74 >= 64 acceptors (accUseGrid == true).
    for (int i = 2; i <= 35; ++i) {
        const double x = -2.0 - 0.4 * ((i - 2) % 6);
        const double y = 1.0 + 0.4 * ((i - 2) / 6);
        ch.push_back(mkAla("A", i, x, y, zShift, x + 0.152, y - 0.123, zShift));
    }
    ch.push_back(mkHis("A", 36, 0.0, 0.0, zShift));
    s.chains.push_back(std::move(ch));
    return s;
}

}  // namespace

int main() {
    CleanInfo infoRef, infoHigh;
    (void)cleanProtein(buildCompactGridChain(0.0), 0, infoRef);
    check(infoRef.histidines.size() == 1 && infoRef.histidines[0] == "HIE",
          "z=0 control must select HIE via NE2 H-bond");

    // At z = 1e18, pad ~= 1e9 so (xd[0] - pad - accMinX) * accInvCell ~= -2.86e9 < INT_MIN.
    (void)cleanProtein(buildCompactGridChain(1e18), 0, infoHigh);
    check(infoHigh.histidines.size() == 1 && infoHigh.histidines[0] == "HIE",
          "z=1e18 compact box must preserve HIE without float-cast-overflow UB");

    std::printf("PASS cleanup_hbond_grid_overflow_test\n");
    return 0;
}
