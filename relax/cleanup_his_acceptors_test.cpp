// Regression test for relax/cleanup.h lazy buildAcceptors() after moving earlier residues' atoms.
// Build from repo root:
//   c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -D_USE_MATH_DEFINES -Irelax/test_cpu -Irelax relax/cleanup_his_acceptors_test.cpp relax/lbfgs/lbfgs.cpp -o /tmp/cleanup_his_acceptors_test && /tmp/cleanup_his_acceptors_test
#define RELAX_NONFINITE_TEST
#include <cleanup.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace omm_relax;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

static Atom mkAtom(const char* name, const char* elem, double x, double y, double z) {
    Atom a;
    a.name = name;
    a.element = elem;
    a.x[0] = x;
    a.x[1] = y;
    a.x[2] = z;
    a.bfactor = 50.0;
    return a;
}

static Residue mkAla(const char* chain, int id, double ox, double oy, double oz, double oAccX, double oAccY, double oAccZ) {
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

// Planar histidine ring anchored around (hx, hy, hz) with:
//   - ND1 at (hx - 0.11, hy + 0.30, hz), outward bisector pointing toward (-1, 0, 0)
//   - NE2 at (hx + 0.11, hy + 0.30, hz), outward bisector pointing toward (+1, 0, 0)
static Residue mkHis(const char* chain, int id, double hx, double hy, double hz) {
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

static bool hasAtom(const Residue& r, const char* name) {
    for (const auto& a : r.atoms) {
        if (a.name == name) return true;
    }
    return false;
}

int main() {
    // 1. Single-chain ALA(1)-HIS(2): NE2 H-bonds N-terminal ALA(1):O (at x=+0.39, y=+0.35).
    // Because ALA(1) is moved into `out` before HIS(2) lazily triggers buildAcceptors(),
    // reading s.chains[f.c][f.r].atoms[f.a].element after move dropped ALA(1):O and misassigned HID.
    {
        Structure s;
        std::vector<Residue> ch;
        ch.push_back(mkAla("A", 1, -0.50, 0.0, 0.0, 0.39, 0.35, 0.0));
        ch.push_back(mkHis("A", 2, 0.0, 0.0, 0.0));
        s.chains.push_back(ch);

        CleanInfo info;
        Structure out = cleanProtein(s, 0, info);
        check(info.histidines.size() == 1, "case1: expected 1 HIS");
        check(info.histidines[0] == "HIE", "case1: NE2 H-bond to N-terminal acceptor must select HIE");
        check(hasAtom(out.chains[0][1], "HE2") && !hasAtom(out.chains[0][1], "HD1"),
              "case1: HIE must place HE2 and omit HD1");
    }

    // 2. Single-chain ALA(1)-HIS(2)-ALA(3): ND1 H-bonds N-terminal ALA(1):O and NE2 H-bonds
    // C-terminal ALA(3):O. Both b1 and b2 hold -> Modeller selects HID. Dropping the N-terminal
    // acceptor made b1=false while b2=true, silently flipping HID to HIE.
    {
        Structure s;
        std::vector<Residue> ch;
        ch.push_back(mkAla("A", 1, -0.50, 0.0, 0.0, -0.39, 0.30, 0.0));
        ch.push_back(mkHis("A", 2, 0.0, 0.0, 0.0));
        ch.push_back(mkAla("A", 3, 0.50, 0.0, 0.0, 0.39, 0.35, 0.0));
        s.chains.push_back(ch);

        CleanInfo info;
        Structure out = cleanProtein(s, 0, info);
        check(info.histidines.size() == 1, "case2: expected 1 HIS");
        check(info.histidines[0] == "HID", "case2: ND1 H-bond to N-terminal acceptor must keep HID");
        check(hasAtom(out.chains[0][1], "HD1") && !hasAtom(out.chains[0][1], "HE2"),
              "case2: HID must place HD1 and omit HE2");
    }

    // 3. Multi-chain: acceptor is in earlier chain A, first HIS is in chain B.
    {
        Structure s;
        std::vector<Residue> chA;
        chA.push_back(mkAla("A", 1, -2.0, 0.0, 0.0, -2.0, -0.123, 0.0));
        chA.push_back(mkAla("A", 2, -1.5, 0.0, 0.0, 0.39, 0.35, 0.0));
        std::vector<Residue> chB;
        chB.push_back(mkAla("B", 1, -0.5, 0.0, 0.0, -0.5, -0.123, 0.0));
        chB.push_back(mkHis("B", 2, 0.0, 0.0, 0.0));
        s.chains.push_back(chA);
        s.chains.push_back(chB);

        CleanInfo info;
        Structure out = cleanProtein(s, 0, info);
        check(info.histidines.size() == 1, "case3: expected 1 HIS");
        check(info.histidines[0] == "HIE", "case3: NE2 H-bond to earlier chain acceptor must select HIE");
        check(hasAtom(out.chains[1][1], "HE2") && !hasAtom(out.chains[1][1], "HD1"),
              "case3: HIE must place HE2 and omit HD1");
    }

    // 4. Spatial grid path (>= 64 acceptors): 40 upstream ALA residues (80 O/N acceptors)
    // before the first HIS, whose NE2 H-bonds ALA(1):O. Exercises accUseGrid == true.
    {
        Structure s;
        std::vector<Residue> ch;
        ch.push_back(mkAla("A", 1, 2.0, 0.0, 0.0, 0.39, 0.35, 0.0));
        for (int i = 2; i <= 40; i++) {
            const double x = 2.0 + 0.38 * i;
            ch.push_back(mkAla("A", i, x, 0.0, 0.0, x + 0.152, -0.123, 0.0));
        }
        ch.push_back(mkHis("A", 41, 0.0, 0.0, 0.0));
        s.chains.push_back(ch);

        CleanInfo info;
        Structure out = cleanProtein(s, 0, info);
        check(info.histidines.size() == 1, "case4: expected 1 HIS");
        check(info.histidines[0] == "HIE", "case4: spatial-grid path must preserve upstream acceptors");
        check(hasAtom(out.chains[0][40], "HE2") && !hasAtom(out.chains[0][40], "HD1"),
              "case4: HIE must place HE2 and omit HD1");
    }

    std::puts("cleanup_his_acceptors_test: ok");
    return 0;
}
