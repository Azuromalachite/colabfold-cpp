// Standalone collecting-assertion UBSan regression test for float-cast-overflow in
// omm_relax::findViolations() (relax/violations.h).
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Irelax/test_cpu -Irelax relax/violations_float_overflow_test.cpp -o /tmp/violations_float_overflow_test
#define RELAX_NONFINITE_TEST
#include "violations.h"

#include <cstdio>
#include <limits>
#include <string>

namespace {

omm_relax::Residue makeSingleAtomGly(const std::string& id, double x_nm, double y_nm, double z_nm) {
    omm_relax::Residue r;
    r.name = "GLY";
    r.id = id;
    omm_relax::Atom ca;
    ca.name = "CA";
    ca.element = "C";
    ca.x[0] = x_nm;
    ca.x[1] = y_nm;
    ca.x[2] = z_nm;
    r.atoms.push_back(ca);
    return r;
}

}  // namespace

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // 1. Two non-adjacent GLY residues placed at the EXACT SAME finite double coordinate > FLT_MAX / 10 nm
    //    (1e38 nm -> 1e39 A > FLT_MAX ~ 3.4028235e38).
    //    Previously: static_cast<float>(1e39) triggered float-cast-overflow UB and narrowed to +inf,
    //    so (+inf - +inf = NaN) silently missed the 0 A clash and reported 0 violating residues!
    {
        omm_relax::Structure s;
        s.chains.push_back({
            makeSingleAtomGly("1", 1e38, 0.0, 0.0),
            makeSingleAtomGly("10", 1e38, 0.0, 0.0),
        });
        const omm_relax::ViolationReport rep = omm_relax::findViolations(s);
        check(rep.perResidue.size() == 2, "report must cover both residues");
        check(rep.residues == 2, "both residues with >FLT_MAX Angstrom coords must be flagged as violating");
        check(rep.perResidue[0] == 1 && rep.perResidue[1] == 1, "perResidue flags must both be 1");
    }

    // 2. Single residue with coordinate exceeding FLT_MAX / 10 nm must be flagged as violating without UB.
    {
        omm_relax::Structure s;
        s.chains.push_back({
            makeSingleAtomGly("1", 0.0, -5e37, 0.0),
        });
        const omm_relax::ViolationReport rep = omm_relax::findViolations(s);
        check(rep.residues == 1 && rep.perResidue[0] == 1,
              "negative >FLT_MAX Angstrom coord must flag residue without float-cast-overflow UB");
    }

    // 3. Normal well-separated residues still report 0 violations.
    {
        omm_relax::Structure s;
        s.chains.push_back({
            makeSingleAtomGly("1", 0.0, 0.0, 0.0),
            makeSingleAtomGly("10", 10.0, 0.0, 0.0),
        });
        const omm_relax::ViolationReport rep = omm_relax::findViolations(s);
        check(rep.residues == 0 && rep.perResidue[0] == 0 && rep.perResidue[1] == 0,
              "well-separated finite residues must report 0 violations");
    }

    if (fails != 0) {
        std::fprintf(stderr, "violations_float_overflow_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("violations_float_overflow_test: PASS\n");
    return 0;
}
