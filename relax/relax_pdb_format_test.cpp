// Standalone offline regression test for fixed-column PDB/mmCIF I/O safety in relax/relax.h.
// Build and run from the repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Irelax relax/relax_pdb_format_test.cpp -o relax_pdb_format_test && ./relax_pdb_format_test
#include "relax.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omm_relax;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

template <typename Fn>
static void expectFail(const char* substr, const char* what, Fn&& fn) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(substr) != std::string::npos) return;
        std::fprintf(stderr, "FAILED (%s): expected error containing '%s', got '%s'\n",
                     what, substr, e.what());
        std::exit(1);
    }
    std::fprintf(stderr, "FAILED (%s): expected runtime_error containing '%s', but succeeded\n",
                 what, substr);
    std::exit(1);
}

static std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string l;
    while (std::getline(in, l)) lines.push_back(l);
    return lines;
}

static void assertStrictPdbLayout(const std::string& pdb, const char* label) {
    const auto lines = splitLines(pdb);
    check(!lines.empty() && lines.back() == "END", label);
    for (size_t i = 0; i + 1 < lines.size(); ++i) {
        const std::string& l = lines[i];
        if (l.compare(0, 6, "ATOM  ") == 0) {
            if (l.size() != 80) {
                std::fprintf(stderr, "FAILED (%s): ATOM line length %zu != 80: '%s'\n",
                             label, l.size(), l.c_str());
                std::exit(1);
            }
            check(l[11] == ' ' && l[16] == ' ' && l[20] == ' ', label);
            check(l.compare(27, 3, "   ") == 0, label);
            check(l.compare(54, 6, "  1.00") == 0, label);
            check(l.compare(66, 10, "          ") == 0, label);
            check(l.compare(78, 2, "  ") == 0, label);
        } else if (l.compare(0, 6, "TER   ") == 0) {
            if (l.size() != 27) {
                std::fprintf(stderr, "FAILED (%s): TER line length %zu != 27: '%s'\n",
                             label, l.size(), l.c_str());
                std::exit(1);
            }
            check(l.compare(11, 6, "      ") == 0 && l[20] == ' ', label);
        } else {
            std::fprintf(stderr, "FAILED (%s): unexpected record: '%s'\n", label, l.c_str());
            std::exit(1);
        }
    }
}

static bool near(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol;
}

static void testMultiCharChainsAndLargeResIds() {
    // mmCIF with mixed single-char ('A') and multi-char ('AA', 'AB') chain IDs,
    // 5-digit residue numbers (10000, 10001, 99999, -1000), 6-digit residue numbers (100000, 100001),
    // and 5-digit residue numbers with insertion codes (10000A, 10000B).
    const std::string cif =
        "data_multi_chain_large_res\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.occupancy\n"
        "ATOM CA C ALA A 1 ? 1.250 -2.500 3.750 88.50 1.00\n"
        "ATOM CA C GLY AA 10000 ? -123.456 456.789 -0.125 72.25 .\n"
        "ATOM CA C SER AA 10001 ? 999.999 -99.999 0.001 50.00 ?\n"
        "ATOM CA C VAL AA 99999 ? 12.345 67.890 -45.678 61.10 1.00\n"
        "ATOM CA C LEU AA -1000 ? -5.000 6.000 -7.000 40.00 1.00\n"
        "ATOM CA C ALA AB 100000 ? 10.125 20.250 30.375 91.00 1.00\n"
        "ATOM CA C GLY AB 100001 ? -10.125 -20.250 -30.375 92.00 1.00\n"
        "ATOM CA C CYS AB 10000 A 1.000 2.000 3.000 33.33 1.00\n"
        "ATOM CA C CYS AB 10000 B 4.000 5.000 6.000 44.44 1.00\n"
        "#\n";

    const Structure s = readPdb(cif);
    check(s.chains.size() == 3, "mmCIF chain count");
    check(s.chains[0].size() == 1 && s.chains[0][0].chain == "A" && s.chains[0][0].id == "   1 ", "chain A parsed");
    check(s.chains[1].size() == 4 && s.chains[1][0].chain == "AA" && s.chains[1][0].id == "10000", "chain AA parsed");
    check(s.chains[1][1].id == "10001" && s.chains[1][2].id == "99999" && s.chains[1][3].id == "-1000", "5-char res ids");
    check(s.chains[2].size() == 4 && s.chains[2][0].chain == "AB", "chain AB parsed");

    const std::string pdb = writePdb(s);
    assertStrictPdbLayout(pdb, "multi-char chain + large resSeq");

    const Structure rt = readPdb(pdb);
    check(rt.chains.size() == 3, "round-trip chain count");
    // Single-char 'A' must keep 'A'; 'AA' and 'AB' must map deterministically to distinct unused chars ('B', 'C').
    check(rt.chains[0][0].chain == "A", "single-char A preserved");
    check(rt.chains[1][0].chain == "B", "AA mapped deterministically to B");
    check(rt.chains[2][0].chain == "C", "AB mapped deterministically to C");

    check(rt.chains[1].size() == 4, "chain AA residue count preserved");
    check(rt.chains[1][0].id == "10000", "res 10000 lossless round-trip");
    check(rt.chains[1][1].id == "10001", "res 10001 lossless round-trip");
    check(rt.chains[1][2].id == "99999", "res 99999 lossless round-trip");
    check(rt.chains[1][3].id == "-1000", "res -1000 lossless round-trip");

    // Verify coordinates survived fixed-column round-trip without right-shift corruption.
    const Atom& a0 = rt.chains[1][0].atoms[0];
    check(near(a0.x[0], -12.3456) && near(a0.x[1], 45.6789) && near(a0.x[2], -0.0125), "AA 10000 coords");
    check(near(a0.bfactor, 72.25) && a0.element == "C" && a0.name == "CA", "AA 10000 metadata");

    const Atom& a1 = rt.chains[1][1].atoms[0];
    check(near(a1.x[0], 99.9999) && near(a1.x[1], -9.9999) && near(a1.x[2], 0.0001), "AA 10001 coords");

    // 6-digit resSeq (100000, 100001) and 5-digit+icode (10000A, 10000B) stay distinct residues after wrap.
    check(rt.chains[2].size() == 4, "chain AB 6-digit & 5-digit+icode residues stay distinct");
    check(rt.chains[2][0].id == "   0 " && rt.chains[2][1].id == "   1 ", "100000/100001 wrapped distinctly");
    check(rt.chains[2][2].id == "   0A" && rt.chains[2][3].id == "   0B", "10000A/10000B wrapped distinctly");
    check(near(rt.chains[2][0].atoms[0].x[0], 1.0125) && near(rt.chains[2][1].atoms[0].x[0], -1.0125), "AB coords");
    check(near(rt.chains[2][2].atoms[0].x[2], 0.3) && near(rt.chains[2][3].atoms[0].x[2], 0.6), "AB icode coords");

    // > 62 distinct multi-char chains: every line stays 80 chars and TER separates all chains on readPdb.
    Structure many;
    for (int i = 0; i < 65; ++i) {
        Residue r;
        r.name = "ALA";
        r.chain = "CH" + std::to_string(i);
        r.id = "   1 ";
        r.atoms.push_back({"CA", "C", {0.1 * i, 0.2, 0.3}, 50.0});
        many.chains.push_back({r});
    }
    const std::string manyPdb = writePdb(many);
    assertStrictPdbLayout(manyPdb, "65 multi-char chains");
    const Structure manyRt = readPdb(manyPdb);
    check(manyRt.chains.size() == 65, "65 multi-char chains preserved across TER");
}

static void testSerialWrapAt100000() {
    // 100,005 atoms across 2 chains: serial wraps 99999 -> 0 -> 1 with zero column shift.
    Structure s;
    s.chains.resize(2);
    Residue r1;
    r1.name = "ALA";
    r1.chain = "A";
    r1.id = "   1 ";
    r1.atoms.reserve(100002);
    for (int i = 0; i < 100002; ++i) {
        r1.atoms.push_back({"CA", "C", {0.1, 0.2, 0.3}, 10.0});
    }
    s.chains[0].push_back(std::move(r1));
    Residue r2;
    r2.name = "GLY";
    r2.chain = "B";
    r2.id = "   2 ";
    for (int i = 0; i < 3; ++i) {
        r2.atoms.push_back({"CA", "C", {0.4, 0.5, 0.6}, 20.0});
    }
    s.chains[1].push_back(std::move(r2));

    const std::string pdb = writePdb(s);
    const auto lines = splitLines(pdb);
    // 100002 ATOM + 1 TER + 3 ATOM + 1 TER + 1 END = 100008 lines
    check(lines.size() == 100008, "100005-atom line count");
    for (size_t idx : std::vector<size_t>{0, 99997, 99998, 99999, 100000, 100001, 100003, 100004, 100005}) {
        check(lines[idx].size() == 80, "100005-atom ATOM line width == 80");
    }
    check(lines[99998].substr(6, 5) == "99999", "atom 99999 serial");
    check(lines[99999].substr(6, 5) == "    0", "atom 100000 serial wrapped to 0");
    check(lines[100000].substr(6, 5) == "    1", "atom 100001 serial wrapped to 1");
    check(lines[100002].size() == 27 && lines[100002].substr(6, 5) == "    3", "TER after 100002 atoms");
    check(lines[100006].size() == 27, "second TER width == 27");

    // Verify parsing the wrapped boundary lines directly with readPdb.
    const std::string boundary = lines[99998] + "\n" + lines[99999] + "\n" + lines[100000] + "\n" +
                                 lines[100002] + "\n" + lines[100003] + "\nEND\n";
    const Structure brt = readPdb(boundary);
    check(brt.chains.size() == 2 && brt.chains[0][0].atoms.size() == 3 && brt.chains[1][0].atoms.size() == 1,
          "boundary round-trip counts");
    check(near(brt.chains[0][0].atoms[1].x[0], 0.1) && near(brt.chains[1][0].atoms[0].x[0], 0.4),
          "boundary round-trip coords");
}

static void testOverwideFieldsAndOutOfRangeCoords() {
    // 1. Over-wide atom name, residue name, element, 6-char padded resId, empty chain, and huge finite B-factor.
    Structure wide;
    Residue r;
    r.name = "LIG01";
    r.chain = "";
    r.id = "10000 ";
    r.atoms.push_back({"O1P_LONG", "ZN2+", {1.2345, -2.3456, 3.4567}, 1234.56});
    r.atoms.push_back({"C1", "C", {999.9999, -99.9999, 0.0}, -250.0});
    wide.chains.push_back({r});

    const std::string pdb = writePdb(wide);
    assertStrictPdbLayout(pdb, "over-wide fields + boundary coords");
    const Structure rt = readPdb(pdb);
    check(rt.chains.size() == 1 && rt.chains[0].size() == 1 && rt.chains[0][0].atoms.size() == 2, "wide rt shape");
    check(rt.chains[0][0].chain == " " && rt.chains[0][0].id == "10000" && rt.chains[0][0].name == "LIG",
          "wide fields clamped to PDB columns");
    check(rt.chains[0][0].atoms[0].name == "O1P_" && rt.chains[0][0].atoms[0].element == "ZN", "atom/elem truncated cleanly");
    check(near(rt.chains[0][0].atoms[0].bfactor, 999.99) && near(rt.chains[0][0].atoms[1].bfactor, -99.99),
          "finite B-factor clamped to [-99.99, 999.99]");
    check(near(rt.chains[0][0].atoms[0].x[0], 1.2345) && near(rt.chains[0][0].atoms[0].x[1], -2.3456), "wide coords intact");
    check(near(rt.chains[0][0].atoms[1].x[0], 999.9999) && near(rt.chains[0][0].atoms[1].x[1], -99.9999),
          "boundary 9999.999 / -999.999 A round-trip");

    // 2. Non-finite coordinates and B-factors must fail cleanly.
    auto makeSingle = [](double x, double y, double z, double b = 50.0) {
        Structure s;
        Residue res;
        res.name = "ALA"; res.chain = "A"; res.id = "   1 ";
        res.atoms.push_back({"CA", "C", {x, y, z}, b});
        s.chains.push_back({res});
        return s;
    };
    const double nanV = std::numeric_limits<double>::quiet_NaN();
    const double infV = std::numeric_limits<double>::infinity();
    expectFail("non-finite coordinate in writePdb", "NaN x", [&] { (void)writePdb(makeSingle(nanV, 0, 0)); });
    expectFail("non-finite coordinate in writePdb", "+Inf y", [&] { (void)writePdb(makeSingle(0, infV, 0)); });
    expectFail("non-finite coordinate in writePdb", "-Inf z", [&] { (void)writePdb(makeSingle(0, 0, -infV)); });
    expectFail("non-finite coordinate in writePdb", "NaN B-factor", [&] { (void)writePdb(makeSingle(0, 0, 0, nanV)); });
    expectFail("non-finite coordinate in writePdb", "Inf B-factor", [&] { (void)writePdb(makeSingle(0, 0, 0, infV)); });
    expectFail("non-finite coordinate in writePdb", "overflow nm->A to Inf", [&] { (void)writePdb(makeSingle(1e308, 0, 0)); });

    // 3. Out-of-range coordinates (would overflow %8.3f to 9+ chars and shift columns) must fail cleanly.
    expectFail("coordinate out of PDB range in writePdb", "x = 10000 A", [&] { (void)writePdb(makeSingle(1000.0, 0, 0)); });
    expectFail("coordinate out of PDB range in writePdb", "x = 9999.9996 A rounds to 10000.000",
               [&] { (void)writePdb(makeSingle(999.99996, 0, 0)); });
    expectFail("coordinate out of PDB range in writePdb", "y = -1000 A", [&] { (void)writePdb(makeSingle(0, -100.0, 0)); });
    expectFail("coordinate out of PDB range in writePdb", "z = -999.9996 A rounds to -1000.000",
               [&] { (void)writePdb(makeSingle(0, 0, -99.99996)); });
    expectFail("coordinate out of PDB range in writePdb", "huge finite 1e300", [&] { (void)writePdb(makeSingle(1e300, 0, 0)); });
}

static void testReadEdgeCasesAndStandardCompatibility() {
    // 1. Short PDB ATOM record (< 54 chars) rejected cleanly.
    expectFail("a short ATOM record", "short ATOM line", [] {
        (void)readPdb("ATOM      1  CA  ALA A   1       1.000   2.000\n");
    });

    // 2. Trailing-space-trimmed PDB lines (length 65 B-factor, length 77 element) parsed without dropping fields.
    const Structure trimmed = readPdb(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 42.5\n"
        "ATOM      2  CA  ALA A   1       4.000   5.000   6.000  1.00 12.25          S\n");
    check(trimmed.chains.size() == 1 && trimmed.chains[0][0].atoms.size() == 2, "trimmed lines count");
    check(near(trimmed.chains[0][0].atoms[0].bfactor, 42.5), "len-65 B-factor preserved");
    check(near(trimmed.chains[0][0].atoms[1].bfactor, 12.25) && trimmed.chains[0][0].atoms[1].element == "S",
          "len-77 element preserved");

    // 3. Non-finite / malformed occupancy rejected in both PDB and mmCIF.
    expectFail("non-finite PDB occupancy", "PDB NaN occupancy", [] {
        (void)readPdb("ATOM      1  CA AALA A   1       1.000   2.000   3.000   nan 50.00           C\n");
    });
    expectFail("non-finite PDB occupancy", "PDB junk occupancy", [] {
        (void)readPdb("ATOM      1  CA AALA A   1       1.000   2.000   3.000  bad! 50.00           C\n");
    });
    expectFail("non-finite mmCIF occupancy", "mmCIF NaN occupancy", [] {
        (void)readPdb(
            "data_bad_occ\nloop_\n_atom_site.auth_atom_id\n_atom_site.auth_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
            "CA ALA A 1 1.0 2.0 3.0 nan\n");
    });

    // 4. Standard single-char chains and 1..9999 residues stay byte-exact with existing format.
    Structure stdS;
    stdS.chains.push_back({
        {"ALA", "A", "   1 ", {{"N", "N", {0.1, 0.2, 0.3}, 50.0}, {"CA", "C", {0.2, 0.3, 0.4}, 75.25}}},
        {"GLY", "A", "  12A", {{"CA", "C", {0.5, 0.6, 0.7}, 99.5}}},
        {"VAL", "A", "9999 ", {{"OXT", "O", {-0.1, -0.2, -0.3}, 0.0}}},
    });
    stdS.chains.push_back({
        {"PRO", "B", "1 ", {{"CA", "C", {1.0, 2.0, 3.0}, 12.5}}},
    });
    const std::string expected =
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 50.00           N  \n"
        "ATOM      2  CA  ALA A   1       2.000   3.000   4.000  1.00 75.25           C  \n"
        "ATOM      3  CA  GLY A  12A      5.000   6.000   7.000  1.00 99.50           C  \n"
        "ATOM      4  OXT VAL A9999      -1.000  -2.000  -3.000  1.00  0.00           O  \n"
        "TER       5      VAL A9999 \n"
        "ATOM      6  CA  PRO B   1      10.000  20.000  30.000  1.00 12.50           C  \n"
        "TER       7      PRO B   1 \n"
        "END\n";
    const std::string actual = writePdb(stdS);
    if (actual != expected) {
        std::fprintf(stderr, "FAILED: standard PDB format mismatch\nExpected:\n%s\nActual:\n%s\n",
                     expected.c_str(), actual.c_str());
        std::exit(1);
    }
}

int main() {
    testMultiCharChainsAndLargeResIds();
    testSerialWrapAt100000();
    testOverwideFieldsAndOutOfRangeCoords();
    testReadEdgeCasesAndStandardCompatibility();
    std::printf("relax_pdb_format_test: ok\n");
    return 0;
}
