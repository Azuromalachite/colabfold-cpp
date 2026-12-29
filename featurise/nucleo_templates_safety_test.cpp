// Regression tests for featurise/nucleo_templates.h:
//   1. Blank/truncated PDB occupancy defaults to 1.0 (not 0.0) in altLoc selection.
//   2. PDB resSeq (cols 23-26) and iCode (col 27) are separated (numeric iCode '2' on resSeq 1
//      maps to residue 1, not 12; base residue beats inserted residue regardless of file order
//      or C1'/C1* in both PDB and mmCIF; non-integer resSeq is ignored).
//   3. Case-insensitive mmCIF detection via looksLikeCif (uppercase _ATOM_SITE. works; PDB
//      REMARK mentioning _atom_site. stays PDB).
//   4. Empty JSON objects for ranges / residueOffset are rejected instead of silently ignored.
//
// Compile & run:
//   c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Ifeaturise \
//     featurise/nucleo_templates_safety_test.cpp -o /tmp/nucleo_templates_safety_test && /tmp/nucleo_templates_safety_test
#include "nucleo_templates.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::string pdbAtom(int serial, const char* name, char alt, const char* resName, char chain,
                    const char* resSeq4, char iCode, double x, double y, double z, const char* occField) {
  char buf[128];
  if (occField) {
    std::snprintf(buf, sizeof(buf), "ATOM  %5d %-4s%c%3s %c%4s%c   %8.3f%8.3f%8.3f%6s\n",
                  serial, name, alt, resName, chain, resSeq4, iCode, x, y, z, occField);
  } else {
    // Truncated right after Z coordinate (column 54).
    std::snprintf(buf, sizeof(buf), "ATOM  %5d %-4s%c%3s %c%4s%c   %8.3f%8.3f%8.3f\n",
                  serial, name, alt, resName, chain, resSeq4, iCode, x, y, z);
  }
  return buf;
}

void expectThrows(const lf::RnaTemplateSpec& spec, const std::vector<std::string>& seqs,
                  const std::vector<std::string>& kinds, const std::vector<std::string>& ids,
                  const char* substr) {
  bool threw = false;
  try {
    (void)lf::mapRnaTemplate(spec, seqs, kinds, ids);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find(substr) != std::string::npos;
  }
  assert(threw);
}
}  // namespace

int main() {
  // 1A. Blank occupancy field defaults to 1.0 and beats altLoc B at 0.25.
  {
    const std::string pdb =
        pdbAtom(1, " C1'", 'A', "  A", 'A', "   1", ' ', 10.0, 0.0, 0.0, "      ") +
        pdbAtom(2, " C1'", 'B', "  A", 'A', "   1", ' ', 20.0, 0.0, 0.0, "  0.25");
    const auto r = lf::rnaTemplatePositions(pdb);
    assert(r.c1.count("A:1") == 1);
    assert(std::fabs(r.c1.at("A:1")[0] - 10.0) < 1e-6);
  }

  // 1B. Truncated 54-char PDB line (no occupancy columns) also defaults to 1.0.
  {
    const std::string pdb =
        pdbAtom(1, " C1'", 'A', "  A", 'A', "   1", ' ', 10.0, 0.0, 0.0, nullptr) +
        pdbAtom(2, " C1'", 'B', "  A", 'A', "   1", ' ', 20.0, 0.0, 0.0, "  0.25");
    const auto r = lf::rnaTemplatePositions(pdb);
    assert(r.c1.count("A:1") == 1);
    assert(std::fabs(r.c1.at("A:1")[0] - 10.0) < 1e-6);
  }

  // 2A. Numeric PDB insertion code (resSeq=1, iCode='2') maps to residue 1 (matching mmCIF),
  //     and does NOT collide with genuine residue (resSeq=12, iCode=' ').
  {
    const std::string pdb =
        pdbAtom(1, " C1'", 'A', "  A", 'A', "   1", '2', 1.0, 0.0, 0.0, "  0.90") +
        pdbAtom(2, " C1'", 'B', "  A", 'A', "  12", ' ', 4.0, 0.0, 0.0, "  0.30");
    const auto r = lf::rnaTemplatePositions(pdb);
    assert(r.c1.count("A:1") == 1 && std::fabs(r.c1.at("A:1")[0] - 1.0) < 1e-6);
    assert(r.c1.count("A:12") == 1 && std::fabs(r.c1.at("A:12")[0] - 4.0) < 1e-6);
  }

  // 2B. Base residue 20 beats inserted 20A regardless of file order or C1'/C1* (PDB).
  {
    const std::string pdb1 =
        pdbAtom(1, " C1'", ' ', "  G", 'A', "  20", 'A', 99.0, 0.0, 0.0, "  1.00") +
        pdbAtom(2, " C1'", ' ', "  G", 'A', "  20", ' ', 10.0, 0.0, 0.0, "  1.00");
    const auto r1 = lf::rnaTemplatePositions(pdb1);
    assert(std::fabs(r1.c1.at("A:20")[0] - 10.0) < 1e-6);
    assert(r1.exact.count("A:20") == 1);

    const std::string pdb2 =
        pdbAtom(1, " C1*", ' ', "  G", 'A', "  20", ' ', 10.0, 0.0, 0.0, "  1.00") +
        pdbAtom(2, " C1'", ' ', "  G", 'A', "  20", 'A', 99.0, 0.0, 0.0, "  1.00");
    const auto r2 = lf::rnaTemplatePositions(pdb2);
    assert(std::fabs(r2.c1.at("A:20")[0] - 10.0) < 1e-6);
    assert(r2.exact.count("A:20") == 0);

    // Non-integer resSeq (" 20X") is rejected instead of truncated to 20.
    const std::string pdbBad =
        pdbAtom(1, " C1'", ' ', "  G", 'A', " 20X", ' ', 77.0, 0.0, 0.0, "  1.00");
    const auto rBad = lf::rnaTemplatePositions(pdbBad);
    assert(rBad.c1.empty());
  }

  // 2C. Base residue 20 beats inserted 20A in mmCIF too, while standalone (1, iCode='2') still maps to 1.
  {
    const std::string cif =
        "data_t\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "ATOM \"C1'\" . A A A 1 1 2 5.0 0.0 0.0 1.0\n"
        "ATOM \"C1'\" . G A A 2 20 A 99.0 0.0 0.0 1.0\n"
        "ATOM \"C1'\" . G A A 3 20 ? 10.0 0.0 0.0 1.0\n";
    const auto r = lf::rnaTemplatePositions(cif);
    assert(r.c1.count("A:1") == 1 && std::fabs(r.c1.at("A:1")[0] - 5.0) < 1e-6);
    assert(r.c1.count("A:20") == 1 && std::fabs(r.c1.at("A:20")[0] - 10.0) < 1e-6);
  }

  // 3A. Uppercase _ATOM_SITE. mmCIF parses cleanly.
  {
    const std::string upperCif =
        "DATA_UPPER\nLOOP_\n"
        "_ATOM_SITE.group_PDB\n_ATOM_SITE.label_atom_id\n_ATOM_SITE.label_comp_id\n"
        "_ATOM_SITE.auth_asym_id\n_ATOM_SITE.auth_seq_id\n"
        "_ATOM_SITE.Cartn_x\n_ATOM_SITE.Cartn_y\n_ATOM_SITE.Cartn_z\n"
        "ATOM \"C1'\" A A 1 3.5 1.0 2.0\n";
    const auto r = lf::rnaTemplatePositions(upperCif);
    assert(r.chainOrder.size() == 1 && r.chainOrder[0] == "A");
    assert(r.c1.count("A:1") == 1 && std::fabs(r.c1.at("A:1")[0] - 3.5) < 1e-6);
  }

  // 3B. PDB containing REMARK mentioning _atom_site. is still parsed as PDB.
  {
    const std::string pdbRemark =
        "REMARK converted from _atom_site. table\n" +
        pdbAtom(1, " C1'", ' ', "  A", 'A', "   1", ' ', 7.5, 0.0, 0.0, "  1.00");
    const auto r = lf::rnaTemplatePositions(pdbRemark);
    assert(r.chainOrder.size() == 1 && r.chainOrder[0] == "A");
    assert(std::fabs(r.c1.at("A:1")[0] - 7.5) < 1e-6);
  }

  // 4. Empty JSON objects for ranges / residueOffset must throw.
  {
    const std::string pdb =
        pdbAtom(1, " C1'", ' ', "  A", 'A', "   1", ' ', 1.0, 0.0, 0.0, "  1.00") +
        pdbAtom(2, " C1'", ' ', "  C", 'A', "   2", ' ', 2.0, 0.0, 0.0, "  1.00");
    const std::vector<std::string> seqs = {"AC"}, kinds = {"rna"}, ids = {"A"};
    auto makeSpec = [&](const char* opts) {
      return lf::RnaTemplateSpec{pdb, "t.pdb", lf::parseJson(opts)};
    };
    expectThrows(makeSpec(R"({"ranges": {}})"), seqs, kinds, ids, "must not be an empty object");
    expectThrows(makeSpec(R"({"residueOffset": {}})"), seqs, kinds, ids, "must not be an empty object");
    expectThrows(makeSpec(R"({"residueOffset": {}, "residueMap": {"1": 1}})"), seqs, kinds, ids, "must not be an empty object");
    // Valid partial-chain keyed object on a 2-chain query still works.
    const std::string pdb2 = pdb +
        pdbAtom(3, " C1'", ' ', "  G", 'B', "   1", ' ', 3.0, 0.0, 0.0, "  1.00");
    const auto ok = lf::mapRnaTemplate(
        lf::RnaTemplateSpec{pdb2, "t2.pdb", lf::parseJson(R"({"ranges": {"A": [[2, 2]]}})")},
        {"AC", "G"}, {"rna", "rna"}, {"A", "B"});
    assert(ok.coords.count({0, 1}) == 0 && ok.coords.count({0, 2}) == 1 && ok.coords.count({1, 1}) == 1);
  }

  std::cout << "nucleo_templates_safety_test: OK\n";
  return 0;
}
