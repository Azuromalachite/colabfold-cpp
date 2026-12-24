// Offline starting-frame regressions. No external CCD, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_propagate_frame_test.cpp -ldl -o /tmp/bioemu2_propagate_frame_test
#include "bioemu2_export.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace lf;

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) { std::cerr << "FAIL " << what << '\n'; ++failures; }
}

std::vector<float> tensor(const Entries& entries, const std::string& name) {
  for (const auto& e : entries.list) if (e.name == name) {
    std::vector<float> values(e.size());
    std::memcpy(values.data(), e.data(), e.size() * sizeof(float));
    return values;
  }
  throw std::runtime_error("missing " + name);
}

const std::string header =
    "data_frame\nloop_\n_atom_site.group_PDB\n_atom_site.label_asym_id\n_atom_site.auth_asym_id\n"
    "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.label_atom_id\n"
    "_atom_site.Cartn_x\n_atom_site.Cartn_y\n";
const std::string withZ = header + "_atom_site.Cartn_z\n";
const char* names[] = {"N", "CA", "C", "O"};

std::string block(const std::string& ids, int x, const std::string& z = "0.000", const std::string& seq = "1 1") {
  std::string rows;
  for (int i = 0; i < 4; ++i)
    rows += "ATOM " + ids + " " + seq + " " + names[i] + " " + std::to_string(x + i) + " 0"
          + (z.empty() ? "" : " " + (i == 0 ? z : "1")) + "\n";
  return rows;
}

std::string pdb(int r, int x, const char* code = "GLY", bool het = false, int first = 0, int end = 4, char chain = 'A') {
  std::string rows;
  for (int i = first; i < end; ++i) {
    char line[100];
    std::snprintf(line, sizeof line, "%s%5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f\n",
                  het ? "HETATM" : "ATOM  ", x + i, names[i], code, chain, r, double(x + i), 0., 1.);
    rows += line;
  }
  return rows;
}

void check(const std::string& dir) {
  const std::string job = dir + "/job.json";
  auto run = [&](const std::string& file, const std::string& frame, const std::string& input) {
    std::string path = dir + "/" + file;
    std::ofstream(path) << frame;
    std::string arg = "--sequence=" + input;
    if (input.front() == '{') { std::ofstream(job) << input; arg = "--job=" + job; }
    return exportBioemu2(Args({dir + "/out", arg, "--propagate-from=" + path})).entries;
  };
  auto reject = [&](const std::string& file, const std::string& frame, const std::string& input,
                    const std::string& reason = "") {
    try { run(file, frame, input); }
    catch (const std::runtime_error& e) {
      expect(std::string(e.what()).find(reason) != std::string::npos, file + ": " + e.what());
      return;
    }
    expect(false, file + " accepted");
  };

  // H02: order and choice of a consistent chain namespace must not change the source atoms.
  const std::string a = block("A B", 10), b = block("B C", 30);
  const auto ab = run("alias_AB.cif", withZ + a + b, "G:G");
  const auto ba = run("alias_BA.cif", withZ + b + a, "G:G");
  const auto auth = run("auth.cif", withZ + a + b, R"({"sequences":[{"protein":{"id":["B","C"],"sequence":"G"}}]})");
  for (auto key : {"x0", "coords_cond"}) {
    const auto v = tensor(ab, key);
    expect(v == tensor(ba, key) && v == tensor(auth, key), std::string("chain order / namespace in ") + key);
    for (int i = 0; i < 12; i += 3) expect(v.at(i + 12) - v.at(i) == 20, "20 A separation");
  }
  reject("swapped.cif", withZ + a + block("B A", 30), "G:G", "ambiguous");
  reject("coincident.cif", withZ + a + block("B A", 10), "G:G", "ambiguous");
  reject("shared_auth.cif", withZ + block("X A", 10) + block("Y A", 30), "G", "ambiguous");
  reject("same_source.cif", withZ + a, "G:G");
  reject("mixed_ids.cif", withZ + a + b, R"({"sequences":[{"protein":{"id":["A","C"],"sequence":"G"}}]})");
  reject("shared_label.cif", withZ + block("X A", 10) + block("X B", 30), "G:G");
  reject("same_residue.cif", withZ + a + block("A B", 30, "0", "1 2"), "GG");

  // H03: the entire chain uses either [2,3] or [1,2], even with a water at the missing number.
  const std::string gg = R"({"sequences":[{"protein":{"id":"A","sequence":"GG"}}],"residueNumbering":{"A":[2,3]}})";
  const auto dense = pdb(1, 10) + pdb(2, 14);
  const auto numbered = pdb(2, 10) + pdb(3, 14);
  const auto expected = tensor(run("auth.pdb", numbered, gg), "x0");
  expect(expected.at(0) == 10 && expected.at(12) == 14, "author numbering");
  expect(tensor(run("dense.pdb", dense, gg), "x0") == expected, "dense numbering");
  expect(tensor(run("water.pdb", dense + pdb(3, 90, "HOH", true, 3), gg), "x0") == expected, "water fallback");
  expect(tensor(run("collision.pdb", numbered + pdb(2, 90, "HOH", true, 3), gg), "x0") == expected, "water overwrite");
  const auto chainB = pdb(1, 10, "GLY", false, 0, 4, 'B') + pdb(2, 14, "GLY", false, 0, 4, 'B');
  const auto two = run("two.pdb", numbered + chainB,
      R"({"sequences":[{"protein":{"id":["A","B"],"sequence":"GG"}}],"residueNumbering":{"A":[2,3],"B":[2,3]}})");
  const auto both = tensor(two, "x0");
  expect(std::equal(expected.begin(), expected.begin() + 24, both.begin()) &&
         std::equal(expected.begin(), expected.begin() + 24, both.begin() + 24), "independent chain numbering");
  const auto missingO = pdb(1, 10, "GLY", false, 0, 3);
  reject("missing.pdb", missingO, "G");
  reject("water_only.pdb", missingO + pdb(1, 90, "HOH", true, 3), "G");
  reject("wrong_comp.pdb", missingO + pdb(1, 90, "SEP", true, 3), "G");
  reject("partial.pdb", pdb(1, 10) + pdb(3, 14), gg);
  reject("conflict.pdb", dense + pdb(3, 18), gg, "ambiguous");
  reject("letter.pdb", pdb(1, 10), R"({"sequences":[{"protein":{"id":["AA","A"],"sequence":"G"}}]})");

  // The exporter writes explicitly modified polymer residues as HETATM, just like ligands.
  bioemu2::Features modified;
  for (int i = 0; i < 2; ++i) for (auto name : names) {
    modified.atomKeys.emplace_back("A", i + 1, name);
    modified.labels.push_back(i ? "SEP" : "MSE");
    modified.molType.push_back(bioemu2::MOL_PROTEIN);
  }
  const auto ptm = dir + "/ptm.pdb";
  std::ofstream(ptm) << pdb(1, 10, "MSE", true) << pdb(2, 14, "SEP", true);
  const auto coords = bioemu2x::propagationFrame(ptm, modified, [](const std::string&, int r) { return r; });
  expect(coords.size() == 24 && coords[0] == 10 && coords[12] == 14, "modified HETATM residues");

  // M04: validate the selected fields, not unrelated atoms. Zero really is a coordinate.
  reject("no_z.cif", header + block("A A", 10, ""), "G", "Cartn_z");
  for (auto z : {"?", ".", "''", "oops", "2x", "nan", "-inf", "1e39", "1e500"})
    reject("invalid_z.cif", withZ + block("A A", 10, z), "G", "Cartn_z");
  reject("extremes.cif", withZ + "ATOM A A 1 1 N 0 0 -3e38\nATOM A A 1 1 CA 0 0 3e38\n"
                                  "ATOM A A 1 1 C 0 0 3e38\nATOM A A 1 1 O 0 0 3e38\n", "G", "overflow");
  const auto zero = run("zero.cif", withZ + block("A A", 10) + block("X X", 30, "?"), "G");
  expect(tensor(zero, "x0").at(2) == 0 && tensor(zero, "coords_cond").at(2) == -0.75f, "zero and centering");
  for (auto bad : {"        ", "   3.0ab", "     NaN", "    1e39"})
    reject("invalid.pdb", pdb(1, 10).replace(38, 8, bad), "G");
  reject("short.pdb", pdb(1, 10).erase(53, 1), "G");

  // Alternate conformations (altLoc A/B) keep conformer A; same-conformer duplicates still fail.
  std::string altPdb = pdb(1, 10);
  altPdb[16] = 'A';
  std::string altB = pdb(1, 50, "GLY", false, 0, 1);
  altB[16] = 'B';
  expect(tensor(run("altloc.pdb", altPdb + altB, "G"), "x0").at(0) == 10, "PDB altLoc A over B");
  expect(tensor(run("altloc_ba.pdb", altB + altPdb, "G"), "x0").at(0) == 10, "PDB altLoc A over earlier B");
  reject("dup_same_alt.pdb", pdb(1, 10) + pdb(1, 50, "GLY", false, 0, 1), "G", "duplicate");
  const std::string cifAlt = withZ + "_atom_site.label_alt_id\n"
      "ATOM A A 1 1 N 50 0 1 B\nATOM A A 1 1 N 10 0 1 A\n"
      "ATOM A A 1 1 CA 11 0 1 .\nATOM A A 1 1 C 12 0 1 .\nATOM A A 1 1 O 13 0 1 .\n";
  expect(tensor(run("altloc.cif", cifAlt, "G"), "x0").at(0) == 10, "mmCIF label_alt_id A over B");
}
}  // namespace

int main() {
  std::string dir = (std::filesystem::temp_directory_path() / "bioemu2_frame_XXXXXX").string();
  if (!mkdtemp(dir.data())) return 1;
  try { check(dir); }
  catch (const std::exception& e) { expect(false, e.what()); }
  std::filesystem::remove_all(dir);
  if (failures) return 1;
  std::cout << "BioEmu2 propagation frame tests passed\n";
}
