// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/r4_hardening_followup_test.cpp -o /tmp/r4_hardening_followup_test && /tmp/r4_hardening_followup_test
#include "af2_export.h"
#include "af3_export.h"
#include "featurise.h"
#include "templates.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

static void expectThrowsContaining(const std::function<void()>& fn, const char* needle, const char* what) {
  bool threw = false;
  std::string msg;
  try {
    fn();
  } catch (const std::exception& e) {
    threw = true;
    msg = e.what();
  }
  if (!threw || msg.find(needle) == std::string::npos) {
    std::fprintf(stderr, "expected throw containing \"%s\" for %s, got: %s\n",
                 needle, what, threw ? msg.c_str() : "(no exception)");
    assert(false);
  }
}

int main() {
  // 1. One-token modified residues must never offset past span.from in atomizedBackboneBonds modes 1 & 2.
  auto mkAtom = [](const char* name, int elem, double x, double y, double z) {
    lf::CompAtom a;
    a.name = name; a.element = elem; a.x = x; a.y = y; a.z = z;
    return a;
  };
  lf::Component modWithC;
  modWithC.code = "MOD";
  modWithC.atoms = {
      mkAtom("N", 7, -1.0, 0.0, 0.0),
      mkAtom("CA", 6, 0.0, 0.0, 0.0),
      mkAtom("C", 6, 1.0, 0.0, 0.0),
      mkAtom("O", 8, 1.5, 1.0, 0.0),
  };
  modWithC.bonds = {{0, 1, 1}, {1, 2, 1}, {2, 3, 2}};

  lf::Component modNoC;
  modNoC.code = "NOC";
  modNoC.atoms = {
      mkAtom("N", 7, -1.0, 0.0, 0.0),
      mkAtom("CA", 6, 0.0, 0.0, 0.0),
      mkAtom("CB", 6, 0.0, 1.0, 0.0),
  };
  modNoC.bonds = {{0, 1, 1}, {1, 2, 1}};

  {
    lf::FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifiedAsOneToken = true;
    o.modifications = {{0, 1, modWithC}};
    auto b = lf::featuriseProtein("AA", o);
    assert(b.tokens == 2);
    assert(b.bondMatrix[0 * b.tokens + 1] == 1);
    assert(b.bondMatrix[1 * b.tokens + 0] == 1);
  }
  {
    lf::FeaturiseOptions o;
    o.atomizedBackboneBonds = 1;
    o.modifiedAsOneToken = true;
    o.modifications = {{0, 1, modNoC}};
    auto b = lf::featuriseProtein("AA", o);
    assert(b.tokens == 2);
    assert(b.bondMatrix[0 * b.tokens + 1] == 0);
  }
  {
    lf::FeaturiseOptions o;
    o.atomizedBackboneBonds = 2;
    o.modifiedAsOneToken = true;
    o.modifications = {{0, 1, modWithC}, {0, 2, modWithC}};
    auto b = lf::featuriseProtein("AA", o);
    assert(b.tokens == 2);
    assert(b.bondMatrix[0 * b.tokens + 1] == 1);
  }

  // 2. parseCifAtoms & buildTemplate must reject trailing garbage in Cartn_* / occupancy while keeping "?" valid.
  const std::string badCartn =
      "data_j\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "ATOM CA ALA A 1 42junk 0.0 0.0\n";
  expectThrowsContaining([&]() { (void)lf::parseCifAtoms(badCartn); }, "Cartn_x", "parseCifAtoms bad Cartn_x");
  expectThrowsContaining([&]() {
    lf::BuildOptions bo;
    bo.text = badCartn;
    bo.query = "A";
    (void)lf::buildTemplate(bo);
  }, "Cartn_x", "buildTemplate bad Cartn_x");

  const std::string badOcc =
      "data_j\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM CA ALA A 1 0.0 0.0 0.0 1.0junk\n";
  expectThrowsContaining([&]() { (void)lf::parseCifAtoms(badOcc); }, "occupancy", "parseCifAtoms bad occupancy");

  const std::string missingCartn =
      "data_ok\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "ATOM CA ALA A 1 ? . 0.0 ?\n";
  {
    auto atoms = lf::parseCifAtoms(missingCartn);
    assert(atoms.size() == 1 && std::isnan(atoms[0].x) && std::isnan(atoms[0].y) && atoms[0].occupancy == 0.0);
  }

  // 3. --template-search-chains validates chain indices before requiring --search in both AF2 and AF3 exporters.
  const std::string fakeWeights = "/tmp/opencode_af2_fake_weights_test";
  (void)mkdir(fakeWeights.c_str(), 0755);
  {
    std::ofstream f(fakeWeights + "/model.idx");
    f << "m meta/multimer 0\n";
  }
  for (const char* bad : {"--template-search-chains=1e30", "--template-search-chains=2147483647"}) {
    expectThrowsContaining([&]() {
      lf::Args a({"--no-weights", "--family=af3", "--sequence=ACDE", bad});
      (void)lf::exportAf3(a);
    }, "invalid chain index", "exportAf3 invalid --template-search-chains");
    expectThrowsContaining([&]() {
      lf::Args a({"--weights=" + fakeWeights, "--sequence=ACDE", bad});
      (void)lf::exportAf2(a);
    }, "is not a chain number", "exportAf2 invalid --template-search-chains");
  }
  (void)unlink((fakeWeights + "/model.idx").c_str());
  (void)rmdir(fakeWeights.c_str());

  std::printf("r4_hardening_followup_test: ok\n");
  return 0;
}
