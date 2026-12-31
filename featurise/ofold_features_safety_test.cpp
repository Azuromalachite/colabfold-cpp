// Offline regression test for OFold input/CLI bounds and memory safety (featurise/ofold_features.h).
//
//   c++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread featurise/ofold_features_safety_test.cpp -ldl -o /tmp/ofold_features_safety_test
//   /tmp/ofold_features_safety_test
#include "ofold_features.h"

#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

static std::string quote(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o + "\"";
}

// Asserts that fn() refuses with a std::runtime_error whose message holds `needle`, and returns that message.
// `needle` is a stable fragment of the guard's own refusal text, not the label: a bare "it threw something"
// assertion passes on any unrelated refusal and so pins no guard. It is a required argument for that reason.
// `label` stays what it was: the name printed when the case fails.
template <class F>
static std::string expectThrow(F&& fn, const char* label, const char* needle) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find(needle) == std::string::npos) {
      std::cerr << "FAIL [" << label << "]: expected a std::runtime_error holding \"" << needle << "\", got \"" << msg
                << "\"\n";
      std::exit(1);
    }
    return msg;
  }
  std::cerr << "FAIL [" << label << "]: expected std::runtime_error, got none\n";
  std::exit(1);
}

static std::string fixturePath(const char* name) {
  namespace fs = std::filesystem;
  fs::path fixtures = fs::path(__FILE__).parent_path() / "fixtures/ccd";
  if (!fs::is_directory(fixtures))
    fixtures = fs::is_directory("fixtures/ccd") ? fs::path("fixtures/ccd") : fs::path("featurise/fixtures/ccd");
  const std::string text = slurp((fixtures / name).string());
  if (text.empty()) throw std::runtime_error(std::string("missing fixture ") + name);
  return text;
}

int main(int argc, char** argv) {
  int only = 0;
  if (argc > 1) only = std::atoi(argv[1]);
  auto runCase = [&](int id) { return only == 0 || only == id; };

  const std::string gly = fixturePath("GLY.cif");
  const std::string gol = fixturePath("GOL.cif");
  const std::string ccdText = gly + gol;

  // Case 1: Empty id array [] with empty sequence -> previously OOB read on ids[0];
  // empty id array [] with non-empty sequence -> previously silently dropped the chain.
  if (runCase(1)) {
    const std::string jEmpty =
        R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":[],"sequence":""}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(jEmpty); }, "empty_id_empty_seq", "a protein entry has no id");

    const std::string jDrop =
        R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":[],"sequence":"GGG"}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(jDrop); }, "empty_id_nonempty_seq", "a protein entry has no id");
  }

  // Case 2: Malformed bondedAtomPairs (missing outer brackets / empty pair / truncated endpoint / non-array)
  // -> previously OOB reads on pairs->a[i].a[0..1] and e.a[0..2].
  if (runCase(2)) {
    const std::string base =
        R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"GGG"}},{"ligand":{"id":"L","ccdCodes":["GOL"]}}],)";
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[]]})"); }, "bond_empty_pair", "must be a pair of atoms");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[["A",1,"CA"]]})"); }, "bond_flat_pair", "must be a pair of atoms");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A",1],["L",1,"C1"]]]})"); }, "bond_short_endpoint", "atom must be [chain, residue, atom]");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[["A:1:CA","L:1:C1"]]})"); }, "bond_string_endpoint", "atom must be [chain, residue, atom]");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":{}})"); }, "bond_non_array", "bondedAtomPairs must be a list");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A",1e20,"CA"],["L",1,"C1"]]]})"); }, "bond_overflow_res", "atom must be [chain, residue, atom]");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A","1","CA"],["L",1,"C1"]]]})"); }, "bond_string_res", "atom must be [chain, residue, atom]");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A",1.5,"CA"],["L",1,"C1"]]]})"); }, "bond_frac_res", "atom must be [chain, residue, atom]");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A",0,"CA"],["L",1,"C1"]]]})"); }, "bond_zero_res", "atom must be [chain, residue, atom]");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A",1,"CA"],["L",1,"C1"]]],"bondedAtomTypes":"covale"})"); }, "bond_types_non_array", "bondedAtomTypes must match bondedAtomPairs");
    expectThrow([&] { (void)lf::ofold::inputFromJob(base + R"("bondedAtomPairs":[[["A",1,"CA"],["L",1,"C1"]]],"bondedAtomTypes":[]})"); }, "bond_types_size_mismatch", "bondedAtomTypes must match bondedAtomPairs");
  }

  // Case 3: Malformed templates (non-array queryIndices/templateIndices, non-int / overflow indices, non-object entry)
  if (runCase(3)) {
    const std::string pre = R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"GGGGG","templates":)";
    const std::string post = R"(}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"({})" + post); }, "templates_non_array", "OFold: templates must be a list");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([123])" + post); }, "template_non_object", "each template must be a JSON object");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([{"mmcif":"data_t\n","queryIndices":"bad","templateIndices":"bad"}])" + post); }, "template_indices_non_array", "queryIndices and templateIndices, two lists of one length");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([{"mmcif":"data_t\n","queryIndices":[1e20],"templateIndices":[0]}])" + post); }, "template_q_overflow", "must hold whole numbers from 0");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([{"mmcif":"data_t\n","queryIndices":[0],"templateIndices":[1e20]}])" + post); }, "template_s_overflow", "must hold whole numbers from 0");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([{"mmcif":"data_t\n","queryIndices":["0"],"templateIndices":[0]}])" + post); }, "template_q_string", "must hold whole numbers from 0");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([{"mmcif":"data_t\n","queryIndices":[-1],"templateIndices":[0]}])" + post); }, "template_q_negative", "must hold whole numbers from 0");
    expectThrow([&] { (void)lf::ofold::inputFromJob(pre + R"([{"mmcif":42,"queryIndices":[0],"templateIndices":[0]}])" + post); }, "template_mmcif_non_string", "a template needs an inline mmcif string");
  }

  // Case 4: --max-msa > INT32_MAX overflow UB and featurise(..., maxMsaRows <= 0) OOB write on empty token buffer.
  if (runCase(4)) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("ofold_safety_test_" + std::to_string(getpid()));
    fs::create_directories(dir);
    const std::string jobPath = (dir / "job.json").string();
    const std::string jobJson =
        R"({"dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"GGGGG","unpairedMsa":">q\nGGGGG\n>h\nGGGGG\n"}}],"userCCD":)" +
        quote(ccdText) + "}";
    {
      std::ofstream out(jobPath);
      out << jobJson;
    }
    expectThrow([&] {
      (void)lf::exportOfold(lf::Args({"out", "--no-weights", "--family=ofold", "--max-msa=3000000000", "--job=" + jobPath}));
    }, "max_msa_overflow", "--max-msa=3000000000:");

    lf::ofold::Input in = lf::ofold::inputFromJob(jobJson);
    lf::ofold::CcdSource ccd(lf::Args({"out"}));
    ccd.addUser(in.userCcd);
    expectThrow([&] { (void)lf::ofold::featurise(in, ccd, 0); }, "featurise_max_msa_zero", "maxMsaRows must be at least 1");
    expectThrow([&] { (void)lf::ofold::featurise(in, ccd, -5); }, "featurise_max_msa_neg", "maxMsaRows must be at least 1");
    fs::remove_all(dir);
  }

  // Case 5: CcdSource::addUser fallback code parsing with leading whitespace before data_<code>
  // (when _chem_comp.id is omitted, previously sliced block.substr(5, ...) -> "a_MYL").
  if (runCase(5)) {
    std::string indented = "  data_MYL\n";
    // Strip _chem_comp.id from GOL fixture so fallback header parsing is exercised.
    std::istringstream ss(gol);
    for (std::string line; std::getline(ss, line);) {
      if (line.rfind("data_", 0) == 0 || line.find("_chem_comp.id") != std::string::npos) continue;
      indented += line + "\n";
    }
    lf::ofold::CcdSource ccd(lf::Args({"out"}));
    ccd.addUser(indented);
    assert(ccd.user.count("MYL") == 1);
    const std::string got = ccd.text("MYL");
    assert(!got.empty() && got.find("data_MYL") != std::string::npos);
  }

  // Case 6: Non-string userCCD/unpairedMsa/pairedMsa, non-array modifications, and invalid modelSeeds.
  if (runCase(6)) {
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"userCCD":123,"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    }, "userccd_non_string", "userCCD must be mmCIF text");
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"modelSeeds":[-1],"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    }, "model_seed_negative", "modelSeeds must be whole numbers from 0");
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"modelSeeds":["bad"],"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    }, "model_seed_nan", "modelSeeds must be whole numbers from 0");
    for (const char* seed : {R"("")", R"(" ")", "null", "true", "[]", R"("1.5")", R"("-1")"})
      expectThrow([&] {
        (void)lf::ofold::inputFromJob(std::string(R"({"dialect":"alphafold3","version":2,"modelSeeds":[)") + seed +
                                      R"(],"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
      }, "model_seed_not_a_number", "modelSeeds must be whole numbers from 0");
    // FoldBench's jobs write their seeds as text, and every family reads the first of them.
    for (const char* seeds : {R"(["42","66"])", R"([42,66])", R"("42")", "42"}) {
      const auto in = lf::ofold::inputFromJob(std::string(R"({"dialect":"alphafold3","version":2,"modelSeeds":)") + seeds +
                                              R"(,"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
      assert(in.hasSeed && in.seed == 42.0);
    }
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"GGG","unpairedMsa":123}}]})");
    }, "unpaired_msa_non_string", "OFold: unpairedMsa must be a string");
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"GGG","pairedMsa":123}}]})");
    }, "paired_msa_non_string", "OFold: pairedMsa must be a string");
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"GGG","modifications":{}}}]})");
    }, "modifications_non_array", "modifications must be a list");
    expectThrow([&] {
      (void)lf::ofold::inputFromJob(
          R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"GGG","modifications":[{"ptmPosition":1}]}}]})");
    }, "modification_missing_code", "has no CCD code");
  }

  // Case 7: Valid positive control (bondedAtomPairs + bondedAtomTypes + modelSeeds + max-msa + userCCD) still succeeds.
  if (runCase(7)) {
    const std::string validJob =
        R"({"dialect":"alphafold3","version":2,"modelSeeds":[42],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"GGGGG","unpairedMsa":">q\nGGGGG\n>h\nGGGG-\n"}},)"
        R"({"ligand":{"id":"L","ccdCodes":["GOL"]}}],)"
        R"("bondedAtomPairs":[[["A",1,"CA"],["L",1,"C1"]],[["A",2,"CA"],["L",1,"C2"]]],)"
        R"("bondedAtomTypes":["covale","metalc"],"userCCD":)" +
        quote(ccdText) + "}";
    const lf::ofold::Input in = lf::ofold::inputFromJob(validJob);
    assert(in.hasSeed && in.seed == 42.0);
    assert(in.bonds.size() == 1);  // metalc skipped, covale kept
    lf::ofold::CcdSource ccd(lf::Args({"out"}));
    ccd.addUser(in.userCcd);
    const lf::ofold::Features F = lf::ofold::featurise(in, ccd, 4);
    assert(F.T == 11 && F.S == 2);
  }

  std::cout << "ofold_features_safety_test: ok\n";
  return 0;
}
