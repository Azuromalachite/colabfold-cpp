// Offline regression. Optionally pass the pre-fix featurise binary to compare ordinary exports byte for byte.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_crosslinks_occupancy_test.cpp -ldl -o /tmp/bioemu2_crosslinks_occupancy_test
#include "bioemu2_export.h"
#include "folding_input.h"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>

using namespace lf;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
  try {
    std::string pattern = (fs::temp_directory_path() / "bioemu2_crosslinks_XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot make a temporary directory");
    const fs::path dir = pattern;
    struct Cleanup { fs::path path; ~Cleanup() { fs::remove_all(path); } } cleanup{dir};
    const auto raw = dir / "raw.json", prepared = dir / "prepared.json";
    const auto direct = dir / "direct", reference = dir / "reference", before = dir / "before";
    const std::string base = R"({"name":"h07","modelSeeds":[1],"dialect":"alphafold3","version":4,)"
                             R"("sequences":[{"protein":{"id":"A","sequence":"AKAKAKAK"}}])";
    auto dsso = [](const std::string& pairs) {
      return R"({"name":"DSSO","residue_pairs":[)" + pairs + "]}";
    };
    auto request = [&](const std::string& links) {
      input::write(raw, base + (links.empty() ? "" : R"(,"crosslinks":[)" + links + "]") + "}");
    };
    auto prepare = [&] { return input::prepare(raw, Args({"--family=bioemu2"})).job; };
    auto run = [](const fs::path& job, const fs::path& out) {
      auto result = exportBioemu2(Args({out.string(), "--job=" + job.string()}));
      result.entries.write(out.string());
      return result;
    };
    int failures = 0;
    auto expect = [&](bool ok, const std::string& what) {
      if (!ok) { std::cerr << "FAIL " << what << '\n'; ++failures; }
    };
    auto check = [&](const std::string& name, const std::string& links, size_t bridges, bool unchanged) {
      request(links);
      input::write(prepared, input::dump(prepare()));
      const auto got = run(raw, direct), want = run(prepared, reference);
      const auto info = parseJson(got.confidence);
      std::set<std::string> bridgeIds;
      int edges = 0;
      const auto& atoms = info.get("atoms")->a;
      for (const auto& atom : atoms) if (atom.a.at(3).s == "XL-DSSO") bridgeIds.insert(atom.a.at(1).s);
      for (const auto& bond : info.get("bonds")->a) for (const auto& end : bond.a) {
        const auto& atom = atoms.at((size_t)end.n).a;
        if (atom.at(1).s == "A" && atom.at(2).n == 2 && atom.at(4).s == "NZ") ++edges;
      }
      expect(bridgeIds.size() == bridges, name + ": bridge count");
      expect(info.get("tokens")->a.size() == 8 + 10 * bridges, name + ": token count");
      expect(edges == (bridges ? 1 : 0), name + ": covalent edges on K2.NZ");
      expect(got.confidence == want.confidence && got.pdb == want.pdb, name + ": prepared topology");
      if (unchanged && argc == 2) {
        int status;
        search::runCapture(search::shellQuote(argv[1]) + " bioemu2-featurise " + search::shellQuote(before.string())
                           + " --job=" + search::shellQuote(raw.string()), status);
        if (status) throw std::runtime_error("pre-fix featurise failed");
      }
      for (const auto* file : {"model.idx", "model.bin"}) {
        const auto bytes = readFile((direct / file).string());
        expect(bytes == readFile((reference / file).string()), name + ": prepared " + file);
        if (unchanged && argc == 2) expect(bytes == readFile((before / file).string()), name + ": pre-fix " + file);
      }
    };
    const std::string first = R"([["A",2],["A",4]])";
    check("plain", "", 0, true);
    check("single", dsso(first), 1, true);
    check("disjoint", dsso(first + R"(,[["A",6],["A",8]])"), 2, true);
    check("overlap", dsso(first + R"(,[["A",2],["A",8]])"), 1, false);
    check("duplicate", dsso(first + "," + first), 1, false);
    // The second end overlaps a previous entry. Dropping the pair must leave A8 free.
    check("reuse", dsso(first) + "," + dsso(R"([["A",8],["A",4]],[["A",6],["A",8]])"), 2, false);
    const auto interchain = bioemu2::jobFromAf3Json(parseJson(R"({
      "sequences":[{"protein":{"id":["A","B"],"sequence":"AK"}}],
      "crosslinks":[{"name":"DSSO","residue_pairs":[[["A",2],["B",2]]]}]})"));
    expect(interchain.bonds.size() == 2, "same residue number on different chains");

    request(dsso(R"([["A",2],["A",2]])"));
    for (bool viaPrepare : {false, true}) {
      bool refused = false;
      try {
        if (viaPrepare) prepare();
        else run(raw, direct);
      } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("A crosslink joins two different residues") != std::string::npos;
      }
      expect(refused, viaPrepare ? "prepare-input self-link" : "direct self-link");
    }
    if (failures) return 1;
    std::cout << "BioEmu2 crosslink occupancy and self-link tests passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
