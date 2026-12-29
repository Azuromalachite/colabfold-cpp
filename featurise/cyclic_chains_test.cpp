// Cyclic chains: the job's `cyclicChains` and an entry's `"cyclic": true` reach every family's featuriser as a period
// a token (cyclic.h), the wrap is colabfold-jax's, and every refusal names what is wrong. (It replaces
// af2_cyclic_chains_test.cpp, which held AlphaFold 2 to a refusal that said cyclic chains were Chai-1's alone.)
// g++ -std=c++17 -O1 -g -ffp-contract=off -pthread -fsanitize=address,undefined -fno-omit-frame-pointer featurise/cyclic_chains_test.cpp -ldl -o /tmp/cyclic_chains_test && /tmp/cyclic_chains_test
#include "af2_export.h"
#include "bioemu2_features.h"
#include "cyclic.h"
#include "ofold_features.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

static void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  out << s;
}

static void expectThrows(const std::function<void()>& fn, const std::string& want, const char* label) {
  try { fn(); }
  catch (const std::exception& e) {
    if (std::string(e.what()).find(want) != std::string::npos) return;
    std::fprintf(stderr, "FAIL %s: \"%s\" (expected \"%s\")\n", label, e.what(), want.c_str());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL %s: no refusal\n", label);
  std::exit(1);
}

static std::vector<int> intsOf(const lf::Entries& e, const std::string& name) {
  for (auto& x : e.list)
    if (x.name == name) {
      std::vector<int> v(x.size());
      std::memcpy(v.data(), x.data(), v.size() * 4);
      return v;
    }
  return {};
}

int main() {
  // the wrap: d - p * round(d / p), round half to even (jnp.round) - ColabDesign's add_cyclic_offset for every length
  for (int L : {2, 5, 6, 13, 14, 29, 64})
    for (int i = 0; i < L; ++i)
      for (int j = 0; j < L; ++j) {
        const int d = i - j, w = lf::cyclicOffset(d, L);
        // ColabDesign (bug_fix=True): c = |d| > L/2 ? ... the shortest signed way round, ties kept even
        assert(std::abs(w) * 2 <= L);
        assert(((w - d) % L) == 0);
        if (std::abs(w) * 2 == L) assert((int)std::nearbyint((double)d / L) % 2 == 0);
      }
  assert(lf::cyclicOffset(28, 29) == -1 && lf::cyclicOffset(-28, 29) == 1 && lf::cyclicOffset(5, 0) == 5);

  // the reader: an entry's flag, the job's list, and the union of both
  {
    auto job = lf::jobFromJson(R"({"dialect":"alphafold3","version":1,"name":"c","modelSeeds":[1],
      "sequences":[{"protein":{"id":"A","sequence":"GRCTKSIPPICFPD","cyclic":true}},{"protein":{"id":"B","sequence":"ACDEF"}},
                   {"rna":{"id":"C","sequence":"ACGU"}},{"ligand":{"id":"D","ccdCodes":["ATP"]}}],"cyclicChains":["C"]})");
    auto x = lf::expandEntities(job.entities);
    assert((x.polymerCyclic == std::vector<char>{1, 0, 1}));
    auto period = lf::cyclicPeriods({0, 0, 1, 2, -1}, {1, 2, 1, 1, 1}, x.polymerCyclic);
    assert((period == std::vector<int>{2, 2, 0, 1, 0}));
    assert(lf::cyclicPeriods({0, 1}, {1, 1}, {0, 0}).empty());    // nothing cyclic: no period at all
  }
  auto job = [](const std::string& extra, const std::string& entry = "") {
    return std::string(R"({"dialect":"alphafold3","version":1,"name":"c","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF")")
           + entry + R"(}},{"protein":{"id":["B","C"],"sequence":"GGG"}},{"ligand":{"id":"L","ccdCodes":["ATP"]}}])" + extra + "}";
  };
  expectThrows([&] { lf::jobFromJson(job(R"(,"cyclicChains":"A")")); }, "cyclicChains is a list of chain ids", "list");
  expectThrows([&] { lf::jobFromJson(job(R"(,"cyclicChains":[1])")); }, "cyclicChains: chain id 1 is not a string", "string");
  expectThrows([&] { lf::jobFromJson(job(R"(,"cyclicChains":["Z"])")); }, "cyclicChains: no chain \"Z\" in this job", "unknown");
  expectThrows([&] { lf::jobFromJson(job(R"(,"cyclicChains":["L"])")); }, "chain L is a ligand; only a protein", "ligand");
  expectThrows([&] { lf::jobFromJson(job(R"(,"cyclicChains":["B"])")); }, "names some of the copies B, C and not the others", "copies");
  expectThrows([&] { lf::jobFromJson(job("", R"(,"cyclic":"yes")")); }, "cyclic is true or false", "bool");
  {
    auto x = lf::expandEntities(lf::jobFromJson(job(R"(,"cyclicChains":["B","C"])")).entities);
    assert((x.polymerCyclic == std::vector<char>{0, 1, 1}));
  }

  // AlphaFold 2: ColabFold's add_cyclic_offset, written as a period and a chain a residue
  const fs::path tmp = fs::temp_directory_path() / ("cyclic_test_" + std::to_string(getpid()));
  fs::create_directories(tmp / "w");
  writeFile(tmp / "w/model.idx", "");
  writeFile(tmp / "w/model.bin", "");
  auto af2 = [&](const std::string& json) {
    writeFile(tmp / "job.json", json);
    lf::Args a({(tmp / "out").string(), "--weights=" + (tmp / "w").string(), "--job=" + (tmp / "job.json").string()});
    return lf::exportAf2(a);
  };
  const std::string two = R"({"name":"c","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"ACDEF")";
  {
    auto out = af2(two + R"(}},{"protein":{"id":"B","sequence":"GGG"}}],"cyclicChains":["A"]})");
    assert((intsOf(out.entries, "cyclic_period") == std::vector<int>{5, 5, 5, 5, 5, 0, 0, 0}));
    assert((intsOf(out.entries, "cyclic_chain") == std::vector<int>{0, 0, 0, 0, 0, 1, 1, 1}));
  }
  {
    auto out = af2(two + R"(}}],"cyclicChains":[]})");
    assert(intsOf(out.entries, "cyclic_period").empty() && intsOf(out.entries, "cyclic_chain").empty());
  }

  // OFold and BioEmu2 read jobs of their own
  {
    auto in = lf::ofold::inputFromJob(R"({"dialect":"alphafold3","cyclicChains":["B"],"sequences":[
      {"protein":{"id":"A","sequence":"AA","cyclic":true}},{"protein":{"id":"B","sequence":"AAA"}},{"protein":{"id":"C","sequence":"AA"}}]})");
    assert(in.chains[0].cyclic && in.chains[1].cyclic && !in.chains[2].cyclic);
    expectThrows([&] { lf::ofold::inputFromJob(R"({"dialect":"alphafold3","cyclicChains":["Z"],"sequences":[{"protein":{"id":"A","sequence":"AA"}}]})"); },
                 "cyclicChains names no chain", "ofold unknown");
    expectThrows([&] { lf::ofold::inputFromJob(R"({"dialect":"alphafold3","sequences":[{"protein":{"id":"A","sequence":"AA","cyclic":"true"}}]})"); },
                 "cyclic must be boolean", "ofold bool");
  }
  {
    auto j = lf::bioemu2::jobFromAf3Json(lf::parseJson(R"({"cyclicChains":["B"],"sequences":[
      {"protein":{"id":"A","sequence":"ACDEF","cyclic":true}},{"protein":{"id":"B","sequence":"GG"}},{"protein":{"id":"C","sequence":"GG"}}]})"));
    assert(j.chains[0].cyclic && j.chains[1].cyclic && !j.chains[2].cyclic);
    // BioEmu2 is told of a ring by its head-to-tail bond (ringBonds), not by a wrapped offset
    const auto rings = lf::bioemu2::ringBonds(j);
    assert(rings.size() == 2);
    assert(rings[0].first.chain == "A" && rings[0].first.residue == 5 && rings[0].first.atom == "C");
    assert(rings[0].second.chain == "A" && rings[0].second.residue == 1 && rings[0].second.atom == "N");
    assert(rings[1].first.chain == "B" && rings[1].first.residue == 2 && rings[1].second.residue == 1);
    auto rna = lf::bioemu2::jobFromAf3Json(lf::parseJson(R"({"cyclicChains":["R"],"sequences":[{"rna":{"id":"R","sequence":"GGAC"}}]})"));
    const auto ringR = lf::bioemu2::ringBonds(rna);
    assert(ringR.size() == 1 && ringR[0].first.atom == "O3'" && ringR[0].first.residue == 4 && ringR[0].second.atom == "P");
    expectThrows([&] { lf::bioemu2::ringBonds(lf::bioemu2::jobFromAf3Json(lf::parseJson(R"({"sequences":[{"protein":{"id":"A","sequence":"G","cyclic":true}}]})"))); },
                 "has one residue; a ring needs two", "bioemu2 one residue");
    expectThrows([&] { lf::bioemu2::jobFromAf3Json(lf::parseJson(R"({"cyclicChains":["Z"],"sequences":[{"protein":{"id":"A","sequence":"AC"}}]})")); },
                 "cyclicChains names no chain", "bioemu2 unknown");
    expectThrows([&] { lf::bioemu2::jobFromAf3Json(lf::parseJson(R"({"cyclicChains":"A","sequences":[{"protein":{"id":"A","sequence":"AC"}}]})")); },
                 "cyclicChains is a list", "bioemu2 list");
  }
  fs::remove_all(tmp);
  std::printf("cyclic_chains_test: ok\n");
  return 0;
}
