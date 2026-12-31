// Standalone regression test for ccdTemplate float32 overflow/non-finite coords,
// dropAtoms / featurise SMILES template vector/bond bounds, and chainLetterAt(INT_MAX) UB
// in featurise/bioemu2_features.h.
// Build and run from repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/bioemu2_features_template_bounds_test.cpp -o /tmp/bioemu2_tpl_test && /tmp/bioemu2_tpl_test
#include "bioemu2_features.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::bioemu2;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void expectRuntimeErrorMsg(const std::function<void()>& fn, const std::string& expectedSubstr, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find(expectedSubstr) == std::string::npos) {
      std::fprintf(stderr, "FAIL (%s): unexpected error message: '%s' (expected substring '%s')\n",
                   label, msg.c_str(), expectedSubstr.c_str());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error containing '%s'\n", label, expectedSubstr.c_str());
  std::exit(1);
}

std::string makeCcd(const std::vector<std::array<std::string, 4>>& rows) {
  std::string out =
      "data_TST\n"
      "_chem_comp.id TST\n"
      "loop_\n"
      "_chem_comp_atom.atom_id\n"
      "_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n"
      "_chem_comp_atom.model_Cartn_x\n"
      "_chem_comp_atom.model_Cartn_y\n"
      "_chem_comp_atom.model_Cartn_z\n";
  for (const auto& r : rows) {
    out += r[0] + " C 0 " + r[1] + " " + r[2] + " " + r[3] + "\n";
  }
  return out;
}

Template makeValidTemplate() {
  Template t;
  t.names = {"C1", "C2"};
  t.element = {6, 6};
  t.charge = {0.0, 0.0};
  t.coords = {-0.75f, 0.f, 0.f, 0.75f, 0.f, 0.f};
  t.bonds = {{0, 1}};
  return t;
}

}  // namespace

int main() {
  // 1. ccdTemplate float32 coordinate range and centered overflow guards
  {
    const std::string cif1e40 = makeCcd({{"C1", "1e40", "0", "0"}, {"C2", "-1e40", "0", "0"}});
    expectRuntimeErrorMsg([&] { (void)ccdTemplate(cif1e40, "TST"); },
                          "TST: atom C1 has out-of-range coordinate 1e40",
                          "ccdTemplate +/-1e40");

    const std::string cif1e308 = makeCcd({{"C1", "1e308", "0", "0"}, {"C2", "1e308", "0", "0"}});
    expectRuntimeErrorMsg([&] { (void)ccdTemplate(cif1e308, "TST"); },
                          "TST: atom C1 has out-of-range coordinate 1e308",
                          "ccdTemplate 1e308+1e308");

    // All input coordinates are <= FLT_MAX, but centered (3e38 - (-1.5e38) = 4.5e38) overflows float32.
    const std::string cifCentered = makeCcd({
        {"C1", "3e38", "0", "0"},
        {"C2", "-3e38", "0", "0"},
        {"C3", "-3e38", "0", "0"},
        {"C4", "-3e38", "0", "0"},
    });
    expectRuntimeErrorMsg([&] { (void)ccdTemplate(cifCentered, "TST"); },
                          "TST: atom C1 centred coordinate overflows float32",
                          "ccdTemplate centered overflow");

    // Positive boundary controls: symmetric +/-3e38 and ordinary coordinates produce finite float32 values.
    const std::string cifBoundaryOk = makeCcd({{"C1", "3e38", "0", "0"}, {"C2", "-3e38", "0", "0"}});
    const Template tBound = ccdTemplate(cifBoundaryOk, "TST");
    require(tBound.coords.size() == 6 && std::isfinite(tBound.coords[0]) && std::isfinite(tBound.coords[3]),
            "ccdTemplate symmetric +/-3e38 stays finite");

    const std::string cifNormal = makeCcd({{"C1", "0.0", "0.0", "0.0"}, {"C2", "1.5", "0.0", "0.0"}});
    const Template tNorm = ccdTemplate(cifNormal, "TST");
    require(tNorm.coords.size() == 6 && std::fabs(tNorm.coords[0] + 0.75f) < 1e-6f &&
                std::fabs(tNorm.coords[3] - 0.75f) < 1e-6f,
            "ccdTemplate normal centering");
  }

  // 2. dropAtoms template vector and bond bounds
  {
    {
      Template t = makeValidTemplate();
      t.element.pop_back();
      expectRuntimeErrorMsg([&] { (void)dropAtoms(t, {}); },
                            "BioEmu2: dropAtoms template: element count (1) is smaller than atom count (2)",
                            "dropAtoms short element");
    }
    {
      Template t = makeValidTemplate();
      t.charge.pop_back();
      expectRuntimeErrorMsg([&] { (void)dropAtoms(t, {}); },
                            "BioEmu2: dropAtoms template: charge count (1) is smaller than atom count (2)",
                            "dropAtoms short charge");
    }
    {
      Template t = makeValidTemplate();
      t.coords.resize(3);
      expectRuntimeErrorMsg([&] { (void)dropAtoms(t, {}); },
                            "BioEmu2: dropAtoms template: coordinate count (3) is smaller than required 6",
                            "dropAtoms short coords");
    }
    {
      Template t = makeValidTemplate();
      t.bonds = {{-1, 0}};
      expectRuntimeErrorMsg([&] { (void)dropAtoms(t, {}); },
                            "BioEmu2: dropAtoms template: bond 0 (-1, 0) out of range for 2 atoms",
                            "dropAtoms negative bond endpoint");
    }
    {
      Template t = makeValidTemplate();
      t.bonds = {{0, 2}};
      expectRuntimeErrorMsg([&] { (void)dropAtoms(t, {}); },
                            "BioEmu2: dropAtoms template: bond 0 (0, 2) out of range for 2 atoms",
                            "dropAtoms oob bond endpoint");
    }
    {
      Template t;
      t.names = {"C1", "C2", "C3"};
      t.element = {6, 6, 6};
      t.charge = {0.0, 0.0, 0.0};
      t.coords = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 0.f, 0.f};
      t.bonds = {{0, 1}, {0, 2}};
      const Template kept = dropAtoms(t, {"C2"});
      require(kept.names.size() == 2 && kept.bonds.size() == 1 &&
                  kept.bonds[0].first == 0 && kept.bonds[0].second == 1,
              "dropAtoms positive control remaps remaining bond");
    }
  }

  // 3. featurise SMILES template vector and bond bounds
  {
    const lf::Json j = lf::parseJson(R"({"sequences":[{"ligand":{"id":"L","smiles":"CC"}}]})");
    const Job job = jobFromAf3Json(j);
    const CcdReader ccd = [](const std::string&) { return std::string{}; };

    {
      Template t = makeValidTemplate();
      t.element.pop_back();
      std::map<std::string, Template> smiles = {{"L", t}};
      expectRuntimeErrorMsg([&] { (void)featurise(job, ccd, "structure", nullptr, smiles); },
                            "BioEmu2: SMILES chain L template: element count (1) is smaller than atom count (2)",
                            "featurise SMILES short element");
    }
    {
      Template t = makeValidTemplate();
      t.charge.pop_back();
      std::map<std::string, Template> smiles = {{"L", t}};
      expectRuntimeErrorMsg([&] { (void)featurise(job, ccd, "structure", nullptr, smiles); },
                            "BioEmu2: SMILES chain L template: charge count (1) is smaller than atom count (2)",
                            "featurise SMILES short charge");
    }
    {
      Template t = makeValidTemplate();
      t.coords.resize(3);
      std::map<std::string, Template> smiles = {{"L", t}};
      expectRuntimeErrorMsg([&] { (void)featurise(job, ccd, "structure", nullptr, smiles); },
                            "BioEmu2: SMILES chain L template: coordinate count (3) is smaller than required 6",
                            "featurise SMILES short coords");
    }
    {
      Template t = makeValidTemplate();
      t.bonds = {{-1, 1}};
      std::map<std::string, Template> smiles = {{"L", t}};
      expectRuntimeErrorMsg([&] { (void)featurise(job, ccd, "structure", nullptr, smiles); },
                            "BioEmu2: SMILES chain L template: bond 0 (-1, 1) out of range for 2 atoms",
                            "featurise SMILES negative bond");
    }
    {
      Template t = makeValidTemplate();
      t.bonds = {{0, 2}};
      std::map<std::string, Template> smiles = {{"L", t}};
      expectRuntimeErrorMsg([&] { (void)featurise(job, ccd, "structure", nullptr, smiles); },
                            "BioEmu2: SMILES chain L template: bond 0 (0, 2) out of range for 2 atoms",
                            "featurise SMILES oob bond");
    }
    {
      std::map<std::string, Template> smiles = {{"L", makeValidTemplate()}};
      const Features f = featurise(job, ccd, "structure", nullptr, smiles);
      require(f.atoms == 2 && f.tokens == 2 && f.bondIndex.size() == 1 &&
                  f.floats.at("token_bonds")[1] == 1.f && f.floats.at("token_bonds")[2] == 1.f,
              "featurise SMILES positive control");
    }
  }

  // 4. chainLetterAt signed int32 overflow guard at INT_MAX
  {
    require(chainLetterAt(-1).empty(), "chainLetterAt(-1)");
    require(chainLetterAt(0) == "A", "chainLetterAt(0)");
    require(chainLetterAt(25) == "Z", "chainLetterAt(25)");
    require(chainLetterAt(26) == "AA", "chainLetterAt(26)");
    require(chainLetterAt(INT_MAX - 1) == "FXSHRXW", "chainLetterAt(INT_MAX - 1)");
    require(chainLetterAt(INT_MAX) == "FXSHRXX", "chainLetterAt(INT_MAX)");
  }

  std::printf("bioemu2_features_template_bounds_test: ok\n");
  return 0;
}
