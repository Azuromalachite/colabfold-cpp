// OFold's native featuriser (ofold_features.h), offline: the interface the fold reads - its metadata, every
// `ofold.` entry, pdb.template's atom-index records - and its refusals. The features themselves are held to
// colabfold-jax's ofold_features.py field by field by colabfold-cuda's dev/tools/af3/ofold_batch_parity.py.
//
//   c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/ofold_features_test.cpp -ldl -o /tmp/ofold_features_test
//   (cd featurise && /tmp/ofold_features_test)
#include "ofold_features.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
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
template <class F> static std::string refusal(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}

int main() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("ofold_features_test_" + std::to_string(getpid()));
  fs::create_directories(dir);
  // three glycines and a glycerol, every component from the job's own userCCD (no network, no CCD file)
  fs::path fixtures = fs::path(__FILE__).parent_path() / "fixtures/ccd";
  if (!fs::is_directory(fixtures)) fixtures = fs::is_directory("fixtures/ccd") ? "fixtures/ccd" : "featurise/fixtures/ccd";
  auto fixture = [&](const char* name) {
    const std::string path = (fixtures / name).string();
    const std::string text = slurp(path);
    if (text.empty()) throw std::runtime_error("Missing or empty OFold fixture: " + path);
    return text;
  };
  const std::string gol = fixture("GOL.cif");
  const std::string ccd = fixture("GLY.cif") + gol;
  const std::string job = R"({"name": "t", "dialect": "alphafold3", "version": 2, "modelSeeds": [42], "sequences": [
      {"protein": {"id": "A", "sequence": "GGG"}}, {"ligand": {"id": "L", "ccdCodes": ["GOL"]}}], "userCCD": )" + quote(ccd) + "}";
  const std::string jobPath = (dir / "job.json").string();
  std::ofstream(jobPath) << job;
  const std::string out = (dir / "out").string();
  // a fold flag (--samples) passes: the standalone binary hands its whole command line to the featuriser
  lf::featuriseOfoldInto(lf::Args({out, "--no-weights", "--family=ofold", "--job=" + jobPath, "--samples=5"}), out);

  std::map<std::string, std::pair<char, long>> idx;
  std::map<std::string, double> meta;
  std::ifstream in(out + "/model.idx");
  for (std::string line; std::getline(in, line);) {
    std::istringstream w(line);
    std::string kind, name;
    w >> kind >> name;
    if (kind == "m") { double v; w >> v; meta[name] = v; }
    else { long off, n; w >> off >> n; idx[name] = {kind[0], n}; }
  }
  // 3 glycines (their OXT kept only at the C terminus: 4 + 4 + 5 heavy atoms) and the glycerol's 6, an atom a token
  const int T = 9, A = 19;
  assert(meta["ofold"] == 1 && meta["ofold.tokens"] == T && meta["ofold.atoms"] == A && meta["ofold.msaRows"] == 1);
  assert(meta["ofold.templateSlots"] == 4 && meta["ofold.atomFeatureWidth"] == 385 && meta["ofold.tokenFeatureWidth"] == 145);
  assert(meta["ofold.seed"] == 42);   // (the job's first model seed)
  assert(meta["trunk.dialect.sampler.scheduleTail"] == 2);   // (OFold's 'replace' schedule ending)
  const std::map<std::string, std::pair<char, long>> want = {
      {"ofold.token_mask", {'i', T}}, {"ofold.residue_index", {'i', T}}, {"ofold.chain_index", {'i', T}},
      {"ofold.entity_index", {'i', T}}, {"ofold.symmetry_index", {'i', T}}, {"ofold.token_index", {'i', T}},
      {"ofold.atom_features", {'t', (long)A * 385}}, {"ofold.atom_to_token", {'i', A}}, {"ofold.atom_mask", {'i', A}},
      {"ofold.reference_positions", {'t', A * 3}}, {"ofold.reference_space_id", {'i', A}},
      {"ofold.atom_token_index", {'i', A}}, {"ofold.token_representative_atom_index", {'i', T}},
      {"ofold.frame_atom_index", {'i', T * 3}}, {"ofold.frame_mask", {'i', T}}, {"ofold.token_features", {'t', T * 145}},
      {"ofold.reference_mask", {'i', A}}, {"ofold.reference_charges", {'t', A}}, {"ofold.token_bonds", {'t', T * T}},
      {"ofold.msa_tokens", {'i', T}}, {"ofold.msa_deletion_counts", {'i', T}}, {"ofold.atom_is_polymer", {'i', A}},
      {"ofold.template.distogram", {'t', 4L * T * T * 39}}, {"ofold.template.pseudo_beta_mask", {'t', 4 * T * T}},
      {"ofold.template.residue_type_ids", {'i', 4 * T}}, {"ofold.template.unit_vector", {'t', 4L * T * T * 3}},
      {"ofold.template.backbone_frame_mask", {'t', 4 * T * T}}};
  for (auto& [name, w] : want) {
    auto it = idx.find(name);
    if (it == idx.end() || it->second != w) { std::cerr << "entry " << name << " wrong or missing\n"; return 1; }
  }
  assert(idx.size() == want.size());   // (nothing else named)
  // pdb.template: each record's x and y columns carry its OFold atom index (atom / 1000, atom % 1000); the glycerol is a
  // HETATM chain L, after a TER
  const std::string pdb = slurp(out + "/pdb.template");
  assert(pdb.find("ATOM      1  N   GLY A   1       0.000   0.000   0.000") == 0);
  assert(pdb.find("HETATM   14  C1  GOL L   1       0.000  13.000   0.000") != std::string::npos);
  assert(pdb.find("TER\n") < pdb.find("HETATM") && pdb.size() >= 4 && pdb.compare(pdb.size() - 4, 4, "END\n") == 0);
  const std::string conf = slurp(out + "/confidence.template.json");
  assert(conf.find("\"token_chain_ids\":[\"A\",\"A\",\"A\",\"L\"") != std::string::npos);
  assert(slurp(out + "/chain_ids.txt") == "A\nL\n");

  // refusals, by name and as sentences
  auto run = [&](std::vector<std::string> extra) {
    std::vector<std::string> a = {out, "--no-weights", "--family=ofold", "--job=" + jobPath};
    a.insert(a.end(), extra.begin(), extra.end());
    lf::exportOfold(lf::Args(a));
  };
  assert(refusal([&] { run({"--template=x.cif"}); }).find("ofold takes no --template") != std::string::npos);
  assert(refusal([&] { run({"--contacts=x"}); }).find("ofold takes no --contacts") != std::string::npos);
  assert(refusal([&] { run({"--smiles=CCO"}); }).find("SMILES ligands are not ported") != std::string::npos);
  assert(refusal([&] { lf::exportOfold(lf::Args({out, "--no-weights", "--family=ofold", "--job=x.cif"})); }).find("CIF job") != std::string::npos);
  const std::string smilesJob = (dir / "smiles.json").string();
  std::ofstream(smilesJob) << R"({"dialect": "alphafold3", "version": 2, "modelSeeds": [1], "sequences": [{"ligand": {"id": "L", "smiles": "CCO"}}]})";
  assert(refusal([&] { lf::exportOfold(lf::Args({out, "--no-weights", "--family=ofold", "--job=" + smilesJob})); }).find("SMILES") != std::string::npos);
  // Both alignments must span all five residues even when only the query is requested.
  const std::string msaJob = (dir / "msa.json").string();
  auto msaError = [&](const std::string& u, const std::string& p) {
    std::ofstream(msaJob) << R"({"dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[)"
                          << R"({"protein":{"id":"A","sequence":"GGGGG","unpairedMsa":)" << quote(u)
                          << R"(,"pairedMsa":)" << quote(p) << R"(}}],"userCCD":)" << quote(ccd) << "}";
    return refusal([&] { lf::exportOfold(lf::Args({out, "--no-weights", "--family=ofold", "--max-msa=1", "--job=" + msaJob})); });
  };
  const std::string query = ">q\nGGGGG\n";
  assert(msaError(query + ">hit\nGGgGGG\n", "").empty());
  assert(msaError(">q\nGGGG\n", "").find("unpaired A3M row's width") != std::string::npos);
  assert(msaError(">q\nGGGGGG\n", query).find("unpaired A3M row's width") != std::string::npos);
  assert(msaError(query, ">q\nGGGG\n").find("a paired A3M row's width") != std::string::npos);
  // a CCD component stating no coordinates is refused, not embedded
  std::string bare = gol;
  for (size_t at; (at = bare.find("pdbx_model_Cartn_")) != std::string::npos;) bare.replace(at, 17, "pdbx_modelXCartn_");
  for (size_t at; (at = bare.find("_chem_comp_atom.model_Cartn_")) != std::string::npos;) bare.replace(at, 28, "_chem_comp_atom.modelXCartn_");
  const std::string bareJob = (dir / "bare.json").string();
  std::ofstream(bareJob) << R"({"dialect": "alphafold3", "version": 2, "modelSeeds": [1], "sequences": [{"ligand": {"id": "L", "ccdCodes": ["GOL"]}}], "userCCD": )" + quote(bare) + "}";
  assert(refusal([&] { lf::exportOfold(lf::Args({out, "--no-weights", "--family=ofold", "--job=" + bareJob})); }).find("states no ideal or model coordinates") != std::string::npos);
  fs::remove_all(dir);
  std::cout << "ofold_features_test: ok\n";
  return 0;
}
