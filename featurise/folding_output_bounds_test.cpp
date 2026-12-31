#include "chem.h"
#include "folding_output.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace lf::input;
using lf::Json;
namespace fs = std::filesystem;

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

Block makeSimpleCifBlock() {
  Block b;
  auto& sites = b["atom_site"];
  auto addAtom = [&](const char* chain, int res, const char* atom, const char* comp, const char* elem) {
    sites["id"].push_back(std::to_string(sites["id"].size() + 1));
    sites["label_asym_id"].push_back(chain);
    sites["label_seq_id"].push_back(std::to_string(res));
    sites["auth_seq_id"].push_back(std::to_string(res));
    sites["label_atom_id"].push_back(atom);
    sites["label_comp_id"].push_back(comp);
    sites["type_symbol"].push_back(elem);
    sites["pdbx_PDB_ins_code"].push_back("?");
    sites["Cartn_x"].push_back("1.0");
    sites["Cartn_y"].push_back("2.0");
    sites["Cartn_z"].push_back("3.0");
    sites["B_iso_or_equiv"].push_back("85.0");
  };
  addAtom("A", 1, "C", "MET", "C");
  addAtom("A", 1, "SD", "MET", "S");
  addAtom("A", 1, "OXT", "MET", "O");
  addAtom("A", 2, "N", "ALA", "N");
  auto& conn = b["struct_conn"];
  conn["id"].push_back("c1");
  conn["conn_type_id"].push_back("covale");
  conn["pdbx_value_order"].push_back("sing");
  conn["ptnr1_label_asym_id"].push_back("A");
  conn["ptnr1_auth_seq_id"].push_back("1");
  conn["ptnr1_label_atom_id"].push_back("C");
  conn["ptnr2_label_asym_id"].push_back("A");
  conn["ptnr2_auth_seq_id"].push_back("2");
  conn["ptnr2_label_atom_id"].push_back("N");
  return b;
}

void testPublishCifMissingSequences() {
  // Missing sequences with struct_conn + bondedAtomPairs referencing SE -> convertedMse + backbone loop
  Block b = makeSimpleCifBlock();
  Json job = json(R"({"bondedAtomPairs":[[["A",1,"SE"],["A",2,"N"]]]})");
  publishCif(b, job, {{"A", "A"}});
  check(b.count("struct_conn") == 1, "publishCif with missing sequences keeps struct_conn without crashing");

  // Non-array sequences
  Block b2 = makeSimpleCifBlock();
  Json job2 = json(R"({"sequences":"not-an-array","bondedAtomPairs":[[["A",1,"SE"],["A",2,"N"]]]})");
  publishCif(b2, job2, {{"A", "A"}});
  check(b2.count("struct_conn") == 1, "publishCif with non-array sequences does not crash");

  // Malformed sequence entries (empty object / null) with struct_conn prepass
  Block b3 = makeSimpleCifBlock();
  Json job3 = json(R"({"sequences":[{},null]})");
  publishCif(b3, job3, {{"A", "A"}});
  check(b3.count("struct_conn") == 1, "publishCif with empty/null sequence entries skips cleanly in prepass");
}

void testAggregateNullChecks() {
  Json summary = object();
  // Missing token_chain_ids
  {
    Json full = object();
    bool threw = false;
    try { aggregate(summary, full, true, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregate throws on missing token_chain_ids");
  }
  // Non-array token_chain_ids
  {
    Json full = json(R"({"token_chain_ids":123})");
    bool threw = false;
    try { aggregate(summary, full, false, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregate throws on non-array token_chain_ids");
  }
  // Missing atom_chain_ids / atom_plddts when hasConfidence == true
  {
    Json full = json(R"({"token_chain_ids":["A"],"pae":[[1.0]]})");
    bool threw = false;
    try { aggregate(summary, full, true, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregate throws on missing atom_chain_ids/atom_plddts");
  }
  // Non-array atom_plddts
  {
    Json full = json(R"({"token_chain_ids":["A"],"atom_chain_ids":["A"],"atom_plddts":"bad","pae":[[1.0]]})");
    bool threw = false;
    try { aggregate(summary, full, true, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregate throws on non-array atom_plddts");
  }
}

void testAggregateFlatNullChecks() {
  Json summary = object();
  // Missing token_chain_ids
  {
    conf_detail::FastConfDoc doc;
    bool threw = false;
    try { conf_detail::aggregateFlat(summary, doc, true, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregateFlat throws on missing token_chain_ids");
  }
  // Flat matrix stored under token_chain_ids (isFlat == true)
  {
    conf_detail::FastConfDoc doc;
    conf_detail::FastConfEntry e;
    e.key = "token_chain_ids";
    e.isFlat = true;
    doc.entries.push_back(std::move(e));
    bool threw = false;
    try { conf_detail::aggregateFlat(summary, doc, false, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregateFlat throws when token_chain_ids entry isFlat");
  }
  // Missing atom_chain_ids / atom_plddts
  {
    conf_detail::FastConfDoc doc;
    doc.fieldJson("token_chain_ids") = json(R"(["A"])");
    bool threw = false;
    try { conf_detail::aggregateFlat(summary, doc, true, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregateFlat throws on missing atom_chain_ids/atom_plddts");
  }
  // Non-array atom_plddts
  {
    conf_detail::FastConfDoc doc;
    doc.fieldJson("token_chain_ids") = json(R"(["A"])");
    doc.fieldJson("atom_chain_ids") = json(R"(["A"])");
    doc.fieldJson("atom_plddts") = number(50.0);
    bool threw = false;
    try { conf_detail::aggregateFlat(summary, doc, true, false); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "aggregateFlat throws on non-array atom_plddts");
  }
}

void testOptionalTerminalOxtNullChecks() {
  Block b = makeSimpleCifBlock();
  rfd4p::cif::AtomSite atoms;
  std::vector<rfd4p::cif::Bond> bonds;
  // Row 2 is OXT
  {
    Json job = object();
    bool threw = false;
    try { (void)optionalTerminalOxt(b, 2, job, atoms, bonds); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "optionalTerminalOxt throws on missing sequences");
  }
  {
    Json job = json(R"({"sequences":[{"protein":{"sequence":"M"}}]})");
    bool threw = false;
    try { (void)optionalTerminalOxt(b, 2, job, atoms, bonds); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "optionalTerminalOxt throws on missing protein id");
  }
  {
    Json job = json(R"({"sequences":[{"protein":{"id":123,"sequence":"M"}}]})");
    bool threw = false;
    try { (void)optionalTerminalOxt(b, 2, job, atoms, bonds); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "optionalTerminalOxt throws on non-string/non-array protein id");
  }
}

void testSummaryOnlyPreservesFullPathOnError() {
  const fs::path tmpDir = fs::temp_directory_path() / "folding_output_bounds_test_tmp";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  const fs::path cifPath = tmpDir / "sample.cif";
  const fs::path fullPath = tmpDir / "sample_confidences.json";
  const fs::path summaryPath = tmpDir / "sample_summary_confidences.json";

  const std::string cifTxt =
      "data_pred\nloop_\n_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n_atom_site.label_comp_id\n_atom_site.label_atom_id\n"
      "_atom_site.type_symbol\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
      "1 A 1 1 ALA CA C 0.0 0.0 0.0 80.00\n";
  const std::string confTxt =
      R"({"token_chain_ids":["A"],"token_res_ids":[1],"atom_chain_ids":["A"],"atom_plddts":[80.0],"pae":[[1.0]]})";
  const Json job = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}],"modelSeeds":[1]})");

  // Case 1: summaryPath missing -> prepareFinalizeOne throws, fullPath MUST remain on disk!
  write(cifPath, cifTxt);
  write(fullPath, confTxt);
  fs::remove(summaryPath, ec);
  bool threwMissingSummary = false;
  try {
    (void)prepareFinalizeOne(job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", false, nullptr, true);
  } catch (const std::exception&) {
    threwMissingSummary = true;
  }
  check(threwMissingSummary, "summaryOnly throws when summaryPath is missing");
  check(fs::exists(fullPath), "summaryOnly preserves fullPath when summaryPath read fails");

  // Case 2: bad PAE shape (aggregate throws after reading summaryPath) -> fullPath MUST remain on disk!
  write(fullPath, R"({"token_chain_ids":["A"],"token_res_ids":[1],"atom_chain_ids":["A"],"atom_plddts":[80.0],"pae":[[1.0,2.0]]})");
  write(summaryPath, "{}");
  bool threwBadPae = false;
  try {
    (void)prepareFinalizeOne(job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", false, nullptr, true);
  } catch (const std::runtime_error&) {
    threwBadPae = true;
  }
  check(threwBadPae, "summaryOnly throws on malformed PAE");
  check(fs::exists(fullPath), "summaryOnly preserves fullPath when validation fails");

  // Case 3: valid inputs -> prepareFinalizeOne succeeds AND removes fullPath
  write(fullPath, confTxt);
  write(summaryPath, "{}");
  auto prep = prepareFinalizeOne(job, nullptr, nullptr, cifPath, "alphafold3", "high_quality", false, nullptr, true);
  check(!fs::exists(fullPath), "summaryOnly removes fullPath after all validation and serialization succeed");
  conf_detail::commitPreparedSample(prep);
  check(fs::exists(summaryPath), "summaryOnly commits summaryPath");

  fs::remove_all(tmpDir, ec);
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--case=", 7) == 0) only = argv[i] + 7;
  }
  auto run = [&](const char* name, auto fn) {
    if (only.empty() || only == name) fn();
  };
  run("publish-cif-null-seq", testPublishCifMissingSequences);
  run("aggregate-null", testAggregateNullChecks);
  run("aggregate-flat-null", testAggregateFlatNullChecks);
  run("oxt-null", testOptionalTerminalOxtNullChecks);
  run("summary-only-preserve", testSummaryOnlyPreservesFullPathOnError);

  if (gFails) {
    std::cerr << "folding_output_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "folding_output_bounds_test PASSED\n";
  return 0;
}
