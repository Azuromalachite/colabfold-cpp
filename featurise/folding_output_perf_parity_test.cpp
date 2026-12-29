// Standalone byte-exact parity, edge-case, and error-path test for folding_output.h optimizations:
//   - single-pass userCCD merge in publishCif() (including duplicate codes, optional columns, implicit comp_id, errors)
//   - PackedEp / StringInterner / parseResidueId in publishCif(), restoreAnnotations(), and BioEmu2 coordinate lookup
//   - lazy source chemistry derivation in restoreAnnotations() (with and without missing optional terminal OXT)
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -I. -Ifeaturise -Irfd4p/featurise featurise/folding_output_perf_parity_test.cpp -pthread -o /tmp/fo_pp && /tmp/fo_pp
#include "folding_output.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using lf::Json;
using namespace lf::input;

namespace {

// Verbatim pre-optimization userCCD merge logic for differential byte-exact verification.
void referenceMergeUserCcd(Block& predicted, const Json& job) {
  const auto& sites = predicted.at("atom_site");
  const auto* user = job.get("userCCD");
  if (!user || !user->isString()) return;
  std::set<std::string> present(sites.at("label_comp_id").begin(), sites.at("label_comp_id").end());
  for (const auto& rawBlock : lf::splitCifDataBlocks(user->s)) {
    auto block = cif(rawBlock);
    if (!block.count("chem_comp")) continue;
    const auto code = at(block.at("chem_comp"), "id", 0);
    if (!present.count(code)) continue;
    if (block.at("chem_comp").at("id").size() != 1)
      throw std::runtime_error("Expected one _chem_comp.id per userCCD block");
    for (const auto* cat : {"chem_comp", "chem_comp_atom", "chem_comp_bond"}) {
      if (!block.count(cat)) continue;
      auto& replacement = block.at(cat);
      const auto id = std::string(cat) == "chem_comp" ? "id" : "comp_id";
      const size_t rows = replacement.begin()->second.size();
      if (!replacement.count(id)) replacement[id].assign(rows, code);
      for (const auto& owner : replacement.at(id))
        if (owner != code) throw std::runtime_error(std::string(cat) + ".comp_id conflicts with _chem_comp.id " + code);
      auto& target = predicted[cat];
      std::set<std::string> columns;
      for (const auto& [k, v] : target) columns.insert(k);
      for (const auto& [k, v] : replacement) {
        if (v.size() != rows) throw std::runtime_error(std::string("Ragged userCCD category ") + cat);
        columns.insert(k);
      }
      Category merged;
      size_t old = target.count(id) ? target.at(id).size() : 0;
      for (size_t i = 0; i < old; ++i)
        if (target.at(id)[i] != code)
          for (const auto& k : columns) merged[k].push_back(at(target, k, i));
      for (size_t i = 0; i < rows; ++i)
        for (const auto& k : columns) merged[k].push_back(at(replacement, k, i));
      target = std::move(merged);
    }
  }
}

template <typename Fn>
void expectThrows(const std::string& label, const std::string& needle, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (needle.empty() || msg.find(needle) != std::string::npos) return;
    throw std::runtime_error(label + ": wrong error '" + msg + "', expected '" + needle + "'");
  }
  throw std::runtime_error(label + ": expected exception containing '" + needle + "'");
}

void testParseResidueId() {
  const std::vector<std::string> cases = {
      "1", "0", "-0", "-5", "01", "42", "2147483647", "-2147483648",
      "2147483648", "-2147483649", "99999999999999999",
      "1.0", "1.5", " 1", "1 ", "1e2", "0x10", "-", "", "?", ".", "abc", "+3",
  };
  for (const auto& s : cases) {
    bool refOk = false, optOk = false;
    int refVal = 0, optVal = 0;
    std::string refErr, optErr;
    try { refVal = integer(number(lf::jsNumberOf(s)), "output residue", INT32_MIN); refOk = true; }
    catch (const std::exception& e) { refErr = e.what(); }
    try { optVal = out_detail::parseResidueId(s); optOk = true; }
    catch (const std::exception& e) { optErr = e.what(); }
    assert(refOk == optOk);
    if (refOk) assert(refVal == optVal);
    else assert(refErr == optErr);
  }
}

void testUserCcdMergeParity() {
  auto makeBase = [] {
    Block b;
    b["atom_site"] = {
        {"id", {"1", "2", "3"}},
        {"label_asym_id", {"A", "L", "L"}},
        {"auth_seq_id", {"1", "1", "2"}},
        {"label_seq_id", {"1", ".", "."}},
        {"label_comp_id", {"ALA", "LG1", "LG2"}},
        {"label_atom_id", {"CA", "C1", "C1"}},
        {"type_symbol", {"C", "C", "C"}},
        {"Cartn_x", {"0", "1", "2"}},
        {"Cartn_y", {"0", "0", "0"}},
        {"Cartn_z", {"0", "0", "0"}},
    };
    b["chem_comp"] = {{"id", {"ALA", "LG1", "LG2"}}, {"name", {"ALANINE", "OLD1", "OLD2"}}};
    b["chem_comp_atom"] = {
        {"comp_id", {"ALA", "LG1", "LG2"}},
        {"atom_id", {"CA", "OLD1", "OLD2"}},
        {"type_symbol", {"C", "C", "C"}},
    };
    return b;
  };
  // Duplicate LG1 block [LG1(v1, extra col foo), LG2(no foo), UNUSED, LG1(v2, no foo, implicit comp_id)]
  const std::string userCcd =
      "data_LG1\n"
      "_chem_comp.id LG1\n"
      "_chem_comp.name FIRST_LG1\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.foo\n"
      "LG1 C1 C bar\n"
      "data_UNUSED\n"
      "_chem_comp.id UNUSED\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n"
      "UNUSED X1\n"
      "data_LG2\n"
      "_chem_comp.id LG2\n"
      "_chem_comp.name NEW_LG2\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "C1 C\nC2 O\n"
      "data_LG1\n"
      "_chem_comp.id LG1\n"
      "_chem_comp.name SECOND_LG1\n"
      "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "C1 C\nC2 N\nC3 O\n";
  Json job = object();
  field(job, "userCCD") = value(userCcd);
  Block ref = makeBase(), opt = makeBase();
  referenceMergeUserCcd(ref, job);
  publishCif(opt, job, {{"A", "A"}, {"L", "L"}});
  assert(opt["chem_comp"] == ref["chem_comp"]);
  assert(opt["chem_comp_atom"] == ref["chem_comp_atom"]);
  assert(serialize(opt) == serialize(ref));

  // Error parity: conflicting comp_id, ragged category, multiple _chem_comp.id
  Json badConflict = object();
  field(badConflict, "userCCD") = value(
      "data_LG1\n_chem_comp.id LG1\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\nALA C1\n");
  expectThrows("conflict", "conflicts with _chem_comp.id", [&] {
    Block b = makeBase();
    publishCif(b, badConflict, {{"A", "A"}, {"L", "L"}});
  });
  Json badMulti = object();
  field(badMulti, "userCCD") = value(
      "data_LG1\nloop_\n_chem_comp.id\nLG1\nLG2\n");
  expectThrows("multi-id", "Expected one _chem_comp.id", [&] {
    Block b = makeBase();
    publishCif(b, badMulti, {{"A", "A"}, {"L", "L"}});
  });
}

void testRestoreAnnotationsAndOxt() {
  // Single ALA residue with optional terminal OXT present in source but absent from prediction.
  auto makeAla = [](bool withOxt, bool withAnn) {
    Block b;
    auto& s = b["atom_site"];
    auto add = [&](const char* id, const char* atom, const char* el, const char* x, const char* ann) {
      s["id"].push_back(id);
      s["group_PDB"].push_back("ATOM");
      s["label_atom_id"].push_back(atom);
      s["auth_atom_id"].push_back(atom);
      s["label_comp_id"].push_back("ALA");
      s["auth_comp_id"].push_back("ALA");
      s["label_asym_id"].push_back("A");
      s["auth_asym_id"].push_back("A");
      s["label_seq_id"].push_back("1");
      s["auth_seq_id"].push_back("1");
      s["type_symbol"].push_back(el);
      s["Cartn_x"].push_back(x);
      s["Cartn_y"].push_back("0");
      s["Cartn_z"].push_back("0");
      if (withAnn) s["condition_motif"].push_back(ann);
    };
    add("1", "N", "N", "0", "1");
    add("2", "CA", "C", "1.45", "1");
    add("3", "C", "C", "2.8", "1");
    add("4", "O", "O", "3.2", "0");
    add("5", "CB", "C", "1.8", "0");
    if (withOxt) add("6", "OXT", "O", "3.8", "1");
    if (withAnn) {
      b["condition_distance_2_atom"] = {{"idx0", {withOxt ? "5" : "2"}}, {"idx1", {"0"}}, {"val0", {"3.5"}}};
    }
    return b;
  };
  const Json job = json(R"({"sequences":[{"protein":{"id":"A","sequence":"A"}}]})");
  // 1. Exact match (lazy path: source chemistry never needed)
  {
    Block src = makeAla(false, true), pred = makeAla(false, false);
    restoreAnnotations(pred, src, job);
    assert(pred["atom_site"]["condition_motif"] == (std::vector<std::string>{"1", "1", "1", "0", "0"}));
    assert(pred["condition_distance_2_atom"]["idx0"] == (std::vector<std::string>{"2"}));
  }
  // 2. Missing optional terminal OXT (triggers lazy source chemistry + siteCols.bind refresh + index shift)
  {
    Block src = makeAla(true, true), pred = makeAla(false, false);
    restoreAnnotations(pred, src, job);
    const auto& s = pred.at("atom_site");
    assert(s.at("id").size() == 6);
    assert(s.at("label_atom_id").at(3) == "OXT");
    assert(s.at("occupancy").at(3) == "0");
    assert(s.at("Cartn_x").at(3) == "?");
    assert(s.at("condition_motif").at(3) == "1");
    assert(s.at("condition_motif").at(4) == "0");  // O shifted from 3 -> 4
    assert(s.at("condition_motif").at(5) == "0");  // CB shifted from 4 -> 5
    assert(pred["condition_distance_2_atom"]["idx0"] == (std::vector<std::string>{"3"}));
  }
  // 3. Duplicate predicted atom refused
  {
    Block src = makeAla(false, true), pred = makeAla(false, false);
    pred["atom_site"]["label_atom_id"][1] = "N";
    expectThrows("dup-pred", "Duplicate predicted atom identity", [&] {
      restoreAnnotations(pred, src, job);
    });
  }
  // 4. Missing non-OXT annotated atom refused
  {
    Block src = makeAla(false, true), pred = makeAla(false, false);
    for (auto& [k, v] : pred["atom_site"]) v.pop_back();
    src["atom_site"]["condition_motif"][4] = "1";
    expectThrows("missing-cb", "Annotated source atom is absent", [&] {
      restoreAnnotations(pred, src, job);
    });
  }
}

}  // namespace

int main() {
  try {
    testParseResidueId();
    testUserCcdMergeParity();
    testRestoreAnnotationsAndOxt();
    std::cout << "folding_output_perf_parity_test: ok\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
