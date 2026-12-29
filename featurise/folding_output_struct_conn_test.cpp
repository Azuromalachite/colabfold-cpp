// Regression tests for featurise/folding_output.h publishCif struct_conn column
// length validation/truncation when all bonds are kept (keep.size() == n).
#include "folding_output.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf::input;

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

lf::Json makeJob() {
  auto job = object();
  auto seqs = array();
  auto prot = object();
  field(prot, "id") = value("A");
  field(prot, "sequence") = value("CC");
  auto entry = object();
  field(entry, "protein") = std::move(prot);
  seqs.a.push_back(std::move(entry));
  field(job, "sequences") = std::move(seqs);
  return job;
}

Block makePredictedWithBonds(bool includeImplicitBackbone) {
  Block out;
  out["atom_site"] = {
      {"id", {"1", "2", "3", "4"}},
      {"label_asym_id", {"A", "A", "A", "A"}},
      {"auth_asym_id", {"A", "A", "A", "A"}},
      {"label_seq_id", {"1", "1", "2", "2"}},
      {"auth_seq_id", {"1", "1", "2", "2"}},
      {"label_comp_id", {"CYS", "CYS", "CYS", "CYS"}},
      {"label_atom_id", {"C", "SG", "N", "SG"}},
      {"type_symbol", {"C", "S", "N", "S"}},
      {"Cartn_x", {"0", "1", "2", "3"}},
      {"Cartn_y", {"0", "0", "0", "0"}},
      {"Cartn_z", {"0", "0", "0", "0"}},
  };
  auto& links = out["struct_conn"];
  links["id"] = {"b1", "b2"};
  links["conn_type_id"] = {"covale", "covale"};
  links["pdbx_value_order"] = {"SING", "SING"};
  links["ptnr1_label_asym_id"] = {"A", "A"};
  links["ptnr1_label_seq_id"] = {"1", "1"};
  links["ptnr1_auth_seq_id"] = {"1", "1"};
  links["ptnr1_label_atom_id"] = {"SG", includeImplicitBackbone ? "C" : "C"};
  links["ptnr2_label_asym_id"] = {"A", "A"};
  links["ptnr2_label_seq_id"] = {"2", "2"};
  links["ptnr2_auth_seq_id"] = {"2", "2"};
  links["ptnr2_label_atom_id"] = {"SG", includeImplicitBackbone ? "N" : "SG"};
  return out;
}

void testAllKeptShortUnreferencedColumnThrows() {
  const auto job = makeJob();

  // Case A: n = 2, keep.size() == 2, unreferenced column has size 1 (< n).
  {
    auto pred = makePredictedWithBonds(/*includeImplicitBackbone=*/false);
    pred["struct_conn"]["details"] = {"only_first"};
    bool threwOutOfRange = false;
    try {
      publishCif(pred, job, {{"A", "A"}});
    } catch (const std::out_of_range&) {
      threwOutOfRange = true;
    }
    require(threwOutOfRange, "keep.size() == n with short unreferenced column (1 < 2) throws std::out_of_range");
  }

  // Case B: n = 2, keep.size() == 2, unreferenced column is empty (0 < 2).
  {
    auto pred = makePredictedWithBonds(/*includeImplicitBackbone=*/false);
    pred["struct_conn"]["details"] = {};
    bool threwOutOfRange = false;
    try {
      publishCif(pred, job, {{"A", "A"}});
    } catch (const std::out_of_range&) {
      threwOutOfRange = true;
    }
    require(threwOutOfRange, "keep.size() == n with empty unreferenced column (0 < 2) throws std::out_of_range");
  }
}

void testAllKeptLongUnreferencedColumnTruncated() {
  const auto job = makeJob();
  auto pred = makePredictedWithBonds(/*includeImplicitBackbone=*/false);
  pred["struct_conn"]["details"] = {"first", "second", "stale_extra_1", "stale_extra_2"};
  publishCif(pred, job, {{"A", "A"}});
  const auto& details = pred.at("struct_conn").at("details");
  require(details == std::vector<std::string>({"first", "second"}),
          "keep.size() == n truncates long unreferenced column to n");
}

void testAllKeptEqualUnreferencedColumnPreserved() {
  const auto job = makeJob();
  auto pred = makePredictedWithBonds(/*includeImplicitBackbone=*/false);
  pred["struct_conn"]["details"] = {"first", "second"};
  publishCif(pred, job, {{"A", "A"}});
  require(pred.at("struct_conn").at("details") == std::vector<std::string>({"first", "second"}),
          "keep.size() == n preserves equal-length unreferenced column");
  require(pred.at("struct_conn").at("conn_type_id") == std::vector<std::string>({"disulf", "covale"}),
          "keep.size() == n retains expected conn_type_id values");
}

void testPartialKeepParity() {
  const auto job = makeJob();

  // Short unreferenced column on partial keep (row 0 kept, details empty -> out_of_range).
  {
    auto pred = makePredictedWithBonds(/*includeImplicitBackbone=*/true);
    pred["struct_conn"]["details"] = {};
    bool threwOutOfRange = false;
    try {
      publishCif(pred, job, {{"A", "A"}});
    } catch (const std::out_of_range&) {
      threwOutOfRange = true;
    }
    require(threwOutOfRange, "partial keep with short unreferenced column throws std::out_of_range");
  }

  // Long unreferenced column on partial keep truncates to kept row.
  {
    auto pred = makePredictedWithBonds(/*includeImplicitBackbone=*/true);
    pred["struct_conn"]["details"] = {"kept_bond", "dropped_backbone", "extra"};
    publishCif(pred, job, {{"A", "A"}});
    require(pred.at("struct_conn").at("details") == std::vector<std::string>({"kept_bond"}),
            "partial keep truncates unreferenced column to kept rows");
  }
}

}  // namespace

int main() {
  testAllKeptShortUnreferencedColumnThrows();
  testAllKeptLongUnreferencedColumnTruncated();
  testAllKeptEqualUnreferencedColumnPreserved();
  testPartialKeepParity();
  std::cout << "folding_output_struct_conn_test passed\n";
  return 0;
}
