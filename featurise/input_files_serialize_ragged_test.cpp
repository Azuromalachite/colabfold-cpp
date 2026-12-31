// Offline regression test for lf::input::serialize ragged CIF category detection when
// the alphabetically first column is empty while another column in the same category is non-empty.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/input_files_serialize_ragged_test.cpp -o /tmp/input_files_serialize_ragged_test && /tmp/input_files_serialize_ragged_test
#include "input_files.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* label) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", label);
    ++gFailed;
  }
}

void expectRuntimeErrorExact(const std::function<void()>& fn, const std::string& expected, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string got = e.what();
    if (got != expected) {
      std::fprintf(stderr, "FAIL (%s): expected runtime_error \"%s\", got \"%s\"\n",
                   label, expected.c_str(), got.c_str());
      ++gFailed;
    }
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): expected std::runtime_error \"%s\", got other exception: %s\n",
                 label, expected.c_str(), e.what());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error \"%s\", but succeeded\n",
               label, expected.c_str());
  ++gFailed;
}

void testRaggedEmptyFirstColumn() {
  // 1. General category where alphabetically first column ("a") is empty and second ("b") is non-empty.
  {
    lf::input::Block b;
    b["atom_site"]["a"] = {};
    b["atom_site"]["b"] = {"1", "2"};
    expectRuntimeErrorExact([&] { (void)lf::input::serialize(b, "ragged1"); },
                            "Ragged CIF category atom_site",
                            "empty first column with non-empty second column");
  }

  // 2. Multiple empty leading columns followed by a non-empty column.
  {
    lf::input::Block b;
    b["entity"]["a"] = {};
    b["entity"]["b"] = {};
    b["entity"]["c"] = {"polymer"};
    expectRuntimeErrorExact([&] { (void)lf::input::serialize(b, "ragged2"); },
                            "Ragged CIF category entity",
                            "two empty leading columns with non-empty third column");
  }

  // 3. chem_comp special scalar category where first column is empty and another has 1 row.
  {
    lf::input::Block b;
    b["chem_comp"]["a"] = {};
    b["chem_comp"]["id"] = {"ALA"};
    expectRuntimeErrorExact([&] { (void)lf::input::serialize(b, "ragged3"); },
                            "Ragged CIF category chem_comp",
                            "chem_comp empty first column with 1-row second column");
  }

  // 4. Symmetric control: non-empty first column with empty second column still throws exact same error.
  {
    lf::input::Block b;
    b["atom_site"]["a"] = {"1", "2"};
    b["atom_site"]["b"] = {};
    expectRuntimeErrorExact([&] { (void)lf::input::serialize(b, "ragged4"); },
                            "Ragged CIF category atom_site",
                            "non-empty first column with empty second column");
  }

  // 5. chem_comp scalar 1-row ragged second column control.
  {
    lf::input::Block b;
    b["chem_comp"]["id"] = {"ALA"};
    b["chem_comp"]["name"] = {"alanine", "extra"};
    expectRuntimeErrorExact([&] { (void)lf::input::serialize(b, "ragged5"); },
                            "Ragged CIF category chem_comp",
                            "chem_comp 1-row first column with 2-row second column");
  }
}

void testAllEmptyAndValidCategories() {
  // 6. Category with no columns and category where ALL columns are empty both skip cleanly.
  {
    lf::input::Block b;
    b["no_cols"] = {};
    b["all_empty"]["a"] = {};
    b["all_empty"]["b"] = {};
    b["all_empty"]["c"] = {};
    const std::string text = lf::input::serialize(b, "empty_ok");
    check(text == "data_empty_ok\n#\n", "all-empty categories skipped cleanly");
  }

  // 7. Valid 1-row chem_comp scalar category + valid 1-row loop category + multi-row category + skipped all-empty.
  {
    lf::input::Block b;
    b["all_empty"]["x"] = {};
    b["all_empty"]["y"] = {};
    b["chem_comp"]["id"] = {"ALA"};
    b["chem_comp"]["type"] = {"L-peptide linking"};
    b["single_loop"]["id"] = {"1"};
    b["single_loop"]["sym"] = {"C"};
    b["atom_site"]["id"] = {"1", "2"};
    b["atom_site"]["x"] = {"0.0", "1.5"};

    const std::string text = lf::input::serialize(b, "valid_mix");
    const std::string expected =
        "data_valid_mix\n#\n"
        "loop_\n_atom_site.id\n_atom_site.x\n1 0.0 \n2 1.5 \n#\n"
        "_chem_comp.id ALA\n_chem_comp.type 'L-peptide linking'\n#\n"
        "loop_\n_single_loop.id\n_single_loop.sym\n1 C \n#\n";
    check(text == expected, "valid 1-row chem_comp, 1-row loop, multi-row loop, and skipped empty serialize identically");

    const auto parsed = lf::input::cif(text);
    check(parsed.count("all_empty") == 0, "all_empty absent after roundtrip");
    check(parsed.at("chem_comp").at("id") == std::vector<std::string>{"ALA"}, "chem_comp.id roundtrip");
    check(parsed.at("chem_comp").at("type") == std::vector<std::string>{"L-peptide linking"}, "chem_comp.type roundtrip");
    check(parsed.at("single_loop").at("sym") == std::vector<std::string>{"C"}, "single_loop.sym roundtrip");
    check(parsed.at("atom_site").at("x") == std::vector<std::string>({"0.0", "1.5"}), "atom_site.x roundtrip");
  }
}

}  // namespace

int main() {
  testRaggedEmptyFirstColumn();
  testAllEmptyAndValidCategories();
  if (gFailed) {
    std::fprintf(stderr, "input_files_serialize_ragged_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("input_files_serialize_ragged_test: PASS\n");
  return 0;
}
