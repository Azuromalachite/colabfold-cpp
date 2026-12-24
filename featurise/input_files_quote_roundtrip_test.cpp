// Offline regression for case-insensitive CIF keyword and global_ quoting in lf::input::quote / cif.
// c++ -std=c++17 -O2 featurise/input_files_quote_roundtrip_test.cpp -o /tmp/input_files_quote_roundtrip_test && /tmp/input_files_quote_roundtrip_test
#include "input_files.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
  const std::vector<std::string> values = {
      "DATA_1", "Data_X", "SAVE_A", "LOOP_", "LoOp_", "STOP_", "GLOBAL_", "global_", "plain_value"
  };
  lf::input::Block block;
  block["meta"]["val"] = values;

  const std::string text = lf::input::serialize(block, "roundtrip");
  const auto parsed = lf::input::cif(text);
  assert(parsed.count("meta") && parsed.at("meta").count("val"));
  assert(parsed.at("meta").at("val") == values);

  // Unquoted global_ used as a missing value must be rejected by lf::input::cif as a control token.
  bool rejected = false;
  try {
    (void)lf::input::cif("data_x\n_meta.val global_\n");
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);

  std::cout << "lf::input::quote case-insensitive keyword and global_ roundtrip tests passed\n";
  return 0;
}
