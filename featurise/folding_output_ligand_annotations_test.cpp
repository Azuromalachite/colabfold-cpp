#include "chem.h"
#include "folding_output.h"
#include <iostream>

using namespace lf::input;

static Block sugars(int first, int second) {
  Block block;
  block["atom_site"] = {{"id", {"1","2"}}, {"label_asym_id", {"L","L"}}, {"label_seq_id", {".","."}},
      {"auth_seq_id", {std::to_string(first), std::to_string(second)}}, {"label_comp_id", {"NAG","NAG"}},
      {"label_atom_id", {"C3","C3"}}, {"type_symbol", {"C","C"}},
      {"Cartn_x", {"1","6"}}, {"Cartn_y", {"2","2"}}, {"Cartn_z", {"3","3"}}};
  return block;
}

int main() {
  try {
    const auto job = json(R"({"sequences":[{"ligand":{"id":"L","ccdCodes":["NAG","NAG"]}}]})");
    auto source = [](int first, int second) {
      auto block = sugars(first, second);
      block["atom_site"]["condition_hotspot_1_atom"] = {"1","0"};
      block["condition_distance_2_atom"] = {{"idx0", {"0"}}, {"idx1", {"1"}}, {"val0", {"5"}}};
      return block;
    };
    auto check = [&](const Block& original, Block output, bool reversed = false) {
      restoreAnnotations(output, original, job);
      const auto& hot = output.at("atom_site").at("condition_hotspot_1_atom");
      const auto& distance = output.at("condition_distance_2_atom");
      const int first = reversed ? 1 : 0, second = 1 - first;
      if (hot.at(first) != "1" || hot.at(second) != "0" ||
          at(distance, "idx0", 0) != std::to_string(first) || at(distance, "idx1", 0) != std::to_string(second))
        throw std::runtime_error("C3 hotspots or distance endpoints mapped to the wrong sugar");
    };
    for (int first : {2, 1, 301}) check(source(first, first + 1), sugars(1, 2));
    check(source(2, 3), sugars(3, 2), true);  // authored numbers preserved, atom rows reversed

    auto reject = [&](const Block& original, Block output) {
      try { restoreAnnotations(output, original, job); }
      catch (const std::runtime_error&) { return; }
      throw std::runtime_error("Accepted ambiguous or mismatched ligand atoms");
    };
    reject(source(2, 1), sugars(1, 2));  // two valid numberings disagree on both atoms
    reject(source(2, 3), sugars(2, 4));  // partial overlap, neither preserved nor ordinal
    reject(source(2, 3), sugars(2, 2));  // duplicate destination
    auto wrong = sugars(2, 3);
    wrong["atom_site"]["label_comp_id"][0] = "MAN";
    reject(source(2, 3), wrong);
    auto element = sugars(1, 2);
    element["atom_site"]["type_symbol"][0] = "O";
    reject(source(2, 3), element);
    auto missing = sugars(1, 2);
    missing["atom_site"]["label_atom_id"][0] = "C4";
    reject(source(2, 3), missing);
    std::cout << "Repeated ligand annotation transport passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
