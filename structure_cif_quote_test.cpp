// Read the emitted value as part of a row, including a field on either side.
#include "structure.h"
#include "rfd4p/featurise/cif.h"

int main() {
  const char* cases[] = {"", "CA", "O5'", "A'1 B\"2", "A' B\"2", "A'1 B\" C",
                         "A' B\" C", "x' \" y;", "A'1 B\"2'", "data_x", ".", "?"};
  for (const char* label : cases) {
    for (bool forced : {false, true}) {
      std::string row = "left ";
      if (forced) structure_detail::appendCifDoubleQuoted(row, label);
      else structure_detail::appendCifValue(row, label);
      row += " right\n";
      auto t = rfd4p::cif::tokenize(row, true);
      if (t.size() != 3 || t[0].value != "left" || t[1].value != label || t[2].value != "right") return 1;
      if ((!*label || std::string_view(label) == "." || std::string_view(label) == "?") && !t[1].quoted) return 2;
      if (!forced && std::string_view(label) == "O5'" && row != "left \"O5'\" right\n") return 3;
    }
  }
  return 0;
}
