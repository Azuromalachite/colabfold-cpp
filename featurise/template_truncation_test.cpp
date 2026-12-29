// Exercise the same template entry point as the job exporters. A cut just
// after a complete row is indistinguishable from a shorter valid template.
#include "templates.h"
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static void readTemplate(const std::string& text) {
  const std::vector<std::pair<int, int>> map = {{0, 0}};
  lf::BuildOptions o;
  o.text = text;
  o.query = "A";
  o.tokens = 1;
  o.mapping = &map;
  if (lf::buildTemplate(o).slot.covered != 1) throw std::runtime_error("lost valid row");
}

static void reject(const std::string& text, const char* reason) {
  try {
    readTemplate(text);
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(reason) != std::string::npos) return;
    throw;
  }
  throw std::runtime_error(std::string("missed error: ") + reason);
}

int main() {
  const std::string row =
      "data_one\nloop_\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "CA ALA 1 1 2 3";
  readTemplate(row);
  readTemplate(row + "\n# no more records");
  reject(row + "\nN ALA 1 4 5", "5 of 6 values");
  reject(row + "\nN ALA 1 4 5\n# trailing comment\n", "5 of 6 values");
  reject(row + "\nN ALA 1 4 5 '6", "Unterminated template mmCIF quote");
  reject(row + "\n_note.x \"open\n", "Unterminated template mmCIF quote");
  reject(row + "\n_note.x\n;open\n# still text\n", "Unterminated template mmCIF semicolon field");

  // Additional loops can wrap rows. Control words inside quoted and
  // column-one semicolon fields are values. A prime inside a word is literal.
  const auto loop = row + "\n#\nLoOp_ _note.x _note.y\n";
  readTemplate(loop + "'loop_' # ignore _x\n\"_tag\" C1' 'don't'\n;data_fake\nstop_\n; 3");
  reject(loop + "a b\n'next item'\nstop_", "1 of 2 values");
}
