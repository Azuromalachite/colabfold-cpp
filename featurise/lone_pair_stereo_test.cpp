// Authored CCD stereo at a lone pair: SAM's sulfonium SD (three neighbours, S) and benzamidine's imine C=N1 (one
// substituent on N1, E), both as RDKit assigns them from the dictionary's ideal coordinates (fixtures/ccd: the wwPDB
// entries). An mmCIF job holding either was refused; each is checked to still refuse the opposite label.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/lone_pair_stereo_test.cpp -ldl -o /tmp/lone_pair_stereo_test && (cd featurise && /tmp/lone_pair_stereo_test)
#include "folding_input.h"   // (input_stereo.h as the input path includes it)
#include <cassert>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

static std::string slurp(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path + " (run from featurise/)");
  std::stringstream s; s << in.rdbuf();
  return s.str();
}
static std::string swapped(std::string text, const std::string& from, const std::string& to) {
  const size_t at = text.find(from);
  assert(at != std::string::npos && text.find(from, at + 1) == std::string::npos);
  return text.replace(at, from.size(), to);
}
static bool refused(const std::string& text, const std::string& reason) {
  try { lf::input::validateCcdReferences(text); } catch (const std::exception& e) {
    if (std::string(e.what()).find(reason) == std::string::npos) throw;
    return true;
  }
  return false;
}

int main() {
  const std::string sam = slurp("fixtures/ccd/SAM.cif"), ben = slurp("fixtures/ccd/BEN.cif");
  lf::input::validateCcdReferences(sam);
  lf::input::validateCcdReferences(ben);
  const std::string conflict = "conflicts with its reference geometry";
  assert(refused(swapped(sam, "SAM SD     SD   S 1  1 N N S ", "SAM SD     SD   S 1  1 N N R "), conflict));
  assert(refused(swapped(ben, "BEN C  N1   DOUB N E ", "BEN C  N1   DOUB N Z "), conflict));
  std::cout << "lone pair stereo: ok\n";
  return 0;
}
