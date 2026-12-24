// Authored CCD stereo ranked by the hierarchical CIP ranker (input_stereo.h CipRanker), on wwPDB entries
// (fixtures/ccd). Ranked by canon_rank.h's legacy whole-molecule refinement, three dictionary labels that are wrong
// were accepted: 184 C12 (declared R, S - decided at sphere 5), 254 C12=N1 (declared Z, E) and 9TQ C28 (declared S, R),
// each as Indigo 1.49 and RDKit's rdCIPLabeler label the ideal coordinates. Each is now refused with the dictionary's
// label and accepted with the correct one. V0A's C24=C25 (E, which the legacy ranks got right) stays accepted; G1G's PB
// - a phosphate P with two terminal oxygens, no stereocentre - is not enforced either way, while a flipped sugar
// carbon of the same entry is still refused; SME's sulfoxide S (one terminal O) is still checked.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/cip_stereo_test.cpp -ldl -o /tmp/cip_stereo_test && (cd featurise && /tmp/cip_stereo_test)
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
static bool accepted(const std::string& text) {
  try { lf::input::validateCcdReferences(text); } catch (const std::exception& e) {
    std::cerr << "  refused: " << e.what() << "\n";
    return false;
  }
  return true;
}
static bool refused(const std::string& text, const std::string& reason) {
  try { lf::input::validateCcdReferences(text); } catch (const std::exception& e) {
    if (std::string(e.what()).find(reason) == std::string::npos) throw;
    return true;
  }
  return false;
}

int main() {
  const std::string conflict = "conflicts with its reference geometry";
  int failed = 0;
  auto check = [&](bool ok, const char* what) { std::cout << (ok ? "ok    " : "FAIL  ") << what << "\n"; failed += !ok; };

  const std::string e184 = slurp("fixtures/ccd/184.cif");
  const std::string c12R = "184  C12   C12   C  0  1  N  N  R ", c12S = "184  C12   C12   C  0  1  N  N  S ";
  check(refused(e184, conflict), "184 C12 refused with the dictionary's R");
  check(accepted(swapped(e184, c12R, c12S)), "184 C12 accepted with S");

  const std::string e254 = slurp("fixtures/ccd/254.cif");
  const std::string n1Z = "254  C12  N1    DOUB  N  Z ", n1E = "254  C12  N1    DOUB  N  E ";
  check(refused(e254, conflict), "254 C12=N1 refused with the dictionary's Z");
  check(accepted(swapped(e254, n1Z, n1E)), "254 C12=N1 accepted with E");

  const std::string e9tq = slurp("fixtures/ccd/9TQ.cif");
  const std::string c28S = "9TQ C28 C7  C 0 1 N N S ", c28R = "9TQ C28 C7  C 0 1 N N R ";
  check(refused(e9tq, conflict), "9TQ C28 refused with the dictionary's S");
  check(accepted(swapped(e9tq, c28S, c28R)), "9TQ C28 accepted with R");

  const std::string v0a = slurp("fixtures/ccd/V0A.cif");
  check(accepted(v0a), "V0A C24=C25 accepted with E");
  check(refused(swapped(v0a, "V0A  C25  C24  DOUB  N  E ", "V0A  C25  C24  DOUB  N  Z "), conflict),
        "V0A C24=C25 refused with Z");

  const std::string g1g = slurp("fixtures/ccd/G1G.cif");
  const std::string pbR = "G1G PB   PB   P 0 1 N N R ", pbS = "G1G PB   PB   P 0 1 N N S ";
  check(accepted(g1g), "G1G accepted with PB R (not enforced: two terminal oxygens)");
  check(accepted(swapped(g1g, pbR, pbS)), "G1G accepted with PB S (not enforced: two terminal oxygens)");
  check(refused(swapped(g1g, "G1G C42  C42  C 0 1 N N R ", "G1G C42  C42  C 0 1 N N S "), conflict),
        "G1G refused with a flipped sugar carbon C42");

  const std::string sme = slurp("fixtures/ccd/SME.cif");
  const std::string sR = "SME S   S   S 0 1 N N R ", sS = "SME S   S   S 0 1 N N S ";
  check(accepted(sme), "SME sulfoxide S accepted with R");
  check(refused(swapped(sme, sR, sS), conflict), "SME sulfoxide S refused with S (one terminal O: still checked)");

  if (failed) { std::cout << failed << " failed\n"; return 1; }
  std::cout << "CIP stereo: ok\n";
  return 0;
}
