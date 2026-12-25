// Regression test for wrapped/whitespace sequences in helico_contacts.h:
// helicoContactsFromJob must count cleaned residues (cleanSequence), matching expandEntities.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread -Ifeaturise featurise/helico_contacts_wrapped_seq_test.cpp -o /tmp/helico_contacts_wrapped_seq_test
#include "helico_contacts.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf;

namespace {

void testWrappedContacts(bool explicitPositions) {
  const std::string positions = explicitPositions ? R"(,"sequencePositions":{"X":[1,7,8,9,10,11,12,13]})" : "";
  Json job = parseJson(R"({"name":"wrapped","dialect":"alphafold3","version":4,"modelSeeds":[1],
    "sequences":[{"protein":{"id":"X","sequence":"AGST\nAGST"}}],
    "helicoContacts":{"pairs":[
      {"residue1":["X",1],"residue2":["X",8],"state":"present"},
      {"residue1":["X",1],"residue2":["X",2],"state":"absent"}])" + positions + "}}");
  const auto input = expandEntities(jobFromJson(job).entities);
  Batch batch = featuriseProtein(input.sequence, {});
  helicoContactState(batch, helicoContactsFromJob(job, "helico").value());
  std::vector<float> expected(8 * 8, 0);
  expected[7] = expected[56] = 2;
  if (explicitPositions) expected[1] = expected[8] = 1;  // source positions 1 and 7
  if (batch.contactState != expected) throw std::runtime_error("wrong contact map for 8-residue wrapped chain");

  // Out-of-range residue 9 on an 8-residue wrapped sequence must be rejected.
  Json oob = parseJson(R"({"name":"wrapped_oob","dialect":"alphafold3","version":4,"modelSeeds":[1],
    "sequences":[{"protein":{"id":"X","sequence":"AGST\nAGST"}}],
    "helicoContacts":{"pairs":[{"residue1":["X",1],"residue2":["X",9],"state":"present"}]}})");
  bool threw = false;
  try { (void)helicoContactsFromJob(oob, "helico"); }
  catch (const std::runtime_error&) { threw = true; }
  if (!threw) throw std::runtime_error("residue 9 on an 8-residue wrapped sequence was not rejected");
}

}  // namespace

int main() {
  int failures = 0;
  auto run = [&](const char* name, auto fn) {
    try { fn(); }
    catch (const std::exception& e) {
      std::cerr << name << ": " << e.what() << '\n';
      ++failures;
    }
  };
  run("default positions", [] { testWrappedContacts(false); });
  run("explicit positions", [] { testWrappedContacts(true); });
  if (failures) return 1;
  std::cout << "helico_contacts_wrapped_seq_test: ok (2 checks)\n";
  return 0;
}
