#include "constraints.h"
#include "helico_contacts.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

int main() {
  // 1. Valid constraint endpoints and distances still parse.
  {
    auto e = lf::constraintEnd("A 12 : CA");
    assert(e.has_value() && e->chain == "A" && e->residue == 12 && e->hasAtom && e->atom == "CA");
    auto d = lf::constraintDistance("A1 @ 8.5");
    assert(d.has_value() && d->second == 8.5);
  }

  // 2. Overflowing residue number in constraintEnd previously threw std::out_of_range from std::stoi.
  assert(!lf::constraintEnd("A99999999999999999").has_value());
  assert(!lf::constraintEnd("A0").has_value());

  // 3. Long whitespace/chain string must not trigger std::regex recursion.
  assert(!lf::constraintEnd("A" + std::string(50000, '9')).has_value());

  // 4. Distance exceeding FLT_MAX must be refused.
  assert(!lf::constraintDistance("A1 @ 1e300").has_value());

  // 5. Helico contact files: reject out-of-range / non-integer residue numbers instead of UB casts.
  auto checkBadContact = [&](const std::string& name, const std::string& body) {
    bool threw = false;
    try { (void)lf::readContactFile(name, body); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  };
  checkBadContact("bad_json.json", R"({"pairs": [[1e20, 2]]})");
  checkBadContact("bad_json_frac.json", R"({"pairs": [[1.5, 2]]})");
  checkBadContact("bad_text.txt", "A:9999999999999999999 B:1\n");

  std::printf("constraints_safety_test: ok\n");
  return 0;
}
