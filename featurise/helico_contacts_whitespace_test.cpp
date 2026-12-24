// Offline regression for whitespace-only contact files in lf::helicoContactState (avoids text[npos] OOB read).
// c++ -std=c++17 -O2 -D_GLIBCXX_ASSERTIONS -fsanitize=address,undefined featurise/helico_contacts_whitespace_test.cpp -o /tmp/helico_contacts_whitespace_test && /tmp/helico_contacts_whitespace_test
#include "helico_contacts.h"
#include <cassert>
#include <iostream>
#include <string>

int main() {
  lf::Batch b;
  b.tokens = 10;
  b.chains.push_back({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  for (const std::string ws : {"\n", "   \t\r\n", " "}) {
    b.contactState.clear();
    const std::string summary = lf::helicoContactState(b, "ws.contacts", ws, "");
    assert(summary.find("0 pairs") != std::string::npos);
    assert(b.contactState.size() == 100);
    for (int8_t v : b.contactState) assert(v == 0);
  }

  // Valid JSON ranked list still applies top-L policy.
  b.contactState.clear();
  const std::string jsonContacts = R"({"pairs":[[1,8]]})";
  const std::string summary = lf::helicoContactState(b, "mfold.json", jsonContacts, "");
  assert(summary.find("1 pairs") != std::string::npos);
  assert(b.contactState[0 * 10 + 7] == 2 && b.contactState[7 * 10 + 0] == 2);

  std::cout << "helicoContactState whitespace-only input tests passed\n";
  return 0;
}
