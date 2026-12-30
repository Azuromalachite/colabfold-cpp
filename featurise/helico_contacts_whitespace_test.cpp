// Offline regression for whitespace-only contact files in lf::helicoContactState (avoids text[npos] OOB read).
// c++ -std=c++17 -O2 -D_GLIBCXX_ASSERTIONS -fsanitize=address,undefined featurise/helico_contacts_whitespace_test.cpp -o /tmp/helico_contacts_whitespace_test && /tmp/helico_contacts_whitespace_test
#include "helico_contacts.h"
#include <cassert>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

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

  // The case above cannot see the top-L policy: it ranks ONE pair against a ten-residue chain, so
  // top = min(pairs, residues) = min(1, 10) = 1 whether the clamp exists or not. Deleting the whole
  // `text[first] == '{'` branch in helicoContactState left it, and every other helico test, green.
  // Rank more pairs than the chain has residues, so the clamp is the only thing that can bound them.
  {
    lf::Batch big;
    big.tokens = 30;
    big.chains.push_back(std::string(30, 'A'));
    big.residueOfToken.resize(30);
    for (int i = 0; i < 30; ++i) big.residueOfToken[i] = i;

    // 40 ranked pairs, every one at least HELICO_MIN_SEPARATION apart so none is dropped as close:
    // (i, i+6) for i in 1..24, then (i, i+7) for i in 1..16. Ranked highest first, as cf-mfold emits.
    std::string ranked = "{\"pairs\":[";
    std::vector<std::pair<int, int>> pairs;
    for (int i = 1; i <= 24; ++i) pairs.push_back({i, i + 6});
    for (int i = 1; i <= 16; ++i) pairs.push_back({i, i + 7});
    for (size_t k = 0; k < pairs.size(); ++k) {
      if (k) ranked += ",";
      ranked += "[" + std::to_string(pairs[k].first) + "," + std::to_string(pairs[k].second) + "]";
    }
    ranked += "]}";

    big.contactState.clear();
    const std::string said = lf::helicoContactState(big, "mfold.json", ranked, "");

    // top L = 30 residues, so the first 30 of the 40 are asserted and the rest stay UNKNOWN.
    assert(said.find("30 pairs") != std::string::npos);
    for (size_t k = 0; k < pairs.size(); ++k) {
      const int i = pairs[k].first - 1, j = pairs[k].second - 1;
      const float want = k < 30 ? 2.f : 0.f;
      assert(big.contactState[(size_t)i * 30 + j] == want);
      assert(big.contactState[(size_t)j * 30 + i] == want);   // symmetric
    }

    // --contacts-top= still overrides the policy, and is not itself clamped up to L.
    big.contactState.clear();
    const std::string capped = lf::helicoContactState(big, "mfold.json", ranked, "5");
    assert(capped.find("5 pairs") != std::string::npos);
    assert(big.contactState[(size_t)0 * 30 + 6] == 2.f);        // pair 1 of 40: (1, 7)
    assert(big.contactState[(size_t)5 * 30 + 11] == 0.f);       // pair 6 of 40: (6, 12), past the cap
  }

  std::cout << "helicoContactState whitespace-only input tests passed\n";
  return 0;
}
