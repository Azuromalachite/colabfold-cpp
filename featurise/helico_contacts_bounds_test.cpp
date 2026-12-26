// Regression test: helico_contacts flag parsing overflow/whitespace guards and helicoContactPairs top clamping.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "featurise/helico_contacts.h"

static lf::Batch makeBatch() {
  lf::Batch b;
  b.tokens = 10;
  b.chains = {"ACDEFGHIKL"};
  b.chainKinds = {"protein"};
  b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  return b;
}

int main() {
  // 1. Whitespace-only --contacts-top must throw instead of silently truncating contacts to 0.
  {
    auto b = makeBatch();
    bool threw = false;
    try {
      lf::helicoContactState(b, "c.txt", "1 8\n", "   ");
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("--contacts-top=") != std::string::npos;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL case1: whitespace --contacts-top was accepted\n");
      return 1;
    }
  }

  // 2. Overflowing --contacts-top must throw instead of ignoring ERANGE.
  {
    auto b = makeBatch();
    bool threw = false;
    try {
      lf::helicoContactState(b, "c.txt", "1 8\n", "999999999999999999999999");
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("--contacts-top=") != std::string::npos;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL case2: overflowing --contacts-top was accepted\n");
      return 1;
    }
  }

  // 3. --mfold-ensemble exceeding INT_MAX (e.g. 2^32, 2^31, ERANGE) must throw before spawning cf-mfold.
  for (const char* bad : {"4294967296", "2147483648", "99999999999999999999", "   "}) {
    auto b = makeBatch();
    std::string said;
    bool threw = false;
    try {
      lf::predictedContacts(b, "/nonexistent_cf_mfold_probe", "", bad, 1, said);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("--mfold-ensemble=") != std::string::npos;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL case3: bad --mfold-ensemble=%s was not rejected at flag parse\n", bad);
      return 1;
    }
  }

  // 4. helicoContactPairs with top > pairs.size() must clamp instead of reading OOB.
  {
    auto b = makeBatch();
    std::vector<lf::ContactPair> pairs = {{0, 1, 0, 8, 2}};
    std::string summary = lf::helicoContactPairs(b, pairs, 10, "p.txt");
    if (summary.find("1 pairs") == std::string::npos || b.contactState[0 * 10 + 7] != 2.f) {
      std::fprintf(stderr, "FAIL case4: unexpected summary '%s'\n", summary.c_str());
      return 1;
    }
  }

  std::printf("PASS helico_contacts_bounds_test\n");
  return 0;
}
