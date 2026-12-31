// Standalone ASan/UBSan regression test for featurise/helico_contacts.h:
// 1. Sequence separation overflow UBSan: pa = -1, pb = INT_MAX and pa = INT_MIN, pb = 0
// 2. Strong exception safety (atomic b.contactState commit): pair 2 failure after pair 1 succeeds preserves prior state
// 3. Valid Helico contact output parity (including boundary separations 5 vs 6)
#include "helico_contacts.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

lf::Batch makeBatch() {
  lf::Batch b;
  b.tokens = 10;
  b.chains = {"ACDEFGHIKL"};
  b.chainKinds = {"protein"};
  b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  return b;
}

}  // namespace

int main() {
  // 1. Extreme sequence positions must not trigger UBSan signed-integer-overflow in pa - pb or std::abs(INT_MIN).
  {
    auto b = makeBatch();
    const std::vector<std::vector<int>> pos = {{-2, INT_MAX, 10, 20, 30, 40, 50, 60, 70, 80}};
    const std::vector<lf::ContactPair> pairs = {{0, 1, 0, 2, 2}};
    const std::string said = lf::helicoContactPairs(b, pairs, pairs.size(), "extreme0", &pos);
    require(said.find("1 pairs") != std::string::npos, "pa=-2, pb=INT_MAX must be kept as distant pair");
    require(b.contactState[0 * 10 + 1] == 2.f && b.contactState[1 * 10 + 0] == 2.f,
            "pa=-2, pb=INT_MAX must populate symmetric contactState");
  }
  {
    auto b = makeBatch();
    const std::vector<std::vector<int>> pos = {{-1, INT_MAX, 10, 20, 30, 40, 50, 60, 70, 80}};
    const std::vector<lf::ContactPair> pairs = {{0, 1, 0, 2, 2}};
    const std::string said = lf::helicoContactPairs(b, pairs, pairs.size(), "extreme1", &pos);
    require(said.find("1 pairs") != std::string::npos, "pa=-1, pb=INT_MAX must be kept as distant pair");
    require(b.contactState[0 * 10 + 1] == 2.f && b.contactState[1 * 10 + 0] == 2.f,
            "pa=-1, pb=INT_MAX must populate symmetric contactState");
  }
  {
    auto b = makeBatch();
    const std::vector<std::vector<int>> pos = {{INT_MIN, 0, 10, 20, 30, 40, 50, 60, 70, 80}};
    const std::vector<lf::ContactPair> pairs = {{0, 1, 0, 2, 1}};
    const std::string said = lf::helicoContactPairs(b, pairs, pairs.size(), "extreme2", &pos);
    require(said.find("1 pairs") != std::string::npos, "pa=INT_MIN, pb=0 must be kept as distant pair");
    require(b.contactState[0 * 10 + 1] == 1.f && b.contactState[1 * 10 + 0] == 1.f,
            "pa=INT_MIN, pb=0 must populate symmetric contactState");
  }

  // 2. Strong exception safety: if pair 2 fails after pair 1 succeeds, b.contactState must remain unchanged.
  {
    auto b = makeBatch();
    const std::vector<float> sentinel = {42.f, 7.f, 9.f};
    b.contactState = sentinel;
    const std::vector<lf::ContactPair> pairs = {
        {0, 1, 0, 8, 2},   // valid pair
        {0, 1, 0, 99, 2},  // invalid residue -> throws
    };
    bool threw = false;
    try {
      (void)lf::helicoContactPairs(b, pairs, pairs.size(), "partial.txt");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "out-of-range pair 2 must throw runtime_error");
    require(b.contactState == sentinel, "failed helicoContactPairs must not corrupt prior b.contactState");
  }
  {
    // Also verify rollback on positions-mode immediate throw after pair 1 succeeds.
    auto b = makeBatch();
    b.residueOfToken[9] = -1;  // residue 10 has no consumed token
    const std::vector<float> sentinel = {13.f, 37.f};
    b.contactState = sentinel;
    const std::vector<std::vector<int>> pos = {{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}};
    const std::vector<lf::ContactPair> pairs = {
        {0, 1, 0, 8, 2},   // valid pair
        {0, 1, 0, 10, 2},  // unconsumed token -> throws immediately
    };
    bool threw = false;
    try {
      (void)lf::helicoContactPairs(b, pairs, pairs.size(), "helicoContacts", &pos);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "unconsumed token pair 2 must throw runtime_error");
    require(b.contactState == sentinel, "failed positions-mode helicoContactPairs must preserve b.contactState");
  }

  // 3. Valid contact output parity (separation 5 dropped, separation 6 kept, symmetric state).
  {
    auto b = makeBatch();
    const std::vector<lf::ContactPair> pairs = {
        {0, 1, 0, 6, 2},  // sep = 5 -> dropped
        {0, 1, 0, 7, 2},  // sep = 6 -> kept (present)
        {0, 2, 0, 9, 1},  // sep = 7 -> kept (absent)
    };
    const std::string said = lf::helicoContactPairs(b, pairs, pairs.size(), "valid.txt");
    require(said.find("2 pairs") != std::string::npos, "valid summary must report 2 kept pairs");
    require(said.find("1 closer than 6") != std::string::npos, "valid summary must report 1 close pair dropped");
    require(b.contactState.size() == 100, "contactState must be 10x10");
    require(b.contactState[0 * 10 + 5] == 0.f, "sep=5 pair must remain 0 (unknown)");
    require(b.contactState[0 * 10 + 6] == 2.f && b.contactState[6 * 10 + 0] == 2.f, "sep=6 pair must be 2");
    require(b.contactState[1 * 10 + 8] == 1.f && b.contactState[8 * 10 + 1] == 1.f, "sep=7 pair must be 1");
  }

  std::printf("PASS helico_contacts_sep_atomic_test\n");
  return 0;
}
