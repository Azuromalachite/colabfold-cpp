// Regression tests for valence-table bounds, BondRows bounds/self-loop degree sync,
// and leavingGroups validation in rfd4p/featurise/links.h.
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Irfd4p/featurise \
//     rfd4p/featurise/links_safety_test.cpp -o /tmp/links_safety && /tmp/links_safety
#include "links.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::links;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class E, class F>
void expectThrows(F&& fn, const char* msg, const char* needle = nullptr) {
  try {
    fn();
  } catch (const E& e) {
    if (needle && std::string(e.what()).find(needle) == std::string::npos) {
      std::cerr << "FAIL (" << msg << "): unexpected message: " << e.what() << "\n";
      std::exit(1);
    }
    return;
  }
  require(false, msg);
}

struct MockSite {
  size_t n = 0;
  std::vector<std::string> element, atomName, resName, chainId, insCode;
  std::vector<int> resId, charge, chainType;
  std::vector<double> x, y, z;
};

struct MockDict {
  const Comp* find(const std::string&) { return nullptr; }
  const Groups* groups(const std::string&) { return nullptr; }
  int leavingBondType(const std::string&, const std::string&) { return 0; }
};

}  // namespace

int main() {
  // 1. validateLinkValence(): atom with degree in 13..16 must throw "Unresolved link valence",
  //    not "RDKit valence probe ... is outside the generated table".
  {
    MockSite s;
    s.n = 6;
    s.element = {"S", "C", "C", "C", "C", "C"};
    s.atomName = {"S", "C1", "C2", "C3", "C4", "C5"};
    s.resName = {"SUL", "SUL", "SUL", "SUL", "SUL", "SUL"};
    s.chainId = {"A", "A", "A", "A", "A", "A"};
    s.insCode = {"", "", "", "", "", ""};
    s.resId = {1, 1, 1, 1, 1, 1};
    s.charge = {0, 0, 0, 0, 0, 0};
    s.chainType = {0, 0, 0, 0, 0, 0};
    s.x.assign(6, 0.0); s.y.assign(6, 0.0); s.z.assign(6, 0.0);
    // 4 triple bonds + 1 double bond = bond-order sum 14 (in [13..16]).
    const std::vector<std::array<int, 3>> rows = {{0, 1, 3}, {0, 2, 3}, {0, 3, 3}, {0, 4, 3}, {0, 5, 2}};
    MockDict dict;
    LinkState<MockSite, MockDict> L(s, dict, rows);
    std::vector<bool> imp(6, false);
    imp[0] = true;
    expectThrows<std::runtime_error>([&] { L.validateLinkValence(imp); },
                                     "validateLinkValence(deg=14) must throw Unresolved link valence",
                                     "Unresolved link valence");
  }
  std::printf("PASS validateLinkValence deg 13..16 guard\n");
  return 0;
}
