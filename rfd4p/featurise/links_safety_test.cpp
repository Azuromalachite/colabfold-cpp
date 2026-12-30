/* Regression tests for valence-table bounds, BondRows bounds/self-loop degree sync,
 * and leavingGroups validation in rfd4p/featurise/links.h.
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Irfd4p/featurise \
 *     rfd4p/featurise/links_safety_test.cpp -o /tmp/links_safety && /tmp/links_safety
 */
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

  // 2. BondRows::add() / remove() bounds checks & self-loop deg synchronization.
  {
    BondRows br(3);
    expectThrows<std::out_of_range>([&] { br.add(0, 99, SINGLE); }, "BondRows::add OOB must throw");
    expectThrows<std::out_of_range>([&] { br.add(-1, 1, SINGLE); }, "BondRows::add negative index must throw");
    br.add(0, 0, SINGLE);
    require(br.deg[0] == 1.0 && br.degrees()[0] == 1.0, "self-loop deg[0] matches bondOrderSum(0) == 1");
    br.add(0, 0, DOUBLE);
    require(br.deg[0] == 2.0 && br.degrees()[0] == 2.0, "self-loop update keeps deg[0] == 2");
    // Exercise the !exactDeg fallback in degrees() (triggered by bond type >= 9) with a live self-loop.
    br.add(1, 2, 9);
    require(!br.exactDeg && br.deg[0] == 2.0 && br.degrees()[0] == 2.0,
            "!exactDeg fallback in degrees() must not double-count self-loop");
    br.remove(0, 0);
    require(br.deg[0] == 0.0 && br.degrees()[0] == 0.0, "self-loop remove returns deg[0] to 0");
    br.remove(-1, 99);  // OOB remove is a safe no-op
  }
  std::printf("PASS BondRows bounds & self-loop degree sync\n");

  // 3. leavingGroups() column & bond bounds validation (even when leaving is all false!).
  {
    Comp badCols;
    badCols.names = {"C1", "O1"};
    badCols.element = {"C"};
    badCols.leaving = {false, false};
    expectThrows<std::invalid_argument>([&] { (void)leavingGroups(&badCols); },
                                        "leavingGroups short element column must throw");

    Comp badBond;
    badBond.names = {"C1", "O1"};
    badBond.element = {"C", "O"};
    badBond.leaving = {false, true};
    badBond.bonds = {{0, 99, SINGLE}};
    expectThrows<std::out_of_range>([&] { (void)leavingGroups(&badBond); },
                                    "leavingGroups OOB bond must throw");
  }
  std::printf("PASS leavingGroups bounds validation\n");
  return 0;
}
