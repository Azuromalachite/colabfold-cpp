// Standalone ASan/UBSan regression test for rfd4p/featurise/links.h BondRows & LinkState bounds:
// 1. BondRows::type() key aliasing for negative / out-of-range indices (e.g. (-1, 12) aliasing (0, 2) at n=10)
// 2. BondRows(-1) negative atom count rejected with std::invalid_argument
// 3. OOB rowsOf / bondOrderSum / of / hydrogensOf rejected with std::out_of_range
// 4. Short LinkState parallel column & OOB inferLinkOrder rejected cleanly
// 5. Valid BondRows & LinkState operations parity
#include "links.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::links;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class E, class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const E&) {
    return;
  }
  require(false, msg);
}

struct MiniSite {
  size_t n = 0;
  std::vector<std::string> element, atomName, resName, chainId, insCode;
  std::vector<int> resId, charge, chainType;
  std::vector<double> x, y, z;
};

using MiniDict = Dictionary<std::map<std::string, std::map<std::string, std::vector<std::string>>>>;

MiniSite makeValidSite() {
  MiniSite s;
  s.n = 3;
  s.element = {"C", "O", "H"};
  s.atomName = {"C", "O", "H1"};
  s.resName = {"ALA", "ALA", "ALA"};
  s.chainId = {"A", "A", "A"};
  s.insCode = {"", "", ""};
  s.resId = {1, 1, 1};
  s.charge = {0, 0, 0};
  s.chainType = {0, 0, 0};
  s.x = {0.0, 1.2, -1.0};
  s.y = {0.0, 0.0, 0.0};
  s.z = {0.0, 0.0, 0.0};
  return s;
}

}  // namespace

int main() {
  // 1. BondRows(10) key aliasing: key(-1, 12) == -1*10 + 12 == 2 == key(0, 2) and key(0, 12) == 12 == key(1, 2).
  {
    BondRows br(10);
    br.add(0, 2, DOUBLE);
    br.add(1, 2, SINGLE);
    require(br.type(0, 2) == DOUBLE, "valid bond (0, 2) must return DOUBLE");
    require(br.type(1, 2) == SINGLE, "valid bond (1, 2) must return SINGLE");
    require(br.type(-1, 12) == -1, "OOB (-1, 12) must not alias (0, 2)");
    require(br.type(0, 12) == -1, "OOB (0, 12) must not alias (1, 2)");
    require(br.type(-1, -1) == -1, "negative indices must return -1");
    require(br.type(10, 0) == -1, "index == n must return -1");
  }

  // 2. Negative atom count in BondRows constructor must throw std::invalid_argument.
  expectThrows<std::invalid_argument>([] { BondRows br(-1); (void)br; },
                                      "BondRows(-1) must throw invalid_argument");

  // 3. OOB rowsOf / bondOrderSum / of / hydrogensOf must throw std::out_of_range.
  {
    BondRows br(3);
    br.add(0, 1, DOUBLE);
    br.add(0, 2, SINGLE);
    expectThrows<std::out_of_range>([&] { (void)br.rowsOf(-1); }, "rowsOf(-1) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)br.rowsOf(3); }, "rowsOf(3) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)br.bondOrderSum(-1); }, "bondOrderSum(-1) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)br.bondOrderSum(3); }, "bondOrderSum(3) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)br.of(3); }, "of(3) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)br.hydrogensOf(-1, {"C", "O", "H"}); },
                                    "hydrogensOf(-1) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)br.hydrogensOf(0, {"C"}); },
                                    "hydrogensOf with short element vector must throw out_of_range");

    // Valid operations still work identically.
    require(br.bondOrderSum(0) == 3, "valid bondOrderSum(0) == 3");
    require(br.of(0).size() == 2, "valid of(0) has 2 neighbors");
    const auto hs = br.hydrogensOf(0, {"C", "O", "H"});
    require(hs.size() == 1 && hs[0] == 2, "valid hydrogensOf(0) returns {2}");
  }

  // 4. Short LinkState parallel column and OOB inferLinkOrder must throw cleanly.
  {
    MiniDict dict;
    MiniSite bad = makeValidSite();
    bad.resName.pop_back();  // shorter than site.n == 3
    expectThrows<std::invalid_argument>([&] {
      LinkState<MiniSite, MiniDict> L(bad, dict, {});
      (void)L;
    }, "LinkState with short parallel column must throw invalid_argument");

    MiniSite ok = makeValidSite();
    expectThrows<std::out_of_range>([&] { (void)inferLinkOrder(ok, -1, 1, dict, true); },
                                    "inferLinkOrder(-1, 1) must throw out_of_range");
    expectThrows<std::out_of_range>([&] { (void)inferLinkOrder(ok, 0, 99, dict, true); },
                                    "inferLinkOrder(0, 99) must throw out_of_range");

    // Valid LinkState construction & result parity.
    LinkState<MiniSite, MiniDict> L(ok, dict, {{0, 1, DOUBLE}, {0, 2, SINGLE}});
    const Product prod = L.result();
    require(prod.alive.size() == 3 && prod.bonds.size() == 2, "valid LinkState preserves atoms and bonds");
  }

  std::printf("PASS links_bondrows_bounds_test\n");
  return 0;
}
