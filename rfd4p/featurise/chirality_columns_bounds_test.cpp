// Standalone ASan/UBSan regression test for AtomSite column-length & subset bounds in rfd4p/featurise/chirality.h:
//   1. wlClasses (vector and map adj overloads): out-of-range subset atom index and short atomicNumber/charge/isAromatic.
//   2. annotate(): short x/y/z, resName, atomName, atomicNumber, charge, isAromatic, and isPolymer columns.
//   3. features(): short x/y/z and short isPolymer (when tokenIds & atomize are provided).
//   4. Valid tetrahedral ligand control passes wlClasses, annotate, and features cleanly.
//
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Irfd4p/featurise rfd4p/featurise/chirality_columns_bounds_test.cpp -o /tmp/chir_cols && /tmp/chir_cols
#include "chirality.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::chirality;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Ex, class Fn>
void expectThrowsContaining(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const Ex& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): unexpected message: %s\n", label, e.what());
    std::exit(1);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (%s): wrong exception type: %s\n", label, e.what());
    std::exit(1);
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing '%s'\n", label, needle);
  std::exit(1);
}

rfd4p::cif::AtomSite makeCompleteLigand() {
  rfd4p::cif::AtomSite a;
  a.n = 4;
  a.chainId = {"L", "L", "L", "L"};
  a.resName = {"LIG", "LIG", "LIG", "LIG"};
  a.resId = {1, 1, 1, 1};
  a.insCode = {"", "", "", ""};
  a.atomName = {"C1", "O1", "N1", "F1"};
  a.element = {"C", "O", "N", "F"};
  a.atomicNumber = {6, 8, 7, 9};
  a.charge = {0, 0, 0, 0};
  a.isAromatic = {0, 0, 0, 0};
  a.isPolymer = {0, 0, 0, 0};
  a.x = {0.0, 1.0, 0.0, 0.0};
  a.y = {0.0, 0.0, 1.0, 0.0};
  a.z = {0.0, 0.0, 0.0, 1.0};
  return a;
}

}  // namespace

int main() {
  const std::vector<rfd4p::cif::Bond> bonds = {
      {0, 1, rfd4p::tables::BT_SINGLE},
      {0, 2, rfd4p::tables::BT_SINGLE},
      {0, 3, rfd4p::tables::BT_SINGLE},
  };
  const rfd4p::cif::Annotations ann;

  // 1. wlClasses (both overloads): OOB subset index & short columns.
  {
    const auto a = makeCompleteLigand();
    std::vector<std::vector<Edge>> vAdj(4);
    std::map<int, std::vector<Edge>> mAdj;
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)wlClasses(a, {-1, 0}, vAdj, 99); },
        "subset atom index out of range", "wlClasses(vec) negative u");
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)wlClasses(a, {0, 4}, vAdj, -1); },
        "subset atom index out of range", "wlClasses(vec) u >= a.n");
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)wlClasses(a, {-2, 0}, mAdj, 99); },
        "subset atom index out of range", "wlClasses(map) negative u");
    expectThrowsContaining<std::out_of_range>(
        [&] { (void)wlClasses(a, {0, 9}, mAdj, -1); },
        "subset atom index out of range", "wlClasses(map) u >= a.n");

    auto shortCharge = makeCompleteLigand();
    shortCharge.charge.clear();
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)wlClasses(shortCharge, {0, 1}, vAdj, -1); },
        "AtomSite column shorter", "wlClasses(vec) empty charge");
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)wlClasses(shortCharge, {0, 1}, mAdj, -1); },
        "AtomSite column shorter", "wlClasses(map) empty charge");

    auto shortArom = makeCompleteLigand();
    shortArom.isAromatic.resize(2);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)wlClasses(shortArom, {0, 1}, vAdj, -1); },
        "AtomSite column shorter", "wlClasses(vec) short isAromatic");
  }

  // 2. annotate(): short AtomSite columns must throw std::invalid_argument instead of OOB.
  {
    auto bad = makeCompleteLigand();
    bad.x.resize(2);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate short x");

    bad = makeCompleteLigand();
    bad.resName.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate short resName");

    bad = makeCompleteLigand();
    bad.atomName.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate short atomName");

    bad = makeCompleteLigand();
    bad.atomicNumber.resize(1);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate short atomicNumber");

    bad = makeCompleteLigand();
    bad.charge.clear();
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate empty charge");

    bad = makeCompleteLigand();
    bad.isAromatic.clear();
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate empty isAromatic");

    bad = makeCompleteLigand();
    bad.isPolymer.clear();
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)annotate(bad, bonds, ann, {}); },
        "AtomSite column shorter", "annotate empty isPolymer when atomize empty");
  }

  // 3. features(): short coordinates or short isPolymer must throw std::invalid_argument instead of OOB.
  {
    Stereo st;
    st.chiralType = {1, 0, 0, 0};
    st.stereogenicBondAtoms = {0, 0, 0, 0};

    auto badCoords = makeCompleteLigand();
    badCoords.z.resize(2);
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)features(badCoords, bonds, ann, st, {}, {}); },
        "coordinate column shorter", "features short z");

    auto badPoly = makeCompleteLigand();
    badPoly.isPolymer.clear();
    expectThrowsContaining<std::invalid_argument>(
        [&] { (void)features(badPoly, bonds, ann, st, {0, 1, 2, 3}, {1, 1, 1, 1}); },
        "isPolymer column shorter", "features empty isPolymer with tokenIds & atomize");
  }

  // 4. Valid control: complete ligand runs wlClasses, annotate, and features cleanly.
  {
    const auto a = makeCompleteLigand();
    std::vector<std::vector<Edge>> vAdj(4);
    for (const auto& b : bonds) {
      vAdj[(size_t)b.u].push_back({b.v, b.type});
      vAdj[(size_t)b.v].push_back({b.u, b.type});
    }
    const auto cls = wlClasses(a, {0, 1, 2, 3}, vAdj, 0);
    require(cls.size() == 3, "valid wlClasses must label 3 non-excluded atoms");
    const Stereo st = annotate(a, bonds, ann, {});
    require(st.chiralType[0] == 1 || st.chiralType[0] == 2, "valid chiral center detected");
    const Features f = features(a, bonds, ann, st, {0, 1, 2, 3}, {1, 1, 1, 1});
    require(f.isChiralCenter[0] == 1, "valid features marks chiral center");
  }

  std::printf("PASS chirality_columns_bounds_test\n");
  return 0;
}
