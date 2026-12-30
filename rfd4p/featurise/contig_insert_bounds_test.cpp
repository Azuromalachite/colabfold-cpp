// Standalone regression test for bounds validation in rfd4p::contig::insertExpandableSegment.
#include "contig.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ct = rfd4p::contig;
namespace at = rfd4p::atoms;
namespace cf = rfd4p::cif;
namespace tb = rfd4p::tables;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

void expectThrow(const char* label, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error but succeeded\n", label);
  ++gFailed;
}

at::AtomArray makeSmallProtein() {
  static constexpr const char* kAtoms[4] = {"N", "CA", "C", "O"};
  static constexpr const char* kElems[4] = {"N", "C", "C", "O"};
  const size_t total = 8;  // 2 residues x 4 atoms
  at::AtomArray a;
  a.site.n = total;
  at::forEachColumn(a, [total](auto& col) {
    using V = std::decay_t<decltype(col)>;
    if constexpr (std::is_same_v<V, std::vector<std::string>>) col.assign(total, std::string());
    else if constexpr (std::is_same_v<V, std::vector<double>>) col.assign(total, 0.0);
    else col.assign(total, 0);
  });
  for (size_t i = 0; i < total; ++i) {
    const int r = static_cast<int>(i / 4);
    const size_t k = i % 4;
    a.site.chainId[i] = "A";
    a.site.resName[i] = "ALA";
    a.site.atomName[i] = kAtoms[k];
    a.site.element[i] = kElems[k];
    a.site.resId[i] = r + 1;
    a.site.authSeqId[i] = r + 1;
    a.site.atomId[i] = static_cast<int>(i + 1);
    a.site.labelEntityId[i] = 1;
    a.site.chainType[i] = tb::CT_POLYPEPTIDE_L;
    a.site.isPolymer[i] = 1;
    a.site.occupancy[i] = 1.0;
    a.site.bFactor[i] = 20.0;
    a.site.labelAltId[i] = ".";
    a.site.chemCompType[i] = "L-PEPTIDE LINKING";
    a.site.x[i] = static_cast<double>(i);
  }
  a.ids = cf::computeIds(a.site, a.bonds);
  a.ann.ints["condition_index_1_residue"].assign(total, 1);
  a.ann.strings["condition_cath-label_1_residue"].assign(total, "1.10.8.10");
  a.ann.floats["custom_1col"].assign(total, 1.5);
  a.ann.floats["custom_3col"].assign(total * 3, 2.5);
  return a;
}

}  // namespace

int main() {
  const at::AtomArray base = makeSmallProtein();
  ct::InsertWhere mid;
  mid.newChain = false;
  mid.atomIdx = 3;
  mid.insertBefore = false;

  // 1. Positive control: valid splice succeeds and increments atom count by 1.
  {
    at::AtomArray out = ct::insertExpandableSegment(&base, 2, 5, mid);
    check(out.n() == base.n() + 1, "valid insertExpandableSegment increments atom count");
    check(out.site.resName[4] == "2-5", "valid insertExpandableSegment writes stub resName");
    check(out.ann.ints.at("condition_index_1_residue").size() == out.n(), "int ann spliced");
    check(out.ann.strings.at("condition_cath-label_1_residue").size() == out.n(), "string ann spliced");
    check(out.ann.floats.at("custom_1col").size() == out.n(), "1-col float ann spliced");
    check(out.ann.floats.at("custom_3col").size() == out.n() * 3, "3-col float ann spliced");
  }

  // 2. Invalid segment range (negative segMin, segMax < segMin).
  expectThrow("negative segMin", [&] {
    (void)ct::insertExpandableSegment(&base, -1, 5, mid);
  });
  expectThrow("inverted segMax < segMin", [&] {
    (void)ct::insertExpandableSegment(&base, 6, 3, mid);
  });

  // 3. Invalid atomIdx when !where.newChain.
  expectThrow("negative atomIdx", [&] {
    ct::InsertWhere w = mid;
    w.atomIdx = -1;
    (void)ct::insertExpandableSegment(&base, 1, 3, w);
  });
  expectThrow("atomIdx >= n", [&] {
    ct::InsertWhere w = mid;
    w.atomIdx = static_cast<int>(base.n());
    (void)ct::insertExpandableSegment(&base, 1, 3, w);
  });

  // 4. Short ids.chainIid (non-empty but < n).
  expectThrow("short ids.chainIid", [&] {
    at::AtomArray bad = base;
    bad.ids.chainIid.resize(2);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });

  // 5. Short site column (< n).
  expectThrow("short site.chainId", [&] {
    at::AtomArray bad = base;
    bad.site.chainId.resize(2);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });
  expectThrow("short site.resId", [&] {
    at::AtomArray bad = base;
    bad.site.resId.resize(2);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });

  // 6. Short annotation columns (ints, strings, floats).
  expectThrow("short ann.ints", [&] {
    at::AtomArray bad = base;
    bad.ann.ints["condition_index_1_residue"].resize(2);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });
  expectThrow("short ann.strings", [&] {
    at::AtomArray bad = base;
    bad.ann.strings["condition_cath-label_1_residue"].resize(2);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });
  expectThrow("short ann.floats", [&] {
    at::AtomArray bad = base;
    bad.ann.floats["custom_1col"].resize(2);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });
  expectThrow("bad 3-col ann.floats", [&] {
    at::AtomArray bad = base;
    bad.ann.floats["custom_3col"].resize(base.n() * 3 - 1);
    (void)ct::insertExpandableSegment(&bad, 1, 3, mid);
  });

  if (gFailed != 0) {
    std::fprintf(stderr, "contig_insert_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("contig_insert_bounds_test passed");
  return 0;
}
