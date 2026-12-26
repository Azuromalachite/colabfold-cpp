// Standalone regression test for integer overflow and unbounded expansion guards in rfd4p/featurise/atoms.h:
//   1. computeTokenBondFeatures: int64_t gap arithmetic, clamped virtual fillers, and llabs ring-closure check.
//   2. parseOperationExpression: strtoll endpoint validation, overflow-free inclusive loop, and expansion caps.
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/atoms_overflow_test.cpp -o /tmp/atoms_overflow_test && /tmp/atoms_overflow_test
#include <atoms.h>
#include <cassert>
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

rfd4p::atoms::AtomArray makeTwoResidueProtein(int resId0, int resId1, bool bonded) {
  const std::string cif =
      "data_gap\n"
      "loop_\n"
      "_entity.id\n"
      "_entity.type\n"
      "1 polymer\n"
      "loop_\n"
      "_atom_site.group_PDB\n"
      "_atom_site.id\n"
      "_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n"
      "_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n"
      "_atom_site.label_entity_id\n"
      "_atom_site.label_seq_id\n"
      "_atom_site.Cartn_x\n"
      "_atom_site.Cartn_y\n"
      "_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n"
      "_atom_site.B_iso_or_equiv\n"
      "_atom_site.auth_seq_id\n"
      "_atom_site.auth_asym_id\n"
      "_atom_site.pdbx_PDB_model_num\n"
      "ATOM 1 N N . ALA A 1 1 0.0 0.0 0.0 1.0 0.0 1 A 1\n"
      "ATOM 2 C CA . ALA A 1 1 1.458 0.0 0.0 1.0 0.0 1 A 1\n"
      "ATOM 3 C C . ALA A 1 1 2.009 1.420 0.0 1.0 0.0 1 A 1\n"
      "ATOM 4 O O . ALA A 1 1 1.251 2.390 0.0 1.0 0.0 1 A 1\n"
      "ATOM 5 C CB . ALA A 1 1 2.000 -0.770 1.200 1.0 0.0 1 A 1\n"
      "ATOM 6 N N . ALA A 1 2 3.330 1.500 0.0 1.0 0.0 2 A 1\n"
      "ATOM 7 C CA . ALA A 1 2 4.000 2.790 0.0 1.0 0.0 2 A 1\n"
      "ATOM 8 C C . ALA A 1 2 5.510 2.650 0.0 1.0 0.0 2 A 1\n"
      "ATOM 9 O O . ALA A 1 2 6.080 1.560 0.0 1.0 0.0 2 A 1\n"
      "ATOM 10 C CB . ALA A 1 2 3.550 3.600 1.210 1.0 0.0 2 A 1\n";

  rfd4p::atoms::AtomArray a = rfd4p::atoms::fromCif(cif, true);
  assert(a.n() == 10);
  for (size_t i = 0; i < a.n(); ++i) {
    a.site.resId[i] = (i < 5) ? resId0 : resId1;
  }
  if (!bonded) {
    std::vector<rfd4p::cif::Bond> kept;
    for (const auto& b : a.bonds) {
      if ((b.u < 5) == (b.v < 5)) kept.push_back(b);
    }
    a.bonds = std::move(kept);
  }
  return a;
}

template <class F>
void expectRuntimeError(F&& fn, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL: expected std::runtime_error for %s\n", label);
  assert(false);
}

}  // namespace

int main() {
  using namespace rfd4p::atoms;

  // 1. resIds = {-10, INT_MAX} previously overflowed signed int subtraction in fillResIdGaps
  //    (UB and wrapping negative, leaving the two residues disconnected with pathLength == 0).
  {
    AtomArray a = makeTwoResidueProtein(-10, INT_MAX, /*bonded=*/false);
    const int cutoff = 64;
    TokenBondFeatures tb = computeTokenBondFeatures(a, cutoff, /*fillResIdGaps=*/true);
    assert(tb.n == 2);
    assert(tb.pathLength[0 * 2 + 1] == cutoff + 1);
    assert(tb.pathLength[1 * 2 + 0] == cutoff + 1);
    assert(tb.pathLength[0 * 2 + 0] == 0);
    assert(tb.pathLength[1 * 2 + 1] == 0);
  }

  // 2. resIds = {1, INT_MAX} previously allocated ~INT_MAX virtual filler nodes (OOM / int overflow).
  {
    AtomArray a = makeTwoResidueProtein(1, INT_MAX, /*bonded=*/false);
    const int cutoff = 16;
    TokenBondFeatures tb = computeTokenBondFeatures(a, cutoff, /*fillResIdGaps=*/true);
    assert(tb.n == 2);
    assert(tb.pathLength[0 * 2 + 1] == cutoff + 1);
    assert(tb.pathLength[1 * 2 + 0] == cutoff + 1);
  }

  // 3. Bonded stand-in residues with resIds = {-10, INT_MAX} previously overflowed std::abs(resId1 - resId2).
  {
    AtomArray a = makeTwoResidueProtein(-10, INT_MAX, /*bonded=*/true);
    a.ann.ints["annotation_expsegmin_1_residue"] = std::vector<int>(a.n(), 0);
    TokenBondFeatures tb = computeTokenBondFeatures(a, 64, /*fillResIdGaps=*/false);
    assert(tb.n == 2);
    assert(tb.canonical[0 * 2 + 1] == 1);
    assert(tb.canonical[1 * 2 + 0] == -1);
  }

  // 4. parseOperationExpression("2147483647-2147483647") previously invoked INT_MAX + 1 signed overflow / infinite loop.
  {
    const auto ops = parseOperationExpression("2147483647-2147483647");
    assert(ops.size() == 1);
    assert(ops[0].size() == 1 && ops[0][0] == "2147483647");
  }

  // 5. Out-of-range endpoints, excessive range spans, and excessive Cartesian products throw std::runtime_error.
  expectRuntimeError([] { (void)parseOperationExpression("999999999999999999999-999999999999999999999"); },
                     "endpoint overflow");
  expectRuntimeError([] { (void)parseOperationExpression("0-2147483647"); },
                     "huge range span");
  expectRuntimeError([] { (void)parseOperationExpression("(1-100)(1-100)(1-10)"); },
                     "excessive Cartesian expansion");

  // 6. Normal positive controls for both functions.
  {
    AtomArray a = makeTwoResidueProtein(1, 5, /*bonded=*/false);
    TokenBondFeatures tb = computeTokenBondFeatures(a, 64, /*fillResIdGaps=*/true);
    assert(tb.n == 2);
    assert(tb.pathLength[0 * 2 + 1] == 4);
    assert(tb.pathLength[1 * 2 + 0] == 4);
  }
  {
    const auto ops = parseOperationExpression("(1-3)(4,5)");
    assert(ops.size() == 6);
    assert(ops[0] == (std::vector<std::string>{"1", "4"}));
    assert(ops[1] == (std::vector<std::string>{"1", "5"}));
    assert(ops[4] == (std::vector<std::string>{"3", "4"}));
    assert(ops[5] == (std::vector<std::string>{"3", "5"}));
    const auto emptyRev = parseOperationExpression("5-3");
    assert(emptyRev.empty());
  }

  std::printf("atoms_overflow_test: ok\n");
  return 0;
}
