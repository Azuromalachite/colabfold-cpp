// Offline ASan/UBSan regression for out-of-range atomic numbers in inchi_restore.h kElTable lookups:
// kElTable has kElTableLen=126 entries (valid 1-based z in 1..124, index 0 and 3..125),
// so z >= 125 (including ERR_ELEM=255) or z < 1 must never index past kElTable.
// Compile & run:
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/inchi_eltable_bounds_test.cpp -o /tmp/inchi_eltable_bounds_test && /tmp/inchi_eltable_bounds_test
#include "inchi_restore.h"

#include <cassert>
#include <iostream>

int main() {
  using namespace lf::chem::inchi;

  // Valid boundary elements: H (z=1), He (z=2), C (z=6), Fe (z=26), Og (z=118), Zx (z=124 -> index 125).
  assert(elementSymbol(1) == "H");
  assert(elementSymbol(2) == "He");
  assert(elementSymbol(6) == "C");
  assert(elementSymbol(118) == "Og");
  assert(elementSymbol(124) == "Zx");
  assert(restore_detail::getElValence(1, 0, 0) == 1);
  assert(restore_detail::getElValence(6, 0, 0) == 4);
  assert(restore_detail::getElValence(124, 0, 0) == 1);
  assert(restore_detail::isMetal(26));
  assert(!restore_detail::isMetal(6));
  assert(restore_detail::skipAddH(124) == 1);

  // Out-of-range z values (including z=125 -> index 126, ERR_ELEM=255, and z<=0) must stay in bounds.
  for (int badZ : {-5, -1, 0, 125, 126, 255, 10000}) {
    assert(elementSymbol(badZ).empty());
    assert(restore_detail::getElValence(badZ, 0, 0) == 0);
    assert(!restore_detail::isMetal(badZ));
    assert(restore_detail::skipAddH(badZ) == 0);
  }

  std::cout << "inchi_eltable_bounds_test: ok\n";
  return 0;
}
