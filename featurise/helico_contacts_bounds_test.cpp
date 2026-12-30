// Standalone ASan/UBSan regression test for featurise/helico_contacts.h bounds guards.
#include "helico_contacts.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool throwsRuntime(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const std::runtime_error&) { return true; }
}

}  // namespace

int main() {
  // 1. Short/empty residueOfToken with positive b.tokens must throw instead of heap-OOB-reading.
  {
    lf::Batch b;
    b.tokens = 8;
    b.chains = {"AAAAAAAA"};
    assert(throwsRuntime([&] { (void)lf::helicoContactState(b, "contacts.txt", "1 7\n", ""); }));
  }

  // 2. Negative b.tokens must throw instead of wrapping (size_t)T * T.
  {
    lf::Batch b;
    b.tokens = -1;
    b.chains = {"AAAAAAAA"};
    assert(throwsRuntime([&] { (void)lf::helicoContactPairs(b, {}, 0, "contacts.txt"); }));
  }

  // 3. Mismatched positions outer/inner sizes must throw instead of heap-OOB-reading posPtr.
  {
    lf::Batch b;
    b.tokens = 8;
    b.chains = {"AAAAAAAA"};
    b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<std::vector<int>> badInner = {{1, 2}};
    assert(throwsRuntime([&] {
      (void)lf::helicoContactPairs(b, {{0, 1, 0, 7, 2}}, 1, "test", &badInner);
    }));
    std::vector<std::vector<int>> badOuter = {};
    assert(throwsRuntime([&] {
      (void)lf::helicoContactPairs(b, {{0, 1, 0, 7, 2}}, 1, "test", &badOuter);
    }));
  }

  // 4. Positive control: valid batch & positions emit symmetric contactState cleanly.
  {
    lf::Batch b;
    b.tokens = 8;
    b.chains = {"AAAAAAAA"};
    b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<std::vector<int>> goodPos = {{1, 2, 3, 4, 5, 6, 7, 8}};
    const std::string msg = lf::helicoContactPairs(b, {{0, 1, 0, 7, 2}}, 1, "test", &goodPos);
    assert(msg.find("1 pairs") != std::string::npos);
    assert(b.contactState.size() == 64);
    assert(b.contactState[0 * 8 + 6] == 2.f && b.contactState[6 * 8 + 0] == 2.f);
  }

  std::printf("PASS helico_contacts_bounds_test\n");
  return 0;
}
