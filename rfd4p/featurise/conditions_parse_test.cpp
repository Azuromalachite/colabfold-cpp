// Offline regression for enum "-" / overflow parsing and centroid strict float parsing in rfd4p::conditions.
// c++ -std=c++17 -O2 rfd4p/featurise/conditions_parse_test.cpp -o /tmp/conditions_parse_test && /tmp/conditions_parse_test
#include "conditions.h"
#include <cassert>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static rfd4p::atoms::AtomArray makeSingleAtom() {
  rfd4p::atoms::AtomArray a;
  a.site.n = 1;
  a.site.atomName = {"CA"};
  a.site.element = {"C"};
  a.site.atomicNumber = {6};
  a.site.resName = {"ALA"};
  a.site.chainId = {"A"};
  a.site.insCode = {""};
  a.site.resId = {1};
  a.site.authSeqId = {1};
  a.site.charge = {0};
  a.site.isPolymer = {1};
  a.site.isAromatic = {0};
  a.site.chainType = {rfd4p::tables::CT_POLYPEPTIDE_L};
  a.site.x = {1.0}; a.site.y = {2.0}; a.site.z = {3.0};
  a.ids.chainIid = {"A_1"};
  a.ids.pnUnitIid = {"A_1"};
  a.ids.moleculeIid = {0};
  a.ids.moleculeEntity = {1};
  a.tokenId = {0};
  return a;
}

static bool exitsNonZero(const std::string& condName, const std::string& val) {
  pid_t pid = fork();
  if (pid == 0) {
    auto a = makeSingleAtom();
    rfd4p::conditions::Entry e;
    e.select = "sel('A')";
    e.keys = 1;
    rfd4p::conditions::Spec spec = {{condName, {{val, {e}}}}};
    rfd4p::conditions::applyConditions(a, spec, {1});
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}

int main() {
  // 1. Invalid enum values ("-" and overflowing integers) must be refused, not parsed as 0.
  assert(exitsNonZero("C_RAS", "-"));
  assert(exitsNonZero("C_RAS", "4294967296"));

  // Valid enum integer/name still works.
  {
    auto a = makeSingleAtom();
    rfd4p::conditions::Entry e; e.select = "sel('A')"; e.keys = 1;
    rfd4p::conditions::applyConditions(a, {{"C_RAS", {{"1", {e}}}}}, {1});
    assert(a.ann.ints.at("condition_rasa-binned_1_atom")[0] == 1);
  }

  // 2. Non-numeric, empty, or trailing-garbage C_CENTROID components must be refused.
  assert(exitsNonZero("C_CENTROID", "a, b, c"));
  assert(exitsNonZero("C_CENTROID", "1.0, , 3.0"));
  assert(exitsNonZero("C_CENTROID", "1.5xyz, 2.0, 3.0"));

  // Valid C_CENTROID still works.
  {
    auto a = makeSingleAtom();
    rfd4p::conditions::Entry e; e.select = "sel('A')"; e.keys = 1;
    rfd4p::conditions::applyConditions(a, {{"C_CENTROID", {{"1.5, -2.25, 3.0", {e}}}}}, {1});
    const auto& c = a.ann.floats.at("condition_ChainCentroid_1_atom");
    assert(c[0] == 1.5 && c[1] == -2.25 && c[2] == 3.0);
  }

  std::cout << "rfd4p::conditions enum and centroid parsing tests passed\n";
  return 0;
}
