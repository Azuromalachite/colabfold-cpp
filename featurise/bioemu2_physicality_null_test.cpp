// Regression test for null, non-array, and length-mismatch JSON guards in bioemu2_physicality.h.
// c++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/bioemu2_physicality_null_test.cpp -o /tmp/bioemu2_physicality_null_test && /tmp/bioemu2_physicality_null_test
#include "bioemu2_physicality.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf::bioemu2::physicality;
using lf::Json;
using lf::input::array;
using lf::input::erase;
using lf::input::field;
using lf::input::json;
using lf::input::number;
using lf::input::object;
using lf::input::value;

namespace {

Json makeValidGlyGly() {
  return json(R"({
    "names": ["N","CA","C","O","N","CA","C","O"],
    "labels": ["GLY","GLY","GLY","GLY","GLY","GLY","GLY","GLY"],
    "residueIdx": [0,0,0,0,1,1,1,1],
    "atomAsym": [0,0,0,0,0,0,0,0],
    "element": [7,6,6,8,7,6,6,8],
    "bonds": [[0,1],[1,2],[2,3],[2,4],[4,5],[5,6],[6,7]],
    "declared": []
  })");
}

std::vector<Point> makeValidGlyGlyCoords() {
  return {
      {0.0, 0.0, 0.0},   {1.45, 0.0, 0.0},  {2.8, 0.5, 0.0},  {3.0, 1.7, 0.0},
      {3.85, -0.1, 0.0}, {5.2, 0.3, 0.0},   {6.6, 0.0, 0.0},  {7.0, 1.2, 0.0},
  };
}

void expectThrows(const char* label, const Json& bad, const std::vector<Point>& coords) {
  bool threw = false;
  try {
    (void)Protein(bad);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) throw std::runtime_error(std::string("Protein() did not throw for: ") + label);

  threw = false;
  try {
    (void)check(bad, coords, "high_quality");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  if (!threw) throw std::runtime_error(std::string("check() did not throw for: ") + label);
}

}  // namespace

int main() {
  const auto coords = makeValidGlyGlyCoords();

  // 1. Valid 2-residue GLY-GLY passes cleanly with zero violations.
  {
    const Json valid = makeValidGlyGly();
    const Json rep = check(valid, coords, "no_violations");
    assert(rep.get("status")->s == "passed");
    assert(rep.get("reason")->isNull());
    const Json* stats = rep.get("stats");
    assert(stats && stats->get("bad_bonds_backbone")->n == 0);
    assert(stats->get("bonds_mismatch")->n == 0);
    assert(stats->get("atoms_mismatch")->n == 0);
  }

  // 2. Empty object and non-object inputs must throw std::runtime_error (never null-deref).
  expectThrows("empty object", object(), {});
  expectThrows("null json", Json{}, {});
  expectThrows("array json", array(), {});
  expectThrows("number json", number(7), {});

  // 3. Missing each required array key must throw cleanly.
  for (const char* key : {"names", "atomAsym", "residueIdx", "labels", "element", "bonds", "declared"}) {
    Json bad = makeValidGlyGly();
    erase(bad, key);
    expectThrows((std::string("missing ") + key).c_str(), bad, coords);
  }

  // 4. Non-array values for each required key must throw cleanly.
  for (const char* key : {"names", "atomAsym", "residueIdx", "labels", "element", "bonds", "declared", "modelResidueIdx"}) {
    for (const char* raw : {"null", "42", "\"abc\"", "{}"}) {
      Json bad = makeValidGlyGly();
      field(bad, key) = json(raw);
      expectThrows((std::string("non-array ") + key + "=" + raw).c_str(), bad, coords);
    }
  }

  // 5. Length mismatches (both shorter and longer than names) must throw cleanly.
  for (const char* key : {"atomAsym", "residueIdx", "labels", "element"}) {
    {
      Json shorter = makeValidGlyGly();
      field(shorter, key).a.pop_back();
      expectThrows((std::string("shorter ") + key).c_str(), shorter, coords);
    }
    {
      Json longer = makeValidGlyGly();
      field(longer, key).a.push_back(field(longer, key).a.back());
      expectThrows((std::string("longer ") + key).c_str(), longer, coords);
    }
  }

  // 6. Element length mismatch must be caught even on single-residue chains skipped by the second loop.
  {
    Json single = json(R"({
      "names": ["N","CA","C","O"],
      "labels": ["GLY","GLY","GLY","GLY"],
      "residueIdx": [0,0,0,0],
      "atomAsym": [0,0,0,0],
      "element": [7,6],
      "bonds": [],
      "declared": []
    })");
    expectThrows("single-residue short element", single, {});
  }

  // 7. Non-string entries in names/labels and out-of-range element Z must throw cleanly.
  {
    Json badName = makeValidGlyGly();
    field(badName, "names").a[0] = number(1);
    expectThrows("non-string name", badName, coords);

    Json badLabel = makeValidGlyGly();
    field(badLabel, "labels").a[0] = Json{};
    expectThrows("non-string label", badLabel, coords);

    Json badElem = makeValidGlyGly();
    field(badElem, "element").a[0] = number(999);
    expectThrows("out-of-range element", badElem, coords);
  }

  // 8. Valid empty topology returns not_checked without throwing.
  {
    const Json emptyTopo = json(R"({
      "names": [], "labels": [], "residueIdx": [], "atomAsym": [],
      "element": [], "bonds": [], "declared": []
    })");
    const Json rep = check(emptyTopo, {}, "high_quality");
    assert(rep.get("status")->s == "not_checked");
  }

  std::cout << "bioemu2_physicality_null_test passed\n";
  return 0;
}
