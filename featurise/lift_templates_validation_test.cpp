// Offline regression for template JSON validation when jobFromJson lifts inline templates.
// c++ -std=c++17 -O2 featurise/lift_templates_validation_test.cpp -o /tmp/lift_templates_validation_test && /tmp/lift_templates_validation_test
#include "job.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lf;

static bool throwsOnLift(const std::string& json, size_t maxTemplates = 4) {
  std::vector<std::vector<JobTemplate>> lifted;
  try {
    jobFromJson(json, &lifted, maxTemplates);
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

int main() {
  const std::string validTpl = R"({"mmcif":"data_T\n","queryIndices":[0],"templateIndices":[0]})";

  // 1. Unknown key inside a lifted template object must be refused.
  {
    const std::string j = R"({"name":"t1","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"AG","templates":[{"mmcif":"data_T\n","queryIndices":[0],"templateIndices":[0],"unexpectedKey":123}]}}]})";
    assert(throwsOnLift(j));
  }

  // 2. Non-array templates field must be refused.
  {
    const std::string j = R"({"name":"t2","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"AG","templates":"not-a-list"}}]})";
    assert(throwsOnLift(j));
  }

  // 3. Invalid 5th template (past default maxTemplates=4) must still be validated and refused.
  {
    std::string list = validTpl + "," + validTpl + "," + validTpl + "," + validTpl
                     + R"(,{"mmcif":"","queryIndices":[0],"templateIndices":[0]})";
    const std::string j = R"({"name":"t3","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"AG","templates":[)" + list + R"(]}}]})";
    assert(throwsOnLift(j, 4));
  }

  // 4. Unknown key on 5th template must also be refused.
  {
    std::string list = validTpl + "," + validTpl + "," + validTpl + "," + validTpl
                     + R"(,{"mmcif":"data_T\n","bogus":true})";
    const std::string j = R"({"name":"t4","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"AG","templates":[)" + list + R"(]}}]})";
    assert(throwsOnLift(j, 4));
  }

  // 5. Valid 5 templates succeed, lifting min(maxTemplates, 5) slots.
  {
    std::string list = validTpl + "," + validTpl + "," + validTpl + "," + validTpl + "," + validTpl;
    const std::string j = R"({"name":"t5","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"AG","templates":[)" + list + R"(]}}]})";
    std::vector<std::vector<JobTemplate>> lifted4;
    jobFromJson(j, &lifted4, 4);
    assert(lifted4.size() == 4);
    std::vector<std::vector<JobTemplate>> lifted5;
    jobFromJson(j, &lifted5, 5);
    assert(lifted5.size() == 5);
  }

  // 6. coordinateTarget boolean remains accepted.
  {
    const std::string j = R"({"name":"t6","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)"
        R"({"protein":{"id":"A","sequence":"AG","templates":[{"mmcif":"data_T\n","coordinateTarget":true}]}}]})";
    std::vector<std::vector<JobTemplate>> lifted;
    jobFromJson(j, &lifted, 4);
    assert(lifted.size() == 1 && lifted[0].size() == 1 && lifted[0][0].coordinateTarget);
  }

  std::cout << "Lifted template validation regression tests passed\n";
  return 0;
}
