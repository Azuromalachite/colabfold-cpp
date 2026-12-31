// Standalone ASan/UBSan regression test for featurise/nucleo_templates.h:
//   1. mapRnaTemplate validates sequences.size() == kinds.size() before indexing sequences[i].
//   2. nucleoTemplates validates b.tokens >= 0, b.asymId.size() >= T, b.residueIndex.size() >= T,
//      and avoids signed overflow when b.asymId[t] == INT_MIN.
//   3. Positive control maps valid RNA template coordinates cleanly.
#include "nucleo_templates.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Accepts only a std::runtime_error whose message contains `needle`, so a case
// cannot be satisfied by a different guard firing for a different reason.
bool throwsRuntime(const std::function<void()>& fn, const char* needle) {
  try {
    fn();
    std::cerr << "no exception; expected one naming \"" << needle << "\"\n";
    return false;
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return true;
    std::cerr << "wrong guard: expected \"" << needle << "\", got \"" << e.what() << "\"\n";
    return false;
  }
}

std::string makeMinimalRnaPdb() {
  return
      "ATOM      1  C1'   A A   1       1.000   2.000   3.000  1.00 10.00           C\n"
      "ATOM      2  C1'   G A   2       4.000   5.000   6.000  1.00 10.00           C\n";
}

}  // namespace

int main() {
  lf::RnaTemplateSpec spec;
  spec.text = makeMinimalRnaPdb();
  spec.label = "test.pdb";
  spec.options.kind = lf::Json::Object;

  // 1. mapRnaTemplate with mismatched sequences/kinds sizes must throw instead of OOB read.
  {
    require(throwsRuntime([&] {
              (void)lf::mapRnaTemplate(spec, {"AG"}, {"protein", "rna"}, {"A", "B"});
            }, "sequences and kinds size mismatch"),
            "mapRnaTemplate rejects sequences.size() < kinds.size()");
    require(throwsRuntime([&] {
              (void)lf::mapRnaTemplate(spec, {"AG", "CU"}, {"rna"}, {"A"});
            }, "sequences and kinds size mismatch"),
            "mapRnaTemplate rejects sequences.size() > kinds.size()");
  }

  // Build one valid slot for nucleoTemplates tests.
  const lf::RnaTemplateSlot validSlot = lf::mapRnaTemplate(spec, {"AG"}, {"rna"}, {"A"});
  const std::vector<lf::RnaTemplateSlot> slots = {validSlot};

  // 2. nucleoTemplates rejects negative tokens and short asymId / residueIndex.
  {
    lf::Entries E;
    std::vector<std::string> said;

    lf::Batch bNeg;
    bNeg.tokens = -1;
    require(throwsRuntime([&] { lf::nucleoTemplates(E, said, bNeg, slots); },
                          "negative batch token count"),
            "nucleoTemplates rejects negative b.tokens");

    lf::Batch bShortAsym;
    bShortAsym.tokens = 2;
    bShortAsym.asymId = {1};
    bShortAsym.residueIndex = {1, 2};
    require(throwsRuntime([&] { lf::nucleoTemplates(E, said, bShortAsym, slots); },
                          "shorter than token count"),
            "nucleoTemplates rejects short b.asymId");

    lf::Batch bShortRes;
    bShortRes.tokens = 2;
    bShortRes.asymId = {1, 1};
    bShortRes.residueIndex = {1};
    require(throwsRuntime([&] { lf::nucleoTemplates(E, said, bShortRes, slots); },
                          "shorter than token count"),
            "nucleoTemplates rejects short b.residueIndex");
  }

  // 3. nucleoTemplates with b.asymId[0] == INT_MIN must not trigger signed overflow UB.
  {
    lf::Entries E;
    std::vector<std::string> said;
    lf::Batch b;
    b.tokens = 2;
    b.asymId = {INT_MIN, 1};
    b.residueIndex = {1, 2};
    lf::nucleoTemplates(E, said, b, slots);

    const lf::Entries::E* maskEntry = nullptr;
    const lf::Entries::E* coordsEntry = nullptr;
    for (const auto& e : E.list) {
      if (e.name == "batch.rnaTemplate.0.mask") maskEntry = &e;
      if (e.name == "batch.rnaTemplate.0.coords") coordsEntry = &e;
    }
    require(maskEntry != nullptr && coordsEntry != nullptr, "template entries emitted");
    std::vector<float> mask(maskEntry->size());
    std::memcpy(mask.data(), maskEntry->data(), mask.size() * sizeof(float));
    std::vector<float> coords(coordsEntry->size());
    std::memcpy(coords.data(), coordsEntry->data(), coords.size() * sizeof(float));
    require(mask.size() == 2 && mask[0] == 0.f && mask[1] == 1.f,
            "INT_MIN asymId token skipped while valid token 1 mapped");
    require(coords.size() == 6 &&
            std::fabs(coords[3] - 4.f) < 1e-6f &&
            std::fabs(coords[4] - 5.f) < 1e-6f &&
            std::fabs(coords[5] - 6.f) < 1e-6f,
            "valid token 1 receives exact C1' coordinates");
  }

  // 4. Positive control: full 2-token RNA batch maps both residues.
  {
    lf::Entries E;
    std::vector<std::string> said;
    lf::Batch b;
    b.tokens = 2;
    b.asymId = {1, 1};
    b.residueIndex = {1, 2};
    lf::nucleoTemplates(E, said, b, slots);
    require(!said.empty() && said.back().find("2 tokens") != std::string::npos,
            "positive control maps both RNA template tokens");
  }

  std::printf("PASS nucleo_templates_bounds_test\n");
  return 0;
}
