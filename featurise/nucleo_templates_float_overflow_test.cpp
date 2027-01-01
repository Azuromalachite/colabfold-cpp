// Offline regression for float-cast-overflow guard in featurise/nucleo_templates.h.
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/nucleo_templates_float_overflow_test.cpp -o /tmp/nucleo_float_test && /tmp/nucleo_float_test
#include "nucleo_templates.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

void expectThrow(const char* msg, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  std::fprintf(stderr, "FAIL (expected throw): %s\n", msg);
  ++gFails;
}

lf::Batch makeTwoTokenRnaBatch() {
  lf::Batch b;
  b.tokens = 2;
  b.asymId = {1, 1};
  b.residueIndex = {1, 2};
  return b;
}

}  // namespace

int main() {
  using namespace lf;
  const Batch batch = makeTwoTokenRnaBatch();

  // 1. mmCIF C1' coordinate exceeding FLT_MAX (1e40) parsed via mapRnaTemplate -> nucleoTemplates.
  {
    const std::string cif =
        "data_rna_huge\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "ATOM 1 C \"C1'\" A A 1 1 1e40 2.0 3.0 1.0\n"
        "ATOM 2 C \"C1'\" G A 2 2 4.0 5.0 6.0 1.0\n";
    RnaTemplateSpec spec;
    spec.text = cif;
    spec.label = "huge.cif";
    spec.options.kind = Json::Object;
    expectThrow("mapRnaTemplate/nucleoTemplates rejects mmCIF coordinate > FLT_MAX", [&] {
      const RnaTemplateSlot slot = mapRnaTemplate(spec, {"AG"}, {"rna"}, {"A"});
      Entries E;
      std::vector<std::string> said;
      nucleoTemplates(E, said, batch, {slot});
    });
  }

  // 2. Manually constructed RnaTemplateSlot with out-of-range / non-finite coordinates.
  const double badVals[] = {
      1.0e40,
      -1.0e40,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
  };
  for (double bad : badVals) {
    RnaTemplateSlot slot;
    slot.label = "manual";
    slot.coords[{0, 1}] = {1.0, bad, 3.0};
    Entries E;
    std::vector<std::string> said;
    expectThrow("nucleoTemplates rejects non-finite or >FLT_MAX slot coordinate", [&] {
      nucleoTemplates(E, said, batch, {slot});
    });
  }

  // 3. Positive control: valid in-range coordinates narrow cleanly and emit expected mask/coords.
  {
    RnaTemplateSlot slot;
    slot.label = "valid";
    slot.coords[{0, 1}] = {1.25, -2.5, 3.75};
    Entries E;
    std::vector<std::string> said;
    nucleoTemplates(E, said, batch, {slot});
    check(!E.list.empty() && said.size() == 1, "valid nucleoTemplates succeeds");
  }

  if (gFails != 0) return 1;
  std::printf("PASS nucleo_templates_float_overflow_test\n");
  return 0;
}
