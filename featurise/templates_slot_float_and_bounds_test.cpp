// Offline regression for float-cast-overflow and bounds guards in featurise/templates.h.
// Compile & run:
//   g++ -std=c++20 -O0 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/templates_slot_float_and_bounds_test.cpp -o /tmp/tpl_slot_test && /tmp/tpl_slot_test
#include "templates.h"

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

lf::TemplateStructure makeSingleResidueStructure(const std::string& resName, char code, double x, double y, double z) {
  lf::TemplateStructure s;
  s.chain = "A";
  s.sequence = std::string(1, code);
  lf::TemplateResidue r;
  r.number = "1";
  r.resName = resName;
  r.code = code;
  r.atoms = {
      {"N", {x, y, z}},
      {"CA", {x, y, z}},
      {"C", {x, y, z}},
      {"CB", {x, y, z}},
  };
  s.residues.push_back(std::move(r));
  return s;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. buildSlotPairs: coordinate narrowing overflow (> FLT_MAX / non-finite) across all branches.
  const double badCoords[] = {
      1.0e40,
      -1.0e40,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
  };
  const std::vector<std::pair<int, int>> pairs = {{0, 0}};
  for (double bad : badCoords) {
    // Fast dense path (standard ALA)
    {
      const auto s = makeSingleResidueStructure("ALA", 'A', bad, 0.0, 0.0);
      expectThrow("buildSlotPairs dense rejects out-of-range coord", [&] {
        (void)buildSlotPairs(s, 1, pairs, 0, nullptr, false);
      });
      // atom37 path
      expectThrow("buildSlotPairs atom37 rejects out-of-range coord", [&] {
        (void)buildSlotPairs(s, 1, pairs, 0, nullptr, true);
      });
    }
    // Non-standard residue policy.modified == 1
    {
      const auto s = makeSingleResidueStructure("SEP", 'X', bad, 0.0, 0.0);
      TemplatePolicy pol;
      pol.modified = 1;
      expectThrow("buildSlotPairs modified==1 rejects out-of-range coord", [&] {
        (void)buildSlotPairs(s, 1, pairs, 0, nullptr, false, pol);
      });
    }
    // Non-standard residue policy.modified == 3
    {
      const auto s = makeSingleResidueStructure("SEP", 'X', bad, 0.0, 0.0);
      TemplatePolicy pol;
      pol.modified = 3;
      expectThrow("buildSlotPairs modified==3 rejects out-of-range coord", [&] {
        (void)buildSlotPairs(s, 1, pairs, 0, nullptr, false, pol);
      });
    }
    // Fallback dense path (code outside A-Z, e.g. '?')
    {
      const auto s = makeSingleResidueStructure("ALA", '?', bad, 0.0, 0.0);
      expectThrow("buildSlotPairs fallback dense rejects out-of-range coord", [&] {
        (void)buildSlotPairs(s, 1, pairs, 0, nullptr, false);
      });
    }
  }

  // 2. buildTemplate on mmCIF with an out-of-float-range coordinate (1e40) must skip that atom
  //    without invoking float-cast-overflow UB inside residuesFromCifWithIndex.
  {
    const std::string cif =
        "data_huge\n"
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
        "ATOM 1 N N  ALA A 1 1 1.0 0.0 0.0 1.0\n"
        "ATOM 2 C CA ALA A 1 1 2.0 0.0 0.0 1.0\n"
        "ATOM 3 C C  ALA A 1 1 3.0 0.0 0.0 1.0\n"
        "ATOM 4 C CB ALA A 1 1 1e40 0.0 0.0 1.0\n";
    BuildOptions opt;
    opt.text = cif;
    opt.query = "A";
    opt.tokens = 1;
    const Built built = buildTemplate(opt);
    check(built.residues == 1 && built.slot.atoms == 3,
          "buildTemplate skips >FLT_MAX mmCIF atom without float-cast-overflow UB");
  }

  // 3. Negative tokens / slots and short buffer bounds across the 6 slot helpers.
  {
    const auto validStruct = makeSingleResidueStructure("ALA", 'A', 1.0, 2.0, 3.0);
    expectThrow("buildSlotPairs rejects negative tokens", [&] {
      (void)buildSlotPairs(validStruct, -1, pairs, 0, nullptr, false);
    });

    const TemplateSlot validSlot = buildSlotPairs(validStruct, 2, pairs, 0, nullptr, false);
    check(validSlot.covered == 1 && validSlot.atoms >= 4, "valid buildSlotPairs succeeds");

    // mergeTemplateSlots: short atomMask / atomPositions
    {
      TemplateSlot bad = validSlot;
      bad.atomMask.pop_back();
      expectThrow("mergeTemplateSlots rejects short atomMask", [&] {
        (void)mergeTemplateSlots({validSlot, bad});
      });
      TemplateSlot badPos = validSlot;
      badPos.atomPositions.pop_back();
      expectThrow("mergeTemplateSlots rejects short atomPositions", [&] {
        (void)mergeTemplateSlots({validSlot, badPos});
      });
    }

    // mergeAtom37Templates: negative tokens and short buffers
    {
      Built b;
      b.slot = buildSlotPairs(validStruct, 1, pairs, 0, nullptr, true);
      expectThrow("mergeAtom37Templates rejects negative tokens", [&] {
        (void)mergeAtom37Templates({b}, -1);
      });
      expectThrow("mergeAtom37Templates rejects tokens > aatype.size()", [&] {
        (void)mergeAtom37Templates({b}, 2);
      });
      Built shortMask = b;
      shortMask.slot.atomMask.pop_back();
      expectThrow("mergeAtom37Templates rejects short atomMask", [&] {
        (void)mergeAtom37Templates({shortMask}, 1);
      });
      Built shortPos = b;
      shortPos.slot.atomPositions.pop_back();
      expectThrow("mergeAtom37Templates rejects short atomPositions", [&] {
        (void)mergeAtom37Templates({shortPos}, 1);
      });
      const TemplateSlot merged = mergeAtom37Templates({b}, 1);
      check(merged.slots == 37 && merged.aatype.size() == 1, "valid mergeAtom37Templates succeeds");
    }

    // multichainMaskFor: negative tokens, short asymId, short coverage
    {
      const std::vector<int> asym = {1, 2};
      const std::vector<float> cov = {1.0f, 0.0f};
      expectThrow("multichainMaskFor rejects negative tokens", [&] {
        (void)multichainMaskFor(asym, -2, &cov, true);
      });
      expectThrow("multichainMaskFor rejects short asymId", [&] {
        (void)multichainMaskFor({1}, 2, &cov, false);
      });
      const std::vector<float> shortCov = {1.0f};
      expectThrow("multichainMaskFor rejects 1-element coverage for 2 tokens", [&] {
        (void)multichainMaskFor(asym, 2, &shortCov, true);
      });
      const auto emptyMask = multichainMaskFor({}, 0, nullptr, false);
      check(emptyMask.empty(), "multichainMaskFor allows tokens == 0");
      const auto validMask = multichainMaskFor(asym, 2, &cov, true);
      check(validMask.size() == 4 && validMask[0] == 1.0f && validMask[3] == 1.0f,
            "valid multichainMaskFor succeeds");
    }

    // coverageOf: negative tokens, negative slots, short atomMask
    {
      expectThrow("coverageOf rejects negative tokens", [&] {
        (void)coverageOf(validSlot, -1);
      });
      TemplateSlot negSlots = validSlot;
      negSlots.slots = -1;
      expectThrow("coverageOf rejects negative slots", [&] {
        (void)coverageOf(negSlots, 1);
      });
      TemplateSlot shortMask = validSlot;
      shortMask.atomMask.clear();
      expectThrow("coverageOf rejects short atomMask", [&] {
        (void)coverageOf(shortMask, 1);
      });
      const auto cov = coverageOf(validSlot, 2);
      check(cov.size() == 2 && cov[0] == 1.0f && cov[1] == 0.0f, "valid coverageOf succeeds");
    }

    // pseudoBeta: negative tokens, short aatype/positions/mask
    {
      std::vector<float> out, present;
      expectThrow("pseudoBeta rejects negative tokens", [&] {
        pseudoBeta(validSlot.aatype, validSlot.atomPositions, validSlot.atomMask, -1, out, present);
      });
      expectThrow("pseudoBeta rejects short aatype", [&] {
        pseudoBeta({0}, validSlot.atomPositions, validSlot.atomMask, 2, out, present);
      });
      expectThrow("pseudoBeta rejects short positions", [&] {
        pseudoBeta(validSlot.aatype, {0.f}, validSlot.atomMask, 2, out, present);
      });
      expectThrow("pseudoBeta rejects short mask", [&] {
        pseudoBeta(validSlot.aatype, validSlot.atomPositions, {0.f}, 2, out, present);
      });
      pseudoBeta(validSlot.aatype, validSlot.atomPositions, validSlot.atomMask, 2, out, present);
      check(out.size() == 6 && present.size() == 2 && present[0] == 1.0f && present[1] == 0.0f,
            "valid pseudoBeta succeeds");
    }
  }

  if (gFails != 0) return 1;
  std::printf("PASS templates_slot_float_and_bounds_test\n");
  return 0;
}
