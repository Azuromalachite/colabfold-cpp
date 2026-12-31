// Standalone regression test for bounds validation in featurise/af3_extras.h
// (af3ContactClasses, appendEsmContext, addChiralCentres).
// Build and run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/af3_extras_bounds_test.cpp -o /tmp/af3_extras_bounds_test && /tmp/af3_extras_bounds_test
#include "af3_extras.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

// Each case must name the guard it is for. Accepting any std::runtime_error made these
// cases self-confirming: a negative token count wraps to a huge size_t, so with the guard
// under test deleted a *later* guard ("token feature arrays shorter than tokens") still
// threw and the case still passed. Matching the message means deleting the named guard
// makes the case that names it fail.
void expectThrow(const char* label, const char* needle, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& ex) {
    const std::string message = ex.what();
    if (message.find(needle) != std::string::npos) return;
    std::fprintf(stderr, "FAIL (%s): expected a throw naming \"%s\", got \"%s\"\n",
                 label, needle, message.c_str());
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected a throw naming \"%s\" but it succeeded\n", label, needle);
  ++gFailed;
}

lf::Batch makeSmallBatch(int tokens) {
  lf::Batch b;
  b.tokens = tokens;
  b.aatype.assign((size_t)tokens, 0);
  b.isDna.assign((size_t)tokens, 0);
  b.isRna.assign((size_t)tokens, 0);
  return b;
}

}  // namespace

int main() {
  using namespace lf;

  // 1. af3ContactClasses bounds & negative ligand span handling.
  {
    expectThrow("af3ContactClasses negative tokens", "af3ContactClasses: negative token count", [&] {
      Batch b;
      b.tokens = -1;
      (void)af3ContactClasses(b);
    });
    expectThrow("af3ContactClasses short aatype", "af3ContactClasses: token feature arrays shorter than tokens", [&] {
      Batch b = makeSmallBatch(4);
      b.aatype.resize(2);
      (void)af3ContactClasses(b);
    });
    expectThrow("af3ContactClasses short isDna", "af3ContactClasses: token feature arrays shorter than tokens", [&] {
      Batch b = makeSmallBatch(4);
      b.isDna.resize(2);
      (void)af3ContactClasses(b);
    });
    expectThrow("af3ContactClasses short isRna", "af3ContactClasses: token feature arrays shorter than tokens", [&] {
      Batch b = makeSmallBatch(4);
      b.isRna.resize(2);
      (void)af3ContactClasses(b);
    });

    // Negative ligand span start must be safely ignored (no negative index heap OOB write),
    // while in-range entries and upper-bound clamping still work.
    Batch b = makeSmallBatch(4);
    LigandSpan negSpan;
    negSpan.from = -2;
    negSpan.count = 3;  // positions -2, -1 ignored; position 0 marked as ligand (1)
    LigandSpan hiSpan;
    hiSpan.from = 3;
    hiSpan.count = 5;   // position 3 marked as ligand (1); 4..7 clamped
    b.ligandSpans = {negSpan, hiSpan};
    std::vector<int> cls = af3ContactClasses(b);
    check(cls.size() == 4 && cls[0] == 1 && cls[1] == 2 && cls[2] == 2 && cls[3] == 1,
          "af3ContactClasses clamps negative and past-end ligand spans cleanly");
  }

  // 2. appendEsmContext index range validation (also protects addEsm2Inputs writes to ids[first + offset]).
  {
    Expanded req;
    ProteinContext badNeg;
    badNeg.residues = {"ALA", "GLY", "SER"};
    badNeg.indices = {-1, 1};
    req.proteinContexts[0] = badNeg;
    expectThrow("appendEsmContext negative index", "proteinContext index out of range", [&] {
      std::vector<int> ids;
      (void)appendEsmContext(ids, req, 0, 2, true);
    });

    ProteinContext badHigh;
    badHigh.residues = {"ALA", "GLY", "SER"};
    badHigh.indices = {0, 3};
    req.proteinContexts[1] = badHigh;
    expectThrow("appendEsmContext index >= residues.size()", "proteinContext index out of range", [&] {
      std::vector<int> ids;
      (void)appendEsmContext(ids, req, 1, 2, true);
    });

    ProteinContext okCtx;
    okCtx.residues = {"ALA", "GLY", "SER"};
    okCtx.indices = {0, 2};
    req.proteinContexts[2] = okCtx;
    std::vector<int> ids;
    const ProteinContext* res = appendEsmContext(ids, req, 2, 2, true);
    check(res != nullptr && ids.size() == 3, "appendEsmContext valid positive control");
  }

  // 3. addChiralCentres atom index bounds validation against refPos.size() / 3.
  {
    Batch b;
    // 4 atoms => 12 floats
    b.refPos = {
        0.f, 0.f, 0.f,
        1.f, 0.f, 0.f,
        0.f, 1.f, 0.f,
        0.f, 0.f, 1.f,
    };
    b.chiralKeys = {0, 1, 2, 3};
    {
      Entries e;
      addChiralCentres(e, b);
      check(true, "addChiralCentres valid positive control");
    }

    // Negative index in each of the 4 slots (c, i, j, k).
    for (int slot = 0; slot < 4; ++slot) {
      Batch bad = b;
      bad.chiralKeys[(size_t)slot] = -1;
      expectThrow("addChiralCentres negative atom index", "addChiralCentres: chiral atom index out of range", [&] {
        Entries e;
        addChiralCentres(e, bad);
      });
    }

    // Out-of-bounds index >= refPos.size() / 3 in each of the 4 slots.
    for (int slot = 0; slot < 4; ++slot) {
      Batch bad = b;
      bad.chiralKeys[(size_t)slot] = 4;
      expectThrow("addChiralCentres oob atom index", "addChiralCentres: chiral atom index out of range", [&] {
        Entries e;
        addChiralCentres(e, bad);
      });
    }

    // Truncated refPos (11 floats => only 3 complete atoms, so atom index 3 is OOB).
    {
      Batch trunc = b;
      trunc.refPos.resize(11);
      expectThrow("addChiralCentres truncated refPos", "addChiralCentres: chiral atom index out of range", [&] {
        Entries e;
        addChiralCentres(e, trunc);
      });
    }
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "af3_extras_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("af3_extras_bounds_test passed");
  return 0;
}
