// Regression test for af3_extras.h structuralLayout / addStructural / addEsm2Inputs bounds guards.
// Build and run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/af3_extras_structural_bounds_test.cpp -o /tmp/af3_extras_structural_bounds_test && /tmp/af3_extras_structural_bounds_test
#include "af3_extras.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Each case must name the guard it is for. Accepting any exception made these cases
// self-confirming: a negative token count wraps to a huge size_t, so with the guard
// under test deleted a *later* guard ("slot count overflow", "buffers shorter than
// tokens") still threw and the case still passed. Matching the message means deleting
// the named guard makes the case that names it fail.
template <class Fn>
void expectThrow(const char* name, const char* needle, Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& ex) {
    const std::string message = ex.what();
    if (message.find(needle) != std::string::npos) return;
    throw std::runtime_error(std::string(name) + ": expected a throw naming \"" + needle +
                             "\", got \"" + message + "\"");
  }
  throw std::runtime_error(std::string(name) + ": expected a throw naming \"" + needle + "\"");
}

lf::Batch makeMinimalBatch(int tokens, int dense) {
  lf::Batch b;
  b.tokens = tokens; b.dense = dense;
  const size_t slots = (size_t)tokens * (size_t)dense;
  b.refPos.assign(slots * 3u, 0.0f);
  b.refMask.assign(slots, 0.0f);
  b.refElement.assign(slots, 6);
  b.refCharge.assign(slots, 0);
  b.refAtomNameChars.assign(slots * 4u, 0);
  b.refSpaceUid.assign(slots, 0);
  b.residueIndex.assign((size_t)tokens, 1);
  b.tokenIndex.assign((size_t)tokens, 1);
  b.asymId.assign((size_t)tokens, 1);
  b.entityId.assign((size_t)tokens, 1);
  b.symId.assign((size_t)tokens, 1);
  b.aatype.assign((size_t)tokens, 0);
  b.residueOfToken.assign((size_t)tokens, 0);
  b.seqMask.assign((size_t)tokens, 1.0f);
  b.chainKinds = {"protein"};
  b.chainOfResidue = {0};
  for (int t = 0; t < tokens; ++t) {
    if (dense > 0) {
      b.refMask[(size_t)t * (size_t)dense] = 1.0f;
      b.refAtomNameChars[(size_t)t * (size_t)dense * 4u + 0] = 'C' - 32;
      b.refAtomNameChars[(size_t)t * (size_t)dense * 4u + 1] = 'A' - 32;
    }
  }
  return b;
}
}  // namespace

int main() {
  // 1. addStructural with short bondMatrix (1 element for 4 tokens) -> must throw instead of 8-byte OOB memcpy
  {
    auto b = makeMinimalBatch(4, 2);
    b.hasBonds = true;
    b.bondMatrix = {1.0f};
    lf::Entries e;
    expectThrow("addStructural short bondMatrix", "addStructural: bondMatrix shorter than tokens * tokens",
                [&] { lf::addStructural(e, b); });
  }
  // 2. structuralLayout with negative tokens / negative dense / short refMask
  {
    auto b = makeMinimalBatch(1, 2); b.tokens = -1;
    expectThrow("structuralLayout neg tokens", "structuralLayout: negative token or dense count",
                [&] { (void)lf::structuralLayout(b); });
    b = makeMinimalBatch(1, 2); b.dense = -1;
    expectThrow("structuralLayout neg dense", "structuralLayout: negative token or dense count",
                [&] { (void)lf::structuralLayout(b); });
    b = makeMinimalBatch(2, 2); b.refMask.pop_back();
    expectThrow("structuralLayout short refMask", "structuralLayout: Batch buffers shorter than tokens",
                [&] { (void)lf::structuralLayout(b); });
  }
  // 3. addEsm2Inputs with negative tokens / short aatype
  {
    lf::Entries e; lf::FeaturiseOptions o; lf::Expanded req;
    auto b = makeMinimalBatch(1, 2); b.tokens = -1;
    expectThrow("addEsm2Inputs neg tokens", "addEsm2Inputs: negative token count",
                [&] { lf::addEsm2Inputs(e, b, o, req); });
    b = makeMinimalBatch(2, 2); b.aatype.pop_back();
    expectThrow("addEsm2Inputs short aatype", "addEsm2Inputs: residueOfToken or aatype shorter than tokens",
                [&] { lf::addEsm2Inputs(e, b, o, req); });
  }
  // 4. Valid addStructural with matching 4x4 bondMatrix
  {
    auto b = makeMinimalBatch(4, 2);
    b.hasBonds = true;
    b.bondMatrix.assign(16, 0.0f);
    b.bondMatrix[1] = b.bondMatrix[4] = 1.0f;
    lf::Entries e;
    lf::addStructural(e, b);
  }
  std::puts("af3_extras_structural_bounds_test: ok");
  return 0;
}
