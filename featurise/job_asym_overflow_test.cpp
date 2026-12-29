// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -I. featurise/job_asym_overflow_test.cpp -o /tmp/job_asym_overflow_test && /tmp/job_asym_overflow_test
// Regression test: 7+ letter chain IDs must not overflow int in letterAsym, and negative asym must not read OOB or match dead tokens.
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "featurise/job.h"
#include "featurise/constraints.h"

static lf::Entity makeEntity(const std::string& type, const std::string& value) {
  lf::Entity e;
  e.type = type;
  e.value = value;
  return e;
}

int main() {
  // 1. Crosslink with 7-letter chain ID ("ZZZZZZZ") overflows 32-bit int without clamping -> negative OOB read on chainKinds.
  {
    bool threw = false;
    try {
      lf::expandEntities({makeEntity("protein", "AKAK"), makeEntity("crosslink", "DSSO: ZZZZZZZ1 - A2")});
    } catch (const lf::Refusal&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL case1: expected Refusal for ZZZZZZZ crosslink\n");
      return 1;
    }
  }

  // 2. Bond & contact with 7-letter chain ID must saturate cleanly without signed-integer-overflow UB.
  {
    auto x = lf::expandEntities({
        makeEntity("protein", "ACDE"),
        makeEntity("bond", "ZZZZZZZ1 - A2"),
        makeEntity("contact", "ZZZZZZZ1 - A2 @ 6"),
    });
    if (x.bonds.size() != 1 || x.bonds[0].from.asym != INT_MAX ||
        x.constraints.size() != 1 || x.constraints[0].token1.asym != INT_MAX) {
      std::fprintf(stderr, "FAIL case2: expected INT_MAX saturation for ZZZZZZZ\n");
      return 1;
    }
  }

  // 3. Direct chai1ConstraintFeatures with negative asym must throw instead of reading t.chainKinds[-1] / t.chains[-1].
  {
    lf::ConstraintTokens t;
    t.tokens = 2;
    t.polymerChains = 1;
    t.asym = {0, 0};
    t.residue = {1, 2};
    t.chains = {"AK"};
    t.chainKinds = {"protein"};
    lf::Constraint c;
    c.kind = lf::Constraint::Contact;
    c.token1 = lf::ResolvedEnd{-1, 1, false, ""};
    c.token2 = lf::ResolvedEnd{0, 2, false, ""};
    c.maxDistance = 6.0;
    std::vector<float> contact, pocket;
    bool threw = false;
    try {
      lf::chai1ConstraintFeatures(t, {c}, contact, pocket);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL case3: expected runtime_error for negative asym in chai1ConstraintFeatures\n");
      return 1;
    }
  }

  // 4. boltzTokens / binderTokens with negative asym must throw instead of matching dead (-1) tokens.
  {
    lf::ConstraintTokens t;
    t.tokens = 2;
    t.polymerChains = 1;
    t.asym = {-1, 0};
    t.residue = {1, 1};
    t.ligandAtom = {"", ""};
    bool threw1 = false, threw2 = false;
    try {
      lf::boltzTokens(t, lf::ResolvedEnd{-1, 1, false, ""}, "test");
    } catch (const std::runtime_error&) {
      threw1 = true;
    }
    try {
      lf::binderTokens(t, -1, "test");
    } catch (const std::runtime_error&) {
      threw2 = true;
    }
    if (!threw1 || !threw2) {
      std::fprintf(stderr, "FAIL case4: negative asym matched dead token (threw1=%d threw2=%d)\n", threw1, threw2);
      return 1;
    }
  }

  std::printf("PASS job_asym_overflow_test\n");
  return 0;
}
