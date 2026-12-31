// Standalone regression test for lf::unknownMaskedTokens, lf::clearUnknownMsa,
// lf::symmetricChainGuidance, and lf::applyOutputResidueNumbering in featurise/af3_export.h.
//
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -DLF_PHYS_GUIDE=1 -Ifeaturise featurise/af3_export_clearmsa_symguide_test.cpp -o /tmp/af3_export_clearmsa_symguide_test && /tmp/af3_export_clearmsa_symguide_test
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif
#include "af3_export.h"

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
static void expectThrowsExact(Fn&& fn, const std::string& expected, const char* label) {
  ++gChecks;
  std::string got;
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    threw = true;
    got = e.what();
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL (%s): expected throw \"%s\", but did not throw\n", label, expected.c_str());
    std::exit(1);
  }
  if (got.empty() || got != expected) {
    std::fprintf(stderr, "FAIL (%s): expected \"%s\", got \"%s\"\n", label, expected.c_str(), got.c_str());
    std::exit(1);
  }
}

static lf::Batch makeValidMsaBatch(int tokens, int sequences) {
  lf::Batch b;
  b.tokens = tokens;
  b.sequences = sequences;
  b.isLigand.assign((size_t)tokens, 0);
  b.isModified.assign((size_t)tokens, 0);
  b.seqMask.assign((size_t)tokens, 1.f);
  b.isRna.assign((size_t)tokens, 0);
  b.isDna.assign((size_t)tokens, 0);
  b.aatype.assign((size_t)tokens, 0);
  b.deletionMean.assign((size_t)tokens, 0.5f);
  b.profile.assign((size_t)tokens * (size_t)lf::RESTYPES, 0.f);
  const size_t cells = (size_t)sequences * (size_t)tokens;
  b.msa.assign(cells, (int8_t)1);
  b.msaMask.assign(cells, (uint8_t)1);
  b.deletionMatrix.assign(cells, (uint8_t)3);
  return b;
}

}  // namespace

int main() {
  // 1. unknownMaskedTokens: negative tokens, short token buffers, and valid selection.
  {
    lf::Batch b = makeValidMsaBatch(3, 2);
    b.tokens = -1;
    expectThrowsExact([&]() { (void)lf::unknownMaskedTokens(b); },
                      "unknownMaskedTokens: negative token count",
                      "unknownMaskedTokens negative tokens");

    auto testShort = [&](auto shrink, const char* label) {
      lf::Batch s = makeValidMsaBatch(3, 1);
      shrink(s);
      expectThrowsExact([&]() { (void)lf::unknownMaskedTokens(s); },
                        "unknownMaskedTokens: token buffers shorter than tokens",
                        label);
    };
    testShort([](lf::Batch& s) { s.isLigand.pop_back(); }, "unknownMaskedTokens short isLigand");
    testShort([](lf::Batch& s) { s.isModified.pop_back(); }, "unknownMaskedTokens short isModified");
    testShort([](lf::Batch& s) { s.seqMask.pop_back(); }, "unknownMaskedTokens short seqMask");
    testShort([](lf::Batch& s) { s.isRna.pop_back(); }, "unknownMaskedTokens short isRna");
    testShort([](lf::Batch& s) { s.isDna.pop_back(); }, "unknownMaskedTokens short isDna");
    testShort([](lf::Batch& s) { s.aatype.pop_back(); }, "unknownMaskedTokens short aatype");

    lf::Batch valid = makeValidMsaBatch(7, 1);
    valid.aatype = {lf::UNK_AATYPE, 30, 30, lf::UNK_AATYPE, lf::UNK_AATYPE, lf::UNK_AATYPE, 5};
    valid.isRna[1] = 1;
    valid.isDna[2] = 1;
    valid.isLigand[3] = 1;
    valid.isModified[4] = 1;
    valid.seqMask[5] = 0.f;
    const auto masked = lf::unknownMaskedTokens(valid);
    check(masked == std::vector<int>({0, 1, 2}), "unknownMaskedTokens valid selection");
  }

  // 2. clearUnknownMsa: negative counts, short buffers, OOB masked index, OOB aatype, and valid clearing.
  {
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.tokens = -1;
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {}); },
                        "clearUnknownMsa: negative token count",
                        "clearUnknownMsa negative tokens");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.sequences = -1;
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {}); },
                        "clearUnknownMsa: negative sequence count",
                        "clearUnknownMsa negative sequences");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.aatype.pop_back();
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: token buffers shorter than tokens",
                        "clearUnknownMsa short aatype");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.deletionMean.pop_back();
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: token buffers shorter than tokens",
                        "clearUnknownMsa short deletionMean");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.profile.pop_back();
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: profile shorter than tokens * RESTYPES",
                        "clearUnknownMsa short profile");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.msa.pop_back();
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: msa buffers shorter than sequences * tokens",
                        "clearUnknownMsa short msa");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.msaMask.pop_back();
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: msa buffers shorter than sequences * tokens",
                        "clearUnknownMsa short msaMask");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.deletionMatrix.pop_back();
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: msa buffers shorter than sequences * tokens",
                        "clearUnknownMsa short deletionMatrix");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {-1}); },
                        "clearUnknownMsa: masked token index out of range",
                        "clearUnknownMsa negative masked token");
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {2}); },
                        "clearUnknownMsa: masked token index out of range",
                        "clearUnknownMsa masked token == tokens");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 2);
      b.aatype[0] = -1;
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: aatype out of range",
                        "clearUnknownMsa negative aatype");
      b.aatype[0] = lf::RESTYPES;
      expectThrowsExact([&]() { lf::clearUnknownMsa(b, {0}); },
                        "clearUnknownMsa: aatype out of range",
                        "clearUnknownMsa aatype == RESTYPES");
    }
    {
      lf::Batch b = makeValidMsaBatch(2, 3);
      b.aatype = {lf::UNK_AATYPE, 4};
      b.msaMask = {1, 1, 1, 1, 0, 1};   // token 0 active in rows 0 and 1, masked out in row 2
      b.profile[1 * lf::RESTYPES + 4] = 0.75f;
      lf::clearUnknownMsa(b, {0});
      check(b.msa[0] == (int8_t)lf::UNK_AATYPE, "clearUnknownMsa query row keeps aatype");
      check(b.msa[2] == (int8_t)lf::MSA_GAP && b.msa[4] == (int8_t)lf::MSA_GAP,
            "clearUnknownMsa non-query rows become GAP");
      check(b.deletionMatrix[0] == 0 && b.deletionMatrix[2] == 0 && b.deletionMatrix[4] == 0,
            "clearUnknownMsa clears deletionMatrix");
      check(b.deletionMean[0] == 0.f && b.deletionMean[1] == 0.5f,
            "clearUnknownMsa clears deletionMean only on masked token");
      check(std::fabs(b.profile[lf::UNK_AATYPE] - 0.5f) < 1e-6f &&
            std::fabs(b.profile[lf::MSA_GAP] - 0.5f) < 1e-6f,
            "clearUnknownMsa rebuilds profile weighted by msaMask");
      check(b.profile[1 * lf::RESTYPES + 4] == 0.75f && b.msa[1] == 1,
            "clearUnknownMsa preserves unmasked tokens");
    }
  }

  // 3. symmetricChainGuidance: INT32_MIN sentinel collision vs std::map fallback parity.
  {
    auto runSym = [](const std::vector<int>& asym, const std::vector<int>& ent) {
      lf::Batch b;
      b.tokens = (int)asym.size();
      b.asymId = asym;
      b.entityId = ent;
      std::vector<float> idx;
      lf::symmetricChainGuidance(b, idx);
      return idx;
    };

    // Fast path (maxA < 4096): chain 0 has {INT32_MIN, 5}, chain 1 has {5}.
    // Previously kUnseen == INT32_MIN caused chain 0 to accept entity 5 and falsely pair (0, 1).
    const auto fastConflict = runSym({0, 0, 1}, {INT32_MIN, 5, 5});
    const auto mapConflict = runSym({5000, 5000, 5001}, {INT32_MIN, 5, 5});
    check(fastConflict.empty(), "symmetricChainGuidance fast path rejects {INT32_MIN, 5} conflict");
    check(mapConflict.empty(), "symmetricChainGuidance map path rejects {INT32_MIN, 5} conflict");

    // Reversed conflict order {5, INT32_MIN} vs {5} and 3-token oscillation {5, 6, 5} vs {5}.
    check(runSym({0, 0, 1}, {5, INT32_MIN, 5}).empty(),
          "symmetricChainGuidance fast path rejects {5, INT32_MIN} conflict");
    check(runSym({0, 0, 0, 1}, {5, 6, 5, 5}).empty(),
          "symmetricChainGuidance fast path rejects {5, 6, 5} conflict");
    check(runSym({0, 1}, {-1, -1}).empty(),
          "symmetricChainGuidance ignores negative entities");
    check(runSym({0, 1}, {INT32_MIN, INT32_MIN}).empty(),
          "symmetricChainGuidance ignores INT32_MIN entities");

    // Valid pairing parity between fast path and map fallback (shifted by +5000).
    const auto fastValid = runSym({0, 0, 1, 1, 2, 2, 3}, {5, 5, 5, 6, 5, 5, 7});
    const auto mapValid = runSym({5000, 5000, 5001, 5001, 5002, 5002, 5003}, {5, 5, 5, 6, 5, 5, 7});
    check(fastValid == std::vector<float>({0.f, 2.f}), "symmetricChainGuidance fast path pairs (0, 2)");
    check(mapValid == std::vector<float>({5000.f, 5002.f}), "symmetricChainGuidance map path pairs (5000, 5002)");
  }

  // 4. applyOutputResidueNumbering: INT32_MAX asym overflow, INT32_MIN residue underflow, OOB residue, and valid path.
  {
    auto makeBaseBatch = []() {
      lf::Batch b;
      b.tokens = 2;
      b.asymId = {1, 1};
      b.residueIndex = {1, 2};
      return b;
    };
    const lf::ResidueNumbers byAsym = {{1, {10, 20}}};

    {
      lf::Batch b = makeBaseBatch();
      lf::Expanded req;
      lf::DeclaredBond bond;
      bond.from = {INT32_MAX, 1, true, "CA"};
      bond.to = {0, 1, true, "CA"};
      req.bonds.push_back(bond);
      expectThrowsExact([&]() { lf::applyOutputResidueNumbering(b, req, byAsym); },
                        "applyOutputResidueNumbering: bond asym overflows int32",
                        "applyOutputResidueNumbering from.asym == INT32_MAX");
    }
    {
      lf::Batch b = makeBaseBatch();
      lf::Expanded req;
      lf::DeclaredBond bond;
      bond.from = {0, 1, true, "CA"};
      bond.to = {INT32_MAX, 1, true, "CA"};
      req.bonds.push_back(bond);
      expectThrowsExact([&]() { lf::applyOutputResidueNumbering(b, req, byAsym); },
                        "applyOutputResidueNumbering: bond asym overflows int32",
                        "applyOutputResidueNumbering to.asym == INT32_MAX");
    }
    {
      lf::Batch b = makeBaseBatch();
      lf::Expanded req;
      lf::DeclaredBond bond;
      bond.from = {0, INT32_MIN, true, "CA"};
      bond.to = {0, 1, true, "CA"};
      req.bonds.push_back(bond);
      expectThrowsExact([&]() { lf::applyOutputResidueNumbering(b, req, byAsym); },
                        "applyOutputResidueNumbering: bond residue must be >= 1",
                        "applyOutputResidueNumbering from.residue == INT32_MIN");
    }
    {
      lf::Batch b = makeBaseBatch();
      lf::Expanded req;
      lf::DeclaredBond bond;
      bond.from = {0, 1, true, "CA"};
      bond.to = {0, 0, true, "CA"};
      req.bonds.push_back(bond);
      expectThrowsExact([&]() { lf::applyOutputResidueNumbering(b, req, byAsym); },
                        "applyOutputResidueNumbering: bond residue must be >= 1",
                        "applyOutputResidueNumbering to.residue == 0");
    }
    {
      lf::Batch b = makeBaseBatch();
      lf::Expanded req;
      lf::DeclaredBond bond;
      bond.from = {0, 3, true, "CA"};
      bond.to = {0, 1, true, "CA"};
      req.bonds.push_back(bond);
      expectThrowsExact([&]() { lf::applyOutputResidueNumbering(b, req, byAsym); },
                        "applyOutputResidueNumbering: bond residue out of range",
                        "applyOutputResidueNumbering from.residue > size");
    }
    {
      lf::Batch b = makeBaseBatch();
      lf::Expanded req;
      lf::DeclaredBond bond;
      bond.from = {0, 1, true, "CA"};
      bond.to = {0, 2, true, "CB"};
      req.bonds.push_back(bond);
      lf::DeclaredBond unmapped;
      unmapped.from = {1, 5, true, "CA"};
      unmapped.to = {1, 6, true, "CB"};
      req.bonds.push_back(unmapped);
      lf::applyOutputResidueNumbering(b, req, byAsym);
      check(b.residueIndex == std::vector<int>({10, 20}), "applyOutputResidueNumbering updates batch.residueIndex");
      check(req.bonds[0].from.residue == 10 && req.bonds[0].to.residue == 20,
            "applyOutputResidueNumbering remaps mapped bond endpoints");
      check(req.bonds[1].from.residue == 5 && req.bonds[1].to.residue == 6,
            "applyOutputResidueNumbering preserves unmapped bond endpoints");
    }
  }

  std::printf("af3_export_clearmsa_symguide_test: ok (%d checks)\n", gChecks);
  return 0;
}
