// Standalone bit-exact parity, boundary, exception-parity, fuzz, and 10-cycle ABBA benchmark test for featurise/cyclic.h.
// CPU-only, zero POSIX shims, strict ISO C++17/C++20:
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off featurise/cyclic_perf_parity_test.cpp -o cyclic_perf_parity_test
#include "cyclic.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Reference implementations matching nonzero char truthiness for featurise/cyclic.h.
std::vector<int> refCyclicPeriods(const std::vector<int>& chainOfToken, const std::vector<int>& residueIndex,
                                  const std::vector<char>& cyclic) {
  if (std::none_of(cyclic.begin(), cyclic.end(), [](char v) { return v != 0; })) return {};
  std::vector<std::set<int>> residues(cyclic.size());
  for (size_t t = 0; t < chainOfToken.size(); ++t) {
    const int c = chainOfToken[t];
    if (c >= 0 && c < static_cast<int>(cyclic.size()) && cyclic[static_cast<size_t>(c)])
      residues[static_cast<size_t>(c)].insert(residueIndex.at(t));
  }
  std::vector<int> period(chainOfToken.size(), 0);
  for (size_t t = 0; t < chainOfToken.size(); ++t) {
    const int c = chainOfToken[t];
    if (c >= 0 && c < static_cast<int>(cyclic.size()) && cyclic[static_cast<size_t>(c)])
      period[t] = static_cast<int>(residues[static_cast<size_t>(c)].size());
  }
  return period;
}

template <class Batch>
void refJoinRingEnds(Batch& b, const std::vector<int>& chainOfToken, const std::vector<std::string>& kinds,
                     const std::vector<char>& cyclic) {
  const size_t n = static_cast<size_t>(b.tokens);
  for (size_t c = 0; c < cyclic.size(); ++c) {
    if (!cyclic[c] || c >= kinds.size() || kinds[c] != "protein") continue;
    int first = 0, last = 0;
    bool any = false;
    for (size_t t = 0; t < n; ++t) if (chainOfToken[t] == static_cast<int>(c)) {
      const int r = b.residueIndex.at(t);
      first = any ? (std::min)(first, r) : r;
      last = any ? (std::max)(last, r) : r;
      any = true;
    }
    if (!any || first == last) continue;
    auto holder = [&](int r, char name) {
      int at = -1;
      for (size_t t = 0; t < n; ++t) if (chainOfToken[t] == static_cast<int>(c) && b.residueIndex[t] == r)
        for (int k = 0; k < b.dense; ++k) {
          const int* s = &b.displayAtomNameChars.at((t * static_cast<size_t>(b.dense) + static_cast<size_t>(k)) * 4 + 3) - 3;
          if (s[0] != name - 32 || s[1] || s[2] || s[3]) continue;
          if (at >= 0) return -1;
          at = static_cast<int>(t);
        }
      return at;
    };
    const int head = holder(first, 'N'), tail = holder(last, 'C');
    if (head < 0 || tail < 0) continue;
    if (b.bondMatrix.empty()) b.bondMatrix.assign(n * n, 0);
    if (b.bondOrderMatrix.empty()) b.bondOrderMatrix.assign(n * n, 0);
    b.hasBonds = true;
    for (size_t at : {static_cast<size_t>(head) * n + static_cast<size_t>(tail),
                      static_cast<size_t>(tail) * n + static_cast<size_t>(head)})
      b.bondMatrix.at(at) = b.bondOrderMatrix.at(at) = 1;
  }
}

struct MockBatch {
  int tokens = 0;
  int dense = 0;
  bool hasBonds = false;
  std::vector<int> residueIndex;
  std::vector<int> displayAtomNameChars;
  std::vector<int> bondMatrix;
  std::vector<int> bondOrderMatrix;

  bool operator==(const MockBatch& o) const {
    return tokens == o.tokens && dense == o.dense && hasBonds == o.hasBonds &&
           residueIndex == o.residueIndex && displayAtomNameChars == o.displayAtomNameChars &&
           bondMatrix == o.bondMatrix && bondOrderMatrix == o.bondOrderMatrix;
  }
};

void setAtomName(MockBatch& b, size_t tok, int slot, const char* name) {
  const size_t base = (tok * static_cast<size_t>(b.dense) + static_cast<size_t>(slot)) * 4;
  for (int i = 0; i < 4; ++i) b.displayAtomNameChars[base + static_cast<size_t>(i)] = 0;
  for (int i = 0; i < 4 && name[i] != '\0'; ++i) {
    b.displayAtomNameChars[base + static_cast<size_t>(i)] = static_cast<int>(static_cast<unsigned char>(name[i])) - 32;
  }
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void checkPeriodsParity(const std::vector<int>& cot, const std::vector<int>& res,
                        const std::vector<char>& cyc, const char* label) {
  bool refThrew = false, optThrew = false;
  std::vector<int> refOut, optOut;
  try {
    refOut = refCyclicPeriods(cot, res, cyc);
  } catch (const std::out_of_range&) {
    refThrew = true;
  }
  try {
    optOut = lf::cyclicPeriods(cot, res, cyc);
  } catch (const std::out_of_range&) {
    optThrew = true;
  }
  if (refThrew != optThrew) {
    std::fprintf(stderr, "FAIL cyclicPeriods exception mismatch (%s): ref=%d opt=%d\n",
                 label, refThrew ? 1 : 0, optThrew ? 1 : 0);
    std::exit(1);
  }
  if (!refThrew && refOut != optOut) {
    std::fprintf(stderr, "FAIL cyclicPeriods output mismatch (%s): ref.size=%zu opt.size=%zu\n",
                 label, refOut.size(), optOut.size());
    std::exit(1);
  }
}

void checkJoinParity(const MockBatch& init, const std::vector<int>& cot,
                     const std::vector<std::string>& kinds, const std::vector<char>& cyc,
                     const char* label) {
  MockBatch bRef = init, bOpt = init;
  bool refThrew = false, optThrew = false;
  try {
    refJoinRingEnds(bRef, cot, kinds, cyc);
  } catch (const std::out_of_range&) {
    refThrew = true;
  }
  try {
    lf::joinRingEnds(bOpt, cot, kinds, cyc);
  } catch (const std::out_of_range&) {
    optThrew = true;
  }
  if (refThrew != optThrew) {
    std::fprintf(stderr, "FAIL joinRingEnds exception mismatch (%s): ref=%d opt=%d\n",
                 label, refThrew ? 1 : 0, optThrew ? 1 : 0);
    std::exit(1);
  }
  if (!(bRef == bOpt)) {
    std::fprintf(stderr, "FAIL joinRingEnds state mismatch (%s): refThrew=%d hasBonds=%d/%d\n",
                 label, refThrew ? 1 : 0, bRef.hasBonds ? 1 : 0, bOpt.hasBonds ? 1 : 0);
    std::exit(1);
  }
}

MockBatch makeProteinBatch(int nChains, int resPerChain, int dense, int atomisedStride, bool preallocBonds) {
  MockBatch b;
  b.dense = dense;
  std::vector<int> res;
  for (int c = 0; c < nChains; ++c) {
    for (int r = 1; r <= resPerChain; ++r) {
      const int copies = (atomisedStride > 0 && (r % atomisedStride == 0)) ? 3 : 1;
      for (int q = 0; q < copies; ++q) res.push_back(r);
    }
  }
  b.tokens = static_cast<int>(res.size());
  b.residueIndex = std::move(res);
  b.displayAtomNameChars.assign(static_cast<size_t>(b.tokens) * static_cast<size_t>(dense) * 4, 0);
  for (int t = 0; t < b.tokens; ++t) {
    const size_t tu = static_cast<size_t>(t);
    if (dense >= 4) {
      setAtomName(b, tu, 0, "N");
      setAtomName(b, tu, 1, "CA");
      setAtomName(b, tu, 2, "C");
      setAtomName(b, tu, 3, "O");
    }
    if (dense >= 5) setAtomName(b, tu, 4, "CB");
  }
  if (preallocBonds) {
    const size_t nn = static_cast<size_t>(b.tokens) * static_cast<size_t>(b.tokens);
    b.bondMatrix.assign(nn, 0);
    b.bondOrderMatrix.assign(nn, 0);
  }
  return b;
}

void runEdgeAndExceptionTests() {
  // 1. cyclicPeriods edge cases
  checkPeriodsParity({}, {}, {}, "empty_all");
  checkPeriodsParity({0, 1}, {1, 2}, {}, "empty_cyclic");
  checkPeriodsParity({0, 1}, {1, 2}, {0, 0}, "none_cyclic");
  checkPeriodsParity({}, {}, {1}, "empty_tokens_cyclic");
  // Any nonzero char (e.g. 2 or -1) is truthy even without (char)1.
  checkPeriodsParity({0, 1}, {1, 2}, {static_cast<char>(2), 0}, "char2_without_char1");
  checkPeriodsParity({0, 1}, {1, 2}, {static_cast<char>(-1), 0}, "char_neg1_without_char1");
  // Mixed nonzero flags (1 and 2) both remain active.
  checkPeriodsParity({0, 0, 1, 1}, {1, 2, 10, 20}, {1, static_cast<char>(2)}, "char1_and_char2");
  // Negative and out-of-range chain IDs
  checkPeriodsParity({-1, INT_MIN, 0, 0, 2, INT_MAX}, {100, 200, 5, 5, 300, 400}, {1, 0}, "oob_chain_ids");
  // Extreme residue indices (INT_MIN, INT_MAX, negative, descending, non-monotonic)
  checkPeriodsParity({0, 0, 0, 0}, {INT_MIN, -1, 0, INT_MAX}, {1}, "extreme_asc");
  checkPeriodsParity({0, 0, 0, 0}, {INT_MAX, 0, -1, INT_MIN}, {1}, "extreme_desc");
  checkPeriodsParity({0, 0, 0, 0, 0}, {INT_MAX, INT_MIN, 0, INT_MIN, INT_MAX}, {1}, "extreme_nonmono");
  // Atomised repeated residues (single unique residue, ascending with repeats, descending with repeats)
  checkPeriodsParity({0, 0, 0, 0}, {7, 7, 7, 7}, {1}, "single_unique_repeat");
  checkPeriodsParity({0, 0, 0, 0, 0, 0}, {1, 1, 2, 2, 5, 5}, {1}, "asc_repeats");
  checkPeriodsParity({0, 0, 0, 0, 0, 0}, {5, 5, 2, 2, 1, 1}, {1}, "desc_repeats");
  // > 64 chains (exercises heap fallback for track/off)
  {
    const int C = 96;
    std::vector<char> cyc(static_cast<size_t>(C), 0);
    std::vector<int> cot, res;
    for (int c = 0; c < C; ++c) {
      cyc[static_cast<size_t>(c)] = (c % 2 == 0) ? 1 : 0;
      for (int r = 0; r < 10; ++r) {
        cot.push_back(c);
        res.push_back((c % 6 == 0) ? ((r * 7) % 5) : ((c % 4 == 0) ? (10 - r) : r));
      }
    }
    checkPeriodsParity(cot, res, cyc, "many_chains_96_mixed");
  }
  // Exception parity: short residueIndex with inactive tail (must NOT throw) vs active tail (MUST throw)
  checkPeriodsParity({0, 0, 1, -1}, {1, 2}, {1, 0}, "short_res_inactive_tail");
  checkPeriodsParity({0, 0, 0}, {1, 2}, {1}, "short_res_active_tail_throws");
  checkPeriodsParity({0, 1, 2}, {1, 2}, {1, 0, static_cast<char>(2)}, "short_res_char2_throws");

  // 2. joinRingEnds edge cases
  {
    MockBatch empty;
    checkJoinParity(empty, {}, {}, {}, "join_empty");
  }
  {
    // Non-protein cyclic chains (RNA/DNA) and c >= kinds.size() must be ignored
    MockBatch b = makeProteinBatch(2, 4, 4, 0, false);
    std::vector<int> cot = {0, 0, 0, 0, 1, 1, 1, 1};
    checkJoinParity(b, cot, {"rna", "dna"}, {1, 1}, "join_non_protein");
    checkJoinParity(b, cot, {"protein"}, {0, 1}, "join_c_ge_kinds");
  }
  {
    // Single residue cyclic chain (first == last) -> no bond
    MockBatch b = makeProteinBatch(1, 1, 4, 0, false);
    checkJoinParity(b, {0}, {"protein"}, {1}, "join_single_res");
  }
  {
    // Duplicate 'N' in same token (two dense slots) -> ambiguous, no bond
    MockBatch b = makeProteinBatch(1, 3, 5, 0, false);
    setAtomName(b, 0, 4, "N");
    checkJoinParity(b, {0, 0, 0}, {"protein"}, {1}, "join_dup_N_same_tok");
  }
  {
    // Duplicate 'N' across two atomised tokens of first residue -> ambiguous, no bond
    MockBatch b = makeProteinBatch(1, 3, 4, 1, false);  // every residue has 3 tokens each with N,CA,C,O
    std::vector<int> cot(static_cast<size_t>(b.tokens), 0);
    checkJoinParity(b, cot, {"protein"}, {1}, "join_dup_N_across_toks");
  }
  {
    // Atomised first & last residue where ONLY ONE token holds 'N' and ONLY ONE holds 'C' -> valid bond!
    MockBatch b;
    b.tokens = 6;
    b.dense = 4;
    b.residueIndex = {1, 1, 2, 2, 3, 3};
    b.displayAtomNameChars.assign(static_cast<size_t>(b.tokens) * static_cast<size_t>(b.dense) * 4, 0);
    setAtomName(b, 0, 0, "CA");
    setAtomName(b, 1, 2, "N");   // unique N in residue 1 -> token 1
    setAtomName(b, 4, 1, "C");   // unique C in residue 3 -> token 4
    setAtomName(b, 5, 0, "CB");
    std::vector<int> cot = {0, 0, 0, 0, 0, 0};
    checkJoinParity(b, cot, {"protein"}, {1}, "join_atomised_unique_ends");
    MockBatch bCheck = b;
    lf::joinRingEnds(bCheck, cot, {"protein"}, {1});
    require(bCheck.hasBonds, "atomised unique ends must set hasBonds");
    require(bCheck.bondMatrix[1 * 6 + 4] == 1 && bCheck.bondMatrix[4 * 6 + 1] == 1, "atomised ring bond indices");
  }
  {
    // Non-monotonic / interleaved residue order + negative residue indices
    MockBatch b;
    b.tokens = 6;
    b.dense = 4;
    b.residueIndex = {5, -10, 0, 100, -10, 5};
    b.displayAtomNameChars.assign(static_cast<size_t>(b.tokens) * static_cast<size_t>(b.dense) * 4, 0);
    setAtomName(b, 1, 0, "CA");
    setAtomName(b, 4, 3, "N");  // min res = -10, unique N at tok 4
    setAtomName(b, 3, 2, "C");  // max res = 100, unique C at tok 3
    checkJoinParity(b, {0, 0, 0, 0, 0, 0}, {"protein"}, {1}, "join_nonmono_interleaved");
  }
  {
    // Pre-populated bond matrix must preserve existing bonds
    MockBatch b = makeProteinBatch(1, 5, 4, 0, true);
    b.bondMatrix[1 * 5 + 2] = b.bondMatrix[2 * 5 + 1] = 1;
    b.bondOrderMatrix[1 * 5 + 2] = b.bondOrderMatrix[2 * 5 + 1] = 2;
    b.hasBonds = true;
    checkJoinParity(b, {0, 0, 0, 0, 0}, {"protein"}, {1}, "join_prepopulated_bonds");
  }
  {
    // b.dense == 0 with valid residueIndex (no throw) vs truncated residueIndex (throws)
    MockBatch b;
    b.tokens = 4;
    b.dense = 0;
    b.residueIndex = {1, 2, 3, 4};
    checkJoinParity(b, {0, 0, 0, 0}, {"protein"}, {1}, "join_dense0_valid");
    b.residueIndex = {1, 2};
    checkJoinParity(b, {0, 0, 0, 0}, {"protein"}, {1}, "join_dense0_trunc_res");
  }
  {
    // Partial mutation before exception: chain 0 succeeds and mutates bondMatrix, chain 1 throws on truncated residueIndex!
    MockBatch b = makeProteinBatch(2, 3, 4, 0, false);
    std::vector<int> cot = {0, 0, 0, 1, 1, 1};
    b.residueIndex.resize(5);  // token 5 (chain 1) out of range; chain 0 (tokens 0..2) succeeds first!
    checkJoinParity(b, cot, {"protein", "protein"}, {1, 1}, "join_partial_mutate_then_throw_res");
  }
  {
    // Truncated displayAtomNameChars on chain 1 after chain 0 succeeds
    MockBatch b = makeProteinBatch(2, 3, 4, 0, false);
    std::vector<int> cot = {0, 0, 0, 1, 1, 1};
    b.displayAtomNameChars.resize(static_cast<size_t>(5) * 4 * 4);
    checkJoinParity(b, cot, {"protein", "protein"}, {1, 1}, "join_partial_mutate_then_throw_atoms");
  }
  {
    // Truncated pre-populated bondMatrix throws after setting hasBonds = true
    MockBatch b = makeProteinBatch(1, 4, 4, 0, false);
    b.bondMatrix.assign(4, 0);
    b.bondOrderMatrix.assign(16, 0);
    checkJoinParity(b, {0, 0, 0, 0}, {"protein"}, {1}, "join_trunc_bondmatrix");
  }
  {
    // > 64 cyclic protein chains (exercises heapMap + heapStates)
    const int C = 72;
    MockBatch b = makeProteinBatch(C, 3, 4, 0, false);
    std::vector<int> cot;
    std::vector<std::string> kinds(static_cast<size_t>(C), "protein");
    std::vector<char> cyc(static_cast<size_t>(C), 1);
    for (int c = 0; c < C; ++c)
      for (int r = 0; r < 3; ++r) cot.push_back(c);
    checkJoinParity(b, cot, kinds, cyc, "join_72_chains");
  }
  // 3. cyclicOffset sanity check
  require(lf::cyclicOffset(28, 29) == -1 && lf::cyclicOffset(-28, 29) == 1 && lf::cyclicOffset(5, 0) == 5,
          "cyclicOffset sanity");
}

void runRandomizedFuzz() {
  std::mt19937 rng(0xC0DEC7C1u);
  const char* kKinds[4] = {"protein", "rna", "dna", "ligand"};
  const char* kAtoms[8] = {"N", "CA", "C", "O", "CB", "ND2", "CG", ""};

  // Fuzz cyclicPeriods (1,500 cases)
  for (int iter = 0; iter < 1500; ++iter) {
    const int nChains = (iter % 15 == 0) ? (65 + static_cast<int>(rng() % 32)) : static_cast<int>(rng() % 16);
    const int nTok = static_cast<int>(rng() % 256);
    std::vector<char> cyc(static_cast<size_t>(nChains), 0);
    for (int c = 0; c < nChains; ++c) {
      const unsigned r = rng() % 10;
      cyc[static_cast<size_t>(c)] = (r < 3) ? static_cast<char>(1)
                                            : (r == 3 ? static_cast<char>(2)
                                                      : (r == 4 ? static_cast<char>(-1)
                                                                : (r == 5 ? static_cast<char>(0x80) : static_cast<char>(0))));
    }
    const int mode = iter % 5;  // 0=asc, 1=desc, 2=atomised asc, 3=random, 4=extreme
    std::vector<int> cot(static_cast<size_t>(nTok));
    std::vector<int> res(static_cast<size_t>(nTok));
    std::vector<int> cur(static_cast<size_t>(nChains + 1), mode == 1 ? 500 : 1);
    for (int t = 0; t < nTok; ++t) {
      int c = (nChains == 0 || (rng() % 8 == 0)) ? -1 : static_cast<int>(rng() % static_cast<unsigned>(nChains + 1));
      cot[static_cast<size_t>(t)] = c;
      int ci = (c >= 0 && c < nChains) ? c : nChains;
      if (mode == 0) {
        cur[static_cast<size_t>(ci)] += static_cast<int>(rng() % 3);
        res[static_cast<size_t>(t)] = cur[static_cast<size_t>(ci)];
      } else if (mode == 1) {
        cur[static_cast<size_t>(ci)] -= static_cast<int>(rng() % 3);
        res[static_cast<size_t>(t)] = cur[static_cast<size_t>(ci)];
      } else if (mode == 2) {
        if (rng() % 3 == 0) cur[static_cast<size_t>(ci)] += 1;
        res[static_cast<size_t>(t)] = cur[static_cast<size_t>(ci)];
      } else if (mode == 3) {
        res[static_cast<size_t>(t)] = static_cast<int>(rng() % 40) - 20;
      } else {
        const unsigned p = rng() % 5;
        res[static_cast<size_t>(t)] = p == 0 ? INT_MIN : (p == 1 ? INT_MAX : static_cast<int>(rng() % 11) - 5);
      }
    }
    if (iter % 25 == 0 && nTok > 0) res.resize(rng() % static_cast<unsigned>(nTok));
    checkPeriodsParity(cot, res, cyc, "fuzz_periods");
  }

  // Fuzz joinRingEnds (800 cases)
  for (int iter = 0; iter < 800; ++iter) {
    const int nChains = (iter % 40 == 0) ? (65 + static_cast<int>(rng() % 16)) : (1 + static_cast<int>(rng() % 12));
    const int nTok = static_cast<int>(rng() % 80);
    const int dense = static_cast<int>(rng() % 6);
    MockBatch b;
    b.tokens = nTok;
    b.dense = dense;
    b.hasBonds = (rng() % 4 == 0);
    b.residueIndex.resize(static_cast<size_t>(nTok));
    b.displayAtomNameChars.assign(static_cast<size_t>(nTok) * static_cast<size_t>(dense) * 4, 0);
    std::vector<int> cot(static_cast<size_t>(nTok));
    std::vector<std::string> kinds(static_cast<size_t>(nChains));
    std::vector<char> cyc(static_cast<size_t>(nChains));
    for (int c = 0; c < nChains; ++c) {
      kinds[static_cast<size_t>(c)] = kKinds[rng() % 4 == 0 ? (rng() % 4) : 0];
      const unsigned r = rng() % 8;
      cyc[static_cast<size_t>(c)] = (r < 2) ? static_cast<char>(1)
                                            : (r == 2 ? static_cast<char>(2)
                                                      : (r == 3 ? static_cast<char>(-1)
                                                                : (r == 4 ? static_cast<char>(0x80) : static_cast<char>(0))));
    }
    for (int t = 0; t < nTok; ++t) {
      cot[static_cast<size_t>(t)] = (rng() % 8 == 0) ? -1 : static_cast<int>(rng() % static_cast<unsigned>(nChains + 1));
      b.residueIndex[static_cast<size_t>(t)] = static_cast<int>(rng() % 10) - 2;
      for (int k = 0; k < dense; ++k) setAtomName(b, static_cast<size_t>(t), k, kAtoms[rng() % 8]);
    }
    if (rng() % 3 == 0 && nTok > 0) {
      const size_t nn = static_cast<size_t>(nTok) * static_cast<size_t>(nTok);
      b.bondMatrix.assign(nn, 0);
      b.bondOrderMatrix.assign(nn, 0);
    }
    // Occasionally truncate a buffer to fuzz exception parity too
    if (iter % 30 == 1 && nTok > 1) b.residueIndex.resize(rng() % static_cast<unsigned>(nTok));
    if (iter % 30 == 2 && !b.displayAtomNameChars.empty())
      b.displayAtomNameChars.resize(rng() % b.displayAtomNameChars.size());
    checkJoinParity(b, cot, kinds, cyc, "fuzz_join");
  }
}

#ifdef NDEBUG
struct BenchResult {
  double refUs;
  double optUs;
  double speedup;
};

template <class FnRef, class FnOpt>
BenchResult runAbbaBench(FnRef&& fnRef, FnOpt&& fnOpt, int itersPerRun) {
  constexpr int kCycles = 10;
  std::vector<double> refSamples;
  std::vector<double> optSamples;
  refSamples.reserve(kCycles * 2);
  optSamples.reserve(kCycles * 2);

  // Warmup
  uint64_t sink = 0;
  for (int w = 0; w < 3; ++w) {
    sink += fnRef();
    sink += fnOpt();
  }

  auto measure = [&](auto&& fn) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < itersPerRun; ++i) sink += fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(itersPerRun);
  };

  for (int c = 0; c < kCycles; ++c) {
    refSamples.push_back(measure(fnRef));  // A1
    optSamples.push_back(measure(fnOpt));  // B1
    optSamples.push_back(measure(fnOpt));  // B2
    refSamples.push_back(measure(fnRef));  // A2
  }
  if (sink == static_cast<uint64_t>(0xdeadbeefu)) std::fprintf(stderr, "sink\n");

  auto median = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return (v.size() % 2 == 0) ? 0.5 * (v[m - 1] + v[m]) : v[m];
  };
  const double refMed = median(refSamples);
  const double optMed = median(optSamples);
  return {refMed, optMed, refMed / (optMed > 0.0 ? optMed : 1e-12)};
}

void runBenchmarks() {
  std::printf("\n10-cycle paired ABBA benchmark (median of 20 runs per variant):\n");
  std::printf("%-48s %10s %10s %9s\n", "Workload", "Ref (us)", "Opt (us)", "Speedup");
  std::printf("--------------------------------------------------------------------------------\n");

  // 1. cyclicPeriods: single cyclic protein (N=2000, monotonic + atomised)
  {
    std::vector<int> cot, res;
    for (int r = 1; r <= 1600; ++r) {
      const int copies = (r % 8 == 0) ? 3 : 1;
      for (int q = 0; q < copies; ++q) { cot.push_back(0); res.push_back(r); }
    }
    std::vector<char> cyc = {1};
    auto r = runAbbaBench(
        [&]() -> uint64_t { auto v = refCyclicPeriods(cot, res, cyc); return static_cast<uint64_t>(v.front() + v.back()); },
        [&]() -> uint64_t { auto v = lf::cyclicPeriods(cot, res, cyc); return static_cast<uint64_t>(v.front() + v.back()); },
        40);
    std::printf("%-48s %10.2f %10.2f %8.2fx\n", "cyclicPeriods: 1 chain N=2000 (mono+atomised)", r.refUs, r.optUs, r.speedup);
  }

  // 2. cyclicPeriods: 16 cyclic chains + ligands (N=4096)
  {
    const int C = 16;
    std::vector<int> cot, res;
    std::vector<char> cyc(static_cast<size_t>(C), 1);
    for (int c = 0; c < C; ++c) {
      for (int r = 1; r <= 240; ++r) { cot.push_back(c); res.push_back(r); }
    }
    for (int k = 0; k < 256; ++k) { cot.push_back(-1); res.push_back(1); }
    auto r = runAbbaBench(
        [&]() -> uint64_t { auto v = refCyclicPeriods(cot, res, cyc); return static_cast<uint64_t>(v.front() + v[2000]); },
        [&]() -> uint64_t { auto v = lf::cyclicPeriods(cot, res, cyc); return static_cast<uint64_t>(v.front() + v[2000]); },
        20);
    std::printf("%-48s %10.2f %10.2f %8.2fx\n", "cyclicPeriods: 16 chains N=4096 (mono+ligands)", r.refUs, r.optUs, r.speedup);
  }

  // 3. cyclicPeriods: non-monotonic shuffled (C=8, N=2000)
  {
    const int C = 8;
    std::mt19937 rng(42);
    std::vector<int> cot, res;
    std::vector<char> cyc(static_cast<size_t>(C), 1);
    for (int c = 0; c < C; ++c) {
      std::vector<int> rs(250);
      for (int i = 0; i < 250; ++i) rs[static_cast<size_t>(i)] = i + 1;
      std::shuffle(rs.begin(), rs.end(), rng);
      for (int v : rs) { cot.push_back(c); res.push_back(v); }
    }
    auto r = runAbbaBench(
        [&]() -> uint64_t { auto v = refCyclicPeriods(cot, res, cyc); return static_cast<uint64_t>(v.front() + v.back()); },
        [&]() -> uint64_t { auto v = lf::cyclicPeriods(cot, res, cyc); return static_cast<uint64_t>(v.front() + v.back()); },
        20);
    std::printf("%-48s %10.2f %10.2f %8.2fx\n", "cyclicPeriods: 8 chains N=2000 (non-monotonic)", r.refUs, r.optUs, r.speedup);
  }

  // 4. joinRingEnds: single cyclic protein (C=1, N=2000, dense=14, prealloc bonds)
  {
    MockBatch base = makeProteinBatch(1, 2000, 14, 0, true);
    std::vector<int> cot(static_cast<size_t>(base.tokens), 0);
    std::vector<std::string> kinds = {"protein"};
    std::vector<char> cyc = {1};
    MockBatch bRef = base, bOpt = base;
    auto r = runAbbaBench(
        [&]() -> uint64_t {
          bRef.bondMatrix[1999] = bRef.bondOrderMatrix[1999] = 0;
          bRef.bondMatrix[static_cast<size_t>(1999) * 2000] = bRef.bondOrderMatrix[static_cast<size_t>(1999) * 2000] = 0;
          refJoinRingEnds(bRef, cot, kinds, cyc);
          return static_cast<uint64_t>(bRef.bondMatrix[1999]);
        },
        [&]() -> uint64_t {
          bOpt.bondMatrix[1999] = bOpt.bondOrderMatrix[1999] = 0;
          bOpt.bondMatrix[static_cast<size_t>(1999) * 2000] = bOpt.bondOrderMatrix[static_cast<size_t>(1999) * 2000] = 0;
          lf::joinRingEnds(bOpt, cot, kinds, cyc);
          return static_cast<uint64_t>(bOpt.bondMatrix[1999]);
        },
        200);
    require(bRef == bOpt, "bench4 parity");
    std::printf("%-48s %10.2f %10.2f %8.2fx\n", "joinRingEnds: 1 chain N=2000 dense=14", r.refUs, r.optUs, r.speedup);
  }

  // 5. joinRingEnds: 16 cyclic peptides (C=16, N=2048, dense=14, prealloc bonds)
  {
    const int C = 16;
    MockBatch base = makeProteinBatch(C, 128, 14, 0, true);
    std::vector<int> cot;
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < 128; ++i) cot.push_back(c);
    std::vector<std::string> kinds(static_cast<size_t>(C), "protein");
    std::vector<char> cyc(static_cast<size_t>(C), 1);
    MockBatch bRef = base, bOpt = base;
    auto r = runAbbaBench(
        [&]() -> uint64_t {
          refJoinRingEnds(bRef, cot, kinds, cyc);
          return static_cast<uint64_t>(bRef.bondMatrix[127]);
        },
        [&]() -> uint64_t {
          lf::joinRingEnds(bOpt, cot, kinds, cyc);
          return static_cast<uint64_t>(bOpt.bondMatrix[127]);
        },
        50);
    require(bRef == bOpt, "bench5 parity");
    std::printf("%-48s %10.2f %10.2f %8.2fx\n", "joinRingEnds: 16 chains N=2048 dense=14", r.refUs, r.optUs, r.speedup);
  }

  // 6. joinRingEnds: 32 cyclic chains (C=32, N=4096, dense=14, prealloc bonds)
  {
    const int C = 32;
    MockBatch base = makeProteinBatch(C, 128, 14, 0, true);
    std::vector<int> cot;
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < 128; ++i) cot.push_back(c);
    std::vector<std::string> kinds(static_cast<size_t>(C), "protein");
    std::vector<char> cyc(static_cast<size_t>(C), 1);
    MockBatch bRef = base, bOpt = base;
    auto r = runAbbaBench(
        [&]() -> uint64_t {
          refJoinRingEnds(bRef, cot, kinds, cyc);
          return static_cast<uint64_t>(bRef.bondMatrix[127]);
        },
        [&]() -> uint64_t {
          lf::joinRingEnds(bOpt, cot, kinds, cyc);
          return static_cast<uint64_t>(bOpt.bondMatrix[127]);
        },
        20);
    require(bRef == bOpt, "bench6 parity");
    std::printf("%-48s %10.2f %10.2f %8.2fx\n", "joinRingEnds: 32 chains N=4096 dense=14", r.refUs, r.optUs, r.speedup);
  }
}
#endif

}  // namespace

int main() {
  runEdgeAndExceptionTests();
  std::printf("PASS edge & exception parity tests\n");
  runRandomizedFuzz();
  std::printf("PASS randomized fuzz parity (2,300 cases)\n");
#ifdef NDEBUG
  runBenchmarks();
#endif
  return 0;
}
