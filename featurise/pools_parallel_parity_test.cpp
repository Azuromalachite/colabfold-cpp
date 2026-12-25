// Standalone bit-exact parity, edge-case, and determinism test for parallel Chai-1
// (chai_pool.h, chai_msa.h) and RoseTTAFold3 (rf3_pool.h) MSA pools.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/pools_parallel_parity_test.cpp -o /tmp/pools_parallel_parity_test && /tmp/pools_parallel_parity_test
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chai_msa.h"
#include "chai_pool.h"
#include "featurise.h"
#include "rf3_pool.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static std::string makeSeq(int len, uint32_t seed, bool rna = false) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  static const char NA[] = "ACGU";
  std::string s;
  s.reserve((size_t)len);
  uint32_t x = seed;
  for (int i = 0; i < len; ++i) {
    x = x * 1664525u + 1013904223u;
    s.push_back(rna ? NA[(x >> 16) % 4] : AA[(x >> 16) % 20]);
  }
  return s;
}

static std::string makeA3m(const std::string& q, int rows, uint32_t seed, bool paired,
                           bool addDup = true, bool addLongIns = false) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  std::string out;
  out.reserve((size_t)rows * (q.size() + 32));
  out += ">query\n" + q + "\n";
  uint32_t x = seed;
  std::string row(q.size(), 'A');
  std::string prevRow = q;
  for (int r = 1; r < rows; ++r) {
    if (paired) {
      int tax = 100 + (r % 250);
      out += ">UniRef100_A" + std::to_string(r) + " TaxID=" + std::to_string(tax) + "\n";
    } else {
      out += (r % 3 == 0 ? ">BFD_hit_" : (r % 3 == 1 ? ">UniRef90_hit_" : ">MGYP_hit_")) + std::to_string(r) + "\n";
    }
    if (addDup && (r % 17 == 0)) {
      out += prevRow + "\n";
      continue;
    }
    for (size_t i = 0; i < q.size(); ++i) {
      x = x * 1664525u + 1013904223u;
      uint32_t v = (x >> 16) & 31u;
      row[i] = (v == 0) ? '-' : (v < 6) ? AA[(x >> 24) % 20] : q[i];
    }
    if (addLongIns && r == 10 && q.size() > 6) {
      out.append(row.data(), 2);
      out.append(270, 'a');  // >255 lowercase insertions (uint8 saturation check)
      out.append(row.data() + 2, q.size() - 2);
      out.push_back('\n');
    } else if ((r & 15) == 0 && q.size() > 8) {
      out.append(row.data(), 4);
      out.append("acgt");
      out.append(row.data() + 4, q.size() - 4);
      out.push_back('\n');
    } else {
      out.append(row);
      out.push_back('\n');
    }
    prevRow = row;
  }
  return out;
}

static bool batchMsaEqual(const lf::Batch& a, const lf::Batch& b) {
  return a.sequences == b.sequences &&
         a.pairedRows == b.pairedRows &&
         a.msa == b.msa &&
         a.msaMask == b.msaMask &&
         a.deletionMatrix == b.deletionMatrix &&
         a.msaSource == b.msaSource &&
         a.msaPaired == b.msaPaired &&
         a.profile == b.profile &&
         a.deletionMean == b.deletionMean;
}

static void testChaiEdgeCasesAndParallel() {
  // 1. Empty / query-only tables return false and do not corrupt batch
  {
    const std::string p = makeSeq(20, 1);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein"};
    lf::Batch b = lf::featuriseProtein(p, o);
    std::vector<lf::ChaiChain> chains = {{p, "protein"}};
    std::vector<std::vector<lf::ChaiTableRow>> emptyTables = {{}};
    check(!lf::applyChaiMsa(b, chains, emptyTables, false), "chai empty table returns false");

    std::vector<std::vector<lf::ChaiTableRow>> queryOnly = {{{p, "query", ""}}};
    check(!lf::applyChaiMsa(b, chains, queryOnly, false), "chai query-only returns false");
  }

  // 2. Deep multi-chain parallel path (>= 262144 cells, >= 256 rows, >= 64 cols)
  //    with protein + protein + RNA + ligand + duplicates + >255 insertions
  {
    const std::string pA = makeSeq(160, 11), pB = makeSeq(140, 22), rC = makeSeq(40, 33, true);
    const std::string uA = makeA3m(pA, 2200, 101, false, true, true);
    const std::string uB = makeA3m(pB, 2200, 102, false, true, true);
    const std::string prA = makeA3m(pA, 800, 201, true, true, false);
    const std::string prB = makeA3m(pB, 800, 202, true, true, false);
    std::vector<lf::ChaiChain> chains = {{pA, "protein"}, {pB, "protein"}, {rC, "rna"}};
    std::vector<std::vector<lf::ChaiTableRow>> tables = {
        lf::chaiServerTable(prA, uA), lf::chaiServerTable(prB, uB), {}};
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "rna"};
    o.ligands.push_back(lf::chem::smilesComponent("CCO", "LIG"));
    const lf::Batch base = lf::featuriseProtein(pA + ":" + pB + ":" + rC, o);
    lf::Batch b1 = base, b2 = base;
    check(lf::applyChaiMsa(b1, chains, tables, false), "chai parallel run 1");
    check(lf::applyChaiMsa(b2, chains, tables, false), "chai parallel run 2");
    check(batchMsaEqual(b1, b2), "chai parallel determinism");
    check(b1.sequences > 1500, "chai parallel depth > 1500");

    // Verify non-identity residueIndex path (shifted / sparse residue numbering)
    lf::Batch baseShifted = base;
    for (int t = 0; t < baseShifted.tokens; ++t) {
      if (baseShifted.asymId[t] == 1) baseShifted.residueIndex[t] = (t % 3 == 0) ? 1 : (t + 1);
    }
    lf::Batch s1 = baseShifted, s2 = baseShifted;
    check(lf::applyChaiMsa(s1, chains, tables, false), "chai non-identity cols run 1");
    check(lf::applyChaiMsa(s2, chains, tables, false), "chai non-identity cols run 2");
    check(batchMsaEqual(s1, s2), "chai non-identity cols determinism");
  }

  // 3. Ragged / short / overlong rows in Chai table
  {
    const std::string pA = makeSeq(80, 44);
    std::vector<lf::ChaiTableRow> tbl;
    tbl.push_back({pA, "query", ""});
    for (int r = 1; r < 3500; ++r) {
      std::string seq = pA;
      if (r % 5 == 0) seq = seq.substr(0, 20);           // short row
      else if (r % 7 == 0) seq += "ACDEFGHIK";           // overlong row
      else seq[(size_t)(r % 80)] = '-';
      tbl.push_back({seq, "uniref90", (r % 3 == 0) ? std::to_string(r % 200) : ""});
    }
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein"};
    const lf::Batch base = lf::featuriseProtein(pA, o);
    lf::Batch b1 = base, b2 = base;
    std::vector<lf::ChaiChain> chains = {{pA, "protein"}};
    std::vector<std::vector<lf::ChaiTableRow>> tables = {tbl};
    check(lf::applyChaiMsa(b1, chains, tables, false), "chai ragged run 1");
    check(lf::applyChaiMsa(b2, chains, tables, false), "chai ragged run 2");
    check(batchMsaEqual(b1, b2), "chai ragged determinism");
  }
}

static void testRf3EdgeCasesAndParallel() {
  // 1. Empty / query-only A3M
  {
    const std::string p = makeSeq(24, 51);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein"};
    lf::Batch b = lf::featuriseProtein(p, o);
    const std::vector<std::string> seqs = {p}, kinds = {"protein"};
    const std::vector<std::string> empty = {""};
    check(!lf::applyRf3Msa(b, seqs, kinds, empty, empty, empty), "rf3 empty returns false");
    const std::vector<std::string> oneRow = {">q\n" + p + "\n"};
    check(!lf::applyRf3Msa(b, seqs, kinds, empty, oneRow, empty), "rf3 single-row returns false");
  }

  // 2. Single-entity large parallel path (>= 131072 cells, >= 256 rows)
  {
    const std::string pA = makeSeq(200, 61);
    const std::string uA = makeA3m(pA, 1200, 601, false, true, true);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein"};
    const lf::Batch base = lf::featuriseProtein(pA, o);
    lf::Batch b1 = base, b2 = base;
    const std::vector<std::string> seqs = {pA}, kinds = {"protein"};
    const std::vector<std::string> P = {""}, U = {uA}, M = {""};
    check(lf::applyRf3Msa(b1, seqs, kinds, P, U, M), "rf3 single-entity parallel run 1");
    check(lf::applyRf3Msa(b2, seqs, kinds, P, U, M), "rf3 single-entity parallel run 2");
    check(batchMsaEqual(b1, b2), "rf3 single-entity parallel determinism");
    check(b1.sequences == 1200, "rf3 single-entity depth exact");
  }

  // 3. Multi-entity (protein + protein + RNA + homodimer copy) parallel scan, decode, alloc & scatter
  {
    const std::string pA = makeSeq(160, 71), pB = makeSeq(140, 72), rC = makeSeq(60, 73, true);
    const std::string uA = makeA3m(pA, 1500, 701, false, true, true);
    const std::string uB = makeA3m(pB, 1400, 702, false, true, false);
    const std::string prA = makeA3m(pA, 700, 801, true, false, false);
    const std::string prB = makeA3m(pB, 700, 802, true, false, false);
    const std::string uC = makeA3m(rC, 400, 901, false, true, false);
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein", "protein", "rna"};
    const lf::Batch base = lf::featuriseProtein(pA + ":" + pA + ":" + pB + ":" + rC, o);
    lf::Batch b1 = base, b2 = base;
    const std::vector<std::string> seqs = {pA, pA, pB, rC};
    const std::vector<std::string> kinds = {"protein", "protein", "protein", "rna"};
    const std::vector<std::string> P = {prA, prA, prB, ""};
    const std::vector<std::string> U = {uA, uA, uB, uC};
    const std::vector<std::string> M = {"", "", "", ""};
    check(lf::applyRf3Msa(b1, seqs, kinds, P, U, M), "rf3 multi-entity parallel run 1");
    check(lf::applyRf3Msa(b2, seqs, kinds, P, U, M), "rf3 multi-entity parallel run 2");
    check(batchMsaEqual(b1, b2), "rf3 multi-entity parallel determinism");
    check(b1.sequences > 1500, "rf3 multi-entity deep pool");
  }

  // 4. Speculative parallel decode widening fallback on ragged rows (mid + tail) + short rows
  {
    const std::string pA = makeSeq(160, 81);
    std::string ragged = makeA3m(pA, 1000, 811, false, false, false);
    ragged += ">short_hit\n" + pA.substr(0, 40) + "\n";
    ragged += ">wide_hit_1\n" + pA + "ACDEF\n";
    ragged += ">all_gap\n" + std::string(pA.size(), '-') + "\n";
    ragged += ">wide_hit_2\n" + pA + "ACDEFGHIKL\n";
    const lf::rf3_detail::CompactMsa cm = lf::rf3_detail::parseCompactEntity("", ragged, pA, false);
    const lf::Rf3Msa ref = lf::rf3EntityMsa("", ragged, pA, false);
    check(cm.rows == ref.rows && cm.width == ref.width, "rf3 widening fallback shape exact vs rf3EntityMsa");
    check(cm.width == (int)pA.size() + 10, "rf3 widening fallback expanded width to widest row");
    for (int r = 0; r < ref.rows; ++r) {
      for (int c = 0; c < ref.width; ++c) {
        const size_t idx = (size_t)r * (size_t)ref.width + (size_t)c;
        check((int)cm.msa[idx] == ref.msa[idx], "rf3 widening fallback msa byte exact");
        check((int)cm.ins[idx] == ref.ins[idx], "rf3 widening fallback ins byte exact");
      }
    }
  }

  // 5. Compact parse vs public rf3EntityMsa parity on paired + unpaired with malformed/whitespace records
  {
    const std::string pA = makeSeq(64, 91);
    std::string paired = "garbage before header\n>q\n" + pA + "\n>gap_only\n" + std::string(64, '-') + "\n>p1\n" + pA + "\n";
    std::string unpaired = ">q\n" + pA + "\n>blank\n   \t  \n>u1\n" + pA.substr(0, 32) + "abc" + pA.substr(32) + "\n";
    const lf::rf3_detail::CompactMsa cm = lf::rf3_detail::parseCompactEntity(paired, unpaired, pA, false);
    const lf::Rf3Msa ref = lf::rf3EntityMsa(paired, unpaired, pA, false);
    check(cm.rows == ref.rows && cm.width == ref.width, "rf3 malformed records shape parity");
    for (size_t i = 0; i < (size_t)ref.rows * (size_t)ref.width; ++i) {
      check((int)cm.msa[i] == ref.msa[i] && (int)cm.ins[i] == ref.ins[i], "rf3 malformed records cell parity");
    }
  }
}

}  // namespace

int main() {
  testChaiEdgeCasesAndParallel();
  testRf3EdgeCasesAndParallel();
  std::printf("OK (%d checks)\n", gChecks);
  return 0;
}
