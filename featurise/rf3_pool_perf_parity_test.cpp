#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "featurise/featurise.h"
#include "featurise/rf3_pool.h"

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  }
  void str(const std::string& s) {
    uint64_t n = s.size();
    bytes(&n, sizeof n);
    if (n) bytes(s.data(), n);
  }
  template <class T>
  void vec(const std::vector<T>& v) {
    uint64_t n = v.size();
    bytes(&n, sizeof n);
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
  void rf3Msa(const lf::Rf3Msa& m) {
    bytes(&m.rows, sizeof m.rows);
    bytes(&m.width, sizeof m.width);
    vec(m.msa);
    vec(m.ins);
    vec(m.padded);
    uint64_t nt = m.tax.size();
    bytes(&nt, sizeof nt);
    for (const auto& t : m.tax) str(t);
    vec(m.anyPaired);
    vec(m.isPaired);
  }
  void batchMsa(const lf::Batch& b) {
    bytes(&b.sequences, sizeof b.sequences);
    bytes(&b.pairedRows, sizeof b.pairedRows);
    uint8_t mpb = b.msaPairedBits ? 1 : 0;
    bytes(&mpb, 1);
    vec(b.msa);
    vec(b.msaMask);
    vec(b.deletionMatrix);
    vec(b.profile);
    vec(b.deletionMean);
    vec(b.msaSource);
    vec(b.msaPaired);
  }
};

std::string makeSeq(int L, uint32_t seed, const char* alpha = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alpha);
  std::mt19937 rng(seed);
  std::string s((size_t)L, alpha[0]);
  for (int i = 0; i < L; ++i) s[i] = alpha[rng() % n];
  return s;
}

std::string makeA3m(const std::string& query, int depth, uint32_t seed, bool rna = false,
                    bool wrap = false, bool crlf = false, bool withNoise = false,
                    int gapEvery = 19, bool dupRows = false, bool hugeIns = false,
                    double gapProb = 0.08, double mutProb = 0.25) {
  const char* AA = rna ? "AGCUTN-" : "ACDEFGHIKLMNPQRSTVWY-";
  const size_t nAlpha = std::strlen(AA);
  const char* nl = crlf ? "\r\n" : "\n";
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)depth * (query.size() + 36));
  if (withNoise) out += std::string("ignored preamble") + nl + nl;
  if (depth <= 0) return out;
  out += ">query" + std::string(nl);
  if (wrap && query.size() > 20) {
    size_t mid = query.size() / 2;
    out += query.substr(0, mid) + nl + "  " + query.substr(mid) + nl;
  } else {
    out += query + nl;
  }
  const int L = (int)query.size();
  for (int r = 1; r < depth; ++r) {
    out += ">seq_" + std::to_string(r) + " TaxID=" + std::to_string(100 + (r % 500)) + nl;
    std::string row;
    row.reserve((size_t)L + 16);
    if (gapEvery > 0 && r % gapEvery == 0) {
      row.assign((size_t)L, '-');
    } else if (dupRows && r % 5 == 0) {
      row = query;
    } else {
      for (int c = 0; c < L; ++c) {
        uint32_t rv = rng();
        if (hugeIns && r % 11 == 0 && c == L / 2) {
          row.append(270, 'a');
        } else if (withNoise && (rv & 63) == 0) {
          row += "ab";
        } else if ((rv & 127) == 0 && withNoise) {
          row += " \t";
        }
        double p = (double)(rng() & 0xFFFF) / 65536.0;
        if (p < gapProb) {
          row += '-';
        } else if (p < gapProb + mutProb) {
          row += AA[rng() % nAlpha];
        } else {
          row += query[c];
        }
      }
      if (withNoise && (r % 7 == 0)) row += "xyz";
    }
    if (wrap && row.size() > 30) {
      size_t p1 = row.size() / 3;
      out += row.substr(0, p1) + nl + row.substr(p1) + nl;
    } else {
      out += row + nl;
    }
  }
  return out;
}

lf::Batch makeBatch(const std::vector<std::string>& seqs, const std::vector<std::string>& kinds,
                    const std::vector<int>& outAsymOverride = {},
                    bool withAtomised = false, bool withMasked = false) {
  std::string joined;
  for (size_t i = 0; i < seqs.size(); ++i) {
    if (i) joined += ':';
    joined += seqs[i];
  }
  lf::FeaturiseOptions opt;
  opt.chainKinds = kinds;
  opt.msaCoversNucleic = true;
  lf::Batch b = lf::featuriseProtein(joined, opt);
  if (!outAsymOverride.empty()) {
    b.outputAsymId.resize((size_t)b.tokens);
    for (int t = 0; t < b.tokens; ++t) {
      int a = b.asymId[t];
      b.outputAsymId[t] = (a >= 1 && (size_t)a <= outAsymOverride.size()) ? outAsymOverride[a - 1] : a;
    }
  }
  if (withAtomised && b.tokens > 10) {
    // Turn token 3 and 4 into two tokens sharing (asymId, residueIndex)
    b.residueIndex[4] = b.residueIndex[3];
    if (b.tokens > 15) b.residueIndex[b.tokens - 2] = b.residueIndex[b.tokens - 3];
  }
  if (withMasked && b.tokens > 6) {
    b.seqMask[1] = 0.0f;
    b.seqMask[b.tokens - 1] = 0.0f;
  }
  return b;
}

void runParitySuite(std::ostream& out) {
  auto record = [&](const char* name, uint64_t h) {
    out << name << " " << std::hex << h << std::dec << "\n";
  };

  // 1. Direct rf3EntityMsa edge cases
  {
    std::string q = makeSeq(32, 1001);
    std::string qr = makeSeq(24, 1002, "AGCU");
    // Empty / whitespace-only / preamble-only -> fallback to query sequence
    {
      Hasher h;
      h.rf3Msa(lf::rf3EntityMsa("", "", q, false));
      h.rf3Msa(lf::rf3EntityMsa("preamble only\n", ">empty\n   \t\r\n", q, false));
      h.rf3Msa(lf::rf3EntityMsa(">gap\n----\n", ">ws\n\t \n", q, false));
      record("entity_empty_fallback", h.h);
    }
    // Single-row paired/unpaired & hadPaired edge cases
    {
      Hasher h;
      std::string p1 = ">q\n" + q + "\n";
      std::string pGap = ">q\n" + std::string(q.size(), '-') + "\n>hit\n" + q + "\n";
      std::string u1 = ">q\n" + q + "\n>u1\n" + makeSeq(32, 1003) + "\n";
      h.rf3Msa(lf::rf3EntityMsa(p1, u1, q, false));
      h.rf3Msa(lf::rf3EntityMsa(pGap, u1, q, false));
      h.rf3Msa(lf::rf3EntityMsa(pGap, "", q, false));
      h.rf3Msa(lf::rf3EntityMsa("", u1, q, false));
      record("entity_had_paired", h.h);
    }
    // Wrapped, CRLF, noise, huge insertions (>255), trailing insertions, duplicates, RNA T->U
    {
      Hasher h;
      std::string p = makeA3m(q, 45, 1010, false, true, true, true, 7, true, true);
      std::string u = makeA3m(q, 55, 1011, false, true, true, true, 9, true, true);
      h.rf3Msa(lf::rf3EntityMsa(p, u, q, false));
      std::string pr = makeA3m(qr, 30, 1012, true, true, true, true, 8, false, true);
      std::string ur = makeA3m(qr, 40, 1013, true, true, true, true, 6, true, false);
      h.rf3Msa(lf::rf3EntityMsa(pr, ur, qr, true));
      // Variable-width rows inside one entity (tests dynamic widening!)
      std::string vw = ">q\n" + q.substr(0, 10) + "\n>long\n" + q + "\n>short\nACDE\n";
      h.rf3Msa(lf::rf3EntityMsa(vw, "", q.substr(0, 10), false));
      record("entity_noise_wrap_ins_varwidth", h.h);
    }
    // Cap at 10,000 rows (paired overflow, and paired + unpaired overflow)
    {
      Hasher h;
      std::string q10 = makeSeq(10, 1020);
      std::string pBig = makeA3m(q10, 10050, 1021, false, false, false, false, 0);
      std::string uSmall = makeA3m(q10, 200, 1022, false, false, false, false, 0);
      auto m1 = lf::rf3EntityMsa(pBig, uSmall, q10, false);
      assert(m1.rows == 10000);
      h.rf3Msa(m1);

      std::string pMid = makeA3m(q10, 6000, 1023, false, false, false, false, 20);
      std::string uMid = makeA3m(q10, 5000, 1024, false, false, false, false, 20);
      auto m2 = lf::rf3EntityMsa(pMid, uMid, q10, false);
      assert(m2.rows == 10000);
      h.rf3Msa(m2);
      record("entity_cap_10000", h.h);
    }
    // Weird edge case: whitespace before '>' in sequence line, and gap-only records pushing r >= 100000
    {
      Hasher h;
      std::string pWeird = ">q\nACDE\n  >not_a_header\n>p1\nACDF\n>p2\n---\n";
      h.rf3Msa(lf::rf3EntityMsa(pWeird, ">u0\nACDE\n>u1\nACDG\n", "ACDE", false));
      std::string pManyGaps;
      pManyGaps.reserve(100020 * 10);
      pManyGaps += ">q\nACDE\n";
      for (int i = 1; i < 100005; ++i) pManyGaps += ">g\n----\n";
      pManyGaps += ">hi\nACDF\n";
      auto mHi = lf::rf3EntityMsa(pManyGaps, "", "ACDE", false);
      assert(mHi.rows == 2 && mHi.tax[1] == "1000005");
      h.rf3Msa(mHi);
      record("entity_weird_and_7digit_tax", h.h);
    }
    // Empty/non-paired records where r=0 is gap-only so r=0 is skipped and kept[0] takes tax="query"
    {
      Hasher h;
      std::string p0 = ">g\n----\n>p1\nACDE\n>p2\nACDF\n";
      h.rf3Msa(lf::rf3EntityMsa(p0, ">u0\nGGGG\n>u1\nHHHH\n", "ACDE", false));
      record("entity_first_paired_gap", h.h);
    }
    // Duplicate records preserved (no deduplication in RF3)
    {
      std::vector<std::pair<std::string, std::string>> P = {{"q", "ACDE"}, {"p1", "ACDE"}, {"p2", "ACDE"}};
      std::vector<std::pair<std::string, std::string>> U = {{"q", "ACDE"}, {"u1", "ACDE"}, {"u2", "  ACDF\t\r"}, {"ws", "  \t  "}};
      auto m = lf::rf3EntityMsaFromRecords(P, U, "ACDE", false);
      assert(m.rows == 5);
      Hasher h; h.rf3Msa(m);
      record("entity_from_records_dups", h.h);
    }
    // Direct rf3EntityMsaFromRecords with empty P and empty U
    {
      auto m = lf::rf3EntityMsaFromRecords({}, {}, "ACDE", false);
      assert(m.rows == 1);
      Hasher h; h.rf3Msa(m);
      record("entity_from_records_empty", h.h);
    }
    // Check CRLF and tab/space inside stripView edge
    {
      std::vector<std::pair<std::string, std::string>> P = {{"q", "  AC-E  "}};
      std::vector<std::pair<std::string, std::string>> U = {{"q", "ACDE"}, {"u1", "\tA-DE\r"}};
      auto m = lf::rf3EntityMsaFromRecords(P, U, "ACDE", false);
      Hasher h; h.rf3Msa(m);
      record("entity_from_records_ws", h.h);
    }
  }

  // 2. Direct rf3Join and rf3JoinByTaxId edge cases (duplicates, ties, missing tax, string sort, query row mismatch)
  {
    auto mk = [](int w, std::vector<std::vector<int>> rows, std::vector<std::string> tax, std::vector<char> ap = {}) {
      lf::Rf3Msa m;
      m.rows = (int)rows.size();
      m.width = w;
      m.msa.assign((size_t)m.rows * w, lf::MSA_GAP);
      m.ins.assign((size_t)m.rows * w, 0);
      m.padded.assign((size_t)m.rows * w, 0);
      for (int r = 0; r < m.rows; ++r) {
        for (int c = 0; c < w; ++c) {
          m.msa[(size_t)r * w + c] = rows[r][c];
          m.ins[(size_t)r * w + c] = (r * 7 + c * 3) % 256;
        }
      }
      m.tax = std::move(tax);
      m.anyPaired = ap.empty() ? std::vector<char>((size_t)m.rows, 0) : std::move(ap);
      return m;
    };
    // Duplicate taxids, ties in identity, missing taxids, string sort ("10" < "2" < "900001" > "1000001")
    {
      auto a = mk(4,
        {{0,1,2,3}, {0,1,2,3}, {0,1,2,9}, {0,1,8,9}, {0,1,2,3}, {5,5,5,5}, {21,21,21,21}, {0,1,2,3}, {4,4,4,4}},
        {"query",   "dup",     "dup",     "dup",     "10",      "2",       "",             "1000001", "900001"});
      auto b = mk(3,
        {{0,1,2}, {0,1,2}, {0,1,7}, {6,6,6}, {21,21,21}, {0,1,2}, {3,3,3}},
        {"query", "dup",   "dup",   "2",     "",         "900001","1000001"});
      auto c = mk(2,
        {{0,1}, {0,8}, {9,9}, {21,21}, {0,1}},
        {"query", "dup", "900001", "", "10"});
      auto j1 = lf::rf3Join(a, b);
      auto j2 = lf::rf3Join(j1, c);
      auto joined = lf::rf3JoinByTaxId({a, b, c});
      Hasher h; h.rf3Msa(j1); h.rf3Msa(j2);
      for (const auto& m : joined) h.rf3Msa(m);
      record("join_dups_ties_strorder", h.h);
    }
    // Mismatched tax[0] (query row doesn't pair with tax[0] of b) and duplicate "query" rows!
    {
      auto a = mk(3,
        {{0,1,2}, {0,1,2}, {3,4,5}, {6,7,8}},
        {"tA",    "tA",    "tB",    "tC"});
      auto b = mk(3,
        {{9,9,9}, {0,1,2}, {3,4,5}, {6,7,8}},
        {"tB",    "tA",    "tB",    "tZ"});
      auto c = mk(2,
        {{1,2},   {3,4},   {5,6}},
        {"tC",    "tB",    "tA"});
      auto j1 = lf::rf3Join(a, b);
      auto joined = lf::rf3JoinByTaxId({a, b, c});
      Hasher h; h.rf3Msa(j1);
      for (const auto& m : joined) h.rf3Msa(m);
      record("join_mismatched_query_tax", h.h);
    }
    // No shared taxids at all (only unpaired rows + all-gap unpaired rows)
    {
      auto a = mk(3, {{0,1,2}, {21,21,21}, {3,4,5}}, {"", "", "a1"});
      auto b = mk(3, {{6,7,8}, {21,21,21}, {9,0,1}}, {"", "", "b1"});
      auto joined = lf::rf3JoinByTaxId({a, b});
      Hasher h; for (const auto& m : joined) h.rf3Msa(m);
      record("join_no_shared_tax", h.h);
    }
    // Single-row entities and all-gap paired rows
    {
      auto a = mk(3, {{0,1,2}, {21,21,21}}, {"query", "900001"});
      auto b = mk(3, {{3,4,5}, {21,21,21}}, {"query", "900001"});
      auto joined = lf::rf3JoinByTaxId({a, b});
      Hasher h; for (const auto& m : joined) h.rf3Msa(m);
      record("join_allgap_paired", h.h);
    }
    // 3 entities with asymmetric dup counts and unpaired all-gap rows on middle entity
    {
      auto a = mk(3, {{0,1,2}, {0,1,2}, {0,1,9}, {0,8,9}, {21,21,21}}, {"query", "k1", "k1", "k1", ""});
      auto b = mk(3, {{0,1,2}, {0,1,2}, {21,21,21}, {5,5,5}}, {"query", "k1", "k2", ""});
      auto c = mk(3, {{0,1,2}, {0,1,8}, {0,7,8}, {0,1,2}, {21,21,21}}, {"query", "k1", "k1", "k2", ""});
      auto joined = lf::rf3JoinByTaxId({a, b, c});
      Hasher h; for (const auto& m : joined) h.rf3Msa(m);
      record("join_asym_dups_3way", h.h);
    }
    // 2 entities where a already has anyPaired set from a prior join
    {
      auto a = mk(2, {{0,1}, {2,3}, {4,5}}, {"query", "x", ""}, {1, 0, 1});
      auto b = mk(2, {{0,1}, {6,7}, {8,9}}, {"query", "y", "z"}, {0, 0, 0});
      auto j = lf::rf3Join(a, b);
      Hasher h; h.rf3Msa(j);
      record("join_preserves_any_paired", h.h);
    }
  }

  // 3. applyRf3Msa scenarios
  {
    std::string qA = makeSeq(40, 2001), qB = makeSeq(30, 2002), qC = makeSeq(25, 2003);
    std::string qR = makeSeq(20, 2004, "AGCU");
    std::string pA = makeA3m(qA, 60, 2010, false, false, false, true);
    std::string uA = makeA3m(qA, 90, 2011, false, true, true, true);
    std::string pB = makeA3m(qB, 50, 2012, false, false, false, true);
    std::string uB = makeA3m(qB, 70, 2013, false, false, true, true);
    std::string pC = makeA3m(qC, 40, 2014, false, false, false, false);
    std::string uC = makeA3m(qC, 120, 2015, false, false, false, true);
    std::string pR = makeA3m(qR, 30, 2016, true, false, false, true);
    std::string uR = makeA3m(qR, 50, 2017, true, true, false, true);

    // No alignments -> returns false, batch untouched
    {
      lf::Batch b = makeBatch({qA}, {"protein"});
      lf::Batch orig = b;
      bool ok = lf::applyRf3Msa(b, {qA}, {"protein"}, {""}, {""}, {""});
      assert(!ok);
      Hasher h1, h2; h1.batchMsa(b); h2.batchMsa(orig);
      assert(h1.h == h2.h);
      record("apply_no_alignment", h1.h);
    }
    // Single-record alignments (P.size() < 2 && U.size() < 2) -> false
    {
      lf::Batch b = makeBatch({qA}, {"protein"});
      bool ok = lf::applyRf3Msa(b, {qA}, {"protein"}, {">q\n" + qA + "\n"}, {">q\n" + qA + "\n"}, {""});
      assert(!ok);
      Hasher h; h.batchMsa(b);
      record("apply_single_row_skip", h.h);
    }
    // Monomer protein & monomer RNA
    {
      lf::Batch bp = makeBatch({qA}, {"protein"});
      assert(lf::applyRf3Msa(bp, {qA}, {"protein"}, {pA}, {uA}, {""}));
      lf::Batch br = makeBatch({qR}, {"rna"});
      assert(lf::applyRf3Msa(br, {qR}, {"rna"}, {pR}, {uR}, {""}));
      Hasher h; h.batchMsa(bp); h.batchMsa(br);
      record("apply_monomers", h.h);
    }
    // Homomer (2 identical + 1 modified copy with different mod key)
    {
      lf::Batch b = makeBatch({qA, qA, qA}, {"protein", "protein", "protein"});
      assert(lf::applyRf3Msa(b, {qA, qA, qA}, {"protein", "protein", "protein"},
                             {pA, pA, pA}, {uA, uA, uA}, {"", "", "5:SEP;"}));
      Hasher h; h.batchMsa(b);
      record("apply_homomer_with_mod", h.h);
    }
    // Pure homomer (all 3 share one entity)
    {
      lf::Batch b = makeBatch({qA, qA, qA}, {"protein", "protein", "protein"});
      assert(lf::applyRf3Msa(b, {qA, qA, qA}, {"protein", "protein", "protein"},
                             {pA, pA, pA}, {uA, uA, uA}, {"", "", ""}));
      Hasher h; h.batchMsa(b);
      record("apply_pure_homomer", h.h);
    }
    // Heteromer with protein + protein + protein + RNA, out-of-order outputAsymId, atomised, masked
    {
      lf::Batch b = makeBatch({qA, qB, qC, qR}, {"protein", "protein", "protein", "rna"},
                              {3, 1, 4, 2}, true, true);
      assert(lf::applyRf3Msa(b, {qA, qB, qC, qR}, {"protein", "protein", "protein", "rna"},
                             {pA, pB, pC, pR}, {uA, uB, uC, uR}, {"", "", "", ""}));
      Hasher h; h.batchMsa(b);
      record("apply_heteromer_4way_reorder_atom_mask", h.h);
    }
    // Protein and RNA with IDENTICAL letter sequence ("ACGACGACGACG") must NOT share entity!
    // (A, C and G are the only letters that are both amino acids and bases, so the pair can still be
    //  spelled the same; U stopped being a protein letter when the twenty-letter check landed)
    {
      std::string same = "ACGACGACGACG";
      std::string pS = makeA3m(same, 20, 2030, false);
      std::string uS = makeA3m(same, 25, 2031, false);
      std::string pSR = makeA3m(same, 20, 2030, true);
      std::string uSR = makeA3m(same, 25, 2031, true);
      lf::Batch b = makeBatch({same, same}, {"protein", "rna"});
      assert(lf::applyRf3Msa(b, {same, same}, {"protein", "rna"}, {pS, pSR}, {uS, uSR}, {"", ""}));
      Hasher h; h.batchMsa(b);
      record("apply_prot_rna_same_letters", h.h);
    }
    // Entity width <= colMax (short MSA vs longer query sequence)
    {
      std::string shortA = qA.substr(0, 15);
      std::string pShort = makeA3m(shortA, 20, 2040);
      std::string uShort = makeA3m(shortA, 30, 2041);
      lf::Batch b = makeBatch({qA, qB}, {"protein", "protein"});
      assert(lf::applyRf3Msa(b, {qA, qB}, {"protein", "protein"}, {pShort, pB}, {uShort, uB}, {"", ""}));
      Hasher h; h.batchMsa(b);
      record("apply_short_width", h.h);
    }
    // 7-digit taxID inside applyRf3Msa (forces non-6-digit string sort order!)
    {
      std::string pGaps;
      pGaps.reserve(100020 * 16);
      pGaps += ">q\n" + qA.substr(0, 10) + "\n";
      for (int i = 1; i < 100005; ++i) pGaps += ">g\n----------\n";
      pGaps += ">hi\n" + qA.substr(0, 10) + "\n";
      std::string pSmall = ">q\n" + qB.substr(0, 10) + "\n>p1\n" + qB.substr(0, 10) + "\n";
      std::string uSmallA = makeA3m(qA.substr(0, 10), 15, 2050);
      std::string uSmallB = makeA3m(qB.substr(0, 10), 15, 2051);
      lf::Batch b = makeBatch({qA.substr(0, 10), qB.substr(0, 10)}, {"protein", "protein"});
      assert(lf::applyRf3Msa(b, {qA.substr(0, 10), qB.substr(0, 10)}, {"protein", "protein"},
                             {pGaps, pSmall}, {uSmallA, uSmallB}, {"", ""}));
      Hasher h; h.batchMsa(b);
      record("apply_7digit_tax", h.h);
    }
    // Unpaired-only heteromer (no paired rows at all) + paired-only heteromer
    {
      lf::Batch bu = makeBatch({qA, qB, qC}, {"protein", "protein", "protein"});
      assert(lf::applyRf3Msa(bu, {qA, qB, qC}, {"protein", "protein", "protein"},
                             {"", "", ""}, {uA, uB, uC}, {"", "", ""}));
      lf::Batch bp = makeBatch({qA, qB, qC}, {"protein", "protein", "protein"});
      assert(lf::applyRf3Msa(bp, {qA, qB, qC}, {"protein", "protein", "protein"},
                             {pA, pB, pC}, {"", "", ""}, {"", "", ""}));
      Hasher h; h.batchMsa(bu); h.batchMsa(bp);
      record("apply_unpaired_only_and_paired_only", h.h);
    }
    // Non-protein/non-RNA chain kind ignored + DNA ignored
    {
      lf::Batch b = makeBatch({qA, "ACGTACGT", qB}, {"protein", "dna", "protein"});
      assert(lf::applyRf3Msa(b, {qA, "ACGTACGT", qB}, {"protein", "dna", "protein"},
                             {pA, "", pB}, {uA, ">q\nACGTACGT\n>u\nTCGTACGA\n", uB}, {"", "", ""}));
      Hasher h; h.batchMsa(b);
      record("apply_with_dna_chain", h.h);
    }
  }
}

void runBench(const char* label, const std::vector<int>& lens, const std::vector<int>& pDepths,
              const std::vector<int>& uDepths, bool homomer = false, int iters = 3) {
  const size_t n = lens.size();
  std::vector<std::string> seqs(n), kinds(n, "protein"), P(n), U(n), mods(n, "");
  for (size_t i = 0; i < n; ++i) {
    if (homomer && i > 0) {
      seqs[i] = seqs[0]; P[i] = P[0]; U[i] = U[0];
    } else {
      seqs[i] = makeSeq(lens[i], (uint32_t)(3000 + i * 17));
      P[i] = pDepths[i] > 0 ? makeA3m(seqs[i], pDepths[i], (uint32_t)(4000 + i * 19), false, false, false, false, 0) : "";
      U[i] = uDepths[i] > 0 ? makeA3m(seqs[i], uDepths[i], (uint32_t)(5000 + i * 23), false, false, false, false, 0) : "";
    }
  }
  lf::Batch base = makeBatch(seqs, kinds);
  double bestMs = 1e30, sumMs = 0.0;
  uint64_t hash = 0;
  for (int it = 0; it < iters; ++it) {
    lf::Batch b = base;
    auto t0 = Clock::now();
    bool ok = lf::applyRf3Msa(b, seqs, kinds, P, U, mods);
    double dt = msSince(t0);
    assert(ok);
    if (it == 0) { Hasher h; h.batchMsa(b); hash = h.h; }
    bestMs = std::min(bestMs, dt);
    sumMs += dt;
  }
  printf("%-36s best=%7.2f ms  avg=%7.2f ms  hash=%016llx\n",
         label, bestMs, sumMs / iters, (unsigned long long)hash);
}

void runJoinBench() {
  const int rows = 10000, w = 200;
  std::vector<lf::Rf3Msa> msas(3);
  std::mt19937 rng(777);
  for (int e = 0; e < 3; ++e) {
    auto& m = msas[e];
    m.rows = rows; m.width = w;
    m.msa.resize((size_t)rows * w);
    m.ins.assign((size_t)rows * w, 0);
    m.padded.assign((size_t)rows * w, 0);
    m.tax.resize((size_t)rows);
    m.anyPaired.assign((size_t)rows, 0);
    m.tax[0] = "query";
    for (int r = 0; r < rows; ++r) {
      if (r > 0) m.tax[r] = r <= 5000 ? std::to_string(900000 + r) : std::string();
      for (int c = 0; c < w; ++c) m.msa[(size_t)r * w + c] = (int)(rng() % 22);
    }
  }
  double bestMs = 1e30;
  uint64_t hash = 0;
  for (int it = 0; it < 3; ++it) {
    auto t0 = Clock::now();
    auto res = lf::rf3JoinByTaxId(msas);
    double dt = msSince(t0);
    if (it == 0) { Hasher h; for (const auto& m : res) h.rf3Msa(m); hash = h.h; }
    bestMs = std::min(bestMs, dt);
  }
  printf("%-36s best=%7.2f ms  hash=%016llx\n", "rf3JoinByTaxId 3x10k (5kp+5ku)", bestMs, (unsigned long long)hash);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
  }
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    runParitySuite(out);
    if (!out) { fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParitySuite(oss);
    printf("%s", oss.str().c_str());
  }
  if (bench) {
    printf("\n=== BENCHMARKS (best of 3) ===\n");
    runBench("3x250 10k (5k paired + 5k unpaired)", {250, 250, 250}, {5000, 5000, 5000}, {5000, 5000, 5000});
    runBench("3x250 10k (8k paired + 2k unpaired)", {250, 250, 250}, {8000, 8000, 8000}, {2000, 2000, 2000});
    runBench("3x250 10k (0 paired + 10k unpaired)", {250, 250, 250}, {0, 0, 0}, {10000, 10000, 10000});
    runBench("3x250 10k (10k paired + 0 unpaired)", {250, 250, 250}, {10000, 10000, 10000}, {0, 0, 0});
    runBench("3x250 homomer 10k (5kp + 5ku)", {250, 250, 250}, {5000, 5000, 5000}, {5000, 5000, 5000}, true);
    runBench("2x300 10k (5k paired + 5k unpaired)", {300, 300}, {5000, 5000}, {5000, 5000});
    runBench("4x150 10k (4k paired + 6k unpaired)", {150, 150, 150, 150}, {4000, 4000, 4000, 4000}, {6000, 6000, 6000, 6000});
    runJoinBench();
  }
  printf("rf3_pool_perf_parity_test: OK\n");
  return 0;
}
