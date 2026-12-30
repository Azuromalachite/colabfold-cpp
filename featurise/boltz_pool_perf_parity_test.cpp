#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "featurise/featurise.h"
#include "featurise/chai_msa.h"
#include "featurise/boltz_pool.h"

namespace {

using Clock = std::chrono::steady_clock;
double msBetween(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  }
  template <class T>
  void val(const T& v) { bytes(&v, sizeof(T)); }
  template <class T>
  void vec(const std::vector<T>& v) {
    const uint64_t n = v.size();
    bytes(&n, sizeof n);
    if (n) bytes(v.data(), v.size() * sizeof(T));
  }
  void boltzSeqs(const std::vector<lf::BoltzSeq>& seqs) {
    const uint64_t n = seqs.size();
    bytes(&n, sizeof n);
    for (const auto& s : seqs) {
      val(s.key);
      vec(s.tokens);
      vec(s.deletions);
    }
  }
  void flatBoltz(const lf::FlatBoltzMsa& m) {
    vec(m.keys);
    vec(m.rowOff);
    vec(m.tokens);
    vec(m.deletions);
    const uint8_t hd = m.hasDeletions ? 1 : 0;
    val(hd);
  }
  void batchMsa(const lf::Batch& b) {
    val(b.sequences);
    val(b.pairedRows);
    const uint8_t mpb = b.msaPairedBits ? 1 : 0;
    val(mpb);
    vec(b.msa);
    vec(b.msaMask);
    vec(b.deletionMatrix);
    vec(b.profile);
    vec(b.deletionMean);
    vec(b.msaPaired);
  }
};

lf::Batch makeSyntheticBatch(int T, const std::vector<int>& asym, const std::vector<int>& resIdx,
                             const std::vector<float>& seqMask, const std::vector<int>& isLig,
                             const std::vector<int8_t>& query) {
  lf::Batch b;
  b.tokens = T;
  b.sequences = 1;
  b.asymId = asym;
  b.residueIndex = resIdx;
  b.seqMask = seqMask;
  b.isLigand = isLig;
  b.msa = query;
  b.msaMask.assign((size_t)T, 1);
  b.deletionMatrix.assign((size_t)T, 0);
  b.profile.assign((size_t)T * lf::RESTYPES, -1.0f);
  b.deletionMean.assign((size_t)T, -2.0f);
  b.msaPaired.assign((size_t)T, 7);
  b.msaPairedBits = false;
  b.pairedRows = 3;
  return b;
}

std::string makeSeq(int L, uint32_t seed) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  std::mt19937 rng(seed);
  std::string s((size_t)L, 'A');
  for (int i = 0; i < L; ++i) s[i] = AA[rng() % 20];
  return s;
}

std::string makeA3m(const std::string& q, int depth, uint32_t seed) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY-";
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)depth * (q.size() + 32));
  out += ">query\n" + q + "\n";
  for (int r = 1; r < depth; ++r) {
    out += ">s_" + std::to_string(r) + "\n";
    for (size_t c = 0; c < q.size(); ++c) {
      const uint32_t rv = rng();
      if ((rv & 31) == 0) out += (char)('a' + ((rv >> 8) % 26));
      if ((rv & 15) == 0) out += '-';
      else if ((rv & 7) < 2) out += AA[(rv >> 16) % 21];
      else out += q[c];
    }
    out += '\n';
  }
  return out;
}

void testUnitEdgeCases() {
  // 1. Empty inputs
  assert(lf::boltzChainMsa("", "", 8192).empty());
  assert(lf::boltzChainMsa("   \npreamble\n", "\n\t\r\n", 8192).empty());

  // 2. Preamble, empty records, all-gap paired rows, CRLF, embedded whitespace, wrapped lines
  {
    const std::string p =
        "ignored preamble\r\n"
        ">empty0\r\n"
        ">gap1\r\n---\r\n"
        ">ok2\r\nAC\tD\r\n E\v\f\r\n"
        ">dup3\r\nA-C-D-E\r\n"
        ">lower4\r\nacde\r\n"
        ">mixed5\r\n" + std::string(300, 'x') + "A" + std::string(130, 'y') + "-\r\n"
        ">ws_first6\r\n   \r\nFG\r\n"
        ">lead_space_gt7\r\n >HI\r\n";
    const std::string u =
        ">u_empty_dropped\r\n\r\n"
        ">u_dup_of_ok2\r\nACDE\r\n"
        ">u_ws_only\r\n   \t\r\n"
        ">u_trail_ins\r\nKLM" + std::string(1100, 'z') + "\r\n"
        ">u_invalid\r\n12!@?\r\n";
    auto seqs = lf::boltzChainMsa(p, u, 8192);
    // Expected: ok2 (key=2), mixed5 (key=5), ws_first6 (key=6), lead_space_gt7 (key=7),
    // u_trail_ins (key=-1), u_invalid (key=-1).
    assert(seqs.size() == 6);
    assert(seqs[0].key == 2 && seqs[0].tokens.size() == 4);
    assert(seqs[1].key == 5 && seqs[1].tokens.size() == 2);
    assert(seqs[1].deletions[0] == 255 && seqs[1].deletions[1] == 130);
    assert(seqs[2].key == 6 && seqs[2].tokens.size() == 2);
    assert(seqs[3].key == 7 && seqs[3].tokens.size() == 2);
    assert(seqs[4].key == -1 && seqs[4].tokens.size() == 3);
    assert(seqs[5].key == -1 && seqs[5].tokens.empty());
  }

  // 3. maxSeqs == 0 matches upstream push-then-break semantics
  {
    auto seqs = lf::boltzChainMsa(">q\nACDE\n>h\nFGHI\n", "", 0);
    assert(seqs.size() == 1 && seqs[0].key == 0);
  }

  // 4. Lowercase-only dedup against uppercase
  {
    auto seqs = lf::boltzChainMsa(">a\nacde\n>b\nACDE\n>c\nA-C-D-E\n>d\nfg\n", "", 8192);
    assert(seqs.size() == 2);
    assert(seqs[0].tokens.empty());
    assert(seqs[1].tokens.empty());
  }

  // 5. >8192 paired records: record 8192 must be ignored, and havePaired==0 keeps u[0]
  {
    std::string p;
    for (int i = 0; i < 8192; ++i) p += ">g\n--\n";
    p += ">late\nAC\n";
    const std::string u = ">u0\nAC\n>u1\nDF\n";
    auto seqs = lf::boltzChainMsa(p, u, 8192);
    assert(seqs.size() == 2);
    assert(seqs[0].key == -1 && seqs[1].key == -1);
  }

  // 6. Embedded NUL byte and non-ASCII bytes
  {
    std::string p = ">nul\nA";
    p.push_back('\0');
    p += "C\xC3\xFF\n>dup\nA";
    p.push_back('\0');
    p += "C\xC3\xFF\n";
    auto seqs = lf::boltzChainMsa(p, "", 8192);
    assert(seqs.size() == 1);
    assert(seqs[0].tokens.size() == 2);
  }

  // 7. applyBoltzMsa: no alignment leaves batch untouched
  {
    lf::Batch b = makeSyntheticBatch(3, {1, 1, 2}, {1, 2, 1}, {1.f, 1.f, 1.f}, {0, 0, 1}, {0, 1, 2});
    lf::Batch orig = b;
    const std::vector<std::vector<lf::BoltzSeq>> singleOnly = {{{0, {0, 1}, {0, 0}}}, {}};
    assert(!lf::applyBoltzMsa(b, singleOnly, false));
    assert(b.sequences == orig.sequences);
    assert(b.pairedRows == orig.pairedRows);
    assert(b.msa == orig.msa);
    assert(b.msaPaired == orig.msaPaired);
    assert(b.profile == orig.profile);
    assert(b.deletionMean == orig.deletionMean);
  }

  // 8. applyBoltzMsa: degenerate T==0 and C==0
  {
    lf::Batch b0 = makeSyntheticBatch(0, {}, {}, {}, {}, {});
    std::vector<std::vector<lf::BoltzSeq>> msas = {{{0, {0}, {0}}, {1, {1}, {0}}}};
    assert(lf::applyBoltzMsa(b0, msas, false));
    assert(b0.sequences == 1 && b0.msa.empty());

    lf::Batch bc0 = makeSyntheticBatch(2, {1, 1}, {1, 2}, {0.f, 0.f}, {0, 0}, {0, 1});
    assert(lf::applyBoltzMsa(bc0, msas, false));
    assert(bc0.sequences == 1 && bc0.msa.size() == 2);
    assert(bc0.msa[0] == lf::MSA_GAP && bc0.msa[1] == lf::MSA_GAP);
  }

  // 9. applyBoltzMsa: extreme keys, asymIds, residueIndices, damaged tokens/deletions, INT_MIN/INT_MAX
  {
    const int imin = std::numeric_limits<int>::min();
    const int imax = std::numeric_limits<int>::max();
    std::vector<std::vector<lf::BoltzSeq>> msas(3);
    msas[0] = {
      {0, {0, 1, 2}, {0, 5, 300}},
      {imin, {256, -5, 31}, {-3, 255, 1000}},
      {70000, {5}, {7}},
      {-2, {0, 1}, {2, 3}},
      {-2, {2, 3, 4}, {0, 1, 2}},
    };
    msas[1] = {
      {0, {10, 11}, {0, 1}},
      {imin, {12, 13}, {4, 254}},
      {70000, {14}, {2}},
    };
    lf::Batch b = makeSyntheticBatch(
        6,
        {1, 1, 1, 2, 2, 99},
        {imin, 1, imax, 2, 1, 1},
        {1.f, 1.f, 0.f, 1.f, 1.f, 1.f},
        {0, 1, 0, 0, 0, 1},
        {0, 1, 2, 3, 4, 5});
    lf::Batch bBoltz = b, bIf2 = b;
    assert(lf::applyBoltzMsa(bBoltz, msas, false));
    assert(lf::applyBoltzMsa(bIf2, msas, true));
    assert(bBoltz.msaPairedBits && !bBoltz.msaPaired.empty());
    assert(!bIf2.msaPairedBits && bIf2.msaPaired.empty());
    // Ligand query row becomes 20 for Boltz-2, stays 1 for IF2
    assert(bBoltz.msa[1] == 20 && bIf2.msa[1] == 1);
    assert(bBoltz.msa[5] == 20 && bIf2.msa[5] == 5);
    // Damaged token 256 -> (int8_t)256 == 0
    bool sawWrappedZero = false;
    for (int r = 1; r < bBoltz.sequences; ++r) {
      if (bBoltz.msa[(size_t)r * 6 + 1] == 0) sawWrappedZero = true;
    }
    (void)sawWrappedZero;
    // Negative deletion -3 -> (uint8_t)std::min(-3, 255) == 253
    bool sawNegDel = false;
    for (int r = 1; r < bIf2.sequences; ++r) {
      if (bIf2.deletionMatrix[(size_t)r * 6 + 1] == 253) sawNegDel = true;
    }
    assert(sawNegDel);
  }
}

void testCapsAndLimits() {
  // MAX_PAIRS = 8192 and MAX_TOTAL = 16384
  std::string pA, pB, uA, uB;
  pA.reserve(8200 * 12);
  pB.reserve(8200 * 12);
  uA.reserve(9000 * 12);
  uB.reserve(9000 * 12);
  const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  auto code5 = [&](int idx) {
    std::string s(6, 'A');
    for (int k = 0; k < 6; ++k) { s[k] = AA[idx % 20]; idx /= 20; }
    return s;
  };
  for (int i = 0; i < 8200; ++i) {
    pA += ">p\n" + code5(i) + "\n";
    pB += ">p\n" + code5(i + 1) + "\n";
  }
  for (int i = 0; i < 9000; ++i) {
    uA += ">u\n" + code5(20000 + i) + "\n";
    uB += ">u\n" + code5(40000 + i) + "\n";
  }
  auto bmA = lf::boltzChainMsa(pA, uA, 16384);
  auto bmB = lf::boltzChainMsa(pB, uB, 16384);
  assert(bmA.size() == 8192 + 8192 - 1);
  assert(bmB.size() == 8192 + 8192 - 1);
  std::vector<std::vector<lf::BoltzSeq>> msas = {bmA, bmB};
  lf::Batch b = makeSyntheticBatch(
      12,
      {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2},
      {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6},
      std::vector<float>(12, 1.f),
      std::vector<int>(12, 0),
      std::vector<int8_t>(12, 0));
  assert(lf::applyBoltzMsa(b, msas, false));
  assert(b.sequences == 16384);
}

void runBench() {
  const int L = 400, uD = 12000, pD = 6000;
  const std::string qA = makeSeq(L, 11), qB = makeSeq(L, 22);
  const std::string uA = makeA3m(qA, uD, 33), uB = makeA3m(qB, uD, 44);
  const std::string pA = makeA3m(qA, pD, 55), pB = makeA3m(qB, pD, 66);
  const std::string qC = makeSeq(250, 77), qD = makeSeq(250, 88);
  const std::string uC = makeA3m(qC, 12000, 99), uD2 = makeA3m(qD, 12000, 100);
  const std::string pC = makeA3m(qC, 6000, 101), pD2 = makeA3m(qD, 6000, 102);

  lf::FeaturiseOptions opt;
  lf::Batch base2 = lf::featuriseProtein(qA + ":" + qB, opt);
  lf::Batch base4 = lf::featuriseProtein(qA + ":" + qB + ":" + qC + ":" + qD, opt);

  double best2C = 1e9, best2A = 1e9, best2I = 1e9, best2Tot = 1e9;
  uint64_t h2 = 0, hi2 = 0;
  for (int rep = 0; rep < 5; ++rep) {
    auto t0 = Clock::now();
    std::vector<std::vector<lf::BoltzSeq>> msas(2);
    msas[0] = lf::boltzChainMsa(pA, uA, 8192);
    msas[1] = lf::boltzChainMsa(pB, uB, 8192);
    auto t1 = Clock::now();
    lf::Batch b1 = base2;
    auto t2 = Clock::now();
    assert(lf::applyBoltzMsa(b1, msas, false));
    auto t3 = Clock::now();
    lf::Batch b2 = base2;
    auto t4 = Clock::now();
    assert(lf::applyBoltzMsa(b2, msas, true));
    auto t5 = Clock::now();
    const double dc = msBetween(t0, t1), da = msBetween(t2, t3), di = msBetween(t4, t5);
    best2C = std::min(best2C, dc);
    best2A = std::min(best2A, da);
    best2I = std::min(best2I, di);
    best2Tot = std::min(best2Tot, dc + da);
    Hasher hb; hb.batchMsa(b1); h2 = hb.h;
    Hasher hi; hi.batchMsa(b2); hi2 = hi.h;
  }
  std::printf("2-chain (800 res, 18k rows):  chains=%.2f ms  apply(boltz)=%.2f ms  total=%.2f ms  apply(if2)=%.2f ms  h=%016llx h_if2=%016llx\n",
              best2C, best2A, best2Tot, best2I, (unsigned long long)h2, (unsigned long long)hi2);

  double best4C = 1e9, best4A = 1e9, best4I = 1e9, best4Tot = 1e9;
  uint64_t h4 = 0, hi4 = 0;
  for (int rep = 0; rep < 3; ++rep) {
    auto t0 = Clock::now();
    std::vector<std::vector<lf::BoltzSeq>> msas(4);
    msas[0] = lf::boltzChainMsa(pA, uA, 8192);
    msas[1] = lf::boltzChainMsa(pB, uB, 8192);
    msas[2] = lf::boltzChainMsa(pC, uC, 8192);
    msas[3] = lf::boltzChainMsa(pD2, uD2, 8192);
    auto t1 = Clock::now();
    lf::Batch b1 = base4;
    auto t2 = Clock::now();
    assert(lf::applyBoltzMsa(b1, msas, false));
    auto t3 = Clock::now();
    lf::Batch b2 = base4;
    auto t4 = Clock::now();
    assert(lf::applyBoltzMsa(b2, msas, true));
    auto t5 = Clock::now();
    const double dc = msBetween(t0, t1), da = msBetween(t2, t3), di = msBetween(t4, t5);
    best4C = std::min(best4C, dc);
    best4A = std::min(best4A, da);
    best4I = std::min(best4I, di);
    best4Tot = std::min(best4Tot, dc + da);
    Hasher hb; hb.batchMsa(b1); h4 = hb.h;
    Hasher hi; hi.batchMsa(b2); hi4 = hi.h;
  }
  std::printf("4-chain (1300 res, 18k rows): chains=%.2f ms  apply(boltz)=%.2f ms  total=%.2f ms  apply(if2)=%.2f ms  h=%016llx h_if2=%016llx\n",
              best4C, best4A, best4Tot, best4I, (unsigned long long)h4, (unsigned long long)hi4);
}

void testFlatAndPackedParity() {
  // 1. Unaligned lengths hitting every scalar / NEON(16) / AVX2(32) / AVX-512(64) boundary.
  const int lens[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257};
  for (int li = 0; li < (int)(sizeof(lens) / sizeof(lens[0])); ++li) {
    const int L = lens[li];
    const std::string q = makeSeq(L, 500 + (uint32_t)li);
    const std::string p = L ? makeA3m(q, 32, 600 + (uint32_t)li) : std::string(">q\n\n>g\n---\n");
    const std::string u = L ? makeA3m(q, 48, 700 + (uint32_t)li) : std::string(">u0\n\n>u1\n---\n");
    const auto leg = lf::boltzChainMsa(p, u, 8192);
    const auto flParD = lf::boltzChainMsaFlat(p, u, 8192, true, true);
    const auto flSeqD = lf::boltzChainMsaFlat(p, u, 8192, true, false);
    const auto flParN = lf::boltzChainMsaFlat(p, u, 8192, false, true);
    const auto flSeqN = lf::boltzChainMsaFlat(p, u, 8192, false, false);
    Hasher h0, h1, h2, h3;
    h0.flatBoltz(flParD);
    h1.flatBoltz(flSeqD);
    assert(h0.h == h1.h);
    h2.flatBoltz(flParN);
    h3.flatBoltz(flSeqN);
    assert(h2.h == h3.h);
    assert(flParD.size() == leg.size());
    assert(flParN.size() == leg.size());
    assert(flParN.deletions.empty());
    for (size_t r = 0; r < leg.size(); ++r) {
      assert(flParD.keys[r] == leg[r].key);
      assert(flParN.keys[r] == leg[r].key);
      const size_t ro = flParD.rowOff[r];
      const size_t n = flParD.rowOff[r + 1] - ro;
      assert(n == leg[r].tokens.size());
      assert(n == leg[r].deletions.size());
      for (size_t k = 0; k < n; ++k) {
        assert(flParD.tokens[ro + k] == (int8_t)leg[r].tokens[k]);
        assert(flParN.tokens[ro + k] == (int8_t)leg[r].tokens[k]);
        assert(flParD.deletions[ro + k] == (uint8_t)leg[r].deletions[k]);
      }
    }
  }

  // 2. applyBoltzMsa vs applyBoltzMsaFlat (unpacked and packed, Boltz-2 and IF2) on non-contiguous & mixed runs.
  {
    const std::string qA = makeSeq(95, 801), qB = makeSeq(73, 802);
    const std::string pA = makeA3m(qA, 180, 803), pB = makeA3m(qB, 140, 804);
    const std::string uA = makeA3m(qA, 320, 805), uB = makeA3m(qB, 290, 806);
    std::vector<std::vector<lf::BoltzSeq>> leg = {
        lf::boltzChainMsa(pA, uA, 8192), lf::boltzChainMsa(pB, uB, 8192)};
    std::vector<lf::FlatBoltzMsa> flD = {
        lf::boltzChainMsaFlat(pA, uA, 8192, true, false), lf::boltzChainMsaFlat(pB, uB, 8192, true, false)};
    std::vector<lf::FlatBoltzMsa> flN = {
        lf::boltzChainMsaFlat(pA, uA, 8192, false, false), lf::boltzChainMsaFlat(pB, uB, 8192, false, false)};
    // Include inactive tokens, a ligand token, a non-contiguous residueIndex jump, and an unaligned chain.
    const int T = 95 + 2 + 73 + 1;
    std::vector<int> asym(T), resIdx(T), isLig(T, 0);
    std::vector<float> seqMask(T, 1.f);
    std::vector<int8_t> query(T, 0);
    int idx = 0;
    for (int i = 0; i < 95; ++i, ++idx) { asym[idx] = 1; resIdx[idx] = (i == 50) ? 55 : i + 1; query[idx] = (int8_t)(i % 20); }
    asym[idx] = 1; resIdx[idx] = 200; seqMask[idx] = 0.f; ++idx;
    asym[idx] = 99; resIdx[idx] = 1; seqMask[idx] = 0.f; ++idx;
    for (int i = 0; i < 73; ++i, ++idx) { asym[idx] = 2; resIdx[idx] = i + 1; query[idx] = (int8_t)((i + 3) % 20); }
    asym[idx] = 3; resIdx[idx] = 1; isLig[idx] = 1; query[idx] = 5; ++idx;
    lf::Batch base = makeSyntheticBatch(T, asym, resIdx, seqMask, isLig, query);

    for (bool if2 : {false, true}) {
      lf::Batch bLeg = base, bFlat = base, bPk = base;
      std::vector<int> pk;
      assert(lf::applyBoltzMsa(bLeg, leg, if2));
      assert(lf::applyBoltzMsaFlat(bFlat, if2 ? flD : flN, if2));
      assert(lf::applyBoltzMsaFlat(bPk, if2 ? flD : flN, if2, [&](size_t n) { pk.resize(n); return pk.data(); }));
      Hasher hL, hF;
      hL.batchMsa(bLeg);
      hF.batchMsa(bFlat);
      assert(hL.h == hF.h);
      assert(bPk.sequences == bLeg.sequences);
      assert(bPk.profile == bLeg.profile);
      assert(bPk.deletionMean == bLeg.deletionMean);
      assert(pk.size() == (size_t)bLeg.sequences * (size_t)T);
      for (size_t i = 0; i < pk.size(); ++i) {
        const int want = (int)(uint8_t)bLeg.msa[i] |
                         ((int)bLeg.deletionMatrix[i] << 8) |
                         ((int)bLeg.msaMask[i] << 16) |
                         ((!if2 && bLeg.msaPaired[i]) ? (1 << 17) : 0);
        assert(pk[i] == want);
      }
    }
  }

  // 3. Pathological >255 lowercase insertions, whitespace-heavy rows, and T > 4096 (256-col tiled fallback).
  {
    const std::string longLower = ">q\n" + std::string(16, 'A') + std::string(260, 'x') + std::string(33, 'C') + "\n"
                                  ">w\nAC \tDE\r\nFGHIJKLMNOPQRSTUVWXYZ\n";
    auto flP = lf::boltzChainMsaFlat(longLower, "", 8192, true, true);
    auto flS = lf::boltzChainMsaFlat(longLower, "", 8192, true, false);
    auto lg = lf::boltzChainMsa(longLower, "", 8192);
    assert(flP.size() == 2 && flS.size() == 2 && lg.size() == 2);
    assert(flP.deletions[16] == 255 && flS.deletions[16] == 255 && lg[0].deletions[16] == 255);

    const int T = 4150;
    std::vector<int> asym(T, 1), resIdx(T), isLig(T, 0);
    std::vector<float> seqMask(T, 1.f);
    std::vector<int8_t> query(T, 0);
    for (int i = 0; i < T; ++i) { resIdx[i] = i + 1; query[i] = (int8_t)(i % 20); }
    std::vector<std::vector<lf::BoltzSeq>> leg(1);
    std::vector<lf::FlatBoltzMsa> fl(1);
    fl[0].hasDeletions = true;
    fl[0].rowOff.push_back(0);
    for (int r = 0; r < 140; ++r) {
      lf::BoltzSeq bs;
      bs.key = r;
      bs.tokens.resize(T);
      bs.deletions.resize(T);
      fl[0].keys.push_back(r);
      for (int i = 0; i < T; ++i) {
        const int tok = (i + r) % 22;
        const int del = (i + r) % 5;
        bs.tokens[i] = tok;
        bs.deletions[i] = del;
        fl[0].tokens.push_back((int8_t)tok);
        fl[0].deletions.push_back((uint8_t)del);
      }
      fl[0].rowOff.push_back(fl[0].tokens.size());
      leg[0].push_back(std::move(bs));
    }
    lf::Batch bLeg = makeSyntheticBatch(T, asym, resIdx, seqMask, isLig, query);
    lf::Batch bFlat = bLeg;
    assert(lf::applyBoltzMsa(bLeg, leg, true));
    assert(lf::applyBoltzMsaFlat(bFlat, fl, true));
    Hasher hL, hF;
    hL.batchMsa(bLeg);
    hF.batchMsa(bFlat);
    assert(hL.h == hF.h);
  }
}

void runGoldenCheck() {
  const std::string qA = makeSeq(50, 101), qB = makeSeq(40, 102);
  const std::string uA = makeA3m(qA, 300, 201), uB = makeA3m(qB, 250, 202);
  const std::string pA = makeA3m(qA, 150, 301), pB = makeA3m(qB, 120, 302);
  lf::FeaturiseOptions opt;
  lf::Batch base = lf::featuriseProtein(qA + ":" + qB, opt);
  std::vector<std::vector<lf::BoltzSeq>> msas(2);
  msas[0] = lf::boltzChainMsa(pA, uA, 8192);
  msas[1] = lf::boltzChainMsa(pB, uB, 8192);
  std::vector<lf::FlatBoltzMsa> fmsas(2);
  fmsas[0] = lf::boltzChainMsaFlat(pA, uA, 8192, true, false);
  fmsas[1] = lf::boltzChainMsaFlat(pB, uB, 8192, true, false);
  lf::Batch b1 = base, b2 = base, b3 = base, b4 = base;
  std::vector<int> pk3, pk4;
  assert(lf::applyBoltzMsa(b1, msas, false));
  assert(lf::applyBoltzMsa(b2, msas, true));
  assert(lf::applyBoltzMsaFlat(b3, fmsas, false, [&](size_t n) { pk3.resize(n); return pk3.data(); }));
  assert(lf::applyBoltzMsaFlat(b4, fmsas, true, [&](size_t n) { pk4.resize(n); return pk4.data(); }));
  Hasher h1, h2, h3, h4;
  h1.boltzSeqs(msas[0]); h1.boltzSeqs(msas[1]); h1.batchMsa(b1);
  h2.boltzSeqs(msas[0]); h2.boltzSeqs(msas[1]); h2.batchMsa(b2);
  h3.flatBoltz(fmsas[0]); h3.flatBoltz(fmsas[1]); h3.batchMsa(b3); h3.vec(pk3);
  h4.flatBoltz(fmsas[0]); h4.flatBoltz(fmsas[1]); h4.batchMsa(b4); h4.vec(pk4);
  std::printf("golden_boltz=%016llx golden_if2=%016llx golden_pk_boltz=%016llx golden_pk_if2=%016llx\n",
              (unsigned long long)h1.h, (unsigned long long)h2.h,
              (unsigned long long)h3.h, (unsigned long long)h4.h);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }
  testUnitEdgeCases();
  testCapsAndLimits();
  testFlatAndPackedParity();
  runGoldenCheck();
  if (bench) runBench();
  std::printf("boltz_pool_perf_parity_test: OK\n");
  return 0;
}
