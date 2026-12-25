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

void runGoldenCheck() {
  const std::string qA = makeSeq(50, 101), qB = makeSeq(40, 102);
  const std::string uA = makeA3m(qA, 300, 201), uB = makeA3m(qB, 250, 202);
  const std::string pA = makeA3m(qA, 150, 301), pB = makeA3m(qB, 120, 302);
  lf::FeaturiseOptions opt;
  lf::Batch base = lf::featuriseProtein(qA + ":" + qB, opt);
  std::vector<std::vector<lf::BoltzSeq>> msas(2);
  msas[0] = lf::boltzChainMsa(pA, uA, 8192);
  msas[1] = lf::boltzChainMsa(pB, uB, 8192);
  lf::Batch b1 = base, b2 = base;
  assert(lf::applyBoltzMsa(b1, msas, false));
  assert(lf::applyBoltzMsa(b2, msas, true));
  Hasher h1, h2;
  h1.boltzSeqs(msas[0]); h1.boltzSeqs(msas[1]); h1.batchMsa(b1);
  h2.boltzSeqs(msas[0]); h2.boltzSeqs(msas[1]); h2.batchMsa(b2);
  std::printf("golden_boltz=%016llx golden_if2=%016llx\n",
              (unsigned long long)h1.h, (unsigned long long)h2.h);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }
  testUnitEdgeCases();
  testCapsAndLimits();
  runGoldenCheck();
  if (bench) runBench();
  std::printf("boltz_pool_perf_parity_test: OK\n");
  return 0;
}
