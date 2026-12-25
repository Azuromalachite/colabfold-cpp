#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "featurise/chai_pool.h"
#include "featurise/chai_msa.h"
#include "featurise/msa.h"

namespace {

using Clock = std::chrono::steady_clock;

static double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  }
  template <class T> void val(const T& v) { bytes(&v, sizeof(T)); }
  void str(const std::string& s) { size_t n = s.size(); val(n); if (n) bytes(s.data(), n); }
  template <class T> void vec(const std::vector<T>& v) {
    size_t n = v.size(); val(n); if (n) bytes(v.data(), n * sizeof(T));
  }
  void batch(const lf::Batch& b) {
    val(b.sequences); val(b.pairedRows);
    vec(b.msa); vec(b.msaMask); vec(b.deletionMatrix);
    vec(b.msaSource); vec(b.msaPaired);
    vec(b.profile); vec(b.deletionMean);
  }
};

static std::string makeSeq(int len, uint32_t seed) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
  std::mt19937 rng(seed);
  std::string s(len, 'A');
  for (int i = 0; i < len; ++i) s[i] = AA[rng() % 20];
  return s;
}

static std::string makeA3m(const std::string& q, int depth, uint32_t seed, bool paired) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
  static const char aa[] = "arndcqeghilkmfpstwyv";
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)depth * (q.size() + 40));
  out += ">query\n" + q + "\n";
  for (int r = 1; r < depth; ++r) {
    out += (r % 2 == 0) ? ">UniRef100_A" : ">BFD_";
    out += std::to_string(r);
    if (paired) out += " OS=Tax" + std::to_string(r % 300) + " OX=" + std::to_string(1000 + (r % 300));
    out += "\n";
    for (size_t c = 0; c < q.size(); ++c) {
      uint32_t x = rng() % 100;
      if (x < 5) {
        int ins = 1 + (rng() % 3);
        for (int k = 0; k < ins; ++k) out.push_back(aa[rng() % 20]);
      }
      if (x < 10) out.push_back('-');
      else if (x < 45) out.push_back(AA[rng() % 20]);
      else out.push_back(q[c]);
    }
    out.push_back('\n');
  }
  return out;
}

static void testEdgeAndMalformed() {
  // 1. Empty / malformed FASTA
  assert(lf::chaiFasta("").empty());
  assert(lf::chaiFasta("leading junk\nno header").empty());
  {
    auto r = lf::chaiFasta(">\n\n>a\r\r\n  A\tC \r\r\nG\n>b\n");
    assert(r.size() == 3);
    assert(r[0].first.empty() && r[0].second.empty());
    assert(r[1].first == "a\r" && r[1].second == "ACG");
    assert(r[2].first == "b" && r[2].second.empty());
  }

  // 2. Header extraction variants
  assert(lf::chaiChainHeader("chain_1+2|UniRef100_A", 1) == "UniRef100_A");
  assert(lf::chaiChainHeader("chain_|broken", 1) == "chain_|broken");
  assert(lf::chaiChainHeader("DUMMY\tfoo\tUniRef90_X", 1) == "UniRef90_X");
  assert(lf::chaiChainHeader("DUMMY\tUniRef90_X", 1) == "UniRef90_X");
  assert(lf::chaiChainHeader("DUMMY\tfoo\tbar", 1) == "DUMMY\tfoo\tbar");
  assert(lf::chaiChainHeader("1:h1  2:h2 12:h12", 2) == "h2");
  assert(lf::chaiChainHeader("1:h1  2:h2 12:h12", 12) == "h12");
  assert(lf::chaiChainHeader("1:h1  2:h2", 3).empty());
  assert(lf::chaiChainHeader("UniRef100_plain", 1) == "UniRef100_plain");
  assert(lf::chaiChainHeader("", 1).empty());

  // 3. chaiSplitMerged edge cases: empty lengths, zero-length chain, trailing insertions, >255 ins
  assert(lf::chaiSplitMerged(">q\nACGT\n", {}, {}).empty());
  {
    std::string m = ">1:a 2:b\n" + std::string(260, 'a') + "--" + "g" + "AC" + "z" + "\n"
                    ">1:c 2:d\n--\n"
                    ">1:e 2:f\n--GT\n";
    auto spDrop = lf::chaiSplitMerged(m, {2, 2}, {1, 2}, false);
    assert(spDrop.size() == 2);
    assert(spDrop[0].find(">a\n") == 0);
    assert(spDrop[0].find(">c\n") == std::string::npos);
    assert(spDrop[1].find(">b\n") == 0);
    assert(spDrop[1].find(">f\n") != std::string::npos);
    auto spKeep = lf::chaiSplitMerged(m, {2, 2}, {1, 2}, true);
    assert(spKeep[0].find(">c\n") != std::string::npos);
    assert(spKeep[0].find(">e\n") != std::string::npos);
  }
  {
    auto spZero = lf::chaiSplitMerged(">q\nacACGT\n", {0, 2}, {1, 2}, false);
    assert(spZero.size() == 2);
    assert(spZero[1] == ">q\nacACGT\n");
  }

  // 4. chaiServerTable edge cases
  assert(lf::chaiServerTable("", "").empty());
  {
    std::string p = ">q\n----\n>UniRef100_1\nACDE\n>BFD_2\nFGHI\n";
    std::string u = ">q\nACDE\n>UniRef100_dup\nACDE\n>BFD_gap\n----\n>BFD_new\nKLMN\n";
    auto tbl = lf::chaiServerTable(p, u);
    assert(tbl.size() == 3);
    assert(tbl[0].source == "query" && tbl[0].key == "1" && tbl[0].seq == "ACDE");
    assert(tbl[1].source == "bfd_uniclust" && tbl[1].key == "2" && tbl[1].seq == "FGHI");
    assert(tbl[2].source == "bfd_uniclust" && tbl[2].key.empty() && tbl[2].seq == "KLMN");
  }

  // 5. chaiParse sorting with mixed known + unknown source names (including neighbors of every known name)
  {
    std::vector<lf::ChaiTableRow> tbl = {
      {"R0", "uniref90", ""},
      {"R1", "zzz", ""},
      {"R2", "uniprot", ""},
      {"R3", "AAA", ""},
      {"R4", "BFD", ""},
      {"R5", "mgnify", ""},
      {"R6", "bfd_uniclust", ""},
      {"R7", "query", ""},
      {"R8", "unipros", ""},
      {"R9", "uniref91", ""},
    };
    auto parsed = lf::chaiParse(tbl);
    assert(parsed.size() == tbl.size());
    assert(parsed[0].source == "query");
    assert(parsed[1].source == "uniref90");
    assert(parsed[2].source == "uniprot");
    assert(parsed[3].source == "bfd_uniclust");
    assert(parsed[4].source == "BFD");
    assert(parsed[5].source == "mgnify");
  }

  // 6. chaiJoin: duplicate keys, sparse keys, empty width, non-contiguous tokenOf, and out-of-range int fallback
  {
    lf::ChaiContext c0, c1;
    c0.depth = 4; c0.width = 2;
    c0.tokens = {0, 1,  2, 3,  0, 1,  4, 5};
    c0.deletions = {0, 0,  1, 0,  0, 2,  0, 0};
    c0.key = {0, 0,  50000, 50000,  50000, 50000,  -1, -1};
    c0.source = {4, 4,  2, 2,  0, 0,  2, 2};
    c0.mask.assign(8, 1);

    c1.depth = 3; c1.width = 2;
    c1.tokens = {6, 7,  8, 9,  8, 9};
    c1.deletions.assign(6, 0);
    c1.key = {0, 0,  50000, 50000,  50000, 50000};
    c1.source = {4, 4,  2, 2,  2, 2};
    c1.mask.assign(6, 1);

    auto j = lf::chaiJoin({c0, c1}, {{2, 0}, {1, 3}}, 4);
    assert(j.depth >= 3);
    assert(j.tokens.size() == (size_t)j.depth * 4);
    assert(j.paired[0] == 1 && j.paired[1] == 1 && j.paired[2] == 1 && j.paired[3] == 1);

    // Out-of-range int tokens must NOT be truncated to uint8_t
    lf::ChaiContext cf;
    cf.depth = 2; cf.width = 2;
    cf.tokens = {300, -5,  301, -6};
    cf.deletions.assign(4, 0);
    cf.key.assign(4, -1);
    cf.source.assign(4, 2);
    cf.mask.assign(4, 1);
    auto jf = lf::chaiJoin({cf}, {{0, 1}}, 2);
    assert(jf.depth == 2);
    assert(jf.tokens[0] == 300 && jf.tokens[1] == -5);
    assert(jf.tokens[2] == 301 && jf.tokens[3] == -6);

    // Zero-width aligned context with depth > 1 must not crash (all 3 rows are identical PAD -> deduped to 1)
    lf::ChaiContext cz;
    cz.depth = 3; cz.width = 0;
    auto jz = lf::chaiJoin({cz}, {{}}, 1);
    assert(jz.depth == 1);
  }

  // 7. applyChaiMsa edge cases: empty query, lowercase-only query, >255 insertions, %256 count wraparound, zero-width chain
  {
    lf::Batch b;
    b.tokens = 4;
    b.asymId = {1, 1, 2, 2};
    b.residueIndex = {1, 2, 1, 2};
    b.isLigand = {0, 0, 1, 1};
    b.seqMask = {1.f, 1.f, 1.f, 1.f};
    b.sequences = 1;
    b.msa = {0, 1, 20, 20};
    b.msaMask = {1, 1, 1, 1};
    b.deletionMatrix = {0, 0, 0, 0};
    b.profile.assign(4 * lf::RESTYPES, 0.f);
    b.deletionMean.assign(4, 0.f);

    std::vector<lf::ChaiTableRow> tbl;
    tbl.push_back({"AR", "query", ""});
    tbl.push_back({std::string(280, 'a') + "ND", "uniref90", "0"});
    for (int r = 0; r < 270; ++r) tbl.push_back({"AR", "uniref90", ""});
    for (int r = 0; r < 260; ++r) tbl.push_back({"CC", "bfd_uniclust", ""});

    std::vector<lf::ChaiChain> chains = {{"AR", "protein"}, {"XX", "ligand"}};
    std::vector<std::vector<lf::ChaiTableRow>> tables = {tbl, {}};
    assert(lf::applyChaiMsa(b, chains, tables, false));
    assert(b.deletionMatrix[(size_t)1 * 4 + 0] == 255);
    assert(b.msa[2] == 20 && b.msa[3] == 20);
    assert(b.profile[2 * lf::RESTYPES + 20] == 1.f);
    // Unique rows: "AR", "ND", "CC" -> 3 distinct rows, so no wrap yet; verify deletionMean uses kept=3
    assert(b.deletionMean[0] > 80.f);
  }
  {
    // Lowercase-only query still triggers alignment (homologs)
    lf::Batch b;
    b.tokens = 2; b.asymId = {1, 1}; b.residueIndex = {1, 2};
    b.isLigand = {0, 0}; b.seqMask = {1.f, 1.f};
    b.sequences = 1; b.msa = {21, 21}; b.msaMask = {1, 1}; b.deletionMatrix = {0, 0};
    b.profile.assign(2 * lf::RESTYPES, 0.f); b.deletionMean.assign(2, 0.f);
    std::vector<lf::ChaiChain> chains = {{"ac", "protein"}};
    std::vector<std::vector<lf::ChaiTableRow>> tables = {{{"--", "query", ""}}};
    assert(lf::applyChaiMsa(b, chains, tables, false));
  }
  {
    // Zero-width protein chain with depth > 1 must run safely without OOB
    lf::Batch b;
    b.tokens = 2; b.asymId = {2, 2}; b.residueIndex = {1, 2};
    b.isLigand = {0, 0}; b.seqMask = {1.f, 1.f};
    b.sequences = 1; b.msa = {0, 1}; b.msaMask = {1, 1}; b.deletionMatrix = {0, 0};
    b.profile.assign(2 * lf::RESTYPES, 0.f); b.deletionMean.assign(2, 0.f);
    std::vector<lf::ChaiChain> chains = {{"AR", "protein"}, {"ND", "protein"}};
    std::vector<std::vector<lf::ChaiTableRow>> tables = {{{"AR", "query", ""}, {"ND", "uniref90", "0"}}, {{"ND", "query", ""}, {"AR", "uniref90", "0"}}};
    assert(lf::applyChaiMsa(b, chains, tables, false));
  }
}

static void testRandomizedParity() {
  std::string qA = makeSeq(50, 101), qB = makeSeq(40, 202);
  std::string uA = makeA3m(qA, 300, 303, false);
  std::string uB = makeA3m(qB, 250, 404, false);
  std::string pA = makeA3m(qA, 120, 505, true);
  std::string pB = makeA3m(qB, 120, 606, true);
  std::string mU = lf::mergeRowAlignedChainA3ms({uA, uB});
  auto sp = lf::chaiSplitMerged(mU, {50, 40}, {1, 2}, false);
  assert(sp.size() == 2);

  auto tA = lf::chaiServerTable(pA, uA);
  auto tB = lf::chaiServerTable(pB, uB);
  lf::FeaturiseOptions opt;
  lf::Batch b = lf::featuriseProtein(qA + ":" + qB, opt);
  std::vector<lf::ChaiChain> chains = {{qA, "protein"}, {qB, "protein"}};
  std::vector<std::vector<lf::ChaiTableRow>> tables = {tA, tB};
  assert(lf::applyChaiMsa(b, chains, tables, false));
  assert(b.sequences > 100);
  assert(b.msa.size() == (size_t)b.sequences * b.tokens);
  assert(b.msaSource.size() == (size_t)b.sequences * b.tokens);
  assert(b.msaPaired.size() == (size_t)b.sequences * b.tokens);
  Hasher h;
  h.batch(b);
  std::printf("random_parity_hash=%016llx (depth=%d tokens=%d)\n",
              (unsigned long long)h.h, b.sequences, b.tokens);
}

static void runBench(const char* label, int resPerChain, int uDepth, int pDepth) {
  std::string qA = makeSeq(resPerChain, 11), qB = makeSeq(resPerChain, 22);
  std::string uA = makeA3m(qA, uDepth, 33, false);
  std::string uB = makeA3m(qB, uDepth, 44, false);
  std::string pA = makeA3m(qA, pDepth, 55, true);
  std::string pB = makeA3m(qB, pDepth, 66, true);
  std::string mU = lf::mergeRowAlignedChainA3ms({uA, uB});
  std::string mP = lf::mergeRowAlignedChainA3ms({pA, pB});

  auto t0 = Clock::now();
  auto spU = lf::chaiSplitMerged(mU, {resPerChain, resPerChain}, {1, 2}, false);
  auto spP = lf::chaiSplitMerged(mP, {resPerChain, resPerChain}, {1, 2}, true);
  double tSplit = msSince(t0);
  Hasher hs; hs.str(spU[0]); hs.str(spU[1]); hs.str(spP[0]); hs.str(spP[1]);

  lf::FeaturiseOptions opt;
  lf::Batch base = lf::featuriseProtein(qA + ":" + qB, opt);
  lf::Batch b = base;
  std::vector<lf::ChaiChain> chains = {{qA, "protein"}, {qB, "protein"}};
  t0 = Clock::now();
  auto tA = lf::chaiServerTable(pA, uA);
  auto tB = lf::chaiServerTable(pB, uB);
  double tTbl = msSince(t0);
  std::vector<std::vector<lf::ChaiTableRow>> tables = {tA, tB};
  t0 = Clock::now();
  assert(lf::applyChaiMsa(b, chains, tables, false));
  double tApp = msSince(t0);
  Hasher hb; hb.batch(b);

  std::printf("%-10s split=%6.1f ms (h=%016llx)  table=%5.1f ms  apply=%6.1f ms  total=%6.1f ms (h=%016llx)\n",
              label, tSplit, (unsigned long long)hs.h, tTbl, tApp, tTbl + tApp, (unsigned long long)hb.h);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }
  testEdgeAndMalformed();
  testRandomizedParity();
  if (bench) {
    runBench("SMALL", 100, 500, 250);
    runBench("MEDIUM", 250, 4000, 2000);
    runBench("LARGE", 400, 12000, 6000);
  }
  std::printf("chai_pool_perf_parity_test: OK\n");
  return 0;
}
