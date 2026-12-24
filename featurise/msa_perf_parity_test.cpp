#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/msa.h"
#include "featurise/featurise.h"
#include "featurise/protenix_pool.h"
#include "featurise/chai_msa.h"
#include "featurise/boltz_pool.h"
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
    bytes(s.data(), s.size());
  }
  template <class T>
  void vec(const std::vector<T>& v) {
    uint64_t n = v.size();
    bytes(&n, sizeof n);
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
  template <class T>
  void vec2(const std::vector<std::vector<T>>& vv) {
    uint64_t n = vv.size();
    bytes(&n, sizeof n);
    for (const auto& v : vv) vec(v);
  }
  void a3m(const lf::A3m& a) {
    bytes(&a.depth, sizeof a.depth);
    bytes(&a.length, sizeof a.length);
    for (const auto& s : a.descriptions) str(s);
    for (const auto& s : a.raw) str(s);
    for (const auto& s : a.sequences) str(s);
    vec2(a.deletions);
  }
  void msaRows(const lf::MsaRows& r) {
    vec2(r.msa);
    vec2(r.deletionMatrix);
    vec2(r.profileMsa);
    vec2(r.profileDeletionMatrix);
    uint8_t hp = r.hasProfile ? 1 : 0;
    bytes(&hp, 1);
    bytes(&r.unpairedFrom, sizeof r.unpairedFrom);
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

std::string makeSeq(int L, uint32_t seed, const char* alphabet = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alphabet);
  std::mt19937 rng(seed);
  std::string s((size_t)L, alphabet[0]);
  for (int i = 0; i < L; ++i) s[i] = alphabet[rng() % n];
  return s;
}

std::string makeA3m(const std::string& query, int depth, uint32_t seed, bool uniprot = false,
                    bool rna = false, bool withNoise = false) {
  const char* AA = rna ? "AGCU-" : "ACDEFGHIKLMNPQRSTVWY-";
  const size_t nAlpha = std::strlen(AA);
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)depth * (query.size() + 48));
  if (withNoise) out += "# comment line\r\n\r\n";
  out += ">query\n" + query + (withNoise ? "\r\n" : "\n");
  int L = (int)query.size();
  for (int r = 1; r < depth; ++r) {
    if (uniprot) {
      int sp = r % std::max(5, depth / 3);
      if (r % 17 == 0) out += ">tr|Q" + std::to_string(10000 + r) + "|GENE_SPECIES" + std::to_string(sp) + "/1-99 extra\n";
      else if (r % 23 == 0) out += ">sp|P" + std::to_string(10000 + r) + "-2|ISO_SPECIES" + std::to_string(sp) + "\n";
      else out += ">sp|P" + std::to_string(10000 + r) + "|PROT_SPECIES" + std::to_string(sp) + "\n";
    } else {
      out += (r % 3 == 0 ? ">UniRef100_A" : ">BFD_B") + std::to_string(r) + " TaxID=" + std::to_string(100 + (r % 400)) + "\n";
    }
    std::string row;
    row.reserve((size_t)L + 24);
    if (r % 19 == 0) {
      row.assign((size_t)L, '-');
    } else if (r > 5 && r % 7 == 0) {
      // Exact duplicate of an earlier pattern with insertions
      row = query;
      row[(size_t)(r % L)] = '-';
      if (withNoise) row.insert(row.begin() + 1, 'a');
    } else {
      for (int c = 0; c < L; ++c) {
        if ((rng() & 31) == 0) { row += 'a'; row += 'c'; }
        if (withNoise && !rna && (rng() & 127) == 0) {
          static const char AMB[] = "BZUJO";
          row += AMB[rng() % 5];
        } else if ((rng() & 3) == 0) {
          row += AA[rng() % nAlpha];
        } else {
          row += query[c];
        }
      }
      if (withNoise && (r % 5 == 0)) row += "xyz";  // trailing insertions
    }
    out += row + (withNoise ? "\r\n" : "\n");
  }
  return out;
}

template <class Fn>
void expectThrows(Fn&& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(substr) == std::string::npos) {
      fprintf(stderr, "FAIL %s: expected '%s', got '%s'\n", label, substr, e.what());
      std::exit(1);
    }
    return;
  }
  fprintf(stderr, "FAIL %s: did not throw\n", label);
  std::exit(1);
}

void testExceptions() {
  expectThrows([] { lf::parseA3m(""); }, "no sequences", "empty");
  expectThrows([] { lf::parseA3m("ACDE\n"); }, "before the first FASTA header", "before_header");
  expectThrows([] { lf::parseA3m(">\nACDE\n"); }, "empty FASTA header", "empty_header");
  expectThrows([] { lf::parseA3m(">q\nAC DE\n"); }, "contains whitespace", "ws_in_seq");
  expectThrows([] { lf::parseA3m(">q\n\n>s\nACDE\n"); }, "is empty", "empty_seq");
  expectThrows([] { lf::parseA3m(">q\nACDE\n>s\nAC1E\n"); }, "invalid residue", "invalid_char");
  expectThrows([] { lf::parseA3m(">q\nAC-E\n"); }, "ungapped query", "gapped_query");
  expectThrows([] { lf::parseA3m(">q\nACDE\n>s\nACD\n"); }, "aligned length", "bad_len");
  expectThrows([] {
    lf::A3m a = lf::parseA3m(">q\nACDE\n");
    std::vector<int> small{0, 0};
    lf::capMainMsa(a, 10, &small);
  }, "not this sequence's alignment", "short_chain_map");
}

void runParitySuite(std::ostream& fp) {
  testExceptions();

  // 1. parseA3m with noise, CRLF, comments, ambiguous chars, RNA anyLetter=true
  {
    std::string q = makeSeq(64, 101);
    std::string a3m = makeA3m(q, 120, 102, false, false, true);
    lf::A3m p = lf::parseA3m(a3m, false);
    Hasher h; h.a3m(p);
    fp << "parseA3m_prot " << std::hex << h.h << std::dec << "\n";

    std::string qr = makeSeq(48, 103, "AGCU");
    std::string a3mr = makeA3m(qr, 80, 104, false, true, true);
    lf::A3m pr = lf::parseA3m(a3mr, true);
    Hasher hr; hr.a3m(pr);
    fp << "parseA3m_rna " << std::hex << hr.h << std::dec << "\n";
  }

  // 2. mergeRowAlignedChainA3ms & pairA3msBySpecies & rowAlignBySpecies
  std::string qA = makeSeq(50, 201), qB = makeSeq(40, 202), qR = makeSeq(30, 203, "AGCU");
  std::string uA = makeA3m(qA, 250, 210, false, false, true);
  std::string uB = makeA3m(qB, 180, 211, false, false, true);
  std::string uR = makeA3m(qR, 90, 212, false, true, true);
  std::string pA = makeA3m(qA, 150, 220, true, false, true);
  std::string pB = makeA3m(qB, 150, 221, true, false, true);

  std::string mergedU = lf::mergeRowAlignedChainA3ms({uA, uB, uR}, true);
  std::string mergedP = lf::mergeRowAlignedChainA3ms({pA, pB, ">q\n" + qR + "\n"}, true);
  {
    Hasher h; h.str(mergedU); h.str(mergedP);
    fp << "mergeRowAligned " << std::hex << h.h << std::dec << "\n";
  }
  {
    std::string bySp;
    std::vector<std::vector<int>> picked;
    bool ok = lf::pairA3msBySpecies({pA, pB}, false, {true, true}, bySp, &picked);
    assert(ok);
    Hasher h; h.str(bySp); h.vec2(picked);
    fp << "pairA3msBySpecies " << std::hex << h.h << std::dec << "\n";
  }

  // 3. capMainMsa, pairedIntoUnpaired (dedupe 0/1/2), dedupeUnpairedAgainstPaired, af3MsaFromA3m (all modes)
  std::vector<int> chainOfCol;
  std::vector<std::string> colKinds;
  for (int i = 0; i < 50; ++i) { chainOfCol.push_back(0); colKinds.push_back("protein"); }
  for (int i = 0; i < 40; ++i) { chainOfCol.push_back(1); colKinds.push_back("protein"); }
  for (int i = 0; i < 30; ++i) { chainOfCol.push_back(2); colKinds.push_back("rna"); }

  {
    lf::A3m pu = lf::parseA3m(mergedU, true);
    lf::A3m pp = lf::parseA3m(mergedP, true);
    Hasher h;
    h.a3m(lf::capMainMsa(pu, 100, &chainOfCol, &colKinds));
    h.a3m(lf::capMainMsa(pu, 10000, &chainOfCol, &colKinds));  // no truncation
    for (int d = 0; d <= 2; ++d) h.a3m(lf::pairedIntoUnpaired(&pu, &pp, &chainOfCol, &colKinds, d));
    fp << "cap_and_pairedInto " << std::hex << h.h << std::dec << "\n";
  }

  lf::Alignment al;
  al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true;
  al.paired = mergedP; al.unpaired = mergedU;
  std::string expQ = qA + qB + qR;

  auto runAf3Mode = [&](const char* name, int mainCap, bool pxUnp, bool rf3Prof, bool if2Prof, int pairing) {
    lf::MsaRows rows = lf::af3MsaFromA3m(al, &colKinds, mainCap, &chainOfCol, pxUnp, rf3Prof, if2Prof, pairing, &expQ);
    Hasher h; h.msaRows(rows);
    fp << name << " " << std::hex << h.h << std::dec << "\n";
    return rows;
  };
  lf::MsaRows af3Rows = runAf3Mode("af3Msa_af3", 0, false, false, false, 1);
  runAf3Mode("af3Msa_openbind", 120, false, false, false, 1);
  runAf3Mode("af3Msa_protenix", 0, true, false, false, 1);
  runAf3Mode("af3Msa_rf3", 0, false, true, false, 1);
  runAf3Mode("af3Msa_if2", 0, false, false, true, 1);
  runAf3Mode("af3Msa_nopair", 0, false, false, false, 0);

  // 4. featuriseProtein with profileMsa, without profileMsa, and profileOverAllRows=true
  lf::FeaturiseOptions opt;
  opt.chainKinds = {"protein", "protein", "rna"};
  opt.msaCoversNucleic = true;
  opt.msa = af3Rows.msa; opt.deletionMatrix = af3Rows.deletionMatrix;
  opt.profileMsa = af3Rows.profileMsa; opt.profileDeletionMatrix = af3Rows.profileDeletionMatrix;
  opt.hasUnpairedFrom = true; opt.unpairedFrom = af3Rows.unpairedFrom;
  lf::Batch baseBatch = lf::featuriseProtein(qA + ":" + qB + ":" + qR, opt);
  {
    Hasher h; h.batchMsa(baseBatch);
    fp << "featurise_withProfile " << std::hex << h.h << std::dec << "\n";
  }
  {
    lf::FeaturiseOptions opt2 = opt;
    opt2.profileMsa.clear(); opt2.profileDeletionMatrix.clear();
    lf::Batch b2 = lf::featuriseProtein(qA + ":" + qB + ":" + qR, opt2);
    Hasher h; h.batchMsa(b2);
    fp << "featurise_noProfile " << std::hex << h.h << std::dec << "\n";
  }
  {
    lf::FeaturiseOptions opt3 = opt;
    opt3.profileOverAllRows = true;
    lf::Batch b3 = lf::featuriseProtein(qA + ":" + qB + ":" + qR, opt3);
    Hasher h; h.batchMsa(b3);
    fp << "featurise_allRows " << std::hex << h.h << std::dec << "\n";
  }

  // 5. applyProtenixMsa (protein + protein + RNA + non-'>' fallback test)
  {
    lf::Batch b = baseBatch;
    bool applied = lf::applyProtenixMsa(b, {{qA, "protein", pA, uA}, {qB, "protein", pB, uB}, {qR, "rna", "", uR}});
    assert(applied);
    Hasher h; h.batchMsa(b);
    fp << "protenixMsa " << std::hex << h.h << std::dec << "\n";
  }
  {
    // Edge case: unpaired starts with continuation line (no leading '>')
    lf::Batch b = baseBatch;
    std::string weirdU = "AAA\n" + uA;
    bool applied = lf::applyProtenixMsa(b, {{qA, "protein", pA, weirdU}, {qB, "protein", pB, uB}, {qR, "rna", "", uR}});
    assert(applied);
    Hasher h; h.batchMsa(b);
    fp << "protenixMsa_weirdU " << std::hex << h.h << std::dec << "\n";
  }

  // 6. boltzChainMsa + applyBoltzMsa (Boltz-2 and IF2)
  {
    auto bmA = lf::boltzChainMsa(pA, uA, 8192);
    auto bmB = lf::boltzChainMsa(pB, uB, 8192);
    lf::Batch b1 = baseBatch;
    assert(lf::applyBoltzMsa(b1, {bmA, bmB, {}}, false));
    Hasher h1; h1.batchMsa(b1);
    fp << "boltzMsa " << std::hex << h1.h << std::dec << "\n";

    lf::Batch b2 = baseBatch;
    assert(lf::applyBoltzMsa(b2, {bmA, bmB, {}}, true));
    Hasher h2; h2.batchMsa(b2);
    fp << "if2Msa " << std::hex << h2.h << std::dec << "\n";
  }

  // 7. chaiSplitMerged + chaiServerTable + applyChaiMsa
  {
    auto split = lf::chaiSplitMerged(mergedU, {50, 40, 30}, {1, 2, 3}, false);
    Hasher hs; for (const auto& s : split) hs.str(s);
    fp << "chaiSplit " << std::hex << hs.h << std::dec << "\n";

    auto tA = lf::chaiServerTable(pA, uA);
    auto tB = lf::chaiServerTable(pB, uB);
    lf::Batch b = baseBatch;
    assert(lf::applyChaiMsa(b, {{qA, "protein"}, {qB, "protein"}, {qR, "rna"}}, {tA, tB, {}}, true));
    Hasher h; h.batchMsa(b);
    fp << "chaiMsa " << std::hex << h.h << std::dec << "\n";
  }

  // 8. applyRf3Msa (protein + protein + RNA)
  {
    lf::Batch b = baseBatch;
    assert(lf::applyRf3Msa(b, {qA, qB, qR}, {"protein", "protein", "rna"}, {pA, pB, ""}, {uA, uB, uR}, {"", "", ""}));
    Hasher h; h.batchMsa(b);
    fp << "rf3Msa " << std::hex << h.h << std::dec << "\n";
  }
}

void runBench(const char* label, int resPerChain, int uDepth, int pDepth) {
  std::string qA = makeSeq(resPerChain, 11), qB = makeSeq(resPerChain, 22);
  std::string uA = makeA3m(qA, uDepth, 33, false, false, false);
  std::string uB = makeA3m(qB, uDepth, 44, false, false, false);
  std::string pA = makeA3m(qA, pDepth, 55, true, false, false);
  std::string pB = makeA3m(qB, pDepth, 66, true, false, false);
  int L = 2 * resPerChain;
  std::vector<int> chainOfCol((size_t)L);
  for (int i = 0; i < L; ++i) chainOfCol[i] = i < resPerChain ? 0 : 1;
  std::vector<std::string> colKinds((size_t)L, "protein");

  printf("\n=== BENCH %s (%d+ %d res = %d, u=%d, p=%d) ===\n", label, resPerChain, resPerChain, L, uDepth, pDepth);

  auto t0 = Clock::now();
  lf::A3m pa = lf::parseA3m(uA);
  double tParse = msSince(t0);
  Hasher hp; hp.a3m(pa);

  t0 = Clock::now();
  std::string mU = lf::mergeRowAlignedChainA3ms({uA, uB});
  std::string mP = lf::mergeRowAlignedChainA3ms({pA, pB});
  double tMerge = msSince(t0);
  Hasher hm; hm.str(mU); hm.str(mP);

  t0 = Clock::now();
  std::string spOut;
  lf::pairA3msBySpecies({pA, pB}, false, {true, true}, spOut);
  double tPair = msSince(t0);
  Hasher hsp; hsp.str(spOut);

  lf::Alignment al;
  al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true;
  al.paired = mP; al.unpaired = mU;

  t0 = Clock::now();
  lf::MsaRows af3R = lf::af3MsaFromA3m(al, &colKinds, 0, &chainOfCol, false, false, false, 1);
  double tAf3 = msSince(t0);
  Hasher haf3; haf3.msaRows(af3R);

  lf::FeaturiseOptions opt;
  opt.msa = af3R.msa; opt.deletionMatrix = af3R.deletionMatrix;
  opt.profileMsa = af3R.profileMsa; opt.profileDeletionMatrix = af3R.profileDeletionMatrix;
  opt.hasUnpairedFrom = true; opt.unpairedFrom = af3R.unpairedFrom;
  t0 = Clock::now();
  lf::Batch batch = lf::featuriseProtein(qA + ":" + qB, opt);
  double tFeat = msSince(t0);
  Hasher hfeat; hfeat.batchMsa(batch);

  lf::Batch bPx = batch;
  t0 = Clock::now();
  lf::applyProtenixMsa(bPx, {{qA, "protein", pA, uA}, {qB, "protein", pB, uB}});
  double tPx = msSince(t0);
  Hasher hpx; hpx.batchMsa(bPx);

  lf::Batch bBz = batch;
  t0 = Clock::now();
  auto bmA = lf::boltzChainMsa(pA, uA, 8192);
  auto bmB = lf::boltzChainMsa(pB, uB, 8192);
  lf::applyBoltzMsa(bBz, {bmA, bmB}, false);
  double tBz = msSince(t0);
  Hasher hbz; hbz.batchMsa(bBz);

  lf::Batch bRf = batch;
  t0 = Clock::now();
  lf::applyRf3Msa(bRf, {qA, qB}, {"protein", "protein"}, {pA, pB}, {uA, uB}, {"", ""});
  double tRf = msSince(t0);
  Hasher hrf; hrf.batchMsa(bRf);

  lf::Batch bCh = batch;
  t0 = Clock::now();
  auto tA = lf::chaiServerTable(pA, uA);
  auto tB = lf::chaiServerTable(pB, uB);
  lf::applyChaiMsa(bCh, {{qA, "protein"}, {qB, "protein"}}, {tA, tB}, false);
  double tCh = msSince(t0);
  Hasher hch; hch.batchMsa(bCh);

  printf("%-28s %8.1f ms  hash=%016llx\n", "parseA3m", tParse, (unsigned long long)hp.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "mergeRowAlignedChainA3ms", tMerge, (unsigned long long)hm.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "pairA3msBySpecies", tPair, (unsigned long long)hsp.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "af3MsaFromA3m", tAf3, (unsigned long long)haf3.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "featuriseProtein(MSA)", tFeat, (unsigned long long)hfeat.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "applyProtenixMsa", tPx, (unsigned long long)hpx.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "boltzChainMsa+applyBoltzMsa", tBz, (unsigned long long)hbz.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "applyRf3Msa", tRf, (unsigned long long)hrf.h);
  printf("%-28s %8.1f ms  hash=%016llx\n", "chaiServerTable+applyChaiMsa", tCh, (unsigned long long)hch.h);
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
    runBench("SMALL", 100, 500, 250);
    runBench("MEDIUM", 250, 4000, 2000);
    runBench("LARGE", 400, 12000, 6000);
  }
  printf("msa_perf_parity_test: OK\n");
  return 0;
}
