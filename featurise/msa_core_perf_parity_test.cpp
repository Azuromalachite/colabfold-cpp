// Standalone parity & benchmark suite for featurise/msa.h core MSA paths
// (parseA3m, mergeRowAlignedChainA3ms, pairA3msBySpecies, af3MsaFromA3m).
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/msa.h"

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
    if (!s.empty()) bytes(s.data(), s.size());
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
};

template <class Fn>
void expectThrows(Fn&& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(substr) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: expected '%s', got '%s'\n", label, substr, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: did not throw\n", label);
  std::exit(1);
}

std::string makeSeq(int L, uint32_t seed, const char* alphabet = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alphabet);
  std::mt19937 rng(seed);
  std::string s((size_t)L, alphabet[0]);
  for (int i = 0; i < L; ++i) s[(size_t)i] = alphabet[rng() % n];
  return s;
}

std::string makeA3m(const std::string& query, int depth, uint32_t seed,
                    bool uniprot = false, const char* alpha = "ACDEFGHIKLMNPQRSTVWY-",
                    bool withIns = true, bool withNoise = false) {
  const size_t nAlpha = std::strlen(alpha);
  std::mt19937 rng(seed);
  std::string out;
  out.reserve((size_t)depth * (query.size() + 48));
  if (withNoise) out += "  # preamble comment\r\n\t\v\f\r\n";
  out += (withNoise ? " >query\t\r\n" : ">query\n") + query + (withNoise ? "\r\n" : "\n");
  const int L = (int)query.size();
  for (int r = 1; r < depth; ++r) {
    if (uniprot) {
      int sp = r % std::max(5, depth / 3);
      if (r % 17 == 0) out += ">tr|Q" + std::to_string(10000 + r) + "|GENE_SP" + std::to_string(sp) + "/1-99 desc\n";
      else if (r % 23 == 0) out += ">sp|P" + std::to_string(10000 + r) + "-2|ISO_SP" + std::to_string(sp) + "\n";
      else out += ">sp|P" + std::to_string(10000 + r) + "|PROT_SP" + std::to_string(sp) + "\n";
    } else {
      out += (r % 3 == 0 ? ">UniRef100_A" : ">BFD_B") + std::to_string(r) + "\n";
    }
    std::string row;
    row.reserve((size_t)L + 24);
    if (r % 19 == 0) {
      row.assign((size_t)L, '-');
    } else if (r > 5 && r % 7 == 0) {
      row = query;
      row[(size_t)(r % L)] = '-';
      if (withIns) row.insert(row.begin() + 1, 'a');
    } else {
      for (int c = 0; c < L; ++c) {
        if (withIns && (rng() & 31) == 0) { row += 'a'; row += 'c'; }
        if ((rng() & 3) == 0) row += alpha[rng() % nAlpha];
        else row += query[(size_t)c];
      }
      if (withNoise && (r % 5 == 0)) row += "xyz";
    }
    out += row + (withNoise ? "\r\n" : "\n");
  }
  return out;
}

void testEdgeCases() {
  // Parser exception diagnostics & order
  expectThrows([] { lf::parseA3m(""); }, "no sequences", "empty");
  expectThrows([] { lf::parseA3m("  # only comment\r\n\t\v\f\n"); }, "no sequences", "comments_only");
  expectThrows([] { lf::parseA3m("ACDE\n"); }, "before the first FASTA header", "before_header");
  expectThrows([] { lf::parseA3m(" > \t\nACDE\n"); }, "empty FASTA header", "empty_header");
  expectThrows([] { lf::parseA3m(">q\nAC DE\n"); }, "contains whitespace", "ws_space");
  expectThrows([] { lf::parseA3m(">q\nAC\tDE\n"); }, "contains whitespace", "ws_tab");
  expectThrows([] { lf::parseA3m(">q\nAC\vDE\n"); }, "contains whitespace", "ws_vtab");
  expectThrows([] { lf::parseA3m(">q\nAC\fDE\n"); }, "contains whitespace", "ws_ff");
  expectThrows([] { lf::parseA3m(">q\nAC\rDE\n"); }, "contains whitespace", "ws_cr_mid");
  expectThrows([] { lf::parseA3m(">q\n\n>s\nACDE\n"); }, "is empty", "empty_seq");
  expectThrows([] { lf::parseA3m(">q\nabcde\n"); }, "ungapped query", "lower_only_query");
  expectThrows([] { lf::parseA3m(">q\nAC-E\n"); }, "ungapped query", "gapped_query");
  expectThrows([] { lf::parseA3m(">q\nACDE\n>s\nACD\n"); }, "aligned length", "short_row");
  expectThrows([] { lf::parseA3m(">q\nACDE\n>s\nACDE\x80\n"); }, "invalid residue", "high_byte");
  {
    std::string nul = ">q\nACDE\n>s\nAC";
    nul.push_back('\0');
    nul += "E\n";
    expectThrows([&] { lf::parseA3m(nul); }, "invalid residue", "embedded_nul");
  }
  // Pass-1 whitespace error must precede Pass-2 invalid residue error
  expectThrows([] { lf::parseA3m(">q\nAC1E\n>s\nAC DE\n"); }, "contains whitespace", "err_order");
  expectThrows([] { lf::mergeRowAlignedChainA3ms({}); }, "at least one chain A3M", "merge_empty");

  // Multi-line wrapped sequence with insertions crossing line break & ambiguous chars
  {
    std::string txt = "  # lead\r\n >q  \t\r\nAC\r\nDE\r\n>h1\r\nBZUJOab\r\n";
    txt = "  # lead\r\n >q  \t\r\nAC\r\nDE\r\n>h1\r\nBZab\r\nUJ\r\n";
    lf::A3m p = lf::parseA3m(txt, false);
    assert(p.depth == 2 && p.length == 4);
    assert(p.descriptions[0] == "q" && p.descriptions[1] == "h1");
    assert(p.raw[1] == "DEabCX");
    assert(p.sequences[1] == "DECX");
    assert((p.deletions[1] == std::vector<int>{0, 0, 2, 0}));

    lf::A3m pAny = lf::parseA3m(txt, true);
    assert(pAny.raw[1] == "BZabUJ");
    assert(pAny.sequences[1] == "BZUJ");
  }

  // >127, >255, and >1000 insertions: clipping in msa vs exact counts in profileDeletionMatrix
  {
    std::string ins150(150, 'a');
    std::string ins300(300, 'b');
    std::string ins1200(1200, 'c');
    std::string txt = ">q\nACDEF\n>h1\n" + ins150 + "A" + ins300 + "W" + ins1200 + "DEFxyz\n";
    lf::Alignment al;
    al.present = true; al.blocks = false; al.single = txt;
    lf::MsaRows r = lf::af3MsaFromA3m(al, nullptr, 0, nullptr, false, false, false, 0);
    assert(r.msa.size() == 2 && r.profileMsa.size() == 2);
    assert(r.deletionMatrix[1][0] == 127);
    assert(r.deletionMatrix[1][1] == 127);
    assert(r.deletionMatrix[1][2] == 127);
    assert(r.deletionMatrix[1][3] == 0);
    assert(r.profileDeletionMatrix[1][0] == 150.0f);
    assert(r.profileDeletionMatrix[1][1] == 300.0f);
    assert(r.profileDeletionMatrix[1][2] == 1200.0f);
    assert(r.profileDeletionMatrix[1][3] == 0.0f);

    // OpenBind-0 Branch A clips deletionMatrix at 255 while keeping profile unclipped
    lf::Alignment alB;
    alB.present = true; alB.blocks = true; alB.hasPaired = true; alB.hasUnpaired = true;
    alB.paired = txt; alB.unpaired = txt;
    std::vector<int> ch{0, 0, 0, 0, 0};
    lf::MsaRows rb = lf::af3MsaFromA3m(alB, nullptr, 10, &ch, false, false, false, 1);
    assert(rb.deletionMatrix[1][0] == 150);
    assert(rb.deletionMatrix[1][1] == 255);
    assert(rb.deletionMatrix[1][2] == 255);
    assert(rb.profileDeletionMatrix[1][0] == 150.0f);
    assert(rb.profileDeletionMatrix[1][1] == 300.0f);
    assert(rb.profileDeletionMatrix[1][2] == 1200.0f);
  }

  // Trailing insertions trimmed before next chain and kept on final chain
  {
    std::string m = lf::mergeRowAlignedChainA3ms({">q\nAC\n>h1\nAVde\n", ">q\nFG\n>h2\nghFHij\n"});
    lf::A3m pm = lf::parseA3m(m);
    assert(pm.raw[1] == "AVghFHij");
    assert((pm.deletions[1] == std::vector<int>{0, 0, 2, 0}));
  }

  // pairA3msBySpecies: query excluded, no-species returns false, lowercase-only skipped in out
  {
    std::string out;
    std::vector<std::vector<int>> picked;
    assert(!lf::pairA3msBySpecies({">sp|P1|A_HUMAN\nAC\n", ">sp|P2|B_HUMAN\nFG\n"}, false, {true, true}, out, &picked));
    assert(lf::pairA3msBySpecies({">q\nAC\n>sp|P1|A_HUMAN\n--\n>sp|P2|A_MOUSE\nAV\n",
                                  ">q\nFG\n>sp|P3|B_HUMAN\n--\n>sp|P4|B_MOUSE\nFH\n"},
                                 false, {true, true}, out, &picked));
    lf::A3m pp = lf::parseA3m(out);
    assert(pp.depth == 2 && pp.raw[1] == "AVFH");
    assert(picked.size() == 3);
  }

  // Mixed protein/RNA/DNA/ligand/unknown columnKinds + expectedQuery + mainMsaCap 0/1/2/large
  {
    std::string q = "ACGTTACG";
    std::vector<std::string> kinds{"protein", "protein", "rna", "rna", "dna", "dna", "ligand", "unknown"};
    std::vector<int> ch{0, 0, 1, 1, 2, 2, 3, 4};
    std::string u = ">q\n" + q + "\n>h1\n" + "ACGUACGT" + "\n>h2\n" + "XXNNAANN" + "\n>h3\n" + "ACGUACGT" + "\n";
    std::string p = ">q\n" + q + "\n>h1\n" + "AC--AC--" + "\n>h2\n" + "--GU--GT" + "\n";
    lf::Alignment al;
    al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true;
    al.paired = p; al.unpaired = u;
    for (int cap : {0, 1, 2, 100}) {
      for (bool keepRep : {false, true}) {
        for (int pairing : {-1, 0, 1}) {
          for (bool dedupeUnp : {false, true}) {
            lf::MsaRows r = lf::af3MsaFromA3m(al, &kinds, cap, &ch, false, false, false, pairing, &q, keepRep, dedupeUnp);
            assert(r.hasProfile);
            assert(r.profileMsa.size() == r.profileDeletionMatrix.size());
            assert(r.msa.size() == r.deletionMatrix.size());
          }
        }
      }
    }
  }

  // HelixFold3 dedupeUnpaired=true: protein chains deduplicated ignoring insertions, RNA/DNA kept, paired block as given
  {
    std::string q = "ACGUAC";
    std::vector<std::string> kinds{"protein", "protein", "rna", "rna", "dna", "dna"};
    std::vector<int> ch{0, 0, 1, 1, 2, 2};
    // h1 repeats query on protein chain 0 (with insertion 'xyz') but differs on RNA chain 1.
    // h2 matches h1 on protein chain 0 (different insertion) and repeats RNA/DNA.
    std::string u = ">q\n" + q + "\n"
                    ">h1\nAxyzC" "GG" "AC\n"
                    ">h2\nAqC" "GG" "AC\n"
                    ">h3\nAW" "AA" "AT\n"
                    ">h4\nAW" "AA" "AT\n";
    std::string p = ">q\n" + q + "\n>p1\nAV" "GA" "AC\n";
    std::string prof = ">q\n" + q + "\n"
                       ">pr1\nAK" "CC" "TT\n"
                       ">pr2\nAabK" "CC" "TT\n";
    lf::Alignment al;
    al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true; al.hasUnpairedProfile = true;
    al.paired = p; al.unpaired = u; al.unpairedProfile = prof;
    lf::MsaRows rFalse = lf::af3MsaFromA3m(al, &kinds, 0, &ch, false, false, false, -1, &q, false, false);
    lf::MsaRows rTrue = lf::af3MsaFromA3m(al, &kinds, 0, &ch, false, false, false, -1, &q, false, true);
    // Protein chain 0 deduplicates h1/h2 (equal to q) and h4 (equal to h3) -> 2 protein rows; RNA/DNA keep all 5 rows.
    assert(rFalse.unpairedFrom == 3 && rTrue.unpairedFrom == 3);
    assert(rTrue.msa.size() == rFalse.msa.size());
    assert(rTrue.msa[0] == rFalse.msa[0] && rTrue.msa[1] == rFalse.msa[1]);
    // Unpaired row 1 in rTrue gets protein row h3 ('AW') shifted up beside RNA/DNA row h1 ('GG','AC').
    assert(rTrue.msa[2][0] == lf::af3MsaCode('A') && rTrue.msa[2][1] == lf::af3MsaCode('W'));
    assert(rTrue.msa[2][2] == lf::nucleicMsaCode("rna", 'G') && rTrue.msa[2][3] == lf::nucleicMsaCode("rna", 'G'));
    assert(rTrue.msa[3][1] == 21);  // protein chain 0 padded with gap after h3
    assert(rTrue.profileMsa.size() == 3);
    assert(rTrue.profileMsa[1][1] == lf::af3MsaCode('K'));
    assert(rTrue.profileMsa[2][1] == 21);  // padded gap after pr2 was deduped on protein chain 0
    assert(rTrue.profileDeletionMatrix[1][1] == 0.0f);
  }
}

void runBenchCase(const char* label, const std::vector<int>& chainLens,
                  const std::vector<std::string>& chainKindList, int uDepth, int pDepth, bool withIns) {
  std::vector<std::string> qs, uTexts, pTexts, colKinds;
  std::vector<int> chainOfCol;
  int totalL = 0;
  for (size_t c = 0; c < chainLens.size(); ++c) {
    const char* qAlpha = chainKindList[c] == "rna" ? "AGCU" : chainKindList[c] == "dna" ? "ACGT" : "ACDEFGHIKLMNPQRSTVWY";
    const char* mAlpha = chainKindList[c] == "rna" ? "AGCU-" : chainKindList[c] == "dna" ? "ACGT-" : "ACDEFGHIKLMNPQRSTVWY-";
    std::string q = makeSeq(chainLens[c], (uint32_t)(100 + c * 17), qAlpha);
    qs.push_back(q);
    uTexts.push_back(makeA3m(q, uDepth, (uint32_t)(200 + c * 31), false, mAlpha, withIns, false));
    pTexts.push_back(makeA3m(q, pDepth, (uint32_t)(300 + c * 41), true, mAlpha, withIns, false));
    for (int i = 0; i < chainLens[c]; ++i) {
      chainOfCol.push_back((int)c);
      colKinds.push_back(chainKindList[c]);
    }
    totalL += chainLens[c];
  }
  const bool anyLetter = std::any_of(chainKindList.begin(), chainKindList.end(),
                                     [](const std::string& k) { return k != "protein"; });
  auto t0 = Clock::now();
  std::string mU = lf::mergeRowAlignedChainA3ms(uTexts, anyLetter);
  double tMergeU = msSince(t0);
  t0 = Clock::now();
  std::string mP = lf::mergeRowAlignedChainA3ms(pTexts, anyLetter);
  double tMergeP = msSince(t0);

  lf::Alignment al;
  al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true;
  al.paired = mP; al.unpaired = mU;
  t0 = Clock::now();
  lf::MsaRows rows = lf::af3MsaFromA3m(al, &colKinds, 0, &chainOfCol, false, false, false, 1);
  double tAf3 = msSince(t0);

  std::string spOut;
  t0 = Clock::now();
  lf::pairA3msBySpecies(pTexts, anyLetter, {}, spOut);
  double tPair = msSince(t0);

  Hasher h;
  h.str(mU); h.str(mP); h.str(spOut); h.msaRows(rows);
  std::printf("%-12s L=%4d u=%5d p=%4d ins=%d  merge=%6.1f ms  pair=%5.1f ms  af3=%6.1f ms  hash=%016llx\n",
              label, totalL, uDepth, pDepth, withIns ? 1 : 0,
              tMergeU + tMergeP, tPair, tAf3, (unsigned long long)h.h);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") bench = true;
  }
  testEdgeCases();
  if (bench) {
    runBenchCase("SMALL",       {100, 100},           {"protein", "protein"},                     500,   250,  true);
    runBenchCase("MEDIUM",      {250, 250},           {"protein", "protein"},                     4000,  2000, true);
    runBenchCase("LARGE",       {400, 400},           {"protein", "protein"},                     12000, 6000, true);
    runBenchCase("NO-INS",      {400, 400},           {"protein", "protein"},                     12000, 6000, false);
    runBenchCase("DNA-RNA",     {400, 400},           {"rna", "dna"},                             12000, 6000, true);
    runBenchCase("MULTI-CHAIN", {300, 250, 200, 150}, {"protein", "protein", "rna", "dna"},       12000, 6000, true);
    runBenchCase("DEEP-MSA",    {600, 600},           {"protein", "protein"},                     18000, 8500, true);
  }
  std::printf("msa_core_perf_parity_test: OK\n");
  return 0;
}
