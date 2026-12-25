// Standalone bit-exact parity, safety, and end-to-end test for:
//   - msa.h: RAII JoinGuard, zero-alloc streaming validateA3mQuery (exact error precedence & embedded NUL),
//            zero-copy rowAlignBySpecies with optional backup, flat contiguous af3MsaFromA3mFlat
//   - featurise.h: FlatMsaRows fused parallel scatter, row-major depthOfChain, L1-tiled parallel profile,
//                  fast dnaGapMsa, L1-tiled parallel hf3Features
//   - entries.h: parallel packMsaCells and zero-copy addBatchConsume
//   - af3_export.h: validateAlignment fast run scan, zero-copy A3M handoffs, parallel multi-chain
//                   boltzChainMsa/chaiServerTable, and full exportAf3 across all 10 families
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/msa_flat_e2e_test.cpp -o /tmp/msa_flat_e2e_test && /tmp/msa_flat_e2e_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "af3_export.h"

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
static void expectThrows(Fn&& fn, const char* substr, const char* label) {
  ++gChecks;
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

static bool entriesEqualBytes(const lf::Entries& a, const lf::Entries& b) {
  if (a.list.size() != b.list.size()) return false;
  for (size_t i = 0; i < a.list.size(); ++i) {
    const auto& x = a.list[i];
    const auto& y = b.list[i];
    if (x.kind != y.kind || x.name != y.name || x.value != y.value || x.size() != y.size()) return false;
    if (x.size() > 0 && std::memcmp(x.data(), y.data(), x.size() * 4) != 0) return false;
  }
  return true;
}

static std::string makeSeq(int L, uint32_t seed, const char* alpha = "ACDEFGHIKLMNPQRSTVWY") {
  const size_t n = std::strlen(alpha);
  std::mt19937 rng(seed);
  std::string s((size_t)L, alpha[0]);
  for (int i = 0; i < L; ++i) s[(size_t)i] = alpha[rng() % n];
  return s;
}

static std::string jsonEsc(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 32);
  for (unsigned char c : s) {
    if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else o.push_back((char)c);
  }
  return o;
}

static void testValidateA3mAndRowAlign() {
  // Valid protein with CRLF, comments, wrapping, >255 insertions, and ambiguity normalization (B->D, Z->E, U->C, J/O->X)
  const std::string validProt =
      "  # comment\r\n >q  \t\r\nBZ\r\nUJOA\r\n"
      ">r1\r\n" + std::string(270, 'a') + "DE\r\nCX-Axyz\r\n";
  lf::validateA3mQuery(validProt, "DECXXA", false);
  lf::validateA3mQuery(validProt, "BZUJOA", false);
  check(true, "valid protein validateA3mQuery");

  // RNA preserves U (anyLetter=true)
  lf::validateA3mQuery(">q\nACGU\n>r1\nA-GU\n", "ACGU", true);
  expectThrows([] { lf::validateA3mQuery(">q\nACGU\n", "ACGC", true); }, "MSA query is not its sequence", "rna_u_not_c");

  // Error parity and Pass-1 whitespace before Pass-2 invalid residue precedence
  expectThrows([] { lf::validateA3mQuery("", "ACDE"); }, "no sequences", "empty");
  expectThrows([] { lf::validateA3mQuery(" # only comment\r\n", "ACDE"); }, "no sequences", "comment_only");
  expectThrows([] { lf::validateA3mQuery("ACDE\n", "ACDE"); }, "before the first FASTA header", "before_hdr");
  expectThrows([] { lf::validateA3mQuery(" > \t\r\nACDE\n", "ACDE"); }, "empty FASTA header", "empty_hdr");
  expectThrows([] { lf::validateA3mQuery(">q\n\n>r\nACDE\n", "ACDE"); }, "is empty", "empty_seq");
  expectThrows([] { lf::validateA3mQuery(">q\nAC-E\n", "ACDE"); }, "ungapped query", "gapped_q");
  expectThrows([] { lf::validateA3mQuery(">q\nACDE\n>r\nACD\n", "ACDE"); }, "aligned length", "short_row");
  expectThrows([] { lf::validateA3mQuery(">q\nAC1E\n>r\nAC DE\n", "ACDE"); }, "contains whitespace", "ws_precedence");
  {
    std::string nul = ">q\nACDE\n>r\nAC";
    nul.push_back('\0');
    nul += "E\n";
    expectThrows([&] { lf::validateA3mQuery(nul, "ACDE"); }, "invalid residue", "embedded_nul");
  }
  {
    std::string nulLong = ">q\n" + std::string(32, 'A') + "\n>r\n" + std::string(18, 'A');
    nulLong.push_back('\0');
    nulLong += std::string(13, 'A') + "\n";
    expectThrows([&] { lf::validateA3mQuery(nulLong, std::string(32, 'A')); }, "invalid residue", "embedded_nul_past_simd");
  }
  expectThrows([] { lf::validateA3mQuery(">q\nACDE\n>r\nACD\x80\n", "ACDE"); }, "invalid residue", "high_byte");

  // rowAlignBySpecies: mixed species + training=true rewrites paired/unpaired and preserves optional backup
  std::vector<std::string> paired{
      ">q\nACDE\n>sp|P1|A_HUMAN\nACDF\n>sp|P2|A_MOUSE\nACDW\n",
      ">q\nFGHI\n>sp|P3|B_MOUSE\nFGHK\n>sp|P4|B_HUMAN\nFGHL\n",
  };
  std::vector<std::string> unpaired{">q\nACDE\n", ">q\nFGHI\n"};
  std::vector<std::string> origP = paired, origU = unpaired, bakP, bakU;
  std::vector<std::vector<int>> picked{{0, 0}, {1, 2}, {2, -1}};
  check(lf::rowAlignBySpecies(picked, false, true, paired, unpaired, &bakP, &bakU), "rowAlignBySpecies should return true");
  check(bakP == origP && bakU == origU, "rowAlignBySpecies backup must preserve original strings");
  check(paired[0].find(">sp|P1|A_HUMAN\nACDF\n") != std::string::npos, "paired[0] must contain picked hit");
  check(paired[1].find(">-\n----\n") != std::string::npos, "paired[1] must pad -1 with gap row");
  check(unpaired[1].find(">sp|P3|B_MOUSE\nFGHK\n") != std::string::npos, "unpaired[1] must receive unmatched paired hit");
}

static void testFlatMsaFeaturiseAndPackParity() {
  const std::string seqA = makeSeq(24, 11);
  const std::string seqB = makeSeq(18, 22);
  const std::string seqRna = makeSeq(10, 33, "AGCU");
  const std::string seqDna = makeSeq(8, 44, "ACGT");
  const std::string fullSeq = seqA + ":" + seqB + ":" + seqRna + ":" + seqDna;
  const std::string queryAll = seqA + seqB + seqRna + seqDna;
  std::vector<std::string> chainKinds{"protein", "protein", "rna", "dna"};
  std::vector<std::string> colKinds;
  std::vector<int> chainOfCol;
  auto pushChain = [&](int ci, size_t n, const std::string& k) {
    for (size_t i = 0; i < n; ++i) { colKinds.push_back(k); chainOfCol.push_back(ci); }
  };
  pushChain(0, seqA.size(), "protein");
  pushChain(1, seqB.size(), "protein");
  pushChain(2, seqRna.size(), "rna");
  pushChain(3, seqDna.size(), "dna");

  std::mt19937 rng(777);
  auto makeBlock = [&](int depth, bool allGapNucleic) {
    std::string txt = ">q\n" + queryAll + "\n";
    for (int r = 1; r < depth; ++r) {
      txt += ">r" + std::to_string(r) + "\n";
      for (size_t c = 0; c < queryAll.size(); ++c) {
        if (r == 1 && c == 0) txt.append(300, 'a');
        else if (r == 2 && c == 3) txt.append(150, 'b');
        else if ((rng() & 15) == 0) txt.push_back('c');
        if (allGapNucleic && colKinds[c] != "protein") txt.push_back('-');
        else if ((rng() & 4) == 0) txt.push_back('-');
        else if (colKinds[c] == "protein") txt.push_back("ACDEFGHIKLMNPQRSTVWY"[rng() % 20]);
        else if (colKinds[c] == "rna") txt.push_back("ACGUN"[rng() % 5]);
        else txt.push_back("ACGTN"[rng() % 5]);
      }
      txt.push_back('\n');
    }
    return txt;
  };
  lf::Alignment al;
  al.present = true; al.blocks = true; al.hasPaired = true; al.hasUnpaired = true; al.hasUnpairedProfile = true;
  al.paired = makeBlock(40, true);
  al.unpaired = makeBlock(120, true);
  al.unpairedProfile = makeBlock(140, false);

  struct Mode { int cap; bool dnaGap; bool hf3; bool protenixUnp; bool dedupeUnp; bool natNonProt; bool keepStruct; };
  const Mode modes[] = {
      {16384, true,  false, false, false, false, false},  // openbind0
      {0,     false, false, false, false, false, false},  // alphafold3
      {0,     false, true,  false, true,  false, true},   // helixfold3 + keepStructural
      {0,     false, false, true,  false, true,  true},   // protenix/opendde fallback + keepStructural
  };
  for (const auto& m : modes) {
    lf::MsaRows legacy = lf::af3MsaFromA3m(al, &colKinds, m.cap, &chainOfCol, m.protenixUnp, false, false, 1, &queryAll, false, m.dedupeUnp);
    lf::FlatMsaRows flat = lf::af3MsaFromA3mFlat(al, &colKinds, m.cap, &chainOfCol, m.protenixUnp, false, false, 1, &queryAll, false, m.dedupeUnp);

    lf::FeaturiseOptions oLeg, oFlat;
    oLeg.chainKinds = oFlat.chainKinds = chainKinds;
    oLeg.msaCoversNucleic = oFlat.msaCoversNucleic = true;
    oLeg.dnaGapMsa = oFlat.dnaGapMsa = m.dnaGap;
    oLeg.hf3Features = oFlat.hf3Features = m.hf3;
    oLeg.nativeNonproteinMsa = oFlat.nativeNonproteinMsa = m.natNonProt;
    oLeg.conformerSeed = oFlat.conformerSeed = 42.0;

    oLeg.msa = std::move(legacy.msa);
    oLeg.deletionMatrix = std::move(legacy.deletionMatrix);
    oLeg.profileMsa = std::move(legacy.profileMsa);
    oLeg.profileDeletionMatrix = std::move(legacy.profileDeletionMatrix);
    oLeg.hasUnpairedFrom = true; oLeg.unpairedFrom = legacy.unpairedFrom;

    oFlat.useFlatMsa = true;
    oFlat.flatMsa = std::move(flat);
    oFlat.hasUnpairedFrom = true; oFlat.unpairedFrom = oFlat.flatMsa.unpairedFrom;

    lf::Batch bLeg = lf::featuriseProtein(fullSeq, oLeg);
    lf::Batch bFlat = lf::featuriseProtein(fullSeq, oFlat);

    lf::Entries eLeg, eFlat;
    lf::addBatch(eLeg, bLeg, true);
    lf::addBatchConsume(eFlat, bFlat, true, m.keepStruct);
    check(entriesEqualBytes(eLeg, eFlat), "FlatMsa + addBatchConsume byte-identical to legacy MsaRows + addBatch");
  }

  // Parallel packMsaCells (>= 512*1024 cells), both with and without msaPairedBits
  for (int withPaired : {0, 1}) {
    lf::Batch b;
    const size_t n = 600000;
    b.msa.resize(n);
    b.deletionMatrix.resize(n);
    b.msaMask.resize(n);
    b.msaPairedBits = withPaired != 0;
    if (b.msaPairedBits) b.msaPaired.resize(n);
    for (size_t k = 0; k < n; ++k) {
      b.msa[k] = (int8_t)((k * 7) % 32);
      b.deletionMatrix[k] = (uint8_t)((k * 13) % 128);
      b.msaMask[k] = (uint8_t)(k % 5 == 0 ? 0 : 1);
      if (b.msaPairedBits) b.msaPaired[k] = (int)(k % 3 == 0);
    }
    const std::vector<int> got = lf::packMsaCells(b);
    check(got.size() == n, "packMsaCells size");
    for (size_t k = 0; k < n; k += 17) {
      const int exp = (b.msa[k] & 0xff) | ((int)b.deletionMatrix[k] << 8) | ((b.msaMask[k] != 0 ? 1 : 0) << 16) |
                      ((b.msaPairedBits && b.msaPaired[k]) ? (1 << 17) : 0);
      check(got[k] == exp, "packMsaCells parallel cell parity");
    }
  }
}

static void testEndToEndAllTenFamilies() {
  const std::string seqA = "ACDEFGHIKLMNPQRSTVWY";
  const std::string seqB = "MKTAYIAKQRQISFVKSHFS";
  const std::string uA = ">q\n" + seqA + "\n>u1\nACDEFGHIKLMNPQRSTVWA\n>u2\nAabCDEFGHIKLMNPQRSTVWY\n";
  const std::string uB = ">q\n" + seqB + "\n>u1\nMKTAYIAKQRQISFVKSHFA\n";
  const std::string pA = ">q\n" + seqA + "\n>sp|P1|A_HUMAN\nACDEFGHIKLMNPQRSTVWF\n";
  const std::string pB = ">q\n" + seqB + "\n>sp|P2|B_HUMAN\nMKTAYIAKQRQISFVKSHFW\n";
  const auto tmpDir = std::filesystem::temp_directory_path();
  const std::string jobPath = (tmpDir / "lf_msa_flat_e2e_job.json").string();
  const std::string hf3Path = (tmpDir / "lf_msa_flat_e2e_hf3.json").string();
  struct Cleanup {
    std::string p1, p2;
    ~Cleanup() { std::remove(p1.c_str()); std::remove(p2.c_str()); }
  } cleanup{jobPath, hf3Path};
  {
    std::ofstream f(jobPath, std::ios::binary);
    f << "{\"name\":\"e2e\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[42],\"sequences\":["
      << "{\"protein\":{\"id\":\"A\",\"sequence\":\"" << seqA << "\",\"unpairedMsa\":\"" << jsonEsc(uA)
      << "\",\"pairedMsa\":\"" << jsonEsc(pA) << "\",\"templates\":[]}},"
      << "{\"protein\":{\"id\":\"B\",\"sequence\":\"" << seqB << "\",\"unpairedMsa\":\"" << jsonEsc(uB)
      << "\",\"pairedMsa\":\"" << jsonEsc(pB) << "\",\"templates\":[]}},"
      << "{\"rna\":{\"id\":\"C\",\"sequence\":\"ACGUAC\"}},"
      << "{\"dna\":{\"id\":\"D\",\"sequence\":\"ACGTAC\"}},"
      << "{\"ligand\":{\"id\":\"E\",\"smiles\":\"OCC(O)CO\"}}"
      << "]}";
  }
  {
    std::ofstream f(hf3Path, std::ios::binary);
    f << "{\"name\":\"hf3\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[42],\"sequences\":["
      << "{\"protein\":{\"id\":\"A\",\"sequence\":\"" << seqA << "\",\"unpairedMsa\":\"" << jsonEsc(uA)
      << "\",\"pairedMsa\":\"" << jsonEsc(pA) << "\",\"templates\":[]}},"
      << "{\"protein\":{\"id\":\"B\",\"sequence\":\"" << seqB << "\",\"unpairedMsa\":\"" << jsonEsc(uB)
      << "\",\"pairedMsa\":\"" << jsonEsc(pB) << "\",\"templates\":[]}},"
      << "{\"rna\":{\"id\":\"C\",\"sequence\":\"ACGUAC\"}},"
      << "{\"dna\":{\"id\":\"D\",\"sequence\":\"ACGTAC\"}}"
      << "]}";
  }
  for (const char* fam : {"openbind0", "alphafold3", "opendde_v2", "mol1", "protenix2",
                          "boltz2", "rosettafold3", "chai1", "intellifold2"}) {
    lf::Af3Export r = lf::exportAf3(lf::Args({"out", "--no-weights", std::string("--family=") + fam, "--job=" + jobPath}));
    check(r.tokens == 58 && !r.entries.list.empty() && !r.pdb.empty(), "exportAf3 non-empty output");
  }
  {
    lf::Af3Export r = lf::exportAf3(lf::Args({"out", "--no-weights", "--family=helixfold3", "--job=" + hf3Path}));
    check(r.tokens == 52 && !r.entries.list.empty() && !r.pdb.empty(), "exportAf3 helixfold3 output");
  }
}

}  // namespace

int main() {
  testValidateA3mAndRowAlign();
  testFlatMsaFeaturiseAndPackParity();
  testEndToEndAllTenFamilies();
  std::printf("msa_flat_e2e_test: OK (%d checks)\n", gChecks);
  return 0;
}
