// Standalone bit-exact parity and safety test for fast exporters (af3_export.h + esmfold2_export.h):
//   - exportAf3: single-pass JSON parsing, skipping discarded AF3 MSA construction for family-native dialects
//     (boltz2, intellifold2, protenix1, protenix2, rosettafold3, chai1) with exact fallback on query-only
//     alignments, plus openfold3/alphafold3 parity, validateAlignmentQuery error checks, and #164/691b7f8 guards
//   - exportEsmfold2: single-pass JSON parsing, 23x23 contact_bins table, streaming A3M parser, row-major MSA
//     scatter, fused bit-exact profile & deletion_mean (including >255 insertions), and #166 --max-msa guard
//
// Compile & run:
//   c++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG featurise/exporters_perf_parity_test.cpp -o /tmp/exporters_perf_parity_test && /tmp/exporters_perf_parity_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "af3_export.h"
#include "esmfold2_export.h"

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
static void expectThrows(F fn, const char* msg) {
  bool threw = false;
  try { fn(); } catch (const std::exception&) { threw = true; }
  check(threw, msg);
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
}
static uint64_t hashEntries(const lf::Entries& e) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& item : e.list) {
    fnvMix(h, &item.kind, 1);
    fnvMix(h, item.name.data(), item.name.size());
    fnvMix(h, item.value.data(), item.value.size());
    size_t sz = item.size();
    fnvMix(h, &sz, sizeof(sz));
    if (sz) fnvMix(h, item.data(), sz * 4);
  }
  return h;
}
static uint64_t hashAf3(const lf::Af3Export& x) {
  uint64_t h = hashEntries(x.entries);
  fnvMix(h, x.pdb.data(), x.pdb.size());
  fnvMix(h, x.components.data(), x.components.size());
  for (const auto& s : x.said) fnvMix(h, s.data(), s.size());
  for (const auto& c : x.chainIds) fnvMix(h, c.data(), c.size());
  return h;
}
static uint64_t hashEf2(const lf::Esmfold2Export& x) {
  uint64_t h = hashEntries(x.entries);
  fnvMix(h, x.pdb.data(), x.pdb.size());
  fnvMix(h, x.components.data(), x.components.size());
  for (const auto& s : x.said) fnvMix(h, s.data(), s.size());
  for (const auto& c : x.chainIds) fnvMix(h, c.data(), c.size());
  return h;
}

static std::string makeA3m(const std::string& seq, int nrows, bool withSpecies, bool bigIns = false) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
  const int L = (int)seq.size();
  std::string a3m = ">query\n" + seq + "\n";
  for (int r = 1; r < nrows; ++r) {
    if (withSpecies) a3m += ">sp|P" + std::to_string(10000 + r) + "|PROT_SP" + std::to_string(r % 12) + "\n";
    else a3m += ">UniRef100_A" + std::to_string(r) + "\n";
    for (int i = 0; i < L; ++i) {
      if (bigIns && r == 1 && i == 2) a3m.append(270, 'a');
      else if ((r * 31 + i * 17) % 23 == 0) a3m.push_back((char)('a' + ((r + i) % 20)));
      if ((r * 13 + i * 29) % 11 == 0) a3m.push_back('-');
      else a3m.push_back(AA[(r + i * 7 + 3) % 20]);
    }
    a3m.push_back('\n');
  }
  return a3m;
}

static std::string jsonEsc(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 32);
  for (char c : s) {
    if (c == '\n') o += "\\n";
    else if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else o.push_back(c);
  }
  return o;
}

int main() {
  const std::string seqA = "ACDEFGHIKLMNPQRSTVWY";
  const std::string seqB = "MKTAYIAKQRQISFVKSHFS";
  const std::string dnaC = "ACGTAC";
  const std::string uA = makeA3m(seqA, 24, false);
  const std::string uB = makeA3m(seqB, 20, false);
  const std::string pA = makeA3m(seqA, 10, true);
  const std::string pB = makeA3m(seqB, 10, true);

  const std::string jobPath = "tmp_exporters_parity_job.json";
  const std::string qOnlyJobPath = "tmp_exporters_parity_qonly.json";
  const std::string a3mPath = "tmp_exporters_parity.a3m";

  // Multi-chain job with protein heterodimer + DNA + ligand + inline paired/unpaired MSAs + residue numbering
  // (including ligand chain D in residueNumbering, which 691b7f8 passes over rather than refusing).
  {
    std::ofstream f(jobPath, std::ios::binary);
    f << "{\"name\":\"parity\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[42,7],"
      << "\"residueNumbering\":{\"A\":[10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29],\"D\":[1]},"
      << "\"modelResidueNumbering\":{\"A\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]},"
      << "\"sequences\":["
      << "{\"protein\":{\"id\":\"A\",\"sequence\":\"" << seqA << "\",\"unpairedMsa\":\"" << jsonEsc(uA)
      << "\",\"pairedMsa\":\"" << jsonEsc(pA) << "\",\"templates\":[]}},"
      << "{\"protein\":{\"id\":\"B\",\"sequence\":\"" << seqB << "\",\"unpairedMsa\":\"" << jsonEsc(uB)
      << "\",\"pairedMsa\":\"" << jsonEsc(pB) << "\",\"templates\":[]}},"
      << "{\"dna\":{\"id\":\"C\",\"sequence\":\"" << dnaC << "\"}},"
      << "{\"ligand\":{\"id\":\"D\",\"smiles\":\"OCC(O)CO\"}}"
      << "]}";
  }
  // Query-only alignment job (triggers family-native MSA builder returning false -> exact AF3 fallback path).
  {
    std::ofstream f(qOnlyJobPath, std::ios::binary);
    f << "{\"name\":\"qonly\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[11],\"sequences\":["
      << "{\"protein\":{\"id\":\"A\",\"sequence\":\"" << seqA << "\",\"unpairedMsa\":\">query\\n" << seqA
      << "\\n\",\"pairedMsa\":\"\",\"templates\":[]}}"
      << "]}";
  }
  // Monomer A3M with >255 insertions + dots + NUL terminator for ESMFold2 & --a3m AF3 tests.
  {
    std::string a3m = makeA3m(seqA, 32, false, true);
    a3m.push_back('\0');
    std::ofstream f(a3mPath, std::ios::binary);
    f.write(a3m.data(), (std::streamsize)a3m.size());
  }

  // 1. exportAf3 parity across all family-native dialects + alphafold3/openfold3 + query-only fallback + --a3m path
  const char* fams[] = {"boltz2", "intellifold2", "protenix1", "protenix2", "rosettafold3", "chai1", "alphafold3", "openfold3"};
  std::vector<uint64_t> af3Hashes;
  for (const char* fam : fams) {
    auto res = lf::exportAf3(lf::Args({"out", "--no-weights", std::string("--family=") + fam, "--job=" + jobPath}));
    af3Hashes.push_back(hashAf3(res));
  }
  // Query-only fallback across boltz2, protenix1, protenix2, rosettafold3, chai1
  std::vector<uint64_t> qOnlyHashes;
  for (const char* fam : {"boltz2", "protenix1", "protenix2", "rosettafold3", "chai1"}) {
    auto res = lf::exportAf3(lf::Args({"out", "--no-weights", std::string("--family=") + fam, "--job=" + qOnlyJobPath}));
    qOnlyHashes.push_back(hashAf3(res));
  }
  // --sequence + --a3m path on boltz2 (exercises validateAlignmentQuery)
  const uint64_t hBoltzA3m = hashAf3(lf::exportAf3(lf::Args({"out", "--no-weights", "--family=boltz2", "--sequence=" + seqA, "--a3m=" + a3mPath})));

  // 2. exportEsmfold2 parity across --sequence+--a3m (with >255 insertions, NUL) and --job JSON
  const uint64_t hEf2A3m = hashEf2(lf::exportEsmfold2(lf::Args({"out", "--sequence=" + seqA, "--a3m=" + a3mPath, "--max-msa=32"})));
  const uint64_t hEf2Job = hashEf2(lf::exportEsmfold2(lf::Args({"out", "--job=" + jobPath, "--max-msa=32"})));

  // 3. Query validation & #164/#166/691b7f8 safety guards
  {
    const std::string badA3m = "tmp_exporters_bad.a3m";
    for (const std::string& bad : std::vector<std::string>{
             "ACDE\n", ">\n" + seqA + "\n", ">q\nAC-EFGHIKLMNPQRSTVWY\n",
             ">q\n" + seqB + "\n", ">q\nACDE FGHIKLMNPQRSTVWY\n", ">q\nACDE1GHIKLMNPQRSTVWY\n"}) {
      { std::ofstream f(badA3m, std::ios::binary); f << bad; }
      expectThrows([&] {
        (void)lf::exportAf3(lf::Args({"out", "--no-weights", "--family=boltz2", "--sequence=" + seqA, "--a3m=" + badA3m}));
      }, "exportAf3 boltz2 must reject malformed --a3m query");
    }
    std::remove(badA3m.c_str());

    // #164/#166 guards
    for (const char* badMsa : {"Infinity", "1e20", "999999999999", "NaN", "0", "-5", "2.5"}) {
      expectThrows([&] {
        (void)lf::exportEsmfold2(lf::Args({"out", "--sequence=ACDE", std::string("--max-msa=") + badMsa}));
      }, "exportEsmfold2 must reject invalid --max-msa");
      expectThrows([&] {
        (void)lf::exportAf3(lf::Args({"out", "--no-weights", "--family=boltz2", "--sequence=ACDE", std::string("--max-msa=") + badMsa}));
      }, "exportAf3 must reject invalid --max-msa");
    }
    expectThrows([&] {
      (void)lf::exportAf3(lf::Args({"out", "--no-weights", "--family=boltz2", "--sequence=ACDE", "--seed=NaN"}));
    }, "exportAf3 must reject non-finite --seed");

    // 691b7f8 guard: unknown chain ID in residueNumbering still rejected
    const std::string badChainJob = "tmp_exporters_bad_chain.json";
    {
      std::ofstream f(badChainJob, std::ios::binary);
      f << "{\"name\":\"bad\",\"dialect\":\"alphafold3\",\"version\":1,"
        << "\"residueNumbering\":{\"Z\":[1,2,3,4]},"
        << "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"ACDE\"}}]}";
    }
    expectThrows([&] {
      (void)lf::exportAf3(lf::Args({"out", "--no-weights", "--family=boltz2", "--job=" + badChainJob}));
    }, "exportAf3 must reject unknown chain in residueNumbering");
    std::remove(badChainJob.c_str());
  }

  std::remove(jobPath.c_str());
  std::remove(qOnlyJobPath.c_str());
  std::remove(a3mPath.c_str());

  const uint64_t wantAf3[8] = {
      0x39cc61475b8ef69fULL,  // boltz2
      0x59d45a71b47859a8ULL,  // intellifold2
      0x8caed8ceb2b2e3fdULL,  // protenix1
      0x8caed8ceb2b2e3fdULL,  // protenix2
      0x4606c0d7107a501bULL,  // rosettafold3
      0xefe7c57b19ac836bULL,  // chai1
      0x62ea807b3a047f0eULL,  // alphafold3
      0xd6f8aa2d97ef0ceeULL,  // openfold3
  };
  for (int i = 0; i < 8; ++i) check(af3Hashes[i] == wantAf3[i], "exportAf3 job hash matches unmodified 15afe5d5 baseline");
  const uint64_t wantQOnly[5] = {
      0x9a17cfdd9cac305aULL,  // boltz2 query-only fallback
      0x434c423d42864720ULL,  // protenix1 query-only fallback
      0x434c423d42864720ULL,  // protenix2 query-only fallback
      0x5a05ec043621492aULL,  // rosettafold3 query-only fallback
      0xef1b8a81bf36267eULL,  // chai1 query-only fallback
  };
  for (int i = 0; i < 5; ++i) check(qOnlyHashes[i] == wantQOnly[i], "exportAf3 query-only fallback hash matches 15afe5d5");
  check(hBoltzA3m == 0x35a890b8935f9fceULL, "exportAf3 boltz2 --a3m hash matches 15afe5d5");
  check(hEf2A3m == 0x6c1a12cb0bcac328ULL, "exportEsmfold2 --a3m hash matches 15afe5d5");
  check(hEf2Job == 0xc73944b81e132427ULL, "exportEsmfold2 --job hash matches 15afe5d5");
  printf("PASS: exporters_perf_parity_test (16/16 bit-exact vs 15afe5d5)\n");
  return 0;
}
