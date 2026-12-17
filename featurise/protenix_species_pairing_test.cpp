// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/protenix_species_pairing_test.cpp -ldl -o /tmp/protenix_species_pairing_test && /tmp/protenix_species_pairing_test
// Regression for AF3-pipeline raw UniProt pairedMsa handling in the Protenix family (protenix2, mol1, opendde):
// - unequal-depth raw UniProt hit lists (rows mixing species) are paired by species instead of failing
// - unpicked UniProt hits are prepended ahead of existing unpaired rows (msa_pair_as_unpair priority)
// - equal-depth row-aligned ColabFold blocks stay untouched
// - malformed unequal-depth blocks without mixed UniProt species are still refused
#include "af3_export.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>
using namespace lf;

static const Entries::E& field(const Entries& entries, const std::string& name) {
  for (const auto& entry : entries.list) if (entry.name == name) return entry;
  throw std::runtime_error("missing " + name);
}
template <class T>
static std::vector<T> values(const Entries& entries, const std::string& name) {
  const auto& entry = field(entries, name);
  std::vector<T> out(entry.size());
  if (!out.empty()) std::memcpy(out.data(), entry.data(), out.size() * sizeof(T));
  return out;
}
static std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '\n') o += "\\n";
    else if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else o += c;
  }
  return o + "\"";
}
struct ChainSpec { std::string id, seq, unpaired, paired; };
static std::string makeJobJson(const std::vector<ChainSpec>& chains) {
  std::string j = R"({"name":"px-pair-test","dialect":"alphafold3","version":1,"modelSeeds":[1],"sequences":[)";
  for (size_t i = 0; i < chains.size(); ++i) {
    if (i) j += ",";
    j += R"({"protein":{"id":)" + jsonStr(chains[i].id)
      + R"(,"sequence":)" + jsonStr(chains[i].seq)
      + R"(,"unpairedMsa":)" + jsonStr(chains[i].unpaired)
      + R"(,"pairedMsa":)" + jsonStr(chains[i].paired)
      + R"(,"templates":[]}})";
  }
  j += "]}";
  return j;
}

static Af3Export runExport(const char* path, const std::string& family, const std::vector<ChainSpec>& chains) {
  std::ofstream(path) << makeJobJson(chains);
  return exportAf3(Args({"unused-output", "--job=" + std::string(path), "--no-weights", "--family=" + family}));
}

int main() {
  char path[] = "/tmp/px-pair-XXXXXX";
  int fd = mkstemp(path); assert(fd >= 0); close(fd);

  // 1. Raw AF3-pipeline UniProt pairedMsa with unequal depths and mixed species:
  //    Chain A (5 res): HUMAN, MOUSE, DANRE, XENLA (4 hits) + 1 unpaired hit
  //    Chain B (5 res): MOUSE, HUMAN (2 hits, reversed -> mixed=true) + 1 unpaired hit
  const std::string seqA = "ACDEF", seqB = "GHIKL", seqC = "MNPQR";
  const std::string rawPairA =
      ">q\nACDEF\n"
      ">sp|P00001|A_HUMAN\nACDEW\n"
      ">sp|P00002|A_MOUSE\nACDEY\n"
      ">sp|P00003|A_DANRE\nACDEH\n"
      ">sp|P00004|A_XENLA\nACDEK\n";
  const std::string rawPairB =
      ">q\nGHIKL\n"
      ">sp|Q00002|B_MOUSE\nGHIKY\n"
      ">sp|Q00001|B_HUMAN\nGHIKW\n";
  const std::string unpA = ">q\nACDEF\n>bfd1\nACDEM\n";
  const std::string unpB = ">q\nGHIKL\n>bfd2\nGHIKM\n";

  // Pre-paired reference: row-aligned pairedMsa + (raw paired + raw unpaired) in unpairedMsa,
  // matching genuine Protenix/Mol-1 FeatureAssemblyLine (msa_pair_as_unpair=True).
  const std::string refPairA =
      ">q\nACDEF\n"
      ">sp|P00001|A_HUMAN\nACDEW\n"
      ">sp|P00002|A_MOUSE\nACDEY\n";
  const std::string refPairB =
      ">q\nGHIKL\n"
      ">sp|Q00001|B_HUMAN\nGHIKW\n"
      ">sp|Q00002|B_MOUSE\nGHIKY\n";

  for (const char* family : {"protenix2", "mol1", "opendde"}) {
    auto got = runExport(path, family, {{"A", seqA, unpA, rawPairA}, {"B", seqB, unpB, rawPairB}});
    auto ref = runExport(path, family, {
        {"A", seqA, rawPairA + unpA, refPairA},
        {"B", seqB, rawPairB + unpB, refPairB},
    });
    // Exact parity of packed MSA, profile, and deletion_mean with pre-paired Protenix/Mol-1 layout:
    assert(values<int>(got.entries, "batch.msaPacked") == values<int>(ref.entries, "batch.msaPacked"));
    assert(values<float>(got.entries, "batch.profile") == values<float>(ref.entries, "batch.profile"));
    assert(values<float>(got.entries, "batch.deletionMean") == values<float>(ref.entries, "batch.deletionMean"));
    // Verify row order in batch.msaPacked: 3 paired rows (query, HUMAN, MOUSE), then 3 unpaired rows on A
    // (DANRE, XENLA prepended before bfd1) -> 6 rows total x 10 tokens.
    const int nRows = std::stoi(field(got.entries, "batch.sequences").value);
    assert(nRows == 6);
    const auto packed = values<int>(got.entries, "batch.msaPacked");
    auto code = [&](int r, int t) { return packed[(size_t)r * 10 + t] & 0xff; };
    // Row 1 pairs A_HUMAN (W=17) with B_HUMAN (W=17); Row 2 pairs A_MOUSE (Y=18) with B_MOUSE (Y=18).
    assert(code(1, 4) == 17 && code(1, 9) == 17);
    assert(code(2, 4) == 18 && code(2, 9) == 18);
    // Unpaired rows on A keep unpicked UniProt hits (H=8, K=11) before bfd1 (M=12).
    assert(code(3, 4) == 8 && code(4, 4) == 11 && code(5, 4) == 12);
    // Unpaired row 3 on B has bfd2 (M=12).
    assert(code(3, 9) == 12);

    // 2. Equal-depth row-aligned ColabFold block (< 50,000 cap, even with cross-species UniProt headers) stays untouched.
    const std::string eqPairA = ">q\nACDEF\n>sp|P00001|A_HUMAN\nACDEW\n>sp|P00002|A_MOUSE\nACDEY\n";
    const std::string eqPairB = ">q\nGHIKL\n>sp|Q00001|B_HUMAN\nGHIKW\n>sp|Q00003|B_RAT\nGHIKY\n";
    auto cf = runExport(path, family, {{"A", seqA, unpA, eqPairA}, {"B", seqB, unpB, eqPairB}});
    const auto cfPacked = values<int>(cf.entries, "batch.msaPacked");
    // Row 2 remains row-aligned (A_MOUSE paired with B_RAT as given by ColabFold).
    assert((cfPacked[2 * 10 + 4] & 0xff) == 18 && (cfPacked[2 * 10 + 9] & 0xff) == 18);

    // 3. Malformed unequal-depth non-UniProt paired block (mixed == false) is still refused.
    const std::string badPairA = ">q\nACDEF\n>hit1\nACDEW\n>hit2\nACDEY\n>hit3\nACDEH\n";
    const std::string badPairB = ">q\nGHIKL\n>hit1\nGHIKW\n";
    bool refused = false;
    try {
      runExport(path, family, {{"A", seqA, unpA, badPairA}, {"B", seqB, unpB, badPairB}});
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("row-aligned across the chains") != std::string::npos;
    }
    assert(refused);
  }

  // 4. Zero shared species across unequal raw UniProt lists (mixed == true, picked.size() == 1) succeeds cleanly
  //    and retains all unpicked UniProt hits ahead of existing unpaired rows.
  {
    const std::string disjA = ">q\nACDEF\n>sp|P00001|A_HUMAN\nACDEW\n>sp|P00002|A_MOUSE\nACDEY\n";
    const std::string disjB = ">q\nGHIKL\n>sp|Q00005|B_YEAST\nGHIKH\n>sp|Q00006|B_ECOLI\nGHIKK\n>sp|Q00007|B_ARATH\nGHIKN\n";
    auto out = runExport(path, "mol1", {{"A", seqA, unpA, disjA}, {"B", seqB, unpB, disjB}});
    // 1 paired (query) + 4 unpaired max (3 UniProt on B + 1 bfd2) = 5 rows
    assert(std::stoi(field(out.entries, "batch.sequences").value) == 5);
  }

  // 5. Three-chain heteromer where one chain has no UniProt hits (depth 1) and two chains have unequal raw UniProt hits.
  {
    auto out = runExport(path, "mol1", {
        {"A", seqA, unpA, rawPairA},
        {"B", seqB, unpB, rawPairB},
        {"C", seqC, ">q\nMNPQR\n", ""},
    });
    assert(std::stoi(field(out.entries, "batch.sequences").value) == 6);
  }

  std::remove(path);
  std::cout << "protenix_species_pairing_test: all cases passed\n";
}
