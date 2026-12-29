// Standalone bit-exact parity, edge-case, collision-resistance, and benchmark test for
// featurise/esmfold2_export.h (shared unique MSA parse cache + L1-tiled per-unique-MSA
// profile/deletionMean + parallel row/del scatter).
//
// Compile & run:
//   g++ -O2 -ffp-contract=off -std=c++17 -D_USE_MATH_DEFINES -pthread -I. -Ifeaturise featurise/esmfold2_homomer_perf_parity_test.cpp -o /tmp/ef2_hom_test && /tmp/ef2_hom_test
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/esmfold2_export.h"

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

uint64_t hashEf2(const lf::Esmfold2Export& x) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& item : x.entries.list) {
    fnvMix(h, &item.kind, 1);
    fnvMix(h, item.name.data(), item.name.size());
    fnvMix(h, item.value.data(), item.value.size());
    size_t sz = item.size();
    fnvMix(h, &sz, sizeof(sz));
    if (sz) fnvMix(h, item.data(), sz * 4);
  }
  fnvMix(h, x.pdb.data(), x.pdb.size());
  fnvMix(h, x.components.data(), x.components.size());
  for (const auto& s : x.said) fnvMix(h, s.data(), s.size());
  for (const auto& c : x.chainIds) fnvMix(h, c.data(), c.size());
  return h;
}

std::string makeSeq(size_t L, uint32_t seed) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV";
  std::string s(L, 'A');
  uint32_t x = seed ? seed : 1u;
  for (size_t i = 0; i < L; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s[i] = AA[x % 20];
  }
  return s;
}

std::string makeA3m(const std::string& q, int rows, uint32_t seed, bool bigIns = false) {
  static const char AA[] = "ARNDCQEGHILKMFPSTWYV-";
  std::string out = ">query\n" + q + "\n";
  uint32_t x = seed ? seed : 7u;
  for (int r = 1; r < rows; ++r) {
    out += ">hit_" + std::to_string(r) + "\n";
    for (size_t i = 0; i < q.size(); ++i) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      if (bigIns && r == 1 && i == 2) out.append(300, 'a');
      else if ((x & 31u) == 0u) out.push_back((char)('a' + (x % 20)));
      out.push_back((x & 7u) == 0u ? AA[x % 21] : q[i]);
    }
    out.push_back('\n');
  }
  return out;
}

std::string jsonEsc(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 32);
  for (char c : s) {
    if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else o.push_back(c);
  }
  return o;
}

void writeText(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  require((bool)f, "writeText failed");
  f << text;
}

void writeMultiCopyJob(const std::string& path, const std::string& seqA, const std::string& uA,
                       const std::string& pA, int copA, const std::string& seqB = "",
                       const std::string& uB = "", const std::string& pB = "", int copB = 0,
                       bool withLigand = false) {
  std::ostringstream f;
  f << "{\"name\":\"ef2test\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[42],\"sequences\":[";
  f << "{\"protein\":{\"id\":[";
  for (int i = 0; i < copA; ++i) {
    if (i) f << ",";
    f << "\"" << (char)('A' + i) << "\"";
  }
  f << "],\"sequence\":\"" << seqA << "\",\"unpairedMsa\":\"" << jsonEsc(uA)
    << "\",\"pairedMsa\":\"" << jsonEsc(pA) << "\",\"templates\":[]}}";
  if (copB > 0) {
    f << ",{\"protein\":{\"id\":[";
    for (int i = 0; i < copB; ++i) {
      if (i) f << ",";
      f << "\"" << (char)('A' + copA + i) << "\"";
    }
    f << "],\"sequence\":\"" << seqB << "\",\"unpairedMsa\":\"" << jsonEsc(uB)
      << "\",\"pairedMsa\":\"" << jsonEsc(pB) << "\",\"templates\":[]}}";
  }
  if (withLigand) {
    f << ",{\"ligand\":{\"id\":\"Z\",\"smiles\":\"OCC(O)CO\"}}";
  }
  f << "]}";
  writeText(path, f.str());
}

void runParityTests(bool dumpHashes) {
  const std::string seqA = makeSeq(72, 101);
  const std::string seqB = makeSeq(48, 202);
  const std::string uA = makeA3m(seqA, 90, 303, true);   // includes >255 insertion for non-LUT path
  const std::string pA = makeA3m(seqA, 25, 404, false);
  const std::string uB = makeA3m(seqB, 40, 505, false);
  const std::string pB = makeA3m(seqB, 15, 606, false);

  const std::string fJob4 = "tmp_ef2_hom4.json";
  const std::string fJobA2B2 = "tmp_ef2_a2b2.json";
  const std::string fA3mA = "tmp_ef2_a.a3m";
  const std::string fA3mA2 = "tmp_ef2_a_copy.a3m";
  const std::string fA3mCol = "tmp_ef2_a_col.a3m";
  writeMultiCopyJob(fJob4, seqA, uA, pA, 4, "", "", "", 0, true);
  writeMultiCopyJob(fJobA2B2, seqA, uA, pA, 2, seqB, uB, pB, 2, true);
  writeText(fA3mA, uA);
  writeText(fA3mA2, uA);

  // Sampled-hash collision fixture: mutate a residue in row 1 (past the 79-byte query row, strictly between head [0..64) and mid [n/2-32..n/2+32)).
  std::string uACol = uA;
  require(uACol.size() > 1000, "collision fixture must exceed 1000 bytes");
  const size_t hit1Header = uACol.find('\n', uACol.find('\n') + 1) + 1;
  size_t pos = uACol.find('\n', hit1Header) + 1;
  while (pos < 220 && (uACol[pos] < 'A' || uACol[pos] > 'Z')) ++pos;
  require(pos < 220, "found row-1 residue to mutate in unsampled gap");
  uACol[pos] = (uACol[pos] == 'A') ? 'W' : 'A';
  writeText(fA3mCol, uACol);

  auto checkCase = [&](const char* name, const std::vector<std::string>& args) {
    auto r = lf::exportEsmfold2(lf::Args(args));
    uint64_t h = hashEf2(r);
    if (dumpHashes) std::printf("HASH %-24s %016llx\n", name, (unsigned long long)h);
    return r;
  };

  checkCase("4mer_job_lig", {"out", "--job=" + fJob4});
  checkCase("4mer_job_maxmsa20", {"out", "--job=" + fJob4, "--max-msa=20"});
  checkCase("a2b2_job_lig", {"out", "--job=" + fJobA2B2});
  checkCase("cli_4mer_samepath", {"out", "--sequence=" + seqA + ":" + seqA + ":" + seqA + ":" + seqA,
                                  "--a3m=" + fA3mA + "," + fA3mA2 + "," + fA3mA + "," + fA3mA2});
  // Twin fallback when fewer --a3m paths than protein chains
  checkCase("cli_twin_fallback", {"out", "--sequence=" + seqA + ":" + seqA + ":" + seqA,
                                  "--a3m=" + fA3mA});
  // Modified residue (atomised token) + twinAsym
  checkCase("cli_modified_homomer", {"out", "--sequence=" + seqA + ":" + seqA,
                                     "--a3m=" + fA3mA + "," + fA3mA,
                                     // (SEP modifies a serine; position 3 of this generated sequence is not
                                     //  one, which the parent-residue check now refuses)
                                     "--modify=SEP@" + std::to_string(seqA.find('S') + 1) + "@0"});
  // Query-only fallback (no MSA supplied)
  checkCase("cli_no_msa", {"out", "--sequence=" + seqA + ":" + seqB});

  // Collision-resistance check: chain 0 has uA, chain 1 has uACol (differing only in unsampled interior).
  auto rCol = checkCase("cli_collision_2mer", {"out", "--sequence=" + seqA + ":" + seqA,
                                               "--a3m=" + fA3mA + "," + fA3mCol});
  auto rSame = checkCase("cli_same_2mer", {"out", "--sequence=" + seqA + ":" + seqA,
                                           "--a3m=" + fA3mA + "," + fA3mA});
  require(hashEf2(rCol) != hashEf2(rSame), "sampled-hash collision must NOT deduplicate distinct A3M texts");

  // Error precedence: second chain has mismatched sequence against reused A3M file -> MUST throw!
  bool threw = false;
  try {
    (void)lf::exportEsmfold2(lf::Args({"out", "--sequence=" + seqA + ":" + seqB,
                                       "--a3m=" + fA3mA + "," + fA3mA}));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "mismatched sequence sharing cached A3M text must still throw");

  std::remove(fJob4.c_str());
  std::remove(fJobA2B2.c_str());
  std::remove(fA3mA.c_str());
  std::remove(fA3mA2.c_str());
  std::remove(fA3mCol.c_str());
}

void runBench() {
  std::string a3mPath;
  for (const char* p : {"../colabfold-cuda/fixtures/5caj-a.a3m",
                        "/home/gheffern/Projects/colabfold-agents/colabfold-cuda/fixtures/5caj-a.a3m"}) {
    std::ifstream f(p);
    if (f) { a3mPath = p; break; }
  }
  std::string u5, seq5;
  if (!a3mPath.empty()) {
    std::ifstream f(a3mPath, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    u5 = ss.str();
    seq5 = lf::a3mQuery(u5);
    std::printf("Bench fixture: %s (L=%zu, bytes=%zu)\n", a3mPath.c_str(), seq5.size(), u5.size());
  } else {
    seq5 = makeSeq(261, 7171);
    u5 = makeA3m(seq5, 4000, 7172, false);
    std::printf("Bench fixture: synthetic (L=%zu, bytes=%zu)\n", seq5.size(), u5.size());
  }
  const std::string j4 = "tmp_ef2_bench_4mer.json";
  const std::string j8 = "tmp_ef2_bench_8mer.json";
  const std::string fA3m = "tmp_ef2_bench.a3m";
  writeMultiCopyJob(j4, seq5, u5, "", 4);
  writeMultiCopyJob(j8, seq5, u5, "", 8);
  writeText(fA3m, u5);

  auto bench = [&](const char* lbl, const std::vector<std::string>& args) {
    auto t0 = Clock::now();
    auto r = lf::exportEsmfold2(lf::Args(args));
    std::printf("%-22s %6.1f ms  hash=%016llx\n", lbl, msSince(t0), (unsigned long long)hashEf2(r));
  };
  bench("4mer_esmfold2_job", {"out", "--job=" + j4});
  bench("8mer_esmfold2_job", {"out", "--job=" + j8});
  const std::string s4 = seq5 + ":" + seq5 + ":" + seq5 + ":" + seq5;
  const std::string a4 = fA3m + "," + fA3m + "," + fA3m + "," + fA3m;
  bench("4mer_esmfold2_cli", {"out", "--sequence=" + s4, "--a3m=" + a4});

  std::remove(j4.c_str());
  std::remove(j8.c_str());
  std::remove(fA3m.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  bool dumpHashes = false;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--dump-hashes") dumpHashes = true;
    if (std::string(argv[i]) == "--bench") bench = true;
  }
  runParityTests(dumpHashes);
  if (bench) runBench();
  std::printf("esmfold2_homomer_perf_parity_test: OK\n");
  return 0;
}
