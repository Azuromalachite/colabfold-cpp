// Standalone parity, edge-case, and paired ABBA benchmark test for featurise/search.h
// (readTarFiles, queryBlock, extractTemplateHits, normalizedSequence, mergeByChain,
// appendMultimerRaw, dedupUnpairedRows).
// Compatible with both unmodified HEAD and optimized search.h.
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra featurise/search_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   clang++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra featurise/search_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "search.h"

using Clock = std::chrono::steady_clock;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

static void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static void mixInt(uint64_t& h, int v) { fnvMix(h, &v, sizeof(v)); }

static void mixDoubleBits(uint64_t& h, double v) {
  if (std::isnan(v)) {
    const uint64_t qnan = 0x7ff8000000000000ULL;
    fnvMix(h, &qnan, sizeof(qnan));
    return;
  }
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  fnvMix(h, &bits, sizeof(bits));
}

static void mixStr(uint64_t& h, const std::string& s) {
  const size_t n = s.size();
  fnvMix(h, &n, sizeof(n));
  fnvMix(h, s.data(), n);
}

static std::string makeTarEntry(const std::string& name, const std::string& prefix,
                                const std::string& body, bool padTail = true) {
  std::string h(512, '\0');
  std::memcpy(&h[0], name.data(), std::min(name.size(), (size_t)100));
  if (!prefix.empty()) std::memcpy(&h[345], prefix.data(), std::min(prefix.size(), (size_t)155));
  char sz[16];
  std::snprintf(sz, sizeof(sz), "%011llo", (unsigned long long)body.size());
  std::memcpy(&h[124], sz, 11);
  h[156] = '0';
  std::memcpy(&h[257], "ustar", 5);
  std::string out = h + body;
  if (padTail) {
    const size_t rem = body.size() % 512;
    if (rem) out.append(512 - rem, '\0');
  }
  return out;
}

static std::string buildM8(int nRows) {
  std::string m8;
  m8.reserve((size_t)nRows * 72);
  const char* chains[] = {"A", "B", "AA", "C_2"};
  for (int i = 0; i < nRows; ++i) {
    const int qid = 101 + (i / (nRows / 4 + 1));
    const int pdbNum = 1000 + (i % 9000);
    const char c1 = (char)('A' + (i % 26));
    const char* ch = chains[i % 4];
    const double ident = (double)(20 + (i % 80)) * 0.01;
    const int exp = -(i % 120);
    char buf[192];
    int len = 0;
    if (i % 7 == 0) {
      // 12 columns (no cigar)
      len = std::snprintf(buf, sizeof(buf), "%d\t%d%c\t%.4f\t%d\t10\t1\t%d\t%d\t%d\t%d\t%.3e\t%.1f\n",
                          qid, pdbNum, c1, ident, 100 + (i % 50), 1 + (i % 10), 120, 5 + (i % 15), 125,
                          1.23456 * std::pow(10.0, exp), 50.0 + (double)(i % 300) * 0.5);
    } else if (i % 11 == 0) {
      // CRLF + leading/trailing whitespace + extra column 13+
      len = std::snprintf(buf, sizeof(buf), "  %d\t%d%c_%s\t%.6f\t120\t5\t0\t%d\t120\t%d\t122\t%.4E\t%d\t10M2I8M\textra\r\n",
                          qid, pdbNum, c1, ch, ident, 1 + (i % 5), 2 + (i % 7),
                          9.8765 * std::pow(10.0, exp), 100 + (i % 400));
    } else {
      len = std::snprintf(buf, sizeof(buf), "%d\t%d%c_%s\t%.5f\t150\t12\t2\t%d\t160\t%d\t155\t%.5e\t%.2f\t20M1D15M\n",
                          qid, pdbNum, c1, ch, ident, 1 + (i % 8), 3 + (i % 12),
                          3.14159 * std::pow(10.0, exp), 80.5 + (double)(i % 250) * 0.25);
    }
    m8.append(buf, (size_t)len);
  }
  // Edge lines: short, overflow query id, non-integer query id, hex/bad numeric values
  m8 += "short\tline\n";
  m8 += "100000000000000000000\t1abc_A\t0.5\t10\t1\t0\t1\t10\t1\t10\t1e-5\t100\n";
  m8 += "101.5\t1abc_A\t0.5\t10\t1\t0\t1\t10\t1\t10\t1e-5\t100\n";
  m8 += "101\t2XYZ_B\t0x10\t10\t1\t0\t1\t10\t1\t10\tInfinity\t-Infinity\n";
  m8 += "102\t3qrs_c\tnotnum\t10\t1\t0\t+4\t10\t.5\t10\t0.0\t1234567890123456789\n";
  return m8;
}

static std::string makeA3m(const std::string& query, int depth, int seed, bool withIns) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY-";
  static const char INS[] = "acdefghiklm";
  std::string out = ">query\n" + query + "\n";
  out.reserve((size_t)depth * (query.size() + 32));
  const int L = (int)query.size();
  for (int r = 1; r < depth; ++r) {
    out += ">hit_";
    out += std::to_string(seed);
    out += '_';
    out += std::to_string(r);
    out += '\n';
    for (int j = 0; j < L; ++j) {
      out.push_back(AA[(seed * 7 + r * 3 + j + (j * r) % 13) % 21]);
      if (withIns && ((r + j) % 19 == 0)) {
        out.push_back(INS[(r + j) % 11]);
        if ((r % 5) == 0) out.push_back('.');
      }
    }
    out.push_back('\n');
  }
  return out;
}

static double medianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  using namespace lf::search;
  bool verify = true;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) { bench = true; verify = true; }
    else if (std::strcmp(argv[i], "--bench-only") == 0) { bench = true; verify = false; }
  }

  // Build tar workload (50 files, realistic mix of prefixes, ./, duplicates, empty, unpadded tail)
  std::string tarData;
  for (int i = 0; i < 48; ++i) {
    const std::string pfx = (i % 3 == 0) ? "dir/sub" : "";
    const std::string nm = (i % 2 == 0) ? ("./file_" + std::to_string(i) + ".a3m")
                                        : ("file_" + std::to_string(i) + ".a3m");
    std::string body((size_t)((i % 7) * 1024 + (i % 13) * 17), (char)('A' + (i % 20)));
    tarData += makeTarEntry(nm, pfx, body, true);
  }
  // Duplicate replacement + unpadded tail
  tarData += makeTarEntry("./file_2.a3m", "", "REPLACED_BODY", true);
  tarData += makeTarEntry("empty.a3m", "", "", true);
  tarData += makeTarEntry("tail.a3m", "", "unpadded!", false);

  // Build queryBlock workloads (LF and CRLF)
  std::string qbLf, qbCrlf;
  for (int k = 0; k < 4; ++k) {
    std::string block = ">" + std::to_string(101 + k) + "\n";
    for (int row = 0; row < 1024; ++row) {
      if (row) block += ">hit_" + std::to_string(row) + "\n";
      for (int j = 0; j < 384; ++j)
        block.push_back("ACDEFGHIKLMNPQRSTVWY-"[(k + row + j + (j * row) % 13) % (row ? 21 : 20)]);
      block.push_back('\n');
    }
    if (k) { qbLf.push_back('\0'); qbCrlf.push_back('\0'); }
    qbLf += block;
    for (char c : block) {
      if (c == '\n') qbCrlf.push_back('\r');
      qbCrlf.push_back(c);
    }
  }

  // Build m8 workload
  const std::string m8Text = buildM8(4000);
  const std::vector<std::pair<std::string, std::string>> m8Files = {{"sub/pdb70.m8", m8Text}};

  // Build sequence workload
  std::string longSeq;
  longSeq.reserve(1200);
  const char validAa[] = "arndcqeghilkmfpstwyvxARNDCQEGHILKMFPSTWYVX";
  for (int i = 0; i < 1024; ++i) {
    longSeq.push_back(validAa[i % (sizeof(validAa) - 1)]);
    if ((i % 40) == 39) longSeq.push_back(' ');
    if ((i % 120) == 119) longSeq.push_back('\n');
  }

  // Build A3M merge workload (4-chain A2B2)
  const std::string qA(64, 'A'), qB(48, 'G');
  const std::string uA0 = makeA3m(qA, 1500, 1, true);
  const std::string uA1 = makeA3m(qA, 1200, 1, true);
  const std::string uB0 = makeA3m(qB, 1400, 2, true);
  const std::string uB1 = makeA3m(qB, 1100, 2, true);
  const std::string pA = makeA3m(qA, 600, 1, true);
  const std::string pB = makeA3m(qB, 600, 2, true);
  const std::vector<std::string> chainA3ms = {uA0, uA1, uB0, uB1};
  const std::vector<std::string> seqKeys = {qA, qA, qB, qB};
  const std::map<std::string, std::string> pairedMap = {{qA, pA}, {qB, pB}};

  if (verify) {
    uint64_t hTar = 14695981039346656037ULL;
    auto files = readTarFiles(tarData);
    check(files.size() == 50, "tar file count == 50");
    for (const auto& [k, v] : files) { mixStr(hTar, k); mixStr(hTar, v); }

    uint64_t hQb = 14695981039346656037ULL;
    for (int k = 0; k < 4; ++k) {
      const std::string lfBlk = queryBlock(qbLf, 101 + k);
      const std::string crlfBlk = queryBlock(qbCrlf, 101 + k);
      check(lfBlk == crlfBlk, "LF and CRLF queryBlock must match");
      mixStr(hQb, lfBlk);
    }

    uint64_t hM8 = 14695981039346656037ULL;
    auto hits = extractTemplateHits(m8Files);
    mixInt(hM8, (int)hits.size());
    for (const auto& [ci, vec] : hits) {
      mixInt(hM8, ci);
      mixInt(hM8, (int)vec.size());
      for (const auto& hit : vec) {
        mixStr(hM8, hit.id);
        mixStr(hM8, hit.chain);
        mixStr(hM8, hit.target);
        mixDoubleBits(hM8, hit.identity);
        mixDoubleBits(hM8, hit.evalue);
        mixDoubleBits(hM8, hit.bits);
        mixDoubleBits(hM8, hit.queryStart);
        mixDoubleBits(hM8, hit.templateStart);
        mixStr(hM8, hit.cigar);
      }
    }

    uint64_t hSeq = 14695981039346656037ULL;
    mixStr(hSeq, normalizedSequence(longSeq));
    bool threwSeq = false;
    try { (void)normalizedSequence("   \t\n"); } catch (const std::runtime_error&) { threwSeq = true; }
    check(threwSeq, "empty/whitespace normalizedSequence throws");
    threwSeq = false;
    try { (void)normalizedSequence("ACDZ"); } catch (const std::runtime_error&) { threwSeq = true; }
    check(threwSeq, "invalid AA letter throws");

    uint64_t hMerge = 14695981039346656037ULL;
    auto mm = mergeSearchedChains(seqKeys, chainA3ms, pairedMap, "multimer");
    mixStr(hMerge, mm.a3m);
    mixStr(hMerge, mm.paired);
    mixStr(hMerge, mm.unpaired);
    mixStr(hMerge, mm.unpairedProfile);
    auto mo = mergeSearchedChains(seqKeys, chainA3ms, {}, "monomer");
    mixStr(hMerge, mo.a3m);
    mixStr(hMerge, deduplicateUnpairedAgainstPaired(uA0, pA));
    mixStr(hMerge, cropA3mRows(uA0, 50));
    mixInt(hMerge, nonGappedRows(uA0));
    mixStr(hMerge, concatenateA3mBlocks(pA, uA0));

    std::printf("DIGESTS tar=%016llx qb=%016llx m8=%016llx seq=%016llx merge=%016llx\n",
                (unsigned long long)hTar, (unsigned long long)hQb, (unsigned long long)hM8,
                (unsigned long long)hSeq, (unsigned long long)hMerge);
  }

  if (bench) {
    const int kSamples = 7;
    volatile size_t sink = 0;
    auto runBench = [&](const char* name, int iters, auto&& fn) {
      fn();
      std::vector<double> times;
      times.reserve(kSamples);
      for (int s = 0; s < kSamples; ++s) {
        const auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) fn();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      const double med = medianMs(times);
      std::printf("BENCH %-24s median_ms=%.4f  min_ms=%.4f\n", name, med, times.front());
    };

    runBench("readTarFiles", 100, [&] { sink += readTarFiles(tarData).size(); });
    runBench("queryBlock-lf", 10, [&] {
      size_t acc = 0;
      for (int k = 0; k < 4; ++k) acc += queryBlock(qbLf, 101 + k).size();
      sink += acc;
    });
    runBench("queryBlock-crlf", 10, [&] {
      size_t acc = 0;
      for (int k = 0; k < 4; ++k) acc += queryBlock(qbCrlf, 101 + k).size();
      sink += acc;
    });
    runBench("extractTemplateHits", 20, [&] { sink += extractTemplateHits(m8Files).size(); });
    runBench("normalizedSequence", 2000, [&] { sink += normalizedSequence(longSeq).size(); });
    runBench("mergeByChain-multimer", 5, [&] {
      sink += mergeSearchedChains(seqKeys, chainA3ms, pairedMap, "multimer").a3m.size();
    });
    runBench("dedupUnpaired", 10, [&] { sink += deduplicateUnpairedAgainstPaired(uA0, pA).size(); });
    (void)sink;
  }

  return 0;
}
