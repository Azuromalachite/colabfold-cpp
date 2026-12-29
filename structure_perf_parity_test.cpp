// Standalone byte-exact parity and paired benchmark test for structure.h.
// Compile (works against both unmodified and optimized structure.h):
//   c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -I. structure_perf_parity_test.cpp -o structure_perf_parity_test
#include "structure.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static uint64_t gFails = 0;

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
  }
  template <typename T>
  void pod(const T& v) {
    bytes(&v, sizeof(T));
  }
  void str(const std::string& s) {
    uint64_t len = s.size();
    pod(len);
    if (len) bytes(s.data(), len);
  }
};

static std::string readFileBytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

static std::vector<ScoreAtom> buildAtoms(int nProtChains, int resPerChain, int nRnaRes, int nDnaRes,
                                         int nLig, std::vector<float>& coords, std::vector<float>& bfac) {
  static const char* kAa[21] = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
      "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK"};
  static const char* kProtAt[8] = {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1"};
  static const char* kRna[4] = {"A", "C", "G", "U"};
  static const char* kDna[4] = {"DA", "DC", "DG", "DT"};
  static const char* kNaAt[6] = {"P", "O5'", "C5'", "C4'", "C3'", "O3'"};

  std::vector<ScoreAtom> atoms;
  coords.clear();
  bfac.clear();
  auto add = [&](const std::string& ch, const char* res, const char* name, const char* el,
                 int seq, char icode, bool het, int mol, float x, float y, float z, float b) {
    ScoreAtom a;
    a.slot = coords.size() / 3;
    a.chain = ch;
    a.res = res;
    a.comp = res;
    a.name = name;
    a.element = el;
    a.seq = seq;
    a.icode = icode;
    a.het = het;
    a.molecule = mol;
    atoms.push_back(std::move(a));
    coords.push_back(x);
    coords.push_back(y);
    coords.push_back(z);
    bfac.push_back(b);
  };

  for (int c = 0; c < nProtChains; ++c) {
    const std::string ch = outputChainLabel(c + 1, {});
    for (int r = 0; r < resPerChain; ++r) {
      // Half the chains share sequence for entity deduplication.
      const char* rn = kAa[(r + (c / 2)) % 21];
      const char icode = (r == 5) ? 'A' : ' ';
      for (int k = 0; k < 8; ++k) {
        const char* el = (k == 0) ? "N" : (k == 3 || k == 7) ? "O" : "C";
        float px = (float)(c * 20.0 + r * 3.8 + k * 0.41);
        float py = (float)(std::sin((double)r * 0.2 + k) * 4.5);
        float pz = (float)(std::cos((double)r * 0.15 - c) * 3.2);
        if (c == 0 && r == 0 && k == 0) { px = -0.0f; py = 1234.5005f; pz = 1234567.25f; }
        add(ch, rn, kProtAt[k], el, r + 1, icode, false, 1, px, py, pz, 72.5f + (float)(r % 25));
      }
    }
  }
  if (nRnaRes > 0) {
    const std::string ch = outputChainLabel(nProtChains + 1, {});
    for (int r = 0; r < nRnaRes; ++r) {
      for (int k = 0; k < 6; ++k) {
        add(ch, kRna[r % 4], kNaAt[k], (k == 0) ? "P" : (k == 1 || k == 5) ? "O" : "C",
            r + 1, ' ', false, 3, (float)(r * 5.0 + k), 2.125f, -3.5f, 80.25f);
      }
    }
  }
  if (nDnaRes > 0) {
    const std::string ch = outputChainLabel(nProtChains + 2, {});
    for (int r = 0; r < nDnaRes; ++r) {
      for (int k = 0; k < 6; ++k) {
        add(ch, kDna[r % 4], kNaAt[k], (k == 0) ? "P" : (k == 1 || k == 5) ? "O" : "C",
            r + 1, ' ', false, 2, (float)(r * 5.1 + k), -4.125f, 6.5f, 88.75f);
      }
    }
  }
  if (nLig > 0) {
    const std::string ch = outputChainLabel(nProtChains + 3, {});
    for (int k = 0; k < nLig; ++k) {
      char nm[8];
      std::snprintf(nm, sizeof(nm), "C%d", k + 1);
      add(ch, "LIG", nm, "C", 1, ' ', true, 4, 15.0f + (float)k * 0.5f, 1.0f, 2.0f, 61.0f);
    }
  }
  return atoms;
}

static std::string buildPdbText(int nAtoms, bool withAlts, bool withLinks) {
  std::string s;
  s.reserve((size_t)nAtoms * 82 + 1024);
  char line[128];
  if (withLinks && nAtoms >= 20) {
    for (int k = 0; k < 6; ++k) {
      int a = k * (nAtoms / 32) + 1;
      int b = a + 3;
      std::snprintf(line, sizeof(line),
                    "LINK         CA  ALA A%4d                 CB  ALA A%4d     1555   1555  1.54\n",
                    a, b);
      s += line;
    }
  }
  for (int i = 0; i < nAtoms; ++i) {
    const int seq = i / 4 + 1;
    const char* an = (i % 4 == 0) ? " CA " : (i % 4 == 1) ? " N  " : (i % 4 == 2) ? " C  " : " CB ";
    const char alt = (withAlts && i >= 12 && i < 20) ? ((i % 2 == 0) ? 'A' : 'B') : ' ';
    const double occ = (withAlts && alt == 'A') ? 0.35 : (withAlts && alt == 'B') ? 0.65 : 1.00;
    const char* el = (i % 4 == 1) ? "N" : "C";
    const int seqCol = (seq < 10000) ? seq : 9999;
    std::snprintf(line, sizeof(line),
                  "ATOM  %5d %4s%cALA A%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n",
                  (i + 1) % 100000, an, alt, seqCol,
                  (double)i * 0.125, std::sin((double)i * 0.1) * 5.0, std::cos((double)i * 0.07) * 4.0,
                  occ, 25.0, el);
    s += line;
  }
  return s;
}

static void runParity(const std::string& scratchDir) {
  // 1. outputChainLabel & cifPath
  {
    Hasher H;
    std::vector<std::string> custom = {"X1", "Y2"};
    for (int a = 1; a <= 800; ++a) {
      H.str(outputChainLabel(a, {}));
      if (a <= 5) H.str(outputChainLabel(a, custom));
    }
    std::printf("DIG outputChainLabel=%016llx\n", (unsigned long long)H.h);
    check(!cifPath(".cif"), "cifPath exact .cif false");
    check(cifPath("a.cif"), "cifPath a.cif true");
    check(!cifPath("a.pdb"), "cifPath a.pdb false");
    check(!cifPath("cif"), "cifPath short false");
  }

  // 2. scoreChains & writeCif byte-exact parity
  {
    std::vector<float> coords, bfac;
    auto atoms = buildAtoms(6, 20, 8, 8, 6, coords, bfac);
    auto chains = scoreChains(atoms);
    Hasher Hc;
    Hc.pod(chains.size());
    for (const auto& c : chains) {
      Hc.str(c.id);
      Hc.pod(c.protein);
      Hc.pod(c.polymer);
      Hc.pod(c.residues.size());
      for (const auto& r : c.residues) {
        Hc.pod(r.aa);
        Hc.str(r.key);
        Hc.pod(r.atoms.size());
        for (size_t idx : r.atoms) Hc.pod(idx);
      }
    }
    std::printf("DIG scoreChains=%016llx\n", (unsigned long long)Hc.h);

    const std::string cifPath1 = scratchDir + "/parity_b.cif";
    const std::string cifPath2 = scratchDir + "/parity_nob.cif";
    std::vector<std::pair<size_t, size_t>> links = {{0, 12}, {5, atoms.size() - 1}};
    auto ord1 = writeCif(cifPath1, coords, bfac.data(), atoms, links);
    auto ord2 = writeCif(cifPath2, coords, nullptr, atoms, {});
    const std::string txt1 = readFileBytes(cifPath1);
    const std::string txt2 = readFileBytes(cifPath2);
    Hasher Hw1, Hw2;
    Hw1.bytes(txt1.data(), txt1.size());
    for (size_t s : ord1) Hw1.pod(s);
    Hw2.bytes(txt2.data(), txt2.size());
    for (size_t s : ord2) Hw2.pod(s);
    std::printf("DIG writeCif_b=%016llx\n", (unsigned long long)Hw1.h);
    std::printf("DIG writeCif_nob=%016llx\n", (unsigned long long)Hw2.h);
  }

  // 3. pdbAtoms (with altLocs, coords & template slot mode)
  {
    const std::string pdb = buildPdbText(200, true, false);
    std::istringstream in1(pdb);
    std::vector<float> c1;
    auto a1 = pdbAtoms(in1, &c1, true);
    Hasher Hp;
    Hp.pod(a1.size());
    for (const auto& a : a1) {
      Hp.pod(a.slot); Hp.str(a.chain); Hp.str(a.res); Hp.str(a.name);
      Hp.str(a.element); Hp.pod(a.seq); Hp.pod(a.icode); Hp.pod(a.het);
    }
    Hp.bytes(c1.data(), c1.size() * sizeof(float));
    std::printf("DIG pdbAtoms=%016llx\n", (unsigned long long)Hp.h);
  }

  // 4. pdbLinks (empty & sparse LINKs)
  {
    const std::string pNoLink = scratchDir + "/nolink.pdb";
    const std::string pLink = scratchDir + "/withlink.pdb";
    { std::ofstream o(pNoLink, std::ios::binary); o << buildPdbText(300, false, false); }
    { std::ofstream o(pLink, std::ios::binary); o << buildPdbText(400, false, true); }
    auto l0 = pdbLinks(pNoLink);
    auto l1 = pdbLinks(pLink);
    check(l0.empty(), "pdbLinks empty");
    check(l1.size() == 6, "pdbLinks resolved 6");
    Hasher Hl;
    Hl.pod(l1.size());
    for (const auto& p : l1) { Hl.pod(p.first); Hl.pod(p.second); }
    std::printf("DIG pdbLinks=%016llx\n", (unsigned long long)Hl.h);
  }

  if (gFails != 0) {
    std::fprintf(stderr, "PARITY FAILED: %llu\n", (unsigned long long)gFails);
    std::exit(1);
  }
  std::printf("PARITY OK (0 failures)\n");
}

template <typename Fn>
static double benchUs(int warmup, int iters, Fn&& fn, volatile uint64_t& sink) {
  for (int i = 0; i < warmup; ++i) sink ^= fn();
  std::vector<double> samples;
  samples.reserve((size_t)iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t v = fn();
    auto t1 = std::chrono::steady_clock::now();
    sink ^= v;
    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

static void runBench(const std::string& scratchDir) {
  volatile uint64_t sink = 0;
  std::vector<float> coords20, bfac20, coords10, bfac10;
  auto atoms20 = buildAtoms(20, 120, 80, 80, 40, coords20, bfac20);
  auto atoms10 = buildAtoms(10, 120, 40, 40, 20, coords10, bfac10);
  std::vector<std::pair<size_t, size_t>> links = {{0, 100}, {25, 250}, {50, atoms10.size() - 1}};
  const std::string pdb10 = buildPdbText(10000, false, false);
  const std::string pLink15 = scratchDir + "/bench15k.pdb";
  { std::ofstream o(pLink15, std::ios::binary); o << buildPdbText(15000, false, true); }
  const std::string outCif = scratchDir + "/bench10k.cif";

  auto printRow = [](const char* name, double us) {
    std::printf("BENCH %-26s %10.2f us\n", name, us);
  };

  printRow("scoreChains_20k", benchUs(3, 21, [&] {
    auto ch = scoreChains(atoms20);
    return (uint64_t)ch.size() + ch.back().residues.size();
  }, sink));

  printRow("pdbAtoms_10k", benchUs(2, 11, [&] {
    std::istringstream in(pdb10);
    std::vector<float> c;
    auto a = pdbAtoms(in, &c, false);
    return (uint64_t)a.size() + (uint64_t)c.size();
  }, sink));

  printRow("writeCif_10k", benchUs(2, 11, [&] {
    auto ord = writeCif(outCif, coords10, bfac10.data(), atoms10, links);
    return (uint64_t)ord.size();
  }, sink));

  printRow("pdbLinks_15k_sparse", benchUs(2, 15, [&] {
    auto l = pdbLinks(pLink15);
    return (uint64_t)l.size();
  }, sink));

  printRow("outputChainLabel_100k", benchUs(3, 21, [&] {
    uint64_t acc = 0;
    for (int i = 0; i < 100; ++i)
      for (int a = 1; a <= 1000; ++a)
        acc += (uint64_t)outputChainLabel(a, {}).size();
    return acc;
  }, sink));

  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  bool benchOnly = false, parityOnly = false;
  std::string scratchDir = ".";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench-only") == 0) benchOnly = true;
    else if (std::strcmp(argv[i], "--parity-only") == 0) parityOnly = true;
    else if (std::strncmp(argv[i], "--scratch=", 10) == 0) scratchDir = argv[i] + 10;
  }
  std::filesystem::create_directories(scratchDir);
  if (!benchOnly) runParity(scratchDir);
  if (!parityOnly) runBench(scratchDir);
  return 0;
}
