// Standalone bit-exact parity and edge-case test for fast readFile (ccd.h) and
// sparse-link / streaming PDB writers (pdb.h: pdbText, pdbTemplateText, hf3WrittenAtoms).
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/io_pdb_perf_parity_test.cpp -o /tmp/io_pdb_perf_parity_test && /tmp/io_pdb_perf_parity_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ccd.h"
#include "featurise.h"
#include "pdb.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static std::string stockReadFileRef(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

static void checkReadFileParity(const std::string& path, const char* label) {
  bool stockThrew = false, fastThrew = false;
  std::string stockErr, fastErr, stockOut, fastOut;
  try {
    stockOut = stockReadFileRef(path);
  } catch (const std::runtime_error& e) {
    stockThrew = true;
    stockErr = e.what();
  }
  try {
    fastOut = lf::readFile(path);
  } catch (const std::runtime_error& e) {
    fastThrew = true;
    fastErr = e.what();
  }
  check(stockThrew == fastThrew, label);
  if (stockThrew) {
    check(stockErr == fastErr, label);
  } else {
    check(stockOut.size() == fastOut.size() &&
              (stockOut.empty() || std::memcmp(stockOut.data(), fastOut.data(), stockOut.size()) == 0),
          label);
  }
}

static std::string stockHf3WrittenAtomsRef(const std::string& pdb) {
  std::vector<std::string> lines;
  for (size_t at = 0; at < pdb.size();) {
    size_t e = pdb.find('\n', at);
    if (e == std::string::npos) e = pdb.size();
    lines.push_back(pdb.substr(at, e - at));
    at = e + 1;
  }
  std::map<char, std::pair<int, int>> range;
  auto residue = [](const std::string& l) { return std::stoi(l.substr(22, 4)); };
  for (auto& l : lines) {
    if (l.size() >= 27 && l.compare(0, 6, "ATOM  ") == 0) {
      auto it = range.find(l[21]);
      const int r = residue(l);
      if (it == range.end()) range[l[21]] = {r, r};
      else { it->second.first = std::min(it->second.first, r); it->second.second = std::max(it->second.second, r); }
    }
  }
  std::string out;
  for (auto& l : lines) {
    if (l.size() >= 27 && l.compare(0, 6, "ATOM  ") == 0) {
      const std::string name = l.substr(12, 4);
      const auto& rg = range[l[21]];
      if ((name == " OXT" && residue(l) != rg.second) || (name == " OP3" && residue(l) != rg.first)) continue;
    }
    if (!out.empty() || !l.empty()) out += l + "\n";
  }
  while (out.size() >= 2 && out[out.size() - 1] == '\n' && out[out.size() - 2] == '\n') out.pop_back();
  return out;
}

static void testReadFile() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "lf_io_pdb_perf_parity_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{dir};

  // Missing file: exact exception type & message parity
  checkReadFileParity((dir / "does_not_exist.bin").string(), "readFile missing file parity");

  // Directory: exact parity with stock std::ifstream on both POSIX and Windows
  checkReadFileParity(dir.string(), "readFile directory parity");

  // Empty file
  {
    const std::string p = (dir / "empty.bin").string();
    std::ofstream f(p, std::ios::binary);
    f.close();
    checkReadFileParity(p, "readFile empty file");
  }

  // Exact boundary sizes around 4 KB and 64 KB buffers + 2.5 MB large file
  const size_t sizes[] = {1, 17, 4095, 4096, 4097, 65535, 65536, 65537, 2500000};
  for (size_t sz : sizes) {
    const std::string p = (dir / ("blob_" + std::to_string(sz) + ".bin")).string();
    std::string payload(sz, '\0');
    uint32_t x = (uint32_t)sz + 13u;
    for (size_t i = 0; i < sz; ++i) {
      x = x * 1664525u + 1013904223u;
      payload[i] = (char)(x >> 24);
    }
    if (sz >= 4) {
      payload[0] = '\0';
      payload[1] = '\r';
      payload[2] = '\n';
      payload[3] = '\r';
    }
    {
      std::ofstream f(p, std::ios::binary);
      f.write(payload.data(), (std::streamsize)payload.size());
    }
    checkReadFileParity(p, "readFile binary payload parity");
  }

  // readAlignment CRLF normalization parity
  {
    const std::string p = (dir / "win.a3m").string();
    const std::string raw = ">query\r\nACDEF\r\n>hit1\r\nAC-EF\r\n";
    {
      std::ofstream f(p, std::ios::binary);
      f.write(raw.data(), (std::streamsize)raw.size());
    }
    check(lf::readAlignment(p) == ">query\nACDEF\n>hit1\nAC-EF\n", "readAlignment CRLF -> LF");
  }

  // Repeated open/read/error calls (verify zero FILE* descriptor leaks)
  {
    const std::string okPath = (dir / "blob_17.bin").string();
    const std::string badPath = (dir / "missing_repeat.bin").string();
    for (int i = 0; i < 400; ++i) {
      check(lf::readFile(okPath).size() == 17, "readFile repeat no leak");
      bool threw = false;
      try { (void)lf::readFile(badPath); } catch (const std::runtime_error&) { threw = true; }
      check(threw, "readFile missing repeat no leak");
    }
  }
}

// The chain letter (column 22) of every ATOM/HETATM record, one per run of records sharing it.
static std::string chainColumnRuns(const std::string& pdb) {
  std::string runs;
  for (size_t at = 0; at < pdb.size();) {
    size_t e = pdb.find('\n', at);
    if (e == std::string::npos) e = pdb.size();
    if (e - at >= 22 && (pdb.compare(at, 6, "ATOM  ") == 0 || pdb.compare(at, 6, "HETATM") == 0)) {
      if (runs.empty() || runs.back() != pdb[at + 21]) runs.push_back(pdb[at + 21]);
    }
    at = e + 1;
  }
  return runs;
}

// Both chain letters (columns 22 and 52) of every LINK record.
static std::string linkChainColumns(const std::string& pdb) {
  std::string out;
  for (size_t at = 0; at < pdb.size();) {
    size_t e = pdb.find('\n', at);
    if (e == std::string::npos) e = pdb.size();
    if (e - at >= 52 && pdb.compare(at, 6, "LINK  ") == 0) {
      out.push_back(pdb[at + 21]);
      out.push_back(pdb[at + 51]);
    }
    at = e + 1;
  }
  return out;
}

static void testPdbAndLinks() {
  // Empty batch and negative atomCount safety
  {
    lf::Batch empty;
    empty.tokens = 0;
    empty.dense = 24;
    empty.atomCount = -5;
    std::vector<float> pos;
    check(lf::pdbText(empty, pos) == "END\n", "pdbText empty batch");
    check(lf::pdbTemplateText(empty) == "END\n", "pdbTemplateText empty batch");
  }

  // Multi-chain polymer (protein + RNA + DNA) + ligand + declared bonds
  lf::FeaturiseOptions o;
  o.chainKinds = {"protein", "rna", "dna"};
  o.ligands.push_back(lf::chem::smilesComponent("CCO", "LIG"));
  lf::DeclaredBond b1;
  b1.from = {0, 2, true, "CA"};
  b1.to = {0, 5, true, "CB"};
  lf::DeclaredBond bDup = b1;
  lf::DeclaredBond bMissing;
  bMissing.from = {0, 999, true, "CA"};
  bMissing.to = {0, 5, true, "CB"};
  lf::DeclaredBond bNoAtom;
  bNoAtom.from = {0, 2, false, ""};
  bNoAtom.to = {0, 5, true, "CB"};
  o.bonds.push_back(b1);
  lf::Batch b = lf::featuriseProtein("ACDEFGHIK:ACG:ACG", o, &o.bonds);

  std::vector<lf::DeclaredBond> emptyLinks;
  std::vector<lf::DeclaredBond> mixedLinks = {b1, bDup, bMissing, bNoAtom};
  const std::vector<std::string> ids1 = {"A", "B", "C", "D"};
  const std::vector<std::string> idsLong = {"AA", "B", "C", "D"};

  check(lf::pdbTemplateText(b, nullptr, &ids1) == lf::pdbTemplateText(b, &emptyLinks, &ids1),
        "pdbTemplateText nullptr == emptyLinks");
  check(lf::pdbTemplateText(b, nullptr, &ids1) == lf::pdbTemplateText(b, nullptr, &idsLong),
        "pdbTemplateText multi-char chain ids fallback");

  // Caller ids that differ from the positional letters. ids1 above IS the positional A, B, C, D, so every
  // comparison made with it holds just as well for a writer that never reads the caller's ids.
  {
    const std::vector<std::string> idsOwn = {"X", "q", "7", "Z"};
    const std::vector<std::string> idsOwnOneLong = {"X", "q", "77", "Z"};
    const std::string positional = lf::pdbTemplateText(b, nullptr, nullptr);
    check(chainColumnRuns(positional) == "ABCD", "pdbTemplateText without ids writes the positional letters");
    check(chainColumnRuns(lf::pdbTemplateText(b, nullptr, &ids1)) == "ABCD", "pdbTemplateText ids A,B,C,D");
    check(chainColumnRuns(lf::pdbTemplateText(b, nullptr, &idsLong)) == "ABCD",
          "pdbTemplateText one multi-char id sends every chain to its positional letter");

    const std::string own = lf::pdbTemplateText(b, nullptr, &idsOwn);
    check(chainColumnRuns(own) == "Xq7Z", "pdbTemplateText writes the caller's single-letter ids");
    check(own != positional, "pdbTemplateText caller ids change the text");
    check(chainColumnRuns(lf::pdbText(b, std::vector<float>((size_t)b.tokens * (size_t)b.dense * 3, 0.0f), nullptr, &idsOwn)) == "Xq7Z",
          "pdbText writes the caller's single-letter ids");
    check(lf::pdbTemplateText(b, nullptr, &idsOwnOneLong) == positional,
          "pdbTemplateText caller ids with one multi-char id == positional text");

    // The LINK records carry the caller's letter as well: b1 joins two atoms of the first chain.
    const std::vector<lf::DeclaredBond> oneLink = {b1};
    const std::string ownLinks = lf::pdbTemplateText(b, &oneLink, &idsOwn);
    check(linkChainColumns(lf::pdbTemplateText(b, &oneLink, &ids1)) == "AA", "LINK record chain letters, positional");
    check(linkChainColumns(ownLinks) == "XX", "LINK record chain letters follow the caller's ids");
    check(chainColumnRuns(ownLinks) == "Xq7Z", "pdbTemplateText with links writes the caller's ids");
  }

  const std::string tLinks = lf::pdbTemplateText(b, &mixedLinks, &ids1);
  check(tLinks.rfind("LINK        ", 0) == 0, "pdbTemplateText emits LINK prefix");
  check(tLinks.find("CONECT") != std::string::npos, "pdbTemplateText emits CONECT");
  check(tLinks.find("TER\n") != std::string::npos, "pdbTemplateText emits TER");

  // Exact byte parity between pdbTemplateText and pdbText with explicit slot positions
  std::vector<float> slots((size_t)b.tokens * (size_t)b.dense * 3, 0.0f);
  for (size_t i = 0; i < (size_t)b.tokens * (size_t)b.dense; ++i) slots[i * 3] = (float)i;
  check(tLinks == lf::pdbText(b, slots, &mixedLinks, &ids1),
        "pdbTemplateText bit-exact == pdbText(slots) with mixed links");
  check(lf::pdbTemplateText(b, nullptr, nullptr) == lf::pdbText(b, slots, nullptr, nullptr),
        "pdbTemplateText bit-exact == pdbText(slots) without links");

  // Edge coordinates: -0.0, tiny negative, ties (0.0005 / -0.0005), >1e7, NaN, +/-Inf
  {
    std::vector<float> edgePos = slots;
    const float vals[] = {-0.0f, -0.0001f, 0.0005f, -0.0005f, 1234567.875f, 1.5e8f,
                          std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]) && i < edgePos.size(); ++i) edgePos[i] = vals[i];
    const std::string txt = lf::pdbText(b, edgePos, &mixedLinks, &ids1);
    for (size_t i = 0; i < 3; ++i) {
      std::string exp;
      lf::appendFixed(exp, (double)edgePos[i], 3);
      if (exp.size() < 8) exp = std::string(8 - exp.size(), ' ') + exp;
      check(txt.find(exp) != std::string::npos, "pdbText edge coord formatting parity");
    }
    check(txt.find("     NaN") != std::string::npos, "pdbText NaN formatting");
    check(txt.find("Infinity") != std::string::npos, "pdbText +Inf formatting");
    check(txt.find("-Infinity") != std::string::npos, "pdbText -Inf formatting");
  }

  // Negative, 5-digit, and 9-digit residue indices
  {
    lf::Batch bIdx = b;
    bIdx.residueIndex[0] = -12;
    bIdx.residueIndex[1] = 12345;
    bIdx.residueIndex[2] = 123456789;
    const std::string s = lf::pdbTemplateText(bIdx, nullptr, &ids1);
    check(s.find(" -12    ") != std::string::npos, "negative residue index formatting");
    check(s.find("12345   ") != std::string::npos, "5-digit residue index formatting");
    check(s.find("123456789") != std::string::npos, "9-digit residue index formatting");
  }
}

static void testHf3WrittenAtoms() {
  const std::vector<std::string> cases = {
      "",
      "\n",
      "\n\n\n",
      "END",
      "END\n",
      "\nEND\n\n",
      "SHORT\nATOM  1\n\nHETATM    1  C1  LIG Z   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n",
      "ATOM      1  OP3   A B  -5       1.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      2  OP3   C B  +2       2.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      3  OXT ALA A   1       3.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      4  OXT GLY A   2       4.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      5  CA  GLY A   2       5.000   0.000   0.000  1.00  0.00           C",
      "REMARK header\n"
      "ATOM      1  OP3   A B   1       1.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      2  OP3   C B   2       2.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      3  OXT ALA A   1       3.000   0.000   0.000  1.00  0.00           O\n"
      "ATOM      4  OXT GLY A   2       4.000   0.000   0.000  1.00  0.00           O\n\n\n"
  };
  for (const auto& c : cases) {
    check(lf::hf3WrittenAtoms(c) == stockHf3WrittenAtomsRef(c), "hf3WrittenAtoms exact parity");
  }

  // Malformed non-numeric residue column throws same exception type as std::stoi
  {
    const std::string bad =
        "ATOM      1  CA  ALA A ABCD      1.000   0.000   0.000  1.00  0.00           C\n";
    bool stockThrew = false, fastThrew = false;
    try { (void)stockHf3WrittenAtomsRef(bad); } catch (const std::invalid_argument&) { stockThrew = true; }
    try { (void)lf::hf3WrittenAtoms(bad); } catch (const std::invalid_argument&) { fastThrew = true; }
    check(stockThrew && fastThrew, "hf3WrittenAtoms malformed residue throws invalid_argument");
  }
}

}  // namespace

int main() {
  testReadFile();
  testPdbAndLinks();
  testHf3WrittenAtoms();
  std::printf("OK (%d checks)\n", gChecks);
  return 0;
}
