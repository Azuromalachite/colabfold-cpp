// Standalone bit-exact parity test for featurise/pdb.h (padStart/padEnd, appendFixed/toFixed,
// linkLine, pdbLinkRecords, pdbText, pdbTemplateText, hf3WrittenAtoms).
//
// Compile & run:
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -D_USE_MATH_DEFINES -I . featurise/pdb_perf_parity_test.cpp -o pdb_perf_parity_test && ./pdb_perf_parity_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "featurise/pdb.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static uint64_t fnv1a(const std::string& s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

static uint64_t fnv1aLines(const std::vector<std::string>& v) {
  uint64_t h = 14695981039346656037ULL;
  for (const auto& s : v) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
    h ^= '\n';
    h *= 1099511628211ULL;
  }
  return h;
}

static void encodeAtomName(int* dst, int dense, int atom, const char* name4) {
  for (int k = 0; k < 4; ++k) {
    const char c = name4[k];
    dst[atom * 4 + k] = (c == ' ' || c == '\0') ? 0 : (int)((unsigned char)c - 32);
  }
  (void)dense;
}

static std::string refToFixed(double v, int digits) {
  if (!std::isfinite(v)) return std::isnan(v) ? "NaN" : (v > 0 ? "Infinity" : "-Infinity");
  if (digits < 0 || digits > 100) throw std::out_of_range("toFixed digits out of range");
  const bool negative = v < 0;
  const double av = std::fabs(v);
  const int prec = std::max(80, digits + 1);
  const int need = std::snprintf(nullptr, 0, "%.*f", prec, av);
  std::string s((size_t)std::max(need, 0), '\0');
  std::snprintf(&s[0], s.size() + 1, "%.*f", prec, av);
  size_t dot = s.find('.');
  std::string whole = dot == std::string::npos ? s : s.substr(0, dot);
  std::string frac = dot == std::string::npos ? std::string() : s.substr(dot + 1);
  if (frac.size() <= (size_t)digits) frac.append((size_t)digits + 1 - frac.size(), '0');
  bool up = frac[digits] >= '5';
  std::string kept = whole + frac.substr(0, digits);
  if (up) {
    int i = (int)kept.size() - 1;
    while (i >= 0) {
      if (kept[i] == '9') { kept[i] = '0'; --i; }
      else { ++kept[i]; break; }
    }
    if (i < 0) kept = "1" + kept;
  }
  std::string out;
  if (negative) out.push_back('-');
  out.append(kept.data(), kept.size() - digits);
  if (digits > 0) { out.push_back('.'); out.append(kept.data() + kept.size() - digits, (size_t)digits); }
  return out;
}

static void testPadAndFixed() {
  check(lf::padStart("", 0) == "", "padStart empty 0");
  check(lf::padStart("", 4) == "    ", "padStart empty 4");
  check(lf::padStart("AB", 5) == "   AB", "padStart short");
  check(lf::padStart("ABCDE", 5) == "ABCDE", "padStart exact");
  check(lf::padStart("ABCDEF", 5) == "ABCDEF", "padStart longer");
  check(lf::padEnd("", 0) == "", "padEnd empty 0");
  check(lf::padEnd("AB", 5) == "AB   ", "padEnd short");
  check(lf::padEnd("ABCDE", 5) == "ABCDE", "padEnd exact");
  check(lf::padEnd("ABCDEF", 5) == "ABCDEF", "padEnd longer");

  const double vals[] = {
      0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, 3.5, 0.125, -0.125,
      1.005, 1.255, 9.9995, 9.9999, -9.9999, 99.9995, 123.456789, -123.456789,
      1e-7, -1e-7, 9999999.123, -9999999.123, 1.5e7, -1.5e7, 1.25e10, 1.23456789e12,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
  };
  const int digs[] = {0, 1, 2, 3, 4, 5, 6, 7, 10};
  for (double v : vals) {
    for (int d : digs) {
      const std::string got = lf::toFixed(v, d);
      const std::string ref = refToFixed(v, d);
      check(got == ref, "toFixed exact match vs reference");
    }
  }
  // Sweep values near half-way ties for digits=3.
  for (int i = -500; i <= 500; ++i) {
    const double base = (double)i * 0.0005;
    check(lf::toFixed(base, 3) == refToFixed(base, 3), "toFixed sweep exact");
    const double eps = 1e-6;
    check(lf::toFixed(base + eps, 3) == refToFixed(base + eps, 3), "toFixed sweep +eps");
    check(lf::toFixed(base - eps, 3) == refToFixed(base - eps, 3), "toFixed sweep -eps");
  }
  // Out-of-range digits throws.
  for (int bad : {-1, 101}) {
    bool threw = false;
    try { (void)lf::toFixed(1.0, bad); } catch (const std::out_of_range&) { threw = true; }
    check(threw, "toFixed out_of_range throw");
  }
}

static void testLinkRecords() {
  const std::vector<std::string> recs = {
      "REMARK header",
      "ATOM      1  SG  CYS A  10      10.000  20.000  30.000  1.00  0.00           S",
      "ATOM      2  SG  CYS A  25      12.000  20.000  30.000  1.00  0.00           S",
      "ATOM      3  SG  CYS A  10      99.000  99.000  99.000  1.00  0.00           S", // duplicate keeps first
      "ATOM      4  NE2 HIS B  -3       1.000   2.000   3.000  1.00  0.00           N",
      "HETATM    5 FE   HEM C +12       4.000   5.000   6.000  1.00  0.00          FE",
      "HETATM    6  C1  LIG D1001       7.000   8.000   9.000  1.00  0.00           C",
  };
  const std::vector<std::pair<lf::LinkEnd, lf::LinkEnd>> bonds = {
      {{"A", 10, "SG"}, {"A", 25, "SG"}},
      {{"B", -3, "NE2"}, {"C", 12, "FE"}},
      {{"A", 10, "SG"}, {"Z", 99, "CA"}}, // missing end
      {{"C", 12, "FE"}, {"D", 1001, "C1"}},
  };
  check(lf::pdbLinkRecords(recs, {}).empty(), "pdbLinkRecords empty bonds");
  const auto got = lf::pdbLinkRecords(recs, bonds);
  check(got.size() == 3, "pdbLinkRecords count");
  check(got[0] == lf::linkLine(recs[1], recs[2]), "pdbLinkRecords duplicate keeps first");
  check(got[1] == lf::linkLine(recs[4], recs[5]), "pdbLinkRecords negative and +12");
  check(got[2] == lf::linkLine(recs[5], recs[6]), "pdbLinkRecords hetatm 4-digit");

  // Truncated line throws just like original substr/stoi.
  bool threw = false;
  try {
    (void)lf::pdbLinkRecords({"ATOM      1  CA  ALA"}, bonds);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  check(threw, "pdbLinkRecords truncated line throws");
  // Short line with len == 22 throws invalid_argument from stoi.
  bool threw2 = false;
  try {
    (void)lf::pdbLinkRecords({"ATOM      1  CA  ALA A"}, bonds);
  } catch (const std::invalid_argument&) {
    threw2 = true;
  }
  check(threw2, "pdbLinkRecords len==22 throws");
}

static lf::Batch makeComplexBatch(std::vector<float>& positions, std::vector<lf::DeclaredBond>& links) {
  lf::Batch b;
  const int dense = 6;
  const int nTok = 20;
  b.tokens = nTok;
  b.dense = dense;
  b.atomCount = 0;
  b.sequence = "ACDEFG" "ACGU" "XXXXXX" "AAAA";
  b.chainKinds = {"protein", "rna", "ligand", "protein"};
  b.chainOfResidue.resize(nTok, 0.0f);
  b.residueOfToken.resize(nTok, 0);
  b.asymId.resize(nTok);
  b.residueIndex.resize(nTok);
  b.predDenseAtomMask.assign((size_t)nTok * dense, 0.0f);
  b.refElement.resize((size_t)nTok * dense, 6);
  b.displayAtomNameChars.resize((size_t)nTok * dense * 4, 0);
  positions.assign((size_t)nTok * dense * 3, 0.0f);

  auto setAtom = [&](int tok, int atom, const char* name4, int elem, float x, float y, float z) {
    const size_t slot = (size_t)tok * dense + atom;
    b.predDenseAtomMask[slot] = 1.0f;
    b.refElement[slot] = elem;
    encodeAtomName(b.displayAtomNameChars.data() + (size_t)tok * dense * 4, dense, atom, name4);
    positions[slot * 3 + 0] = x;
    positions[slot * 3 + 1] = y;
    positions[slot * 3 + 2] = z;
    ++b.atomCount;
  };

  // Chain 1 (protein, asym=1): edge residue indices, OXT mid & terminal, ties, -0.0, NaN, Inf, large coord
  for (int t = 0; t < 6; ++t) {
    b.asymId[t] = 1;
    b.residueOfToken[t] = t;
    b.chainOfResidue[t] = 0.0f;
    b.residueIndex[t] = (t == 5) ? 10002 : (t == 0 ? -2 : t);
    setAtom(t, 0, " N  ", 7, (float)(t * 3.1235), -0.0f, 1.005f);
    setAtom(t, 1, " CA ", 6, (t == 2) ? std::numeric_limits<float>::quiet_NaN() : (float)(t * 1000.0 + 9.9999), 2.5f, -3.5f);
    if (t == 1) setAtom(t, 2, " OXT", 8, 5.0f, 6.0f, 7.0f);  // mid-chain OXT (dropped when hf3TerminalOnly)
    if (t == 5) setAtom(t, 2, " OXT", 8, 15.0f, 16.0f, 17.0f); // terminal OXT (kept)
    if (t == 3) setAtom(t, 3, " SG ", 16, std::numeric_limits<float>::infinity(), 0.0f, -std::numeric_limits<float>::infinity());
  }
  // Chain 2 (RNA, asym=2): OP3 at first & mid-chain
  for (int t = 6; t < 10; ++t) {
    b.asymId[t] = 2;
    b.residueOfToken[t] = t;
    b.chainOfResidue[t] = 1.0f;
    b.residueIndex[t] = t - 5;
    if (t == 6 || t == 8) setAtom(t, 0, " OP3", 8, 1.0f, 2.0f, (float)t);
    setAtom(t, 1, " P  ", 15, 1.5f, 2.5f, (float)t);
    setAtom(t, 2, " O5'", 8, 1.0e7f + 0.5f, -1.0e7f, 0.0f);
  }
  // Chain 3 (multi-token ligand, asym=3): >4 bonds from atom 0 to exercise CONECT wrapping
  for (int t = 10; t < 16; ++t) {
    b.asymId[t] = 3;
    b.residueOfToken[t] = t;
    b.chainOfResidue[t] = 2.0f;
    b.residueIndex[t] = 1;
    const int elem = (t == 10) ? 26 : (t == 11 ? 30 : (t == 12 ? 999 : 6)); // FE, ZN, fallback C, C
    char nm[5];
    std::snprintf(nm, sizeof nm, " C%-2d", t - 10);
    setAtom(t, 0, nm, elem, (float)(t - 10) * 1.5f, 0.25f, -0.75f);
  }
  lf::LigandSpan lig;
  lig.from = 10;
  lig.count = 6;
  lig.code = "HEM";
  for (int k = 1; k < 6; ++k) lig.bonds.push_back({0, k, 1}); // 5 bonds on atom 0 -> wraps CONECT line
  b.ligandSpans.push_back(lig);

  // Chain 4 (oneToken modified span, asym=4)
  for (int t = 16; t < 20; ++t) {
    b.asymId[t] = 4;
    b.residueOfToken[t] = t;
    b.chainOfResidue[t] = 3.0f;
    b.residueIndex[t] = t - 15;
    setAtom(t, 0, " N  ", 7, 2.0f, 3.0f, 4.0f);
    setAtom(t, 1, " CA ", 6, 3.0f, 4.0f, 5.0f);
    if (t == 17) {
      setAtom(t, 2, " CB ", 6, 4.0f, 5.0f, 6.0f);
      setAtom(t, 3, " OG ", 8, 5.0f, 6.0f, 7.0f);
      setAtom(t, 4, " P  ", 15, 6.0f, 7.0f, 8.0f);
    }
  }
  lf::ModifiedSpan mod;
  mod.from = 17;
  mod.count = 1;
  mod.code = "SEP";
  mod.standard = false;
  mod.oneToken = true;
  mod.bonds = {{0, 1, 1}, {1, 2, 1}, {2, 3, 1}, {3, 4, 1}};
  b.modifiedSpans.push_back(mod);

  links.clear();
  lf::DeclaredBond d1;
  d1.from.asym = 0; d1.from.residue = 3; d1.from.hasAtom = true; d1.from.atom = "SG";
  d1.to.asym = 2; d1.to.residue = 1; d1.to.hasAtom = true; d1.to.atom = "C0";
  links.push_back(d1);
  lf::DeclaredBond d2;
  d2.from.asym = 3; d2.from.residue = 2; d2.from.hasAtom = true; d2.from.atom = "P";
  d2.to.asym = 2; d2.to.residue = 1; d2.to.hasAtom = true; d2.to.atom = "C1";
  links.push_back(d2);
  lf::DeclaredBond d3; // missing atom -> ignored
  d3.from.asym = 0; d3.from.residue = 0; d3.from.hasAtom = true; d3.from.atom = "ZZZ";
  d3.to.asym = 1; d3.to.residue = 1; d3.to.hasAtom = true; d3.to.atom = "P";
  links.push_back(d3);

  return b;
}

static void testPdbWriters() {
  std::vector<float> pos;
  std::vector<lf::DeclaredBond> links;
  const lf::Batch b = makeComplexBatch(pos, links);
  const std::vector<std::string> singleIds = {"P", "R", "L", "M"};
  const std::vector<std::string> multiIds = {"P1", "R", "L", "M"};

  const std::string t1 = lf::pdbText(b, pos);
  const std::string t2 = lf::pdbText(b, pos, &links, &singleIds);
  const std::string t3 = lf::pdbText(b, pos, &links, &multiIds);
  const std::string t4 = lf::pdbTemplateText(b, &links, &singleIds, false);
  const std::string t5 = lf::pdbTemplateText(b, &links, &singleIds, true);

  // Structural checks
  check(t2.rfind("LINK", 0) == 0, "pdbText writes LINK prefix");
  check(t2.find("CONECT") != std::string::npos, "pdbText writes CONECT");
  check(t2.find("TER\n") != std::string::npos, "pdbText writes TER");
  check(t2.find("END\n") != std::string::npos, "pdbText writes END");
  check(t4.find(" OXT") != t5.find(" OXT") || t5.size() < t4.size(), "hf3TerminalOnly drops mid-chain OXT/OP3");

  // Exact golden hashes locked against unmodified origin/faster@4014fd1:featurise/pdb.h
  check(fnv1a(t1) == 0x952639f6edb3d0ecULL, "hash pdbText");
  check(fnv1a(t2) == 0x901423d089c1ec87ULL, "hash pdbText_links_single");
  check(fnv1a(t3) == 0x5fccfa2130d983c3ULL, "hash pdbText_links_multi");
  check(fnv1a(t4) == 0x894ed08db61216f4ULL, "hash pdbTemplateText");
  check(fnv1a(t5) == 0x5cb9aea09bcc49eeULL, "hash pdbTemplateText_hf3");

  // Verify hf3WrittenAtoms on edge inputs
  const std::string edge =
      "\n\n"
      "ATOM      1  OP3   A B   1       1.000   2.000   3.000  1.00  0.00           O\n"
      "ATOM      2  P     A B   1       1.000   2.000   3.000  1.00  0.00           P\n"
      "ATOM      3  OP3   A B   2       1.000   2.000   3.000  1.00  0.00           O\n"
      "ATOM      4  OXT ALA A   1       1.000   2.000   3.000  1.00  0.00           O\n"
      "ATOM      5  CA  ALA A   2       1.000   2.000   3.000  1.00  0.00           C\n"
      "ATOM      6  OXT ALA A   2       1.000   2.000   3.000  1.00  0.00           O\n"
      "TER\n"
      "\n"
      "ATOM      7  OXT ALA A  10       1.000   2.000   3.000  1.00  0.00           O\n"
      "ATOM      8  CA  ALA A  11       1.000   2.000   3.000  1.00  0.00           C\n"
      "HETATM    9  OXT LIG A   1       1.000   2.000   3.000  1.00  0.00           O\n"
      "TER   \n"
      "ATOM     10  OXT ALA A   5       1.000   2.000   3.000  1.00  0.00           O"; // no trailing newline
  const std::string hf3Edge = lf::hf3WrittenAtoms(edge);
  check(lf::hf3WrittenAtoms("").empty(), "hf3WrittenAtoms empty");
  check(lf::hf3WrittenAtoms("\n\n\n").empty(), "hf3WrittenAtoms newlines only");
  const std::string hf3Crlf = lf::hf3WrittenAtoms(
      "ATOM      1  OXT ALA A   1       0.000   0.000   0.000  1.00  0.00           O\r\n"
      "ATOM      2  CA  ALA A   2       0.000   0.000   0.000  1.00  0.00           C\r\n");
  check(fnv1a(hf3Edge) == 0x0e52f7e21225e541ULL, "hash hf3Edge");
  check(fnv1a(hf3Crlf) == 0xeb2fa2f3f49d0382ULL, "hash hf3Crlf");
  check(fnv1aLines(lf::pdbLinkRecords(
            {"ATOM      1  SG  CYS A  10      10.000  20.000  30.000  1.00  0.00           S",
             "ATOM      2  SG  CYS A  25      12.000  20.000  30.000  1.00  0.00           S"},
            {{{"A", 10, "SG"}, {"A", 25, "SG"}}})) == 0xad80ad3daaa1ecdfULL,
        "hash pdbLinkRecords");
}

}  // namespace

int main() {
  testPadAndFixed();
  testLinkRecords();
  testPdbWriters();
  std::printf("ALL CHECKS PASSED (%d checks)\n", gChecks);
  return 0;
}
