// Regression test for HelixFold3 terminal-atom filtering (pdb.h / af3_export.h):
// 1. 5-digit and negative authored residue numbers (9999/10000, 10000/10001, -1000/-999, non-monotonic [20, 10])
// 2. >62 chains where single-character PDB chain letters wrap ('A' reused at chain 63)
// 3. Direct hf3WrittenAtoms(pdb) parity on 5-digit residues and TER-separated wrapped chains
#include "pdb.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

int gChecks = 0;

void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void setAtom(lf::Batch& b, int tok, int slot, const char* name, int elem) {
  const size_t idx = (size_t)tok * (size_t)b.dense + (size_t)slot;
  b.predDenseAtomMask[idx] = 1.f;
  b.refElement[idx] = elem;
  for (int c = 0; c < 4; ++c) b.displayAtomNameChars[idx * 4 + c] = 0;
  for (int c = 0; c < 4 && name[c]; ++c) b.displayAtomNameChars[idx * 4 + c] = (int)(unsigned char)name[c] - 32;
}

std::vector<std::pair<int, int>> findTerminalAtoms(const std::string& pdb, const lf::Batch& b, const std::string& atom) {
  std::vector<std::pair<int, int>> out;
  for (size_t at = 0; at < pdb.size();) {
    size_t nl = pdb.find('\n', at);
    if (nl == std::string::npos) nl = pdb.size();
    std::string line = pdb.substr(at, nl - at);
    at = nl + 1;
    if (line.size() >= 38 && line.compare(0, 6, "ATOM  ") == 0) {
      std::string nm = line.substr(12, 4);
      while (!nm.empty() && nm.front() == ' ') nm.erase(nm.begin());
      while (!nm.empty() && nm.back() == ' ') nm.pop_back();
      if (nm == atom) {
        int slot = (int)std::stof(line.substr(30, 8));
        int tok = slot / b.dense;
        int res = std::stoi(line.substr(22, 8));
        out.emplace_back(b.asymId[tok], res);
      }
    }
  }
  return out;
}

lf::Batch makeTwoResBatch(const std::string& kind, const std::string& seq, int r0, int r1, const char* termAtom) {
  lf::Batch b;
  b.tokens = 2;
  b.dense = 2;
  b.atomCount = 4;
  b.sequence = seq;
  b.chainKinds = {kind};
  b.chainOfResidue = {0, 0};
  b.residueOfToken = {0, 1};
  b.asymId = {1, 1};
  b.residueIndex = {r0, r1};
  b.predDenseAtomMask.assign(4, 0.f);
  b.refElement.assign(4, 6);
  b.displayAtomNameChars.assign(16, 0);
  for (int t = 0; t < 2; ++t) {
    setAtom(b, t, 0, "CA", 6);
    setAtom(b, t, 1, termAtom, 8);
  }
  return b;
}

void testNumbering() {
  struct Case { const char* kind; const char* seq; const char* atom; int r0; int r1; int expectRes; const char* label; };
  const Case cases[] = {
      {"protein", "AC", "OXT", 9998, 9999, 9999, "protein [9998,9999] control"},
      {"protein", "AC", "OXT", 9999, 10000, 10000, "protein [9999,10000] 5-digit boundary"},
      {"protein", "AC", "OXT", 10000, 10001, 10001, "protein [10000,10001] 5-digit both"},
      {"protein", "AC", "OXT", -1000, -999, -999, "protein [-1000,-999] 5-char negative"},
      {"protein", "AC", "OXT", 20, 10, 10, "protein [20,10] non-monotonic authored"},
      {"rna", "AC", "OP3", 9999, 10000, 9999, "rna [9999,10000] 5-digit boundary"},
      {"rna", "AC", "OP3", 10000, 10001, 10000, "rna [10000,10001] 5-digit both"},
      {"dna", "AC", "OP3", 9999, 10000, 9999, "dna [9999,10000] 5-digit boundary"},
      {"dna", "AC", "OP3", 20, 10, 20, "dna [20,10] non-monotonic authored"},
  };
  for (const auto& c : cases) {
    lf::Batch b = makeTwoResBatch(c.kind, c.seq, c.r0, c.r1, c.atom);
    const std::string pdb = lf::pdbTemplateText(b, nullptr, nullptr, true);
    const auto got = findTerminalAtoms(pdb, b, c.atom);
    const std::vector<std::pair<int, int>> want = {{1, c.expectRes}};
    check(got == want, c.label);

    // Direct hf3WrittenAtoms(pdb) also handles all increasing 5-digit and negative cases.
    if (c.r0 < c.r1) {
      const std::string raw = lf::pdbTemplateText(b, nullptr, nullptr, false);
      const std::string filt = lf::hf3WrittenAtoms(raw);
      check(findTerminalAtoms(filt, b, c.atom) == want, c.label);
    }
  }
}

void testWrappedChains63() {
  // 62 two-residue chains ("AC") + chain 63 one-residue chain ("G") whose single-char PDB letter wraps back to 'A'.
  lf::Batch b;
  const int nChains = 63;
  b.dense = 2;
  int tok = 0;
  for (int c = 0; c < nChains; ++c) {
    b.chainKinds.push_back("protein");
    const int len = (c == nChains - 1) ? 1 : 2;
    for (int r = 0; r < len; ++r) {
      b.sequence.push_back(len == 1 ? 'G' : (r == 0 ? 'A' : 'C'));
      b.chainOfResidue.push_back(c);
      b.residueOfToken.push_back(tok);
      b.asymId.push_back(c + 1);
      b.residueIndex.push_back(r + 1);
      ++tok;
    }
  }
  b.tokens = tok;
  b.atomCount = tok * b.dense;
  b.predDenseAtomMask.assign((size_t)b.atomCount, 0.f);
  b.refElement.assign((size_t)b.atomCount, 6);
  b.displayAtomNameChars.assign((size_t)b.atomCount * 4, 0);
  for (int t = 0; t < b.tokens; ++t) {
    setAtom(b, t, 0, "CA", 6);
    setAtom(b, t, 1, "OXT", 8);
  }
  std::vector<std::pair<int, int>> want;
  for (int c = 1; c < nChains; ++c) want.emplace_back(c, 2);
  want.emplace_back(nChains, 1);

  const std::string pdbBatch = lf::pdbTemplateText(b, nullptr, nullptr, true);
  check(findTerminalAtoms(pdbBatch, b, "OXT") == want, "63 wrapped chains via pdbTemplateText(hf3TerminalOnly=true)");

  const std::string pdbStr = lf::hf3WrittenAtoms(lf::pdbTemplateText(b, nullptr, nullptr, false));
  check(findTerminalAtoms(pdbStr, b, "OXT") == want, "63 wrapped chains via hf3WrittenAtoms(TER-segmented)");
}

}  // namespace

int main() {
  testNumbering();
  testWrappedChains63();
  std::printf("OK (%d checks)\n", gChecks);
  return 0;
}
