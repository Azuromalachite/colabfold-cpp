// Bit-exact parity, edge-case, error-precedence, and ABBA perf test for lf::structuralLayout in featurise/af3_extras.h.
// Compile & run:
//   c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -Ifeaturise \
//     featurise/af3_extras_structural_perf_parity_test.cpp -o /tmp/af3_struct_test && /tmp/af3_struct_test
#include "af3_extras.h"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Independent reference matching the pre-optimization structuralLayout implementation verbatim.
lf::StructuralLayout refStructuralLayout(const lf::Batch& b) {
  static const std::set<std::string> PROTEIN_BACKBONE = {"N", "CA", "C", "O", "OXT"};
  static const std::set<std::string> NUCLEIC_BACKBONE = {"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5'", "C5'",
    "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "O5*", "C5*", "C4*", "O4*", "C3*", "O3*", "C2*", "O2*", "C1*", "O5T", "O3T"};
  static const std::vector<std::string> PBB = {"CA", "N", "C"}, PSC = {"CB"}, NBB = {"C4'", "C4*", "C1'", "C1*"},
    PUR = {"N9", "C4", "C8", "N7", "C5"}, PYR = {"N1", "C2", "C6", "C5", "C4"}, OTH = {"C1'", "C1*", "N9", "N1"};
  lf::StructuralLayout L;
  int dense = b.dense, residueTokens = b.tokens;
  for (int token = 0; token < residueTokens; ++token) {
    std::vector<int> live;
    for (int s = 0; s < dense; ++s) if (b.refMask[token * dense + s] != 0) live.push_back(s);
    if (live.empty()) continue;
    std::vector<std::string> names;
    for (int s : live) names.push_back(lf::atomNameAt(b, token, s));
    int r = b.residueOfToken[token];
    std::string kind;
    if (r >= 0) {
      int chain = r < (int)b.chainOfResidue.size() ? (int)b.chainOfResidue[r] : -1;
      if (chain < 0 || chain >= (int)b.chainKinds.size())
        throw std::runtime_error("structural tokens: no chain kind for token " + std::to_string(token) + "'s residue " + std::to_string(r));
      kind = b.chainKinds[chain];
    } else {
      if (token >= (int)b.isLigand.size()) throw std::runtime_error("structural tokens: token " + std::to_string(token) + " has no residue and no isLigand");
      kind = b.isLigand[token] ? "ligand" : b.isDna[token] ? "dna" : b.isRna[token] ? "rna" : "protein";
    }
    int restype = b.aatype[token];
    bool polymer = kind == "protein" ? restype <= 20 : (kind == "dna" || kind == "rna") ? (restype >= 22 && restype <= 30) : false;
    struct G { int role; std::vector<int> indices; std::vector<std::string> preference; };
    std::vector<G> groups;
    if (polymer && live.size() > 1) {
      const auto& set = kind == "protein" ? PROTEIN_BACKBONE : NUCLEIC_BACKBONE;
      std::vector<int> backbone, child;
      for (size_t i = 0; i < live.size(); ++i) (set.count(names[i]) ? backbone : child).push_back((int)i);
      int bbRole = kind == "protein" ? 1 : kind == "dna" ? 3 : 5, chRole = kind == "protein" ? 2 : kind == "dna" ? 4 : 6;
      const auto& bbCentre = kind == "protein" ? PBB : NBB;
      if (backbone.empty() || child.empty()) {
        std::vector<int> all;
        for (size_t i = 0; i < live.size(); ++i) all.push_back((int)i);
        groups.push_back({bbRole, all, bbCentre});
      } else {
        bool purine = restype == 22 || restype == 23 || restype == 26 || restype == 27;
        bool pyrimidine = restype == 24 || restype == 25 || restype == 28 || restype == 29;
        const auto& chCentre = kind == "protein" ? PSC : purine ? PUR : pyrimidine ? PYR : OTH;
        groups.push_back({bbRole, backbone, bbCentre});
        groups.push_back({chRole, child, chCentre});
      }
    } else {
      for (size_t i = 0; i < live.size(); ++i) groups.push_back({0, {(int)i}, {names[i]}});
    }
    for (auto& g : groups) {
      L.parent.push_back(token);
      L.role.push_back(g.role);
      std::vector<int> src;
      for (int i : g.indices) src.push_back(live[i]);
      L.sources.push_back(src);
      int chosen = 0;
      bool found = false;
      for (auto& wanted : g.preference) {
        for (size_t at = 0; at < g.indices.size(); ++at)
          if (names[g.indices[at]] == wanted) { chosen = (int)at; found = true; break; }
        if (found) break;
      }
      L.pseudoBetaSlot.push_back(chosen);
    }
  }
  int n = L.tokens = (int)L.parent.size();
  L.twin.assign(n, -1);
  std::map<int, std::vector<int>> members;
  for (int i = 0; i < n; ++i) members[L.parent[i]].push_back(i);
  for (auto& [p, g] : members) if (g.size() == 2) { L.twin[g[0]] = g[1]; L.twin[g[1]] = g[0]; }
  L.prevParent.assign(n, -1); L.nextParent.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    int token = L.parent[i];
    if (token - 1 >= 0 && b.asymId[token - 1] == b.asymId[token]) L.prevParent[i] = token - 1;
    if (token + 1 < residueTokens && b.asymId[token + 1] == b.asymId[token]) L.nextParent[i] = token + 1;
  }
  L.residueAtomGather.assign(residueTokens * dense, -1);
  for (int i = 0; i < n; ++i)
    for (size_t at = 0; at < L.sources[i].size(); ++at) L.residueAtomGather[L.parent[i] * dense + L.sources[i][at]] = i * dense + (int)at;
  L.residueRepToken.assign(residueTokens, 0);
  std::vector<char> seen(residueTokens, 0);
  for (int i = 0; i < n; ++i) if (!seen[L.parent[i]]) { L.residueRepToken[L.parent[i]] = i; seen[L.parent[i]] = 1; }
  return L;
}

void assertEqual(const lf::StructuralLayout& a, const lf::StructuralLayout& b) {
  assert(a.tokens == b.tokens);
  assert(a.parent == b.parent);
  assert(a.role == b.role);
  assert(a.twin == b.twin);
  assert(a.prevParent == b.prevParent);
  assert(a.nextParent == b.nextParent);
  assert(a.pseudoBetaSlot == b.pseudoBetaSlot);
  assert(a.residueAtomGather == b.residueAtomGather);
  assert(a.residueRepToken == b.residueRepToken);
  assert(a.sources == b.sources);
}

void setAtomName(lf::Batch& b, int tok, int slot, const std::string& name) {
  b.refMask[(size_t)tok * (size_t)b.dense + (size_t)slot] = 1.f;
  for (size_t c = 0; c < 4 && c < name.size(); ++c) {
    int enc = (int)(unsigned char)name[c] - 32;
    if (enc <= 0) enc = 224;  // encodes NUL char (224 + 32 == 256 -> (char)0)
    b.refAtomNameChars[((size_t)tok * (size_t)b.dense + (size_t)slot) * 4u + c] = enc;
  }
}

lf::Batch makeBatch(int nProt, int nDna, int nRna, int nLig) {
  lf::Batch b;
  b.dense = 24;
  b.tokens = nProt + nDna + nRna + nLig;
  b.refMask.assign((size_t)b.tokens * (size_t)b.dense, 0.f);
  b.refAtomNameChars.assign((size_t)b.tokens * (size_t)b.dense * 4u, 0);
  b.residueOfToken.assign((size_t)b.tokens, -1);
  b.aatype.assign((size_t)b.tokens, 0);
  b.asymId.assign((size_t)b.tokens, 0);
  b.isLigand.assign((size_t)b.tokens, 0);
  b.isDna.assign((size_t)b.tokens, 0);
  b.isRna.assign((size_t)b.tokens, 0);
  b.chainKinds = {"protein", "dna", "rna", "ligand"};
  const std::vector<std::string> protAtoms = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "OXT"};
  const std::vector<std::string> nucAtoms = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'", "N9", "C8", "N7", "C5", "C4", "N1", "C2", "C6"};
  const std::vector<std::string> ligAtoms = {"C1", "C2", "N1", "O1", "S1", "C3"};

  int tok = 0;
  for (int i = 0; i < nProt; ++i, ++tok) {
    b.residueOfToken[tok] = (int)b.chainOfResidue.size();
    b.chainOfResidue.push_back(0);
    b.asymId[tok] = 1;
    b.aatype[tok] = i % 22;  // includes 0..20 (polymer) and 21 (non-polymer X)
    if (i == 0) {
      // Empty token (0 live atoms)
    } else if (i == 1) {
      // Single-atom polymer
      setAtomName(b, tok, 0, "CA");
    } else if (i == 2) {
      // Backbone-only polymer (GLY-like)
      setAtomName(b, tok, 0, "N"); setAtomName(b, tok, 1, "CA"); setAtomName(b, tok, 2, "C"); setAtomName(b, tok, 3, "O");
    } else if (i == 3) {
      // Sidechain-only polymer (no backbone)
      setAtomName(b, tok, 0, "CB"); setAtomName(b, tok, 1, "CG");
    } else {
      for (size_t s = 0; s < protAtoms.size(); ++s) setAtomName(b, tok, (int)s, protAtoms[s]);
    }
  }
  for (int i = 0; i < nDna; ++i, ++tok) {
    b.residueOfToken[tok] = (int)b.chainOfResidue.size();
    b.chainOfResidue.push_back(1);
    b.asymId[tok] = 2;
    b.aatype[tok] = 22 + (i % 9);  // purine, pyrimidine, and 30 (other)
    for (size_t s = 0; s < nucAtoms.size(); ++s) setAtomName(b, tok, (int)s, nucAtoms[s]);
  }
  for (int i = 0; i < nRna; ++i, ++tok) {
    b.residueOfToken[tok] = (int)b.chainOfResidue.size();
    b.chainOfResidue.push_back(2);
    b.asymId[tok] = 3;
    b.aatype[tok] = 22 + (i % 9);
    for (size_t s = 0; s < nucAtoms.size(); ++s) setAtomName(b, tok, (int)s, nucAtoms[s]);
  }
  for (int i = 0; i < nLig; ++i, ++tok) {
    b.asymId[tok] = 4 + (i / 10);
    if (i == 0) {
      // Free standard protein token (residueOfToken == -1, isLigand == 0)
      b.aatype[tok] = 0;
      setAtomName(b, tok, 0, "N"); setAtomName(b, tok, 1, "CA"); setAtomName(b, tok, 2, "CB");
    } else if (i == 1) {
      // Free RNA token with embedded NUL char in atom name
      b.isRna[tok] = 1; b.aatype[tok] = 26;
      setAtomName(b, tok, 0, "C4*"); setAtomName(b, tok, 1, std::string("A\0B", 3));
    } else {
      b.isLigand[tok] = 1; b.aatype[tok] = 31;
      for (size_t s = 0; s < ligAtoms.size(); ++s) setAtomName(b, tok, (int)s, ligAtoms[s]);
    }
  }
  return b;
}

}  // namespace

int main() {
  // 1. Edge cases & exact parity on mixed batch.
  {
    const lf::Batch b = makeBatch(30, 12, 12, 15);
    assertEqual(lf::structuralLayout(b), refStructuralLayout(b));
  }

  // 2. Error-path parity: invalid chain kind & missing isLigand.
  {
    lf::Batch b = makeBatch(2, 0, 0, 0);
    b.refMask[0] = 1.f;
    b.chainOfResidue[0] = 99;
    bool threw = false;
    try { (void)lf::structuralLayout(b); }
    catch (const std::runtime_error& e) { threw = std::string(e.what()).find("no chain kind") != std::string::npos; }
    assert(threw);
  }
  {
    lf::Batch b = makeBatch(0, 0, 0, 1);
    b.isLigand.clear();
    bool threw = false;
    try { (void)lf::structuralLayout(b); }
    catch (const std::runtime_error& e) { threw = std::string(e.what()).find("no isLigand") != std::string::npos; }
    assert(threw);
  }

  // 3. ABBA timing & bit-exact parity on realistic multichain workloads.
  struct Sz { int p, d, r, l; };
  for (Sz sz : std::vector<Sz>{{500, 50, 50, 50}, {1500, 150, 150, 100}}) {
    const lf::Batch b = makeBatch(sz.p, sz.d, sz.r, sz.l);
    const auto ref = refStructuralLayout(b);
    const auto opt = lf::structuralLayout(b);
    assertEqual(opt, ref);

    constexpr int REPS = 25;
    auto benchRef = [&]() {
      int sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) sink += refStructuralLayout(b).tokens;
      auto t1 = std::chrono::steady_clock::now();
      if (sink == -1) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    auto benchOpt = [&]() {
      int sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < REPS; ++i) sink += lf::structuralLayout(b).tokens;
      auto t1 = std::chrono::steady_clock::now();
      if (sink == -1) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    (void)benchRef(); (void)benchOpt();
    const double a1 = benchRef(), b1 = benchOpt(), b2 = benchOpt(), a2 = benchRef();
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("tokens=%4d -> %4d: orig=%.3f ms  opt=%.3f ms  speedup=%.2fx  (DIFFS=0)\n",
                b.tokens, opt.tokens, refMs, optMs, refMs / optMs);
  }

  std::printf("PASS af3_extras_structural_perf_parity_test\n");
  return 0;
}
