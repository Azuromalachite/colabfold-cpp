// Standalone bit-exact parity + paired warm-ABBA benchmark for rfd4p/featurise/selection.h
// (pathMaskBool single-pass residue-run / multi-token index + derivedFast bitmask/run-cache).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "selection.h"

namespace ref_sel {
using namespace rfd4p::selection;
using namespace rfd4p::selection::query;
using namespace rfd4p::tables;
using std::string;
using std::vector;

inline vector<uint8_t> stockPathMaskBool(const rfd4p::atoms::AtomArray& a, const string& query) {
  const size_t n = a.n();
  vector<uint8_t> out(n, 0);
  const auto& chainIds = a.site.chainId;
  const auto& resNamesCol = a.site.resName;
  const auto& resIdsCol = a.site.resId;
  const auto& atomNamesCol = a.site.atomName;

  vector<string> tokens;
  {
    string buf;
    int depth = 0;
    for (const char ch : query) {
      if (ch == '[') ++depth;
      else if (ch == ']') --depth;
      if (ch == ',' && depth == 0) { tokens.push_back(buf); buf.clear(); } else { buf += ch; }
    }
    tokens.push_back(buf);
  }
  auto hasStar = [](const vector<Field>& fs) {
    for (const Field& f : fs) if (f.star) return true;
    return false;
  };
  bool allSet = false;
  for (string token : tokens) {
    token = trim(token);
    if (token.empty()) continue;
    vector<string> parts;
    {
      size_t from = 0;
      while (true) {
        const size_t slash = token.find('/', from);
        parts.push_back(token.substr(from, slash == string::npos ? string::npos : slash - from));
        if (slash == string::npos) break;
        from = slash + 1;
      }
    }
    while (parts.size() < 5) parts.push_back("*");
    const vector<Field> chains = parseField(parts[0], false), resNames = parseField(parts[1], false),
                        resIds = parseField(parts[2], true), atomNames = parseField(parts[3], false),
                        trans = parseField(parts[4], false);
    if (allSet) continue;
    bool transOk = false;
    for (const Field& f : trans) if (f.star || f.s == "1") { transOk = true; break; }
    if (!transOk) continue;
    const bool anyChain = hasStar(chains), anyResName = hasStar(resNames),
               anyResId = hasStar(resIds), anyAtom = hasStar(atomNames);
    if (anyChain && anyResName && anyResId && anyAtom) {
      std::fill(out.begin(), out.end(), (uint8_t)1);
      allSet = true;
      continue;
    }
    for (size_t i = 0; i < n; ++i) {
      if (out[i]) continue;
      if (!anyChain) {
        bool ok = false;
        for (const Field& f : chains) if (chainIds[i] == f.s) { ok = true; break; }
        if (!ok) continue;
      }
      if (!anyResName) {
        bool ok = false;
        for (const Field& f : resNames) if (resNamesCol[i] == f.s) { ok = true; break; }
        if (!ok) continue;
      }
      if (!anyResId) {
        const long long rid = (long long)resIdsCol[i];
        bool ok = false;
        for (const Field& f : resIds)
          if (f.isRange ? (rid >= f.id && rid <= f.hi) : (rid == f.id)) { ok = true; break; }
        if (!ok) continue;
      }
      if (!anyAtom) {
        bool ok = false;
        for (const Field& f : atomNames) if (atomNamesCol[i] == f.s) { ok = true; break; }
        if (!ok) continue;
      }
      out[i] = 1;
    }
  }
  return out;
}

inline vector<uint8_t> stockDerivedBool(const rfd4p::atoms::AtomArray& a, const string& name) {
  const size_t n = a.n();
  const vector<int>& ct = a.site.chainType;
  const vector<string>& rn = a.site.resName;
  const vector<string>& an = a.site.atomName;
  auto typeIn = [&](const std::unordered_set<int>& types) {
    vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = types.count(ct[i]) ? 1 : 0;
    return out;
  };
  auto named = [&](std::initializer_list<const std::unordered_set<string>*> sets,
                   std::initializer_list<const string*> extra, int maskedType) {
    vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
      bool hit = false;
      for (auto* s : sets) hit = hit || s->count(rn[i]);
      for (auto* e : extra) hit = hit || rn[i] == *e;
      if (maskedType >= 0) hit = hit || (rn[i] == Q_MASKED && ct[i] == maskedType);
      out[i] = hit ? 1 : 0;
    }
    return out;
  };
  auto backbone = [&](const char* polymer, const std::unordered_set<string>& bb, bool inside) {
    const vector<uint8_t> p = stockDerivedBool(a, polymer);
    vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = (p[i] && (bb.count(an[i]) > 0) == inside) ? 1 : 0;
    return out;
  };
  if (name == "is_protein") return typeIn(Q_PROTEIN_CHAIN_TYPES);
  if (name == "is_nucleic_acid") return typeIn(Q_NUCLEIC_CHAIN_TYPES);
  if (name == "is_polymer") return typeIn(Q_POLYMER_CHAIN_TYPES);
  if (name == "is_ligand") return typeIn(Q_NON_POLYMER_CHAIN_TYPES);
  if (name == "is_standard_aa") return named({&Q_STANDARD_AA}, {}, -1);
  if (name == "is_standard_unknown_or_masked_aa") return named({&Q_STANDARD_AA}, {&Q_UNKNOWN_AA}, Q_CHAIN_POLYPEPTIDE_L);
  if (name == "is_protein_backbone") return backbone("is_protein", Q_PROTEIN_BACKBONE_ATOM_NAMES, true);
  if (name == "is_protein_sidechain") return backbone("is_protein", Q_PROTEIN_BACKBONE_ATOM_NAMES, false);
  if (name == "is_tip_atom") {
    vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
      auto it = Q_TIP_ATOM_NAMES.find(rn[i]);
      out[i] = (it != Q_TIP_ATOM_NAMES.end() && it->second.count(an[i])) ? 1 : 0;
    }
    return out;
  }
  return {};
}
}  // namespace ref_sel

static rfd4p::atoms::AtomArray makeComplex(int nChains, int resPerChain) {
  rfd4p::atoms::AtomArray a;
  const char* aas[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "MSK"};
  const char* atoms[] = {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"};
  for (int c = 0; c < nChains; ++c) {
    const std::string cid(1, (char)('A' + (c % 26)));
    const int ctype = (c % 5 == 4) ? rfd4p::tables::Q_CHAIN_RNA : rfd4p::tables::Q_CHAIN_POLYPEPTIDE_L;
    for (int r = 1; r <= resPerChain; ++r) {
      const std::string rn = (ctype == rfd4p::tables::Q_CHAIN_RNA) ? ((r & 1) ? "A" : "G") : aas[(r + c) % 22];
      const int nAt = (rn == "GLY") ? 4 : 9;
      for (int k = 0; k < nAt; ++k) {
        a.site.chainId.push_back(cid);
        a.site.resName.push_back(rn);
        a.site.resId.push_back(r);
        a.site.atomName.push_back(atoms[k]);
        a.site.chainType.push_back(ctype);
        a.site.insCode.push_back("");
        a.site.element.push_back("C");
        a.site.charge.push_back(0);
        a.site.x.push_back(0.0); a.site.y.push_back(0.0); a.site.z.push_back(0.0);
        a.site.occupancy.push_back(1.0);
        a.site.bFactor.push_back(20.0);
        a.site.n += 1;
      }
    }
  }
  return a;
}

int main(int argc, char** argv) {
  const bool doBench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  const auto a = makeComplex(8, 250);  // ~17,500 atoms

  std::string multi120;
  for (int r = 1; r <= 120; ++r) {
    if (!multi120.empty()) multi120 += ",";
    multi120 += (r & 1 ? "A/*/" : "B/*/") + std::to_string(r * 2) + "/*";
  }
  std::string multiAtoms;
  for (int r = 1; r <= 60; ++r) {
    if (!multiAtoms.empty()) multiAtoms += ",";
    multiAtoms += "C/*/" + std::to_string(r * 3) + "/[N,CA,C,O]";
  }

  const std::vector<std::string> queries = {
      "*/*/*/*/*",
      "A/*/*/*",
      "A/[ALA,GLY,VAL,LEU,ILE,PHE,TRP]/[1-80,120-200]/[N,CA,C,O]",
      "[A,B,C,D]/*/[50-100,150-220]/*",
      "*/*/*/CA",
      "A/*/[10-5]/*",   // inverted range -> empty
      "A/*/1/*/2",    // trans != 1 -> empty
      multi120,
      multiAtoms,
      "A/*/1/*, */*/*/*/*",  // allSet after first token
  };

  size_t diffs = 0;
  for (const auto& q : queries) {
    const auto ref = ref_sel::stockPathMaskBool(a, q);
    const auto opt = rfd4p::selection::query::pathMaskBool(a, q);
    if (ref != opt) {
      ++diffs;
      std::fprintf(stderr, "DIFF pathMaskBool query='%s'\n", q.substr(0, 60).c_str());
    }
  }

  // Verify syntax error parity even after a wildcard allSet token.
  bool threw = false;
  try { (void)rfd4p::selection::query::pathMaskBool(a, "*/*/*/*/*, A/*/notanint/*"); } catch (const std::exception&) { threw = true; }
  if (!threw) { ++diffs; std::fprintf(stderr, "DIFF failed to throw on syntax error after wildcard\n"); }

  const std::vector<std::string> derivedNames = {
      "is_protein", "is_nucleic_acid", "is_polymer", "is_ligand",
      "is_standard_aa", "is_standard_unknown_or_masked_aa",
      "is_protein_backbone", "is_protein_sidechain", "is_tip_atom",
  };
  for (const auto& nm : derivedNames) {
    const auto ref = ref_sel::stockDerivedBool(a, nm);
    const auto opt = rfd4p::selection::query::detail::derivedFast(a, nm);
    if (!opt || opt->bArr != ref) {
      ++diffs;
      std::fprintf(stderr, "DIFF derivedFast name='%s'\n", nm.c_str());
    }
  }

  if (diffs != 0) {
    std::fprintf(stderr, "FAIL selection_path_derived_perf_parity_test: DIFFS=%zu\n", diffs);
    return 1;
  }
  std::printf("PASS selection_path_derived_perf_parity_test DIFFS=0\n");

  if (doBench) {
    auto benchPair = [&](const char* label, auto fnRef, auto fnOpt, int iters) {
      volatile size_t sink = fnRef() + fnOpt();
      (void)sink;
      double sumRef = 0, sumOpt = 0;
      for (int blk = 0; blk < 3; ++blk) {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += fnRef();
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += fnOpt();
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += fnOpt();
        auto t3 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) sink += fnRef();
        auto t4 = std::chrono::steady_clock::now();
        sumRef += std::chrono::duration<double, std::milli>((t1 - t0) + (t4 - t3)).count() * 0.5;
        sumOpt += std::chrono::duration<double, std::milli>((t2 - t1) + (t3 - t2)).count() * 0.5;
      }
      std::printf("BENCH %-28s ref_ms=%.2f opt_ms=%.2f speedup=%.2fx\n",
                  label, sumRef / 3.0, sumOpt / 3.0, sumRef / sumOpt);
    };

    benchPair("pathMask_multi120",
              [&] { return ref_sel::stockPathMaskBool(a, multi120).size(); },
              [&] { return rfd4p::selection::query::pathMaskBool(a, multi120).size(); }, 30);
    benchPair("pathMask_single_range_bb",
              [&] { return ref_sel::stockPathMaskBool(a, queries[2]).size(); },
              [&] { return rfd4p::selection::query::pathMaskBool(a, queries[2]).size(); }, 200);
    benchPair("derivedFast_suite",
              [&] {
                size_t s = 0;
                for (const auto& nm : derivedNames) s += ref_sel::stockDerivedBool(a, nm).size();
                return s;
              },
              [&] {
                size_t s = 0;
                for (const auto& nm : derivedNames) s += rfd4p::selection::query::detail::derivedFast(a, nm)->bArr.size();
                return s;
              }, 80);
  }
  return 0;
}
