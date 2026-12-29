// Offline parity and benchmark test for rfd4p/featurise/selection.h.
// Portable C++17 (zero POSIX headers, zero SIMD).
//
// Compile & run:
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread -I featurise rfd4p/featurise/selection_perf_parity_test.cpp -o selection_perf_parity_test
//   ./selection_perf_parity_test            # verify parity digest + edge checks
//   ./selection_perf_parity_test --bench    # print warm-median timings
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "selection.h"

static uint64_t fnvBytes(uint64_t h, const void* p, size_t n) {
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
  return h;
}
static uint64_t fnvStr(uint64_t h, const std::string& s) {
  h = fnvBytes(h, s.data(), s.size());
  const unsigned char sep = 0xff;
  return fnvBytes(h, &sep, 1);
}
static uint64_t fnvDouble(uint64_t h, double d) {
  if (std::isnan(d)) d = std::numeric_limits<double>::quiet_NaN();
  else if (d == 0.0) d = 0.0;
  return fnvBytes(h, &d, sizeof(d));
}
static uint64_t fnvQ(uint64_t h, const rfd4p::selection::query::Q& q) {
  const uint8_t t = static_cast<uint8_t>(q.t);
  h = fnvBytes(h, &t, 1);
  if (q.t == rfd4p::selection::query::Q::NUM) h = fnvDouble(h, q.d);
  else if (q.t == rfd4p::selection::query::Q::STR) h = fnvStr(h, q.s);
  return h;
}
static uint64_t fnvVal(uint64_t h, const rfd4p::selection::query::Val& v) {
  const uint8_t k = static_cast<uint8_t>(v.k);
  h = fnvBytes(h, &k, 1);
  if (v.k == rfd4p::selection::query::Val::SC) return fnvQ(h, v.sc);
  if (v.k == rfd4p::selection::query::Val::ARR) {
    const uint64_t sz = v.arr.size();
    h = fnvBytes(h, &sz, sizeof(sz));
    for (const auto& q : v.arr) h = fnvQ(h, q);
    return h;
  }
  const uint64_t sz = v.list.size();
  h = fnvBytes(h, &sz, sizeof(sz));
  for (const auto& e : v.list) h = fnvVal(h, e);
  return h;
}

static rfd4p::atoms::AtomArray makeRealisticComplex() {
  using namespace rfd4p::tables;
  rfd4p::atoms::AtomArray a;
  auto addAtom = [&](const char* chain, const char* chainIid, int molId, int chainType, int resId,
                     const char* ins, const char* resName, const char* atomName, const char* elem,
                     int z, double x, double y, double zc, double occ, double bf, int het, int isPoly) {
    a.site.chainId.emplace_back(chain);
    a.ids.chainIid.emplace_back(chainIid);
    a.ids.moleculeId.push_back(molId);
    a.site.chainType.push_back(chainType);
    a.site.resId.push_back(resId);
    a.site.authSeqId.push_back(resId);
    a.site.insCode.emplace_back(ins);
    a.site.resName.emplace_back(resName);
    a.site.atomName.emplace_back(atomName);
    a.site.element.emplace_back(elem);
    a.site.atomicNumber.push_back(z);
    a.site.x.push_back(x);
    a.site.y.push_back(y);
    a.site.z.push_back(zc);
    a.site.occupancy.push_back(occ);
    a.site.bFactor.push_back(bf);
    a.site.charge.push_back(0);
    a.site.hetero.push_back(het);
    a.site.isPolymer.push_back(isPoly);
    a.site.labelAltId.emplace_back("");
    a.site.chemCompType.emplace_back(isPoly ? "L-PEPTIDE LINKING" : "NON-POLYMER");
    a.site.atomId.push_back(static_cast<int>(a.site.x.size()));
    a.atomId.push_back(static_cast<int>(a.site.x.size()) - 1);
  };

  static const char* kAA[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  static const char* kBB[4] = {"N", "CA", "C", "O"};
  static const char* kSC[4] = {"CB", "CG", "OD1", "NE2"};
  static const char* kTip[2] = {"CZ", "NZ"};
  // Two protein chains: A (140 residues), B (140 residues)
  for (int ch = 0; ch < 2; ++ch) {
    const char* cid = ch == 0 ? "A" : "B";
    const char* ciid = ch == 0 ? "A_1" : "B_1";
    for (int r = 1; r <= 140; ++r) {
      const char* rn = kAA[(r + ch * 7) % 20];
      const char* ins = (r == 50) ? "A" : "";
      for (int k = 0; k < 4; ++k) {
        const double occ = (r % 17 == 0 && k == 2) ? 0.5 : 1.0;
        const double zc = (ch == 1 && r == 13 && k == 1) ? std::numeric_limits<double>::quiet_NaN() : (r * 0.3 + k);
        addAtom(cid, ciid, ch, CT_POLYPEPTIDE_L, r, ins, rn, kBB[k], k == 0 ? "N" : (k == 3 ? "O" : "C"),
                k == 0 ? 7 : (k == 3 ? 8 : 6), r * 1.1 + k * 0.5, ch * 12.0 + k, zc, occ, 15.0 + (r % 40) * 0.8, 0, 1);
      }
      for (int k = 0; k < 4; ++k) {
        const char* an = (k == 3 && (r % 5 == 0)) ? kTip[r % 2] : kSC[k];
        const char* el = (an[0] == 'N') ? "N" : (an[0] == 'O' ? "O" : "C");
        const int zz = el[0] == 'N' ? 7 : (el[0] == 'O' ? 8 : 6);
        const double occ = (r % 23 == 0 && k == 3) ? 0.0 : 1.0;
        addAtom(cid, ciid, ch, CT_POLYPEPTIDE_L, r, ins, rn, an, el, zz,
                r * 1.1 + k * 0.9, ch * 12.0 - k, r * 0.3 - k, occ, 20.0 + (r % 30) * 1.2, 0, 1);
      }
    }
  }
  // RNA chain C (20 residues, 6 atoms each)
  static const char* kRNA[4] = {"A", "C", "G", "U"};
  static const char* kRAt[6] = {"P", "O5'", "C5'", "C3'", "O3'", "N1"};
  for (int r = 1; r <= 20; ++r) {
    for (int k = 0; k < 6; ++k) {
      addAtom("C", "C_1", 2, Q_CHAIN_RNA, r, "", kRNA[r % 4], kRAt[k], k == 0 ? "P" : (kRAt[k][0] == 'O' ? "O" : (kRAt[k][0] == 'N' ? "N" : "C")),
              k == 0 ? 15 : (kRAt[k][0] == 'O' ? 8 : (kRAt[k][0] == 'N' ? 7 : 6)),
              r * 2.0 + k, 30.0, r * 0.5, 1.0, 25.0 + k, 0, 1);
    }
  }
  // DNA chain D (15 residues, 6 atoms each)
  static const char* kDNA[4] = {"DA", "DC", "DG", "DT"};
  for (int r = 1; r <= 15; ++r) {
    for (int k = 0; k < 6; ++k) {
      addAtom("D", "D_1", 3, Q_CHAIN_DNA, r, "", kDNA[r % 4], kRAt[k], k == 0 ? "P" : (kRAt[k][0] == 'O' ? "O" : (kRAt[k][0] == 'N' ? "N" : "C")),
              k == 0 ? 15 : (kRAt[k][0] == 'O' ? 8 : (kRAt[k][0] == 'N' ? 7 : 6)),
              r * 2.0 + k, 40.0, r * 0.5, 1.0, 22.0 + k, 0, 1);
    }
  }
  // Ligand chain E (20 atoms) + masked residue
  for (int i = 0; i < 20; ++i) {
    addAtom("E", "E_1", 4, CT_NON_POLYMER, 1, "", "LIG", i % 3 == 0 ? "O1" : "C1", i % 3 == 0 ? "O" : "C",
            i % 3 == 0 ? 8 : 6, i * 0.8, 50.0, i * 0.4, 1.0, 12.0 + i, 1, 0);
  }
  addAtom("A", "A_2", 0, CT_POLYPEPTIDE_L, 141, "", Q_MASKED.c_str(), "CA", "C", 6, 1.0, 2.0, 3.0, 1.0, 30.0, 0, 1);
  // Make sure every chainId/resId/insCode matches atom count
  a.site.n = a.site.x.size();
  const size_t n = a.n();
  // Bonds along backbone of chain A
  for (size_t i = 0; i + 1 < n && i < 200; ++i) {
    if (i % 4 != 3) a.bonds.push_back({static_cast<int>(i), static_cast<int>(i + 1), 1});
  }
  // Annotations for sa_mask tests
  std::vector<double> coords3(n * 3, std::numeric_limits<double>::quiet_NaN());
  for (size_t i = 0; i < n; i += 5) coords3[i * 3] = 1.0;
  a.ann.floats["condition_coordinate_1_atom"] = std::move(coords3);
  std::vector<std::string> seqAnn(n, Q_MASKED);
  for (size_t i = 0; i < n; i += 3) seqAnn[i] = "ALA";
  a.ann.strings["condition_sequence_1_residue"] = std::move(seqAnn);
  std::vector<std::string> cath(n, "x.x.x.x");
  for (size_t i = 0; i < n; i += 11) cath[i] = "1.10.8.10";
  a.ann.strings["condition_cath-label_1_residue"] = std::move(cath);
  std::vector<int> expMin(n, -1);
  for (size_t i = 0; i < n; i += 7) expMin[i] = 10;
  a.ann.ints["annotation_expsegmin_1_residue"] = std::move(expMin);
  std::vector<double> seqProb(n, std::numeric_limits<double>::quiet_NaN());
  for (size_t i = 0; i < n; i += 4) seqProb[i] = 0.25;
  a.ann.floats["condition_sequence-probability-ALA_1_residue"] = std::move(seqProb);
  return a;
}

template <class Fn>
static double benchMed(Fn&& fn, int warm = 2, int iters = 7) {
  for (int i = 0; i < warm; ++i) fn();
  std::vector<double> ts;
  ts.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  using namespace rfd4p::selection;
  using namespace rfd4p::selection::query;

  const auto a = makeRealisticComplex();
  const std::vector<std::string> queries = {
      "sel('A/*/[1-50,60-80,100,120-110]/[CA,CB,N,C,O]/1, B/*/[10-40]/CA')",
      "sel('*/[ALA,GLY,VAL,LEU,ILE,SER,THR,ASP,GLU,LYS,ARG,PHE,TYR,TRP,HIS]/*/[CA,CB,CG,CZ,NZ]')",
      "sel('A/*/[1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39]/*')",
      "sel('C/*/*/P') | sel('D/*/*/P')",
      "sel('A/*/10/CA/2')",
      "is_protein & is_protein_backbone & (b_factor >= 18.0) & (b_factor <= 42.0)",
      "is_standard_unknown_or_masked_aa & ~is_protein_sidechain",
      "res_name in ['ALA','GLY','VAL','LEU','ILE','SER','THR','ASP','GLU','LYS','ARG','PHE','TYR','TRP','HIS']",
      "res_id in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,25,30,35,40,45,50]",
      "res_id in [5, 6, '7', 8, 9, 10, 11, 12, 13, 14]",
      "res_id not in [1,2,3,4,5,6,7,8,9,10]",
      "10 <= res_id <= 60 and chain_id == 'A'",
      "(is_rna_backbone or is_dna_backbone or is_ligand) and not has_nan_coord()",
      "has_bonds() | is_tip_atom | res_has_tip_atom",
      "is_res_start | is_chain_start | is_token_start",
      "(res_min_occupancy > 0.5) & (token_min_occupancy >= 0.5)",
      "apply_and_spread('residue', occupancy, 'min') > 0.2",
      "apply_and_spread('token', b_factor, 'max') < 45.0",
      "apply_and_spread('chain', b_factor, 'mean') > 20.0",
      "apply_and_spread('molecule', b_factor, 'sum') > 100.0",
      "apply_and_spread('system', occupancy, 'all') | apply_and_spread('system', is_tip_atom, 'any')",
      "within_chain_res_idx >= 10",
      "sa_mask('C_CRD') | sa_mask('C_SEQ') | sa_mask('C_CATH') | sa_mask('C_SEQ_PROB_ALA')",
      "sa_mask('S_SEGMIN') & (x > 5.0)",
      "(0x10 == 16) and (0o10 == 8) and (0b101 == 5) and (1_000.0e-1 == 100.0)",
      "('a' 'b' r'\\n' \"c\\nd\" != 'z') and (True and not False and (None == None))",
      "not (chain_id == 'E') and (res_id != -1) and (+1 == -(-1))",
  };

  uint64_t h = 14695981039346656037ULL;
  // splitTopLevel + trim + jsString edge cases
  {
    auto p1 = splitTopLevel("A/*/[1-3,7]/*,'x''y',\"a\\\"b\",(1,2)", ',');
    for (const auto& s : p1) h = fnvStr(h, trim(s));
    h = fnvStr(h, trim("   \t\n  hello world   \r\n"));
    h = fnvStr(h, trim(std::string(200, ' ') + "mid" + std::string(200, ' ')));
    h = fnvStr(h, trim("      "));
    h = fnvStr(h, trim(""));
    h = fnvStr(h, jsString(Q::num(-0.0)));
    h = fnvStr(h, jsString(Q::num(std::numeric_limits<double>::quiet_NaN())));
    h = fnvStr(h, jsString(Q::num(std::numeric_limits<double>::infinity())));
    h = fnvStr(h, jsString(Q::num(-std::numeric_limits<double>::infinity())));
    h = fnvStr(h, jsString(Q::num(42.0)));
    h = fnvStr(h, jsString(Q::num(3.25)));
    h = fnvStr(h, jsString(Q::str("abc")));
    h = fnvStr(h, jsString(Q{}));
    h = fnvStr(h, jsString(Q::obj()));
  }
  // Evaluate all queries and hash full Val + bool mask
  for (const auto& q : queries) {
    const Node tree = Parser(q).parse();
    const Val v = evaluate(tree, a);
    h = fnvVal(h, v);
    const auto mask = ensureBool(v, a.n());
    h = fnvBytes(h, mask.data(), mask.size());
  }
  // Extra NaN / -0.0 membership edge cases
  {
    const std::string nanQ = "z in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]";
    const Val v = evaluate(Parser(nanQ).parse(), a);
    h = fnvVal(h, v);
    // Negative-zero equality against +0.0
    const std::string nzQ = "-0.0 in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]";
    h = fnvVal(h, evaluate(Parser(nzQ).parse(), a));
    // Mixed str+num scalar `in` (does NOT coerce)
    const std::string mixScQ = "7 in [5, 6, '7', 8, 9, 10, 11, 12, 13]";
    h = fnvVal(h, evaluate(Parser(mixScQ).parse(), a));
    // Negative range in sel
    const std::string negSel = "sel('A/*/[10-5,-3--1]/CA')";
    h = fnvVal(h, evaluate(Parser(negSel).parse(), a));
  }
  // Error-path parity checks
  auto expectThrow = [&](const char* expr, int kind) {
    bool threw = false;
    try {
      const Node tree = Parser(expr).parse();
      (void)evaluate(tree, a);
    } catch (const SyntaxError&) {
      threw = (kind == 1);
    } catch (const Error&) {
      threw = (kind == 2);
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL: expected throw kind %d on: %s\n", kind, expr);
      return 1;
    }
    return 0;
  };
  int errs = 0;
  errs += expectThrow("sel('A'", 1);
  errs += expectThrow("b'abc'", 2);
  errs += expectThrow("1+2j", 2);
  errs += expectThrow("unknown_col == 1", 2);
  errs += expectThrow("res_id is None", 2);
  errs += expectThrow("apply_and_spread('atom', occupancy, 'min')", 2);
  errs += expectThrow("apply_and_spread('residue', occupancy, 'bogus')", 2);
  errs += expectThrow("sa_mask('not_a_condition')", 2);
  errs += expectThrow("1 in 2", 2);
  if (errs) return 1;

  std::printf("DIGEST=%016llx ATOMS=%zu QUERIES=%zu\n",
              static_cast<unsigned long long>(h), a.n(), queries.size());
  if (!bench) return 0;

  // Focused benchmarks
  const std::vector<std::string> pathQueries = {
      "A/*/[1-50,60-80,100,120-110]/[CA,CB,N,C,O]/1, B/*/[10-40]/CA",
      "*/[ALA,GLY,VAL,LEU,ILE,SER,THR,ASP,GLU,LYS,ARG,PHE,TYR,TRP,HIS]/*/[CA,CB,CG,CZ,NZ]",
      "A/*/[1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39]/*",
  };
  const std::vector<std::string> spreadQueries = {
      "apply_and_spread('residue', occupancy, 'min') > 0.2",
      "apply_and_spread('token', b_factor, 'max') < 45.0",
      "apply_and_spread('chain', b_factor, 'mean') > 20.0",
      "apply_and_spread('molecule', b_factor, 'sum') > 100.0",
      "apply_and_spread('system', occupancy, 'all') | apply_and_spread('system', is_tip_atom, 'any')",
  };
  const std::vector<std::string> isinQueries = {
      "res_name in ['ALA','GLY','VAL','LEU','ILE','SER','THR','ASP','GLU','LYS','ARG','PHE','TYR','TRP','HIS']",
      "res_id in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,25,30,35,40,45,50]",
      "res_id in [5, 6, '7', 8, 9, 10, 11, 12, 13, 14]",
  };
  const std::vector<std::string> derivedQueries = {
      "is_protein_backbone & ~is_protein_sidechain",
      "is_rna_backbone | is_dna_backbone",
      "res_min_occupancy > 0.5",
      "res_has_tip_atom",
      "within_chain_res_idx >= 10",
  };
  const std::vector<std::string> saQueries = {
      "C_CRD", "C_SEQ", "C_CATH", "C_SEQ_PROB_ALA", "S_SEGMIN",
  };
  std::vector<Node> spreadTrees, isinTrees, derivedTrees, allTrees;
  for (const auto& q : spreadQueries) spreadTrees.push_back(Parser(q).parse());
  for (const auto& q : isinQueries) isinTrees.push_back(Parser(q).parse());
  for (const auto& q : derivedQueries) derivedTrees.push_back(Parser(q).parse());
  for (const auto& q : queries) allTrees.push_back(Parser(q).parse());

  double tParse   = benchMed([&] { volatile size_t s = 0; for (int r = 0; r < 50; ++r) for (const auto& q : queries) s += Parser(q).parse().kids.size(); (void)s; });
  double tPath    = benchMed([&] { volatile size_t s = 0; for (int r = 0; r < 5; ++r) for (const auto& q : pathQueries) s += pathMask(a, q).size(); (void)s; });
  double tSpread  = benchMed([&] { volatile size_t s = 0; for (int r = 0; r < 2; ++r) for (const auto& t : spreadTrees) s += ensureBool(evaluate(t, a), a.n()).size(); (void)s; });
  double tIsin    = benchMed([&] { volatile size_t s = 0; for (int r = 0; r < 3; ++r) for (const auto& t : isinTrees) s += ensureBool(evaluate(t, a), a.n()).size(); (void)s; });
  double tDerived = benchMed([&] { volatile size_t s = 0; for (int r = 0; r < 3; ++r) for (const auto& t : derivedTrees) s += ensureBool(evaluate(t, a), a.n()).size(); (void)s; });
  double tSa      = benchMed([&] { volatile size_t s = 0; for (int r = 0; r < 5; ++r) for (const auto& q : saQueries) s += saMask(a, q).size(); (void)s; });
  double tAll     = benchMed([&] { volatile size_t s = 0; for (const auto& t : allTrees) s += ensureBool(evaluate(t, a), a.n()).size(); (void)s; });
  std::printf("  parse(x50)      : %7.3f ms\n", tParse);
  std::printf("  pathMask(x5)    : %7.3f ms\n", tPath);
  std::printf("  applySpread(x2) : %7.3f ms\n", tSpread);
  std::printf("  isin(x3)        : %7.3f ms\n", tIsin);
  std::printf("  derived(x3)     : %7.3f ms\n", tDerived);
  std::printf("  saMask(x5)      : %7.3f ms\n", tSa);
  std::printf("  evalAll(x1)     : %7.3f ms\n", tAll);
  return 0;
}
