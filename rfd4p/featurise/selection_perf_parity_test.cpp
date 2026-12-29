// Regression, bit-exact parity, and ABBA perf test for rfd4p/featurise/selection.h:
//   1. splitTopLevel escaped-backslash quote termination bug fix
//   2. Bit-exact parity between fast typed evaluateFast/evalSelection and independent Q-boxing reference
//      across NaN, -0.0, mixed-type `in`/`not in`, chained comparisons, `sel(...)`, `sa_mask(...)`,
//      `apply_and_spread(...)`, empty AtomArray (n=0), and error paths
//   3. Paired ABBA benchmarks across realistic protein/ligand complexes (1,200..16,000 atoms)
//
// Compile & run:
//   c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -Ifeaturise \
//     rfd4p/featurise/selection_perf_parity_test.cpp -o /tmp/sel_perf && /tmp/sel_perf
#include "selection.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::selection;
using namespace rfd4p::selection::query;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Verbatim independent pre-optimization Q-boxing reference evaluator.
Val refEvaluate(const Node& node, const rfd4p::atoms::AtomArray& a, int depth = 0) {
  if (depth > MAX_QUERY_DEPTH) throw Error("selection query exceeds maximum evaluation depth");
  const size_t n = a.n();
  auto ev = [&](const Node& x) { return refEvaluate(x, a, depth + 1); };
  switch (node.k) {
    case Node::CONST: return scv(node.v);
    case Node::LIST:
    case Node::TUPLE: {
      Val v;
      v.k = Val::LIST;
      for (const Node& e : node.kids) v.list.push_back(ev(e));
      return v;
    }
    case Node::NAME: {
      auto v = attribute(a, node.id);
      if (!v) throw Error("Name '" + node.id + "' is not defined");
      return arrv(std::move(*v));
    }
    case Node::COMPARE: {
      Val left = ev(node.kids[0]);
      std::optional<Val> result;
      for (size_t j = 0; j < node.ops.size(); ++j) {
        const std::string& op = node.ops[j];
        Val right = ev(node.kids[j + 1]);
        Val r;
        if (op == "in" || op == "not in") {
          if (right.k == Val::SC) throw Error("Argument is not iterable");
          const bool invert = op == "not in";
          std::vector<Q> pool = scalars(right);
          auto member = [](const Q& x, const std::vector<Q>& list) {
            for (const Q& y : list) if (cmp("==", x, y)) return true;
            return false;
          };
          if (left.k == Val::ARR) {
            bool anyStr = false;
            for (const Q& y : pool) anyStr = anyStr || y.t == Q::STR;
            if (anyStr) for (Q& y : pool) y = Q::str(jsString(y));
            std::vector<Q> out(left.arr.size());
            for (size_t i = 0; i < out.size(); ++i) out[i] = qb(member(left.arr[i], pool) != invert);
            r = arrv(std::move(out));
          } else {
            r = scv(qb(member(left.k == Val::SC ? left.sc : Q::obj(), pool) != invert));
          }
        } else if (op == "is" || op == "is not") {
          throw Error("Unsupported comparison operator: " + op);
        } else {
          r = elementwise(left, right, [&](const Q& x, const Q& y) { return qb(cmp(op, x, y)); });
        }
        result = result ? elementwise(*result, r, [](const Q& x, const Q& y) { return qb(truthy(x) && truthy(y)); }) : r;
        left = right;
      }
      return *result;
    }
    case Node::BOOL: {
      std::vector<uint8_t> acc = ensureBool(ev(node.kids[0]), n);
      for (size_t k = 1; k < node.kids.size(); ++k) {
        const std::vector<uint8_t> v = ensureBool(ev(node.kids[k]), n);
        for (size_t i = 0; i < n; ++i) acc[i] = node.op == "and" ? (acc[i] && v[i]) : (acc[i] || v[i]);
      }
      return arrv(nums(acc));
    }
    case Node::BINOP: {
      if (node.op != "&" && node.op != "|") throw Error("Unsupported binary operation: " + node.op);
      std::vector<uint8_t> acc = ensureBool(ev(node.kids[0]), n);
      for (size_t k = 1; k < node.kids.size(); ++k) {
        const std::vector<uint8_t> rhs = ensureBool(ev(node.kids[k]), n);
        for (size_t i = 0; i < n; ++i) acc[i] = node.op == "&" ? (acc[i] && rhs[i]) : (acc[i] || rhs[i]);
      }
      std::vector<Q> out(n);
      for (size_t i = 0; i < n; ++i) out[i] = qb(acc[i]);
      return arrv(std::move(out));
    }
    case Node::UNARY: {
      const Val v = ev(node.kids[0]);
      if (node.op == "not" || node.op == "~") {
        std::vector<uint8_t> b = ensureBool(v, n);
        for (auto& x : b) x = !x;
        return arrv(nums(b));
      }
      auto check = [&](const Q& x) {
        if (x.t == Q::STR) throw Error("bad operand type for unary " + node.op + ": 'str'");
        if (node.op == "+") return x;
        return Q::num(-toNumber(x));
      };
      if (v.k == Val::SC) return scv(check(v.sc));
      std::vector<Q> out = scalars(v);
      for (Q& x : out) x = check(x);
      return arrv(std::move(out));
    }
    case Node::CALL: {
      const Node& func = node.kids[0];
      const std::vector<Node> args(node.kids.begin() + 1, node.kids.end());
      if (func.k != Node::NAME) throw Error("Complex function calls not supported");
      const std::string& fn = func.id;
      if (fn != "apply_and_spread" && fn != "has_nan_coord" && fn != "has_bonds" && fn != "sa_mask" && fn != "sel")
        throw Error("Function '" + fn + "' is not defined");
      if (fn == "apply_and_spread") {
        if (args.size() != 3 || node.keywords)
          throw Error("Function 'apply_and_spread' expects level, data, and reduction arguments");
        const Val level = ev(args[0]), data = ev(args[1]), red = ev(args[2]);
        if (level.k != Val::SC || level.sc.t != Q::STR) throw Error("apply_and_spread() level must be a string");
        if (red.k != Val::SC || red.sc.t != Q::STR) throw Error("apply_and_spread() reduction must be a string");
        const Reduction* reduce = reduction(red.sc.s);
        if (!reduce) throw Error("Unknown apply_and_spread() reduction '" + red.sc.s + "'");
        if (data.k == Val::SC || scalars(data).size() != n)
          throw Error("apply_and_spread() data must have one value per atom");
        const std::vector<Q> values = scalars(data);
        const std::string& lv = level.sc.s;
        if (lv == "atom") throw Error("Apply and spread does not make sense for atom level.");
        if (lv == "residue") return arrv(spreadSegments(residueStarts(a), n, values, *reduce));
        if (lv == "token") return arrv(spreadSegments(tokenStartsNoStop(a), n, values, *reduce));
        if (lv == "chain" || lv == "molecule" || lv == "system") {
          std::vector<std::string> key(n, "1");
          if (lv == "chain") key = a.ids.chainIid.size() == n ? a.ids.chainIid : a.site.chainId;
          if (lv == "molecule") {
            if (a.ids.moleculeId.size() != n) throw Error("no molecule_id annotation");
            for (size_t i = 0; i < n; ++i) key[i] = std::to_string(a.ids.moleculeId[i]);
          }
          std::map<std::string, std::vector<size_t>> groups;
          for (size_t i = 0; i < n; ++i) groups[key[i]].push_back(i);
          std::vector<Q> spread(n);
          for (const auto& [g, idx] : groups) {
            std::vector<Q> xs;
            for (const size_t i : idx) xs.push_back(values[i]);
            const Q r = (*reduce)(xs);
            for (const size_t i : idx) spread[i] = r;
          }
          return arrv(std::move(spread));
        }
        throw Error("'" + lv + "' is not a valid Level");
      }
      if (fn == "sel" || fn == "sa_mask") {
        if (args.size() != 1 || node.keywords) throw Error("Function '" + fn + "' expects a single argument");
        const Val arg = ev(args[0]);
        if (arg.k != Val::SC || arg.sc.t != Q::STR) throw Error("Function '" + fn + "' argument must evaluate to a string");
        return arrv(fn == "sel" ? pathMask(a, arg.sc.s) : saMask(a, arg.sc.s));
      }
      if (!args.empty() || node.keywords) throw Error("Function '" + fn + "' does not accept arguments");
      std::vector<Q> out(n, qb(false));
      if (fn == "has_nan_coord") {
        for (size_t i = 0; i < n; ++i)
          out[i] = qb(std::isnan(a.site.x[i]) || std::isnan(a.site.y[i]) || std::isnan(a.site.z[i]));
      } else {
        for (const rfd4p::cif::Bond& b : a.bonds) { out[b.u] = qb(true); out[b.v] = qb(true); }
      }
      return arrv(std::move(out));
    }
  }
  throw Error("Unsupported node type");
}

bool qBitEq(const Q& a, const Q& b) {
  if (a.t != b.t) return false;
  if (a.t == Q::NUM) {
    if (std::isnan(a.d) && std::isnan(b.d)) return true;
    return a.d == b.d && std::signbit(a.d) == std::signbit(b.d);
  }
  if (a.t == Q::STR) return a.s == b.s;
  return true;
}

bool valBitEq(const Val& a, const Val& b) {
  if (a.k != b.k) return false;
  if (a.k == Val::SC) return qBitEq(a.sc, b.sc);
  if (a.k == Val::ARR) {
    if (a.arr.size() != b.arr.size()) return false;
    for (size_t i = 0; i < a.arr.size(); ++i) if (!qBitEq(a.arr[i], b.arr[i])) return false;
    return true;
  }
  if (a.list.size() != b.list.size()) return false;
  for (size_t i = 0; i < a.list.size(); ++i) if (!valBitEq(a.list[i], b.list[i])) return false;
  return true;
}

rfd4p::atoms::AtomArray makeComplex(int nChains, int resPerChain, bool injectEdge) {
  static const char* RES[8] = {"ALA", "GLY", "SER", "LEU", "ASP", "LYS", "PHE", "TRP"};
  static const char* ATOMS[8] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CE1"};
  static const char* ELEMS[8] = {"N", "C", "C", "O", "C", "C", "C", "C"};
  rfd4p::atoms::AtomArray a;
  size_t idx = 0;
  for (int c = 0; c < nChains; ++c) {
    const std::string ch(1, (char)('A' + (c % 26)));
    const std::string ciid = ch + "_" + std::to_string(c + 1);
    const bool isLig = (c == nChains - 1 && nChains > 1);
    for (int r = 1; r <= resPerChain; ++r) {
      const int nAt = isLig ? 4 : 8;
      const char* rn = isLig ? "LIG" : RES[(r + c) & 7];
      for (int k = 0; k < nAt; ++k, ++idx) {
        a.site.chainId.push_back(ch);
        a.site.resName.push_back(rn);
        a.site.resId.push_back(r);
        a.site.authSeqId.push_back(r);
        a.site.insCode.push_back("");
        a.site.atomName.push_back(ATOMS[k]);
        a.site.element.push_back(ELEMS[k]);
        a.site.labelAltId.push_back(".");
        a.site.chemCompType.push_back(isLig ? "NON-POLYMER" : "L-PEPTIDE LINKING");
        a.site.labelEntityId.push_back(c + 1);
        a.site.atomId.push_back((int)idx + 1);
        a.site.charge.push_back(0);
        a.site.atomicNumber.push_back(ELEMS[k][0] == 'N' ? 7 : ELEMS[k][0] == 'O' ? 8 : 6);
        a.site.chainType.push_back(isLig ? rfd4p::tables::CT_NON_POLYMER : rfd4p::tables::CT_POLYPEPTIDE_L);
        a.site.isPolymer.push_back(isLig ? 0 : 1);
        a.site.hetero.push_back(isLig ? 1 : 0);
        a.site.x.push_back((double)((idx % 47) - 23) * 0.5);
        a.site.y.push_back((double)((idx % 31) - 15) * 0.5);
        a.site.z.push_back((double)((idx % 19) - 9) * 0.5);
        a.site.bFactor.push_back(20.0 + (double)(idx % 50));
        a.site.occupancy.push_back((r % 11 == 0 && k == 0) ? 0.5 : 1.0);
        a.ids.chainIid.push_back(ciid);
        a.ids.pnUnitId.push_back(ch);
        a.ids.pnUnitIid.push_back(ciid);
        a.ids.moleculeId.push_back(c);
        a.ids.chainEntity.push_back(c + 1);
        a.ids.pnUnitEntity.push_back(c + 1);
        a.ids.moleculeEntity.push_back(c + 1);
        a.ids.moleculeIid.push_back(c);
        a.tokenId.push_back(c * resPerChain + (r - 1));
      }
      if (idx >= 2) a.bonds.push_back({(int)idx - 2, (int)idx - 1, 1});
    }
  }
  a.site.n = idx;
  // Attach standard condition annotations for sa_mask testing.
  a.ann.floats["condition_coordinate_1_atom"].assign(idx * 3, std::numeric_limits<double>::quiet_NaN());
  for (size_t i = 0; i < idx && i < 64; ++i) a.ann.floats["condition_coordinate_1_atom"][i * 3] = a.site.x[i];
  a.ann.strings["condition_sequence_1_residue"].assign(idx, rfd4p::tables::Q_MASKED);
  for (size_t i = 0; i < idx; i += 3) a.ann.strings["condition_sequence_1_residue"][i] = "ALA";
  a.ann.floats["condition_sequence-probability-ALA_1_residue"].assign(idx, std::numeric_limits<double>::quiet_NaN());
  for (size_t i = 0; i < idx; i += 5) a.ann.floats["condition_sequence-probability-ALA_1_residue"][i] = 0.8;

  if (injectEdge && idx >= 16) {
    a.site.x[0] = -0.0;
    a.site.x[1] = 0.0;
    a.site.x[2] = std::numeric_limits<double>::quiet_NaN();
    a.site.occupancy[3] = std::numeric_limits<double>::quiet_NaN();
    a.site.occupancy[8] = std::numeric_limits<double>::quiet_NaN();
    a.site.bFactor[4] = -0.0;
    a.site.bFactor[5] = std::numeric_limits<double>::quiet_NaN();
  }
  return a;
}

}  // namespace

int main() {
  // 1. splitTopLevel escaped-backslash quote fix
  {
    const auto p1 = splitTopLevel("\"a\\\\\",b", ',');
    require(p1.size() == 2 && p1[0] == "\"a\\\\\"" && p1[1] == "b", "splitTopLevel trailing escaped backslash");
    const auto p2 = splitTopLevel("\"a\\\"b\",c", ',');
    require(p2.size() == 2 && p2[0] == "\"a\\\"b\"" && p2[1] == "c", "splitTopLevel escaped quote inside string");
    const auto p3 = splitTopLevel("\"a\\\\\\\"b\",c", ',');
    require(p3.size() == 2 && p3[0] == "\"a\\\\\\\"b\"" && p3[1] == "c", "splitTopLevel triple backslash + quote");
    const auto p4 = splitTopLevel("\"\",x,[1,2],\"a\\\\\"", ',');
    require(p4.size() == 4 && p4[0] == "\"\"" && p4[1] == "x" && p4[2] == "[1,2]" && p4[3] == "\"a\\\\\"",
            "splitTopLevel mixed quotes and brackets");
  }
  std::printf("splitTopLevel escaped-backslash tests: PASS\n");

  // 2. Comprehensive bit-exact parity against independent reference across edge cases + realistic queries.
  const std::vector<std::string> queries = {
      "sel('A/*/[1-50]/CA')",
      "sel('A/ALA/[1-10,20,30-35]/[N,CA,C,O], B/*/[5-25]/*')",
      "sel('*/*/*/CA/2')",
      "is_protein & (res_id >= 10) & (res_id <= 60) & (atom_name == 'CA')",
      "is_protein_backbone | (is_ligand & has_bonds())",
      "~(is_protein_sidechain) and not has_nan_coord()",
      "res_name in ['ALA', 'GLY', 'SER', 'LEU', 'ASP', 'LYS', 'PHE', 'TRP', 'VAL', 'ILE', 'PRO', 'THR', 'CYS', 'MET', 'ASN', 'GLN', 'HIS', 'ARG', 'TYR']",
      "res_id in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]",
      "res_id in [1, 2, '3']",
      "res_id not in [1, 2, '3']",
      "x in [0.0, 1.5, -2.5]",
      "0.0 <= x < 5.0",
      "10 < res_id <= 40",
      "sa_mask('C_CRD') | sa_mask('C_SEQ') | sa_mask('C_SEQ_PROB_ALA')",
      "apply_and_spread('residue', occupancy, 'min') >= 0.9",
      "apply_and_spread('residue', b_factor, 'max') > 40.0",
      "apply_and_spread('token', x, 'mean') > -1.0",
      "apply_and_spread('chain', is_tip_atom, 'any') & (res_min_occupancy > 0.4)",
      "apply_and_spread('molecule', occupancy, 'sum') > 10.0",
      "apply_and_spread('system', has_nan_coord(), 'any')",
      "apply_and_spread('residue', res_id > 5, 'all')",
      "within_chain_res_idx < 15",
      "transformation_id == '1'",
      "-x > 0",
      "+res_id == res_id",
      "1 in [1, 2, 3]",
      "'a' in ['a', 'b']",
      "0.5 < apply_and_spread('residue', res_name, 'any')",
      "0.5 >= apply_and_spread('residue', res_name, 'any')",
      "0 < +[1, 2]",
      "5 > +[1, 2]",
  };

  auto checkAllQueries = [&](const rfd4p::atoms::AtomArray& a, const char* label) {
    for (const std::string& q : queries) {
      const Node tree = Parser(q).parse();
      const Val vRef = refEvaluate(tree, a);
      const Val vOpt = evaluate(tree, a);
      require(valBitEq(vRef, vOpt), (std::string(label) + " Val mismatch on: " + q).c_str());
      if (vRef.k != Val::ARR || vRef.arr.size() == a.n()) {
        const auto mRef = ensureBool(vRef, a.n());
        const auto mOpt = evalSelection(a, q);
        require(mRef == mOpt, (std::string(label) + " mask mismatch on: " + q).c_str());
      }
    }
  };

  checkAllQueries(makeComplex(3, 40, true), "edge_complex");
  checkAllQueries(makeComplex(1, 15, false), "single_chain");
  {
    // Empty AtomArray (n=0), including type-mismatched ordering comparison (must NOT throw on empty array!)
    rfd4p::atoms::AtomArray empty;
    empty.site.n = 0;
    checkAllQueries(empty, "empty_n0");
    for (const std::string& eq : std::vector<std::string>{"res_id < 'foo'", "'foo' < res_id", "res_name < 5"}) {
      const Node tree = Parser(eq).parse();
      const Val vRef = refEvaluate(tree, empty);
      const Val vOpt = evaluate(tree, empty);
      require(valBitEq(vRef, vOpt), ("empty mismatch on: " + eq).c_str());
    }
  }
  {
    // Non-empty error parity (including malformed trailing tokens after wildcard `*` in sel()).
    const auto a = makeComplex(2, 10, false);
    for (const std::string& badQ : std::vector<std::string>{
             "res_id < 'foo'", "'foo' < res_id", "res_name < 5", "unknown_col == 1", "x in 5", "res_id is 1",
             "sel('*, A/*/1-5/CA')", "sel('*/*/*/*/*, A/*/[bad]/CA')", "sel('*, A/*/notanint/CA')",
             "sel('*, A/*/[1-5')", "sel('*, A/*/[]/*')"}) {
      const Node tree = Parser(badQ).parse();
      std::string eRef, eOpt;
      try { (void)refEvaluate(tree, a); } catch (const std::exception& e) { eRef = e.what(); }
      try { (void)evaluate(tree, a); } catch (const std::exception& e) { eOpt = e.what(); }
      require(!eRef.empty() && eRef == eOpt, ("error parity failed on: " + badQ).c_str());
    }
    // Also test SC <op> Q_ARR directly on n=2 (0 < +[1, 2], 0 <= +[1, 2], 5 > +[1, 2], apply_and_spread on string list)
    rfd4p::atoms::AtomArray two = makeComplex(1, 1, false);
    two.site.n = 2;
    two.site.chainId.resize(2); two.site.resName.resize(2); two.site.resId.resize(2);
    two.site.insCode.resize(2); two.site.atomName.resize(2);
    for (const std::string& q : std::vector<std::string>{
             "0 < +[1, 2]", "0 <= +[1, 2]", "5 > +[1, 2]",
             "0 < apply_and_spread('residue', ['10', '20'], 'max')"}) {
      const Node tree = Parser(q).parse();
      const Val vRef = refEvaluate(tree, two);
      const Val vOpt = evaluate(tree, two);
      require(valBitEq(vRef, vOpt), ("SC<op>Q_ARR parity failed on: " + q).c_str());
      require(ensureBool(vRef, two.n()) == evalSelection(two, q), ("SC<op>Q_ARR mask failed on: " + q).c_str());
    }
  }
  std::printf("Parity across 3 structures + n=0 + error paths (%zu queries): 0 DIFFS\n", queries.size());

  // 3. Paired ABBA benchmark across 8 realistic selection queries.
  const std::vector<std::string> benchQueries = {
      "sel('A/*/[10-120]/CA, B/*/[1-80]/[N,CA,C,O]')",
      "is_protein & (res_id >= 10) & (res_id <= 150) & (atom_name == 'CA')",
      "is_protein_backbone & ~is_ligand & (occupancy >= 0.9)",
      "res_name in ['ALA', 'GLY', 'SER', 'LEU', 'ASP', 'LYS', 'PHE', 'TRP']",
      "apply_and_spread('residue', occupancy >= 0.9, 'all') & is_protein",
      "apply_and_spread('residue', b_factor, 'max') < 65.0",
      "sa_mask('C_CRD') | (is_protein & (res_id in [5, 10, 15, 20, 25, 30, 35, 40]))",
      "0.0 <= x <= 10.0 and is_protein_backbone",
  };
  std::vector<Node> parsed;
  for (const auto& q : benchQueries) parsed.push_back(Parser(q).parse());

  struct Bench { const char* name; int ch, rPer; };
  for (Bench bc : std::vector<Bench>{
      {"small_1.4k",  2, 120},
      {"med_4.2k",    4, 150},
      {"large_15.2k", 8, 250}}) {
    const auto a = makeComplex(bc.ch, bc.rPer, false);
    for (const auto& tree : parsed) {
      require(ensureBool(refEvaluate(tree, a), a.n()) ==
              detail::ensureBoolFast(detail::evaluateFast(tree, a), a.n()), bc.name);
    }
    constexpr int REPS = 15;
    auto runRef = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < REPS; ++r)
        for (const auto& tree : parsed) sink += ensureBool(refEvaluate(tree, a), a.n()).size();
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    auto runOpt = [&]() {
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < REPS; ++r)
        for (const auto& tree : parsed) sink += detail::ensureBoolFast(detail::evaluateFast(tree, a), a.n()).size();
      auto t1 = std::chrono::steady_clock::now();
      if (sink == 999999999u) std::printf("never\n");
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;
    };
    (void)runRef(); (void)runOpt();
    const double a1 = runRef(), b1 = runOpt(), b2 = runOpt(), a2 = runRef();
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("%-14s atoms=%5zu (8 queries) | orig=%.3f ms  opt=%.3f ms  speedup=%5.2fx  (DIFFS=0)\n",
                bc.name, a.n(), refMs, optMs, refMs / optMs);
  }

  std::printf("PASS selection_perf_parity_test\n");
  return 0;
}
