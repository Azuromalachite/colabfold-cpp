// Offline regression for recursion depth limits and scalar res_id overflow checking in rfd4p/featurise/selection.h.
//
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -I featurise rfd4p/featurise/selection_depth_bounds_test.cpp -o /tmp/selection_depth_bounds_test && /tmp/selection_depth_bounds_test
#include <climits>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "selection.h"

static bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

static rfd4p::atoms::AtomArray makeTwoAtoms() {
  rfd4p::atoms::AtomArray a;
  a.site.n = 2;
  a.site.chainId = {"A", "A"};
  a.site.resName = {"ALA", "GLY"};
  a.site.resId = {5, 100};
  a.site.atomName = {"CA", "CA"};
  return a;
}

int main(int argc, char** argv) {
  using namespace rfd4p::selection::query;
  const std::string mode = argc > 1 ? argv[1] : "all";
  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  auto runParenDepth = [&] {
    const std::string deep = std::string(50000, '(') + "True" + std::string(50000, ')');
    check(throwsRuntime([&] { (void)Parser(deep).parse(); }),
          "Parser rejects 50000 nested parens without stack overflow");
  };

  auto runListAndUnaryDepth = [&] {
    const std::string deepList = std::string(50000, '[') + "1" + std::string(50000, ']');
    check(throwsRuntime([&] { (void)Parser(deepList).parse(); }),
          "Parser rejects deeply nested lists without stack overflow");

    std::string deepNot;
    deepNot.reserve(50000 * 4 + 4);
    for (int i = 0; i < 50000; ++i) deepNot += "not ";
    deepNot += "True";
    check(throwsRuntime([&] { (void)Parser(deepNot).parse(); }),
          "Parser rejects deeply nested 'not' chain without stack overflow");

    const std::string deepTilde = std::string(50000, '~') + "True";
    check(throwsRuntime([&] { (void)Parser(deepTilde).parse(); }),
          "Parser rejects deeply nested unary '~' chain without stack overflow");
  };

  auto runEvalDepth = [&] {
    const auto a = makeTwoAtoms();
    Node cur{Node::CONST};
    cur.v = Q::num(1);
    for (int i = 0; i < 200; ++i) {
      Node parent{Node::UNARY};
      parent.op = "not";
      parent.kids.push_back(std::move(cur));
      cur = std::move(parent);
    }
    check(throwsRuntime([&] { (void)evaluate(cur, a); }),
          "evaluate rejects AST deeper than MAX_QUERY_DEPTH");
  };

  auto runScalarOverflow = [&] {
    const auto a = makeTwoAtoms();
    check(throwsRuntime([&] { (void)scalarField("9223372036854775808", true); }),
          "scalarField rejects LLONG_MAX + 1");
    check(throwsRuntime([&] { (void)scalarField("-9223372036854775809", true); }),
          "scalarField rejects LLONG_MIN - 1");
    check(throwsRuntime([&] { (void)scalarField("99999999999999999999999", true); }),
          "scalarField rejects large positive overflow");
    check(throwsRuntime([&] { (void)scalarField("-99999999999999999999999", true); }),
          "scalarField rejects large negative overflow");
    check(throwsRuntime([&] { (void)pathMask(a, "A/*/99999999999999999999999/*"); }),
          "pathMask rejects overflowing scalar res_id");
  };

  auto runValidBoundaries = [&] {
    const auto a = makeTwoAtoms();
    const std::string okDeep = std::string(32, '(') + "res_id == 5" + std::string(32, ')');
    const Node tree = Parser(okDeep).parse();
    const Val v = evaluate(tree, a);
    check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && !truthy(v.arr[1]),
          "moderately nested valid query evaluates accurately");

    check(scalarField("+5", true).id == 5, "scalarField accepts leading '+'");
    check(scalarField("-5", true).id == -5, "scalarField accepts leading '-'");
    check(scalarField("+0", true).id == 0, "scalarField accepts '+0'");
    check(scalarField("-0", true).id == 0, "scalarField accepts '-0'");
    check(scalarField("1_000", true).id == 1000, "scalarField accepts numeric underscores");
    check(scalarField("+1_000", true).id == 1000, "scalarField accepts '+' with underscores");
    check(scalarField("9223372036854775807", true).id == LLONG_MAX, "scalarField accepts LLONG_MAX");
    check(scalarField("-9223372036854775808", true).id == LLONG_MIN, "scalarField accepts LLONG_MIN");
  };

  if (mode == "paren_depth") runParenDepth();
  else if (mode == "list_unary_depth") runListAndUnaryDepth();
  else if (mode == "eval_depth") runEvalDepth();
  else if (mode == "scalar_overflow") runScalarOverflow();
  else if (mode == "valid") runValidBoundaries();
  else {
    runParenDepth();
    runListAndUnaryDepth();
    runEvalDepth();
    runScalarOverflow();
    runValidBoundaries();
  }

  if (failed) return 1;
  std::cout << "selection_depth_bounds_test: PASS (" << mode << ")\n";
  return 0;
}
