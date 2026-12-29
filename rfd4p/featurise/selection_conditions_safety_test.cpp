// Offline regression for AST height bounds, O(N) parsing in rfd4p/featurise/selection.h,
// and UB-free C_IDXGRP integer parsing in rfd4p/featurise/conditions.h.
//
// Compile & run (C++20 / C++17):
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG -pthread -I featurise rfd4p/featurise/selection_conditions_safety_test.cpp -o /tmp/selection_conditions_safety_test && /tmp/selection_conditions_safety_test
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG -pthread -I featurise rfd4p/featurise/selection_conditions_safety_test.cpp -o /tmp/selection_conditions_safety_test && /tmp/selection_conditions_safety_test
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "conditions.h"
#include "selection.h"

static bool throwsSyntax(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const rfd4p::selection::query::SyntaxError&) {
    return true;
  }
}

static rfd4p::atoms::AtomArray makeTwoAtoms() {
  rfd4p::atoms::AtomArray a;
  a.site.n = 2;
  a.site.atomName = {"CA", "CA"};
  a.site.element = {"C", "C"};
  a.site.atomicNumber = {6, 6};
  a.site.resName = {"ALA", "GLY"};
  a.site.chainId = {"A", "A"};
  a.site.insCode = {"", ""};
  a.site.resId = {5, 100};
  a.site.authSeqId = {5, 100};
  a.site.charge = {0, 0};
  a.site.isPolymer = {1, 1};
  a.site.isAromatic = {0, 0};
  a.site.chainType = {rfd4p::tables::CT_POLYPEPTIDE_L, rfd4p::tables::CT_POLYPEPTIDE_L};
  a.site.x = {1.0, 2.0};
  a.site.y = {2.0, 3.0};
  a.site.z = {3.0, 4.0};
  a.ids.chainIid = {"A_1", "A_1"};
  a.ids.pnUnitIid = {"A_1", "A_1"};
  a.ids.moleculeIid = {0, 0};
  a.ids.moleculeEntity = {1, 1};
  a.tokenId = {0, 1};
  return a;
}

static bool idxgrpExitsNonZero(const char* argv0, const std::string& val) {
#ifdef _WIN32
  const std::string quoted = "\"" + val + "\"";
  const char* args[4] = {argv0, "__idxgrp_child", quoted.c_str(), nullptr};
  const int rc = _spawnv(_P_WAIT, argv0, args);
  return rc > 0;
#else
  (void)argv0;
  pid_t pid = fork();
  if (pid == 0) {
    auto a = makeTwoAtoms();
    rfd4p::conditions::Entry e;
    e.select = "sel('A')";
    e.keys = 1;
    rfd4p::conditions::Spec spec = {{"C_IDXGRP", {{val, {e}}}}};
    rfd4p::conditions::applyConditions(a, spec, {5, 100});
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
#endif
}

int main(int argc, char** argv) {
  using namespace rfd4p::selection::query;
  const std::string mode = argc > 1 ? argv[1] : "all";
  if (mode == "__idxgrp_child") {
    const std::string val = argc > 2 ? argv[2] : "";
    auto a = makeTwoAtoms();
    rfd4p::conditions::Entry e;
    e.select = "sel('A')";
    e.keys = 1;
    rfd4p::conditions::Spec spec = {{"C_IDXGRP", {{val, {e}}}}};
    rfd4p::conditions::applyConditions(a, spec, {5, 100});
    return 0;
  }

  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  auto runPrimaryCalls = [&] {
    std::atomic<bool> done{false};
    std::thread wd([&] {
      for (int i = 0; i < 200; ++i) {
        if (done.load()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      std::cerr << "FAIL: Parser::primary hung/O(N^2) on chained calls\n";
      std::fflush(stderr);
      std::_Exit(1);
    });

    std::string q4000 = "sel";
    q4000.reserve(3 + 4000 * 2);
    for (int i = 0; i < 4000; ++i) q4000 += "()";
    const auto t0 = std::chrono::steady_clock::now();
    check(throwsSyntax([&] { (void)Parser(q4000).parse(); }),
          "Parser::primary rejects 4000 chained calls exceeding MAX_QUERY_DEPTH");
    const auto ms4k = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    check(ms4k < 500, "Parser::primary rejects 4000 chained calls in <500ms (O(N), not O(N^2))");

    std::string q50k = "sel";
    q50k.reserve(3 + 50000 * 2);
    for (int i = 0; i < 50000; ++i) q50k += "()";
    check(throwsSyntax([&] { (void)Parser(q50k).parse(); }),
          "Parser::primary rejects 50000 chained calls without OOM or stack overflow");

    done = true;
    wd.join();
  };

  auto runTriangularDepth = [&] {
    // Nested parentheses + chained operators across precedence levels (*, +, <<, ^):
    // without true AST height enforcement, depth reaches ~28,000 and overflows the stack in ~Node().
    std::string qBin = "1";
    for (int lvl = 1; lvl <= 118; ++lvl) {
      std::string inner = "(" + qBin + ")";
      for (int k = 0; k < lvl; ++k) inner += "*1";
      for (int k = 0; k < lvl; ++k) inner += "+1";
      for (int k = 0; k < lvl; ++k) inner += "<<1";
      for (int k = 0; k < lvl; ++k) inner += "^1";
      qBin = std::move(inner);
    }
    check(throwsSyntax([&] { (void)Parser(qBin).parse(); }),
          "Parser rejects triangular multi-precedence binary nesting exceeding MAX_QUERY_DEPTH");

    // Nested calls with trailing postfix () chains at each level.
    std::string qCall = "1";
    for (int lvl = 1; lvl <= 60; ++lvl) {
      std::string inner = "sel(" + qCall + ")";
      for (int k = 0; k < 20; ++k) inner += "()";
      qCall = std::move(inner);
    }
    check(throwsSyntax([&] { (void)Parser(qCall).parse(); }),
          "Parser rejects triangular call nesting exceeding MAX_QUERY_DEPTH");
  };

  auto runValidParity = [&] {
    const auto a = makeTwoAtoms();

    // Wide flat bitwise OR / AND chains must stay O(1) AST height and evaluate identically.
    std::string wideOr = "(res_id == 0)";
    for (int i = 1; i <= 500; ++i) wideOr += " | (res_id == " + std::to_string(i) + ")";
    {
      const Node tree = Parser(wideOr).parse();
      const Val v = evaluate(tree, a);
      check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && truthy(v.arr[1]),
            "500-term flat '|' chain parses and evaluates accurately");
    }

    std::string wideAnd = "(res_id >= 0)";
    for (int i = 1; i <= 500; ++i) wideAnd += " & (res_id != " + std::to_string(1000 + i) + ")";
    {
      const Node tree = Parser(wideAnd).parse();
      const Val v = evaluate(tree, a);
      check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && truthy(v.arr[1]),
            "500-term flat '&' chain parses and evaluates accurately");
    }

    // Wide boolean 'or' / 'and' and large 'in' list.
    std::string wideBoolOr = "res_id == 0";
    for (int i = 1; i <= 500; ++i) wideBoolOr += " or res_id == " + std::to_string(i);
    {
      const Node tree = Parser(wideBoolOr).parse();
      const Val v = evaluate(tree, a);
      check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && truthy(v.arr[1]),
            "500-term 'or' chain parses and evaluates accurately");
    }

    std::string wideList = "res_id in [";
    for (int i = 1; i <= 500; ++i) {
      if (i > 1) wideList += ",";
      wideList += std::to_string(i);
    }
    wideList += "]";
    {
      const Node tree = Parser(wideList).parse();
      const Val v = evaluate(tree, a);
      check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && truthy(v.arr[1]),
            "500-element 'in [...]' list parses and evaluates accurately");
    }

    // Valid sel(), apply_and_spread(), chained comparisons, and moderate nesting.
    {
      const Node tree = Parser("sel('A/*/[1-10]/*') & (1 < res_id < 50)").parse();
      const Val v = evaluate(tree, a);
      check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && !truthy(v.arr[1]),
            "sel() with chained comparison evaluates accurately");
    }
    {
      const std::string modNot = [&] {
        std::string s;
        for (int i = 0; i < 64; ++i) s += "not ";
        s += "(res_id == 5)";
        return s;
      }();
      const Node tree = Parser(modNot).parse();
      const Val v = evaluate(tree, a);
      check(v.k == Val::ARR && v.arr.size() == 2 && truthy(v.arr[0]) && !truthy(v.arr[1]),
            "64 nested 'not' evaluates accurately");
    }
    // Shallow complex call `sel()()` still parses and fails in evaluate() with upstream message.
    {
      const Node tree = Parser("sel()()").parse();
      bool threwEvalErr = false;
      try {
        (void)evaluate(tree, a);
      } catch (const Error&) {
        threwEvalErr = true;
      }
      check(threwEvalErr, "shallow sel()() parses and throws Error during evaluation");
    }
  };

  auto runIdxGrp = [&] {
    for (const std::pair<std::string, int>& tc : std::vector<std::pair<std::string, int>>{
             {"0", 0}, {"42", 42}, {"-1", -1}, {"2147483647", INT_MAX}, {"-2147483648", INT_MIN}}) {
      auto a = makeTwoAtoms();
      rfd4p::conditions::Entry e;
      e.select = "sel('A/*/[5]/*')";
      e.keys = 1;
      rfd4p::conditions::applyConditions(a, {{"C_IDXGRP", {{tc.first, {e}}}}}, {5, 100});
      const auto& g = a.ann.ints.at("condition_index-group_1_token");
      check(g.size() == 2 && g[0] == tc.second && g[1] == 0,
            "C_IDXGRP accepts valid canonical 32-bit integer");
    }
    for (const char* bad :
         {"2147483648", "-2147483649", "99999999999999999999", "1abc", "-0", "01", "+1", "", " 1"}) {
      check(idxgrpExitsNonZero(argv[0], bad),
            "C_IDXGRP refuses overflowing or non-canonical integer value");
    }
  };

  if (mode == "primary_calls") runPrimaryCalls();
  else if (mode == "triangular") runTriangularDepth();
  else if (mode == "valid") runValidParity();
  else if (mode == "idxgrp") runIdxGrp();
  else {
    runPrimaryCalls();
    runTriangularDepth();
    runValidParity();
    runIdxGrp();
  }

  if (failed) return 1;
  std::cout << "selection_conditions_safety_test: PASS (" << mode << ")\n";
  return 0;
}
