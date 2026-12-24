// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/esmfold2_bounds_test.cpp -o /tmp/esmfold2_bounds_test && /tmp/esmfold2_bounds_test
#include "esmfold2_export.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

static void expectThrows(void (*fn)(), const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    assert(false);
  }
}

int main() {
  // --max-msa=1e20 and --max-msa=Infinity previously passed !(asked >= 1) || asked != floor(asked)
  // and invoked float-cast-overflow UB at (int)asked.
  // Verify the error message explicitly names Max MSA (not an earlier missing-file error).
  auto expectMaxMsaThrow = [](const std::string& val) {
    bool threw = false;
    std::string msg;
    try {
      lf::Args a({"out", "--sequence=ACDE", "--max-msa=" + val});
      (void)lf::exportEsmfold2(a);
    } catch (const std::exception& e) {
      threw = true;
      msg = e.what();
    }
    if (!threw || msg.find("Max MSA") == std::string::npos) {
      std::fprintf(stderr, "expected Max MSA throw for %s, got threw=%d msg=%s\n", val.c_str(), (int)threw, msg.c_str());
      assert(false);
    }
  };
  expectMaxMsaThrow("1e20");
  expectMaxMsaThrow("Infinity");

  std::printf("esmfold2_bounds_test: ok\n");
  return 0;
}
