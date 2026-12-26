// Offline regression for boundary, null-deref, div-by-zero, and overflow guards in rfd4p/src/oracle.h.
#include "../src/oracle.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

static bool throwsRuntime(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const std::runtime_error&) { return true; }
}

int main() {
  // 1. meanCorner32 with rows == 0 and stride > 0 must refuse instead of SIGFPE (8192 / 0).
  if (!throwsRuntime([] { (void)rfd4p::oracle::meanCorner32({}, 0, 64); })) {
    std::fprintf(stderr, "FAIL case1: meanCorner32({}, 0, 64) did not throw\n");
    return 1;
  }

  // 2. predictedTmScore with empty idx must return 0.0 instead of reading perAlignment[0] OOB.
  if (rfd4p::oracle::predictedTmScore({}, 0, {}, nullptr) != 0.0) {
    std::fprintf(stderr, "FAIL case2: predictedTmScore empty did not return 0.0\n");
    return 1;
  }

  // 3. chainOrderKey overflow & empty string must throw cleanly without signed long overflow UB.
  // 14 'A's overflows unpatched trailing `scale *= 26` on LP64, while 15 'A's genuinely exceeds LONG_MAX.
  if (rfd4p::oracle::chainOrderKey("AAAAAAAAAAAAAA") <= 0) {
    std::fprintf(stderr, "FAIL case3a: 14-char chainOrderKey unexpected non-positive result\n");
    return 1;
  }
  if (!throwsRuntime([] { (void)rfd4p::oracle::chainOrderKey(""); }) ||
      !throwsRuntime([] { (void)rfd4p::oracle::chainOrderKey("AAAAAAAAAAAAAAA"); })) {
    std::fprintf(stderr, "FAIL case3: chainOrderKey invalid/overflowing ID did not throw\n");
    return 1;
  }
  if (rfd4p::oracle::chainOrderKey("A") != 1 || rfd4p::oracle::chainOrderKey("AA") != 27) {
    std::fprintf(stderr, "FAIL case3b: valid chainOrderKey mismatch\n");
    return 1;
  }

  // 4. readAf2Pdb on truncated ATOM line must throw instead of OOB line[21] / substr(60, 6).
  {
    std::string p = "/tmp/oracle_safety_short_" + std::to_string(getpid()) + ".pdb";
    { std::ofstream f(p); f << "ATOM\n"; }
    bool ok = throwsRuntime([&] { (void)rfd4p::oracle::readAf2Pdb(p, {"A"}); });
    std::remove(p.c_str());
    if (!ok) {
      std::fprintf(stderr, "FAIL case4: truncated ATOM line did not throw\n");
      return 1;
    }
  }

  // 5. af2Summary on JSON missing plddt/pae/ptm must throw instead of null dereference SIGSEGV.
  {
    std::string base = "/tmp/oracle_safety_json_" + std::to_string(getpid());
    std::string rawp = base + "_model_raw_confidences.json";
    { std::ofstream f(rawp); f << "{}"; }
    bool ok = throwsRuntime([&] { (void)rfd4p::oracle::af2Summary(base, {"A"}, {1}, "model_1_ptm"); });
    std::remove(rawp.c_str());
    if (!ok) {
      std::fprintf(stderr, "FAIL case5: missing keys in raw confidences did not throw\n");
      return 1;
    }
  }

  std::printf("PASS oracle_safety_test\n");
  return 0;
}
