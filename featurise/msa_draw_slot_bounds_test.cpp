// Standalone collecting-assertion ASan/UBSan regression test for featurise/msa_draw.h:
//   1. pass == INT32_MAX signed-integer-overflow UB in msaDraw, msaNativeRows, mcDropoutKey, msaSlotSources.
//   2. msaChainOccupancy chainOf length, chain index range, and non-null pool checks.
//   3. unpackSlotRow n==0 early return, chains/pointer/chainOf/chain-range/negative-src guards.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/msa_draw_slot_bounds_test.cpp -o /tmp/msa_draw_slot_bounds_test
#include "msa_draw.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

template <class Ex, class Fn>
void checkThrowsIsolated(Fn&& fn, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      fn();
    } catch (const Ex&) {
      _exit(0);
    } catch (...) {
      _exit(3);
    }
    _exit(2);
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid) {
    check(false, msg);
    return;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::fprintf(stderr, "FAIL: %s (child status=%d exited=%d code=%d sig=%d)\n",
                 msg, status, (int)WIFEXITED(status),
                 WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                 WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    ++gFails;
  }
#else
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  check(caught, msg);
#endif
}

template <class Fn>
void checkOkIsolated(Fn&& fn, const char* msg) {
#ifndef _WIN32
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid == 0) {
    try {
      const bool ok = fn();
      _exit(ok ? 0 : 2);
    } catch (...) {
      _exit(3);
    }
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid) {
    check(false, msg);
    return;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::fprintf(stderr, "FAIL: %s (child status=%d exited=%d code=%d sig=%d)\n",
                 msg, status, (int)WIFEXITED(status),
                 WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                 WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    ++gFails;
  }
#else
  bool ok = false;
  try {
    ok = fn();
  } catch (...) {
    ok = false;
  }
  check(ok, msg);
#endif
}

}  // namespace

int main() {
  // 1. pass == INT32_MAX must not trigger signed-integer-overflow UB in any of the 4 sites.
  {
    checkOkIsolated([] {
      const auto r = lf::msaDraw(42ULL, INT32_MAX, 16, 4);
      return r.size() == 4;
    }, "msaDraw(pass=INT32_MAX) succeeds without UB");

    checkOkIsolated([] {
      const auto r = lf::msaNativeRows(42ULL, INT32_MAX, 16, 4);
      return !r.empty() && r.size() <= 4;
    }, "msaNativeRows(pass=INT32_MAX) succeeds without UB");

    checkOkIsolated([] {
      const uint32_t k = lf::mcDropoutKey(42ULL, INT32_MAX);
      const uint32_t expected = lf::msaMix32(lf::msaSeedKey(42ULL) + ((uint32_t)INT32_MAX + 1u) * 0x9e3779b9u + 0x6d2b79f5u);
      return k == expected;
    }, "mcDropoutKey(pass=INT32_MAX) matches unsigned wrap without UB");

    checkOkIsolated([] {
      const std::vector<int> chosen = {0, 1};
      const std::vector<uint8_t> occ = {
          1, 1,  // row 0 (query)
          1, 0,  // row 1 needs donor for chain 1
          0, 1,  // row 2 donor for chain 1
          0, 1,  // row 3 donor for chain 1
      };
      const auto src = lf::msaSlotSources(chosen, occ, 4, 2, 42ULL, INT32_MAX, true);
      return src.size() == 4 && (src[3] == 2 || src[3] == 3);
    }, "msaSlotSources(pass=INT32_MAX, shuffle=true) succeeds without UB");
  }

  // 2. msaChainOccupancy bounds & null-pointer checks.
  {
    const std::vector<int32_t> packed(8, 5 | (1 << 16));
    const std::vector<int32_t> codes(8, 5);
    const std::vector<float> del(8, 0.0f);
    const std::vector<float> mask(8, 1.0f);
    const lf::MsaPoolView pView{packed.data(), nullptr, nullptr, nullptr};
    const lf::MsaPoolView uView{nullptr, codes.data(), del.data(), mask.data()};
    const lf::MsaPoolView nullView{};

    // Non-positive dimensions still return {} even with null pool.
    check(lf::msaChainOccupancy(nullView, 0, 4, {0, 0, 1, 1}, 2).empty(), "occ rows==0 returns {}");
    check(lf::msaChainOccupancy(nullView, -1, 4, {0, 0, 1, 1}, 2).empty(), "occ rows<0 returns {}");
    check(lf::msaChainOccupancy(nullView, 2, 0, {}, 2).empty(), "occ n==0 returns {}");
    check(lf::msaChainOccupancy(nullView, 2, 4, {0, 0, 1, 1}, 0).empty(), "occ chains==0 returns {}");

    // Invalid chainOf length, chain range, and null pool pointers throw.
    checkThrowsIsolated<std::out_of_range>([&] {
      (void)lf::msaChainOccupancy(pView, 2, 4, {0, 0}, 2);
    }, "msaChainOccupancy rejects short chainOf");
    checkThrowsIsolated<std::out_of_range>([&] {
      (void)lf::msaChainOccupancy(pView, 2, 4, {0, -1, 1, 1}, 2);
    }, "msaChainOccupancy rejects negative chainOf entry");
    checkThrowsIsolated<std::out_of_range>([&] {
      (void)lf::msaChainOccupancy(pView, 2, 4, {0, 0, 2, 1}, 2);
    }, "msaChainOccupancy rejects chainOf entry >= chains");
    checkThrowsIsolated<std::invalid_argument>([&] {
      (void)lf::msaChainOccupancy(nullView, 2, 4, {0, 0, 1, 1}, 2);
    }, "msaChainOccupancy rejects null codes/mask when unpacked");
    checkThrowsIsolated<std::invalid_argument>([&] {
      const lf::MsaPoolView halfNull{nullptr, codes.data(), nullptr, nullptr};
      (void)lf::msaChainOccupancy(halfNull, 2, 4, {0, 0, 1, 1}, 2);
    }, "msaChainOccupancy rejects null mask when unpacked");

    // Valid packed & unpacked positive control.
    const auto op = lf::msaChainOccupancy(pView, 2, 4, {0, 0, 1, 1}, 2);
    const auto ou = lf::msaChainOccupancy(uView, 2, 4, {0, 0, 1, 1}, 2);
    check(op == (std::vector<uint8_t>{1, 1, 1, 1}) && ou == op, "msaChainOccupancy valid parity");
  }

  // 3. unpackSlotRow bounds & null-pointer checks.
  {
    const size_t n = 4;
    const std::vector<int> chainOf = {0, 0, 1, 1};
    const std::vector<int32_t> packed = {
        1 | (2 << 8) | (1 << 16) | (1 << 17), 2 | (3 << 8) | (1 << 16) | (1 << 17),
        3 | (4 << 8) | (1 << 16) | (1 << 17), 4 | (5 << 8) | (1 << 16) | (1 << 17),
        10 | (1 << 8) | (1 << 16) | (1 << 17), 11 | (1 << 8) | (1 << 16) | (1 << 17),
        12 | (1 << 8) | (1 << 16) | (1 << 17), 13 | (1 << 8) | (1 << 16) | (1 << 17),
    };
    const std::vector<int32_t> codesIn = {1, 2, 3, 4, 10, 11, 12, 13};
    const std::vector<float> delIn = {2, 3, 4, 5, 1, 1, 1, 1};
    const std::vector<float> maskIn(8, 1.0f);
    const lf::MsaPoolView pView{packed.data(), nullptr, nullptr, nullptr};
    const lf::MsaPoolView uView{nullptr, codesIn.data(), delIn.data(), maskIn.data()};
    const lf::MsaPoolView nullView{};

    std::vector<int> outC(n, 0), outP(n, 0);
    std::vector<float> outD(n, 0.0f), outM(n, 0.0f);
    const int okSrc[2] = {0, 1};
    const int negSrc[2] = {0, -1};

    // n == 0 early return must succeed even with null pointers and chains == 0.
    checkOkIsolated([&] {
      lf::unpackSlotRow(nullView, 0, nullptr, {}, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
      return true;
    }, "unpackSlotRow(n=0) returns early safely");

    checkThrowsIsolated<std::invalid_argument>([&] {
      lf::unpackSlotRow(pView, 0, okSrc, chainOf, 0, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects chains <= 0");
    checkThrowsIsolated<std::invalid_argument>([&] {
      lf::unpackSlotRow(pView, 0, nullptr, chainOf, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects null src");
    checkThrowsIsolated<std::invalid_argument>([&] {
      lf::unpackSlotRow(pView, 0, okSrc, chainOf, 2, n, nullptr, outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects null output codes");
    checkThrowsIsolated<std::out_of_range>([&] {
      lf::unpackSlotRow(pView, 0, okSrc, {0, 0}, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects short chainOf");
    checkThrowsIsolated<std::invalid_argument>([&] {
      lf::unpackSlotRow(nullView, 0, okSrc, chainOf, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects null unpacked pool");
    checkThrowsIsolated<std::out_of_range>([&] {
      lf::unpackSlotRow(pView, 0, okSrc, {0, 0, -1, 1}, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects negative chain index");
    checkThrowsIsolated<std::out_of_range>([&] {
      lf::unpackSlotRow(pView, 0, okSrc, {0, 0, 2, 1}, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects chain index >= chains");
    checkThrowsIsolated<std::out_of_range>([&] {
      lf::unpackSlotRow(pView, 0, negSrc, chainOf, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects negative src[c] (packed)");
    checkThrowsIsolated<std::out_of_range>([&] {
      lf::unpackSlotRow(uView, 0, negSrc, chainOf, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr);
    }, "unpackSlotRow rejects negative src[c] (unpacked)");

    // Valid packed & unpacked calls.
    lf::unpackSlotRow(pView, 0, okSrc, chainOf, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr, outP.data());
    check(outC == (std::vector<int>{1, 2, 12, 13}) && outP == (std::vector<int>{1, 1, 0, 0}),
          "unpackSlotRow packed valid output");
    lf::unpackSlotRow(uView, 0, okSrc, chainOf, 2, n, outC.data(), outD.data(), outM.data(), nullptr, nullptr, nullptr, outP.data());
    check(outC == (std::vector<int>{1, 2, 12, 13}) && outP == (std::vector<int>{0, 0, 0, 0}),
          "unpackSlotRow unpacked valid output");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "msa_draw_slot_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS msa_draw_slot_bounds_test\n");
  return 0;
}
