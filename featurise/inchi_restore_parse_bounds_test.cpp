// Standalone collecting-assertion ASan/UBSan regression test for parser integer overflow and
// malformed /b, /t, and /h bounds in featurise/inchi_restore.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/inchi_restore_parse_bounds_test.cpp -o /tmp/inchi_restore_parse_bounds_test
#include "inchi_restore.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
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

}  // namespace

int main() {
  using namespace lf::chem::inchi;

  // 1. parse_detail::jsNumber strict int32 range and overflow checks.
  {
    check(parse_detail::jsNumber("") == 0, "jsNumber empty -> 0");
    check(parse_detail::jsNumber("0") == 0, "jsNumber 0 -> 0");
    check(parse_detail::jsNumber("-0") == 0, "jsNumber -0 -> 0");
    check(parse_detail::jsNumber("+42") == 42, "jsNumber +42 -> 42");
    check(parse_detail::jsNumber("2147483647") == INT32_MAX, "jsNumber INT32_MAX");
    check(parse_detail::jsNumber("-2147483648") == INT32_MIN, "jsNumber INT32_MIN");

    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::jsNumber("2147483648"); },
                                            "jsNumber rejects INT32_MAX + 1");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::jsNumber("-2147483649"); },
                                            "jsNumber rejects INT32_MIN - 1");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::jsNumber("99999999999999999999999999999"); },
                                            "jsNumber rejects huge positive overflow without UBSan");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::jsNumber("-99999999999999999999999999999"); },
                                            "jsNumber rejects huge negative overflow without UBSan");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::jsNumber("+"); },
                                            "jsNumber rejects bare '+'");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::jsNumber("12x"); },
                                            "jsNumber rejects trailing non-digit");

    checkThrowsIsolated<std::runtime_error>([] { (void)parseInchi("InChI=1S/CH4/h1H4/q+99999999999999999999"); },
                                            "parseInchi rejects overflowing /q charge");
    checkThrowsIsolated<std::runtime_error>([] { (void)parseInchi("InChI=1S/p+99999999999999999999"); },
                                            "parseInchi rejects overflowing /p protons");
  }

  // 2. /b and /t strict non-empty ASCII-digit atom index validation in parseInchi.
  {
    for (const char* bad : {
             "InChI=1S/C2H4/c1-2/h1-2H2/b-1+",
             "InChI=1S/C2H4/c1-2/h1-2H2/b+1-+2+",
             "InChI=1S/C2H4/c1-2/h1-2H2/b1--2+",
             "InChI=1S/C2H4/c1-2/h1-2H2/b1-+2+",
             "InChI=1S/C2H4/c1-2/h1-2H2/b-1-2+",
             "InChI=1S/CH4/h1H4/t-1+",
             "InChI=1S/CH4/h1H4/t+1+",
             "InChI=1S/CH4/h1H4/t-+",
         }) {
      checkThrowsIsolated<std::runtime_error>([bad] { (void)parseInchi(bad); }, bad);
    }

    // Preserve /t0+ and /b0-1+ throwing std::runtime_error downstream (inchi_restore_bounds_test compatibility).
    checkThrowsIsolated<std::runtime_error>([] {
      Parsed p = parseInchi("InChI=1S/CH4/h1H4/t0+");
      (void)stereoOfParsed(p);
    }, "preserve /t0+ rejection");
    checkThrowsIsolated<std::runtime_error>([] {
      Parsed p = parseInchi("InChI=1S/CH4/h1H4/b0-1+");
      (void)stereoOfParsed(p);
    }, "preserve /b0-1+ rejection");

    // Valid /b and /t still parse cleanly.
    const Parsed vb = parseInchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3+");
    check(vb.components.size() == 1 && vb.components[0].stereoBonds.size() == 1 &&
              vb.components[0].stereoBonds[0].a == 3 && vb.components[0].stereoBonds[0].b == 2,
          "valid /b parses intact");
    const Parsed vt = parseInchi("InChI=1S/C4H10O/c1-3-4(2)5/h4-5H,3H2,1-2H3/t4-/m0/s1");
    check(vt.components.size() == 1 && vt.components[0].stereoCentres.size() == 1 &&
              vt.components[0].stereoCentres[0].atom == 3,
          "valid /t parses intact");
  }

  // 3. parseHydrogens mobile-H endpoints, bounded past-end fixedH growth, and count overflow.
  {
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("(H,1,,2)", 3); },
                                            "parseHydrogens rejects empty interior mobile-H endpoint");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("(H,,1)", 3); },
                                            "parseHydrogens rejects empty leading mobile-H endpoint");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("(H,1,)", 3); },
                                            "parseHydrogens rejects empty trailing mobile-H endpoint");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("100000H", 1); },
                                            "parseHydrogens rejects past-end fixedH index without growth");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("1-2000000H", 1); },
                                            "parseHydrogens rejects excessive atom range");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("2147483647-2147483647H", 1); },
                                            "parseHydrogens rejects INT32_MAX range without INT32_MAX+1 UB");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("1H2147483647,1H", 1); },
                                            "parseHydrogens rejects fixedH count overflow");
    checkThrowsIsolated<std::runtime_error>([] { (void)parse_detail::parseHydrogens("1H", -1); },
                                            "parseHydrogens rejects negative n");

    // Preserve H2 (n == 0, a == 0) and valid acetic acid mobile-H group.
    const Parsed h2 = parseInchi("InChI=1S/H2/h1H");
    check(h2.components.size() == 1 && h2.components[0].atoms.empty() &&
              h2.components[0].fixedH.size() == 1 &&
              h2.components[0].fixedH[0] == parse_detail::JS_NAN,
          "InChI=1S/H2/h1H preserves n==0 fixedH[0]==JS_NAN");
    const auto h2Atoms = atomsFromComponent(h2.components[0]);
    check(h2Atoms.empty(), "H2 atomsFromComponent stays empty");

    const Parsed aa = parseInchi("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)");
    check(aa.components.size() == 1 &&
              aa.components[0].fixedH == (std::vector<int>{3, 0, 0, 0}) &&
              aa.components[0].groups.size() == 1 &&
              aa.components[0].groups[0].endpoints == (std::vector<int>{2, 3}),
          "valid acetic acid /h parses intact");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "inchi_restore_parse_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS inchi_restore_parse_bounds_test\n");
  return 0;
}
