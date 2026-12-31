// Standalone ASan/UBSan regression test for alias(), decode(), and buildComponent()
// bounds in featurise/ofold_features.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/ofold_features_bounds_test.cpp -pthread -ldl -o /tmp/ofold_features_bounds_test
#include "ofold_features.h"

#include <cstdio>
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

lf::ofold::Entry makeValidEntry() {
  lf::ofold::Entry e;
  e.code = "TST";
  e.type = "NON-POLYMER";
  e.names = {"C1", "O1"};
  e.symbols = {"C", "O"};
  e.leaving = {false, true};
  e.charge = {0.0, 0.0};
  e.bonds = {{"C1", "O1"}};
  e.hasRef = true;
  e.ref = {{{0.0, 0.0, 0.0}}, {{1.2, 0.0, 0.0}}};
  return e;
}

}  // namespace

int main() {
  using namespace lf::ofold;

  // 1. alias() bounds.
  checkThrowsIsolated<std::out_of_range>(
      [] { (void)alias(-1); },
      "alias rejects negative token index");
  checkThrowsIsolated<std::out_of_range>(
      [] { (void)alias(NUM_TOKENS); },
      "alias rejects token index == NUM_TOKENS");
  checkThrowsIsolated<std::out_of_range>(
      [] { (void)alias(1000); },
      "alias rejects large token index");
  check(alias(tok("B")) == tok("D") && alias(tok("A")) == tok("A"),
        "alias valid mapping preserved");

  // 2. decode() monomer bounds.
  checkThrowsIsolated<std::out_of_range>(
      [] { (void)decode(-1, 'A'); },
      "decode rejects negative monomer");
  checkThrowsIsolated<std::out_of_range>(
      [] { (void)decode(4, 'A'); },
      "decode rejects monomer == 4");
  checkThrowsIsolated<std::out_of_range>(
      [] { (void)decode(99, 'A'); },
      "decode rejects large monomer");
  checkThrowsIsolated<std::runtime_error>(
      [] { (void)decode(PROTEIN, 200); },
      "decode still rejects non-ASCII letter");
  check(decode(PROTEIN, 'A') == tok("A") && decode(RNA, 'T') == tok("RNA_U"),
        "decode valid mapping preserved");

  // 3. buildComponent() parallel vector size checks.
  {
    const Entry base = makeValidEntry();
    {
      Entry bad = base; bad.symbols.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)buildComponent(bad, NONE, {}); },
          "buildComponent rejects short symbols");
    }
    {
      Entry bad = base; bad.charge.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)buildComponent(bad, NONE, {}); },
          "buildComponent rejects short charge");
    }
    {
      Entry bad = base; bad.ref.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)buildComponent(bad, NONE, {}); },
          "buildComponent rejects short ref when hasRef is true");
    }
    {
      Entry bad = base; bad.leaving.pop_back();
      checkThrowsIsolated<std::out_of_range>(
          [&] { (void)buildComponent(bad, NONE, {"C1"}); },
          "buildComponent rejects short leaving when dropAt is non-empty");
    }

    // Valid controls: empty dropAt allows empty leaving; non-empty dropAt drops leaving atom.
    Entry noLeaving = base;
    noLeaving.leaving.clear();
    const Component c1 = buildComponent(noLeaving, NONE, {});
    check(c1.names.size() == 2 && c1.bonds.size() == 1,
          "buildComponent succeeds with empty leaving when dropAt is empty");

    const Component c2 = buildComponent(base, NONE, {"C1"});
    check(c2.names.size() == 1 && c2.names[0] == "C1",
          "buildComponent drops leaving atom cleanly");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "ofold_features_bounds_test: FAILED (%d failures)\n", gFails);
    return 1;
  }
  std::printf("PASS ofold_features_bounds_test\n");
  return 0;
}
