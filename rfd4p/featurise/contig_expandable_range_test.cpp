// Offline regression for malformed and inverted expandable contig length ranges in rfd4p::contig::parseToken.
// c++ -std=c++17 -O2 rfd4p/featurise/contig_expandable_range_test.cpp -o /tmp/contig_expandable_range_test && /tmp/contig_expandable_range_test
#include "contig.h"
#include <cassert>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static bool refuses(const std::string& tok) {
  pid_t pid = fork();
  if (pid == 0) {
    (void)rfd4p::contig::parseToken(tok);
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}

int main() {
  // 1. Valid expandable tokens parse identically.
  {
    const auto a = rfd4p::contig::parseToken("10-20");
    assert(a.kind == rfd4p::contig::Token::EXPANDABLE && a.segMin == 10 && a.segMax == 20);
    const auto b = rfd4p::contig::parseToken("h1:0-5P");
    assert(b.kind == rfd4p::contig::Token::EXPANDABLE && b.name == "h1" && b.segMin == 0 && b.segMax == 5);
    const auto c = rfd4p::contig::parseToken("7");
    assert(c.kind == rfd4p::contig::Token::EXPANDABLE && c.segMin == 7 && c.segMax == 7);
  }

  // 2. Malformed and inverted expandable ranges must be refused rather than silently misparsed via atoi.
  for (const char* bad : {"10-5", "h1:10-5P", "5-", "-5", "1-2-3", "--", "999999999999"}) {
    assert(refuses(bad));
  }

  std::cout << "rfd4p::contig expandable range validation tests passed\n";
  return 0;
}
