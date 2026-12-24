#include "folding_input.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
  using namespace lf::input;

  validateMsa("#5\t1\n>101\nACDEF\n>hit1\nACDEG\n", 5, "unpairedMsa");
  validateMsa("  # comment\r\n   \r\n>101\r\nACDEF\r\n# inline comment\r\n>hit1\r\nACaD-F\r\n", 5, "unpairedMsa");

  bool threw = false;
  try {
    validateMsa("#5\t1\n   \n", 5, "unpairedMsa");
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("no alignment rows") != std::string::npos;
  }
  assert(threw);

  threw = false;
  try {
    validateMsa("ACDEF\n", 5, "unpairedMsa");
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("beginning with >") != std::string::npos;
  }
  assert(threw);

  printf("validate_msa_comments_test: ok\n");
  return 0;
}
