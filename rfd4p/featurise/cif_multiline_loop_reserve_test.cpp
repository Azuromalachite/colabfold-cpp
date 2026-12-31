// Standalone regression test for multiline loop reserve over-allocation in rfd4p/featurise/cif.h.
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Irfd4p/featurise rfd4p/featurise/cif_multiline_loop_reserve_test.cpp -o /tmp/cif_multiline_loop_reserve_test
#include "cif.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  int fails = 0;
  auto check = [&](bool cond, const char* msg) {
    if (!cond) {
      std::fprintf(stderr, "FAIL: %s\n", msg);
      ++fails;
    }
  };

  // Valid single-row multiline mmCIF loop with N=20,000 columns and 1 value per line (~440 KB).
  // Without capping estRows by maxRows = ceil(maxTokens / ncols), each of the 20,000 column
  // vectors tries to reserve ~20,001 std::strings (~4e8 strings, ~12.8 GB -> std::bad_alloc).
  constexpr size_t kCols = 20000;
  std::string doc;
  doc.reserve(kCols * 24 + 64);
  doc += "data_wide\nloop_\n";
  for (size_t c = 0; c < kCols; ++c) {
    doc += "_wide.c";
    doc += std::to_string(c);
    doc += '\n';
  }
  for (size_t c = 0; c < kCols; ++c) {
    doc += "v";
    doc += std::to_string(c);
    doc += '\n';
  }

  try {
    const auto blk = rfd4p::cif::parseBlock(doc, /*strict=*/true);
    auto itCat = blk.find("wide");
    check(itCat != blk.end(), "parsed block must contain category 'wide'");
    if (itCat != blk.end()) {
      check(itCat->second.size() == kCols, "wide category must contain all 20000 columns");
      check(itCat->second.at("c0").size() == 1 && itCat->second.at("c0")[0] == "v0",
            "first column value must match");
      const std::string lastKey = "c" + std::to_string(kCols - 1);
      const std::string lastVal = "v" + std::to_string(kCols - 1);
      check(itCat->second.at(lastKey).size() == 1 && itCat->second.at(lastKey)[0] == lastVal,
            "last column value must match");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: parseBlock threw on valid 20000-column multiline loop: %s\n", e.what());
    ++fails;
  }

  // Normal multi-row loop must still parse identically.
  {
    const std::string normal =
        "data_norm\nloop_\n_t.a\n_t.b\n1 2\n3 4\n5 6\n";
    const auto blk = rfd4p::cif::parseBlock(normal, /*strict=*/true);
    check(blk.at("t").at("a") == std::vector<std::string>({"1", "3", "5"}),
          "normal loop col a must match");
    check(blk.at("t").at("b") == std::vector<std::string>({"2", "4", "6"}),
          "normal loop col b must match");
  }

  if (fails != 0) {
    std::fprintf(stderr, "cif_multiline_loop_reserve_test: %d failure(s)\n", fails);
    return 1;
  }
  std::printf("cif_multiline_loop_reserve_test: PASS\n");
  return 0;
}
