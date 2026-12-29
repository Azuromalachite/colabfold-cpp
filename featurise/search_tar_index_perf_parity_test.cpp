// Parity test for lazy open-addressed path index in lf::search::readTarFiles().
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//       -I. -Ifeaturise featurise/search_tar_index_perf_parity_test.cpp -pthread -o /tmp/tar_idx_test && /tmp/tar_idx_test
#include "search.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

static std::string makeHeader(const std::string& name, size_t size) {
  std::string h(512, '\0');
  std::memcpy(h.data(), name.data(), std::min<size_t>(name.size(), 100));
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%011zo", size);
  std::memcpy(h.data() + 124, buf, 12);
  h[156] = '0';
  return h;
}

static void appendEntry(std::string& tar, const std::string& name, const std::string& body) {
  tar += makeHeader(name, body.size());
  tar += body;
  const size_t rem = body.size() % 512;
  if (rem) tar.append(512 - rem, '\0');
}

int main() {
  for (int n : {1, 31, 32, 33, 64, 128}) {
    std::string tar;
    for (int i = 0; i < n; ++i) {
      appendEntry(tar, (i % 2 ? "./" : "") + std::string("f_") + std::to_string(i), "v1_" + std::to_string(i));
    }
    // Overwrite first, boundary (31), and last entries with and without "./" prefix.
    appendEntry(tar, "./f_0", "new_0");
    if (n > 31) appendEntry(tar, "f_31", "new_31");
    appendEntry(tar, "f_" + std::to_string(n - 1), "new_last");
    tar.append(1024, '\0');
    const auto files = lf::search::readTarFiles(tar);
    assert(files.size() == (size_t)n);
    for (int i = 0; i < n; ++i) {
      assert(files[i].first == "f_" + std::to_string(i));
      if (i == n - 1) assert(files[i].second == "new_last");
      else if (i == 31 && n > 31) assert(files[i].second == "new_31");
      else if (i == 0) assert(files[i].second == "new_0");
      else assert(files[i].second == "v1_" + std::to_string(i));
    }
  }
  std::printf("search_tar_index_perf_parity_test: ok\n");
  return 0;
}
