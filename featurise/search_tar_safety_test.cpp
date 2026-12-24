// Offline regression for lf::search::readTarFiles and lf::search::extractTemplateHits:
// strict octal parsing without uint64->double->size_t UB/wraparound, and INT_MAX bounds before (int) casts.
// c++ -std=c++20 -O2 -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread featurise/search_tar_safety_test.cpp -o /tmp/search_tar_safety_test && /tmp/search_tar_safety_test
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "search.h"

static std::string makeTarHeader(const char* name, const char* sizeField, char type = '0') {
  std::string h(512, '\0');
  std::memcpy(&h[0], name, std::strlen(name));
  std::memcpy(&h[124], sizeField, std::strlen(sizeField));
  h[156] = type;
  std::memcpy(&h[257], "ustar", 5);
  return h;
}

static bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

int main() {
  std::atomic<bool> done{false};
  std::thread watchdog([&] {
    for (int i = 0; i < 150; ++i) {
      if (done.load()) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::cerr << "FAIL: readTarFiles hung (infinite loop on malformed tar size)\n";
    std::fflush(stderr);
    std::_Exit(1);
  });

  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  // 1. Negative octal size "-4000" at offset 1536 previously wrapped offset back to 0 (infinite loop).
  {
    std::string tar;
    tar += makeTarHeader("pad1.a3m", "2000");
    tar.append(1024, 'A');
    tar += makeTarHeader("bad.a3m", "-4000");
    tar.append(1024, '\0');
    check(throwsRuntime([&] { (void)lf::search::readTarFiles(tar); }),
          "readTarFiles must reject negative octal size '-4000' without looping");
  }

  // 2. Negative octal "-1", signed "+5", trailing non-octal "5x", invalid digit "8", and ERANGE overflow.
  for (const char* bad : {"-1", "+5", "5x", "8", "0128", "77777777777777777777777"}) {
    std::string tar = makeTarHeader("a.a3m", bad);
    tar.append(1024, '\0');
    std::string msg = std::string("readTarFiles must reject invalid size '") + bad + "'";
    check(throwsRuntime([&] { (void)lf::search::readTarFiles(tar); }), msg.c_str());
  }

  // 3. Valid large octal sizes exceeding archive length must throw truncated (no double rounding / size_t wrap).
  for (const char* huge : {"77777777777", "177777777777", "777777777777"}) {
    std::string tar = makeTarHeader("big.a3m", huge);
    tar.append(1024, '\0');
    std::string msg = std::string("readTarFiles must reject oversized entry '") + huge + "'";
    check(throwsRuntime([&] { (void)lf::search::readTarFiles(tar); }), msg.c_str());
  }

  // 4. Truncated real entry must throw.
  {
    std::string tar = makeTarHeader("short.a3m", "100");
    tar.append(10, 'x');
    check(throwsRuntime([&] { (void)lf::search::readTarFiles(tar); }),
          "readTarFiles must reject truncated entry");
  }

  // 5. Valid ustar archive with leading spaces / zeros, "./" prefix, zero-byte file, and unpadded tail.
  {
    std::string tar;
    tar += makeTarHeader("./uniref.a3m", "00000000005");
    std::string body(512, '\0');
    std::memcpy(&body[0], ">1\nA\n", 5);
    tar += body;
    tar += makeTarHeader("empty.a3m", "   0 ");
    tar += makeTarHeader("dir/", "0", '5');
    tar += makeTarHeader("unpadded.a3m", "3");
    tar += "abc";  // exact dataEnd == bytes.size(), no trailing 509-byte pad
    auto files = lf::search::readTarFiles(tar);
    check(files.size() == 3, "valid tar returns 3 regular files");
    if (files.size() == 3) {
      check(files[0].first == "uniref.a3m" && files[0].second == ">1\nA\n", "uniref.a3m parsed intact");
      check(files[1].first == "empty.a3m" && files[1].second.empty(), "empty.a3m parsed intact");
      check(files[2].first == "unpadded.a3m" && files[2].second == "abc", "unpadded final entry parsed intact");
    }
  }

  // 6. extractTemplateHits must ignore query IDs whose chainIndex > INT_MAX (previously float-to-int UB).
  {
    std::vector<std::pair<std::string, std::string>> files = {{
        "pdb70.m8",
        "100000000000000000000\t1abc_A\t0.9\t10\t1\t0\t1\t10\t1\t10\t1e-5\t100\n"
        "101\t2def_B\t0.8\t10\t2\t0\t1\t10\t1\t10\t1e-4\t90\n",
    }};
    auto hits = lf::search::extractTemplateHits(files);
    check(hits.size() == 1 && hits.count(0) == 1 && hits[0].size() == 1 && hits[0][0].id == "2def",
          "extractTemplateHits skips query ID overflowing int and keeps valid query 101");
  }

  done = true;
  watchdog.join();
  if (failed) return 1;
  std::cout << "PASS: search.h tar and template hit bounds safety tests passed\n";
  return 0;
}
