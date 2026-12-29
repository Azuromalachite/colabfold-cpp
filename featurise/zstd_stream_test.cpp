#include "zstd.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

static std::string fromHex(const char* hex) {
  std::string out;
  auto val = [](char c) -> unsigned {
    if (c >= '0' && c <= '9') return (unsigned)(c - '0');
    if (c >= 'a' && c <= 'f') return (unsigned)(c - 'a' + 10);
    return (unsigned)(c - 'A' + 10);
  };
  for (size_t i = 0; hex[i] && hex[i + 1]; i += 2)
    out.push_back((char)((val(hex[i]) << 4) | val(hex[i + 1])));
  return out;
}

#ifndef _WIN32
template <typename Fn>
static void expectExitFailure(Fn&& fn) {
  fflush(nullptr);
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    freopen("/dev/null", "w", stderr);
    fn();
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
}
#endif

int main() {
  // Three complete frames: "A" (10 B) + empty frame (9 B) + "B" (10 B) = 29 B.
  const std::string threeFrames = fromHex("28b52ffd20010900004128b52ffd200001000028b52ffd200109000042");
  assert(threeFrames.size() == 29);
  assert(lf::zstd::decompress(threeFrames, "threeFrames") == "AB");

  // Single complete frame "A" (ensures no extra empty-input flush call after rc == 0).
  const std::string singleA = fromHex("28b52ffd200109000041");
  assert(lf::zstd::decompress(singleA, "singleA") == "A");

  // A skippable frame first ("abc"), then "A": still a zstd stream. Its neighbours and plain text are not.
  const std::string skipFirst = fromHex("502a4d1803000000616263") + singleA, skipLast = fromHex("5f2a4d1803000000616263") + singleA;
  assert(lf::zstd::isCompressed(skipFirst) && lf::zstd::decompress(skipFirst, "skipFirst") == "A");
  assert(lf::zstd::isCompressed(skipLast) && lf::zstd::decompress(skipLast, "skipLast") == "A");
  assert(lf::zstd::isCompressed(singleA));
  for (const char* no : {"4f2a4d1803000000", "602a4d1803000000", "28b52f", ""}) assert(!lf::zstd::isCompressed(fromHex(no)));
  assert(!lf::zstd::isCompressed(">query\nPLUMB\n"));

  // Two-frame "A" + "B" missing the final byte (19 B): must be refused as truncated.
  const std::string truncated = fromHex("28b52ffd20010900004128b52ffd2001090000");
  assert(truncated.size() == 19);
  bool threw = false;
  try { (void)lf::zstd::decompress(truncated, "truncated"); }
  catch (const std::runtime_error& e) {
    threw = true;
    assert(std::string(e.what()).find("truncated: zstd:") != std::string::npos);
  }
  assert(threw);
  assert(lf::zstd::decompress(singleA, "next") == "A");

#ifndef _WIN32
  const auto tmpDir = std::filesystem::temp_directory_path();
  std::string tmpThree = (tmpDir / ("zstd_stream_test_three_" + std::to_string(getpid()) + ".zst")).string();
  std::string tmpTrunc = (tmpDir / ("zstd_stream_test_trunc_" + std::to_string(getpid()) + ".zst")).string();
  auto writeBin = [](const std::string& p, const std::string& data) {
    FILE* f = fopen(p.c_str(), "wb");
    assert(f);
    assert(fwrite(data.data(), 1, data.size(), f) == data.size());
    fclose(f);
  };
  writeBin(tmpThree, threeFrames);
  writeBin(tmpTrunc, truncated);

  std::string streamed;
  lf::zstd::decompressFile(tmpThree, [&](const char* d, size_t n) {
    streamed.append(d, n);
    return true;
  });
  assert(streamed == "AB");

  // Early stop by sink returning false is intentional and must not fail even on truncated tail.
  std::string early;
  lf::zstd::decompressFile(tmpTrunc, [&](const char* d, size_t n) {
    early.append(d, n);
    return false;
  });
  assert(early == "A");

  expectExitFailure([&] {
    lf::zstd::decompressFile(tmpTrunc, [&](const char*, size_t) { return true; });
  });

  remove(tmpThree.c_str());
  remove(tmpTrunc.c_str());
#endif

  printf("zstd_stream_test: ok\n");
  return 0;
}
