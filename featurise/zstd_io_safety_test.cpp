// Regression test for I/O error checks and RAII cleanup in featurise/zstd.h:
//   1. readTextOrCompressed() and decompressFile() check ferror(f) so reading a directory
//      fails cleanly instead of silently succeeding with empty output.
//   2. decompressFile() releases FILE* and ZSTD_DStream via RAII when sink() throws.
//   3. Valid zstd and plain-text inputs continue to round-trip cleanly.
#include "zstd.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

std::string fromHex(const char* hex) {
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

template <typename Fn>
bool exitsNonZero(Fn&& fn) {
  std::fflush(nullptr);
  pid_t pid = fork();
  if (pid < 0) {
    std::fprintf(stderr, "FAIL: fork failed\n");
    ++gFailed;
    return false;
  }
  if (pid == 0) {
    if (!std::freopen("/dev/null", "w", stderr)) _exit(99);
    fn();
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) {
    std::fprintf(stderr, "FAIL: waitpid failed\n");
    ++gFailed;
    return false;
  }
  return WIFEXITED(status) && WEXITSTATUS(status) != 0;
}

int countOpenFds() {
  int count = 0;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/proc/self/fd", ec)) {
    (void)entry;
    ++count;
  }
  return ec ? -1 : count;
}

}  // namespace

int main() {
  const fs::path base = fs::temp_directory_path() / ("zstd_io_safety_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(base, ec);
  fs::create_directories(base / "subdir", ec);
  check(!ec, "create temp directory");

  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code rmEc;
      fs::remove_all(dir, rmEc);
    }
  } cleanup{base};

  const std::string dirPath = (base / "subdir").string();
  const std::string zstPath = (base / "hello.zst").string();
  const std::string txtPath = (base / "plain.txt").string();

  // Valid single-frame zstd payload ("A") and multi-frame ("AB").
  const std::string singleA = fromHex("28b52ffd200109000041");
  const std::string threeFrames = fromHex("28b52ffd20010900004128b52ffd200001000028b52ffd200109000042");

  auto writeBin = [](const std::string& path, const std::string& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("fopen failed");
    const size_t wrote = std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
    if (wrote != data.size()) throw std::runtime_error("fwrite failed");
  };
  writeBin(zstPath, threeFrames);
  writeBin(txtPath, "hello plain\n");

  // 1. readTextOrCompressed(dir, &ok) must report ok == false instead of succeeding with "".
  {
    bool ok = true;
    const std::string got = lf::zstd::readTextOrCompressed(dirPath, &ok);
    check(!ok, "readTextOrCompressed(dir, &ok) must set ok = false");
    check(got.empty(), "readTextOrCompressed(dir, &ok) must return empty string on error");
  }

  // 2. readTextOrCompressed(dir) without ok pointer must exit non-zero.
  check(exitsNonZero([&] { (void)lf::zstd::readTextOrCompressed(dirPath); }),
        "readTextOrCompressed(dir) without ok must exit non-zero");

  // 3. decompressFile(dir, sink) must exit non-zero on read error (EISDIR).
  check(exitsNonZero([&] {
          lf::zstd::decompressFile(dirPath, [](const char*, size_t) { return true; });
        }),
        "decompressFile(dir) must exit non-zero on fread error");

  // 4. Throwing sink inside decompressFile() must not leak FILE* FD or ZSTD_DStream (checked by FD count + LSan).
  {
    // Warm up libzstd dlopen before counting FDs.
    check(lf::zstd::decompress(singleA, "warmup") == "A", "warmup decompress");
    const int fdsBefore = countOpenFds();
    bool caught = false;
    try {
      lf::zstd::decompressFile(zstPath, [](const char*, size_t) -> bool {
        throw std::runtime_error("sink abort");
      });
    } catch (const std::runtime_error& e) {
      caught = (std::string(e.what()) == "sink abort");
    }
    const int fdsAfter = countOpenFds();
    check(caught, "throwing sink exception propagated");
    check(fdsBefore > 0 && fdsAfter == fdsBefore,
          "decompressFile throwing sink must not leak FILE* descriptor");
  }

  // 5. Positive controls: valid compressed and plain-text files still work cleanly.
  {
    std::string streamed;
    lf::zstd::decompressFile(zstPath, [&](const char* d, size_t n) {
      streamed.append(d, n);
      return true;
    });
    check(streamed == "AB", "valid decompressFile smoke");

    bool okZst = false;
    check(lf::zstd::readTextOrCompressed(zstPath, &okZst) == "AB" && okZst,
          "valid readTextOrCompressed(zst) smoke");

    bool okTxt = false;
    check(lf::zstd::readTextOrCompressed(txtPath, &okTxt) == "hello plain\n" && okTxt,
          "valid readTextOrCompressed(plain) smoke");
  }

  if (gFailed) {
    std::fprintf(stderr, "zstd_io_safety_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("zstd_io_safety_test: ok\n");
  return 0;
}
