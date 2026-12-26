// g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -DRFD4P_FEATURISE_NO_MAIN -Irfd4p/featurise rfd4p/featurise/read_weights_64bit_seek_test.cpp -o /tmp/read_weights_64bit_seek_test && /tmp/read_weights_64bit_seek_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "featurise.cpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const std::string& tag) {
    std::string suffix = tag;
#ifndef _WIN32
    suffix += "_" + std::to_string(static_cast<long long>(::getpid()));
#endif
    path = fs::temp_directory_path() / suffix;
    std::error_code ec;
    fs::remove_all(path, ec);
    assert(fs::create_directories(path, ec) || fs::is_directory(path));
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void writeFloatsAt(FILE* fp, int64_t elemOffset, const std::array<float, 4>& vals) {
  const int64_t byteOffset = elemOffset * 4;
#ifdef _WIN32
  assert(_fseeki64(fp, byteOffset, SEEK_SET) == 0);
#else
  assert(fseeko(fp, static_cast<off_t>(byteOffset), SEEK_SET) == 0);
#endif
  assert(std::fwrite(vals.data(), sizeof(float), vals.size(), fp) == vals.size());
}

#ifndef _WIN32
void expectForkExitWithStderr(void (*fn)(), const char* expectedSubstr, const char* what) {
  int pipefd[2];
  assert(::pipe(pipefd) == 0);
  pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);
    fn();
    _exit(0);
  }
  ::close(pipefd[1]);
  std::string errOut;
  char buf[256];
  for (;;) {
    const ssize_t got = ::read(pipefd[0], buf, sizeof buf);
    if (got <= 0) break;
    errOut.append(buf, static_cast<size_t>(got));
  }
  ::close(pipefd[0]);
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
    std::fprintf(stderr, "expected non-zero clean exit for %s (status=%d, stderr=%s)\n",
                 what, status, errOut.c_str());
    assert(false);
  }
  if (expectedSubstr && errOut.find(expectedSubstr) == std::string::npos) {
    std::fprintf(stderr, "expected stderr containing '%s' for %s, got '%s'\n",
                 expectedSubstr, what, errOut.c_str());
    assert(false);
  }
}
#endif

}  // namespace

int main() {
  using namespace rfd4p::featurise;

  // 1. Sparse model.bin > 4 GiB: verify 64-bit seeks at 2.5 GiB (bit 31 set -> negative
  //    32-bit long), 4 GiB (wraps to byte 0 in 32-bit long), and 4 GiB + 16 bytes (wraps
  //    to byte 16 in 32-bit long) read the exact sentinel floats instead of poison data at
  //    bytes 0..31 or failing.
  {
    TempDir dir("lf_rfd4p_readweights_64bit");
    constexpr int64_t kOff2p5GiB = 671088640LL;     // 2.5 GiB / 4  (byte 0x0A0000000)
    constexpr int64_t kOff4GiB = 1073741824LL;      // 4.0 GiB / 4  (byte 0x100000000)
    constexpr int64_t kOff4GiBPlus16 = 1073741828LL;  // (4 GiB + 16) / 4 (byte 0x100000010)

    const std::array<float, 4> kPoison0 = {-111.0f, -222.0f, -333.0f, -444.0f};
    const std::array<float, 4> kPoison16 = {-555.0f, -666.0f, -777.0f, -888.0f};
    const std::array<float, 4> kWant2p5 = {2.5f, 12.25f, -7.75f, 512.5f};
    const std::array<float, 4> kWant4g = {4.25f, -13.5f, 27.75f, 1024.125f};
    const std::array<float, 4> kWant4g16 = {4096.5f, -0.125f, 3.5f, 99.25f};

    FILE* bin = std::fopen((dir.path / "model.bin").string().c_str(), "wb");
    assert(bin != nullptr);
    writeFloatsAt(bin, 0, kPoison0);
    writeFloatsAt(bin, 4, kPoison16);
    writeFloatsAt(bin, kOff2p5GiB, kWant2p5);
    writeFloatsAt(bin, kOff4GiB, kWant4g);
    writeFloatsAt(bin, kOff4GiBPlus16, kWant4g16);
    assert(std::fclose(bin) == 0);

    {
      std::ofstream idx(dir.path / "model.idx");
      idx << "m meta/version 1\n";
      idx << "t w/poison0 0 4\n";
      idx << "t w/at_2p5g " << kOff2p5GiB << " 4\n";
      idx << "t w/at_4g " << kOff4GiB << " 4\n";
      idx << "t w/at_4g_plus16 " << kOff4GiBPlus16 << " 4\n";
    }

    const Weights w = readWeights(dir.path.string(), {"w/at_2p5g", "w/at_4g", "w/at_4g_plus16"});
    auto checkSlice = [&](const std::string& name, const std::array<float, 4>& expected) {
      const auto [ptr, cnt] = w.slice(name);
      assert(cnt == expected.size());
      for (size_t i = 0; i < expected.size(); ++i) assert(ptr[i] == expected[i]);
    };
    checkSlice("w/at_2p5g", kWant2p5);
    checkSlice("w/at_4g", kWant4g);
    checkSlice("w/at_4g_plus16", kWant4g16);
  }

  // 2. Zero-length wanted tensor must not pass nullptr to fread (UBSan nonnull-attribute).
  {
    TempDir dir("lf_rfd4p_readweights_zero");
    {
      std::ofstream idx(dir.path / "model.idx");
      idx << "t w/empty 0 0\n";
    }
    {
      std::ofstream bin(dir.path / "model.bin", std::ios::binary);
      const float z = 0.0f;
      bin.write(reinterpret_cast<const char*>(&z), sizeof(z));
    }
    const Weights w = readWeights(dir.path.string(), {"w/empty"});
    const auto [ptr, cnt] = w.slice("w/empty");
    (void)ptr;
    assert(cnt == 0);
  }

#ifndef _WIN32
  // 3. off + len overflow in byte units ((off + len) * 4 > INT64_MAX) must fail closed at
  //    model.idx validation before opening model.bin.
  expectForkExitWithStderr([]() {
    TempDir dir("lf_rfd4p_readweights_off_plus_len_ovf");
    {
      std::ofstream idx(dir.path / "model.idx");
      idx << "t w/overflow " << static_cast<long long>(INT64_MAX / 4) << " 4\n";
    }
    // Deliberately omit model.bin: invalid index entry must reject before opening model.bin.
    (void)readWeights(dir.path.string(), {"w/overflow"});
  }, "invalid weight entry", "off + len byte-offset overflow");

  // 4. Oversized len >= 2^32 (which would wrap 32-bit size_t to 4) must be rejected.
  expectForkExitWithStderr([]() {
    TempDir dir("lf_rfd4p_readweights_len_wrap");
    {
      std::ofstream idx(dir.path / "model.idx");
      idx << "t w/huge " << 0 << " " << ((1LL << 32) + 4LL) << "\n";
    }
    (void)readWeights(dir.path.string(), {"w/huge"});
  }, "invalid weight entry", "len >= 2^32 overflow");

  // 5. Short/truncated model.bin must fail closed on read past EOF.
  expectForkExitWithStderr([]() {
    TempDir dir("lf_rfd4p_readweights_eof");
    {
      std::ofstream idx(dir.path / "model.idx");
      idx << "t w/past_eof 1073741824 4\n";
    }
    {
      std::ofstream bin(dir.path / "model.bin", std::ios::binary);
      const float z = 1.0f;
      bin.write(reinterpret_cast<const char*>(&z), sizeof(z));
    }
    (void)readWeights(dir.path.string(), {"w/past_eof"});
  }, "runs past", "seek/read past EOF");
#endif

  std::printf("read_weights_64bit_seek_test: ok\n");
  return 0;
}
