// Run without arguments to check byte and sink parity. --bench takes plain files
// with .zst siblings. See zstd_perf_test.py for the fill and ABBA checks.
#include "zstd.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#ifdef ZSTD_TEST_CODEGEN
// Positive control for the opt-in IR check. An unknown lowering must not pass
// as zero clears. Keep this out of the parity and timing binaries.
extern "C" void zstd_fill_control(void (*consume)(char*)) {
  std::vector<char> buf(1u << 20);
  consume(buf.data());
}
#endif

namespace {
using std::string;
namespace z = lf::zstd;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

uint64_t digest = 14695981039346656037ULL;
void hashBytes(const string& bytes) {
  for (unsigned char c : bytes) digest = (digest ^ c) * 1099511628211ULL;
}

// No content size, 128 KiB window. Raw blocks cross input boundaries and RLE
// blocks expand across output boundaries without needing a compressor.
string frame(const string& bytes) {
  string encoded("\x28\xb5\x2f\xfd\x00\x38", 6);
  size_t pos = 0;
  do {
    const string block = bytes.substr(pos, 128u << 10);
    pos += block.size();
    const bool run = !block.empty() && block.find_first_not_of(block[0]) == string::npos;
    const size_t header = (block.size() << 3) | (run ? 2u : 0u) | (pos == bytes.size());
    for (int shift : {0, 8, 16}) encoded.push_back(char((header >> shift) & 255));
    encoded.append(block, 0, run ? 1 : block.size());
  } while (pos < bytes.size());
  return encoded;
}

string streamed(const string& path, bool trace = false) {
  string out;
  z::decompressFile(path, [&](const char* data, size_t n) {
    check(n != 0, "empty callback");
    if (trace) hashBytes(std::to_string(n) + ":");
    out.append(data, n);
    return true;
  });
  return out;
}

void parity() {
  string path = (std::filesystem::temp_directory_path() / "zstd_parity_XXXXXX").string();
  int fd = mkstemp(path.data());
  check(fd >= 0, "create fixture");
  close(fd);
  struct Cleanup {
    const string& path;
    ~Cleanup() { std::remove(path.c_str()); }
  } cleanup{path};
  auto write = [&](const string& bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(bytes.data(), bytes.size());
    f.close();
    check(bool(f), "write fixture");
  };
  auto verify = [&](const string& input, const string& expected) {
    check(z::decompress(input) == expected, "memory bytes");
    write(input);
    const string got = streamed(path, true);
    check(got == expected, "sink bytes");
    hashBytes(got);
    bool ok = false;
    check(z::readTextOrCompressed(path, &ok) == expected && ok, "auto-detection");
  };

  verify("", "");
  verify(frame(""), "");
  string binary;
  for (size_t i = 0; i < 2 * 1048576 + 37; ++i) binary.push_back(char(i % 256));
  for (size_t n : {1, 131071, 131072, 131073, 1048575, 1048576, 1048577, 2097189}) {
    const string data = binary.substr(0, n);
    verify(frame(data), data);
  }
  const string run(2 * 1048576 + 11, '\x9a');
  const string prefix("A\0\xff", 3);
  const string many = frame(prefix) + frame("") + frame(run) + frame(binary);
  verify(many, prefix + run + binary);
  write(many.substr(0, many.size() - 1));
  int calls = 0;
  z::decompressFile(path, [&](const char* p, size_t n) {
    ++calls;
    check(string(p, n) == prefix, "first frame");
    return false;
  });
  check(calls == 1, "early stop");
  write(binary);
  check(z::readTextOrCompressed(path) == binary, "plain binary");
  std::printf("zstd parity ok  bytes+chunks=%016llx\n", (unsigned long long)digest);
}

string read(const string& path) {
  std::ifstream f(path, std::ios::binary);
  check(bool(f), "open benchmark input");
  return string(std::istreambuf_iterator<char>(f), {});
}

struct Sample { string plain, path, compressed; };

template<class Decode>
long long measure(const std::vector<Sample>& samples, Decode decode) {
  using Clock = std::chrono::steady_clock;
  auto pass = [&] {
    for (const auto& s : samples) check(decode(s) == s.plain, "benchmark bytes");
  };
  for (int i = 0; i < 8; ++i) pass();
  const auto start = Clock::now();
  for (int i = 0; i < 1024; ++i) pass();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) { parity(); return 0; }
  if (argc < 3 || string(argv[1]) != "--bench") return 2;
  std::vector<Sample> samples;
  for (int i = 2; i < argc; ++i) {
    const string path = string(argv[i]) + ".zst";
    samples.push_back({read(argv[i]), path, read(path)});
    const auto& s = samples.back();
    check(z::isCompressed(s.compressed), "expected a zstd frame");
    const string got = z::decompress(s.compressed);
    check(got == s.plain && streamed(path) == got, "fixture bytes");
    hashBytes(got);
  }
  const auto memory = measure(samples, [](const Sample& s) { return z::decompress(s.compressed); });
  const auto file = measure(samples, [](const Sample& s) { return streamed(s.path); });
  std::printf("%lld %lld %016llx\n", memory, file, (unsigned long long)digest);
}
