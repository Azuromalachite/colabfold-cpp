// CPU-only BinaryCIF column checks. Use --bench to time valid inputs on either revision.
#include "bcif.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace rfd4p::bcif;

Msg number(long long x) {
  Msg m;
  m.k = Msg::Int;
  m.i = x;
  return m;
}

Msg encoding(const char* kind, std::vector<std::pair<string, Msg>> fields = {}) {
  Msg name, m;
  name.k = Msg::Str;
  name.s = kind;
  m.k = Msg::Map;
  m.m = std::move(fields);
  m.m.emplace_back("kind", std::move(name));
  return m;
}

Msg packing(int width, bool unsign) {
  Msg flag;
  flag.k = Msg::Bool;
  flag.b = unsign;
  return encoding("IntegerPacking", {{"isUnsigned", flag}, {"byteCount", number(width)}});
}

struct Input {
  Msg data, enc;
  Input(string bytes, int type, vector<Msg> transforms = {}) {
    data.k = Msg::Bin;
    data.s = std::move(bytes);
    enc.k = Msg::Arr;
    enc.a = std::move(transforms);
    enc.a.push_back(encoding("ByteArray", {{"type", number(type)}}));
  }
};

void check(const Column& col, const vector<double>& expected) {
  if (col.strings || !col.str.empty() || col.num.size() != expected.size() ||
      (!expected.empty() && std::memcmp(col.num.data(), expected.data(), expected.size() * sizeof(double))))
    throw std::runtime_error("decoded column differs from source bytes");
}

int regressions() {
  int failures = 0;
  auto reject = [&](const char* name, const Input& input) {
    try {
      const auto got = decode(input.data, input.enc);
      std::fprintf(stderr, "FAIL %s accepted (%zu output values)\n", name, got.num.size());
      ++failures;
    } catch (const std::runtime_error&) {}
  };
  const auto run = encoding("RunLength");
  reject("partial Int16", {string("\x01\x00\x02", 3), 2});
  reject("partial Float32", {string(7, '\0'), 32});
  reject("partial Float64", {string(15, '\0'), 33});
  reject("dangling signed upper", {"\x05\x7f", 1, {packing(1, false)}});
  reject("dangling signed lower", {"\x05\x80", 1, {packing(1, false)}});
  reject("dangling unsigned chain", {"\x05\xff\xff", 4, {packing(1, true)}});
  reject("dangling Int16", {string("\x00\x80", 2), 2, {packing(2, false)}});
  reject("dangling Uint16", {"\xff\xff", 5, {packing(2, true)}});
  reject("unpaired run value", {"\x05\x02\x07", 4, {run}});
  reject("fractional repeat", {string("\0\0\x80\x3f\0\0\xc0\x3f", 8), 32, {run}}); // 1, 1.5
  Msg ip = packing(1, true);
  ip.m.emplace_back("srcSize", number(2));
  reject("packing size mismatch", {"\xff\x01", 4, {ip}});
  const auto sizedRun = encoding("RunLength", {{"srcSize", number(3)}});
  reject("run size mismatch", {"\x05\x02", 4, {sizedRun}});
  reject("non-numeric run size", {"", 4, {encoding("RunLength", {{"srcSize", Msg{}}})}});

  const Input empty("", 1, {packing(1, false)});
  check(decode(empty.data, empty.enc), {});
  const Input exact(string("\x7f\0\x80\0\x7f\x7f\x01\x80\x80\xff", 10), 1, {packing(1, false)});
  check(decode(exact.data, exact.enc), {127, -128, 255, -257});
  const Input runs(string("\x05\x02\x09\0\x07\x01", 6), 4, {sizedRun, packing(1, true)});
  check(decode(runs.data, runs.enc), {5, 5, 7});
  const Input unsignedExact(string("\xff\xff\0\0\x01\0", 6), 5, {packing(2, true)});
  check(decode(unsignedExact.data, unsignedExact.enc), {65535, 1});
  return failures;
}

// FNV-1a over the little-endian binary64 bit patterns, independent of host byte order.
uint64_t hashValues(const vector<double>& values) {
  uint64_t h = 14695981039346656037ULL;
  for (double x : values) {
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    for (int j = 0; j < 8; ++j) {
      h = (h ^ (bits & 255)) * 1099511628211ULL;
      bits >>= 8;
    }
  }
  return h;
}

// Pack known source integers, including exact multiples of the continuation markers.
// For the last column also exercise Delta and FixedPoint after unpacking.
long long exercise(const char* name, int width, bool unsign, bool scaled, int repeats) {
  constexpr int count = 65536;
  const int upper = (1 << (8 * width - (unsign ? 0 : 1))) - 1;
  const int lower = -upper - 1;
  vector<Msg> steps;
  if (scaled) {
    steps.push_back(encoding("FixedPoint", {{"factor", number(1000)}}));
    steps.push_back(encoding("Delta", {{"origin", number(1000)}}));
  }
  steps.push_back(packing(width, unsign));
  steps.back().m.emplace_back("srcSize", number(count));
  Input input("", width + (unsign ? 3 : 0), std::move(steps));
  auto emit = [&](int x) {
    const auto bits = static_cast<uint16_t>(x);
    input.data.s.push_back(static_cast<char>(bits & 255));
    if (width == 2) input.data.s.push_back(static_cast<char>(bits >> 8));
  };
  vector<double> expected;
  int64_t sum = 1000;
  uint32_t seed = 123456789;
  for (int i = 0; i < count; ++i) {
    seed = seed * 1664525u + 1013904223u;
    int x = static_cast<int>((seed >> 16) % (unsign ? upper : 2 * upper)) - (unsign ? 0 : upper);
    if (scaled) x = i == 0 ? 0 : x / 16; // small deltas, no continuations
    else if (i % 257 == 0) x = !unsign && i % 2 ? 2 * lower : 2 * upper;
    else if (((seed >> 8) & 31) == 0) x += x < 0 ? lower : upper;
    sum += x;
    expected.push_back(scaled ? sum / 1000.0 : x);
    while (x >= upper) { emit(upper); x -= upper; }
    while (x <= lower) { emit(lower); x -= lower; }
    emit(x);
  }

  using Clock = std::chrono::steady_clock;
  const auto first = decode(input.data, input.enc);
  check(first, expected);
  const auto hash = hashValues(first.num);
  Clock::duration elapsed{};
  for (int i = 0; i < repeats; ++i) {
    const auto start = Clock::now();
    const auto result = decode(input.data, input.enc);
    elapsed += Clock::now() - start;
    check(result, expected);
  }
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
  std::printf("%s hash=%016llx", name, static_cast<unsigned long long>(hash));
  if (repeats) std::printf(" ns=%lld", static_cast<long long>(ns));
  std::puts("");
  return ns;
}
} // namespace

int main(int argc, char** argv) {
  const bool bench = argc == 2 && std::string(argv[1]) == "--bench";
  if (argc != 1 && !bench) return 2;
  const int repeats = bench ? 256 : 0;
  long long total = exercise("i8", 1, false, false, repeats);
  total += exercise("u8", 1, true, false, repeats);
  total += exercise("i16", 2, false, false, repeats);
  total += exercise("u16", 2, true, false, repeats);
  total += exercise("i16_delta_fixed", 2, false, true, repeats);
  if (bench) std::printf("total_ns=%lld\n", total);
  else if (regressions()) return 1;
  std::puts("PASS");
  return 0;
}
