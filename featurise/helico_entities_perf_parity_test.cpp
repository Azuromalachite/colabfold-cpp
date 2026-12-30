// Standalone bit-exact parity, boundary/fuzz, and 10-cycle paired ABBA benchmark test
// for pure portable scalar optimizations in featurise/helico_entities.h.
#include "helico_entities.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace {

volatile uint64_t gBenchSink = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t splitmix64(uint64_t& state) noexcept {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Verbatim baseline from origin/faster:featurise/helico_entities.h
bool helicoSameEntityRef(std::string_view a, std::string_view b) {
  if (a == b) return true;
  const auto enough = [&](size_t matches) { return 40 * matches >= 19 * (a.size() + b.size()); };
  if (!enough(std::min(a.size(), b.size()))) return false;

  std::array<std::vector<size_t>, 256> positions;
  for (size_t j = 0; j < b.size(); ++j) positions[static_cast<unsigned char>(b[j])].push_back(j);
  if (b.size() >= 200)
    for (auto& indices : positions) if (indices.size() > b.size() / 100 + 1) indices.clear();

  struct Range { size_t a0, a1, b0, b1; };
  std::vector<Range> regions{{0, a.size(), 0, b.size()}};
  size_t matches = 0;
  while (!regions.empty()) {
    const auto [a0, a1, b0, b1] = regions.back();
    regions.pop_back();
    size_t x = a0, y = b0, best = 0;
    std::vector<size_t> prev(b1 - b0 + 1), next(prev.size());
    for (size_t i = a0; i < a1; ++i) {
      const auto& row = positions[static_cast<unsigned char>(a[i])];
      for (size_t j : row) {
        if (j < b0) continue;
        if (j >= b1) break;
        const size_t length = prev[j - b0] + 1;
        next[j - b0 + 1] = length;
        if (length > best) { best = length; x = i + 1 - best; y = j + 1 - best; }
      }
      prev.swap(next);
      if (i > a0)
        for (size_t j : positions[static_cast<unsigned char>(a[i - 1])]) if (b0 <= j && j < b1) next[j - b0 + 1] = 0;
    }
    while (x > a0 && y > b0 && a[x - 1] == b[y - 1]) { --x; --y; ++best; }
    while (x + best < a1 && y + best < b1 && a[x + best] == b[y + best]) ++best;
    if (!best) continue;
    matches += best;
    if (enough(matches)) return true;
    if (x > a0 && y > b0) regions.push_back({a0, x, b0, y});
    if (x + best < a1 && y + best < b1) regions.push_back({x + best, a1, y + best, b1});
  }
  return false;
}

void verifyPair(std::string_view a, std::string_view b, const char* ctx) {
  const bool expect = helicoSameEntityRef(a, b);
  const bool got = lf::helicoSameEntity(a, b);
  if (got != expect) {
    std::fprintf(stderr, "FAIL [%s]: lenA=%zu lenB=%zu got=%d expect=%d\n",
                 ctx, a.size(), b.size(), got ? 1 : 0, expect ? 1 : 0);
    std::exit(1);
  }
}

std::string randomSeq(uint64_t& rng, size_t len, const char* alphabet, size_t alphaLen) {
  std::string s(len, '\0');
  for (size_t i = 0; i < len; ++i) s[i] = alphabet[splitmix64(rng) % alphaLen];
  return s;
}

void testBoundariesAndEdgeCases() {
  // Empty and single-character strings
  verifyPair("", "", "empty_eq");
  verifyPair("", "A", "empty_a");
  verifyPair("A", "", "empty_b");
  verifyPair("A", "A", "single_eq");
  verifyPair("A", "B", "single_neq");

  // Original unit test cases + exact 19/20 and autojunk boundaries
  const std::string key = "0123456789!@#$%^&*()";
  verifyPair(key, key, "key_eq");
  verifyPair(key, "012345678?!@#$%^&*()", "key_19_20");
  verifyPair(key, "01234567?~!@#$%^&*()", "key_18_20");
  verifyPair(key, key.substr(1), "key_sub1");
  verifyPair(key, key.substr(2), "key_sub2");

  for (size_t rep : {size_t(198), size_t(199), size_t(200), size_t(201), size_t(250)}) {
    const std::string repeated(rep, '0');
    verifyPair(repeated, "!" + repeated, "autojunk_shift_b");
    verifyPair("!" + repeated, repeated, "autojunk_shift_a");
    verifyPair(repeated, repeated + "!", "autojunk_suffix_b");
    verifyPair(repeated + "!", repeated, "autojunk_suffix_a");
    verifyPair("X" + repeated, "Y" + repeated, "autojunk_first_diff");
    verifyPair(repeated + "X", repeated + "Y", "autojunk_last_diff");
    // Rare seed at start, middle, end inside all-junk background
    std::string mA = repeated, mB = repeated;
    mA[rep / 2u] = 'Z';
    mB[rep / 2u] = 'Z';
    verifyPair("X" + mA, "Y" + mB, "autojunk_mid_seed");
    verifyPair(mA + "X", mB + "Y", "autojunk_mid_seed_end");
    // Rare char present only in b (must be skipped safely)
    std::string bOnly = repeated;
    bOnly[10] = 'Q';
    verifyPair(repeated, bOnly, "rare_only_in_b");
  }

  // Binary / high-bit bytes (0x00, 0x7F, 0x80, 0xFF)
  {
    std::string binA(220, '\0');
    for (size_t i = 0; i < binA.size(); ++i) binA[i] = static_cast<char>(i & 0xffu);
    std::string binB = binA;
    binB[0] = static_cast<char>(0xffu);
    binB[219] = static_cast<char>(0x80u);
    verifyPair(binA, binB, "binary_bytes_near");
    std::reverse(binB.begin(), binB.end());
    verifyPair(binA, binB, "binary_bytes_rev");
  }

  // Overflow region stack (> 64 pending regions via many alternating mismatched breaks)
  {
    std::string a, b;
    for (int k = 0; k < 140; ++k) {
      const char ch = static_cast<char>('A' + (k % 20));
      a.push_back(ch);
      a.push_back('a');
      b.push_back(ch);
      b.push_back('b');
    }
    // Equal-composition version with 140 blocks -> pushes > 64 regions onto stack
    std::string c, d;
    for (int k = 0; k < 140; ++k) {
      const char c0 = static_cast<char>(33 + (k % 90));
      c.append(3, c0);
      c.push_back('#');
      d.append(3, c0);
      d.push_back('$');
    }
    verifyPair(a, b, "deep_regions_alt");
    verifyPair(c, d, "deep_regions_gt64");
    // Same-composition blocks forcing > 64 regions where matches stays below needed
    std::string e, f;
    for (int k = 0; k < 150; ++k) {
      const char c0 = static_cast<char>(33 + (k % 90));
      e.append(4, c0);
      f.append(4, c0);
    }
    for (int k = 0; k < 150; k += 2) {
      std::swap(f[static_cast<size_t>(k) * 4u], f[static_cast<size_t>(k) * 4u + 3u]);
    }
    verifyPair(e, f, "deep_regions_same_comp");
  }

  // Heap uint16_t path (nb > 4095) and uint32_t/uint64_t path (nb > 32767)
  {
    uint64_t rng = 0x55aa12349876fedcULL;
    static constexpr char kAA[] = "ARNDCQEGHILKMFPSTWYV";
    const std::string base = randomSeq(rng, 4500, kAA, 20);
    // Inject rare non-junk characters so DP exercises heap path (not totalPos==0)
    std::string a = base;
    for (size_t i = 0; i < 60; ++i) a[i * 70u] = static_cast<char>('a' + (i % 26));
    std::string bNear = a;
    for (size_t i = 0; i < 20; ++i) bNear[i * 200u + 5u] = 'X';
    std::string bFar = a;
    for (size_t i = 0; i < 400; ++i) bFar[i * 10u + 3u] = 'X';
    std::string bShuf = a;
    for (size_t i = 0; i + 50u < bShuf.size(); i += 25u) std::swap(bShuf[i], bShuf[i + 17u]);
    verifyPair(a, bNear, "heap_4500_near");
    verifyPair(a, bFar, "heap_4500_far");
    verifyPair(a, bShuf, "heap_4500_shuf");
    verifyPair(base, base.substr(5), "heap_4500_alljunk_shift");
    verifyPair(base, base.substr(0, 4490), "heap_4500_alljunk_prefix");

    // Exercise > 32767 (uint32_t/uint64_t) instantiation cleanly
    std::string bigA(32780, 'A');
    bigA[1000] = 'W';
    bigA[20000] = 'C';
    std::string bigB = bigA;
    bigB[0] = 'X';
    bigB[32779] = 'Y';
    verifyPair(bigA, bigB, "big_32780_near");
    std::string bigAllJunk(32780, 'A');
    std::string bigAllJunkDiff = "X" + bigAllJunk.substr(1);
    verifyPair(bigAllJunk, bigAllJunkDiff, "big_32780_alljunk_false");
    std::string bigAllJunkOk = bigAllJunk.substr(0, 32779) + "X";
    verifyPair(bigAllJunk, bigAllJunkOk, "big_32780_alljunk_true");
  }

  std::printf("[ok] boundaries, autojunk, binary bytes, >64 regions, heap (>4095), and >32767 paths exact\n");
}

void testFuzzAllRoundingModes() {
  static constexpr char kBin[] = "AB";
  static constexpr char kNuc[] = "ACGU";
  static constexpr char kAA[] = "ARNDCQEGHILKMFPSTWYV";
  static constexpr char kWide[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

  uint64_t rng = 0x13579bdf2468ace0ULL;
  size_t totalPairs = 0;
  size_t trueCount = 0;

  const int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const int origMode = std::fegetround();

  for (int mIdx = 0; mIdx < 4; ++mIdx) {
    check(std::fesetround(modes[mIdx]) == 0, "fesetround failed");
    for (int iter = 0; iter < 1500; ++iter) {
      const uint64_t kind = splitmix64(rng) % 4u;
      const char* alpha = kind == 0 ? kBin : (kind == 1 ? kNuc : (kind == 2 ? kAA : kWide));
      const size_t alphaLen = kind == 0 ? 2u : (kind == 1 ? 4u : (kind == 2 ? 20u : 62u));

      const uint64_t bucket = splitmix64(rng) % 5u;
      size_t len = 1u;
      if (bucket == 0) len = 1u + (splitmix64(rng) % 30u);
      else if (bucket == 1) len = 31u + (splitmix64(rng) % 165u);
      else if (bucket == 2) len = 196u + (splitmix64(rng) % 12u);   // right across 200 autojunk cliff
      else if (bucket == 3) len = 208u + (splitmix64(rng) % 250u);
      else len = 40u + (splitmix64(rng) % 80u);

      std::string a = randomSeq(rng, len, alpha, alphaLen);
      std::string b;
      const uint64_t rel = splitmix64(rng) % 8u;
      if (rel == 0) {
        // Point mutations right around the 5% threshold
        b = a;
        const size_t muts = 1u + (splitmix64(rng) % std::max<size_t>(1u, len / 8u));
        for (size_t k = 0; k < muts; ++k) {
          b[splitmix64(rng) % len] = alpha[splitmix64(rng) % alphaLen];
        }
      } else if (rel == 1) {
        // Same-composition local swaps (adversarial: always passes quick_ratio!)
        b = a;
        const size_t swaps = 1u + (splitmix64(rng) % std::max<size_t>(1u, len / 6u));
        for (size_t k = 0; k < swaps; ++k) {
          const size_t p = splitmix64(rng) % len;
          const size_t q = splitmix64(rng) % len;
          std::swap(b[p], b[q]);
        }
      } else if (rel == 2) {
        // N-terminal or C-terminal truncation
        const size_t cut = 1u + (splitmix64(rng) % std::max<size_t>(1u, len / 10u));
        if (cut < len) b = (splitmix64(rng) & 1u) ? a.substr(cut) : a.substr(0, len - cut);
        else b = a;
      } else if (rel == 3) {
        // Small insertion + deletion
        b = a;
        const size_t pos = splitmix64(rng) % len;
        b.insert(pos, 1u, alpha[splitmix64(rng) % alphaLen]);
        if (b.size() > 2u && (splitmix64(rng) & 1u)) b.erase(splitmix64(rng) % b.size(), 1u);
      } else if (rel == 4) {
        // Block transposition (same composition, non-monotonic)
        const size_t cut = 1u + (splitmix64(rng) % std::max<size_t>(1u, len - 1u));
        b = a.substr(cut) + a.substr(0, cut);
      } else if (rel == 5) {
        // Unrelated sequence of same or nearby length
        const size_t lenB = len + (splitmix64(rng) % 5u) - std::min<size_t>(len, splitmix64(rng) % 5u);
        b = randomSeq(rng, lenB, alpha, alphaLen);
      } else if (rel == 6) {
        // Repeated background with sparse rare seeds across autojunk threshold
        a.assign(len, 'A');
        b.assign(len, 'A');
        const size_t nSeeds = splitmix64(rng) % 6u;
        for (size_t k = 0; k < nSeeds; ++k) {
          const size_t p = splitmix64(rng) % len;
          const char ch = static_cast<char>('C' + (k % 15));
          a[p] = ch;
          if (splitmix64(rng) % 3u != 0u) b[p] = ch;
        }
        if (splitmix64(rng) & 1u) b[0] = 'Z';
        if (splitmix64(rng) & 1u) b[len - 1u] = 'Y';
      } else {
        // Exact equal or 1-char edit
        b = a;
        if ((splitmix64(rng) & 1u) && !b.empty()) b[splitmix64(rng) % b.size()] ^= 1;
      }

      const bool expect = helicoSameEntityRef(a, b);
      const bool got = lf::helicoSameEntity(a, b);
      if (got != expect) {
        std::fesetround(origMode);
        std::fprintf(stderr, "FAIL [fuzz mode=%d iter=%d rel=%llu lenA=%zu lenB=%zu]: got=%d expect=%d\n",
                     modes[mIdx], iter, static_cast<unsigned long long>(rel),
                     a.size(), b.size(), got ? 1 : 0, expect ? 1 : 0);
        std::exit(1);
      }
      ++totalPairs;
      if (got) ++trueCount;
    }
  }
  std::fesetround(origMode);
  std::printf("[ok] fuzz parity: %zu pairs (%zu true, %zu false) across all 4 rounding modes 100%% exact\n",
              totalPairs, trueCount, totalPairs - trueCount);
}

template <class FnA, class FnB>
void runAbba10(const char* name, FnA&& fnA, FnB&& fnB) {
  gBenchSink = gBenchSink + fnA();
  gBenchSink = gBenchSink + fnB();

  std::vector<double> tA, tB;
  tA.reserve(20);
  tB.reserve(20);
  for (int cyc = 0; cyc < 10; ++cyc) {
    auto measure = [](auto&& fn) -> double {
      const auto t0 = std::chrono::steady_clock::now();
      const uint64_t acc = fn();
      const auto t1 = std::chrono::steady_clock::now();
      gBenchSink = gBenchSink + acc;
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const double a1 = measure(fnA);
    const double b1 = measure(fnB);
    const double b2 = measure(fnB);
    const double a2 = measure(fnA);
    tA.push_back(a1);
    tA.push_back(a2);
    tB.push_back(b1);
    tB.push_back(b2);
  }
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return 0.5 * (v[v.size() / 2u - 1u] + v[v.size() / 2u]);
  };
  const double mA = median(tA);
  const double mB = median(tB);
  const double sp = mB > 0.0 ? (mA / mB) : 0.0;
  std::printf("  %-40s | base=%8.3f ms | opt=%8.3f ms | speedup=%7.2fx\n", name, mA, mB, sp);
}

void runBenchmarks() {
  std::printf("\n=== 10-Cycle Paired ABBA Benchmarks (A1, B1, B2, A2; medians of 20 runs) ===\n");
  static constexpr char kAA[] = "ARNDCQEGHILKMFPSTWYV";
  uint64_t rng = 0x2468ace13579bdf0ULL;

  // 1. Medium protein near-match (L=180, 3 point mutations, nb < 200 full DP -> true)
  {
    const std::string a = randomSeq(rng, 180, kAA, 20);
    std::string b = a;
    b[40] = (b[40] == 'A' ? 'G' : 'A');
    b[95] = (b[95] == 'L' ? 'V' : 'L');
    b[150] = (b[150] == 'K' ? 'R' : 'K');
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b) && lf::helicoSameEntity(a, b), "bench1 sanity");
    runAbba10("1. L=180 near-match (3 mut, x400)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 400; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 400; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }

  // 2. Medium protein adversarial same-composition mismatch (L=180, 12 swaps, bypasses quick_ratio -> false)
  {
    const std::string a = randomSeq(rng, 180, kAA, 20);
    std::string b = a;
    for (size_t k = 0; k < 12u; ++k) std::swap(b[k * 14u + 1u], b[k * 14u + 9u]);
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b) && !lf::helicoSameEntity(a, b), "bench2 sanity");
    runAbba10("2. L=180 same-comp mismatch (x200)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 200; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 200; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }

  // 3. Medium protein N-terminal truncation (L=195 vs 188 -> true)
  {
    const std::string a = randomSeq(rng, 195, kAA, 20);
    const std::string b = a.substr(7);
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b) && lf::helicoSameEntity(a, b), "bench3 sanity");
    runAbba10("3. L=195/188 N-term trunc (x400)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 400; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 400; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }

  // 4. Long protein near-match with rare-AA seeds (L=450, 5 mutations, nb >= 200 autojunk -> true)
  {
    // Realistic biased AA distribution where W/C/M stay below autojunk (<= 5 in 450)
    static constexpr char kCommonAA[] = "ARNDEQGHILKFPSTVY";
    std::string a = randomSeq(rng, 450, kCommonAA, 17);
    a[50] = 'W'; a[150] = 'C'; a[260] = 'M'; a[380] = 'W'; a[410] = 'C';
    std::string b = a;
    b[20] = 'A'; b[120] = 'G'; b[220] = 'S'; b[320] = 'T'; b[430] = 'V';
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b), "bench4 sanity");
    runAbba10("4. L=450 autojunk+rare seeds (x400)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 400; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 400; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }

  // 5. Long all-autojunk protein/RNA (L=500, totalPos==0 fast path)
  {
    std::string a = randomSeq(rng, 500, kAA, 20);
    std::string b = a;
    b[490] = (b[490] == 'A' ? 'G' : 'A');
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b), "bench5 sanity");
    runAbba10("5. L=500 all-autojunk (x1000)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 1000; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 1000; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }

  // 6. Heteromer mismatch (L=350 unrelated protein pair -> quick_ratio early exit)
  {
    // Skewed compositions typical of distinct subunits
    const std::string a = randomSeq(rng, 350, "ARNDCQEGHILKMFPSTWYV", 20);
    const std::string b = randomSeq(rng, 350, "ARNDCQEGHILKMFPSTWYV", 20);
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b) && !lf::helicoSameEntity(a, b), "bench6 sanity");
    runAbba10("6. L=350 heteromer mismatch (x1000)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 1000; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 1000; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }

  // 7. Very long protein (L=4500, heap uint16_t/uint32_t path with rare seeds)
  {
    static constexpr char kCommonAA[] = "ARNDEQGHILKFPSTVY";
    std::string a = randomSeq(rng, 4500, kCommonAA, 17);
    for (size_t i = 0; i < 20; ++i) a[i * 215u + 10u] = 'W';
    for (size_t i = 0; i < 20; ++i) a[i * 215u + 60u] = 'C';
    std::string b = a;
    for (size_t i = 0; i < 15; ++i) b[i * 280u + 5u] = 'M';
    check(lf::helicoSameEntity(a, b) == helicoSameEntityRef(a, b), "bench7 sanity");
    runAbba10("7. L=4500 heap path (x50)",
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 50; ++r) acc += helicoSameEntityRef(a, b) ? 1u : 0u;
                return acc;
              },
              [&]() -> uint64_t {
                uint64_t acc = 0;
                for (int r = 0; r < 50; ++r) acc += lf::helicoSameEntity(a, b) ? 1u : 0u;
                return acc;
              });
  }
}

}  // namespace

int main() {
  testBoundariesAndEdgeCases();
  testFuzzAllRoundingModes();
  runBenchmarks();
  std::printf("\nhelico_entities_perf_parity_test: ALL CHECKS PASSED (sink=%llu)\n",
              static_cast<unsigned long long>(gBenchSink));
  return 0;
}
