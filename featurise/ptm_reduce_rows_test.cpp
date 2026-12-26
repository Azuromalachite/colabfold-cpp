// CPU-only parity test for ptm::reduceRows. Pass --bench for the optional speed gate.
#include "ptm.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Freeze the original pair-by-pair scan for both byte comparisons and timing.
namespace reference {
using ptm::Chains;
using ptm::Layout;
inline Chains reduceRows(const double* rowSum, int n, const Layout& L, const char* frame) {
  const int nc = L.nc();
  // anchors of chain `from`, their best mean over chain `to`'s tokens: -inf where nothing is selected, NaN where a term
  // is (std::max passes a NaN by: a broken term must not score)
  auto best = [&](int from, int to) {
    double top = -INFINITY;
    for (int i = 0; i < n; ++i) {
      if (L.of[i] != from || (frame && !frame[i]) || !L.count[to]) continue;
      const double v = rowSum[(size_t)i * nc + to] / L.count[to];
      if (std::isnan(v)) return (double)NAN;
      top = std::max(top, v);
    }
    return top;
  };
  auto score = [](double v) { return v == -INFINITY ? (double)NAN : v; };
  Chains c;
  c.pair.assign((size_t)nc * nc, NAN); c.ptm.assign(nc, NAN); c.iptm.assign(nc, NAN);
  for (int a = 0; a < nc; ++a)
    for (int b = 0; b < nc; ++b) {
      const double x = best(a, b), y = a == b ? -INFINITY : best(b, a);
      c.pair[(size_t)a * nc + b] = std::isnan(x) || std::isnan(y) ? (double)NAN : score(std::max(x, y));
    }
  for (int a = 0; a < nc; ++a) {
    c.ptm[a] = c.pair[(size_t)a * nc + a];
    double sum = 0; int cnt = 0;
    for (int b = 0; b < nc; ++b) if (b != a && std::isfinite(c.pair[(size_t)a * nc + b])) { sum += c.pair[(size_t)a * nc + b]; ++cnt; }
    c.iptm[a] = cnt ? sum / cnt : NAN;
  }
  return c;
}
}  // namespace reference

namespace {

using ptm::Chains;
using ptm::Layout;

struct Input {
  Layout layout;
  std::vector<double> rows;
  std::vector<char> frame;
  Chains run(decltype(&ptm::reduceRows) reduce) const {
    return reduce(rows.data(), (int)layout.of.size(), layout, frame.empty() ? nullptr : frame.data());
  }
};

struct Checks {
  size_t cases = 0;
  uint64_t hash = 14695981039346656037ULL;
  void compare(const Chains& got, const Chains& expected) {
    auto field = [&](const char* name, const std::vector<double>& a, const std::vector<double>& b) {
      const size_t bytes = a.size() * sizeof(double);
      if (a.size() != b.size() || (bytes && std::memcmp(a.data(), b.data(), bytes))) {
        std::cerr << "byte mismatch in " << name << " at case " << cases << '\n';
        std::exit(1);
      }
      const auto* p = reinterpret_cast<const unsigned char*>(a.data());
      for (size_t i = 0; i < bytes; ++i) { hash ^= p[i]; hash *= 1099511628211ULL; }
    };
    field("pair", got.pair, expected.pair);
    field("ptm", got.ptm, expected.ptm);
    field("iptm", got.iptm, expected.iptm);
    ++cases;
  }
};

void parity() {
  Checks checks;
  auto check = [&](const Input& in) { checks.compare(in.run(ptm::reduceRows), in.run(reference::reduceRows)); };
  check({});
  check({{{}, {-1, -1}, {}}, {}, {1, 0}});
  check({{{7, 9}, {}, {2, 1}}, {}, {}});
  const double nan = std::nan("123"), inf = std::numeric_limits<double>::infinity();
  const Layout one{{7}, {0, -1, 0}, {2}};
  check({one, {-0., nan, +0.}, {}});
  check({one, {nan, 0., inf}, {}});
  check({one, {nan, 0., inf}, {0, 1, 1}});
  check({one, {-inf, 0., -inf}, {}});
  check({one, {1., 2., 3.}, {0, 1, 0}});
  check({{{7}, {0}, {0}}, {nan}, {}});
  // Interleaved anchors. The two directions tie at zero with opposite signs.
  const Layout two{{3, 7}, {0, 1, 0, 1}, {2, 2}};
  check({two, {-0., -0., +0., +0., +0., +0., -0., -0.}, {}});
  check({two, {1., nan, inf, 2., 1., 1., 1., 1.}, {}});
  check({two, {1., 1., -inf, inf, nan, nan, 1., nan}, {}});
  check({two, {nan, nan, -inf, inf, 1., 1., 1., nan}, {0, 1, 1, 0}});
  check({two, {nan, nan, -inf, inf, 1., 1., 1., nan}, {0, 0, 0, 0}});
  check({{{4, 8}, {0, 1}, {0, 3}}, {nan, 1., nan, -inf}, {}});
  // Subnormal values and rounding ties must be compared after division.
  const double tiny = std::numeric_limits<double>::denorm_min();
  check({two, {-tiny, -tiny, tiny, tiny, tiny, tiny, -tiny, -tiny}, {}});
  // Finite off-diagonal means must still be summed in chain order.
  check({{{0, 1, 2, 3}, {0}, {1, 1, 1, 1}}, {0., 1., 0x1p-53, 0x1p-53}, {}});

  std::mt19937 rng(7219);
  for (int trial = 0; trial < 1200; ++trial) {
    const int n = 1 + rng() % 96, nc = 1 + rng() % 17;
    std::vector<int> ids(n), countOf(1 + rng() % 65);
    std::vector<float> live(n), countLive(countOf.size());
    std::vector<char> frame(n);
    for (int i = 0; i < n; ++i) {
      ids[i] = rng() % 9 ? 5 + 7 * (int)(rng() % nc) : -1;
      live[i] = rng() % 7 != 0;
      frame[i] = rng() % 4 != 0;
    }
    for (size_t i = 0; i < countOf.size(); ++i) {
      countOf[i] = 5 + 7 * (int)(rng() % (nc + 1));
      countLive[i] = rng() % 5 != 0;
    }
    const Layout l = ptm::layout(ids.data(), live.data(), n, trial % 2 ? countOf.data() : nullptr,
                                 countLive.data(), (int)countOf.size());
    std::vector<double> rows((size_t)n * l.nc());
    const double special[] = {0., -0., nan, -nan, inf, -inf, tiny, -tiny};
    for (double& v : rows) {
      v = (int)(rng() % 20001) - 10000;
      v /= 173.;
      if (trial % 3 && rng() % 7 == 0) v = special[rng() % 8];
    }
    check({l, rows, {}});
    check({l, rows, frame});
    std::vector<float> term((size_t)n * n);
    for (float& x : term) x = (rng() % 10001) / 10000.f;
    const auto sums = ptm::rowSums(term.data(), n, l);
    checks.compare(ptm::chainScores(term.data(), n, l, frame.data()),
                   reference::reduceRows(sums.data(), n, l, frame.data()));
  }
  std::cout << "parity " << checks.cases << " cases, hash " << std::hex << checks.hash << std::dec << '\n';
}

std::vector<Input> workload() {
  constexpr int n = 1024;
  std::vector<Input> inputs;
  std::mt19937 rng(8191);
  std::vector<float> term((size_t)n * n);
  for (float& x : term) x = (rng() % 10001) / 10000.f;
  for (int nc : {1, 2, 4, 8}) {
    std::vector<int> ids(n);
    std::vector<char> frame(n);
    for (int i = 0; i < n; ++i) {
      ids[i] = i * nc / n;
      frame[i] = rng() % 8 != 0;
    }
    const Layout l = ptm::layout(ids.data(), nullptr, n);
    const auto rows = ptm::rowSums(term.data(), n, l);
    inputs.push_back({l, rows, {}});
    inputs.push_back({l, rows, frame});
  }
  return inputs;
}

int benchmark() {
  const auto inputs = workload();
  std::vector<Chains> expected;
  for (const auto& in : inputs) expected.push_back(in.run(reference::reduceRows));
  auto sample = [&](auto reduce, int repeats) {
    std::vector<Chains> results(inputs.size() * repeats);
    size_t k = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int rep = 0; rep < repeats; ++rep)
      for (const auto& in : inputs) results[k++] = in.run(reduce);
    const auto end = std::chrono::steady_clock::now();
    Checks checks;
    for (size_t i = 0; i < results.size(); ++i) checks.compare(results[i], expected[i % inputs.size()]);
    return std::make_pair(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count(), checks.hash);
  };
  sample(reference::reduceRows, 16);
  sample(ptm::reduceRows, 16);
  constexpr int repeats = 512;
  std::vector<double> ratios;
  std::cout << "A1_ns B1_ns B2_ns A2_ns ratio hash\n";
  for (int block = 0; block < 6; ++block) {
    const auto a1 = sample(reference::reduceRows, repeats);
    const auto b1 = sample(ptm::reduceRows, repeats);
    const auto b2 = sample(ptm::reduceRows, repeats);
    const auto a2 = sample(reference::reduceRows, repeats);
    if (a1.second != b1.second || a1.second != b2.second || a1.second != a2.second) return 1;
    const double ratio = double(a1.first + a2.first) / (b1.first + b2.first);
    ratios.push_back(ratio);
    std::cout << a1.first << ' ' << b1.first << ' ' << b2.first << ' ' << a2.first << ' '
              << std::fixed << std::setprecision(6) << ratio << ' ' << std::hex << a1.second << std::dec << '\n';
  }
  std::sort(ratios.begin(), ratios.end());
  const double median = (ratios[2] + ratios[3]) / 2;
  std::cout << "median " << median << "x\n";
  if (median < 1.3) { std::cerr << "median below 1.3x\n"; return 2; }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  parity();
  if (argc == 1) return 0;
  if (argc == 2 && std::string(argv[1]) == "--bench") return benchmark();
  std::cerr << "expected no arguments or --bench\n";
  return 1;
}
