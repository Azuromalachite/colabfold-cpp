// Offline bit-exact parity, diff-fuzz, and ABBA benchmark for featurise/ptm.h
// (layout, rowSums, chainScores, frameMask, interfaceTerm).
// Pass --bench for the interleaved ABBA speed benchmark.
#include "ptm.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Frozen original 6dcb9fd implementations for byte-exact parity and ABBA timing.
namespace reference {
using ptm::Chains;
using ptm::Layout;

inline Layout layout(const int* chainOf, const float* live, int n, const int* countOf = nullptr,
                     const float* countLive = nullptr, int countN = -1) {
  if (!countOf) { countOf = chainOf; countLive = live; countN = n; }
  auto on = [](const float* m, int i) { return !m || m[i] > 0; };
  Layout L;
  for (int i = 0; i < countN; ++i)
    if (on(countLive, i) && countOf[i] >= 0 && std::find(L.ids.begin(), L.ids.end(), countOf[i]) == L.ids.end()) L.ids.push_back(countOf[i]);
  std::sort(L.ids.begin(), L.ids.end());
  L.count.assign(L.ids.size(), 0);
  for (int i = 0; i < countN; ++i)
    if (on(countLive, i) && countOf[i] >= 0) L.count[std::lower_bound(L.ids.begin(), L.ids.end(), countOf[i]) - L.ids.begin()]++;
  L.of.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    if (!on(live, i) || chainOf[i] < 0) continue;
    auto it = std::lower_bound(L.ids.begin(), L.ids.end(), chainOf[i]);
    if (it != L.ids.end() && *it == chainOf[i]) L.of[i] = (int)(it - L.ids.begin());
  }
  return L;
}

inline std::vector<float> interfaceTerm(const float* logits, int n, int bins, const Layout& L, const std::vector<float>& tab) {
  const int nc = L.nc();
  std::vector<float> out((size_t)n * n, 0.f);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const int a = L.of[i], b = L.of[j];
      if (a < 0 || b < 0) continue;
      const float* l = logits + ((size_t)i * n + j) * bins;
      const float* t = tab.data() + ((size_t)a * nc + b) * bins;
      float mx = -INFINITY;
      for (int k = 0; k < bins; ++k) mx = std::max(mx, l[k]);
      float total = 0.f, w = 0.f;
      for (int k = 0; k < bins; ++k) { const float e = std::exp(l[k] - mx); total += e; w += e * t[k]; }
      out[(size_t)i * n + j] = w / total;
    }
  return out;
}

inline std::vector<char> frameMask(int n, const int* isLigand, const int* asym, const int* res, const float* pos, const char* live) {
  std::vector<char> ok(n, 1);
  for (int t = 0; t < n; ++t) {
    if (!isLigand[t]) continue;
    std::vector<int> local;
    for (int u = 0; u < n; ++u) if (isLigand[u] && asym[u] == asym[t] && res[u] == res[t]) local.push_back(u);
    if (local.size() < 3) { ok[t] = 0; continue; }
    auto at = [&](int u, double* x) {
      if (!live[u]) { x[0] = x[1] = x[2] = 0.0; return false; }
      for (int d = 0; d < 3; ++d) {
        double v = pos[(size_t)u * 3 + d];
        if (!std::isfinite(v)) { x[0] = x[1] = x[2] = 0.0; return false; }
        x[d] = v;
      }
      return true;
    };
    double xt[3]; const bool liveT = at(t, xt);
    if (!liveT) { ok[t] = 0; continue; }
    std::vector<std::pair<double, int>> cost;
    for (int u : local) {
      double xu[3]; const bool lu = at(u, xu);
      double d = lu && liveT ? std::sqrt((xu[0] - xt[0]) * (xu[0] - xt[0]) + (xu[1] - xt[1]) * (xu[1] - xt[1]) + (xu[2] - xt[2]) * (xu[2] - xt[2])) : 0.0;
      if (!std::isfinite(d)) d = 1e8;
      if (!lu) d += 1e8;
      if (u == t) d += 1e8;
      cost.push_back({d, u});
    }
    std::stable_sort(cost.begin(), cost.end(), [](auto& x, auto& y) { return x.first < y.first; });
    double xa[3], xc[3];
    if (!at(cost[0].second, xa) || !at(cost[1].second, xc)) { ok[t] = 0; continue; }
    double v1[3], v2[3], n1 = 0, n2 = 0, dot = 0;
    for (int d = 0; d < 3; ++d) { v1[d] = xa[d] - xt[d]; v2[d] = xc[d] - xt[d]; n1 += v1[d] * v1[d]; n2 += v2[d] * v2[d]; }
    n1 = std::sqrt(n1); n2 = std::sqrt(n2);
    if (!std::isfinite(n1) || !std::isfinite(n2) || !(n1 >= 1e-8) || !(n2 >= 1e-8)) { ok[t] = 0; continue; }
    for (int d = 0; d < 3; ++d) dot += v1[d] / n1 * v2[d] / n2;
    ok[t] = std::isfinite(dot) && (1.0 - std::fabs(dot) >= 0.0937);
  }
  return ok;
}

inline std::vector<double> rowSums(const float* term, int n, const Layout& L) {
  const int nc = L.nc();
  std::vector<double> rows((size_t)n * nc, 0.0);
  for (int i = 0; i < n; ++i) {
    if (L.of[i] < 0) continue;
    double* r = rows.data() + (size_t)i * nc;
    for (int j = 0; j < n; ++j) if (L.of[j] >= 0) r[L.of[j]] += term[(size_t)i * n + j];
  }
  return rows;
}

inline Chains chainScores(const float* term, int n, const Layout& L, const char* frame) {
  const std::vector<double> rows = reference::rowSums(term, n, L);
  return ptm::reduceRows(rows.data(), n, L, frame);
}

}  // namespace reference

namespace {

template <typename T>
void checkFpExact(const char* what, const std::vector<T>& got, const std::vector<T>& exp, size_t caseId, size_t& diffs) {
  if (got.size() != exp.size()) {
    std::cerr << "SIZE MISMATCH in " << what << " case=" << caseId << '\n';
    ++diffs;
    return;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &exp[i], sizeof(T)) == 0) continue;
    if (std::isnan(got[i]) && std::isnan(exp[i])) continue;  // IEEE-754 NaN payload/sign on NaN+NaN is unspecified
    uint64_t bg = 0, be = 0;
    std::memcpy(&bg, &got[i], sizeof(T));
    std::memcpy(&be, &exp[i], sizeof(T));
    std::cerr << "MISMATCH in " << what << " case=" << caseId
              << " idx=" << i << " got=0x" << std::hex << bg << " exp=0x" << be << std::dec << '\n';
    ++diffs;
    return;
  }
}

template <typename T>
void checkBytes(const char* what, const std::vector<T>& got, const std::vector<T>& exp, size_t caseId, size_t& diffs) {
  const size_t bytes = got.size() * sizeof(T);
  if (got.size() != exp.size() || (bytes && std::memcmp(got.data(), exp.data(), bytes) != 0)) {
    std::cerr << "MISMATCH in " << what << " case=" << caseId
              << " got.size=" << got.size() << " exp.size=" << exp.size();
    if (got.size() == exp.size()) {
      for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &exp[i], sizeof(T)) != 0) {
          uint64_t bg = 0, be = 0;
          std::memcpy(&bg, &got[i], sizeof(T));
          std::memcpy(&be, &exp[i], sizeof(T));
          std::cerr << " idx=" << i << " got=0x" << std::hex << bg << " exp=0x" << be << std::dec;
          break;
        }
      }
    }
    std::cerr << '\n';
    ++diffs;
  }
}

void checkLayout(const ptm::Layout& got, const ptm::Layout& exp, size_t caseId, size_t& diffs) {
  checkBytes("layout.ids", got.ids, exp.ids, caseId, diffs);
  checkBytes("layout.of", got.of, exp.of, caseId, diffs);
  checkBytes("layout.count", got.count, exp.count, caseId, diffs);
}

void checkChains(const ptm::Chains& got, const ptm::Chains& exp, size_t caseId, size_t& diffs) {
  checkBytes("chains.pair", got.pair, exp.pair, caseId, diffs);
  checkBytes("chains.ptm", got.ptm, exp.ptm, caseId, diffs);
  checkBytes("chains.iptm", got.iptm, exp.iptm, caseId, diffs);
}

int runParity() {
  size_t diffs = 0, cases = 0;
  const float nanf1 = std::nanf("1"), nanf2 = -std::nanf("7");
  const float inff = std::numeric_limits<float>::infinity();
  const float tinyf = std::numeric_limits<float>::denorm_min();
  const float maxf = std::numeric_limits<float>::max();

  // 1. Edge cases for layout, rowSums, chainScores
  {
    // Empty n=0
    ptm::Layout l0 = ptm::layout(nullptr, nullptr, 0);
    ptm::Layout r0 = reference::layout(nullptr, nullptr, 0);
    checkLayout(l0, r0, cases++, diffs);
    checkBytes("rowSums(empty)", ptm::rowSums(nullptr, 0, l0), reference::rowSums(nullptr, 0, r0), cases++, diffs);
    checkChains(ptm::chainScores(nullptr, 0, l0, nullptr), reference::chainScores(nullptr, 0, r0, nullptr), cases++, diffs);

    // n=0, nc=2 (from countOf)
    int cntOf[] = {7, 9, 7};
    ptm::Layout l1 = ptm::layout(nullptr, nullptr, 0, cntOf, nullptr, 3);
    ptm::Layout r1 = reference::layout(nullptr, nullptr, 0, cntOf, nullptr, 3);
    checkLayout(l1, r1, cases++, diffs);
    checkBytes("rowSums(n0,nc2)", ptm::rowSums(nullptr, 0, l1), reference::rowSums(nullptr, 0, r1), cases++, diffs);
    checkChains(ptm::chainScores(nullptr, 0, l1, nullptr), reference::chainScores(nullptr, 0, r1, nullptr), cases++, diffs);

    // Extreme cancellation + signed zero + NaN + Inf across single & multi-chain
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 23, 31, 32, 33}) {
      std::vector<int> ch(n);
      for (int i = 0; i < n; ++i) ch[i] = i % 3;
      ptm::Layout L = ptm::layout(ch.data(), nullptr, n);
      std::vector<float> term((size_t)n * n);
      const float specials[] = {0.f, -0.f, 1e20f, -1e20f, 1.f, -1.f, tinyf, -tinyf, 0.33333334f, 1e-7f};
      for (size_t k = 0; k < term.size(); ++k) term[k] = specials[(k * 7 + (size_t)n) % 10];
      checkBytes("rowSums(cancel)", ptm::rowSums(term.data(), n, L), reference::rowSums(term.data(), n, L), cases++, diffs);
      checkChains(ptm::chainScores(term.data(), n, L, nullptr), reference::chainScores(term.data(), n, L, nullptr), cases++, diffs);
    }

    // Special NaN/Inf/signed-zero matrix with dead count[b]==0 and partial frame
    {
      ptm::Layout L{{3, 7, 11}, {0, 1, -1, 0, 2, 1, 0, 2, 1, 0}, {4, 0, 2}};
      const int n = 10;
      std::vector<float> term((size_t)n * n, -0.f);
      term[0 * n + 1] = nanf1;
      term[3 * n + 4] = inff;
      term[3 * n + 7] = -inff;
      term[5 * n + 0] = nanf2;
      term[6 * n + 0] = maxf;
      term[6 * n + 3] = maxf;
      std::vector<char> fr = {1, 1, 1, 1, 0, 1, 1, 1, 0, 1};
      checkFpExact("rowSums(specials)", ptm::rowSums(term.data(), n, L), reference::rowSums(term.data(), n, L), cases++, diffs);
      checkChains(ptm::chainScores(term.data(), n, L, nullptr), reference::chainScores(term.data(), n, L, nullptr), cases++, diffs);
      checkChains(ptm::chainScores(term.data(), n, L, fr.data()), reference::chainScores(term.data(), n, L, fr.data()), cases++, diffs);
    }

    // Many chains (> 32 chains in layout) + INT_MAX IDs + NaN live
    {
      const int n = 150;
      std::vector<int> ch(n);
      std::vector<float> lv(n, 1.f);
      for (int i = 0; i < n; ++i) {
        ch[i] = (i % 5 == 0) ? -1 : (i % 45) * 1000000 + (i == 7 ? INT_MAX : 0);
        if (i % 13 == 0) lv[i] = nanf1;
        if (i % 17 == 0) lv[i] = 0.f;
      }
      checkLayout(ptm::layout(ch.data(), lv.data(), n), reference::layout(ch.data(), lv.data(), n), cases++, diffs);
    }
  }

  // 2. Randomized diff-fuzz: layout + rowSums + chainScores + interfaceTerm (1500 trials)
  std::mt19937 rng(0xC01AB037u);
  for (int trial = 0; trial < 1500; ++trial) {
    const int n = (trial < 100) ? (int)(rng() % 25) : (1 + (int)(rng() % 96));
    const int ncMax = (trial % 25 == 0) ? (35 + (int)(rng() % 30)) : (1 + (int)(rng() % 10));
    const bool contiguous = (trial % 3 != 0);
    std::vector<int> ch(n);
    std::vector<float> lv(n);
    std::vector<char> fr(n);
    for (int i = 0; i < n; ++i) {
      if (contiguous) ch[i] = (rng() % 15 == 0) ? -1 : (i * ncMax) / std::max(n, 1);
      else ch[i] = (rng() % 7 == 0) ? -1 : (int)(rng() % ncMax);
      lv[i] = (rng() % 11 == 0) ? 0.f : (rng() % 29 == 0) ? nanf1 : 1.f;
      fr[i] = (rng() % 5 != 0) ? 1 : 0;
    }
    const bool sepCount = (trial % 4 == 0);
    const int cn = sepCount ? (int)(rng() % 80) : n;
    std::vector<int> cOf(cn);
    std::vector<float> cLv(cn);
    for (int i = 0; i < cn; ++i) {
      cOf[i] = (rng() % 8 == 0) ? -1 : (int)(rng() % (ncMax + 2));
      cLv[i] = (rng() % 9 == 0) ? 0.f : 1.f;
    }
    const float* lvPtr = (trial % 2) ? lv.data() : nullptr;
    const ptm::Layout gotL = sepCount ? ptm::layout(ch.data(), lvPtr, n, cOf.data(), cLv.data(), cn)
                                      : ptm::layout(ch.data(), lvPtr, n);
    const ptm::Layout expL = sepCount ? reference::layout(ch.data(), lvPtr, n, cOf.data(), cLv.data(), cn)
                                      : reference::layout(ch.data(), lvPtr, n);
    checkLayout(gotL, expL, cases++, diffs);

    std::vector<float> term((size_t)n * n);
    const float sp[] = {0.f, -0.f, nanf1, nanf2, inff, -inff, tinyf, -tinyf, 1e10f, -1e10f};
    const bool injectSpecial = (trial % 5 == 0);
    for (float& x : term) {
      x = ((int)(rng() % 20001) - 10000) / 137.f;
      if (injectSpecial && rng() % 41 == 0) x = sp[rng() % 10];
    }
    checkFpExact("rowSums(fuzz)", ptm::rowSums(term.data(), n, gotL), reference::rowSums(term.data(), n, expL), cases++, diffs);
    checkChains(ptm::chainScores(term.data(), n, gotL, nullptr), reference::chainScores(term.data(), n, expL, nullptr), cases++, diffs);
    checkChains(ptm::chainScores(term.data(), n, gotL, fr.data()), reference::chainScores(term.data(), n, expL, fr.data()), cases++, diffs);

    // Also test interfaceTerm on smaller trials
    if (trial < 150 && n <= 24) {
      const int bins = 1 + (int)(rng() % 16);
      std::vector<float> centres(bins);
      for (int k = 0; k < bins; ++k) centres[k] = 0.25f + 0.5f * k;
      const auto tab = ptm::tables(gotL, centres.data(), bins, trial % 2 == 1);
      std::vector<float> logits((size_t)n * n * bins);
      for (float& x : logits) x = ((int)(rng() % 201) - 100) * 0.1f;
      checkBytes("interfaceTerm(fuzz)",
                 ptm::interfaceTerm(logits.data(), n, bins, gotL, tab),
                 reference::interfaceTerm(logits.data(), n, bins, expL, tab), cases++, diffs);
    }
    if (diffs > 10) break;
  }

  // 3. Adversarial & randomized diff-fuzz for frameMask (1500 trials)
  for (int trial = 0; trial < 1500; ++trial) {
    const int n = (trial == 0) ? 0 : (1 + (int)(rng() % 120));
    std::vector<int> isLig(n), asym(n), res(n);
    std::vector<char> live(n);
    std::vector<float> pos((size_t)n * 3);
    const bool tieHeavy = (trial % 4 == 0);
    const bool extreme = (trial % 7 == 0);
    const int nGroups = 1 + (int)(rng() % 8);
    for (int i = 0; i < n; ++i) {
      isLig[i] = (trial == 1) ? 0 : (rng() % 3 == 0 ? 1 : 0);
      const int g = (int)(rng() % nGroups);
      asym[i] = g / 2;
      res[i] = (g % 2) * 3 + 1;
      live[i] = (rng() % 6 != 0) ? 1 : 0;
      for (int d = 0; d < 3; ++d) {
        if (tieHeavy) {
          static const float grid[] = {0.f, 1.f, -1.f, 2.f, 0.f};
          pos[(size_t)i * 3 + d] = grid[rng() % 5];
        } else if (extreme && rng() % 5 == 0) {
          static const float ext[] = {0.f, 1e-9f, 1e38f, -1e38f, nanf1, inff, -inff};
          pos[(size_t)i * 3 + d] = ext[rng() % 7];
        } else {
          pos[(size_t)i * 3 + d] = ((int)(rng() % 2001) - 1000) * 0.05f;
        }
      }
    }
    checkBytes("frameMask(fuzz)",
               ptm::frameMask(n, isLig.data(), asym.data(), res.data(), pos.data(), live.data()),
               reference::frameMask(n, isLig.data(), asym.data(), res.data(), pos.data(), live.data()),
               cases++, diffs);
    if (diffs > 10) break;
  }

  std::cout << "PARITY_CASES=" << cases << " DIFFS=" << diffs << '\n';
  return diffs == 0 ? 0 : 1;
}

struct BenchShape { const char* name; int n; int nc; int ligAtoms; int reps; };

int runBench() {
  const BenchShape shapes[] = {
    {"N=400_1ch",   400, 1,   0, 20},
    {"N=400_4ch",   400, 4,  64, 20},
    {"N=1000_1ch", 1000, 1,   0,  8},
    {"N=1000_4ch", 1000, 4, 128,  8},
    {"N=2000_1ch", 2000, 1,   0,  3},
    {"N=2000_4ch", 2000, 4, 256,  3},
  };

  std::mt19937 rng(20261228u);
  double prodCS = 1.0, prodRS = 1.0, prodFM = 1.0;
  int cntCS = 0, cntFM = 0;

  std::cout << "=== ABBA BENCH (LF_PTM_X86_AVX2=" << LF_PTM_X86_AVX2 << ") ===\n";
  for (const auto& s : shapes) {
    std::vector<int> ch(s.n);
    std::vector<char> frame(s.n, 1);
    for (int i = 0; i < s.n; ++i) {
      ch[i] = i * s.nc / s.n;
      if (i % 19 == 0) frame[i] = 0;
    }
    const ptm::Layout L = ptm::layout(ch.data(), nullptr, s.n);
    std::vector<float> term((size_t)s.n * s.n);
    for (float& x : term) x = (rng() % 10001) / 10000.f;

    // Parity gate on the benchmark input itself
    const auto expRS = reference::rowSums(term.data(), s.n, L);
    const auto gotRS = ptm::rowSums(term.data(), s.n, L);
    const auto expCS = reference::chainScores(term.data(), s.n, L, frame.data());
    const auto gotCS = ptm::chainScores(term.data(), s.n, L, frame.data());
    size_t diffs = 0;
    checkBytes("bench.rowSums", gotRS, expRS, 0, diffs);
    checkChains(gotCS, expCS, 0, diffs);
    if (diffs != 0) return 1;

    auto timeFn = [&](auto fn) {
      const auto t0 = std::chrono::steady_clock::now();
      volatile double sink = 0.0;
      for (int r = 0; r < s.reps; ++r) sink = sink + fn();
      const auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count() / s.reps;
    };

    // Warmup
    timeFn([&] { auto r = reference::chainScores(term.data(), s.n, L, frame.data()); return r.ptm[0]; });
    timeFn([&] { auto r = ptm::chainScores(term.data(), s.n, L, frame.data()); return r.ptm[0]; });

    // Interleaved ABBA (5 blocks) for chainScores
    std::vector<double> rCS, rRS;
    double aCSsum = 0, bCSsum = 0, aRSsum = 0, bRSsum = 0;
    for (int blk = 0; blk < 5; ++blk) {
      const double a1 = timeFn([&] { auto r = reference::chainScores(term.data(), s.n, L, frame.data()); return r.ptm[0]; });
      const double b1 = timeFn([&] { auto r = ptm::chainScores(term.data(), s.n, L, frame.data()); return r.ptm[0]; });
      const double b2 = timeFn([&] { auto r = ptm::chainScores(term.data(), s.n, L, frame.data()); return r.ptm[0]; });
      const double a2 = timeFn([&] { auto r = reference::chainScores(term.data(), s.n, L, frame.data()); return r.ptm[0]; });
      rCS.push_back((a1 + a2) / (b1 + b2));
      aCSsum += 0.5 * (a1 + a2); bCSsum += 0.5 * (b1 + b2);

      const double ra1 = timeFn([&] { auto r = reference::rowSums(term.data(), s.n, L); return r[0]; });
      const double rb1 = timeFn([&] { auto r = ptm::rowSums(term.data(), s.n, L); return r[0]; });
      const double rb2 = timeFn([&] { auto r = ptm::rowSums(term.data(), s.n, L); return r[0]; });
      const double ra2 = timeFn([&] { auto r = reference::rowSums(term.data(), s.n, L); return r[0]; });
      rRS.push_back((ra1 + ra2) / (rb1 + rb2));
      aRSsum += 0.5 * (ra1 + ra2); bRSsum += 0.5 * (rb1 + rb2);
    }
    std::sort(rCS.begin(), rCS.end());
    std::sort(rRS.begin(), rRS.end());
    prodCS *= rCS[2]; prodRS *= rRS[2]; ++cntCS;
    std::printf("%-11s | chainScores: %6.3f -> %6.3f ms (med %5.2fx, min %5.2fx) | rowSums: %6.3f -> %6.3f ms (med %5.2fx, min %5.2fx)\n",
                s.name, aCSsum / 5, bCSsum / 5, rCS[2], rCS[0], aRSsum / 5, bRSsum / 5, rRS[2], rRS[0]);

    if (s.n == 2000 && s.nc == 4) {
      std::vector<double> rLay;
      double aL = 0, bL = 0;
      auto timeL = [&](auto fn) {
        const auto t0 = std::chrono::steady_clock::now();
        volatile int sink = 0;
        for (int r = 0; r < 200; ++r) { auto v = fn(); sink = sink + v.nc(); }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / 200;
      };
      for (int blk = 0; blk < 5; ++blk) {
        const double a1 = timeL([&] { return reference::layout(ch.data(), nullptr, s.n); });
        const double b1 = timeL([&] { return ptm::layout(ch.data(), nullptr, s.n); });
        const double b2 = timeL([&] { return ptm::layout(ch.data(), nullptr, s.n); });
        const double a2 = timeL([&] { return reference::layout(ch.data(), nullptr, s.n); });
        rLay.push_back((a1 + a2) / (b1 + b2));
        aL += 0.5 * (a1 + a2); bL += 0.5 * (b1 + b2);
      }
      std::sort(rLay.begin(), rLay.end());
      std::printf("%-11s | layout:      %6.4f -> %6.4f ms (med %5.2fx, min %5.2fx)\n",
                  s.name, aL / 5, bL / 5, rLay[2], rLay[0]);
    }

    if (s.ligAtoms > 0) {
      const int tot = s.n + s.ligAtoms;
      std::vector<int> isLig(tot, 0), asym(tot, 1), res(tot, 1);
      std::vector<char> live(tot, 1);
      std::vector<float> pos((size_t)tot * 3, 0.f);
      for (int i = 0; i < s.n; ++i) res[i] = i + 1;
      for (int i = 0; i < s.ligAtoms; ++i) {
        isLig[s.n + i] = 1; asym[s.n + i] = 2 + i / 64; res[s.n + i] = 1 + (i % 64) / 32;
        pos[(size_t)(s.n + i) * 3 + 0] = (float)((i * 3) % 13);
        pos[(size_t)(s.n + i) * 3 + 1] = (float)((i * 5) % 11);
        pos[(size_t)(s.n + i) * 3 + 2] = (float)((i * 7) % 7);
      }
      size_t fdiffs = 0;
      checkBytes("bench.frameMask",
                 ptm::frameMask(tot, isLig.data(), asym.data(), res.data(), pos.data(), live.data()),
                 reference::frameMask(tot, isLig.data(), asym.data(), res.data(), pos.data(), live.data()), 0, fdiffs);
      if (fdiffs != 0) return 1;

      std::vector<double> rFM;
      double aFM = 0, bFM = 0;
      const int fReps = 20;
      auto timeFm = [&](auto fn) {
        const auto t0 = std::chrono::steady_clock::now();
        volatile int sink = 0;
        for (int r = 0; r < fReps; ++r) { auto v = fn(); sink = sink + v.back(); }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / fReps;
      };
      for (int blk = 0; blk < 5; ++blk) {
        const double a1 = timeFm([&] { return reference::frameMask(tot, isLig.data(), asym.data(), res.data(), pos.data(), live.data()); });
        const double b1 = timeFm([&] { return ptm::frameMask(tot, isLig.data(), asym.data(), res.data(), pos.data(), live.data()); });
        const double b2 = timeFm([&] { return ptm::frameMask(tot, isLig.data(), asym.data(), res.data(), pos.data(), live.data()); });
        const double a2 = timeFm([&] { return reference::frameMask(tot, isLig.data(), asym.data(), res.data(), pos.data(), live.data()); });
        rFM.push_back((a1 + a2) / (b1 + b2));
        aFM += 0.5 * (a1 + a2); bFM += 0.5 * (b1 + b2);
      }
      std::sort(rFM.begin(), rFM.end());
      prodFM *= rFM[2]; ++cntFM;
      std::printf("%-11s | frameMask (+%3d lig): %6.3f -> %6.3f ms (med %5.2fx, min %5.2fx)\n",
                  s.name, s.ligAtoms, aFM / 5, bFM / 5, rFM[2], rFM[0]);
    }
  }
  std::printf("GEOMEAN: chainScores=%.2fx  rowSums=%.2fx  frameMask=%.2fx\n",
              std::pow(prodCS, 1.0 / cntCS), std::pow(prodRS, 1.0 / cntCS), std::pow(prodFM, 1.0 / cntFM));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (runParity() != 0) return 1;
  if (argc == 2 && std::string(argv[1]) == "--bench") return runBench();
  if (argc != 1) { std::cerr << "usage: ptm_perf_parity_test [--bench]\n"; return 1; }
  return 0;
}
