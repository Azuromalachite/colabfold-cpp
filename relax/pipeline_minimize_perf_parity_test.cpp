// Standalone parity and paired-ABBA benchmark for relax/pipeline.h and relax/minimize.h.
#define RELAX_NONFINITE_TEST
#include "pipeline.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline uint64_t fnvMix(uint64_t h, uint64_t x) {
  h ^= x;
  return h * 1099511628211ULL;
}

inline uint64_t hashDouble(uint64_t h, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return fnvMix(h, bits);
}

inline uint64_t hashStruct(const omm_relax::Structure& s) {
  uint64_t h = 1469598103934665603ULL;
  h = fnvMix(h, s.chains.size());
  for (const auto& ch : s.chains) {
    h = fnvMix(h, ch.size());
    for (const auto& r : ch) {
      h = fnvMix(h, r.atoms.size());
      for (const auto& a : r.atoms) {
        for (unsigned char c : a.name) h = fnvMix(h, c);
        for (unsigned char c : a.element) h = fnvMix(h, c);
        h = hashDouble(h, a.x[0]);
        h = hashDouble(h, a.x[1]);
        h = hashDouble(h, a.x[2]);
        h = hashDouble(h, a.bfactor);
      }
    }
  }
  return h;
}

inline double prng(uint64_t& st) {
  st = st * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<double>(st >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

omm_relax::System buildConstrainedSystem(int nCons, double perturb, std::vector<double>& xOut) {
  omm_relax::System S;
  S.n = nCons * 2;
  S.mass.resize(S.n);
  S.cons.resize(nCons);
  xOut.resize(static_cast<size_t>(S.n) * 3);
  uint64_t rng = 0x12345678ULL;
  for (int k = 0; k < nCons; ++k) {
    const int i = k * 2, j = k * 2 + 1;
    S.mass[i] = 12.011;
    S.mass[j] = 1.008;
    const double bx = k * 0.5, by = 0.2 * prng(rng), bz = 0.2 * prng(rng);
    const double d = 0.109;
    xOut[3 * i + 0] = bx;
    xOut[3 * i + 1] = by;
    xOut[3 * i + 2] = bz;
    xOut[3 * j + 0] = bx + d * (1.0 + perturb * (0.5 + 0.5 * prng(rng)));
    xOut[3 * j + 1] = by + 0.01 * perturb * prng(rng);
    xOut[3 * j + 2] = bz;
    S.cons[k] = {i, j, d};
  }
  return S;
}

omm_relax::Structure buildAllAtomStructure(int nRes) {
  using namespace omm_relax;
  Structure s;
  s.chains.resize(2);
  for (int c = 0; c < 2; ++c) {
    s.chains[c].reserve(nRes / 2);
    for (int r = 0; r < nRes / 2; ++r) {
      Residue res;
      res.name = (r % 2 == 0) ? "ALA" : "LEU";
      res.chain = c == 0 ? "A" : "B";
      res.id = std::to_string(r + 1);
      auto add = [&](const char* nm, const char* el, double x, double y, double z, double b) {
        Atom a;
        a.name = nm;
        a.element = el;
        a.x[0] = x; a.x[1] = y; a.x[2] = z;
        a.bfactor = b;
        res.atoms.push_back(std::move(a));
      };
      const double ox = r * 0.38;
      add("N", "N", ox, 0.0, 0.0, 50.0);
      add("H", "H", ox - 0.09, 0.0, 0.0, 10.0);
      add("CA", "C", ox + 0.145, 0.0, 0.0, 72.5 + (r % 10));
      add("HA", "H", ox + 0.145, -0.09, 0.0, 12.0);
      add("C", "C", ox + 0.20, 0.14, 0.0, 60.0);
      add("O", "O", ox + 0.12, 0.24, 0.0, 55.0);
      add("CB", "C", ox + 0.19, -0.08, 0.12, 48.0);
      add("HB1", "H", ox + 0.24, -0.15, 0.10, 5.0);
      add("HB2", "H", ox + 0.24, -0.03, 0.20, 5.0);
      add("HB3", "H", ox + 0.11, -0.13, 0.16, 5.0);
      for (int h = 0; h < 6; ++h) {
        add(h % 2 == 0 ? "HG" : "HD", h % 2 == 0 ? "C" : "H", ox + 0.3 + h * 0.05, 0.05 * h, 0.2, 40.0);
      }
      if (r == nRes / 2 - 1) add("OXT", "O", ox + 0.29, 0.16, 0.02, 33.0);
      s.chains[c].push_back(std::move(res));
    }
  }
  return s;
}

template <class F>
void expectThrow(F fn) {
  try { fn(); }
  catch (const std::runtime_error&) { return; }
  std::cerr << "Expected std::runtime_error\n";
  std::abort();
}

void runParityTests() {
  using namespace omm_relax;

  // applyConstraints: empty constraints ok, non-finite / bad index / non-positive d / zero mass throw.
  {
    System empty; empty.n = 2;
    std::vector<double> x = {0, 0, 0, 1, 0, 0};
    applyConstraints(empty, x, 1e-5);
    assert(constraintError(empty, x.data(), x.size()) == 0.0);

    std::vector<double> xBad = x; xBad[0] = std::numeric_limits<double>::quiet_NaN();
    expectThrow([&] { applyConstraints(empty, xBad, 1e-5); });

    System bad; bad.n = 2; bad.mass = {1.0, 1.0}; bad.cons = {{0, 5, 0.1}};
    expectThrow([&] { applyConstraints(bad, x, 1e-5); });
    assert(std::isnan(constraintError(bad, x.data(), x.size())));

    bad.cons = {{0, 1, 0.0}};
    expectThrow([&] { applyConstraints(bad, x, 1e-5); });
    assert(std::isnan(constraintError(bad, x.data(), x.size())));

    bad.cons = {{0, 1, 0.1}}; bad.mass = {0.0, 1.0};
    expectThrow([&] { applyConstraints(bad, x, 1e-5); });
  }

  // applyConstraints converges on valid H-bond constraints and achieves < tol.
  {
    std::vector<double> x;
    const System S = buildConstrainedSystem(100, 0.02, x);
    applyConstraints(S, x, 1e-5);
    assert(constraintError(S, x.data(), x.size()) < 1e-5);
  }

  // heavyOnly drops H, keeps OXT, preserves structure hierarchy.
  {
    const Structure all = buildAllAtomStructure(10);
    const Structure hv = heavyOnly(all);
    assert(hv.chains.size() == 2);
    for (const auto& ch : hv.chains)
      for (const auto& r : ch)
        for (const auto& a : r.atoms)
          assert(a.element != "H");
    assert(hv.chains[0].back().atoms.back().name == "OXT");
  }

  // setResidueBFactors copies CA bfactor, falls back to atom[0] when CA absent.
  {
    Structure s = buildAllAtomStructure(4);
    s.chains[0][0].atoms.erase(s.chains[0][0].atoms.begin() + 2);  // remove CA
    setResidueBFactors(s);
    for (const auto& a : s.chains[0][0].atoms) assert(a.bfactor == 50.0);
    for (const auto& a : s.chains[0][1].atoms) assert(a.bfactor == 73.5);
  }
}

template <class Fn>
double medianMs(Fn fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void runBench() {
  uint64_t sink = 0;

  // 1. applyConstraints: 2,000 constraints x 20 calls.
  {
    std::vector<double> xInit;
    const omm_relax::System S = buildConstrainedSystem(2000, 0.03, xInit);
    std::vector<double> x;
    uint64_t h = 0;
    const double ms = medianMs([&] {
      uint64_t lh = 1469598103934665603ULL;
      for (int it = 0; it < 20; ++it) {
        x = xInit;
        omm_relax::applyConstraints(S, x, 1e-6);
        lh = hashDouble(lh, x[3]);
        lh = hashDouble(lh, x.back());
      }
      h = lh;
      sink ^= lh;
    }, 3, 11);
    std::cout << "applyConstraints_2kx20   " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 2. constraintError: 5,000 constraints x 200 calls (perturb coordinate so compiler cannot hoist).
  {
    std::vector<double> x;
    const omm_relax::System S = buildConstrainedSystem(5000, 0.01, x);
    uint64_t h = 0;
    const double ms = medianMs([&] {
      uint64_t lh = 1469598103934665603ULL;
      for (int it = 0; it < 200; ++it) {
        x[3] += (it & 1) ? 1e-7 : -1e-7;
        lh = hashDouble(lh, omm_relax::constraintError(S, x.data(), x.size()));
      }
      h = lh;
      sink ^= lh;
    }, 3, 11);
    std::cout << "constraintError_5kx200   " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 3. heavyOnly: 600 residues x 20 calls.
  {
    const omm_relax::Structure all = buildAllAtomStructure(600);
    uint64_t h = 0;
    const double ms = medianMs([&] {
      uint64_t lh = 1469598103934665603ULL;
      for (int it = 0; it < 20; ++it) lh = fnvMix(lh, hashStruct(omm_relax::heavyOnly(all)));
      h = lh;
      sink ^= lh;
    }, 3, 11);
    std::cout << "heavyOnly_600x20         " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 4. setResidueBFactors: 600 residues x 200 calls.
  {
    omm_relax::Structure all = buildAllAtomStructure(600);
    uint64_t h = 0;
    const double ms = medianMs([&] {
      for (int it = 0; it < 200; ++it) omm_relax::setResidueBFactors(all);
      h = hashDouble(1469598103934665603ULL, all.chains[0][0].atoms[0].bfactor);
      sink ^= h;
    }, 3, 11);
    std::cout << "setResidueBFactors_600   " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  if (sink == 0xdeadbeefcafebabeULL) std::cout << "sink\n";
}

}  // namespace

int main(int argc, char** argv) {
  runParityTests();
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    runBench();
  } else {
    std::cout << "pipeline_minimize_perf_parity_test: ALL PASS\n";
  }
  return 0;
}
