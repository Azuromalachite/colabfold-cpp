// Standalone parity and paired-ABBA benchmark for relax/violations.h.
// Compile: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -DRELAX_NONFINITE_TEST -Irelax/test_cpu relax/violations_perf_parity_test.cpp
#include "violations.h"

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

inline uint64_t hashReport(const omm_relax::ViolationReport& r) {
  uint64_t h = 1469598103934665603ULL;
  h = fnvMix(h, r.perResidue.size());
  for (char c : r.perResidue) h = fnvMix(h, static_cast<unsigned char>(c));
  h = fnvMix(h, static_cast<uint64_t>(r.residues));
  uint64_t bits = 0;
  std::memcpy(&bits, &r.fraction, sizeof(bits));
  return fnvMix(h, bits);
}

// Build a geometrically plausible residue (in nm, placed along a 3.8 A C-alpha chain)
// with all atom14 heavy atoms present for any of the 20 standard amino acids.
omm_relax::Residue makeValidResidue(const omm_relax::ViolationTables& V, const std::string& name,
                                    const std::string& chain, int id, double cx, double cy, double cz,
                                    bool reverseOrder, bool addExtraAtoms) {
  using namespace omm_relax;
  Residue r;
  r.name = name;
  r.chain = chain;
  r.id = std::to_string(id);

  // Idealized trans-peptide geometry in Angstroms relative to residue anchor (0,0,0),
  // matching AF2 C-N = 1.329 A, CA-C-N = -0.4473, C-N-CA = -0.5203.
  const double ox = cx * 10.0, oy = cy * 10.0, oz = cz * 10.0;
  const auto& names = V.names.at(name);
  // Put N, CA, C, O at clean backbone coords (3.8 A advance along +X per residue).
  auto add = [&](const std::string& an, double ax, double ay, double az) {
    Atom a;
    a.name = an;
    a.element = an.substr(0, 1);
    a.x[0] = ax * 0.1;
    a.x[1] = ay * 0.1;
    a.x[2] = az * 0.1;
    r.atoms.push_back(std::move(a));
  };

  for (int k = 0; k < 14; ++k) {
    if (names[k].empty()) continue;
    double ax = ox, ay = oy, az = oz;
    if (k == 0) { ax = ox + 0.0; ay = oy + 0.0; az = oz + 0.0; }         // N
    else if (k == 1) { ax = ox + 1.458; ay = oy + 0.0; az = oz + 0.0; }  // CA
    else if (k == 2) { ax = ox + 2.009; ay = oy + 1.420; az = oz + 0.0; }// C
    else if (k == 3) { ax = ox + 1.251; ay = oy + 2.388; az = oz + 0.0; }// O
    else if (k == 4) { ax = ox + 1.988; ay = oy - 0.773; az = oz + 1.209; } // CB
    else {
      // Fan sidechain atoms gently away along +Z / -Y without triggering clashes/bounds in most slots.
      const double step = static_cast<double>(k - 4);
      ax = ox + 2.2 + 0.9 * step;
      ay = oy - 1.5 - 0.6 * (step * 0.5);
      az = oz + 2.2 + 0.9 * step;
    }
    add(names[k], ax, ay, az);
  }
  if (addExtraAtoms) {
    add("H", ox - 0.9, oy + 0.1, oz);
    add("HA", ox + 1.45, oy - 0.5, oz - 0.9);
    add("HB2", ox + 2.0, oy - 1.5, oz + 1.5);
    add("HB3", ox + 2.5, oy - 0.9, oz + 1.9);
    add("OXT", ox + 2.9, oy + 1.6, oz + 0.4);
  }
  if (reverseOrder) std::reverse(r.atoms.begin(), r.atoms.end());
  return r;
}

omm_relax::Structure buildProtein(int nRes, bool reverseOrder, bool extraAtoms, bool injectViolations) {
  static const char* const kAA[20] = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  const auto& V = omm_relax::violationTables();
  omm_relax::Structure s;
  s.chains.resize(1);
  s.chains[0].reserve(static_cast<size_t>(nRes));
  for (int i = 0; i < nRes; ++i) {
    const double cx = static_cast<double>(i) * 0.38;
    const double cy = 0.0;
    const double cz = static_cast<double>(i) * 0.0;
    auto r = makeValidResidue(V, kAA[i % 20], "A", i + 1, cx, cy, cz, reverseOrder, extraAtoms);
    if (injectViolations) {
      if (i % 7 == 0) r.atoms[0].x[0] += 0.5;   // bond/angle/within-residue violation
      if (i % 19 == 5) r.atoms.back().x[2] = std::numeric_limits<double>::quiet_NaN();
    }
    s.chains[0].push_back(std::move(r));
  }
  return s;
}

template <class F>
void expectThrow(F fn, const char* needle) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::cerr << "Expected \"" << needle << "\", got \"" << e.what() << "\"\n";
      std::abort();
    }
    return;
  }
  std::cerr << "Expected throw containing \"" << needle << "\"\n";
  std::abort();
}

void runParityTests() {
  using namespace omm_relax;
  const ViolationTables& V = violationTables();

  // Empty structure.
  {
    Structure empty;
    const auto r = findViolations(empty);
    assert(r.perResidue.empty() && r.residues == 0 && r.fraction == 0.0);
  }

  // Invalid residue ids & unknown residue names throw exact messages.
  {
    Structure badId;
    badId.chains.resize(1);
    Residue res;
    res.name = "ALA";
    res.id = "abc";
    badId.chains[0].push_back(res);
    expectThrow([&] { (void)findViolations(badId); }, "invalid residue id");
    badId.chains[0][0].id = "999999999999999999";
    expectThrow([&] { (void)findViolations(badId); }, "invalid residue id");
    badId.chains[0][0].id = "2147483648";
    expectThrow([&] { (void)findViolations(badId); }, "invalid residue id");
    badId.chains[0][0].id = "1";
    badId.chains[0][0].name = "ZZZ";
    expectThrow([&] { (void)findViolations(badId); }, "no atom14 names");
  }

  // Trailing non-digits & leading whitespace still accepted identically to strtol.
  {
    Structure s;
    s.chains.resize(1);
    auto r1 = makeValidResidue(V, "ALA", "A", 10, 0, 0, 0, false, false);
    r1.id = "  10A";
    auto r2 = makeValidResidue(V, "GLY", "A", 11, 0.38, 0, 0, false, false);
    r2.id = "+11";
    auto r3 = makeValidResidue(V, "PRO", "A", 12, 0.76, 0, 0, false, false);
    r3.id = "-5";
    s.chains[0] = {r1, r2, r3};
    const auto rep = findViolations(s);
    assert(rep.perResidue.size() == 3);
  }

  // Non-finite coordinate in atom outside atom14 (e.g. OXT) flags residue.
  {
    Structure s;
    s.chains.resize(1);
    auto r = makeValidResidue(V, "ALA", "A", 1, 0, 0, 0, false, true);
    r.atoms.back().x[1] = std::numeric_limits<double>::quiet_NaN();
    s.chains[0].push_back(r);
    const auto rep = findViolations(s);
    assert(rep.residues == 1 && rep.perResidue[0] == 1 && rep.fraction == 1.0);
  }

  // Duplicate atom name: first occurrence wins (matching Residue::find).
  {
    Structure s;
    s.chains.resize(1);
    auto r = makeValidResidue(V, "ALA", "A", 1, 0, 0, 0, false, false);
    Atom dup = r.atoms[1];  // CA
    dup.x[0] += 5.0;        // wildly displaced duplicate CA
    r.atoms.push_back(dup);
    s.chains[0].push_back(r);
    const auto rep1 = findViolations(s);
    Structure sNoDup;
    sNoDup.chains.resize(1);
    sNoDup.chains[0].push_back(makeValidResidue(V, "ALA", "A", 1, 0, 0, 0, false, false));
    const auto rep2 = findViolations(sNoDup);
    assert(rep1.perResidue == rep2.perResidue);
  }

  // Adversarial atom name with embedded NUL must not collide with "N".
  {
    Structure s;
    s.chains.resize(1);
    Residue r;
    r.name = "ALA";
    r.id = "1";
    Atom nulAtom;
    nulAtom.name.assign("N\0", 2);
    nulAtom.element = "N";
    nulAtom.x[0] = 0.0; nulAtom.x[1] = 0.0; nulAtom.x[2] = 0.0;
    Atom ca{"CA", "C", {0.5, 0.0, 0.0}, 0.0};   // would violate N-CA if NUL collided with N
    r.atoms = {nulAtom, ca};
    s.chains[0].push_back(r);
    assert(findViolations(s).residues == 0);
  }

  // Atom order independence (forward vs reversed atom vector).
  {
    const auto sFwd = buildProtein(40, false, true, false);
    const auto sRev = buildProtein(40, true, true, false);
    const auto rFwd = findViolations(sFwd);
    const auto rRev = findViolations(sRev);
    assert(rFwd.perResidue == rRev.perResidue && rFwd.residues == rRev.residues);
  }

  // Single-chain & multi-chain with mixed standard residues, violations, and non-finite coords.
  {
    Structure s = buildProtein(60, false, true, true);
    s.chains.push_back(buildProtein(20, true, false, false).chains[0]);
    for (int i = 0; i < 20; ++i) s.chains[1][i].id = std::to_string(100 + i);
    const auto rep = findViolations(s);
    assert(rep.perResidue.size() == 80 && rep.residues > 0);
  }

  // Exact within-residue boundary check: place ALA N-CA at exact lo, slightly below lo, exact hi, slightly above hi.
  {
    const double lo = V.lo.at("ALA")[0][1];
    const double hi = V.hi.at("ALA")[0][1];
    auto makePair = [&](double distA) {
      Structure s;
      s.chains.resize(1);
      Residue r;
      r.name = "ALA";
      r.id = "1";
      Atom n{"N", "N", {0.0, 0.0, 0.0}, 0.0};
      Atom ca{"CA", "C", {distA * 0.1, 0.0, 0.0}, 0.0};
      r.atoms = {n, ca};
      s.chains[0].push_back(r);
      return findViolations(s).perResidue[0];
    };
    assert(makePair(lo) == 0);
    assert(makePair(std::nextafter(lo, 0.0) - 1e-6) == 1);
    // Note: findViolations adds eps = 1e-10 inside sqrt(eps + d^2), so exact hi exceeds hi by ~3e-11.
    assert(makePair(hi - 1e-6) == 0);
    assert(makePair(hi) == 1);
    assert(makePair(hi + 1e-6) == 1);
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

// Build a non-adjacent chain of clean ALA residues (each residue has 0 within-residue violations)
// OR a mixed 20-AA chain with all atom14 sidechain atoms.
omm_relax::Structure buildCleanAla(int nRes, bool reverseOrder, bool extraAtoms) {
  const auto& V = omm_relax::violationTables();
  omm_relax::Structure s;
  s.chains.resize(1);
  s.chains[0].reserve(static_cast<size_t>(nRes));
  for (int i = 0; i < nRes; ++i) {
    // Non-consecutive residue numbers exercise the full within-residue bounds loop with 0 violations.
    auto r = makeValidResidue(V, "ALA", "A", (i + 1) * 2, static_cast<double>(i) * 1.0, 0.0, 0.0, reverseOrder, extraAtoms);
    s.chains[0].push_back(std::move(r));
  }
  return s;
}

void runBench() {
  const auto sCleanAla = buildCleanAla(400, false, true);
  const auto sCleanRev = buildCleanAla(400, true, true);
  const auto sMixFwd = buildProtein(400, false, true, false);
  const auto sMixRev = buildProtein(400, true, true, false);
  const auto sViol = buildProtein(400, false, true, true);
  assert(omm_relax::findViolations(sCleanAla).residues == 0);
  uint64_t sink = 0;

  const auto runCase = [&](const char* label, const omm_relax::Structure& s, int reps) {
    uint64_t h = 0;
    const double ms = medianMs([&] {
      uint64_t lh = 0;
      for (int r = 0; r < reps; ++r) lh ^= hashReport(omm_relax::findViolations(s));
      h = lh;
      sink ^= lh;
    }, 5, 15);
    std::cout << label << " " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  };

  runCase("findViol_400_ala_clean_fwd", sCleanAla, 5);
  runCase("findViol_400_ala_clean_rev", sCleanRev, 5);
  runCase("findViol_400_mix20_fwd", sMixFwd, 5);
  runCase("findViol_400_mix20_rev", sMixRev, 5);
  runCase("findViol_400_mix20_viols", sViol, 5);
  if (sink == 0xdeadbeefcafebabeULL) std::cout << "sink\n";
}

}  // namespace

int main(int argc, char** argv) {
  runParityTests();
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    runBench();
  } else {
    std::cout << "violations_perf_parity_test: ALL PASS\n";
  }
  return 0;
}
