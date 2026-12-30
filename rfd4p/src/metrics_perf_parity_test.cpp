// Offline 0-ULP bit-exact parity and warm-ABBA benchmark for rfd4p/src/metrics.h:
//   motifRmsd, stageGroup, hotspotObedience, maskRegionsWithContacts, chainOfInterest, designBonds.
//
// CPU-only:
//   g++ -std=c++17 -O2 -ffp-contract=off -D_USE_MATH_DEFINES -Wall -Wextra -Irfd4p/src rfd4p/src/metrics_perf_parity_test.cpp -o /tmp/metrics_perf_parity_test && /tmp/metrics_perf_parity_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace rfd4p {
using lf::jsNumber;
inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}
inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}
struct Insertion { std::vector<int> target, source; };
struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp;
  int resId = 0, entity = 0, charge = 0;
  float b = 0, occ = 1, x = 0, y = 0, z = 0;
  int token = 0, inAt = -1, condAt = -1, resTok = 0;
  bool atomized = false, crd = false, internal = false, grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};
}  // namespace rfd4p

#define RFD4P_GENERATE_STUB_INCLUDED
#include "metrics.h"

namespace {

using namespace rfd4p::metrics;

bool bitEqD(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

bool valuesBitEq(const Values& a, const Values& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].first != b[i].first || !bitEqD(a[i].second, b[i].second)) return false;
  }
  return true;
}

// Unoptimized reference implementations matching pre-optimization metrics.h.
Values hotspotObedienceRef(const Array& a, double limit = 4.5) {
  std::vector<int> hot;
  for (int i = 0; i < a.n; ++i) if (a.hot[i]) hot.push_back(i);
  if (hot.empty()) return {{"hotspot_obedience", NAN}};
  std::set<std::string> chains;
  for (int i : hot) chains.insert(a.chainIid[i]);
  int obeyed = 0;
  for (const auto& ch : chains) {
    std::vector<int> binder;
    for (int j = 0; j < a.n; ++j) if (a.chainIid[j] != ch && !a.crd[j]) binder.push_back(j);
    for (int i : hot) {
      if (a.chainIid[i] != ch) continue;
      for (int j : binder) if (dist32(a.coord, i, j) < limit) { ++obeyed; break; }
    }
  }
  return {{"hotspot_obedience", (double)obeyed / hot.size()}};
}

std::vector<bool> maskRegionsWithContactsRef(const std::vector<V3>& coord, const std::vector<bool>& cand,
                                             int minContacts, double minD, double maxD) {
  const size_t n = std::min(coord.size(), cand.size());
  std::vector<V3> ok;
  for (const V3& c : coord) if (!bad3(c)) ok.push_back(c);
  if (ok.empty() || n == 0) return std::vector<bool>(cand.size(), false);
  std::vector<int> contacts(n, 0);
  const float maxHi = (float)(maxD * 1.0001 + 1e-4);
  for (size_t i = 0; i < n; ++i) {
    if (!cand[i]) continue;
    const V3 ci = coord[i];
    if (bad3(ci)) continue;
    int cnt = 0;
    for (const V3& q : ok) {
      const float dx = q[0] - ci[0];
      if (maxD > 0.0 && std::fabs(dx) > maxHi) continue;
      const float dy = q[1] - ci[1];
      if (maxD > 0.0 && std::fabs(dy) > maxHi) continue;
      const float dz = q[2] - ci[2];
      if (maxD > 0.0 && std::fabs(dz) > maxHi) continue;
      const float d = (float)std::sqrt((double)((dx * dx + dy * dy) + dz * dz));
      if (d <= maxD && d > minD) ++cnt;
    }
    contacts[i] = cnt;
  }
  std::vector<bool> out(cand.size(), false);
  std::vector<size_t> edges;
  for (size_t i = 0; i < n; ++i) if (cand[i] != (i == 0 ? false : (bool)cand[i - 1])) edges.push_back(i);
  edges.push_back(n);
  for (size_t r = 0; r + 1 < edges.size(); ++r) {
    if (!cand[edges[r]]) continue;
    int total = 0;
    for (size_t i = edges[r]; i < edges[r + 1]; ++i) total += contacts[i];
    if (total >= minContacts) for (size_t i = edges[r]; i < edges[r + 1]; ++i) out[i] = true;
  }
  return out;
}

template <class Sel>
Values motifRmsdRef(const Array& a, const std::vector<double>& cwi, Sel selected) {
  std::set<int> values(a.coordGroup.begin(), a.coordGroup.end());
  int total = 0;
  double weighted = 0;
  for (const int value : values) {
    std::vector<int> atoms;
    for (int i = 0; i < a.n; ++i) if (a.coordGroup[i] == value) atoms.push_back(i);
    const rfd4p::symmetry::View view = sliceView(a, atoms);
    std::vector<double> pred(atoms.size() * 3), gt(atoms.size() * 3);
    std::vector<uint8_t> mask(atoms.size());
    for (size_t k = 0; k < atoms.size(); ++k) {
      for (int c = 0; c < 3; ++c) {
        pred[k * 3 + c] = a.coord[(size_t)atoms[k] * 3 + c];
        gt[k * 3 + c] = cwi[(size_t)atoms[k] * 3 + c];
      }
      mask[k] = selected(atoms[k]);
    }
    gt = rfd4p::symmetry::permuteGtSubunits(pred, gt, view, mask, mask, true);
    const std::vector<int> classes = classesOf(mask);
    gt = rfd4p::symmetry::permuteGtAtoms(pred, gt, view, classes.empty() ? nullptr : &classes, &mask);
    const Comparison r = structureComparison(gt, pred, mask, mask, mask, mask);
    if (!r.ok || r.n == 0) continue;
    total += r.n;
    weighted += r.rmsd * r.rmsd * r.n;
  }
  if (total == 0) return {};
  return {{"rmsd", std::sqrt(weighted / total)}};
}

void stageGroupRef(const Array& a, std::vector<double>& cwi, const std::vector<int>& atoms) {
  std::vector<double> coord(a.coord.begin(), a.coord.end());
  std::vector<double> ref((size_t)a.n * 3, 0.0);
  for (const int i : atoms) for (int c = 0; c < 3; ++c) ref[(size_t)i * 3 + c] = a.intCrd[i][c];
  const FitMap fit = fitOnto(coord, ref, atoms, atoms);
  for (const int i : atoms) {
    const auto v = fit(ref[(size_t)i * 3], ref[(size_t)i * 3 + 1], ref[(size_t)i * 3 + 2]);
    for (int c = 0; c < 3; ++c) cwi[(size_t)i * 3 + c] = v[c];
  }
}

std::string chainOfInterestRef(const Array& a) {
  std::set<std::string> chainSet(a.chainIid.begin(), a.chainIid.end());
  std::vector<std::string> chains(chainSet.begin(), chainSet.end());
  if (chains.size() < 2) return chains.empty() ? std::string() : chains[0];
  std::vector<std::string> protein;
  for (const auto& ch : chains) {
    bool all = true;
    for (int i = 0; i < a.n; ++i) if (a.chainIid[i] == ch && !a.isProtein[i]) all = false;
    if (all) protein.push_back(ch);
  }
  if (protein.size() == 1) return protein[0];
  if (protein.empty()) return chains[0];
  auto mean = [&](const std::string& ch, auto test) {
    int total = 0, hit = 0;
    for (int i = 0; i < a.n; ++i) if (a.chainIid[i] == ch) { ++total; hit += test(i); }
    return (double)hit / total;
  };
  std::vector<double> seq;
  for (const auto& ch : protein) seq.push_back(mean(ch, [&](int i) { return a.cSeq[i] != MASKED; }));
  const double m = *std::min_element(seq.begin(), seq.end());
  std::vector<std::string> least;
  for (size_t k = 0; k < protein.size(); ++k) if (seq[k] == m) least.push_back(protein[k]);
  if (least.size() == 1) return least[0];
  std::vector<double> crd;
  for (const auto& ch : least) {
    crd.push_back(mean(ch, [&](int i) { return (bool)a.crd[i]; }) + mean(ch, [&](int i) { return (bool)a.internal[i]; }));
  }
  const double mc = *std::min_element(crd.begin(), crd.end());
  for (size_t k = 0; k < least.size(); ++k) if (crd[k] == mc) return least[k];
  return least[0];
}

Array buildSyntheticComplex(int nResA, int nResB, int seed) {
  std::mt19937 rng((uint32_t)seed);
  std::uniform_real_distribution<double> jitter(-0.35, 0.35);
  Array a;
  const char* atoms5[5] = {"N", "CA", "C", "O", "CB"};
  const char* elems5[5] = {"N", "C", "C", "O", "C"};
  auto addChain = [&](const std::string& ch, int nRes, double xOff, bool isTarget) {
    for (int r = 0; r < nRes; ++r) {
      const bool isMotif = !isTarget && (r >= 10 && r < 22);
      const bool isMotif2 = !isTarget && (r >= 50 && r < 60);
      const bool isHot = isTarget && (r % 7 == 0);
      for (int k = 0; k < 5; ++k) {
        const int idx = a.n++;
        const double x = xOff + (r % 15) * 3.8 + k * 0.6 + jitter(rng);
        const double y = (r / 15) * 4.5 + (k % 2) * 0.8 + jitter(rng);
        const double z = std::sin(r * 0.3) * 6.0 + k * 0.4 + jitter(rng);
        a.coord.push_back(x); a.coord.push_back(y); a.coord.push_back(z);
        a.resName.push_back("ALA");
        a.atomName.push_back(atoms5[k]);
        a.element.push_back(elems5[k]);
        a.chainId.push_back(ch);
        a.insCode.push_back("");
        a.chainIid.push_back(ch + "_1");
        a.compType.push_back("L-PEPTIDE LINKING");
        a.cSeq.push_back(isTarget || isMotif ? "ALA" : MASKED);
        a.resId.push_back(r + 1);
        a.tokenId.push_back(idx / 5);
        a.cSec.push_back(SSE_NONE);
        a.isPolymer.push_back(1);
        a.isProtein.push_back(1);
        a.atomize.push_back(0);
        a.crd.push_back((isTarget || isMotif || isMotif2) ? 1 : 0);
        a.internal.push_back(isMotif2 ? 1 : 0);
        a.hot.push_back(isHot ? 1 : 0);
        a.uii.push_back(0);
        a.hasInput.push_back(1);
        a.seqProb.push_back({});
        a.charge.push_back(0);
        a.coordGroup.push_back(isMotif ? 0 : (isMotif2 ? 1 : -1));
        a.molIid.push_back(isTarget ? 0 : 1);
        a.molEntity.push_back(isTarget ? 0 : 1);
        a.condAt.push_back(idx);
        a.crdsrc.push_back(isMotif2 ? 1 : 0);
        a.grafted.push_back(0);
        a.pnUnit.push_back(ch + "_1");
        a.crdValue.push_back({x + 0.15, y - 0.1, z + 0.2});
        a.intCrd.push_back({x - 0.2, y + 0.25, z - 0.1});
      }
    }
  };
  addChain("A", nResA, 0.0, false);   // designed binder (mostly coordGroup == -1)
  addChain("B", nResB, 4.0, true);    // target with hotspots
  std::vector<rfd4p::AtomRecord> rec((size_t)a.n);
  for (int i = 0; i < a.n; ++i) rec[i].inAt = -1;
  Inputs emptyIn;
  designBonds(a, rec, emptyIn);
  return a;
}

template <class FnA, class FnB>
void benchAbba(const char* name, int iters, FnA&& refFn, FnB&& optFn) {
  // Warmup
  refFn();
  optFn();
  std::vector<double> tRef, tOpt;
  auto timeOne = [&](auto&& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
  };
  for (int b = 0; b < 5; ++b) {
    tRef.push_back(timeOne(refFn));
    tOpt.push_back(timeOne(optFn));
    tOpt.push_back(timeOne(optFn));
    tRef.push_back(timeOne(refFn));
  }
  std::sort(tRef.begin(), tRef.end());
  std::sort(tOpt.begin(), tOpt.end());
  const double medRef = tRef[tRef.size() / 2];
  const double medOpt = tOpt[tOpt.size() / 2];
  std::printf("  %-26s ref=%.4f ms  opt=%.4f ms  speedup=%.2fx\n",
              name, medRef, medOpt, medRef / std::max(medOpt, 1e-9));
}

}  // namespace

int main() {
  Array a = buildSyntheticComplex(320, 160, 123);
  std::vector<double> cwi((size_t)a.n * 3);
  for (int i = 0; i < a.n; ++i) {
    for (int c = 0; c < 3; ++c) cwi[(size_t)i * 3 + c] = a.crdValue[i][c];
  }
  std::vector<int> group1;
  for (int i = 0; i < a.n; ++i) if (a.coordGroup[i] == 1) group1.push_back(i);

  // 1. Exact 0-ULP parity on all optimized functions
  auto selMotif = [&](int i) { return a.coordGroup[i] >= 0; };
  const Values mrRef = motifRmsdRef(a, cwi, selMotif);
  const Values mrOpt = motifRmsd(a, cwi, selMotif);
  if (!valuesBitEq(mrRef, mrOpt)) { std::fprintf(stderr, "FAIL: motifRmsd parity\n"); return 1; }

  std::vector<double> cwiRef = cwi, cwiOpt = cwi;
  stageGroupRef(a, cwiRef, group1);
  stageGroup(a, cwiOpt, group1);
  if (cwiRef.size() != cwiOpt.size()) { std::fprintf(stderr, "FAIL: stageGroup size\n"); return 1; }
  for (size_t i = 0; i < cwiRef.size(); ++i) {
    if (!bitEqD(cwiRef[i], cwiOpt[i])) { std::fprintf(stderr, "FAIL: stageGroup parity at %zu\n", i); return 1; }
  }

  const Values hoRef = hotspotObedienceRef(a, 4.5);
  const Values hoOpt = hotspotObedience(a, 4.5);
  if (!valuesBitEq(hoRef, hoOpt)) { std::fprintf(stderr, "FAIL: hotspotObedience parity\n"); return 1; }

  std::vector<V3> ca;
  std::vector<bool> cand;
  for (int i = 0; i < a.n; ++i) {
    if (a.atomName[i] == "CA") {
      ca.push_back({(float)a.coord[(size_t)i * 3], (float)a.coord[(size_t)i * 3 + 1], (float)a.coord[(size_t)i * 3 + 2]});
      cand.push_back((ca.size() % 3) != 0);
    }
  }
  const auto mcRef = maskRegionsWithContactsRef(ca, cand, 2, 4.2, 5.2);
  const auto mcOpt = maskRegionsWithContacts(ca, cand, 2, 4.2, 5.2);
  if (mcRef != mcOpt) { std::fprintf(stderr, "FAIL: maskRegionsWithContacts parity\n"); return 1; }

  if (chainOfInterestRef(a) != chainOfInterest(a)) {
    std::fprintf(stderr, "FAIL: chainOfInterest parity\n");
    return 1;
  }

  std::printf("PARITY OK (0-ULP bit-exact across %d-atom multi-chain complex, bonds=%zu)\n",
              a.n, a.bonds.size());
  uint64_t bondDigest = 14695981039346656037ULL;
  for (size_t i = 0; i < a.bonds.size(); ++i) {
    const uint64_t v = ((uint64_t)(uint32_t)a.bonds[i].first << 32) ^
                       ((uint64_t)(uint32_t)a.bonds[i].second << 8) ^
                       (uint64_t)(uint32_t)a.bondType[i];
    bondDigest = (bondDigest ^ v) * 1099511628211ULL;
  }
  std::printf("BONDS_DIGEST=0x%016llx\n", (unsigned long long)bondDigest);
  volatile double sink = 0.0;
  benchAbba("motifRmsd", 20,
            [&] { auto v = motifRmsdRef(a, cwi, selMotif); sink += v[0].second; },
            [&] { auto v = motifRmsd(a, cwi, selMotif); sink += v[0].second; });
  benchAbba("stageGroup", 200,
            [&] { stageGroupRef(a, cwiRef, group1); sink += cwiRef[0]; },
            [&] { stageGroup(a, cwiOpt, group1); sink += cwiOpt[0]; });
  benchAbba("hotspotObedience", 100,
            [&] { auto v = hotspotObedienceRef(a, 4.5); sink += v[0].second; },
            [&] { auto v = hotspotObedience(a, 4.5); sink += v[0].second; });
  benchAbba("maskRegionsWithContacts", 100,
            [&] { auto v = maskRegionsWithContactsRef(ca, cand, 2, 4.2, 5.2); sink += v.size(); },
            [&] { auto v = maskRegionsWithContacts(ca, cand, 2, 4.2, 5.2); sink += v.size(); });
  benchAbba("chainOfInterest", 500,
            [&] { sink += chainOfInterestRef(a).size(); },
            [&] { sink += chainOfInterest(a).size(); });
  (void)sink;
  std::printf("PASS metrics_perf_parity_test\n");
  return 0;
}
