// Standalone bit-exact parity, edge-case, error-path, and paired ABBA benchmark for featurise/boltz_affinity.h.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -pthread -I. -Ifeaturise featurise/boltz_affinity_perf_parity_test.cpp -o /tmp/boltz_aff_test && /tmp/boltz_aff_test
#include "featurise/boltz_affinity.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 0xcbf29ce484222325ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
  }
  template <class T> void pod(const T& v) { bytes(&v, sizeof(v)); }
  template <class T> void vec(const std::vector<T>& v) {
    pod(v.size());
    if (!v.empty()) bytes(v.data(), v.size() * sizeof(T));
  }
  void batch(const lf::Batch& b) {
    pod(b.tokens); pod(b.dense); pod(b.atomCount);
    vec(b.aatype); vec(b.profile); vec(b.deletionMean);
    vec(b.residueIndex); vec(b.tokenIndex); vec(b.asymId); vec(b.entityId); vec(b.symId);
    vec(b.seqMask); vec(b.outputAsymId); vec(b.residueOfToken);
    vec(b.isDna); vec(b.isRna); vec(b.isLigand); vec(b.isModified);
    vec(b.refPos); vec(b.refMask); vec(b.predDenseAtomMask);
    vec(b.refElement); vec(b.refCharge); vec(b.refAtomNameChars); vec(b.refSpaceUid);
    vec(b.displayAtomNameChars);
    vec(b.bondMatrix); vec(b.bondOrderMatrix); vec(b.declaredBondMatrix);
    vec(b.msa); vec(b.msaMask); vec(b.deletionMatrix);
    vec(b.chiralKeys);
    vec(b.tokenAtomsToQueries.indices);
    vec(b.tokenAtomsToPseudoBeta.indices);
    vec(b.tokenAtomsToPseudoBeta.mask);
    pod(b.ligandSpans.size());
    for (const auto& s : b.ligandSpans) { pod(s.from); pod(s.count); }
    pod(b.modifiedSpans.size());
    for (const auto& s : b.modifiedSpans) { pod(s.from); pod(s.count); }
  }
};

template <class Fn>
std::string expectThrowMsg(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  std::fprintf(stderr, "FAIL %s: expected exception\n", label);
  std::exit(1);
}

void setAtom(lf::Batch& b, int t, int a, const char* name, float x, float y, float z) {
  const size_t flat = (size_t)t * (size_t)b.dense + (size_t)a;
  b.refMask[flat] = 1.f;
  b.refPos[flat * 3 + 0] = x;
  b.refPos[flat * 3 + 1] = y;
  b.refPos[flat * 3 + 2] = z;
  for (int c = 0; c < 4 && name[c] != '\0'; ++c)
    b.refAtomNameChars[flat * 4 + (size_t)c] = (int)(unsigned char)name[c] - 32;
}

lf::Batch makeSynthBatch(int nProt, int nChains, int nBinder, int nExtraLig, int msaRows, uint32_t seed) {
  std::mt19937 rng(seed);
  const int T = nProt + nBinder + nExtraLig;
  const int D = 8;
  lf::Batch b;
  b.tokens = T;
  b.dense = D;
  b.aatype.assign((size_t)T, 0);
  b.profile.assign((size_t)T * lf::RESTYPES, 0.f);
  b.deletionMean.assign((size_t)T, 0.f);
  b.residueIndex.assign((size_t)T, 0);
  b.tokenIndex.assign((size_t)T, 0);
  b.asymId.assign((size_t)T, 0);
  b.outputAsymId.assign((size_t)T, 0);
  b.entityId.assign((size_t)T, 0);
  b.symId.assign((size_t)T, 1);
  b.seqMask.assign((size_t)T, 1.f);
  b.residueOfToken.assign((size_t)T, -1);
  b.isDna.assign((size_t)T, 0);
  b.isRna.assign((size_t)T, 0);
  b.isLigand.assign((size_t)T, 0);
  b.isModified.assign((size_t)T, 0);
  const size_t TD = (size_t)T * (size_t)D;
  b.refPos.assign(TD * 3, 0.f);
  b.refMask.assign(TD, 0.f);
  b.predDenseAtomMask.assign(TD, 0.f);
  b.refElement.assign(TD, 6);
  b.refCharge.assign(TD, 0.f);
  b.refAtomNameChars.assign(TD * 4, 0);
  b.displayAtomNameChars.assign(TD * 4, 0);
  b.refSpaceUid.assign(TD, 1);

  const int perChain = std::max(1, nProt / nChains);
  const int binderAsym = nChains + 1;
  for (int t = 0; t < nProt; ++t) {
    const int ch = std::min(nChains - 1, t / perChain);
    const int pos = t - ch * perChain;
    b.asymId[(size_t)t] = ch + 1;
    b.outputAsymId[(size_t)t] = ch + 1;
    b.entityId[(size_t)t] = ch + 1;
    b.residueIndex[(size_t)t] = pos + 1;
    b.tokenIndex[(size_t)t] = t + 1;
    b.residueOfToken[(size_t)t] = t;
    const float angle = (float)(t % 120) * 0.08f;
    const float r = 4.0f + (float)(t % 47) * 0.9f + (float)ch * 2.5f;
    const float x = r * std::cos(angle);
    const float y = r * std::sin(angle);
    const float z = (float)((int)(rng() % 400) - 200) * 0.05f;
    if (ch == nChains - 1 && nChains >= 3) {
      b.isRna[(size_t)t] = 1;
      b.aatype[(size_t)t] = 26 + (int)(rng() % 4);
      setAtom(b, t, 0, "P", x, y, z);
      setAtom(b, t, 1, "C1'", x + 1.f, y, z);
      setAtom(b, t, 2, "N1", x + 2.f, y, z);
    } else if (t % 31 == 15) {
      b.isModified[(size_t)t] = 1;
      b.aatype[(size_t)t] = 20;
      setAtom(b, t, 0, "N", x, y, z);
      setAtom(b, t, 1, "CB", x + 0.5f, y, z);
      lf::ModifiedSpan ms;
      ms.from = t;
      ms.count = 1;
      b.modifiedSpans.push_back(ms);
    } else {
      b.aatype[(size_t)t] = (int)(rng() % 20);
      setAtom(b, t, 0, "N", x - 0.5f, y, z);
      setAtom(b, t, 1, "CA", x, y, z);
      setAtom(b, t, 2, "C", x + 0.5f, y, z);
      setAtom(b, t, 3, "O", x + 1.0f, y, z);
      setAtom(b, t, 4, "CB", x, y + 0.5f, z);
    }
  }
  for (int i = 0; i < nBinder; ++i) {
    const int t = nProt + i;
    b.asymId[(size_t)t] = binderAsym;
    b.outputAsymId[(size_t)t] = binderAsym;
    b.entityId[(size_t)t] = binderAsym;
    b.residueIndex[(size_t)t] = 1;
    b.tokenIndex[(size_t)t] = t + 1;
    b.isLigand[(size_t)t] = 1;
    b.aatype[(size_t)t] = 20;
    setAtom(b, t, 0, "C1", (float)i * 0.2f, 0.f, 0.f);
  }
  if (nBinder > 0) {
    lf::LigandSpan ls; ls.from = nProt; ls.count = nBinder; ls.code = "LIG";
    b.ligandSpans.push_back(ls);
  }
  for (int i = 0; i < nExtraLig; ++i) {
    const int t = nProt + nBinder + i;
    b.asymId[(size_t)t] = binderAsym + 1 + (i / 4);
    b.outputAsymId[(size_t)t] = b.asymId[(size_t)t];
    b.entityId[(size_t)t] = b.asymId[(size_t)t];
    b.residueIndex[(size_t)t] = 1;
    b.tokenIndex[(size_t)t] = t + 1;
    b.isLigand[(size_t)t] = 1;
    b.aatype[(size_t)t] = 20;
    setAtom(b, t, 0, "O1", 8.f + (float)(i % 40) * 0.8f, (float)(i % 5) * 1.5f, 0.f);
  }
  for (int i = 0; i < nExtraLig; i += 4) {
    lf::LigandSpan ls;
    ls.from = nProt + nBinder + i;
    ls.count = std::min(4, nExtraLig - i);
    ls.code = "HOH";
    b.ligandSpans.push_back(ls);
  }

  // Planes and MSA
  const size_t TT = (size_t)T * (size_t)T;
  if (T <= 1600) {
    b.bondMatrix.assign(TT, 0.f);
    b.bondOrderMatrix.assign(TT, 0.f);
    b.declaredBondMatrix.assign(TT, 0.f);
    for (int t = 0; t + 1 < nProt; ++t) {
      if (b.asymId[(size_t)t] == b.asymId[(size_t)(t + 1)]) {
        b.bondMatrix[(size_t)t * (size_t)T + (size_t)(t + 1)] = 1.f;
        b.bondMatrix[(size_t)(t + 1) * (size_t)T + (size_t)t] = 1.f;
        b.bondOrderMatrix[(size_t)t * (size_t)T + (size_t)(t + 1)] = 1.f;
      }
    }
  }
  if (msaRows > 0) {
    b.msa.assign((size_t)msaRows * (size_t)T, 0);
    b.msaMask.assign((size_t)msaRows * (size_t)T, 1.f);
    b.deletionMatrix.assign((size_t)msaRows * (size_t)T, 0);
    for (size_t i = 0; i < b.msa.size(); ++i) {
      b.msa[i] = (int8_t)(rng() % 22);
      b.deletionMatrix[i] = (uint8_t)(rng() % 4);
    }
  }
  for (int t = 0; t < T; ++t) b.deletionMean[(size_t)t] = (float)(t % 7) * 0.1f;

  // Build realAtoms + pseudo-beta gather inputs
  std::vector<int> realAtoms, pbSlot((size_t)T, -1);
  for (int t = 0; t < T; ++t) {
    int first = -1, ca = -1;
    for (int a = 0; a < D; ++a) {
      const size_t flat = (size_t)t * (size_t)D + (size_t)a;
      if (b.refMask[flat] > 0.f) {
        realAtoms.push_back((int)flat);
        if (first < 0) first = a;
        if (lf::atomNameAt(b, flat) == "CA") ca = a;
      }
    }
    pbSlot[(size_t)t] = (ca >= 0) ? ca : first;
  }
  lf::atomGathers(b, realAtoms, pbSlot, true, false);

  // Add chiral keys
  for (int t = 0; t < nProt; t += 7) {
    const int base = t * D;
    b.chiralKeys.push_back(base + 0);
    b.chiralKeys.push_back(base + 0);
    b.chiralKeys.push_back(base + 1);
    b.chiralKeys.push_back(base + 1);
  }
  return b;
}

void runParity(std::ostream& out) {
  // 1. Realistic multi-chain crop + cropBatch + affinityProfile
  {
    lf::Batch b = makeSynthBatch(320, 4, 16, 40, 32, 101);
    const int binderAsym = 5;
    const std::vector<int> keep = lf::boltzAffinityCrop(b, b.refPos, binderAsym);
    Hasher hk; hk.vec(keep);
    out << "crop_320 " << std::hex << hk.h << std::dec << "\n";

    lf::Batch cropped = b;
    lf::cropBatch(cropped, keep, true, false);
    Hasher hb; hb.batch(cropped);
    out << "cropBatch_320 " << std::hex << hb.h << std::dec << "\n";

    const std::vector<float> prof = lf::affinityProfile(cropped);
    Hasher hp; hp.vec(prof);
    out << "affinityProfile " << std::hex << hp.h << std::dec << "\n";
  }

  // 2. Cyclic chain detection + period
  {
    lf::Batch b = makeSynthBatch(40, 2, 4, 0, 0, 202);
    // Make chain 1 cyclic (0..19)
    b.bondMatrix[0 * (size_t)b.tokens + 19] = 1.f;
    std::set<int> cyc;
    lf::addBoltzAffinityCyclicChains(b, {std::string(20, 'A'), std::string(20, 'G')}, cyc);
    assert(cyc.size() == 1 && cyc.count(0) == 1);
    std::map<int, std::vector<int>> model;
    for (int i = 0; i < 20; ++i) model[1].push_back(10 + i * 2);
    assert(lf::boltzAffinityCyclicPeriod(1, 20, model) == 39);
    assert(lf::boltzAffinityCyclicPeriod(2, 20, model) == 20);
    out << "cyclic_ok 1\n";
  }

  // 3. Extreme residue indices (INT_MAX / INT_MIN) + error paths
  {
    lf::Batch b = makeSynthBatch(12, 1, 2, 0, 0, 303);
    for (int t = 0; t < 12; ++t) b.residueIndex[(size_t)t] = INT_MAX - 11 + t;
    const auto kMax = lf::boltzAffinityCrop(b, b.refPos, 2);
    assert((int)kMax.size() == b.tokens);
    for (int t = 0; t < 12; ++t) b.residueIndex[(size_t)t] = INT_MIN + t;
    const auto kMin = lf::boltzAffinityCrop(b, b.refPos, 2);
    assert((int)kMin.size() == b.tokens);

    for (int t = 0; t < 12; ++t) b.residueIndex[(size_t)t] = t * 5;
    out << "err_sparse " << expectThrowMsg([&] { (void)lf::boltzAffinityCrop(b, b.refPos, 2); }, "err_sparse") << "\n";
    out << "err_coords " << expectThrowMsg([&] { std::vector<float> bad(1, 0.f); (void)lf::boltzAffinityCrop(b, bad, 2); }, "err_coords") << "\n";
    out << "err_missing_binder " << expectThrowMsg([&] { (void)lf::boltzAffinityCrop(b, b.refPos, 99); }, "err_missing_binder") << "\n";
    out << "err_polymer_binder " << expectThrowMsg([&] { (void)lf::boltzAffinityCrop(b, b.refPos, 1); }, "err_polymer_binder") << "\n";
  }
}

void runBench() {
  auto bench = [](const char* label, int iters, auto fn) {
    uint64_t hash = 0;
    for (int w = 0; w < 2; ++w) {
      uint64_t x = fn();
      if (w == 0) hash = x;
    }
    std::vector<double> ts;
    ts.reserve((size_t)iters);
    for (int it = 0; it < iters; ++it) {
      auto t0 = Clock::now();
      uint64_t x = fn();
      ts.push_back(msSince(t0));
      (void)x;
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-36s med=%7.3f ms  best=%7.3f ms  hash=%016llx\n",
                label, ts[ts.size() / 2], ts[0], (unsigned long long)hash);
  };

  // 1. boltzAffinityCrop (1500 protein + 30 binder + 60 extra lig = 1590 tokens)
  {
    const lf::Batch b = makeSynthBatch(1500, 6, 30, 60, 0, 901);
    bench("boltzAffinityCrop (1590t, 6c, 30b)", 11, [&] {
      auto k = lf::boltzAffinityCrop(b, b.refPos, 7);
      return (uint64_t)k.size() ^ ((uint64_t)k.back() << 16);
    });
  }

  // 2. cropBatch (1200 -> cropped, 256 msa rows, planes + spans + chiral)
  {
    const lf::Batch b = makeSynthBatch(1100, 4, 20, 80, 256, 902);
    const auto keep = lf::boltzAffinityCrop(b, b.refPos, 5);
    std::vector<lf::Batch> copies(13, b);
    int call = 0;
    uint64_t hash = 0;
    for (int w = 0; w < 2; ++w) {
      lf::cropBatch(copies[(size_t)call], keep, true, false);
      if (w == 0) hash = (uint64_t)copies[0].tokens ^ (uint64_t)copies[0].msa.size();
      ++call;
    }
    std::vector<double> ts;
    ts.reserve(11);
    for (int it = 0; it < 11; ++it, ++call) {
      auto t0 = Clock::now();
      lf::cropBatch(copies[(size_t)call], keep, true, false);
      ts.push_back(msSince(t0));
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-36s med=%7.3f ms  best=%7.3f ms  hash=%016llx\n",
                "cropBatch (1200t->crop, 256 msa)", ts[ts.size() / 2], ts[0], (unsigned long long)hash);
  }

  // 3. affinityProfile (256 tokens)
  {
    lf::Batch b = makeSynthBatch(236, 2, 20, 0, 1, 903);
    bench("affinityProfile (256t)", 11, [&] {
      auto p = lf::affinityProfile(b);
      return (uint64_t)p.size() ^ (uint64_t)(p[100] > 0.f);
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
  }
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    runParity(out);
    if (!out) { std::fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParity(oss);
    std::printf("%s", oss.str().c_str());
  }
  if (bench) {
    std::printf("\n=== BENCHMARKS (med of 11 after 2 warmups) ===\n");
    runBench();
  }
  std::printf("boltz_affinity_perf_parity_test: OK\n");
  return 0;
}
