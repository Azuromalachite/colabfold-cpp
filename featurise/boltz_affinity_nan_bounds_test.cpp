// Standalone ASan/UBSan regression test for featurise/boltz_affinity.h:
// 1) Non-finite centre coords in boltzAffinityCrop must throw instead of silently sorting to +Inf
// 2) cropBatch: short tokenAtomsToPseudoBeta, OOB spans, non-ascending keep indices
// 3) affinityProfile: negative tokens / short msa / msaMask bounds.
#include "boltz_affinity.h"
#include <cassert>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool throwsRuntime(const std::function<void()>& fn) {
  try { fn(); return false; } catch (const std::runtime_error&) { return true; }
}

}  // namespace

int main() {
  // 1. boltzAffinityCrop must reject NaN / Inf binder or pocket coordinates.
  {
    lf::FeaturiseOptions o;
    o.modifiedAsOneToken = true;
    o.terminalAtoms = 1;
    lf::Component lig;
    lig.code = "LIG";
    lf::CompAtom c1;
    c1.name = "C1";
    c1.element = 6;
    lig.atoms.push_back(c1);
    o.ligands.push_back(lig);
    lf::Batch b = lf::featuriseProtein(std::string(12, 'G'), o);
    assert(b.tokens == 13);
    const std::vector<float> good = b.refPos;
    const auto keptOk = lf::boltzAffinityCrop(b, good, 2);
    assert(keptOk.size() == 13);

    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
      std::vector<float> poisoned = good;
      poisoned[(size_t)12 * (size_t)b.dense * 3 + 0] = bad;
      assert(throwsRuntime([&] { (void)lf::boltzAffinityCrop(b, poisoned, 2); }));
    }
  }

  // 2. cropBatch: empty/short tokenAtomsToPseudoBeta must throw instead of null-deref / OOB.
  {
    lf::Batch b;
    b.tokens = 2; b.dense = 1; b.atomCount = 0;
    assert(throwsRuntime([&] { lf::cropBatch(b, {0}, false, false); }));
  }

  // 3. cropBatch: out-of-range ligandSpans must throw instead of reading newOf OOB.
  {
    lf::Batch b;
    b.tokens = 2; b.dense = 1; b.atomCount = 0;
    b.tokenAtomsToPseudoBeta.mask = {0.f, 0.f};
    b.tokenAtomsToPseudoBeta.indices = {0, 0};
    lf::LigandSpan sp;
    sp.from = 0; sp.count = 5;
    b.ligandSpans.push_back(sp);
    assert(throwsRuntime([&] { lf::cropBatch(b, {0, 1}, false, false); }));
  }

  // 4. cropBatch: non-ascending or duplicate keep indices must throw instead of corrupting spans.
  {
    lf::Batch b;
    b.tokens = 2; b.dense = 1; b.atomCount = 0;
    b.tokenAtomsToPseudoBeta.mask = {0.f, 0.f};
    b.tokenAtomsToPseudoBeta.indices = {0, 0};
    lf::LigandSpan sp;
    sp.from = 0; sp.count = 2;
    b.ligandSpans.push_back(sp);
    assert(throwsRuntime([&] { lf::cropBatch(b, {1, 0}, false, false); }));
    assert(throwsRuntime([&] { lf::cropBatch(b, {0, 0}, false, false); }));
  }

  // 5. affinityProfile: negative tokens or short msa/msaMask must throw cleanly.
  {
    lf::Batch bNeg; bNeg.tokens = -1;
    assert(throwsRuntime([&] { (void)lf::affinityProfile(bNeg); }));
    lf::Batch bShort; bShort.tokens = 4; bShort.msa = {0, 1}; bShort.msaMask = {1, 1};
    assert(throwsRuntime([&] { (void)lf::affinityProfile(bShort); }));
  }

  std::printf("PASS boltz_affinity_nan_bounds_test\n");
  return 0;
}
