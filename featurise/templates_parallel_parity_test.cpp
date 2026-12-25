// Standalone bit-exact parity, edge-case, and AVX2/scalar verification test for:
//   - templates.h: concurrent-alloc parallel templateGeometry, sparseBoltz2Rows, sparseProtenixRows
//                  (real + empty), sparseRosettafold3MeanRows, sparseHf3Rows, plus __CUDACC__ AVX2 guard
//   - af3_extras.h: concurrent 5-vector allocation in addStructural
//   - featurise.h: concurrent 3-vector Batch MSA allocation in featuriseProtein
//
// Compile & run (AVX2 and forced scalar):
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/templates_parallel_parity_test.cpp -o /tmp/templates_parallel_parity_test && /tmp/templates_parallel_parity_test
//   g++ -O2 -std=c++20 -DLF_TEMPLATES_X86_AVX2=0 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/templates_parallel_parity_test.cpp -o /tmp/templates_parallel_parity_test_scalar && /tmp/templates_parallel_parity_test_scalar
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "af3_extras.h"
#include "featurise.h"
#include "templates.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static uint64_t fnvBytes(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

template <class T>
static uint64_t fnvVec(uint64_t h, const std::vector<T>& v) {
  const uint64_t n = v.size();
  h = fnvBytes(h, &n, sizeof n);
  if (!v.empty()) h = fnvBytes(h, v.data(), v.size() * sizeof(T));
  return h;
}

static std::string makeSeq(int len, uint32_t seed) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  std::string s;
  s.reserve((size_t)len);
  uint32_t x = seed;
  for (int i = 0; i < len; ++i) {
    x = x * 1664525u + 1013904223u;
    s.push_back(AA[(x >> 16) % 20]);
  }
  return s;
}

static std::string makeA3m(const std::string& q, int rows, uint32_t seed) {
  static const char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  std::string out;
  out.reserve((size_t)rows * (q.size() + 24));
  out += ">query\n" + q + "\n";
  uint32_t x = seed;
  std::string row(q.size(), 'A');
  for (int r = 1; r < rows; ++r) {
    out += ">h" + std::to_string(r) + "\n";
    for (size_t i = 0; i < q.size(); ++i) {
      x = x * 1664525u + 1013904223u;
      uint32_t v = (x >> 16) & 31u;
      row[i] = (v == 0) ? '-' : (v < 5) ? AA[(x >> 24) % 20] : q[i];
    }
    out += row;
    out.push_back('\n');
  }
  return out;
}

static void checkSparseRowEq(const std::vector<float>& denseRow, const std::vector<int>& idx,
                             const std::vector<float>& val, size_t r, int K, const char* msg) {
  std::vector<int> refCols;
  std::vector<float> refVals;
  for (int c = 0; c < (int)denseRow.size(); ++c) {
    if (denseRow[(size_t)c] != 0.0f) {
      refCols.push_back(c);
      refVals.push_back(denseRow[(size_t)c]);
    }
  }
  check((int)refCols.size() <= K, msg);
  for (int k = 0; k < K; ++k) {
    const int c = idx[r * (size_t)K + (size_t)k];
    const float v = val[r * (size_t)K + (size_t)k];
    if (k < (int)refCols.size()) {
      check(c == refCols[(size_t)k], msg);
      if (std::isnan(refVals[(size_t)k])) {
        check(std::isnan(v), msg);
      } else {
        check(std::memcmp(&v, &refVals[(size_t)k], 4) == 0, msg);
      }
    } else {
      const float z = 0.0f;
      check(c == -1 && std::memcmp(&v, &z, 4) == 0, msg);
    }
  }
}

static lf::TemplateSlot makeSlot(int N, int filled, bool injectNonFinite = false) {
  lf::TemplateSlot slot;
  slot.slots = lf::NUM_DENSE;
  slot.aatype.assign((size_t)N, 21);
  slot.atomMask.assign((size_t)N * lf::NUM_DENSE, 0.0f);
  slot.atomPositions.assign((size_t)N * lf::NUM_DENSE * 3, 0.0f);
  for (int i = 0; i < filled; ++i) {
    slot.aatype[(size_t)i] = i % 20;
    for (int a : {0, 1, 2, 4}) {
      slot.atomMask[(size_t)i * lf::NUM_DENSE + (size_t)a] = 1.0f;
      slot.atomPositions[((size_t)i * lf::NUM_DENSE + (size_t)a) * 3 + 0] = i * 3.8f + a * 0.4f;
      slot.atomPositions[((size_t)i * lf::NUM_DENSE + (size_t)a) * 3 + 1] = std::sin(i * 0.25f) * 4.0f + a;
      slot.atomPositions[((size_t)i * lf::NUM_DENSE + (size_t)a) * 3 + 2] = std::cos(i * 0.25f) * 4.0f;
    }
  }
  if (injectNonFinite && N > 5) {
    slot.atomPositions[(size_t)2 * lf::NUM_DENSE * 3 + 0] = std::numeric_limits<float>::quiet_NaN();
    slot.atomMask[(size_t)3 * lf::NUM_DENSE + 1] = -0.0f;
  }
  return slot;
}

static uint64_t testTemplatesForSize(int N, bool injectNonFinite) {
  uint64_t digest = 14695981039346656037ULL;
  const int filled = (N * 3) / 4;
  const lf::TemplateSlot slot = makeSlot(N, filled, injectNonFinite);
  lf::TemplateSlot emptySlot = slot;
  std::fill(emptySlot.atomMask.begin(), emptySlot.atomMask.end(), 0.0f);

  std::vector<float> mask((size_t)N * (size_t)N, 0.0f);
  const int half = filled / 2;
  for (int i = 0; i < half; ++i) for (int j = 0; j < half; ++j) mask[(size_t)i * N + j] = 1.0f;
  for (int i = half; i < filled; ++i) for (int j = half; j < filled; ++j) mask[(size_t)i * N + j] = 1.0f;

  // Sample indices covering every block boundary
  std::vector<int> pts;
  for (int p : {0, 1, 2, 3, half > 0 ? half - 1 : 0, half, filled > 0 ? filled - 1 : 0, filled, N - 1}) {
    if (p >= 0 && p < N && std::find(pts.begin(), pts.end(), p) == pts.end()) pts.push_back(p);
  }

  // 1. templateGeometry (AF3 + Chai, addFrameEpsilon false/true)
  for (bool chai : {false, true}) {
    for (bool eps : {false, true}) {
      lf::Geometry g1 = lf::templateGeometry(slot, mask, N, chai, eps);
      lf::Geometry g2 = lf::templateGeometry(slot, mask, N, chai, eps);
      check(g1.bin == g2.bin && g1.pseudoBetaMask2d.size() == g2.pseudoBetaMask2d.size() &&
            g1.backboneMask2d.size() == g2.backboneMask2d.size() &&
            g1.unitVector.size() == g2.unitVector.size(),
            "templateGeometry size/bin determinism");
      if (!injectNonFinite) {
        check(std::memcmp(g1.pseudoBetaMask2d.data(), g2.pseudoBetaMask2d.data(), g1.pseudoBetaMask2d.size() * 4) == 0 &&
              std::memcmp(g1.backboneMask2d.data(), g2.backboneMask2d.data(), g1.backboneMask2d.size() * 4) == 0 &&
              std::memcmp(g1.unitVector.data(), g2.unitVector.data(), g1.unitVector.size() * 4) == 0,
              "templateGeometry bit-exact determinism");
        digest = fnvVec(digest, g1.bin);
        digest = fnvVec(digest, g1.pseudoBetaMask2d);
        digest = fnvVec(digest, g1.backboneMask2d);
        digest = fnvVec(digest, g1.unitVector);
      }
    }
  }

  // 2. sparseProtenixRows (real + empty-atoms) vs protenixRows
  {
    std::vector<int> pIdx = {99, 98};  // pre-populated to ensure clean overwrite
    std::vector<float> pVal = {1.0f, 2.0f};
    int pK = 0;
    lf::sparseProtenixRows(slot, mask, N, 39, 32, pIdx, pVal, pK);
    lf::FusedRows pRef = lf::protenixRows(slot, mask, N, 39, 32, 108);
    std::vector<float> dense(108);
    for (int i : pts) {
      for (int j : pts) {
        std::fill(dense.begin(), dense.end(), 0.0f);
        pRef.fill(i, j, dense);
        checkSparseRowEq(dense, pIdx, pVal, (size_t)i * (size_t)N + (size_t)j, pK,
                         "sparseProtenixRows bit-exact vs protenixRows");
      }
    }
    if (!injectNonFinite) { digest = fnvVec(digest, pIdx); digest = fnvVec(digest, pVal); }

    std::vector<int> eIdx; std::vector<float> eVal; int eK = 0;
    lf::sparseProtenixRows(emptySlot, mask, N, 39, 32, eIdx, eVal, eK);
    lf::FusedRows eRef = lf::protenixRows(emptySlot, mask, N, 39, 32, 108);
    for (int i : pts) {
      for (int j : pts) {
        std::fill(dense.begin(), dense.end(), 0.0f);
        eRef.fill(i, j, dense);
        checkSparseRowEq(dense, eIdx, eVal, (size_t)i * (size_t)N + (size_t)j, eK,
                         "sparseProtenixRows empty-atoms bit-exact vs protenixRows");
      }
    }
    if (!injectNonFinite) { digest = fnvVec(digest, eIdx); digest = fnvVec(digest, eVal); }
  }

  // 3. sparseBoltz2Rows vs boltz2Rows
  {
    std::vector<int> bIdx = {77};
    std::vector<float> bVal = {3.0f};
    int bK = 0;
    lf::sparseBoltz2Rows(slot, mask, N, bIdx, bVal, bK);
    lf::FusedRows bRef = lf::boltz2Rows(slot, mask, N);
    std::vector<float> dense(109);
    for (int i : pts) {
      for (int j : pts) {
        std::fill(dense.begin(), dense.end(), 0.0f);
        bRef.fill(i, j, dense);
        checkSparseRowEq(dense, bIdx, bVal, (size_t)i * (size_t)N + (size_t)j, bK,
                         "sparseBoltz2Rows bit-exact vs boltz2Rows");
      }
    }
    if (!injectNonFinite) { digest = fnvVec(digest, bIdx); digest = fnvVec(digest, bVal); }
  }

  // 4. sparseHf3Rows (real + nullptr empty) vs hf3Rows
  {
    std::vector<int> hIdx; std::vector<float> hVal; int hK = 0;
    lf::sparseHf3Rows(&slot, slot.aatype, mask, N, hIdx, hVal, hK);
    lf::FusedRows hRef = lf::hf3Rows(&slot, slot.aatype, mask, N);
    std::vector<float> dense(108);
    for (int i : pts) {
      for (int j : pts) {
        std::fill(dense.begin(), dense.end(), 0.0f);
        hRef.fill(i, j, dense);
        checkSparseRowEq(dense, hIdx, hVal, (size_t)i * (size_t)N + (size_t)j, hK,
                         "sparseHf3Rows bit-exact vs hf3Rows");
      }
    }
    if (!injectNonFinite) { digest = fnvVec(digest, hIdx); digest = fnvVec(digest, hVal); }

    lf::sparseHf3Rows(nullptr, slot.aatype, mask, N, hIdx, hVal, hK);
    lf::FusedRows heRef = lf::hf3Rows(nullptr, slot.aatype, mask, N);
    for (int i : pts) {
      for (int j : pts) {
        std::fill(dense.begin(), dense.end(), 0.0f);
        heRef.fill(i, j, dense);
        checkSparseRowEq(dense, hIdx, hVal, (size_t)i * (size_t)N + (size_t)j, hK,
                         "sparseHf3Rows empty bit-exact vs hf3Rows");
      }
    }
    if (!injectNonFinite) { digest = fnvVec(digest, hIdx); digest = fnvVec(digest, hVal); }
  }

  // 5. sparseRosettafold3MeanRows vs rosettafold3Rows
  {
    std::vector<const lf::TemplateSlot*> rfSlots = {&slot, &emptySlot};
    std::vector<const std::vector<float>*> rfMasks = {&mask, &mask};
    std::vector<int> rIdx; std::vector<float> rVal; int rK = 0;
    lf::sparseRosettafold3MeanRows(rfSlots, rfMasks, N, rIdx, rVal, rK);
    lf::FusedRows rRef = lf::rosettafold3Rows(slot, mask, N);
    std::vector<float> dense(66);
    for (int i : pts) {
      for (int j : pts) {
        std::fill(dense.begin(), dense.end(), 0.0f);
        rRef.fill(i, j, dense);
        checkSparseRowEq(dense, rIdx, rVal, (size_t)i * (size_t)N + (size_t)j, rK,
                         "sparseRosettafold3MeanRows bit-exact vs rosettafold3Rows");
      }
    }
    if (!injectNonFinite) { digest = fnvVec(digest, rIdx); digest = fnvVec(digest, rVal); }
  }

  return digest;
}

static uint64_t testConcurrentAllocExtrasAndFeaturise() {
  uint64_t digest = 14695981039346656037ULL;
  // Below threshold (scalar) + above threshold (concurrent alloc)
  for (int pairLen : {20, 280}) {
    const std::string pA = makeSeq(pairLen, 71), pB = makeSeq(pairLen, 82);
    const int nRows = pairLen > 100 ? 700 : 16;
    const std::string uAB = makeA3m(pA + pB, nRows, 701);
    lf::Alignment aln;
    aln.single = uAB;
    lf::FeaturiseOptions o;
    o.chainKinds = {"protein", "protein"};
    o.flatMsa = lf::af3MsaFromA3mFlat(aln, nullptr, nRows);
    o.useFlatMsa = true;
    lf::Batch b1 = lf::featuriseProtein(pA + ":" + pB, o);
    lf::Batch b2 = lf::featuriseProtein(pA + ":" + pB, o);
    check(b1.sequences == b2.sequences && b1.msa == b2.msa &&
          b1.msaMask == b2.msaMask && b1.deletionMatrix == b2.deletionMatrix,
          "featuriseProtein MSA alloc determinism");
    if (pairLen > 100) {
      check((size_t)b1.sequences * (size_t)b1.tokens >= 262144, "featuriseProtein exercised concurrent path");
      check((size_t)b1.tokens * (size_t)b1.tokens >= 262144, "addStructural exercised concurrent path");
    }
    digest = fnvVec(digest, b1.msa);
    digest = fnvVec(digest, b1.msaMask);
    digest = fnvVec(digest, b1.deletionMatrix);

    lf::Entries e1, e2;
    lf::addStructural(e1, b1);
    lf::addStructural(e2, b2);
    check(e1.list.size() == e2.list.size() && !e1.list.empty(), "addStructural count parity");
    for (size_t i = 0; i < e1.list.size(); ++i) {
      check(e1.list[i].kind == e2.list[i].kind && e1.list[i].name == e2.list[i].name &&
            e1.list[i].value == e2.list[i].value && e1.list[i].size() == e2.list[i].size(),
            "addStructural meta parity");
      if (e1.list[i].size() > 0) {
        check(std::memcmp(e1.list[i].data(), e2.list[i].data(), e1.list[i].size() * 4) == 0,
              "addStructural bit-exact determinism");
        digest = fnvBytes(digest, e1.list[i].data(), e1.list[i].size() * 4);
      }
    }
  }
  return digest;
}

}  // namespace

int main() {
  // Empty N=0 edge case
  {
    lf::TemplateSlot empty;
    std::vector<float> mask;
    lf::Geometry g = lf::templateGeometry(empty, mask, 0, false, false);
    check(g.bin.empty() && g.unitVector.empty(), "templateGeometry N=0");
    std::vector<int> idx; std::vector<float> val; int K = 0;
    lf::sparseBoltz2Rows(empty, mask, 0, idx, val, K);
    check(idx.empty() && val.empty(), "sparseBoltz2Rows N=0");
    lf::sparseProtenixRows(empty, mask, 0, 39, 32, idx, val, K);
    check(idx.empty() && val.empty(), "sparseProtenixRows N=0");
  }
  const uint64_t hSmall = testTemplatesForSize(32, false);
  const uint64_t hLarge = testTemplatesForSize(520, false);
  (void)testTemplatesForSize(520, true);
  const uint64_t hExtra = testConcurrentAllocExtrasAndFeaturise();
  const int avx2Macro = LF_TEMPLATES_X86_AVX2;
#if LF_TEMPLATES_X86_AVX2
  const int avx2Runtime = lf::templatesHasAvx2() ? 1 : 0;
#else
  const int avx2Runtime = 0;
#endif
  std::printf("OK (%d checks) avx2_macro=%d avx2_rt=%d digest=%016llx:%016llx:%016llx\n",
              gChecks, avx2Macro, avx2Runtime,
              (unsigned long long)hSmall, (unsigned long long)hLarge, (unsigned long long)hExtra);
  return 0;
}
