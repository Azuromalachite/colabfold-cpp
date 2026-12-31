// Standalone collecting-assertion ASan/UBSan regression test for Batch buffer bounds validation
// in lf::boltzAffinityCrop() (featurise/boltz_affinity.h).
// Build:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/boltz_affinity_crop_bounds_test.cpp -o /tmp/boltz_affinity_crop_bounds_test
#include "boltz_affinity.h"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

void checkThrowsRuntime(const char* label, const std::function<void()>& fn) {
  try {
    fn();
    std::fprintf(stderr, "FAIL: %s did not throw std::runtime_error\n", label);
    ++gFails;
  } catch (const std::runtime_error&) {
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s threw unexpected exception: %s\n", label, e.what());
    ++gFails;
  }
}

// Build a minimal valid batch with 11 protein receptor tokens (asym 1, > NEIGHBOURHOOD=10 so
// residueIndex is read during cropping) and 1 ligand binder token (asym 2), D = 1.
lf::Batch makeValidBatch(std::vector<float>& coords) {
  lf::Batch b;
  const int T = 12, D = 1;
  b.tokens = T;
  b.dense = D;
  b.asymId.assign(T, 1);
  b.asymId[T - 1] = 2;
  b.isLigand.assign(T, 0);
  b.isLigand[T - 1] = 1;
  b.isDna.assign(T, 0);
  b.isRna.assign(T, 0);
  b.residueIndex.resize(T);
  for (int t = 0; t < T; ++t) b.residueIndex[t] = t + 1;
  b.refMask.assign((size_t)T * D, 1.0f);
  b.refAtomNameChars.assign((size_t)T * D * 4, 0);
  for (int t = 0; t < T; ++t) {
    // "CA" encoded as (char - 32): 'C'=67->35, 'A'=65->33
    b.refAtomNameChars[(size_t)t * 4 + 0] = 'C' - 32;
    b.refAtomNameChars[(size_t)t * 4 + 1] = 'A' - 32;
  }
  coords.assign((size_t)T * D * 3, 0.0f);
  for (int t = 0; t < T; ++t) coords[(size_t)t * 3 + 0] = (float)t * 3.8f;
  return b;
}

}  // namespace

int main() {
  // 1. Valid batch succeeds and returns cropped tokens including the binder.
  {
    std::vector<float> coords;
    const lf::Batch b = makeValidBatch(coords);
    const auto kept = lf::boltzAffinityCrop(b, coords, 2);
    check(!kept.empty() && kept.back() == 11, "valid batch must keep binder token 11");
  }

  // 2. Every required Batch vector shorter than T / T*D / T*D*4 must throw std::runtime_error.
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.asymId.pop_back();
    checkThrowsRuntime("short asymId", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.isLigand.pop_back();
    checkThrowsRuntime("short isLigand", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.isDna.pop_back();
    checkThrowsRuntime("short isDna", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.isRna.pop_back();
    checkThrowsRuntime("short isRna", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.residueIndex.pop_back();
    checkThrowsRuntime("short residueIndex", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.isModified = {0};  // non-empty but shorter than T
    checkThrowsRuntime("short non-empty isModified", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.refMask.pop_back();
    checkThrowsRuntime("short refMask", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }
  {
    std::vector<float> coords;
    lf::Batch b = makeValidBatch(coords);
    b.refAtomNameChars.pop_back();
    checkThrowsRuntime("short refAtomNameChars", [&] { (void)lf::boltzAffinityCrop(b, coords, 2); });
  }

  if (gFails != 0) {
    std::fprintf(stderr, "boltz_affinity_crop_bounds_test: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("boltz_affinity_crop_bounds_test: PASS\n");
  return 0;
}
