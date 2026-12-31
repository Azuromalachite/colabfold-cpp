// Standalone regression test for recycleDepths negative nsteps and alignedChirality bounds
// in rfd4p/featurise/featurise.cpp.
// Build and run from repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src rfd4p/featurise/featurise_recycle_chirality_bounds_test.cpp -o /tmp/rfd4p_rc_bounds && /tmp/rfd4p_rc_bounds
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "rfd4p/featurise/featurise.cpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rfd4p::featurise;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void expectRuntimeErrorMsg(const std::function<void()>& fn, const std::string& expectedSubstr, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find(expectedSubstr) == std::string::npos) {
      std::fprintf(stderr, "FAIL (%s): unexpected error message: '%s' (expected substring '%s')\n",
                   label, msg.c_str(), expectedSubstr.c_str());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL (%s): expected std::runtime_error containing '%s'\n", label, expectedSubstr.c_str());
  std::exit(1);
}

Batch makeValidBatch(int n, int frameWidth) {
  Batch b;
  b.resize(n);
  if (frameWidth > 0) b.chiralFrameAtoms.assign((size_t)n * 6 * (size_t)frameWidth, -1);
  return b;
}

}  // namespace

int main() {
  // 1. recycleDepths negative nsteps guards
  {
    expectRuntimeErrorMsg([&] { (void)recycleDepths("low", -1, 10); },
                          "recycleDepths: nsteps must be non-negative (got -1)",
                          "recycleDepths named negative nsteps with positive fullNsteps");
    expectRuntimeErrorMsg([&] { (void)recycleDepths("1", -1); },
                          "recycleDepths: nsteps must be non-negative (got -1)",
                          "recycleDepths numeric negative nsteps");
    expectRuntimeErrorMsg([&] { (void)recycleDepths("low", -5); },
                          "recycleDepths: nsteps must be non-negative (got -5)",
                          "recycleDepths named negative nsteps default fullNsteps");

    // Positive controls
    require(recycleDepths("low", 0, 10).empty(), "recycleDepths('low', 0, 10) returns empty");
    require(recycleDepths("1", 0).empty(), "recycleDepths('1', 0) returns empty");
    require((recycleDepths("low", 2) == std::vector<int>{4, 1}), "recycleDepths('low', 2)");
    const auto tail = recycleDepths("low", 2, 10);
    require(tail.size() == 2 && tail[0] >= 1 && tail[1] >= 1, "recycleDepths('low', 2, 10)");
  }

  // 2. alignedChirality bounds guards
  {
    const std::vector<float> xBb2(6, 0.f);

    // 2a. negative b.n
    {
      Batch b;
      b.n = -1;
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, xBb2); },
                            "alignedChirality: batch token count -1 is negative",
                            "alignedChirality negative n");
    }

    // 2b. short paddingMask
    {
      Batch b = makeValidBatch(2, 3);
      b.paddingMask.resize(1);
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, xBb2); },
                            "alignedChirality: paddingMask has 1 entries, expected at least 2",
                            "alignedChirality short paddingMask");
    }

    // 2c. short xBb
    {
      Batch b = makeValidBatch(2, 3);
      std::vector<float> shortXbb(3, 0.f);
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, shortXbb); },
                            "alignedChirality: xBb has 3 floats, expected at least 6",
                            "alignedChirality short xBb");
    }

    // 2d. short chirality
    {
      Batch b = makeValidBatch(2, 3);
      b.chirality.resize(18);
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, xBb2); },
                            "alignedChirality: chirality has 18 floats, expected at least 36",
                            "alignedChirality short chirality");
    }

    // 2e. short chiralSlotOwner
    {
      Batch b = makeValidBatch(2, 3);
      b.chiralSlotOwner.resize(6);
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, xBb2); },
                            "alignedChirality: chiralSlotOwner has 6 entries, expected at least 12",
                            "alignedChirality short chiralSlotOwner");
    }

    // 2f. non-multiple chiralFrameAtoms size (n > 0 and n == 0)
    {
      Batch b = makeValidBatch(2, 0);
      b.chiralFrameAtoms.assign(15, -1);
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, xBb2); },
                            "alignedChirality: chiralFrameAtoms size (15) must be a multiple of n * 6 (12)",
                            "alignedChirality misaligned chiralFrameAtoms");
    }
    {
      Batch b = makeValidBatch(0, 0);
      b.chiralFrameAtoms.assign(4, -1);
      std::vector<float> emptyXbb;
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, emptyXbb); },
                            "alignedChirality: chiralFrameAtoms size (4) must be a multiple of n * 6 (0)",
                            "alignedChirality non-empty chiralFrameAtoms for n=0");
    }

    // 2g. chiralFrameAtoms frame width F == 1 (< 2)
    {
      Batch b = makeValidBatch(2, 1);
      expectRuntimeErrorMsg([&] { (void)alignedChirality(b, xBb2); },
                            "alignedChirality: chiralFrameAtoms frame width (1) must be at least 2",
                            "alignedChirality frame width 1");
    }

    // 2h. Positive controls: n=0 empty, n=2 empty frames, and n=3 active frame rotation + mask zeroing
    {
      Batch b0 = makeValidBatch(0, 0);
      require(alignedChirality(b0, {}).empty(), "alignedChirality n=0 empty");

      Batch b2 = makeValidBatch(2, 0);
      b2.chirality[0] = 1.25f;
      const auto out2 = alignedChirality(b2, xBb2);
      require(out2.size() == 36 && out2[0] == 1.25f, "alignedChirality empty frames preserves chirality");

      Batch b3 = makeValidBatch(3, 3);
      // Frame on token 0, slot 0: origin = midpoint(0, 1) = (0, 0, 0), neighbor = token 2 at (0, 1, 0)
      b3.chiralFrameAtoms[0] = 0;
      b3.chiralFrameAtoms[1] = 1;
      b3.chiralFrameAtoms[2] = 2;
      // Stored unit vector at token 2 slot 0 is (1, 0, 0); target direction is (0, 1, 0)
      b3.chirality[2 * 18 + 0] = 1.f;
      b3.chiralSlotOwner[2 * 6 + 0] = 0;  // owned by token 0, slot 0
      b3.paddingMask[1] = 0;
      b3.chirality[1 * 18 + 0] = 9.f;
      std::vector<float> xBb3 = {
          -1.f, 0.f, 0.f,  // token 0
           1.f, 0.f, 0.f,  // token 1
           0.f, 1.f, 0.f,  // token 2
      };
      const auto out3 = alignedChirality(b3, xBb3, /*translate=*/false);
      require(out3.size() == 54, "alignedChirality output size");
      require(std::fabs(out3[2 * 18 + 0]) < 1e-5f && std::fabs(out3[2 * 18 + 1] - 1.f) < 1e-5f &&
                  std::fabs(out3[2 * 18 + 2]) < 1e-5f,
              "alignedChirality rotates stored vector onto observed direction");
      require(out3[1 * 18 + 0] == 0.f, "alignedChirality zeroes masked token");
    }
  }

  std::printf("featurise_recycle_chirality_bounds_test: ok\n");
  return 0;
}
