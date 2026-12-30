// g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ifeaturise featurise/af3_export_guidance_bounds_test.cpp -o /tmp/af3_export_guidance_bounds_test && /tmp/af3_export_guidance_bounds_test
#define LF_PHYS_GUIDE 1
#include "af3_export.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <vector>

int main() {
  // 1. chiralGuidance: q[c] = 0x55555555 previously overflowed int32 in q[c] * 3 + 2.
  {
    std::vector<float> refPos = {
        0.f, 0.f, 0.f,
        1.f, 0.f, 0.f,
        0.f, 1.f, 0.f,
        0.f, 0.f, 1.f,
    };
    std::vector<int> chiralKeys = {0x55555555, 1, 2, 3};
    std::vector<float> idx, ori;
    lf::chiralGuidance(chiralKeys, refPos, idx, ori, false);
    assert(idx.empty() && ori.empty());

    // Valid tetrahedral centre must still be emitted identically.
    chiralKeys = {0, 1, 2, 3};
    lf::chiralGuidance(chiralKeys, refPos, idx, ori, false);
    assert(idx.size() == 4 && ori.size() == 1);
    assert(idx[0] == 0.f && idx[1] == 1.f && idx[2] == 2.f && idx[3] == 3.f);
  }

  // 2. stereoGuidance: l=0 in-bounds while i=3, j=1, k=2 exceed refPos.size()/3.
  //    Previously checked only sl, reading si/sj/sk out of bounds.
  {
    lf::Batch b;
    b.dense = 1;
    b.refPos = {0.f, 0.f, 0.f};   // only slot 0 exists
    b.refElement = {6, 6, 6, 6};
    lf::LigandSpan sp;
    sp.from = 0;
    sp.count = 4;
    sp.bonds = {{3, 1, 1}, {1, 2, 2}, {2, 0, 1}};   // j=1, k=2, i=3, l=0
    b.ligandSpans.push_back(sp);

    std::vector<float> idx, ori;
    lf::stereoGuidance(b, idx, ori, false);
    assert(idx.empty() && ori.empty());

    // Negative and near-INT_MAX span.from must be skipped without overflow or OOB.
    b.ligandSpans.clear();
    sp.from = -1;
    b.ligandSpans.push_back(sp);
    sp.from = INT_MAX - 1;
    b.ligandSpans.push_back(sp);
    lf::stereoGuidance(b, idx, ori, false);
    assert(idx.empty() && ori.empty());
    lf::stereoGuidance(b, idx, ori, true);
    assert(idx.empty() && ori.empty());

    // Valid trans double bond must still emit (si, sj, sk, sl) and trans=1.
    b.refPos = {
        -1.f,  1.f, 0.f,   // 0 (i)
         0.f,  0.f, 0.f,   // 1 (j)
         1.f,  0.f, 0.f,   // 2 (k)
         2.f, -1.f, 0.f,   // 3 (l)
    };
    b.ligandSpans.clear();
    sp.from = 0;
    sp.count = 4;
    sp.bonds = {{0, 1, 1}, {1, 2, 2}, {2, 3, 1}};
    b.ligandSpans.push_back(sp);
    lf::stereoGuidance(b, idx, ori, false);
    assert(idx.size() == 4 && ori.size() == 1 && ori[0] == 1.f);
  }

  // 3. planarGuidance: negative / huge span.from must not overflow or read OOB; valid C=C still emits.
  {
    lf::Batch b;
    b.dense = 1;
    b.refElement = {6, 6, 6, 6, 6, 6};
    b.refPos.assign(18, 0.f);
    lf::LigandSpan sp;
    sp.count = 6;
    // Aliphatic C(0)=C(3), substituents 1,2 on 0 and 4,5 on 3.
    sp.bonds = {{0, 3, 2}, {0, 1, 1}, {0, 2, 1}, {3, 4, 1}, {3, 5, 1}};

    sp.from = -1;
    b.ligandSpans = {sp};
    std::vector<float> idx;
    lf::planarGuidance(b, idx);
    assert(idx.empty());

    sp.from = 0x40000000;
    b.ligandSpans = {sp};
    lf::planarGuidance(b, idx);
    assert(idx.empty());

    // Valid C=C double bond at from=0 must emit all 6 slots.
    sp.from = 0;
    b.ligandSpans = {sp};
    lf::planarGuidance(b, idx);
    assert(idx.size() == 6);
    assert(idx[0] == 0.f && idx[1] == 1.f && idx[2] == 2.f &&
           idx[3] == 3.f && idx[4] == 4.f && idx[5] == 5.f);
  }

  std::printf("af3_export_guidance_bounds_test: ok\n");
  return 0;
}
