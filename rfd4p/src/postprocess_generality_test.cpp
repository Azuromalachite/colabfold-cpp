// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/postprocess_generality_test.cpp -o /tmp/postprocess_generality_test && /tmp/postprocess_generality_test
#include "generate.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  // Custom token-type layout (nTokenTypes = 9, nTypes = 4) and absCoors = true:
  // Token 0 has tokenType = 8 (beyond the hardcoded 7 in origin/main), only residue type 2 allowed.
  const int n = 1, nTypes = 4, nTokenTypes = 9;
  std::vector<float> logits = {10.f, 9.f, 5.f, 8.f};
  std::vector<float> coorsFlat(111, 0.f);
  coorsFlat[0] = 1.2f; coorsFlat[1] = 2.3f; coorsFlat[2] = 3.4f;  // atom 0 in nm
  std::vector<float> presence(37, 0.f);
  presence[0] = 1.f; presence[1] = 1.f;
  std::vector<float> caNm = {0.5f, 0.5f, 0.5f};
  std::vector<int> seq = {0};
  std::vector<int> tokenType = {8};
  std::vector<int> coordGroup(37, -1);
  std::vector<int> allowed((size_t)nTokenTypes * nTypes, 0);
  allowed[8 * nTypes + 2] = 1;  // only residue type 2 allowed for tokenType 8
  std::vector<int> legal((size_t)nTypes * 37, 1);
  std::vector<float> emit = {1.f}, pad = {0.f};

  // absCoors = true: non-CA atom 0 uses absolute coorsFlat * 10 (NOT caNm + coorsFlat).
  auto absOut = rfd4p::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq,
                                   tokenType, coordGroup, allowed, legal, emit, pad,
                                   /*absCoors=*/true, /*nTokenTypes=*/nTokenTypes);
  assert(absOut.residueType[0] == 2);
  assert(absOut.atomMask[0] == 1 && absOut.atomMask[1] == 1);
  assert(std::fabs(absOut.coors[0] - 12.f) < 1e-4f);
  assert(std::fabs(absOut.coors[1] - 23.f) < 1e-4f);
  assert(std::fabs(absOut.coors[2] - 34.f) < 1e-4f);

  // absCoors = false: non-CA atom 0 is CA-relative (caNm + coorsFlat) * 10.
  auto relOut = rfd4p::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq,
                                   tokenType, coordGroup, allowed, legal, emit, pad,
                                   /*absCoors=*/false, /*nTokenTypes=*/nTokenTypes);
  assert(relOut.residueType[0] == 2);
  assert(std::fabs(relOut.coors[0] - 17.f) < 1e-4f);
  assert(std::fabs(relOut.coors[1] - 28.f) < 1e-4f);
  assert(std::fabs(relOut.coors[2] - 39.f) < 1e-4f);

  std::printf("postprocess_generality_test: ok\n");
  return 0;
}
