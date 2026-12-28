#include "msa_draw.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {
std::vector<int> refSlotSources(const std::vector<int>& chosen, const std::vector<uint8_t>& occ,
                                int rows, int chains, uint64_t seed, int pass, bool shuffle) {
  const int S = (int)chosen.size();
  if (chains <= 0 || S == 0) return {};
  std::vector<int> src((size_t)S * (size_t)chains);
  for (int k = 0; k < S; ++k)
    for (int c = 0; c < chains; ++c) src[(size_t)k * (size_t)chains + (size_t)c] = chosen[(size_t)k];
  if (rows <= 1) return src;
  std::vector<uint8_t> picked((size_t)rows, 0);
  for (int r : chosen) picked[(size_t)r] = 1;
  const uint32_t seedBase = lf::msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u;
  for (int c = 0; c < chains; ++c) {
    std::vector<int> donors;
    for (int r = 1; r < rows; ++r)
      if (!picked[(size_t)r] && occ[(size_t)r * (size_t)chains + (size_t)c]) donors.push_back(r);
    if (donors.empty()) continue;
    if (shuffle) {
      uint32_t state = lf::msaMix32(seedBase + (uint32_t)(c + 1) * 0x85ebca6bu);
      const size_t dn = donors.size();
      for (size_t a = 0; a + 1 < dn; ++a) {
        state += 0x9e3779b9u;
        const size_t b = a + (size_t)(((uint64_t)lf::msaMix32(state) * (uint32_t)(dn - a)) >> 32);
        std::swap(donors[a], donors[b]);
      }
    }
    size_t d = 0;
    for (int k = 0; k < S && d < donors.size(); ++k) {
      const int ch = chosen[(size_t)k];
      if (ch != 0 && !occ[(size_t)ch * (size_t)chains + (size_t)c])
        src[(size_t)k * (size_t)chains + (size_t)c] = donors[d++];
    }
  }
  return src;
}
}  // namespace

int main() {
  // 1. msaNativeRows / msaDrawRows("native", ...) with rows == 0 or cutoff <= 0
  // previously computed count = 1, allocated order(0), and swapped order[0] OOB.
  auto empty0 = lf::msaDrawRows("native", 1, 0, 0, 64);
  assert(empty0.empty());
  auto emptyNeg = lf::msaNativeRows(1, 0, -5, 64);
  assert(emptyNeg.empty());
  auto emptyCut = lf::msaNativeRows(1, 0, 10, 0);
  assert(emptyCut.empty());

  // Valid small call still works and stays within [0, rows).
  auto valid = lf::msaNativeRows(42, 0, 5, 3);
  assert(!valid.empty() && valid.size() <= 3);
  for (int r : valid) assert(r >= 0 && r < 5);

  // 2. msaDraw & msaDrawRows must handle non-positive rows or count without throwing.
  assert(lf::msaDraw(1, 0, 10, -5).empty());
  assert(lf::msaDraw(1, 0, -5, 10).empty());
  assert(lf::msaDraw(1, 0, 10, 0).empty());
  assert(lf::msaDraw(1, 0, 0, 10).empty());
  for (const char* mode : {"pass", "once", "slot", "prefix", "native"}) {
    assert(lf::msaDrawRows(mode, 1, 0, 10, -5).empty());
    assert(lf::msaDrawRows(mode, 1, 0, -5, 10).empty());
    assert(lf::msaDrawRows(mode, 1, 0, 10, 0).empty());
    assert(lf::msaDrawRows(mode, 1, 0, 0, 10).empty());
  }

  // 3. mcDropoutApplies & mcDropoutThreshold must avoid float-to-uint32_t UB at boundaries.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (uint64_t seed = 0; seed < 32; ++seed) {
    assert(!lf::mcDropoutApplies(seed, 0.0));
    assert(!lf::mcDropoutApplies(seed, -0.5));
    assert(!lf::mcDropoutApplies(seed, -inf));
    assert(!lf::mcDropoutApplies(seed, nan));
    assert(lf::mcDropoutApplies(seed, 1.0));
    assert(lf::mcDropoutApplies(seed, 1.5));
    assert(lf::mcDropoutApplies(seed, inf));
  }
  assert(lf::mcDropoutThreshold(0.0) == 0u);
  assert(lf::mcDropoutThreshold(-0.25) == 0u);
  assert(lf::mcDropoutThreshold(-inf) == 0u);
  assert(lf::mcDropoutThreshold(nan) == 0u);
  assert(lf::mcDropoutThreshold(0.5) == 0x80000000u);
  assert(lf::mcDropoutThreshold(std::nextafter(1.0, 0.0)) == UINT32_MAX);
  assert(lf::mcDropoutThreshold(1.0) == UINT32_MAX);
  assert(lf::mcDropoutThreshold(2.0) == UINT32_MAX);
  assert(lf::mcDropoutThreshold(inf) == UINT32_MAX);

  // 4. msaChainOccupancy & msaSlotSources must check non-positive dimensions
  // before allocating (size_t)rows * (size_t)chains / (size_t)S * (size_t)chains.
  lf::MsaPoolView pool{};
  std::vector<int> chainOf = {0, 0, 1, 1};
  auto occNegRows = lf::msaChainOccupancy(pool, -1, 4, chainOf, 2);
  assert(occNegRows.empty());
  auto occNegChains = lf::msaChainOccupancy(pool, 4, 4, chainOf, -1);
  assert(occNegChains.empty());

  std::vector<int> chosen = {0};
  std::vector<uint8_t> occ = {1, 1};
  auto srcNegChains = lf::msaSlotSources(chosen, occ, 1, -1, 1, 0, false);
  assert(srcNegChains.empty());
  // Valid rows == 1, chains == 2 must still return chosen replicated per chain.
  auto srcOneRow = lf::msaSlotSources(chosen, occ, 1, 2, 1, 0, false);
  assert(srcOneRow.size() == 2 && srcOneRow[0] == 0 && srcOneRow[1] == 0);

  // Short occ or out-of-range chosen entries must not read/write OOB.
  std::vector<int> badChosen = {-1, 0, 1, 99};
  std::vector<uint8_t> smallOcc = {1, 1, 1, 0};  // only 2 rows x 2 chains
  auto srcShortOcc = lf::msaSlotSources(badChosen, smallOcc, 4, 2, 7, 0, true);
  assert(srcShortOcc.size() == 8 && srcShortOcc[0] == -1 && srcShortOcc[6] == 99);
  auto srcBadChosen = lf::msaSlotSources(badChosen, smallOcc, 2, 2, 7, 0, true);
  assert(srcBadChosen.size() == 8 && srcBadChosen[0] == -1 && srcBadChosen[6] == 99);

  // 5. Bit-exact parity of msaSlotSources partial Fisher-Yates & early-exit across
  // want == 0, 0 < want < dn, want == dn, want > dn, dn == 1, and shuffle = false/true.
  uint64_t rng = 0xfeedfacecafebeefULL;
  auto nextU = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
  for (int rows : {2, 5, 17, 64, 256}) {
    for (int chains : {1, 2, 4}) {
      std::vector<uint8_t> o((size_t)rows * (size_t)chains, 0);
      for (int c = 0; c < chains; ++c) o[(size_t)c] = 1;  // query row occupied
      for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < chains; ++c) {
          // Vary density per chain: chain 0 dense (want==0), chain 1 sparse (dn==1 or <want), others mixed.
          if (c == 0) o[(size_t)r * (size_t)chains + (size_t)c] = 1;
          else if (c == 1) o[(size_t)r * (size_t)chains + (size_t)c] = (r == rows - 1) ? 1 : 0;
          else o[(size_t)r * (size_t)chains + (size_t)c] = (uint8_t)((nextU() % 3) != 0);
        }
      }
      for (int pass = 0; pass < 4; ++pass) {
        const auto ch = lf::msaDrawRows("slot", 123, pass, rows, std::min(rows, 16));
        for (bool shuf : {false, true}) {
          const auto got = lf::msaSlotSources(ch, o, rows, chains, 123, pass, shuf);
          const auto want = refSlotSources(ch, o, rows, chains, 123, pass, shuf);
          assert(got == want);
        }
      }
    }
  }

  std::cout << "msa_draw_bounds_test: OK\n";
  return 0;
}
