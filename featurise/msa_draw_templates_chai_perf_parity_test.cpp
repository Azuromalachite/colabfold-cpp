// Standalone bit-exact parity, edge-case, and error-precedence test for:
//   - featurise/msa_draw.h: contiguous-span & AVX2 msaChainOccupancy, single-pass unpackSlotRow, msaSlotSources
//   - featurise/templates.h: firstAtomSiteBlock/hasPolySeqTag whitespace & ';' guards, LUT splitFields,
//     16-lane AVX2 int16 parallel-prefix Smith-Waterman alignPositions (+ int32 fallback >2500),
//     parallel sparseRosettafold3Rows, SoA + AVX2 sparseHf3Rows (incl. NaN/Inf/-0.0f)
//   - featurise/chai_pool.h & featurise/chai_msa.h: AVX2 chaiTokeniseExactBytes, parallel chunked
//     chaiSplitMerged (fast aligned & insertion paths), parallel chaiServerTable (wrapped FASTA),
//     AVX2 countDiffBytesAvx2, overlapped compactMsa, L1 uint8 tileCounts mod-256 wrap
//   - featurise/species_pairing.h: __CUDACC__ guard, RAII pairingParallelFor, resuming AVX2 PSHUFB
//     decodeStdChunkAvx2 (standard + aliased B/J/O/U/Z + mid-sequence insertions), deterministic error precedence.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread featurise/msa_draw_templates_chai_perf_parity_test.cpp -o /tmp/msa_tmpl_chai_test && /tmp/msa_tmpl_chai_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "chai_msa.h"
#include "chai_pool.h"
#include "msa_draw.h"
#include "species_pairing.h"
#include "templates.h"

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
static std::string expectThrows(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::exception& ex) {
    return ex.what();
  }
  std::cerr << "FAIL (expected throw): " << msg << "\n";
  std::exit(1);
}

static void mix(uint64_t& h, uint64_t v) { h ^= v; h *= 1099511628211ULL; }
static void mixS(uint64_t& h, const std::string& s) {
  mix(h, s.size());
  for (unsigned char c : s) mix(h, c);
}
static void mixF(uint64_t& h, float f) {
  uint32_t u = 0;
  if (std::isnan(f)) u = 0x7fc00000u;
  else std::memcpy(&u, &f, 4);
  mix(h, u);
}

// ---- 1. msa_draw.h parity against independent scalar reference ----
static void testMsaDraw(uint64_t& digest) {
  uint64_t rng = 0x123456789abcdef0ULL;
  auto nextU = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };

  // Test across AVX2 tail lengths and both contiguous & interleaved asymId layouts.
  const std::vector<size_t> lens = {1, 7, 8, 15, 16, 17, 31, 32, 33, 129};
  for (int interleaved = 0; interleaved <= 1; ++interleaved) {
    for (size_t spanLen : lens) {
      const int nChains = 4;
      const size_t n = spanLen * (size_t)nChains;
      std::vector<int> asym(n);
      const size_t stride = spanLen >= 3 ? 3 : 1;
      for (size_t k = 0; k < n; ++k) {
        asym[k] = interleaved ? (int)(((k / stride) % (size_t)nChains) + 1) : (int)(k / spanLen + 1);
      }
      std::vector<int> chainOf;
      const int C = lf::msaChainIndex(asym.data(), n, chainOf);
      check(C == nChains, "msaChainIndex count");

      const int rows = 48;
      std::vector<int32_t> packed((size_t)rows * n);
      std::vector<int32_t> codes((size_t)rows * n);
      std::vector<float> del((size_t)rows * n), msk((size_t)rows * n);
      for (int r = 0; r < rows; ++r) {
        const uint32_t activeChains = (r == 0) ? 0xFu : (uint32_t)(nextU() & 0xFu);
        for (size_t k = 0; k < n; ++k) {
          const int c = chainOf[k];
          const bool active = ((activeChains >> c) & 1u) != 0 && ((nextU() % 7) == 0 || k == n - 1);
          const int8_t code = active ? (int8_t)(nextU() % 20) : ((nextU() & 1u) ? (int8_t)21 : (int8_t)31);
          const uint8_t d = (uint8_t)(nextU() & 15u);
          const uint32_t m = (active || (nextU() & 1u)) ? 1u : 0u;
          const uint32_t pbit = (r < 6 && active) ? 1u : 0u;
          const int32_t pv = (int32_t)((uint8_t)code) | ((int32_t)d << 8) | ((int32_t)m << 16) | ((int32_t)pbit << 17);
          packed[(size_t)r * n + k] = pv;
          codes[(size_t)r * n + k] = (int)code;
          del[(size_t)r * n + k] = (float)d;
          msk[(size_t)r * n + k] = (float)m;
        }
      }

      // Independent reference occupancy.
      std::vector<uint8_t> refOcc((size_t)rows * (size_t)C, 0);
      for (int r = 0; r < rows; ++r) {
        for (size_t k = 0; k < n; ++k) {
          if (msk[(size_t)r * n + k] > 0.f && codes[(size_t)r * n + k] != 21 && codes[(size_t)r * n + k] != 31)
            refOcc[(size_t)r * (size_t)C + (size_t)chainOf[k]] = 1;
        }
      }

      lf::MsaPoolView pView; pView.packed = packed.data();
      lf::MsaPoolView uView; uView.codes = codes.data(); uView.deletion = del.data(); uView.mask = msk.data();
      const auto occP = lf::msaChainOccupancy(pView, rows, n, chainOf, C);
      const auto occU = lf::msaChainOccupancy(uView, rows, n, chainOf, C);
      check(occP == refOcc && occU == refOcc, "msaChainOccupancy packed & unpacked parity");

      const std::vector<int> chosen = lf::msaDrawRows("slot", 42, 3, rows, 16);
      for (int shuf = 0; shuf <= 1; ++shuf) {
        const auto src = lf::msaSlotSources(chosen, occP, rows, C, 42, 3, shuf != 0);
        std::vector<int> outC(n), refC(n), tc(n), outP(n), refP(n);
        std::vector<float> outD(n), refD(n), td(n), outM(n), refM(n), tm(n);
        for (size_t s = 0; s < chosen.size(); ++s) {
          const int row = chosen[s];
          const int* sr = src.data() + s * (size_t)C;
          // Packed with paired
          lf::unpackSlotRow(pView, row, sr, chainOf, C, n, outC.data(), outD.data(), outM.data(),
                            tc.data(), td.data(), tm.data(), outP.data());
          for (size_t k = 0; k < n; ++k) {
            const int rr = sr[chainOf[k]];
            const int32_t pv = packed[(size_t)rr * n + k];
            refC[k] = (int8_t)(pv & 0xff);
            refD[k] = (float)((pv >> 8) & 0xff);
            refM[k] = (float)((pv >> 16) & 1);
            refP[k] = (rr == row) ? ((pv >> 17) & 1) : 0;
          }
          check(outC == refC && outD == refD && outM == refM && outP == refP, "unpackSlotRow packed parity");

          // Unpacked with paired
          lf::unpackSlotRow(uView, row, sr, chainOf, C, n, outC.data(), outD.data(), outM.data(),
                            tc.data(), td.data(), tm.data(), outP.data());
          std::fill(refP.begin(), refP.end(), 0);
          check(outC == refC && outD == refD && outM == refM && outP == refP, "unpackSlotRow unpacked parity");
          for (size_t k = 0; k < n; ++k) mix(digest, (uint64_t)(uint32_t)outC[k] ^ ((uint64_t)outP[k] << 8));
        }
      }
    }
  }
}

// ---- 2. templates.h parity (SW 16-lane AVX2 + int32 fallback + CIF + RF3/HF3 sparse) ----
static std::vector<std::pair<int, int>> refAlignPositions(const std::string& a, const std::string& b) {
  const int n = (int)a.size(), m = (int)b.size();
  if (n == 0 || m == 0) return {};
  std::vector<int> prevS((size_t)m + 1, 0), curS((size_t)m + 1, 0);
  std::vector<int> prevU((size_t)m + 1, 0), curU((size_t)m + 1, 0);
  std::vector<uint8_t> tb((size_t)n * (size_t)m, 0);
  int bestS = 0, bestI = 0, bestJ = 0;
  for (int i = 1; i <= n; ++i) {
    int leftS = 0, leftG = 0;
    for (int j = 1; j <= m; ++j) {
      const int uO = prevS[j] - 12, uE = prevU[j] - 1;
      const int u = uO >= uE ? uO : uE;
      curU[j] = u;
      const int lO = leftS - 12, lE = leftG - 1;
      const int l = lO >= lE ? lO : lE;
      const int d = prevS[j - 1] + lf::blosum62(a[i - 1], b[j - 1]);
      int s = d > 0 ? d : 0;
      if (u > s) s = u;
      if (l > s) s = l;
      uint8_t dir = 0;
      if (s > 0) dir = (s == d) ? 1 : ((s == u) ? 2 : 3);
      tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] =
          (uint8_t)(dir | (u == uO ? 4u : 0u) | (l == lO ? 8u : 0u));
      curS[j] = s;
      if (s > bestS) { bestS = s; bestI = i; bestJ = j; }
      leftS = s; leftG = l;
    }
    std::swap(prevS, curS);
    std::swap(prevU, curU);
  }
  std::vector<std::pair<int, int>> pairs;
  int i = bestI, j = bestJ;
  while (i > 0 && j > 0) {
    const uint8_t c = tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)];
    const uint8_t dir = c & 3u;
    if (dir == 0) break;
    if (dir == 1) { pairs.push_back({i - 1, j - 1}); --i; --j; }
    else if (dir == 2) { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 4u)) --i; --i; }
    else { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 8u)) --j; --j; }
  }
  std::reverse(pairs.begin(), pairs.end());
  return pairs;
}

static void testTemplates(uint64_t& digest) {
  // 2a. CIF block scoping with leading \v/\f, ';' text field containing fake data_/poly_seq, comments, quotes.
  const std::string cifTxt =
      "data_first\n"
      "_comment.text\n"
      ";\n"
      "data_fake_inside_semicolon\n"
      "_entity_poly_seq.mon_id ALA\n"
      ";\n"
      "loop_\n"
      "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
      "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
      "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
      "ATOM 1 N N . ALA A 1 1 1 ? 0.0 0.0 0.0 1.0\n"
      "ATOM 2 C CA . ALA A 1 1 1 ? 1.45 0.0 0.0 1.0\n"
      "ATOM 3 C C . ALA A 1 1 1 ? 2.40 1.2 0.0 1.0\n"
      "ATOM 4 C CB . ALA A 1 1 1 ? 1.45 -1.5 0.0 1.0\n"
      "ATOM 5 N N . ARG A 1 2 2 ? 3.80 1.2 0.0 1.0\n"
      "ATOM 6 C CA . ARG A 1 2 2 ? 5.25 1.2 0.0 1.0\n"
      "ATOM 7 C C . ARG A 1 2 2 ? 6.20 2.4 0.0 1.0\n"
      "\vdata_second\n"
      "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n1 1 GLY\n";
  const std::string wantChain = "A";
  const auto st = lf::residuesFromCif(cifTxt, &wantChain);
  check(st.residues.size() == 2 && st.sequence == "AR" && st.counted == 2,
        "residuesFromCif scoping across \\vdata_second and ';' text field");
  mixS(digest, st.sequence);
  mix(digest, (uint64_t)st.counted);

  // 2b. alignPositions exact parity across AVX2 int16 boundary sizes + ties + unknown chars + int32 fallback (>2500).
  const char* AA = "ACDEFGHIKLMNPQRSTVWY";
  uint64_t rng = 0xdeadbeefcafebabeULL;
  auto nextU = [&]() { rng = rng * 6364136223846793005ULL + 1ULL; return rng; };
  const std::vector<std::pair<int, int>> shapes = {
      {0, 10}, {1, 1}, {15, 16}, {16, 16}, {17, 31}, {32, 33}, {47, 65}, {128, 130}, {210, 195}};
  for (const auto& [n, m] : shapes) {
    std::string a((size_t)n, 'A'), b((size_t)m, 'A');
    for (int i = 0; i < n; ++i) a[i] = (i % 19 == 0) ? 'X' : AA[nextU() % 20];
    for (int j = 0; j < m; ++j) b[j] = (j < n && (nextU() % 3) != 0) ? a[j] : AA[nextU() % 20];
    // Inject an internal deletion to force multi-cell affine gap extension across 16-lane boundaries.
    if (m > 40) b.erase(12, 19);
    const auto got = lf::alignPositions(a, b);
    const auto exp = refAlignPositions(a, b);
    check(got == exp, "alignPositions AVX2 i16 vs scalar oracle");
    mix(digest, got.size());
    for (const auto& [p, q] : got) mix(digest, ((uint64_t)p << 16) ^ (uint64_t)q);
  }
  // Int32 fallback check (min(n,m) == 2501).
  {
    const std::string bigA(2501, 'W');
    const std::string bigB = std::string(10, 'A') + std::string(2491, 'W');
    const auto got = lf::alignPositions(bigA, bigB);
    check(got.size() == 2491 && got.front().second == 10 && got.back().second == 2500,
          "alignPositions int32 fallback (>2500)");
    mix(digest, got.size());
  }

  // 2c. sparseRosettafold3Rows & sparseHf3Rows exact parity (small, parallel >=262144, nullptr, NaN/-0.0f).
  auto runSparseCheck = [&](int tokens, bool injectNonFinite) {
    lf::TemplateSlot slot;
    slot.aatype.resize((size_t)tokens);
    slot.atomPositions.assign((size_t)tokens * lf::NUM_DENSE * 3, 0.0f);
    slot.atomMask.assign((size_t)tokens * lf::NUM_DENSE, 0.0f);
    std::vector<int> qaa((size_t)tokens);
    std::vector<float> asym((size_t)tokens * (size_t)tokens, 0.0f);
    for (int i = 0; i < tokens; ++i) {
      qaa[i] = i % 22;
      slot.aatype[i] = i % 22;
      const bool present = (i % 5 != 0);
      if (present) {
        // N(0), CA(1), C(2), CB(4)
        const float bx = (float)i * 3.8f, by = std::sin((float)i * 0.3f) * 4.0f, bz = std::cos((float)i * 0.2f) * 3.0f;
        const int slots4[4] = {0, 1, 2, 4};
        const float dx[4] = {-1.2f, 0.0f, 1.3f, 0.2f};
        const float dy[4] = {0.3f, 0.0f, 0.8f, -1.4f};
        const float dz[4] = {0.1f, 0.0f, -0.4f, 0.5f};
        for (int s = 0; s < 4; ++s) {
          const size_t base = ((size_t)i * lf::NUM_DENSE + (size_t)slots4[s]) * 3;
          slot.atomPositions[base + 0] = bx + dx[s];
          slot.atomPositions[base + 1] = by + dy[s];
          slot.atomPositions[base + 2] = bz + dz[s];
          slot.atomMask[(size_t)i * lf::NUM_DENSE + (size_t)slots4[s]] = 1.0f;
        }
      }
      for (int j = 0; j < tokens; ++j) {
        asym[(size_t)i * (size_t)tokens + (size_t)j] = ((i / 32) == (j / 32)) ? 1.0f : 0.0f;
      }
    }
    if (injectNonFinite && tokens >= 4) {
      slot.atomPositions[((size_t)2 * lf::NUM_DENSE + 1) * 3 + 0] = std::numeric_limits<float>::quiet_NaN();
      slot.atomPositions[((size_t)3 * lf::NUM_DENSE + 4) * 3 + 1] = -0.0f;
    }

    // RF3 sparse vs dense reference (on small size to keep quiet-fan runtime crisp).
    std::vector<int> rIdx; std::vector<float> rVal; int rK = 0;
    lf::sparseRosettafold3Rows(slot, asym, tokens, rIdx, rVal, rK);
    if (tokens <= 64) {
      const auto denseRf3 = lf::rosettafold3Rows(slot, asym, tokens);
      std::vector<int> eIdx; std::vector<float> eVal; int eK = 0;
      lf::sparseRows([&](size_t r, std::vector<float>& d) { denseRf3.fill((int)(r / (size_t)tokens), (int)(r % (size_t)tokens), d); },
                     (size_t)tokens * (size_t)tokens, 66, eIdx, eVal, eK);
      check(rK == eK && rIdx == eIdx && rVal.size() == eVal.size(), "sparseRosettafold3Rows shape/idx parity");
      for (size_t k = 0; k < rVal.size(); ++k) {
        const bool ok = (std::isnan(rVal[k]) && std::isnan(eVal[k])) || (rVal[k] == eVal[k]);
        check(ok, "sparseRosettafold3Rows float parity");
      }
    }
    mix(digest, (uint64_t)rK);
    for (size_t k = 0; k < rIdx.size(); k += (tokens > 64 ? 97 : 1)) {
      mix(digest, (uint64_t)(uint32_t)rIdx[k]);
      mixF(digest, rVal[k]);
    }

    // HF3 sparse vs dense reference.
    std::vector<int> hIdx; std::vector<float> hVal; int hK = 0;
    lf::sparseHf3Rows(&slot, qaa, asym, tokens, hIdx, hVal, hK);
    if (tokens <= 64) {
      const auto denseHf3 = lf::hf3Rows(&slot, qaa, asym, tokens);
      std::vector<int> eIdx; std::vector<float> eVal; int eK = 0;
      lf::sparseRows([&](size_t r, std::vector<float>& d) { denseHf3.fill((int)(r / (size_t)tokens), (int)(r % (size_t)tokens), d); },
                     (size_t)tokens * (size_t)tokens, 108, eIdx, eVal, eK);
      check(hK == eK && hIdx == eIdx && hVal.size() == eVal.size(), "sparseHf3Rows shape/idx parity");
      for (size_t k = 0; k < hVal.size(); ++k) {
        const bool ok = (std::isnan(hVal[k]) && std::isnan(eVal[k])) || (hVal[k] == eVal[k]);
        check(ok, "sparseHf3Rows float parity");
      }
    }
    mix(digest, (uint64_t)hK);
    for (size_t k = 0; k < hIdx.size(); k += (tokens > 64 ? 97 : 1)) {
      mix(digest, (uint64_t)(uint32_t)hIdx[k]);
      mixF(digest, hVal[k]);
    }
  };
  runSparseCheck(37, false);
  runSparseCheck(25, true);
  runSparseCheck(520, false);  // exercises parallel >= 262144 path & AVX2 8-wide rows
}

// ---- 3. chai_pool.h & chai_msa.h parity ----
static void testChaiPoolAndMsa(uint64_t& digest) {
  // 3a. chaiTokeniseExactBytes across AVX2 and scalar boundaries + >255 insertions.
  {
    const std::string row = "ACDEFGHIKLMNPQRSTVWYBXZ-JOU" + std::string(32, 'A') + std::string(270, 'a') + "MK-";
    const size_t W = 70;
    std::vector<uint8_t> tok(W), del(W), refTok(W, (uint8_t)lf::MSA_GAP), refDel(W, 0);
    lf::chai_detail::chaiTokeniseExactBytes(row, W, tok.data(), del.data());
    const auto& lut = lf::chai_detail::chaiAaLut();
    size_t out = 0; int low = 0;
    for (unsigned char ch : row) {
      int8_t c = lut[ch];
      if (c >= 0) {
        if (out >= W) break;
        refTok[out] = (uint8_t)c;
        refDel[out] = (uint8_t)(low > 255 ? 255 : low);
        ++out; low = 0;
      } else if (ch >= 'a' && ch <= 'z') ++low;
    }
    check(tok == refTok && del == refDel, "chaiTokeniseExactBytes AVX2 vs scalar");
    for (size_t i = 0; i < W; ++i) mix(digest, ((uint64_t)tok[i] << 8) | del[i]);
  }

  // 3b. chaiSplitMerged small & large (>=262 KB parallel chunked) + CRLF + fast aligned + insertion slow path.
  auto makeMerged = [](int nRows, bool crlf) {
    std::string out;
    const char* nl = crlf ? "\r\n" : "\n";
    out.reserve((size_t)nRows * 160);
    out += ">101:query\t102:query"; out += nl;
    out += std::string(40, 'A') + std::string(40, 'C'); out += nl;
    for (int r = 1; r < nRows; ++r) {
      out += ">101:UniRef100_A" + std::to_string(r) + "\t102:UniRef100_B" + std::to_string(r); out += nl;
      if (r % 5 == 0) {
        // Insertion path
        out += std::string(20, 'G') + "abc" + std::string(20, 'D') + std::string(40, '-');
      } else if (r % 5 == 1) {
        // Chain 0 all gaps, chain 1 aligned
        out += std::string(40, '-') + std::string(40, 'K');
      } else {
        // Both chains pure aligned (hits AVX2 isAllAlignedAvx2)
        out += std::string(40, (char)('A' + (r % 20))) + std::string(40, (char)('A' + ((r + 7) % 20)));
      }
      out += nl;
    }
    return out;
  };
  for (int big = 0; big <= 1; ++big) {
    const std::string merged = makeMerged(big ? 2800 : 30, big == 0);
    const auto splitFalse = lf::chaiSplitMerged(merged, {40, 40}, {101, 102}, false);
    const auto splitTrue = lf::chaiSplitMerged(merged, {40, 40}, {101, 102}, true);
    check(splitFalse.size() == 2 && splitTrue.size() == 2, "chaiSplitMerged chain count");
    mixS(digest, splitFalse[0]);
    mixS(digest, splitFalse[1]);
    mixS(digest, splitTrue[0]);
    mixS(digest, splitTrue[1]);

    // 3c. chaiServerTable small & large (>=128 KB parallel) including wrapped FASTA records.
    std::string wrappedUnp = ">query\n" + std::string(40, 'A') + "\n";
    for (int r = 1; r < (big ? 2200 : 25); ++r) {
      wrappedUnp += (r % 2 == 0 ? ">UniRef90_U" : ">BFD_U") + std::to_string(r) + "\n";
      wrappedUnp += std::string(20, (char)('A' + (r % 20))) + "\n" + std::string(20, 'V') + "\n";
    }
    const auto tblBoth = lf::chaiServerTable(splitFalse[0], wrappedUnp);
    const auto tblP = lf::chaiServerTable(splitFalse[0], "");
    const auto tblU = lf::chaiServerTable("", wrappedUnp);
    check(!tblBoth.empty() && !tblP.empty() && !tblU.empty(), "chaiServerTable non-empty");
    mix(digest, tblBoth.size());
    mix(digest, tblP.size());
    mix(digest, tblU.size());
    for (size_t i = 0; i < tblBoth.size(); i += (big ? 19 : 1)) {
      mixS(digest, tblBoth[i].seq);
      mixS(digest, tblBoth[i].source);
      mixS(digest, tblBoth[i].key);
    }
  }

  // 3d. applyChaiMsa with width=70 and >3800 unique rows (exercises uint8 tileCounts mod-256 wrap
  //     in parallel >=262144 path + overlapped compactMsa in chaiJoinIntoBatch!).
  {
    const int W = 70;
    const int nRows = 3900;
    std::string a3m;
    a3m.reserve((size_t)nRows * 96);
    a3m += ">q\n" + std::string((size_t)W, 'A') + "\n";
    for (int r = 1; r <= nRows; ++r) {
      std::string s((size_t)W, 'A');
      s[(size_t)(W - 3)] = (char)('A' + (r / 400) % 20);
      s[(size_t)(W - 2)] = (char)('A' + (r / 20) % 20);
      s[(size_t)(W - 1)] = (char)('A' + (r % 20));
      if (r % 37 == 0) s.insert(5, "xyz");
      a3m += ">UniRef100_r" + std::to_string(r) + "\n" + s + "\n";
    }
    lf::Batch b;
    b.tokens = W;
    b.asymId.assign((size_t)W, 1);
    b.residueIndex.resize((size_t)W);
    for (int k = 0; k < W; ++k) b.residueIndex[(size_t)k] = k + 1;
    b.isLigand.assign((size_t)W, 0);
    b.seqMask.assign((size_t)W, 1.0f);
    b.profile.assign((size_t)W * lf::RESTYPES, 0.0f);
    b.deletionMean.assign((size_t)W, 0.0f);
    lf::ChaiChain ch{std::string((size_t)W, 'A'), "protein"};
    const auto tbl = lf::chaiA3mTable(a3m, "uniref90");
    const bool ok = lf::applyChaiMsa(b, {ch}, {tbl}, false);
    check(ok && b.sequences > 256, "applyChaiMsa >256 rows");
    mix(digest, (uint64_t)b.sequences);
    for (size_t i = 0; i < b.profile.size(); ++i) mixF(digest, b.profile[i]);
    for (size_t i = 0; i < b.deletionMean.size(); ++i) mixF(digest, b.deletionMean[i]);
  }
}

// ---- 4. species_pairing.h parity + error precedence + RAII thread safety ----
static void testSpeciesPairing(uint64_t& digest) {
  auto makeA3m = [](int nRows, int width, int chainId) {
    std::string s;
    s.reserve((size_t)nRows * (size_t)(width + 40));
    const char qCh = (chainId == 0) ? 'A' : 'C';
    s += ">query_" + std::to_string(chainId) + "\n" + std::string((size_t)width, qCh) + "\n";
    for (int r = 1; r < nRows; ++r) {
      const int sp = (r % 40) + 1;
      s += ">UniRef100_P" + std::to_string(r) + " TaxID=" + std::to_string(1000 + sp) +
           " RepID=PROT_SP" + std::to_string(sp) + "\n";
      std::string row((size_t)width, 'A');
      row[(size_t)(r % width)] = (char)('C' + (r % 15));
      row[(size_t)((r * 3) % width)] = (r % 7 == 0) ? '-' : (char)('D' + (r % 12));
      if (r % 11 == 0) row[5] = "BJOUZ"[r % 5];  // alias char forces scalar fallback
      if (r % 13 == 0) row.insert(35, "ab.c");   // mid-sequence insertion resumes AVX2 after
      s += row + "\n";
    }
    return s;
  };

  // Both small (serial) and large (>=262 KB parallel) across species and taxid modes.
  for (int big = 0; big <= 1; ++big) {
    const int nRows = big ? 2200 : 60;
    const int w = 72;
    const std::vector<std::string> a3ms = {makeA3m(nRows, w, 0), makeA3m(nRows, w, 1)};
    for (const char* by : {"species", "taxid"}) {
      const auto p = lf::pairing::pairBySpecies(a3ms, by);
      check(p.paired.size() == 2 && p.unpaired.size() == 2 && p.pairs > 0, "pairBySpecies output");
      mix(digest, (uint64_t)p.pairs);
      mixS(digest, p.paired[0]);
      mixS(digest, p.paired[1]);
      mixS(digest, p.unpaired[0]);
      mixS(digest, p.unpaired[1]);
    }
  }

  // Deterministic chain-0-first error precedence in parallel mode (>=262 KB total input!).
  {
    std::string bad0 = makeA3m(2000, 72, 0) + ">bad0\n" + std::string(10, 'A') + "\n";
    std::string bad1 = makeA3m(2000, 72, 1) + ">bad1\n" + std::string(71, 'A') + "?\n";
    const std::string err = expectThrows([&]() { (void)lf::pairing::pairBySpecies({bad0, bad1}, "species"); },
                                         "parallel chain-0 error precedence");
    check(err.find("alignment 1:") != std::string::npos, "chain 0 error must win over chain 1");
    mixS(digest, err);
  }
  {
    std::string ok0 = makeA3m(2000, 72, 0);
    std::string bad1 = makeA3m(2000, 72, 1) + ">bad1\n" + std::string(71, 'A') + "?\n";
    const std::string err = expectThrows([&]() { (void)lf::pairing::pairBySpecies({ok0, bad1}, "species"); },
                                         "invalid column char error");
    check(err.find("holds '?'") != std::string::npos, "exact invalid-char error text");
    mixS(digest, err);
  }
}

int main() {
  uint64_t digest = 14695981039346656037ULL;
  testMsaDraw(digest);
  testTemplates(digest);
  testChaiPoolAndMsa(digest);
  testSpeciesPairing(digest);
  std::printf("PASS msa_draw_templates_chai_perf_parity_test DIGEST=%016llx\n", (unsigned long long)digest);
  return 0;
}
