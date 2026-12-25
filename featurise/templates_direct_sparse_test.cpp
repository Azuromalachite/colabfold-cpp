// Standalone bit-exact parity test for direct zero-intermediate sparse template emitters:
//   - templates.h: sparseRosettafold3MeanRows, sparseHf3Rows (real & empty slots, serial & parallel)
//   - af3_export.h: addTemplates wiring for rosettafold3, helixfold3, and empty-column fill
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/templates_direct_sparse_test.cpp -o /tmp/templates_direct_sparse_test && /tmp/templates_direct_sparse_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "af3_export.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static bool floatBitEq(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  return ua == ub;
}

static lf::TemplateSlot makeSlot(int T, uint32_t seed, bool withAtoms) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
  lf::TemplateSlot s;
  s.slots = lf::NUM_DENSE;
  s.aatype.resize((size_t)T);
  s.atomMask.assign((size_t)T * lf::NUM_DENSE, 0.0f);
  s.atomPositions.assign((size_t)T * lf::NUM_DENSE * 3, 0.0f);
  for (int t = 0; t < T; ++t) {
    s.aatype[(size_t)t] = (int)(rng() % 31);
    if (withAtoms && ((t + (int)seed) % 3 != 0)) {
      for (int a = 0; a < 5; ++a) {
        s.atomMask[(size_t)t * lf::NUM_DENSE + (size_t)a] = 1.0f;
        for (int d = 0; d < 3; ++d)
          s.atomPositions[((size_t)t * lf::NUM_DENSE + (size_t)a) * 3 + (size_t)d] = dist(rng);
      }
    }
  }
  return s;
}

static std::vector<float> makeMask(int T, int split) {
  std::vector<float> m((size_t)T * (size_t)T, 0.0f);
  for (int i = 0; i < T; ++i)
    for (int j = 0; j < T; ++j)
      m[(size_t)i * (size_t)T + (size_t)j] = ((i < split) == (j < split)) ? 1.0f : 0.0f;
  return m;
}

static void checkRf3Mean(const std::vector<lf::TemplateSlot>& slots,
                         const std::vector<std::vector<float>>& masks,
                         int T, const char* label) {
  const size_t pairs = (size_t)T * (size_t)T;
  std::vector<const lf::TemplateSlot*> pSlots;
  std::vector<const std::vector<float>*> pMasks;
  for (size_t s = 0; s < slots.size(); ++s) {
    pSlots.push_back(&slots[s]);
    pMasks.push_back(&masks[s]);
  }
  std::vector<int> idxFast;
  std::vector<float> valFast;
  int kFast = 1;
  lf::sparseRosettafold3MeanRows(pSlots, pMasks, T, idxFast, valFast, kFast);

  if (T <= 32) {
    std::vector<float> meanF(pairs * 66, 0.0f), row(66);
    for (size_t s = 0; s < slots.size(); ++s) {
      lf::FusedRows rows = lf::rosettafold3Rows(slots[s], masks[s], T);
      for (size_t r = 0; r < pairs; ++r) {
        if (meanF[r * 66 + 64] > 0) continue;
        std::fill(row.begin(), row.end(), 0.0f);
        rows.fill((int)(r / (size_t)T), (int)(r % (size_t)T), row);
        std::copy(row.begin(), row.end(), meanF.begin() + r * 66);
      }
    }
    std::vector<int> idxRef;
    std::vector<float> valRef;
    int kRef = 1;
    lf::sparseRows([&](size_t r, std::vector<float>& d) {
      std::copy(meanF.begin() + r * 66, meanF.begin() + (r + 1) * 66, d.begin());
    }, pairs, 66, idxRef, valRef, kRef);
    check(kRef == kFast, label);
    check(idxRef == idxFast, label);
    check(valRef.size() == valFast.size(), label);
    for (size_t i = 0; i < valRef.size(); ++i)
      check(floatBitEq(valRef[i], valFast[i]), label);
  } else {
    // At parallel threshold (T=513), verify every sampled row across all threads bit-for-bit vs rosettafold3Rows.
    check(kFast >= 1 && kFast <= 3 && idxFast.size() == pairs * (size_t)kFast && valFast.size() == idxFast.size(), label);
    std::vector<lf::FusedRows> refRows;
    for (size_t s = 0; s < slots.size(); ++s) refRows.push_back(lf::rosettafold3Rows(slots[s], masks[s], T));
    std::vector<float> dense(66), tmp(66);
    std::mt19937 rng(12345);
    for (int sample = 0; sample < 2048; ++sample) {
      const int i = (sample < T) ? sample : (int)(rng() % (uint32_t)T);
      const int j = (sample < T) ? ((sample * 73) % T) : (int)(rng() % (uint32_t)T);
      const size_t r = (size_t)i * (size_t)T + (size_t)j;
      std::fill(dense.begin(), dense.end(), 0.0f);
      for (size_t s = 0; s < refRows.size(); ++s) {
        if (dense[64] > 0) continue;
        std::fill(tmp.begin(), tmp.end(), 0.0f);
        refRows[s].fill(i, j, tmp);
        std::copy(tmp.begin(), tmp.end(), dense.begin());
      }
      int pos = 0;
      for (int c = 0; c < 66; ++c) {
        if (dense[(size_t)c] != 0.0f) {
          check(pos < kFast, label);
          check(idxFast[r * (size_t)kFast + (size_t)pos] == c, label);
          check(floatBitEq(valFast[r * (size_t)kFast + (size_t)pos], dense[(size_t)c]), label);
          ++pos;
        }
      }
      for (; pos < kFast; ++pos) {
        check(idxFast[r * (size_t)kFast + (size_t)pos] == -1, label);
        check(floatBitEq(valFast[r * (size_t)kFast + (size_t)pos], 0.0f), label);
      }
    }
  }
}

static void checkHf3(const lf::TemplateSlot* slot, const std::vector<int>& aatype,
                     const std::vector<float>& mask, int T, const char* label) {
  const size_t pairs = (size_t)T * (size_t)T;
  std::vector<int> idxFast;
  std::vector<float> valFast;
  int kFast = 1;
  lf::sparseHf3Rows(slot, aatype, mask, T, idxFast, valFast, kFast);

  if (T <= 32) {
    lf::FusedRows rows = lf::hf3Rows(slot, aatype, mask, T);
    if (!slot) {
      rows.fill = [types = aatype](int i, int j, std::vector<float>& row) {
        if (types[(size_t)j] >= 0 && types[(size_t)j] < 32) row[44 + (size_t)types[(size_t)j]] = 1;
        if (types[(size_t)i] >= 0 && types[(size_t)i] < 32) row[76 + (size_t)types[(size_t)i]] = 1;
      };
    }
    std::vector<int> idxRef;
    std::vector<float> valRef;
    int kRef = 1;
    lf::sparseRows([&](size_t r, std::vector<float>& d) {
      rows.fill((int)(r / (size_t)T), (int)(r % (size_t)T), d);
    }, pairs, 108, idxRef, valRef, kRef);
    check(kRef == kFast, label);
    check(idxRef == idxFast, label);
    check(valRef.size() == valFast.size(), label);
    for (size_t i = 0; i < valRef.size(); ++i)
      check(floatBitEq(valRef[i], valFast[i]), label);
  } else {
    check(kFast >= 1 && kFast <= 8 && idxFast.size() == pairs * (size_t)kFast && valFast.size() == idxFast.size(), label);
    lf::FusedRows rows = lf::hf3Rows(slot, aatype, mask, T);
    if (!slot) {
      rows.fill = [types = aatype](int i, int j, std::vector<float>& row) {
        if (types[(size_t)j] >= 0 && types[(size_t)j] < 32) row[44 + (size_t)types[(size_t)j]] = 1;
        if (types[(size_t)i] >= 0 && types[(size_t)i] < 32) row[76 + (size_t)types[(size_t)i]] = 1;
      };
    }
    std::vector<float> dense(108);
    std::mt19937 rng(54321);
    for (int sample = 0; sample < 2048; ++sample) {
      const int i = (sample < T) ? sample : (int)(rng() % (uint32_t)T);
      const int j = (sample < T) ? ((sample * 97) % T) : (int)(rng() % (uint32_t)T);
      const size_t r = (size_t)i * (size_t)T + (size_t)j;
      std::fill(dense.begin(), dense.end(), 0.0f);
      rows.fill(i, j, dense);
      int pos = 0;
      for (int c = 0; c < 108; ++c) {
        if (dense[(size_t)c] != 0.0f) {
          check(pos < kFast, label);
          check(idxFast[r * (size_t)kFast + (size_t)pos] == c, label);
          check(floatBitEq(valFast[r * (size_t)kFast + (size_t)pos], dense[(size_t)c]), label);
          ++pos;
        }
      }
      for (; pos < kFast; ++pos) {
        check(idxFast[r * (size_t)kFast + (size_t)pos] == -1, label);
        check(floatBitEq(valFast[r * (size_t)kFast + (size_t)pos], 0.0f), label);
      }
    }
  }
}

static void testRf3MeanCases() {
  // 0 slots and 1 slot
  checkRf3Mean({}, {}, 15, "rf3_0slots_odd15");
  checkRf3Mean({makeSlot(15, 10, true)}, {makeMask(15, 7)}, 15, "rf3_1slot_odd15");
  // Empty slots (all zero atomMask)
  checkRf3Mean({makeSlot(17, 20, false), makeSlot(17, 21, false)}, {makeMask(17, 9), makeMask(17, 8)}, 17, "rf3_empty_odd17");
  // T=1 edge case
  checkRf3Mean({makeSlot(1, 30, true), makeSlot(1, 31, true)}, {makeMask(1, 1), makeMask(1, 1)}, 1, "rf3_T1");
  // Subnormal 1e-45f + NaN coordinates + overlapping slots
  {
    std::vector<lf::TemplateSlot> slots{makeSlot(17, 40, true), makeSlot(17, 41, true), makeSlot(17, 42, true)};
    std::vector<std::vector<float>> masks{makeMask(17, 9), makeMask(17, 11), makeMask(17, 5)};
    slots[0].atomMask[1] = 1e-45f;
    masks[0][0] = 1e-45f;
    masks[0][1] = 1e-45f;
    slots[1].atomPositions[0] = std::numeric_limits<float>::quiet_NaN();
    slots[2].atomPositions[3] = std::numeric_limits<float>::infinity();
    checkRf3Mean(slots, masks, 17, "rf3_subnormal_nan_inf_odd17");
  }
  // Parallel path: T=513 -> pairs=263169 >= 262144
  {
    std::vector<lf::TemplateSlot> slots{makeSlot(513, 50, true), makeSlot(513, 51, true), makeSlot(513, 52, true)};
    std::vector<std::vector<float>> masks{makeMask(513, 257), makeMask(513, 300), makeMask(513, 128)};
    slots[0].atomMask[1] = 1e-45f;
    masks[0][0] = 1e-45f;
    checkRf3Mean(slots, masks, 513, "rf3_parallel_513");
  }
}

static void testHf3Cases() {
  static const std::vector<float> none;
  for (int T : {1, 15, 17}) {
    auto slot = makeSlot(T, (uint32_t)(100 + T), true);
    auto mask = makeMask(T, T / 2 + 1);
    if (T == 17) {
      slot.aatype[0] = 20;
      slot.aatype[1] = -1;
      slot.aatype[2] = 32;
      slot.atomMask[1] = 1e-45f;
      mask[0] = 1e-45f;
      slot.atomPositions[0] = std::numeric_limits<float>::quiet_NaN();
    }
    checkHf3(&slot, slot.aatype, mask, T, "hf3_real_odd");
    checkHf3(nullptr, slot.aatype, none, T, "hf3_empty_odd");
  }
  // Empty slot with all out-of-range aatypes -> K == 1
  {
    std::vector<int> badTypes(17, -1);
    checkHf3(nullptr, badTypes, none, 17, "hf3_empty_K1");
  }
  // Parallel path: T=513 -> pairs=263169 >= 262144
  {
    auto slot = makeSlot(513, 200, true);
    auto mask = makeMask(513, 257);
    checkHf3(&slot, slot.aatype, mask, 513, "hf3_parallel_real_513");
    checkHf3(nullptr, slot.aatype, none, 513, "hf3_parallel_empty_513");
    std::vector<int> badTypes(513, 35);
    checkHf3(nullptr, badTypes, none, 513, "hf3_parallel_empty_K1_513");
  }
}

static std::string makeMinimalCif(const std::string& seq) {
  auto three = [](char c) -> const char* {
    switch (c) {
      case 'A': return "ALA"; case 'C': return "CYS"; case 'D': return "ASP"; case 'E': return "GLU";
      case 'F': return "PHE"; case 'G': return "GLY"; case 'H': return "HIS"; case 'I': return "ILE";
      case 'K': return "LYS"; case 'L': return "LEU"; case 'M': return "MET"; case 'N': return "ASN";
      case 'P': return "PRO"; case 'Q': return "GLN"; case 'R': return "ARG"; case 'S': return "SER";
      case 'T': return "THR"; case 'V': return "VAL"; case 'W': return "TRP"; case 'Y': return "TYR";
      default: return "ALA";
    }
  };
  std::string s = "data_tpl\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
                  "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
                  "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
                  "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
                  "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n";
  int id = 1;
  for (size_t i = 0; i < seq.size(); ++i) {
    const double x = (double)i * 3.8;
    const char* rn = three(seq[i]);
    const int sq = (int)i + 1;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "ATOM %d N N . %s A 1 %d ? %.3f 0.000 0.000 1.00 10.00 1\n", id++, rn, sq, x);
    s += buf;
    std::snprintf(buf, sizeof(buf), "ATOM %d CA CA . %s A 1 %d ? %.3f 1.200 0.000 1.00 10.00 1\n", id++, rn, sq, x + 0.5);
    s += buf;
    std::snprintf(buf, sizeof(buf), "ATOM %d C C . %s A 1 %d ? %.3f 1.800 1.100 1.00 10.00 1\n", id++, rn, sq, x + 1.2);
    s += buf;
  }
  return s;
}

static std::string jsonEsc(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c == '\n') o += "\\n";
    else if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else o.push_back((char)c);
  }
  return o;
}

static void testExportAf3Rf3AndHf3() {
  const std::string seq = "ACDEFGHIKLMNPQRSTVWY";
  const std::string cif = makeMinimalCif(seq);
  const auto tmpDir = std::filesystem::temp_directory_path();
  const std::string jobPath = (tmpDir / "lf_tpl_direct_sparse_job.json").string();
  const std::string emptyJobPath = (tmpDir / "lf_tpl_direct_sparse_empty_job.json").string();
  struct Cleanup {
    std::string p1, p2;
    ~Cleanup() { std::remove(p1.c_str()); std::remove(p2.c_str()); }
  } cleanup{jobPath, emptyJobPath};
  {
    std::ofstream f(jobPath, std::ios::binary);
    f << "{\"name\":\"tpl\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[7],\"sequences\":["
      << "{\"protein\":{\"id\":\"A\",\"sequence\":\"" << seq << "\",\"unpairedMsa\":\">q\\n" << seq << "\\n\","
      << "\"templates\":[{\"mmcif\":\"" << jsonEsc(cif) << "\",\"queryIndices\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19],"
      << "\"templateIndices\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]}]}}]}";
  }
  {
    std::ofstream f(emptyJobPath, std::ios::binary);
    f << "{\"name\":\"tpl_empty\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[7],\"sequences\":["
      << "{\"protein\":{\"id\":\"A\",\"sequence\":\"" << seq << "\",\"unpairedMsa\":\">q\\n" << seq << "\\n\",\"templates\":[]}}]}";
  }
  for (const char* fam : {"rosettafold3", "helixfold3"}) {
    for (const std::string& jp : {jobPath, emptyJobPath}) {
      lf::Af3Export r = lf::exportAf3(lf::Args({"out", "--no-weights", std::string("--family=") + fam, "--job=" + jp}));
      check(r.tokens == (int)seq.size() && !r.entries.list.empty(), "exportAf3 non-empty");
      bool sawIdx = false, sawVal = false;
      for (const auto& e : r.entries.list) {
        if (e.name.find("featuresIdx") != std::string::npos) { sawIdx = true; check(e.size() > 0, "featuresIdx non-empty"); }
        if (e.name.find("featuresVal") != std::string::npos) { sawVal = true; check(e.size() > 0, "featuresVal non-empty"); }
      }
      check(sawIdx && sawVal, "exportAf3 saw template sparse features");
    }
  }
}

}  // namespace

int main() {
  testRf3MeanCases();
  testHf3Cases();
  testExportAf3Rf3AndHf3();
  std::printf("templates_direct_sparse_test: OK (%d checks)\n", gChecks);
  return 0;
}
