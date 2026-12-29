// Standalone SHA-256 byte-exact parity, edge-case, negative-refusal, and paired ABBA benchmark
// suite for featurise/af3_export.h (lf::exportAf3).
//
// Compile & run (default < 2 s; pass --bench for warm-median timings, --hashes for SHA-256 manifest):
//   g++ -std=c++17 -O2 -ffp-contract=off -pthread -Wall -Wextra -I. -Ifeaturise featurise/af3_export_perf_parity_test.cpp -o af3_export_perf_parity_test && ./af3_export_perf_parity_test
#ifndef LF_PHYS_GUIDE
#define LF_PHYS_GUIDE 1
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif
#include <vector>

#include "af3_export.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

int gChecks = 0;

void check(bool ok, const std::string& msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

template <class Fn>
void expectThrowsContaining(Fn&& fn, const std::string& label, const std::string& needle) {
  ++gChecks;
  bool threw = false;
  std::string got;
  try {
    fn();
  } catch (const std::exception& e) {
    threw = true;
    got = e.what();
  }
  if (!threw || (!needle.empty() && got.find(needle) == std::string::npos)) {
    std::fprintf(stderr, "FAIL (%s): expected exception containing '%s', got %s\n",
                 label.c_str(), needle.c_str(), threw ? ("'" + got + "'").c_str() : "no throw");
    std::exit(1);
  }
}

// Self-contained FIPS 180-4 SHA-256 for zero-dependency byte-exact verification.
struct Sha256 {
  uint32_t s[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  uint8_t buf[64]{};
  uint64_t bytes = 0;

  static uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

  void block(const uint8_t b[64]) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfc,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffa,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
             ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s[0], bb = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    s[0] += a; s[1] += bb; s[2] += c; s[3] += d;
    s[4] += e; s[5] += f; s[6] += g; s[7] += h;
  }

  void update(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t idx = (size_t)(bytes & 63u);
    bytes += len;
    if (idx > 0) {
      const size_t take = std::min<size_t>(64u - idx, len);
      std::memcpy(buf + idx, p, take);
      p += take; len -= take; idx += take;
      if (idx == 64u) { block(buf); idx = 0; }
    }
    while (len >= 64u) { block(p); p += 64u; len -= 64u; }
    if (len > 0) std::memcpy(buf, p, len);
  }

  void updateTag(const std::string& str) noexcept {
    const uint64_t n = (uint64_t)str.size();
    update(&n, sizeof(n));
    if (n) update(str.data(), (size_t)n);
  }

  std::string hex() noexcept {
    uint8_t pad[72]{};
    pad[0] = 0x80u;
    const size_t idx = (size_t)(bytes & 63u);
    const size_t padLen = (idx < 56u) ? (56u - idx) : (120u - idx);
    const uint64_t bits = bytes * 8u;
    update(pad, padLen);
    uint8_t lenBe[8];
    for (int i = 0; i < 8; ++i) lenBe[i] = (uint8_t)(bits >> ((7 - i) * 8));
    update(lenBe, 8);
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", s[i]);
    return std::string(out, 64);
  }
};

std::string sha256Export(const lf::Af3Export& x, const std::string& workPrefix = {}) {
  Sha256 h;
  const uint64_t nEnt = (uint64_t)x.entries.list.size();
  h.update(&nEnt, sizeof(nEnt));
  static const uint32_t kZeroPage[1024]{};
  for (const auto& e : x.entries.list) {
    h.update(&e.kind, 1);
    h.updateTag(e.name);
    if (e.kind == 'm') {
      h.updateTag(e.value);
    } else {
      const uint64_t sz = (uint64_t)e.size();
      h.update(&sz, sizeof(sz));
      if (sz > 0) {
        if (!e.isZero()) {
          h.update(e.data(), (size_t)sz * 4u);
        } else {
          size_t rem = (size_t)sz;
          while (rem > 0) {
            const size_t take = std::min<size_t>(rem, 1024u);
            h.update(kZeroPage, take * 4u);
            rem -= take;
          }
        }
      }
    }
  }
  h.updateTag(x.pdb);
  h.updateTag(x.components);
  const uint64_t nChains = (uint64_t)x.chainIds.size();
  h.update(&nChains, sizeof(nChains));
  for (const auto& c : x.chainIds) h.updateTag(c);
  const uint64_t nSaid = (uint64_t)x.said.size();
  h.update(&nSaid, sizeof(nSaid));
  for (std::string s : x.said) {
    if (!workPrefix.empty()) {
      for (size_t pos = 0; (pos = s.find(workPrefix, pos)) != std::string::npos;) {
        s.replace(pos, workPrefix.size(), "<WORK>");
        pos += 6;
      }
    }
    h.updateTag(s);
  }
  const int32_t tok = x.tokens;
  h.update(&tok, sizeof(tok));
  return h.hex();
}

std::string jsonEscape(const std::string& in) {
  std::string out = "\"";
  out.reserve(in.size() + 16);
  for (unsigned char c : in) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out.push_back((char)c);
  }
  out.push_back('"');
  return out;
}

std::string makeSeq(int len, uint32_t seed, const char* alphabet = "ACDEFGHIKLMNPQRSTVWY") {
  std::mt19937 rng(seed);
  const size_t n = std::strlen(alphabet);
  std::string s((size_t)len, 'A');
  for (int i = 0; i < len; ++i) s[(size_t)i] = alphabet[rng() % n];
  return s;
}

std::string makeA3m(const std::string& q, int rows, uint32_t seed, bool withSpecies = true) {
  std::mt19937 rng(seed);
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY-";
  std::string a;
  a.reserve((size_t)rows * (q.size() + 36));
  a += ">query\n" + q + "\n";
  for (int r = 1; r < rows; ++r) {
    if (withSpecies)
      a += ">tr|A0A" + std::to_string(1000 + r) + "|HIT_" + std::to_string(r) +
           " OS=Spec" + std::to_string(r % 64) + " OX=" + std::to_string(100 + (r % 64)) + "\n";
    else
      a += ">hit_" + std::to_string(r) + "\n";
    std::string row = q;
    for (size_t c = 0; c < row.size(); ++c) {
      if ((rng() % 11u) == 0u) row[c] = aa[rng() % aa.size()];
    }
    if ((r % 9) == 0 && row.size() > 10) row.insert(5, "ac");
    a += row + "\n";
  }
  return a;
}

std::string makeSynthCif(const std::string& seq, const char* asymId, float xShift) {
  static const char* AA3[20] = {
      "ALA","CYS","ASP","GLU","PHE","GLY","HIS","ILE","LYS","LEU",
      "MET","ASN","PRO","GLN","ARG","SER","THR","VAL","TRP","TYR"
  };
  static const std::string AA1 = "ACDEFGHIKLMNPQRSTVWY";
  std::string s = "data_tmpl\n_entry.id TMPL\n_pdbx_audit_revision_history.revision_date 2020-01-01\n"
                  "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n";
  for (size_t i = 0; i < seq.size(); ++i) {
    size_t idx = AA1.find(seq[i]);
    if (idx == std::string::npos) idx = 0;
    s += "1 " + std::to_string(i + 1) + " " + AA3[idx] + "\n";
  }
  s += "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
       "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
       "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
       "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int aid = 1;
  for (size_t i = 0; i < seq.size(); ++i) {
    size_t idx = AA1.find(seq[i]);
    if (idx == std::string::npos) idx = 0;
    const char* res = AA3[idx];
    const float x = xShift + (float)i * 3.8f;
    const float y = std::sin((float)i * 0.4f) * 2.0f;
    const float z = std::cos((float)i * 0.4f) * 2.0f;
    auto addAtom = [&](const char* sym, const char* nm, float dx, float dy, float dz) {
      char buf[180];
      std::snprintf(buf, sizeof(buf), "ATOM %d %s %s %s %s 1 %zu %.3f %.3f %.3f %zu %s 1\n",
                    aid++, sym, nm, res, asymId, i + 1, x + dx, y + dy, z + dz, i + 1, asymId);
      s += buf;
    };
    addAtom("N", "N", -1.2f, 0.4f, 0.0f);
    addAtom("C", "CA", 0.0f, 0.0f, 0.0f);
    addAtom("C", "C", 1.3f, 0.3f, 0.0f);
    addAtom("O", "O", 1.8f, 1.3f, 0.2f);
    if (idx != 5) addAtom("C", "CB", 0.1f, -1.2f, 0.6f);
  }
  return s;
}

std::string userCcdDefs() {
  return
      "data_LG1\n"
      "_chem_comp.id LG1\n_chem_comp.name 'TEST LIGAND 1'\n_chem_comp.type NON-POLYMER\n"
      "_chem_comp.formula 'C10 H14 N O2'\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "LG1 C1 C 0 N 0.000 0.000 0.000\nLG1 C2 C 0 N 1.340 0.000 0.000\n"
      "LG1 C3 C 0 N -0.700 1.200 0.000\nLG1 N1 N 0 N -0.700 -1.200 0.000\n"
      "LG1 C4 C 0 N 2.040 1.200 0.000\nLG1 O1 O 0 N 2.040 -1.200 0.000\n"
      "LG1 C5 C 0 N 3.540 1.200 0.100\nLG1 C6 C 0 N 4.100 2.500 -0.400\n"
      "LG1 O2 O 0 N 4.000 0.100 -0.600\nLG1 C7 C 0 N 3.900 1.100 1.580\n"
      "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n_chem_comp_bond.pdbx_stereo_config\n"
      "LG1 C1 C2 DOUB N E\nLG1 C1 C3 SING N N\nLG1 C1 N1 SING N N\n"
      "LG1 C2 C4 SING N N\nLG1 C2 O1 SING N N\nLG1 C4 C5 SING N N\n"
      "LG1 C5 C6 SING N N\nLG1 C5 O2 SING N N\nLG1 C5 C7 SING N N\n#\n"
      "data_LG2\n"
      "_chem_comp.id LG2\n_chem_comp.name 'TEST LIGAND 2'\n_chem_comp.type NON-POLYMER\n"
      "_chem_comp.formula 'C8 H10 O2'\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "LG2 C1 C 0 N 0.000 0.000 0.000\nLG2 C2 C 0 N 1.350 0.000 0.000\n"
      "LG2 C3 C 0 N -0.750 1.180 0.000\nLG2 C4 C 0 N -0.750 -1.180 0.000\n"
      "LG2 C5 C 0 N 2.080 1.190 0.000\nLG2 O1 O 0 N 2.080 -1.190 0.000\n"
      "LG2 C6 C 0 N 3.550 1.190 0.250\nLG2 O2 O 0 N 4.100 2.400 -0.100\n"
      "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n_chem_comp_bond.pdbx_stereo_config\n"
      "LG2 C1 C2 DOUB N Z\nLG2 C1 C3 SING N N\nLG2 C1 C4 SING N N\n"
      "LG2 C2 C5 SING N N\nLG2 C2 O1 SING N N\nLG2 C5 C6 SING N N\nLG2 C6 O2 SING N N\n#\n"
      "data_SEP\n"
      "_chem_comp.id SEP\n_chem_comp.name PHOSPHOSERINE\n_chem_comp.type 'L-PEPTIDE LINKING'\n"
      "_chem_comp.mon_nstd_parent_comp_id SER\n_chem_comp.one_letter_code S\n"
      "loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
      "_chem_comp_atom.charge\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "SEP N N 0 N -1.458 0.000 0.000\nSEP CA C 0 N 0.000 0.000 0.000\n"
      "SEP C C 0 N 0.550 1.420 0.000\nSEP O O 0 N -0.200 2.390 0.000\n"
      "SEP OXT O 0 Y 1.800 1.550 0.000\nSEP CB C 0 N 0.520 -0.780 -1.210\n"
      "SEP OG O 0 N 1.940 -0.800 -1.200\nSEP P P 0 N 2.680 -1.700 -2.300\n"
      "SEP O1P O 0 N 4.120 -1.650 -2.050\nSEP O2P O -1 N 2.150 -3.100 -2.200\n"
      "SEP O3P O -1 N 2.350 -1.100 -3.650\n"
      "loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n_chem_comp_bond.pdbx_stereo_config\n"
      "SEP N CA SING N N\nSEP CA C SING N N\nSEP C O DOUB N N\nSEP C OXT SING N N\n"
      "SEP CA CB SING N N\nSEP CB OG SING N N\nSEP OG P SING N N\n"
      "SEP P O1P DOUB N N\nSEP P O2P SING N N\nSEP P O3P SING N N\n#\n";
}

void runUnitTests(const fs::path& work) {
#if LF_PHYS_GUIDE
  // A, B, A queue two distinct graphs followed by a cache hit. Vary only
  // their codes to compare a growing bucket to two independent buckets.
  {
    auto guidance = [](bool sharedCode) {
      lf::Batch batch{};
      batch.tokens = 6;
      batch.dense = 1;
      batch.refElement.assign(6, 6);
      batch.refMask.assign(6, 1);
      for (int i = 0; i < 3; ++i) {
        lf::CompAtom a{}, b{};
        a.name = "C1"; b.name = "C2";
        a.element = b.element = 6;
        b.x = i == 1 ? 1.5 : 1.4;
        batch.modifiedSpans.push_back({2 * i, 2, sharedCode || i != 1 ? "AAA" : "BBB",
                                       i, {a, b}, {{0, 1, 1}}, false, false});
      }
      const lf::ComponentSource components{lf::Args(std::vector<std::string>{})};
      std::array<std::vector<float>, 5> out;
      lf::pairwiseGuidance(batch, components, out[0], out[1], out[2], out[3], out[4]);
      return out;
    };
    const auto expected = guidance(false);
    check(expected[0] == std::vector<float>{0, 2, 4, 1, 3, 5}, "modified span pair order");
    check(guidance(true) == expected, "same-code modified spans retain all queued graphs");
  }
#endif
  // 1. RawSparseSink::compact exactness across K = 1..8 and odd/large row counts (including signaling/quiet NaN bit patterns)
  for (size_t rows : {size_t(1), size_t(17), size_t(65537), size_t(70000)}) {
    constexpr int maxNz = 8;
    for (int K = 1; K <= 8; ++K) {
      lf::af3_export_detail::RawSparseSink sink;
      sink.alloc(rows * (size_t)maxNz, true);
      int* ip = sink.idxPtr();
      uint32_t* up = sink.val.asU32();
      for (size_t r = 0; r < rows; ++r) {
        for (int c = 0; c < maxNz; ++c) {
          ip[r * (size_t)maxNz + (size_t)c] = (c < K) ? (int)(r * 13 + (size_t)c) : -1;
          up[r * (size_t)maxNz + (size_t)c] = (c == 0 && (r % 19) == 0) ? 0x7fc01234u : (uint32_t)(r * 7 + (size_t)c);
        }
      }
      sink.compact(rows, maxNz, K);
      check(sink.idx.size() == rows * (size_t)K && sink.val.size() == rows * (size_t)K, "compact size K=" + std::to_string(K));
      const int* oI = sink.idx.asInt();
      const uint32_t* oU = sink.val.asU32();
      for (size_t r = 0; r < rows; r += (rows > 1000 ? 997 : 1)) {
        for (int c = 0; c < K; ++c) {
          const uint32_t wantU = (c == 0 && (r % 19) == 0) ? 0x7fc01234u : (uint32_t)(r * 7 + (size_t)c);
          check(oI[r * (size_t)K + (size_t)c] == (int)(r * 13 + (size_t)c), "compact idx elem");
          check(oU[r * (size_t)K + (size_t)c] == wantU, "compact val bit-exact");
        }
      }
    }
  }

  // 2. fillEmptySparseRaw & fillChaiCoverageMaskRaw across below/above parallel thresholds (including -0.0f)
  for (int T : {0, 1, 7, 33, 257, 513}) {
    const size_t pairs = (size_t)T * (size_t)T;
    for (const std::vector<int>& cols : {std::vector<int>{}, std::vector<int>{40}, std::vector<int>{40, 72}, std::vector<int>{3, 40, 72}}) {
      lf::RawWords idx, val;
      int K = 0;
      lf::af3_export_detail::fillEmptySparseRaw(pairs, cols, idx, val, K);
      const int wantK = std::max(1, (int)cols.size());
      check(K == wantK && idx.size() == pairs * (size_t)wantK && val.size() == pairs * (size_t)wantK, "fillEmpty size");
      for (size_t r = 0; r < pairs; r += (pairs > 1024 ? 509 : 1)) {
        for (int c = 0; c < wantK; ++c) {
          const int wi = c < (int)cols.size() ? cols[(size_t)c] : -1;
          const float wv = c < (int)cols.size() ? 1.0f : 0.0f;
          check(idx.asInt()[r * (size_t)wantK + (size_t)c] == wi &&
                std::memcmp(&val.asFloat()[r * (size_t)wantK + (size_t)c], &wv, 4) == 0, "fillEmpty elem");
        }
      }
    }
    std::vector<float> cov((size_t)T);
    for (int i = 0; i < T; ++i) cov[(size_t)i] = (i % 5 == 0) ? -0.0f : ((i % 3 == 0) ? 0.0f : 1.0f);
    lf::RawWords mask = lf::af3_export_detail::fillChaiCoverageMaskRaw(cov, T);
    check(mask.size() == pairs, "chaiCov size");
    for (int i = 0; i < T; i += (T > 64 ? 19 : 1)) {
      for (int j = 0; j < T; j += (T > 64 ? 17 : 1)) {
        const float want = cov[(size_t)i] * cov[(size_t)j];
        check(std::memcmp(&mask.asFloat()[(size_t)i * (size_t)T + (size_t)j], &want, 4) == 0, "chaiCov IEEE signbit");
      }
    }
  }

  // 3. Mixed [CCD, SMILES] and [SMILES, CCD] error precedence in exportAf3
  {
    const std::string badSmilesJob =
        "{\"name\":\"e1\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[1],"
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"ACDE\"}},"
        "{\"ligand\":{\"id\":\"B\",\"smiles\":\"NOT_A_VALID_SMILES(((\"}},"
        "{\"ligand\":{\"id\":\"C\",\"ccdCodes\":[\"ZZ999\"]}}]}";
    const std::string badCcdFirstJob =
        "{\"name\":\"e2\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[1],"
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"ACDE\"}},"
        "{\"ligand\":{\"id\":\"B\",\"ccdCodes\":[\"ZZ999\"]}},"
        "{\"ligand\":{\"id\":\"C\",\"smiles\":\"CC(=O)O\"}}]}";
    const std::string p1 = (work / "bad1.json").string(), p2 = (work / "bad2.json").string();
    const std::string miniCcd = (work / "mini_ccd.cif").string();
    std::ofstream(p1, std::ios::binary) << badSmilesJob;
    std::ofstream(p2, std::ios::binary) << badCcdFirstJob;
    std::ofstream(miniCcd, std::ios::binary) << userCcdDefs();
    expectThrowsContaining([&] {
      (void)lf::exportAf3(lf::Args({"--no-weights", "--family=boltz2", "--ccd=" + miniCcd, "--job=" + p1}));
    }, "bad SMILES before bad CCD", "smiles");
    expectThrowsContaining([&] {
      (void)lf::exportAf3(lf::Args({"--no-weights", "--family=boltz2", "--ccd=" + miniCcd, "--job=" + p2}));
    }, "bad CCD before valid SMILES in job", "ZZ999");
    expectThrowsContaining([&] {
      (void)lf::exportAf3(lf::Args({"--no-weights", "--family=boltz2", "--ccd=" + miniCcd, "--sequence=ACDE",
                                    "--ligands=ZZ999", "--smiles=NOT_A_VALID_SMILES((("}));
    }, "CLI --ligands throws before --smiles", "ZZ999");
  }

  // 4. flagOnly("--sandbox-paths") and --physical-guidance refusals
  expectThrowsContaining([] {
    (void)lf::flagOnly(lf::Args({"--sandbox-paths=true"}), "sandbox-paths");
  }, "sandbox-paths=true refused", "--sandbox-paths takes no value");
  expectThrowsContaining([] {
    (void)lf::exportAf3(lf::Args({"--no-weights", "--family=alphafold3", "--sequence=ACDE", "--physical-guidance"}));
  }, "af3 physical-guidance refused", "has no inference-time guidance");

  // 5. pairwiseGuidance modCache pointer stability: same code ("SEP") with two distinct atom/bond graphs
  //    (internal SEP without OXT + C-terminal SEP retaining OXT) in one chain under --physical-guidance.
  {
    const std::string sepJob =
        "{\"name\":\"sep_term\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[1],"
        "\"userCCD\":" + jsonEscape(userCcdDefs()) + ","
        "\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"ASAS\","
        "\"modifications\":[{\"ptmType\":\"SEP\",\"ptmPosition\":2},{\"ptmType\":\"SEP\",\"ptmPosition\":4}]}}]}";
    const std::string sp = (work / "sep_term.json").string();
    std::ofstream(sp, std::ios::binary) << sepJob;
    lf::Af3Export r1, r2;
    {
      lf::Args args({"--no-weights", "--family=protenix2", "--physical-guidance", "--job=" + sp});
      r1 = lf::exportAf3(args);
      r2 = lf::exportAf3(args);
    }
    check(sha256Export(r1) == sha256Export(r2), "internal+C-terminal SEP guidance determinism");
  }
}

struct SuiteCase {
  std::string name;
  std::vector<std::string> flags;
  bool inBench = true;
};

std::vector<SuiteCase> buildSuiteCases(const fs::path& work) {
  auto makeComplexJob = [&](int lenA, int lenB, int msaRows, bool homodimerA, bool extraLigands, const std::string& fname) {
    std::string seqA = makeSeq(lenA, 101);
    seqA[10] = 'S'; seqA[45] = 'S'; seqA[90] = 'S'; seqA[140] = 'S'; seqA[25] = 'C';
    std::string seqB = makeSeq(lenB, 202);
    seqB[15] = 'S'; seqB[60] = 'S'; seqB[110] = 'S';
    const std::string seqRna = "AUGCUAGCUAGCAUGCUAGC";
    const std::string seqDna = "ATGCATCGATCGATGC";
    const std::string uA = makeA3m(seqA, msaRows, 11);
    const std::string pA = makeA3m(seqA, msaRows / 2, 22);
    const std::string uB = makeA3m(seqB, msaRows, 33);
    const std::string pB = makeA3m(seqB, msaRows / 2, 44);
    const std::string cifA1 = makeSynthCif(seqA, "A", 0.f);
    const std::string cifA2 = makeSynthCif(seqA, "A", 4.f);
    const std::string cifA3 = makeSynthCif(seqA, "A", 8.f);
    const std::string cifB1 = makeSynthCif(seqB, "A", 12.f);
    const std::string cifB2 = makeSynthCif(seqB, "A", 16.f);
    auto idxJson = [](size_t n) {
      std::string s = "[";
      for (size_t i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(i);
      s += "]";
      return s;
    };
    const std::string mapA = idxJson(seqA.size()), mapB = idxJson(seqB.size());
    const std::string idA = homodimerA ? "[\"A\",\"E\"]" : "\"A\"";
    std::string ligTail =
        "{\"ligand\":{\"id\":\"F\",\"smiles\":\"CC(=O)Oc1ccccc1C(=O)O\"}},"
        "{\"ligand\":{\"id\":[\"G\",\"H\"],\"ccdCodes\":[\"LG1\"]}}";
    if (extraLigands) {
      ligTail +=
          ",{\"ligand\":{\"id\":[\"J\",\"K\"],\"ccdCodes\":[\"LG2\"]}},"
          "{\"ligand\":{\"id\":\"L\",\"smiles\":\"CC(C)Cc1ccc(cc1)C(C)C(=O)O\"}},"
          "{\"ligand\":{\"id\":\"M\",\"smiles\":\"CN1C=NC2=C1C(=O)N(C(=O)N2C)C\"}}";
    }
    std::string modelNum = "[";
    for (int i = 0; i < lenA; ++i) modelNum += (i ? "," : "") + std::to_string(i + 1 + (i >= 50 ? 5 : 0));
    modelNum += "]";
    std::string outNum = "[";
    for (int i = 0; i < lenA; ++i) outNum += (i ? "," : "") + std::to_string(100 + i);
    outNum += "]";
    std::string jobJson = "{"
        "\"name\":\"suite\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[42],"
        "\"userCCD\":" + jsonEscape(userCcdDefs()) + ","
        "\"modelResidueNumbering\":{\"A\":" + modelNum + "},"
        "\"residueNumbering\":{\"A\":" + outNum + "},"
        "\"sequences\":["
          "{\"protein\":{\"id\":" + idA + ",\"sequence\":" + jsonEscape(seqA) +
            ",\"modifications\":["
              "{\"ptmType\":\"SEP\",\"ptmPosition\":11},{\"ptmType\":\"SEP\",\"ptmPosition\":46},"
              "{\"ptmType\":\"SEP\",\"ptmPosition\":91},{\"ptmType\":\"SEP\",\"ptmPosition\":141}"
            "],"
            "\"unpairedMsa\":" + jsonEscape(uA) + ",\"pairedMsa\":" + jsonEscape(pA) +
            ",\"templates\":["
              "{\"mmcif\":" + jsonEscape(cifA1) + ",\"queryIndices\":" + mapA + ",\"templateIndices\":" + mapA + "},"
              "{\"mmcif\":" + jsonEscape(cifA2) + ",\"queryIndices\":" + mapA + ",\"templateIndices\":" + mapA + "},"
              "{\"mmcif\":" + jsonEscape(cifA3) + ",\"queryIndices\":" + mapA + ",\"templateIndices\":" + mapA + "}"
            "]}},"
          "{\"protein\":{\"id\":\"B\",\"sequence\":" + jsonEscape(seqB) +
            ",\"modifications\":["
              "{\"ptmType\":\"SEP\",\"ptmPosition\":16},{\"ptmType\":\"SEP\",\"ptmPosition\":61},{\"ptmType\":\"SEP\",\"ptmPosition\":111}"
            "],"
            "\"unpairedMsa\":" + jsonEscape(uB) + ",\"pairedMsa\":" + jsonEscape(pB) +
            ",\"templates\":["
              "{\"mmcif\":" + jsonEscape(cifB1) + ",\"queryIndices\":" + mapB + ",\"templateIndices\":" + mapB + "},"
              "{\"mmcif\":" + jsonEscape(cifB2) + ",\"queryIndices\":" + mapB + ",\"templateIndices\":" + mapB + "}"
            "]}},"
          "{\"rna\":{\"id\":\"C\",\"sequence\":" + jsonEscape(seqRna) + "}},"
          "{\"dna\":{\"id\":\"D\",\"sequence\":" + jsonEscape(seqDna) + "}},"
          + ligTail +
        "],"
        "\"bondedAtomPairs\":[[[\"A\",26,\"SG\"],[\"G\",1,\"C3\"]]]"
        "}";
    const std::string p = (work / fname).string();
    std::ofstream(p, std::ios::binary) << jobJson;
    return p;
  };

  const std::string job460 = makeComplexJob(170, 150, 512, false, false, "job460.json");
  const std::string job768 = makeComplexJob(210, 170, 512, true, false, "job768.json");
  const std::string jobDrug = makeComplexJob(180, 160, 512, true, true, "job_drug.json");

  // CLI multi-chain files
  const std::string sA = makeSeq(210, 101), sB = makeSeq(170, 202);
  const std::string uAp = (work / "uA.a3m").string(), pAp = (work / "pA.a3m").string();
  const std::string uBp = (work / "uB.a3m").string(), pBp = (work / "pB.a3m").string();
  const std::string cAp = (work / "cA.cif").string(), cBp = (work / "cB.cif").string();
  std::ofstream(uAp, std::ios::binary) << makeA3m(sA, 1024, 11, false);
  std::ofstream(pAp, std::ios::binary) << makeA3m(sA, 512, 22, false);
  std::ofstream(uBp, std::ios::binary) << makeA3m(sB, 1024, 33, false);
  std::ofstream(pBp, std::ios::binary) << makeA3m(sB, 512, 44, false);
  std::ofstream(cAp, std::ios::binary) << makeSynthCif(sA, "A", 0.f);
  std::ofstream(cBp, std::ios::binary) << makeSynthCif(sB, "A", 5.f);

  return {
      {"af3_T470_4tmpl", {"--no-weights", "--family=alphafold3", "--job=" + job460}, true},
      {"openbind0_T475_4tmpl", {"--no-weights", "--family=openbind0", "--job=" + job460}, true},
      {"boltz2_T401_guide", {"--no-weights", "--family=boltz2", "--physical-guidance", "--job=" + job460}, true},
      {"protenix2_T470_guide", {"--no-weights", "--family=protenix2", "--physical-guidance", "--job=" + job460}, true},
      {"chai1_T470_cyclic", {"--no-weights", "--family=chai1", "--cyclic-chains=0", "--job=" + job460}, true},
      {"opendde_v2_T470", {"--no-weights", "--family=opendde_v2", "--job=" + job460}, true},
      {"protenix2_T755_guide", {"--no-weights", "--family=protenix2", "--physical-guidance", "--job=" + job768}, true},
      {"boltz2_T656_guide", {"--no-weights", "--family=boltz2", "--physical-guidance", "--job=" + job768}, true},
      {"mol1_T755_4tmpl", {"--no-weights", "--family=mol1", "--job=" + job768}, true},
      {"rf3_T475_atomize", {"--no-weights", "--family=rosettafold3", "--atomize=5@0,12@1", "--job=" + job460}, true},
      {"boltz2_drug_phys_guide", {"--no-weights", "--family=boltz2", "--physical-guidance", "--job=" + jobDrug}, true},
      {"af3_cli_multichain_a3m", {"--no-weights", "--family=alphafold3", "--sequence=" + sA + ":" + sB,
                                  "--a3m=" + uAp + "," + uBp, "--paired-a3m=" + pAp + "," + pBp,
                                  "--template=" + cAp + ":A@0+" + cBp + ":A@1",
                                  "--smiles=CC(=O)Oc1ccccc1C(=O)O"}, true},
      {"openfold3_T475", {"--no-weights", "--family=openfold3", "--job=" + job460}, false},
      {"intellifold2_T401", {"--no-weights", "--family=intellifold2", "--job=" + job460}, false},
      {"opendde_T470", {"--no-weights", "--family=opendde", "--job=" + job460}, false},
  };
}

// Suppresses guidance stdout banners during timed benchmark iterations while keeping stderr intact.
struct QuietStdout {
  int saved = -1;
  explicit QuietStdout(bool active) {
    if (!active) return;
    std::fflush(stdout);
#ifdef _WIN32
    saved = ::_dup(1);
    FILE* nullF = std::fopen("NUL", "wb");
    if (nullF) {
      ::_dup2(::_fileno(nullF), 1);
      std::fclose(nullF);
    }
#else
    saved = ::dup(STDOUT_FILENO);
    FILE* nullF = std::fopen("/dev/null", "wb");
    if (nullF) {
      ::dup2(::fileno(nullF), STDOUT_FILENO);
      std::fclose(nullF);
    }
#endif
  }
  ~QuietStdout() {
    if (saved >= 0) {
      std::fflush(stdout);
#ifdef _WIN32
      ::_dup2(saved, 1);
      ::_close(saved);
#else
      ::dup2(saved, STDOUT_FILENO);
      ::close(saved);
#endif
    }
  }
};

struct TempDirGuard {
  fs::path dir;
  bool active = false;
  ~TempDirGuard() {
    if (active && !dir.empty()) {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  bool benchMode = false;
  bool hashesMode = false;
  int warmup = 2;
  int iters = 7;
  std::string workArg;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bench") benchMode = true;
    else if (a == "--hashes") hashesMode = true;
    else if (a.rfind("--work=", 0) == 0) workArg = a.substr(7);
    else if (a.rfind("--iters=", 0) == 0) iters = std::max(1, std::atoi(a.c_str() + 8));
    else if (a.rfind("--warmup=", 0) == 0) warmup = std::max(0, std::atoi(a.c_str() + 9));
  }

#ifdef _WIN32
  const auto pidVal = ::_getpid();
#else
  const auto pidVal = ::getpid();
#endif
  const fs::path work = workArg.empty()
      ? (fs::temp_directory_path() / ("af3_export_pp_" + std::to_string(pidVal)))
      : fs::path(workArg);
  std::error_code ec;
  fs::create_directories(work, ec);
  TempDirGuard workGuard{work, workArg.empty() && !benchMode && !hashesMode};

  if (!benchMode && !hashesMode) {
    runUnitTests(work);
    // Run quick determinism check across representative families (< 1 s)
    const auto cases = buildSuiteCases(work);
    for (size_t i = 0; i < cases.size(); ++i) {
      if (i != 0 && i != 2 && i != 3 && i != 4 && i != 5 && i != 9 && i != 11) continue;
      lf::Args args(cases[i].flags);
      std::string h1, h2;
      {
        QuietStdout qs(true);
        h1 = sha256Export(lf::exportAf3(args));
        h2 = sha256Export(lf::exportAf3(args));
      }
      check(h1 == h2, "run-to-run SHA-256 determinism for " + cases[i].name);
    }
    if (workArg.empty()) fs::remove_all(work, ec);
    std::printf("af3_export_perf_parity_test: OK (%d checks)\n", gChecks);
    return 0;
  }

  const auto cases = buildSuiteCases(work);
  if (hashesMode) {
    for (const auto& c : cases) {
      lf::Args args(c.flags);
      lf::Af3Export r;
      {
        QuietStdout qs(true);
        r = lf::exportAf3(args);
      }
      const std::string sha = sha256Export(r, work.string());
      std::printf("[SHA256] %-26s tokens=%4d entries=%4zu words=%8zu sha256=%s\n",
                  c.name.c_str(), r.tokens, r.entries.list.size(), r.entries.words(), sha.c_str());
    }
    if (workArg.empty()) fs::remove_all(work, ec);
    return 0;
  }

  // --bench mode
  for (const auto& c : cases) {
    if (!c.inBench) continue;
    lf::Args args(c.flags);
    int tok = 0;
    double mib = 0.0;
    std::vector<double> samples;
    samples.reserve((size_t)iters);
    {
      QuietStdout qs(true);
      for (int w = 0; w < warmup; ++w) {
        lf::Af3Export r = lf::exportAf3(args);
        tok = r.tokens;
        mib = r.entries.words() * 4.0 / 1048576.0;
      }
      for (int it = 0; it < iters; ++it) {
        const auto t0 = Clock::now();
        lf::Af3Export r = lf::exportAf3(args);
        const auto t1 = Clock::now();
        tok = r.tokens;
        mib = r.entries.words() * 4.0 / 1048576.0;
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
    }
    std::sort(samples.begin(), samples.end());
    const double med = samples[samples.size() / 2];
    std::printf("[BENCH] %-26s tokens=%d MiB=%.1f median_ms=%.3f\n",
                c.name.c_str(), tok, mib, med);
    std::fflush(stdout);
  }
  if (workArg.empty()) fs::remove_all(work, ec);
  return 0;
}
