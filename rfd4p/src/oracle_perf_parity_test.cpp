// Bit-exact parity (DIFFS=0) and ABBA performance test for rfd4p/src/oracle.h
// (predictedTmScore, af2Summary, af3Summary, readText).
//
// Build & run (fast parity default < 2s; pass --bench for ABBA timings):
//   g++ -O2 -std=c++17 -ffp-contract=off -D_USE_MATH_DEFINES -Irfd4p/src rfd4p/src/oracle_perf_parity_test.cpp -o oracle_perf_parity_test && ./oracle_perf_parity_test
#include "../featurise/oracle_test_cpu/generate.cuh"
#define RFD4P_GENERATE_STUB_INCLUDED
#include "oracle.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint32_t u32() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return (uint32_t)((s * 2685821657736338717ULL) >> 32);
  }
  float f32(float lo, float hi) { return lo + (hi - lo) * ((float)(u32() & 0xFFFFFFu) / 16777216.0f); }
};

bool eqBits64(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

std::string refReadText(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) rfd4p::oracle::refuse("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Verbatim pre-optimization predictedTmScore reference.
double refPredictedTmScore(const std::vector<float>& logits, size_t n, const std::vector<int>& idx,
                           const std::vector<int>* asym) {
  const size_t m = idx.size();
  const int clipped = std::max((int)m, 19);
  const double d0 = 1.24 * std::pow((double)(clipped - 15), 1.0 / 3) - 1.8;
  double tmPerBin[64];
  for (int k = 0; k < 64; ++k) {
    const float c = k < 63 ? 0.25f + 0.5f * (float)k : 31.75f;
    tmPerBin[k] = 1.0 / (1 + (double)(c * c) / (d0 * d0));
  }
  if (m == 0) return 0.0;
  std::vector<double> term(m), weighted(m);
  double best = -1;
  size_t at = 0;
  std::vector<double> perAlignment(m);
  for (size_t r = 0; r < m; ++r) {
    size_t count = 0;
    for (size_t c = 0; c < m; ++c) count += !asym || (*asym)[r] != (*asym)[c];
    const double normed = 1.0 / (1e-8 + (double)count);
    for (size_t c = 0; c < m; ++c) {
      const bool pair = !asym || (*asym)[r] != (*asym)[c];
      const float* x = &logits[((size_t)idx[r] * n + (size_t)idx[c]) * 64];
      float top = x[0];
      for (int k = 1; k < 64; ++k) top = std::max(top, x[k]);
      float e[64];
      for (int k = 0; k < 64; ++k) e[k] = std::exp(x[k] - top);
      const float sum = rfd4p::oracle::pairwiseSum(e, 64);
      double t[64];
      for (int k = 0; k < 64; ++k) t[k] = (double)(e[k] / sum) * tmPerBin[k];
      term[c] = rfd4p::oracle::pairwiseSum(t, 64) * (pair ? 1.0 : 0.0);
      weighted[c] = term[c] * (pair ? normed : 0.0);
    }
    perAlignment[r] = rfd4p::oracle::pairwiseSum(weighted.data(), m);
    if (perAlignment[r] > best) { best = perAlignment[r]; at = r; }
  }
  return perAlignment[at];
}

// Verbatim pre-optimization af3Summary reference.
rfd4p::oracle::Summary refAf3Summary(const std::string& summaryPath, const std::string& confidencesPath,
                                     const std::map<std::string, std::string>& named) {
  using namespace rfd4p::oracle;
  const lf::Json summary = lf::parseJson(refReadText(summaryPath));
  const lf::Json full = lf::parseJson(refReadText(confidencesPath));
  auto numbers = [](const lf::Json* j) {
    std::vector<double> v;
    if (j && j->isArray()) for (const auto& e : j->a) v.push_back(e.isNumber() ? e.n : NAN);
    return v;
  };
  auto strings = [&](const lf::Json* j) {
    std::vector<std::string> v;
    if (j && j->isArray()) for (const auto& e : j->a) v.push_back(named.count(e.s) ? named.at(e.s) : e.s);
    return v;
  };
  const std::vector<double> atomPlddt = numbers(full.get("atom_plddts"));
  const std::vector<std::string> atomChain = strings(full.get("atom_chain_ids"));
  if (atomChain.size() != atomPlddt.size())
    refuse(confidencesPath + ": atom_chain_ids and atom_plddts lengths differ");
  const std::vector<std::string> tokenChain = strings(full.get("token_chain_ids"));
  const lf::Json* paeJ = full.get("pae");
  if (!paeJ || !paeJ->isArray()) refuse(confidencesPath + " has no pae");
  const size_t nt = tokenChain.size();
  std::vector<double> pae;
  for (const auto& row : paeJ->a) for (const auto& v : row.a) pae.push_back(v.n);
  if ((nt == 0 && !pae.empty()) || (nt > 0 && (pae.size() % nt != 0 || pae.size() / nt != nt)))
    refuse(confidencesPath + ": the pae is not tokens x tokens");
  Summary s;
  for (const auto& c : tokenChain) if (std::find(s.chains.begin(), s.chains.end(), c) == s.chains.end()) s.chains.push_back(c);
  const size_t nc = s.chains.size();
  s.pairPae.assign(nc, std::vector<double>(nc));
  auto tokens = [&](const std::string& c) { std::vector<size_t> t; for (size_t i = 0; i < nt; ++i) if (tokenChain[i] == c) t.push_back(i); return t; };
  for (size_t a = 0; a < nc; ++a) {
    std::vector<float> own;
    for (size_t k = 0; k < atomChain.size(); ++k) if (atomChain[k] == s.chains[a]) own.push_back((float)atomPlddt[k]);
    s.chainPlddt.push_back(own.empty() ? 0.0 : round4((double)mean32(own) / 100.0));
    const auto ti = tokens(s.chains[a]);
    for (size_t b = 0; b < nc; ++b) {
      const auto tj = tokens(s.chains[b]);
      std::vector<float> block;
      for (const size_t i : ti) for (const size_t j : tj) block.push_back((float)pae[i * nt + j]);
      s.pairPae[a][b] = round4((double)mean32(block));
    }
    s.chainPae.push_back(s.pairPae[a][a]);
  }
  std::vector<float> plddt32(atomPlddt.begin(), atomPlddt.end()), pae32(pae.begin(), pae.end());
  s.scalars.push_back({"overall_plddt", round4((double)mean32(plddt32) / 100.0)});
  s.scalars.push_back({"overall_pae", round4((double)mean32(pae32))});
  for (const char* key : {"ptm", "iptm", "ranking_score", "fraction_disordered", "has_clash"}) {
    const lf::Json* v = summary.get(key);
    if (lf::Json::absent(v)) continue;
    s.scalars.push_back({key, v->kind == lf::Json::Bool ? (v->b ? 1.0 : 0.0) : v->n});
  }
  auto matrix = [&](const char* key) {
    std::vector<std::vector<double>> out;
    const lf::Json* v = summary.get(key);
    if (lf::Json::absent(v)) return out;
    for (const auto& row : v->a) { std::vector<double> r; for (const auto& e : row.a) r.push_back(e.isNumber() ? e.n : NAN); out.push_back(r); }
    return out;
  };
  s.pairPaeMin = matrix("chain_pair_pae_min");
  s.pairIptm = matrix("chain_pair_iptm");
  s.chainPtm = numbers(summary.get("chain_ptm"));
  return s;
}

// Verbatim pre-optimization af2Summary reference.
rfd4p::oracle::Summary refAf2Summary(const std::string& base, const std::vector<std::string>& chains,
                                     const std::vector<int>& lengths, const std::string& model) {
  using namespace rfd4p::oracle;
  const lf::Json raw = lf::parseJson(refReadText(base + "_model_raw_confidences.json"));
  if (!raw.isObject()) refuse(base + "_model_raw_confidences.json must be a JSON object");
  const lf::Json* plddtJ = raw.get("plddt");
  const lf::Json* paeJ = raw.get("pae");
  const lf::Json* ptmJ = raw.get("ptm");
  if (!plddtJ || plddtJ->kind != lf::Json::Array || !paeJ || paeJ->kind != lf::Json::Array || !ptmJ || ptmJ->kind != lf::Json::Number)
    refuse(base + "_model_raw_confidences.json: missing or invalid plddt/pae/ptm fields");
  std::vector<float> plddt, pae;
  for (const auto& v : plddtJ->a) plddt.push_back((float)v.n);
  for (const auto& v : paeJ->a) pae.push_back((float)v.n);
  const size_t n = plddt.size();
  if (n == 0) refuse(base + "_model_raw_confidences.json: empty plddt");
  if (pae.size() % n != 0 || pae.size() / n != n)
    refuse(base + "_model_raw_confidences.json: the pae is not residues x residues");
  if (chains.size() != lengths.size()) refuse("AF2 summary: chains and lengths size mismatch");
  size_t total = 0;
  for (const int l : lengths) { if (l <= 0) refuse("AF2 summary: non-positive chain length"); total += (size_t)l; }
  if (total != n) refuse("AF2 folded " + std::to_string(n) + " residues of the job's " + std::to_string(total));
  std::vector<float> logits(n * n * 64);
  {
    FILE* f = std::fopen((base + "_model_pae_logits.f32").c_str(), "rb");
    const bool ok = f && std::fread(logits.data(), 4, logits.size(), f) == logits.size();
    if (f) std::fclose(f);
    if (!ok) refuse("cannot read " + base + "_model_pae_logits.f32");
  }
  const double ptm = ptmJ->n;
  const lf::Json* iptmJ = raw.get("iptm");
  const double iptm = lf::Json::absent(iptmJ) ? 0.0 : iptmJ->n;
  std::vector<int> chainIndex;
  for (size_t c = 0; c < lengths.size(); ++c) chainIndex.insert(chainIndex.end(), (size_t)lengths[c], (int)c);
  auto residues = [&](size_t c) { std::vector<int> r; for (size_t i = 0; i < n; ++i) if (chainIndex[i] == (int)c) r.push_back((int)i); return r; };
  Summary s;
  s.chains = chains;
  const size_t nc = chains.size();
  s.pairPae.assign(nc, std::vector<double>(nc));
  s.pairPaeMin.assign(nc, std::vector<double>(nc));
  s.pairIptm.assign(nc, std::vector<double>(nc));
  std::vector<float> pairIptm32(nc * nc, 0.f);
  for (size_t a = 0; a < nc; ++a) {
    const auto ra = residues(a);
    std::vector<float> own;
    for (const int i : ra) own.push_back(plddt[(size_t)i]);
    s.chainPlddt.push_back(npRound4((double)mean32(own) / 100.0));
    for (size_t b = 0; b < nc; ++b) {
      const auto rb = residues(b);
      std::vector<float> block;
      for (const int i : ra) for (const int j : rb) block.push_back(pae[(size_t)i * n + (size_t)j]);
      s.pairPae[a][b] = npRound4((double)mean32(block));
      s.pairPaeMin[a][b] = block.empty() ? 0.0 : npRound4((double)*std::min_element(block.begin(), block.end()));
    }
    s.chainPae.push_back(s.pairPae[a][a]);
    const double own_ptm = refPredictedTmScore(logits, n, ra, nullptr);
    s.chainPtm.push_back(npRound4(own_ptm));
    for (size_t b = a; b < nc; ++b) {
      std::vector<int> both, asym;
      for (size_t i = 0; i < n; ++i) {
        if (chainIndex[i] == (int)a || chainIndex[i] == (int)b) { both.push_back((int)i); asym.push_back(chainIndex[i]); }
      }
      const double score = refPredictedTmScore(logits, n, both, a != b ? &asym : nullptr);
      pairIptm32[a * nc + b] = pairIptm32[b * nc + a] = (float)score;
    }
  }
  for (size_t a = 0; a < nc; ++a) for (size_t b = 0; b < nc; ++b) s.pairIptm[a][b] = npRound4f(pairIptm32[a * nc + b]);
  const size_t bucket = af2Bucket(n);
  const double overallPlddt = (double)mean32(plddt) / 100.0;
  const double ranking = nc > 1 ? 0.8 * iptm + 0.2 * ptm : overallPlddt;
  s.scalars = {{"overall_plddt", round4(overallPlddt)}, {"overall_pae", round4((double)meanCorner32(pae, n, bucket))},
               {"ptm", round4(ptm)}, {"iptm", round4(iptm)}, {"ranking_score", round4(ranking)}};
  auto list = [](const std::vector<double>& v) {
    std::string o = "[";
    for (size_t k = 0; k < v.size(); ++k) o += (k ? ", " : "") + rfd4p::jsNumber(v[k]);
    return o + "]";
  };
  auto matrix = [&](const std::vector<std::vector<double>>& m) {
    std::string o = "[";
    for (size_t k = 0; k < m.size(); ++k) o += (k ? ", " : "") + list(m[k]);
    return o + "]";
  };
  std::string j = "{";
  for (const auto& [k, v] : s.scalars) j += jsonString(k) + ": " + rfd4p::jsNumber(v) + ", ";
  std::string ids;
  for (size_t k = 0; k < nc; ++k) ids += (k ? ", " : "") + jsonString(chains[k]);
  j += "\"chain_ids\": [" + ids + "], \"chain_plddt\": " + list(s.chainPlddt) + ", \"chain_ptm\": " + list(s.chainPtm) +
       ", \"chain_pae\": " + list(s.chainPae) + ", \"chain_pair_pae\": " + matrix(s.pairPae) + ", \"chain_pair_pae_min\": " +
       matrix(s.pairPaeMin) + ", \"chain_pair_iptm\": " + matrix(s.pairIptm) + ", \"af2_model_name\": " + jsonString(model) + "}";
  std::ofstream(base + "_summary_confidences.json") << j << "\n";
  return s;
}

int compareSummaries(const rfd4p::oracle::Summary& a, const rfd4p::oracle::Summary& b, const char* tag) {
  int diffs = 0;
  auto chkVec = [&](const std::vector<double>& x, const std::vector<double>& y, const char* name) {
    if (x.size() != y.size()) { ++diffs; std::fprintf(stderr, "DIFF %s.%s size %zu vs %zu\n", tag, name, x.size(), y.size()); return; }
    for (size_t i = 0; i < x.size(); ++i) if (!eqBits64(x[i], y[i])) {
      ++diffs; std::fprintf(stderr, "DIFF %s.%s[%zu]: %.17g vs %.17g\n", tag, name, i, x[i], y[i]);
    }
  };
  auto chkMat = [&](const std::vector<std::vector<double>>& x, const std::vector<std::vector<double>>& y, const char* name) {
    if (x.size() != y.size()) { ++diffs; std::fprintf(stderr, "DIFF %s.%s rows %zu vs %zu\n", tag, name, x.size(), y.size()); return; }
    for (size_t i = 0; i < x.size(); ++i) chkVec(x[i], y[i], name);
  };
  if (a.chains != b.chains) { ++diffs; std::fprintf(stderr, "DIFF %s.chains\n", tag); }
  chkVec(a.chainPlddt, b.chainPlddt, "chainPlddt");
  chkVec(a.chainPae, b.chainPae, "chainPae");
  chkVec(a.chainPtm, b.chainPtm, "chainPtm");
  chkMat(a.pairPae, b.pairPae, "pairPae");
  chkMat(a.pairPaeMin, b.pairPaeMin, "pairPaeMin");
  chkMat(a.pairIptm, b.pairIptm, "pairIptm");
  if (a.scalars.size() != b.scalars.size()) { ++diffs; std::fprintf(stderr, "DIFF %s.scalars size\n", tag); }
  else {
    for (size_t i = 0; i < a.scalars.size(); ++i) {
      if (a.scalars[i].first != b.scalars[i].first || !eqBits64(a.scalars[i].second, b.scalars[i].second)) {
        ++diffs; std::fprintf(stderr, "DIFF %s.scalar[%zu]\n", tag, i);
      }
    }
  }
  return diffs;
}

std::string buildAf3ConfJson(size_t n, size_t nA, Rng& rng, bool extraStuff) {
  std::string s;
  s.reserve(n * n * 13 + n * 64);
  char buf[32];
  s += "{\"atom_chain_ids\": [";
  for (size_t i = 0; i < n * 4; ++i) { if (i) s += ", "; s += (i < nA * 4 ? "\"A\"" : "\"B\""); }
  s += "], \"atom_plddts\": [";
  for (size_t i = 0; i < n * 4; ++i) {
    if (i) s += ", ";
    std::snprintf(buf, sizeof buf, "%.2f", 50.0 + (rng.u32() % 5000) * 0.01);
    s += buf;
  }
  s += "], \"contact_probs\": [";
  for (size_t i = 0; i < n; ++i) {
    if (i) s += ", ";
    s += "[";
    for (size_t j = 0; j < n; ++j) {
      if (j) s += ", ";
      std::snprintf(buf, sizeof buf, "%.2f", (rng.u32() % 101) * 0.01);
      s += buf;
    }
    s += "]";
  }
  if (extraStuff) s += "], \"meta\": {\"note\": \"hello\\nworld\", \"ok\": true, \"nil\": null, \"v\": -1.25e-3";
  s += (extraStuff ? "}, \"pae\": [" : "], \"pae\": [");
  for (size_t i = 0; i < n; ++i) {
    if (i) s += ", ";
    s += "[";
    for (size_t j = 0; j < n; ++j) {
      if (j) s += ", ";
      std::snprintf(buf, sizeof buf, "%.2f", (rng.u32() % 3175) * 0.01);
      s += buf;
    }
    s += "]";
  }
  s += "], \"token_chain_ids\": [";
  for (size_t i = 0; i < n; ++i) { if (i) s += ", "; s += (i < nA ? "\"A\"" : "\"B\""); }
  s += "], \"token_res_ids\": [";
  for (size_t i = 0; i < n; ++i) { if (i) s += ", "; s += std::to_string(i + 1); }
  s += "]}\n";
  return s;
}

void writeFile(const std::string& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f.write(s.data(), (std::streamsize)s.size());
}

int testPredictedTmParity() {
  int diffs = 0;
  Rng rng(0x13579bdf2468ace0ULL);

  // 1. Sizes: 0, 1, 2, 3, 7, 8, 9, 17, 19, 23, 31, 63, 64, 65
  for (size_t m : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(7), size_t(8), size_t(9),
                   size_t(17), size_t(19), size_t(23), size_t(31), size_t(63), size_t(64), size_t(65)}) {
    const size_t n = m + 3;
    std::vector<float> logits(n * n * 64);
    for (float& v : logits) v = rng.f32(-12.0f, 5.0f);
    std::vector<int> idx(m), asym(m);
    for (size_t i = 0; i < m; ++i) {
      idx[i] = (int)((i * 7 + 1) % n);
      asym[i] = (int)(i % 3) - 1;  // negative, 0, positive chain IDs
    }
    double a = refPredictedTmScore(logits, n, idx, nullptr);
    double b = rfd4p::oracle::predictedTmScore(logits, n, idx, nullptr);
    if (!eqBits64(a, b)) { ++diffs; std::fprintf(stderr, "DIFF tm mono m=%zu: %.17g vs %.17g\n", m, a, b); }

    double c = refPredictedTmScore(logits, n, idx, &asym);
    double d = rfd4p::oracle::predictedTmScore(logits, n, idx, &asym);
    if (!eqBits64(c, d)) { ++diffs; std::fprintf(stderr, "DIFF tm asym m=%zu: %.17g vs %.17g\n", m, c, d); }

    // Degenerate: all same chain in asym (count == 0 everywhere, every pair == false)
    std::vector<int> sameAsym(m, 42);
    double e = refPredictedTmScore(logits, n, idx, &sameAsym);
    double f = rfd4p::oracle::predictedTmScore(logits, n, idx, &sameAsym);
    if (!eqBits64(e, f)) { ++diffs; std::fprintf(stderr, "DIFF tm sameAsym m=%zu: %.17g vs %.17g\n", m, e, f); }
  }

  // 2. Non-finite, -0.0, subnormals, extreme overflow-spread in BOTH pair==true and pair==false positions
  const float specials[] = {
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -0.0f, 0.0f, 1e-40f, -1e-40f, 3.0e38f, -3.0e38f,
  };
  for (int mode = 0; mode < 12; ++mode) {
    const size_t n = 6;
    std::vector<float> logits(n * n * 64);
    for (float& v : logits) v = rng.f32(-8.0f, 4.0f);
    std::vector<int> idx = {0, 1, 2, 3, 4, 5};
    std::vector<int> asym = {0, 0, 0, 1, 1, 1};
    // Target (0, 1) has pair==false; (0, 4) has pair==true.
    const size_t targetCell = (mode < 6) ? (0 * n + 1) : (0 * n + 4);
    if (mode % 6 == 0) logits[targetCell * 64 + 17] = specials[0];                        // single NaN
    else if (mode % 6 == 1) logits[targetCell * 64 + 3] = specials[1];                    // single +Inf
    else if (mode % 6 == 2) std::fill_n(&logits[targetCell * 64], 64, specials[2]);       // all -Inf
    else if (mode % 6 == 3) logits[targetCell * 64 + 5] = specials[2];                    // mixed -Inf + finite
    else if (mode % 6 == 4) { logits[targetCell * 64] = specials[7]; logits[targetCell * 64 + 1] = specials[8]; } // extreme spread
    else { for (int k = 0; k < 64; ++k) logits[targetCell * 64 + k] = specials[3 + (k % 4)]; } // -0.0 / subnormals
    double a = refPredictedTmScore(logits, n, idx, &asym);
    double b = rfd4p::oracle::predictedTmScore(logits, n, idx, &asym);
    if (!eqBits64(a, b)) { ++diffs; std::fprintf(stderr, "DIFF tm special mode=%d: %.17g vs %.17g\n", mode, a, b); }
  }

  // 3. Single-element NaN row (r==0 is NaN -> returns NaN)
  {
    std::vector<float> logits(64, std::numeric_limits<float>::quiet_NaN());
    std::vector<int> idx = {0}, asym = {7};
    double a = refPredictedTmScore(logits, 1, idx, &asym);
    double b = rfd4p::oracle::predictedTmScore(logits, 1, idx, &asym);
    if (!eqBits64(a, b)) { ++diffs; std::fprintf(stderr, "DIFF tm single NaN\n"); }
  }
  return diffs;
}

int testSummariesParity(const fs::path& dir) {
  int diffs = 0;
  Rng rng(0xfeedfacecafebeefULL);

  // 1. af3Summary: standard, interleaved chains, extra nested JSON, null in atom_plddts, duplicate keys, empty, error cases
  const std::string sumPath = (dir / "s.json").string();
  writeFile(sumPath,
            "{\"ptm\": 0.85, \"iptm\": 0.72, \"ranking_score\": 0.75, \"fraction_disordered\": 0.02, \"has_clash\": false, "
            "\"chain_ptm\": [0.88, 0.81], \"chain_pair_iptm\": [[0.88, 0.72], [0.72, 0.81]], "
            "\"chain_pair_pae_min\": [[0.76, 1.25], [1.31, 0.78]]}\n");
  const std::map<std::string, std::string> named = {{"A", "H"}, {"B", "L"}};

  // 1a. Standard + extra nested fields
  {
    const std::string cp = (dir / "c_std.json").string();
    writeFile(cp, buildAf3ConfJson(37, 23, rng, true));
    diffs += compareSummaries(refAf3Summary(sumPath, cp, named), rfd4p::oracle::af3Summary(sumPath, cp, named), "af3_std");
  }
  // 1b. Interleaved token_chain_ids + escaped string + negative/sci numbers + extra atoms from unknown chain
  {
    const std::string cp = (dir / "c_inter.json").string();
    writeFile(cp,
              "{\"atom_chain_ids\":[\"A\",\"B\",\"Z\",\"A\"],\"atom_plddts\":[91.25,80.5,70.0,88.75],"
              "\"token_chain_ids\":[\"A\",\"B\",\"A\",\"B\"],"
              "\"pae\":[[0.5,1.25e1,2.0,3.5],[4.0,0.25,5.5,6.0],[2.25,7.0,0.75,8.5],[9.0,1.5,10.25,0.0]]}");
    diffs += compareSummaries(refAf3Summary(sumPath, cp, named), rfd4p::oracle::af3Summary(sumPath, cp, named), "af3_inter");
  }
  // 1c. Fallback triggers: null in atom_plddts, duplicate keys, empty pae
  {
    const std::string cp = (dir / "c_null.json").string();
    writeFile(cp, "{\"atom_chain_ids\":[\"A\",\"B\"],\"atom_plddts\":[null,80.5],\"token_chain_ids\":[\"A\",\"B\"],"
                  "\"pae\":[[1.0,2.0],[3.0,4.0]]}");
    diffs += compareSummaries(refAf3Summary(sumPath, cp, named), rfd4p::oracle::af3Summary(sumPath, cp, named), "af3_null");
  }
  {
    const std::string cp = (dir / "c_dup.json").string();
    writeFile(cp, "{\"atom_chain_ids\":[\"A\"],\"atom_plddts\":[50.0],\"atom_plddts\":[90.0],"
                  "\"token_chain_ids\":[\"A\"],\"pae\":[[1.0]],\"pae\":[[5.5]]}");
    diffs += compareSummaries(refAf3Summary(sumPath, cp, named), rfd4p::oracle::af3Summary(sumPath, cp, named), "af3_dup");
  }
  {
    const std::string cp = (dir / "c_empty.json").string();
    writeFile(cp, "{\"atom_chain_ids\":[],\"atom_plddts\":[],\"token_chain_ids\":[],\"pae\":[]}");
    diffs += compareSummaries(refAf3Summary(sumPath, cp, named), rfd4p::oracle::af3Summary(sumPath, cp, named), "af3_empty");
  }
  // 1d. Invalid JSON & missing pae must throw identically
  const auto nested = [](size_t arrays) {
    // One outer object, the arrays and one inner object.
    return std::string(R"({"pae":[],"extra":)") + std::string(arrays, '[') +
           R"({"x":-1.7e+308})" + std::string(arrays, ']') + "}";
  };
  {
    const std::string cp = (dir / "c_depth.json").string();
    writeFile(cp, nested(254));
    diffs += compareSummaries(refAf3Summary(sumPath, cp, named), rfd4p::oracle::af3Summary(sumPath, cp, named), "af3_depth256");
  }
  for (const auto& badJson : std::vector<std::string>{
           R"({"atom_plddts":[1.0]})", R"({"pae":[[1.0,]})", R"({"pae":[[1.0]]} trailing)",
           R"({"pae":[[1,2],[3,4]],"token_chain_ids":["A","B"])",
           R"({"pae":[],"extra":[1e999]})", R"({"pae":[],"extra":NaN})",
           std::string(R"({"pae":[],"extra":)") + std::string(309, '9') + "}", nested(255)}) {
    const std::string cp = (dir / "c_bad.json").string();
    writeFile(cp, badJson);
    bool rThrew = false, oThrew = false;
    try { (void)refAf3Summary(sumPath, cp, named); } catch (const std::runtime_error&) { rThrew = true; }
    try { (void)rfd4p::oracle::af3Summary(sumPath, cp, named); } catch (const std::runtime_error&) { oThrew = true; }
    if (!rThrew || !oThrew) { ++diffs; std::fprintf(stderr, "DIFF af3 badJson throw: ref=%d opt=%d\n", (int)rThrew, (int)oThrew); }
  }
  // The old reader silently reshaped ragged data. Refuse it in both the fast
  // path and the fallback (a null pLDDT forces the latter).
  for (const char* badShape : {
           R"({"pae":[[1],[2,3,4]],"token_chain_ids":["A","B"]})",
           R"({"token_chain_ids":["A","B"],"pae":[[1,2,3,4]]})",
           R"({"atom_plddts":[null],"atom_chain_ids":["A"],"token_chain_ids":["A","B"],"pae":[[1],[2,3,4]]})"}) {
    const std::string cp = (dir / "c_shape.json").string();
    writeFile(cp, badShape);
    try {
      (void)rfd4p::oracle::af3Summary(sumPath, cp, named);
      ++diffs; std::fprintf(stderr, "accepted invalid PAE shape: %s\n", badShape);
    } catch (const std::runtime_error&) {}
  }

  // 2. af2Summary: monomer (iptm null + omitted), 2-chain asymmetric, 4-chain, non-finite logits, fallback JSON
  auto runAf2Case = [&](const char* tag, const std::vector<std::string>& chains, const std::vector<int>& lengths,
                        int iptmMode, bool injectNan, bool dupKey) {
    size_t n = 0;
    for (int l : lengths) n += (size_t)l;
    const std::string baseRef = (dir / (std::string(tag) + "_ref")).string();
    const std::string baseOpt = (dir / (std::string(tag) + "_opt")).string();
    std::string raw = "{\"plddt\": [";
    char buf[32];
    for (size_t i = 0; i < n; ++i) { std::snprintf(buf, sizeof buf, "%.9g", rng.f32(40.f, 99.f)); raw += (i ? ", " : "") + std::string(buf); }
    raw += "], \"pae\": [";
    for (size_t k = 0; k < n * n; ++k) { std::snprintf(buf, sizeof buf, "%.9g", rng.f32(0.f, 31.75f)); raw += (k ? ", " : "") + std::string(buf); }
    raw += "], \"ptm\": 0.812345";
    if (dupKey) raw += ", \"ptm\": 0.912345";
    if (iptmMode == 0) raw += ", \"iptm\": 0.654321";
    else if (iptmMode == 1) raw += ", \"iptm\": null";
    raw += "}\n";
    std::vector<float> logits(n * n * 64);
    for (float& v : logits) v = rng.f32(-10.f, 4.f);
    if (injectNan && n >= 2) {
      logits[0 * 64 + 7] = std::numeric_limits<float>::quiet_NaN();
      logits[(n * n - 1) * 64 + 3] = std::numeric_limits<float>::infinity();
      if (n >= 3) {
        logits[(n + 1) * 64 + 5] = -std::numeric_limits<float>::infinity();
        std::fill_n(logits.data() + (2 * n) * 64, 64, -std::numeric_limits<float>::infinity());
      }
    }
    for (const std::string& b : {baseRef, baseOpt}) {
      writeFile(b + "_model_raw_confidences.json", raw);
      FILE* f = std::fopen((b + "_model_pae_logits.f32").c_str(), "wb");
      std::fwrite(logits.data(), 4, logits.size(), f);
      std::fclose(f);
    }
    auto sr = refAf2Summary(baseRef, chains, lengths, lengths.size() > 1 ? "model_1_multimer_v3" : "model_1_ptm");
    auto so = rfd4p::oracle::af2Summary(baseOpt, chains, lengths, lengths.size() > 1 ? "model_1_multimer_v3" : "model_1_ptm");
    diffs += compareSummaries(sr, so, tag);
    const std::string jr = refReadText(baseRef + "_summary_confidences.json");
    const std::string jo = rfd4p::oracle::readText(baseOpt + "_summary_confidences.json");
    if (jr != jo) { ++diffs; std::fprintf(stderr, "DIFF %s summary json mismatch\n", tag); }
  };
  runAf2Case("af2_mono_null", {"A"}, {29}, 1, false, false);
  runAf2Case("af2_mono_omit", {"A"}, {17}, 2, false, false);
  runAf2Case("af2_ppi", {"A", "B"}, {23, 11}, 0, false, false);
  runAf2Case("af2_4chain", {"A", "B", "C", "D"}, {7, 5, 11, 9}, 0, false, false);
  runAf2Case("af2_nan", {"A", "B"}, {9, 7}, 0, true, false);
  runAf2Case("af2_dup", {"A", "B"}, {7, 5}, 0, false, true);
  // Pair lengths 127/128/129 exercise both reduction paths and both mask orders.
  runAf2Case("af2_pair_bounds", {"A", "B", "C"}, {63, 64, 65}, 0, false, false);
  runAf2Case("af2_short_chains", {"A", "B", "C", "D"}, {1, 7, 8, 9}, 0, true, false);
  runAf2Case("af2_first_nan", {"A", "B"}, {1, 9}, 0, true, false);
  runAf2Case("af2_all_nan", {"A", "B"}, {1, 1}, 0, true, false);
  runAf2Case("af2_one", {"A"}, {1}, 2, false, false);

  const std::string base = (dir / "af2_short").string();
  auto expectFailure = [&](int residues, const char* reason) {
    try {
      (void)rfd4p::oracle::af2Summary(base, {"A"}, {residues}, "model_1_ptm");
    } catch (const std::runtime_error& e) {
      if (std::strstr(e.what(), reason)) return;
    }
    ++diffs;
    std::fprintf(stderr, "DIFF expected refusal for %d residues (%s)\n", residues, reason);
  };
  std::string oversized = R"({"plddt":[0)";
  for (int i = 1; i < 3073; ++i) oversized += ",0";
  writeFile(base + "_model_raw_confidences.json", oversized + R"(],"pae":[],"ptm":0})");
  expectFailure(3073, "exceeding the largest AF2 bucket");
  writeFile(base + "_model_raw_confidences.json", R"({"plddt":[90,80],"pae":[0,1,2,3],"ptm":0})");
  expectFailure(2, "cannot read");
  writeFile(base + "_model_pae_logits.f32", std::string(2 * 2 * 64 * sizeof(float) - 1, '\0'));
  expectFailure(2, "cannot read");

  return diffs;
}

void runBench(const fs::path& dir) {
  Rng rng(0x20261228ULL);
  auto msSince = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };

  // ABBA helper: returns median of 2 paired A/B bursts (short <= 2s each)
  auto abba = [&](const char* label, auto fnRef, auto fnOpt) {
    // Warmup
    volatile double sink = fnRef() + fnOpt();
    (void)sink;
    double a1, b1, b2, a2;
    { auto t0 = std::chrono::steady_clock::now(); volatile double v = fnRef(); (void)v; a1 = msSince(t0); }
    { auto t0 = std::chrono::steady_clock::now(); volatile double v = fnOpt(); (void)v; b1 = msSince(t0); }
    { auto t0 = std::chrono::steady_clock::now(); volatile double v = fnOpt(); (void)v; b2 = msSince(t0); }
    { auto t0 = std::chrono::steady_clock::now(); volatile double v = fnRef(); (void)v; a2 = msSince(t0); }
    const double refMs = 0.5 * (a1 + a2), optMs = 0.5 * (b1 + b2);
    std::printf("BENCH %-34s ref=%7.2f ms  opt=%7.2f ms  speedup=%5.2fx  saved=%6.2f ms\n",
                label, refMs, optMs, refMs / std::max(optMs, 1e-9), refMs - optMs);
  };

  // 1. predictedTmScore N=512 PPI (400 + 112)
  {
    const size_t N = 512;
    std::vector<float> logits(N * N * 64);
    for (float& v : logits) v = rng.f32(-10.f, 2.f);
    std::vector<int> idx(N), asym(N);
    for (size_t i = 0; i < N; ++i) { idx[i] = (int)i; asym[i] = i < 400 ? 0 : 1; }
    abba("predictedTmScore(512, 400+112)",
         [&] { return refPredictedTmScore(logits, N, idx, &asym); },
         [&] { return rfd4p::oracle::predictedTmScore(logits, N, idx, &asym); });
  }

  // 2. af2Summary N=512 PPI (400 + 112)
  {
    const size_t N = 512;
    const std::string base = (dir / "bench_af2").string();
    std::string raw;
    raw.reserve(3 * 1024 * 1024);
    char buf[32];
    raw += "{\"plddt\": [";
    for (size_t i = 0; i < N; ++i) { std::snprintf(buf, sizeof buf, "%.9g", rng.f32(50.f, 99.f)); raw += (i ? ", " : "") + std::string(buf); }
    raw += "], \"pae\": [";
    for (size_t k = 0; k < N * N; ++k) { std::snprintf(buf, sizeof buf, "%.9g", rng.f32(0.f, 31.75f)); raw += (k ? ", " : "") + std::string(buf); }
    raw += "], \"ptm\": 0.85, \"iptm\": 0.72}\n";
    writeFile(base + "_model_raw_confidences.json", raw);
    std::vector<float> logits(N * N * 64);
    for (float& v : logits) v = rng.f32(-10.f, 2.f);
    {
      FILE* f = std::fopen((base + "_model_pae_logits.f32").c_str(), "wb");
      std::fwrite(logits.data(), 4, logits.size(), f);
      std::fclose(f);
    }
    abba("af2Summary(512, 400+112)",
         [&] { return refAf2Summary(base, {"A", "B"}, {400, 112}, "model_1_multimer_v3").pairIptm[0][1]; },
         [&] { return rfd4p::oracle::af2Summary(base, {"A", "B"}, {400, 112}, "model_1_multimer_v3").pairIptm[0][1]; });
  }

  // 3. af3Summary N=1000 PPI (800 + 200)
  {
    const std::string sp = (dir / "bench_s.json").string();
    const std::string cp = (dir / "bench_c.json").string();
    writeFile(sp, "{\"ptm\": 0.85, \"iptm\": 0.72, \"ranking_score\": 0.75, \"fraction_disordered\": 0.02, \"has_clash\": false, "
                  "\"chain_ptm\": [0.88, 0.81], \"chain_pair_iptm\": [[0.88, 0.72], [0.72, 0.81]], "
                  "\"chain_pair_pae_min\": [[0.76, 1.25], [1.31, 0.78]]}\n");
    writeFile(cp, buildAf3ConfJson(1000, 800, rng, false));
    const std::map<std::string, std::string> named = {{"A", "A"}, {"B", "B"}};
    abba("af3Summary(1000, 800+200)",
         [&] { return refAf3Summary(sp, cp, named).pairPae[0][1]; },
         [&] { return rfd4p::oracle::af3Summary(sp, cp, named).pairPae[0][1]; });
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  const fs::path dir = fs::temp_directory_path() / ("lf_oracle_perf_parity_" + std::to_string((unsigned long long)getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  int diffs = 0;
  diffs += testPredictedTmParity();
  diffs += testSummariesParity(dir);
  std::printf("oracle_perf_parity_test: DIFFS=%d\n", diffs);
  if (diffs == 0 && bench) runBench(dir);

  fs::remove_all(dir, ec);
  return diffs == 0 ? 0 : 1;
}
