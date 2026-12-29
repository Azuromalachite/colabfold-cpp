// Bit-exact parity and matched-flag ABBA benchmark for featurise/constraints.h.
// Default run: fast parity + edge-case + fuzz suite (< 1 s).
// Pass --bench to also run short ABBA timings on realistic N=256..2000 workloads.
#include "constraints.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ref_baseline {

using lf::CC_BINDER_POCKET;
using lf::CC_CONTACT;
using lf::CC_POCKET_BINDER;
using lf::CC_UNSELECTED;
using lf::CC_UNSPECIFIED;
using lf::Constraint;
using lf::ConstraintTokens;
using lf::ContactTable;
using lf::ResolvedEnd;

inline void boltz2ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                     std::vector<int>& classes, std::vector<float>& threshold) {
  int n = t.tokens;
  classes.assign((size_t)n * (size_t)n, CC_UNSELECTED);
  threshold.assign((size_t)n * (size_t)n, 0.f);
  auto set = [&](int i, int j, int c, double d) {
    classes[(size_t)i * (size_t)n + (size_t)j] = c;
    threshold[(size_t)i * (size_t)n + (size_t)j] = (float)d;
  };
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Pocket) continue;
    std::string where = "constraints[" + std::to_string(k) + "] pocket";
    auto binder = lf::binderTokens(t, cs[k].binder, where);
    for (const auto& end : cs[k].contacts)
      for (int p : lf::boltzTokens(t, end, where))
        for (int b : binder) {
          set(b, p, CC_BINDER_POCKET, cs[k].maxDistance);
          set(p, b, CC_POCKET_BINDER, cs[k].maxDistance);
        }
  }
  for (size_t k = 0; k < cs.size(); ++k) {
    if (cs[k].kind != Constraint::Contact) continue;
    int i = lf::boltzTokens(t, cs[k].token1, "constraints[" + std::to_string(k) + "] token1")[0];
    int j = lf::boltzTokens(t, cs[k].token2, "constraints[" + std::to_string(k) + "] token2")[0];
    set(i, j, CC_CONTACT, cs[k].maxDistance);
    set(j, i, CC_CONTACT, cs[k].maxDistance);
  }
  bool all = true;
  for (int c : classes) if (c != CC_UNSELECTED) { all = false; break; }
  if (all) std::fill(classes.begin(), classes.end(), CC_UNSPECIFIED);
}

inline void boltz2ForcePairs(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                             std::vector<float>& pairs, std::vector<float>& threshold,
                             std::vector<float>& group, std::vector<float>& negation) {
  pairs.clear(); threshold.clear(); group.clear(); negation.clear();
  int unionIndex = 0;
  auto product = [&](int i, int j, double d) {
    for (int a : t.atomSlots[i])
      for (int b : t.atomSlots[j]) {
        pairs.push_back((float)a); pairs.push_back((float)b);
        threshold.push_back((float)d); group.push_back((float)unionIndex); negation.push_back(1.f);
      }
    ++unionIndex;
  };
  for (size_t k = 0; k < cs.size(); ++k) {
    if (!cs[k].force) continue;
    const std::string where = "constraints[" + std::to_string(k) + "]";
    if (cs[k].kind == Constraint::Pocket) {
      const std::vector<int> binder = lf::binderTokens(t, cs[k].binder, where + " pocket");
      std::vector<int> binderAtoms;
      for (int b : binder) binderAtoms.insert(binderAtoms.end(), t.atomSlots[b].begin(), t.atomSlots[b].end());
      if (binderAtoms.empty()) throw std::runtime_error(where + ": a forced pocket's binder chain has no atom");
      std::vector<char> wanted((size_t)t.tokens, 0);
      for (const auto& end : cs[k].contacts)
        for (int p : lf::boltzTokens(t, end, where + " pocket")) wanted[(size_t)p] = 1;
      for (int p = 0; p < t.tokens; ++p) {
        if (!wanted[(size_t)p]) continue;
        if (t.atomSlots[p].empty()) throw std::runtime_error(where + ": a forced pocket names a token with no atom");
        for (int a : binderAtoms)
          for (int b : t.atomSlots[p]) {
            pairs.push_back((float)a); pairs.push_back((float)b);
            threshold.push_back((float)cs[k].maxDistance);
            group.push_back((float)unionIndex); negation.push_back(1.f);
          }
        ++unionIndex;
      }
      continue;
    }
    const int i = lf::boltzTokens(t, cs[k].token1, where + " token1")[0];
    const int j = lf::boltzTokens(t, cs[k].token2, where + " token2")[0];
    if (t.atomSlots[i].empty() || t.atomSlots[j].empty())
      throw std::runtime_error(where + ": a forced contact names a token with no atom");
    product(i, j, cs[k].maxDistance);
  }
}

inline void chai1ConstraintFeatures(const ConstraintTokens& t, const std::vector<Constraint>& cs,
                                    std::vector<float>& contact, std::vector<float>& pocket) {
  int n = t.tokens;
  static const std::string letters = "ARNDCQEGHILKMFPSTWYVX";
  auto residue = [&](const ResolvedEnd& end, const std::string& where) {
    if (end.hasAtom && !end.atom.empty())
      throw std::runtime_error(where + " " + lf::describeEnd(end) + ": chai1 conditions residues, not atoms");
    if (end.asym < 0 || end.asym >= t.polymerChains || end.asym >= (int)t.chains.size() ||
        (end.asym < (int)t.chainKinds.size() && t.chainKinds[end.asym] != "protein"))
      throw std::runtime_error(where + " " + lf::describeEnd(end) + ": chai1 restrains protein residues only (a ligand only as a binder)");
    const std::string& seq = t.chains[end.asym];
    if (end.residue < 1 || end.residue > (int)seq.size() || letters.find(seq[end.residue - 1]) == std::string::npos)
      throw std::runtime_error(where + " " + lf::describeEnd(end) + ": chai1 restrains standard residues only");
    std::vector<int> hit;
    for (int i = 0; i < n; ++i) if (t.asym[i] == end.asym && t.residue[i] == end.residue) hit.push_back(i);
    if (hit.size() != 1)
      throw std::runtime_error(where + " " + lf::describeEnd(end) + ": chai1 wants a residue of exactly one token, found "
                               + std::to_string(hit.size()));
    return hit[0];
  };
  contact.assign((size_t)n * (size_t)n, -1.f);
  pocket.assign((size_t)n * (size_t)n, -1.f);
  for (size_t k = 0; k < cs.size(); ++k) {
    std::string where = "constraints[" + std::to_string(k) + "]";
    if (cs[k].kind == Constraint::Contact) {
      int i = residue(cs[k].token1, where + " token1"), j = residue(cs[k].token2, where + " token2");
      contact[(size_t)i * (size_t)n + (size_t)j] = (float)cs[k].maxDistance;
    } else {
      auto binder = lf::binderTokens(t, cs[k].binder, where + " pocket");
      for (const auto& end : cs[k].contacts) {
        int p = residue(end, where + " pocket");
        for (int b : binder) pocket[(size_t)p * (size_t)n + (size_t)b] = (float)cs[k].maxDistance;
      }
    }
  }
}

inline ContactTable boltz2ContactTable(const std::vector<float>& classes, const std::vector<float>& threshold,
                                       const float* fourierW, const float* fourierB, const float* encoderW,
                                       const float* encoderB, const float* unspecified, const float* unselected, int C) {
  ContactTable out;
  std::map<std::pair<int, float>, int> keys;
  std::vector<std::pair<int, float>> rows;
  out.index.resize(classes.size());
  for (size_t p = 0; p < classes.size(); ++p) {
    int cls = (int)classes[p];
    float d = cls >= 2 ? threshold[p] : 0.f;
    auto key = std::make_pair(cls, d);
    auto it = keys.find(key);
    int at;
    if (it == keys.end()) { at = (int)rows.size(); keys[key] = at; rows.push_back(key); } else at = it->second;
    out.index[p] = (float)at;
  }
  out.entries = (int)rows.size();
  out.table.assign((size_t)rows.size() * (size_t)C, 0.f);
  for (size_t r = 0; r < rows.size(); ++r) {
    auto [cls, d] = rows[r];
    float* o = out.table.data() + r * (size_t)C;
    if (cls < 0) continue;
    if (cls == CC_UNSPECIFIED) { for (int c = 0; c < C; ++c) o[c] = unspecified[c]; continue; }
    if (cls == CC_UNSELECTED) { for (int c = 0; c < C; ++c) o[c] = unselected[c]; continue; }
    if (cls < 2 || cls > 4)
      throw std::runtime_error("boltz2ContactTable: unexpected contact class " + std::to_string(cls));
    double tn = ((double)d - 4) / 16;
    std::vector<double> x((size_t)(4 + C), 0.0);
    x[(size_t)(cls - 2)] = 1; x[3] = tn;
    for (int k = 0; k < C; ++k) x[(size_t)(4 + k)] = std::cos(2 * M_PI * (tn * fourierW[k] + fourierB[k]));
    for (int c = 0; c < C; ++c) {
      double sum = encoderB[c];
      for (int k = 0; k < 4 + C; ++k) if (x[(size_t)k] != 0) sum += x[(size_t)k] * encoderW[(size_t)k * (size_t)C + (size_t)c];
      o[c] = (float)sum;
    }
  }
  return out;
}

inline ContactTable chai1RestraintTable(const std::vector<float>& contact, const std::vector<float>& pocket,
                                        const float* weights, int C) {
  ContactTable out;
  auto rbf = [](double d, double lo, double hi, double* f) {
    for (int k = 0; k < 7; ++k) f[k] = 0;
    if (d == -1) return;
    double sigma = (hi - lo) / 5;
    for (int k = 0; k < 6; ++k) {
      double x = std::min(std::pow((lo + k * sigma - d) / sigma, 2.0), 16.0);
      f[k] = x == 16 ? 0 : std::exp(-x);
    }
    f[6] = -1;
  };
  std::map<std::pair<float, float>, int> keys{{{-1.f, -1.f}, 0}};
  std::vector<std::pair<float, float>> rows{{-1.f, -1.f}};
  out.index.resize(contact.size());
  for (size_t p = 0; p < contact.size(); ++p) {
    auto key = std::make_pair(contact[p], pocket[p]);
    auto it = keys.find(key);
    int at;
    if (it == keys.end()) { at = (int)rows.size(); keys[key] = at; rows.push_back(key); } else at = it->second;
    out.index[p] = (float)at;
  }
  out.entries = (int)rows.size();
  out.table.assign((size_t)rows.size() * (size_t)C, 0.f);
  for (size_t r = 1; r < rows.size(); ++r) {
    double f[14];
    rbf(rows[r].first, 6, 30, f);
    rbf(rows[r].second, 6, 20, f + 7);
    for (int c = 0; c < C; ++c) {
      double sum = 0;
      for (int k = 0; k < 14; ++k) sum += f[k] * weights[(size_t)k * (size_t)C + (size_t)c];
      out.table[r * (size_t)C + (size_t)c] = (float)sum;
    }
  }
  return out;
}

}  // namespace ref_baseline

namespace {

template <class T>
int diffVecBytes(const std::vector<T>& a, const std::vector<T>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "DIFF %s: size mismatch (%zu vs %zu)\n", label, a.size(), b.size());
    return 1;
  }
  if (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
    int diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
        if (diffs < 5) {
          uint32_t ua = 0, ub = 0;
          if constexpr (sizeof(T) == 4) {
            std::memcpy(&ua, &a[i], 4);
            std::memcpy(&ub, &b[i], 4);
          }
          std::fprintf(stderr, "DIFF %s[%zu]: bits 0x%08x vs 0x%08x\n", label, i, ua, ub);
        }
        ++diffs;
      }
    }
    return diffs;
  }
  return 0;
}

int diffContactTable(const lf::ContactTable& got, const lf::ContactTable& ref, const char* label) {
  int d = 0;
  if (got.entries != ref.entries) {
    std::fprintf(stderr, "DIFF %s: entries %d vs %d\n", label, got.entries, ref.entries);
    ++d;
  }
  d += diffVecBytes(got.index, ref.index, label);
  d += diffVecBytes(got.table, ref.table, label);
  return d;
}

struct MockBatch {
  int tokens = 0, dense = 0;
  std::vector<std::string> chains, chainKinds;
  std::vector<int> residueIndex, asymId;
  std::vector<float> refMask;
  struct Span { int from = 0; std::vector<std::string> atomNames; };
  std::vector<Span> ligandSpans;
};

struct Weights {
  std::vector<float> fw, fb, ew, eb, unspec, unsel, chaiW;
  void init(int C, uint32_t seed, bool withSpecial = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    fw.resize((size_t)C); fb.resize((size_t)C);
    ew.resize((size_t)(4 + C) * (size_t)C); eb.resize((size_t)C);
    unspec.resize((size_t)C); unsel.resize((size_t)C);
    chaiW.resize((size_t)14 * (size_t)C);
    for (auto* v : {&fw, &fb, &ew, &eb, &unspec, &unsel, &chaiW})
      for (float& x : *v) x = dist(rng);
    if (withSpecial && C >= 4) {
      unspec[0] = -0.0f;
      unsel[1] = std::numeric_limits<float>::infinity();
      eb[2] = -0.0f;
      ew[0] = std::numeric_limits<float>::quiet_NaN();
      chaiW[3] = std::numeric_limits<float>::quiet_NaN();
      chaiW[0] = -0.0f;
      chaiW[C] = std::numeric_limits<float>::infinity();
    }
  }
};

lf::ConstraintTokens makeTokens(int nProtA, int nProtB, int nLigAtoms, bool nonMonotonic = false,
                                int sparseAsymOffset = 0, bool withDead = false) {
  lf::ConstraintTokens t;
  const std::string aa = "ARNDCQEGHILKMFPSTWYV";
  std::string seqA((size_t)nProtA, 'A'), seqB((size_t)nProtB, 'A');
  for (int i = 0; i < nProtA; ++i) seqA[(size_t)i] = aa[(size_t)(i % 20)];
  for (int i = 0; i < nProtB; ++i) seqB[(size_t)i] = aa[(size_t)((i * 7 + 3) % 20)];
  t.chains = {seqA, seqB};
  t.chainKinds = {"protein", "protein"};
  t.polymerChains = 2;

  int total = nProtA + nProtB + nLigAtoms + (withDead ? 2 : 0);
  t.tokens = total;
  t.asym.reserve((size_t)total);
  t.residue.reserve((size_t)total);
  t.ligandAtom.reserve((size_t)total);
  t.atomSlots.resize((size_t)total);

  int tok = 0;
  for (int i = 0; i < nProtA; ++i) {
    int r = nonMonotonic ? (nProtA - i) : (i + 1);
    t.asym.push_back(0);
    t.residue.push_back(r);
    t.ligandAtom.push_back("");
    for (int s = 0; s < 4; ++s) t.atomSlots[(size_t)tok].push_back(tok * 24 + s);
    ++tok;
  }
  if (withDead) {
    t.asym.push_back(-1); t.residue.push_back(1); t.ligandAtom.push_back("");
    ++tok;
  }
  for (int i = 0; i < nProtB; ++i) {
    t.asym.push_back(1);
    t.residue.push_back(i + 1);
    t.ligandAtom.push_back("");
    for (int s = 0; s < 5; ++s) t.atomSlots[(size_t)tok].push_back(tok * 24 + s);
    ++tok;
  }
  const int ligAsym = 2 + sparseAsymOffset;
  for (int i = 0; i < nLigAtoms; ++i) {
    t.asym.push_back(ligAsym);
    t.residue.push_back(1);
    t.ligandAtom.push_back("C" + std::to_string(i + 1));
    t.atomSlots[(size_t)tok].push_back(tok * 24);
    ++tok;
  }
  if (withDead) {
    t.asym.push_back(-1); t.residue.push_back(2); t.ligandAtom.push_back("");
    ++tok;
  }
  return t;
}

int testEdgeCasesAndFuzz() {
  int diffs = 0;

  // 1. boltz2ContactTable: lengths 0..65, all class patterns, -0.0f/+0.0f/subnormals/Inf/NaN weights, >16 unique keys
  for (int C : {0, 1, 7, 16, 128}) {
    Weights w;
    w.init(C, 12345u + (uint32_t)C, /*withSpecial=*/(C == 16));

    // Empty and small lengths
    for (size_t len : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(7), size_t(8), size_t(9),
                       size_t(15), size_t(16), size_t(17), size_t(31), size_t(32), size_t(33), size_t(65)}) {
      std::vector<float> cls(len, 1.f), thr(len, 0.f);
      auto g = lf::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      auto r = ref_baseline::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      diffs += diffContactTable(g, r, "boltz2_all1");

      std::fill(cls.begin(), cls.end(), 0.f);
      // Also test empty threshold vector when all cls < 2 (must never read threshold)
      std::vector<float> emptyThr;
      g = lf::boltz2ContactTable(cls, emptyThr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      r = ref_baseline::boltz2ContactTable(cls, emptyThr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      diffs += diffContactTable(g, r, "boltz2_all0_emptyThr");
    }

    // Special IEEE-754 floats, fractional classes, negative classes, hot-class transitions, non-zero hot slot
    {
      std::vector<float> cls = {
          2.f, -0.0f, 0.0f, 1.0f, 1.9f, 0.5f, -3.f, -1.f,
          3.f, 4.f, 2.f, 2.f, 3.f, 4.f, 4.f, 2.f,
          1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
          1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
          0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
          0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
          2.7f, 3.2f, 4.1f
      };
      std::vector<float> thr(cls.size(), 6.0f);
      thr[0] = -0.0f;
      thr[8] = +0.0f;
      thr[9] = 4.0f;  // tn == 0.0 exact!
      thr[10] = +0.0f;  // matches thr[0] == -0.0f!
      thr[11] = std::numeric_limits<float>::denorm_min();
      thr[12] = -std::numeric_limits<float>::denorm_min();
      thr[13] = std::numeric_limits<float>::infinity();
      thr[14] = -std::numeric_limits<float>::infinity();
      thr[15] = 1e30f;
      thr[48] = 8.5f;
      thr[49] = 12.25f;
      thr[50] = 6.0f;
      auto g = lf::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      auto r = ref_baseline::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      diffs += diffContactTable(g, r, "boltz2_special");
    }

    // Many unique keys (exercises std::map fallback alongside hot background slots)
    {
      const size_t n = 500;
      std::vector<float> cls(n, 1.f), thr(n, 0.f);
      for (size_t i = 0; i < n; ++i) {
        if (i % 3 == 0) {
          cls[i] = (float)(2 + (i % 3));
          thr[i] = 4.0f + 0.125f * (float)(i % 120);
        } else if (i % 11 == 0) {
          cls[i] = 0.f;
        }
      }
      auto g = lf::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      auto r = ref_baseline::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      diffs += diffContactTable(g, r, "boltz2_many_keys");
    }

    // NaN threshold check (no crash, propagates NaN cleanly)
    if (C > 0) {
      std::vector<float> cls = {1.f, 2.f, 2.f, 1.f};
      std::vector<float> thr = {0.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(), 0.f};
      auto g = lf::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      if (g.entries != 2 || g.index[1] != 1.f || g.index[2] != 1.f || !std::isnan(g.table[(size_t)C])) {
        std::fprintf(stderr, "DIFF boltz2_nan_thr: unexpected NaN handling\n");
        ++diffs;
      }
    }

    // 2. chai1RestraintTable: empty, small, special floats, > 16 unique keys
    for (size_t len : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(9), size_t(17), size_t(65)}) {
      std::vector<float> c(len, -1.f), p(len, -1.f);
      auto g = lf::chai1RestraintTable(c, p, w.chaiW.data(), C);
      auto r = ref_baseline::chai1RestraintTable(c, p, w.chaiW.data(), C);
      diffs += diffContactTable(g, r, "chai1_all_neg1");
    }
    {
      std::vector<float> c = {
          -1.f, -1.f, -0.0f, +0.0f, 6.f, 12.f, 30.f, 100.f,
          -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
          std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity(), 8.5f, 8.5f
      };
      std::vector<float> p = {
          -1.f, 6.f, -1.f, -1.f, -0.0f, +0.0f, 20.f, 50.f,
          -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
          -1.f, 10.f, 10.f, 12.f, 12.f
      };
      auto g = lf::chai1RestraintTable(c, p, w.chaiW.data(), C);
      auto r = ref_baseline::chai1RestraintTable(c, p, w.chaiW.data(), C);
      diffs += diffContactTable(g, r, "chai1_special");
    }
    {
      const size_t n = 500;
      std::vector<float> c(n, -1.f), p(n, -1.f);
      for (size_t i = 0; i < n; ++i) {
        if (i % 4 == 0) c[i] = 6.0f + 0.25f * (float)(i % 90);
        if (i % 5 == 0) p[i] = 5.0f + 0.5f * (float)(i % 40);
      }
      auto g = lf::chai1RestraintTable(c, p, w.chaiW.data(), C);
      auto r = ref_baseline::chai1RestraintTable(c, p, w.chaiW.data(), C);
      diffs += diffContactTable(g, r, "chai1_many_keys");
    }
    if (C > 0) {
      std::vector<float> c = {-1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
      std::vector<float> p = {-1.f, -1.f, -1.f};
      auto g = lf::chai1RestraintTable(c, p, w.chaiW.data(), C);
      if (g.entries != 2 || g.index[1] != 1.f || g.index[2] != 1.f) {
        std::fprintf(stderr, "DIFF chai1_nan_key: unexpected NaN handling\n");
        ++diffs;
      }
      // Regression: cls == -999 before cache is populated must not hit uninitialized sentinel.
      std::vector<float> clsNeg = {-999.f, 0.f, -999.f};
      std::vector<float> thrNeg = {0.f, 0.f, 0.f};
      auto gn = lf::boltz2ContactTable(clsNeg, thrNeg, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      auto rn = ref_baseline::boltz2ContactTable(clsNeg, thrNeg, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C);
      diffs += diffContactTable(gn, rn, "boltz2_cls_neg999");
    }
    // Regression: embedded NUL in parseConstraintDistView (< 64 and >= 64 branches match strtod *stop == '\0').
    {
      const std::string shortNul(std::string("A1@6.5\0junk", 11));
      const std::string longNul(std::string("A1@6.5") + std::string(1, '\0') + std::string(70, '9'));
      auto ps = lf::constraints_detail::parseConstraintDistView(shortNul);
      auto pl = lf::constraints_detail::parseConstraintDistView(longNul);
      if (!ps || !pl || ps->first != "A1" || pl->first != "A1" || ps->second != 6.5 || pl->second != 6.5) {
        std::fprintf(stderr, "DIFF parseConstraintDistView_embedded_nul\n");
        ++diffs;
      }
    }
  }

  // 3. Randomized fuzz for boltz2ContactTable & chai1RestraintTable
  {
    std::mt19937 rng(20261228u);
    Weights w;
    w.init(32, 999u, false);
    for (int trial = 0; trial < 40; ++trial) {
      const size_t n = (size_t)(rng() % 2000) + 1;
      std::vector<float> cls(n), thr(n), c(n, -1.f), p(n, -1.f);
      const float baseCls = (trial % 3 == 0) ? 0.f : 1.f;
      for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 100;
        if (r < 85) {
          cls[i] = baseCls;
          thr[i] = 0.f;
        } else if (r < 90) {
          cls[i] = (baseCls == 0.f) ? 1.f : 0.f;
          thr[i] = 99.f;
        } else {
          cls[i] = (float)(2 + (rng() % 3));
          thr[i] = 4.0f + 0.5f * (float)(rng() % 40);
        }
        if ((rng() % 20) == 0) c[i] = 6.0f + 0.5f * (float)(rng() % 30);
        if ((rng() % 20) == 0) p[i] = 6.0f + 0.5f * (float)(rng() % 20);
      }
      auto gb = lf::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), 32);
      auto rb = ref_baseline::boltz2ContactTable(cls, thr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), 32);
      diffs += diffContactTable(gb, rb, "fuzz_boltz2");

      auto gc = lf::chai1RestraintTable(c, p, w.chaiW.data(), 32);
      auto rc = ref_baseline::chai1RestraintTable(c, p, w.chaiW.data(), 32);
      diffs += diffContactTable(gc, rc, "fuzz_chai1");
    }
  }

  // 4. Featuriser functions: boltz2ConstraintFeatures, boltz2ForcePairs, chai1ConstraintFeatures
  for (int cfg = 0; cfg < 5; ++cfg) {
    const bool nonMono = (cfg == 1);
    const int sparseOff = (cfg == 2) ? 10000 : 0;
    const bool withDead = (cfg == 3);
    const bool emptyCs = (cfg == 4);
    auto t = makeTokens(40, 30, 12, nonMono, sparseOff, withDead);
    std::vector<lf::Constraint> cs;
    if (!emptyCs) {
      // Pocket 1 (forced)
      lf::Constraint pk;
      pk.kind = lf::Constraint::Pocket;
      pk.binder = 2 + sparseOff;
      pk.maxDistance = 6.5;
      pk.force = true;
      for (int r : {25, 3, 10, 3, 18}) pk.contacts.push_back({0, r, false, ""});
      cs.push_back(pk);

      // Pocket 2 overlapping (unforced)
      lf::Constraint pk2;
      pk2.kind = lf::Constraint::Pocket;
      pk2.binder = 1;
      pk2.maxDistance = 8.0;
      pk2.force = false;
      for (int r : {10, 12}) pk2.contacts.push_back({0, r, false, ""});
      cs.push_back(pk2);

      // Contact overlapping pocket (forced)
      lf::Constraint ct;
      ct.kind = lf::Constraint::Contact;
      ct.token1 = {0, 10, false, ""};
      ct.token2 = {1, 5, false, ""};
      ct.maxDistance = 5.0;
      ct.force = true;
      cs.push_back(ct);

      // Ligand atom contact (Boltz2 only, unforced)
      lf::Constraint ct2;
      ct2.kind = lf::Constraint::Contact;
      ct2.token1 = {0, 15, false, ""};
      ct2.token2 = {2 + sparseOff, 1, true, "C7"};
      ct2.maxDistance = 4.5;
      ct2.force = true;
      cs.push_back(ct2);
    }

    std::vector<int> gCls, rCls;
    std::vector<float> gThr, rThr;
    lf::boltz2ConstraintFeatures(t, cs, gCls, gThr);
    ref_baseline::boltz2ConstraintFeatures(t, cs, rCls, rThr);
    diffs += diffVecBytes(gCls, rCls, "boltz2Feat_cls");
    diffs += diffVecBytes(gThr, rThr, "boltz2Feat_thr");

    std::vector<float> gp, gt, gg, gn, rp, rt, rg, rn;
    lf::boltz2ForcePairs(t, cs, gp, gt, gg, gn);
    ref_baseline::boltz2ForcePairs(t, cs, rp, rt, rg, rn);
    diffs += diffVecBytes(gp, rp, "force_pairs");
    diffs += diffVecBytes(gt, rt, "force_thr");
    diffs += diffVecBytes(gg, rg, "force_grp");
    diffs += diffVecBytes(gn, rn, "force_neg");

    // Chai-1 constraints (protein residues + binder)
    std::vector<lf::Constraint> chaiCs;
    if (!emptyCs) {
      chaiCs.push_back(cs[0]);
      chaiCs.push_back(cs[1]);
      chaiCs.push_back(cs[2]);
    }
    std::vector<float> gc, gpk, rc, rpk;
    lf::chai1ConstraintFeatures(t, chaiCs, gc, gpk);
    ref_baseline::chai1ConstraintFeatures(t, chaiCs, rc, rpk);
    diffs += diffVecBytes(gc, rc, "chai1Feat_c");
    diffs += diffVecBytes(gpk, rpk, "chai1Feat_p");
  }

  // 5. Pocket with empty contacts -> boltz2ConstraintFeatures must produce CC_UNSPECIFIED
  {
    auto t = makeTokens(10, 10, 4);
    lf::Constraint emptyPk;
    emptyPk.kind = lf::Constraint::Pocket;
    emptyPk.binder = 2;
    emptyPk.maxDistance = 6.0;
    std::vector<int> gCls, rCls;
    std::vector<float> gThr, rThr;
    lf::boltz2ConstraintFeatures(t, {emptyPk}, gCls, gThr);
    ref_baseline::boltz2ConstraintFeatures(t, {emptyPk}, rCls, rThr);
    diffs += diffVecBytes(gCls, rCls, "boltz2_emptyPk_cls");
    diffs += diffVecBytes(gThr, rThr, "boltz2_emptyPk_thr");
  }

  // 6. constraintTokens parity (everyAtom = false & true)
  {
    MockBatch b;
    b.tokens = 8; b.dense = 6;
    b.chains = {"ACDE"}; b.chainKinds = {"protein"};
    b.residueIndex = {1, 2, 3, 4, 1, 1, 1, 1};
    b.asymId = {1, 1, 1, 1, 2, 2, 2, 2};
    b.refMask.assign((size_t)b.tokens * (size_t)b.dense, 0.f);
    for (int i = 0; i < 4; ++i) { b.refMask[(size_t)i * 6 + 0] = 1.f; b.refMask[(size_t)i * 6 + 2] = 1.f; }
    for (int i = 4; i < 7; ++i) b.refMask[(size_t)i * 6 + 1] = 1.f;
    // token 7 intentionally dead (all zeros)
    b.ligandSpans.push_back({4, {"C1", "C2", "O1", "N1"}});
    auto t0 = lf::constraintTokens(b, false);
    auto t1 = lf::constraintTokens(b, true);
    if (t0.asym != std::vector<int>({0, 0, 0, 0, 1, 1, 1, -1}) || t1.asym != t0.asym ||
        t1.atomSlots[0] != std::vector<int>({0, 2}) || t1.atomSlots[7].size() != 0 ||
        t1.ligandAtom[5] != "C2") {
      std::fprintf(stderr, "DIFF constraintTokens\n");
      ++diffs;
    }
  }

  // 7. Exception parity checks
  {
    auto t = makeTokens(10, 5, 3);
    auto expectThrowBoth = [&](auto fnOpt, auto fnRef, const char* name) {
      std::string msgOpt, msgRef;
      try { fnOpt(); } catch (const std::runtime_error& e) { msgOpt = e.what(); }
      try { fnRef(); } catch (const std::runtime_error& e) { msgRef = e.what(); }
      if (msgOpt.empty() || msgOpt != msgRef) {
        std::fprintf(stderr, "DIFF throw %s: '%s' vs '%s'\n", name, msgOpt.c_str(), msgRef.c_str());
        ++diffs;
      }
    };
    lf::Constraint badBinder;
    badBinder.kind = lf::Constraint::Pocket; badBinder.binder = 99; badBinder.maxDistance = 6.0;
    expectThrowBoth([&] { std::vector<int> c; std::vector<float> th; lf::boltz2ConstraintFeatures(t, {badBinder}, c, th); },
                    [&] { std::vector<int> c; std::vector<float> th; ref_baseline::boltz2ConstraintFeatures(t, {badBinder}, c, th); },
                    "boltz2_badBinder");
    lf::Constraint badRes;
    badRes.kind = lf::Constraint::Contact; badRes.token1 = {0, 999, false, ""}; badRes.token2 = {1, 1, false, ""};
    expectThrowBoth([&] { std::vector<float> c, p; lf::chai1ConstraintFeatures(t, {badRes}, c, p); },
                    [&] { std::vector<float> c, p; ref_baseline::chai1ConstraintFeatures(t, {badRes}, c, p); },
                    "chai1_badRes");
    Weights w; w.init(4, 7u);
    std::vector<float> badCls = {1.f, 7.f}, badThr = {0.f, 6.f};
    expectThrowBoth([&] { (void)lf::boltz2ContactTable(badCls, badThr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), 4); },
                    [&] { (void)ref_baseline::boltz2ContactTable(badCls, badThr, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), 4); },
                    "boltz2_badClass");
  }

  return diffs;
}

template <class FnA, class FnB>
void runAbba(const char* label, int iters, FnA&& fnRef, FnB&& fnOpt) {
  // Warmup
  fnRef();
  fnOpt();
  std::vector<double> tRef, tOpt;
  tRef.reserve((size_t)iters * 2);
  tOpt.reserve((size_t)iters * 2);
  auto timeMs = [](auto&& fn) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  for (int i = 0; i < iters; ++i) {
    tRef.push_back(timeMs(fnRef));
    tOpt.push_back(timeMs(fnOpt));
    tOpt.push_back(timeMs(fnOpt));
    tRef.push_back(timeMs(fnRef));
  }
  auto med = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const double mRef = med(tRef), mOpt = med(tOpt);
  std::printf("%-38s  ref=%8.3f ms  opt=%8.3f ms  speedup=%6.2fx\n",
              label, mRef, mOpt, mRef / std::max(mOpt, 1e-6));
}

void runBenchmarks() {
  constexpr int C = 128;
  Weights w;
  w.init(C, 42u, false);
  volatile float sink = 0.f;

  for (int N : {256, 512, 1024, 2000}) {
    const int nProtA = N * 6 / 10;
    const int nLig = 32;
    const int nProtB = N - nProtA - nLig;
    auto t = makeTokens(nProtA, nProtB, nLig);

    std::vector<lf::Constraint> cs;
    {
      lf::Constraint pk;
      pk.kind = lf::Constraint::Pocket;
      pk.binder = 2;
      pk.maxDistance = 6.0;
      pk.force = true;
      for (int k = 0; k < 25; ++k) pk.contacts.push_back({0, 1 + (k * nProtA) / 25, false, ""});
      cs.push_back(pk);
      for (int k = 0; k < 20; ++k) {
        lf::Constraint ct;
        ct.kind = lf::Constraint::Contact;
        ct.token1 = {0, 1 + (k * nProtA) / 20, false, ""};
        ct.token2 = {1, 1 + (k * nProtB) / 20, false, ""};
        ct.maxDistance = 6.0 + 2.0 * (k % 3);
        ct.force = (k < 5);
        cs.push_back(ct);
      }
    }

    std::vector<int> clsInt;
    std::vector<float> thrF, chaiC, chaiP;
    lf::boltz2ConstraintFeatures(t, cs, clsInt, thrF);
    std::vector<float> clsF(clsInt.begin(), clsInt.end());
    lf::chai1ConstraintFeatures(t, cs, chaiC, chaiP);

    const int iters = (N >= 2000) ? 3 : (N >= 1024 ? 5 : 9);
    char buf[64];

    std::snprintf(buf, sizeof(buf), "boltz2ContactTable N=%d C=%d", N, C);
    runAbba(buf, iters,
            [&] { auto r = ref_baseline::boltz2ContactTable(clsF, thrF, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C); sink = sink + r.index[0] + r.table[0]; },
            [&] { auto r = lf::boltz2ContactTable(clsF, thrF, w.fw.data(), w.fb.data(), w.ew.data(), w.eb.data(), w.unspec.data(), w.unsel.data(), C); sink = sink + r.index[0] + r.table[0]; });

    std::snprintf(buf, sizeof(buf), "chai1RestraintTable N=%d C=%d", N, C);
    runAbba(buf, iters,
            [&] { auto r = ref_baseline::chai1RestraintTable(chaiC, chaiP, w.chaiW.data(), C); sink = sink + r.index[0] + r.table[0]; },
            [&] { auto r = lf::chai1RestraintTable(chaiC, chaiP, w.chaiW.data(), C); sink = sink + r.index[0] + r.table[0]; });

    if (N >= 512) {
      std::vector<int> c1, c2;
      std::vector<float> th1, th2, ch1, ch2, pk1, pk2;
      std::snprintf(buf, sizeof(buf), "boltz2ConstraintFeatures N=%d", N);
      runAbba(buf, iters,
              [&] { ref_baseline::boltz2ConstraintFeatures(t, cs, c1, th1); sink = sink + (float)c1[0]; },
              [&] { lf::boltz2ConstraintFeatures(t, cs, c2, th2); sink = sink + (float)c2[0]; });

      std::snprintf(buf, sizeof(buf), "chai1ConstraintFeatures N=%d", N);
      runAbba(buf, iters,
              [&] { ref_baseline::chai1ConstraintFeatures(t, cs, ch1, pk1); sink = sink + ch1[0]; },
              [&] { lf::chai1ConstraintFeatures(t, cs, ch2, pk2); sink = sink + ch2[0]; });
    }
  }
  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  const int diffs = testEdgeCasesAndFuzz();
  std::printf("DIFFS=%d\n", diffs);
  if (diffs != 0) return 1;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  }
  if (bench) runBenchmarks();
  return 0;
}
