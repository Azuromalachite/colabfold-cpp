// Standalone strict bit-exact (0-ULP) parity, edge-case fuzz, and 10-cycle ABBA benchmark
// for host postprocessing/alignment/insertion helpers in rfd4p/src/generate.cuh:
//   postprocess, unpackString, eqPacked4, hypot3Exact, canonicalChainKey,
//   matchInsertedAtoms, predictedInsertionMapping, applyInsertion, resolveInsertion,
//   alignToInputFrame.
//
// Compile & run:
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -DRFD4P_GENERATE_HOST_ONLY -D_USE_MATH_DEFINES rfd4p/src/generate_postprocess_perf_parity_test.cpp -o generate_postprocess_test
//   ./generate_postprocess_test --bench
#include "generate.cuh"
#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool sameBitsF(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

bool sameBitsD(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

void checkVecF(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: float vec size got=%zu ref=%zu\n", what, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!sameBitsF(a[i], b[i])) {
      uint32_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], sizeof(ua));
      std::memcpy(&ub, &b[i], sizeof(ub));
      std::fprintf(stderr, "FAIL [%s]: float diff at %zu got=%g (0x%08x) ref=%g (0x%08x)\n",
                   what, i, (double)a[i], ua, (double)b[i], ub);
      std::exit(1);
    }
  }
}

template <typename T>
void checkVecEq(const std::vector<T>& a, const std::vector<T>& b, const char* what) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: vec size got=%zu ref=%zu\n", what, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      std::fprintf(stderr, "FAIL [%s]: diff at index %zu\n", what, i);
      std::exit(1);
    }
  }
}

void packStr(int* dst, int words, const std::string& s) {
  for (int w = 0; w < words; ++w) dst[w] = 0;
  for (size_t k = 0; k < s.size() && k < (size_t)words * 4; ++k) {
    dst[k / 4] |= (int)((uint32_t)(unsigned char)s[k] << (8u * (k % 4)));
  }
}

// ============================================================================
// Verbatim baseline oracle copied from rfd4p/src/generate.cuh at 4014fd17
// ============================================================================
namespace ref {

inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}

inline bool eqPacked4(int w, const char* s, size_t len) noexcept {
  if (len > 4) return false;
  const uint32_t u = (uint32_t)w;
  for (size_t k = 0; k < len; ++k) {
    const unsigned char c = (unsigned char)((u >> (8 * k)) & 0xffu);
    if (c == 0 || (char)c != s[k]) return false;
  }
  return len == 4 || ((u >> (8 * len)) & 0xffu) == 0;
}

inline rfd4p::GenOut postprocess(int n, int nTypes, const std::vector<float>& logits,
                                 const std::vector<float>& coorsFlat,
                                 const std::vector<float>& presence,
                                 const std::vector<float>& caNm, const std::vector<int>& seq,
                                 const std::vector<int>& tokenType,
                                 const std::vector<int>& coordGroup,
                                 const std::vector<int>& allowed, const std::vector<int>& legal,
                                 const std::vector<float>& emit, const std::vector<float>& pad,
                                 bool absCoors = false, int nTokenTypes = 7) {
  rfd4p::GenOut out;
  out.coors.assign((size_t)n * 111, 0.f);
  out.atomMask.assign((size_t)n * 37, 0);
  out.residueType.assign(n, -1);
  constexpr int kBuiltinAllowedTokenTypes = 7;
  constexpr int kBuiltinAllowedStride =
      (int)(rfd4p::tables::ALLOWED_RESIDUE_TYPES.size() / kBuiltinAllowedTokenTypes);
  const int allowedStride =
      (nTokenTypes > 0 && allowed.size() % (size_t)nTokenTypes == 0)
          ? (int)(allowed.size() / (size_t)nTokenTypes)
          : (allowed.size() == rfd4p::tables::ALLOWED_RESIDUE_TYPES.size() ? kBuiltinAllowedStride
                                                                           : nTypes);
  const int tableTokenTypes =
      allowedStride > 0 && allowed.size() % (size_t)allowedStride == 0
          ? (int)(allowed.size() / (size_t)allowedStride)
          : 0;
  const int maxTokenType = std::max(0, std::min(nTokenTypes, tableTokenTypes) - 1);
  for (int i = 0; i < n; ++i) {
    if (emit[i] == 0.f) {
      if (pad[i] != 0.f) {
        out.atomMask[(size_t)i * 37 + 1] = 1;
        for (int k = 0; k < 3; ++k) out.coors[(size_t)i * 111 + 3 + k] = caNm[i * 3 + k] * 10.f;
      }
      continue;
    }
    const int tt = std::max(0, std::min(maxTokenType, tokenType[i]));
    int best = 0;
    float bestV = -3.4028234663852886e38f;
    for (int r = 0; r < nTypes; ++r) {
      const size_t aIdx = (size_t)tt * (size_t)allowedStride + (size_t)r;
      const size_t lIdx = (size_t)i * (size_t)nTypes + (size_t)r;
      const float v = (tt < tableTokenTypes && r < allowedStride && aIdx < allowed.size() &&
                       lIdx < logits.size() && allowed[aIdx])
                          ? logits[lIdx]
                          : -3.4028234663852886e38f;
      if (v > bestV) {
        bestV = v;
        best = r;
      }
    }
    const int rt = seq[i] != 0 ? seq[i] : best;
    out.residueType[i] = rt;
    for (int a = 0; a < 37; ++a) {
      const bool required = coordGroup[(size_t)i * 37 + a] >= 0;
      const bool present = presence[(size_t)i * 37 + a] > 0.f || a == 1 || required;
      const size_t legIdx = rt >= 0 ? (size_t)rt * 37 + (size_t)a : legal.size();
      if (!(legIdx < legal.size() && legal[legIdx] && present)) continue;
      out.atomMask[(size_t)i * 37 + a] = 1;
      for (int k = 0; k < 3; ++k) {
        const float v = a == 1 ? caNm[i * 3 + k]
                               : (absCoors ? coorsFlat[(size_t)i * 111 + a * 3 + k]
                                           : coorsFlat[(size_t)i * 111 + a * 3 + k] +
                                                 caNm[i * 3 + k]);
        out.coors[(size_t)i * 111 + a * 3 + k] = v * 10.f;
      }
    }
  }
  return out;
}

inline bool matchInsertedAtoms(const std::vector<std::string>& srcName,
                               const std::vector<std::string>& srcElem,
                               const std::vector<std::array<double, 3>>& srcPos,
                               const std::vector<std::string>& tgtName,
                               const std::vector<std::string>& tgtElem,
                               const std::vector<std::array<double, 3>>& tgtPos,
                               std::vector<int>& outIdx) {
  const size_t nSrc = srcName.size(), nTgt = tgtName.size();
  outIdx.assign(nSrc, -1);
  std::map<std::string, int> byName;
  for (size_t t = 0; t < nTgt; ++t) byName[tgtName[t]] = (int)t;
  std::vector<uint8_t> used(nTgt, 0);
  std::vector<int> unmatchedSrc;
  for (size_t s = 0; s < nSrc; ++s) {
    auto it = byName.find(srcName[s]);
    if (it != byName.end() && !used[it->second]) {
      outIdx[s] = it->second;
      used[it->second] = 1;
    } else {
      unmatchedSrc.push_back((int)s);
    }
  }
  if (unmatchedSrc.empty()) return true;
  std::vector<int> unmatchedTgt;
  for (size_t t = 0; t < nTgt; ++t)
    if (!used[t]) unmatchedTgt.push_back((int)t);
  if (unmatchedSrc.size() > unmatchedTgt.size()) return false;
  std::vector<double> dist(unmatchedSrc.size() * unmatchedTgt.size());
  for (size_t r = 0; r < unmatchedSrc.size(); ++r) {
    for (size_t c = 0; c < unmatchedTgt.size(); ++c) {
      const int s = unmatchedSrc[r], tt = unmatchedTgt[c];
      if (srcElem[s] != tgtElem[tt]) {
        dist[r * unmatchedTgt.size() + c] = std::numeric_limits<double>::infinity();
      } else {
        dist[r * unmatchedTgt.size() + c] =
            lf::jsmath::hypot({srcPos[s][0] - tgtPos[tt][0], srcPos[s][1] - tgtPos[tt][1],
                               srcPos[s][2] - tgtPos[tt][2]});
      }
    }
  }
  const rfd4p::assign::Assignment a =
      rfd4p::assign::minimize(dist, (int)unmatchedSrc.size(), (int)unmatchedTgt.size());
  for (size_t k = 0; k < a.row.size(); ++k) {
    const size_t cell = (size_t)a.row[k] * unmatchedTgt.size() + a.col[k];
    if (!std::isfinite(dist[cell])) return false;
    outIdx[unmatchedSrc[a.row[k]]] = unmatchedTgt[a.col[k]];
  }
  for (size_t s = 0; s < nSrc; ++s)
    if (outIdx[s] < 0) return false;
  return true;
}

inline rfd4p::Insertion predictedInsertionMapping(int n, const float* logits, const int* condIndex,
                                                  const std::vector<uint8_t>& emitted,
                                                  const std::vector<int>& chain) {
  rfd4p::Insertion out;
  if (!logits || !condIndex) return out;
  std::vector<int> unidx, idx;
  for (int tk = 0; tk < n; ++tk) {
    const bool indexed = !rfd4p::tokenIsUnindexed(condIndex, tk);
    if (!indexed)
      unidx.push_back(tk);
    else if (emitted.empty() || emitted[tk])
      idx.push_back(tk);
  }
  if (unidx.empty() || idx.empty()) return out;
  out.source = unidx;
  out.target.assign(unidx.size(), -1);
  auto chainOf = [&](int tk) {
    return tk < (int)chain.size() ? rfd4p::chainFromCode(chain[tk]) : std::string();
  };
  std::vector<std::string> chains;
  for (int tk : unidx) chains.push_back(chainOf(tk));
  std::sort(chains.begin(), chains.end());
  chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
  for (const std::string& c : chains) {
    std::vector<int> rows, cols;
    for (size_t r = 0; r < unidx.size(); ++r)
      if (chainOf(unidx[r]) == c) rows.push_back((int)r);
    for (int tk : idx)
      if (chainOf(tk) == c) cols.push_back(tk);
    if (cols.empty()) continue;
    std::vector<double> score(rows.size() * cols.size());
    for (size_t r = 0; r < rows.size(); ++r) {
      for (size_t k = 0; k < cols.size(); ++k) {
        score[r * cols.size() + k] = (double)logits[(size_t)unidx[rows[r]] * n + cols[k]];
      }
    }
    const rfd4p::assign::Assignment a =
        rfd4p::assign::maximize(score, (int)rows.size(), (int)cols.size());
    for (size_t k = 0; k < a.row.size(); ++k) out.target[rows[a.row[k]]] = cols[a.col[k]];
  }
  return out;
}

inline void applyInsertion(const rfd4p::GenOut& g, int n, const rfd4p::Insertion& ins,
                           const rfd4p::OutNaming& naming, const int* resType, const float* coords,
                           float* condCoord, float* condIntCrd, int* coordGroup,
                           std::vector<uint8_t>& isInsertion,
                           std::vector<int>* crdSource = nullptr, bool dryRun = false,
                           bool* allMatched = nullptr, std::vector<int>* srcAt = nullptr) {
  if (!dryRun) isInsertion.assign((size_t)n * 37, 0);
  if (crdSource && !dryRun) crdSource->assign((size_t)n * 37, -1);
  if (srcAt && !dryRun) srcAt->assign((size_t)n * 37, -1);
  if (allMatched) *allMatched = true;
  if (ins.source.empty()) {
    if (allMatched) *allMatched = false;
    return;
  }
  const rfd4p::OutTables& in = naming.in;
  auto finite3 = [](const float* p, size_t at) {
    return p && std::isfinite(p[at * 3]) && std::isfinite(p[at * 3 + 1]) &&
           std::isfinite(p[at * 3 + 2]);
  };
  auto inputSlot = [&](int tk, const std::string& name) {
    if (!in.present() || name == "UNK" || name == "OXT" || name == "OP3") return -1;
    const int* row = &in.inName[(size_t)tk * 37];
    for (int s = 0; s < 37; ++s) {
      if (row[s] && eqPacked4(row[s], name.data(), name.size())) return s;
    }
    return -1;
  };
  for (size_t k = 0; k < ins.source.size(); ++k) {
    const int u = ins.source[k], tgt = ins.target[k];
    if (tgt < 0) continue;
    std::vector<std::string> sn, se, tn, te;
    std::vector<std::array<double, 3>> sp, tp;
    std::vector<int> sSlot, tSlot;
    for (int s = 0; s < 37; ++s) {
      const size_t at = (size_t)u * 37 + s;
      std::string nm, el;
      if (in.present()) {
        if (!in.inName[at]) continue;
        nm = unpackString(&in.inName[at], 1);
        el = in.inElem[at] ? unpackString(&in.inElem[at], 1) : std::string();
        if (el.empty()) el = rfd4p::inferElement(nm);
      } else {
        if (!g.atomMask[at] && !finite3(condCoord, at)) continue;
        nm = rfd4p::tokenAtomName(resType ? resType[u] : -1, s);
        el = rfd4p::inferElement(nm);
      }
      if (nm.empty() || nm == "OXT" || nm == "OP3") continue;
      sn.push_back(nm);
      se.push_back(el);
      std::array<double, 3> pos{0, 0, 0};
      const float* src =
          finite3(coords, at) ? coords : finite3(condCoord, at) ? condCoord : nullptr;
      if (src)
        for (int c = 0; c < 3; ++c) pos[c] = (double)src[at * 3 + c];
      sp.push_back(pos);
      sSlot.push_back(s);
    }
    const int rt = g.residueType[tgt];
    if (rt >= 0 && rt < rfd4p::tables::N_TOKENS) {
      for (const int s : rfd4p::tables::TOKEN_ATOM_ORDER()[rt]) {
        const size_t at = (size_t)tgt * 37 + s;
        if (!g.atomMask[at]) continue;
        const std::string nm = rfd4p::tokenAtomName(rt, s);
        if (nm.empty()) continue;
        const int is = inputSlot(tgt, nm);
        std::string el = is >= 0 && in.inElem[(size_t)tgt * 37 + is]
                             ? unpackString(&in.inElem[(size_t)tgt * 37 + is], 1)
                             : std::string();
        if (el.empty() || el == "X") el = rfd4p::inferElement(nm);
        tn.push_back(nm);
        te.push_back(el);
        tp.push_back({(double)g.coors[(size_t)tgt * 111 + s * 3],
                      (double)g.coors[(size_t)tgt * 111 + s * 3 + 1],
                      (double)g.coors[(size_t)tgt * 111 + s * 3 + 2]});
        tSlot.push_back(s);
      }
    }
    std::vector<int> matched;
    if (sn.empty() || !ref::matchInsertedAtoms(sn, se, sp, tn, te, tp, matched)) {
      if (allMatched) *allMatched = false;
      continue;
    }
    if (dryRun) continue;
    for (int s : tSlot) isInsertion[(size_t)tgt * 37 + s] = 1;
    for (size_t m = 0; m < matched.size(); ++m) {
      const size_t from = (size_t)u * 37 + sSlot[m];
      const size_t to = (size_t)tgt * 37 + tSlot[matched[m]];
      if (coordGroup && coordGroup[from] != -1) coordGroup[to] = coordGroup[from];
      const bool crd = finite3(condCoord, from), intCrd = finite3(condIntCrd, from);
      if (crd)
        for (int c = 0; c < 3; ++c) condCoord[to * 3 + c] = condCoord[from * 3 + c];
      if (intCrd)
        for (int c = 0; c < 3; ++c) condIntCrd[to * 3 + c] = condIntCrd[from * 3 + c];
      if (crdSource && (crd || intCrd)) (*crdSource)[to] = u;
      if (srcAt) (*srcAt)[to] = (int)from;
    }
  }
}

inline rfd4p::Insertion resolveInsertion(const rfd4p::GenOut& g, int n,
                                         const float* insertionLogits, const int* condIndex,
                                         const int* resType, const float* coords,
                                         const float* condCoord, const float* condIntCrd,
                                         const std::vector<uint8_t>& emitted,
                                         const rfd4p::OutNaming& naming) {
  std::vector<uint8_t> scratchFlags;
  const rfd4p::Insertion predicted =
      ref::predictedInsertionMapping(n, insertionLogits, condIndex, emitted, naming.chain);
  if (predicted.source.empty()) return predicted;
  bool ok = false;
  ref::applyInsertion(g, n, predicted, naming, resType, coords, const_cast<float*>(condCoord),
                      const_cast<float*>(condIntCrd), nullptr, scratchFlags, nullptr, true, &ok);
  return ok ? predicted : rfd4p::Insertion{};
}

inline void alignToInputFrame(rfd4p::GenOut& g, int n, const float* condCoord,
                              const float* condIntCrd, const int* coordGroup,
                              const rfd4p::OutNaming& naming,
                              const double* centerShift = nullptr) {
  if (!condCoord) return;
  const size_t slots = (size_t)n * 37;
  auto written = [&](size_t s) { return g.atomMask[s] && !naming.skip((int)(s / 37)); };
  std::vector<double> cwi(slots * 3, 0.0);
  std::vector<int> anchors;
  for (size_t s = 0; s < slots; ++s) {
    if (!written(s)) continue;
    const bool has = std::isfinite(condCoord[s * 3]) && std::isfinite(condCoord[s * 3 + 1]) &&
                     std::isfinite(condCoord[s * 3 + 2]);
    for (int k = 0; k < 3; ++k) {
      cwi[s * 3 + k] = has ? (double)condCoord[s * 3 + k]
                           : (double)g.coors[(s / 37) * 111 + (s % 37) * 3 + k];
    }
    if (has) anchors.push_back((int)s);
  }
  if (condIntCrd && coordGroup) {
    std::map<int, std::vector<int>> byGroup;
    for (size_t s = 0; s < slots; ++s) {
      if (!written(s) || coordGroup[s] <= 0) continue;
      if (!std::isfinite(condIntCrd[s * 3]) || !std::isfinite(condIntCrd[s * 3 + 1]) ||
          !std::isfinite(condIntCrd[s * 3 + 2])) {
        continue;
      }
      byGroup[coordGroup[s]].push_back((int)s);
    }
    for (const auto& [gid, members] : byGroup) {
      std::vector<double> fixed, mobile;
      for (const int s : members) {
        for (int k = 0; k < 3; ++k) {
          fixed.push_back((double)g.coors[(size_t)(s / 37) * 111 + (s % 37) * 3 + k]);
          mobile.push_back((double)condIntCrd[(size_t)s * 3 + k]);
        }
      }
      const rfd4p::superpose::Fit f = rfd4p::superpose::superimpose(fixed, mobile);
      if (!f.ok) continue;
      for (size_t k = 0; k < members.size(); ++k) {
        const double m[3] = {mobile[k * 3] - f.mobileCenter[0],
                             mobile[k * 3 + 1] - f.mobileCenter[1],
                             mobile[k * 3 + 2] - f.mobileCenter[2]};
        for (int r = 0; r < 3; ++r) {
          cwi[(size_t)members[k] * 3 + r] =
              (float)(m[0] * f.R[r * 3] + m[1] * f.R[r * 3 + 1] + m[2] * f.R[r * 3 + 2] +
                      f.fixedCenter[r]);
        }
      }
    }
  }
  const bool shiftIt = !anchors.empty() && centerShift &&
                       (centerShift[0] != 0.0 || centerShift[1] != 0.0 || centerShift[2] != 0.0);
  auto shift = [&]() {
    if (!shiftIt) return;
    for (size_t s = 0; s < slots; ++s) {
      if (!g.atomMask[s]) continue;
      float* c = &g.coors[(size_t)(s / 37) * 111 + (s % 37) * 3];
      for (int k = 0; k < 3; ++k) c[k] = (float)((double)c[k] + centerShift[k]);
    }
  };
  if (anchors.size() < 3) {
    shift();
    return;
  }
  std::vector<double> fixed, mobile;
  for (const int s : anchors) {
    for (int k = 0; k < 3; ++k) {
      fixed.push_back(cwi[(size_t)s * 3 + k]);
      mobile.push_back((double)g.coors[(size_t)(s / 37) * 111 + (s % 37) * 3 + k]);
    }
  }
  const rfd4p::superpose::Fit f = rfd4p::superpose::superimpose(fixed, mobile);
  if (!f.ok) {
    shift();
    return;
  }
  for (size_t s = 0; s < slots; ++s) {
    if (!g.atomMask[s]) continue;
    float* c = &g.coors[(size_t)(s / 37) * 111 + (s % 37) * 3];
    const double m[3] = {(double)c[0] - f.mobileCenter[0], (double)c[1] - f.mobileCenter[1],
                         (double)c[2] - f.mobileCenter[2]};
    for (int r = 0; r < 3; ++r) {
      c[r] = (float)(m[0] * f.R[r * 3] + m[1] * f.R[r * 3 + 1] + m[2] * f.R[r * 3 + 2] +
                     f.fixedCenter[r]);
    }
  }
  shift();
}

}  // namespace ref

// ============================================================================
// Unit & Fuzz Parity Tests (strict bit-exact, 0 ULP, unconditional checks)
// ============================================================================

void testHelpers() {
  // 1. hypot3Exact vs lf::jsmath::hypot
  const double specials[] = {
      0.0, -0.0, 1.0, -1.0, 0.5, -3.5, 1e-154, -1e-154, 1e154, -1e154,
      1e-308, -1e-308, 1e308, -1e308, DBL_MIN, -DBL_MIN, DBL_MAX, -DBL_MAX,
      std::numeric_limits<double>::denorm_min(), -std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::quiet_NaN()};
  for (double a : specials) {
    for (double b : specials) {
      for (double c : specials) {
        const double got = rfd4p::gen_detail::hypot3Exact(a, b, c);
        const double exp = lf::jsmath::hypot({a, b, c});
        check(sameBitsD(got, exp), "hypot3Exact special bit mismatch");
      }
    }
  }
  std::mt19937_64 rng(0x12345678ULL);
  std::uniform_real_distribution<double> dist(-1e6, 1e6);
  for (int i = 0; i < 25000; ++i) {
    const double a = dist(rng), b = dist(rng), c = dist(rng);
    const double got = rfd4p::gen_detail::hypot3Exact(a, b, c);
    const double exp = lf::jsmath::hypot({a, b, c});
    check(sameBitsD(got, exp), "hypot3Exact random bit mismatch");
  }

  // 2. canonicalChainKey vs chainFromCode (equality + strict lexicographical order)
  std::vector<int> codes = {
      0, -1, -2, -256, INT_MIN, INT_MAX, 0x00000041, 0x00004100, 0x12340041,
      0x12344100, 0x00004141, 0x00004241, 0x00004142, 0x00000042, 0x0000FF00,
      0x000000FF, 0x0000FFFF, 0x00008001, 0x00000180, (int)0x80000000u, (int)0xFFFF0000u};
  for (int i = 0; i < 300; ++i) codes.push_back((int)(rng() & 0xffffffffu));
  for (int c1 : codes) {
    const std::string s1 = rfd4p::chainFromCode(c1);
    const uint16_t k1 = rfd4p::gen_detail::canonicalChainKey(c1);
    for (int c2 : codes) {
      const std::string s2 = rfd4p::chainFromCode(c2);
      const uint16_t k2 = rfd4p::gen_detail::canonicalChainKey(c2);
      check((k1 == k2) == (s1 == s2), "canonicalChainKey equality mismatch");
      check((k1 < k2) == (s1 < s2), "canonicalChainKey order mismatch");
    }
  }

  // 3. unpackString & eqPacked4
  for (int words : {0, 1, 2, 4, 8, 12}) {
    std::vector<int> buf((size_t)std::max(1, words), 0);
    for (int t = 0; t < 40; ++t) {
      for (int w = 0; w < words; ++w) buf[w] = (int)(rng() & 0xffffffffu);
      if (words > 0 && t % 3 == 0) buf[t % words] &= 0xff00ffff;  // embedded NUL
      check(rfd4p::unpackString(buf.data(), words) == ref::unpackString(buf.data(), words),
            "unpackString mismatch");
    }
  }
  const int eqWords[] = {0, 0x00000041, 0x00410042, 0x00004241, 0x00434241, 0x44434241, -1};
  const std::vector<std::string> eqStrs = {
      "", std::string(1, '\0'), "A", "B", "BA", "AB", "ABC", "ABCD", "ABCDE",
      std::string("A\0B", 3), std::string("AB\0", 3)};
  for (int w : eqWords) {
    for (const std::string& s : eqStrs) {
      check(rfd4p::gen_detail::eqPacked4(w, s.data(), s.size()) ==
                ref::eqPacked4(w, s.data(), s.size()),
            "eqPacked4 mismatch");
    }
  }
}

void testPostprocess() {
  std::mt19937 rng(0x55AA1122u);
  std::uniform_real_distribution<float> fdist(-20.f, 20.f);
  // Edge cases: n=0, n=1, truncated tables, NaN/-Inf/-FLT_MAX/-0.0f, absCoors both, custom nTokenTypes
  const int ns[] = {0, 1, 2, 7, 32, 128};
  for (int n : ns) {
    for (bool absCoors : {false, true}) {
      for (int nTypes : {1, 4, 21, 147}) {
        for (int nTokenTypes : {1, 7, 9}) {
          std::vector<float> logits((size_t)n * (size_t)nTypes);
          for (float& x : logits) x = fdist(rng);
          if (!logits.empty()) {
            logits[0] = std::numeric_limits<float>::quiet_NaN();
            if (logits.size() > 1) logits[1] = -3.4028234663852886e38f;
            if (logits.size() > 2) logits[2] = -std::numeric_limits<float>::infinity();
          }
          std::vector<float> coorsFlat((size_t)n * 111), presence((size_t)n * 37), caNm((size_t)n * 3);
          for (float& x : coorsFlat) x = fdist(rng);
          for (float& x : presence) x = (rng() % 3 == 0) ? 1.f : -0.5f;
          for (float& x : caNm) x = fdist(rng);
          if (!caNm.empty()) caNm[0] = -0.0f;
          if (!coorsFlat.empty()) coorsFlat[0] = -0.0f;
          if (coorsFlat.size() > 3) coorsFlat[3] = std::numeric_limits<float>::quiet_NaN();
          if (presence.size() > 2) presence[2] = std::numeric_limits<float>::quiet_NaN();

          std::vector<int> seq(n), tokenType(n), coordGroup((size_t)n * 37, -1);
          std::vector<float> emit(n, 1.f), pad(n, 0.f);
          for (int i = 0; i < n; ++i) {
            const uint32_t m = rng() % 5;
            if (m == 0) {
              emit[i] = 0.f;
              pad[i] = (rng() % 2) ? 1.f : 0.f;
            }
            seq[i] = (rng() % 2 == 0) ? 0 : (int)(rng() % (uint32_t)std::max(1, nTypes + 2)) - 1;
            tokenType[i] = (int)(rng() % (uint32_t)(nTokenTypes + 4)) - 2;
            for (int a = 0; a < 37; ++a) {
              if (rng() % 11 == 0) coordGroup[(size_t)i * 37 + a] = (int)(rng() % 3);
            }
          }
          std::vector<int> allowed((size_t)nTokenTypes * (size_t)nTypes, 0);
          for (int& v : allowed) v = (rng() % 3 != 0) ? 1 : 0;
          std::vector<int> legal((size_t)nTypes * 37, 0);
          for (int& v : legal) v = (rng() % 4 == 0) ? 1 : 0;

          auto got = rfd4p::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq,
                                        tokenType, coordGroup, allowed, legal, emit, pad, absCoors,
                                        nTokenTypes);
          auto exp = ref::postprocess(n, nTypes, logits, coorsFlat, presence, caNm, seq, tokenType,
                                      coordGroup, allowed, legal, emit, pad, absCoors, nTokenTypes);
          checkVecEq(got.residueType, exp.residueType, "postprocess residueType");
          checkVecEq(got.atomMask, exp.atomMask, "postprocess atomMask");
          checkVecF(got.coors, exp.coors, "postprocess coors");
        }
      }
    }
  }
  // Truncated logits/allowed/legal corner case
  {
    std::vector<float> logits = {1.f, 2.f};
    std::vector<float> coorsFlat(2 * 111, 1.5f), presence(2 * 37, 1.f), caNm(2 * 3, 0.25f);
    std::vector<int> seq = {0, 0}, tokenType = {0, 1}, coordGroup(2 * 37, -1);
    std::vector<int> allowed = {1, 0, 1};
    std::vector<int> legal(40, 1);
    std::vector<float> emit = {1.f, 1.f}, pad = {0.f, 0.f};
    auto got = rfd4p::postprocess(2, 5, logits, coorsFlat, presence, caNm, seq, tokenType,
                                  coordGroup, allowed, legal, emit, pad, false, 3);
    auto exp = ref::postprocess(2, 5, logits, coorsFlat, presence, caNm, seq, tokenType,
                                coordGroup, allowed, legal, emit, pad, false, 3);
    checkVecEq(got.residueType, exp.residueType, "postprocess truncated residueType");
    checkVecEq(got.atomMask, exp.atomMask, "postprocess truncated atomMask");
    checkVecF(got.coors, exp.coors, "postprocess truncated coors");
  }
}

void testMatchInsertedAtoms() {
  auto verifyCase = [](const std::vector<std::string>& sn, const std::vector<std::string>& se,
                       const std::vector<std::array<double, 3>>& sp,
                       const std::vector<std::string>& tn, const std::vector<std::string>& te,
                       const std::vector<std::array<double, 3>>& tp, const char* tag) {
    std::vector<int> gotIdx(7, 999), refIdx(7, 999);
    const bool gotOk = rfd4p::matchInsertedAtoms(sn, se, sp, tn, te, tp, gotIdx);
    const bool refOk = ref::matchInsertedAtoms(sn, se, sp, tn, te, tp, refIdx);
    check(gotOk == refOk, tag);
    checkVecEq(gotIdx, refIdx, tag);
  };

  // Empty & 1-atom
  verifyCase({}, {}, {}, {}, {}, {}, "match empty/empty");
  verifyCase({}, {}, {}, {"CA"}, {"C"}, {{1, 2, 3}}, "match empty/1");
  verifyCase({"CA"}, {"C"}, {{1, 2, 3}}, {}, {}, {}, "match 1/empty");
  verifyCase({"CA"}, {"C"}, {{1, 2, 3}}, {"CA"}, {"C"}, {{4, 5, 6}}, "match 1/1 name");
  verifyCase({"X1"}, {"C"}, {{1, 2, 3}}, {"Y1"}, {"C"}, {{4, 5, 6}}, "match 1/1 elem");
  verifyCase({"X1"}, {"C"}, {{1, 2, 3}}, {"Y1"}, {"N"}, {{4, 5, 6}}, "match 1/1 elem fail");

  // Duplicate target names + duplicate source names (LAST target wins, second source unmatched)
  verifyCase({"CA", "CA", "CB"}, {"C", "C", "C"}, {{0, 0, 0}, {10, 0, 0}, {5, 0, 0}},
             {"CA", "CB", "CA", "CG"}, {"C", "C", "C", "C"},
             {{9, 0, 0}, {5, 0, 0}, {1, 0, 0}, {100, 0, 0}}, "match dup names small");

  // Long names (>7 chars), embedded NULs, long element names, tie-breaking, NaN/Inf/-0.0
  verifyCase({std::string("A\0B", 3), std::string("A\0C", 3), "LONG_ATOM_NAME_01", "UNMATCHED_LONG_01",
              "UNMATCHED_LONG_02"},
             {"LONG_ELEM_NAME", "C", "N", "LONG_ELEM_NAME", "O"},
             {{0.0, -0.0, 1.0}, {1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}, {0.0, 0.0, 0.0},
              {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}},
             {std::string("A\0B", 3), "LONG_ATOM_NAME_01", "T3", "T4", "T5", "T6"},
             {"C", "N", "C", "LONG_ELEM_NAME", "LONG_ELEM_NAME", "O"},
             {{0.0, 0.0, 0.0}, {2.0, 2.0, 2.0}, {1.0, 1.0, 1.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
              {0.0, 0.0, 0.0}},
             "match long/nul/tie/nan");

  // Exercise all 3 table regimes: <=12 (linear), 13..64 (stack hash), >64 (heap hash)
  std::mt19937 rng(0xCAFEBABEu);
  std::uniform_real_distribution<double> pdist(-50.0, 50.0);
  const std::vector<std::string> elems = {"C", "N", "O", "S", "P", "CL", "VERY_LONG_ELEMENT_X"};
  const size_t sizes[] = {1, 4, 8, 12, 13, 20, 37, 64, 65, 90, 140};
  for (size_t nTgt : sizes) {
    for (int trial = 0; trial < 20; ++trial) {
      const size_t nSrc = (trial % 5 == 0) ? (nTgt + 3) : (size_t)(rng() % (nTgt + 1));
      std::vector<std::string> sn(nSrc), se(nSrc), tn(nTgt), te(nTgt);
      std::vector<std::array<double, 3>> sp(nSrc), tp(nTgt);
      for (size_t t = 0; t < nTgt; ++t) {
        const uint32_t kind = rng() % 10;
        if (kind == 0) tn[t] = "LONG_TARGET_ATOM_NAME_" + std::to_string(t % 17);
        else if (kind == 1) tn[t] = std::string("X\0", 2) + (char)('A' + (t % 5));
        else if (kind == 2 && t > 0) tn[t] = tn[rng() % t];  // duplicate target name
        else tn[t] = "A" + std::to_string(t);
        te[t] = elems[rng() % elems.size()];
        tp[t] = {pdist(rng), pdist(rng), pdist(rng)};
      }
      for (size_t s = 0; s < nSrc; ++s) {
        const uint32_t m = rng() % 4;
        if (m < 2 && nTgt > 0) {
          sn[s] = tn[rng() % nTgt];
          se[s] = te[rng() % nTgt];
        } else if (m == 2) {
          sn[s] = "LONG_SRC_UNMATCHED_" + std::to_string(s);
          se[s] = elems[rng() % elems.size()];
        } else {
          sn[s] = "U" + std::to_string(s);
          se[s] = elems[rng() % elems.size()];
        }
        sp[s] = {pdist(rng), pdist(rng), pdist(rng)};
        if (trial == 0 && s == 0) sp[s][0] = std::numeric_limits<double>::infinity();
        if (trial == 1 && s == 0) sp[s][1] = -0.0;
        if (trial == 2 && s == 0 && nTgt > 0) sp[s] = tp[0];  // exact 0 distance tie
      }
      verifyCase(sn, se, sp, tn, te, tp, "match fuzz");
    }
  }
}

void testPredictedInsertionMapping() {
  // Null & empty cases
  {
    std::vector<uint8_t> emitted;
    std::vector<int> chain;
    auto g0 = rfd4p::predictedInsertionMapping(0, nullptr, nullptr, emitted, chain);
    auto r0 = ref::predictedInsertionMapping(0, nullptr, nullptr, emitted, chain);
    checkVecEq(g0.source, r0.source, "pred null source");
    checkVecEq(g0.target, r0.target, "pred null target");
  }

  std::mt19937 rng(0xDEADBEEFu);
  std::uniform_real_distribution<float> ldist(-10.f, 10.f);
  const std::vector<int> trickyCodes = {
      0, (int)'A', (int)'B', (int)'C', 0x4100, 0x12340041, 0x4241, 0x4141, -1, -256, INT_MIN,
      INT_MAX, 0x8001, 0x00FF, 0xFF00, 0xFFFF};
  const int ns[] = {0, 1, 2, 5, 16, 48, 120};
  for (int n : ns) {
    for (int trial = 0; trial < 25; ++trial) {
      std::vector<float> logits((size_t)n * (size_t)n);
      for (float& x : logits) x = (trial % 7 == 0) ? (float)((int)(rng() % 3)) : ldist(rng);
      if (!logits.empty() && trial % 9 == 0) logits[0] = std::numeric_limits<float>::quiet_NaN();
      if (logits.size() > 1 && trial % 11 == 0)
        logits[1] = std::numeric_limits<float>::infinity();
      if (logits.size() > 2 && trial % 13 == 0)
        logits[2] = -std::numeric_limits<float>::infinity();

      std::vector<int> condIndex((size_t)n * 37, 1);
      for (int tk = 0; tk < n; ++tk) {
        const bool unidx = (trial == 0) ? false
                           : (trial == 1) ? true
                                          : (rng() % 4 == 0);
        if (unidx) condIndex[(size_t)tk * 37 + (rng() % 37)] = 0;
      }
      std::vector<uint8_t> emitted;
      if (trial % 3 != 0) {
        emitted.resize(n);
        for (int tk = 0; tk < n; ++tk) emitted[tk] = (rng() % 5 != 0) ? 1 : 0;
      }
      std::vector<int> chain;
      if (trial % 5 == 0) {
        // empty chain vector
      } else if (trial % 5 == 1) {
        // shorter chain vector
        chain.resize((size_t)(n / 2));
        for (int& c : chain) c = trickyCodes[rng() % trickyCodes.size()];
      } else if (trial % 5 == 2) {
        // single chain (all same canonical key, via aliased encodings)
        chain.resize(n);
        for (int tk = 0; tk < n; ++tk)
          chain[tk] = (tk % 3 == 0) ? 0x0041 : ((tk % 3 == 1) ? 0x4100 : 0x77770041);
      } else if (trial % 5 == 3) {
        // many chains (>8 to exercise binary search path)
        chain.resize(n);
        for (int tk = 0; tk < n; ++tk) chain[tk] = (int)('A' + (tk % 26)) | ((int)('A' + ((tk / 3) % 26)) << 8);
      } else {
        chain.resize(n);
        for (int& c : chain) c = trickyCodes[rng() % trickyCodes.size()];
      }

      auto got = rfd4p::predictedInsertionMapping(n, logits.data(), condIndex.data(), emitted, chain);
      auto exp = ref::predictedInsertionMapping(n, logits.data(), condIndex.data(), emitted, chain);
      checkVecEq(got.source, exp.source, "predictedInsertionMapping source");
      checkVecEq(got.target, exp.target, "predictedInsertionMapping target");
    }
  }
}

void testApplyAndResolveInsertion() {
  std::mt19937 rng(0x99887766u);
  std::uniform_real_distribution<float> fdist(-30.f, 30.f);
  for (int trial = 0; trial < 30; ++trial) {
    const int n = 4 + (trial % 25);
    const bool withTables = (trial % 2 == 0);
    rfd4p::GenOut g;
    g.coors.resize((size_t)n * 111, 0.f);
    g.atomMask.assign((size_t)n * 37, 0);
    g.residueType.resize(n);
    std::vector<int> resType(n);
    std::vector<int> condIndex((size_t)n * 37, 1);
    std::vector<float> logits((size_t)n * (size_t)n);
    std::vector<float> coords((size_t)n * 111, NAN), condCoord((size_t)n * 111, NAN),
        condIntCrd((size_t)n * 111, NAN);
    std::vector<int> coordGroup((size_t)n * 37, -1);
    std::vector<uint8_t> emitted(n, 1);
    rfd4p::OutNaming naming;
    naming.chain.resize(n);
    if (withTables) {
      naming.in.inName.assign((size_t)n * 37, 0);
      naming.in.inElem.assign((size_t)n * 37, 0);
    }
    for (float& x : logits) x = fdist(rng);
    for (int i = 0; i < n; ++i) {
      const int rt = 1 + (int)(rng() % 20);
      g.residueType[i] = rt;
      resType[i] = rt;
      naming.chain[i] = (i < n / 2) ? (int)'A' : (int)'B';
      const bool unidx = (i % 5 == 0);
      if (unidx) {
        condIndex[(size_t)i * 37 + 1] = 0;
        emitted[i] = 0;
      }
      int inS = 0;
      for (int s : rfd4p::tables::TOKEN_ATOM_ORDER()[rt]) {
        const size_t at = (size_t)i * 37 + s;
        g.atomMask[at] = 1;
        for (int c = 0; c < 3; ++c) g.coors[at * 3 + c] = fdist(rng);
        if (rng() % 2 == 0) {
          for (int c = 0; c < 3; ++c) condCoord[at * 3 + c] = fdist(rng);
          coordGroup[at] = (int)(rng() % 4);
        }
        if (rng() % 3 == 0) {
          for (int c = 0; c < 3; ++c) condIntCrd[at * 3 + c] = fdist(rng);
        }
        if (rng() % 2 == 0) {
          for (int c = 0; c < 3; ++c) coords[at * 3 + c] = fdist(rng);
        }
        if (withTables && inS < 36) {
          const std::string nm = rfd4p::tables::TOKEN_ATOMS[rt][s];
          packStr(&naming.in.inName[(size_t)i * 37 + inS], 1, nm);
          if (inS % 3 == 0) packStr(&naming.in.inElem[(size_t)i * 37 + inS], 1, "X");
          else if (inS % 3 == 1) packStr(&naming.in.inElem[(size_t)i * 37 + inS], 1, nm.substr(0, 1));
          ++inS;
        }
      }
      if (withTables && unidx && inS < 37) {
        packStr(&naming.in.inName[(size_t)i * 37 + inS], 1, (trial % 2 == 0) ? "OXT" : "OP3");
      }
    }

    auto gotRes = rfd4p::resolveInsertion(g, n, logits.data(), condIndex.data(), resType.data(),
                                          coords.data(), condCoord.data(), condIntCrd.data(),
                                          emitted, naming);
    auto refRes = ref::resolveInsertion(g, n, logits.data(), condIndex.data(), resType.data(),
                                        coords.data(), condCoord.data(), condIntCrd.data(), emitted,
                                        naming);
    checkVecEq(gotRes.source, refRes.source, "resolveInsertion source");
    checkVecEq(gotRes.target, refRes.target, "resolveInsertion target");

    auto pred = rfd4p::predictedInsertionMapping(n, logits.data(), condIndex.data(), emitted,
                                                 naming.chain);
    for (bool dryRun : {false, true}) {
      std::vector<float> ccGot = condCoord, ccRef = condCoord;
      std::vector<float> icGot = condIntCrd, icRef = condIntCrd;
      std::vector<int> cgGot = coordGroup, cgRef = coordGroup;
      std::vector<uint8_t> insGot, insRef;
      std::vector<int> csGot, csRef, saGot, saRef;
      bool amGot = false, amRef = false;
      rfd4p::applyInsertion(g, n, pred, naming, resType.data(), coords.data(), ccGot.data(),
                            icGot.data(), cgGot.data(), insGot, &csGot, dryRun, &amGot, &saGot);
      ref::applyInsertion(g, n, pred, naming, resType.data(), coords.data(), ccRef.data(),
                          icRef.data(), cgRef.data(), insRef, &csRef, dryRun, &amRef, &saRef);
      check(amGot == amRef, "applyInsertion allMatched");
      checkVecEq(insGot, insRef, "applyInsertion isInsertion");
      checkVecEq(csGot, csRef, "applyInsertion crdSource");
      checkVecEq(saGot, saRef, "applyInsertion srcAt");
      checkVecEq(cgGot, cgRef, "applyInsertion coordGroup");
      checkVecF(ccGot, ccRef, "applyInsertion condCoord");
      checkVecF(icGot, icRef, "applyInsertion condIntCrd");
    }
  }
}

void testAlignToInputFrame() {
  auto verifyAlign = [](const rfd4p::GenOut& gIn, int n, const float* condCoord,
                        const float* condIntCrd, const int* coordGroup,
                        const rfd4p::OutNaming& naming, const double* centerShift,
                        const char* tag) {
    rfd4p::GenOut gGot = gIn, gRef = gIn;
    rfd4p::alignToInputFrame(gGot, n, condCoord, condIntCrd, coordGroup, naming, centerShift);
    ref::alignToInputFrame(gRef, n, condCoord, condIntCrd, coordGroup, naming, centerShift);
    checkVecF(gGot.coors, gRef.coors, tag);
  };

  // Edge cases: null condCoord, n=0, 0/1/2/3 anchors, -0.0, NaN/Inf, single-atom groups,
  // zero-anchor groups, skipped tokens, fit failure with non-zero shift.
  {
    rfd4p::GenOut g0;
    rfd4p::OutNaming nm;
    verifyAlign(g0, 0, nullptr, nullptr, nullptr, nm, nullptr, "align null/0");
    float dummy[3] = {0.f, 0.f, 0.f};
    verifyAlign(g0, 0, dummy, nullptr, nullptr, nm, nullptr, "align 0");
  }

  // 1 and 2 anchors with shift, plus skipped token that has atomMask=1
  for (int nAnchors : {0, 1, 2, 3}) {
    const int n = 4;
    rfd4p::GenOut g;
    g.coors.assign((size_t)n * 111, -0.0f);
    g.atomMask.assign((size_t)n * 37, 0);
    std::vector<float> condCoord((size_t)n * 111, NAN);
    std::vector<float> condIntCrd((size_t)n * 111, NAN);
    std::vector<int> coordGroup((size_t)n * 37, -1);
    rfd4p::OutNaming nm;
    nm.emit = {1, 1, 1, 0};  // token 3 is skipped
    for (int i = 0; i < n; ++i) {
      const size_t s = (size_t)i * 37 + 1;
      g.atomMask[s] = 1;
      g.coors[s * 3 + 0] = (float)(i * 2.5 - 1.0);
      g.coors[s * 3 + 1] = (float)(i * i * 0.75);
      g.coors[s * 3 + 2] = (float)(-i * 1.25);
      if (i < nAnchors || i == 3) {
        condCoord[s * 3 + 0] = g.coors[s * 3 + 0] + 10.f;
        condCoord[s * 3 + 1] = g.coors[s * 3 + 1] - 5.f;
        condCoord[s * 3 + 2] = g.coors[s * 3 + 2] + 3.f;
      }
    }
    const double shiftZero[3] = {-0.0, -0.0, -0.0};
    const double shiftPos[3] = {12.5, -7.25, 3.125};
    const double shiftNan[3] = {std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0};
    verifyAlign(g, n, condCoord.data(), nullptr, nullptr, nm, nullptr, "align few-anchors null");
    verifyAlign(g, n, condCoord.data(), nullptr, nullptr, nm, shiftZero, "align few-anchors -0");
    verifyAlign(g, n, condCoord.data(), nullptr, nullptr, nm, shiftPos, "align few-anchors shift");
    verifyAlign(g, n, condCoord.data(), nullptr, nullptr, nm, shiftNan, "align few-anchors nan");
  }

  // Single-atom group overwriting an anchor, dead group (0 anchors), unordered group IDs,
  // non-finite g.coors causing gf.ok == false and main f.ok == false
  {
    const int n = 8;
    rfd4p::GenOut g;
    g.coors.assign((size_t)n * 111, 0.f);
    g.atomMask.assign((size_t)n * 37, 0);
    std::vector<float> condCoord((size_t)n * 111, NAN);
    std::vector<float> condIntCrd((size_t)n * 111, NAN);
    std::vector<int> coordGroup((size_t)n * 37, -1);
    rfd4p::OutNaming nm;
    nm.emit.assign(n, 1);
    nm.emit[7] = 0;  // skipped token
    for (int i = 0; i < n; ++i) {
      const size_t s = (size_t)i * 37 + 1;
      g.atomMask[s] = 1;
      g.coors[s * 3 + 0] = (float)(i * 1.3 + 0.5);
      g.coors[s * 3 + 1] = (float)(std::sin((double)i) * 4.0);
      g.coors[s * 3 + 2] = (float)(std::cos((double)i) * 3.0);
      if (i < 5) {
        condCoord[s * 3 + 0] = g.coors[s * 3 + 0] + 2.f;
        condCoord[s * 3 + 1] = g.coors[s * 3 + 1] - 1.f;
        condCoord[s * 3 + 2] = g.coors[s * 3 + 2] + 4.f;
      }
      condIntCrd[s * 3 + 0] = g.coors[s * 3 + 0] * 0.9f + 1.f;
      condIntCrd[s * 3 + 1] = g.coors[s * 3 + 1] * 1.1f - 2.f;
      condIntCrd[s * 3 + 2] = g.coors[s * 3 + 2] + 0.5f;
    }
    // Group 100: single-atom anchor (token 0)
    coordGroup[0 * 37 + 1] = 100;
    // Group 2: mixed anchor (1, 2) + non-anchor (5)
    coordGroup[1 * 37 + 1] = 2;
    coordGroup[2 * 37 + 1] = 2;
    coordGroup[5 * 37 + 1] = 2;
    // Group 50: dead group (only non-anchor token 6)
    coordGroup[6 * 37 + 1] = 50;
    // Group INT_MAX: anchor token 3 + skipped token 7
    coordGroup[3 * 37 + 1] = INT_MAX;
    coordGroup[7 * 37 + 1] = INT_MAX;
    // Group 0 (ignored): token 4
    coordGroup[4 * 37 + 1] = 0;

    const double shift[3] = {-11.25, 4.5, 9.75};
    verifyAlign(g, n, condCoord.data(), condIntCrd.data(), coordGroup.data(), nm, shift,
                "align mixed groups");
    // Now poison an anchor's g.coors with NaN -> main f.ok == false -> must still apply shift!
    g.coors[4 * 111 + 3] = std::numeric_limits<float>::quiet_NaN();
    verifyAlign(g, n, condCoord.data(), condIntCrd.data(), coordGroup.data(), nm, shift,
                "align main fit fail with shift");
  }

  // Randomized fuzzing across 150 diverse workloads
  std::mt19937 rng(0x13579BDFu);
  std::uniform_real_distribution<float> fdist(-100.f, 100.f);
  for (int trial = 0; trial < 150; ++trial) {
    const int n = 1 + (int)(rng() % 60);
    rfd4p::GenOut g;
    g.coors.resize((size_t)n * 111, 0.f);
    g.atomMask.assign((size_t)n * 37, 0);
    std::vector<float> condCoord((size_t)n * 111, NAN);
    std::vector<float> condIntCrd((size_t)n * 111, NAN);
    std::vector<int> coordGroup((size_t)n * 37, -1);
    rfd4p::OutNaming nm;
    if (trial % 3 != 0) {
      nm.emit.resize(n);
      for (int i = 0; i < n; ++i) nm.emit[i] = (rng() % 8 == 0) ? 0 : 1;
    }
    const int groupMode = trial % 4;
    for (int i = 0; i < n; ++i) {
      for (int a = 0; a < 37; ++a) {
        if (rng() % 5 != 0) continue;
        const size_t s = (size_t)i * 37 + (size_t)a;
        g.atomMask[s] = 1;
        g.coors[s * 3 + 0] = fdist(rng);
        g.coors[s * 3 + 1] = fdist(rng);
        g.coors[s * 3 + 2] = fdist(rng);
        if (rng() % 4 == 0) {
          condCoord[s * 3 + 0] = fdist(rng);
          condCoord[s * 3 + 1] = fdist(rng);
          condCoord[s * 3 + 2] = fdist(rng);
        }
        if (groupMode > 0 && rng() % 5 == 0) {
          condIntCrd[s * 3 + 0] = fdist(rng);
          condIntCrd[s * 3 + 1] = fdist(rng);
          condIntCrd[s * 3 + 2] = fdist(rng);
          if (groupMode == 1) coordGroup[s] = 1;  // already sorted single group
          else if (groupMode == 2) coordGroup[s] = 1 + (int)(rng() % 6);
          else coordGroup[s] = (int)(rng() % 10) - 2;  // includes -2, -1, 0, 1..7
        }
      }
    }
    const double shift[3] = {(double)fdist(rng), (double)fdist(rng), (double)fdist(rng)};
    const double* shiftPtr = (trial % 3 == 0) ? nullptr : shift;
    const float* intPtr = (groupMode == 0) ? nullptr : condIntCrd.data();
    const int* grpPtr = (groupMode == 0) ? nullptr : coordGroup.data();
    verifyAlign(g, n, condCoord.data(), intPtr, grpPtr, nm, shiftPtr, "align fuzz");
  }
}

// ============================================================================
// Paired 10-Cycle ABBA Benchmark (A1, B1, B2, A2)
// ============================================================================

void runBench() {
  using Clock = std::chrono::steady_clock;
  auto us = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
  };
  constexpr int kCycles = 10;
  uint64_t sink = 0;

  std::printf("\n=== 10-Cycle Paired ABBA Benchmarks (A1, B1, B2, A2) ===\n");

  // 1. matchInsertedAtoms: tiny (8x8 all-name), medium (37x37 mixed), large (256x256 mixed)
  {
    struct MatchCase {
      const char* label;
      size_t nSrc, nTgt, nUnmatched;
      int innerReps;
    };
    const MatchCase cases[] = {
        {"tiny   8x8   (all-name)", 8, 8, 0, 2000},
        {"medium 37x37 (name+8unm)", 37, 37, 8, 200},
        {"large  256x256 (all-name)", 256, 256, 0, 50},
        {"large  128x128 (32unm)", 128, 128, 32, 20},
    };
    std::mt19937 rng(42u);
    std::uniform_real_distribution<double> pdist(-25.0, 25.0);
    const char* elems[] = {"C", "N", "O", "S"};
    for (const auto& mc : cases) {
      std::vector<std::string> sn(mc.nSrc), se(mc.nSrc), tn(mc.nTgt), te(mc.nTgt);
      std::vector<std::array<double, 3>> sp(mc.nSrc), tp(mc.nTgt);
      for (size_t t = 0; t < mc.nTgt; ++t) {
        tn[t] = "AT" + std::to_string(t);
        te[t] = elems[t & 3];
        tp[t] = {pdist(rng), pdist(rng), pdist(rng)};
      }
      for (size_t s = 0; s < mc.nSrc; ++s) {
        sn[s] = (s < mc.nSrc - mc.nUnmatched) ? tn[(s * 7 + 3) % mc.nTgt]
                                              : ("UN" + std::to_string(s));
        se[s] = elems[s & 3];
        sp[s] = {pdist(rng), pdist(rng), pdist(rng)};
      }
      // Verify parity first
      std::vector<int> idxA, idxB;
      check(rfd4p::matchInsertedAtoms(sn, se, sp, tn, te, tp, idxB) ==
                ref::matchInsertedAtoms(sn, se, sp, tn, te, tp, idxA),
            "bench matchInsertedAtoms ok");
      checkVecEq(idxB, idxA, "bench matchInsertedAtoms idx");

      double tRef = 0.0, tOpt = 0.0;
      for (int c = 0; c < kCycles; ++c) {
        auto runA = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < mc.innerReps; ++r) {
            bool ok = ref::matchInsertedAtoms(sn, se, sp, tn, te, tp, idxA);
            sink = sink * 1315423911ULL + (uint64_t)ok + (uint64_t)(idxA.empty() ? 0 : idxA[0]);
          }
          return us(t0, Clock::now());
        };
        auto runB = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < mc.innerReps; ++r) {
            bool ok = rfd4p::matchInsertedAtoms(sn, se, sp, tn, te, tp, idxB);
            sink = sink * 1315423911ULL + (uint64_t)ok + (uint64_t)(idxB.empty() ? 0 : idxB[0]);
          }
          return us(t0, Clock::now());
        };
        tRef += runA();
        tOpt += runB();
        tOpt += runB();
        tRef += runA();
      }
      const double den = 2.0 * kCycles * mc.innerReps;
      std::printf("matchInsertedAtoms       %-26s: %8.3f -> %8.3f us  (%.2fx)\n", mc.label,
                  tRef / den, tOpt / den, tRef / tOpt);
    }
  }

  // 2. predictedInsertionMapping: tiny, medium, large (single & multi-chain)
  {
    struct PredCase {
      const char* label;
      int n, nUnidx, nChains, innerReps;
    };
    const PredCase cases[] = {
        {"tiny   N=32   U=4  C=1", 32, 4, 1, 500},
        {"medium N=400  U=24 C=4", 400, 24, 4, 40},
        {"large  N=1200 U=48 C=16", 1200, 48, 16, 10},
        {"large  N=2000 U=64 C=32", 2000, 64, 32, 4},
    };
    std::mt19937 rng(101u);
    std::uniform_real_distribution<float> ldist(-5.f, 5.f);
    for (const auto& pc : cases) {
      std::vector<float> logits((size_t)pc.n * (size_t)pc.n);
      for (float& x : logits) x = ldist(rng);
      std::vector<int> condIndex((size_t)pc.n * 37, 1);
      std::vector<uint8_t> emitted(pc.n, 1);
      std::vector<int> chain(pc.n);
      for (int tk = 0; tk < pc.n; ++tk) {
        const int ch = tk % pc.nChains;
        chain[tk] = ch < 26 ? (int)('A' + ch) : ((int)('A' + (ch % 26)) | ((int)('A' + (ch / 26)) << 8));
        if (tk < pc.nUnidx) {
          condIndex[(size_t)tk * 37 + 1] = 0;
          emitted[tk] = 0;
        }
      }
      auto rRef = ref::predictedInsertionMapping(pc.n, logits.data(), condIndex.data(), emitted, chain);
      auto rOpt = rfd4p::predictedInsertionMapping(pc.n, logits.data(), condIndex.data(), emitted, chain);
      checkVecEq(rOpt.source, rRef.source, "bench pred source");
      checkVecEq(rOpt.target, rRef.target, "bench pred target");

      double tRef = 0.0, tOpt = 0.0;
      for (int c = 0; c < kCycles; ++c) {
        auto runA = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < pc.innerReps; ++r) {
            auto res = ref::predictedInsertionMapping(pc.n, logits.data(), condIndex.data(),
                                                      emitted, chain);
            sink = sink * 1315423911ULL + (uint64_t)res.target.size() + (uint64_t)(res.target.empty() ? 0 : res.target[0]);
          }
          return us(t0, Clock::now());
        };
        auto runB = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < pc.innerReps; ++r) {
            auto res = rfd4p::predictedInsertionMapping(pc.n, logits.data(), condIndex.data(),
                                                        emitted, chain);
            sink = sink * 1315423911ULL + (uint64_t)res.target.size() + (uint64_t)(res.target.empty() ? 0 : res.target[0]);
          }
          return us(t0, Clock::now());
        };
        tRef += runA();
        tOpt += runB();
        tOpt += runB();
        tRef += runA();
      }
      const double den = 2.0 * kCycles * pc.innerReps;
      std::printf("predictedInsertionMapping %-25s: %8.2f -> %8.2f us  (%.2fx)\n", pc.label,
                  tRef / den, tOpt / den, tRef / tOpt);
    }
  }

  // 3. alignToInputFrame: tiny, medium sparse, large unconditioned, large sparse+groups, large dense
  {
    struct AlignCase {
      const char* label;
      int n, anchorEvery, nGroups, innerReps;
    };
    const AlignCase cases[] = {
        {"tiny   N=16   sparse", 16, 4, 2, 1000},
        {"medium N=500  0-anchor", 500, 0, 0, 200},
        {"medium N=500  sparse+grp", 500, 20, 8, 100},
        {"large  N=2000 0-anchor", 2000, 0, 0, 50},
        {"large  N=2000 sparse+grp", 2000, 25, 12, 30},
        {"large  N=2000 dense+grp", 2000, 2, 16, 20},
    };
    std::mt19937 rng(202u);
    std::uniform_real_distribution<float> fdist(-60.f, 60.f);
    for (const auto& ac : cases) {
      rfd4p::GenOut gBase;
      gBase.coors.assign((size_t)ac.n * 111, 0.f);
      gBase.atomMask.assign((size_t)ac.n * 37, 0);
      std::vector<float> condCoord((size_t)ac.n * 111, NAN);
      std::vector<float> condIntCrd((size_t)ac.n * 111, NAN);
      std::vector<int> coordGroup((size_t)ac.n * 37, -1);
      rfd4p::OutNaming nm;
      nm.emit.assign(ac.n, 1);
      for (int i = 0; i < ac.n; ++i) {
        if (i % 41 == 3) nm.emit[i] = 0;
        for (int a = 0; a < 8; ++a) {
          const size_t s = (size_t)i * 37 + (size_t)a;
          gBase.atomMask[s] = 1;
          gBase.coors[s * 3 + 0] = fdist(rng);
          gBase.coors[s * 3 + 1] = fdist(rng);
          gBase.coors[s * 3 + 2] = fdist(rng);
          if (ac.anchorEvery > 0 && (i % ac.anchorEvery == 0)) {
            condCoord[s * 3 + 0] = gBase.coors[s * 3 + 0] + 1.5f;
            condCoord[s * 3 + 1] = gBase.coors[s * 3 + 1] - 0.75f;
            condCoord[s * 3 + 2] = gBase.coors[s * 3 + 2] + 0.5f;
          }
          if (ac.nGroups > 0 && (i % 10 == 0)) {
            condIntCrd[s * 3 + 0] = gBase.coors[s * 3 + 0] + 0.25f;
            condIntCrd[s * 3 + 1] = gBase.coors[s * 3 + 1] - 0.25f;
            condIntCrd[s * 3 + 2] = gBase.coors[s * 3 + 2] + 0.1f;
            coordGroup[s] = 1 + ((i / 10) % ac.nGroups);
          }
        }
      }
      const double shift[3] = {15.0, -8.5, 4.25};
      rfd4p::GenOut gA = gBase, gB = gBase;
      ref::alignToInputFrame(gA, ac.n, condCoord.data(),
                             ac.nGroups > 0 ? condIntCrd.data() : nullptr,
                             ac.nGroups > 0 ? coordGroup.data() : nullptr, nm, shift);
      rfd4p::alignToInputFrame(gB, ac.n, condCoord.data(),
                               ac.nGroups > 0 ? condIntCrd.data() : nullptr,
                               ac.nGroups > 0 ? coordGroup.data() : nullptr, nm, shift);
      checkVecF(gB.coors, gA.coors, "bench alignToInputFrame parity");

      double tRef = 0.0, tOpt = 0.0;
      const float* icPtr = ac.nGroups > 0 ? condIntCrd.data() : nullptr;
      const int* cgPtr = ac.nGroups > 0 ? coordGroup.data() : nullptr;
      for (int c = 0; c < kCycles; ++c) {
        auto runA = [&]() {
          double total = 0.0;
          for (int r = 0; r < ac.innerReps; ++r) {
            gA.coors = gBase.coors;
            auto t0 = Clock::now();
            ref::alignToInputFrame(gA, ac.n, condCoord.data(), icPtr, cgPtr, nm, shift);
            total += us(t0, Clock::now());
            uint32_t bits = 0;
            std::memcpy(&bits, &gA.coors[0], sizeof(bits));
            sink = sink * 1315423911ULL + (uint64_t)bits;
          }
          return total;
        };
        auto runB = [&]() {
          double total = 0.0;
          for (int r = 0; r < ac.innerReps; ++r) {
            gB.coors = gBase.coors;
            auto t0 = Clock::now();
            rfd4p::alignToInputFrame(gB, ac.n, condCoord.data(), icPtr, cgPtr, nm, shift);
            total += us(t0, Clock::now());
            uint32_t bits = 0;
            std::memcpy(&bits, &gB.coors[0], sizeof(bits));
            sink = sink * 1315423911ULL + (uint64_t)bits;
          }
          return total;
        };
        tRef += runA();
        tOpt += runB();
        tOpt += runB();
        tRef += runA();
      }
      const double den = 2.0 * kCycles * ac.innerReps;
      std::printf("alignToInputFrame        %-26s: %8.2f -> %8.2f us  (%.2fx)\n", ac.label,
                  tRef / den, tOpt / den, tRef / tOpt);
    }
  }

  // 4. postprocess: tiny (N=16), medium (N=500), large (N=2000)
  {
    struct PostCase {
      const char* label;
      int n, innerReps;
    };
    const PostCase cases[] = {
        {"tiny   N=16   (147 types)", 16, 1000},
        {"medium N=500  (147 types)", 500, 50},
        {"large  N=2000 (147 types)", 2000, 15},
    };
    std::mt19937 rng(303u);
    std::uniform_real_distribution<float> fdist(-10.f, 10.f);
    const int nTypes = 147;
    std::vector<int> allowed(rfd4p::tables::ALLOWED_RESIDUE_TYPES.begin(),
                             rfd4p::tables::ALLOWED_RESIDUE_TYPES.end());
    std::vector<int> legal((size_t)nTypes * 37, 0);
    for (int rt = 0; rt < rfd4p::tables::N_TOKENS && rt < nTypes; ++rt) {
      for (int s : rfd4p::tables::TOKEN_ATOM_ORDER()[rt]) legal[(size_t)rt * 37 + s] = 1;
    }
    for (const auto& pc : cases) {
      std::vector<float> logits((size_t)pc.n * nTypes), coorsFlat((size_t)pc.n * 111),
          presence((size_t)pc.n * 37, 1.f), caNm((size_t)pc.n * 3), emit(pc.n, 1.f),
          pad(pc.n, 0.f);
      std::vector<int> seq(pc.n, 0), tokenType(pc.n, 0), coordGroup((size_t)pc.n * 37, -1);
      for (float& x : logits) x = fdist(rng);
      for (float& x : coorsFlat) x = fdist(rng);
      for (float& x : caNm) x = fdist(rng);
      for (int i = 0; i < pc.n; ++i) seq[i] = (i % 2 == 0) ? 0 : (1 + (i % 20));
      auto oRef = ref::postprocess(pc.n, nTypes, logits, coorsFlat, presence, caNm, seq, tokenType,
                                   coordGroup, allowed, legal, emit, pad);
      auto oOpt = rfd4p::postprocess(pc.n, nTypes, logits, coorsFlat, presence, caNm, seq,
                                     tokenType, coordGroup, allowed, legal, emit, pad);
      checkVecEq(oOpt.residueType, oRef.residueType, "bench postprocess rt");
      checkVecEq(oOpt.atomMask, oRef.atomMask, "bench postprocess mask");
      checkVecF(oOpt.coors, oRef.coors, "bench postprocess coors");

      double tRef = 0.0, tOpt = 0.0;
      for (int c = 0; c < kCycles; ++c) {
        auto runA = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < pc.innerReps; ++r) {
            auto o = ref::postprocess(pc.n, nTypes, logits, coorsFlat, presence, caNm, seq,
                                      tokenType, coordGroup, allowed, legal, emit, pad);
            sink = sink * 1315423911ULL + (uint64_t)o.residueType[0];
          }
          return us(t0, Clock::now());
        };
        auto runB = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < pc.innerReps; ++r) {
            auto o = rfd4p::postprocess(pc.n, nTypes, logits, coorsFlat, presence, caNm, seq,
                                        tokenType, coordGroup, allowed, legal, emit, pad);
            sink = sink * 1315423911ULL + (uint64_t)o.residueType[0];
          }
          return us(t0, Clock::now());
        };
        tRef += runA();
        tOpt += runB();
        tOpt += runB();
        tRef += runA();
      }
      const double den = 2.0 * kCycles * pc.innerReps;
      std::printf("postprocess              %-26s: %8.2f -> %8.2f us  (%.2fx)\n", pc.label,
                  tRef / den, tOpt / den, tRef / tOpt);
    }
  }

  // 5. applyInsertion: medium (40 motifs) and large (200 motifs)
  {
    struct ApplyCase {
      const char* label;
      int n, nMotifs, innerReps;
    };
    const ApplyCase cases[] = {
        {"medium N=200  M=40", 200, 40, 200},
        {"large  N=1000 M=200", 1000, 200, 40},
    };
    std::mt19937 rng(404u);
    std::uniform_real_distribution<float> fdist(-40.f, 40.f);
    for (const auto& ac : cases) {
      rfd4p::GenOut g;
      g.coors.assign((size_t)ac.n * 111, 0.f);
      g.atomMask.assign((size_t)ac.n * 37, 0);
      g.residueType.resize(ac.n);
      std::vector<int> resType(ac.n);
      std::vector<float> coords((size_t)ac.n * 111, NAN), condCoord((size_t)ac.n * 111, NAN),
          condIntCrd((size_t)ac.n * 111, NAN);
      std::vector<int> coordGroup((size_t)ac.n * 37, -1);
      rfd4p::OutNaming naming;
      naming.in.inName.assign((size_t)ac.n * 37, 0);
      naming.in.inElem.assign((size_t)ac.n * 37, 0);
      rfd4p::Insertion ins;
      for (int i = 0; i < ac.n; ++i) {
        const int rt = 1 + (i % 20);
        g.residueType[i] = rt;
        resType[i] = rt;
        int inS = 0;
        for (int s : rfd4p::tables::TOKEN_ATOM_ORDER()[rt]) {
          const size_t at = (size_t)i * 37 + s;
          g.atomMask[at] = 1;
          for (int c = 0; c < 3; ++c) {
            g.coors[at * 3 + c] = fdist(rng);
            coords[at * 3 + c] = fdist(rng);
            condCoord[at * 3 + c] = fdist(rng);
          }
          coordGroup[at] = 1;
          const std::string nm = rfd4p::tables::TOKEN_ATOMS[rt][s];
          packStr(&naming.in.inName[(size_t)i * 37 + inS], 1, nm);
          packStr(&naming.in.inElem[(size_t)i * 37 + inS], 1, nm.substr(0, 1));
          ++inS;
        }
      }
      for (int m = 0; m < ac.nMotifs; ++m) {
        ins.source.push_back(m);
        ins.target.push_back(ac.nMotifs + m);
      }
      std::vector<uint8_t> insA, insB;
      std::vector<int> csA, csB, saA, saB;
      std::vector<float> ccA = condCoord, ccB = condCoord;
      std::vector<int> cgA = coordGroup, cgB = coordGroup;
      bool amA = false, amB = false;
      ref::applyInsertion(g, ac.n, ins, naming, resType.data(), coords.data(), ccA.data(),
                          condIntCrd.data(), cgA.data(), insA, &csA, false, &amA, &saA);
      rfd4p::applyInsertion(g, ac.n, ins, naming, resType.data(), coords.data(), ccB.data(),
                            condIntCrd.data(), cgB.data(), insB, &csB, false, &amB, &saB);
      check(amA == amB, "bench applyInsertion allMatched");
      checkVecEq(insB, insA, "bench applyInsertion isIns");
      checkVecF(ccB, ccA, "bench applyInsertion condCoord");

      double tRef = 0.0, tOpt = 0.0;
      for (int c = 0; c < kCycles; ++c) {
        auto runA = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < ac.innerReps; ++r) {
            ref::applyInsertion(g, ac.n, ins, naming, resType.data(), coords.data(), ccA.data(),
                                condIntCrd.data(), cgA.data(), insA, &csA, true, &amA, &saA);
            sink = sink * 1315423911ULL + (uint64_t)amA;
          }
          return us(t0, Clock::now());
        };
        auto runB = [&]() {
          auto t0 = Clock::now();
          for (int r = 0; r < ac.innerReps; ++r) {
            rfd4p::applyInsertion(g, ac.n, ins, naming, resType.data(), coords.data(), ccB.data(),
                                  condIntCrd.data(), cgB.data(), insB, &csB, true, &amB, &saB);
            sink = sink * 1315423911ULL + (uint64_t)amB;
          }
          return us(t0, Clock::now());
        };
        tRef += runA();
        tOpt += runB();
        tOpt += runB();
        tRef += runA();
      }
      const double den = 2.0 * kCycles * ac.innerReps;
      std::printf("applyInsertion           %-26s: %8.2f -> %8.2f us  (%.2fx)\n", ac.label,
                  tRef / den, tOpt / den, tRef / tOpt);
    }
  }

  std::printf("bench checksum=0x%llx\n", (unsigned long long)sink);
}

}  // namespace

int main(int argc, char** argv) {
  testHelpers();
  testPostprocess();
  testMatchInsertedAtoms();
  testPredictedInsertionMapping();
  testApplyAndResolveInsertion();
  testAlignToInputFrame();
  std::printf("generate_postprocess_perf_parity_test: DIFFS=0 OK\n");
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) runBench();
  }
  return 0;
}
