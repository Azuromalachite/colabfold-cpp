// Standalone 0-ULP bit-exact parity (all 4 IEEE-754 rounding modes) and warm ABBA benchmark
// for rfd4p::symmetry::permuteGtSubunits in rfd4p/src/symmetry.h.
//
// Build & run from repository root:
//   g++ -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -Irfd4p/src rfd4p/src/symmetry_permute_perf_parity_test.cpp -o /tmp/sym_perm_test && /tmp/sym_perm_test
//   /tmp/sym_perm_test --bench
//   /tmp/sym_perm_test --dump /tmp/out.bin
#include "symmetry.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using rfd4p::symmetry::View;

constexpr double kPi = 3.14159265358979323846;

uint64_t f64Bits(double x) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

bool rawExactDouble(double a, double b) noexcept {
  if (std::isnan(a) && std::isnan(b)) return true;
  return f64Bits(a) == f64Bits(b);
}

uint64_t canonicalBits(double x) noexcept {
  if (std::isnan(x)) return 0x7ff8000000000000ULL;
  return f64Bits(x);
}

// ============================================================================
// Verbatim unpatched 61cf0025b permuteGtSubunits reference oracle
// ============================================================================
namespace ref_unpatched {

using namespace rfd4p::symmetry;

inline std::vector<double> permuteGtSubunits(const std::vector<double>& pred, const std::vector<double>& gt,
                                             const View& v, const std::vector<uint8_t>& frame,
                                             const std::vector<uint8_t>& score, bool align = true,
                                             int maxPermutations = 720) {
  if (v.n < 0) throw std::invalid_argument("rfd4p::symmetry::permuteGtSubunits: negative View atom count");
  const int n = v.n;
  if (pred.size() / 3 < (size_t)n || gt.size() / 3 < (size_t)n ||
      frame.size() < (size_t)n || score.size() < (size_t)n) {
    throw std::invalid_argument("rfd4p::symmetry::permuteGtSubunits: coordinate or mask buffer smaller than v.n");
  }
  std::vector<int> classes(n);
  for (int i = 0; i < n; ++i) classes[i] = (align && frame[i] ? 1 : 0) + 2 * (score[i] ? 1 : 0);
  const detail::SubunitGroups sg = detail::extractSubunitGroups(v, classes, maxPermutations);
  if (sg.totalCount == 1) return gt;

  std::vector<uint8_t> valid(n), fit(n), scored(n);
  int nScored = 0, nFit = 0;
  int firstFit = -1, firstScored = -1;
  bool sameFitScored = align;
  for (int i = 0; i < n; ++i) {
    valid[i] = finiteAt(gt, i);
    const bool observed = valid[i] && finiteAt(pred, i);
    fit[i] = frame[i] && observed;
    scored[i] = score[i] && observed;
    if (fit[i]) { if (firstFit < 0) firstFit = i; ++nFit; }
    if (scored[i]) { if (firstScored < 0) firstScored = i; ++nScored; }
    if (fit[i] != scored[i]) sameFitScored = false;
  }
  if (nScored == 0 || (align && nFit == 0)) return gt;

  const size_t nGroups = sg.groups.size();
  std::vector<uint8_t> inSlot(n, 0);
  for (size_t g = 0; g < nGroups; ++g) {
    for (const auto& sl : sg.groups[g]) {
      for (const int idx : sl) inSlot[idx] = 1;
    }
  }
  std::vector<int> fixedAtoms;
  fixedAtoms.reserve(n);
  for (int i = 0; i < n; ++i) if (!inSlot[i]) fixedAtoms.push_back(i);

  std::vector<std::vector<uint8_t>> compat(nGroups);
  for (size_t g = 0; g < nGroups; ++g) {
    const auto& grp = sg.groups[g];
    const size_t m = grp.size();
    compat[g].assign(m * m, 1);
    for (size_t a = 0; a < m; ++a) {
      for (size_t b = 0; b < m; ++b) {
        if (a == b) continue;
        const auto& sa = grp[a];
        const auto& sb = grp[b];
        uint8_t ok = 1;
        for (size_t k = 0; k < sa.size(); ++k) {
          if (valid[sb[k]] != valid[sa[k]]) { ok = 0; break; }
        }
        compat[g][a * m + b] = ok;
      }
    }
  }

  std::vector<std::vector<int>> groupPermsFlat(nGroups);
  std::vector<size_t> groupPermCount(nGroups, 0);
  for (size_t g = 0; g < nGroups; ++g) {
    const size_t m = sg.groups[g].size();
    std::vector<int> p(m);
    std::iota(p.begin(), p.end(), 0);
    size_t fact = 1;
    for (size_t f = 2; f <= m; ++f) fact *= f;
    groupPermsFlat[g].reserve(fact * m);
    do {
      groupPermsFlat[g].insert(groupPermsFlat[g].end(), p.begin(), p.end());
      ++groupPermCount[g];
    } while (std::next_permutation(p.begin(), p.end()));
  }

  std::vector<int> validCandPerms;
  size_t nValid = 0;
  {
    std::vector<size_t> strides(nGroups, 1);
    for (size_t g = 1; g < nGroups; ++g) strides[g] = strides[g - 1] * groupPermCount[g - 1];
    validCandPerms.reserve((size_t)sg.totalCount * nGroups);
    std::vector<int> cur(nGroups);
    for (int64_t ci = 0; ci < sg.totalCount; ++ci) {
      bool ok = true;
      for (size_t g = 0; g < nGroups; ++g) {
        const size_t pi = ((size_t)ci / strides[g]) % groupPermCount[g];
        cur[g] = (int)pi;
        const size_t m = sg.groups[g].size();
        const int* p = groupPermsFlat[g].data() + pi * m;
        for (size_t a = 0; a < m; ++a) {
          if (!compat[g][a * m + (size_t)p[a]]) { ok = false; break; }
        }
        if (!ok) break;
      }
      if (ok) {
        validCandPerms.insert(validCandPerms.end(), cur.begin(), cur.end());
        ++nValid;
      }
    }
  }
  if (nValid <= 1) return gt;

  double mobileCenter[3] = {0, 0, 0};
  double mSum[3] = {0, 0, 0};
  double gt0[3] = {0, 0, 0};
  if (align) {
    const double m0[3] = {pred[firstFit * 3], pred[firstFit * 3 + 1], pred[firstFit * 3 + 2]};
    for (int i = firstFit; i < n; ++i) {
      if (!fit[i]) continue;
      for (int k = 0; k < 3; ++k) mobileCenter[k] += pred[i * 3 + k] - m0[k];
    }
    for (int k = 0; k < 3; ++k) mobileCenter[k] = m0[k] + mobileCenter[k] / (double)nFit;
    const double gAnchor[3] = {gt[firstFit * 3], gt[firstFit * 3 + 1], gt[firstFit * 3 + 2]};
    for (int i = firstFit; i < n; ++i) {
      if (!fit[i]) continue;
      for (int k = 0; k < 3; ++k) gt0[k] += gt[i * 3 + k] - gAnchor[k];
    }
    for (int k = 0; k < 3; ++k) gt0[k] = gAnchor[k] + gt0[k] / (double)nFit;
  } else {
    const double pAnchor[3] = {pred[firstScored * 3], pred[firstScored * 3 + 1], pred[firstScored * 3 + 2]};
    for (int i = firstScored; i < n; ++i) {
      if (!scored[i]) continue;
      for (int k = 0; k < 3; ++k) mobileCenter[k] += pred[i * 3 + k] - pAnchor[k];
    }
    for (int k = 0; k < 3; ++k) mobileCenter[k] = pAnchor[k] + mobileCenter[k] / (double)nScored;
    for (int k = 0; k < 3; ++k) gt0[k] = mobileCenter[k];
  }

  std::vector<double> uCoord((size_t)n * 3, 0.0), vCoord((size_t)n * 3, 0.0);
  double Usum[3] = {0, 0, 0};
  double Usq = 0.0, UfitSq = 0.0;
  for (int i = 0; i < n; ++i) {
    if (fit[i] || scored[i]) {
      const double ux = pred[i * 3 + 0] - mobileCenter[0];
      const double uy = pred[i * 3 + 1] - mobileCenter[1];
      const double uz = pred[i * 3 + 2] - mobileCenter[2];
      uCoord[i * 3 + 0] = ux; uCoord[i * 3 + 1] = uy; uCoord[i * 3 + 2] = uz;
      if (fit[i]) {
        mSum[0] += ux; mSum[1] += uy; mSum[2] += uz;
        UfitSq += ux * ux + uy * uy + uz * uz;
      }
      if (scored[i]) {
        Usum[0] += ux; Usum[1] += uy; Usum[2] += uz;
        Usq += ux * ux + uy * uy + uz * uz;
      }
    }
    if (valid[i]) {
      vCoord[i * 3 + 0] = gt[i * 3 + 0] - gt0[0];
      vCoord[i * 3 + 1] = gt[i * 3 + 1] - gt0[1];
      vCoord[i * 3 + 2] = gt[i * 3 + 2] - gt0[2];
    }
  }

  struct BlockMoments {
    double muFit[3] = {0, 0, 0};
    double MFit[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double Vsum[3] = {0, 0, 0};
    double Qsc = 0.0;
    double Qfit = 0.0;
    double Csc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  };

  auto accumPair = [&](BlockMoments& bm, int dstAtom, int srcAtom) {
    const double vx = vCoord[srcAtom * 3 + 0];
    const double vy = vCoord[srcAtom * 3 + 1];
    const double vz = vCoord[srcAtom * 3 + 2];
    if (align && fit[dstAtom]) {
      const double ux = uCoord[dstAtom * 3 + 0];
      const double uy = uCoord[dstAtom * 3 + 1];
      const double uz = uCoord[dstAtom * 3 + 2];
      bm.muFit[0] += vx; bm.muFit[1] += vy; bm.muFit[2] += vz;
      bm.Qfit += vx * vx + vy * vy + vz * vz;
      bm.MFit[0] += ux * vx; bm.MFit[1] += ux * vy; bm.MFit[2] += ux * vz;
      bm.MFit[3] += uy * vx; bm.MFit[4] += uy * vy; bm.MFit[5] += uy * vz;
      bm.MFit[6] += uz * vx; bm.MFit[7] += uz * vy; bm.MFit[8] += uz * vz;
    }
    if (scored[dstAtom]) {
      bm.Qsc += vx * vx + vy * vy + vz * vz;
      if (!sameFitScored) {
        const double ux = uCoord[dstAtom * 3 + 0];
        const double uy = uCoord[dstAtom * 3 + 1];
        const double uz = uCoord[dstAtom * 3 + 2];
        bm.Vsum[0] += vx; bm.Vsum[1] += vy; bm.Vsum[2] += vz;
        if (align) {
          bm.Csc[0] += ux * vx; bm.Csc[1] += ux * vy; bm.Csc[2] += ux * vz;
          bm.Csc[3] += uy * vx; bm.Csc[4] += uy * vy; bm.Csc[5] += uy * vz;
          bm.Csc[6] += uz * vx; bm.Csc[7] += uz * vy; bm.Csc[8] += uz * vz;
        } else {
          bm.Csc[0] += ux * vx;
          bm.Csc[4] += uy * vy;
          bm.Csc[8] += uz * vz;
        }
      }
    }
  };

  BlockMoments fixedBm;
  for (const int i : fixedAtoms) accumPair(fixedBm, i, i);

  std::vector<std::vector<BlockMoments>> pairBm(nGroups);
  for (size_t g = 0; g < nGroups; ++g) {
    const auto& grp = sg.groups[g];
    const size_t m = grp.size();
    const size_t slLen = grp[0].size();
    pairBm[g].resize(m * m);

    if (sameFitScored) {
      auto isContiguous = [](const std::vector<int>& sl) -> bool {
        if (sl.empty()) return true;
        const int base = sl[0];
        if (sl.back() - base + 1 != (int)sl.size()) return false;
        for (size_t k = 1; k < sl.size(); ++k) if (sl[k] != base + (int)k) return false;
        return true;
      };
      std::vector<uint8_t> slotContig(m, 0);
      std::vector<std::vector<size_t>> activePos(m);
      std::vector<std::vector<double>> packV(m);
      for (size_t a = 0; a < m; ++a) {
        slotContig[a] = isContiguous(grp[a]) ? 1 : 0;
        activePos[a].reserve(slLen);
        for (size_t k = 0; k < slLen; ++k) if (fit[grp[a][k]]) activePos[a].push_back(k);
        if (!slotContig[a]) {
          packV[a].resize(slLen * 3);
          const auto& sb = grp[a];
          for (size_t k = 0; k < slLen; ++k) {
            const int idx = sb[k];
            packV[a][k * 3 + 0] = vCoord[idx * 3 + 0];
            packV[a][k * 3 + 1] = vCoord[idx * 3 + 1];
            packV[a][k * 3 + 2] = vCoord[idx * 3 + 2];
          }
        }
      }
      std::vector<double> packU, packVb;
      for (size_t a = 0; a < m; ++a) {
        const auto& ap = activePos[a];
        const size_t na = ap.size();
        if (na == 0) continue;
        const bool dense = (na == slLen);
        const double* uPtr = nullptr;
        if (dense && slotContig[a]) {
          uPtr = uCoord.data() + (size_t)grp[a][0] * 3;
        } else {
          packU.resize(na * 3);
          const auto& sa = grp[a];
          for (size_t p = 0; p < na; ++p) {
            const int idx = sa[ap[p]];
            packU[p * 3 + 0] = uCoord[idx * 3 + 0];
            packU[p * 3 + 1] = uCoord[idx * 3 + 1];
            packU[p * 3 + 2] = uCoord[idx * 3 + 2];
          }
          uPtr = packU.data();
        }
        for (size_t b = 0; b < m; ++b) {
          if (!compat[g][a * m + b]) continue;
          const double* vPtr = nullptr;
          if (dense && slotContig[b]) {
            vPtr = vCoord.data() + (size_t)grp[b][0] * 3;
          } else if (dense) {
            vPtr = packV[b].data();
          } else {
            packVb.resize(na * 3);
            const auto& sb = grp[b];
            for (size_t p = 0; p < na; ++p) {
              const int idx = sb[ap[p]];
              packVb[p * 3 + 0] = vCoord[idx * 3 + 0];
              packVb[p * 3 + 1] = vCoord[idx * 3 + 1];
              packVb[p * 3 + 2] = vCoord[idx * 3 + 2];
            }
            vPtr = packVb.data();
          }
          double mu0 = 0, mu1 = 0, mu2 = 0, qsc = 0;
          double m00 = 0, m01 = 0, m02 = 0, m10 = 0, m11 = 0, m12 = 0, m20 = 0, m21 = 0, m22 = 0;
          for (size_t p = 0; p < na; ++p) {
            const double ux = uPtr[p * 3 + 0], uy = uPtr[p * 3 + 1], uz = uPtr[p * 3 + 2];
            const double vx = vPtr[p * 3 + 0], vy = vPtr[p * 3 + 1], vz = vPtr[p * 3 + 2];
            mu0 += vx; mu1 += vy; mu2 += vz;
            qsc += vx * vx + vy * vy + vz * vz;
            m00 += ux * vx; m01 += ux * vy; m02 += ux * vz;
            m10 += uy * vx; m11 += uy * vy; m12 += uy * vz;
            m20 += uz * vx; m21 += uz * vy; m22 += uz * vz;
          }
          BlockMoments& bm = pairBm[g][a * m + b];
          bm.muFit[0] = mu0; bm.muFit[1] = mu1; bm.muFit[2] = mu2;
          bm.Qsc = qsc; bm.Qfit = qsc;
          bm.MFit[0] = m00; bm.MFit[1] = m01; bm.MFit[2] = m02;
          bm.MFit[3] = m10; bm.MFit[4] = m11; bm.MFit[5] = m12;
          bm.MFit[6] = m20; bm.MFit[7] = m21; bm.MFit[8] = m22;
        }
      }
    } else {
      for (size_t a = 0; a < m; ++a) {
        const auto& sa = grp[a];
        std::vector<size_t> activePos;
        activePos.reserve(slLen);
        for (size_t k = 0; k < slLen; ++k) if (fit[sa[k]] || scored[sa[k]]) activePos.push_back(k);
        for (size_t b = 0; b < m; ++b) {
          if (!compat[g][a * m + b]) continue;
          const auto& sb = grp[b];
          BlockMoments& bm = pairBm[g][a * m + b];
          for (const size_t k : activePos) accumPair(bm, sa[k], sb[k]);
        }
      }
    }
  }

  std::vector<double> approxErr(nValid, INFINITY);
  std::vector<uint8_t> candUncertain(nValid, 0);
  double bestApprox = INFINITY;
  double maxVsq = 0.0, maxDNorm2 = 0.0;
  const double invNFit = align ? (1.0 / (double)nFit) : 0.0;
  const double invNScored = 1.0 / (double)nScored;

  for (size_t ci = 0; ci < nValid; ++ci) {
    double muFit[3] = {fixedBm.muFit[0], fixedBm.muFit[1], fixedBm.muFit[2]};
    double MFit[9];
    for (int k = 0; k < 9; ++k) MFit[k] = fixedBm.MFit[k];
    double Vsum[3] = {fixedBm.Vsum[0], fixedBm.Vsum[1], fixedBm.Vsum[2]};
    double Vsq = fixedBm.Qsc;
    double VfitSq = sameFitScored ? fixedBm.Qsc : fixedBm.Qfit;
    double Csc[9];
    for (int k = 0; k < 9; ++k) Csc[k] = fixedBm.Csc[k];

    const int* candPermRow = validCandPerms.data() + ci * nGroups;
    for (size_t g = 0; g < nGroups; ++g) {
      const size_t m = sg.groups[g].size();
      const int* p = groupPermsFlat[g].data() + (size_t)candPermRow[g] * m;
      for (size_t a = 0; a < m; ++a) {
        const BlockMoments& bm = pairBm[g][a * m + (size_t)p[a]];
        Vsq += bm.Qsc;
        if (align) {
          muFit[0] += bm.muFit[0]; muFit[1] += bm.muFit[1]; muFit[2] += bm.muFit[2];
          if (!sameFitScored) VfitSq += bm.Qfit;
          for (int k = 0; k < 9; ++k) MFit[k] += bm.MFit[k];
        }
        if (!sameFitScored) {
          Vsum[0] += bm.Vsum[0]; Vsum[1] += bm.Vsum[1]; Vsum[2] += bm.Vsum[2];
          if (align) {
            for (int k = 0; k < 9; ++k) Csc[k] += bm.Csc[k];
          } else {
            Csc[0] += bm.Csc[0]; Csc[4] += bm.Csc[4]; Csc[8] += bm.Csc[8];
          }
        }
      }
    }
    if (sameFitScored) VfitSq = Vsq;
    if (Vsq > maxVsq) maxVsq = Vsq;

    double sse = INFINITY;
    bool unc = false;
    if (!align) {
      sse = Usq + Vsq - 2.0 * (Csc[0] + Csc[4] + Csc[8]);
    } else {
      const double dBar[3] = {muFit[0] * invNFit, muFit[1] * invNFit, muFit[2] * invNFit};
      const double fixedCenter[3] = {gt0[0] + dBar[0], gt0[1] + dBar[1], gt0[2] + dBar[2]};
      double h[9];
      double hMax = 0.0;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          const double hij = MFit[r * 3 + c] - mSum[r] * dBar[c];
          h[r * 3 + c] = hij;
          hMax = std::max(hMax, std::fabs(hij));
        }
      }
      const double covScale = std::sqrt(UfitSq * VfitSq);
      if (!(covScale >= 0.0) || hMax <= 1e-6 * covScale) unc = true;
      const rfd4p::superpose::Fit f = rfd4p::superpose::fitFromCovariance(h, fixedCenter, mobileCenter, &unc);
      const double* R = f.R;
      const double* C = sameFitScored ? MFit : Csc;
      const double* Vs = sameFitScored ? muFit : Vsum;
      const double ru[3] = {
          R[0] * Usum[0] + R[1] * Usum[1] + R[2] * Usum[2],
          R[3] * Usum[0] + R[4] * Usum[1] + R[5] * Usum[2],
          R[6] * Usum[0] + R[7] * Usum[1] + R[8] * Usum[2]};
      const double traceRC =
          R[0] * C[0] + R[1] * C[3] + R[2] * C[6] +
          R[3] * C[1] + R[4] * C[4] + R[5] * C[7] +
          R[6] * C[2] + R[7] * C[5] + R[8] * C[8];
      const double dNorm2 = dBar[0] * dBar[0] + dBar[1] * dBar[1] + dBar[2] * dBar[2];
      if (dNorm2 > maxDNorm2) maxDNorm2 = dNorm2;
      const double dDotDiff =
          dBar[0] * (ru[0] - Vs[0]) + dBar[1] * (ru[1] - Vs[1]) + dBar[2] * (ru[2] - Vs[2]);
      sse = Usq + Vsq + (double)nScored * dNorm2 + 2.0 * dDotDiff - 2.0 * traceRC;
    }
    const double err = sse * invNScored;
    if (!std::isfinite(err)) unc = true;
    approxErr[ci] = err;
    candUncertain[ci] = unc ? 1 : 0;
    if (!unc && err < bestApprox) bestApprox = err;
  }

  const double scaleTerm = (Usq + maxVsq + (double)nScored * maxDNorm2) * invNScored;
  const double margin = 1e-8 * scaleTerm + 1e-8;
  std::vector<size_t> survivors;
  for (size_t ci = 0; ci < nValid; ++ci) {
    if (candUncertain[ci] || approxErr[ci] <= bestApprox + 2.0 * margin) survivors.push_back(ci);
  }

  size_t winner = 0;
  if (survivors.size() == 1 && !candUncertain[survivors[0]]) {
    winner = survivors[0];
  } else {
    std::vector<int> candMap(n);
    std::vector<double> target((size_t)n * 3);
    double bestExact = INFINITY;
    for (const size_t ci : survivors) {
      std::iota(candMap.begin(), candMap.end(), 0);
      const int* candPermRow = validCandPerms.data() + ci * nGroups;
      for (size_t g = 0; g < nGroups; ++g) {
        const auto& grp = sg.groups[g];
        const size_t m = grp.size();
        const int* p = groupPermsFlat[g].data() + (size_t)candPermRow[g] * m;
        for (size_t a = 0; a < m; ++a) {
          const auto& sa = grp[a];
          const auto& sb = grp[p[a]];
          for (size_t k = 0; k < sa.size(); ++k) candMap[sa[k]] = sb[k];
        }
      }
      for (int i = 0; i < n; ++i) {
        const int s = candMap[i];
        target[i * 3 + 0] = gt[s * 3 + 0];
        target[i * 3 + 1] = gt[s * 3 + 1];
        target[i * 3 + 2] = gt[s * 3 + 2];
      }
      double err = 0;
      if (align) {
        const rfd4p::superpose::Fit f = rfd4p::superpose::superimposeMasked(target, pred, fit);
        const double* R = f.R;
        for (int i = 0; i < n; ++i) {
          if (!scored[i]) continue;
          const double x = pred[i * 3 + 0] - f.mobileCenter[0];
          const double y = pred[i * 3 + 1] - f.mobileCenter[1];
          const double z = pred[i * 3 + 2] - f.mobileCenter[2];
          const double d0 = (x * R[0] + y * R[1] + z * R[2] + f.fixedCenter[0]) - target[i * 3 + 0];
          const double d1 = (x * R[3] + y * R[4] + z * R[5] + f.fixedCenter[1]) - target[i * 3 + 1];
          const double d2 = (x * R[6] + y * R[7] + z * R[8] + f.fixedCenter[2]) - target[i * 3 + 2];
          err += d0 * d0 + d1 * d1 + d2 * d2;
        }
      } else {
        for (int i = 0; i < n; ++i) {
          if (!scored[i]) continue;
          const double d0 = pred[i * 3 + 0] - target[i * 3 + 0];
          const double d1 = pred[i * 3 + 1] - target[i * 3 + 1];
          const double d2 = pred[i * 3 + 2] - target[i * 3 + 2];
          err += d0 * d0 + d1 * d1 + d2 * d2;
        }
      }
      err /= nScored;
      if (err < bestExact) { bestExact = err; winner = ci; }
    }
  }

  std::vector<double> out = gt;
  if (winner != 0) {
    const int* winnerPermRow = validCandPerms.data() + winner * nGroups;
    for (size_t g = 0; g < nGroups; ++g) {
      const auto& grp = sg.groups[g];
      const size_t m = grp.size();
      const int* p = groupPermsFlat[g].data() + (size_t)winnerPermRow[g] * m;
      for (size_t a = 0; a < m; ++a) {
        if ((size_t)p[a] == a) continue;
        const auto& sa = grp[a];
        const auto& sb = grp[p[a]];
        for (size_t k = 0; k < sa.size(); ++k) {
          const int d = sa[k], s = sb[k];
          out[d * 3 + 0] = gt[s * 3 + 0];
          out[d * 3 + 1] = gt[s * 3 + 1];
          out[d * 3 + 2] = gt[s * 3 + 2];
        }
      }
    }
  }
  return out;
}

}  // namespace ref_unpatched

struct TestCase {
  std::string name;
  View view;
  std::vector<double> gt, pred;
  std::vector<uint8_t> frame, score;
  bool align = true;
};

// Build cyclic (C_m) or dihedral (D_{m/2}) globular homomer with configurable symmetry breaking,
// partial masks, interleaved (non-contiguous) slots, residual fixed atoms, NaN/Inf, and shift.
TestCase makeHomomerCase(const std::string& name, int m, int slLen, uint64_t seed,
                         bool dihedral, double noise, double symBreak,
                         int maskMode,  // 0=dense, 1=uniform partial(CA), 2=fit!=scored, 3=noAlign
                         bool interleave, int fixedCount,
                         bool addAsymNaN, bool addInf, double shift) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  TestCase tc;
  tc.name = name;
  tc.align = (maskMode != 3);
  auto& v = tc.view;
  const int n = m * slLen + fixedCount;
  v.n = n;
  v.element.resize(n); v.chainId.resize(n); v.chainIid.resize(n);
  v.insCode.resize(n); v.resName.resize(n); v.atomName.resize(n);
  v.pnUnit.resize(n); v.charge.assign(n, 0); v.resId.resize(n);
  v.molIid.resize(n); v.molEntity.resize(n); v.isPolymer.assign(n, 1);
  tc.gt.assign((size_t)n * 3, 0.0);
  tc.pred.assign((size_t)n * 3, 0.0);
  tc.frame.assign(n, 1);
  tc.score.assign(n, 1);

  std::vector<double> proto((size_t)slLen * 3);
  for (int k = 0; k < slLen; ++k) {
    const double t = (double)k / (double)std::max(1, slLen);
    const double theta = 2.0 * kPi * t * 17.0;
    const double phi = std::acos(1.0 - 2.0 * (((uint32_t)k * 2654435761u & 0xFFFFu) / 65536.0));
    const double r = 10.0 + 16.0 * std::cbrt(t);
    // Anisotropic 3D protein fold (distinct principal axes so real-world fits are well-conditioned)
    proto[(size_t)k * 3 + 0] = 30.0 + 1.35 * r * std::sin(phi) * std::cos(theta) + 0.3 * nd(rng);
    proto[(size_t)k * 3 + 1] = 10.0 + 0.90 * r * std::sin(phi) * std::sin(theta) + 0.3 * nd(rng);
    proto[(size_t)k * 3 + 2] = 0.55 * r * std::cos(phi) + 0.3 * nd(rng);
  }

  const double a1 = 0.73 + 0.07 * (double)(seed % 11);
  const double a2 = -1.12 + 0.05 * (double)(seed % 7);
  const double a3 = 0.41;
  const double c1 = std::cos(a1), s1 = std::sin(a1);
  const double c2 = std::cos(a2), s2 = std::sin(a2);
  const double c3 = std::cos(a3), s3 = std::sin(a3);
  const double R[9] = {
    c1*c2, c1*s2*s3 - s1*c3, c1*s2*c3 + s1*s3,
    s1*c2, s1*s2*s3 + c1*c3, s1*s2*c3 - c1*s3,
    -s2,   c2*s3,            c2*c3
  };

  std::vector<int> copyPerm(m);
  std::iota(copyPerm.begin(), copyPerm.end(), 0);
  if (m > 1 && symBreak > 0.0) {
    std::rotate(copyPerm.begin(), copyPerm.begin() + (int)((seed % (uint64_t)(m - 1)) + 1), copyPerm.end());
  }

  const char* anames[4] = {"N", "CA", "C", "O"};
  const char* elems[4] = {"N", "C", "C", "O"};
  auto symPt = [&](int copyIdx, double px, double py, double pz, double out[3]) {
    if (dihedral && (m % 2 == 0) && m >= 4) {
      const int half = m / 2;
      const int ring = copyIdx % half;
      const bool flip = (copyIdx >= half);
      const double ang = 2.0 * kPi * ring / half;
      const double cg = std::cos(ang), sg = std::sin(ang);
      const double x1 = cg * px - sg * py;
      const double y1 = sg * px + cg * py;
      const double z1 = pz;
      // 180-deg rotation around X axis for dihedral second ring
      out[0] = x1;
      out[1] = flip ? -y1 : y1;
      out[2] = flip ? -z1 : z1;
    } else {
      const double ang = 2.0 * kPi * copyIdx / std::max(1, m);
      const double cg = std::cos(ang), sg = std::sin(ang);
      out[0] = cg * px - sg * py;
      out[1] = sg * px + cg * py;
      out[2] = pz;
    }
  };

  for (int c = 0; c < m; ++c) {
    const std::string ch(1, (char)('A' + c));
    const int pc = copyPerm[c];
    for (int k = 0; k < slLen; ++k) {
      const int idx = interleave ? (k * m + c) : (c * slLen + k);
      const int a = k & 3;
      v.element[idx] = elems[a];
      v.chainId[idx] = ch;
      v.chainIid[idx] = ch + "_1";
      v.insCode[idx] = "";
      v.resName[idx] = "ALA";
      v.atomName[idx] = anames[a];
      v.pnUnit[idx] = ch + "_1";
      v.resId[idx] = k / 4 + 1;
      v.molIid[idx] = c + 1;
      v.molEntity[idx] = 1;

      const double px = proto[(size_t)k * 3 + 0];
      const double py = proto[(size_t)k * 3 + 1];
      const double pz = proto[(size_t)k * 3 + 2];

      const double bx = symBreak * std::sin(0.1 * (c + 1) + 0.01 * k);
      const double by = symBreak * std::cos(0.2 * (c + 1) - 0.01 * k);
      const double bz = 0.5 * symBreak * (c + 1) * std::sin(0.03 * k);
      double gPt[3];
      symPt(c, px + bx, py + by, pz + bz, gPt);
      tc.gt[(size_t)idx * 3 + 0] = gPt[0] + shift;
      tc.gt[(size_t)idx * 3 + 1] = gPt[1] + 0.5 * shift;
      tc.gt[(size_t)idx * 3 + 2] = gPt[2] - 0.25 * shift;

      const double pbx = symBreak * std::sin(0.1 * (pc + 1) + 0.01 * k);
      const double pby = symBreak * std::cos(0.2 * (pc + 1) - 0.01 * k);
      const double pbz = 0.5 * symBreak * (pc + 1) * std::sin(0.03 * k);
      double pPt[3];
      symPt(pc, px + pbx, py + pby, pz + pbz, pPt);
      tc.pred[(size_t)idx * 3 + 0] = R[0]*pPt[0] + R[1]*pPt[1] + R[2]*pPt[2] + 11.3 + noise * nd(rng);
      tc.pred[(size_t)idx * 3 + 1] = R[3]*pPt[0] + R[4]*pPt[1] + R[5]*pPt[2] - 7.1 + noise * nd(rng);
      tc.pred[(size_t)idx * 3 + 2] = R[6]*pPt[0] + R[7]*pPt[1] + R[8]*pPt[2] + 4.9 + noise * nd(rng);

      if (maskMode == 0) {
        tc.frame[idx] = 1; tc.score[idx] = 1;
      } else if (maskMode == 1) {
        const uint8_t act = (a == 1) ? 1 : 0;
        tc.frame[idx] = act; tc.score[idx] = act;
      } else if (maskMode == 2) {
        tc.frame[idx] = (a == 1) ? 1 : 0;
        tc.score[idx] = 1;
      } else {
        tc.frame[idx] = 0;
        tc.score[idx] = (a == 1 || a == 2) ? 1 : 0;
      }
    }
  }

  // Residual fixed atoms (unique entity = 99)
  for (int f = 0; f < fixedCount; ++f) {
    const int idx = m * slLen + f;
    v.element[idx] = "C";
    v.chainId[idx] = "Z";
    v.chainIid[idx] = "Z_1";
    v.insCode[idx] = "";
    v.resName[idx] = "LIG";
    v.atomName[idx] = "C" + std::to_string(f);
    v.pnUnit[idx] = "Z_1";
    v.resId[idx] = f + 1;
    v.molIid[idx] = 999;
    v.molEntity[idx] = 99;
    v.isPolymer[idx] = 0;
    const double gx = -12.0 + 1.4 * f + shift;
    const double gy = 5.0 - 0.7 * f + 0.5 * shift;
    const double gz = 2.0 + 0.9 * f - 0.25 * shift;
    tc.gt[(size_t)idx * 3 + 0] = gx;
    tc.gt[(size_t)idx * 3 + 1] = gy;
    tc.gt[(size_t)idx * 3 + 2] = gz;
    tc.pred[(size_t)idx * 3 + 0] = R[0]*gx + R[1]*gy + R[2]*gz + 11.3;
    tc.pred[(size_t)idx * 3 + 1] = R[3]*gx + R[4]*gy + R[5]*gz - 7.1;
    tc.pred[(size_t)idx * 3 + 2] = R[6]*gx + R[7]*gy + R[8]*gz + 4.9;
    tc.frame[idx] = (maskMode == 3) ? 0 : 1;
    tc.score[idx] = 1;
  }

  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  if (addAsymNaN && m >= 2 && slLen >= 6) {
    // Asymmetric NaN in pred (triggers !uniformActive across slots)
    const int pIdx0 = interleave ? (1 * m + 0) : (0 * slLen + 1);
    const int pIdx1 = interleave ? (5 * m + 1) : (1 * slLen + 5);
    tc.pred[(size_t)pIdx0 * 3 + 0] = qnan;
    tc.pred[(size_t)pIdx1 * 3 + 2] = qnan;
    // Asymmetric NaN in gt (triggers compat[g][a*m+b] == 0 for some pairs)
    if (m >= 3) {
      const int gIdx0 = interleave ? (2 * m + 0) : (0 * slLen + 2);
      const int gIdx2 = interleave ? (2 * m + 2) : (2 * slLen + 2);
      tc.gt[(size_t)gIdx0 * 3 + 1] = qnan;
      tc.gt[(size_t)gIdx2 * 3 + 1] = qnan;
    }
  }
  if (addInf && m >= 2 && slLen >= 8) {
    const int iIdx0 = interleave ? (3 * m + 0) : (0 * slLen + 3);
    const int iIdx1 = interleave ? (7 * m + 1) : (1 * slLen + 7);
    tc.gt[(size_t)iIdx0 * 3 + 0] = pinf;
    tc.pred[(size_t)iIdx1 * 3 + 1] = -pinf;
  }
  return tc;
}

std::vector<TestCase> buildParitySuite() {
  std::vector<TestCase> suite;
  // 1. Tail-length edge cases (na = 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33) across m = 2..6
  const int tailLens[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
  for (size_t i = 0; i < sizeof(tailLens) / sizeof(tailLens[0]); ++i) {
    const int m = 2 + (int)(i % 5);  // m = 2, 3, 4, 5, 6
    const int na = tailLens[i];
    suite.push_back(makeHomomerCase("tail_m" + std::to_string(m) + "_na" + std::to_string(na),
                                    m, na, 100 + i, (m == 4 || m == 6), 0.35, 1.2,
                                    0, (i % 3 == 0), (int)(i % 4), false, false, 0.0));
  }

  // 2. Cyclic & dihedral homomers m = 2, 3, 4, 5, 6: exact ties + near-tie perturbations (1e-12, 1e-9, 1e-7)
  const double tieLevels[] = {0.0, 1e-12, 1e-9, 1e-7};
  const char* tieNames[] = {"exactTie", "nearTie1e-12", "nearTie1e-9", "nearTie1e-7"};
  for (int m = 2; m <= 6; ++m) {
    for (int ti = 0; ti < 4; ++ti) {
      const bool dih = (m == 4 || m == 6) && ((ti & 1) != 0);
      const int slLen = (m >= 5) ? 24 : 40;
      suite.push_back(makeHomomerCase(
          std::string(dih ? "D" : "C") + std::to_string(m) + "_" + tieNames[ti],
          m, slLen, 200 + (uint64_t)m * 10 + (uint64_t)ti, dih,
          tieLevels[ti], tieLevels[ti], 0, false, 0, false, false, 0.0));
    }
  }

  // 3. Partial masks (!dense), fit!=scored, align=false, interleaved slots, fixed atoms
  for (int m : {2, 3, 4, 5, 6}) {
    const int slLen = (m >= 5) ? 64 : 128;
    suite.push_back(makeHomomerCase("partial_uniform_m" + std::to_string(m),
                                    m, slLen, 400 + (uint64_t)m, (m == 4 || m == 6),
                                    0.4, 1.5, 1, false, 5, false, false, 0.0));
    suite.push_back(makeHomomerCase("partial_interleaved_m" + std::to_string(m),
                                    m, slLen, 450 + (uint64_t)m, false,
                                    0.4, 1.5, 1, true, 3, false, false, 1e4));
    suite.push_back(makeHomomerCase("diffFitScored_m" + std::to_string(m),
                                    m, slLen, 500 + (uint64_t)m, (m == 4 || m == 6),
                                    0.4, 1.5, 2, (m % 2 == 0), 4, false, false, 0.0));
    suite.push_back(makeHomomerCase("noAlign_m" + std::to_string(m),
                                    m, slLen, 550 + (uint64_t)m, false,
                                    0.4, 1.5, 3, false, 4, false, false, 1e3));
  }

  // 4. NaN / Inf edge cases (asymmetric NaNs in pred & gt -> !uniformActive & compat==0, +/-Inf)
  for (int m : {2, 3, 4, 6}) {
    suite.push_back(makeHomomerCase("asymNaN_dense_m" + std::to_string(m),
                                    m, 40, 600 + (uint64_t)m, false,
                                    0.3, 1.2, 0, false, 2, true, false, 0.0));
    suite.push_back(makeHomomerCase("asymNaN_partial_m" + std::to_string(m),
                                    m, 64, 650 + (uint64_t)m, (m == 4 || m == 6),
                                    0.3, 1.2, 1, true, 2, true, false, 0.0));
    suite.push_back(makeHomomerCase("asymNaN_diffFit_m" + std::to_string(m),
                                    m, 48, 700 + (uint64_t)m, false,
                                    0.3, 1.2, 2, false, 0, true, false, 0.0));
    suite.push_back(makeHomomerCase("inf_coords_m" + std::to_string(m),
                                    m, 48, 750 + (uint64_t)m, false,
                                    0.3, 1.2, 0, false, 0, true, true, 0.0));
  }

  // 5. Large-coordinate shift & extreme overflow (1e155 -> Inf in squared norm) + cancellation
  suite.push_back(makeHomomerCase("huge_shift_1e6_m4", 4, 128, 801, true, 0.3, 1.2, 0, false, 0, false, false, 1e6));
  suite.push_back(makeHomomerCase("overflow_1e155_m3", 3, 32, 802, false, 0.3, 1.2, 0, false, 0, false, false, 0.0));
  for (double& x : suite.back().gt) x *= 1e154;
  for (double& x : suite.back().pred) x *= 1e154;

  // All-NaN pred / all-zero mask / single copy
  {
    TestCase tc = makeHomomerCase("allNaN_m3", 3, 24, 803, false, 0.3, 1.2, 0, false, 0, false, false, 0.0);
    std::fill(tc.pred.begin(), tc.pred.end(), std::numeric_limits<double>::quiet_NaN());
    suite.push_back(std::move(tc));
  }
  {
    TestCase tc = makeHomomerCase("zeroMask_m3", 3, 24, 804, false, 0.3, 1.2, 0, false, 0, false, false, 0.0);
    std::fill(tc.frame.begin(), tc.frame.end(), 0);
    std::fill(tc.score.begin(), tc.score.end(), 0);
    suite.push_back(std::move(tc));
  }
  suite.push_back(makeHomomerCase("monomer_m1", 1, 32, 805, false, 0.3, 1.2, 0, false, 0, false, false, 0.0));

  // Realistic larger homomers (power-of-2 and non-power-of-2 sizes for stride/aliasing checks)
  suite.push_back(makeHomomerCase("large_m4_na1024_dense", 4, 1024, 901, true, 0.4, 1.5, 0, false, 0, false, false, 0.0));
  suite.push_back(makeHomomerCase("large_m6_na1003_dense", 6, 1003, 902, true, 0.4, 1.5, 0, false, 0, false, false, 0.0));
  suite.push_back(makeHomomerCase("large_m6_na512_partial", 6, 2048, 903, false, 0.4, 1.5, 1, false, 0, false, false, 0.0));

  // Degenerate collinear & near-isotropic reflected shortlist trigger cases
  {
    TestCase tc = makeHomomerCase("collinear_diffFit_m3", 3, 24, 904, false, 0.1, 0.5, 2, false, 0, false, false, 0.0);
    for (int i = 0; i < tc.view.n; ++i) {
      if (tc.frame[i]) {
        tc.gt[(size_t)i * 3 + 0] = (double)i;
        tc.gt[(size_t)i * 3 + 1] = 2.0 * (double)i;
        tc.gt[(size_t)i * 3 + 2] = -0.5 * (double)i;
        tc.pred[(size_t)i * 3 + 0] = -1.5 * (double)i;
        tc.pred[(size_t)i * 3 + 1] = 0.5 * (double)i;
        tc.pred[(size_t)i * 3 + 2] = 1.0 * (double)i;
      }
    }
    suite.push_back(std::move(tc));
  }
  {
    // Exact near-isotropic reflection (triggers fitFromCovariance uncertain shortlist)
    TestCase tc = makeHomomerCase("isotropic_refl_m4", 4, 32, 905, true, 0.05, 0.02, 0, false, 0, false, false, 0.0);
    for (int i = 0; i < tc.view.n; ++i) tc.pred[(size_t)i * 3 + 0] = -tc.gt[(size_t)i * 3 + 0];
    suite.push_back(std::move(tc));
  }

  return suite;
}

struct RoundModeEntry {
  int mode;
  const char* name;
};

const RoundModeEntry kRoundModes[4] = {
  {FE_TONEAREST, "FE_TONEAREST"},
  {FE_UPWARD, "FE_UPWARD"},
  {FE_DOWNWARD, "FE_DOWNWARD"},
  {FE_TOWARDZERO, "FE_TOWARDZERO"},
};

// Prevent compiler from hoisting/reordering floating-point code across fesetround().
void fenvBarrier() noexcept {
  std::atomic_signal_fence(std::memory_order_seq_cst);
}

int runParityDump(const char* dumpPath) {
  const auto suite = buildParitySuite();
  const int savedRound = std::fegetround();
  std::FILE* fp = std::fopen(dumpPath, "wb");
  if (!fp) {
    std::fprintf(stderr, "FAIL: cannot open dump file %s\n", dumpPath);
    return 1;
  }
  uint64_t totalDoubles = 0;
  for (const auto& rm : kRoundModes) {
    if (std::fesetround(rm.mode) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", rm.name);
      std::fclose(fp);
      std::fesetround(savedRound);
      return 1;
    }
    fenvBarrier();
    for (const auto& tc : suite) {
      const auto out = rfd4p::symmetry::permuteGtSubunits(
          tc.pred, tc.gt, tc.view, tc.frame, tc.score, tc.align);
      const uint64_t sz = (uint64_t)out.size();
      std::fwrite(&sz, sizeof(sz), 1, fp);
      for (double x : out) {
        const uint64_t bits = canonicalBits(x);
        std::fwrite(&bits, sizeof(bits), 1, fp);
      }
      totalDoubles += sz;
    }
    fenvBarrier();
  }
  std::fesetround(savedRound);
  std::fclose(fp);
  std::printf("DUMP_OK cases=%zu modes=4 doubles=%llu\n",
              suite.size(), (unsigned long long)totalDoubles);
  return 0;
}

int runSelfParity() {
  const auto suite = buildParitySuite();
  const int savedRound = std::fegetround();
  uint64_t diffs = 0;
  uint64_t totalDoubles = 0;

  for (const auto& rm : kRoundModes) {
    if (std::fesetround(rm.mode) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", rm.name);
      std::fesetround(savedRound);
      return 1;
    }
    fenvBarrier();
    for (const auto& tc : suite) {
      const auto opt = rfd4p::symmetry::permuteGtSubunits(
          tc.pred, tc.gt, tc.view, tc.frame, tc.score, tc.align);
      const auto ref = ref_unpatched::permuteGtSubunits(
          tc.pred, tc.gt, tc.view, tc.frame, tc.score, tc.align);
      if (opt.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s/%s]: size mismatch %zu vs %zu\n",
                     rm.name, tc.name.c_str(), opt.size(), ref.size());
        ++diffs;
        continue;
      }
      totalDoubles += (uint64_t)opt.size();
      for (size_t i = 0; i < opt.size(); ++i) {
        if (!rawExactDouble(opt[i], ref[i])) {
          if (diffs < 10) {
            std::fprintf(stderr, "FAIL [%s/%s] idx=%zu: opt=%.17g (0x%016llx) ref=%.17g (0x%016llx)\n",
                         rm.name, tc.name.c_str(), i,
                         opt[i], (unsigned long long)f64Bits(opt[i]),
                         ref[i], (unsigned long long)f64Bits(ref[i]));
          }
          ++diffs;
        }
      }
    }
    fenvBarrier();
  }
  std::fesetround(savedRound);
  std::printf("symmetry_permute_perf_parity_test: cases=%zu modes=4 doubles=%llu DIFFS=%llu\n",
              suite.size(), (unsigned long long)totalDoubles, (unsigned long long)diffs);
  return (diffs == 0) ? 0 : 1;
}

struct BenchSpec {
  const char* label;
  int m;
  int na;
  bool partial;
  int innerIters;
};

const BenchSpec kBenchSpecs[] = {
  {"m4_na1000_dense",   4, 1000, false, 30},
  {"m4_na2000_dense",   4, 2000, false, 20},
  {"m4_na4000_dense",   4, 4000, false, 12},
  {"m6_na1000_dense",   6, 1000, false, 16},
  {"m6_na2000_dense",   6, 2000, false, 10},
  {"m6_na4000_dense",   6, 4000, false,  6},
  {"m4_na1000_partial", 4, 1000, true,  20},
  {"m4_na2000_partial", 4, 2000, true,  12},
  {"m6_na1000_partial", 6, 1000, true,  12},
  {"m6_na2000_partial", 6, 2000, true,   6},
};

uint64_t gBenchSink = 0;

void runWarmAbbaBench() {
  constexpr int kCycles = 8;  // 8 ABBA cycles = 16 alternating runs per arm
  std::printf("\n=== Warm ABBA Benchmark (%d cycles = %d runs/arm, A=unpatched_61cf0025b, B=patched) ===\n",
              kCycles, kCycles * 2);
  for (size_t si = 0; si < sizeof(kBenchSpecs) / sizeof(kBenchSpecs[0]); ++si) {
    const auto& sp = kBenchSpecs[si];
    const int slLen = sp.partial ? (sp.na * 4) : sp.na;
    const TestCase tc = makeHomomerCase(sp.label, sp.m, slLen, 10000 + si,
                                        true, 0.4, 1.5, sp.partial ? 1 : 0,
                                        false, 0, false, false, 0.0);
    // Warmup both arms
    for (int w = 0; w < 3; ++w) {
      auto rA = ref_unpatched::permuteGtSubunits(tc.pred, tc.gt, tc.view, tc.frame, tc.score, true);
      auto rB = rfd4p::symmetry::permuteGtSubunits(tc.pred, tc.gt, tc.view, tc.frame, tc.score, true);
      gBenchSink ^= canonicalBits(rA[0]) ^ canonicalBits(rB[0]);
      if (rA.size() != rB.size() || std::memcmp(rA.data(), rB.data(), rA.size() * sizeof(double)) != 0) {
        std::fprintf(stderr, "FAIL bench parity mismatch on %s\n", sp.label);
        std::exit(1);
      }
    }

    auto timeArm = [&](bool patched) -> double {
      const auto t0 = std::chrono::steady_clock::now();
      uint64_t acc = 0;
      for (int it = 0; it < sp.innerIters; ++it) {
        auto out = patched
            ? rfd4p::symmetry::permuteGtSubunits(tc.pred, tc.gt, tc.view, tc.frame, tc.score, true)
            : ref_unpatched::permuteGtSubunits(tc.pred, tc.gt, tc.view, tc.frame, tc.score, true);
        acc ^= canonicalBits(out[0]) ^ canonicalBits(out.back());
      }
      std::atomic_signal_fence(std::memory_order_seq_cst);
      gBenchSink ^= acc;
      const auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)sp.innerIters;
    };

    std::vector<double> aRuns, bRuns;
    aRuns.reserve(kCycles * 2);
    bRuns.reserve(kCycles * 2);
    for (int c = 0; c < kCycles; ++c) {
      aRuns.push_back(timeArm(false));
      bRuns.push_back(timeArm(true));
      bRuns.push_back(timeArm(true));
      aRuns.push_back(timeArm(false));
    }
    std::sort(aRuns.begin(), aRuns.end());
    std::sort(bRuns.begin(), bRuns.end());
    const size_t mid = aRuns.size() / 2;
    const double medA = 0.5 * (aRuns[mid - 1] + aRuns[mid]);
    const double medB = 0.5 * (bRuns[mid - 1] + bRuns[mid]);
    const double speedup = medA / std::max(medB, 1e-12);
    std::printf("  %-20s  unp=%8.1f us  pat=%8.1f us  speedup=%5.2fx\n",
                sp.label, medA, medB, speedup);
  }
  std::printf("bench_sink=0x%016llx\n", (unsigned long long)gBenchSink);
}

void runBenchSingle(int specIdx) {
  const auto& sp = kBenchSpecs[specIdx];
  const int slLen = sp.partial ? (sp.na * 4) : sp.na;
  const TestCase tc = makeHomomerCase(sp.label, sp.m, slLen, 10000 + (size_t)specIdx,
                                      true, 0.4, 1.5, sp.partial ? 1 : 0,
                                      false, 0, false, false, 0.0);
  for (int w = 0; w < 3; ++w) {
    auto out = rfd4p::symmetry::permuteGtSubunits(tc.pred, tc.gt, tc.view, tc.frame, tc.score, true);
    gBenchSink ^= canonicalBits(out[0]);
  }
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t acc = 0;
  for (int it = 0; it < sp.innerIters; ++it) {
    auto out = rfd4p::symmetry::permuteGtSubunits(tc.pred, tc.gt, tc.view, tc.frame, tc.score, true);
    acc ^= canonicalBits(out[0]) ^ canonicalBits(out.back());
  }
  std::atomic_signal_fence(std::memory_order_seq_cst);
  gBenchSink ^= acc;
  const auto t1 = std::chrono::steady_clock::now();
  const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)sp.innerIters;
  std::printf("%.3f\n", us);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--dump") == 0) {
    return runParityDump(argv[2]);
  }
  if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
    if (runSelfParity() != 0) return 1;
    runWarmAbbaBench();
    return 0;
  }
  if (argc == 3 && std::strcmp(argv[1], "--bench-single") == 0) {
    const int idx = std::atoi(argv[2]);
    if (idx < 0 || idx >= (int)(sizeof(kBenchSpecs) / sizeof(kBenchSpecs[0]))) return 2;
    runBenchSingle(idx);
    return 0;
  }
  return runSelfParity();
}
