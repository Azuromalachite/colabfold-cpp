// `superimposeCoords3D` and `align_atom_array_to_input_frame`: putting a generated structure
// back into the input's own frame.
//
// 🔴 WITHOUT IT A MOTIF DESIGN IS IN THE MODEL'S CENTRED FRAME, NOT THE TARGET'S. The sampler
// works on centred coordinates, so the output is a correct structure in the wrong place - it
// superposes on nothing, and no bond length, clash score or chain check can see it. The anchors
// are the atoms whose coordinates were CONDITIONED, because those are the ones whose position in
// the input frame is known.
//
// 🔴 AND IT IS INVISIBLE ON EVERY SHIPPED EXAMPLE. `web/examples/*.cif.zst` are already centred
// (chain B of `ppi_pdl1` has centroid -0.19, 0.13, -0.53), so the two frames coincide by
// accident and the whole transform is a no-op. A structure somebody deposits is not centred.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rfd4p {
namespace superpose {

using std::vector;

struct Fit {
  double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double fixedCenter[3] = {0, 0, 0};
  double mobileCenter[3] = {0, 0, 0};
  bool ok = false;
};

/**
 * `jacobiEigen3x3` from `output.js`, with a scale-relative stopping tolerance.
 *
 * The sweep below describes the original, unscaled fit. The caller now scales H before
 * forming H^T H, checks relative rank and completes both bases for a collinear fit.
 *
 * Three things here are the reference's and not the textbook's, and all three put together
 * disagree on 125 of the gate's 240 point sets - which is where this comment's old claim that
 * "the textbook version disagrees on more than half" came from. Mutated ONE AT A TIME against
 * the same sweep, they are nothing like each other:
 *
 * 🔴 **FORCING THE EIGENVECTOR MATRIX RIGHT-HANDED IS THE ONE THAT MATTERS: 114 of 240**, at
 * every point count, a rotation element moving by up to 1.94. Negating the third column when
 * det(V) < 0 is not a tidy-up.
 *
 * **The partial rotation update is 29 of 240 AND ALL 29 ARE n = 2.** Writing it as two full
 * matrix products is the same arithmetic in a different order, and the only inputs it moves are
 * the rank-deficient ones - two centred points are collinear, so the rotation about that line is
 * not determined by the data and either answer is as good. It must still be ported exactly,
 * because the two sides are held to the same bytes; it is not a convention that decides a
 * structure.
 *
 * 🔴 **AND CLAMPING A NEGATIVE EIGENVALUE TO ZERO IS INERT - 0 of 240, and so is removing the
 * sqrt-site guard beside it, and so is removing BOTH.** Not because it never happens: a negative
 * eigenvalue comes up 41 times in that sweep. It lands in slot 2 thirty-seven times, whose vector
 * `superimpose` never reads because U's third column is a CROSS PRODUCT - the two conventions are
 * connected, and the second is what kills the first - and in slot 1 four times, where the clamped
 * 0 and the unclamped NaN both failed the old absolute cutoff and took the same branch. Kept
 * because the reference has it, written down as measured rather than as a 🔴 nobody can falsify.
 */
inline void jacobiEigen(const double in[9], double values[3], double vectors[9]) {
  double a[9];
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(in[i])) {
      values[0] = values[1] = values[2] = std::numeric_limits<double>::quiet_NaN();
      for (int k = 0; k < 9; ++k) vectors[k] = (k % 4 == 0) ? 1.0 : 0.0;
      return;
    }
    a[i] = in[i];
  }
  double v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  // Resolve the second eigenvalue even close to the squared relative rank threshold.
  const double tol = std::numeric_limits<double>::epsilon() *
                     std::max({std::fabs(a[0]), std::fabs(a[4]), std::fabs(a[8])});
  for (int sweep = 0; sweep < 25; ++sweep) {
    double maxOff = 0;
    for (const auto& pq : pairs) maxOff = std::max(maxOff, std::fabs(a[pq[0] * 3 + pq[1]]));
    if (!std::isfinite(maxOff) || maxOff <= tol) break;
    for (const auto& pq : pairs) {
      const int p = pq[0], q = pq[1];
      const double apq = a[p * 3 + q];
      if (!std::isfinite(apq) || std::fabs(apq) <= tol || 2.0 * apq == 0.0) continue;
      const double app = a[p * 3 + p], aqq = a[q * 3 + q];
      const double tau = (aqq - app) / (2.0 * apq);
      if (!std::isfinite(tau)) continue;
      const double denom = (tau >= 0 ? tau : -tau) + std::sqrt(1.0 + tau * tau);
      if (!std::isfinite(denom) || denom == 0.0) continue;
      const double t = tau >= 0 ? 1.0 / denom : -1.0 / denom;
      const double c = 1 / std::sqrt(1 + t * t), s = t * c;
      a[p * 3 + p] = app - t * apq;
      a[q * 3 + q] = aqq + t * apq;
      a[p * 3 + q] = 0;
      a[q * 3 + p] = 0;
      const int r = 3 - p - q;
      const double arp = a[r * 3 + p], arq = a[r * 3 + q];
      a[r * 3 + p] = c * arp - s * arq;
      a[p * 3 + r] = a[r * 3 + p];
      a[r * 3 + q] = s * arp + c * arq;
      a[q * 3 + r] = a[r * 3 + q];
      for (int k = 0; k < 3; ++k) {
        const double vkp = v[k * 3 + p], vkq = v[k * 3 + q];
        v[k * 3 + p] = c * vkp - s * vkq;
        v[k * 3 + q] = s * vkp + c * vkq;
      }
    }
  }
  int order[3] = {0, 1, 2};
  std::sort(order, order + 3, [&](int i, int j) { return a[j * 3 + j] < a[i * 3 + i]; });
  for (int col = 0; col < 3; ++col) {
    const int src = order[col];
    values[col] = std::max(0.0, a[src * 3 + src]);
    for (int row = 0; row < 3; ++row) vectors[row * 3 + col] = v[row * 3 + src];
  }
  const double d = vectors[0] * (vectors[4] * vectors[8] - vectors[5] * vectors[7]) -
                   vectors[1] * (vectors[3] * vectors[8] - vectors[5] * vectors[6]) +
                   vectors[2] * (vectors[3] * vectors[7] - vectors[4] * vectors[6]);
  if (d < 0) for (int row = 0; row < 3; ++row) vectors[row * 3 + 2] = -vectors[row * 3 + 2];
}

inline double det3(const double m[9]) {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
         m[2] * (m[3] * m[7] - m[4] * m[6]);
}

// Remove column 0's component from column 1, then normalize the requested column.
// A small residual means the putative second direction carries no independent information.
inline bool unitColumn(double a[9], int col, double tol) {
  if (col == 1) {
    const double dot = a[0] * a[1] + a[3] * a[4] + a[6] * a[7];
    for (int i = 0; i < 9; i += 3) a[i + 1] -= dot * a[i];
  }
  const double norm = std::sqrt(a[col] * a[col] + a[3 + col] * a[3 + col] + a[6 + col] * a[6 + col]);
  if (!std::isfinite(norm) || norm <= tol) return false;
  for (int i = col; i < 9; i += 3) a[i] /= norm;
  return true;
}

// With one direction fixed the twist is free. Project the least parallel coordinate axis.
inline void complement(double a[9]) {
  int axis = 0;
  // Resolve ties on the unit vector in x,y,z order, independent of roundoff in the fit.
  for (int i : {3, 6}) if (std::fabs(a[i]) + 1e-12 < std::fabs(a[axis])) axis = i;
  a[1] = a[4] = a[7] = 0;
  a[axis + 1] = 1;
  unitColumn(a, 1, 0);
}

inline void rightHanded(double a[9]) {
  a[2] = a[3] * a[7] - a[6] * a[4];
  a[5] = a[6] * a[1] - a[0] * a[7];
  a[8] = a[0] * a[4] - a[3] * a[1];
}

inline bool properRotation(const double R[9]) {
  double error2 = 0;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double d = i == j ? -1.0 : 0.0;
    for (int k = 0; k < 9; k += 3) d += R[k + i] * R[k + j];
    error2 += d * d;
  }
  return std::isfinite(error2) && error2 < 1e-12 && std::fabs(det3(R) - 1) < 1e-6;
}

/**
 * `superimposeCoords3D`: the rotation and the two centroids that put `mobile` onto `fixed`.
 *
 * 🔴 THE THIRD COLUMN OF U IS A CROSS PRODUCT, NOT A THIRD SINGULAR VECTOR, and with V forced
 * right-handed that makes V U^T a PROPER rotation by construction - the Kabsch correction is the
 * cross product. Building all three from the eigendecomposition and then "fixing the
 * determinant" is the usual recipe and is NOT this one: where the smallest singular value is
 * near zero its vector is numerical noise, and the cross product is defined there while the
 * eigenvector is not. The third singular vector in place of the cross product is **99 of the
 * gate's 240 point sets differing**, moving a rotation element by up to 1.92.
 *
 * 🔴 AND THERE IS NO det(H) SIGN. This applied one to V's third column, as output.js did, and
 * on every reflected set it returned a REFLECTION (det -1, an RMSD below what any rotation
 * reaches): the motif RMSD found it, at 16.85 where upstream's biotite fit gives 18.06 on the
 * same points. The sweep could not, holding this to the page's identical line;
 * test/rfd4p-superpose.test.js holds the page's to Horn's quaternion method instead.
 *
 * `fitFromCovariance` factors out the 3x3 cross-covariance Kabsch core so callers with
 * pre-accumulated moments can reuse the exact same rotation solver.
 */
inline Fit fitFromCovariance(const double hIn[9], const double fixedCenter[3],
                             const double mobileCenter[3], bool* uncertain = nullptr) {
  Fit out;
  for (int k = 0; k < 3; ++k) {
    out.fixedCenter[k] = fixedCenter[k];
    out.mobileCenter[k] = mobileCenter[k];
    if (!std::isfinite(out.fixedCenter[k]) || !std::isfinite(out.mobileCenter[k])) {
      if (uncertain) *uncertain = true;
      return Fit{};
    }
  }
  double h[9];
  double scale = 0;
  for (int i = 0; i < 9; ++i) {
    h[i] = hIn[i];
    if (!std::isfinite(h[i])) {
      if (uncertain) *uncertain = true;
      return Fit{};
    }
    scale = std::max(scale, std::fabs(h[i]));
  }
  if (scale == 0) {
    if (uncertain) *uncertain = true;
    // No direction is constrained. Keep the identity and translate between the centroids.
    out.ok = properRotation(out.R);
    return out;
  }
  for (double& x : h) x /= scale;

  double hth[9];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      hth[r * 3 + c] = h[0 * 3 + r] * h[0 * 3 + c] + h[1 * 3 + r] * h[1 * 3 + c] +
                       h[2 * 3 + r] * h[2 * 3 + c];
    }
  }
  double values[3], V[9];
  jacobiEigen(hth, values, V);
  if (uncertain && det3(h) <= 1e-6 && (values[1] - values[2]) <= 1e-4 * values[0]) *uncertain = true;

  // H^T H can give a null direction a small positive eigenvalue. Check both its
  // relative singular value and the independent part of H v before using it.
  double U[9] = {};
  for (int i = 0; i < 9; i += 3) for (int c = 0; c < 2; ++c) {
    U[i + c] = h[i] * V[c] + h[i + 1] * V[3 + c] + h[i + 2] * V[6 + c];
  }
  if (!unitColumn(U, 0, 0) || !unitColumn(V, 0, 0)) {
    if (uncertain) *uncertain = true;
    return Fit{};
  }
  const double s0 = std::sqrt(values[0]), s1 = std::sqrt(values[1]);
  const double tol = 1e-7 * s0;
  if (uncertain && s1 <= 1e-4 * s0) *uncertain = true;
  bool haveSecond = s1 > tol && unitColumn(U, 1, tol);
  if (haveSecond) {
    // Form v1 from H^T u1. For a nearly linear plane H^T H can lose the direction
    // of v1 to roundoff even when H still resolves it.
    for (int i = 0; i < 3; ++i) V[3 * i + 1] = h[i] * U[1] + h[3 + i] * U[4] + h[6 + i] * U[7];
    haveSecond = unitColumn(V, 1, tol);
  }
  if (!haveSecond) {
    if (uncertain) *uncertain = true;
    complement(U);
    complement(V);
  }
  rightHanded(U);
  rightHanded(V);

  // 🔴 NO det(H) SIGN: V is right-handed and U's third column is a cross product, so V U^T is
  // the best PROPER rotation already. The sign this took from det(H) made it a reflection exactly
  // when Kabsch's correction mattered - and the page's had the same line, so the sweep holding
  // the two to each other could not see it (output.js, `superimposeCoords3D`).
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out.R[r * 3 + c] = V[r * 3 + 0] * U[c * 3 + 0] + V[r * 3 + 1] * U[c * 3 + 1] +
                         V[r * 3 + 2] * U[c * 3 + 2];
    }
  }
  out.ok = properRotation(out.R);
  if (uncertain && !out.ok) *uncertain = true;
  return out;
}

inline Fit superimpose(const vector<double>& fixed, const vector<double>& mobile) {
  const size_t n = std::min(fixed.size(), mobile.size()) / 3;
  if (n == 0) return Fit{};
  double fixedCenter[3] = {0, 0, 0}, mobileCenter[3] = {0, 0, 0};
  // Accumulate relative to an anchor so repeated identical points have exactly zero variance.
  for (size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      fixedCenter[k] += fixed[i * 3 + k] - fixed[k];
      mobileCenter[k] += mobile[i * 3 + k] - mobile[k];
    }
  }
  for (int k = 0; k < 3; ++k) {
    fixedCenter[k] = fixed[k] + fixedCenter[k] / n;
    mobileCenter[k] = mobile[k] + mobileCenter[k] / n;
    if (!std::isfinite(fixedCenter[k]) || !std::isfinite(mobileCenter[k])) return Fit{};
  }

  double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    const double m[3] = {mobile[i * 3] - mobileCenter[0], mobile[i * 3 + 1] - mobileCenter[1],
                         mobile[i * 3 + 2] - mobileCenter[2]};
    const double f[3] = {fixed[i * 3] - fixedCenter[0], fixed[i * 3 + 1] - fixedCenter[1],
                         fixed[i * 3 + 2] - fixedCenter[2]};
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) h[r * 3 + c] += m[r] * f[c];
  }
  return fitFromCovariance(h, fixedCenter, mobileCenter);
}

/** Zero-copy masked superposition matching superimpose(picked(fixed), picked(mobile)) to 0 ULP. */
inline Fit superimposeMasked(const vector<double>& fixed, const vector<double>& mobile,
                             const vector<uint8_t>& frame) {
  const size_t fm = std::min(fixed.size() / 3, mobile.size() / 3);
  const size_t m = std::min(frame.size(), fm);
  if (m == 0) return Fit{};
  const uint8_t* mask = frame.data();
  size_t first = 0;
  while (first + 16 <= m) {
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, mask + first, 8);
    std::memcpy(&w1, mask + first + 8, 8);
    if ((w0 | w1) != 0) {
      if (w0 == 0) first += 8;
      break;
    }
    first += 16;
  }
  while (first + 8 <= m) {
    uint64_t word = 0;
    std::memcpy(&word, mask + first, 8);
    if (word != 0) break;
    first += 8;
  }
  while (first < m && !mask[first]) ++first;
  if (first == m) return Fit{};

  const double* fp = fixed.data();
  const double* mp = mobile.data();
  const double f0 = fp[first * 3], f1 = fp[first * 3 + 1], f2 = fp[first * 3 + 2];
  const double m0 = mp[first * 3], m1 = mp[first * 3 + 1], m2 = mp[first * 3 + 2];
  double fc0 = 0.0 + (f0 - f0), fc1 = 0.0 + (f1 - f1), fc2 = 0.0 + (f2 - f2);
  double mc0 = 0.0 + (m0 - m0), mc1 = 0.0 + (m1 - m1), mc2 = 0.0 + (m2 - m2);

  constexpr size_t kIdxBuf = 2048;
  uint32_t activeIdx[kIdxBuf];
  const bool canCacheIdx = (m <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
  if (canCacheIdx) activeIdx[0] = static_cast<uint32_t>(first);
  size_t n = 1;
  size_t last = first;
  size_t i = first + 1;

  while (canCacheIdx && i + 16 <= m && n + 16 <= kIdxBuf) {
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, mask + i, 8);
    std::memcpy(&w1, mask + i + 8, 8);
    if ((w0 | w1) == 0) {
      i += 16;
      continue;
    }
    if (w0 == 0x0101010101010101ULL && w1 == 0x0101010101010101ULL) {
      const double* fcur = fp + i * 3;
      const double* mcur = mp + i * 3;
      for (size_t k = 0; k < 16; ++k, fcur += 3, mcur += 3) {
        activeIdx[n++] = static_cast<uint32_t>(i + k);
        fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
        mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
      }
      last = i + 15;
      i += 16;
      continue;
    }
    if (w0 != 0) {
      uint32_t lo = 0, hi = 0;
      std::memcpy(&lo, mask + i, 4);
      std::memcpy(&hi, mask + i + 4, 4);
      if (lo != 0) {
        for (size_t k = 0; k < 4; ++k) {
          if (!mask[i + k]) continue;
          const size_t idx = i + k;
          activeIdx[n++] = static_cast<uint32_t>(idx);
          last = idx;
          const double* fcur = fp + idx * 3;
          const double* mcur = mp + idx * 3;
          fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
          mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
        }
      }
      if (hi != 0) {
        for (size_t k = 4; k < 8; ++k) {
          if (!mask[i + k]) continue;
          const size_t idx = i + k;
          activeIdx[n++] = static_cast<uint32_t>(idx);
          last = idx;
          const double* fcur = fp + idx * 3;
          const double* mcur = mp + idx * 3;
          fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
          mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
        }
      }
    }
    if (w1 != 0) {
      uint32_t lo = 0, hi = 0;
      std::memcpy(&lo, mask + i + 8, 4);
      std::memcpy(&hi, mask + i + 12, 4);
      if (lo != 0) {
        for (size_t k = 8; k < 12; ++k) {
          if (!mask[i + k]) continue;
          const size_t idx = i + k;
          activeIdx[n++] = static_cast<uint32_t>(idx);
          last = idx;
          const double* fcur = fp + idx * 3;
          const double* mcur = mp + idx * 3;
          fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
          mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
        }
      }
      if (hi != 0) {
        for (size_t k = 12; k < 16; ++k) {
          if (!mask[i + k]) continue;
          const size_t idx = i + k;
          activeIdx[n++] = static_cast<uint32_t>(idx);
          last = idx;
          const double* fcur = fp + idx * 3;
          const double* mcur = mp + idx * 3;
          fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
          mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
        }
      }
    }
    i += 16;
  }
  while (canCacheIdx && i < m && n < kIdxBuf) {
    if (mask[i]) {
      activeIdx[n++] = static_cast<uint32_t>(i);
      last = i;
      const double* fcur = fp + i * 3;
      const double* mcur = mp + i * 3;
      fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
      mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
    }
    ++i;
  }
  while (i + 16 <= m) {
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, mask + i, 8);
    std::memcpy(&w1, mask + i + 8, 8);
    if ((w0 | w1) == 0) {
      i += 16;
      continue;
    }
    if (w0 == 0x0101010101010101ULL && w1 == 0x0101010101010101ULL) {
      const double* fcur = fp + i * 3;
      const double* mcur = mp + i * 3;
      for (size_t k = 0; k < 16; ++k, fcur += 3, mcur += 3) {
        fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
        mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
      }
      n += 16;
      last = i + 15;
      i += 16;
      continue;
    }
    for (size_t k = 0; k < 16; ++k) {
      if (!mask[i + k]) continue;
      const size_t idx = i + k;
      ++n;
      last = idx;
      const double* fcur = fp + idx * 3;
      const double* mcur = mp + idx * 3;
      fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
      mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
    }
    i += 16;
  }
  for (; i < m; ++i) {
    if (!mask[i]) continue;
    ++n;
    last = i;
    const double* fcur = fp + i * 3;
    const double* mcur = mp + i * 3;
    fc0 += fcur[0] - f0; fc1 += fcur[1] - f1; fc2 += fcur[2] - f2;
    mc0 += mcur[0] - m0; mc1 += mcur[1] - m1; mc2 += mcur[2] - m2;
  }

  const double dn = static_cast<double>(n);
  const double fixedCenter[3] = {f0 + fc0 / dn, f1 + fc1 / dn, f2 + fc2 / dn};
  const double mobileCenter[3] = {m0 + mc0 / dn, m1 + mc1 / dn, m2 + mc2 / dn};
  if (!std::isfinite(fixedCenter[0]) || !std::isfinite(mobileCenter[0]) ||
      !std::isfinite(fixedCenter[1]) || !std::isfinite(mobileCenter[1]) ||
      !std::isfinite(fixedCenter[2]) || !std::isfinite(mobileCenter[2])) {
    return Fit{};
  }

  double h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  if (canCacheIdx && n <= kIdxBuf) {
    for (size_t k = 0; k < n; ++k) {
      const size_t idx = static_cast<size_t>(activeIdx[k]) * 3;
      const double mv[3] = {mp[idx] - mobileCenter[0], mp[idx + 1] - mobileCenter[1],
                            mp[idx + 2] - mobileCenter[2]};
      const double fv[3] = {fp[idx] - fixedCenter[0], fp[idx + 1] - fixedCenter[1],
                            fp[idx + 2] - fixedCenter[2]};
      for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) h[r * 3 + c] += mv[r] * fv[c];
    }
  } else {
    const size_t endLimit = last + 1;
    for (size_t j = first; j < endLimit; ++j) {
      if (!mask[j]) continue;
      const size_t idx = j * 3;
      const double mv[3] = {mp[idx] - mobileCenter[0], mp[idx + 1] - mobileCenter[1],
                            mp[idx + 2] - mobileCenter[2]};
      const double fv[3] = {fp[idx] - fixedCenter[0], fp[idx + 1] - fixedCenter[1],
                            fp[idx + 2] - fixedCenter[2]};
      for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) h[r * 3 + c] += mv[r] * fv[c];
    }
  }
  return fitFromCovariance(h, fixedCenter, mobileCenter);
}

}  // namespace superpose
}  // namespace rfd4p
