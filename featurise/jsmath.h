// JavaScript's Math, as V8 computes it - so a conformer built here is the page's to the last bit.
//
// 🔴 glibc IS NOT V8. V8's Math.sin/cos/asin/acos are fdlibm 5.3 (src/base/ieee754.cc) and differ from glibc's in
// the last place on 3-8% of arguments (measured on 200,000), and a distance-geometry embedding amplifies one ulp into
// a different conformer. Math.hypot is V8's own: normalise by the largest, Kahan-sum the squares, sqrt times the
// largest (builtins/math.tq). sqrt, abs, min, max, floor are exact everywhere. Built with -ffp-contract=off, since
// a fused multiply-add is a different rounding.
// The sin/cos/tan/asin/acos/atan/atan2/log/exp kernels below are derived from fdlibm 5.3, by way of V8's
// src/base/ieee754.cc, and keep its notice:
//
//   Copyright (C) 1993-2004 by Sun Microsystems, Inc. All rights reserved.
//
//   Developed at SunSoft, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this
//   software is freely granted, provided that this notice
//   is preserved.
//
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>

namespace lf::jsmath {

inline uint64_t toBits(double x) noexcept { uint64_t b; std::memcpy(&b, &x, 8); return b; }
inline double fromBits(uint64_t b) noexcept { double x; std::memcpy(&x, &b, 8); return x; }
inline int32_t hi(double x) noexcept { return static_cast<int32_t>(toBits(x) >> 32); }
inline uint32_t lo(double x) noexcept { return static_cast<uint32_t>(toBits(x)); }
inline double words(uint32_t h, uint32_t l) noexcept { return fromBits((static_cast<uint64_t>(h) << 32) | l); }
inline double withLow(double x, uint32_t l) noexcept { return fromBits((toBits(x) & 0xFFFFFFFF00000000ULL) | l); }

inline double kernelSin(double x, double y, int iy) {
  constexpr double half = 0.5,
                   S1 = -0x1.5555555555549p-3, S2 = 0x1.111111110f8a6p-7,
                   S3 = -0x1.a01a019c161d5p-13, S4 = 0x1.71de357b1fe7dp-19,
                   S5 = -0x1.ae5e68a2b9cebp-26, S6 = 0x1.5d93a5acfd57cp-33;
  const uint64_t ax = toBits(x) & 0x7FFFFFFFFFFFFFFFULL;
  if (ax < 0x3E40000000000000ULL) return x;
  double z = x * x, v = z * x, r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
  if (iy == 0) return x + v * (S1 + z * r);
  return x - ((z * (half * y - v * r) - y) - v * S1);
}

inline double kernelCos(double x, double y) {
  constexpr double one = 1.0,
                   C1 = 0x1.555555555554cp-5, C2 = -0x1.6c16c16c15177p-10,
                   C3 = 0x1.a01a019cb1590p-16, C4 = -0x1.27e4f809c52adp-22,
                   C5 = 0x1.1ee9ebdb4b1c4p-29, C6 = -0x1.8fae9be8838d4p-37;
  const int32_t ix = hi(x) & 0x7FFFFFFF;
  if (ix < 0x3E400000) return one;
  double z = x * x, r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
  if (ix < 0x3FD33333) return one - (0.5 * z - (z * r - x * y));
  double qx = ix > 0x3FE90000 ? 0.28125 : words((uint32_t)(ix - 0x00200000), 0);
  double hz = 0.5 * z - qx, a = one - qx;
  return a - (hz - (z * r - x * y));
}

// __ieee754_rem_pio2 for |x| up to 2^19 (pi/2) - a conformer's angles are nowhere near; beyond that it refuses
inline int remPio2(double x, double* y) {
  static constexpr int32_t npio2_hw[] = {
    0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C, 0x4025FDBB, 0x402921FB, 0x402C463A, 0x402F6A7A,
    0x4031475C, 0x4032D97C, 0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB, 0x403AB41B, 0x403C463A, 0x403DD85A, 0x403F6A7A,
    0x40407E4C, 0x4041475C, 0x4042106C, 0x4042D97C, 0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB,
    0x404858EB, 0x404921FB};
  constexpr double half = 0.5,
                   invpio2 = 0x1.45f306dc9c883p-1, pio2_1 = 0x1.921fb54400000p+0,
                   pio2_1t = 0x1.0b4611a626331p-34, pio2_2 = 0x1.0b4611a600000p-34,
                   pio2_2t = 0x1.3198a2e037073p-69, pio2_3 = 0x1.3198a2e000000p-69,
                   pio2_3t = 0x1.b839a252049c1p-104;
  int32_t hx = hi(x), ix = hx & 0x7FFFFFFF;
  if (ix <= 0x3FE921FB) { y[0] = x; y[1] = 0; return 0; }
  if (ix < 0x4002D97C) {
    if (hx > 0) {
      double z = x - pio2_1;
      if (ix != 0x3FF921FB) { y[0] = z - pio2_1t; y[1] = (z - y[0]) - pio2_1t; }
      else { z -= pio2_2; y[0] = z - pio2_2t; y[1] = (z - y[0]) - pio2_2t; }
      return 1;
    }
    double z = x + pio2_1;
    if (ix != 0x3FF921FB) { y[0] = z + pio2_1t; y[1] = (z - y[0]) + pio2_1t; }
    else { z += pio2_2; y[0] = z + pio2_2t; y[1] = (z - y[0]) + pio2_2t; }
    return -1;
  }
  if (ix <= 0x413921FB) {
    double t = std::fabs(x);
    int n = (int)(t * invpio2 + half);
    double fn = (double)n, r = t - fn * pio2_1, w = fn * pio2_1t;
    if (n < 32 && ix != npio2_hw[n - 1]) {
      y[0] = r - w;
    } else {
      int32_t j = ix >> 20;
      y[0] = r - w;
      int32_t i = j - ((hi(y[0]) >> 20) & 0x7FF);
      if (i > 16) {
        t = r; w = fn * pio2_2; r = t - w; w = fn * pio2_2t - ((t - r) - w); y[0] = r - w;
        i = j - ((hi(y[0]) >> 20) & 0x7FF);
        if (i > 49) { t = r; w = fn * pio2_3; r = t - w; w = fn * pio2_3t - ((t - r) - w); y[0] = r - w; }
      }
    }
    y[1] = (r - y[0]) - w;
    if (hx < 0) { y[0] = -y[0]; y[1] = -y[1]; return -n; }
    return n;
  }
  throw std::domain_error("jsmath: an angle past 2^19 pi/2, which no conformer reaches");
}

inline double sin(double x) {
  int32_t ix = hi(x) & 0x7FFFFFFF;
  if (ix <= 0x3FE921FB) return kernelSin(x, 0.0, 0);
  if (ix >= 0x7FF00000) return x - x;
  double y[2];
  switch (remPio2(x, y) & 3) {
    case 0: return kernelSin(y[0], y[1], 1);
    case 1: return kernelCos(y[0], y[1]);
    case 2: return -kernelSin(y[0], y[1], 1);
    default: return -kernelCos(y[0], y[1]);
  }
}

inline double cos(double x) {
  int32_t ix = hi(x) & 0x7FFFFFFF;
  if (ix <= 0x3FE921FB) return kernelCos(x, 0.0);
  if (ix >= 0x7FF00000) return x - x;
  double y[2];
  switch (remPio2(x, y) & 3) {
    case 0: return kernelCos(y[0], y[1]);
    case 1: return -kernelSin(y[0], y[1], 1);
    case 2: return -kernelCos(y[0], y[1]);
    default: return kernelSin(y[0], y[1], 1);
  }
}

namespace detail {
inline constexpr double pS0 = 0x1.5555555555555p-3, pS1 = -0x1.4d61203eb6f7dp-2, pS2 = 0x1.9c1550e884455p-3,
                        pS3 = -0x1.48228b5688f3bp-5, pS4 = 0x1.9efe07501b288p-11, pS5 = 0x1.23de10dfdf709p-15,
                        qS1 = -0x1.33a271c8a2d4bp+1, qS2 = 0x1.02ae59c598ac8p+1, qS3 = -0x1.6066c1b8d0159p-1,
                        qS4 = 0x1.3b8c5b12e9282p-4, pio2_hi = 0x1.921fb54442d18p+0,
                        pio2_lo = 0x1.1a62633145c07p-54, pio4_hi = 0x1.921fb54442d18p-1, pi = 0x1.921fb54442d18p+1;
inline double P(double t) { return t * (pS0 + t * (pS1 + t * (pS2 + t * (pS3 + t * (pS4 + t * pS5))))); }
inline double Q(double t) { return 1.0 + t * (qS1 + t * (qS2 + t * (qS3 + t * qS4))); }
}  // namespace detail

inline double asin(double x) {
  using namespace detail;
  int32_t hx = hi(x), ix = hx & 0x7FFFFFFF;
  if (ix >= 0x3FF00000) {
    if (((ix - 0x3FF00000) | lo(x)) == 0) return x * pio2_hi + x * pio2_lo;
    return (x - x) / (x - x);
  }
  if (ix < 0x3FE00000) {
    double t = 0.0;
    if (ix < 0x3E400000) { if (1.0e300 + x > 1.0) return x; }
    else t = x * x;
    double w = P(t) / Q(t);
    return x + x * w;
  }
  double w = 1.0 - std::fabs(x), t = w * 0.5, p = P(t), q = Q(t), s = std::sqrt(t);
  if (ix >= 0x3FEF3333) {
    w = p / q;
    t = pio2_hi - (2.0 * (s + s * w) - pio2_lo);
  } else {
    w = withLow(s, 0);
    double c = (t - w * w) / (s + w), r = p / q;
    p = 2.0 * s * r - (pio2_lo - 2.0 * c);
    q = pio4_hi - 2.0 * w;
    t = pio4_hi - (p - q);
  }
  return hx > 0 ? t : -t;
}

inline double acos(double x) {
  using namespace detail;
  int32_t hx = hi(x), ix = hx & 0x7FFFFFFF;
  if (ix >= 0x3FF00000) {
    if (((ix - 0x3FF00000) | lo(x)) == 0) return hx > 0 ? 0.0 : pi + 2.0 * pio2_lo;
    return (x - x) / (x - x);
  }
  if (ix < 0x3FE00000) {
    if (ix <= 0x3C600000) return pio2_hi + pio2_lo;
    double z = x * x, r = P(z) / Q(z);
    return pio2_hi - (x - (pio2_lo - x * r));
  }
  if (hx < 0) {
    double z = (1.0 + x) * 0.5, s = std::sqrt(z), r = P(z) / Q(z), w = r * s - pio2_lo;
    return pi - 2.0 * (s + w);
  }
  double z = (1.0 - x) * 0.5, s = std::sqrt(z), df = withLow(s, 0), c = (z - df * df) / (s + df);
  double r = P(z) / Q(z), w = r * s + c;
  return 2.0 * (df + w);
}

// Math.atan (fdlibm s_atan.c)
inline double atan(double x) {
  static constexpr double atanhi[] = {0x1.dac670561bb4fp-2, 0x1.921fb54442d18p-1, 0x1.f730bd281f69bp-1,
                                      0x1.921fb54442d18p+0};
  static constexpr double atanlo[] = {0x1.a2b7f222f65e2p-56, 0x1.1a62633145c07p-55, 0x1.007887af0cbbdp-56,
                                      0x1.1a62633145c07p-54};
  static constexpr double aT[] = {0x1.555555555550dp-2, -0x1.999999998ebc4p-3, 0x1.24924920083ffp-3,
                                  -0x1.c71c6fe231671p-4, 0x1.745cdc54c206ep-4, -0x1.3b0f2af749a6dp-4,
                                  0x1.10d66a0d03d51p-4, -0x1.dde2d52defd9ap-5, 0x1.97b4b24760debp-5,
                                  -0x1.2b4442c6a6c2fp-5, 0x1.0ad3ae322da11p-6};
  const uint64_t bx = toBits(x), ax = bx & 0x7FFFFFFFFFFFFFFFULL;
  const int32_t hx = static_cast<int32_t>(bx >> 32), ix = hx & 0x7FFFFFFF;
  int id;
  if (ix >= 0x44100000) {
    if (ax > 0x7FF0000000000000ULL) return x + x;
    return hx > 0 ? atanhi[3] + atanlo[3] : -atanhi[3] - atanlo[3];
  }
  if (ix < 0x3FDC0000) {
    if (ix < 0x3E200000 && 1.0e300 + x > 1.0) return x;
    id = -1;
  } else {
    x = std::fabs(x);
    if (ix < 0x3FF30000) {
      if (ix < 0x3FE60000) { id = 0; x = (2.0 * x - 1.0) / (2.0 + x); }
      else { id = 1; x = (x - 1.0) / (x + 1.0); }
    } else if (ix < 0x40038000) { id = 2; x = (x - 1.5) / (1.0 + 1.5 * x); }
    else { id = 3; x = -1.0 / x; }
  }
  double z = x * x, w = z * z;
  double s1 = z * (aT[0] + w * (aT[2] + w * (aT[4] + w * (aT[6] + w * (aT[8] + w * aT[10])))));
  double s2 = w * (aT[1] + w * (aT[3] + w * (aT[5] + w * (aT[7] + w * aT[9]))));
  if (id < 0) return x - x * (s1 + s2);
  z = atanhi[id] - ((x * (s1 + s2) - atanlo[id]) - x);
  return hx < 0 ? -z : z;
}

// Math.atan2 (V8's ieee754::atan2, fdlibm e_atan2.c with V8's `m &= 1` past 2^60)
inline double atan2(double y, double x) {
  constexpr double tiny = 1.0e-300,
                   pi_o_4 = 0x1.921fb54442d18p-1, pi_o_2 = 0x1.921fb54442d18p+0,
                   pi = 0x1.921fb54442d18p+1, pi_lo = 0x1.1a62633145c07p-53;
  const uint64_t bx = toBits(x), by = toBits(y);
  const uint64_t absX = bx & 0x7FFFFFFFFFFFFFFFULL, absY = by & 0x7FFFFFFFFFFFFFFFULL;
  if (absX > 0x7FF0000000000000ULL || absY > 0x7FF0000000000000ULL) return x + y;
  if (bx == 0x3FF0000000000000ULL) return atan(y);
  const int32_t hx = static_cast<int32_t>(bx >> 32), hy = static_cast<int32_t>(by >> 32);
  int m = static_cast<int>((by >> 63) | ((bx >> 62) & 2ULL));
  if (absY == 0) {
    switch (m) { case 0: case 1: return y; case 2: return pi + tiny; default: return -pi - tiny; }
  }
  if (absX == 0) return hy < 0 ? -pi_o_2 - tiny : pi_o_2 + tiny;
  if (absX == 0x7FF0000000000000ULL) {
    if (absY == 0x7FF0000000000000ULL) {
      switch (m) { case 0: return pi_o_4 + tiny; case 1: return -pi_o_4 - tiny; case 2: return 3.0 * pi_o_4 + tiny; default: return -3.0 * pi_o_4 - tiny; }
    }
    switch (m) { case 0: return 0.0; case 1: return -0.0; case 2: return pi + tiny; default: return -pi - tiny; }
  }
  if (absY == 0x7FF0000000000000ULL) return hy < 0 ? -pi_o_2 - tiny : pi_o_2 + tiny;
  const int32_t ix = hx & 0x7FFFFFFF, iy = hy & 0x7FFFFFFF;
  int k = (iy - ix) >> 20;
  double z;
  if (k > 60) { z = pi_o_2 + 0.5 * pi_lo; m &= 1; }
  else if (hx < 0 && k < -60) z = 0.0;
  else z = atan(std::fabs(y / x));
  switch (m) { case 0: return z; case 1: return -z; case 2: return pi - (z - pi_lo); default: return (z - pi_lo) - pi; }
}

// Math.hypot (builtins/math.tq MathHypot)
inline double hypot(double a, double b) noexcept {
  const uint64_t aa = toBits(a) & 0x7FFFFFFFFFFFFFFFULL;
  const uint64_t ab = toBits(b) & 0x7FFFFFFFFFFFFFFFULL;
  if ((aa | ab) >= 0x7FF0000000000000ULL) {
    if (aa == 0x7FF0000000000000ULL || ab == 0x7FF0000000000000ULL) return INFINITY;
    if (aa > 0x7FF0000000000000ULL || ab > 0x7FF0000000000000ULL) return NAN;
  }
  // Non-negative finite IEEE-754 bits order identically to double; integer select avoids branch mispredicts & libm fmin/fmax.
  const bool aLtB = aa < ab;
  const uint64_t mnBits = aLtB ? aa : ab;
  const uint64_t mxBits = aLtB ? ab : aa;
  if (mxBits == 0) return 0.0;
  const double mx = fromBits(mxBits);
  const double r = fromBits(mnBits) / mx;
  return std::sqrt(1.0 + r * r) * mx;
}
inline double hypot(double a, double b, double c) noexcept {
  const uint64_t aa = toBits(a) & 0x7FFFFFFFFFFFFFFFULL;
  const uint64_t ab = toBits(b) & 0x7FFFFFFFFFFFFFFFULL;
  const uint64_t ac = toBits(c) & 0x7FFFFFFFFFFFFFFFULL;
  if ((aa | ab | ac) >= 0x7FF0000000000000ULL) {
    if (aa == 0x7FF0000000000000ULL || ab == 0x7FF0000000000000ULL || ac == 0x7FF0000000000000ULL) return INFINITY;
    if (aa > 0x7FF0000000000000ULL || ab > 0x7FF0000000000000ULL || ac > 0x7FF0000000000000ULL) return NAN;
  }
  const double fa = fromBits(aa), fb = fromBits(ab), fc = fromBits(ac);
  double max = fa >= fb ? fa : fb;
  if (fc > max) max = fc;
  if (max == 0.0) return 0.0;
  // Unconditional divisions avoid unpredictable branch mispredicts while preserving exact (a, b, c) Kahan order.
  const double n0 = fa / max;
  const double n1 = fb / max;
  const double n2 = fc / max;
  double sum = n0 * n0;
  double compensation = 0.0;
  {
    const double summand = n1 * n1 - compensation;
    const double preliminary = sum + summand;
    compensation = (preliminary - sum) - summand;
    sum = preliminary;
  }
  {
    const double summand = n2 * n2 - compensation;
    const double preliminary = sum + summand;
    sum = preliminary;
  }
  return std::sqrt(sum) * max;
}
inline double hypot(std::initializer_list<double> values) {
  if (values.size() == 0) return 0;
  double max = 0;
  bool nan = false;
  for (double v : values) {
    if (std::isnan(v)) nan = true;
    else if (std::fabs(v) > max) max = std::fabs(v);
  }
  if (max == INFINITY) return INFINITY;
  if (nan) return NAN;
  if (max == 0) return 0;
  double sum = 0, compensation = 0;
  for (double v : values) {
    double n = std::fabs(v) / max, summand = n * n - compensation, preliminary = sum + summand;
    compensation = (preliminary - sum) - summand;
    sum = preliminary;
  }
  return std::sqrt(sum) * max;
}
template <typename... T> inline double hypot(T... v) {
  if constexpr (sizeof...(T) == 2 || sizeof...(T) == 3) return hypot(static_cast<double>(v)...);
  else return hypot({static_cast<double>(v)...});
}

// Math.round (CodeStubAssembler::Float64Round): ceil, less one unless ceil - 1/2 <= x - so -0.4 is -0
inline double round(double v) {
  double c = std::ceil(v);
  return c - 0.5 <= v ? c : c - 1.0;
}

// Math.log (V8's ieee754::log, fdlibm e_log.c)
//
// 🔴 NEEDED BECAUSE A SINUSOIDAL TIME EMBEDDING AND A BOX-MULLER DRAW BOTH GO THROUGH IT. RFD4's
// `get_time_embedding` computes `exp(-log(2000) / (half - 1) * i)` per channel, and the sampler's
// noise is `sqrt(-2 * log(u))`; one ulp in either puts a native featuriser's bytes beside the
// page's rather than on them, and a sixty-step trajectory turns one ulp into a different protein.
namespace detail {
// 🔴 fdlibm's OWN DECIMAL LITERALS, NOT HEX FROM MEMORY. Every one of these round-trips to the
// bit pattern fdlibm intends, and the first attempt at this file wrote `Lg7` as a mangled copy of
// `Lg3`'s hex - which put 19% of arguments one ulp out, a residual indistinguishable from "V8 is
// not fdlibm after all" until the constants were checked one at a time.
inline constexpr double ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10,
                        Lg1 = 6.666666666666735130e-01, Lg2 = 3.999999999940941908e-01,
                        Lg3 = 2.857142874366239149e-01, Lg4 = 2.222219843214978396e-01,
                        Lg5 = 1.818357216161805012e-01, Lg6 = 1.531383769920937332e-01,
                        Lg7 = 1.479819860511658591e-01;
}  // namespace detail

inline double log(double x) {
  uint64_t bx = toBits(x);
  int32_t hx = static_cast<int32_t>(bx >> 32);
  int32_t k = 0;
  if (hx < 0x00100000) {                       // x < 2**-1022
    if ((bx & 0x7FFFFFFFFFFFFFFFULL) == 0) return -INFINITY;
    if (hx < 0) return NAN;
    k -= 54;
    x *= 0x1.0p+54;                            // subnormal: scale up by 2**54
    bx = toBits(x);
    hx = static_cast<int32_t>(bx >> 32);
  }
  if (hx >= 0x7ff00000) return x + x;
  k += (hx >> 20) - 1023;
  hx &= 0x000fffff;
  const int32_t i0 = (hx + 0x95f64) & 0x100000;
  x = fromBits((static_cast<uint64_t>(static_cast<uint32_t>(hx | (i0 ^ 0x3ff00000))) << 32) | (bx & 0xFFFFFFFFULL));
  k += i0 >> 20;
  const double f = x - 1.0;
  if ((0x000fffff & (2 + hx)) < 3) {           // |f| < 2**-20
    if (f == 0.0) {
      if (k == 0) return 0.0;
      const double dk = (double)k;
      return dk * detail::ln2_hi + dk * detail::ln2_lo;
    }
    const double R = f * f * (0.5 - 0.33333333333333333 * f);
    if (k == 0) return f - R;
    const double dk = (double)k;
    return dk * detail::ln2_hi - ((R - dk * detail::ln2_lo) - f);
  }
  const double s = f / (2.0 + f);
  const double dk = (double)k;
  const double z = s * s;
  const int32_t i1 = hx - 0x6147a;
  const double w = z * z;
  const int32_t j = 0x6b851 - hx;
  const double t1 = w * (detail::Lg2 + w * (detail::Lg4 + w * detail::Lg6));
  const double t2 = z * (detail::Lg1 + w * (detail::Lg3 + w * (detail::Lg5 + w * detail::Lg7)));
  const int32_t i2 = i1 | j;
  const double R = t2 + t1;
  if (i2 > 0) {
    const double hfsq = 0.5 * f * f;
    if (k == 0) return f - (hfsq - s * (hfsq + R));
    return dk * detail::ln2_hi - ((hfsq - (s * (hfsq + R) + dk * detail::ln2_lo)) - f);
  }
  if (k == 0) return f - s * (f - R);
  return dk * detail::ln2_hi - ((s * (f - R) - dk * detail::ln2_lo) - f);
}

// Math.exp (V8's ieee754::exp, fdlibm e_exp.c)
namespace detail {
inline constexpr double halF[2] = {0.5, -0.5};
inline constexpr double o_threshold = 7.09782712893383973096e+02,
                        u_threshold = -7.45133219101941108420e+02,
                        ln2HI[2] = {6.93147180369123816490e-01, -6.93147180369123816490e-01},
                        ln2LO[2] = {1.90821492927058770002e-10, -1.90821492927058770002e-10},
                        invln2 = 1.44269504088896338700e+00,
                        P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03,
                        P3 = 6.61375632143793436117e-05, P4 = -1.65339022054652515390e-06,
                        P5 = 4.13813679705723846039e-08, twom1000 = 9.33263618503218878990e-302;
}  // namespace detail

inline double exp(double x) {
  const uint64_t bx = toBits(x);
  const int32_t xsb = static_cast<int32_t>(bx >> 63);
  const uint64_t ax = bx & 0x7FFFFFFFFFFFFFFFULL;
  const int32_t hx = static_cast<int32_t>(ax >> 32);
  if (hx >= 0x40862E42) {                      // |x| >= 709.78
    if (hx >= 0x7ff00000) {
      if (ax > 0x7ff0000000000000ULL) return x + x;   // NaN
      return xsb == 0 ? x : 0.0;
    }
    if (x > detail::o_threshold) return INFINITY;
    if (x < detail::u_threshold) return 0.0;
  }
  double hi_ = 0, lo_ = 0, t;
  int32_t k = 0;
  if (hx > 0x3fd62e42) {                       // |x| > 0.5 ln2
    if (hx < 0x3FF0A2B2) {                     // |x| < 1.5 ln2
      hi_ = x - detail::ln2HI[xsb];
      lo_ = detail::ln2LO[xsb];
      k = 1 - xsb - xsb;
    } else {
      k = (int32_t)(detail::invln2 * x + detail::halF[xsb]);
      t = (double)k;
      hi_ = x - t * detail::ln2HI[0];
      lo_ = t * detail::ln2LO[0];
    }
    x = hi_ - lo_;
  } else if (hx < 0x3e300000) {                // |x| < 2**-28
    return 1.0 + x;
  }
  const double z = x * x;
  const double c =
      x - z * (detail::P1 + z * (detail::P2 + z * (detail::P3 + z * (detail::P4 + z * detail::P5))));
  if (k == 0) return 1.0 - ((x * c) / (c - 2.0) - x);
  const double y = 1.0 - ((lo_ - (x * c) / (2.0 - c)) - hi_);
  if (k >= -1021) return fromBits(toBits(y) + (static_cast<uint64_t>(static_cast<uint32_t>(k)) << 52));
  const double ys = fromBits(toBits(y) + (static_cast<uint64_t>(static_cast<uint32_t>(k + 1000)) << 52));
  return ys * detail::twom1000;
}

}  // namespace lf::jsmath
