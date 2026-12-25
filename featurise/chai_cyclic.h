// Experimental chai-lab cyclic_chains relative offsets (a9d19e3).
// Only RelativeSequenceSeparation wraps; token separation and chemistry stay as supplied.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define LF_CHAI_HD __host__ __device__
#else
#define LF_CHAI_HD
#endif

namespace lf {

namespace detail {

// 64-bit intermediate arithmetic avoids signed 32-bit overflow in ri - rj, period * turns, and + 33.
LF_CHAI_HD inline int64_t chaiCyclicOffset64(int64_t delta, int64_t period) {
  if (period <= 0) return delta;
  int64_t turns = delta / period, remainder = delta % period;
  int64_t magnitude = remainder < 0 ? -remainder : remainder;
  if (magnitude > period - magnitude || (magnitude == period - magnitude && turns % 2 != 0))
    turns += delta < 0 ? -1 : 1;
  return delta - period * turns;
}

}  // namespace detail

// delta - period * round(delta / period), with torch.round's ties to even.
// Integer arithmetic keeps the tie rule independent of compiler fast-math settings.
LF_CHAI_HD inline int chaiCyclicOffset(int delta, int period) {
  return (int)detail::chaiCyclicOffset64(delta, period);
}

LF_CHAI_HD inline int chaiSequenceSeparationClass(int ri, int rj, bool sameChain, int pi = 0, int pj = 0) {
  if (!sameChain) return 66;
  int64_t period = pi > pj ? pi : pj;
  int64_t bin = detail::chaiCyclicOffset64((int64_t)ri - (int64_t)rj, period) + 33;
  return bin < 0 ? 0 : bin > 65 ? 65 : (int)bin;
}

}  // namespace lf
#undef LF_CHAI_HD
