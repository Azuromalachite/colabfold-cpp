// Experimental chai-lab cyclic_chains relative offsets (a9d19e3).
// Only RelativeSequenceSeparation wraps; token separation and chemistry stay as supplied.
#pragma once

#ifdef __CUDACC__
#define LF_CHAI_HD __host__ __device__
#else
#define LF_CHAI_HD
#endif

namespace lf {

// delta - period * round(delta / period), with torch.round's ties to even.
// Integer arithmetic keeps the tie rule independent of compiler fast-math settings.
LF_CHAI_HD inline int chaiCyclicOffset(int delta, int period) {
  if (period <= 0) return delta;
  int turns = delta / period, remainder = delta % period;
  int magnitude = remainder < 0 ? -remainder : remainder;
  if (magnitude > period - magnitude || (magnitude == period - magnitude && turns % 2 != 0))
    turns += delta < 0 ? -1 : 1;
  return delta - period * turns;
}

LF_CHAI_HD inline int chaiSequenceSeparationClass(int ri, int rj, bool sameChain, int pi = 0, int pj = 0) {
  if (!sameChain) return 66;
  int period = pi > pj ? pi : pj;
  int bin = chaiCyclicOffset(ri - rj, period) + 33;
  return bin < 0 ? 0 : bin > 65 ? 65 : bin;
}

}  // namespace lf
#undef LF_CHAI_HD
