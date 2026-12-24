// g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG featurise/template_perf_parity_test.cpp -o template_perf_parity_test
// Bit-exact (0-ULP) parity & edge-case tests for fast template ingestion, alignment, geometry, and sparse emitters.
#include "featurise/templates.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace lf;

void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

uint32_t f32Bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

uint64_t f64Bits(double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, 8);
  return u;
}

void checkF32Exact(float got, float want, const std::string& where) {
  if (std::isnan(got) && std::isnan(want)) return;
  if (f32Bits(got) != f32Bits(want)) {
    std::ostringstream o;
    o << where << ": got " << got << " (0x" << std::hex << f32Bits(got)
      << ") vs want " << want << " (0x" << f32Bits(want) << ")";
    throw std::runtime_error(o.str());
  }
}

void checkF64Exact(double got, double want, const std::string& where) {
  if (std::isnan(got) && std::isnan(want)) return;
  if (f64Bits(got) != f64Bits(want)) {
    std::ostringstream o;
    o << where << ": got " << got << " (0x" << std::hex << f64Bits(got)
      << ") vs want " << want << " (0x" << f64Bits(want) << ")";
    throw std::runtime_error(o.str());
  }
}

// Reference dense templateGeometry (direct translation of scalar textbook formula) for 0-ULP cross-check.
Geometry refTemplateGeometry(const TemplateSlot& t, const std::vector<float>& multichain, int tokens, bool chai,
                             bool addFrameEpsilon) {
  const int DGRAM_BINS = 39;
  const double DGRAM_MIN = 3.25, DGRAM_MAX = 50.75;
  std::vector<float> positions, betaMask;
  pseudoBeta(t.aatype, t.atomPositions, t.atomMask, tokens, positions, betaMask);
  std::vector<float> rot((size_t)tokens * 9, 0), trans((size_t)tokens * 3, 0), frameMask(tokens, 0);
  const double frameEpsilon = addFrameEpsilon ? 1e-6 : 0.;
  for (int token = 0; token < tokens; ++token) {
    auto bb = backboneSlots(t.aatype[token]);
    int c = bb[0], b = bb[1], a = bb[2];
    auto at = [&](int slot, int axis) {
      size_t idx = (size_t)token * NUM_DENSE + slot;
      float keep = t.atomMask[idx] > 0 ? 1.f : 0.f;
      return (double)(float)((double)t.atomPositions[idx * 3 + axis] * keep);
    };
    frameMask[token] = (t.atomMask[(size_t)token * NUM_DENSE + a] > 0 && t.atomMask[(size_t)token * NUM_DENSE + b] > 0
                        && t.atomMask[(size_t)token * NUM_DENSE + c] > 0) ? 1.f : 0.f;
    for (int x = 0; x < 3; ++x) trans[token * 3 + x] = (float)at(b, x);
    double e1[3] = {at(c, 0) - at(b, 0), at(c, 1) - at(b, 1), at(c, 2) - at(b, 2)};
    double v2[3] = {at(a, 0) - at(b, 0), at(a, 1) - at(b, 1), at(a, 2) - at(b, 2)};
    double n1 = jsmath::hypot(e1[0], e1[1], e1[2]) + frameEpsilon;
    if (n1 == 0 || std::isnan(n1)) n1 = 1;
    for (double& v : e1) v /= n1;
    double dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    double e2[3] = {v2[0] - dot * e1[0], v2[1] - dot * e1[1], v2[2] - dot * e1[2]};
    double n2 = jsmath::hypot(e2[0], e2[1], e2[2]) + frameEpsilon;
    if (n2 == 0 || std::isnan(n2)) n2 = 1;
    for (double& v : e2) v /= n2;
    double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    for (int x = 0; x < 3; ++x) {
      rot[token * 9 + x * 3 + 0] = (float)e1[x];
      rot[token * 9 + x * 3 + 1] = (float)e2[x];
      rot[token * 9 + x * 3 + 2] = (float)e3[x];
    }
  }
  Geometry g;
  const size_t pairs = (size_t)tokens * tokens;
  g.pseudoBetaMask2d.assign(pairs, 0);
  g.backboneMask2d.assign(pairs, 0);
  g.unitVector.assign(pairs * 3, 0);
  g.bin.assign(pairs, -1);
  std::vector<double> lower(DGRAM_BINS);
  for (int bin = 0; bin < DGRAM_BINS; ++bin) {
    double edge = DGRAM_MIN + (DGRAM_MAX - DGRAM_MIN) * ((double)bin / (DGRAM_BINS - 1));
    lower[bin] = edge * edge;
  }
  std::vector<float> chaiEdges(38, 0.f);
  std::vector<uint8_t> aligned(tokens, 0);
  if (chai) {
    for (int e = 1; e < 38; ++e) chaiEdges[e] = (float)(3.25 + (47.5 * e) / 37);
    auto covered = coverageOf(t, tokens);
    for (int i = 0; i < tokens; ++i) {
      bool left = false, right = false;
      for (int j = 0; j < tokens; ++j) if (covered[j] && multichain[(size_t)i * tokens + j]) {
        if (j <= i) left = true;
        if (j >= i) right = true;
      }
      aligned[i] = (left && right) ? 1 : 0;
    }
  }
  for (int i = 0; i < tokens; ++i) {
    for (int j = 0; j < tokens; ++j) {
      size_t pair = (size_t)i * tokens + j;
      double chain = multichain[pair];
      float pbm = (float)((double)betaMask[i] * betaMask[j] * chain);
      float backbone = (float)((double)frameMask[i] * frameMask[j] * chain);
      g.pseudoBetaMask2d[pair] = pbm;
      g.backboneMask2d[pair] = backbone;
      double dx = (double)trans[j * 3 + 0] - trans[i * 3 + 0];
      double dy = (double)trans[j * 3 + 1] - trans[i * 3 + 1];
      double dz = (double)trans[j * 3 + 2] - trans[i * 3 + 2];
      double x = (double)rot[i * 9 + 0] * dx + (double)rot[i * 9 + 3] * dy + (double)rot[i * 9 + 6] * dz;
      double y = (double)rot[i * 9 + 1] * dx + (double)rot[i * 9 + 4] * dy + (double)rot[i * 9 + 7] * dz;
      double z = (double)rot[i * 9 + 2] * dx + (double)rot[i * 9 + 5] * dy + (double)rot[i * 9 + 8] * dz;
      double length = std::sqrt(x * x + y * y + z * z);
      double norm = addFrameEpsilon ? length + frameEpsilon : std::max(length, 1e-6);
      g.unitVector[pair * 3 + 0] = (float)((x / norm) * backbone);
      g.unitVector[pair * 3 + 1] = (float)((y / norm) * backbone);
      g.unitVector[pair * 3 + 2] = (float)((z / norm) * backbone);
      if (!chai) {
        if (pbm != 0) {
          double bdx = (double)positions[i * 3 + 0] - positions[j * 3 + 0];
          double bdy = (double)positions[i * 3 + 1] - positions[j * 3 + 1];
          double bdz = (double)positions[i * 3 + 2] - positions[j * 3 + 2];
          double d2 = bdx * bdx + bdy * bdy + bdz * bdz;
          for (int bin = 0; bin < DGRAM_BINS; ++bin) {
            double upper = bin + 1 < DGRAM_BINS ? lower[bin + 1] : 1e8;
            if (d2 > lower[bin] && d2 < upper) { g.bin[pair] = bin; break; }
          }
        }
      } else {
        if (pbm > 0) {
          double sq = 1e-10;
          for (int ax = 0; ax < 3; ++ax) {
            double d = (double)positions[i * 3 + ax] - positions[j * 3 + ax];
            sq += d * d;
          }
          float distance = (float)std::sqrt(sq);
          int c = 0;
          for (int e = 1; e < 38; ++e) if (distance > chaiEdges[e]) ++c;
          g.bin[pair] = c;
        } else {
          g.bin[pair] = !multichain[pair] ? 38 : (aligned[i] && aligned[j] ? 37 : 0);
        }
      }
    }
  }
  return g;
}

// Reference O(N*M) affine-gap BLOSUM62 Smith-Waterman (exact textbook spec from templates.h) for tie & traceback verification.
std::vector<std::pair<int, int>> refAlignPositions(const std::string& a, const std::string& b) {
  int n = (int)a.size(), m = (int)b.size();
  if (n == 0 || m == 0) return {};
  const int OPEN = 12, EXTEND = 1;
  std::vector<int> score((size_t)(n + 1) * (m + 1), 0), up(score), left(score);
  auto at = [&](int i, int j) { return (size_t)i * (m + 1) + j; };
  auto diagonal = [&](int i, int j) { return score[at(i - 1, j - 1)] + blosum62(a[i - 1], b[j - 1]); };
  int bestI = 0, bestJ = 0;
  for (int i = 1; i <= n; ++i)
    for (int j = 1; j <= m; ++j) {
      up[at(i, j)] = std::max(score[at(i - 1, j)] - OPEN, up[at(i - 1, j)] - EXTEND);
      left[at(i, j)] = std::max(score[at(i, j - 1)] - OPEN, left[at(i, j - 1)] - EXTEND);
      score[at(i, j)] = std::max({0, diagonal(i, j), up[at(i, j)], left[at(i, j)]});
      if (score[at(i, j)] > score[at(bestI, bestJ)]) { bestI = i; bestJ = j; }
    }
  std::vector<std::pair<int, int>> pairs;
  int i = bestI, j = bestJ;
  while (score[at(i, j)] > 0) {
    if (score[at(i, j)] == diagonal(i, j)) { pairs.push_back({i - 1, j - 1}); --i; --j; }
    else if (score[at(i, j)] == up[at(i, j)]) { while (up[at(i, j)] != score[at(i - 1, j)] - OPEN) --i; --i; }
    else { while (left[at(i, j)] != score[at(i, j - 1)] - OPEN) --j; --j; }
  }
  std::reverse(pairs.begin(), pairs.end());
  return pairs;
}

// Reference Biopython 1.84 Smith-Waterman for boltzLocalStarts exact parity (including GAP=-1000 & multi-END ties).
std::vector<std::pair<int, int>> refBoltzLocalStarts(const std::string& query, const std::string& tmpl) {
  static const int8_t M[27][27] = {
    { 4,-2, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-1,-2,-1,-1,-1,-1, 1, 0, 0, 0,-3,-1,-2,-1,-4},
    {-2, 4,-3, 4, 1,-3,-1, 0,-3,-3, 0,-4,-3, 4,-1,-2, 0,-1, 0,-1,-3,-3,-4,-1,-3, 0,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    {-2, 4,-3, 6, 2,-3,-1,-1,-3,-3,-1,-4,-3, 1,-1,-1, 0,-2, 0,-1,-3,-3,-4,-1,-3, 1,-4},
    {-1, 1,-4, 2, 5,-3,-2, 0,-3,-3, 1,-3,-2, 0,-1,-1, 2, 0, 0,-1,-4,-2,-3,-1,-2, 4,-4},
    {-2,-3,-2,-3,-3, 6,-3,-1, 0, 0,-3, 0, 0,-3,-1,-4,-3,-3,-2,-2,-2,-1, 1,-1, 3,-3,-4},
    { 0,-1,-3,-1,-2,-3, 6,-2,-4,-4,-2,-4,-3, 0,-1,-2,-2,-2, 0,-2,-3,-3,-2,-1,-3,-2,-4},
    {-2, 0,-3,-1, 0,-1,-2, 8,-3,-3,-1,-3,-2, 1,-1,-2, 0, 0,-1,-2,-3,-3,-2,-1, 2, 0,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 4, 3,-3, 2, 1,-3,-1,-3,-3,-3,-2,-1,-1, 3,-3,-1,-1,-3,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 3, 3,-3, 3, 2,-3,-1,-3,-2,-2,-2,-1,-1, 2,-2,-1,-1,-3,-4},
    {-1, 0,-3,-1, 1,-3,-2,-1,-3,-3, 5,-2,-1, 0,-1,-1, 1, 2, 0,-1,-3,-2,-3,-1,-2, 1,-4},
    {-1,-4,-1,-4,-3, 0,-4,-3, 2, 3,-2, 4, 2,-3,-1,-3,-2,-2,-2,-1,-1, 1,-2,-1,-1,-3,-4},
    {-1,-3,-1,-3,-2, 0,-3,-2, 1, 2,-1, 2, 5,-2,-1,-2, 0,-1,-1,-1,-1, 1,-1,-1,-1,-1,-4},
    {-2, 4,-3, 1, 0,-3, 0, 1,-3,-3, 0,-3,-2, 6,-1,-2, 0, 0, 1, 0,-3,-3,-4,-1,-2, 0,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-1,-2,-3,-1,-1,-4,-2,-2,-3,-3,-1,-3,-2,-2,-1, 7,-1,-2,-1,-1,-3,-2,-4,-1,-3,-1,-4},
    {-1, 0,-3, 0, 2,-3,-2, 0,-3,-2, 1,-2, 0, 0,-1,-1, 5, 1, 0,-1,-3,-2,-2,-1,-1, 4,-4},
    {-1,-1,-3,-2, 0,-3,-2, 0,-3,-2, 2,-2,-1, 0,-1,-2, 1, 5,-1,-1,-3,-3,-3,-1,-2, 0,-4},
    { 1, 0,-1, 0, 0,-2, 0,-1,-2,-2, 0,-2,-1, 1,-1,-1, 0,-1, 4, 1,-1,-2,-3,-1,-2, 0,-4},
    { 0,-1,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1, 1, 5,-1, 0,-2,-1,-2,-1,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    { 0,-3,-1,-3,-2,-1,-3,-3, 3, 2,-2, 1, 1,-3,-1,-2,-2,-3,-2, 0,-1, 4,-3,-1,-1,-2,-4},
    {-3,-4,-2,-4,-3, 1,-2,-2,-3,-2,-3,-2,-1,-4,-1,-4,-2,-3,-3,-2,-2,-3,11,-1, 2,-2,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-2,-3,-2,-3,-2, 3,-3, 2,-1,-1,-2,-1,-1,-2,-1,-3,-1,-2,-2,-2,-2,-1, 2,-1, 7,-2,-4},
    {-1, 0,-3, 1, 4,-3,-2, 0,-3,-3, 1,-3,-1, 0,-1,-1, 4, 0, 0,-1,-3,-2,-2,-1,-2, 4,-4},
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1},
  };
  const int nA = (int)query.size(), nB = (int)tmpl.size();
  if (nA == 0 || nB == 0) return {};
  const std::vector<int> sA = blastpCodes(query, "q"), sB = blastpCodes(tmpl, "t");
  const int GAP = -1000;
  const uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8, END = 0x10, DONE = 0x3, NONE = 0x7;
  const size_t width = (size_t)nB + 1;
  std::vector<uint8_t> trace((size_t)(nA + 1) * width, 0), path((size_t)(nA + 1) * width, 0);
  for (int i = 0; i <= nA; ++i) trace[(size_t)i * width] = START;
  for (int j = 1; j <= nB; ++j) trace[j] = START;
  std::vector<int> row((size_t)nB + 1, 0);
  int im = nA, jm = nB, maximum = 0;
  auto cell = [&](int i, int j, int diagonal, bool gaps) {
    int score = diagonal + M[sA[i - 1]][sB[j - 1]];
    uint8_t t = D;
    if (gaps) {
      int temp = row[j - 1] + GAP;
      if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
      temp = row[j] + GAP;
      if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
    }
    if (score <= 0) { score = 0; if (gaps) t = START; }
    else if ((t & D) && score >= maximum) {
      if (score > maximum) {
        for (; im < i; ++im, jm = 0) for (; jm <= nB; ++jm) trace[(size_t)im * width + jm] &= (uint8_t)~END;
        for (; jm < j; ++jm) trace[(size_t)im * width + jm] &= (uint8_t)~END;
        im = i; jm = j;
      }
      t |= END;
    }
    trace[(size_t)i * width + j] = t;
    if (score > maximum) maximum = score;
    int old = row[j]; row[j] = score; return old;
  };
  for (int i = 1; i < nA; ++i) {
    int diagonal = 0;
    for (int j = 1; j < nB; ++j) diagonal = cell(i, j, diagonal, true);
    cell(i, nB, diagonal, false);
  }
  { int diagonal = 0; for (int j = 1; j < nB; ++j) diagonal = cell(nA, j, diagonal, false); cell(nA, nB, diagonal, false); }
  for (int j = 0; j <= nB; ++j) path[j] = 1;
  for (int a = 1; a <= nA; ++a) {
    path[(size_t)a * width] = 1;
    for (int b = 1; b <= nB; ++b) {
      uint8_t t = trace[(size_t)a * width + b];
      if (!path[(size_t)(a - 1) * width + b - 1]) t &= (uint8_t)~D;
      if (!path[(size_t)a * width + b - 1]) t &= (uint8_t)~H;
      if (!path[(size_t)(a - 1) * width + b]) t &= (uint8_t)~V;
      if (t & (START | H | V | D)) path[(size_t)a * width + b] = (t & END) ? 0 : 1;
      else { path[(size_t)a * width + b] = 0; t = 0; }
      trace[(size_t)a * width + b] = t;
    }
  }
  path[0] = maximum == 0 ? NONE : 0;
  std::vector<std::pair<int, int>> starts;
  int iA = 0, iB = 0;
  auto at = [&](int a, int b) { return (size_t)a * width + b; };
  for (;;) {
    if (path[0] == DONE || path[0] == NONE) break;
    int a = iA, b = iB; uint8_t t = 0; uint8_t p = path[at(a, b)];
    if (p) {
      for (;;) {
        if (p == H) { t = trace[at(a, ++b)]; if (t & V) { path[at(--a, b)] = V; break; } if (t & D) { --a; --b; path[at(a, b)] = D; break; } }
        else if (p == V) { t = trace[at(++a, b)]; if (t & D) { --a; --b; path[at(a, b)] = D; break; } }
        else { ++a; ++b; }
        p = path[at(a, b)]; if (!p) break;
      }
      if (!p) {
        if (b == nB) { ++a; b = 1; } else ++b;
        while (a <= nA) {
          for (; b <= nB; ++b) { t = trace[at(a, b)]; if (t & END) { path[at(a, b)] = 0; break; } }
          if (b <= nB) break;
          ++a; b = 1;
        }
        if (a > nA) { path[0] = DONE; continue; }
      }
    } else {
      a = 1; b = 1;
      while (a <= nA) {
        for (; b <= nB; ++b) { t = trace[at(a, b)]; if (t & END) { path[at(a, b)] = 0; break; } }
        if (b <= nB) break;
        ++a; b = 1;
      }
      if (a > nA) { path[0] = DONE; continue; }
    }
    for (;;) {
      if (t & H) { --b; path[at(a, b)] = H; }
      else if (t & V) { --a; path[at(a, b)] = V; }
      else if (t & D) { --a; --b; path[at(a, b)] = D; }
      else if (t & START) { iA = a; iB = b; starts.push_back({a, b}); break; }
      else throw std::runtime_error("refBoltzLocalStarts: no start");
      t = trace[at(a, b)];
    }
  }
  return starts;
}

TemplateSlot makeSlot(int N, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> coord(-55.0f, 55.0f);
  std::uniform_int_distribution<int> aaDist(0, 30);
  TemplateSlot t;
  t.slots = NUM_DENSE;
  t.aatype.resize(N);
  t.atomPositions.assign((size_t)N * NUM_DENSE * 3, 0.0f);
  t.atomMask.assign((size_t)N * NUM_DENSE, 0.0f);
  for (int i = 0; i < N; ++i) {
    t.aatype[i] = (i % 13 == 0) ? GAP_AATYPE : aaDist(rng);
    if (i % 7 == 0) continue;  // uncovered -> rotZero, betaMask=0, frameMask=0
    float bx = coord(rng), by = coord(rng), bz = coord(rng);
    for (int s = 0; s < NUM_DENSE; ++s) {
      if (i % 11 == 0 && s == 0) continue;  // missing N -> frameMask=0, betaMask=1
      t.atomMask[(size_t)i * NUM_DENSE + s] = 1.0f;
      size_t p = ((size_t)i * NUM_DENSE + s) * 3;
      t.atomPositions[p + 0] = bx + (float)(s % 5) * 1.1f;
      t.atomPositions[p + 1] = by + (float)(s / 5) * 1.3f;
      t.atomPositions[p + 2] = bz + (float)((s * 3) % 7) * 0.7f;
    }
  }
  if (N >= 14) {
    auto place = [&](int idx, float x, float y, float z) {
      t.aatype[idx] = 0;
      for (int s : {0, 1, 2, 4}) {
        t.atomMask[(size_t)idx * NUM_DENSE + s] = 1.0f;
        size_t p = ((size_t)idx * NUM_DENSE + s) * 3;
        t.atomPositions[p + 0] = x + (s == 0 ? -1.0f : s == 2 ? 1.0f : 0.0f);
        t.atomPositions[p + 1] = y + (s == 0 ? 1.0f : 0.0f);
        t.atomPositions[p + 2] = z;
      }
    };
    place(0, 0.0f, 0.0f, 0.0f);
    place(1, 3.25f, 0.0f, 0.0f);
    place(2, 4.5f, 0.0f, 0.0f);
    place(3, 50.75f, 0.0f, 0.0f);
    place(4, std::nextafter(50.75f, 51.0f), 0.0f, 0.0f);
    place(5, 10000.0f, 0.0f, 0.0f);
    place(6, 20.0f, 0.0f, 0.0f);
    place(7, 1.0f, 0.0f, 0.0f);
    place(8, 4.0f, 0.0f, 0.0f);
    place(9, -12.0f, -24.0f, -36.0f);
    place(10, 0.0f, 0.0f, 0.0f);
    t.aatype[11] = 35;
    t.aatype[12] = -2;
  }
  return t;
}

void checkSparseVsDense(const FusedRows& dense, const std::vector<int>& gotIdx,
                        const std::vector<float>& gotVal, int gotK, const std::string& label) {
  std::vector<int> refIdx;
  std::vector<float> refVal;
  int refK = 0;
  const size_t rows = (size_t)dense.tokens * (size_t)dense.tokens;
  sparseRows([&](size_t r, std::vector<float>& buf) {
    dense.fill((int)(r / (size_t)dense.tokens), (int)(r % (size_t)dense.tokens), buf);
  }, rows, dense.width, refIdx, refVal, refK);
  check(gotK == refK, label + ": K mismatch");
  check(gotIdx == refIdx, label + ": idx mismatch");
  check(gotVal.size() == refVal.size(), label + ": val size mismatch");
  for (size_t k = 0; k < refVal.size(); ++k)
    checkF32Exact(gotVal[k], refVal[k], label + " val[" + std::to_string(k) + "]");
}

void testDecimalParsing() {
  const char* cases[] = {
    "0", "-0", "-0.0", "+1.5", " 12.345 ", "123456789012345", "1234567890123456",
    "0.000000000000001", "1.2345678901234567", "999999999999999.9", "1e-5", "-3.14E+2",
    ".5", "-.25", "1.", "?", ".", "abc", "Infinity", "-Infinity", "NaN", "12.34abc", ""
  };
  for (const char* s : cases)
    checkF64Exact(cif_detail::parseFloat(s), jsParseFloat(s), std::string("parseFloat(") + s + ")");
}

void testGeometryAndSparse() {
  // Odd & tile-straddling sizes (0, 1, 3, 7, 17, 37, 259)
  for (int N : {0, 1, 3, 7, 17, 37, 259}) {
    TemplateSlot t = makeSlot(N, 500u + (uint32_t)N);
    std::vector<int> asym(N);
    for (int i = 0; i < N; ++i) asym[i] = (i * 3) / std::max(1, N);
    std::vector<float> mc = multichainMaskFor(asym, N, nullptr, false);
    if (N == 17) { mc[1] = -0.0f; mc[9 * 17] = -0.0f; }

    for (bool chai : {false, true}) {
      for (bool eps : {false, true}) {
        if (N == 259 && eps != chai) continue;  // still covers both non-chai & chai across tile boundary
        Geometry got = templateGeometry(t, mc, N, chai, eps);
        Geometry ref = refTemplateGeometry(t, mc, N, chai, eps);
        const std::string tag = "geom(N=" + std::to_string(N) + ",chai=" + std::to_string(chai) + ",eps=" + std::to_string(eps) + ")";
        check(got.bin == ref.bin, tag + ": bin mismatch");
        check(got.pseudoBetaMask2d.size() == ref.pseudoBetaMask2d.size(), tag + ": pbm size");
        for (size_t k = 0; k < ref.pseudoBetaMask2d.size(); ++k) {
          checkF32Exact(got.pseudoBetaMask2d[k], ref.pseudoBetaMask2d[k], tag + " pbm");
          checkF32Exact(got.backboneMask2d[k], ref.backboneMask2d[k], tag + " bbm");
        }
        for (size_t k = 0; k < ref.unitVector.size(); ++k)
          checkF32Exact(got.unitVector[k], ref.unitVector[k], tag + " uv[" + std::to_string(k) + "]");
      }
    }

    if (N <= 37) {
      std::vector<int> idx; std::vector<float> val; int K = 0;
      sparseProtenixRows(t, mc, N, 39, 32, idx, val, K);
      checkSparseVsDense(protenixRows(t, mc, N, 39, 32, 108), idx, val, K, "protenix N=" + std::to_string(N));
      sparseBoltz2Rows(t, mc, N, idx, val, K);
      checkSparseVsDense(boltz2Rows(t, mc, N), idx, val, K, "boltz2 N=" + std::to_string(N));
      sparseRosettafold3Rows(t, mc, N, idx, val, K);
      checkSparseVsDense(rosettafold3Rows(t, mc, N), idx, val, K, "rf3 N=" + std::to_string(N));
    }
  }

  // Empty template early paths (with mapped and unmapped aatypes)
  for (int aa : {GAP_AATYPE, -1}) {
    const int N = 19;
    TemplateSlot empty;
    empty.slots = NUM_DENSE;
    empty.aatype.assign(N, aa);
    empty.atomPositions.assign((size_t)N * NUM_DENSE * 3, 0.0f);
    empty.atomMask.assign((size_t)N * NUM_DENSE, 0.0f);
    std::vector<float> mc((size_t)N * N, 1.0f);
    std::vector<int> idx; std::vector<float> val; int K = 0;
    sparseProtenixRows(empty, mc, N, 39, 32, idx, val, K);
    checkSparseVsDense(protenixRows(empty, mc, N, 39, 32, 108), idx, val, K, "empty protenix");
    sparseBoltz2Rows(empty, mc, N, idx, val, K);
    checkSparseVsDense(boltz2Rows(empty, mc, N), idx, val, K, "empty boltz2");
    sparseRosettafold3Rows(empty, mc, N, idx, val, K);
    checkSparseVsDense(rosettafold3Rows(empty, mc, N), idx, val, K, "empty rf3");
  }

  // Adversarial NaN / Inf coordinates & masks (exercises safe fallbacks & maskFinite guard)
  {
    const int N = 11;
    TemplateSlot adv = makeSlot(N, 777);
    adv.atomPositions[0] = std::numeric_limits<float>::quiet_NaN();
    adv.atomPositions[(size_t)1 * NUM_DENSE * 3 + 3] = std::numeric_limits<float>::infinity();
    adv.atomPositions[(size_t)2 * NUM_DENSE * 3 + 4] = -std::numeric_limits<float>::infinity();
    std::vector<float> mc((size_t)N * N, 1.0f);
    mc[0] = 0.0f;
    mc[3 * N + 4] = std::numeric_limits<float>::quiet_NaN();
    mc[5 * N + 6] = std::numeric_limits<float>::infinity();
    mc[7 * N + 8] = -0.0f;
    for (bool chai : {false, true}) {
      Geometry got = templateGeometry(adv, mc, N, chai, true);
      Geometry ref = refTemplateGeometry(adv, mc, N, chai, true);
      check(got.bin == ref.bin, "adv geom bin");
      for (size_t k = 0; k < ref.unitVector.size(); ++k)
        checkF32Exact(got.unitVector[k], ref.unitVector[k], "adv geom uv");
    }
    std::vector<int> idx; std::vector<float> val; int K = 0;
    sparseProtenixRows(adv, mc, N, 39, 32, idx, val, K);
    checkSparseVsDense(protenixRows(adv, mc, N, 39, 32, 108), idx, val, K, "adv protenix");
    sparseBoltz2Rows(adv, mc, N, idx, val, K);
    checkSparseVsDense(boltz2Rows(adv, mc, N), idx, val, K, "adv boltz2");
    sparseRosettafold3Rows(adv, mc, N, idx, val, K);
    checkSparseVsDense(rosettafold3Rows(adv, mc, N), idx, val, K, "adv rf3");

    TemplateSlot emptyAdv;
    emptyAdv.slots = NUM_DENSE;
    emptyAdv.aatype.assign(N, 0);
    emptyAdv.atomPositions.assign((size_t)N * NUM_DENSE * 3, 0.0f);
    emptyAdv.atomMask.assign((size_t)N * NUM_DENSE, 0.0f);
    sparseProtenixRows(emptyAdv, mc, N, 39, 32, idx, val, K);
    checkSparseVsDense(protenixRows(emptyAdv, mc, N, 39, 32, 108), idx, val, K, "emptyAdv protenix");
  }
}

void testAlignments() {
  std::mt19937 rng(12345);
  const std::string aa20 = "ARNDCQEGHILKMFPSTWYV";
  const std::string aaExt = "ARNDCQEGHILKMFPSTWYVBZX*";
  std::vector<std::pair<std::string, std::string>> cases = {
    {"", ""}, {"A", ""}, {"", "A"}, {"A", "A"}, {"A", "W"},
    {"AAAAWWWWAAAAWWWWAAAA", "WWWWAAAAWWWWAAAA"},
    {"ACDEFGXXXXHIKLMN", "ACDEFGHIKLMN"},
    {std::string(220, 'W'), std::string(110, 'W') + "A" + std::string(110, 'W')},
    {std::string(130, 'W') + "DDDD" + std::string(130, 'W'), std::string(260, 'W')},
    {"ACDEFGHIKLMNPQRSTVWYPPP" "ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWYQQQ" "ACDEFGHIKLMNPQRSTVWY"},
  };
  for (int k = 0; k < 12; ++k) {
    int la = 5 + (k * 9) % 75;
    int lb = 5 + (k * 13) % 75;
    const std::string& alpha = (k % 3 == 0) ? aaExt : aa20;
    std::string a(la, 'A'), b;
    for (int i = 0; i < la; ++i) a[i] = alpha[rng() % alpha.size()];
    if (k % 2 == 0) {
      b.resize(lb);
      for (int i = 0; i < lb; ++i) b[i] = alpha[rng() % alpha.size()];
    } else {
      b = a;
      if (b.size() > 10) b.erase(b.size() / 3, 3);
      if (b.size() > 8) b.insert(b.size() / 2, "WWGG");
      for (size_t i = 0; i < b.size(); i += 7) b[i] = aa20[(i + k) % 20];
    }
    cases.push_back({a, b});
  }
  for (size_t idx = 0; idx < cases.size(); ++idx) {
    const auto& [q, t] = cases[idx];
    check(alignPositions(q, t) == refAlignPositions(q, t), "alignPositions case " + std::to_string(idx));
    check(boltzLocalStarts(q, t) == refBoltzLocalStarts(q, t), "boltzLocalStarts case " + std::to_string(idx));
  }
}

void testIngestionAndIndexMap() {
  // Multi-chain CIF where chain Z has only water/bad coords -> chain==nullptr must pick chain A
  const std::string cif =
      "data_p\n"
      "loop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
      "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
      "_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
      "_atom_site.occupancy\n_atom_site.pdbx_PDB_model_num\n"
      "HETATM O . HOH Z . 1 ? 1.0 2.0 3.0 1.0 1\n"
      "ATOM CA . ALA Z 1 1 ? ? 2.0 3.0 1.0 1\n"
      "HETATM C . ACE A 1 1 ? 0.0 0.0 0.0 1.0 1\n"
      "ATOM N B ALA A 2 2 ? 1.0 2.0 3.0 0.5 1\n"
      "ATOM N A ALA A 2 2 ? 1.5 2.5 3.5 0.5 1\n"
      "ATOM CA . ALA A 2 2 ? 2.0 2.0 3.0 1.0 1\n"
      "ATOM CA . GLY B 1 1 ? 10.0 0.0 0.0 1.0 1\n";
  TemplateStructure s = residuesFromCif(cif, nullptr);
  check(s.chain == "A" && s.residues.size() == 1 && s.counted == 2, "chain==nullptr + cap rank");
  check(s.residues[0].labelSeq == 2, "cap rank shifts residue labelSeq");
  const auto* n = s.residues[0].atom("N");
  check(n != nullptr && (*n)[0] == 1.5, "equal-occupancy altloc tie breaks to A");

  // IndexMap upgrade past 16 entries preserves insertion order on overwrite
  IndexMap im;
  for (int i = 0; i < 32; ++i) im.set(i * 2, i);
  im.set(4, 999);
  im.set(30, 888);
  check(im.e.size() == 32 && im.e[2].first == 4 && im.e[2].second == 999
        && im.e[15].first == 30 && im.e[15].second == 888, "IndexMap insertion order");
}

}  // namespace

int main() {
  testDecimalParsing();
  testGeometryAndSparse();
  testAlignments();
  testIngestionAndIndexMap();
  std::cout << "Template perf parity tests passed (0-ULP)\n";
  return 0;
}
