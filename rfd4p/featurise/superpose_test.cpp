// c++ -std=c++17 -O2 rfd4p/featurise/superpose_test.cpp -o superpose_test && ./superpose_test
#include "../src/superpose.h"
#include <cassert>
#include <cstdio>

using rfd4p::superpose::Fit;
using rfd4p::superpose::det3;
using rfd4p::superpose::superimpose;
using Points = std::vector<double>;

static Points transform(const Fit& f, Points p) {
  for (size_t i = 0; i < p.size(); i += 3) {
    double v[3];
    for (int k = 0; k < 3; ++k) v[k] = p[i + k] - f.mobileCenter[k];
    for (int r = 0; r < 3; ++r) {
      p[i + r] = f.fixedCenter[r];
      for (int c = 0; c < 3; ++c) p[i + r] += f.R[3 * r + c] * v[c];
    }
  }
  return p;
}

static Fit check(const Points& fixed, const Points& mobile, double rmsd, double tol) {
  const auto f = superimpose(fixed, mobile);
  assert(f.ok && std::fabs(det3(f.R) - 1) < 1e-10);
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    double dot = 0;
    for (int k = 0; k < 3; ++k) dot += f.R[3 * k + i] * f.R[3 * k + j];
    assert(std::fabs(dot - (i == j)) < 1e-10);
  }
  const auto moved = transform(f, mobile);
  double sq = 0;
  for (size_t i = 0; i < moved.size(); ++i) sq += (moved[i] - fixed[i]) * (moved[i] - fixed[i]);
  assert(std::fabs(std::sqrt(3 * sq / moved.size()) - rmsd) < tol);
  return f;
}

int main() {
  const Points tetra{1,1,1, -1,-1,1, 1,-1,-1, -1,1,-1};
  Points mirror = tetra;
  for (size_t i = 0; i < mirror.size(); i += 3) mirror[i] *= -1;
  check(tetra, mirror, 2, 1e-12);
  const auto zero = check({.1,.2,.3, .1,.2,.3, .1,.2,.3}, {2,3,4, 2,3,4, 2,3,4}, 0, 1e-12);
  for (int k = 0; k < 9; ++k) assert(zero.R[k] == (k % 4 == 0));
  assert(!superimpose({}, {}).ok);
  assert(!superimpose({NAN,0,0}, {0,0,0}).ok);
  assert(!superimpose({1,0,0}, {0,INFINITY,0}).ok);
  for (double scale : {1e-4, 1e-3, 1e-2, 1., 1e2, 1e4}) {
    // The two least parallel axes tie. The choice must be stable across scales.
    const double k = scale;
    auto line = check({1-3*k,5-k,3-k, 1,5,3, 1+3*k,5+k,3+k},
                      {-k,-k,-3*k, 0,0,0, k,k,3*k}, 0, 1e-10*k);
    for (int i : {2,3,7}) assert(std::fabs(line.R[i] - 1) < 1e-10);
    for (Points p : {Points{0,1,2, -2,1,0, 1,0,4, 3,2,1, 5,1,2},
                     Points{0,0,0, 0,1,0, 2,3,0, 2,0,0},
                     Points{-1,-1,-3, 0,0,0, 1,1,3},
                     Points{-1.208,0,0, 0,0,0, 1.208,0,0}}) {
      for (double& x : p) x *= scale;
      Points q;
      for (size_t i = 0; i < p.size(); i += 3)
        q.insert(q.end(), {p[i+2] + 2*scale, p[i] - 4*scale, p[i+1] + scale});
      check(p, p, 0, 1e-10 * scale);
      check(q, p, 0, 1e-10 * scale);
    }
  }
  // Only one side needs to be collinear for the covariance to be rank one.
  const Points co2{-.364,-.364,-1.093, 0,0,0, .364,.364,1.093};
  for (double perturb : {0., .01}) {
    Points mobile = co2;
    mobile[1] += perturb;
    const auto f = superimpose(co2, mobile);
    assert(f.ok && std::fabs(det3(f.R) - 1) < 1e-10);
    const auto gly = transform(f, {3,0,0, 4.45,0,0});
    const double bond = std::hypot(gly[3]-gly[0], gly[4]-gly[1], gly[5]-gly[2]);
    assert(std::fabs(bond - 1.45) < 1e-12);
  }
  std::puts("superpose_test: ok");
}
