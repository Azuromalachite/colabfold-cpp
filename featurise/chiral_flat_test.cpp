// NOS's near-pi planar centre (colabfold-agents#8, 8149785240): a coplanar centre can read phi
// near pi as well as near 0, and the first filter only rejected the near-zero form.
#include <cstdio>
#include <cmath>
#include <vector>
static double phi(const double* X, const int* q) {
  auto at = [&](int a, int c) { return X[(size_t)a * 3 + c]; };
  double rij[3], rkj[3], rkl[3];
  for (int c = 0; c < 3; ++c) {
    rij[c] = at(q[0], c) - at(q[1], c);
    rkj[c] = at(q[2], c) - at(q[1], c);
    rkl[c] = at(q[2], c) - at(q[3], c);
  }
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1]*b[2]-a[2]*b[1]; o[1] = a[2]*b[0]-a[0]*b[2]; o[2] = a[0]*b[1]-a[1]*b[0]; };
  auto dot = [](const double* a, const double* b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; };
  double nijk[3], njkl[3], cr[3];
  cross(rij, rkj, nijk); cross(rkj, rkl, njkl); cross(nijk, njkl, cr);
  const double na = std::sqrt(dot(nijk,nijk)), nb = std::sqrt(dot(njkl,njkl));
  if (!(na > 0) || !(nb > 0)) return 0.0;
  double c = dot(nijk,njkl)/(na*nb);
  c = c < -1.0+1e-8 ? -1.0+1e-8 : (c > 1.0-1e-8 ? 1.0-1e-8 : c);
  const double a = std::acos(c);
  return dot(cr, rkj) < 0 ? -a : a;
}
int main() {
  // atom 0 bonded to 1-4, every atom in the z = 0 plane: no handedness to name
  const double X[15] = {0,0,0,  1,0,0,  2,1,0,  -1,2,0,  -2,-1,0};
  const int keys[3][4] = {{0,1,2,3},{0,1,2,4},{0,1,3,2}};
  constexpr double PI = 3.14159265358979323846;
  int emitted = 0;
  std::printf("  key           phi             old filter   with the pi test\n");
  for (int k = 0; k < 3; ++k) {
    const double p = phi(X, keys[k]);
    const bool oldPass = std::fabs(p) > 0.1;
    const bool newPass = oldPass && !(std::fabs(std::fabs(p) - PI) <= 0.1);
    if (newPass) ++emitted;
    std::printf("  [%d,%d,%d,%d]     %+.10f   %-10s   %s\n", keys[k][0],keys[k][1],keys[k][2],keys[k][3],
                p, oldPass ? "emits" : "skips", newPass ? "emits" : "skips");
  }
  std::printf("\n  a flat centre must emit nothing: %d emitted -> %s\n", emitted, emitted == 0 ? "ok" : "FAIL");
  return emitted == 0 ? 0 : 1;
}
