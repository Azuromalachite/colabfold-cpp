// Standalone regression test for bilinear Kabsch covariance cancellation in rfd4p/src/symmetry.h::permuteGtSubunits().
// Build and run from repository root:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined -D_USE_MATH_DEFINES -Irfd4p/src rfd4p/src/symmetry_kabsch_cancel_test.cpp -o symmetry_kabsch_cancel_test && ./symmetry_kabsch_cancel_test
#include <symmetry.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

int main() {
  // Homodimer with 2 identical subunits (A = atoms 0..4, B = atoms 5..9), align = true.
  // Both subunits share identical `frame` and `score` masks so extractSubunitGroups() groups them.
  // Subunit B is unmodeled (NaN) in `pred`, so only subunit A is observed (`fit` = 0..3, `scored` = 4).
  // In `gt`, subunit A sits far away at (L, 0, 0) while subunit B sits at the origin (0, 0, 0) with full
  // fp64 precision and is an exact 90-deg Z rotation of pred A (exact swapped MSE = 0.0 vs identity MSE = 0.49).
  // Pre-shifting all of `gt` by `gt0 = centroid(gt_A) ~ (L, 0, 0)` maps `gt_B` to `(-L, 0, 0) + O(d)`,
  // causing catastrophic cancellation in `vCoord` and `MFit` while `fitFromCovariance` still reports
  // `unc == false` and prunes the exact winning permutation.
  const int n = 10;
  const double L = 1e6;
  const double d = 1e-9;
  const double S = 1e4;
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  rfd4p::symmetry::View v;
  v.n = n;
  const char* atomNames[5] = {"N", "CA", "C", "O", "CB"};
  const char* elements[5] = {"N", "C", "C", "O", "C"};
  for (int sub = 0; sub < 2; ++sub) {
    const std::string cid = sub == 0 ? "A" : "B";
    for (int k = 0; k < 5; ++k) {
      v.element.push_back(elements[k]);
      v.chainId.push_back(cid);
      v.chainIid.push_back(cid);
      v.insCode.push_back("");
      v.resName.push_back("ALA");
      v.atomName.push_back(atomNames[k]);
      v.pnUnit.push_back(cid);
      v.charge.push_back(0);
      v.resId.push_back(1);
      v.molIid.push_back(sub);
      v.molEntity.push_back(1);
      v.isPolymer.push_back(1);
    }
  }

  std::vector<double> pred(n * 3, qnan), gt(n * 3, 0.0);
  auto setPt = [](std::vector<double>& a, int i, double x, double y, double z) {
    a[i * 3 + 0] = x;
    a[i * 3 + 1] = y;
    a[i * 3 + 2] = z;
  };

  // Subunit A in pred: small fit tetrahedron at origin + distant scored atom
  setPt(pred, 0, 0.0, 0.0, 0.0);
  setPt(pred, 1, d, 0.0, 0.0);
  setPt(pred, 2, 0.0, d, 0.0);
  setPt(pred, 3, 0.0, 0.0, d);
  setPt(pred, 4, S, 0.0, 0.0);
  // Subunit B in pred stays NaN (unmodeled copy)

  // Subunit A in gt: O(1) tetrahedron far away at (L, L, L) (well-conditioned under shift by gt0 ~ (L,L,L)),
  // offset by 0.7 on scored atom 4 -> MSE ~ 0.49
  setPt(gt, 0, L, L, L);
  setPt(gt, 1, L + 1.0, L, L);
  setPt(gt, 2, L, L + 1.0, L);
  setPt(gt, 3, L, L, L + 1.0);
  setPt(gt, 4, L + S + 0.7, L, L);

  // Subunit B in gt: exact 90-deg Z rotation of pred A at origin (full fp64 precision) -> exact MSE = 0.0
  // R_z(+90): (x, y, z) -> (-y, x, z)
  setPt(gt, 5, 0.0, 0.0, 0.0);
  setPt(gt, 6, 0.0, d, 0.0);
  setPt(gt, 7, -d, 0.0, 0.0);
  setPt(gt, 8, 0.0, 0.0, d);
  setPt(gt, 9, 0.0, S, 0.0);

  std::vector<uint8_t> frame = {1, 1, 1, 1, 0, 1, 1, 1, 1, 0};
  std::vector<uint8_t> score = {0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

  const auto out = rfd4p::symmetry::permuteGtSubunits(pred, gt, v, frame, score, /*align=*/true);
  // Must select the swapped permutation (atom 0 gets gt[5] = (0,0,0), atom 4 gets gt[9] = (0,S,0)),
  // not identity (atom 0 = (L,0,0), atom 4 = (L+S+0.7,0,0), MSE = 0.49).
  assert(out.size() == (size_t)(n * 3));
  assert(std::fabs(out[0 * 3 + 0]) < 1e-9);
  assert(std::fabs(out[4 * 3 + 0]) < 1e-9 && std::fabs(out[4 * 3 + 1] - S) < 1e-9);

  std::printf("symmetry_kabsch_cancel_test: ok\n");
  return 0;
}
