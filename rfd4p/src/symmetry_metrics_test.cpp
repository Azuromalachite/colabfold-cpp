// Standalone parity and edge-case test for rfd4p/src/{superpose.h,symmetry.h,metrics.h}.
// Build and run from the repository root:
//   g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -Irfd4p/src rfd4p/src/symmetry_metrics_test.cpp -o symmetry_metrics_test && ./symmetry_metrics_test
#include "../featurise/tables.inc"
#include "../../featurise/jsnum.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Minimal host stub matching rfd4p/featurise/oracle_test_cpu/generate.cuh for offline CPU testing.
namespace rfd4p {
using lf::jsNumber;
inline std::string inferElement(const std::string& atomName) {
  return atomName.empty() ? "C" : atomName.substr(0, 1);
}
inline bool tokenIsUnindexed(const int* condIndex, int tk) {
  if (!condIndex) return false;
  for (int s = 0; s < 37; ++s) if (condIndex[(size_t)tk * 37 + s]) return false;
  return true;
}
inline std::string unpackString(const int* w, int words) {
  std::string out;
  for (int k = 0; k < words * 4; ++k) {
    const char c = (char)(((uint32_t)w[k / 4] >> (8 * (k % 4))) & 0xffu);
    if (!c) break;
    out += c;
  }
  return out;
}
struct Insertion {
  std::vector<int> target;
  std::vector<int> source;
};
struct AtomRecord {
  bool het = false, unindexedInsertion = false;
  std::string atomName, resName, chain, insCode, element, srcComp;
  int resId = 0, entity = 0, charge = 0;
  float b = 0, occ = 1, x = 0, y = 0, z = 0;
  int token = 0, inAt = -1, condAt = -1, resTok = 0;
  bool atomized = false, crd = false, internal = false, grafted = false;
  int group = -1, crdAt = -1, intAt = -1;
  std::string ownSrc = ".";
};
}  // namespace rfd4p

#define RFD4P_GENERATE_STUB_INCLUDED
#include "metrics.h"

namespace {

uint64_t f64Bits(double x) {
  uint64_t u = 0;
  std::memcpy(&u, &x, 8);
  return u;
}

bool bitExactDouble(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return f64Bits(a) == f64Bits(b);
}

void assertBitExactVec(const std::vector<double>& a, const std::vector<double>& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!bitExactDouble(a[i], b[i])) {
      std::fprintf(stderr, "FAIL [%s] idx=%zu: opt=%.17g ref=%.17g\n", label, i, a[i], b[i]);
      std::exit(1);
    }
  }
}

void assertBitExactFit(const rfd4p::superpose::Fit& a, const rfd4p::superpose::Fit& b, const char* label) {
  assert(a.ok == b.ok);
  for (int i = 0; i < 9; ++i) {
    if (!bitExactDouble(a.R[i], b.R[i])) {
      std::fprintf(stderr, "FAIL [%s] R[%d]: %.17g vs %.17g\n", label, i, a.R[i], b.R[i]);
      std::exit(1);
    }
  }
  for (int i = 0; i < 3; ++i) {
    assert(bitExactDouble(a.fixedCenter[i], b.fixedCenter[i]));
    assert(bitExactDouble(a.mobileCenter[i], b.mobileCenter[i]));
  }
}

void assertBitExactValues(const rfd4p::metrics::Values& a, const rfd4p::metrics::Values& b, const char* label) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL [%s]: values size mismatch %zu vs %zu\n", label, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].first != b[i].first || !bitExactDouble(a[i].second, b[i].second)) {
      std::fprintf(stderr, "FAIL [%s] %s vs %s: %.17g vs %.17g\n",
                   label, a[i].first.c_str(), b[i].first.c_str(), a[i].second, b[i].second);
      std::exit(1);
    }
  }
}

// Reference `automorphisms` (exact original WL + BFS backtracking) for parity verification.
std::vector<std::vector<int>> refAutomorphisms(const std::vector<std::string>& colour,
                                               const std::vector<rfd4p::symmetry::Bond>& edges,
                                               const std::vector<double>& labels, int max = 1000) {
  const int n = (int)colour.size();
  const double NONE = 1e300;
  std::vector<double> label((size_t)n * n, NONE);
  std::vector<std::vector<int>> adj(n);
  for (size_t k = 0; k < edges.size(); ++k) {
    label[(size_t)edges[k].i * n + edges[k].j] = labels[k];
    label[(size_t)edges[k].j * n + edges[k].i] = labels[k];
    adj[edges[k].i].push_back(edges[k].j);
    adj[edges[k].j].push_back(edges[k].i);
  }
  std::vector<std::string> cls = colour;
  auto distinct = [](const std::vector<std::string>& v) { return std::set<std::string>(v.begin(), v.end()).size(); };
  for (int round = 0; round < n; ++round) {
    std::vector<std::string> sig(n);
    for (int i = 0; i < n; ++i) {
      std::vector<std::string> parts;
      for (const int j : adj[i]) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "~%.17g", label[(size_t)i * n + j]);
        parts.push_back(cls[j] + buf);
      }
      std::sort(parts.begin(), parts.end());
      std::string s = cls[i] + "|";
      for (size_t k = 0; k < parts.size(); ++k) s += (k ? "," : "") + parts[k];
      sig[i] = s;
    }
    std::map<std::string, std::string> ids;
    std::vector<std::string> next(n);
    for (int i = 0; i < n; ++i) {
      auto it = ids.find(sig[i]);
      if (it == ids.end()) it = ids.emplace(sig[i], std::to_string(ids.size())).first;
      next[i] = it->second;
    }
    const size_t before = distinct(cls);
    cls = next;
    if (distinct(cls) == before) break;
  }
  std::vector<int> order;
  std::vector<uint8_t> seen(n, 0);
  for (int s = 0; s < n; ++s) {
    if (seen[s]) continue;
    seen[s] = 1;
    std::vector<int> queue = {s};
    for (size_t q = 0; q < queue.size(); ++q) {
      const int v = queue[q];
      order.push_back(v);
      for (const int w : adj[v]) if (!seen[w]) { seen[w] = 1; queue.push_back(w); }
    }
  }
  std::vector<std::vector<int>> out;
  std::vector<int> map(n, -1);
  std::vector<uint8_t> used(n, 0);
  int examined = 0;
  std::vector<int> identity(n);
  for (int i = 0; i < n; ++i) identity[i] = i;
  std::function<void(int)> search = [&](int depth) {
    if (examined >= max) return;
    if (depth == n) {
      ++examined;
      if (map != identity) out.push_back(map);
      return;
    }
    const int v = order[depth];
    for (int t = -1; t < n && examined < max; ++t) {
      const int w = t < 0 ? v : t;
      if ((t >= 0 && t == v) || used[w] || cls[w] != cls[v]) continue;
      bool ok = true;
      for (int d = 0; d < depth && ok; ++d) {
        const int u = order[d];
        ok = label[(size_t)v * n + u] == label[(size_t)w * n + map[u]];
      }
      if (!ok) continue;
      map[v] = w;
      used[w] = 1;
      search(depth + 1);
      used[w] = 0;
      map[v] = -1;
    }
  };
  search(0);
  out.insert(out.begin(), identity);
  return out;
}

// Reference `permuteGtSubunits` (exact brute-force over `subunitCandidates`) for 0-ULP verification.
std::vector<double> refPermuteGtSubunits(const std::vector<double>& pred, const std::vector<double>& gt,
                                         const rfd4p::symmetry::View& v, const std::vector<uint8_t>& frame,
                                         const std::vector<uint8_t>& score, bool align = true,
                                         int maxPermutations = 720) {
  using namespace rfd4p::symmetry;
  const int n = v.n;
  std::vector<int> classes(n);
  for (int i = 0; i < n; ++i) classes[i] = (align && frame[i] ? 1 : 0) + 2 * (score[i] ? 1 : 0);
  const auto candidates = subunitCandidates(v, classes, maxPermutations);
  if (candidates.size() == 1) return gt;
  std::vector<uint8_t> valid(n), fit(n), scored(n);
  bool anyScored = false, anyFit = false;
  for (int i = 0; i < n; ++i) {
    valid[i] = finiteAt(gt, i);
    const bool observed = valid[i] && finiteAt(pred, i);
    fit[i] = frame[i] && observed;
    scored[i] = score[i] && observed;
    anyScored |= scored[i];
    anyFit |= fit[i];
  }
  if (!anyScored || (align && !anyFit)) return gt;
  const std::vector<int>* best = &candidates[0];
  double bestErr = INFINITY;
  for (const auto& cand : candidates) {
    bool same = true;
    for (int i = 0; i < n && same; ++i) same = valid[cand[i]] == valid[i];
    if (!same) continue;
    std::vector<double> target((size_t)n * 3);
    for (int i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) target[i * 3 + c] = gt[cand[i] * 3 + c];
    const std::vector<double> fitted = align ? superimposeOn(pred, target, fit) : pred;
    double err = 0;
    int count = 0;
    for (int i = 0; i < n; ++i) {
      if (!scored[i]) continue;
      ++count;
      for (int c = 0; c < 3; ++c) {
        const double d = fitted[i * 3 + c] - target[i * 3 + c];
        err += d * d;
      }
    }
    err /= count;
    if (err < bestErr) { bestErr = err; best = &cand; }
  }
  std::vector<double> out(gt.size());
  for (int i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) out[i * 3 + c] = gt[(*best)[i] * 3 + c];
  return out;
}

// Reference `clashMetrics` (direct O(N^2) pair check) for 0-ULP verification.
rfd4p::metrics::Values refClashMetrics(const rfd4p::metrics::Array& a, double threshold = 1.5) {
  const int n = a.n;
  std::set<std::pair<int, int>> bonded(a.bonds.begin(), a.bonds.end());
  struct Pair { int i, j; float d; };
  std::vector<Pair> pairs;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (bonded.count({i, j}) || (a.crd[i] && a.crd[j])) continue;
      const float d = rfd4p::metrics::dist32(a.coord, i, j);
      if (d <= threshold) pairs.push_back({i, j, d});
    }
  }
  auto sameRes = [&](int i, int j) { return a.chainIid[i] == a.chainIid[j] && a.resId[i] == a.resId[j]; };
  auto category = [&](int i, int j) {
    const bool pi = a.isPolymer[i], pj = a.isPolymer[j];
    if (sameRes(i, j)) return pi && pj ? 0 : (!pi && !pj ? 1 : -1);
    return pi && pj ? 2 : (pi != pj ? 3 : 4);
  };
  auto fraction = [&](int cat) {
    std::vector<double> best(n, INFINITY);
    for (const Pair& p : pairs) {
      if (cat >= 0 && category(p.i, p.j) != cat) continue;
      best[p.i] = std::min(best[p.i], (double)p.d);
      best[p.j] = std::min(best[p.j], (double)p.d);
    }
    int count = 0;
    for (double b : best) count += b < threshold;
    return (double)count / n;
  };
  rfd4p::metrics::Values out = {{"frac_atoms_clashing_1p5A", fraction(-1)}};
  const char* names[] = {"intra_residue_polymer", "intra_residue_ligand", "inter_residue_polymer_polymer",
                         "inter_residue_polymer_ligand", "inter_residue_ligand_ligand"};
  for (int c = 0; c < 5; ++c) out.push_back({std::string("frac_atoms_clashing_") + names[c] + "_1p5A", fraction(c)});
  return out;
}

void packString(std::vector<int>& dst, size_t offset, int words, const std::string& s) {
  for (int w = 0; w < words; ++w) dst[offset + (size_t)w] = 0;
  for (size_t k = 0; k < s.size() && k < (size_t)words * 4; ++k) {
    uint32_t cur = (uint32_t)dst[offset + k / 4];
    cur |= ((uint32_t)(unsigned char)s[k]) << (8 * (k % 4));
    dst[offset + k / 4] = (int)cur;
  }
}

struct ResDef {
  const char* name;
  std::vector<std::pair<const char*, const char*>> atoms;
  std::vector<std::tuple<int, int, int>> bonds;
};

const std::vector<ResDef>& standardResidues() {
  using namespace rfd4p::symmetry;
  static const std::vector<ResDef> defs = {
      {"ALA", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE}}},
      {"PHE", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG","C"},{"CD1","C"},{"CD2","C"},{"CE1","C"},{"CE2","C"},{"CZ","C"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},
        {5,6,DOUBLE},{5,7,SINGLE},{6,8,SINGLE},{7,9,DOUBLE},{8,10,DOUBLE},{9,10,SINGLE}}},
      {"ASP", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG","C"},{"OD1","O"},{"OD2","O"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},{5,6,DOUBLE},{5,7,SINGLE}}},
      {"VAL", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"},{"CB","C"},{"CG1","C"},{"CG2","C"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE},{1,4,SINGLE},{4,5,SINGLE},{4,6,SINGLE}}},
      {"GLY", {{"N","N"},{"CA","C"},{"C","C"},{"O","O"}},
       {{0,1,SINGLE},{1,2,SINGLE},{2,3,DOUBLE}}},
  };
  return defs;
}

struct HomomerCase {
  rfd4p::symmetry::View view;
  std::vector<double> gt, pred;
  std::vector<uint8_t> frame, score;
};

HomomerCase makeHomomer(int nCopies, int resPerCopy, uint64_t seed,
                        double noise = 0.5, bool exactSym = false,
                        bool diffFitScore = false, bool asymNaN = false, double shift = 0.0) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  const auto& defs = standardResidues();
  HomomerCase hc;
  auto& v = hc.view;

  std::vector<int> seq(resPerCopy);
  for (int r = 0; r < resPerCopy; ++r) seq[r] = (r * 3 + (int)(seed % 5)) % (int)defs.size();

  std::vector<double> proto;
  for (int r = 0; r < resPerCopy; ++r) {
    const double t = r * 0.45;
    const double cx = 14.0 + 3.5 * std::cos(t) + 0.12 * r;
    const double cy = 3.5 * std::sin(t);
    const double cz = 1.5 * r;
    const auto& def = defs[seq[r]];
    for (size_t a = 0; a < def.atoms.size(); ++a) {
      const double ang = (double)a * 1.1;
      proto.push_back(cx + 1.2 * std::cos(ang) + 0.25 * nd(rng));
      proto.push_back(cy + 1.2 * std::sin(ang) + 0.25 * nd(rng));
      proto.push_back(cz + 0.4 * ((double)a - 2.0) + 0.25 * nd(rng));
    }
  }

  double Rglob[9];
  {
    const double a1 = 0.73 + 0.1 * (seed % 7), a2 = -1.12, a3 = 0.41;
    const double c1 = std::cos(a1), s1 = std::sin(a1);
    const double c2 = std::cos(a2), s2 = std::sin(a2);
    const double c3 = std::cos(a3), s3 = std::sin(a3);
    Rglob[0] = c1 * c2; Rglob[1] = c1 * s2 * s3 - s1 * c3; Rglob[2] = c1 * s2 * c3 + s1 * s3;
    Rglob[3] = s1 * c2; Rglob[4] = s1 * s2 * s3 + c1 * c3; Rglob[5] = s1 * s2 * c3 - c1 * s3;
    Rglob[6] = -s2;     Rglob[7] = c2 * s3;                Rglob[8] = c2 * c3;
  }

  std::vector<int> copyPerm(nCopies);
  std::iota(copyPerm.begin(), copyPerm.end(), 0);
  if (nCopies > 1 && !exactSym) {
    std::rotate(copyPerm.begin(), copyPerm.begin() + (int)((seed % (nCopies - 1)) + 1), copyPerm.end());
  }

  for (int c = 0; c < nCopies; ++c) {
    const std::string ch(1, (char)('A' + c));
    const double angGt = 2.0 * M_PI * c / std::max(1, nCopies);
    const double cg = std::cos(angGt), sg = std::sin(angGt);
    const double angPr = 2.0 * M_PI * copyPerm[c] / std::max(1, nCopies);
    const double cp = std::cos(angPr), sp = std::sin(angPr);
    const double distScale = exactSym ? 0.0 : 0.35 * (c + 1);
    size_t pOff = 0;
    int prevC = -1;
    for (int r = 0; r < resPerCopy; ++r) {
      const auto& def = defs[seq[r]];
      const int base = v.n;
      for (size_t a = 0; a < def.atoms.size(); ++a) {
        v.element.push_back(def.atoms[a].second);
        v.chainId.push_back(ch);
        v.chainIid.push_back(ch + "_1");
        v.insCode.push_back("");
        v.resName.push_back(def.name);
        v.atomName.push_back(def.atoms[a].first);
        v.pnUnit.push_back(ch + "_1");
        v.charge.push_back(0);
        v.resId.push_back(r + 1);
        v.molIid.push_back(c + 1);
        v.molEntity.push_back(1);
        v.isPolymer.push_back(1);
        ++v.n;

        const double px = proto[pOff], py = proto[pOff + 1], pz = proto[pOff + 2];
        pOff += 3;
        hc.gt.push_back(cg * px - sg * py + shift);
        hc.gt.push_back(sg * px + cg * py + shift * 0.5);
        hc.gt.push_back(pz + (exactSym ? 0.0 : distScale * std::sin(r * 0.3)) - shift * 0.25);

        const double rx = cp * px - sp * py;
        const double ry = sp * px + cp * py;
        const double rz = pz + (exactSym ? 0.0 : 0.35 * (copyPerm[c] + 1) * std::sin(r * 0.3));
        hc.pred.push_back(Rglob[0] * rx + Rglob[1] * ry + Rglob[2] * rz + 11.3 + noise * nd(rng));
        hc.pred.push_back(Rglob[3] * rx + Rglob[4] * ry + Rglob[5] * rz - 7.1 + noise * nd(rng));
        hc.pred.push_back(Rglob[6] * rx + Rglob[7] * ry + Rglob[8] * rz + 4.9 + noise * nd(rng));

        const bool isCa = (std::strcmp(def.atoms[a].first, "CA") == 0);
        hc.frame.push_back(diffFitScore ? (isCa ? 1 : 0) : 1);
        hc.score.push_back(1);
      }
      for (const auto& [bi, bj, bt] : def.bonds) v.bonds.push_back({base + bi, base + bj, bt});
      if (prevC >= 0) v.bonds.push_back({prevC, base, rfd4p::symmetry::SINGLE});
      prevC = base + 2;
    }
  }

  if (asymNaN && v.n > 20) {
    hc.pred[3 * 3] = NAN;
    hc.pred[11 * 3 + 1] = NAN;
    if (nCopies >= 3) {
      hc.gt[1 * 3] = NAN;
      const int atomsPerCopy = v.n / nCopies;
      if (2 * atomsPerCopy + 1 < v.n) hc.gt[(2 * atomsPerCopy + 1) * 3] = NAN;
    }
  }
  return hc;
}

}  // namespace

int main() {
  int checks = 0;
  std::mt19937_64 rng(20261225ULL);
  std::uniform_real_distribution<double> ud(-50.0, 50.0);

  // 1. superpose::superimposeMasked & fitFromCovariance 0-ULP parity
  {
    const int sizes[] = {0, 1, 2, 3, 4, 16, 64};
    for (int trial = 0; trial < 28; ++trial) {
      const int n = sizes[trial % 7];
      std::vector<double> fixed((size_t)n * 3), mobile((size_t)n * 3);
      std::vector<uint8_t> mask(n, 0);
      const double shift = (trial % 4 == 0) ? 1e5 : 0.0;
      for (int i = 0; i < n; ++i) {
        if (trial % 7 == 1) {
          fixed[i*3] = shift + i * 1.3; fixed[i*3+1] = shift + i * 2.6; fixed[i*3+2] = shift - i * 0.65;
          mobile[i*3] = -i * 2.1; mobile[i*3+1] = i * 0.7; mobile[i*3+2] = i * 1.4;
        } else if (trial % 7 == 2) {
          fixed[i*3] = shift + ud(rng); fixed[i*3+1] = shift + ud(rng); fixed[i*3+2] = shift;
          mobile[i*3] = -fixed[i*3] + 3.0; mobile[i*3+1] = fixed[i*3+1] - 2.0; mobile[i*3+2] = 0.0;
        } else if (trial % 7 == 3) {
          fixed[i*3] = 1.25; fixed[i*3+1] = -2.5; fixed[i*3+2] = 3.75;
          mobile[i*3] = -4.0; mobile[i*3+1] = 5.0; mobile[i*3+2] = -6.0;
        } else {
          fixed[i*3] = shift + ud(rng); fixed[i*3+1] = shift + ud(rng); fixed[i*3+2] = shift + ud(rng);
          mobile[i*3] = ud(rng); mobile[i*3+1] = ud(rng); mobile[i*3+2] = ud(rng);
        }
        mask[i] = (trial % 3 == 0) ? 1 : (uint8_t)((i % 3 != 0) ? 1 : 0);
      }
      if (trial == 27 && n >= 2) mobile[0] = NAN;
      std::vector<double> fPick, mPick;
      for (int i = 0; i < n; ++i) if (mask[i]) {
        for (int c = 0; c < 3; ++c) { fPick.push_back(fixed[i*3+c]); mPick.push_back(mobile[i*3+c]); }
      }
      const auto fmOpt = rfd4p::superpose::superimposeMasked(fixed, mobile, mask);
      const auto fmRef = rfd4p::superpose::superimpose(fPick, mPick);
      assertBitExactFit(fmOpt, fmRef, "superimposeMasked");
      ++checks;
    }
  }

  // 2. symmetry::automorphisms exact parity (edge cases + cap truncation order)
  {
    auto checkAuto = [&](const std::vector<std::string>& col,
                         const std::vector<rfd4p::symmetry::Bond>& edges,
                         const std::vector<double>& labels, int max = 1000) {
      assert(rfd4p::symmetry::automorphisms(col, edges, labels, max) ==
             refAutomorphisms(col, edges, labels, max));
      ++checks;
    };
    checkAuto({}, {}, {}, 1000);
    checkAuto({"C","C"}, {{0,1,1}}, {1.0}, 0);
    checkAuto({"C","C","C","C","C","C"},
              {{0,1,1},{0,2,1},{0,3,1},{0,4,1},{0,5,1},{1,2,1},{1,3,1},{1,4,1},{1,5,1},
               {2,3,1},{2,4,1},{2,5,1},{3,4,1},{3,5,1},{4,5,1}},
              std::vector<double>(15, 1.5), 100);
    checkAuto({"C","C","O","O"}, {{0,1,1},{0,1,2},{0,2,1},{1,3,1}}, {1.0, 2.0, 1.0, 1.0});
    checkAuto({"C","C","N","N"}, {{0,0,1},{1,1,1},{0,2,1},{1,3,1},{0,1,2}}, {1.0, 1.0, 1.0, 1.0, 2.0});
    checkAuto({"C","C","O","O"}, {{0,1,1},{0,2,1},{1,3,1}}, {NAN, 1.0, 1.0});
    checkAuto({"C","C","O","O","N","N"}, {{0,2,1},{1,3,1},{4,5,2}}, {1.0, 1.0, 2.0});
  }

  // 3. symmetry::automorphismUnits & permuteGtAtoms (including PO4/NO3 charged/violator units)
  {
    auto hc = makeHomomer(2, 12, 101, 0.5);
    auto& v = hc.view;
    const int pb = v.n;
    const char* pEls[5] = {"P","O","O","O","O"};
    for (int k = 0; k < 5; ++k) {
      v.element.push_back(pEls[k]); v.chainId.push_back("P"); v.chainIid.push_back("P_1");
      v.insCode.push_back(""); v.resName.push_back("PO4"); v.atomName.push_back(std::string(pEls[k]) + std::to_string(k));
      v.pnUnit.push_back("P_1"); v.charge.push_back(k >= 2 ? -1 : 0); v.resId.push_back(1);
      v.molIid.push_back(200); v.molEntity.push_back(3); v.isPolymer.push_back(0);
      ++v.n;
      hc.gt.push_back((double)k * 1.2); hc.gt.push_back((double)(k % 2)); hc.gt.push_back(0.0);
      hc.pred.push_back((double)(4 - k) * 1.2); hc.pred.push_back((double)(k % 2)); hc.pred.push_back(0.1);
      hc.frame.push_back(0); hc.score.push_back(1);
    }
    v.bonds.push_back({pb, pb+1, rfd4p::symmetry::DOUBLE});
    v.bonds.push_back({pb, pb+2, rfd4p::symmetry::SINGLE});
    v.bonds.push_back({pb, pb+3, rfd4p::symmetry::SINGLE});
    v.bonds.push_back({pb, pb+4, rfd4p::symmetry::SINGLE});

    // Verify permuteGtAtoms matches direct atomPermutation(automorphismUnits) to 0 ULP.
    const auto units = rfd4p::symmetry::automorphismUnits(v);
    std::vector<uint8_t> gtMask(v.n);
    for (int i = 0; i < v.n; ++i) gtMask[i] = rfd4p::symmetry::finiteAt(hc.gt, i);
    const auto perm = rfd4p::symmetry::atomPermutation(hc.pred, hc.gt, gtMask, units, nullptr, nullptr);
    std::vector<double> refOut(hc.gt.size());
    for (int i = 0; i < v.n; ++i) for (int c = 0; c < 3; ++c) refOut[i * 3 + c] = hc.gt[perm[i] * 3 + c];
    const auto optOut = rfd4p::symmetry::permuteGtAtoms(hc.pred, hc.gt, v, nullptr, nullptr);
    assertBitExactVec(optOut, refOut, "permuteGtAtoms:all");
    ++checks;

    std::vector<int> caCls(v.n, -1);
    std::vector<uint8_t> caMask(v.n, 0);
    for (int i = 0; i < v.n; ++i) if (v.atomName[i] == "CA") { caCls[i] = 0; caMask[i] = 1; }
    const auto permCa = rfd4p::symmetry::atomPermutation(hc.pred, hc.gt, gtMask, units, &caCls, &caMask);
    std::vector<double> refCa(hc.gt.size());
    for (int i = 0; i < v.n; ++i) for (int c = 0; c < 3; ++c) refCa[i * 3 + c] = hc.gt[permCa[i] * 3 + c];
    const auto optCa = rfd4p::symmetry::permuteGtAtoms(hc.pred, hc.gt, v, &caCls, &caMask);
    assertBitExactVec(optCa, refCa, "permuteGtAtoms:caOnly");
    ++checks;
  }

  // 4. symmetry::permuteGtSubunits 0-ULP parity across oligomers, ties, NaNs, shifts, degeneracies
  {
    struct SubCase {
      const char* name;
      int copies, res;
      uint64_t seed;
      double noise;
      bool exactSym, diffFitScore, asymNaN, align;
      double shift;
    };
    const SubCase cases[] = {
        {"monomer", 1, 10, 1, 0.5, false, false, false, true, 0.0},
        {"dimer", 2, 12, 2, 0.5, false, false, false, true, 0.0},
        {"trimer_shift1e5", 3, 10, 3, 0.4, false, false, false, true, 1e5},
        {"tetramer_diffFitScore", 4, 8, 4, 0.5, false, true, false, true, 0.0},
        {"tetramer_noAlign", 4, 8, 5, 0.5, false, false, false, false, 1e4},
        {"pentamer_120", 5, 4, 7, 0.7, false, false, false, true, 0.0},
        {"hexamer_720", 6, 3, 8, 0.6, false, false, false, true, 0.0},
        {"hexamer_exactC6_tie", 6, 3, 9, 0.0, true, false, false, true, 0.0},
        {"hexamer_nearTie1e-12", 6, 3, 10, 1e-12, true, false, false, true, 0.0},
        {"tetramer_asymNaN", 4, 8, 12, 0.5, false, false, true, true, 0.0},
        {"tetramer_asymNaN_diffFit", 4, 8, 13, 0.5, false, true, true, true, 0.0},
    };
    for (const auto& sc : cases) {
      auto hc = makeHomomer(sc.copies, sc.res, sc.seed, sc.noise, sc.exactSym,
                            sc.diffFitScore, sc.asymNaN, sc.shift);
      const auto opt = rfd4p::symmetry::permuteGtSubunits(hc.pred, hc.gt, hc.view, hc.frame, hc.score, sc.align);
      const auto ref = refPermuteGtSubunits(hc.pred, hc.gt, hc.view, hc.frame, hc.score, sc.align);
      assertBitExactVec(opt, ref, sc.name);
      ++checks;
    }

    // Degenerate collinear & reflected fits with fit != scored
    auto hcCol = makeHomomer(3, 5, 777, 0.1, false, true, false, 0.0);
    for (int i = 0; i < hcCol.view.n; ++i) if (hcCol.frame[i]) {
      hcCol.gt[i*3] = (double)i; hcCol.gt[i*3+1] = 2.0 * i; hcCol.gt[i*3+2] = -0.5 * i;
      hcCol.pred[i*3] = -1.5 * i; hcCol.pred[i*3+1] = 0.5 * i; hcCol.pred[i*3+2] = 1.0 * i;
    }
    assertBitExactVec(
        rfd4p::symmetry::permuteGtSubunits(hcCol.pred, hcCol.gt, hcCol.view, hcCol.frame, hcCol.score, true),
        refPermuteGtSubunits(hcCol.pred, hcCol.gt, hcCol.view, hcCol.frame, hcCol.score, true),
        "collinear_diffFit");
    ++checks;

    auto hcRefl = makeHomomer(3, 5, 778, 0.0, false, true, false, 0.0);
    for (int i = 0; i < hcRefl.view.n; ++i) if (hcRefl.frame[i]) hcRefl.pred[i*3] = -hcRefl.gt[i*3];
    assertBitExactVec(
        rfd4p::symmetry::permuteGtSubunits(hcRefl.pred, hcRefl.gt, hcRefl.view, hcRefl.frame, hcRefl.score, true),
        refPermuteGtSubunits(hcRefl.pred, hcRefl.gt, hcRefl.view, hcRefl.frame, hcRefl.score, true),
        "reflected_diffFit");
    ++checks;

    // Permutation cap exception (7! = 5040 > 720)
    auto hc7 = makeHomomer(7, 2, 779, 0.2);
    bool threw = false;
    try { (void)rfd4p::symmetry::permuteGtSubunits(hc7.pred, hc7.gt, hc7.view, hc7.frame, hc7.score, true, 720); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    ++checks;
  }

  // 5. metrics.h: designArray, designBonds, clashMetrics (normal, boundary, neg, huge fallback, empty),
  //    annotateSse, secondaryStructure, sliceView, caRmsdToInput, designMetrics
  {
    const auto& defs = standardResidues();
    const int nChains = 2, resPerChain = 36, nLig = 8;
    const int totalTokens = nChains * resPerChain + nLig;
    rfd4p::metrics::Inputs in;
    in.nTokens = totalTokens;
    in.tok.assign((size_t)totalTokens * 3, 0);
    in.chainIid.assign((size_t)totalTokens * 4, 0);
    in.compType.assign((size_t)totalTokens * 8, 0);
    in.seq.assign((size_t)totalTokens * 2, 0);
    in.seqProb.assign((size_t)totalTokens * 28, NAN);
    in.hot.assign((size_t)totalTokens * 37, 0);
    in.resName.assign((size_t)totalTokens * 2, 0);
    in.pnUnit.assign((size_t)totalTokens * 4, 0);
    in.tokMol.assign((size_t)totalTokens * 2, 0);

    std::vector<rfd4p::AtomRecord> recs;
    int tokIdx = 0, inAtomIdx = 0;
    for (int c = 0; c < nChains; ++c) {
      const std::string ch(1, (char)('A' + c));
      const std::string ciid = ch + "_1";
      for (int r = 0; r < resPerChain; ++r) {
        const auto& def = defs[(r * 2 + c) % defs.size()];
        in.tok[(size_t)tokIdx * 3 + 0] = 1;
        in.tok[(size_t)tokIdx * 3 + 1] = 1;
        in.tok[(size_t)tokIdx * 3 + 2] = (r < 14) ? 1 : 2;
        packString(in.chainIid, (size_t)tokIdx * 4, 4, ciid);
        packString(in.compType, (size_t)tokIdx * 8, 8, "L-PEPTIDE LINKING");
        packString(in.seq, (size_t)tokIdx * 2, 2, (r % 4 == 0) ? def.name : "<M>");
        packString(in.resName, (size_t)tokIdx * 2, 2, def.name);
        packString(in.pnUnit, (size_t)tokIdx * 4, 4, ciid);
        in.tokMol[(size_t)tokIdx * 2 + 0] = c + 1;
        in.tokMol[(size_t)tokIdx * 2 + 1] = 1;

        double caX, caY, caZ;
        if (r < 14) {
          const double th = r * (2.0 * M_PI / 3.6);
          caX = 12.0 * c + 2.3 * std::cos(th);
          caY = 2.3 * std::sin(th);
          caZ = 1.5 * r;
        } else {
          const int sIdx = (r - 14) / 10, pos = (r - 14) % 10;
          caX = 12.0 * c + 10.0 + sIdx * 4.7;
          caY = (pos % 2 == 0) ? 0.9 : -0.9;
          caZ = ((sIdx % 2 == 0) ? pos : (9 - pos)) * 3.1;
        }
        const bool isInserted = (r >= 8);
        const int resAtomStart = inAtomIdx;
        for (size_t a = 0; a < def.atoms.size(); ++a) {
          rfd4p::AtomRecord rec;
          rec.atomName = def.atoms[a].first;
          rec.resName = def.name;
          rec.chain = ch;
          rec.element = def.atoms[a].second;
          rec.resId = r + 1 + (r >= 32 ? 2 : 0);
          rec.token = tokIdx; rec.resTok = tokIdx;
          rec.inAt = isInserted ? -1 : inAtomIdx;
          rec.crd = (!isInserted && (r % 3 == 0));
          rec.ownSrc = (r < 10) ? "motif" : ".";
          const double aAng = (double)a * 1.15;
          rec.x = (float)(caX + (a == 1 ? 0.0 : 1.4 * std::cos(aAng)));
          rec.y = (float)(caY + (a == 1 ? 0.0 : 1.4 * std::sin(aAng)));
          rec.z = (float)(caZ + (a == 1 ? 0.0 : 0.45 * ((double)a - 1.5)));
          if (a == 4 && r == 12 && recs.size() > 10) {
            rec.x = recs[recs.size() - 9].x + 0.7f;
            rec.y = recs[recs.size() - 9].y + 0.5f;
            rec.z = recs[recs.size() - 9].z + 0.2f;
          }
          if (a == 3 && r == 15) {  // exact boundary d == 1.5f against CA
            rec.x = (float)caX + 1.5f; rec.y = (float)caY; rec.z = (float)caZ;
          }
          recs.push_back(rec);

          const size_t w0 = in.inAtom.size();
          in.inAtom.resize(w0 + rfd4p::metrics::IN_ATOM_WORDS, 0);
          in.inAtom[w0 + 0] = inAtomIdx;
          in.inAtom[w0 + 1] = 1 | 4 | 8 | 16;
          in.inAtom[w0 + 2] = 6;
          in.inAtom[w0 + 4] = rec.resId;
          std::memcpy(&in.inAtom[w0 + 5], &rec.x, 4);
          std::memcpy(&in.inAtom[w0 + 6], &rec.y, 4);
          std::memcpy(&in.inAtom[w0 + 7], &rec.z, 4);
          packString(in.inAtom, w0 + 8, 1, rec.atomName);
          packString(in.inAtom, w0 + 9, 2, rec.resName);
          packString(in.inAtom, w0 + 11, 1, rec.element);
          packString(in.inAtom, w0 + 12, 1, rec.chain);
          packString(in.inAtom, w0 + 14, 4, ciid);
          packString(in.inAtom, w0 + 18, 4, ciid);
          in.inAtom[w0 + 22] = c + 1;
          in.inAtom[w0 + 23] = 1;
          ++inAtomIdx;
        }
        if (!isInserted) {
          for (const auto& [bi, bj, bt] : def.bonds) {
            in.inBonds.push_back(resAtomStart + bi);
            in.inBonds.push_back(resAtomStart + bj);
            in.inBonds.push_back(bt);
          }
        }
        ++tokIdx;
      }
    }
    const int ligStart = inAtomIdx;
    for (int l = 0; l < nLig; ++l) {
      packString(in.chainIid, (size_t)tokIdx * 4, 4, "L_1");
      packString(in.compType, (size_t)tokIdx * 8, 8, "NON-POLYMER");
      packString(in.seq, (size_t)tokIdx * 2, 2, "<M>");
      packString(in.resName, (size_t)tokIdx * 2, 2, "LIG");
      packString(in.pnUnit, (size_t)tokIdx * 4, 4, "L_1");
      in.tokMol[(size_t)tokIdx * 2 + 0] = 99;
      in.tokMol[(size_t)tokIdx * 2 + 1] = 2;
      rfd4p::AtomRecord rec;
      rec.atomName = "C" + std::to_string(l + 1);
      rec.resName = "LIG"; rec.chain = "L"; rec.element = (l % 4 == 0) ? "O" : "C";
      rec.resId = 1; rec.token = tokIdx; rec.resTok = tokIdx; rec.inAt = inAtomIdx; rec.atomized = true;
      rec.x = 2.0f + 1.1f * (float)std::cos(l * 0.5);
      rec.y = 1.1f * (float)std::sin(l * 0.5);
      rec.z = 0.6f * (float)(l % 4);
      recs.push_back(rec);
      const size_t w0 = in.inAtom.size();
      in.inAtom.resize(w0 + rfd4p::metrics::IN_ATOM_WORDS, 0);
      in.inAtom[w0 + 0] = inAtomIdx; in.inAtom[w0 + 1] = 1 | 16; in.inAtom[w0 + 4] = 1;
      std::memcpy(&in.inAtom[w0 + 5], &rec.x, 4);
      std::memcpy(&in.inAtom[w0 + 6], &rec.y, 4);
      std::memcpy(&in.inAtom[w0 + 7], &rec.z, 4);
      packString(in.inAtom, w0 + 8, 1, rec.atomName);
      packString(in.inAtom, w0 + 9, 2, "LIG");
      packString(in.inAtom, w0 + 11, 1, rec.element);
      packString(in.inAtom, w0 + 12, 1, "L");
      packString(in.inAtom, w0 + 14, 4, "L_1");
      packString(in.inAtom, w0 + 18, 4, "L_1");
      in.inAtom[w0 + 22] = 99; in.inAtom[w0 + 23] = 2;
      if (l > 0) {
        in.inBonds.push_back(ligStart + l - 1);
        in.inBonds.push_back(ligStart + l);
        in.inBonds.push_back(1);
      }
      ++inAtomIdx; ++tokIdx;
    }

    auto arr = rfd4p::metrics::designArray(recs, in);
    assert(!arr.bonds.empty());
    assertBitExactValues(rfd4p::metrics::clashMetrics(arr), refClashMetrics(arr), "clashMetrics:normal");
    ++checks;

    // Negative coordinates (packed signed half-shell delta path)
    auto arrNeg = arr;
    for (float& c : arrNeg.coord) c -= 500.0f;
    assertBitExactValues(rfd4p::metrics::clashMetrics(arrNeg), refClashMetrics(arrNeg), "clashMetrics:neg");
    ++checks;

    // Huge coordinates (> PACK_LIM * 1.5 -> int64 3-tuple fallback path)
    auto arrHuge = arr;
    for (float& c : arrHuge.coord) c += 3.0e6f;
    assertBitExactValues(rfd4p::metrics::clashMetrics(arrHuge), refClashMetrics(arrHuge), "clashMetrics:huge");
    ++checks;

    // Empty array
    rfd4p::metrics::Array emptyArr;
    assertBitExactValues(rfd4p::metrics::clashMetrics(emptyArr), refClashMetrics(emptyArr), "clashMetrics:empty");
    ++checks;

    // annotateSse: helices + sheets + non-standard AA + RNA "A" with CA atom
    const auto sse = rfd4p::metrics::annotateSse(arr);
    assert(!sse.empty());
    int nHelix = 0, nSheet = 0;
    for (char c : sse) { if (c == 'a') ++nHelix; if (c == 'b') ++nSheet; }
    assert(nHelix > 0 && nSheet > 0);
    auto arrRna = arr;
    arrRna.resName[0] = "MSE";
    arrRna.compType[0] = "L-PEPTIDE LINKING";
    arrRna.resName[arrRna.n - 1] = "A";
    arrRna.atomName[arrRna.n - 1] = "CA";
    arrRna.compType[arrRna.n - 1] = "L-PEPTIDE LINKING";
    const auto sseRna = rfd4p::metrics::annotateSse(arrRna);
    assert(sseRna.back() == 0);
    ++checks;

    // End-to-end designMetrics + JSON serialization
    const auto res = rfd4p::metrics::designMetrics(recs, in, rfd4p::Insertion{}, {"design"});
    const std::string js = rfd4p::metrics::toJson(res);
    assert(js.find("frac_atoms_clashing_1p5A") != std::string::npos);
    assert(js.find("helix_fraction") != std::string::npos);
    ++checks;
  }

  std::printf("symmetry_metrics_test: ok (%d checks)\n", checks);
  return 0;
}
