// `ValidateBatchInvariants` (rfproteina/transforms/invariants.py), at inference: the native twin
// of shared/rfd4p/pipeline/invariants.js, which has the notes. A violation is refused in
// upstream's words, every check it names listed; tools/check-rfd4p-invariants.py holds the
// verdicts to upstream's.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atoms.h"

namespace rfd4p {
namespace invariants {

using std::string;
using std::vector;

struct Violation { string check, message; long count; };

inline vector<int> residueStarts(const atoms::AtomArray& a);

template <class BatchT>
struct Context {
  atoms::AtomArray& a;
  const BatchT& b;
  int nTok;
  // Lazily populated caches.
  vector<int> resStartsCache;
  vector<int> tokStartsCache;
  std::array<uint8_t, 28> seqProbUniform{};
  bool hasResStarts = false;
  bool hasTokStarts = false;

  Context(atoms::AtomArray& a_, const BatchT& b_, int nTok_) : a(a_), b(b_), nTok(nTok_) {}

  const vector<int>& resStartsWithEnd() {
    if (!hasResStarts) {
      resStartsCache = residueStarts(a);
      resStartsCache.push_back((int)a.n());
      hasResStarts = true;
    }
    return resStartsCache;
  }
  const vector<int>& tokStarts() {
    if (!hasTokStarts) {
      tokStartsCache = atoms::tokenStarts(a);
      hasTokStarts = true;
    }
    return tokStartsCache;
  }
};

inline string fmt(const char* f, double v) {
  char buf[64];
  snprintf(buf, sizeof buf, f, v);
  return buf;
}

inline bool finite3(const double* v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }
inline bool anyFinite3(const double* v) { return std::isfinite(v[0]) || std::isfinite(v[1]) || std::isfinite(v[2]); }
inline bool allNaN3(const double* v) { return std::isnan(v[0]) && std::isnan(v[1]) && std::isnan(v[2]); }

inline const vector<int>* ints(const atoms::AtomArray& a, const char* k) {
  auto it = a.ann.ints.find(k);
  return it == a.ann.ints.end() || it->second.size() != a.n() ? nullptr : &it->second;
}
inline const vector<double>* floats3(const atoms::AtomArray& a, const char* k) {
  auto it = a.ann.floats.find(k);
  return it == a.ann.floats.end() || it->second.size() != a.n() * 3 ? nullptr : &it->second;
}
inline const vector<double>* floats1(const atoms::AtomArray& a, const string& k) {
  auto it = a.ann.floats.find(k);
  return it == a.ann.floats.end() || it->second.size() != a.n() ? nullptr : &it->second;
}
inline const string& chainOf(const atoms::AtomArray& a, size_t i) {
  return a.ids.chainIid.empty() ? a.site.chainId[i] : a.ids.chainIid[i];
}

/** atomworks' `get_residue_starts` (the transformation is "1" throughout here). */
inline vector<int> residueStarts(const atoms::AtomArray& a) {
  vector<int> out;
  for (size_t i = 0; i < a.n(); ++i) {
    if (i == 0 || a.site.chainId[i] != a.site.chainId[i - 1] || a.site.resId[i] != a.site.resId[i - 1] ||
        a.site.insCode[i] != a.site.insCode[i - 1]) {
      out.push_back((int)i);
    }
  }
  return out;
}

inline const char* const SEQ_PROB_TOKENS[28] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
    "PRO", "SER", "THR", "TRP", "TYR", "VAL", "A", "C", "G", "U", "DA", "DC", "DG", "DT"};

template <class B>
inline void moleculesOnSeparateChains(Context<B>& c, vector<Violation>& out) {
  std::map<std::string_view, std::set<int>> byChain;
  const size_t n = c.a.n();
  std::string_view lastChain;
  std::set<int>* lastSet = nullptr;
  int lastMol = 0;
  bool hasLast = false;
  for (size_t i = 0; i < n; ++i) {
    const std::string_view ch = chainOf(c.a, i);
    const int mol = c.a.ids.moleculeIid[i];
    if (hasLast && ch == lastChain) {
      if (mol != lastMol) { lastSet->insert(mol); lastMol = mol; }
      continue;
    }
    auto& s = byChain[ch];
    s.insert(mol);
    lastChain = ch;
    lastSet = &s;
    lastMol = mol;
    hasLast = true;
  }
  for (const auto& [chain, mols] : byChain) {
    if (mols.size() > 1) {
      out.push_back({"multiple_molecules_on_chain",
                     "Chain " + string(chain) + " contains " + std::to_string(mols.size()) + " different molecules", 1});
    }
  }
}

template <class B>
inline void standardAnnotationLevels(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  if (a.ann.ints.empty() && a.ann.strings.empty() && a.ann.floats.empty()) return;
  const bool hasInts = !a.ann.ints.empty();
  const bool hasStrs = !a.ann.strings.empty();
  const bool hasFlts = !a.ann.floats.empty();
  const vector<int>& residue = c.resStartsWithEnd();
  const vector<int>& token = c.tokStarts();
  struct LevelSpec { string name; bool isResidue; int seqProbCh; };
  static const vector<LevelSpec> levelled = [] {
    vector<LevelSpec> specs = {
        {"annotation_expsegmax_1_residue", true, -1},
        {"annotation_expsegmin_1_residue", true, -1},
        {"condition_c-terminus_1_residue", true, -1},
        {"condition_cath-label_1_residue", true, -1},
        {"condition_index-group_1_token", false, -1},
        {"condition_index_1_residue", true, -1},
        {"condition_n-terminus_1_residue", true, -1},
        {"condition_na-ss-state_1_residue", true, -1},
        {"condition_secondary-structure_1_residue", true, -1}};
    for (int ch = 0; ch < 28; ++ch)
      specs.push_back({string("condition_sequence-probability-") + SEQ_PROB_TOKENS[ch] + "_1_residue", true, ch});
    specs.push_back({"condition_sequence_1_residue", true, -1});
    return specs;
  }();
  const size_t n = a.n();
  for (const LevelSpec& sp : levelled) {
    const vector<int>& starts = sp.isResidue ? residue : token;
    const int* stPtr = starts.data();
    const size_t nSt = starts.size();
    long bad = 0;
    if (hasInts) {
      if (auto iit = a.ann.ints.find(sp.name); iit != a.ann.ints.end()) {
        const auto& v = iit->second;
        if (v.size() != n) continue;      // (an annotation of another length says nothing, as in ints() above)
        const int* vp = v.data();
        for (size_t s = 0; s + 1 < nSt; ++s) {
          const int s0 = stPtr[s], s1 = stPtr[s + 1], v0 = vp[s0];
          for (int i = s0 + 1; i < s1; ++i) {
            if (vp[i] != v0) { ++bad; break; }
          }
        }
        goto emit;
      }
    }
    if (hasStrs) {
      if (auto sit = a.ann.strings.find(sp.name); sit != a.ann.strings.end()) {
        const auto& v = sit->second;
        if (v.size() != n) continue;      // (an annotation of another length says nothing, as in ints() above)
        for (size_t s = 0; s + 1 < nSt; ++s) {
          const int s0 = stPtr[s], s1 = stPtr[s + 1];
          const string& v0 = v[s0];
          for (int i = s0 + 1; i < s1; ++i) {
            if (v[i] != v0) { ++bad; break; }
          }
        }
        goto emit;
      }
    }
    if (hasFlts && n > 0) {
      if (auto fit = a.ann.floats.find(sp.name); fit != a.ann.floats.end()) {
        const auto& v = fit->second;
        const size_t k = v.size() / n;
        const double* vp = v.data();
        if (k == 1) {
          bool anyInf = false;
          for (size_t s = 0; s + 1 < nSt; ++s) {
            const int s0 = stPtr[s], s1 = stPtr[s + 1];
            const double v0 = vp[s0];
            if (std::isinf(v0)) anyInf = true;
            if (std::isnan(v0)) {
              for (int i = s0 + 1; i < s1; ++i) {
                if (!std::isnan(vp[i])) { ++bad; break; }
              }
            } else {
              for (int i = s0 + 1; i < s1; ++i) {
                if (vp[i] != v0) { ++bad; break; }
              }
            }
          }
          // Only mark exact-uniform for sequenceProbabilities when no segment holds +-Inf
          // (because isClose(Inf, Inf) is false while Inf == Inf is true).
          if (sp.seqProbCh >= 0 && bad == 0 && !anyInf && v.size() == n) c.seqProbUniform[sp.seqProbCh] = 1;
        } else {
          for (size_t s = 0; s + 1 < nSt; ++s) {
            const int s0 = stPtr[s], s1 = stPtr[s + 1];
            const size_t base0 = (size_t)s0 * k;
            for (int i = s0 + 1; i < s1; ++i) {
              const size_t base = (size_t)i * k;
              bool ok = true;
              for (size_t d = 0; d < k; ++d) {
                const double x = vp[base + d], y = vp[base0 + d];
                if (!(x == y || (std::isnan(x) && std::isnan(y)))) { ok = false; break; }
              }
              if (!ok) { ++bad; break; }
            }
          }
        }
        goto emit;
      }
    }
    continue;
  emit:
    if (bad) {
      const char* level = sp.isResidue ? "residue" : "token";
      out.push_back({"standard_annotation_level_violated",
                     "'" + sp.name + "' (level=" + level + ") has inconsistent values in " + std::to_string(bad) + " segment(s)",
                     bad});
    }
  }
}

template <class B>
inline void globalTokenIdConsistent(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  const size_t n = a.n();
  if (n == 0) return;
  const auto& ch = a.site.chainId;
  const auto& rid = a.site.resId;
  const auto& rn = a.site.resName;
  const auto& ic = a.site.insCode;
  const uint8_t* atz = a.atomize.data();
  const int* tid = a.tokenId.data();
  long bad = 0;
  int next = 0;
  size_t s = 0;
  while (s < n) {
    size_t e = s + 1;
    while (e < n && ch[e] == ch[s] && rid[e] == rid[s] && rn[e] == rn[s] && ic[e] == ic[s]) ++e;
    if (atz[s]) {
      for (size_t i = s; i < e; ++i) bad += tid[i] != next++;
    } else {
      for (size_t i = s; i < e; ++i) bad += tid[i] != next;
      ++next;
    }
    s = e;
  }
  if (bad) {
    out.push_back({"global_token_id_inconsistent",
                   "'token_id' annotation is inconsistent with recomputed values in " + std::to_string(bad) + " atom(s)", bad});
  }
}

template <class B>
inline void centroidAllOrNothing(Context<B>& c, vector<Violation>& out) {
  const vector<double>* centroid = floats3(c.a, "condition_ChainCentroid_1_atom");
  if (!centroid) return;
  std::map<std::string_view, std::pair<bool, bool>> chains;   // some, all
  std::string_view lastChain;
  std::pair<bool, bool>* lastSa = nullptr;
  bool hasLast = false;
  const double* cp = centroid->data();
  for (size_t i = 0; i < c.a.n(); ++i) {
    const std::string_view ch = chainOf(c.a, i);
    std::pair<bool, bool>* sa;
    if (hasLast && ch == lastChain) {
      sa = lastSa;
    } else {
      sa = &chains.try_emplace(ch, false, true).first->second;
      lastChain = ch;
      lastSa = sa;
      hasLast = true;
    }
    const bool m = anyFinite3(cp + i * 3);
    sa->first = sa->first || m;
    sa->second = sa->second && m;
  }
  long conditioned = 0;
  vector<std::string_view> partial;
  for (const auto& [chain, sa] : chains) {
    if (!sa.first) continue;
    ++conditioned;
    if (!sa.second) partial.push_back(chain);
  }
  if (!partial.empty()) {
    string list;
    for (size_t k = 0; k < partial.size(); ++k) {
      list += (k ? ", '" : "'");
      list.append(partial[k].data(), partial[k].size());
      list.push_back('\'');
    }
    out.push_back({"centroid_conditioning_partial_chain",
                   "chain(s) [" + list + "] have a centroid on only some of their atoms; the centroid is a per-chain "
                   "value and must cover every atom of the chain", (long)partial.size()});
  }
  if (!chains.empty() && conditioned > 0 && conditioned < (long)chains.size()) {
    out.push_back({"centroid_conditioning_not_all_or_nothing",
                   std::to_string(conditioned) + "/" + std::to_string(chains.size()) +
                       " chain(s) have centroid conditioning; must be applied to all chains or none",
                   (long)chains.size()});
  }
}

template <class B>
inline void conditioningCoordsNotNan(Context<B>& c, vector<Violation>& out) {
  const vector<int>* groups = ints(c.a, "condition_CoordinateGroup_1_atom");
  const vector<double>* intcrd = floats3(c.a, "condition_InternalCoordinate_1_atom");
  const vector<double>* crd = floats3(c.a, "condition_coordinate_1_atom");
  auto internal = [&](size_t i) { return groups && (*groups)[i] != -1 && (*groups)[i] != 0; };
  long orphan = 0, badCrd = 0, badInt = 0;
  for (size_t i = 0; i < c.a.n(); ++i) {
    if (intcrd && anyFinite3(&(*intcrd)[i * 3]) && !internal(i)) ++orphan;
    if (crd && anyFinite3(&(*crd)[i * 3]) && !finite3(&(*crd)[i * 3])) ++badCrd;
    if (internal(i) && !(intcrd && finite3(&(*intcrd)[i * 3]))) ++badInt;
  }
  if (orphan) {
    out.push_back({"internal_coords_require_coord_group",
                   std::to_string(orphan) + " atom(s) have a C_INTCRD payload but no internal C_CRDGRP; coordinate "
                   "groups are the source of truth for internal-coordinate conditioning", orphan});
  }
  if (badCrd) {
    out.push_back({"conditioning_coord_not_finite",
                   std::to_string(badCrd) + " C_CRD-conditioned atom(s) have non-finite conditioning coordinates", badCrd});
  }
  if (badInt) {
    out.push_back({"conditioning_coord_not_finite",
                   std::to_string(badInt) + " C_INTCRD-conditioned atom(s) have non-finite conditioning coordinates", badInt});
  }
}

template <class B>
inline void expandableSegmentConditioning(Context<B>& c, vector<Violation>& out) {
  const vector<int>* segMin = ints(c.a, "annotation_expsegmin_1_residue");
  if (!segMin) return;
  bool anyExp = false;
  for (const int v : *segMin) anyExp = anyExp || v != -1;
  if (!anyExp) return;
  struct Cond { const char* name; int def; bool coord; };
  const Cond conds[] = {{"condition_coordinate_1_atom", 0, true}, {"condition_InternalCoordinate_1_atom", 0, true},
                        {"condition_index_1_residue", 1, false}, {"condition_CoordinateGroup_1_atom", -1, false},
                        {"condition_hotspot_1_atom", 0, false},  {"condition_rasa-binned_1_atom", 0, false},
                        {"condition_hbond_1_atom", 0, false},    {"condition_pistack_1_atom", 0, false},
                        {"condition_pication_1_atom", 0, false}, {"condition_saltbridge_1_atom", 0, false},
                        {"condition_hydrophobic_1_atom", 0, false}, {"condition_metal-coord_1_atom", 0, false}};
  vector<string> names;
  vector<uint8_t> seenTok((size_t)std::max(c.nTok, 0), 0);
  std::set<int> extraTok;
  long tokCount = 0;
  const int* segPtr = segMin->data();
  const int* tokPtr = c.a.tokenId.data();
  const size_t nAtoms = c.a.n();
  for (const Cond& cd : conds) {
    const vector<double>* f = cd.coord ? floats3(c.a, cd.name) : nullptr;
    const vector<int>* iv = cd.coord ? nullptr : ints(c.a, cd.name);
    if (!f && !iv) continue;
    const double* fp = f ? f->data() : nullptr;
    const int* ip = iv ? iv->data() : nullptr;
    bool any = false;
    for (size_t i = 0; i < nAtoms; ++i) {
      if (segPtr[i] == -1) continue;
      const bool nondefault = fp ? !allNaN3(fp + i * 3) : ip[i] != cd.def;
      if (nondefault) {
        any = true;
        const int tid = tokPtr[i];
        if (tid >= 0 && (size_t)tid < seenTok.size()) {
          if (!seenTok[(size_t)tid]) { seenTok[(size_t)tid] = 1; ++tokCount; }
        } else {
          extraTok.insert(tid);
        }
      }
    }
    if (any) names.push_back(cd.name);
  }
  tokCount += (long)extraTok.size();
  if (tokCount == 0) return;
  string list;
  for (size_t k = 0; k < names.size(); ++k) list += (k ? ", " : "") + names[k];
  out.push_back({"expandable_segment_atom37_conditioning",
                 std::to_string(tokCount) + " expandable-segment token(s) have atom37 conditioning that would be "
                 "discarded: " + list + ". Remove the conditioning or provide ordinary polymer residues.",
                 tokCount});
}

/** bonds.js `getPolymerizationAtomNamesForToken`, with no chain type. */
inline std::pair<string, string> polymerizationNames(const string& resName, int tokenType) {
  std::pair<string, string> p = cif::polymerizationAtoms(resName, -1);
  if (p.first.empty() && p.second.empty()) {
    if (tokenType == tables::TT_PROTEIN || tokenType == tables::TT_NCAA) p = {"C", "N"};
    else if (tokenType == tables::TT_RNA || tokenType == tables::TT_DNA) p = {"O3'", "P"};
  }
  return p;
}

template <class B>
inline void bondLengths(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  if (a.bonds.empty()) return;
  const vector<int>* segMin = ints(a, "annotation_expsegmin_1_residue");
  const double* const xs = a.site.x.data();
  const double* const ys = a.site.y.data();
  const double* const zs = a.site.z.data();
  const double* const occ = a.site.occupancy.data();
  const int* const segPtr = segMin ? segMin->data() : nullptr;
  auto resolved = [&](int i) {
    return std::isfinite(xs[i]) && std::isfinite(ys[i]) && std::isfinite(zs[i]) &&
           !(segPtr && segPtr[i] != -1) && occ[i] > 0;
  };
  auto tokenType = [&](int i) { return c.b.tokenType[a.tokenId[i]]; };
  auto inter = [&](const cif::Bond& bd) {
    return chainOf(a, bd.u) != chainOf(a, bd.v) || a.site.resId[bd.u] != a.site.resId[bd.v] ||
           a.site.insCode[bd.u] != a.site.insCode[bd.v];
  };
  // Fast filter: every bond with dx^2+dy^2+dz^2 <= 3.9 is strictly < 2.0 A (and finite), so skip
  // std::isfinite, polymerizationNames, and 3-arg std::hypot on normal bonds.
  std::map<std::pair<string, int>, std::pair<string, string>> kindAtoms;
  auto polyPair = [&](int k) -> const std::pair<string, string>& {
    const int rt = tokenType(k);
    auto key = std::make_pair(a.site.resName[k], rt);
    auto it = kindAtoms.find(key);
    if (it == kindAtoms.end())
      it = kindAtoms.emplace(std::move(key), polymerizationNames(a.site.resName[k], rt)).first;
    return it->second;
  };
  long count = 0;
  double worst = 0;
  string details;
  int shown = 0;
  for (const cif::Bond& bd : a.bonds) {
    const int i = bd.u, j = bd.v;
    if (!(occ[i] > 0) || !(occ[j] > 0)) continue;
    if (segPtr && (segPtr[i] != -1 || segPtr[j] != -1)) continue;
    const double dx = xs[i] - xs[j], dy = ys[i] - ys[j], dz = zs[i] - zs[j];
    const double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 <= 3.9) continue;
    if (!resolved(i) || !resolved(j)) continue;
    const double d = std::hypot(dx, dy, dz);
    if (!(d > 2.0)) continue;
    bool polymer = false;
    if (inter(bd)) {
      const auto& pi = polyPair(i);
      const auto& pj = polyPair(j);
      const bool outI = !pi.first.empty() && a.site.atomName[i] == pi.first;
      const bool inI = !pi.second.empty() && a.site.atomName[i] == pi.second;
      const bool outJ = !pj.first.empty() && a.site.atomName[j] == pj.first;
      const bool inJ = !pj.second.empty() && a.site.atomName[j] == pj.second;
      polymer = (outI && inJ) || (inI && outJ);
    }
    const double limit = polymer ? 2.0 : 4.0;
    if (!(d > limit)) continue;
    ++count;
    worst = std::max(worst, d);
    if (shown++ < 5) {
      auto label = [&](int k) {
        return chainOf(a, k) + ":" + a.site.resName[k] + std::to_string(a.site.resId[k]) + a.site.insCode[k] + ":" +
               a.site.atomName[k];
      };
      details += (shown > 1 ? "; " : "") + label(i) + " -- " + label(j) + " = " + fmt("%.2f", d) + " Å (limit " +
                 fmt("%.1f", limit) + " Å)";
    }
  }
  if (!count) return;
  out.push_back({"bond_length",
                 std::to_string(count) + " bond(s) exceed the polymerization limit of 2.0 Å or general limit of 4.0 Å; "
                 "maximum length is " + fmt("%.2f", worst) + " Å. First " + std::to_string(std::min<long>(count, 5)) +
                 ": " + details + ". Check source coordinates and residue numbering; preserve missing-residue gaps "
                 "instead of bonding across them.", count});
}

template <class B>
inline void unindexedCoordConditioning(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  const vector<int>* idx = ints(a, "condition_index_1_residue");
  if (!idx) return;
  const vector<double>* crd = floats3(a, "condition_coordinate_1_atom");
  const vector<double>* intcrd = floats3(a, "condition_InternalCoordinate_1_atom");
  const vector<int>& starts = c.resStartsWithEnd();
  vector<int> bad;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    bool unindexed = false, coord = false;
    for (int i = starts[r]; i < starts[r + 1]; ++i) {
      unindexed = unindexed || !(*idx)[i];
      coord = coord || (crd && anyFinite3(&(*crd)[i * 3])) || (intcrd && anyFinite3(&(*intcrd)[i * 3]));
    }
    if (unindexed && !coord) bad.push_back(starts[r]);
  }
  if (bad.empty()) return;
  string labels;
  for (size_t k = 0; k < bad.size() && k < 10; ++k) {
    labels += (k ? ", " : "") + a.site.chainId[bad[k]] + "/" + a.site.resName[bad[k]] + "/" + std::to_string(a.site.resId[bad[k]]);
  }
  out.push_back({"unindexed_must_be_coord_conditioned",
                 std::to_string(bad.size()) + " unindexed residue(s) have no coordinate conditioning on any atom: " +
                 labels + (bad.size() > 10 ? " ..." : "") + ". To pad an index group without conditioning it, leave a "
                 "res_id gap instead of including an unconditioned spacer residue.", (long)bad.size()});
}

template <class B>
inline void conditioning(Context<B>& c, vector<Violation>& out) {
  const int M = tables::TOKEN_TO_IDX.at("<M>");
  long atomizedNotSeq = 0, nonBb = 0;
  bool anyCandidate = false;
  for (int t = 0; t < c.nTok; ++t) {
    if (c.b.conditionSequence[t] != M) continue;
    if (c.b.tokenType[t] == tables::TT_ATOMIZED) ++atomizedNotSeq;
    if (!anyCandidate) {
      for (int s = 0; s < 37; ++s) {
        const size_t at = (size_t)t * 37 + s;
        if (!c.b.atom37Mask[at]) continue;
        if (std::isfinite(c.b.condCoord[at * 3]) || std::isfinite(c.b.condCoord[at * 3 + 1]) ||
            std::isfinite(c.b.condCoord[at * 3 + 2]) || (c.b.coordGroup[at] != -1 && c.b.coordGroup[at] != 0)) {
          anyCandidate = true;
          break;
        }
      }
    }
  }
  if (atomizedNotSeq) {
    out.push_back({"atomized_must_be_seq_conditioned",
                   std::to_string(atomizedNotSeq) + " atomized token(s) lack sequence conditioning", atomizedNotSeq});
  }
  if (!anyCandidate) return;
  vector<uint8_t> backbone((size_t)c.nTok * 37, 0);
  const vector<int> slots = atoms::buildAtom37Slots(c.a);
  for (size_t i = 0; i < c.a.n(); ++i) {
    if (slots[i] < 0) continue;
    backbone[(size_t)c.a.tokenId[i] * 37 + slots[i]] =
        (c.a.isProteinBackbone[i] || c.a.isRnaBackbone[i] || c.a.isDnaBackbone[i]) ? 1 : 0;
  }
  for (int t = 0; t < c.nTok; ++t) {
    if (c.b.conditionSequence[t] != M) continue;
    bool has = false;
    for (int s = 0; s < 37 && !has; ++s) {
      const size_t at = (size_t)t * 37 + s;
      if (!c.b.atom37Mask[at] || backbone[at]) continue;
      has = std::isfinite(c.b.condCoord[at * 3]) || std::isfinite(c.b.condCoord[at * 3 + 1]) ||
            std::isfinite(c.b.condCoord[at * 3 + 2]) || (c.b.coordGroup[at] != -1 && c.b.coordGroup[at] != 0);
    }
    if (has) ++nonBb;
  }
  if (nonBb) {
    out.push_back({"coord_conditioned_must_be_seq_conditioned",
                   std::to_string(nonBb) + " token(s) with non-backbone coordinate conditioning lack sequence conditioning",
                   nonBb});
  }
}

template <class B>
inline void atomizedIndexed(Context<B>& c, vector<Violation>& out) {
  long bad = 0;
  for (int t = 0; t < c.nTok; ++t) {
    if (c.b.tokenType[t] != tables::TT_ATOMIZED) continue;
    bool indexed = false;
    for (int s = 0; s < 37; ++s) indexed = indexed || c.b.conditionIndex[(size_t)t * 37 + s];
    if (!indexed) ++bad;
  }
  if (bad) out.push_back({"atomized_must_be_indexed", std::to_string(bad) + " atomized token(s) are unindexed", bad});
}

template <class B>
inline void indexGroupConnectivity(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  if (c.b.tokenBondPathLength.empty()) return;
  const vector<int>* groups = ints(a, "condition_index-group_1_token");
  const vector<int>* idx = ints(a, "condition_index_1_residue");
  const vector<int>* segMin = ints(a, "annotation_expsegmin_1_residue");
  const int* grpPtr = groups ? groups->data() : nullptr;
  const int* idxPtr = idx ? idx->data() : nullptr;
  const int* segPtr = segMin ? segMin->data() : nullptr;
  const bool hasAtomize = (a.atomize.size() == a.n());
  const uint8_t* atzPtr = hasAtomize ? a.atomize.data() : nullptr;
  auto group = [&](int i) { return grpPtr ? grpPtr[i] : 0; };
  auto indexed = [&](int i) { return (idxPtr ? idxPtr[i] != 0 : true) && !(atzPtr && atzPtr[i]); };
  std::map<std::pair<std::string_view, int>, std::pair<string, string>> linkCache;
  auto link = [&](int i) -> const std::pair<string, string>& {
    const int rt = c.b.tokenType[a.tokenId[i]];
    const std::string_view rn = a.site.resName[i];
    std::pair<std::string_view, int> key{rn, rt};
    auto it = linkCache.find(key);
    if (it == linkCache.end()) it = linkCache.emplace(key, polymerizationNames(a.site.resName[i], rt)).first;
    return it->second;
  };
  auto standsIn = [&](int i) { return segPtr && segPtr[i] != -1; };
  auto offending = [&](const cif::Bond& bd) {
    const int i = bd.u, j = bd.v;
    if (group(i) == group(j) || !indexed(i) || !indexed(j)) return false;
    const bool sI = standsIn(i), sJ = standsIn(j);
    const bool lI = sI || a.site.atomName[i] == link(i).first;
    const bool eI = sI || a.site.atomName[i] == link(i).second;
    if (!lI && !eI) return false;
    const bool lJ = sJ || a.site.atomName[j] == link(j).first;
    const bool eJ = sJ || a.site.atomName[j] == link(j).second;
    return (lI && eJ) || (eI && lJ);
  };
  if (grpPtr) {
    const size_t nBonds = a.bonds.size();
    for (size_t bi = 0; bi < nBonds; ++bi) {
      const cif::Bond& bd = a.bonds[bi];
      if (!offending(bd)) continue;
      long count = 1;
      for (size_t k = bi + 1; k < nBonds; ++k) count += offending(a.bonds[k]);
      out.push_back({"backbone_bond_index_group",
                     "Backbone-bonded " + a.site.chainId[bd.u] + std::to_string(a.site.resId[bd.u]) + "-" +
                         a.site.chainId[bd.v] + std::to_string(a.site.resId[bd.v]) + " have different index groups (" +
                         std::to_string(group(bd.u)) + ", " + std::to_string(group(bd.v)) +
                         "), hiding connectivity from the model. Use one index group for the continuous indexed scaffold.",
                     count});
      return;
    }
  }
  const vector<int>& starts = c.tokStarts();
  vector<std::pair<int, int>> pairs;
  // Flat grouped-sort over (group, mol, token) avoids per-(group, mol) std::map nodes and vector allocs.
  struct GMT { int grp, mol, tok; };
  vector<GMT> items;
  items.reserve((size_t)std::max(c.nTok, 0));
  const int* stPtr = starts.data();
  const int* molPtr = a.ids.moleculeIid.data();
  for (int t = 0; t < c.nTok; ++t) {
    const int s = stPtr[t];
    items.push_back({group(s), molPtr[s], t});
  }
  std::sort(items.begin(), items.end(), [](const GMT& x, const GMT& y) {
    if (x.grp != y.grp) return x.grp < y.grp;
    if (x.mol != y.mol) return x.mol < y.mol;
    return x.tok < y.tok;
  });
  const auto* mat = c.b.tokenBondPathLength.data();
  const size_t nTokS = (size_t)c.nTok;
  for (size_t lo = 0, hi = 0; lo < items.size(); lo = hi) {
    hi = lo + 1;
    while (hi < items.size() && items[hi].grp == items[lo].grp && items[hi].mol == items[lo].mol) ++hi;
    const size_t m = hi - lo;
    if (m < 2) continue;
    const int first = items[lo].tok, last = items[hi - 1].tok;
    if (last - first + 1 == (int)m) {
      for (int x = first; x < last; ++x) {
        const auto* row = mat + (size_t)x * nTokS;
        for (int y = x + 1; y <= last; ++y) {
          if (row[y] == 0) pairs.push_back({x, y});
        }
      }
    } else {
      for (size_t i = lo; i < hi; ++i) {
        const int x = items[i].tok;
        const auto* row = mat + (size_t)x * nTokS;
        for (size_t j = i + 1; j < hi; ++j) {
          const int y = items[j].tok;
          if (row[y] == 0) pairs.push_back({x, y});
        }
      }
    }
  }
  if (pairs.size() > 1) std::sort(pairs.begin(), pairs.end());
  if (pairs.empty()) return;
  string labels;
  for (size_t k = 0; k < pairs.size() && k < 10; ++k) {
    const int p = starts[pairs[k].first], q = starts[pairs[k].second];
    labels += (k ? ", " : "") + a.site.chainId[p] + "/" + std::to_string(a.site.resId[p]) + "-" + a.site.chainId[q] +
              "/" + std::to_string(a.site.resId[q]);
  }
  out.push_back({"index_group_molecule_must_be_connected",
                 std::to_string(pairs.size()) + " token pair(s) of one index group have no path between them in the "
                 "bond graph though they are one molecule: " + labels + (pairs.size() > 10 ? " ..." : ""),
                 (long)pairs.size()});
}

template <class B>
inline void coordinatesNotNan(Context<B>& c, vector<Violation>& out) {
  bool nan = false, inf = false;
  long nonzero = 0;
  for (int t = 0; t < c.nTok; ++t) {
    for (int s = 0; s < 37; ++s) {
      const size_t at = (size_t)t * 37 + s;
      const float* v = &c.b.coords[at * 3];
      if (!c.b.atom37Mask[at]) {
        if (v[0] != 0 || v[1] != 0 || v[2] != 0) ++nonzero;
        continue;
      }
      const bool conditioned = std::isfinite(c.b.condCoord[at * 3]) || std::isfinite(c.b.condCoord[at * 3 + 1]) ||
                               std::isfinite(c.b.condCoord[at * 3 + 2]) || (s == 1 && c.b.tokenType[t] == tables::TT_ATOMIZED);
      if (!conditioned) continue;
      for (int k = 0; k < 3; ++k) {
        nan = nan || std::isnan(v[k]);
        inf = inf || std::isinf(v[k]);
      }
    }
  }
  if (nan) out.push_back({"nan_in_valid_coords", "NaN found in atom coordinates", 1});
  if (inf) out.push_back({"inf_in_valid_coords", "Inf found in atom coordinates", 1});
  if (nonzero) {
    out.push_back({"nonzero_padding_coords", std::to_string(nonzero) + " invalid atom slot(s) have non-zero coordinates",
                   nonzero});
  }
}

template <class B>
inline void elementEncoding(Context<B>& c, vector<Violation>& out) {
  const int M = tables::TOKEN_TO_IDX.at("<M>");
  long leaked = 0, missing = 0;
  for (int t = 0; t < c.nTok; ++t) {
    for (int s = 0; s < 37; ++s) {
      const size_t at = (size_t)t * 37 + s;
      if (c.b.conditionSequence[t] == M) leaked += c.b.element[at] != -1;
      else if (c.b.atom37Mask[at] && c.b.element[at] < 0) ++missing;
    }
  }
  if (leaked) {
    out.push_back({"element_leakage",
                   std::to_string(leaked) + " atom slot(s) in non-seq-conditioned tokens expose element info", leaked});
  }
  if (missing) {
    out.push_back({"missing_element_in_seq_conditioned",
                   std::to_string(missing) + " valid atom(s) in seq-conditioned tokens lack element info", missing});
  }
}

template <class B>
inline void sequenceConditioning(Context<B>& c, vector<Violation>& out) {
  const int M = tables::TOKEN_TO_IDX.at("<M>"), A = tables::TOKEN_TO_IDX.at("<A>");
  const int nTypes = (int)tables::TOKEN_TO_IDX.size();
  bool range = false;
  long mismatch = 0, notA = 0;
  for (int t = 0; t < c.nTok; ++t) {
    if (c.b.residueType[t] < 0 || c.b.residueType[t] >= nTypes) range = true;
    if (c.b.conditionSequence[t] != M && c.b.residueType[t] != c.b.conditionSequence[t]) ++mismatch;
    if (c.b.tokenType[t] == tables::TT_ATOMIZED && c.b.conditionSequence[t] != A) ++notA;
  }
  if (range) out.push_back({"residue_type_out_of_range", "Ground-truth residue_type contains out-of-range indices", 1});
  if (mismatch) {
    out.push_back({"seq_conditioned_residue_type_mismatch",
                   std::to_string(mismatch) + " seq-conditioned token(s): condition_sequence != residue_type", mismatch});
  }
  if (notA) {
    out.push_back({"atomized_condition_sequence_not_A",
                   std::to_string(notA) + " atomized token(s) have condition_sequence != <A>", notA});
  }
}

inline bool isClose(double a, double b, bool equalNan = false) {
  if (std::isnan(a) || std::isnan(b)) return equalNan && std::isnan(a) && std::isnan(b);
  return std::fabs(a - b) <= 1e-8 + 1e-5 * std::fabs(b);
}

template <class B>
inline void sequenceProbabilities(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  const vector<int>& starts = c.resStartsWithEnd();
  const size_t R = starts.size() > 0 ? starts.size() - 1 : 0;
  static const std::array<string, 28> colNames = [] {
    std::array<string, 28> names;
    for (int ch = 0; ch < 28; ++ch) names[ch] = string("condition_sequence-probability-") + SEQ_PROB_TOKENS[ch] + "_1_residue";
    return names;
  }();
  std::array<const vector<double>*, 28> cols{};
  bool anyCol = false;
  if (!a.ann.floats.empty()) {
    for (int ch = 0; ch < 28; ++ch) {
      cols[ch] = floats1(a, colNames[ch]);
      if (cols[ch]) anyCol = true;
    }
  }
  auto sit = a.ann.strings.find("condition_sequence_1_residue");
  const vector<string>* cSeq = sit == a.ann.strings.end() ? nullptr : &sit->second;
  if (!anyCol && !cSeq) return;
  vector<uint8_t> seqConditioned(R, 0);
  bool anySeq = false;
  const int* stPtr = starts.data();
  if (cSeq) {
    for (size_t r = 0; r < R; ++r) {
      const uint8_t sc = (*cSeq)[stPtr[r]] != "<M>" ? 1 : 0;
      seqConditioned[r] = sc;
      anySeq = anySeq || (sc != 0);
    }
  }
  if (!anyCol && !anySeq) return;

  // Per-residue accumulators updated column-major (ch = 0..27), preserving exact ch-ascending FP summation order.
  static const std::unordered_map<std::string_view, int> tokIdx = [] {
    std::unordered_map<std::string_view, int> m;
    m.reserve(64);
    for (int ch = 0; ch < 28; ++ch) m.emplace(SEQ_PROB_TOKENS[ch], ch);
    return m;
  }();
  vector<uint8_t> compatMask(R, 0);  // bit0=aa, bit1=rna, bit2=dna
  vector<int8_t> targetCh(R, -1);
  for (size_t r = 0; r < R; ++r) {
    const string& res = a.site.resName[starts[r]];
    uint8_t cm = 0;
    if (res == "<M>") {
      cm = 7;
    } else if (res == "UNK") {
      cm = 1;
    } else if (res == "N") {
      cm = 2;
    } else if (res == "DN") {
      cm = 4;
    } else if (auto it = tokIdx.find(res); it != tokIdx.end()) {
      cm = it->second < 20 ? 1 : it->second < 24 ? 2 : 4;
    }
    compatMask[r] = cm;
    if (seqConditioned[r]) {
      auto it = tokIdx.find((*cSeq)[starts[r]]);
      if (it != tokIdx.end()) targetCh[r] = (int8_t)it->second;
    }
  }

  vector<double> mass(R, 0.0);
  vector<uint8_t> fully(R, 1);
  vector<uint8_t> all(R, 1);
  vector<uint8_t> conflict(R, 0);
  bool anySpec = false;
  long nonfinite = 0, outOfRange = 0, wrongType = 0;
  uint8_t missingBits = 0;
  for (int ch = 0; ch < 28; ++ch) {
    const vector<double>* values = cols[ch];
    const uint8_t chBit = ch < 20 ? 1 : ch < 24 ? 2 : 4;
    if (!values) {
      missingBits |= chBit;
      continue;
    }
    const double* const vp = values->data();
    const bool skipInner = c.seqProbUniform[ch] != 0;
    long badMask = 0, badValue = 0;
    for (size_t r = 0; r < R; ++r) {
      const int s0 = stPtr[r];
      const double v0 = vp[s0];
      const bool m0 = !std::isnan(v0);
      if (!skipInner) {
        const int s1 = stPtr[r + 1];
        bool mb = false, vb = std::isinf(v0);
        for (int i = s0 + 1; i < s1; ++i) {
          const double vi = vp[i];
          const bool m = !std::isnan(vi);
          mb = mb || m != m0;
          vb = vb || (m && !isClose(vi, v0, true));
        }
        badMask += mb;
        badValue += vb;
      }
      if (m0) {
        anySpec = true;
        const bool fin = std::isfinite(v0);
        if (!fin) ++nonfinite;
        else {
          if (v0 < 0 || v0 > 1) ++outOfRange;
          if (v0 > 0 && !(compatMask[r] & chBit)) ++wrongType;
          mass[r] += v0;
        }
        if (seqConditioned[r] && !conflict[r]) {
          if (!isClose(v0, targetCh[r] == ch ? 1.0 : 0.0)) conflict[r] = 1;
        }
      } else {
        all[r] = 0;
        if (compatMask[r] & chBit) fully[r] = 0;
      }
    }
    if (badMask) {
      const string tok = SEQ_PROB_TOKENS[ch];
      out.push_back({"sequence_probability_nonuniform_residue_mask",
                     "sequence-probability-" + tok + " has a nonuniform mask in " + std::to_string(badMask) + " residue(s)", badMask});
    }
    if (badValue) {
      const string tok = SEQ_PROB_TOKENS[ch];
      out.push_back({"sequence_probability_nonuniform_residue_value",
                     "sequence-probability-" + tok + " has nonuniform values in " + std::to_string(badValue) + " residue(s)", badValue});
    }
  }
  if (missingBits) {
    for (size_t r = 0; r < R; ++r) {
      all[r] = 0;
      if (compatMask[r] & missingBits) fully[r] = 0;
    }
  }
  if (!anySpec && !anySeq) return;
  long exceeds = 0, below = 0, incomplete = 0, conflicting = 0;
  for (size_t r = 0; r < R; ++r) {
    if (mass[r] > 1 + 1e-6) ++exceeds;
    const bool noncanonical = seqConditioned[r] && targetCh[r] < 0;
    if (compatMask[r] && fully[r] && !noncanonical && mass[r] < 1 - 1e-6) ++below;
    if (seqConditioned[r] && !all[r]) ++incomplete;
    conflicting += conflict[r];
  }
  auto push = [&](const char* check, long n, const string& msg) { if (n) out.push_back({check, msg, n}); };
  push("sequence_probability_nonfinite", nonfinite, std::to_string(nonfinite) + " specified sequence probability value(s) are not finite");
  push("sequence_probability_out_of_range", outOfRange, std::to_string(outOfRange) + " specified sequence probability value(s) fall outside [0, 1]");
  push("sequence_probability_wrong_token_type", wrongType, std::to_string(wrongType) +
       " positive sequence probability value(s) target identities from a different polymer type");
  push("sequence_probability_sum_exceeds_one", exceeds, "specified sequence probabilities sum above 1 on " + std::to_string(exceeds) + " residue(s)");
  push("sequence_probability_sum_below_one", below, "fully specified sequence probabilities sum below 1 on " + std::to_string(below) + " residue(s)");
  push("sequence_probability_incomplete_for_c_seq", incomplete, std::to_string(incomplete) +
       " C_SEQ-conditioned residue(s) do not have all canonical-polymer probabilities explicitly specified");
  push("sequence_probability_conflicts_with_c_seq", conflicting, std::to_string(conflicting) +
       " residue(s) have sequence probabilities that conflict with C_SEQ");
}

template <class B>
inline void centering(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  const vector<double>* crd = floats3(a, "condition_coordinate_1_atom");
  if (!crd || a.coordToBeNoisedX.size() != a.n()) return;
  double sum[3] = {0, 0, 0};
  long count = 0;
  for (size_t i = 0; i < a.n(); ++i) {
    if (!anyFinite3(&(*crd)[i * 3])) continue;
    sum[0] += a.coordToBeNoisedX[i];
    sum[1] += a.coordToBeNoisedY[i];
    sum[2] += a.coordToBeNoisedZ[i];
    ++count;
  }
  if (!count) return;
  const double norm = std::hypot(sum[0] / count, sum[1] / count, sum[2] / count);
  if (!(norm < 1e-3)) {
    out.push_back({"coordinates_not_centered", "Atom-array centroid norm " + fmt("%.2e", norm) + " (threshold 1e-3)", 1});
  }
  double fsum[3] = {0, 0, 0};
  long fn = 0;
  for (size_t at = 0; at < (size_t)c.nTok * 37; ++at) {
    if (!c.b.atom37Mask[at]) continue;
    if (!(std::isfinite(c.b.condCoord[at * 3]) || std::isfinite(c.b.condCoord[at * 3 + 1]) ||
          std::isfinite(c.b.condCoord[at * 3 + 2]))) {
      continue;
    }
    for (int k = 0; k < 3; ++k) fsum[k] += c.b.coords[at * 3 + k];
    ++fn;
  }
  if (fn) {
    const double fnorm = std::hypot(fsum[0] / fn, fsum[1] / fn, fsum[2] / fn);
    if (!(fnorm < 1e-3)) {
      out.push_back({"feats_coordinates_not_centered", "Feats centroid norm " + fmt("%.2e", fnorm) + " (threshold 1e-3)", 1});
    }
  }
}

template <class B>
inline void supportsLocalLatent(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  const vector<int>& starts = c.tokStarts();
  const vector<int>* idx = ints(a, "condition_index_1_residue");
  const vector<int>* segMin = ints(a, "annotation_expsegmin_1_residue");
  long missingRef = 0, invalid = 0, missing = 0;
  const size_t nT = starts.size() > 0 ? std::min(starts.size() - 1, (size_t)std::max(c.nTok, 0)) : 0;
  for (size_t t = 0; t < nT; ++t) {
    const int s = starts[t];
    bool inContext = false;
    for (int i = s; i < starts[t + 1]; ++i) inContext = inContext || (idx && !(*idx)[i]);
    const bool atomizedTok = a.atomize.size() == a.n() && a.atomize[s];
    const bool expected = atoms::localLatentResidues().count(a.site.resName[s]) && !atomizedTok && !inContext;
    const bool has = c.b.supportsLocalLatent[t] != 0;
    if (has && !c.b.atom37Mask[t * 37 + 1] && !(segMin && (*segMin)[s] != -1)) ++missingRef;
    if (has && !expected) ++invalid;
    if (!has && expected) ++missing;
  }
  if (missingRef) {
    out.push_back({"local_latent_reference_atom_missing",
                   std::to_string(missingRef) + " local-latent token(s) lack their atom37 slot-1 reference atom", missingRef});
  }
  if (invalid) {
    out.push_back({"supports_local_latent_ineligible",
                   std::to_string(invalid) + " token(s) have supports_local_latent=True but are not eligible", invalid});
  }
  if (missing) {
    out.push_back({"supports_local_latent_missing",
                   std::to_string(missing) + " eligible token(s) have supports_local_latent=False", missing});
  }
}

template <class B>
inline void noOxtOnLocalLatent(Context<B>& c, vector<Violation>& out) {
  const atoms::AtomArray& a = c.a;
  const size_t n = a.n();
  vector<size_t> oxtCandidates;
  const bool hasAtomize = a.atomize.size() == n;
  for (size_t i = 0; i < n; ++i) {
    if (a.site.atomName[i] != "OXT" || (hasAtomize && a.atomize[i])) continue;
    if (!c.b.supportsLocalLatent[a.tokenId[i]]) continue;
    const int ct = a.site.chainType[i];
    if (ct == tables::CT_POLYPEPTIDE_D || ct == tables::CT_POLYPEPTIDE_L || ct == tables::CT_CYCLIC_PSEUDO_PEPTIDE)
      oxtCandidates.push_back(i);
  }
  if (oxtCandidates.empty()) return;
  std::map<std::string_view, int> residues;
  const vector<int>& rStarts = c.resStartsWithEnd();
  for (size_t r = 0; r + 1 < rStarts.size(); ++r) ++residues[chainOf(a, (size_t)rStarts[r])];
  long bad = 0;
  for (const size_t i : oxtCandidates) {
    if (residues[chainOf(a, i)] > 1) ++bad;
  }
  if (bad) {
    out.push_back({"oxt_on_local_latent_token",
                   std::to_string(bad) + " OXT atom(s) found on supports_local_latent non-atomized token(s)", bad});
  }
}

/** `ValidateBatchInvariants(on_violation="raise")`: refused in upstream's words. */
template <class B>
inline void assertBatchInvariants(atoms::AtomArray& a, const B& b) {
  Context<B> c{a, b, b.n};
  vector<Violation> v;
  moleculesOnSeparateChains(c, v);
  standardAnnotationLevels(c, v);
  globalTokenIdConsistent(c, v);
  centroidAllOrNothing(c, v);
  conditioningCoordsNotNan(c, v);
  expandableSegmentConditioning(c, v);
  bondLengths(c, v);
  unindexedCoordConditioning(c, v);
  conditioning(c, v);
  atomizedIndexed(c, v);
  indexGroupConnectivity(c, v);
  coordinatesNotNan(c, v);
  elementEncoding(c, v);
  sequenceConditioning(c, v);
  sequenceProbabilities(c, v);
  centering(c, v);
  supportsLocalLatent(c, v);
  noOxtOnLocalLatent(c, v);
  if (v.empty()) return;
  fprintf(stderr, "Batch invariant violation(s) for example 'design':\n");
  for (const Violation& x : v) fprintf(stderr, "  [%s] %s\n", x.check.c_str(), x.message.c_str());
  exit(1);
}

}  // namespace invariants
}  // namespace rfd4p
