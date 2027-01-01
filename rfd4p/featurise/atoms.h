// The atom array the pipeline MUTATES, as one object.
//
// 🔴 `cif.h` HANDS BACK FOUR PIECES AND A PIPELINE NEEDS ONE. Reading an mmCIF naturally produces
// a column set, an id set, an annotation map and a stereochemistry record; every stage of
// `transforms.js` then changes several of them TOGETHER - `realizeExpandableSegments` inserts
// atoms, which moves every column, every annotation and every bond index at once. Four parallel
// objects is four places to forget one.
//
// This is the container the rest of the structure path is written against. It owns what
// `parseCifToAtomArray` produces and adds the columns the transforms attach.
#pragma once
#include "chirality.h"
#include "cif.h"
#include "bcif.h"
#include "fresh.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>

namespace rfd4p {
namespace atoms {

using std::string;
using std::vector;

/**
 * The PIPELINE's random source (`createSeededRng`, mulberry32) - not the sampler's xorshift128+.
 * Both are seeded from the job's seed and neither consumes the other's stream.
 */
struct PipelineRng {
  uint32_t a;
  explicit PipelineRng(uint32_t seed) : a(seed) {}
  double nextFloat() {
    a = a + 0x6d2b79f5u;
    uint32_t t = (a ^ (a >> 15)) * (1u | a);
    t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
    return (double)((t ^ (t >> 14))) / 4294967296.0;
  }
  int nextInt(int lo, int hiExclusive) {
    return lo + (int)std::floor(nextFloat() * (hiExclusive - lo));
  }
  /** Fisher-Yates, from the top down - `convertToProteinaBatch` permutes the chains and then
   *  the molecules, and at one element the loop draws NOTHING, which is why a one-chain job is
   *  seed-independent past its segment lengths. */
  vector<int> permutation(int n) {
    vector<int> p(n);
    for (int i = 0; i < n; ++i) p[i] = i;
    for (int i = n - 1; i > 0; --i) {
      const int j = (int)std::floor(nextFloat() * (i + 1));
      std::swap(p[i], p[j]);
    }
    return p;
  }
  /**
   * A uniformly random rotation: nine Box-Muller normals, then Gram-Schmidt.
   *
   * 🔴 EIGHTEEN DRAWS, ROW BY ROW, AND THE ORDER IS THE CONTRACT. Each of the nine entries takes
   * `u1` then `u2` in that order, and `u1` is floored at 1e-12 BEFORE the log - so a port that
   * draws both up front, or fills column-major, produces a perfectly valid rotation from a
   * different point in the stream and every later draw in the pipeline moves with it.
   */
  void randomSO3(double R[3][3]) {
    double m[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const double u1 = std::max(1e-12, nextFloat());
        const double u2 = nextFloat();
        m[i][j] = std::sqrt(-2.0 * lf::jsmath::log(u1)) * lf::jsmath::cos(2.0 * M_PI * u2);
      }
    }
    double n0 = lf::jsmath::hypot(m[0][0], m[0][1], m[0][2]);
    if (n0 == 0.0) n0 = 1.0;
    for (int k = 0; k < 3; ++k) R[0][k] = m[0][k] / n0;
    const double d10 = m[1][0] * R[0][0] + m[1][1] * R[0][1] + m[1][2] * R[0][2];
    double v1[3];
    for (int k = 0; k < 3; ++k) v1[k] = m[1][k] - d10 * R[0][k];
    double n1 = lf::jsmath::hypot(v1[0], v1[1], v1[2]);
    if (n1 == 0.0) n1 = 1.0;
    for (int k = 0; k < 3; ++k) R[1][k] = v1[k] / n1;
    R[2][0] = R[0][1] * R[1][2] - R[0][2] * R[1][1];
    R[2][1] = R[0][2] * R[1][0] - R[0][0] * R[1][2];
    R[2][2] = R[0][0] * R[1][1] - R[0][1] * R[1][0];
  }
};

struct AtomArray {
  cif::AtomSite site;
  cif::Ids ids;
  cif::Annotations ann;
  vector<cif::Bond> bonds;
  chirality::Stereo stereo;

  // `ensureChemicalFlags`: seventeen booleans a column each, all derived from the residue name,
  // the atom name and the chain type.
  vector<uint8_t> isProtein, isRna, isDna, isNucleicAcid;
  vector<uint8_t> isProteinBackbone, isRnaBackbone, isDnaBackbone, isNucleicAcidBackbone;
  vector<uint8_t> isStandardAa, isStandardOrUnknownAa, isStandardUnknownOrMaskedAa;
  vector<uint8_t> isStandardRna, isStandardOrUnknownRna, isStandardUnknownOrMaskedRna;
  vector<uint8_t> isStandardDna, isStandardOrUnknownDna, isStandardUnknownOrMaskedDna;

  // Added by the later stages.
  vector<uint8_t> atomize, isCovalentModification, isUnindexedSource, supportsLocalLatent;
  vector<int> atomId, tokenId, withinChainSourceResIdx, insertionSourceIdx;
  vector<double> coordToBeNoisedX, coordToBeNoisedY, coordToBeNoisedZ;

  size_t n() const { return site.n; }
};

/**
 * Every per-atom column, handed to `visit` one at a time.
 *
 * 🔴 ONE LIST, BECAUSE SLICING AND CONCATENATING MUST NOT FORGET A COLUMN. The reference gets
 * this for free - it walks the object's own keys and takes every array whose length is the atom
 * count - and a C++ struct cannot. A column added to `AtomArray` and not added here is a column
 * that silently keeps its OLD values through an insertion, which is a wrong answer in a field
 * nothing else checks. `site.selected` is deliberately absent: it indexes the FILE's rows, not
 * the atoms, and must not be resliced with them.
 */
template <class F>
inline void forEachColumn(AtomArray& a, F visit) {
  for (vector<string>* v : {&a.site.element, &a.site.atomName, &a.site.resName, &a.site.chainId,
                            &a.site.insCode, &a.site.labelAltId, &a.site.chemCompType,
                            &a.ids.pnUnitId, &a.ids.chainIid, &a.ids.pnUnitIid}) {
    visit(*v);
  }
  for (vector<int>* v : {&a.site.labelEntityId, &a.site.resId, &a.site.authSeqId, &a.site.atomId,
                         &a.site.charge, &a.site.atomicNumber, &a.site.chainType,
                         &a.ids.moleculeId, &a.ids.chainEntity, &a.ids.pnUnitEntity,
                         &a.ids.moleculeEntity, &a.ids.moleculeIid, &a.stereo.chiralType,
                         &a.atomId, &a.tokenId, &a.withinChainSourceResIdx, &a.insertionSourceIdx}) {
    visit(*v);
  }
  for (vector<double>* v : {&a.site.x, &a.site.y, &a.site.z, &a.site.bFactor, &a.site.occupancy, &a.coordToBeNoisedX, &a.coordToBeNoisedY, &a.coordToBeNoisedZ}) {
    visit(*v);
  }
  for (vector<uint8_t>* v : {&a.site.hetero, &a.site.isPolymer, &a.site.isAromatic,
                             &a.site.isLeavingAtom, &a.stereo.stereogenicBondAtoms,
                             &a.isProtein, &a.isRna, &a.isDna, &a.isNucleicAcid,
                             &a.isProteinBackbone, &a.isRnaBackbone, &a.isDnaBackbone,
                             &a.isNucleicAcidBackbone, &a.isStandardAa, &a.isStandardOrUnknownAa,
                             &a.isStandardUnknownOrMaskedAa, &a.isStandardRna,
                             &a.isStandardOrUnknownRna, &a.isStandardUnknownOrMaskedRna,
                             &a.isStandardDna, &a.isStandardOrUnknownDna,
                             &a.isStandardUnknownOrMaskedDna, &a.atomize,
                             &a.isCovalentModification, &a.isUnindexedSource, &a.supportsLocalLatent}) {
    visit(*v);
  }
}

/**
 * `sliceAtoms`: the given atoms, in the given order, with the bonds that survive RE-INDEXED.
 *
 * 🔴 A BOND SURVIVES ONLY IF BOTH ENDS DO, and comes back with `min, max` rather than its
 * original direction - which is the reference's, and which the bond list's consumers rely on.
 */
template <class F>
inline void forEachColumnPair(AtomArray& dst, const AtomArray& src, F visit) {
  visit(dst.site.element, src.site.element);
  visit(dst.site.atomName, src.site.atomName);
  visit(dst.site.resName, src.site.resName);
  visit(dst.site.chainId, src.site.chainId);
  visit(dst.site.insCode, src.site.insCode);
  visit(dst.site.labelAltId, src.site.labelAltId);
  visit(dst.site.chemCompType, src.site.chemCompType);
  visit(dst.ids.pnUnitId, src.ids.pnUnitId);
  visit(dst.ids.chainIid, src.ids.chainIid);
  visit(dst.ids.pnUnitIid, src.ids.pnUnitIid);

  visit(dst.site.labelEntityId, src.site.labelEntityId);
  visit(dst.site.resId, src.site.resId);
  visit(dst.site.authSeqId, src.site.authSeqId);
  visit(dst.site.atomId, src.site.atomId);
  visit(dst.site.charge, src.site.charge);
  visit(dst.site.atomicNumber, src.site.atomicNumber);
  visit(dst.site.chainType, src.site.chainType);
  visit(dst.ids.moleculeId, src.ids.moleculeId);
  visit(dst.ids.chainEntity, src.ids.chainEntity);
  visit(dst.ids.pnUnitEntity, src.ids.pnUnitEntity);
  visit(dst.ids.moleculeEntity, src.ids.moleculeEntity);
  visit(dst.ids.moleculeIid, src.ids.moleculeIid);
  visit(dst.stereo.chiralType, src.stereo.chiralType);
  visit(dst.atomId, src.atomId);
  visit(dst.tokenId, src.tokenId);
  visit(dst.withinChainSourceResIdx, src.withinChainSourceResIdx);
  visit(dst.insertionSourceIdx, src.insertionSourceIdx);

  visit(dst.site.x, src.site.x);
  visit(dst.site.y, src.site.y);
  visit(dst.site.z, src.site.z);
  visit(dst.site.bFactor, src.site.bFactor);
  visit(dst.site.occupancy, src.site.occupancy);
  visit(dst.coordToBeNoisedX, src.coordToBeNoisedX);
  visit(dst.coordToBeNoisedY, src.coordToBeNoisedY);
  visit(dst.coordToBeNoisedZ, src.coordToBeNoisedZ);

  visit(dst.site.hetero, src.site.hetero);
  visit(dst.site.isPolymer, src.site.isPolymer);
  visit(dst.site.isAromatic, src.site.isAromatic);
  visit(dst.site.isLeavingAtom, src.site.isLeavingAtom);
  visit(dst.stereo.stereogenicBondAtoms, src.stereo.stereogenicBondAtoms);
  visit(dst.isProtein, src.isProtein);
  visit(dst.isRna, src.isRna);
  visit(dst.isDna, src.isDna);
  visit(dst.isNucleicAcid, src.isNucleicAcid);
  visit(dst.isProteinBackbone, src.isProteinBackbone);
  visit(dst.isRnaBackbone, src.isRnaBackbone);
  visit(dst.isDnaBackbone, src.isDnaBackbone);
  visit(dst.isNucleicAcidBackbone, src.isNucleicAcidBackbone);
  visit(dst.isStandardAa, src.isStandardAa);
  visit(dst.isStandardOrUnknownAa, src.isStandardOrUnknownAa);
  visit(dst.isStandardUnknownOrMaskedAa, src.isStandardUnknownOrMaskedAa);
  visit(dst.isStandardRna, src.isStandardRna);
  visit(dst.isStandardOrUnknownRna, src.isStandardOrUnknownRna);
  visit(dst.isStandardUnknownOrMaskedRna, src.isStandardUnknownOrMaskedRna);
  visit(dst.isStandardDna, src.isStandardDna);
  visit(dst.isStandardOrUnknownDna, src.isStandardOrUnknownDna);
  visit(dst.isStandardUnknownOrMaskedDna, src.isStandardUnknownOrMaskedDna);
  visit(dst.atomize, src.atomize);
  visit(dst.isCovalentModification, src.isCovalentModification);
  visit(dst.isUnindexedSource, src.isUnindexedSource);
  visit(dst.supportsLocalLatent, src.supportsLocalLatent);
}

inline AtomArray slice(const AtomArray& a, const vector<int>& indices) {
  const size_t nOrig = a.n();
  const size_t nOut = indices.size();
  for (size_t i = 0; i < nOut; ++i) {
    const int idx = indices[i];
    if (idx < 0 || (size_t)idx >= nOrig)
      throw std::out_of_range("slice: atom index out of range");
  }
  AtomArray out;
  out.site.noBFactorColumn = a.site.noBFactorColumn;
  out.site.extra = a.site.extra;
  const int* idxPtr = indices.data();
  auto take = [&](auto& dst, const auto& src) {
    if (src.size() != nOrig) return;
    using Elem = std::decay_t<decltype(src[0])>;
    if constexpr (std::is_trivially_copyable_v<Elem>) {
      dst.resize(nOut);
      Elem* dp = dst.data();
      const Elem* sp = src.data();
      for (size_t i = 0; i < nOut; ++i) dp[i] = sp[idxPtr[i]];
    } else {
      dst.reserve(nOut);
      for (size_t i = 0; i < nOut; ++i) dst.push_back(src[idxPtr[i]]);
    }
  };
  forEachColumnPair(out, a, take);
  out.site.n = nOut;
  for (const auto& [name, v] : a.ann.ints) {
    if (v.size() != nOrig) continue;
    take(out.ann.ints[name], v);
  }
  for (const auto& [name, v] : a.ann.strings) {
    if (v.size() != nOrig) continue;
    take(out.ann.strings[name], v);
  }
  for (const auto& [name, v] : a.ann.floats) {
    // A three-wide annotation is `n * 3` long, so it is resliced a ROW at a time.
    if (v.size() == nOrig) { take(out.ann.floats[name], v); continue; }
    if (v.size() != nOrig * 3) continue;
    auto& dst = out.ann.floats[name];
    dst.resize(nOut * 3);
    double* dp = dst.data();
    const double* sp = v.data();
    for (size_t i = 0; i < nOut; ++i) {
      const double* row = sp + (size_t)idxPtr[i] * 3;
      dp[i * 3] = row[0];
      dp[i * 3 + 1] = row[1];
      dp[i * 3 + 2] = row[2];
    }
  }
  vector<int> oldToNew(nOrig, -1);
  for (size_t i = 0; i < nOut; ++i) {
    const int idx = indices[i];
    if (idx >= 0 && (size_t)idx < nOrig) oldToNew[idx] = (int)i;
  }
  out.bonds.reserve(a.bonds.size());
  for (const cif::Bond& b : a.bonds) {
    if (b.u < 0 || (size_t)b.u >= nOrig || b.v < 0 || (size_t)b.v >= nOrig) continue;
    const int nu = oldToNew[b.u], nv = oldToNew[b.v];
    if (nu < 0 || nv < 0) continue;
    out.bonds.push_back({std::min(nu, nv), std::max(nu, nv), b.type});
  }
  return out;
}

inline AtomArray slice(const AtomArray& a, int from, int to) {
  AtomArray out;
  out.site.noBFactorColumn = a.site.noBFactorColumn;
  out.site.extra = a.site.extra;
  const size_t nOrig = a.n();
  const int lo = std::min((int)nOrig, std::max(0, from));
  const int hi = std::min((int)nOrig, std::max(lo, to));
  const size_t nOut = (size_t)(hi - lo);
  auto takeRange = [&](auto& dst, const auto& src) {
    if (src.size() != nOrig) return;
    dst.assign(src.begin() + lo, src.begin() + hi);
  };
  forEachColumnPair(out, a, takeRange);
  out.site.n = nOut;
  for (const auto& [name, v] : a.ann.ints) if (v.size() == nOrig) takeRange(out.ann.ints[name], v);
  for (const auto& [name, v] : a.ann.strings) if (v.size() == nOrig) takeRange(out.ann.strings[name], v);
  for (const auto& [name, v] : a.ann.floats) {
    if (v.size() == nOrig) { takeRange(out.ann.floats[name], v); continue; }
    if (v.size() != nOrig * 3) continue;
    out.ann.floats[name].assign(v.begin() + (size_t)lo * 3, v.begin() + (size_t)hi * 3);
  }
  out.bonds.reserve(a.bonds.size());
  for (const cif::Bond& b : a.bonds) {
    if (b.u < lo || b.u >= hi || b.v < lo || b.v >= hi) continue;
    const int nu = b.u - lo, nv = b.v - lo;
    out.bonds.push_back({std::min(nu, nv), std::max(nu, nv), b.type});
  }
  return out;
}

/**
 * `concatAtoms`: the arrays end to end, with each one's bonds shifted by the atoms before it.
 *
 * 🔴 AN ANNOTATION MISSING FROM ONE PART TAKES ITS DEFAULT THERE, not zero and not the previous
 * part's values - which is what makes an inserted stub carry `<M>` for its sequence condition and
 * -1 for its expandable-segment bounds rather than inheriting whatever it was spliced next to.
 */
inline AtomArray concat(const vector<AtomArray>& parts) {
  if (parts.empty()) return {};
  size_t total = 0, totalBonds = 0;
  for (const AtomArray& p : parts) {
    if (p.n() > (size_t)INT32_MAX - total)
      throw std::runtime_error("concat: total atom count exceeds INT32_MAX");
    total += p.n();
    totalBonds += p.bonds.size();
  }

  AtomArray out;
  out.site.extra = parts[0].site.extra;
  out.site.n = total;
  for (const AtomArray& p : parts) out.site.noBFactorColumn |= p.site.noBFactorColumn;

  auto fallback = [](const string& name) -> std::pair<double, string> {
    if (name == "_expseg_uid") return {-1, ""};
    if (name == "condition_cath-label_1_residue") return {-1, "x.x.x.x"};   // (the table has no text for it)
    auto it = tables::ANNOTATIONS_1BODY.find(name);
    if (it != tables::ANNOTATIONS_1BODY.end()) return {it->second.fallback, it->second.text};
    if (name.rfind("condition_sequence-probability-", 0) == 0) return {NAN, ""};
    return {0, ""};
  };
  // Every key any part has, so a column one part lacks is filled with its default there.
  std::set<string> intKeys, strKeys, floatKeys;
  std::map<string, int> floatCols;
  for (const AtomArray& p : parts) {
    for (const auto& [k, v] : p.ann.ints) intKeys.insert(k);
    for (const auto& [k, v] : p.ann.strings) strKeys.insert(k);
    for (const auto& [k, v] : p.ann.floats) {
      floatKeys.insert(k);
      if (p.n() && v.size() == p.n() * 3) floatCols[k] = 3;
      else if (!floatCols.count(k)) {
        auto spec = tables::ANNOTATIONS_1BODY.find(k);
        floatCols[k] = spec != tables::ANNOTATIONS_1BODY.end() && spec->second.cols > 1 ? spec->second.cols : 1;
      }
    }
  }
  for (const string& k : intKeys) {
    vector<int>& dst = out.ann.ints[k];
    dst.reserve(total);
    const int fb = (int)fallback(k).first;
    for (const AtomArray& p : parts) {
      auto it = p.ann.ints.find(k);
      if (it == p.ann.ints.end() || it->second.empty()) dst.insert(dst.end(), p.n(), fb);
      else if (it->second.size() != p.n())
        throw std::runtime_error("concat: int annotation '" + k + "' size mismatch");
      else dst.insert(dst.end(), it->second.begin(), it->second.begin() + p.n());
    }
  }
  for (const string& k : strKeys) {
    vector<string>& dst = out.ann.strings[k];
    dst.reserve(total);
    const string fb = fallback(k).second;
    for (const AtomArray& p : parts) {
      auto it = p.ann.strings.find(k);
      if (it == p.ann.strings.end() || it->second.empty()) dst.insert(dst.end(), p.n(), fb);
      else if (it->second.size() != p.n())
        throw std::runtime_error("concat: string annotation '" + k + "' size mismatch");
      else dst.insert(dst.end(), it->second.begin(), it->second.begin() + p.n());
    }
  }
  for (const string& k : floatKeys) {
    const int cols = floatCols[k];
    vector<double>& dst = out.ann.floats[k];
    dst.reserve(total * (size_t)cols);
    const double fb = fallback(k).first;
    for (const AtomArray& p : parts) {
      auto it = p.ann.floats.find(k);
      const size_t cnt = p.n() * (size_t)cols;
      if (it == p.ann.floats.end() || it->second.empty()) dst.insert(dst.end(), cnt, fb);
      else if (it->second.size() != cnt)
        throw std::runtime_error("concat: float annotation '" + k + "' width/size mismatch");
      else dst.insert(dst.end(), it->second.begin(), it->second.begin() + cnt);
    }
  }

  std::vector<uint8_t> colPresent;
  colPresent.reserve(64);
  forEachColumnPair(out, parts[0], [&](auto&, const auto&) { colPresent.push_back(0); });
  for (const AtomArray& p : parts) {
    size_t colIdx = 0;
    const size_t pn = p.n();
    forEachColumnPair(out, p, [&](auto&, const auto& src) {
      if (!src.empty()) {
        if (src.size() != pn)
          throw std::runtime_error("concat: per-atom column size mismatch");
        colPresent[colIdx] = 1;
      }
      ++colIdx;
    });
  }
  {
    size_t colIdx = 0;
    forEachColumnPair(out, parts[0], [&](auto& dst, const auto&) {
      if (colPresent[colIdx]) dst.reserve(total);
      ++colIdx;
    });
  }
  for (const AtomArray& p : parts) {
    size_t colIdx = 0;
    const size_t pn = p.n();
    forEachColumnPair(out, p, [&](auto& dst, const auto& src) {
      if (colPresent[colIdx]) {
        if (!src.empty()) {
          dst.insert(dst.end(), src.begin(), src.end());
        } else if (pn > 0) {
          using Elem = std::decay_t<decltype(dst[0])>;
          if constexpr (std::is_same_v<Elem, int>) {
            const int fillVal = (&dst == &out.insertionSourceIdx) ? -1 : 0;
            dst.insert(dst.end(), pn, fillVal);
          } else {
            dst.insert(dst.end(), pn, Elem{});
          }
        }
      }
      ++colIdx;
    });
  }

  out.bonds.reserve(totalBonds);
  int offset = 0;
  for (const AtomArray& p : parts) {
    const size_t pn = p.n();
    for (const cif::Bond& b : p.bonds) {
      if (b.u < 0 || (size_t)b.u >= pn || b.v < 0 || (size_t)b.v >= pn)
        throw std::out_of_range("concat: bond endpoint out of range");
      out.bonds.push_back({b.u + offset, b.v + offset, b.type});
    }
    offset += (int)pn;
  }
  return out;
}

/** Everything `parseCifToAtomArray` produces, in one object. */
/**
 * `mergeCcdIntoBlock`: fetched dictionary entries' `_chem_comp_atom` and `_chem_comp_bond` rows
 * appended to the structure's own, every column any of them has, `?` where one lacks it.
 */
inline void mergeCcdIntoBlock(cif::Block& block, const vector<cif::Block>& ccdBlocks) {
  for (const char* cat : {"chem_comp_atom", "chem_comp_bond"}) {
    vector<const std::map<string, vector<string>>*> parts;
    for (const cif::Block& b : ccdBlocks) {
      auto it = b.find(cat);
      if (it != b.end() && !it->second.empty() && !it->second.begin()->second.empty()) parts.push_back(&it->second);
    }
    if (parts.empty()) continue;
    std::map<string, vector<string>> base;
    if (block.count(cat)) base = block[cat];
    vector<const std::map<string, vector<string>>*> sources{&base};
    sources.insert(sources.end(), parts.begin(), parts.end());
    std::set<string> cols;
    for (const auto* src : sources) for (const auto& [c, v] : *src) cols.insert(c);
    std::map<string, vector<string>> out;
    for (const string& c : cols) out[c];
    for (const auto* src : sources) {
      size_t rows = 0;
      for (const auto& [c, v] : *src) rows = std::max(rows, v.size());
      for (size_t r = 0; r < rows; ++r) {
        for (const string& c : cols) {
          auto it = src->find(c);
          out[c].push_back(it != src->end() && r < it->second.size() ? it->second[r] : string("?"));
        }
      }
    }
    block[cat] = out;
  }
}

/**
 * `loadConditionSpecInput` for one file. With `asAnnotatedCif` the file is read as written; without,
 * it is a RAW structure and is prepared as upstream prepares one (fresh.h) before it is read, its
 * non-standard components completed from `ccdBlocks`.
 */
inline AtomArray fromBlock(const cif::Block& rawBlock, bool asAnnotatedCif = true, const vector<cif::Block>& ccdBlocks = {}) {
  cif::Block ownedBlock;
  const cif::Block* blockPtr = &rawBlock;
  if (!asAnnotatedCif) {
    ownedBlock = fresh::prepareFreshBlock(rawBlock, ccdBlocks);
    mergeCcdIntoBlock(ownedBlock, ccdBlocks);
    blockPtr = &ownedBlock;
  } else if (!ccdBlocks.empty()) {
    ownedBlock = rawBlock;
    mergeCcdIntoBlock(ownedBlock, ccdBlocks);
    blockPtr = &ownedBlock;
  }
  const cif::Block& block = *blockPtr;
  AtomArray a;
  a.site = cif::readAtomSite(block);
  cif::deriveChemistry(a.site, block);
  a.ann = cif::readAnnotations(a.site, block, a.site.selected);
  // 🔴 AN UNANNOTATED LOAD THROWS THE FILE'S ANNOTATIONS AWAY AND SWAPS TWO ARGININE NITROGENS.
  // `input_as_annotated_cif` defaults to FALSE, so a job that names a structure gets neither
  // the conditions the file happens to carry - it is an INPUT, not a spec - nor NH1/NH2 in the
  // order the file wrote them: whichever is further from CD is NH1, because a deposited
  // arginine is routinely labelled the other way and the model reads the labels.
  if (!asAnnotatedCif) {
    a.ann = cif::Annotations{};
    const vector<int> starts = cif::residueSegments(a.site);
    for (size_t r = 0; r + 1 < starts.size(); ++r) {
      const int s = starts[r], e = starts[r + 1];
      if (a.site.resName[s] != "ARG") continue;
      int iCD = -1, iNH1 = -1, iNH2 = -1;
      for (int i = s; i < e; ++i) {
        if (a.site.atomName[i] == "CD") iCD = i;
        else if (a.site.atomName[i] == "NH1") iNH1 = i;
        else if (a.site.atomName[i] == "NH2") iNH2 = i;
      }
      if (iCD < 0 || iNH1 < 0 || iNH2 < 0) continue;
      const double d1 = lf::jsmath::hypot(a.site.x[iCD] - a.site.x[iNH1],
                                          a.site.y[iCD] - a.site.y[iNH1],
                                          a.site.z[iCD] - a.site.z[iNH1]);
      const double d2 = lf::jsmath::hypot(a.site.x[iCD] - a.site.x[iNH2],
                                          a.site.y[iCD] - a.site.y[iNH2],
                                          a.site.z[iCD] - a.site.z[iNH2]);
      if (!std::isfinite(d1) || !std::isfinite(d2) || !(d1 > d2)) continue;
      std::swap(a.site.x[iNH1], a.site.x[iNH2]);
      std::swap(a.site.y[iNH1], a.site.y[iNH2]);
      std::swap(a.site.z[iNH1], a.site.z[iNH2]);
    }
  }
  // A raw structure's links are built into products (links.h), which drops atoms - after the
  // annotations are read, which an unannotated load throws away anyway.
  a.bonds = cif::buildBonds(a.site, block, &ccdBlocks, !asAnnotatedCif);
  a.ids = cif::computeIds(a.site, a.bonds);
  a.stereo = chirality::annotate(a.site, a.bonds, a.ann, {});
  return a;
}

inline AtomArray fromCif(const string& text, bool asAnnotatedCif = true, const vector<cif::Block>& ccdBlocks = {}) {
  return fromBlock(bcif::parseStructure(text), asAnnotatedCif, ccdBlocks);
}

/**
 * `ensureChemicalFlags`. Called three times by the pipeline, because the columns it derives go
 * stale whenever residues are inserted or dropped.
 *
 * 🔴 A MASKED RESIDUE COUNTS AS ITS CHAIN'S KIND. `<M>` is `is_standard_unknown_or_masked_aa` on
 * a polypeptide chain and the RNA or DNA equivalent on a nucleic one - which is how a contig's
 * stubs are protein at all, and why the chain type has to be right before this runs.
 */
namespace atoms_detail {

inline constexpr uint32_t pack3(char a, char b, char c) noexcept {
  return ((uint32_t)(uint8_t)a << 16) | ((uint32_t)(uint8_t)b << 8) | (uint32_t)(uint8_t)c;
}

inline uint32_t packAtom4(std::string_view s) noexcept {
  if (s.empty() || s.size() > 4) return 0u;
  uint32_t k = 0u;
  for (char ch : s) {
    if (ch == '\0') return 0u;
    k = (k << 8) | (uint8_t)ch;
  }
  return k;
}

inline bool isProteinBackboneAtom(std::string_view s) noexcept {
  if (s.size() == 1) return s[0] == 'N' || s[0] == 'C' || s[0] == 'O';
  return s.size() == 2 && s[0] == 'C' && s[1] == 'A';
}

inline bool isNaBackboneAtom(std::string_view s) noexcept {
  if (s.size() == 1) return s[0] == 'P';
  if (s.size() == 3) {
    switch (pack3(s[0], s[1], s[2])) {
      case pack3('O','P','1'): case pack3('O','P','2'):
      case pack3('O','5','\''): case pack3('C','5','\''):
      case pack3('C','4','\''): case pack3('O','4','\''):
      case pack3('C','3','\''): case pack3('O','3','\''):
      case pack3('C','2','\''): case pack3('O','2','\''):
      case pack3('C','1','\''):
        return true;
      default:
        return false;
    }
  }
  return false;
}

inline bool isDnaBackboneAtom(std::string_view s) noexcept {
  return isNaBackboneAtom(s) && !(s.size() == 3 && s[0] == 'O' && s[1] == '2' && s[2] == '\'');
}

inline bool isStdAaRes(std::string_view s) noexcept {
  if (s.size() != 3) return false;
  switch (pack3(s[0], s[1], s[2])) {
    case pack3('A','L','A'): case pack3('A','R','G'): case pack3('A','S','N'): case pack3('A','S','P'):
    case pack3('C','Y','S'): case pack3('G','L','N'): case pack3('G','L','U'): case pack3('G','L','Y'):
    case pack3('H','I','S'): case pack3('I','L','E'): case pack3('L','E','U'): case pack3('L','Y','S'):
    case pack3('M','E','T'): case pack3('P','H','E'): case pack3('P','R','O'): case pack3('S','E','R'):
    case pack3('T','H','R'): case pack3('T','R','P'): case pack3('T','Y','R'): case pack3('V','A','L'):
      return true;
    default:
      return false;
  }
}

inline bool isStdRnaRes(std::string_view s) noexcept {
  if (s.size() != 1) return false;
  const char c = s[0];
  return c == 'A' || c == 'C' || c == 'G' || c == 'U';
}

inline bool isStdDnaRes(std::string_view s) noexcept {
  if (s.size() != 2 || s[0] != 'D') return false;
  const char c = s[1];
  return c == 'A' || c == 'C' || c == 'G' || c == 'T';
}

}  // namespace atoms_detail

inline void ensureChemicalFlags(AtomArray& a) {
  const size_t n = a.n();
  auto fill = [n](vector<uint8_t>& v) { v.assign(n, 0); };
  for (vector<uint8_t>* v : {&a.isProtein, &a.isRna, &a.isDna, &a.isNucleicAcid,
                             &a.isProteinBackbone, &a.isRnaBackbone, &a.isDnaBackbone,
                             &a.isNucleicAcidBackbone, &a.isStandardAa, &a.isStandardOrUnknownAa,
                             &a.isStandardUnknownOrMaskedAa, &a.isStandardRna,
                             &a.isStandardOrUnknownRna, &a.isStandardUnknownOrMaskedRna,
                             &a.isStandardDna, &a.isStandardOrUnknownDna,
                             &a.isStandardUnknownOrMaskedDna}) {
    fill(*v);
  }
  uint8_t* pProt = a.isProtein.data();
  uint8_t* pRna = a.isRna.data();
  uint8_t* pDna = a.isDna.data();
  uint8_t* pNa = a.isNucleicAcid.data();
  uint8_t* pProtBb = a.isProteinBackbone.data();
  uint8_t* pRnaBb = a.isRnaBackbone.data();
  uint8_t* pDnaBb = a.isDnaBackbone.data();
  uint8_t* pNaBb = a.isNucleicAcidBackbone.data();
  uint8_t* pStdAa = a.isStandardAa.data();
  uint8_t* pStdUnkAa = a.isStandardOrUnknownAa.data();
  uint8_t* pStdMaskAa = a.isStandardUnknownOrMaskedAa.data();
  uint8_t* pStdRna = a.isStandardRna.data();
  uint8_t* pStdUnkRna = a.isStandardOrUnknownRna.data();
  uint8_t* pStdMaskRna = a.isStandardUnknownOrMaskedRna.data();
  uint8_t* pStdDna = a.isStandardDna.data();
  uint8_t* pStdUnkDna = a.isStandardOrUnknownDna.data();
  uint8_t* pStdMaskDna = a.isStandardUnknownOrMaskedDna.data();

  const string* lastRes = nullptr;
  bool stdAa = false, stdUnkAa = false, stdRna = false, stdUnkRna = false;
  bool stdDna = false, stdUnkDna = false, isMask = false;
  for (size_t i = 0; i < n; ++i) {
    const string& res = a.site.resName[i];
    if (!lastRes || *lastRes != res) {
      lastRes = &res;
      stdAa = atoms_detail::isStdAaRes(res);
      stdUnkAa = stdAa || res == "UNK";
      stdRna = atoms_detail::isStdRnaRes(res);
      stdUnkRna = stdRna || res == "N";
      stdDna = atoms_detail::isStdDnaRes(res);
      stdUnkDna = stdDna || res == "DN";
      isMask = res == "<M>";
    }
    const std::string_view atom = a.site.atomName[i];
    const int ct = a.site.chainType[i];
    const bool prot = ct == tables::CT_POLYPEPTIDE_L || ct == tables::CT_POLYPEPTIDE_D;
    const bool rna = ct == tables::CT_RNA;
    const bool dna = ct == tables::CT_DNA;
    const bool na = rna || dna || ct == tables::CT_DNA_RNA_HYBRID;
    pProt[i] = prot;
    pRna[i] = rna;
    pDna[i] = dna;
    pNa[i] = na;
    pProtBb[i] = prot && atoms_detail::isProteinBackboneAtom(atom);
    const bool naBb = na && atoms_detail::isNaBackboneAtom(atom);
    pRnaBb[i] = rna && naBb;
    pDnaBb[i] = dna && naBb && !(atom.size() == 3 && atom[0] == 'O' && atom[1] == '2' && atom[2] == '\'');
    pNaBb[i] = naBb;
    pStdAa[i] = stdAa;
    pStdUnkAa[i] = stdUnkAa;
    pStdMaskAa[i] = stdUnkAa || (isMask && prot);
    pStdRna[i] = stdRna;
    pStdUnkRna[i] = stdUnkRna;
    pStdMaskRna[i] = stdUnkRna || (isMask && rna);
    pStdDna[i] = stdDna;
    pStdUnkDna[i] = stdUnkDna;
    pStdMaskDna[i] = stdUnkDna || (isMask && dna);
  }
}

/**
 * `addSrcComponentAnnotation`: the name of the component each atom CAME FROM - an expandable
 * segment's length range where it has one, otherwise the chain and residue it was read at.
 */
inline void addSrcComponentAnnotation(AtomArray& a) {
  const vector<int> starts = cif::residueSegments(a.site);
  auto segMin = a.ann.ints.find("annotation_expsegmin_1_residue");
  auto segMax = a.ann.ints.find("annotation_expsegmax_1_residue");
  vector<string> src(a.n());
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    const bool expandable = segMin != a.ann.ints.end() && segMin->second[s] != -1;
    const string label =
        expandable ? std::to_string(segMin->second[s]) + "-" +
                         std::to_string(segMax == a.ann.ints.end() ? -1 : segMax->second[s])
                   : a.site.chainId[s] + std::to_string(a.site.resId[s]);
    for (int i = s; i < e; ++i) src[i] = label;
  }
  a.ann.strings["annotation_src-component_1_atom"] = src;
}

/** `computeWithinChainSourceResIdx`: each residue's ordinal within its own chain. */
inline void computeWithinChainSourceResIdx(AtomArray& a) {
  const vector<int> starts = cif::residueSegments(a.site);
  a.withinChainSourceResIdx.assign(a.n(), 0);
  string chain;
  int within = -1;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    if (a.site.chainId[s] != chain) { chain = a.site.chainId[s]; within = 0; }
    else ++within;
    for (int i = s; i < e; ++i) a.withinChainSourceResIdx[i] = within;
  }
}

/**
 * `realizeExpandableSegments`: each sentinel becomes the run of masked residues its length range
 * asked for, and everything after it shifts.
 *
 * 🔴 RIGHT TO LEFT, so an earlier sentinel's index is still its index when its turn comes.
 * Expanding left to right would need every later index remapped after every expansion, and the
 * reference does not - it relies on the order.
 *
 * 🔴 AND THE SUFFIX'S RESIDUE NUMBERS SHIFT ONLY WITHIN THE SENTINEL'S OWN CHAIN. A segment that
 * grows by ten residues moves the ten after it in that chain and nothing in any other, which is
 * what `chain_iid` is compared for rather than `chain_id`: two chains can share a letter across
 * transformations.
 *
 * 🔴 AND THE LENGTH IS DRAWN EVEN WHEN THE RANGE IS A POINT - see the spec path, where skipping
 * that draw moved every later one and relabelled the chains.
 */
inline void realizeExpandableSegments(AtomArray& a, PipelineRng& prng,
                                      const vector<int>& given = {}) {
  if (a.n() == 0) return;
  auto segMin = a.ann.ints.find("annotation_expsegmin_1_residue");
  auto segMax = a.ann.ints.find("annotation_expsegmax_1_residue");
  if (segMin == a.ann.ints.end() || segMax == a.ann.ints.end()) return;
  vector<int> sentinels;
  for (size_t i = 0; i < a.n(); ++i) {
    if (segMin->second[i] != -1 && a.site.resName[i] != "<M>") sentinels.push_back((int)i);
  }
  if (sentinels.empty()) return;

  constexpr int MAX_EXPANDED_TOKENS = 100000;
  vector<int> lengths;
  size_t totalAdded = 0;
  for (size_t k = 0; k < sentinels.size(); ++k) {
    const int lo = segMin->second[sentinels[k]], hi = segMax->second[sentinels[k]];
    if (lo < 0 || hi < lo || hi > MAX_EXPANDED_TOKENS) {
      fprintf(stderr, "invalid expandable segment bounds [%d, %d] for sentinel %zu\n", lo, hi, k);
      exit(1);
    }
    int segLen = 0;
    if (k < given.size()) {
      if (given[k] < lo || given[k] > hi) {
        fprintf(stderr, "segment length %d outside [%d, %d] for sentinel %zu\n", given[k], lo, hi,
                k);
        exit(1);
      }
      segLen = given[k];
    } else {
      segLen = prng.nextInt(lo, hi + 1);
    }
    totalAdded += (size_t)segLen;
    if (totalAdded > (size_t)MAX_EXPANDED_TOKENS) {
      fprintf(stderr, "expanded contig length exceeds %d tokens\n", MAX_EXPANDED_TOKENS);
      exit(1);
    }
    lengths.push_back(segLen);
  }
  a.ann.ints["_expseg_uid"].assign(a.n(), -1);

  const size_t nOrig = a.n();
  const size_t nSent = sentinels.size();
  const bool useChainIid = !a.ids.chainIid.empty();
  auto chainOf = [&](size_t i) -> const string& {
    return useChainIid ? a.ids.chainIid[i] : a.site.chainId[i];
  };

  vector<int> sentIdxAt(nOrig, -1);
  for (size_t k = 0; k < nSent; ++k) sentIdxAt[(size_t)sentinels[k]] = (int)k;

  // Preserve exact right-to-left overflow checks and exception messages per chain in O(N).
  struct ChainRange {
    bool has = false;
    int64_t minRes = 0, maxRes = 0, minAuth = 0, maxAuth = 0;
  };
  std::unordered_map<string, ChainRange> suffixRange;
  suffixRange.reserve(16);
  for (size_t i = nOrig; i-- > 0;) {
    const string& cid = chainOf(i);
    auto& cr = suffixRange[cid];
    const int k = sentIdxAt[i];
    if (k < 0) {
      const int64_t r = a.site.resId[i], au = a.site.authSeqId[i];
      if (!cr.has) {
        cr.has = true;
        cr.minRes = cr.maxRes = r;
        cr.minAuth = cr.maxAuth = au;
      } else {
        cr.minRes = std::min(cr.minRes, r);
        cr.maxRes = std::max(cr.maxRes, r);
        cr.minAuth = std::min(cr.minAuth, au);
        cr.maxAuth = std::max(cr.maxAuth, au);
      }
      continue;
    }
    const int segLen = lengths[(size_t)k];
    const int64_t baseRes = a.site.resId[i];
    if (segLen > 0 && baseRes + (int64_t)(segLen - 1) > (int64_t)INT32_MAX) {
      throw std::runtime_error("realizeExpandableSegments: residue index overflow");
    }
    if (segLen != 1 && cr.has) {
      const int64_t delta = (int64_t)segLen - 1;
      if (cr.minRes + delta < (int64_t)INT32_MIN || cr.maxRes + delta > (int64_t)INT32_MAX ||
          cr.minAuth + delta < (int64_t)INT32_MIN || cr.maxAuth + delta > (int64_t)INT32_MAX) {
        throw std::runtime_error("realizeExpandableSegments: suffix residue index overflow");
      }
      cr.minRes += delta;
      cr.maxRes += delta;
      cr.minAuth += delta;
      cr.maxAuth += delta;
    }
    if (segLen > 0) {
      const int64_t runLo = baseRes;
      const int64_t runHi = baseRes + (int64_t)(segLen - 1);
      if (!cr.has) {
        cr.has = true;
        cr.minRes = cr.minAuth = runLo;
        cr.maxRes = cr.maxAuth = runHi;
      } else {
        cr.minRes = std::min(cr.minRes, runLo);
        cr.maxRes = std::max(cr.maxRes, runHi);
        cr.minAuth = std::min(cr.minAuth, runLo);
        cr.maxAuth = std::max(cr.maxAuth, runHi);
      }
    }
  }

  // Compute exact final output offsets and per-sentinel prefix deltas in O(N).
  vector<int> newPos(nOrig, -1);
  vector<int> prefixDelta(nSent + 1, 0);
  for (size_t k = 0; k < nSent; ++k) {
    prefixDelta[k + 1] = prefixDelta[k] + (lengths[k] - 1);
  }
  size_t totalOut = 0;
  for (size_t i = 0; i < nOrig; ++i) {
    const int k = sentIdxAt[i];
    if (k < 0) {
      newPos[i] = (int)totalOut++;
    } else {
      newPos[i] = (int)totalOut;
      totalOut += (size_t)lengths[(size_t)k];
    }
  }

  // Single-pass column materialization (O(N_out) instead of O(K * N)).
  AtomArray out;
  out.site.noBFactorColumn = a.site.noBFactorColumn;
  out.site.extra = a.site.extra;
  out.site.n = totalOut;

  auto copyCol = [&](auto& dst, const auto& src) {
    if (src.size() != nOrig) return;
    dst.reserve(totalOut);
    for (size_t i = 0; i < nOrig; ++i) {
      const int k = sentIdxAt[i];
      if (k < 0) {
        dst.push_back(src[i]);
      } else {
        const size_t L = (size_t)lengths[(size_t)k];
        if (L > 0) dst.insert(dst.end(), L, src[i]);
      }
    }
  };
  forEachColumnPair(out, a, copyCol);

  for (const auto& [nm, v] : a.ann.ints) {
    if (nm == "_expseg_uid") {
      auto& dst = out.ann.ints[nm];
      dst.reserve(totalOut);
      for (size_t i = 0; i < nOrig; ++i) {
        const int k = sentIdxAt[i];
        if (k < 0) {
          dst.push_back(-1);
        } else {
          const size_t L = (size_t)lengths[(size_t)k];
          if (L > 0) dst.insert(dst.end(), L, k);
        }
      }
    } else if (v.size() == nOrig) {
      copyCol(out.ann.ints[nm], v);
    }
  }
  for (const auto& [nm, v] : a.ann.strings) {
    if (v.size() == nOrig) copyCol(out.ann.strings[nm], v);
  }
  for (const auto& [nm, v] : a.ann.floats) {
    if (v.size() == nOrig) {
      copyCol(out.ann.floats[nm], v);
    } else if (v.size() == nOrig * 3) {
      auto& dst = out.ann.floats[nm];
      dst.reserve(totalOut * 3);
      for (size_t i = 0; i < nOrig; ++i) {
        const int k = sentIdxAt[i];
        const size_t cnt = (k < 0) ? 1u : (size_t)lengths[(size_t)k];
        const double v0 = v[i * 3], v1 = v[i * 3 + 1], v2 = v[i * 3 + 2];
        for (size_t r = 0; r < cnt; ++r) {
          dst.push_back(v0);
          dst.push_back(v1);
          dst.push_back(v2);
        }
      }
    }
  }

  // Apply sentinel overrides and exact cumulative per-chain residue ID shifts in one pass.
  std::unordered_map<string, int64_t> chainShift;
  chainShift.reserve(16);
  size_t outPos = 0;
  for (size_t i = 0; i < nOrig; ++i) {
    const string& cid = chainOf(i);
    int64_t& shift = chainShift[cid];
    const int k = sentIdxAt[i];
    if (k < 0) {
      if (shift != 0) {
        out.site.resId[outPos] = (int)((int64_t)a.site.resId[i] + shift);
        out.site.authSeqId[outPos] = (int)((int64_t)a.site.authSeqId[i] + shift);
      }
      ++outPos;
    } else {
      const int segLen = lengths[(size_t)k];
      const int64_t baseRes = (int64_t)a.site.resId[i] + shift;
      for (int sIdx = 0; sIdx < segLen; ++sIdx) {
        const size_t p = outPos + (size_t)sIdx;
        out.site.resName[p] = "<M>";
        out.site.atomName[p] = "UNK";
        out.site.element[p] = "X";
        out.site.atomicNumber[p] = 0;
        out.site.x[p] = out.site.y[p] = out.site.z[p] = NAN;
        out.site.occupancy[p] = 0.0;
        const int rid = (int)(baseRes + (int64_t)sIdx);
        out.site.resId[p] = rid;
        out.site.authSeqId[p] = rid;
      }
      outPos += (size_t)segLen;
      shift += (int64_t)segLen - 1;
    }
  }

  // Exact bond remapping: O(E) for non-sentinel bonds + O(K * deg) right-to-left replay for sentinel-incident bonds.
  vector<cif::Bond> outBonds;
  outBonds.reserve(a.bonds.size() + totalAdded + nSent * 2);
  vector<cif::Bond> activeSent;
  activeSent.reserve(nSent * 4);
  for (const cif::Bond& b : a.bonds) {
    if (b.u < 0 || (size_t)b.u >= nOrig || b.v < 0 || (size_t)b.v >= nOrig) continue;
    const bool su = sentIdxAt[(size_t)b.u] >= 0;
    const bool sv = sentIdxAt[(size_t)b.v] >= 0;
    if (!su && !sv) {
      const int nu = newPos[(size_t)b.u], nv = newPos[(size_t)b.v];
      outBonds.push_back({std::min(nu, nv), std::max(nu, nv), b.type});
    } else {
      activeSent.push_back(b);
    }
  }

  vector<cif::Bond> nextActive;
  nextActive.reserve(activeSent.size() + nSent * 2);
  auto finalizePos = [&](int p, int idx, int pfx) -> int {
    return p < idx ? newPos[(size_t)p] : p + pfx;
  };
  for (int k = (int)nSent - 1; k >= 0; --k) {
    const int idx = sentinels[(size_t)k], segLen = lengths[(size_t)k];
    const int pfx = prefixDelta[(size_t)k];
    int prevNeighbour = -1, nextNeighbour = -1;
    for (const cif::Bond& b : activeSent) {
      const int other = b.u == idx ? b.v : (b.v == idx ? b.u : -1);
      if (other < 0) continue;
      if (other < idx) prevNeighbour = std::max(prevNeighbour, other);
      else if (nextNeighbour == -1 || other < nextNeighbour) nextNeighbour = other;
    }

    // Internal chain bonds for the expanded run (never touch any remaining sentinel < idx).
    const int runStart = idx + pfx;
    for (int sIdx = 0; sIdx + 1 < segLen; ++sIdx) {
      outBonds.push_back({runStart + sIdx, runStart + sIdx + 1, tables::BT_SINGLE});
    }

    auto emitOrKeep = [&](int u, int v, int type) {
      const bool touchesRemaining =
          (u < idx && sentIdxAt[(size_t)u] >= 0) || (v < idx && sentIdxAt[(size_t)v] >= 0);
      if (touchesRemaining) {
        nextActive.push_back({u, v, type});
      } else {
        const int fu = finalizePos(u, idx, pfx);
        const int fv = finalizePos(v, idx, pfx);
        outBonds.push_back({std::min(fu, fv), std::max(fu, fv), type});
      }
    };

    nextActive.clear();
    for (const cif::Bond& b : activeSent) {
      const int u = std::min(b.u, b.v), v = std::max(b.u, b.v);
      if (u != idx && v != idx) {
        const int nu = u > idx ? u + segLen - 1 : u;
        const int nv = v > idx ? v + segLen - 1 : v;
        emitOrKeep(nu, nv, b.type);
      } else {
        const bool endsOnIt = (u == idx && v != nextNeighbour) || (v == idx && u != prevNeighbour);
        if (endsOnIt && segLen > 0) {
          const int nv = v > idx ? v + segLen - 1 : v;
          emitOrKeep(u, nv, b.type);
        }
      }
    }

    if (segLen > 0) {
      if (prevNeighbour != -1) emitOrKeep(prevNeighbour, idx, tables::BT_SINGLE);
      if (nextNeighbour != -1) {
        emitOrKeep(idx + segLen - 1, nextNeighbour + segLen - 1, tables::BT_SINGLE);
      }
    } else if (prevNeighbour != -1 && nextNeighbour != -1) {
      emitOrKeep(prevNeighbour, nextNeighbour - 1, tables::BT_SINGLE);
    }

    activeSent.swap(nextActive);
  }

  out.bonds = std::move(outBonds);
  a = std::move(out);
  std::stable_sort(a.bonds.begin(), a.bonds.end(), [](const cif::Bond& x, const cif::Bond& y) {
    return x.u != y.u ? x.u < y.u : x.v < y.v;
  });
  computeWithinChainSourceResIdx(a);
  ensureChemicalFlags(a);
}

/**
 * `filterUnwantedAtoms`: hydrogens, a protein's LEAVING `OXT` and a nucleic acid's `OP3` go.
 *
 * 🔴 THE `OXT` RULE READS `is_leaving_atom` AND THE `OP3` ONE DOES NOT. A C-terminal OXT is a
 * real atom and stays; only the one the CCD marks as leaving - the one a peptide bond would have
 * taken - is dropped. `OP3` is dropped from every nucleic residue whatever the flag says, which
 * is the reference's asymmetry and not an oversight of it.
 */
inline void filterUnwantedAtoms(AtomArray& a) {
  ensureChemicalFlags(a);
  vector<int> keep;
  keep.reserve(a.n());
  for (size_t i = 0; i < a.n(); ++i) {
    const string& elem = a.site.element[i];
    if (elem.size() == 1 && (elem[0] == 'H' || elem[0] == 'h' || elem[0] == 'D' || elem[0] == 'd')) continue;
    const string& atomName = a.site.atomName[i];
    if (a.isProtein[i] && atomName == "OXT" && a.site.isLeavingAtom[i]) continue;
    if (a.isNucleicAcid[i] && atomName == "OP3") continue;
    keep.push_back((int)i);
  }
  if (keep.size() != a.n()) a = slice(a, keep);
  ensureChemicalFlags(a);
}

/** The residues that carry a local latent, as a set - `LOCAL_LATENT_RESIDUES` is kept in the
 *  order its feature column wants, and this stage asks only whether a name is in it. */
inline const std::unordered_set<string>& localLatentResidues() {
  static const std::unordered_set<string> s(tables::LOCAL_LATENT_RESIDUES.begin(),
                                            tables::LOCAL_LATENT_RESIDUES.end());
  return s;
}

/**
 * `annotateCovalentModificationsAndAtomize`: a polymer residue reached by a bond that is not its
 * own backbone link is a covalent modification, and anything with no local latent is atomised.
 *
 * 🔴 THE TEST IS "NOT A STANDARD BACKBONE BOND", NOT "IS A STRANGE BOND". A peptide C-N or a
 * phosphodiester O3'-P between CONSECUTIVE residues of ONE chain is the polymer doing its job;
 * every other inter-residue bond marks both polymer ends it touches. So a disulfide marks two
 * cysteines, a glycan marks the asparagine, and a chain break - `res_id` two apart - marks a pair
 * that looks like an ordinary peptide bond and is not one.
 *
 * 🔴 AND `atomize` IS STICKY. A residue already flagged by an earlier stage stays flagged however
 * ordinary its name is; the set membership can only ADD to it.
 */
inline void annotateCovalentModificationsAndAtomize(AtomArray& a) {
  const size_t n = a.n();
  const vector<int> starts = cif::residueSegments(a.site);
  const size_t nRes = starts.empty() ? 0 : starts.size() - 1;
  vector<int> atomToRes(n, 0);
  for (size_t r = 0; r < nRes; ++r) {
    for (int i = starts[r]; i < starts[r + 1]; ++i) atomToRes[i] = (int)r;
  }

  vector<uint8_t> resIsCovMod(nRes, 0);
  for (const cif::Bond& b : a.bonds) {
    const int r1 = atomToRes[b.u], r2 = atomToRes[b.v];
    if (r1 == r2) continue;
    const string& an1 = a.site.atomName[b.u];
    const string& an2 = a.site.atomName[b.v];
    const bool sameChain = a.ids.chainIid[b.u] == a.ids.chainIid[b.v];
    const int64_t resDiff = (int64_t)a.site.resId[b.u] - (int64_t)a.site.resId[b.v];
    const bool adjacent = resDiff == 1 || resDiff == -1;
    const bool peptide = sameChain && adjacent && a.isProtein[b.u] && a.isProtein[b.v] &&
                         ((an1 == "C" && an2 == "N") || (an1 == "N" && an2 == "C"));
    const bool phosphodiester =
        sameChain && adjacent && a.isNucleicAcid[b.u] && a.isNucleicAcid[b.v] &&
        ((an1 == "O3'" && an2 == "P") || (an1 == "P" && an2 == "O3'"));
    if (peptide || phosphodiester) continue;
    if (a.site.isPolymer[b.u]) resIsCovMod[r1] = 1;
    if (a.site.isPolymer[b.v]) resIsCovMod[r2] = 1;
  }

  a.isCovalentModification.assign(n, 0);
  a.atomize.resize(n, 0);
  // An annotated input may mark a standard residue in its own `atomize` column.
  if (const auto marked = a.ann.ints.find("atomize"); marked != a.ann.ints.end()) {
    for (size_t i = 0; i < n; ++i) a.atomize[i] |= marked->second[i];
  }
  const string* lastRes = nullptr;
  bool lastAtomiseBase = false;
  for (size_t r = 0; r < nRes; ++r) {
    const int s = starts[r], e = starts[r + 1];
    const string& rn = a.site.resName[s];
    if (!lastRes || *lastRes != rn) {
      lastRes = &rn;
      lastAtomiseBase = !localLatentResidues().count(rn);
    }
    const bool atomise = lastAtomiseBase || a.atomize[s];
    for (int i = s; i < e; ++i) {
      a.isCovalentModification[i] = resIsCovMod[r];
      a.atomize[i] = atomise ? 1 : 0;
    }
  }
}

/** `addGlobalTokenIdAnnotation`: one token a residue, or one token an ATOM where it is atomised. */
inline void addGlobalTokenIdAnnotation(AtomArray& a) {
  const vector<int> starts = cif::residueSegments(a.site);
  a.tokenId.assign(a.n(), 0);
  int next = 0;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    if (a.atomize[s]) {
      for (int i = s; i < e; ++i) a.tokenId[i] = next++;
    } else {
      for (int i = s; i < e; ++i) a.tokenId[i] = next;
      ++next;
    }
  }
}

/**
 * `getTokenStarts(atoms, true)`: where each token begins, plus `n`.
 *
 * It reads `token_id` where there is one and falls back to the residues where there is not,
 * which is the reference's own two-branch shape. On an atomised residue the two branches give
 * different answers, so which one runs matters.
 *
 * 🔴 AND THE FALLBACK NEVER RUNS HERE, WHERE THIS COMMENT USED TO SAY IT DID. It claimed "the
 * stages before `addGlobalTokenIdAnnotation` call this too", which is the reference's shape
 * read across rather than measured: instrumented and counted, the residue branch is entered
 * **0 times** over the cif corpus's twenty-nine structures, all twelve spec fixtures, their
 * `--generate` directories and six bare lengths. Every one of the five call sites runs after
 * the annotation. Kept because it is the reference's and because a stage added before the
 * annotation would need it - but it is dead code today and says so, rather than carrying a
 * reason nothing can check. If you add a caller, this is the line that decides what it sees.
 */
inline vector<int> tokenStarts(const AtomArray& a) {
  const size_t n = a.n();
  if (n == 0) return {0};
  if (a.tokenId.size() == n) {
    vector<int> starts{0};
    for (size_t i = 1; i < n; ++i) {
      if (a.tokenId[i] != a.tokenId[i - 1]) starts.push_back((int)i);
    }
    starts.push_back((int)n);
    return starts;
  }
  const vector<int> res = cif::residueSegments(a.site);
  vector<int> starts;
  for (size_t r = 0; r + 1 < res.size(); ++r) {
    const int s = res[r], e = res[r + 1];
    if (a.atomize.size() == n && a.atomize[s]) {
      for (int i = s; i < e; ++i) starts.push_back(i);
    } else {
      starts.push_back(s);
    }
  }
  starts.push_back((int)n);
  return starts;
}

/** `addGlobalAtomIdAnnotation`: 0..n-1, re-run whenever atoms are inserted or dropped. */
inline void addGlobalAtomIdAnnotation(AtomArray& a) {
  a.atomId.resize(a.n());
  for (size_t i = 0; i < a.n(); ++i) a.atomId[i] = (int)i;
}

/** The residues whose sequence identity may be CONDITIONED - the amino acids and the RNA bases,
 *  the two token types whose name the conditioning vocabulary can express. */
inline const std::unordered_set<string>& conditionableResidues() {
  static const std::unordered_set<string> s = [] {
    std::unordered_set<string> out;
    for (const char* key : {"aa", "rna"}) {
      auto it = tables::RESIDUES_BY_TOKEN_TYPE.find(key);
      if (it != tables::RESIDUES_BY_TOKEN_TYPE.end()) out.insert(it->second.begin(),
                                                                 it->second.end());
    }
    return out;
  }();
  return s;
}

/**
 * `finalizeAndCanonicalizeSequenceConditioning`: the sequence condition is settled, then the
 * per-residue probability columns are rewritten to agree with it.
 *
 * 🔴 A RESIDUE THE VOCABULARY CANNOT NAME IS CONDITIONED BY BEING ITSELF. `conditioned` is
 * `existing || !allowed`, so a ligand or a modified residue counts as conditioned without any
 * annotation asking for it - it has no `<M>` to hide behind, and the model is told what it is.
 * That `|| !allowed` is PROVABLY INERT and is kept because the reference has it: `conditioned`
 * is read only to decide whether the spread overwrites `sequence` with the residue's own name,
 * and for a residue the vocabulary cannot name the first loop has already written exactly that.
 * It cannot be falsified by any input, so it is recorded here rather than left looking untested.
 *
 * 🔴 AND THE REQUIREMENT SPREADS OVER A TOKEN, NOT A RESIDUE. One atom with conditioned
 * coordinates off the backbone makes its WHOLE token required, which for an atomised residue is
 * that one atom and for an ordinary one is all of it - so the same geometry means different
 * things either side of `atomize`, and reading residues here would be wrong in exactly the
 * atomised case the stage before this one creates.
 *
 * 🔴 AND A PROBABILITY COLUMN THAT ENDS UP ENTIRELY `NaN` IS DELETED RATHER THAN KEPT. An empty
 * column and an absent one are different inputs downstream; writing 28 columns of NaN where the
 * reference writes none is a difference no per-atom comparison of the columns that DO exist can
 * see.
 */
inline void finalizeAndCanonicalizeSequenceConditioning(AtomArray& a) {
  const size_t n = a.n();
  auto cSeqIt = a.ann.strings.find("condition_sequence_1_residue");
  const vector<string>* seqInPtr =
      (cSeqIt != a.ann.strings.end() && cSeqIt->second.size() == n) ? &cSeqIt->second : nullptr;
  auto crdIt = a.ann.floats.find("condition_coordinate_1_atom");
  const vector<double>* crd =
      crdIt != a.ann.floats.end() && crdIt->second.size() == n * 3 ? &crdIt->second : nullptr;
  auto grpIt = a.ann.ints.find("condition_CoordinateGroup_1_atom");
  const vector<int>* grp =
      grpIt != a.ann.ints.end() && grpIt->second.size() == n ? &grpIt->second : nullptr;

  static const string kMask = "<M>";
  vector<string> sequence(n);
  vector<uint8_t> conditioned(n, 0), required(n, 0);
  const string* lastRes = nullptr;
  bool allowed = false;
  for (size_t i = 0; i < n; ++i) {
    const string& rn = a.site.resName[i];
    if (!lastRes || *lastRes != rn) {
      lastRes = &rn;
      allowed = conditionableResidues().count(rn) > 0;
    }
    const string& si = seqInPtr ? (*seqInPtr)[i] : kMask;
    const bool existing = si != "<M>";
    sequence[i] = allowed ? si : rn;
    conditioned[i] = (existing || !allowed) ? 1 : 0;
    bool req = conditioned[i] || (a.atomize.size() == n && a.atomize[i]);
    const bool hasCrd =
        (crd && std::isfinite((*crd)[i * 3]) && std::isfinite((*crd)[i * 3 + 1]) &&
         std::isfinite((*crd)[i * 3 + 2])) ||
        (grp && (*grp)[i] > 0);
    if (hasCrd) {
      const bool backbone = a.isProteinBackbone[i] || a.isRnaBackbone[i] || a.isDnaBackbone[i];
      if (!backbone) req = true;
    }
    required[i] = req ? 1 : 0;
  }

  const vector<int> tokens = tokenStarts(a);
  for (size_t t = 0; t + 1 < tokens.size(); ++t) {
    const int s = tokens[t], e = tokens[t + 1];
    bool any = false;
    for (int i = s; i < e && !any; ++i) any = required[i] != 0;
    if (!any) continue;
    for (int i = s; i < e; ++i) {
      if (!conditioned[i]) sequence[i] = a.site.resName[i];
    }
  }
  vector<string>& seqOut = a.ann.strings["condition_sequence_1_residue"];
  seqOut = std::move(sequence);

  const vector<int> res = cif::residueSegments(a.site);
  vector<uint8_t> seqAtoms(n, 0);
  for (size_t r = 0; r + 1 < res.size(); ++r) {
    const int s = res[r], e = res[r + 1];
    bool any = false;
    for (int i = s; i < e && !any; ++i) any = seqOut[i] != "<M>";
    if (any) for (int i = s; i < e; ++i) seqAtoms[i] = 1;
  }

  // A probability that disagrees with C_SEQ is refused, not overwritten (transforms.js).
  string conflicts;
  string probKey;
  probKey.reserve(48);
  for (const char* tok : tables::STANDARD_POLYMER_RESIDUES) {
    probKey.assign("condition_sequence-probability-");
    probKey.append(tok);
    probKey.append("_1_residue");
    auto it = a.ann.floats.find(probKey);
    if (it == a.ann.floats.end() || it->second.size() != n) continue;
    int residues = 0;
    for (size_t r = 0; r + 1 < res.size(); ++r) {
      bool conflict = false;
      for (int i = res[r]; i < res[r + 1] && !conflict; ++i) {
        const float p = (float)it->second[i];
        if (!seqAtoms[i] || std::isnan(p)) continue;
        const double expected = seqOut[i] == tok ? 1.0 : 0.0;
        conflict = !(std::fabs((double)p - expected) <= 1e-8 + 1e-5 * expected);
      }
      residues += conflict;
    }
    if (residues) conflicts += (conflicts.empty() ? "" : ", ") + string(tok) + ": " + std::to_string(residues) + " residue(s)";
  }
  if (!conflicts.empty()) {
    fprintf(stderr, "Sequence-probability conditioning conflicts with C_SEQ exact identities: %s\n", conflicts.c_str());
    exit(1);
  }

  for (const char* tok : tables::STANDARD_POLYMER_RESIDUES) {
    probKey.assign("condition_sequence-probability-");
    probKey.append(tok);
    probKey.append("_1_residue");
    auto it = a.ann.floats.find(probKey);
    vector<double> prob = it != a.ann.floats.end() && it->second.size() == n
                              ? it->second
                              : vector<double>(n, NAN);
    bool anyMask = false;
    for (size_t i = 0; i < n; ++i) {
      if (seqAtoms[i]) {
        prob[i] = seqOut[i] == tok ? 1.0 : 0.0;
        anyMask = true;
      } else if (!std::isfinite(prob[i])) {
        prob[i] = NAN;
      } else {
        anyMask = true;
      }
    }
    if (anyMask) a.ann.floats[probKey] = std::move(prob);
    else if (it != a.ann.floats.end()) a.ann.floats.erase(it);
  }
}

/**
 * `featurizeExpandedSegments`: at inference an expanded segment nobody indexed is DELETED, and
 * whatever expanded segment is left has its coordinates zeroed.
 *
 * 🔴 THE DELETION IS INFERENCE-ONLY AND THE ZEROING IS NOT. Training keeps the unindexed
 * segments and still zeroes them, so the two halves are not one switch - reading the stage as
 * "drop the expanded segments" would zero nothing on the training path and delete too much on
 * neither.
 *
 * 🔴 AND AN ATOM IS UNINDEXED WHEN `condition_index_1_residue` IS FALSEY, WHICH INCLUDES ZERO.
 * The column is an int and the reference tests `!cIdx[i]`, so index 0 is unindexed - not a
 * missing value, an actual zero, which is what an unindexed motif carries.
 */
inline void featurizeExpandedSegments(AtomArray& a, bool isInference = true) {
  auto segIt = a.ann.ints.find("annotation_expsegmin_1_residue");
  if (segIt == a.ann.ints.end()) return;
  bool hasExp = false;
  for (size_t i = 0; i < a.n() && !hasExp; ++i) hasExp = segIt->second[i] != -1;
  if (!hasExp) return;

  auto idxIt = a.ann.ints.find("condition_index_1_residue");
  if (isInference && idxIt != a.ann.ints.end()) {
    const vector<int>& seg = segIt->second;
    const vector<int>& idx = idxIt->second;
    vector<int> keep;
    keep.reserve(a.n());
    for (size_t i = 0; i < a.n(); ++i) {
      if (!(seg[i] != -1 && idx[i] == 0)) keep.push_back((int)i);
    }
    if (keep.size() < a.n()) a = slice(a, keep);
  }
  const vector<int>& seg = a.ann.ints["annotation_expsegmin_1_residue"];
  for (size_t i = 0; i < a.n(); ++i) {
    if (seg[i] != -1) { a.site.x[i] = 0.0; a.site.y[i] = 0.0; a.site.z[i] = 0.0; }
  }
}

/** biotite's `_parse_operation_expression` (spec.js `parseOperationExpression`). */
inline vector<vector<string>> parseOperationExpression(const string& expression) {
  vector<string> groups;
  if (expression.find('(') != string::npos) {
    size_t at = 0;
    // A product consists entirely of parenthesized groups. Searching for
    // the next '(' would silently drop the second operation in "(1),2".
    while ((at = expression.find_first_not_of(" \t\n\r\f\v", at)) != string::npos) {
      if (expression[at] != '(')
        throw std::runtime_error("Unexpected text outside groups in oper_expression: " + expression);
      const size_t close = expression.find_first_of("()", at + 1);
      if (close == string::npos || expression[close] != ')')
        throw std::runtime_error("Unclosed or nested '(' in oper_expression: " + expression);
      groups.push_back(expression.substr(at + 1, close - at - 1));
      at = close + 1;
    }
  } else {
    groups.push_back(expression);
  }
  constexpr size_t kMaxExpandedOps = 65536;
  vector<vector<string>> ops = {{}};
  for (const string& g : groups) {
    vector<string> items;
    size_t from = 0;
    while (true) {
      const size_t comma = g.find(',', from);
      string item = g.substr(from, comma == string::npos ? string::npos : comma - from);
      while (!item.empty() && isspace((unsigned char)item.front())) item.erase(item.begin());
      while (!item.empty() && isspace((unsigned char)item.back())) item.pop_back();
      const size_t dash = item.find('-');
      bool range = dash != string::npos && dash > 0 && dash + 1 < item.size();
      for (size_t k = 0; range && k < item.size(); ++k) range = k == dash || isdigit((unsigned char)item[k]);
      if (range) {
        auto parseEndpoint = [&](const string& tok) -> int64_t {
          errno = 0;
          char* end = nullptr;
          const long long v = std::strtoll(tok.c_str(), &end, 10);
          if (errno == ERANGE || end != tok.c_str() + tok.size() || v < 0 || v > INT_MAX) {
            throw std::runtime_error("parseOperationExpression: range endpoint out of bounds: " + item);
          }
          return (int64_t)v;
        };
        const int64_t lo = parseEndpoint(item.substr(0, dash));
        const int64_t hi = parseEndpoint(item.substr(dash + 1));
        if (lo <= hi) {
          const uint64_t count = (uint64_t)(hi - lo) + 1;
          if (count > kMaxExpandedOps || items.size() > kMaxExpandedOps - (size_t)count) {
            throw std::runtime_error("parseOperationExpression: range expansion exceeds limit: " + item);
          }
          for (int64_t v = lo;; ++v) {
            items.push_back(std::to_string(v));
            if (v == hi) break;
          }
        }
      } else {
        if (items.size() >= kMaxExpandedOps) {
          throw std::runtime_error("parseOperationExpression: operation list exceeds limit");
        }
        items.push_back(item);
      }
      if (comma == string::npos) break;
      from = comma + 1;
    }
    if (items.size() > kMaxExpandedOps ||
        (!items.empty() && ops.size() > kMaxExpandedOps / items.size())) {
      throw std::runtime_error("parseOperationExpression: Cartesian expansion exceeds limit");
    }
    vector<vector<string>> next;
    next.reserve(ops.size() * items.size());
    for (const auto& op : ops) {
      for (const string& it : items) {
        vector<string> o = op;
        o.push_back(it);
        next.push_back(std::move(o));
      }
    }
    ops = std::move(next);
  }
  return ops;
}

/** `biologicalAssemblyOne` (spec.js has the note): a direct CIF as its assembly 1. */
inline AtomArray biologicalAssemblyOne(const AtomArray& a, const cif::Block& block) {
  auto col = [&](const char* cat, const string& name) -> const vector<string>* {
    auto c = block.find(cat);
    if (c == block.end()) return nullptr;
    auto it = c->second.find(name);
    return it == c->second.end() ? nullptr : &it->second;
  };
  const vector<string>* ids = col("pdbx_struct_assembly_gen", "assembly_id");
  if (!ids) return a;
  const vector<string>* exprs = col("pdbx_struct_assembly_gen", "oper_expression");
  const vector<string>* asyms = col("pdbx_struct_assembly_gen", "asym_id_list");
  auto stop = [](const string& why) {
    fprintf(stderr, "%s\n", why.c_str());
    exit(1);
  };
  auto parseOpDouble = [](const string& raw) -> double {
    const char* const beg = raw.data();
    const char* const endAll = beg + raw.size();
    const char* p = beg;
    while (p < endAll && std::isspace((unsigned char)*p)) ++p;
    if (p == endAll) return NAN;
    const char* q = p;
    if (*q == '+' || *q == '-') ++q;
    // Reject C99 hex floats (0x/0X) and embedded NUL bytes; require a standard decimal number.
    if (q + 1 < endAll && q[0] == '0' && (q[1] == 'x' || q[1] == 'X')) return NAN;
    if (std::memchr(beg, '\0', raw.size()) != nullptr) return NAN;
    char* end = nullptr;
    const double val = std::strtod(p, &end);
    if (end == p) return NAN;
    while (end < endAll && std::isspace((unsigned char)*end)) ++end;
    return (end == endAll && std::isfinite(val)) ? val : NAN;
  };
  std::map<string, std::array<double, 12>> transform;
  if (const vector<string>* opIds = col("pdbx_struct_oper_list", "id")) {
    for (size_t r = 0; r < opIds->size(); ++r) {
      std::array<double, 12> m{};
      for (int i = 1; i <= 3; ++i) {
        for (int j = 1; j <= 3; ++j) {
          const vector<string>* v = col("pdbx_struct_oper_list", "matrix[" + std::to_string(i) + "][" + std::to_string(j) + "]");
          m[(i - 1) * 3 + (j - 1)] = v && r < v->size() ? parseOpDouble((*v)[r]) : NAN;
        }
        const vector<string>* t = col("pdbx_struct_oper_list", "vector[" + std::to_string(i) + "]");
        m[9 + i - 1] = t && r < t->size() ? parseOpDouble((*t)[r]) : NAN;
      }
      transform[(*opIds)[r]] = m;
    }
  }
  vector<int> indices;
  vector<std::array<double, 3>> moved;
  bool any = false;
  string available;
  for (size_t r = 0; r < ids->size(); ++r) {
    available += (r ? ", '" : "'") + (*ids)[r] + "'";
    if ((*ids)[r] != "1") continue;
    any = true;
    const string expr = exprs && r < exprs->size() ? (*exprs)[r] : "1";
    const string list = asyms && r < asyms->size() ? (*asyms)[r] : "";
    const vector<vector<string>> ops = parseOperationExpression(expr);
    if (ops.size() != 1) {
      stop("assembly 1 makes " + std::to_string(ops.size()) + " copies of chains " + list + " (operators " + expr +
           "); this port takes one copy of each chain - write the copies out as chains of their own");
    }
    if (ops[0].size() != 1 || ops[0][0] != "1") {
      stop("assembly 1 places chains " + list + " by operator " + expr + "; this port takes chains under "
           "transformation 1 only");
    }
    std::set<string> chains;
    size_t from = 0;
    while (true) {
      const size_t comma = list.find(',', from);
      chains.insert(list.substr(from, comma == string::npos ? string::npos : comma - from));
      if (comma == string::npos) break;
      from = comma + 1;
    }
    for (size_t i = 0; i < a.n(); ++i) {
      if (!chains.count(a.site.chainId[i])) continue;
      std::array<double, 3> c = {a.site.x[i], a.site.y[i], a.site.z[i]};
      for (const string& step : ops[0]) {
        const auto it = transform.find(step);
        if (it == transform.end()) stop("assembly 1 names operator " + step + ", which pdbx_struct_oper_list does not define");
        const std::array<double, 12>& m = it->second;
        for (double v : m) {
          if (!std::isfinite(v)) stop("assembly 1 operator " + step + " has a non-finite matrix/vector entry");
        }
        std::array<double, 3> d;
        for (int k = 0; k < 3; ++k) d[k] = m[k * 3] * c[0] + m[k * 3 + 1] * c[1] + m[k * 3 + 2] * c[2] + m[9 + k];
        c = d;
      }
      indices.push_back((int)i);
      moved.push_back(c);
    }
  }
  if (!any) stop("Invalid assembly ID(s) provided: ['1']. Available assembly IDs: [" + available + "]");
  if (std::set<int>(indices.begin(), indices.end()).size() != indices.size()) {
    stop("assembly 1 lists a chain twice; this port takes one copy of each chain");
  }
  AtomArray out = slice(a, indices);
  for (size_t k = 0; k < moved.size(); ++k) {
    out.site.x[k] = moved[k][0];
    out.site.y[k] = moved[k][1];
    out.site.z[k] = moved[k][2];
  }
  out.ids = cif::computeIds(out.site, out.bonds);
  return out;
}

/** `addPolymerBonds` (cif.js): `add_polymer_bonds` over a finished array. */
inline void addPolymerBonds(AtomArray& a, const vector<cif::Block>& ccdBlocks = {}) {
  if (a.n() == 0 || a.site.chainType.size() != a.n()) return;
  links::Dictionary<cif::Block> dict = cif::linkDictionary(&ccdBlocks);
  const vector<int> starts = cif::residueSegments(a.site);
  vector<int> atomToRes(a.n(), 0);
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    for (int i = starts[r]; i < starts[r + 1]; ++i) atomToRes[i] = (int)r;
  }
  for (const auto& [u, v] : cif::polymerBondsToAdd(a.site, a.bonds, starts, atomToRes, dict)) {
    a.bonds.push_back({std::min(u, v), std::max(u, v), tables::BT_SINGLE});
  }
}

/**
 * `materializeInternalCoords`: every positive coordinate GROUP whose internal coordinates are
 * not all set gets its members' positions, centred on the group and turned by a random rotation.
 *
 * 🔴 THE DRAW HAPPENS PER QUALIFYING GROUP, AFTER THE `continue`, IN ASCENDING GROUP ORDER - and
 * NOT AT ALL where a rotation is supplied, because the reference writes
 * `(rotations && rotations[gid]) || prng.randomSO3()` and `||` short-circuits. Three ways to get
 * the stream wrong without getting the geometry wrong: drawing for every group rather than the
 * ones that need it, drawing before the `allFinite` test, and drawing even when a rotation was
 * given. This port has already been bitten twice by a draw that happens where it looks as
 * though it should not.
 *
 * 🔴 AND THE GROUP COLUMN IS CREATED HERE WHERE IT IS ABSENT, as 0 for an atom with finite
 * conditioned coordinates and -1 for one without - so a structure that never mentions groups
 * still gets the column, and every group in it is 0, which is not positive and draws nothing.
 */
inline void materializeInternalCoords(AtomArray& a, PipelineRng& prng,
                                      const std::map<int, std::array<std::array<double, 3>, 3>>&
                                          rotations = {}) {
  const size_t n = a.n();
  if (n > SIZE_MAX / 3)
    throw std::runtime_error("materializeInternalCoords: atom count overflows coordinate buffer");
  if (auto it = a.ann.ints.find("condition_CoordinateGroup_1_atom");
      it != a.ann.ints.end() && it->second.size() < n)
    throw std::runtime_error("materializeInternalCoords: condition_CoordinateGroup_1_atom shorter than atom count");
  if (auto it = a.ann.floats.find("condition_InternalCoordinate_1_atom");
      it != a.ann.floats.end() && it->second.size() < n * 3)
    throw std::runtime_error("materializeInternalCoords: condition_InternalCoordinate_1_atom shorter than 3 * atom count");
  if (!a.ann.ints.count("condition_CoordinateGroup_1_atom")) {
    auto crdIt = a.ann.floats.find("condition_coordinate_1_atom");
    const vector<double>* crd =
        crdIt != a.ann.floats.end() && crdIt->second.size() == n * 3 ? &crdIt->second : nullptr;
    vector<int>& g = a.ann.ints["condition_CoordinateGroup_1_atom"];
    g.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
      const bool known = crd && std::isfinite((*crd)[i * 3]) &&
                         std::isfinite((*crd)[i * 3 + 1]) && std::isfinite((*crd)[i * 3 + 2]);
      g[i] = known ? 0 : -1;
    }
  }
  if (!a.ann.floats.count("condition_InternalCoordinate_1_atom")) {
    a.ann.floats["condition_InternalCoordinate_1_atom"].assign(n * 3, NAN);
  }
  const vector<int>& groups = a.ann.ints["condition_CoordinateGroup_1_atom"];
  vector<double>& payload = a.ann.floats["condition_InternalCoordinate_1_atom"];
  // 🔴 Upstream's five refusals, before anything is filled (transforms.js has the note).
  auto stop = [](const std::string& why) {
    fprintf(stderr, "%s\n", why.c_str());
    exit(1);
  };
  auto finite3 = [](const double* v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); };
  auto unset3 = [](const double* v) { return std::isnan(v[0]) && std::isnan(v[1]) && std::isnan(v[2]); };
  for (size_t i = 0; i < n; ++i) {
    if (groups[i] < -1) {
      stop("Coordinate groups must be -1 (unknown), 0 (absolute), or positive (internal).");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (groups[i] > 32767) {
      stop("Coordinate group IDs must not exceed 32767 (the int16 model limit).");
    }
  }
  auto crdIt = a.ann.floats.find("condition_coordinate_1_atom");
  const vector<double>* absolute =
      crdIt != a.ann.floats.end() && crdIt->second.size() == n * 3 ? &crdIt->second : nullptr;
  const double nan3[3] = {NAN, NAN, NAN};
  auto absAt = [&](size_t i) { return absolute ? &(*absolute)[i * 3] : nan3; };
  for (size_t i = 0; i < n; ++i) {
    if (!finite3(absAt(i)) && !unset3(absAt(i))) {
      stop(
          "Absolute coordinate targets must be entirely finite or entirely unset (NaN) per atom.");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (finite3(absAt(i)) != (groups[i] == 0)) {
      stop("Absolute coordinate targets must exist exactly on coordinate group 0.");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (!(groups[i] > 0) && !unset3(&payload[i * 3])) {
      stop("Internal coordinate targets exist outside internal coordinate groups.");
    }
  }

  std::set<int> positive;
  for (size_t i = 0; i < n; ++i) if (groups[i] > 0) positive.insert(groups[i]);
  if (positive.empty()) return;
  if (a.site.x.size() < n || a.site.y.size() < n || a.site.z.size() < n)
    throw std::runtime_error("materializeInternalCoords: live coordinate columns shorter than atom count");

  for (const int gid : positive) {
    vector<int> members;
    bool allFinite = true, allUnset = true, liveFinite = true;
    for (size_t i = 0; i < n; ++i) {
      if (groups[i] != gid) continue;
      members.push_back((int)i);
      if (!finite3(&payload[i * 3])) allFinite = false;
      if (!unset3(&payload[i * 3])) allUnset = false;
      if (!std::isfinite(a.site.x[i]) || !std::isfinite(a.site.y[i]) || !std::isfinite(a.site.z[i])) {
        liveFinite = false;
      }
    }
    if (allFinite || members.empty()) continue;
    if (!allUnset) {
      stop("Coordinate group " + std::to_string(gid) +
                               " has incomplete or nonfinite saved internal coordinate targets.");
    }
    if (!liveFinite) {
      stop("Coordinate group " + std::to_string(gid) +
                               " needs finite live coordinates to materialize its targets.");
    }

    double mx = 0, my = 0, mz = 0;
    for (const int i : members) { mx += a.site.x[i]; my += a.site.y[i]; mz += a.site.z[i]; }
    mx /= (double)members.size();
    my /= (double)members.size();
    mz /= (double)members.size();

    double R[3][3];
    auto given = rotations.find(gid);
    if (given != rotations.end()) {
      for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) R[r][c] = given->second[r][c];
    } else {
      prng.randomSO3(R);
    }
    for (const int i : members) {
      const double cx = a.site.x[i] - mx, cy = a.site.y[i] - my, cz = a.site.z[i] - mz;
      payload[i * 3] = cx * R[0][0] + cy * R[0][1] + cz * R[0][2];
      payload[i * 3 + 1] = cx * R[1][0] + cy * R[1][1] + cz * R[1][2];
      payload[i * 3 + 2] = cx * R[2][0] + cy * R[2][1] + cz * R[2][2];
    }
  }
}

/**
 * `getDefaultIndexGroups`: one group a MOLECULE for the indexed atoms, then one group per
 * contiguous RUN for the unindexed ones, numbered after every molecule.
 */
inline vector<int> defaultIndexGroups(const AtomArray& a) {
  const size_t n = a.n();
  if (n == 0) return {};
  const vector<int>& mol = a.ids.moleculeIid;
  if (mol.size() < n)
    throw std::runtime_error("defaultIndexGroups: moleculeIid shorter than atom count");
  auto idxIt = a.ann.ints.find("condition_index_1_residue");
  vector<int> isIndexed(n, 1);
  if (idxIt != a.ann.ints.end() && idxIt->second.size() == n) {
    for (size_t i = 0; i < n; ++i) isIndexed[i] = idxIt->second[i] ? 1 : 0;
  }
  std::set<int> uniqueMols(mol.begin(), mol.begin() + (ptrdiff_t)n);
  std::map<int, int> dense;
  for (const int m : uniqueMols) { const int k = (int)dense.size(); dense[m] = k; }
  const int nMolecules = (int)uniqueMols.size();

  vector<int> groups(n, 0);
  for (size_t i = 0; i < n; ++i) if (isIndexed[i]) groups[i] = dense[mol[i]];

  bool anyUn = false;
  for (size_t i = 0; i < n && !anyUn; ++i) anyUn = !isIndexed[i];
  if (!anyUn) return groups;

  vector<int> runIds(n, 0);
  int r = 0;
  for (size_t i = 1; i < n; ++i) {
    if (mol[i] != mol[i - 1] || isIndexed[i] != isIndexed[i - 1]) ++r;
    runIds[i] = r;
  }
  std::set<int> unindexedRuns;
  for (size_t i = 0; i < n; ++i) if (!isIndexed[i]) unindexedRuns.insert(runIds[i]);
  std::map<int, int> runDense;
  for (const int rid : unindexedRuns) { const int k = (int)runDense.size(); runDense[rid] = k; }
  for (size_t i = 0; i < n; ++i) {
    if (!isIndexed[i]) groups[i] = runDense[runIds[i]] + nMolecules;
  }
  return groups;
}

/**
 * `bondFlankingResidues`: join two residues that are now neighbours, if each offers exactly one
 * polymerization atom.
 *
 * 🔴 EXACTLY ONE. `findPolymerizationAtomIdx` counts the matches and returns nothing when there
 * are two - an altloc or a duplicated name makes the join ambiguous, and the reference declines
 * rather than taking the first. A `<M>` stub residue of one atom IS that atom, whatever it is
 * called.
 */
inline void bondFlankingResidues(AtomArray& a, int prevRes, int nextRes,
                                 const vector<int>& bounds) {
  if (bounds.size() < 2 || prevRes < 0 || nextRes < 0 ||
      (size_t)prevRes + 1 >= bounds.size() || (size_t)nextRes + 1 >= bounds.size())
    throw std::runtime_error("bondFlankingResidues: residue index out of bounds");
  const int sPrev = bounds[(size_t)prevRes], ePrev = bounds[(size_t)prevRes + 1];
  const int sNext = bounds[(size_t)nextRes], eNext = bounds[(size_t)nextRes + 1];
  const size_t n = a.n();
  if (sPrev < 0 || ePrev <= sPrev || (size_t)ePrev > n ||
      sNext < 0 || eNext <= sNext || (size_t)eNext > n)
    throw std::runtime_error("bondFlankingResidues: residue atom span out of bounds");
  if (a.site.resName.size() < n || a.site.atomName.size() < n || a.site.chainType.size() < n)
    throw std::runtime_error("bondFlankingResidues: site columns shorter than atom count");
  if (a.atomize.size() == a.n() && (a.atomize[sPrev] || a.atomize[sNext])) return;
  // `token_type` is not set until the batch is built, so both ends take the reference's
  // PROTEIN default and with it the C/N fallback where the residue names say nothing.
  auto names = [&](int s) {
    std::pair<string, string> p = cif::polymerizationAtoms(a.site.resName[s], a.site.chainType[s]);
    if (p.first.empty() && p.second.empty()) p = {"C", "N"};
    return p;
  };
  auto find = [&](int s, int e, bool exiting) -> int {
    if (e - s == 1 && a.site.resName[s] == "<M>") return s;
    const std::pair<string, string> p = names(s);
    const string& target = exiting ? p.first : p.second;
    int match = -1, count = 0;
    for (int i = s; i < e; ++i) {
      if (a.site.atomName[i] == target) { match = i; ++count; }
    }
    return count == 1 ? match : -1;
  };
  const int left = find(sPrev, ePrev, true);
  const int right = find(sNext, eNext, false);
  if (left < 0 || right < 0) return;
  const int u = std::min(left, right), v = std::max(left, right);
  for (const cif::Bond& b : a.bonds) {
    if (std::min(b.u, b.v) == u && std::max(b.u, b.v) == v) return;
  }
  a.bonds.push_back(cif::Bond{u, v, tables::BT_SINGLE});
}

/**
 * `unindexFlaggedTokens`: an unindexed motif is COPIED to the end of the array under fresh
 * residue numbers, and at inference its original is removed.
 *
 * 🔴 A REMOVED RUN ONLY COLLAPSES THE NUMBERING AT A CHAIN'S EDGE OR BESIDE AN EXPANDABLE
 * SEGMENT. An interior run with ordinary residues on both sides leaves a HOLE in `res_id` on
 * purpose - the chain really is broken there and the numbering says so - so "renumber what is
 * left" is the wrong reading and produces a chain that claims to be continuous.
 *
 * 🔴 AND THE RESIDUES THAT BECOME NEIGHBOURS ARE RE-BONDED ONLY WHERE SOMETHING COLLAPSED
 * BETWEEN THEM. `collapsedKept[next] > collapsedKept[prev]` is the test, and it is why the
 * number of collapsed residues before each atom has to survive the slice. Measured: removing
 * the re-bond entirely turns the gate red, so the call is live - but forcing the test TRUE
 * changes nothing on any case built, because the extra pairs it admits are consecutive
 * residues that the polymer bonds already joined and `bondFlankingResidues` declines a bond it
 * finds present. The guard saves work rather than changing the answer.
 *
 * 🔴 AND THE COPY'S TOKEN IDS ARE TRANSIENT. `addGlobalTokenIdAnnotation` runs again at the end
 * and renumbers everything, so `nextCopyTokenId` only ever reaches the output through
 * `insertion_source_idx` - which is -1 at inference anyway.
 *
 * 🔴 AND THE TRAINING BRANCH OF THAT LINE IS NOT PORTED FAITHFULLY, DELIBERATELY. The reference
 * reads `motif.token_id[s]` two lines AFTER replacing `motif.token_id` with a fresh empty array,
 * so at `isInference: false` it writes `undefined` into every `insertion_source_idx`. This reads
 * the original token id instead. Nothing here runs that path - it is inference-only - and
 * reproducing a read of a cleared array would be porting a defect rather than a convention.
 */
inline void unindexFlaggedTokens(AtomArray& a, bool isInference = true) {
  const size_t n = a.n();
  auto idxIt = a.ann.ints.find("condition_index_1_residue");
  vector<int> cIdx(n, 1);
  if (idxIt != a.ann.ints.end() && idxIt->second.size() == n) cIdx = idxIt->second;
  bool anyUnindexed = false;
  for (size_t i = 0; i < n && !anyUnindexed; ++i) anyUnindexed = !cIdx[i];

  if (!anyUnindexed) {
    a.insertionSourceIdx.assign(n, -1);
    a.isUnindexedSource.assign(n, 0);
    addGlobalTokenIdAnnotation(a);
    addGlobalAtomIdAnnotation(a);
    return;
  }

  if (!a.ann.ints.count("condition_index-group_1_token")) {
    a.ann.ints["condition_index-group_1_token"] = defaultIndexGroups(a);
  }
  const vector<int> indexGroups = a.ann.ints["condition_index-group_1_token"];

  std::map<string, int64_t> nextFreeResId;
  for (size_t i = 0; i < n; ++i) {
    const string& cid = a.ids.chainIid[i];
    const int64_t cand = (int64_t)a.site.resId[i] + 1;
    auto it = nextFreeResId.find(cid);
    if (it == nextFreeResId.end() || cand > it->second) {
      nextFreeResId[cid] = cand;
    }
  }
  int64_t nextCopyTokenId = 0;
  for (size_t i = 0; i < n; ++i) nextCopyTokenId = std::max<int64_t>(nextCopyTokenId, (int64_t)a.tokenId[i] + 1);

  std::set<int> unindexedGroupIds;
  for (size_t i = 0; i < n; ++i) if (!cIdx[i]) unindexedGroupIds.insert(indexGroups[i]);

  vector<AtomArray> slices;
  for (const int gid : unindexedGroupIds) {
    vector<int> members;
    for (size_t i = 0; i < n; ++i) if (!cIdx[i] && indexGroups[i] == gid) members.push_back((int)i);
    AtomArray motif = slice(a, members);
    // upstream's `assert motif.is_polymer.all(), "Cannot unindex non-polymers!"`: a ligand or an ion in an
    // unindexed group is refused, on the spec path and the annotated-CIF path alike. Without it such a job was
    // designed, the ligand's atoms grafted by the insertion head as though they were a motif residue's
    // (ValidateBatchInvariants' atomized_must_be_indexed cannot catch it, upstream's or this port's: the 36
    // atom37 slots an atomised token does not fill are padded True, so its `any` is true however it is indexed)
    for (size_t i = 0; i < motif.n(); ++i) {
      if (motif.site.isPolymer[i]) continue;
      fprintf(stderr, "Cannot unindex non-polymers!\n");   // (upstream's sentence: the refusal gates compare it)
      exit(1);
    }

    vector<string> motifChains;
    for (size_t i = 0; i < motif.n(); ++i) {
      if (std::find(motifChains.begin(), motifChains.end(), motif.ids.chainIid[i]) ==
          motifChains.end()) {
        motifChains.push_back(motif.ids.chainIid[i]);
      }
    }
    for (const string& cid : motifChains) {
      int64_t minRes = INT32_MAX, maxRes = INT32_MIN;
      for (size_t i = 0; i < motif.n(); ++i) {
        if (motif.ids.chainIid[i] != cid) continue;
        minRes = std::min<int64_t>(minRes, motif.site.resId[i]);
        maxRes = std::max<int64_t>(maxRes, motif.site.resId[i]);
      }
      const int64_t offset = nextFreeResId[cid] - minRes;
      for (size_t i = 0; i < motif.n(); ++i) {
        if (motif.ids.chainIid[i] != cid) continue;
        const int64_t nr = (int64_t)motif.site.resId[i] + offset;
        if (nr < (int64_t)INT32_MIN || nr > (int64_t)INT32_MAX) {
          throw std::runtime_error("unindexFlaggedTokens: copied residue index overflow");
        }
        motif.site.resId[i] = (int)nr;
      }
      nextFreeResId[cid] = maxRes + offset + 2;
    }

    const vector<int> rb = cif::residueSegments(motif.site);
    motif.insertionSourceIdx.assign(motif.n(), -1);
    vector<int> newTok(motif.n(), 0);
    for (size_t r = 0; r + 1 < rb.size(); ++r) {
      const int s = rb[r], e = rb[r + 1];
      const int srcTok = isInference ? -1 : motif.tokenId[s];
      if (nextCopyTokenId > (int64_t)INT32_MAX) {
        throw std::runtime_error("unindexFlaggedTokens: token id overflow");
      }
      for (int i = s; i < e; ++i) { motif.insertionSourceIdx[i] = srcTok; newTok[i] = (int)nextCopyTokenId; }
      ++nextCopyTokenId;
    }
    motif.tokenId = newTok;
    slices.push_back(std::move(motif));
  }
  const AtomArray unindexed = concat(slices);

  const vector<int> rbOrig = cif::residueSegments(a.site);
  const size_t nResOrig = rbOrig.size() - 1;
  vector<uint8_t> isRemovedRes(nResOrig, 0), isExpandableRes(nResOrig, 0);
  vector<string> chainOfRes(nResOrig);
  auto segIt = a.ann.ints.find("annotation_expsegmin_1_residue");
  for (size_t r = 0; r < nResOrig; ++r) {
    const int s = rbOrig[r], e = rbOrig[r + 1];
    chainOfRes[r] = a.ids.chainIid[s];
    isExpandableRes[r] = segIt != a.ann.ints.end() && segIt->second[s] != -1;
    for (int i = s; i < e; ++i) if (!cIdx[i]) { isRemovedRes[r] = 1; break; }
  }

  vector<int> nCollapsedBefore(nResOrig, 0);
  vector<string> uniqueChains;
  for (const string& c : chainOfRes) {
    if (std::find(uniqueChains.begin(), uniqueChains.end(), c) == uniqueChains.end()) {
      uniqueChains.push_back(c);
    }
  }
  for (const string& cid : uniqueChains) {
    vector<int> inChain;
    for (size_t r = 0; r < nResOrig; ++r) if (chainOfRes[r] == cid) inChain.push_back((int)r);
    vector<uint8_t> collapse(inChain.size());
    for (size_t m = 0; m < inChain.size(); ++m) collapse[m] = isRemovedRes[inChain[m]];
    size_t k = 0;
    while (k < inChain.size()) {
      if (!isRemovedRes[inChain[k]]) { ++k; continue; }
      const size_t runStart = k;
      while (k < inChain.size() && isRemovedRes[inChain[k]]) ++k;
      const size_t runStop = k;
      const bool atBoundary = runStart == 0 || runStop == inChain.size();
      const bool adjExpandable = !atBoundary && (isExpandableRes[inChain[runStart - 1]] ||
                                                 isExpandableRes[inChain[runStop]]);
      if (!atBoundary && !adjExpandable) {
        for (size_t m = runStart; m < runStop; ++m) collapse[m] = 0;
      }
    }
    int cum = 0;
    for (size_t m = 0; m < inChain.size(); ++m) {
      nCollapsedBefore[inChain[m]] = cum;
      if (collapse[m]) ++cum;
    }
  }

  vector<int> collapsedBeforeAtom(n, 0);
  vector<uint8_t> tokenToUnindex(n, 0);
  for (size_t r = 0; r < nResOrig; ++r) {
    const int s = rbOrig[r], e = rbOrig[r + 1];
    for (int i = s; i < e; ++i) {
      collapsedBeforeAtom[i] = nCollapsedBefore[r];
      tokenToUnindex[i] = isRemovedRes[r];
      if (!isRemovedRes[r]) {
        const int64_t nr = (int64_t)a.site.resId[i] - (int64_t)nCollapsedBefore[r];
        if (nr < (int64_t)INT32_MIN || nr > (int64_t)INT32_MAX) {
          throw std::runtime_error("unindexFlaggedTokens: collapsed residue index overflow");
        }
        a.site.resId[i] = (int)nr;
      }
    }
  }

  vector<int> indexedKeep, collapsedKept;
  for (size_t i = 0; i < n; ++i) {
    if (!tokenToUnindex[i]) { indexedKeep.push_back((int)i); collapsedKept.push_back(collapsedBeforeAtom[i]); }
  }
  AtomArray indexedArr = slice(a, indexedKeep);
  const vector<int> rb = cif::residueSegments(indexedArr.site);
  for (size_t r = 0; r + 1 < rb.size() - 1; ++r) {
    const int sPrev = rb[r], sNext = rb[r + 1];
    if (indexedArr.ids.chainIid[sPrev] == indexedArr.ids.chainIid[sNext] &&
        (int64_t)indexedArr.site.resId[sNext] - (int64_t)indexedArr.site.resId[sPrev] == 1 &&
        collapsedKept[sNext] > collapsedKept[sPrev]) {
      bondFlankingResidues(indexedArr, (int)r, (int)r + 1, rb);
    }
  }
  computeWithinChainSourceResIdx(indexedArr);
  indexedArr.insertionSourceIdx.assign(indexedArr.n(), -1);

  a = concat({indexedArr, unindexed});
  vector<int>& fullGrp = a.ann.ints["condition_index-group_1_token"];
  const vector<int>& fullIdx = a.ann.ints["condition_index_1_residue"];
  int64_t maxIdxGrp = INT32_MIN, minUnidxGrp = INT32_MAX;
  bool sawIdx = false;
  for (size_t i = 0; i < a.n(); ++i) {
    if (fullIdx[i]) { maxIdxGrp = std::max<int64_t>(maxIdxGrp, fullGrp[i]); sawIdx = true; }
    else minUnidxGrp = std::min<int64_t>(minUnidxGrp, fullGrp[i]);
  }
  const int64_t shift = (sawIdx ? maxIdxGrp : -1) - minUnidxGrp + 1;
  for (size_t i = 0; i < a.n(); ++i) {
    if (fullIdx[i]) continue;
    const int64_t ng = (int64_t)fullGrp[i] + shift;
    if (ng < (int64_t)INT32_MIN || ng > (int64_t)INT32_MAX) {
      throw std::runtime_error("unindexFlaggedTokens: index group overflow");
    }
    fullGrp[i] = (int)ng;
  }

  a.isUnindexedSource.assign(a.n(), 0);
  addGlobalTokenIdAnnotation(a);
  addGlobalAtomIdAnnotation(a);
  ensureChemicalFlags(a);
}

/**
 * `centerAndFeaturizeCentroid`: the structure is centred, and the centroid of everything the
 * conditioning does NOT place is reported.
 *
 * 🔴 THE CENTRE IS TAKEN OVER THE CONDITIONED ATOMS WHERE THERE ARE ANY, AND OVER ALL OF THEM
 * WHERE THERE ARE NONE. `if (anyCoordCond && !coordMask[i]) continue` is one line doing two
 * jobs, and reading it as "centre on the conditioned atoms" puts an unconditioned structure at
 * the origin of nothing.
 *
 * 🔴 AND THE SHIFT MOVES THE CONDITION COLUMNS TOO, or the conditioned coordinates would point
 * at where the structure used to be. Both `condition_coordinate_1_atom` and
 * `condition_ChainCentroid_1_atom`. Deleting that shift turns twelve of the gate's cases red;
 * the FINITE test guarding it does not, and cannot - `NaN - x` is `NaN`, so the guard is a
 * statement of intent rather than a rule, kept because the reference has it.
 *
 * 🔴 AND THE ANSWER IS A Float32Array IN THE REFERENCE, so the three sums are accumulated in
 * double and ROUNDED ONCE at the end. Keeping them double here drifts in the last place.
 */
struct Centroid {
  float v[3];
  // 🔴 AND THE CENTROID THIS SUBTRACTED, WHICH IS A DIFFERENT QUANTITY FROM `v` AND WAS BEING DISCARDED. `v` is
  // the `chain_centroid` FEATURE - the centroid of the atoms that are NOT coordinate-conditioned, taken on the
  // already-centred coordinates - and `shift` is the translation this function applied to everything the model
  // is conditioned on. The output has to undo that translation or a design lands in the centred frame, a
  // centroid away from the structure it was designed against (shared/rfd4p/output.js adds it back; upstream's
  // `3a7cda9d`), and until now no native port could, because this was the only place it existed. In DOUBLE,
  // because the writer prints three decimals and the page computes the add-back in double: rounded to float
  // here the two writers' files differ in the last place. The two can look alike - on a job whose
  // non-conditioned atoms happen to sit near the origin, `v` comes out close to `-shift` - which is exactly why
  // reading `v` as the shift is a mistake that a single job will not catch.
  double shift[3] = {0, 0, 0};
};
inline Centroid centerAndFeaturizeCentroid(AtomArray& a) {
  const size_t n = a.n();
  auto crdIt = a.ann.floats.find("condition_coordinate_1_atom");
  vector<double>* crd =
      crdIt != a.ann.floats.end() && crdIt->second.size() == n * 3 ? &crdIt->second : nullptr;
  vector<uint8_t> coordMask;
  bool anyCoordCond = false;
  if (crd) {
    coordMask.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
      if (std::isfinite((*crd)[i * 3]) && std::isfinite((*crd)[i * 3 + 1]) &&
          std::isfinite((*crd)[i * 3 + 2])) {
        coordMask[i] = 1;
        anyCoordCond = true;
      }
    }
  }
  double sx = 0, sy = 0, sz = 0;
  long count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (anyCoordCond && !coordMask[i]) continue;
    if (!std::isfinite(a.site.x[i]) || !std::isfinite(a.site.y[i]) || !std::isfinite(a.site.z[i])) {
      continue;
    }
    sx += a.site.x[i]; sy += a.site.y[i]; sz += a.site.z[i];
    ++count;
  }
  const double shx = count > 0 ? sx / count : 0.0;
  const double shy = count > 0 ? sy / count : 0.0;
  const double shz = count > 0 ? sz / count : 0.0;

  a.coordToBeNoisedX.resize(n);
  a.coordToBeNoisedY.resize(n);
  a.coordToBeNoisedZ.resize(n);
  for (size_t i = 0; i < n; ++i) {
    a.coordToBeNoisedX[i] = a.site.x[i] - shx;
    a.coordToBeNoisedY[i] = a.site.y[i] - shy;
    a.coordToBeNoisedZ[i] = a.site.z[i] - shz;
  }
  for (const char* key : {"condition_coordinate_1_atom", "condition_ChainCentroid_1_atom"}) {
    auto it = a.ann.floats.find(key);
    if (it == a.ann.floats.end() || it->second.size() != n * 3) continue;
    vector<double>& arr = it->second;
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(arr[i * 3]) || !std::isfinite(arr[i * 3 + 1]) ||
          !std::isfinite(arr[i * 3 + 2])) {
        continue;
      }
      arr[i * 3] -= shx; arr[i * 3 + 1] -= shy; arr[i * 3 + 2] -= shz;
    }
  }

  double ux = 0, uy = 0, uz = 0;
  long uCount = 0;
  bool anyNotCond = false;
  for (size_t i = 0; i < n; ++i) {
    if (anyCoordCond && coordMask[i]) continue;
    anyNotCond = true;
    if (!std::isfinite(a.coordToBeNoisedX[i]) || !std::isfinite(a.coordToBeNoisedY[i]) ||
        !std::isfinite(a.coordToBeNoisedZ[i])) {
      continue;
    }
    ux += a.coordToBeNoisedX[i]; uy += a.coordToBeNoisedY[i]; uz += a.coordToBeNoisedZ[i];
    ++uCount;
  }
  Centroid out;
  out.shift[0] = shx; out.shift[1] = shy; out.shift[2] = shz;
  if (anyNotCond && uCount > 0) {
    out.v[0] = (float)(ux / uCount);
    out.v[1] = (float)(uy / uCount);
    out.v[2] = (float)(uz / uCount);
  } else {
    out.v[0] = out.v[1] = out.v[2] = NAN;
  }
  return out;
}

/**
 * `addSupportsLocalLatentAnnotation`: a residue carries a local latent when its name has one,
 * it is not atomised, and nothing in its TOKEN is unindexed context.
 */
inline void addSupportsLocalLatentAnnotation(AtomArray& a) {
  const size_t n = a.n();
  auto idxIt = a.ann.ints.find("condition_index_1_residue");
  vector<uint8_t> unindexed(n, 0);
  if (idxIt != a.ann.ints.end() && idxIt->second.size() == n) {
    for (size_t i = 0; i < n; ++i) unindexed[i] = idxIt->second[i] ? 0 : 1;
  }
  vector<uint8_t> inContext(n, 0);
  const vector<int> tokens = tokenStarts(a);
  for (size_t t = 0; t + 1 < tokens.size(); ++t) {
    const int s = tokens[t], e = tokens[t + 1];
    bool any = false;
    for (int i = s; i < e && !any; ++i) any = unindexed[i] != 0;
    if (any) for (int i = s; i < e; ++i) inContext[i] = 1;
  }
  a.supportsLocalLatent.assign(n, 0);
  const bool hasAtomize = a.atomize.size() == n;
  const string* lastRes = nullptr;
  bool hasLatent = false;
  for (size_t i = 0; i < n; ++i) {
    const string& rn = a.site.resName[i];
    if (!lastRes || *lastRes != rn) {
      lastRes = &rn;
      hasLatent = localLatentResidues().count(rn) > 0;
    }
    a.supportsLocalLatent[i] = hasLatent && !(hasAtomize && a.atomize[i]) && !inContext[i];
  }
}

/** `ATOM37_KEY_TO_SLOT`: `<residue>|<atom>` to its slot, with every standard amino acid's
 *  atoms ALSO reachable under `UNK` - a residue nobody identified still has a backbone. */
inline const std::map<string, int>& atom37KeyToSlot() {
  static const std::map<string, int> m = [] {
    std::map<string, int> out;
    for (size_t t = 0; t < tables::TOKENS.size(); ++t) {
      const string res = tables::TOKENS[t];
      if (res == "<M>" || !localLatentResidues().count(res)) continue;
      for (int slot = 0; slot < 37; ++slot) {
        string atom = tables::TOKEN_ATOMS[t][slot];
        while (!atom.empty() && std::isspace((unsigned char)atom.front())) atom.erase(atom.begin());
        while (!atom.empty() && std::isspace((unsigned char)atom.back())) atom.pop_back();
        if (atom.empty()) continue;
        out.emplace(res + "|" + atom, slot);
        if (tables::STANDARD_AA.count(res)) out.emplace("UNK|" + atom, slot);
      }
    }
    return out;
  }();
  return m;
}

/**
 * `buildAtom37Slots`: each atom's slot, or -1 where the layout has no place for it.
 *
 * 🔴 AN ATOMISED ATOM IS SLOT 1 WHATEVER IT IS. It is its own token and sits where a CA would,
 * so the lookup is skipped entirely - a port that looked its name up would give a ligand's
 * carbon the slot some amino acid happens to use for that name.
 */
inline vector<int> buildAtom37Slots(const AtomArray& a) {
  struct ResAtomTable {
    enum : size_t { kCap = 64 };  // >= 37 slots, power of 2
    uint32_t keys[kCap];
    int8_t vals[kCap];
    std::unordered_map<string, int> fallback;
    bool hasFallback = false;

    ResAtomTable() {
      std::memset(keys, 0, sizeof(keys));
      std::memset(vals, -1, sizeof(vals));
    }
    void emplace(std::string_view atom, int slot) {
      const uint32_t pk = atoms_detail::packAtom4(atom);
      if (pk == 0u) {
        hasFallback = true;
        fallback.emplace(string(atom), slot);
        return;
      }
      size_t p = ((pk * 2654435761u) >> 26) & (kCap - 1u);
      while (keys[p] != 0u) {
        if (keys[p] == pk) return;
        p = (p + 1u) & (kCap - 1u);
      }
      keys[p] = pk;
      vals[p] = (int8_t)slot;
    }
    int lookup(std::string_view atom) const noexcept {
      const uint32_t pk = atoms_detail::packAtom4(atom);
      if (pk != 0u) {
        size_t p = ((pk * 2654435761u) >> 26) & (kCap - 1u);
        while (keys[p] != 0u) {
          if (keys[p] == pk) return vals[p];
          p = (p + 1u) & (kCap - 1u);
        }
        return -1;
      }
      if (!hasFallback) return -1;
      const auto it = fallback.find(string(atom));
      return it != fallback.end() ? it->second : -1;
    }
  };
  static const std::unordered_map<string, ResAtomTable> kByRes = [] {
    std::unordered_map<string, ResAtomTable> m;
    for (size_t t = 0; t < tables::TOKENS.size(); ++t) {
      const string res = tables::TOKENS[t];
      if (res == "<M>" || !localLatentResidues().count(res)) continue;
      auto& resTbl = m[res];
      const bool isStdAa = atoms_detail::isStdAaRes(res);
      auto* unkTbl = isStdAa ? &m["UNK"] : nullptr;
      for (int slot = 0; slot < 37; ++slot) {
        std::string_view atom = tables::TOKEN_ATOMS[t][slot];
        size_t lo = 0, hi = atom.size();
        while (lo < hi && std::isspace((unsigned char)atom[lo])) ++lo;
        while (hi > lo && std::isspace((unsigned char)atom[hi - 1])) --hi;
        if (lo == hi) continue;
        atom = atom.substr(lo, hi - lo);
        resTbl.emplace(atom, slot);
        if (unkTbl) unkTbl->emplace(atom, slot);
      }
    }
    return m;
  }();
  const size_t n = a.n();
  vector<int> slots(n, -1);
  int* slotsPtr = slots.data();
  const bool hasAtomize = a.atomize.size() == n;
  const uint8_t* atomizePtr = hasAtomize ? a.atomize.data() : nullptr;
  const string* lastRes = nullptr;
  const ResAtomTable* lastTbl = nullptr;
  for (size_t i = 0; i < n; ++i) {
    if (atomizePtr && atomizePtr[i]) { slotsPtr[i] = 1; continue; }
    const string& res = a.site.resName[i];
    if (!lastRes || *lastRes != res) {
      const auto rit = kByRes.find(res);
      lastRes = &res;
      lastTbl = (rit != kByRes.end()) ? &rit->second : nullptr;
    }
    if (!lastTbl) continue;
    const string& raw = a.site.atomName[i];
    size_t lo = 0, hi = raw.size();
    while (lo < hi && std::isspace((unsigned char)raw[lo])) ++lo;
    while (hi > lo && std::isspace((unsigned char)raw[hi - 1])) --hi;
    if (hi > lo) slotsPtr[i] = lastTbl->lookup(std::string_view(raw.data() + lo, hi - lo));
  }
  return slots;
}

/** `BOND_TYPE_TO_ORDER`: 🔴 a QUADRUPLE bond is order ONE and a COORDINATION bond is order
 *  FOUR. Not a transcription slip - the table is the reference's, and the obvious reading of
 *  either name gives the other's number. */
inline int bondTypeToOrder(int bt) {
  switch (bt) {
    case tables::BT_DOUBLE: case tables::BT_AROMATIC_DOUBLE: return 2;
    case tables::BT_TRIPLE: case tables::BT_AROMATIC_TRIPLE: return 3;
    case tables::BT_COORDINATION: return 4;
    default: return 1;
  }
}
inline bool bondTypeIsAromatic(int bt) {
  return bt == tables::BT_AROMATIC_SINGLE || bt == tables::BT_AROMATIC_DOUBLE ||
         bt == tables::BT_AROMATIC_TRIPLE || bt == tables::BT_AROMATIC;
}

/**
 * `computeTokenPathLengths`: a BFS from every source over the token graph.
 *
 * 🔴 ZERO MEANS "NOT REACHED" AND ALSO "ITSELF", because only `d > 0` is written. The matrix
 * starts zeroed and an unreachable pair keeps that zero, so a port that wrote -1 for
 * unreachable would be reporting something the model has never been shown.
 */
inline vector<int16_t> computeTokenPathLengths(const vector<int>& tok1, const vector<int>& tok2,
                                               const vector<int>& sources, int cutoff = 64) {
  if (tok1.size() != tok2.size())
    throw std::runtime_error("computeTokenPathLengths: tok1 and tok2 length mismatch");
  if (cutoff < 0 || cutoff >= INT16_MAX)
    throw std::runtime_error("computeTokenPathLengths: cutoff out of range [0, INT16_MAX - 1]");
  const size_t nSources = sources.size();
  if (nSources > 0 && nSources > (SIZE_MAX / sizeof(int16_t)) / nSources)
    throw std::runtime_error("computeTokenPathLengths: sources matrix size overflows");
  if (nSources > (size_t)INT_MAX)
    throw std::runtime_error("computeTokenPathLengths: too many sources");
  if (tok1.size() > (size_t)(INT_MAX / 2))
    throw std::runtime_error("computeTokenPathLengths: edge count overflows CSR adjacency");
  int maxNode = 0;
  for (const int v : tok1) {
    if (v < 0) throw std::runtime_error("computeTokenPathLengths: negative token index in tok1");
    maxNode = std::max(maxNode, v);
  }
  for (const int v : tok2) {
    if (v < 0) throw std::runtime_error("computeTokenPathLengths: negative token index in tok2");
    maxNode = std::max(maxNode, v);
  }
  for (const int v : sources) {
    if (v < 0) throw std::runtime_error("computeTokenPathLengths: negative token index in sources");
    maxNode = std::max(maxNode, v);
  }
  if (maxNode == INT_MAX)
    throw std::runtime_error("computeTokenPathLengths: token index INT_MAX overflows node count");
  vector<int16_t> dist(nSources * nSources, 0);
  if (nSources == 0 || tok1.empty()) return dist;
  const size_t nNodes = (size_t)maxNode + 1;

  // Compact CSR adjacency: one flat array, zero per-node heap allocations.
  vector<int> head(nNodes + 1, 0);
  for (size_t i = 0; i < tok1.size(); ++i) {
    ++head[(size_t)tok1[i] + 1];
    ++head[(size_t)tok2[i] + 1];
  }
  for (size_t u = 0; u < nNodes; ++u) head[u + 1] += head[u];
  vector<int> adj((size_t)head[nNodes]);
  {
    vector<int> cur(head.begin(), head.begin() + (ptrdiff_t)nNodes);
    for (size_t i = 0; i < tok1.size(); ++i) {
      const int u = tok1[i], v = tok2[i];
      adj[(size_t)cur[(size_t)u]++] = v;
      adj[(size_t)cur[(size_t)v]++] = u;
    }
  }

  // Linked list mapping each graph node to every source index sitting at that node (handles duplicate sources).
  vector<int> srcHead(nNodes, -1), srcNext(nSources, -1);
  for (size_t s = 0; s < nSources; ++s) {
    const int u = sources[s];
    srcNext[s] = srcHead[(size_t)u];
    srcHead[(size_t)u] = (int)s;
  }

  // O(V + E) connected components: any distinct pair in the same component with shortest path > cutoff
  // gets (cutoff + 1), while different components stay 0. This lets each source run a depth-capped BFS!
  vector<int> compId(nNodes, -1), queue(nNodes);
  int nComps = 0;
  for (size_t s = 0; s < nSources; ++s) {
    const int root = sources[s];
    if (compId[(size_t)root] != -1) continue;
    const int cid = nComps++;
    compId[(size_t)root] = cid;
    size_t qh = 0, qt = 0;
    queue[qt++] = root;
    while (qh < qt) {
      const int u = queue[qh++];
      const int e0 = head[(size_t)u], e1 = head[(size_t)u + 1];
      for (int e = e0; e < e1; ++e) {
        const int v = adj[(size_t)e];
        if (compId[(size_t)v] == -1) { compId[(size_t)v] = cid; queue[qt++] = v; }
      }
    }
  }

  vector<vector<int>> compSources((size_t)nComps);
  for (size_t s = 0; s < nSources; ++s) compSources[(size_t)compId[(size_t)sources[s]]].push_back((int)s);

  const int16_t farVal = (int16_t)(cutoff + 1);
  vector<int16_t> compTmpl;
  for (int cid = 0; cid < nComps; ++cid) {
    const auto& cs = compSources[(size_t)cid];
    if (cs.size() <= 1) continue;
    if (cs.size() >= 4) {
      compTmpl.assign(nSources, 0);
      for (int t : cs) compTmpl[(size_t)t] = farVal;
      for (int s : cs) {
        int16_t* row = dist.data() + (size_t)s * nSources;
        std::memcpy(row, compTmpl.data(), nSources * sizeof(int16_t));
        for (int t = srcHead[(size_t)sources[(size_t)s]]; t != -1; t = srcNext[(size_t)t]) row[(size_t)t] = 0;
      }
    } else {
      for (int s : cs) {
        int16_t* row = dist.data() + (size_t)s * nSources;
        const int u0 = sources[(size_t)s];
        for (int t : cs) {
          if (sources[(size_t)t] != u0) row[(size_t)t] = farVal;
        }
      }
    }
  }

  if (cutoff <= 0) return dist;

  // Level-by-level timestamped BFS from each unique source node (no depth[] array, zero O(V) clears per source).
  vector<uint32_t> visStamp(nNodes, 0);
  vector<int> nodeDone(nNodes, -1);
  uint32_t stamp = 0;
  const int* headPtr = head.data();
  const int* adjPtr = adj.data();
  const int* srcHeadPtr = srcHead.data();
  const int* srcNextPtr = srcNext.data();
  int* qPtr = queue.data();
  uint32_t* stampPtr = visStamp.data();
  for (int cid = 0; cid < nComps; ++cid) {
    const auto& cs = compSources[(size_t)cid];
    if (cs.size() <= 1) continue;
    for (const int s : cs) {
      const int root = sources[(size_t)s];
      int16_t* row = dist.data() + (size_t)s * nSources;
      if (nodeDone[(size_t)root] != -1) {
        std::memcpy(row, dist.data() + (size_t)nodeDone[(size_t)root] * nSources,
                    nSources * sizeof(int16_t));
        continue;
      }
      nodeDone[(size_t)root] = s;
      if (++stamp == 0) {
        std::fill(visStamp.begin(), visStamp.end(), 0);
        stamp = 1;
      }
      stampPtr[(size_t)root] = stamp;
      size_t qh = 0, qt = 0;
      qPtr[qt++] = root;
      for (int nd = 1; nd <= cutoff && qh < qt; ++nd) {
        const size_t levelEnd = qt;
        const int16_t nd16 = (int16_t)nd;
        while (qh < levelEnd) {
          const int u = qPtr[qh++];
          const int e0 = headPtr[(size_t)u], e1 = headPtr[(size_t)u + 1];
          for (int e = e0; e < e1; ++e) {
            const int v = adjPtr[(size_t)e];
            if (stampPtr[(size_t)v] != stamp) {
              stampPtr[(size_t)v] = stamp;
              qPtr[qt++] = v;
              int t = srcHeadPtr[(size_t)v];
              if (t != -1) {
                do {
                  row[(size_t)t] = nd16;
                  t = srcNextPtr[(size_t)t];
                } while (t != -1);
              }
            }
          }
        }
      }
    }
  }
  return dist;
}

/** The five token-level bond planes, each `[nTokens, nTokens]`. */
struct TokenBondFeatures {
  size_t n = 0;
  vector<uint8_t> bondMask, isAromatic;
  vector<int16_t> bondOrder, pathLength;
  vector<int8_t> canonical;
};

/**
 * `computeTokenBondFeatures`: the bond planes over the DIRECT tokens, then copied onto the
 * unindexed borrowers that point at them.
 *
 * 🔴 A BORROWER TOKEN COMPUTES NOTHING. Every plane is built over the tokens with no
 * `insertion_source_idx`, and a borrower's row is COPIED from the row of the token it came
 * from - within its own index group only. So the matrices are built at one size and written at
 * another, and getting that wrong gives a plausible matrix of the right shape.
 *
 * 🔴 AND AT INFERENCE THERE ARE NO BORROWERS, SO THAT COPY IS DEAD CODE HERE. `unindexFlaggedTokens`
 * writes `srcTok = isInference ? -1 : ...`, so every token's source is -1, `nDirect == nTotal`,
 * and deleting the borrower block leaves all twenty-nine cif cases green. It is kept because it is
 * the reference's, and recorded here so nobody reads its passing as evidence.
 *
 * 🔴 AND A BOND BETWEEN TWO POLYMER TOKENS IS SUPPRESSED ONCE IT IS DIRECTIONAL. `suppress`
 * clears `bond_mask`, `bond_order` and `is_aromatic` for exactly the pairs
 * `canonical_polymer_ordering` describes - the backbone is told to the model as an ORDER, not
 * as a bond, and leaving both in says the same thing twice.
 *
 * 🔴 AND THE PATH LENGTHS ARE MEASURED OVER A GRAPH WITH INVENTED NODES IN IT.
 * `_fill_res_id_gaps` threads `gap - 1` virtual tokens through an unbonded `res_id` gap, so two
 * residues numbered ten apart are ten steps apart rather than unreachable. They exist only for
 * the BFS and never appear in the output.
 */
inline TokenBondFeatures computeTokenBondFeatures(const AtomArray& a, int pathLengthCutoff = 64,
                                                  bool fillResIdGaps = true) {
  const size_t nAtoms = a.n();
  const vector<int> tokenBounds = tokenStarts(a);
  const size_t nTotal = tokenBounds.empty() ? 0 : tokenBounds.size() - 1;
  TokenBondFeatures out;
  out.n = nTotal;
  out.bondMask.assign(nTotal * nTotal, 0);
  out.isAromatic.assign(nTotal * nTotal, 0);
  out.bondOrder.assign(nTotal * nTotal, 0);
  out.pathLength.assign(nTotal * nTotal, 0);
  out.canonical.assign(nTotal * nTotal, 0);
  if (nTotal == 0) return out;

  vector<int> atomToToken(nAtoms, 0);
  for (size_t t = 0; t < nTotal; ++t) {
    for (int i = tokenBounds[t]; i < tokenBounds[t + 1]; ++i) atomToToken[i] = (int)t;
  }
  const bool hasInsSrc = a.insertionSourceIdx.size() == nAtoms;
  const int* insSrcPtr = hasInsSrc ? a.insertionSourceIdx.data() : nullptr;
  vector<int> srcPerTok(nTotal);
  vector<uint8_t> isTokWithSrc(nTotal);
  vector<int> globalToDirect(nTotal, -1), directToGlobal;
  directToGlobal.reserve(nTotal);
  size_t nDirect = 0;
  for (size_t t = 0; t < nTotal; ++t) {
    srcPerTok[t] = insSrcPtr ? insSrcPtr[tokenBounds[t]] : -1;
    isTokWithSrc[t] = srcPerTok[t] != -1;
    if (!isTokWithSrc[t]) {
      globalToDirect[t] = (int)nDirect++;
      directToGlobal.push_back((int)t);
    }
  }
  vector<int> toksWithSrc, srcToks;
  for (size_t t = 0; t < nTotal; ++t) {
    if (!isTokWithSrc[t]) continue;
    const int src = srcPerTok[t];
    if (src < 0 || (size_t)src >= nTotal || globalToDirect[(size_t)src] < 0) {
      throw std::runtime_error("computeTokenBondFeatures: invalid insertionSourceIdx");
    }
    toksWithSrc.push_back((int)t);
    srcToks.push_back(globalToDirect[(size_t)src]);
  }

  vector<int> idxGrp;
  auto grpIt = a.ann.ints.find("condition_index-group_1_token");
  idxGrp = grpIt != a.ann.ints.end() && grpIt->second.size() == nAtoms ? grpIt->second
                                                                      : defaultIndexGroups(a);
  vector<int> tokGroups(nTotal);
  for (size_t t = 0; t < nTotal; ++t) tokGroups[t] = idxGrp[tokenBounds[t]];

  vector<uint8_t> isDirectAtom(nAtoms, 0);
  for (size_t t = 0; t < nTotal; ++t) {
    if (isTokWithSrc[t]) continue;
    for (int i = tokenBounds[t]; i < tokenBounds[t + 1]; ++i) isDirectAtom[i] = 1;
  }

  auto validBond = [&](const cif::Bond& b) {
    return b.u >= 0 && (size_t)b.u < nAtoms && b.v >= 0 && (size_t)b.v < nAtoms;
  };
  vector<int> edgeTok1, edgeTok2, edgeBt, edgeAtom1, edgeAtom2;
  edgeTok1.reserve(a.bonds.size());
  edgeTok2.reserve(a.bonds.size());
  edgeBt.reserve(a.bonds.size());
  edgeAtom1.reserve(a.bonds.size());
  edgeAtom2.reserve(a.bonds.size());
  for (const cif::Bond& b : a.bonds) {
    if (!validBond(b)) continue;
    if (!isDirectAtom[b.u] || !isDirectAtom[b.v]) continue;
    const int d1 = globalToDirect[(size_t)atomToToken[b.u]];
    const int d2 = globalToDirect[(size_t)atomToToken[b.v]];
    if (d1 < 0 || d2 < 0 || d1 == d2) continue;
    edgeTok1.push_back(d1); edgeTok2.push_back(d2); edgeBt.push_back(b.type);
    edgeAtom1.push_back(b.u); edgeAtom2.push_back(b.v);
  }

  const bool allDirect = (nDirect == nTotal);
  vector<uint8_t> dMaskBuf, dAromBuf;
  vector<int16_t> dOrderBuf;
  vector<int8_t> dCanonBuf;
  uint8_t* dMaskPtr = out.bondMask.data();
  uint8_t* dAromPtr = out.isAromatic.data();
  int16_t* dOrderPtr = out.bondOrder.data();
  int8_t* dCanonPtr = out.canonical.data();
  if (!allDirect) {
    dMaskBuf.assign(nDirect * nDirect, 0);
    dAromBuf.assign(nDirect * nDirect, 0);
    dOrderBuf.assign(nDirect * nDirect, 0);
    dCanonBuf.assign(nDirect * nDirect, 0);
    dMaskPtr = dMaskBuf.data();
    dAromPtr = dAromBuf.data();
    dOrderPtr = dOrderBuf.data();
    dCanonPtr = dCanonBuf.data();
  }
  for (size_t e = 0; e < edgeTok1.size(); ++e) {
    const int t1 = edgeTok1[e], t2 = edgeTok2[e];
    const int16_t ord = (int16_t)bondTypeToOrder(edgeBt[e]);
    const size_t idx12 = (size_t)t1 * nDirect + (size_t)t2;
    const size_t idx21 = (size_t)t2 * nDirect + (size_t)t1;
    dMaskPtr[idx12] = dMaskPtr[idx21] = 1;
    if (dOrderPtr[idx12] == 0 || ord < dOrderPtr[idx12]) dOrderPtr[idx12] = ord;
    if (dOrderPtr[idx21] == 0 || ord < dOrderPtr[idx21]) dOrderPtr[idx21] = ord;
    if (bondTypeIsAromatic(edgeBt[e])) {
      dAromPtr[idx12] = dAromPtr[idx21] = 1;
    }
  }

  vector<int> directTokStarts, directTokGroups;
  directTokStarts.reserve(nDirect);
  directTokGroups.reserve(nDirect);
  for (size_t t = 0; t < nTotal; ++t) {
    if (isTokWithSrc[t]) continue;
    directTokStarts.push_back(tokenBounds[t]);
    directTokGroups.push_back(tokGroups[t]);
  }
  vector<uint8_t> isPoly(nDirect);
  for (size_t t = 0; t < nDirect; ++t) {
    isPoly[t] = !(a.atomize.size() == nAtoms && a.atomize[directTokStarts[t]]);
  }
  // `token_type` is not set until the batch is built, so every token reads PROTEIN - which is
  // also the reference's fallback, and makes `isCanonical` uniformly true.
  vector<int> resIdPerDirect(nDirect), molPerDirect(nDirect);
  for (size_t t = 0; t < nDirect; ++t) {
    resIdPerDirect[t] = a.site.resId[directTokStarts[t]];
    molPerDirect[t] = a.ids.moleculeIid[directTokStarts[t]];
  }

  auto segIt = a.ann.ints.find("annotation_expsegmin_1_residue");
  vector<uint8_t> standsIn(nAtoms, 0);
  bool anyStandsIn = false;
  if (segIt != a.ann.ints.end() && segIt->second.size() == nAtoms) {
    for (size_t i = 0; i < nAtoms; ++i) {
      standsIn[i] = segIt->second[i] != -1;
      anyStandsIn = anyStandsIn || standsIn[i];
    }
  }
  auto leavingEntering = [&](int i) {
    std::pair<string, string> p = cif::polymerizationAtoms(a.site.resName[i], a.site.chainType[i]);
    if (p.first.empty() && p.second.empty()) p = {"C", "N"};
    return std::pair<bool, bool>{a.site.atomName[i] == p.first || standsIn[i],
                                 a.site.atomName[i] == p.second || standsIn[i]};
  };

  vector<std::pair<int, int>> suppressedEdges;
  suppressedEdges.reserve(edgeTok1.size());
  for (size_t e = 0; e < edgeTok1.size(); ++e) {
    const int a1 = edgeAtom1[e], a2 = edgeAtom2[e];
    const int t1 = edgeTok1[e], t2 = edgeTok2[e];
    const auto [leaves1, enters1] = leavingEntering(a1);
    const auto [leaves2, enters2] = leavingEntering(a2);
    bool fwd = leaves1 && enters2;
    bool rev = leaves2 && enters1;
    if (anyStandsIn && standsIn[a1] && standsIn[a2]) {
      const bool sameMol = molPerDirect[t1] == molPerDirect[t2];
      const bool closesRing = sameMol && std::llabs((int64_t)resIdPerDirect[t1] - (int64_t)resIdPerDirect[t2]) > 1;
      const bool tok1Upstream = (t1 < t2) != closesRing;
      fwd = tok1Upstream;
      rev = !tok1Upstream;
    }
    auto direct = [&](int up, int dn) {
      dCanonPtr[(size_t)dn * nDirect + (size_t)up] = 1;
      dCanonPtr[(size_t)up * nDirect + (size_t)dn] = -1;
      suppressedEdges.emplace_back(up, dn);
    };
    if (fwd) direct(t1, t2);
    if (rev) direct(t2, t1);
  }

  // Only pairs touched by an edge can have non-zero entries; apply group/polymer filtering in O(E).
  for (size_t e = 0; e < edgeTok1.size(); ++e) {
    const int t1 = edgeTok1[e], t2 = edgeTok2[e];
    const bool polyPoly = isPoly[(size_t)t1] && isPoly[(size_t)t2];
    const bool sameGroup = directTokGroups[(size_t)t1] == directTokGroups[(size_t)t2];
    const size_t idx12 = (size_t)t1 * nDirect + (size_t)t2;
    const size_t idx21 = (size_t)t2 * nDirect + (size_t)t1;
    if (!(polyPoly && sameGroup && dMaskPtr[idx12] == 1)) dCanonPtr[idx12] = 0;
    if (!(polyPoly && sameGroup && dMaskPtr[idx21] == 1)) dCanonPtr[idx21] = 0;
    if (!sameGroup) {
      dMaskPtr[idx12] = 0; dOrderPtr[idx12] = 0; dAromPtr[idx12] = 0;
      dMaskPtr[idx21] = 0; dOrderPtr[idx21] = 0; dAromPtr[idx21] = 0;
    }
  }
  for (const auto& [up, dn] : suppressedEdges) {
    if (isPoly[(size_t)up] && isPoly[(size_t)dn]) {
      const size_t idx12 = (size_t)up * nDirect + (size_t)dn;
      const size_t idx21 = (size_t)dn * nDirect + (size_t)up;
      dMaskPtr[idx12] = 0; dOrderPtr[idx12] = 0; dAromPtr[idx12] = 0;
      dMaskPtr[idx21] = 0; dOrderPtr[idx21] = 0; dAromPtr[idx21] = 0;
    }
  }

  vector<int> pathTok1 = edgeTok1, pathTok2 = edgeTok2, sources;
  sources.reserve(nDirect);
  for (size_t t = 0; t < nDirect; ++t) sources.push_back((int)t);

  if (fillResIdGaps) {
    const vector<int> resStarts = cif::residueSegments(a.site);
    const size_t nRes = resStarts.size() - 1;
    vector<int> atomToRes(nAtoms, 0);
    for (size_t r = 0; r < nRes; ++r) {
      for (int i = resStarts[r]; i < resStarts[r + 1]; ++i) atomToRes[i] = (int)r;
    }
    vector<int> comp(nRes);
    for (size_t r = 0; r < nRes; ++r) comp[r] = (int)r;
    auto findComp = [&](int x) {
      while (comp[x] != x) { comp[x] = comp[comp[x]]; x = comp[x]; }
      return x;
    };
    auto unionComp = [&](int x, int y) {
      const int rx = findComp(x), ry = findComp(y);
      if (rx != ry) comp[ry] = rx;
    };
    for (const cif::Bond& b : a.bonds) {
      if (!validBond(b)) continue;
      unionComp(atomToRes[b.u], atomToRes[b.v]);
    }

    vector<int> resIds(nRes);
    std::map<int, std::map<string, vector<int>>> grpChainMembers;
    for (size_t r = 0; r < nRes; ++r) {
      const int s = resStarts[r];
      resIds[r] = a.site.resId[s];
      if (a.site.isPolymer[s]) grpChainMembers[idxGrp[s]][a.ids.chainIid[s]].push_back((int)r);
    }
    vector<int> allTok1, allTok2;
    allTok1.reserve(a.bonds.size());
    allTok2.reserve(a.bonds.size());
    for (const cif::Bond& b : a.bonds) {
      if (!validBond(b)) continue;
      const int t1 = atomToToken[b.u], t2 = atomToToken[b.v];
      if (t1 != t2) { allTok1.push_back(t1); allTok2.push_back(t2); }
    }
    int nextVirtual = (int)nTotal;
    for (auto& [grp, chainMap] : grpChainMembers) {
      (void)grp;
      for (auto& [cid, members] : chainMap) {
        (void)cid;
        std::stable_sort(members.begin(), members.end(),
                         [&](int x, int y) { return resIds[x] < resIds[y]; });
        for (size_t m = 0; m + 1 < members.size(); ++m) {
          const int prevRes = members[m], nextRes = members[m + 1];
          if (findComp(prevRes) == findComp(nextRes)) continue;
          const int64_t diff = (int64_t)resIds[nextRes] - (int64_t)resIds[prevRes];
          const int64_t gap = std::max<int64_t>(diff, 1);
          unionComp(prevRes, nextRes);
          const int nFillers = (int)std::min<int64_t>(
              gap - 1, std::min<int64_t>(std::max(pathLengthCutoff, 1), 32766));
          if (nFillers <= 0) continue;
          if (resStarts[prevRes + 1] != resStarts[nextRes]) continue;
          if (nFillers > INT_MAX - nextVirtual) {
            throw std::runtime_error("computeTokenBondFeatures: virtual gap token count overflow");
          }
          const int firstV = nextVirtual;
          for (int f = 0; f < nFillers - 1; ++f) {
            allTok1.push_back(nextVirtual + f);
            allTok2.push_back(nextVirtual + f + 1);
          }
          nextVirtual += nFillers;
          const int lastV = nextVirtual - 1;
          auto link = [&](int s, int e, bool exiting) -> int {
            if (e - s == 1 && a.site.resName[s] == "<M>") return s;
            std::pair<string, string> p =
                cif::polymerizationAtoms(a.site.resName[s], a.site.chainType[s]);
            if (p.first.empty() && p.second.empty()) p = {"C", "N"};
            const string& target = exiting ? p.first : p.second;
            int match = -1, count = 0;
            for (int i = s; i < e; ++i) if (a.site.atomName[i] == target) { match = i; ++count; }
            return count == 1 ? match : -1;
          };
          const int leftAtom = link(resStarts[prevRes], resStarts[prevRes + 1], true);
          const int rightAtom = link(resStarts[nextRes], resStarts[nextRes + 1], false);
          if (leftAtom >= 0) { allTok1.push_back(atomToToken[leftAtom]); allTok2.push_back(firstV); }
          if (rightAtom >= 0) { allTok1.push_back(lastV); allTok2.push_back(atomToToken[rightAtom]); }
        }
      }
    }
    pathTok1 = std::move(allTok1);
    pathTok2 = std::move(allTok2);
    sources.clear();
    for (size_t t = 0; t < nTotal; ++t) if (!isTokWithSrc[t]) sources.push_back((int)t);
  }

  vector<int16_t> dPath = computeTokenPathLengths(pathTok1, pathTok2, sources, pathLengthCutoff);
  bool multiGroups = false;
  if (nDirect > 1) {
    const int g0 = directTokGroups[0];
    for (size_t i = 1; i < nDirect; ++i) {
      if (directTokGroups[i] != g0) { multiGroups = true; break; }
    }
  }
  if (multiGroups) {
    for (size_t i = 0; i < nDirect; ++i) {
      const int gi = directTokGroups[i];
      int16_t* row = dPath.data() + i * nDirect;
      for (size_t j = 0; j < nDirect; ++j) {
        if (i == j || gi != directTokGroups[j]) row[j] = 0;
      }
    }
  }

  if (allDirect) {
    out.pathLength = std::move(dPath);
    return out;
  }
  bool contiguousDirect = true;
  for (size_t i = 0; i < nDirect; ++i) {
    if (directToGlobal[i] != (int)i) { contiguousDirect = false; break; }
  }
  if (contiguousDirect) {
    for (size_t i = 0; i < nDirect; ++i) {
      const size_t s = i * nDirect, d = i * nTotal;
      std::memcpy(out.bondMask.data() + d, dMaskPtr + s, nDirect * sizeof(uint8_t));
      std::memcpy(out.bondOrder.data() + d, dOrderPtr + s, nDirect * sizeof(int16_t));
      std::memcpy(out.isAromatic.data() + d, dAromPtr + s, nDirect * sizeof(uint8_t));
      std::memcpy(out.pathLength.data() + d, dPath.data() + s, nDirect * sizeof(int16_t));
      std::memcpy(out.canonical.data() + d, dCanonPtr + s, nDirect * sizeof(int8_t));
    }
  } else {
    for (size_t i = 0; i < nDirect; ++i) {
      const size_t gi = (size_t)directToGlobal[i];
      const size_t sRow = i * nDirect, dRow = gi * nTotal;
      for (size_t j = 0; j < nDirect; ++j) {
        const size_t gj = (size_t)directToGlobal[j];
        out.bondMask[dRow + gj] = dMaskPtr[sRow + j];
        out.bondOrder[dRow + gj] = dOrderPtr[sRow + j];
        out.isAromatic[dRow + gj] = dAromPtr[sRow + j];
        out.pathLength[dRow + gj] = dPath[sRow + j];
        out.canonical[dRow + gj] = dCanonPtr[sRow + j];
      }
    }
  }
  std::set<int> borrowerGroups;
  for (const int t : toksWithSrc) borrowerGroups.insert(tokGroups[t]);
  for (const int grp : borrowerGroups) {
    vector<int> grpToks, grpSrcs;
    for (size_t k = 0; k < toksWithSrc.size(); ++k) {
      if (tokGroups[toksWithSrc[k]] == grp) { grpToks.push_back(toksWithSrc[k]); grpSrcs.push_back(srcToks[k]); }
    }
    for (size_t i = 0; i < grpToks.size(); ++i) {
      for (size_t j = 0; j < grpToks.size(); ++j) {
        const size_t d = (size_t)grpToks[i] * nTotal + (size_t)grpToks[j];
        const size_t s = (size_t)grpSrcs[i] * nDirect + (size_t)grpSrcs[j];
        out.bondMask[d] = dMaskPtr[s]; out.bondOrder[d] = dOrderPtr[s];
        out.isAromatic[d] = dAromPtr[s]; out.pathLength[d] = dPath[s]; out.canonical[d] = dCanonPtr[s];
      }
    }
  }
  return out;
}

}  // namespace atoms
}  // namespace rfd4p
