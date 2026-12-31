// RoseTTAFold3's formal charges at a declared bond: atomworks 3.0.4's link chemistry on CCD graphs - af3-any-model's
// rf3_link_chemistry.py, line for line, and colabfold-js's link-chemistry.js twin for twin.
//
// atomworks 3.0.4 is what `pip install rc-foundry` (1.0.0, atomworks[ml]>=3.0.2,<3.1) installs. rf3 builds every
// component from its CCD entry WITH hydrogens, adds the declared bonds, and runs io/utils/link_chemistry.py
// resolve_link_chemistry, which turns the two reactants into a linked product; only the formal charges it leaves reach
// the model (ref_charge), so that is what this returns. In atomworks' order:
//   1. each unit of link order removes one CCD leaving group of the linked atom (_remove_ccd_leaving_atoms);
//   2. a leaving group that took a double bond with it gives the order back to a terminal O/S/N of the same residue
//      (_restore_leaving_bond_orders_or_raise: a bonded cacodylate's O2 reads 0);
//   3. an over-valent atom is repaired - a terminal P/S=O becomes P/S-O(-) (an ATP PG on a Lys NZ: O1G -1), a linked
//      terminal O/S/N passes its double bond to a sibling, a hydrogen is displaced, a C=O under attack becomes C-O(-)
//      (_resolve_overvalent_atoms);
//   4. a fixed table of charge transitions (apply_link_product_charges: an N-glycosylated Asn's ND2 stays 0);
//   5. a charged amide nitrogen is neutralised (_normalize_linked_amides);
//   6. a product with no radical-free valence is REFUSED, as atomworks refuses it (_validate_link_valence: a Lys NZ
//      double-bonded to ATP's PG).
// A metal coordination bond takes no part (the caller passes covalent links only) and a pair given twice is one bond.
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "rdkit_valence.inc"

namespace lf {

namespace linkchem {
inline bool rdkitValidValenceView(std::string_view element, int charge, int valence) {
  if (valence < 0) return false;
  if (charge < -4 || charge > 4 || valence > 12)
    throw std::runtime_error("rosettafold3 (atomworks link chemistry): " + std::string(element) + " with charge "
                             + std::to_string(charge) + " and bond-order sum " + std::to_string(valence)
                             + " is outside the RDKit valence table");
  const RdkitValenceRow* row = findRdkitValenceRow<false>(element);
  return row ? ((row->masks[charge + 4] >> valence) & 1u) != 0 : false;   // (RDKit parses no such element)
}
}  // namespace linkchem

// link_chemistry._is_valid_rdkit_valence: RDKit takes [XHn+c] with no radical (rdkit_valence.inc)
inline bool rdkitValidValence(const std::string& element, int charge, int valence) {
  return linkchem::rdkitValidValenceView(element, charge, valence);
}

// One residue's CCD graph, all atoms (hydrogens and leaving atoms included), in CCD order
struct LinkResidue {
  std::string code;
  std::vector<std::string> names, elements;   // elements upper case, as biotite writes them
  std::vector<int> charges;
  std::vector<bool> leaving;
  struct Bond { int i, j, order; bool aromatic; };
  std::vector<Bond> bonds;
  bool finite = true;                          // a CCD ligand has ideal coordinates; a sequence residue's are NaN
  std::vector<std::string> polymerAtoms;
};
// ((residue, atom), (residue, atom), order)
struct LinkBond { int ra, a, rb, b, order; };

namespace linkchem {

enum Type { SINGLE, DOUBLE, AROMATIC, OTHER };
inline Type typeOf(int order) noexcept { return order == 1 ? SINGLE : order == 2 ? DOUBLE : OTHER; }
inline bool isHydrogen(std::string_view e) noexcept {
  return (e.size() == 1 && (e[0] == 'H' || e[0] == 'D' || e[0] == 'T')) ||
         (e.size() == 2 && e[0] == 'H' && e[1] == '2');
}
// atomworks.constants.DEFAULT_VALENCE, matched against an upper-case element: its 'Cl' and 'Br' never match
inline int defaultValence(std::string_view e) noexcept {
  if (e.size() != 1) return -1;
  switch (e[0]) {
    case 'H': return 1;
    case 'C': return 4;
    case 'N': return 3;
    case 'O': return 2;
    case 'F': return 1;
    case 'B': return 3;
    default: return -1;
  }
}

inline void sortUnique(std::vector<int>& v) {
  if (v.size() <= 1) return;
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

// Flat open-addressing map from packed (min(u,v), max(u,v)) bond key -> index in bondRecs (-1 = deleted/empty).
struct FlatBondMap {
  static constexpr uint64_t kEmpty = UINT64_MAX;
  std::vector<uint64_t> keys;
  std::vector<int> vals;
  size_t mask = 0;

  static uint64_t mix(uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return k;
  }
  void init(size_t expected) {
    size_t cap = 16;
    const size_t need = expected * 2 + 8;
    while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
    keys.assign(cap, kEmpty);
    vals.assign(cap, -1);
    mask = cap - 1;
  }
  int find(uint64_t k) const noexcept {
    size_t i = (size_t)mix(k) & mask;
    for (;;) {
      const uint64_t cur = keys[i];
      if (cur == k) return vals[i];
      if (cur == kEmpty) return -1;
      i = (i + 1) & mask;
    }
  }
  int& insertOrGet(uint64_t k, bool& inserted) noexcept {
    size_t i = (size_t)mix(k) & mask;
    int firstTomb = -1;
    for (;;) {
      const uint64_t cur = keys[i];
      if (cur == k) { inserted = false; return vals[i]; }
      if (cur == kEmpty) {
        const size_t slot = firstTomb >= 0 ? (size_t)firstTomb : i;
        keys[slot] = k;
        inserted = true;
        return vals[slot];
      }
      if (vals[i] == -1 && firstTomb < 0) firstTomb = (int)i;
      i = (i + 1) & mask;
    }
  }
  void erase(uint64_t k) noexcept {
    size_t i = (size_t)mix(k) & mask;
    for (;;) {
      const uint64_t cur = keys[i];
      if (cur == k) { vals[i] = -1; return; }
      if (cur == kEmpty) return;
      i = (i + 1) & mask;
    }
  }
};

struct Neighbour { int atom, order; Type type; };

struct Graph {
  struct BondRec { int u, v, order; Type type; bool alive; };
  std::vector<int> res, charge;
  std::vector<std::string_view> name, element;
  std::vector<uint8_t> finite, alive, isH;
  std::vector<int> offset;
  const std::vector<LinkResidue>* residues;
  std::vector<BondRec> bondRecs;     // bond records in insertion order (biotite's bond list)
  std::vector<int> adjOff, adjIdx;   // CSR per-atom incident bond indices in insertion order (static after ctor)
  FlatBondMap bondIdx;               // packed (min, max) -> live index in bondRecs
  std::vector<std::tuple<int, int, int>> inter;

  Graph(const std::vector<LinkResidue>& rs, const std::vector<LinkBond>& links) : residues(&rs) {
    size_t totalAtoms = 0, totalBonds = links.size();
    offset.reserve(rs.size());
    for (const auto& r : rs) { totalAtoms += r.names.size(); totalBonds += r.bonds.size(); }
    res.reserve(totalAtoms);
    name.reserve(totalAtoms);
    element.reserve(totalAtoms);
    charge.reserve(totalAtoms);
    finite.reserve(totalAtoms);
    isH.reserve(totalAtoms);
    for (size_t r = 0; r < rs.size(); ++r) {
      offset.push_back((int)name.size());
      const uint8_t fin = rs[r].finite ? 1u : 0u;
      const size_t n = rs[r].names.size();
      if (rs[r].elements.size() != n || rs[r].charges.size() != n || rs[r].leaving.size() != n)
        throw std::runtime_error("linkchem: mismatched LinkResidue column lengths in " + rs[r].code);
      for (size_t k = 0; k < n; ++k) {
        res.push_back((int)r);
        name.emplace_back(rs[r].names[k]);
        const std::string_view el = rs[r].elements[k];
        element.push_back(el);
        isH.push_back(isHydrogen(el) ? 1u : 0u);
        charge.push_back(rs[r].charges[k]);
        finite.push_back(fin);
      }
    }
    alive.assign(totalAtoms, 1u);
    bondRecs.reserve(totalBonds);
    bondIdx.init(totalBonds);
    inter.reserve(links.size());
    for (size_t r = 0; r < rs.size(); ++r) {
      const int off = offset[r];
      const int n = (int)rs[r].names.size();
      for (const auto& b : rs[r].bonds) {
        if (b.i < 0 || b.i >= n || b.j < 0 || b.j >= n)
          throw std::runtime_error("linkchem: intra-residue bond index out of range in " + rs[r].code);
        if (b.i == b.j)
          throw std::runtime_error("linkchem: self-loop intra-residue bond in " + rs[r].code);
        if (b.order <= 0)
          throw std::runtime_error("linkchem: non-positive intra-residue bond order in " + rs[r].code);
        add(off + b.i, off + b.j, b.order, b.aromatic ? AROMATIC : typeOf(b.order));
      }
    }
    for (const auto& l : links) {
      if (l.ra < 0 || (size_t)l.ra >= rs.size() || l.rb < 0 || (size_t)l.rb >= rs.size())
        throw std::runtime_error("linkchem: LinkBond residue index out of range");
      if (l.a < 0 || (size_t)l.a >= rs[(size_t)l.ra].names.size() ||
          l.b < 0 || (size_t)l.b >= rs[(size_t)l.rb].names.size())
        throw std::runtime_error("linkchem: LinkBond atom index out of range");
      const int ia = offset[l.ra] + l.a, ib = offset[l.rb] + l.b;
      if (ia == ib)
        throw std::runtime_error("linkchem: self-loop LinkBond");
      if (l.order <= 0)
        throw std::runtime_error("linkchem: non-positive LinkBond order");
      if (bondIdx.find(packKey(ia, ib)) >= 0) continue;   // (biotite's BondList keeps one bond per atom pair)
      add(ia, ib, l.order, typeOf(l.order));
      inter.emplace_back(ia, ib, l.order);
    }
    // Build CSR adjacency list in exact insertion order (2-pass counting sort over bondRecs).
    adjOff.assign(totalAtoms + 1, 0);
    for (const BondRec& b : bondRecs) {
      ++adjOff[(size_t)b.u + 1];
      if (b.v != b.u) ++adjOff[(size_t)b.v + 1];
    }
    for (size_t a = 0; a < totalAtoms; ++a) adjOff[a + 1] += adjOff[a];
    adjIdx.resize((size_t)adjOff[totalAtoms]);
    std::vector<int> cur(adjOff.begin(), adjOff.end() - 1);
    for (size_t idx = 0; idx < bondRecs.size(); ++idx) {
      const BondRec& b = bondRecs[idx];
      adjIdx[(size_t)cur[(size_t)b.u]++] = (int)idx;
      if (b.v != b.u) adjIdx[(size_t)cur[(size_t)b.v]++] = (int)idx;
    }
  }
  static uint64_t packKey(int a, int b) noexcept {
    const uint32_t u = (uint32_t)std::min(a, b), v = (uint32_t)std::max(a, b);
    return ((uint64_t)u << 32) | v;
  }
  void add(int a, int b, int o, Type t) {
    const int u = std::min(a, b), v = std::max(a, b);
    const uint64_t k = packKey(u, v);
    bool inserted = false;
    int& slot = bondIdx.insertOrGet(k, inserted);
    if (!inserted && slot >= 0) {
      BondRec& rec = bondRecs[(size_t)slot];
      rec.order = o;
      rec.type = t;
      rec.alive = true;
      return;
    }
    const int idx = (int)bondRecs.size();
    bondRecs.push_back({u, v, o, t, true});
    slot = idx;
  }
  int removeBondOrder(int a, int b) noexcept {
    const uint64_t k = packKey(a, b);
    const int idx = bondIdx.find(k);
    if (idx < 0) return 0;
    BondRec& rec = bondRecs[(size_t)idx];
    const int ord = rec.alive ? rec.order : 0;
    rec.alive = false;
    bondIdx.erase(k);
    return ord;
  }
  void removeBond(int a, int b) noexcept { (void)removeBondOrder(a, b); }
  void setBond(int a, int b, int o) noexcept {
    const int idx = bondIdx.find(packKey(a, b));
    if (idx < 0) return;
    BondRec& rec = bondRecs[(size_t)idx];
    rec.order = o;
    rec.type = typeOf(o);
  }
  template <class Fn>
  void forEachNeighbour(int a, Fn&& fn) const {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (!alive[(size_t)other]) continue;
      fn(Neighbour{other, b.order, b.type});
    }
  }
  int degree(int a) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return 0;
    int64_t s = 0;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (!alive[(size_t)other]) continue;
      s += (int64_t)b.order;
    }
    return s > INT_MAX ? INT_MAX : (s < INT_MIN ? INT_MIN : (int)s);
  }
  bool hasHydrogen(int a) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return false;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[(size_t)other] && isH[(size_t)other]) return true;
    }
    return false;
  }
  int hydrogenCount(int a) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return 0;
    int cnt = 0;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[(size_t)other] && isH[(size_t)other]) ++cnt;
    }
    return cnt;
  }
  bool onlyHeavyNeighbour(int a, int target) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return false;
    int cnt = 0, only = -1;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[(size_t)other] && !isH[(size_t)other]) {
        if (++cnt > 1) return false;
        only = other;
      }
    }
    return cnt == 1 && only == target;
  }
  int heavyCount(int a) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return 0;
    int cnt = 0;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[(size_t)other] && !isH[(size_t)other]) ++cnt;
    }
    return cnt;
  }
  bool hasSingleNeighbourEqualTo(int a, int target) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return false;
    int cnt = 0, only = -1;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (!alive[(size_t)other]) continue;
      if (++cnt > 1) return false;
      only = other;
    }
    return cnt == 1 && only == target;
  }
  bool hasOwnResidueNeighbour(int a) const noexcept {
    if (a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return false;
    const int ra = res[(size_t)a];
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[(size_t)other] && res[(size_t)other] == ra) return true;
    }
    return false;
  }
  // link_chemistry._displace_hydrogens, explicit hydrogens: unresolved (NaN) ones first
  int displaceHydrogens(int a, int count, std::vector<int>& removed, std::vector<uint8_t>& removedMask,
                        std::vector<int>* degOut = nullptr) {
    if (count <= 0 || a < 0 || (size_t)a >= alive.size() || !alive[(size_t)a]) return 0;
    int allBuf[16];
    std::vector<int> allVec;
    int nAll = 0;
    const int lo = adjOff[(size_t)a], hi = adjOff[(size_t)a + 1];
    for (int p = lo; p < hi; ++p) {
      const BondRec& b = bondRecs[(size_t)adjIdx[(size_t)p]];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[(size_t)other] && isH[(size_t)other]) {
        if (nAll < 16) allBuf[nAll] = other;
        else {
          if (allVec.empty()) allVec.assign(allBuf, allBuf + 16);
          allVec.push_back(other);
        }
        ++nAll;
      }
    }
    if (nAll == 0) return 0;
    const int* all = allVec.empty() ? allBuf : allVec.data();
    int hsBuf[16];
    std::vector<int> hsVec;
    const int want = std::min(nAll, count);
    int nHs = 0;
    auto pushH = [&](int h) {
      if (nHs >= want) return;
      if (want <= 16) hsBuf[nHs] = h;
      else hsVec.push_back(h);
      ++nHs;
    };
    if (want > 16) hsVec.reserve((size_t)want);
    for (int i = 0; i < nAll && nHs < want; ++i) if (!finite[(size_t)all[i]]) pushH(all[i]);
    for (int i = 0; i < nAll && nHs < want; ++i) if (finite[(size_t)all[i]]) pushH(all[i]);
    const int* hs = hsVec.empty() ? hsBuf : hsVec.data();
    for (int i = 0; i < nHs; ++i) {
      const int h = hs[i];
      const int ord = removeBondOrder(a, h);
      if (degOut && ord != 0) {
        (*degOut)[(size_t)a] -= ord;
        if (h != a) (*degOut)[(size_t)h] -= ord;
      }
      if (!removedMask[(size_t)h]) { removedMask[(size_t)h] = 1u; removed.push_back(h); }
    }
    return nHs;
  }
  bool overvalent(int a, const std::vector<int>& deg) const noexcept {
    int64_t expected = defaultValence(element[(size_t)a]);
    if (expected < 0) return false;
    if (element[(size_t)a] != "C") expected += (int64_t)charge[(size_t)a];
    return (int64_t)deg[(size_t)a] > expected;
  }
  std::vector<int> degrees() const {
    std::vector<int64_t> acc(name.size(), 0);
    for (const BondRec& b : bondRecs) {
      if (!b.alive || !alive[(size_t)b.u] || !alive[(size_t)b.v]) continue;
      acc[(size_t)b.u] += (int64_t)b.order;
      if (b.v != b.u) acc[(size_t)b.v] += (int64_t)b.order;
    }
    std::vector<int> out(name.size(), 0);
    for (size_t i = 0; i < acc.size(); ++i) {
      if (acc[i] < 0 || acc[i] > INT_MAX)
        throw std::runtime_error("linkchem: atom bond-order sum overflows int");
      out[i] = (int)acc[i];
    }
    return out;
  }
  std::string where(int a) const { return (*residues)[(size_t)res[(size_t)a]].code + "/" + std::string(name[(size_t)a]); }
  bool valenceOk(int a) const { return rdkitValidValenceView(element[(size_t)a], charge[(size_t)a], degree(a)); }
};

inline bool residueHasLeaving(const LinkResidue& r) noexcept {
  for (bool lv : r.leaving) if (lv) return true;
  return false;
}

inline std::vector<std::vector<int>> residueNeighbours(const LinkResidue& r) {
  const int n = (int)r.names.size();
  std::vector<std::vector<int>> nbrs((size_t)n);
  for (const auto& b : r.bonds) {
    if (b.i < 0 || b.i >= n || b.j < 0 || b.j >= n)
      throw std::runtime_error("linkchem: residue bond index out of range in " + r.code);
    if (b.i == b.j)
      throw std::runtime_error("linkchem: self-loop intra-residue bond in " + r.code);
    nbrs[(size_t)b.i].push_back(b.j);
    nbrs[(size_t)b.j].push_back(b.i);
  }
  return nbrs;
}

inline std::vector<std::vector<int>> leavingGroupsForAtom(
    const LinkResidue& r, const std::vector<std::vector<int>>& nbrs, int a,
    std::vector<int>& stamp, int& curStamp, std::vector<int>& queue, std::vector<int>& comp) {
  std::vector<std::vector<int>> groups;
  const auto& na = nbrs[(size_t)a];
  if (na.empty()) return groups;
  if (curStamp > INT_MAX - 2) { std::fill(stamp.begin(), stamp.end(), 0); curStamp = 0; }
  const int s = ++curStamp;
  stamp[(size_t)a] = s;
  for (size_t i = na.size(); i-- > 0;) {
    const int start = na[i];
    if (stamp[(size_t)start] == s) continue;
    stamp[(size_t)start] = s;
    queue.clear();
    comp.clear();
    queue.push_back(start);
    bool hasHeavy = false, allHeavyLeaving = true, allLeaving = true;
    for (size_t q = 0; q < queue.size(); ++q) {
      const int n = queue[q];
      comp.push_back(n);
      const bool lv = r.leaving[(size_t)n];
      if (!lv) allLeaving = false;
      if (r.elements[(size_t)n] != "H") {
        hasHeavy = true;
        if (!lv) allHeavyLeaving = false;
      }
      for (int m : nbrs[(size_t)n]) {
        if (stamp[(size_t)m] != s) {
          stamp[(size_t)m] = s;
          queue.push_back(m);
        }
      }
    }
    if (hasHeavy ? allHeavyLeaving : allLeaving) {
      std::sort(comp.begin(), comp.end());
      groups.push_back(comp);
    }
  }
  if (groups.size() > 1) {
    std::stable_sort(groups.begin(), groups.end(),
                     [](const std::vector<int>& x, const std::vector<int>& y) { return x[0] < y[0]; });
  }
  return groups;
}

using GroupList = std::vector<std::vector<int>>;
struct GroupsCache {
  std::vector<std::vector<int>> slot;   // residue -> local atom -> index in entries (-1 = absent)
  std::vector<GroupList> entries;
  explicit GroupsCache(size_t nRes) : slot(nRes) {}
  const GroupList* find(int r, int local) const noexcept {
    const auto& s = slot[(size_t)r];
    if (s.empty() || local < 0 || (size_t)local >= s.size()) return nullptr;
    const int idx = s[(size_t)local];
    return idx >= 0 ? &entries[(size_t)idx] : nullptr;
  }
};

// link_chemistry._remove_ccd_leaving_atoms (no input coordinates: nothing is preserved)
inline void removeLeaving(Graph& g, const GroupsCache& groupsOf) {
  const size_t nAtoms = g.name.size();
  const size_t nRes = g.residues->size();
  std::vector<int> linked;
  linked.reserve(g.inter.size() * 2);
  std::vector<int64_t> displaceable(nAtoms, 0);
  for (const auto& [a, b, o] : g.inter) {
    linked.push_back(a); linked.push_back(b);
    displaceable[(size_t)a] += (int64_t)o;
    displaceable[(size_t)b] += (int64_t)o;
  }
  sortUnique(linked);
  std::vector<std::vector<std::string_view>> linkedNames(nRes);
  for (int a : linked) linkedNames[(size_t)g.res[(size_t)a]].push_back(g.name[(size_t)a]);
  std::vector<int> leaving;
  for (int a : linked) {
    const int r = g.res[(size_t)a];
    const GroupList* grps = groupsOf.find(r, a - g.offset[(size_t)r]);
    if (!grps) continue;
    const auto& lNames = linkedNames[(size_t)r];
    const auto& rNames = (*g.residues)[(size_t)r].names;
    const int off = g.offset[(size_t)r];
    const int64_t budget = std::max<int64_t>(0, displaceable[(size_t)a]);
    int64_t taken = 0;
    for (const auto& grp : *grps) {
      if (taken >= budget) break;
      bool disjoint = true;
      for (int k : grp) {
        const std::string_view nm = rNames[(size_t)k];
        for (std::string_view ln : lNames) if (ln == nm) { disjoint = false; break; }
        if (!disjoint) break;
      }
      if (!disjoint) continue;
      for (int k : grp) leaving.push_back(off + k);
      ++taken;
    }
  }
  for (int x : leaving) g.alive[(size_t)x] = 0u;
}

// link_chemistry.get_leaving_atom_bond_type -> its order: the first non-single CCD bond to a leaving atom
inline int leavingBondOrder(const Graph& g, const GroupsCache& groupsOf, int a) {
  const int r = g.res[(size_t)a], local = a - g.offset[(size_t)r];
  const GroupList* grps = groupsOf.find(r, local);
  if (!grps) return 0;
  auto inMembers = [&](int x) noexcept {
    for (const auto& grp : *grps)
      for (int k : grp) if (k == x) return true;
    return false;
  };
  for (const auto& b : (*g.residues)[(size_t)r].bonds) {
    if (b.i != local && b.j != local) continue;
    const int other = b.i == local ? b.j : b.i;
    if (inMembers(other) && (b.order != 1 || b.aromatic)) return b.order;
  }
  return 0;
}

// link_chemistry._restore_leaving_bond_orders_or_raise
inline void restoreBondOrders(Graph& g, const GroupsCache& groupsOf) {
  const size_t nAtoms = g.name.size();
  std::vector<int> gainedAtoms;
  gainedAtoms.reserve(g.inter.size() * 2);
  std::vector<int64_t> gained(nAtoms, 0);
  for (const auto& [a, b, o] : g.inter) {
    gainedAtoms.push_back(a); gainedAtoms.push_back(b);
    gained[(size_t)a] += (int64_t)o;
    gained[(size_t)b] += (int64_t)o;
  }
  sortUnique(gainedAtoms);
  std::vector<int> degree = g.degrees();
  std::vector<int> removed;
  std::vector<uint8_t> removedMask(nAtoms, 0u);
  for (int a : gainedAtoms) {
    const int64_t got = gained[(size_t)a];
    const int64_t lost = leavingBondOrder(g, groupsOf, a);
    if (lost <= got) continue;
    const int r = g.res[(size_t)a], local = a - g.offset[(size_t)r];
    const LinkResidue& res = (*g.residues)[(size_t)r];
    int64_t expected = 0;
    for (const auto& b : res.bonds) if (b.i == local || b.j == local) expected += (int64_t)b.order;
    const int64_t rounds = std::min<int64_t>(lost - got, expected - (int64_t)degree[(size_t)a]);
    for (int64_t round = 0; round < rounds; ++round) {
      struct Cand { std::string_view element; int charge, valence, n; bool hasH; };
      std::vector<Cand> cands;
      g.forEachNeighbour(a, [&](const Neighbour& nb) {
        const int n = nb.atom;
        const std::string_view el = g.element[(size_t)n];
        if (nb.type != SINGLE || g.res[(size_t)n] != r || (el != "O" && el != "S" && el != "N")) return;
        const bool hasH = g.hasHydrogen(n);
        const int ch = g.charge[(size_t)n] == -1 ? 0 : g.charge[(size_t)n];
        const int valence = degree[(size_t)n] + 1 - (int)hasH;
        if (g.onlyHeavyNeighbour(n, a) && (hasH || g.charge[(size_t)n] == -1) &&
            rdkitValidValenceView(el, ch, valence))
          cands.push_back({el, ch, valence, n, hasH});
      });
      if (cands.empty())
        throw std::runtime_error("rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at " + g.where(a));
      for (const auto& c : cands)
        if (c.element != cands[0].element || c.charge != cands[0].charge || c.valence != cands[0].valence)
          throw std::runtime_error("rosettafold3 (atomworks link chemistry): ambiguous bond-order rearrangement at " + g.where(a));
      const Cand* pick = &cands[0];
      for (const auto& c : cands) if (!c.hasH && pick->hasH) pick = &c;   // (min over has_h: the first without)
      if (pick->hasH) g.displaceHydrogens(pick->n, 1, removed, removedMask, nullptr);
      g.setBond(a, pick->n, 2);
      g.charge[(size_t)pick->n] = pick->charge;
      degree[(size_t)a] += 1;
      degree[(size_t)pick->n] += 1 - (int)pick->hasH;
    }
    if ((int64_t)degree[(size_t)a] < expected)
      throw std::runtime_error("rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at " + g.where(a)
                               + ": the job must state the product bond orders");
  }
  for (int x : removed) g.alive[(size_t)x] = 0u;
}

inline void addImpacted(int a, std::vector<int>& impacted, std::vector<uint8_t>& impactedMask) {
  if (!impactedMask[(size_t)a]) { impactedMask[(size_t)a] = 1u; impacted.push_back(a); }
}

// link_chemistry._lower_multiple_bond
inline bool lowerMultipleBond(Graph& g, int a, std::vector<int>& degree, bool requireOvervalentPartner,
                              std::vector<int>& impacted, std::vector<uint8_t>& impactedMask) {
  bool lowered = false;
  const int ra = g.res[(size_t)a];
  g.forEachNeighbour(a, [&](const Neighbour& nb) {
    if (lowered) return;
    const int n = nb.atom;
    const bool over = g.overvalent(n, degree);
    const std::string_view el = g.element[(size_t)n];
    if (nb.order <= 1 || (el != "C" && el != "N") || g.res[(size_t)n] != ra || (requireOvervalentPartner && !over))
      return;
    if (!over) return;
    g.setBond(a, n, nb.order - 1);
    degree[(size_t)a] -= 1; degree[(size_t)n] -= 1;
    addImpacted(a, impacted, impactedMask);
    addImpacted(n, impacted, impactedMask);
    lowered = true;
  });
  return lowered;
}

// link_chemistry._maybe_fix_overvalent_carbon: the atoms to remove
inline std::vector<int> fixOvervalentCarbon(Graph& g, int a, std::vector<int>& degree,
                                            std::vector<int>& removed, std::vector<uint8_t>& removedMask,
                                            std::vector<int>& impacted, std::vector<uint8_t>& impactedMask) {
  if (g.displaceHydrogens(a, 1, removed, removedMask, &degree)) return {};
  const int ra = g.res[(size_t)a];
  bool carbonyl = false, foreign = false;
  int doubleO = -1;
  g.forEachNeighbour(a, [&](const Neighbour& nb) {
    const bool own = (g.res[(size_t)nb.atom] == ra);
    const bool isO = (g.element[(size_t)nb.atom] == "O");
    if (own && isO && nb.type == DOUBLE) carbonyl = true;
    if (!own) foreign = true;
    if (doubleO < 0 && isO && nb.type == DOUBLE) doubleO = nb.atom;
  });
  if (carbonyl && foreign) {
    std::vector<int> out;
    g.forEachNeighbour(a, [&](const Neighbour& nb) {
      if (!out.empty()) return;
      const int n = nb.atom;
      if (g.res[(size_t)n] != ra || nb.type != SINGLE) return;
      if (g.element[(size_t)n] == "N" && !g.finite[(size_t)n] && g.heavyCount(n) == 1) {
        out.push_back(n);
        g.forEachNeighbour(n, [&](const Neighbour& hn) {
          if (g.isH[(size_t)hn.atom]) out.push_back(hn.atom);
        });
      }
    });
    if (!out.empty()) return out;
  }
  if (doubleO >= 0) {
    g.setBond(a, doubleO, 1);
    g.charge[(size_t)doubleO] = -1;
    degree[(size_t)a] -= 1; degree[(size_t)doubleO] -= 1;
    addImpacted(doubleO, impacted, impactedMask);
    return {};
  }
  lowerMultipleBond(g, a, degree, false, impacted, impactedMask);
  return {};
}

// link_chemistry._rebalance_terminal_heteroatoms (3.0.4: every impacted atom with a bad valence is looked at)
inline void rebalanceTerminal(Graph& g, std::vector<int>& impacted, std::vector<uint8_t>& impactedMask,
                              std::vector<int>& degree, std::vector<int>& removed, std::vector<uint8_t>& removedMask) {
  std::sort(impacted.begin(), impacted.end());
  const size_t nInit = impacted.size();
  for (size_t idx = 0; idx < nInit; ++idx) {
    const int a = impacted[idx];
    const std::string_view el = g.element[(size_t)a];
    if (g.valenceOk(a) || (el != "P" && el != "S" && el != "O" && el != "N")) continue;
    const int ra = g.res[(size_t)a];
    if (el == "P" || el == "S") {
      int pick = -1;
      g.forEachNeighbour(a, [&](const Neighbour& nb) {
        const int o = nb.atom;
        if (nb.type != DOUBLE || g.element[(size_t)o] != "O" || g.res[(size_t)o] != ra) return;
        if (g.hasSingleNeighbourEqualTo(o, a) &&
            rdkitValidValenceView(el, g.charge[(size_t)a], degree[(size_t)a] - 1) && (pick < 0 || o < pick))
          pick = o;
      });
      if (pick >= 0) {
        g.setBond(a, pick, 1);
        g.charge[(size_t)pick] = -1;
        degree[(size_t)a] -= 1; degree[(size_t)pick] -= 1;
        addImpacted(pick, impacted, impactedMask);
      }
      continue;
    }
    struct Cand { int chargeS, nH, c, s; bool hasH; int charge; };
    std::vector<Cand> cands;
    g.forEachNeighbour(a, [&](const Neighbour& nb) {
      const int c = nb.atom;
      if (nb.type != DOUBLE || g.res[(size_t)c] != ra) return;
      g.forEachNeighbour(c, [&](const Neighbour& sb) {
        const int s = sb.atom;
        if (sb.type != SINGLE || g.res[(size_t)s] != ra || g.element[(size_t)s] != el) return;
        if (!g.onlyHeavyNeighbour(s, c)) return;
        const int nH = g.hydrogenCount(s);
        const bool hasH = nH > 0;
        const int ch = g.charge[(size_t)s] == -1 ? 0 : g.charge[(size_t)s];
        if (rdkitValidValenceView(el, ch, degree[(size_t)s] + 1 - (int)hasH))
          cands.push_back({g.charge[(size_t)s], nH, c, s, hasH, ch});
      });
    });
    if (cands.empty()) continue;
    bool same = true;
    for (const auto& c : cands) same = same && c.chargeS == cands[0].chargeS && c.nH == cands[0].nH;
    if (!same) continue;
    const Cand& c = cands[0];
    if (c.hasH) g.displaceHydrogens(c.s, 1, removed, removedMask, &degree);
    g.setBond(a, c.c, 1);
    g.setBond(c.c, c.s, 2);
    g.charge[(size_t)c.s] = c.charge;
    degree[(size_t)a] -= 1;
    degree[(size_t)c.s] += 1;
    addImpacted(c.s, impacted, impactedMask);
  }
}

// link_chemistry._resolve_overvalent_atoms: the impacted atoms still present (sorted ascending)
inline std::vector<int> resolveOvervalent(Graph& g) {
  const size_t nAtoms = g.name.size();
  std::vector<int> interAtoms;
  interAtoms.reserve(g.inter.size() * 2);
  for (const auto& [a, b, o] : g.inter) { interAtoms.push_back(a); interAtoms.push_back(b); }
  sortUnique(interAtoms);

  std::vector<int> impacted = interAtoms;
  std::vector<uint8_t> impactedMask(nAtoms, 0u);
  for (int a : interAtoms) impactedMask[(size_t)a] = 1u;

  std::vector<int> carbons, others;
  carbons.reserve(interAtoms.size());
  others.reserve(interAtoms.size());
  for (int a : interAtoms) (g.element[(size_t)a] == "C" ? carbons : others).push_back(a);

  std::vector<int> degree = g.degrees();
  std::vector<int> removed;
  std::vector<uint8_t> removedMask(nAtoms, 0u);
  for (int a : carbons) if (g.overvalent(a, degree)) lowerMultipleBond(g, a, degree, true, impacted, impactedMask);
  rebalanceTerminal(g, impacted, impactedMask, degree, removed, removedMask);

  for (int pass = 0; pass < 2; ++pass) {
    const auto& list = (pass == 0) ? carbons : others;
    for (int a : list) {
      if (removedMask[(size_t)a]) continue;
      const std::string_view el = g.element[(size_t)a];
      if (el == "S" && degree[(size_t)a] == 3 && g.displaceHydrogens(a, 1, removed, removedMask, &degree)) continue;
      if (!g.overvalent(a, degree)) continue;
      std::vector<int> gone;
      if (el == "C") gone = fixOvervalentCarbon(g, a, degree, removed, removedMask, impacted, impactedMask);
      else if (el == "N" || el == "O") {
        const int64_t excess = (int64_t)degree[(size_t)a] - (int64_t)defaultValence(el) - (int64_t)g.charge[(size_t)a];
        const int count = excess > INT_MAX ? INT_MAX : (excess < 0 ? 0 : (int)excess);
        g.displaceHydrogens(a, count, removed, removedMask, &degree);
      }
      for (int x : gone) {
        const int lo = g.adjOff[(size_t)x], hi = g.adjOff[(size_t)x + 1];
        for (int p = lo; p < hi; ++p) {
          const Graph::BondRec& b = g.bondRecs[(size_t)g.adjIdx[(size_t)p]];
          if (!b.alive) continue;
          const int other = b.u == x ? b.v : b.u;
          if (!g.alive[(size_t)other]) continue;
          const int ord = g.removeBondOrder(x, other);
          if (ord != 0) {
            degree[(size_t)x] -= ord;
            if (other != x) degree[(size_t)other] -= ord;
          }
        }
        if (!removedMask[(size_t)x]) { removedMask[(size_t)x] = 1u; removed.push_back(x); }
      }
    }
  }
  for (int x : removed) g.alive[(size_t)x] = 0u;
  std::sort(impacted.begin(), impacted.end());
  std::vector<int> out;
  out.reserve(impacted.size());
  for (int a : impacted) if (g.alive[(size_t)a]) out.push_back(a);
  return out;
}

// link_chemistry.apply_link_product_charges
inline void applyCharges(Graph& g, const std::vector<int>& impacted) {
  std::vector<uint8_t> interMask(g.name.size(), 0u);
  for (const auto& [a, b, o] : g.inter)
    if (g.alive[(size_t)a] && g.alive[(size_t)b]) { interMask[(size_t)a] = 1u; interMask[(size_t)b] = 1u; }
  for (int a : impacted) {
    const int deg = g.degree(a);
    if (deg == 1 && interMask[(size_t)a] && (*g.residues)[(size_t)g.res[(size_t)a]].names.size() > 1) {
      if (!g.hasOwnResidueNeighbour(a))
        throw std::runtime_error("rosettafold3 (atomworks link chemistry): " + g.where(a) + " has a declared bond but no bond within its residue");
    }
    const std::string_view e = g.element[(size_t)a];
    const int q = g.charge[(size_t)a];
    int to = 99;
    if (e.size() == 1) {
      switch (e[0]) {
        case 'B': if (q == 0 && deg == 4) to = -1; break;
        case 'C': if (q == 1 && deg == 4) to = 0; break;
        case 'N': if (q == 0 && deg == 4) to = 1; break;
        case 'P': if (q == 0 && deg == 4) to = 1; break;
        case 'S': if (q == 0 && deg == 3) to = 1; break;
        case 'O':
          if (q == -1 && deg == 2) to = 0;
          else if (q == 0 && deg == 1) to = -1;
          else if (q == 0 && deg == 3) {
            bool oxygen = false;
            g.forEachNeighbour(a, [&](const Neighbour& nb) {
              if (g.element[(size_t)nb.atom] == "O") oxygen = true;
            });
            if (!oxygen) to = 1;
          }
          break;
        default: break;
      }
    } else if (e == "SE" && q == 0) {
      if (deg == 1) to = -1;
      else if (deg == 3) to = 1;
    }
    if (to != 99) g.charge[(size_t)a] = to;
  }
}

// link_chemistry._normalize_linked_amides
inline void normaliseAmides(Graph& g, const std::vector<int>& impacted) {
  std::vector<int> removed;
  std::vector<uint8_t> removedMask;
  for (int a : impacted) {
    if (g.element[(size_t)a] != "N" || g.charge[(size_t)a] != 1) continue;
    bool amide = false;
    g.forEachNeighbour(a, [&](const Neighbour& c) {
      if (amide || g.element[(size_t)c.atom] != "C") return;
      g.forEachNeighbour(c.atom, [&](const Neighbour& o) {
        if (g.element[(size_t)o.atom] == "O" && o.type == DOUBLE) amide = true;
      });
    });
    if (!amide) continue;
    if (removedMask.empty()) removedMask.assign(g.name.size(), 0u);
    if (!g.displaceHydrogens(a, 1, removed, removedMask, nullptr))
      throw std::runtime_error("rosettafold3 (atomworks link chemistry): cannot neutralise the amide nitrogen " + g.where(a));
    g.charge[(size_t)a] -= 1;
  }
  for (int x : removed) g.alive[(size_t)x] = 0u;
}

// link_chemistry._validate_link_valence (explicit hydrogens: an under-valent atom implicit hydrogens could complete passes)
inline void validate(const Graph& g, const std::vector<int>& impacted) {
  for (int a : impacted) {
    if (!g.alive[(size_t)a]) continue;
    const int deg = g.degree(a);
    const std::string_view el = g.element[(size_t)a];
    const int q = g.charge[(size_t)a];
    if (rdkitValidValenceView(el, q, deg)) continue;
    bool completes = false;
    for (int h = 1; h <= 4 && !completes && deg <= 12 - h; ++h)
      completes = rdkitValidValenceView(el, q, deg + h);
    if (completes) continue;
    throw std::runtime_error("rosettafold3 refuses this bond, as atomworks does: unresolved link valence at " + g.where(a)
                             + " (element=" + std::string(el) + ", charge=" + std::to_string(q)
                             + ", bond-order sum=" + std::to_string(deg) + ")");
  }
}

}  // namespace linkchem

// link_chemistry.infer_link_order, for a declared bond whose order is '?' (atomworks' bonds.py: 'sing'..'quad' kept, '?'
// and '.' inferred): the higher of the two partners' CCD leaving-bond types (single if neither has one), capped, for a
// partner whose start is not single, by its capacity - max(its CCD valence, RDKit's default) minus its retained
// heavy-atom bonds, raised to the order if RDKit takes the product's valence. Throws where atomworks raises
// (link-chemistry.js inferLinkOrder)
inline int inferLinkOrder(const LinkResidue& a, const std::string& aName, const LinkResidue& b, const std::string& bName) {
  using namespace linkchem;
  const LinkResidue* resArr[2] = {&a, &b};
  const std::string* nameArr[2] = {&aName, &bName};
  int idxArr[2] = {-1, -1};
  for (int p = 0; p < 2; ++p) {
    const LinkResidue& res = *resArr[p];
    const size_t n = res.names.size();
    if (res.elements.size() != n || res.charges.size() != n || res.leaving.size() != n)
      throw std::runtime_error("Cannot infer link order: mismatched LinkResidue column lengths in " + res.code);
    for (const auto& bond : res.bonds) {
      if (bond.i < 0 || (size_t)bond.i >= n || bond.j < 0 || (size_t)bond.j >= n)
        throw std::runtime_error("Cannot infer link order: bond index out of range in " + res.code);
      if (bond.i == bond.j)
        throw std::runtime_error("Cannot infer link order: self-loop bond in " + res.code);
      if (bond.order <= 0)
        throw std::runtime_error("Cannot infer link order: non-positive bond order in " + res.code);
    }
    const auto f = std::find(res.names.begin(), res.names.end(), *nameArr[p]);
    if (f == res.names.end())
      throw std::runtime_error("Cannot infer link order: missing CCD atom " + res.code + "/" + *nameArr[p]);
    idxArr[p] = (int)(f - res.names.begin());
  }
  std::vector<uint8_t> leavingMask[2];
  std::vector<int> stamp, queue, comp;
  for (int p = 0; p < 2; ++p) {
    const LinkResidue& res = *resArr[p];
    if (!residueHasLeaving(res)) continue;
    const auto nbrs = residueNeighbours(res);
    stamp.assign(res.names.size(), 0);
    int curStamp = 0;
    const auto groups = leavingGroupsForAtom(res, nbrs, idxArr[p], stamp, curStamp, queue, comp);
    if (!groups.empty()) {
      leavingMask[p].assign(res.names.size(), 0u);
      for (const auto& grp : groups)
        for (int m : grp) leavingMask[p][(size_t)m] = 1u;
    }
  }
  int order = 1;
  for (int p = 0; p < 2; ++p) {   // (get_leaving_atom_bond_type as biotite's BondType: AROMATIC_SINGLE.. are 5..)
    if (leavingMask[p].empty()) continue;
    const LinkResidue& res = *resArr[p];
    const int i = idxArr[p];
    const auto& members = leavingMask[p];
    for (const auto& bond : res.bonds) {
      if (bond.i != i && bond.j != i) continue;
      const int other = bond.i == i ? bond.j : bond.i;
      if (members[(size_t)other] && (bond.order != 1 || bond.aromatic)) {
        const int64_t cand = bond.aromatic ? (int64_t)bond.order + 4 : (int64_t)bond.order;
        if (cand > INT_MAX)
          throw std::runtime_error("Cannot infer link order: bond order overflows int in " + res.code);
        order = std::max(order, (int)cand);
        break;
      }
    }
  }
  if (order != 1) {
    for (int p = 0; p < 2; ++p) {
      if (order == 1) break;                       // (the first partner's capacity made it single: nothing left to cap)
      const LinkResidue& res = *resArr[p];
      const int i = idxArr[p];
      const auto& leaving = leavingMask[p];
      int64_t total = 0, retained = 0;
      for (const auto& bond : res.bonds) {
        if (bond.i != i && bond.j != i) continue;
        total += (int64_t)bond.order;
        const int other = bond.i == i ? bond.j : bond.i;
        if (!isHydrogen(res.elements[(size_t)other]) && (leaving.empty() || !leaving[(size_t)other]))
          retained += (int64_t)bond.order;
      }
      const std::string& element = res.elements[(size_t)i];
      const RdkitValenceRow* row = findRdkitValenceRow<false>(element);
      if (!row) throw std::runtime_error("Cannot infer link order: RDKit has no element " + element);
      int64_t capacity = std::max<int64_t>(total, row->defaultValence) - retained;
      const int64_t probeVal = retained + (int64_t)order;
      if (capacity < (int64_t)order && probeVal <= INT_MAX &&
          rdkitValidValenceView(element, res.charges[(size_t)i], (int)probeVal))
        capacity = order;
      order = capacity < (int64_t)order ? (capacity < 0 ? 0 : (int)capacity) : order;
    }
  }
  if (order < 1)
    throw std::runtime_error("Cannot infer link order for " + a.code + "/" + aName + " - " + b.code + "/" + bName
                             + ": retained heavy-atom bonds leave no valence; provide explicit product connectivity");
  return order;
}

// The formal charges after atomworks' link chemistry: (residue, atom name, charge) for every atom whose charge changed,
// in atom order; throws where atomworks raises. `links`: declared covalent bonds and the polymer links of the residues
// they touch.
inline std::vector<std::tuple<int, std::string, int>> linkProductCharges(const std::vector<LinkResidue>& residues,
                                                                         const std::vector<LinkBond>& links) {
  using namespace linkchem;
  Graph g(residues, links);
  // Compute leaving groups lazily only for atoms touched by inter-residue links.
  GroupsCache groupsOf(residues.size());
  std::vector<std::vector<std::vector<int>>> nbrsCache(residues.size());
  std::vector<std::vector<int>> stampCache(residues.size());
  std::vector<int> curStamp(residues.size(), 0);
  std::vector<int8_t> hasLv(residues.size(), -1);
  std::vector<int> queue, comp;
  for (const auto& [a, b, o] : g.inter) {
    (void)o;
    const int ends[2] = {a, b};
    for (int atom : ends) {
      const int r = g.res[(size_t)atom], local = atom - g.offset[(size_t)r];
      if (hasLv[(size_t)r] < 0) hasLv[(size_t)r] = residueHasLeaving(residues[(size_t)r]) ? 1 : 0;
      if (!hasLv[(size_t)r]) continue;
      auto& sl = groupsOf.slot[(size_t)r];
      if (sl.empty()) {
        sl.assign(residues[(size_t)r].names.size(), -1);
        nbrsCache[(size_t)r] = residueNeighbours(residues[(size_t)r]);
        stampCache[(size_t)r].assign(residues[(size_t)r].names.size(), 0);
      }
      if (sl[(size_t)local] != -1) continue;
      auto groups = leavingGroupsForAtom(residues[(size_t)r], nbrsCache[(size_t)r], local,
                                         stampCache[(size_t)r], curStamp[(size_t)r], queue, comp);
      if (!groups.empty()) {
        sl[(size_t)local] = (int)groupsOf.entries.size();
        groupsOf.entries.push_back(std::move(groups));
      } else {
        sl[(size_t)local] = -2;  // computed, empty
      }
    }
  }
  const std::vector<int> before = g.charge;
  removeLeaving(g, groupsOf);
  restoreBondOrders(g, groupsOf);
  const std::vector<int> impacted = resolveOvervalent(g);
  applyCharges(g, impacted);
  normaliseAmides(g, impacted);
  validate(g, impacted);
  std::vector<std::tuple<int, std::string, int>> out;
  for (size_t a = 0; a < g.name.size(); ++a)
    if (g.alive[a] && g.charge[a] != before[a]) out.emplace_back(g.res[a], std::string(g.name[a]), g.charge[a]);
  return out;
}

}  // namespace lf
