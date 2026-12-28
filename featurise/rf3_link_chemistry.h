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
#include <deque>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace lf {

#include "rdkit_valence.inc"

// link_chemistry._is_valid_rdkit_valence: RDKit takes [XHn+c] with no radical (rdkit_valence.inc)
inline bool rdkitValidValence(const std::string& element, int charge, int valence) {
  if (valence < 0) return false;
  if (charge < -4 || charge > 4 || valence > 12)
    throw std::runtime_error("rosettafold3 (atomworks link chemistry): " + element + " with charge " + std::to_string(charge)
                             + " and bond-order sum " + std::to_string(valence) + " is outside the RDKit valence table");
  size_t count = 0;
  const RdkitValenceRow* rows = rdkitValenceRows(count);
  for (size_t i = 0; i < count; ++i)
    if (element == rows[i].element) return (rows[i].masks[charge + 4] >> valence) & 1;
  return false;   // (RDKit parses no such element)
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
inline Type typeOf(int order) { return order == 1 ? SINGLE : order == 2 ? DOUBLE : OTHER; }
inline bool isHydrogen(const std::string& e) { return e == "H" || e == "H2" || e == "D" || e == "T"; }
// atomworks.constants.DEFAULT_VALENCE, matched against an upper-case element: its 'Cl' and 'Br' never match
inline int defaultValence(const std::string& e) {
  return e == "H" ? 1 : e == "C" ? 4 : e == "N" ? 3 : e == "O" ? 2 : e == "F" ? 1 : e == "B" ? 3 : -1;
}

struct Neighbour { int atom, order; Type type; };

struct Graph {
  struct BondRec { int u, v, order; Type type; bool alive; };
  std::vector<int> res, charge;
  std::vector<std::string> name, element;
  std::vector<bool> finite, alive;
  std::vector<int> offset;
  const std::vector<LinkResidue>* residues;
  std::vector<BondRec> bondRecs;               // bond records in insertion order (biotite's bond list)
  std::vector<std::vector<int>> adj;           // per-atom incident bond indices, in insertion order
  std::unordered_map<uint64_t, int> bondIdx;   // packed (min, max) -> live index in bondRecs
  std::vector<std::tuple<int, int, int>> inter;

  Graph(const std::vector<LinkResidue>& rs, const std::vector<LinkBond>& links) : residues(&rs) {
    size_t totalAtoms = 0, totalBonds = links.size();
    offset.reserve(rs.size());
    for (const auto& r : rs) { totalAtoms += r.names.size(); totalBonds += r.bonds.size(); }
    res.reserve(totalAtoms); name.reserve(totalAtoms); element.reserve(totalAtoms);
    charge.reserve(totalAtoms); finite.reserve(totalAtoms);
    for (size_t r = 0; r < rs.size(); ++r) {
      offset.push_back((int)name.size());
      for (size_t k = 0; k < rs[r].names.size(); ++k) {
        res.push_back((int)r); name.push_back(rs[r].names[k]); element.push_back(rs[r].elements[k]);
        charge.push_back(rs[r].charges[k]); finite.push_back(rs[r].finite);
      }
    }
    alive.assign(name.size(), true);
    adj.resize(name.size());
    bondRecs.reserve(totalBonds);
    bondIdx.reserve(totalBonds * 2 + 1);
    for (size_t r = 0; r < rs.size(); ++r)
      for (auto& b : rs[r].bonds) add(offset[r] + b.i, offset[r] + b.j, b.order, b.aromatic ? AROMATIC : typeOf(b.order));
    for (auto& l : links) {
      const int ia = offset[l.ra] + l.a, ib = offset[l.rb] + l.b;
      if (bondIdx.count(packKey(ia, ib))) continue;   // (biotite's BondList keeps one bond per atom pair)
      add(ia, ib, l.order, typeOf(l.order));
      inter.push_back({ia, ib, l.order});
    }
  }
  static uint64_t packKey(int a, int b) {
    const uint32_t u = (uint32_t)std::min(a, b), v = (uint32_t)std::max(a, b);
    return ((uint64_t)u << 32) | v;
  }
  void add(int a, int b, int o, Type t) {
    const int u = std::min(a, b), v = std::max(a, b);
    const uint64_t k = packKey(u, v);
    auto it = bondIdx.find(k);
    if (it != bondIdx.end()) {
      BondRec& rec = bondRecs[it->second];
      rec.order = o;
      rec.type = t;
      rec.alive = true;
      return;
    }
    const int idx = (int)bondRecs.size();
    bondRecs.push_back({u, v, o, t, true});
    bondIdx.emplace(k, idx);
    adj[u].push_back(idx);
    if (v != u) adj[v].push_back(idx);
  }
  void removeBond(int a, int b) {
    auto it = bondIdx.find(packKey(a, b));
    if (it == bondIdx.end()) return;
    bondRecs[it->second].alive = false;
    bondIdx.erase(it);
  }
  void setBond(int a, int b, int o) {
    auto it = bondIdx.find(packKey(a, b));
    if (it == bondIdx.end()) return;
    BondRec& rec = bondRecs[it->second];
    rec.order = o;
    rec.type = typeOf(o);
  }
  std::vector<Neighbour> neighbours(int a) const {
    std::vector<Neighbour> out;
    if (a < 0 || (size_t)a >= alive.size() || !alive[a]) return out;
    const auto& list = adj[a];
    out.reserve(list.size());
    for (int idx : list) {
      const BondRec& b = bondRecs[idx];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (!alive[other]) continue;
      out.push_back({other, b.order, b.type});
    }
    return out;
  }
  int degree(int a) const {
    if (a < 0 || (size_t)a >= alive.size() || !alive[a]) return 0;
    int s = 0;
    for (int idx : adj[a]) {
      const BondRec& b = bondRecs[idx];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (!alive[other]) continue;
      s += b.order;
    }
    return s;
  }
  std::vector<int> hydrogens(int a) const {
    std::vector<int> out;
    if (a < 0 || (size_t)a >= alive.size() || !alive[a]) return out;
    for (int idx : adj[a]) {
      const BondRec& b = bondRecs[idx];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[other] && isHydrogen(element[other])) out.push_back(other);
    }
    return out;
  }
  std::vector<int> heavy(int a) const {
    std::vector<int> out;
    if (a < 0 || (size_t)a >= alive.size() || !alive[a]) return out;
    for (int idx : adj[a]) {
      const BondRec& b = bondRecs[idx];
      if (!b.alive) continue;
      const int other = b.u == a ? b.v : b.u;
      if (alive[other] && !isHydrogen(element[other])) out.push_back(other);
    }
    return out;
  }
  // link_chemistry._displace_hydrogens, explicit hydrogens: unresolved (NaN) ones first
  int displaceHydrogens(int a, int count, std::set<int>& removed) {
    std::vector<int> hs, all = hydrogens(a);
    for (int h : all) if (!finite[h]) hs.push_back(h);
    for (int h : all) if (finite[h]) hs.push_back(h);
    hs.resize(std::min(hs.size(), (size_t)std::max(count, 0)));
    for (int h : hs) { removeBond(a, h); removed.insert(h); }
    return (int)hs.size();
  }
  bool overvalent(int a, const std::vector<int>& degree) const {
    int64_t expected = defaultValence(element[a]);
    if (expected < 0) return false;
    if (element[a] != "C") expected += (int64_t)charge[a];
    return (int64_t)degree[a] > expected;
  }
  std::vector<int> degrees() const {
    std::vector<int> out(name.size(), 0);
    for (const BondRec& b : bondRecs) {
      if (!b.alive || !alive[b.u] || !alive[b.v]) continue;
      out[b.u] += b.order;
      if (b.v != b.u) out[b.v] += b.order;
    }
    return out;
  }
  std::string where(int a) const { return (*residues)[res[a]].code + "/" + name[a]; }
  bool valenceOk(int a) const { return rdkitValidValence(element[a], charge[a], degree(a)); }
};

inline bool residueHasLeaving(const LinkResidue& r) {
  for (bool lv : r.leaving) if (lv) return true;
  return false;
}

inline std::vector<std::vector<int>> residueNeighbours(const LinkResidue& r) {
  std::vector<std::vector<int>> nbrs(r.names.size());
  for (const auto& b : r.bonds) { nbrs[b.i].push_back(b.j); nbrs[b.j].push_back(b.i); }
  return nbrs;
}

inline std::vector<std::vector<int>> leavingGroupsForAtom(
    const LinkResidue& r, const std::vector<std::vector<int>>& nbrs, int a,
    std::vector<int>& stamp, int& curStamp, std::vector<int>& queue, std::vector<int>& comp) {
  std::vector<std::vector<int>> groups;
  const auto& na = nbrs[a];
  if (na.empty()) return groups;
  if (curStamp > INT_MAX - 2) { std::fill(stamp.begin(), stamp.end(), 0); curStamp = 0; }
  const int s = ++curStamp;
  stamp[a] = s;
  for (size_t i = na.size(); i-- > 0;) {
    const int start = na[i];
    if (stamp[start] == s) continue;
    stamp[start] = s;
    queue.clear();
    comp.clear();
    queue.push_back(start);
    bool hasHeavy = false, allHeavyLeaving = true, allLeaving = true;
    for (size_t q = 0; q < queue.size(); ++q) {
      const int n = queue[q];
      comp.push_back(n);
      const bool lv = r.leaving[n];
      if (!lv) allLeaving = false;
      if (r.elements[n] != "H") {
        hasHeavy = true;
        if (!lv) allHeavyLeaving = false;
      }
      for (int m : nbrs[n]) {
        if (stamp[m] != s) {
          stamp[m] = s;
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

// link_chemistry._leaving_groups_from_topology: atom -> the groups that disconnect when it goes and whose heavy atoms
// are all leaving (an all-hydrogen group: all of it leaving), each sorted, ordered by their least atom
inline std::map<int, std::vector<std::vector<int>>> leavingGroups(const LinkResidue& r) {
  std::map<int, std::vector<std::vector<int>>> out;
  if (!residueHasLeaving(r)) return out;
  const std::vector<std::vector<int>> nbrs = residueNeighbours(r);
  std::vector<int> stamp(r.names.size(), 0), queue, comp;
  queue.reserve(r.names.size());
  comp.reserve(r.names.size());
  int curStamp = 0;
  for (int a = 0; a < (int)r.names.size(); ++a) {
    auto groups = leavingGroupsForAtom(r, nbrs, a, stamp, curStamp, queue, comp);
    if (!groups.empty()) out.emplace(a, std::move(groups));
  }
  return out;
}

using Groups = std::vector<std::map<int, std::vector<std::vector<int>>>>;

// link_chemistry._remove_ccd_leaving_atoms (no input coordinates: nothing is preserved)
inline void removeLeaving(Graph& g, const Groups& groupsOf) {
  std::set<int> linked;
  std::map<int, int> displaceable;
  for (auto& [a, b, o] : g.inter) { linked.insert(a); linked.insert(b); displaceable[a] += o; displaceable[b] += o; }
  std::map<int, std::set<std::string>> linkedNames;
  for (int a : linked) linkedNames[g.res[a]].insert(g.name[a]);
  std::set<int> leaving;
  for (int a : linked) {
    const int r = g.res[a];
    auto it = groupsOf[r].find(a - g.offset[r]);
    if (it == groupsOf[r].end()) continue;
    std::vector<const std::vector<int>*> removable;
    for (auto& grp : it->second) {
      bool disjoint = true;
      for (int k : grp) disjoint = disjoint && !linkedNames[r].count((*g.residues)[r].names[k]);
      if (disjoint) removable.push_back(&grp);
    }
    const int budget = std::max(0, displaceable[a]);
    for (int i = 0; i < (int)removable.size() && i < budget; ++i)
      for (int k : *removable[i]) leaving.insert(g.offset[r] + k);
  }
  for (int x : leaving) g.alive[x] = false;
}

// link_chemistry.get_leaving_atom_bond_type -> its order: the first non-single CCD bond to a leaving atom
inline int leavingBondOrder(const Graph& g, const Groups& groupsOf, int a) {
  const int r = g.res[a], local = a - g.offset[r];
  auto it = groupsOf[r].find(local);
  if (it == groupsOf[r].end()) return 0;
  std::set<int> members;
  for (auto& grp : it->second) members.insert(grp.begin(), grp.end());
  for (auto& b : (*g.residues)[r].bonds) {
    if (b.i != local && b.j != local) continue;
    const int other = b.i == local ? b.j : b.i;
    if (members.count(other) && (b.order != 1 || b.aromatic)) return b.order;
  }
  return 0;
}

// link_chemistry._restore_leaving_bond_orders_or_raise
inline void restoreBondOrders(Graph& g, const Groups& groupsOf) {
  std::map<int, int> gained;
  for (auto& [a, b, o] : g.inter) { gained[a] += o; gained[b] += o; }
  std::vector<int> degree = g.degrees();
  std::set<int> removed;
  for (auto& [a, got] : gained) {
    const int lost = leavingBondOrder(g, groupsOf, a);
    if (lost <= got) continue;
    const int r = g.res[a], local = a - g.offset[r];
    const LinkResidue& res = (*g.residues)[r];
    int expected = 0;
    for (auto& b : res.bonds) if (b.i == local || b.j == local) expected += b.order;
    const int rounds = std::min(lost - got, expected - degree[a]);
    for (int round = 0; round < rounds; ++round) {
      struct Cand { std::string element; int charge, valence, n; bool hasH; };
      std::vector<Cand> cands;
      for (auto& nb : g.neighbours(a)) {
        const int n = nb.atom;
        if (nb.type != SINGLE || g.res[n] != r || (g.element[n] != "O" && g.element[n] != "S" && g.element[n] != "N")) continue;
        const std::vector<int> heavy = g.heavy(n);
        const bool hasH = !g.hydrogens(n).empty();
        const int charge = g.charge[n] == -1 ? 0 : g.charge[n];
        const int valence = degree[n] + 1 - (int)hasH;
        if (heavy == std::vector<int>{a} && (hasH || g.charge[n] == -1) && rdkitValidValence(g.element[n], charge, valence))
          cands.push_back({g.element[n], charge, valence, n, hasH});
      }
      if (cands.empty())
        throw std::runtime_error("rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at " + g.where(a));
      for (auto& c : cands)
        if (c.element != cands[0].element || c.charge != cands[0].charge || c.valence != cands[0].valence)
          throw std::runtime_error("rosettafold3 (atomworks link chemistry): ambiguous bond-order rearrangement at " + g.where(a));
      const Cand* pick = &cands[0];
      for (auto& c : cands) if (!c.hasH && pick->hasH) pick = &c;   // (min over has_h: the first without)
      if (pick->hasH) g.displaceHydrogens(pick->n, 1, removed);
      g.setBond(a, pick->n, 2);
      g.charge[pick->n] = pick->charge;
      degree[a] += 1;
      degree[pick->n] += 1 - (int)pick->hasH;
    }
    if (degree[a] < expected)
      throw std::runtime_error("rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at " + g.where(a)
                               + ": the job must state the product bond orders");
  }
  for (int x : removed) g.alive[x] = false;
}

// link_chemistry._lower_multiple_bond (its second product needs atomworks' implicit-hydrogen counts, which a CCD
// component with explicit hydrogens does not carry: as there, it never applies)
inline bool lowerMultipleBond(Graph& g, int a, std::vector<int>& degree, bool requireOvervalentPartner, std::set<int>& impacted) {
  for (auto& nb : g.neighbours(a)) {
    const int n = nb.atom;
    const bool over = g.overvalent(n, degree);
    if (nb.order <= 1 || (g.element[n] != "C" && g.element[n] != "N") || g.res[n] != g.res[a] || (requireOvervalentPartner && !over))
      continue;
    if (!over) continue;
    g.setBond(a, n, nb.order - 1);
    degree[a] -= 1; degree[n] -= 1;
    impacted.insert(a); impacted.insert(n);
    return true;
  }
  return false;
}

// link_chemistry._maybe_fix_overvalent_carbon: the atoms to remove
inline std::vector<int> fixOvervalentCarbon(Graph& g, int a, std::vector<int>& degree, std::set<int>& removed, std::set<int>& impacted) {
  const std::vector<Neighbour> nbrs = g.neighbours(a);
  if (g.displaceHydrogens(a, 1, removed)) { degree[a] -= 1; return {}; }
  std::vector<bool> own;
  for (auto& nb : nbrs) own.push_back(g.res[nb.atom] == g.res[a]);
  bool carbonyl = false, foreign = false;
  for (size_t k = 0; k < nbrs.size(); ++k) {
    if (own[k] && g.element[nbrs[k].atom] == "O" && nbrs[k].type == DOUBLE) carbonyl = true;
    if (!own[k]) foreign = true;
  }
  if (carbonyl && foreign)
    for (size_t k = 0; k < nbrs.size(); ++k) {
      if (!(own[k] && nbrs[k].type == SINGLE)) continue;
      const int n = nbrs[k].atom;
      if (g.element[n] == "N" && !g.finite[n] && g.heavy(n).size() == 1) {
        std::vector<int> out{n};
        for (int h : g.hydrogens(n)) out.push_back(h);
        return out;
      }
    }
  for (auto& nb : nbrs)
    if (g.element[nb.atom] == "O" && nb.type == DOUBLE) {
      g.setBond(a, nb.atom, 1);
      g.charge[nb.atom] = -1;
      degree[a] -= 1; degree[nb.atom] -= 1;
      impacted.insert(nb.atom);
      return {};
    }
  lowerMultipleBond(g, a, degree, false, impacted);
  return {};
}

// link_chemistry._rebalance_terminal_heteroatoms (3.0.4: every impacted atom with a bad valence is looked at)
inline void rebalanceTerminal(Graph& g, std::set<int>& impacted, std::vector<int>& degree, std::set<int>& removed) {
  const std::vector<int> atoms(impacted.begin(), impacted.end());
  for (int a : atoms) {
    const std::string& el = g.element[a];
    if (g.valenceOk(a) || (el != "P" && el != "S" && el != "O" && el != "N")) continue;
    const std::vector<Neighbour> nbrs = g.neighbours(a);
    if (el == "P" || el == "S") {
      int pick = -1;
      for (auto& nb : nbrs) {
        const int o = nb.atom;
        if (nb.type != DOUBLE || g.element[o] != "O") continue;
        const std::vector<Neighbour> covalent = g.neighbours(o);
        if (g.res[o] == g.res[a] && covalent.size() == 1 && covalent[0].atom == a
            && rdkitValidValence(el, g.charge[a], degree[a] - 1) && (pick < 0 || o < pick)) pick = o;
      }
      if (pick >= 0) {
        g.setBond(a, pick, 1);
        g.charge[pick] = -1;
        degree[a] -= 1; degree[pick] -= 1;
        impacted.insert(pick);
      }
      continue;
    }
    struct Cand { int chargeS, nH, c, s; bool hasH; int charge; };
    std::vector<Cand> cands;
    for (auto& nb : nbrs) {
      const int c = nb.atom;
      if (nb.type != DOUBLE || g.res[c] != g.res[a]) continue;
      for (auto& sb : g.neighbours(c)) {
        const int s = sb.atom;
        if (sb.type != SINGLE || g.res[s] != g.res[a] || g.element[s] != el) continue;
        if (g.heavy(s) != std::vector<int>{c}) continue;
        const int nH = (int)g.hydrogens(s).size();
        const bool hasH = nH > 0;
        const int charge = g.charge[s] == -1 ? 0 : g.charge[s];
        if (rdkitValidValence(el, charge, degree[s] + 1 - (int)hasH)) cands.push_back({g.charge[s], nH, c, s, hasH, charge});
      }
    }
    if (cands.empty()) continue;
    bool same = true;
    for (auto& c : cands) same = same && c.chargeS == cands[0].chargeS && c.nH == cands[0].nH;
    if (!same) continue;
    const Cand& c = cands[0];
    if (c.hasH) g.displaceHydrogens(c.s, 1, removed);
    g.setBond(a, c.c, 1);
    g.setBond(c.c, c.s, 2);
    g.charge[c.s] = c.charge;
    degree[a] -= 1;
    degree[c.s] += 1 - (int)c.hasH;
    impacted.insert(c.s);
  }
}

// link_chemistry._resolve_overvalent_atoms: the impacted atoms still present
inline std::set<int> resolveOvervalent(Graph& g) {
  std::set<int> interAtoms;
  for (auto& [a, b, o] : g.inter) { interAtoms.insert(a); interAtoms.insert(b); }
  std::set<int> impacted(interAtoms);
  std::vector<int> carbons, others;
  for (int a : interAtoms) (g.element[a] == "C" ? carbons : others).push_back(a);
  std::vector<int> degree = g.degrees();
  std::set<int> removed;
  for (int a : carbons) if (g.overvalent(a, degree)) lowerMultipleBond(g, a, degree, true, impacted);
  rebalanceTerminal(g, impacted, degree, removed);
  std::vector<int> order = carbons;
  order.insert(order.end(), others.begin(), others.end());
  for (int a : order) {
    if (removed.count(a)) continue;
    const std::string& el = g.element[a];
    if (el == "S" && degree[a] == 3 && g.displaceHydrogens(a, 1, removed)) { degree[a] -= 1; continue; }
    if (!g.overvalent(a, degree)) continue;
    std::vector<int> gone;
    if (el == "C") gone = fixOvervalentCarbon(g, a, degree, removed, impacted);
    else if (el == "N" || el == "O") g.displaceHydrogens(a, degree[a] - defaultValence(el) - g.charge[a], removed);
    for (int x : gone) {
      for (int idx : g.adj[x]) {
        const Graph::BondRec& b = g.bondRecs[idx];
        if (!b.alive) continue;
        const int other = b.u == x ? b.v : b.u;
        if (!g.alive[other]) continue;
        g.removeBond(x, other);
      }
      removed.insert(x);
    }
    degree = g.degrees();     // (counted afresh: a displaced hydrogen counts until the end, as atomworks has it)
  }
  for (int x : removed) g.alive[x] = false;
  std::set<int> out;
  for (int a : impacted) if (g.alive[a]) out.insert(a);
  return out;
}

// link_chemistry.apply_link_product_charges
inline void applyCharges(Graph& g, const std::set<int>& impacted) {
  std::set<int> inter;
  for (auto& [a, b, o] : g.inter) if (g.alive[a] && g.alive[b]) { inter.insert(a); inter.insert(b); }
  for (int a : impacted) {
    const int deg = g.degree(a);
    if (deg == 1 && inter.count(a) && (*g.residues)[g.res[a]].names.size() > 1) {
      bool own = false;
      for (auto& nb : g.neighbours(a)) own = own || g.res[nb.atom] == g.res[a];
      if (!own)
        throw std::runtime_error("rosettafold3 (atomworks link chemistry): " + g.where(a) + " has a declared bond but no bond within its residue");
    }
    const std::string& e = g.element[a];
    const int q = g.charge[a];
    int to = 99;
    if (e == "B" && q == 0 && deg == 4) to = -1;
    else if (e == "C" && q == 1 && deg == 4) to = 0;
    else if (e == "N" && q == 0 && deg == 4) to = 1;
    else if (e == "O" && q == -1 && deg == 2) to = 0;
    else if (e == "O" && q == 0 && deg == 1) to = -1;
    else if (e == "P" && q == 0 && deg == 4) to = 1;
    else if (e == "S" && q == 0 && deg == 3) to = 1;
    else if (e == "SE" && q == 0 && deg == 1) to = -1;
    else if (e == "SE" && q == 0 && deg == 3) to = 1;
    else if (e == "O" && q == 0 && deg == 3) {
      bool oxygen = false;
      for (auto& nb : g.neighbours(a)) oxygen = oxygen || g.element[nb.atom] == "O";
      if (!oxygen) to = 1;
    }
    if (to != 99) g.charge[a] = to;
  }
}

// link_chemistry._normalize_linked_amides
inline void normaliseAmides(Graph& g, const std::set<int>& impacted) {
  std::set<int> removed;
  for (int a : impacted) {
    if (g.element[a] != "N" || g.charge[a] != 1) continue;
    bool amide = false;
    for (auto& c : g.neighbours(a))
      if (g.element[c.atom] == "C")
        for (auto& o : g.neighbours(c.atom)) amide = amide || (g.element[o.atom] == "O" && o.type == DOUBLE);
    if (!amide) continue;
    if (!g.displaceHydrogens(a, 1, removed))
      throw std::runtime_error("rosettafold3 (atomworks link chemistry): cannot neutralise the amide nitrogen " + g.where(a));
    g.charge[a] -= 1;
  }
  for (int x : removed) g.alive[x] = false;
}

// link_chemistry._validate_link_valence (explicit hydrogens: an under-valent atom implicit hydrogens could complete passes)
inline void validate(const Graph& g, const std::set<int>& impacted) {
  for (int a : impacted) {
    if (!g.alive[a] || g.valenceOk(a)) continue;
    const int deg = g.degree(a);
    bool completes = false;
    for (int h = 1; h <= 4 && !completes; ++h) completes = rdkitValidValence(g.element[a], g.charge[a], deg + h);
    if (completes) continue;
    throw std::runtime_error("rosettafold3 refuses this bond, as atomworks does: unresolved link valence at " + g.where(a)
                             + " (element=" + g.element[a] + ", charge=" + std::to_string(g.charge[a])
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
  std::vector<std::pair<const LinkResidue*, int>> partners;
  partners.reserve(2);
  const std::pair<const LinkResidue*, const std::string*> inputs[2] = {{&a, &aName}, {&b, &bName}};
  for (const auto& [res, name] : inputs) {
    const auto f = std::find(res->names.begin(), res->names.end(), *name);
    if (f == res->names.end()) throw std::runtime_error("Cannot infer link order: missing CCD atom " + res->code + "/" + *name);
    partners.push_back({res, (int)(f - res->names.begin())});
  }
  std::vector<std::set<int>> leavingMembers(partners.size());
  std::vector<int> stamp, queue, comp;
  for (size_t p = 0; p < partners.size(); ++p) {
    const auto [res, i] = partners[p];
    if (!residueHasLeaving(*res)) continue;
    const auto nbrs = residueNeighbours(*res);
    stamp.assign(res->names.size(), 0);
    int curStamp = 0;
    const auto groups = leavingGroupsForAtom(*res, nbrs, i, stamp, curStamp, queue, comp);
    for (const auto& grp : groups) leavingMembers[p].insert(grp.begin(), grp.end());
  }
  int order = 1;
  for (size_t p = 0; p < partners.size(); ++p) {   // (get_leaving_atom_bond_type as biotite's BondType: AROMATIC_SINGLE.. are 5..)
    const auto [res, i] = partners[p];
    const auto& members = leavingMembers[p];
    if (members.empty()) continue;
    for (auto& bond : res->bonds) {
      if (bond.i != i && bond.j != i) continue;
      if (members.count(bond.i == i ? bond.j : bond.i) && (bond.order != 1 || bond.aromatic)) {
        order = std::max(order, bond.aromatic ? bond.order + 4 : bond.order);
        break;
      }
    }
  }
  if (order != 1) {
    for (size_t p = 0; p < partners.size(); ++p) {
      if (order == 1) break;                       // (the first partner's capacity made it single: nothing left to cap)
      const auto [res, i] = partners[p];
      const auto& leaving = leavingMembers[p];
      int total = 0, retained = 0;
      for (auto& bond : res->bonds) {
        if (bond.i != i && bond.j != i) continue;
        total += bond.order;
        const int other = bond.i == i ? bond.j : bond.i;
        if (!isHydrogen(res->elements[other]) && !leaving.count(other)) retained += bond.order;
      }
      const std::string& element = res->elements[i];
      size_t count = 0;
      const RdkitValenceRow* rows = rdkitValenceRows(count);
      int fallback = INT32_MIN;
      for (size_t k = 0; k < count; ++k) if (element == rows[k].element) fallback = rows[k].defaultValence;
      if (fallback == INT32_MIN) throw std::runtime_error("Cannot infer link order: RDKit has no element " + element);
      int capacity = std::max(total, fallback) - retained;
      if (capacity < order && rdkitValidValence(element, res->charges[i], retained + order)) capacity = order;
      order = std::min(order, capacity);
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
  Groups groupsOf(residues.size());
  std::vector<std::vector<std::vector<int>>> nbrsCache(residues.size());
  std::vector<std::vector<int>> stampCache(residues.size());
  std::vector<int> curStamp(residues.size(), 0), hasLv(residues.size(), -1);
  std::vector<int> queue, comp;
  std::vector<int> linkedAtoms;
  linkedAtoms.reserve(g.inter.size() * 2);
  for (const auto& [a, b, o] : g.inter) { linkedAtoms.push_back(a); linkedAtoms.push_back(b); }
  for (int a : linkedAtoms) {
    const int r = g.res[a], local = a - g.offset[r];
    if (hasLv[r] < 0) hasLv[r] = residueHasLeaving(residues[r]) ? 1 : 0;
    if (!hasLv[r] || groupsOf[r].count(local)) continue;
    if (nbrsCache[r].empty()) {
      nbrsCache[r] = residueNeighbours(residues[r]);
      stampCache[r].assign(residues[r].names.size(), 0);
    }
    auto groups = leavingGroupsForAtom(residues[r], nbrsCache[r], local, stampCache[r], curStamp[r], queue, comp);
    if (!groups.empty()) groupsOf[r].emplace(local, std::move(groups));
  }
  const std::vector<int> before = g.charge;
  removeLeaving(g, groupsOf);
  restoreBondOrders(g, groupsOf);
  const std::set<int> impacted = resolveOvervalent(g);
  applyCharges(g, impacted);
  normaliseAmides(g, impacted);
  validate(g, impacted);
  std::vector<std::tuple<int, std::string, int>> out;
  for (size_t a = 0; a < g.name.size(); ++a)
    if (g.alive[a] && g.charge[a] != before[a]) out.push_back({g.res[a], g.name[a], g.charge[a]});
  return out;
}

}  // namespace lf
