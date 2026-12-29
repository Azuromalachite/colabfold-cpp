// Verify authored CCD stereo against its reference geometry before any model sees it, ranking each centre's
// substituents with the hierarchical CIP ranker below.
#pragma once
#include <array>
#include <cstdio>
#include <functional>
#include <deque>
#include "input_files.h"
#include "canon_rank.h"
#include "ccd_metal.h"

namespace lf::input {
using Vec3 = std::array<double,3>;
inline Vec3 minus(const Vec3& a, const Vec3& b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
inline double dot(const Vec3& a, const Vec3& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline double determinant(const Vec3& a, const Vec3& b, const Vec3& c) {
  return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);
}
// The hierarchical CIP ranker the authored-stereo check uses (IUPAC P-92.1.4-P-92.2: Rules 1a, 1b and 2), on the
// conventions of RDKit's rdCIPLabeler (Hanson, Musacchio, Mayfield et al., J. Chem. Inf. Model. 2018), which
// colabfold-jax checks the same labels with. Not canon_rank.h's assignAtomCIPRanks: that is RDKit's legacy
// whole-molecule refinement - an atom's entry its neighbours' global ranks, an aromatic bond counted 3, a P=O given no
// duplicate, capped at numAtoms/2+1 rounds - kept for canonicalisation and featurisation, where its RDKit parity is the
// point; ranked by it, 184 C12, 254 C12=N1 and 9TQ C28 took the wrong labels (Indigo 1.49 and rdCIPLabeler agree).
// A digraph grown lazily from the centre over the bond orders the CCD writes (Kekule): every multiple bond - P=O and
// S=O included - and every ring closure adds duplicate atoms, whose own substituents are phantoms (Z 0, as a lone pair
// is). The one exception is a multiple bond AT the centre (a sulfoxide's or a phosphonate's >S=O, >P=O), which is not
// duplicated, so that the label does not depend on whether the entry drew S=O or S+-O- (rdCIPLabeler's rule; Indigo
// duplicates it: 68 CCD components' verdicts turn on this). Two branches are compared sphere by
// sphere, each node's substituents explored highest-ranked first, by Rule 1a (Z), then over the whole digraph again by
// Rule 1b (a ring-closure duplicate above any other node, and the nearer its original to the centre the higher - the
// pre-2013 form rdCIPLabeler uses) and Rule 2 (mass: H < D < T).
class CipRanker {
 public:
  struct Neighbour { int atom, order; };
  CipRanker(std::vector<int> z, std::vector<int> mass, std::vector<std::vector<Neighbour>> bonds,
            std::vector<int> duplicateZ2 = {})
      : z_(std::move(z)), mass_(std::move(mass)), bonds_(std::move(bonds)), duplicateZ2_(std::move(duplicateZ2)) {}
  // The branches from `centre` to `substituents`, highest first. Throws when two tie on Rules 1a, 1b and 2 (a
  // pseudoasymmetric or constitutionally equivalent pair, which Rules 3-5 would be needed for) or the digraph runs past
  // its budget.
  std::vector<int> order(int centre, const std::vector<int>& substituents) {
    nodes_.clear(); sorted_.clear();
    nodes_.push_back({centre, -1, 0, 0, z_[centre], mass_[centre], false, false});
    std::vector<int> branches;
    for (int s : substituents) {
      int found = -1;
      for (int k : children(0)) if (!nodes_[k].duplicate && nodes_[k].atom == s) found = k;
      if (found < 0) throw std::runtime_error("CIP ranking names a substituent that is not bonded to its centre");
      branches.push_back(found);
    }
    std::stable_sort(branches.begin(), branches.end(), [&](int a, int b) { return compareAll(a, b, kRules) > 0; });
    for (size_t i = 1; i < branches.size(); ++i) if (!compareAll(branches[i - 1], branches[i], kRules))
      throw std::runtime_error("Native CIP ranks cannot distinguish this authored CCD stereocentre");
    std::vector<int> atoms;
    for (int b : branches) atoms.push_back(nodes_[b].atom);
    return atoms;
  }

 private:
  static constexpr int kRules = 3;              // 1a, 1b, 2
  static constexpr size_t kBudget = 2000000;    // digraph nodes for one centre
  struct Node { int atom, parent, depth, distance, z, mass; bool duplicate, ring; std::vector<int> kids; bool grown = false; };
  std::vector<int> z_, mass_;
  std::vector<std::vector<Neighbour>> bonds_;
  std::vector<int> duplicateZ2_;   // twice the mean Z of a bond duplicate, indexed by its parent atom
  std::vector<Node> nodes_;
  std::map<std::pair<int,int>, std::vector<int>> sorted_;   // (node, rules) -> its children, highest first

  int add(int atom, int parent, int distance, bool duplicate, bool ring = false) {
    if (nodes_.size() >= kBudget)
      throw std::runtime_error("Native CIP ranking of this authored CCD stereocentre exceeds its digraph budget");
    const int depth = nodes_[parent].depth + 1;
    nodes_.push_back({atom, parent, depth, distance, z_[atom], mass_[atom], duplicate, ring});
    return (int)nodes_.size() - 1;
  }
  int ancestorDepth(int node, int atom) const {  // the depth of `atom` on the path root..node, else -1
    for (int k = node; k >= 0; k = nodes_[k].parent) if (nodes_[k].atom == atom) return nodes_[k].depth;
    return -1;
  }
  const std::vector<int>& children(int node) {
    if (nodes_[node].grown) return nodes_[node].kids;
    std::vector<int> kids;
    if (!nodes_[node].duplicate) {
      const int atom = nodes_[node].atom, depth = nodes_[node].depth;
      const int parentAtom = nodes_[node].parent >= 0 ? nodes_[nodes_[node].parent].atom : -1;
      const bool atCentre = node == 0;   // (no bond-order duplicates across a bond at the centre)
      for (const auto& [other, order] : bonds_[atom]) {
        if (other == parentAtom) {                       // the bond back: its multiplicity, as duplicates
          if (nodes_[node].parent != 0) for (int k = 1; k < order; ++k) kids.push_back(add(other, node, depth - 1, true));
          continue;
        }
        const int closure = ancestorDepth(node, other);
        if (closure >= 0) {                              // a ring closure: a duplicate, and one more a multiplicity
          kids.push_back(add(other, node, closure, true, true));
          for (int k = 1; k < order; ++k) kids.push_back(add(other, node, closure, true));
          continue;
        }
        kids.push_back(add(other, node, depth + 1, false));
        if (!atCentre) for (int k = 1; k < order; ++k) kids.push_back(add(other, node, depth + 1, true));
      }
    }
    nodes_[node].kids = std::move(kids);
    nodes_[node].grown = true;
    return nodes_[node].kids;
  }
  // one rule's key of a node (a phantom, -1, is 0 under every rule: below every atom, level with every non-ring node
  // under Rule 1b)
  int key(int node, int rule) const {
    if (node < 0) return 0;
    const auto& n = nodes_[node];
    if (rule == 0) {
      // Scale every Z by two so half-integers compare exactly. Ring closures keep the real atom's Z.
      if (n.duplicate && !n.ring && !duplicateZ2_.empty()) {
        const int z2 = duplicateZ2_[nodes_[n.parent].atom];
        if (z2) return z2;
      }
      return 2 * n.z;
    }
    return rule == 1 ? (n.ring ? 1000000 - n.distance : 0) : n.mass;
  }
  const std::vector<int>& sortedChildren(int node, int rules) {
    const auto found = sorted_.find({node, rules});
    if (found != sorted_.end()) return found->second;
    std::vector<int> kids = children(node);
    std::stable_sort(kids.begin(), kids.end(), [&](int a, int b) { return compareAll(a, b, rules) > 0; });
    return sorted_[{node, rules}] = std::move(kids);
  }
  // Rules 0..rules-1 in turn, each over the whole digraph
  int compareAll(int a, int b, int rules) {
    for (int rule = 0; rule < rules; ++rule) if (const int c = compare(a, b, rule)) return c;
    return 0;
  }
  // One rule, sphere by sphere: the two nodes, then the sets of substituents of each pair of corresponding nodes in
  // the order the earlier spheres established, the highest-ranked branch's first (children sorted by this rule and
  // those before it). Missing substituents are phantoms.
  int compare(int a, int b, int rule) {
    if (const int c = (key(a, rule) > key(b, rule)) - (key(a, rule) < key(b, rule))) return c;
    std::deque<std::pair<int,int>> queue{{a, b}};
    while (!queue.empty()) {
      const auto [x, y] = queue.front(); queue.pop_front();
      const auto kx = x >= 0 ? sortedChildren(x, rule + 1) : std::vector<int>{};
      const auto ky = y >= 0 ? sortedChildren(y, rule + 1) : std::vector<int>{};
      const size_t width = std::max(kx.size(), ky.size());
      for (size_t i = 0; i < width; ++i) {
        const int p = i < kx.size() ? kx[i] : -1, q = i < ky.size() ? ky[i] : -1;
        if (const int c = (key(p, rule) > key(q, rule)) - (key(p, rule) < key(q, rule))) return c;
      }
      for (size_t i = 0; i < width; ++i) {
        const int p = i < kx.size() ? kx[i] : -1, q = i < ky.size() ? ky[i] : -1;
        if (p >= 0 || q >= 0) queue.push_back({p, q});
      }
    }
    return 0;
  }
};

// A Kekule structure for value_order AROM bonds (a userCCD may write them; the wwPDB CCD writes none). Each aromatic
// atom's valence - C 4, B, N and P 3, O, S and Se 2, shifted by the formal charge - less the bonds it has, an aromatic
// bond counted once: atoms with remaining valence may take one aromatic double bond, and neutral aromatic carbons must
// take one (whether hydrogens are explicit or omitted). Solved in polynomial time via Edmonds' blossom algorithm: first
// augment from every required atom (by the matching matroid property, all are coverable iff greedy augmentation covers
// all), then maximize matched optional atoms so pyridines/pyrazines take full double bonds while omitted-H pyrroles and
// indoles leave their [nH] single-bonded. Refused when no assignment satisfies every required atom.
inline void kekuliseAromatic(const std::vector<int>& z, const std::vector<int>& charge,
                             std::vector<std::array<int,3>>& bonds /* from, to, order; 0 = aromatic */,
                             std::vector<int>* duplicateZ2 = nullptr) {
  if (duplicateZ2) duplicateZ2->clear();
  const int n = (int)z.size();
  std::vector<int> order;
  for (size_t i = 0; i < bonds.size(); ++i) if (!bonds[i][2]) order.push_back((int)i);
  if (order.empty()) return;
  std::vector<int64_t> valence(n, 0);
  std::vector<int> aromatic(n, 0);
  for (const auto& b : bonds) {
    if (b[0] < 0 || b[0] >= n || b[1] < 0 || b[1] >= n)
      throw std::runtime_error("Cannot kekulise the authored CCD's aromatic bonds to rank its stereochemistry");
    for (int end : {b[0], b[1]}) { valence[end] += b[2] ? b[2] : 1; aromatic[end] += !b[2]; }
  }
  std::vector<bool> cap(n, false), must(n, false);
  for (int i = 0; i < n; ++i) {
    if (!aromatic[i]) continue;
    const int64_t c = charge[i];
    const int64_t target = z[i] == 6 ? 4 - std::llabs(c) : z[i] == 5 ? 3 - c : z[i] == 7 || z[i] == 15 ? 3 + c :
                           z[i] == 8 || z[i] == 16 || z[i] == 34 ? 2 + c : -1;
    const int64_t diff = target - valence[i];
    if (target < 0 || diff < 0)
      throw std::runtime_error("Cannot kekulise the authored CCD's aromatic bonds to rank its stereochemistry");
    cap[i] = diff > 0;
    must[i] = z[i] == 6 && c == 0 && diff > 0;
  }
  // Each optional vertex o (cap && !must) gets a dummy leaf vertex n + optIdx[o] during Phase 1 so standard
  // Edmonds' blossom can shift an optional vertex out of the matching when needed to cover all required carbons.
  std::vector<int> optDummy(n, -1);
  int totalN = n;
  for (int i = 0; i < n; ++i) if (cap[i] && !must[i]) optDummy[i] = totalN++;
  std::vector<std::vector<int>> adj(totalN);
  for (int idx : order) {
    const int u = bonds[idx][0], v = bonds[idx][1];
    if (u != v && cap[u] && cap[v]) { adj[u].push_back(v); adj[v].push_back(u); }
  }
  std::vector<int> match(totalN, -1), parent(totalN, -1), base(totalN), q(totalN), used(totalN, 0), lcaMark(totalN, 0);
  int lcaTick = 0;
  auto lca = [&](int a, int b) {
    ++lcaTick;
    while (true) {
      a = base[a]; lcaMark[a] = lcaTick;
      if (match[a] == -1) break;
      a = parent[match[a]];
    }
    while (true) {
      b = base[b];
      if (lcaMark[b] == lcaTick) return b;
      b = parent[match[b]];
    }
  };
  auto markPath = [&](int v, int b, int child, std::vector<bool>& blossom) {
    while (base[v] != b) {
      blossom[base[v]] = blossom[base[match[v]]] = true;
      parent[v] = child;
      child = match[v];
      v = parent[match[v]];
    }
  };
  auto augment = [&](int root, bool allowUnmatchOpt) -> bool {
    std::fill(used.begin(), used.end(), 0);
    std::fill(parent.begin(), parent.end(), -1);
    for (int i = 0; i < totalN; ++i) base[i] = i;
    used[root] = 1;
    int qh = 0, qt = 0;
    q[qt++] = root;
    while (qh < qt) {
      const int v = q[qh++];
      auto visit = [&](int to) -> bool {
        if (base[v] == base[to] || match[v] == to) return false;
        if (to == root || (match[to] != -1 && parent[match[to]] != -1)) {
          const int curbase = lca(v, to);
          std::vector<bool> blossom(totalN, false);
          markPath(v, curbase, to, blossom);
          markPath(to, curbase, v, blossom);
          for (int i = 0; i < totalN; ++i) if (blossom[base[i]]) {
            base[i] = curbase;
            if (!used[i]) { used[i] = 1; q[qt++] = i; }
          }
        } else if (parent[to] == -1) {
          parent[to] = v;
          if (match[to] == -1) {
            for (int cur = to, pv, ppv; cur != -1; cur = ppv) {
              pv = parent[cur]; ppv = match[pv];
              match[cur] = pv; match[pv] = cur;
            }
            if (to >= n) { const int real = match[to]; match[real] = -1; match[to] = -1; }
            return true;
          }
          const int nxt = match[to];
          used[nxt] = 1;
          q[qt++] = nxt;
        }
        return false;
      };
      for (int to : adj[v]) if (visit(to)) return true;
      if (allowUnmatchOpt && v < n && optDummy[v] >= 0 && match[v] != -1) {
        if (visit(optDummy[v])) return true;
      }
    }
    return false;
  };
  for (int i = 0; i < n; ++i) if (must[i] && match[i] == -1 && !augment(i, true))
    throw std::runtime_error("Cannot kekulise the authored CCD's aromatic bonds to rank its stereochemistry");
  for (int i = 0; i < n; ++i) if (cap[i] && !must[i] && match[i] == -1) augment(i, false);
  // IUPAC P-92.1.4.4: in a fully matched, simple C/N aromatic cycle both alternating
  // placements are possible. Each atom's bond duplicate gets the mean Z of its two
  // ring neighbours, independent of which edge the matching happened to choose.
  if (duplicateZ2) {
    duplicateZ2->assign(n, 0);
    std::vector<bool> seen(n, false);
    for (int i = 0; i < n; ++i) {
      if (!aromatic[i] || seen[i]) continue;
      std::vector<int> part{i};
      seen[i] = true;
      bool cycle = true;
      for (size_t k = 0; k < part.size(); ++k) {
        const int u = part[k];
        if (aromatic[u] != 2 || adj[u].size() != 2 || match[u] < 0 || charge[u] || (z[u] != 6 && z[u] != 7))
          cycle = false;
        for (int v : adj[u]) if (!seen[v]) { seen[v] = true; part.push_back(v); }
      }
      if (cycle && part.size() >= 4)
        for (int u : part) (*duplicateZ2)[u] = z[adj[u][0]] + z[adj[u][1]];
    }
  }
  for (int idx : order) {
    auto& b = bonds[idx];
    if (b[0] != b[1] && match[b[0]] == b[1]) {
      b[2] = 2;
      match[b[0]] = match[b[1]] = -1;
    } else {
      b[2] = 1;
    }
  }
}
// A P, S or As carrying two or more terminal oxygens (an O with no other heavy neighbour) is no stereocentre: =O and
// OH/O- are one by resonance and proton exchange, so a declared R/S there depends on how the entry was drawn (G1G PB,
// GTA P2). colabfold-jax's _enforceable_stereo drops it; so does this. A sulfoxide (one terminal O) is still checked.
inline bool resonantTerminalOxygens(int centre, const std::vector<int>& z, const std::vector<std::vector<int>>& neighbours) {
  if (z[centre] != 15 && z[centre] != 16 && z[centre] != 33) return false;
  int terminal = 0;
  for (int o : neighbours[centre]) {
    if (z[o] != 8) continue;
    int heavy = 0;
    for (int k : neighbours[o]) heavy += z[k] != 1;
    terminal += heavy == 1;
  }
  return terminal >= 2;
}
inline void validateStereo(const Block& block, bool annotated = true) {
  if (const auto found = block.find("chem_comp_bond"); found != block.end()) {
    const auto& bonds = found->second;
    if (annotated) for (size_t i = 0; i < bonds.at("atom_id_1").size(); ++i)
      rejectDeclaredCcdMetalBond(upper(at(bonds, "pdbx_metal_coordination_flag", i)),
                                upper(at(bonds, "pdbx_metal_pi_flag", i)),
                                bonds.count("comp_id") ? at(bonds, "comp_id", i) :
                                block.count("chem_comp") ? at(block.at("chem_comp"), "id", 0) : "");
  }
  if (!block.count("chem_comp_atom")) return;
  const auto& atoms = block.at("chem_comp_atom");
  const auto n = atoms.at("atom_id").size();
  std::map<std::string,int> indices;
  std::vector<Vec3> xyz;
  std::vector<std::string> stereo;
  chem::Graph g;
  bool ideal = true;
  for (size_t i = 0; i < n; ++i) for (const auto* axis : {"x", "y", "z"})
    ideal &= std::isfinite(rfd4p::cif::safeFloat(at(atoms, std::string("pdbx_model_Cartn_")+axis+"_ideal", i)));
  for (size_t i = 0; i < n; ++i) {
    const auto name = at(atoms,"atom_id",i);
    if (!indices.emplace(name,(int)i).second) throw std::runtime_error("Duplicate CCD atom name " + name);
    chem::Atom a;
    a.symbol=at(atoms,"type_symbol",i); a.element=elementNumber(upper(a.symbol));
    a.charge=integer(number(rfd4p::cif::safeFloat(at(atoms,"charge",i),0)),"CCD charge",INT32_MIN);
    if (a.charge < -99 || a.charge > 99) throw std::runtime_error("CCD charge out of range");
    a.hasHydrogens=true; // The authored graph, with no inferred atoms.
    g.atoms.push_back(a);
    Vec3 point;
    for (int k=0;k<3;++k) point[k]=rfd4p::cif::safeFloat(at(atoms,
        (ideal ? "pdbx_model_Cartn_" : "model_Cartn_")+std::string(1,"xyz"[k])+(ideal ? "_ideal" : ""),i));
    xyz.push_back(point); stereo.push_back(at(atoms,"pdbx_stereo_config",i));
  }
  g.writtenNeighbours.resize(n);
  const auto bondsIt=block.find("chem_comp_bond");
  if (bondsIt!=block.end()) {
    const auto& bonds=bondsIt->second;
    for (size_t i=0;i<bonds.at("atom_id_1").size();++i) {
      const auto left=indices.find(at(bonds,"atom_id_1",i)),right=indices.find(at(bonds,"atom_id_2",i));
      if (left==indices.end() || right==indices.end()) throw std::runtime_error("CCD bond names an absent atom");
      const auto order=upper(at(bonds,"value_order",i));
      double numeric=order=="SING"?1:order=="DOUB"?2:order=="TRIP"?3:order=="QUAD"?4:order=="AROM"?1.5:0;
      if (!numeric) throw std::runtime_error("Cannot validate CCD bond order " + order);
      const int index=(int)g.bonds.size();
      g.bonds.push_back({left->second,right->second,numeric});
      g.writtenNeighbours[left->second].push_back(index); g.writtenNeighbours[right->second].push_back(index);
    }
  }
  bool asked=false;
  for (const auto& s:stereo) asked|=s=="R" || s=="S";
  if (bondsIt!=block.end()) for (const auto& [k,values]:bondsIt->second)
    if(k=="pdbx_stereo_config") for(const auto& s:values) asked|=s=="E" || s=="Z";
  if (!asked) return;
  if (!n) throw std::runtime_error("Empty stereochemical CCD");
  // the ranker's view: atomic numbers (D and T are hydrogen; an element no table names - ASX's and GLX's X - is 0, as
  // RDKit's dummy atom is), masses for Rule 2 (only H < D < T can differ: the CCD names no other isotope), the Kekule
  // bond orders
  std::vector<int> z(n), mass(n, 0), charge(n);
  for (size_t i = 0; i < n; ++i) {
    const auto symbol = upper(g.atoms[i].symbol);
    z[i] = symbol == "D" || symbol == "T" ? 1 : g.atoms[i].element;
    mass[i] = symbol == "D" ? 2 : symbol == "T" ? 3 : z[i] == 1 ? 1 : 0;
    charge[i] = g.atoms[i].charge;
  }
  std::vector<std::array<int,3>> kekule;
  for (const auto& b : g.bonds) kekule.push_back({b.from, b.to, b.order == 1.5 ? 0 : (int)b.order});
  std::vector<int> duplicateZ2;
  kekuliseAromatic(z, charge, kekule, &duplicateZ2);
  std::vector<std::vector<CipRanker::Neighbour>> bondsOf(n);
  std::vector<std::vector<int>> neighbourAtoms(n);
  for (const auto& b : kekule) {
    bondsOf[b[0]].push_back({b[1], b[2]}); bondsOf[b[1]].push_back({b[0], b[2]});
    neighbourAtoms[b[0]].push_back(b[1]); neighbourAtoms[b[1]].push_back(b[0]);
  }
  CipRanker ranker(z, mass, bondsOf, std::move(duplicateZ2));
  const auto adjacency=chem::adjacency(g);
  const std::string code = block.count("chem_comp") ? at(block.at("chem_comp"), "id", 0) :
                           atoms.count("comp_id") ? at(atoms, "comp_id", 0) : "";
  auto finite=[&](int i) {
    for(double v:xyz[i]) if(!std::isfinite(v)) throw std::runtime_error("Unresolved local CCD stereochemistry; provide complete reference coordinates");
  };
  auto label=[&](int i) { return code + ":" + at(atoms, "atom_id", (size_t)i); };
  auto priority=[&](int centre, const std::vector<int>& neighbors, const std::string& where) {
    try { return ranker.order(centre, neighbors); }
    catch (const std::runtime_error& e) { throw std::runtime_error(std::string(e.what()) + " (" + where + ")"); }
  };
  for(size_t i=0;i<n;++i) {
    if(stereo[i]!="R" && stereo[i]!="S") continue;
    if (resonantTerminalOxygens((int)i, z, neighbourAtoms)) {
      fprintf(stderr, "job: not enforcing declared %s at %s:%s: two terminal oxygens make it no stereocentre\n",
              stereo[i].c_str(), code.c_str(), at(atoms, "atom_id", i).c_str());
      continue;
    }
    std::vector<int> neighbors;
    for(const auto& b:adjacency[i]) neighbors.push_back(b.atom);
    // (three neighbours and a lone pair - SAM's sulfonium SD, a sulfoxide, a phosphine: the lone pair ranks lowest, as
    // RDKit's CIP has it, and points away from the other three, so the centre itself stands in for it in the volume)
    if(neighbors.size()!=4 && neighbors.size()!=3)
      throw std::runtime_error("Authored tetrahedral CCD stereo requires three or four explicit reference neighbors");
    neighbors=priority((int)i, neighbors, label((int)i));
    for(int j:neighbors) finite(j);
    finite((int)i);
    const Vec3& last=neighbors.size()==4 ? xyz[neighbors[3]] : xyz[i];
    const double volume=determinant(minus(xyz[neighbors[0]],last),minus(xyz[neighbors[1]],last),minus(xyz[neighbors[2]],last));
    if(!std::isfinite(volume) || std::abs(volume)<1e-8) throw std::runtime_error("Degenerate tetrahedral CCD reference geometry");
    if(stereo[i]!=(volume<0?"R":"S"))
      throw std::runtime_error("Declared CCD stereochemistry conflicts with its reference geometry (" + label((int)i) +
                               " is declared " + stereo[i] + ", its geometry " + (volume<0?"R":"S") + ")");
  }
  if(bondsIt==block.end()) return;
  const auto& bonds=bondsIt->second;
  for(size_t i=0;i<g.bonds.size();++i) {
    const auto expected=at(bonds,"pdbx_stereo_config",i);
    if(expected!="E" && expected!="Z") continue;
    const auto& bond=g.bonds[i];
    if(bond.order!=2) throw std::runtime_error("E/Z stereo requires a double bond");
    auto first=[&](int atom,int other) {
      std::vector<int> neighbors;
      for(const auto& b:adjacency[atom]) if(b.atom!=other) neighbors.push_back(b.atom);
      // (one substituent and a lone pair - benzamidine's imine N1: the lone pair ranks lowest, so the substituent decides)
      if(neighbors.size()!=1 && neighbors.size()!=2)
        throw std::runtime_error("E/Z stereo requires one or two explicit reference substituents at each endpoint");
      return priority(atom, neighbors, label(bond.from) + "=" + at(atoms, "atom_id", (size_t)bond.to))[0];
    };
    int a=first(bond.from,bond.to),b=first(bond.to,bond.from);
    for(int j:{a,b,bond.from,bond.to}) finite(j);
    const auto axis=minus(xyz[bond.to],xyz[bond.from]);
    auto left=minus(xyz[a],xyz[bond.from]),right=minus(xyz[b],xyz[bond.to]);
    const double length=dot(axis,axis);
    if(!std::isfinite(length) || length<1e-8) throw std::runtime_error("Degenerate double-bond CCD reference geometry");
    const double l=dot(left,axis)/length,r=dot(right,axis)/length;
    for(int k=0;k<3;++k){left[k]-=l*axis[k];right[k]-=r*axis[k];}
    const double sign=dot(left,right);
    if(!std::isfinite(sign) || std::abs(sign)<1e-8) throw std::runtime_error("Degenerate E/Z CCD reference geometry");
    if(expected!=(sign>0?"Z":"E"))
      throw std::runtime_error("Declared CCD E/Z stereochemistry conflicts with its reference geometry (" + label(bond.from) +
                               "=" + at(atoms, "atom_id", (size_t)bond.to) + " is declared " + expected + ", its geometry " +
                               (sign>0?"Z":"E") + ")");
  }
}
inline void validateCcdReferences(const std::string& text, bool annotated = true) {
  std::string part;
  for (const auto& token : rfd4p::cif::tokenize(text, true)) {
    if (!token.quoted && token.value.rfind("data_", 0) == 0 && !part.empty()) {
      validateStereo(cif(part), annotated); part.clear();
    }
    part += (token.quoted ? quote(token.value) : token.value) + "\n";
  }
  if (!part.empty()) validateStereo(cif(part), annotated);
}
} // namespace lf::input
