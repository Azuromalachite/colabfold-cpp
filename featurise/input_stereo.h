// Verify authored CCD stereo against its reference geometry before any model sees it, ranking each centre's
// substituents with the hierarchical CIP ranker below.
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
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
      : z_(std::move(z)), mass_(std::move(mass)), bonds_(std::move(bonds)), duplicateZ2_(std::move(duplicateZ2)) {
    const size_t n = z_.size();
    if (n > (size_t)INT32_MAX) throw std::out_of_range("CIP ranker atom count exceeds int32");
    if (mass_.size() != n) throw std::invalid_argument("CIP ranker mass length does not match z");
    if (bonds_.size() != n) throw std::invalid_argument("CIP ranker bonds length does not match z");
    if (!duplicateZ2_.empty() && duplicateZ2_.size() != n)
      throw std::invalid_argument("CIP ranker duplicateZ2 length does not match z");
    for (const auto& adj : bonds_) {
      for (const auto& nb : adj) {
        if (nb.atom < 0 || (size_t)nb.atom >= n)
          throw std::out_of_range("CIP ranker neighbour atom index out of range");
      }
    }
  }
  // The branches from `centre` to `substituents`, highest first. Throws when two tie on Rules 1a, 1b and 2 (a
  // pseudoasymmetric or constitutionally equivalent pair, which Rules 3-5 would be needed for) or the digraph runs past
  // its budget.
  std::vector<int> order(int centre, const std::vector<int>& substituents) {
    if (centre < 0 || (size_t)centre >= z_.size())
      throw std::out_of_range("CIP ranker centre atom index out of range");
    nodes_.clear();
    kidPool_.clear();
    queue_.clear();
    nodes_.push_back({centre, -1, 0, 0, z_[centre], mass_[centre], -1, 0, {-1, -1, -1}, 0});
    std::vector<int> branches;
    branches.reserve(substituents.size());
    const auto [rootOff, rootLen] = children(0);
    for (int s : substituents) {
      int found = -1;
      for (int i = 0; i < rootLen; ++i) {
        const int k = kidPool_[rootOff + i];
        if (!nodes_[k].isDuplicate() && nodes_[k].atom == s) found = k;
      }
      if (found < 0) throw std::runtime_error("CIP ranking names a substituent that is not bonded to its centre");
      branches.push_back(found);
    }
    std::stable_sort(branches.begin(), branches.end(), [&](int a, int b) { return compareAll(a, b, kRules) > 0; });
    for (size_t i = 1; i < branches.size(); ++i) if (!compareAll(branches[i - 1], branches[i], kRules))
      throw std::runtime_error("Native CIP ranks cannot distinguish this authored CCD stereocentre");
    std::vector<int> atoms;
    atoms.reserve(branches.size());
    for (int b : branches) atoms.push_back(nodes_[b].atom);
    return atoms;
  }

 private:
  static constexpr int kRules = 3;              // 1a, 1b, 2
  static constexpr size_t kBudget = 2000000;    // digraph nodes for one centre
  static constexpr uint8_t kFlagDuplicate = 1;
  static constexpr uint8_t kFlagRing = 2;
  static constexpr uint8_t kFlagGrown = 4;
  struct Node {
    int atom, parent, depth, distance, z, mass;
    int kidOff, kidLen;
    std::array<int, 3> sortedOff;
    uint8_t flags;
    bool isDuplicate() const noexcept { return (flags & kFlagDuplicate) != 0; }
    bool isRing() const noexcept { return (flags & kFlagRing) != 0; }
    bool isGrown() const noexcept { return (flags & kFlagGrown) != 0; }
  };
  struct Span { int off, len; };
  std::vector<int> z_, mass_;
  std::vector<std::vector<Neighbour>> bonds_;
  std::vector<int> duplicateZ2_;   // twice the mean Z of a bond duplicate, indexed by its parent atom
  std::vector<Node> nodes_;
  std::vector<int> kidPool_;       // append-only storage for both raw and per-rule sorted child lists
  std::vector<std::pair<int, int>> queue_;  // stack-disciplined reusable BFS queue across recursive compare()

  int add(int atom, int parent, int distance, bool duplicate, bool ring = false) {
    if (nodes_.size() >= kBudget)
      throw std::runtime_error("Native CIP ranking of this authored CCD stereocentre exceeds its digraph budget");
    const int depth = nodes_[parent].depth + 1;
    const uint8_t flags = (uint8_t)((duplicate ? kFlagDuplicate : 0) | (ring ? kFlagRing : 0));
    nodes_.push_back({atom, parent, depth, distance, z_[atom], mass_[atom], -1, 0, {-1, -1, -1}, flags});
    return (int)nodes_.size() - 1;
  }
  int ancestorDepth(int node, int atom) const noexcept {  // the depth of `atom` on the path root..node, else -1
    for (int k = node; k >= 0; k = nodes_[k].parent) if (nodes_[k].atom == atom) return nodes_[k].depth;
    return -1;
  }
  Span children(int node) {
    if (nodes_[node].isGrown()) return {nodes_[node].kidOff, nodes_[node].kidLen};
    int tmpStack[16];
    std::vector<int> tmpHeap;
    int nOut = 0;
    auto pushKid = [&](int idx) {
      if (!tmpHeap.empty()) {
        tmpHeap.push_back(idx);
      } else if (nOut < 16) {
        tmpStack[nOut++] = idx;
      } else {
        tmpHeap.reserve(32);
        tmpHeap.assign(tmpStack, tmpStack + nOut);
        tmpHeap.push_back(idx);
      }
    };
    if (!nodes_[node].isDuplicate()) {
      const int atom = nodes_[node].atom, depth = nodes_[node].depth;
      const int parentNode = nodes_[node].parent;
      const int parentAtom = parentNode >= 0 ? nodes_[parentNode].atom : -1;
      const bool atCentre = node == 0;   // (no bond-order duplicates across a bond at the centre)
      for (const auto& [other, order] : bonds_[atom]) {
        if (other == parentAtom) {                       // the bond back: its multiplicity, as duplicates
          if (parentNode != 0) for (int k = 1; k < order; ++k) pushKid(add(other, node, depth - 1, true));
          continue;
        }
        const int closure = ancestorDepth(node, other);
        if (closure >= 0) {                              // a ring closure: a duplicate, and one more a multiplicity
          pushKid(add(other, node, closure, true, true));
          for (int k = 1; k < order; ++k) pushKid(add(other, node, closure, true));
          continue;
        }
        pushKid(add(other, node, depth + 1, false));
        if (!atCentre) for (int k = 1; k < order; ++k) pushKid(add(other, node, depth + 1, true));
      }
    }
    const int* src = tmpHeap.empty() ? tmpStack : tmpHeap.data();
    const int len = tmpHeap.empty() ? nOut : (int)tmpHeap.size();
    const int off = (int)kidPool_.size();
    if (len > 0) kidPool_.insert(kidPool_.end(), src, src + len);
    nodes_[node].kidOff = off;
    nodes_[node].kidLen = len;
    nodes_[node].flags |= kFlagGrown;
    return {off, len};
  }
  // one rule's key of a node (a phantom, -1, is 0 under every rule: below every atom, level with every non-ring node
  // under Rule 1b)
  int key(int node, int rule) const noexcept {
    if (node < 0) return 0;
    const auto& n = nodes_[node];
    if (rule == 0) {
      // Scale every Z by two so half-integers compare exactly. Ring closures keep the real atom's Z.
      if (n.isDuplicate() && !n.isRing() && !duplicateZ2_.empty()) {
        const int z2 = duplicateZ2_[nodes_[n.parent].atom];
        if (z2) return z2;
      }
      return 2 * n.z;
    }
    return rule == 1 ? (n.isRing() ? 1000000 - n.distance : 0) : n.mass;
  }
  Span sortedChildren(int node, int rules) {
    const int slot = rules - 1;
    const int cached = nodes_[node].sortedOff[slot];
    if (cached >= 0) return {cached, nodes_[node].kidLen};
    const Span raw = children(node);
    if (raw.len <= 1) {
      nodes_[node].sortedOff[slot] = raw.off;
      return raw;
    }
    int tmpStack[16];
    std::vector<int> tmpHeap;
    int* kids = tmpStack;
    if (raw.len <= 16) {
      for (int i = 0; i < raw.len; ++i) tmpStack[i] = kidPool_[raw.off + i];
    } else {
      tmpHeap.assign(kidPool_.begin() + raw.off, kidPool_.begin() + raw.off + raw.len);
      kids = tmpHeap.data();
    }
    std::stable_sort(kids, kids + raw.len, [&](int a, int b) { return compareAll(a, b, rules) > 0; });
    const int off = (int)kidPool_.size();
    kidPool_.insert(kidPool_.end(), kids, kids + raw.len);
    nodes_[node].sortedOff[slot] = off;
    return {off, raw.len};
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
    const size_t qBase = queue_.size();
    queue_.push_back({a, b});
    size_t qh = qBase;
    int result = 0;
    while (qh < queue_.size()) {
      const auto [x, y] = queue_[qh++];
      const Span kx = x >= 0 ? sortedChildren(x, rule + 1) : Span{0, 0};
      const Span ky = y >= 0 ? sortedChildren(y, rule + 1) : Span{0, 0};
      const int width = kx.len > ky.len ? kx.len : ky.len;
      const int* pool = kidPool_.data();
      for (int i = 0; i < width; ++i) {
        const int p = i < kx.len ? pool[kx.off + i] : -1;
        const int q = i < ky.len ? pool[ky.off + i] : -1;
        if (const int c = (key(p, rule) > key(q, rule)) - (key(p, rule) < key(q, rule))) {
          result = c;
          queue_.resize(qBase);
          return result;
        }
      }
      for (int i = 0; i < width; ++i) {
        const int p = i < kx.len ? pool[kx.off + i] : -1;
        const int q = i < ky.len ? pool[ky.off + i] : -1;
        if (p >= 0 || q >= 0) queue_.push_back({p, q});
      }
    }
    queue_.resize(qBase);
    return result;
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
  if (z.size() > (size_t)INT32_MAX / 2)
    throw std::out_of_range("kekuliseAromatic: atom count exceeds int32");
  if (charge.size() != z.size())
    throw std::invalid_argument("kekuliseAromatic: charge length does not match z");
  const int n = (int)z.size();
  std::vector<int> order;
  for (size_t i = 0; i < bonds.size(); ++i) {
    if (bonds[i][2] < 0)
      throw std::invalid_argument("kekuliseAromatic: negative bond order");
    if (!bonds[i][2]) order.push_back((int)i);
  }
  if (order.empty()) return;
  std::vector<int64_t> valence(n, 0);
  std::vector<int> aromatic(n, 0);
  for (const auto& b : bonds) {
    if (b[0] < 0 || b[0] >= n || b[1] < 0 || b[1] >= n)
      throw std::runtime_error("Cannot kekulise the authored CCD's aromatic bonds to rank its stereochemistry");
    for (int end : {b[0], b[1]}) { valence[end] += b[2] ? b[2] : 1; aromatic[end] += !b[2]; }
  }
  std::vector<uint8_t> cap(n, 0), must(n, 0);
  for (int i = 0; i < n; ++i) {
    if (!aromatic[i]) continue;
    const int64_t c = charge[i];
    const int64_t target = z[i] == 6 ? 4 - std::llabs(c) : z[i] == 5 ? 3 - c : z[i] == 7 || z[i] == 15 ? 3 + c :
                           z[i] == 8 || z[i] == 16 || z[i] == 34 ? 2 + c : -1;
    const int64_t diff = target - valence[i];
    if (target < 0 || diff < 0)
      throw std::runtime_error("Cannot kekulise the authored CCD's aromatic bonds to rank its stereochemistry");
    cap[i] = diff > 0 ? 1 : 0;
    must[i] = (z[i] == 6 && c == 0 && diff > 0) ? 1 : 0;
  }
  // Each optional vertex o (cap && !must) gets a dummy leaf vertex n + optIdx[o] during Phase 1 so standard
  // Edmonds' blossom can shift an optional vertex out of the matching when needed to cover all required carbons.
  std::vector<int> optDummy(n, -1);
  int totalN = n;
  for (int i = 0; i < n; ++i) if (cap[i] && !must[i]) optDummy[i] = totalN++;
  // Flat CSR adjacency (2 allocations instead of totalN + 1).
  std::vector<int> adjHead(totalN + 1, 0);
  for (int idx : order) {
    const int u = bonds[idx][0], v = bonds[idx][1];
    if (u != v && cap[u] && cap[v]) { ++adjHead[u + 1]; ++adjHead[v + 1]; }
  }
  for (int i = 0; i < totalN; ++i) adjHead[i + 1] += adjHead[i];
  std::vector<int> adjData(adjHead[totalN]), adjCur(adjHead.begin(), adjHead.end() - 1);
  for (int idx : order) {
    const int u = bonds[idx][0], v = bonds[idx][1];
    if (u != v && cap[u] && cap[v]) {
      adjData[adjCur[u]++] = v;
      adjData[adjCur[v]++] = u;
    }
  }
  std::vector<int> match(totalN, -1), parent(totalN, -1), base(totalN), q(totalN), used(totalN, 0), lcaMark(totalN, 0);
  std::vector<int> blossomMark(totalN, 0);
  int lcaTick = 0, blossomTick = 0;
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
  auto markPath = [&](int v, int b, int child, int tick) {
    while (base[v] != b) {
      blossomMark[base[v]] = blossomMark[base[match[v]]] = tick;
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
          const int tick = ++blossomTick;
          markPath(v, curbase, to, tick);
          markPath(to, curbase, v, tick);
          for (int i = 0; i < totalN; ++i) if (blossomMark[base[i]] == tick) {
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
      for (int e = adjHead[v], eEnd = adjHead[v + 1]; e < eEnd; ++e) if (visit(adjData[e])) return true;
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
    std::vector<uint8_t> seen(n, 0);
    std::vector<int> part;
    part.reserve(n);
    for (int i = 0; i < n; ++i) {
      if (!aromatic[i] || seen[i]) continue;
      part.clear();
      part.push_back(i);
      seen[i] = 1;
      bool cycle = true;
      for (size_t k = 0; k < part.size(); ++k) {
        const int u = part[k];
        const int deg = adjHead[u + 1] - adjHead[u];
        if (aromatic[u] != 2 || deg != 2 || match[u] < 0 || charge[u] || (z[u] != 6 && z[u] != 7))
          cycle = false;
        for (int e = adjHead[u], eEnd = adjHead[u + 1]; e < eEnd; ++e) {
          const int v = adjData[e];
          if (!seen[v]) { seen[v] = 1; part.push_back(v); }
        }
      }
      if (cycle && part.size() >= 4)
        for (int u : part) (*duplicateZ2)[u] = z[adjData[adjHead[u]]] + z[adjData[adjHead[u] + 1]];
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
    if (!bonds.count("atom_id_1") || !bonds.count("atom_id_2"))
      throw std::runtime_error("CCD _chem_comp_bond missing atom_id_1 or atom_id_2");
    if (annotated) for (size_t i = 0; i < bonds.at("atom_id_1").size(); ++i)
      rejectDeclaredCcdMetalBond(upper(at(bonds, "pdbx_metal_coordination_flag", i)),
                                upper(at(bonds, "pdbx_metal_pi_flag", i)),
                                bonds.count("comp_id") ? at(bonds, "comp_id", i) :
                                block.count("chem_comp") ? at(block.at("chem_comp"), "id", 0) : "");
  }
  const auto atomsIt = block.find("chem_comp_atom");
  if (atomsIt == block.end()) return;
  const auto& atoms = atomsIt->second;
  if (!atoms.count("atom_id")) throw std::runtime_error("CCD _chem_comp_atom missing atom_id");
  const auto n = atoms.at("atom_id").size();
  std::unordered_map<std::string,int> indices;
  indices.reserve(n * 2 + 1);
  std::vector<Vec3> xyz;
  std::vector<std::string> stereo;
  xyz.reserve(n);
  stereo.reserve(n);
  chem::Graph g;
  g.atoms.reserve(n);
  static constexpr const char* kIdealCols[3] = {
      "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"};
  static constexpr const char* kModelCols[3] = {
      "model_Cartn_x", "model_Cartn_y", "model_Cartn_z"};
  bool ideal = true;
  for (size_t i = 0; i < n && ideal; ++i)
    for (int k = 0; k < 3; ++k)
      ideal &= std::isfinite(rfd4p::cif::safeFloat(at(atoms, kIdealCols[k], i)));
  const char* const* coordCols = ideal ? kIdealCols : kModelCols;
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
    for (int k=0;k<3;++k) point[k]=rfd4p::cif::safeFloat(at(atoms, coordCols[k], i));
    xyz.push_back(point); stereo.push_back(at(atoms,"pdbx_stereo_config",i));
  }
  g.writtenNeighbours.resize(n);
  const auto bondsIt=block.find("chem_comp_bond");
  if (bondsIt!=block.end()) {
    const auto& bonds=bondsIt->second;
    std::set<std::pair<int,int>> seenBonds;
    for (size_t i=0;i<bonds.at("atom_id_1").size();++i) {
      const auto left=indices.find(at(bonds,"atom_id_1",i)),right=indices.find(at(bonds,"atom_id_2",i));
      if (left==indices.end() || right==indices.end()) throw std::runtime_error("CCD bond names an absent atom");
      if (left->second == right->second) throw std::runtime_error("CCD self-bond on " + at(bonds,"atom_id_1",i));
      if (!seenBonds.insert(std::minmax(left->second, right->second)).second)
        throw std::runtime_error("Duplicate CCD bond between " + at(bonds,"atom_id_1",i) + " and " + at(bonds,"atom_id_2",i));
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
