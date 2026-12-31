// atomworks' link chemistry, the twin of shared/rfd4p/pipeline/links.js: which upstream runs when
// it PREPARES a raw structure (`RCSB_WITH_METALS`, `add_missing_atoms`) - an authored inter-residue
// bond turns two dictionary reactants into one product, and the product is built and checked.
//
// 🔴 IT CHANGES WHAT THE MODEL SEES. 5O45's CCS CE takes a link where its dictionary entry has no
// leaving atom, so its carboxylate's C=O becomes C-O(-); 1DPN's TAF phosphate moves its P=O onto
// OP1; 1QFE's linked amide drops a hydrogen and a charge; a product with no legal valence (1U9X,
// 2ZZ6, 8QIA) is refused. The functions follow links.js one for one, which follows upstream.
//
// Templates over the atom site and the mmCIF block, so cif.h can include this before it defines
// them: a site needs `n`, `element` (upper case), `atomName`, `resName`, `chainId`, `resId`,
// `insCode`, `charge`, `x`/`y`/`z` and `chainType`.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "tables.inc"
#include "../../featurise/rdkit_valence.inc"

namespace rfd4p {
namespace links {
using std::string;
using std::vector;

constexpr int ANY = 0, SINGLE = 1, DOUBLE = 2, COORDINATION = 8;

/** atomworks `BIOTITE_BOND_TYPE_TO_BOND_ORDER` with `.get(type, 1)`. */
inline int bondOrder(int t) {
  static const int order[9] = {1, 1, 2, 3, 4, 1, 2, 3, 0};
  return t >= 0 && t < 9 ? order[t] : 1;
}
/** `_BOND_ORDERS`, which `get_bond_degree_per_atom` sums: `.get(type, int(type))`. */
inline double degreeWeight(int t) {
  static const int order[9] = {1, 1, 2, 3, 4, 1, 2, 3, 0};
  return t >= 0 && t < 9 ? order[t] : t;
}
/** atomworks `DEFAULT_VALENCE` by an UPPER CASE element: its `Cl` and `Br` never match. */
inline std::optional<int> defaultValence(const string& el) noexcept {
  if (el.size() != 1) return std::nullopt;
  switch (el[0]) {
    case 'H': return 1;
    case 'C': return 4;
    case 'N': return 3;
    case 'O': return 2;
    case 'F': return 1;
    case 'B': return 3;
    default: return std::nullopt;
  }
}
inline bool isHydrogen(const string& e) noexcept {
  const size_t n = e.size();
  if (n == 1) return e[0] == 'H' || e[0] == 'D' || e[0] == 'T';
  return n == 2 && e[0] == 'H' && e[1] == '2';
}
inline string upper(string s) {
  for (char& c : s) if (c >= 'a' && c <= 'z') c = (char)(c - 32);
  return s;
}

[[noreturn]] inline void refuse(const string& why) {
  throw std::runtime_error(why);
}

/** `_is_valid_rdkit_valence`, read off the generated table (featurise/rdkit_valence.inc). */
inline bool isValidRdkitValence(const string& element, int charge, int valence) {
  const lf::RdkitValenceRow* row = lf::findRdkitValenceRow<true>(element);
  if (!row) return false;
  if (charge < -4 || charge > 4 || valence < 0 || valence > 16) {
    refuse("RDKit valence probe [" + element + "H" + std::to_string(valence) + std::to_string(charge) +
           "] is outside the generated table (valence.js)");
  }
  return (row->masks[charge + 4] >> valence) & 1u;
}
inline int rdkitDefaultValence(const string& element) {
  const lf::RdkitValenceRow* row = lf::findRdkitValenceRow<true>(element);
  if (!row) refuse("Element '" + element + "' not found");
  return row->defaultValence;
}

/** A component as `atom_array_from_ccd_code` reads it: every atom in order, and its bonds. */
struct Comp {
  vector<string> names, element;
  vector<int> charge;
  vector<bool> leaving;
  vector<std::array<int, 3>> bonds;
};
using Groups = std::map<string, vector<vector<string>>>;

/** A component's atom's bonds, `{neighbour, type}` in the template's row order. */
inline vector<std::pair<int, int>> templateBonds(const Comp& c, int k) {
  vector<std::pair<int, int>> out;
  for (const auto& b : c.bonds) {
    if (b[0] == k) out.push_back({b[1], b[2]});
    else if (b[1] == k) out.push_back({b[0], b[2]});
  }
  return out;
}

/** `_leaving_groups_from_topology` (links.js `leavingGroups`). */
inline Groups leavingGroups(const Comp* comp) {
  Groups out;
  if (!comp) return out;
  const size_t nSz = comp->names.size();
  if (comp->leaving.size() != nSz || comp->element.size() != nSz)
    throw std::invalid_argument("rfd4p::links::leavingGroups: component column lengths do not match names");
  for (const auto& b : comp->bonds) {
    if (b[0] < 0 || (size_t)b[0] >= nSz || b[1] < 0 || (size_t)b[1] >= nSz)
      throw std::out_of_range("rfd4p::links::leavingGroups: bond atom index out of range");
  }
  if (std::none_of(comp->leaving.begin(), comp->leaving.end(), [](bool b) { return b; })) return out;
  const int n = (int)nSz;
  vector<vector<int>> adj(n);
  for (const auto& b : comp->bonds) {
    auto addEdge = [&](int u, int v) {
      auto& vec = adj[u];
      if (std::find(vec.begin(), vec.end(), v) == vec.end()) vec.push_back(v);
    };
    addEdge(b[0], b[1]);
    addEdge(b[1], b[0]);
  }
  vector<uint32_t> visited((size_t)n, 0), atomSeen((size_t)n, 0);
  uint32_t stamp = 0, atomStamp = 0;
  vector<int> queue, component;
  queue.reserve((size_t)n);
  component.reserve((size_t)n);
  for (int atom = 0; atom < n; ++atom) {
    vector<vector<int>> groups;
    const auto& nbs = adj[(size_t)atom];
    if (++atomStamp == 0u) { std::fill(atomSeen.begin(), atomSeen.end(), 0u); atomStamp = 1u; }
    // Mark neighbours reached by earlier components of this same `atom` in O(1) via generation stamps.
    for (size_t ni = 0; ni < nbs.size(); ++ni) {
      const int start = nbs[ni];
      if (atomSeen[(size_t)start] == atomStamp) continue;
      if (++stamp == 0u) { std::fill(visited.begin(), visited.end(), 0u); stamp = 1u; }
      visited[(size_t)atom] = stamp;
      visited[(size_t)start] = stamp;
      queue.clear();
      component.clear();
      queue.push_back(start);
      for (size_t q = 0; q < queue.size(); ++q) {
        const int node = queue[q];
        component.push_back(node);
        for (const int nb : adj[(size_t)node]) {
          if (visited[(size_t)nb] != stamp) { visited[(size_t)nb] = stamp; queue.push_back(nb); }
        }
      }
      for (size_t kj = ni + 1; kj < nbs.size(); ++kj) {
        if (visited[(size_t)nbs[kj]] == stamp) atomSeen[(size_t)nbs[kj]] = atomStamp;
      }
      bool hasHeavy = false;
      bool heavyLeaving = true, allLeaving = true;
      for (const int x : component) {
        const bool lv = (bool)comp->leaving[(size_t)x];
        if (!lv) allLeaving = false;
        if (comp->element[(size_t)x] != "H") { hasHeavy = true; if (!lv) heavyLeaving = false; }
      }
      const bool leaving = hasHeavy ? heavyLeaving : allLeaving;
      if (leaving) {
        std::sort(component.begin(), component.end());
        groups.push_back(component);
      }
    }
    if (groups.empty()) continue;
    std::stable_sort(groups.begin(), groups.end(), [](const vector<int>& a, const vector<int>& b) { return a[0] < b[0]; });
    vector<vector<string>>& named = out[comp->names[(size_t)atom]];
    for (const auto& g : groups) {
      vector<string> names;
      names.reserve(g.size());
      for (const int x : g) names.push_back(comp->names[(size_t)x]);
      named.push_back(std::move(names));
    }
  }
  return out;
}

struct StaticStdDict {
  std::unordered_map<string, Comp> comps;
  std::unordered_map<string, Groups> groups;
  std::unordered_map<string, std::unordered_map<string, int>> leavingBondTypes;
  StaticStdDict() {
    comps.reserve(tables::CCD_TEMPLATES.size() * 2);
    groups.reserve(tables::CCD_TEMPLATES.size() * 2);
    leavingBondTypes.reserve(tables::CCD_TEMPLATES.size() * 2);
    for (const auto& [code, tmpl] : tables::CCD_TEMPLATES) {
      Comp c;
      c.names.reserve(tmpl.atoms.size());
      c.element.reserve(tmpl.atoms.size());
      c.charge.reserve(tmpl.atoms.size());
      c.leaving.reserve(tmpl.atoms.size());
      for (const auto& a : tmpl.atoms) {
        c.names.push_back(a.name);
        c.element.push_back(upper(a.element));
        c.charge.push_back(a.charge);
        c.leaving.push_back(a.leaving);
      }
      c.bonds = tmpl.bonds;
      const bool skip = code == "UNL" ||
          std::find(tables::WATER_LIKE_CCDS.begin(), tables::WATER_LIKE_CCDS.end(), code) != tables::WATER_LIKE_CCDS.end();
      Groups g = skip ? Groups{} : leavingGroups(&c);
      std::unordered_map<string, int> lbt;
      std::unordered_map<std::string_view, int> nameIdx;
      if (!g.empty()) {
        nameIdx.reserve(c.names.size() * 2 + 1);
        for (size_t ni = 0; ni < c.names.size(); ++ni) nameIdx.emplace(c.names[ni], (int)ni);
      }
      for (const auto& [atomName, grps] : g) {
        const auto kIt = nameIdx.find(atomName);
        if (kIt == nameIdx.end()) continue;
        std::unordered_set<std::string_view> set;
        for (const auto& grp : grps) for (const auto& gn : grp) set.insert(gn);
        for (const auto& [nb, t] : templateBonds(c, kIt->second)) {
          if (set.count(c.names[(size_t)nb]) && t != SINGLE) { lbt[atomName] = t; break; }
        }
      }
      comps.emplace(code, std::move(c));
      groups.emplace(code, std::move(g));
      if (!lbt.empty()) leavingBondTypes.emplace(code, std::move(lbt));
    }
  }
};

inline const StaticStdDict& staticStdDict() {
  static const StaticStdDict instance;
  return instance;
}

/**
 * The dictionary lookups link chemistry makes, cached for one structure (links.js
 * `linkDictionary`): the generated templates, else a fetched entry; `polymerizationAtoms` is
 * cif.h's.
 */
template <class Block>
struct Dictionary {
  const vector<Block>* ccdBlocks = nullptr;
  std::function<std::pair<string, string>(const string&, int)> polymerizationAtoms;
  std::map<string, std::optional<Comp>> comps;
  std::map<string, Groups> groups;

  static const vector<string>* col(const Block& b, const char* cat, const char* key) {
    auto c = b.find(cat);
    if (c == b.end()) return nullptr;
    auto it = c->second.find(key);
    return it == c->second.end() ? nullptr : &it->second;
  }
  static string cell(const vector<string>* v, size_t i, const string& fallback = string()) {
    return v && i < v->size() ? (*v)[i] : fallback;
  }
  static bool unset(const string& v) { return v.empty() || v == "." || v == "?"; }

  static std::optional<Comp> fromBlock(const Block& b, const string& code) {
    const vector<string>* ids = col(b, "chem_comp_atom", "comp_id");
    if (!ids) return std::nullopt;
    const vector<string>* atomIds = col(b, "chem_comp_atom", "atom_id");
    const vector<string>* typeSyms = col(b, "chem_comp_atom", "type_symbol");
    const vector<string>* charges = col(b, "chem_comp_atom", "charge");
    const vector<string>* leavingFlags = col(b, "chem_comp_atom", "pdbx_leaving_atom_flag");
    Comp c;
    std::unordered_map<std::string_view, int> index;
    for (size_t r = 0; r < ids->size(); ++r) {
      if ((*ids)[r] != code) continue;
      const int idx = (int)c.names.size();
      if (atomIds && r < atomIds->size()) {
        const string& name = (*atomIds)[r];
        index[name] = idx;
        c.names.push_back(name);
      } else {
        static const string kEmpty;
        index[kEmpty] = idx;
        c.names.emplace_back();
      }
      c.element.push_back(upper(cell(typeSyms, r)));
      const string charge = cell(charges, r);
      c.charge.push_back(unset(charge) ? 0 : (int)strtol(charge.c_str(), nullptr, 10));
      c.leaving.push_back(cell(leavingFlags, r) == "Y");
    }
    if (c.names.empty()) return std::nullopt;
    if (const vector<string>* bc = col(b, "chem_comp_bond", "comp_id")) {
      const vector<string>* a1Col = col(b, "chem_comp_bond", "atom_id_1");
      const vector<string>* a2Col = col(b, "chem_comp_bond", "atom_id_2");
      const vector<string>* ordCol = col(b, "chem_comp_bond", "value_order");
      const vector<string>* aromCol = col(b, "chem_comp_bond", "pdbx_aromatic_flag");
      for (size_t r = 0; r < bc->size(); ++r) {
        if ((*bc)[r] != code) continue;
        auto i = index.find(cell(a1Col, r));
        auto j = index.find(cell(a2Col, r));
        if (i == index.end() || j == index.end()) continue;
        string order = cell(ordCol, r, "SING");
        string arom = cell(aromCol, r, "N");
        if (order.empty()) order = "SING";
        if (arom.empty()) arom = "N";
        auto t = tables::COMP_BOND_ORDER_TO_TYPE.find(upper(order) + ":" + upper(arom));
        c.bonds.push_back({std::min(i->second, j->second), std::max(i->second, j->second),
                           t == tables::COMP_BOND_ORDER_TO_TYPE.end() ? ANY : t->second});
      }
    }
    return c;
  }

  const Comp* comp(const string& code) {
    const auto& sd = staticStdDict();
    auto sit = sd.comps.find(code);
    if (sit != sd.comps.end()) return &sit->second;
    auto hit = comps.find(code);
    if (hit == comps.end()) {
      std::optional<Comp> out;
      if (ccdBlocks) {
        for (const Block& b : *ccdBlocks) {
          if ((out = fromBlock(b, code))) break;
        }
      }
      hit = comps.emplace(code, std::move(out)).first;
    }
    return hit->second ? &*hit->second : nullptr;
  }

  const Groups& leaving(const string& code) {
    const auto& sd = staticStdDict();
    auto sit = sd.groups.find(code);
    if (sit != sd.groups.end()) return sit->second;
    auto hit = groups.find(code);
    if (hit != groups.end()) return hit->second;
    const bool skip = code == "UNL" ||
        std::find(tables::WATER_LIKE_CCDS.begin(), tables::WATER_LIKE_CCDS.end(), code) != tables::WATER_LIKE_CCDS.end();
    return groups.emplace(code, skip ? Groups{} : leavingGroups(comp(code))).first->second;
  }

  /** `get_leaving_atom_bond_type`: -1 for none. */
  int leavingBondType(const string& code, const string& atomName) {
    const auto& sd = staticStdDict();
    if (sd.comps.find(code) != sd.comps.end()) {
      auto it = sd.leavingBondTypes.find(code);
      if (it == sd.leavingBondTypes.end()) return -1;
      auto ait = it->second.find(atomName);
      return ait == it->second.end() ? -1 : ait->second;
    }
    const Groups& g = leaving(code);
    auto it = g.find(atomName);
    const Comp* c = comp(code);
    if (it == g.end() || !c) return -1;
    const auto k = std::find(c->names.begin(), c->names.end(), atomName);
    if (k == c->names.end()) return -1;
    std::set<string> set;
    for (const auto& grp : it->second) set.insert(grp.begin(), grp.end());
    for (const auto& [nb, t] : templateBonds(*c, (int)(k - c->names.begin()))) {
      if (set.count(c->names[nb]) && t != SINGLE) return t;
    }
    return -1;
  }
};

/** `infer_link_order` (links.js `inferLinkOrder`). */
template <class Site, class Dict>
int inferLinkOrder(const Site& a, int a1, int a2, Dict& dict, bool allowMissingTemplates) {
  if (a1 < 0 || a2 < 0 || (size_t)a1 >= a.n || (size_t)a2 >= a.n ||
      a.resName.size() < a.n || a.atomName.size() < a.n ||
      a.chainId.size() < a.n || a.resId.size() < a.n || a.insCode.size() < a.n)
    throw std::out_of_range("rfd4p::links::inferLinkOrder: atom index out of range");
  const std::pair<string, string> partners[2] = {{a.resName[a1], a.atomName[a1]}, {a.resName[a2], a.atomName[a2]}};
  const string show = "[('" + partners[0].first + "', '" + partners[0].second + "'), ('" + partners[1].first + "', '" +
                      partners[1].second + "')]";
  const bool sameResidue = a.chainId[a1] == a.chainId[a2] && a.resId[a1] == a.resId[a2] &&
                           a.insCode[a1] == a.insCode[a2] && a.resName[a1] == a.resName[a2];
  int order = 1;
  for (const auto& p : partners) {
    const int t = dict.leavingBondType(p.first, p.second);
    order = std::max(order, t > 0 ? t : 1);
  }
  for (const auto& [resName, atomName] : partners) {
    const Comp* t = dict.comp(resName);
    if (!t) {
      if (allowMissingTemplates) return ANY;
      refuse("Cannot infer link order for " + show + ": missing CCD template for " + resName);
    }
    vector<int> matches;
    for (size_t k = 0; k < t->names.size(); ++k) if (t->names[k] == atomName) matches.push_back((int)k);
    if (matches.size() != 1) refuse("Cannot infer link order for " + show + ": missing CCD atom/bonds for " + resName + "/" + atomName);
    const vector<std::pair<int, int>> nbrs = templateBonds(*t, matches[0]);
    if (sameResidue) {
      for (const auto& [nb, type] : nbrs) if (t->names[nb] == partners[1].second) return type;
    }
    if (order == 1) continue;
    std::set<string> leaving;
    auto g = dict.leaving(resName).find(atomName);
    if (g != dict.leaving(resName).end()) for (const auto& grp : g->second) leaving.insert(grp.begin(), grp.end());
    int all = 0, retained = 0;
    for (const auto& [nb, type] : nbrs) {
      all += bondOrder(type);
      if (!isHydrogen(t->element[nb]) && !leaving.count(t->names[nb])) retained += bondOrder(type);
    }
    const string& element = t->element[matches[0]];
    int capacity = std::max(all, rdkitDefaultValence(element)) - retained;
    if (capacity < order && isValidRdkitValence(element, t->charge[matches[0]], retained + order)) capacity = order;
    order = std::min(order, capacity);
  }
  if (order < 1) {
    refuse("Cannot infer link order for " + show +
           ": retained heavy-atom bonds leave no valence; provide explicit product connectivity");
  }
  return order;
}

/** `_validate_inferred_polymer_bond`: each end of a backbone bond must have room for it. */
template <class Site, class Dict, class HasH>
void validateInferredPolymerBond(const Site& a, int i, int j, const vector<double>& degree, HasH hasH, Dict& dict) {
  for (const int idx : {i, j}) {
    const Groups& groups = dict.leaving(a.resName[idx]);
    const int64_t expected = (int64_t)defaultValence(a.element[idx]).value_or(0) + (int64_t)a.charge[idx];
    auto g = groups.find(a.atomName[idx]);
    const bool declared = g != groups.end() && !g->second.empty();
    if (degree[idx] >= (double)expected && !declared && !hasH(idx)) {
      refuse("Cannot infer polymer bond at " + a.resName[idx] + "/" + a.atomName[idx] +
             ": no free valence or declared leaving group");
    }
  }
}

/**
 * biotite's BondList as link chemistry uses it (links.js `BondRows`): rows kept in order, an update
 * keeping its row and a remove-then-add going last.
 */
struct BondRows {
  struct Row { int i, j, t; long long seq; };
  struct HashSlot { long long key = 0; int idx = -1; uint8_t used = 0; };
  struct SmallAdj {
    int count = 0;
    int fixed[6];
    vector<int> extra;
    void push(int slot) {
      if (count < 6) fixed[count++] = slot;
      else { extra.push_back(slot); ++count; }
    }
    void erase(int slot) {
      const int fLim = count < 6 ? count : 6;
      for (int q = 0; q < fLim; ++q) {
        if (fixed[q] == slot) {
          if (count <= 6) {
            fixed[q] = fixed[--count];
          } else {
            fixed[q] = extra.back();
            extra.pop_back();
            --count;
          }
          return;
        }
      }
      for (size_t q = 0; q < extra.size(); ++q) {
        if (extra[q] == slot) {
          extra[q] = extra.back();
          extra.pop_back();
          --count;
          return;
        }
      }
    }
    template <class Fn>
    void forEach(Fn&& fn) const {
      const int fLim = count < 6 ? count : 6;
      for (int q = 0; q < fLim; ++q) fn(fixed[q]);
      for (int s : extra) fn(s);
    }
  };
  vector<Row> entries;
  vector<HashSlot> table;
  size_t mask = 0, live = 0;
  vector<SmallAdj> adj;
  vector<double> deg;
  bool exactDeg = true;
  long long next = 0, version = 0;
  int n = 0;

  static size_t checkedAtomCount(int atoms) {
    if (atoms < 0) throw std::invalid_argument("rfd4p::links::BondRows: negative atom count");
    return (size_t)atoms;
  }
  explicit BondRows(int atoms) : adj(checkedAtomCount(atoms)), deg((size_t)atoms, 0.0), n(atoms) {
    if (atoms > 0) {
      entries.reserve((size_t)atoms + (size_t)atoms / 2 + 16);
      initTable((size_t)atoms * 2 + 16);
    }
  }
  static inline size_t hashKey(long long k) {
    uint64_t x = (uint64_t)k;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (size_t)x;
  }
  void initTable(size_t expected) {
    size_t cap = 16;
    const size_t need = expected * 2;
    while (cap < need) cap <<= 1;
    table.assign(cap, HashSlot{});
    mask = cap - 1;
    live = 0;
  }
  void rehash(size_t newCap) {
    vector<HashSlot> old = std::move(table);
    table.assign(newCap, HashSlot{});
    mask = newCap - 1;
    for (const auto& s : old) {
      if (!s.used) continue;
      size_t idx = hashKey(s.key) & mask;
      while (table[idx].used) idx = (idx + 1) & mask;
      table[idx] = s;
    }
  }
  int findSlot(long long k) const {
    if (table.empty()) return -1;
    size_t idx = hashKey(k) & mask;
    while (table[idx].used) {
      if (table[idx].key == k) return table[idx].idx;
      idx = (idx + 1) & mask;
    }
    return -1;
  }
  long long key(int i, int j) const { return (long long)std::min(i, j) * n + std::max(i, j); }
  void add(int i, int j, int t) {
    if (i < 0 || i >= n || j < 0 || j >= n)
      throw std::out_of_range("rfd4p::links::BondRows::add: atom index out of range");
    const int u = std::min(i, j), v = std::max(i, j);
    const long long k = (long long)u * n + v;
    ++version;
    if (t < 0 || t >= 9) exactDeg = false;
    if (table.empty()) initTable(16);
    if ((live + 1) * 2 > table.size()) rehash(table.size() * 2);
    size_t pos = hashKey(k) & mask;
    while (table[pos].used) {
      if (table[pos].key == k) {
        Row& r = entries[(size_t)table[pos].idx];
        const double delta = degreeWeight(t) - degreeWeight(r.t);
        deg[(size_t)r.i] += delta;
        if (r.j != r.i) deg[(size_t)r.j] += delta;
        r.t = t;
        return;
      }
      pos = (pos + 1) & mask;
    }
    const int slot = (int)entries.size();
    entries.push_back({u, v, t, next++});
    table[pos] = {k, slot, 1};
    ++live;
    adj[(size_t)u].push(slot);
    if (v != u) adj[(size_t)v].push(slot);
    const double w = degreeWeight(t);
    deg[(size_t)u] += w;
    if (v != u) deg[(size_t)v] += w;
  }
  void remove(int i, int j) {
    if (i < 0 || i >= n || j < 0 || j >= n) return;
    const int u = std::min(i, j), v = std::max(i, j);
    const long long k = (long long)u * n + v;
    if (table.empty()) return;
    size_t pos = hashKey(k) & mask;
    while (table[pos].used) {
      if (table[pos].key == k) {
        const int slot = table[pos].idx;
        ++version;
        --live;
        // Knuth Algorithm R backward-shift deletion (zero tombstones).
        size_t hole = pos;
        size_t cur = (hole + 1) & mask;
        while (table[cur].used) {
          const size_t ideal = hashKey(table[cur].key) & mask;
          if (((hole - ideal) & mask) < ((cur - ideal) & mask)) {
            table[hole] = table[cur];
            hole = cur;
          }
          cur = (cur + 1) & mask;
        }
        table[hole].used = 0;
        Row& r = entries[(size_t)slot];
        const double w = degreeWeight(r.t);
        deg[(size_t)r.i] -= w;
        if (r.j != r.i) deg[(size_t)r.j] -= w;
        r.seq = -1;
        adj[(size_t)u].erase(slot);
        if (v != u) adj[(size_t)v].erase(slot);
        return;
      }
      pos = (pos + 1) & mask;
    }
  }
  int type(int i, int j) const {
    if (i < 0 || i >= n || j < 0 || j >= n) return -1;
    const int slot = findSlot(key(i, j));
    return slot < 0 ? -1 : entries[(size_t)slot].t;
  }
  vector<Row> list() const {
    vector<Row> out;
    out.reserve(live);
    for (const Row& r : entries) if (r.seq >= 0) out.push_back(r);
    return out;
  }
  vector<Row> rowsOf(int i) const {
    if (i < 0 || i >= n)
      throw std::out_of_range("rfd4p::links::BondRows::rowsOf: atom index out of range");
    const auto& slots = adj[(size_t)i];
    vector<Row> out;
    out.reserve((size_t)slots.count);
    slots.forEach([&](int slot) { out.push_back(entries[(size_t)slot]); });
    if (out.size() > 1) {
      std::sort(out.begin(), out.end(), [](const Row& a, const Row& b) { return a.seq < b.seq; });
    }
    return out;
  }
  int bondOrderSum(int i) const {
    if (i < 0 || i >= n)
      throw std::out_of_range("rfd4p::links::BondRows::bondOrderSum: atom index out of range");
    int sum = 0;
    adj[(size_t)i].forEach([&](int slot) { sum += bondOrder(entries[(size_t)slot].t); });
    return sum;
  }
  /** `get_bonds(i)`: `{neighbour, type}` in row order. */
  vector<std::pair<int, int>> of(int i) const {
    if (i < 0 || i >= n)
      throw std::out_of_range("rfd4p::links::BondRows::of: atom index out of range");
    const vector<Row> rs = rowsOf(i);
    vector<std::pair<int, int>> out;
    out.reserve(rs.size());
    for (const Row& r : rs) out.push_back({r.i == i ? r.j : r.i, r.t});
    return out;
  }
  /** `_find_bonded_hydrogens`: the first column's rows first, then the second's. */
  vector<int> hydrogensOf(int i, const vector<string>& element) const {
    if (i < 0 || i >= n)
      throw std::out_of_range("rfd4p::links::BondRows::hydrogensOf: atom index out of range");
    if (element.size() < (size_t)n)
      throw std::out_of_range("rfd4p::links::BondRows::hydrogensOf: element column shorter than atom count");
    const vector<Row> rs = rowsOf(i);
    vector<int> out;
    for (const Row& r : rs) if (r.i == i && isHydrogen(element[r.j])) out.push_back(r.j);
    for (const Row& r : rs) if (r.j == i && isHydrogen(element[r.i])) out.push_back(r.i);
    return out;
  }
  vector<double> degrees() const {
    if (exactDeg) return deg;
    vector<double> d((size_t)n, 0.0);
    for (const Row& r : entries) {
      if (r.seq < 0) continue;
      d[(size_t)r.i] += degreeWeight(r.t);
      if (r.j != r.i) d[(size_t)r.j] += degreeWeight(r.t);
    }
    return d;
  }
};

/** What `resolveLinkChemistry` hands back: who stays, their charges, and the bonds in row order. */
struct Product {
  vector<bool> alive;
  vector<int> charge;
  vector<std::array<int, 3>> bonds;
};

/** The working state (links.js `LinkState`). */
template <class Site, class Dict>
struct LinkState {
  const Site& a;
  Dict& dict;
  int n;
  BondRows bonds;
  vector<int> charge;
  vector<bool> alive;
  vector<int> residue;

  static int checkedSiteN(const Site& site) {
    if (site.n > (size_t)INT_MAX)
      throw std::invalid_argument("rfd4p::links::LinkState: site.n exceeds INT_MAX");
    if (site.element.size() < site.n || site.atomName.size() < site.n ||
        site.resName.size() < site.n || site.chainId.size() < site.n ||
        site.resId.size() < site.n || site.insCode.size() < site.n ||
        site.charge.size() < site.n || site.x.size() < site.n ||
        site.y.size() < site.n || site.z.size() < site.n ||
        site.chainType.size() < site.n)
      throw std::invalid_argument("rfd4p::links::LinkState: site column shorter than site.n");
    return (int)site.n;
  }

  LinkState(const Site& site, Dict& d, const vector<std::array<int, 3>>& rows)
      : a(site), dict(d), n(checkedSiteN(site)), bonds(n),
        charge(site.charge.begin(), site.charge.begin() + (ptrdiff_t)site.n),
        alive(site.n, true), residue(site.n, 0) {
    for (const auto& r : rows) bonds.add(r[0], r[1], r[2]);
    int r = 0;
    for (int i = 1; i < n; ++i) {
      if (a.chainId[i] != a.chainId[i - 1] || a.resId[i] != a.resId[i - 1] || a.insCode[i] != a.insCode[i - 1] ||
          a.resName[i] != a.resName[i - 1]) {
        ++r;
      }
      residue[i] = r;
    }
  }

  const string& el(int i) const { return a.element[i]; }
  bool finite(int i) const { return std::isfinite(a.x[i]) && std::isfinite(a.y[i]) && std::isfinite(a.z[i]); }
  bool anyNan(int i) const { return std::isnan(a.x[i]) || std::isnan(a.y[i]) || std::isnan(a.z[i]); }
  void kill(int i) {
    alive[i] = false;
    for (const auto& [nb, t] : bonds.of(i)) bonds.remove(i, nb);
  }
  int index(int i) const {
    int k = 0;
    for (int j = 0; j < i; ++j) k += alive[j] ? 1 : 0;
    return k;
  }
  bool validValence(int i) const {
    return isValidRdkitValence(el(i), charge[i], bonds.bondOrderSum(i));
  }
  bool overvalent(int i, const vector<double>& degree) const {
    std::optional<int> expected = defaultValence(el(i));
    if (!expected) return false;
    int64_t e = *expected;
    if (el(i) != "C") e += (int64_t)charge[i];
    return degree[i] > (double)e;
  }
  vector<BondRows::Row> interResidueBonds() const {
    vector<BondRows::Row> out;
    for (const BondRows::Row& r : bonds.entries) {
      if (r.seq < 0 || r.t == COORDINATION || residue[(size_t)r.i] == residue[(size_t)r.j]) continue;
      if (a.chainId[r.i] != a.chainId[r.j] || a.resId[r.i] != a.resId[r.j] || a.insCode[r.i] != a.insCode[r.j]) {
        out.push_back(r);
      }
    }
    return out;
  }
  vector<bool> interMask() const {
    vector<bool> m((size_t)n, false);
    for (const BondRows::Row& r : bonds.entries) {
      if (r.seq < 0 || r.t == COORDINATION || residue[(size_t)r.i] == residue[(size_t)r.j]) continue;
      if (a.chainId[r.i] != a.chainId[r.j] || a.resId[r.i] != a.resId[r.j] || a.insCode[r.i] != a.insCode[r.j]) {
        m[(size_t)r.i] = m[(size_t)r.j] = true;
      }
    }
    return m;
  }
  const vector<double>& liveDegrees(vector<double>& scratch) const {
    if (bonds.exactDeg) return bonds.deg;
    scratch = bonds.degrees();
    return scratch;
  }

  /** `_displace_hydrogens`, unresolved ones first. */
  int displaceHydrogens(int i, int count, std::set<int>& removed) {
    const vector<int> explicitH = bonds.hydrogensOf(i, a.element);
    vector<int> ordered;
    for (const int h : explicitH) if (!finite(h)) ordered.push_back(h);
    for (const int h : explicitH) if (finite(h)) ordered.push_back(h);
    if ((int)ordered.size() > std::max(0, count)) ordered.resize(std::max(0, count));
    for (const int h : ordered) {
      bonds.remove(i, h);
      removed.insert(h);
    }
    return (int)ordered.size();
  }

  /** `_remove_ccd_leaving_atoms`, resolved atoms preserved. */
  bool removeCcdLeavingAtomsImpl(const vector<BondRows::Row>& inter) {
    vector<uint8_t> interM((size_t)n, 0), polymerLink((size_t)n, 0);
    for (const auto& r : inter) { interM[(size_t)r.i] = 1; interM[(size_t)r.j] = 1; }
    vector<int> withInter;
    withInter.reserve(inter.size() * 2);
    for (int i = 0; i < n; ++i) if (interM[(size_t)i]) withInter.push_back(i);
    string lastPRes0, lastPRes1;
    int lastPCt0 = -1, lastPCt1 = -1;
    std::pair<string, string> lastPS0, lastPS1;
    for (const auto& r : inter) {
      if (a.chainType[r.i] != lastPCt0 || a.resName[r.i] != lastPRes0) {
        lastPCt0 = a.chainType[r.i]; lastPRes0 = a.resName[r.i];
        lastPS0 = dict.polymerizationAtoms(lastPRes0, lastPCt0);
      }
      if (a.chainType[r.j] != lastPCt1 || a.resName[r.j] != lastPRes1) {
        lastPCt1 = a.chainType[r.j]; lastPRes1 = a.resName[r.j];
        lastPS1 = dict.polymerizationAtoms(lastPRes1, lastPCt1);
      }
      const string& p0 = a.atomName[r.i];
      const string& p1 = a.atomName[r.j];
      if ((p0 == lastPS0.first && p1 == lastPS1.second) || (p0 == lastPS0.second && p1 == lastPS1.first)) {
        polymerLink[(size_t)r.i] = polymerLink[(size_t)r.j] = 1;
      }
    }
    vector<double> displaceable((size_t)n, 0.0);
    for (const auto& r : inter) {
      displaceable[(size_t)r.i] += bondOrder(r.t);
      displaceable[(size_t)r.j] += bondOrder(r.t);
    }
    // residue[i] is monotonically non-decreasing 0..numRes-1, so each residue's atoms form a contiguous span [beg, end).
    const int numRes = n > 0 ? residue[(size_t)n - 1] + 1 : 0;
    vector<int> resBeg((size_t)numRes, 0), resEnd((size_t)numRes, 0);
    for (int i = 0; i < n;) {
      const int rId = residue[(size_t)i];
      resBeg[(size_t)rId] = i;
      while (i < n && residue[(size_t)i] == rId) ++i;
      resEnd[(size_t)rId] = i;
    }
    vector<uint8_t> leaving((size_t)n, 0);
    int current = -1;
    vector<int> curMembers;
    vector<uint8_t> curFinite;
    const Groups* lastG = nullptr;
    string lastGRes;
    for (const int i : withInter) {
      if (!lastG || a.resName[i] != lastGRes) {
        lastGRes = a.resName[i];
        lastG = &dict.leaving(lastGRes);
      }
      const Groups& g = *lastG;
      auto it = g.find(a.atomName[i]);
      if (it == g.end() || it->second.empty()) continue;
      const vector<vector<string>>& groups = it->second;
      const int rId = residue[(size_t)i];
      if (rId != current) {
        curMembers.clear();
        curFinite.clear();
        for (int x = resBeg[(size_t)rId]; x < resEnd[(size_t)rId]; ++x) {
          if (alive[(size_t)x]) {
            curMembers.push_back(x);
            curFinite.push_back(finite(x) ? 1 : 0);
          }
        }
        current = rId;
      }
      auto touchesAny = [&](const vector<string>& grp) {
        for (const string& nm : grp)
          for (const int x : curMembers) if (a.atomName[(size_t)x] == nm) return true;
        return false;
      };
      auto touchesPreserved = [&](const vector<string>& grp) {
        for (const string& nm : grp)
          for (size_t mi = 0; mi < curMembers.size(); ++mi)
            if (curFinite[mi] && a.atomName[(size_t)curMembers[mi]] == nm) return true;
        return false;
      };
      auto touchesLinked = [&](const vector<string>& grp) {
        for (const string& nm : grp)
          for (const int x : curMembers)
            if (interM[(size_t)x] && a.atomName[(size_t)x] == nm) return true;
        return false;
      };
      vector<const vector<string>*> attached, removable;
      for (const auto& grp : groups) if (touchesAny(grp)) attached.push_back(&grp);
      for (const auto* grp : attached) {
        if ((polymerLink[(size_t)i] || !touchesPreserved(*grp)) && !touchesLinked(*grp)) removable.push_back(grp);
      }
      const double budget = std::max(0.0, displaceable[(size_t)i] - (double)(groups.size() - attached.size()));
      for (size_t k = 0; k < removable.size() && (double)k < budget; ++k) {
        const vector<string>& grp = *removable[k];
        for (const int x : curMembers) {
          const string& nm = a.atomName[(size_t)x];
          for (const string& gn : grp) if (nm == gn) { leaving[(size_t)x] = 1; break; }
        }
      }
    }
    bool anyLeaving = false;
    for (int i = 0; i < n; ++i) if (leaving[(size_t)i]) { anyLeaving = true; break; }
    if (!anyLeaving) return false;
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& r : bonds.entries) {
        if (r.seq < 0) continue;
        const int l = pass == 0 ? r.i : r.j, o = pass == 0 ? r.j : r.i;
        if (!leaving[(size_t)l] || interM[(size_t)o] || leaving[(size_t)o]) continue;
        refuse("Leaving atom '" + a.atomName[l] + "' in residue " + a.resName[l] + " (index " + std::to_string(index(l)) +
               ") is bonded to '" + a.atomName[o] + "' (index " + std::to_string(index(o)) +
               "), which is neither a parent atom making inter-residue bonds nor another leaving atom. Cannot safely remove.");
      }
    }
    for (int i = 0; i < n; ++i) if (leaving[(size_t)i]) kill(i);
    return true;
  }
  void removeCcdLeavingAtoms(const vector<BondRows::Row>& inter) { (void)removeCcdLeavingAtomsImpl(inter); }

  /** `_restore_leaving_bond_orders_or_raise`. */
  void restoreLeavingBondOrdersOrRaiseImpl(const vector<BondRows::Row>* cachedInter) {
    vector<double> gained((size_t)n, 0.0);
    if (cachedInter) {
      for (const auto& r : *cachedInter) {
        gained[(size_t)r.i] += bondOrder(r.t);
        gained[(size_t)r.j] += bondOrder(r.t);
      }
    } else {
      for (const auto& r : interResidueBonds()) {
        gained[(size_t)r.i] += bondOrder(r.t);
        gained[(size_t)r.j] += bondOrder(r.t);
      }
    }
    vector<double> degreeScratch;
    const vector<double>* degreePtr = nullptr;
    std::set<int> removed;
    for (int i = 0; i < n; ++i) {
      if (!gained[(size_t)i]) continue;
      const int type = dict.leavingBondType(a.resName[i], a.atomName[i]);
      const int lost = type < 0 ? 0 : bondOrder(type);
      if (lost <= gained[(size_t)i]) continue;
      if (!degreePtr) degreePtr = &liveDegrees(degreeScratch);
      const vector<double>& degree = *degreePtr;
      double curDeg = degree[(size_t)i];
      const Comp* t = dict.comp(a.resName[i]);
      const int k = (int)(std::find(t->names.begin(), t->names.end(), a.atomName[i]) - t->names.begin());
      double expected = 0;
      for (const auto& [nb, bt] : templateBonds(*t, k)) expected += degreeWeight(bt);
      const string where = a.resName[i] + "/" + a.atomName[i];
      const double times = std::min(lost - gained[(size_t)i], expected - curDeg);
      if (times > 0 && bonds.exactDeg && degreeScratch.empty()) {
        degreeScratch = bonds.deg;
        degreePtr = &degreeScratch;
      }
      for (int step = 0; step < times; ++step) {
        vector<double>& mDeg = degreeScratch;
        struct Cand { string state; int nb; bool hasH; int charge; };
        vector<Cand> candidates;
        for (const auto& [nb, bt] : bonds.of(i)) {
          if (bt != SINGLE || residue[nb] != residue[i] || (el(nb) != "O" && el(nb) != "S" && el(nb) != "N")) continue;
          vector<int> heavy;
          for (const auto& [x, xt] : bonds.of(nb)) if (!isHydrogen(el(x))) heavy.push_back(x);
          const bool hasH = !bonds.hydrogensOf(nb, a.element).empty();
          const int c = charge[nb] == -1 ? 0 : charge[nb];
          const int valence = (int)mDeg[(size_t)nb] + 1 - (hasH ? 1 : 0);
          if (heavy.size() == 1 && heavy[0] == i && (hasH || charge[nb] == -1) && isValidRdkitValence(el(nb), c, valence)) {
            candidates.push_back({el(nb) + "," + std::to_string(c) + "," + std::to_string(valence), nb, hasH, c});
          }
        }
        if (candidates.empty()) refuse("Unsupported bond-order rearrangement at " + where);
        for (const Cand& c : candidates) if (c.state != candidates[0].state) refuse("Ambiguous bond-order rearrangement at " + where);
        const Cand* pick = &candidates[0];
        for (const Cand& c : candidates) if (!c.hasH) { pick = &c; break; }
        if (pick->hasH) displaceHydrogens(pick->nb, 1, removed);
        bonds.remove(i, pick->nb);
        bonds.add(i, pick->nb, DOUBLE);
        charge[pick->nb] = pick->charge;
        mDeg[(size_t)i] += 1;
        mDeg[(size_t)pick->nb] += pick->hasH ? 0 : 1;
        curDeg = mDeg[(size_t)i];
      }
      if (curDeg < expected) {
        refuse("Unsupported bond-order rearrangement at " + where +
               ": provide explicit product bond orders instead of inferring a replacement double bond");
      }
    }
    for (const int h : removed) kill(h);
  }
  void restoreLeavingBondOrdersOrRaise() { restoreLeavingBondOrdersOrRaiseImpl(nullptr); }

  /** `_lower_multiple_bond` (without implicit hydrogens no donor hands one over, as upstream). */
  bool lowerMultipleBond(int i, vector<double>& degree, bool requireOvervalentPartner, vector<bool>& impacted) {
    for (const auto& [p, bt] : bonds.of(i)) {
      const int order = bondOrder(bt);
      const bool over = overvalent(p, degree);
      if (order <= 1 || (el(p) != "C" && el(p) != "N") || residue[p] != residue[i] || (requireOvervalentPartner && !over)) continue;
      if (!over) continue;
      bonds.remove(i, p);
      bonds.add(i, p, order - 1);
      degree[i] -= 1;
      degree[p] -= 1;
      impacted[i] = impacted[p] = true;
      return true;
    }
    return false;
  }

  /** `_maybe_fix_overvalent_carbon`. */
  vector<int> maybeFixOvervalentCarbon(int i, vector<double>& degree, std::set<int>& removed, vector<bool>& impacted) {
    const vector<std::pair<int, int>> partners = bonds.of(i);
    if (displaceHydrogens(i, 1, removed)) {
      degree[i] -= 1;
      return {};
    }
    bool hasCarbonyl = false, foreign = false;
    for (const auto& [p, t] : partners) {
      const bool own = residue[p] == residue[i];
      if (own && el(p) == "O" && t == DOUBLE) hasCarbonyl = true;
      if (!own && t != COORDINATION) foreign = true;
    }
    if (hasCarbonyl && foreign) {
      for (const auto& [p, t] : partners) {
        if (residue[p] != residue[i] || t != SINGLE) continue;
        int heavyNbrs = 0;
        for (const auto& [x, xt] : bonds.of(p)) heavyNbrs += isHydrogen(el(x)) ? 0 : 1;
        if (el(p) == "N" && anyNan(p) && heavyNbrs == 1) {
          vector<int> out{p};
          for (const int h : bonds.hydrogensOf(p, a.element)) out.push_back(h);
          return out;
        }
      }
    }
    for (const auto& [o, t] : partners) {
      if (el(o) == "O" && t == DOUBLE) {
        bonds.remove(i, o);
        bonds.add(i, o, SINGLE);
        charge[o] = -1;
        degree[i] -= 1;
        degree[o] -= 1;
        impacted[o] = true;
        return {};
      }
    }
    lowerMultipleBond(i, degree, false, impacted);
    return {};
  }

  /** `_rebalance_terminal_heteroatoms`. */
  void rebalanceTerminalHeteroatoms(vector<bool>& impacted, vector<double>& degree, std::set<int>& removed) {
    vector<int> linkedAtoms;
    for (int i = 0; i < n; ++i) if (impacted[i] && alive[i]) linkedAtoms.push_back(i);
    for (const int l : linkedAtoms) {
      const string element = el(l);
      if (validValence(l)) continue;
      const vector<std::pair<int, int>> nbrs = bonds.of(l);
      if (element == "P" || element == "S") {
        vector<std::pair<int, int>> candidates;
        for (const auto& [o, t] : nbrs) {
          if (t != DOUBLE || el(o) != "O") continue;
          const vector<std::pair<int, int>> on = bonds.of(o);
          vector<int> covalent;
          int coordination = 0;
          for (const auto& [x, xt] : on) {
            if (xt != COORDINATION) covalent.push_back(x);
            else ++coordination;
          }
          if (residue[o] == residue[l] && covalent.size() == 1 && covalent[0] == l &&
              isValidRdkitValence(element, charge[l], (int)degree[l] - 1)) {
            candidates.push_back({coordination, o});
          }
        }
        if (!candidates.empty()) {
          const int o = std::min_element(candidates.begin(), candidates.end())->second;
          bonds.remove(l, o);
          bonds.add(l, o, SINGLE);
          charge[o] = -1;
          degree[l] -= 1;
          degree[o] -= 1;
          impacted[o] = true;
        }
        continue;
      }
      if (element != "O" && element != "S" && element != "N") continue;
      struct Cand { int coordination; string signature; int center, s; bool hasH; int charge; };
      vector<Cand> candidates;
      for (const auto& [center, t] : nbrs) {
        if (t != DOUBLE || residue[center] != residue[l]) continue;
        for (const auto& [s, st] : bonds.of(center)) {
          if (st != SINGLE || residue[s] != residue[l] || el(s) != element) continue;
          const vector<std::pair<int, int>> sn = bonds.of(s);
          vector<int> heavyCovalent;
          int coordination = 0;
          for (const auto& [x, xt] : sn) {
            if (xt != COORDINATION && !isHydrogen(el(x))) heavyCovalent.push_back(x);
            if (xt == COORDINATION) ++coordination;
          }
          if (heavyCovalent.size() != 1 || heavyCovalent[0] != center) continue;
          const int explicitH = (int)bonds.hydrogensOf(s, a.element).size();
          const bool hasH = explicitH > 0;
          const int c = charge[s] == -1 ? 0 : charge[s];
          if (isValidRdkitValence(element, c, (int)degree[s] + 1 - (hasH ? 1 : 0))) {
            candidates.push_back({coordination, std::to_string(charge[s]) + ",0," + std::to_string(explicitH), center, s, hasH, c});
          }
        }
      }
      if (candidates.empty()) continue;
      int least = candidates[0].coordination;
      for (const Cand& c : candidates) least = std::min(least, c.coordination);
      vector<Cand> kept;
      for (const Cand& c : candidates) if (c.coordination == least) kept.push_back(c);
      bool same = true;
      for (const Cand& c : kept) same = same && c.signature == kept[0].signature;
      if (!same) continue;
      const Cand c = kept[0];
      if (c.hasH) displaceHydrogens(c.s, 1, removed);
      bonds.remove(l, c.center);
      bonds.add(l, c.center, SINGLE);
      bonds.remove(c.center, c.s);
      bonds.add(c.center, c.s, DOUBLE);
      charge[c.s] = c.charge;
      degree[l] -= 1;
      degree[c.s] += c.hasH ? 0 : 1;
      impacted[c.s] = true;
    }
  }

  /** `_resolve_overvalent_atoms`. */
  vector<bool> resolveOvervalentAtoms() {
    vector<bool> impacted = interMask();
    vector<int> carbons, others;
    for (int i = 0; i < n; ++i) {
      if (!impacted[i]) continue;
      (el(i) == "C" ? carbons : others).push_back(i);
    }
    vector<double> degree = bonds.degrees();
    long long seen = bonds.version;
    std::set<int> removed;
    for (const int i : carbons) if (overvalent(i, degree)) lowerMultipleBond(i, degree, true, impacted);
    rebalanceTerminalHeteroatoms(impacted, degree, removed);
    vector<int> order = carbons;
    order.insert(order.end(), others.begin(), others.end());
    if (bonds.exactDeg && bonds.version != seen) {
      degree = bonds.deg;
      seen = bonds.version;
    }
    for (const int i : order) {
      if (removed.count(i)) continue;
      const vector<double>& liveDeg = bonds.exactDeg ? bonds.deg : degree;
      const string& element = el(i);
      if (element == "S" && liveDeg[(size_t)i] == 3 && displaceHydrogens(i, 1, removed)) {
        if (!bonds.exactDeg) degree[(size_t)i] -= 1;
        continue;
      }
      if (!overvalent(i, liveDeg)) continue;
      vector<int> displace;
      if (element == "C") {
        if (bonds.exactDeg) {
          // maybeFixOvervalentCarbon mutates `degree` alongside `bonds`; pass a live scratch only when non-exact.
          degree[(size_t)i] = bonds.deg[(size_t)i];
          for (const auto& [p, t] : bonds.of(i)) degree[(size_t)p] = bonds.deg[(size_t)p];
        }
        displace = maybeFixOvervalentCarbon(i, degree, removed, impacted);
      } else if (element == "N" || element == "O") {
        const double excess = liveDeg[(size_t)i] - (double)*defaultValence(element) - (double)charge[i];
        const int drop = excess >= (double)n ? n : (excess > 0.0 ? (int)excess : 0);
        displaceHydrogens(i, drop, removed);
      }
      for (const int gone : displace) {
        for (const auto& [nb, t] : bonds.of(gone)) bonds.remove(gone, nb);
        removed.insert(gone);
      }
      // Upstream recounts every atom's degree here; the count only moves when a bond did.
      if (!bonds.exactDeg && bonds.version != seen) {
        degree = bonds.degrees();
        seen = bonds.version;
      }
    }
    for (const int x : removed) {
      kill(x);
      impacted[x] = false;
    }
    return impacted;
  }

  /** `apply_link_product_charges`. */
  void applyLinkProductCharges(const vector<bool>& toUpdate) {
    bool anyH = false;
    for (int i = 0; i < n; ++i) { if (alive[i] && isHydrogen(el(i))) { anyH = true; break; } }
    if (!anyH) return;  // upstream warns and returns
    static const std::map<string, int> PRODUCT = {
        {"B,0,4", -1}, {"C,1,4", 0}, {"N,0,4", 1}, {"O,-1,2", 0}, {"O,0,1", -1},
        {"P,0,4", 1},  {"S,0,3", 1}, {"SE,0,1", -1}, {"SE,0,3", 1}};
    vector<double> degreeScratch;
    const vector<double>& degree = liveDegrees(degreeScratch);
    const vector<bool> inter = interMask();
    const int numRes = n > 0 ? residue[(size_t)n - 1] + 1 : 0;
    vector<int> resAlive((size_t)numRes, 0);
    for (int j = 0; j < n; ++j) if (alive[j]) ++resAlive[(size_t)residue[(size_t)j]];
    for (int i = 0; i < n; ++i) {
      if (!toUpdate[i] || !alive[i] || degree[i] != 1 || !inter[i]) continue;
      if (resAlive[(size_t)residue[(size_t)i]] > 1) {
        refuse("Atom " + std::to_string(index(i)) + " (" + a.element[i] + ", atom_name=" + a.atomName[i] + ", res_name=" +
               a.resName[i] + ", chain_id=" + a.chainId[i] + ", res_id=" + std::to_string(a.resId[i]) +
               ") has inter-residue bonds but no intra-residue bonds \xe2\x80\x94 usually a missing CCD template. Ensure the "
               "residue is not an unknown ligand (UNL) or otherwise lacking bonding information.");
      }
    }
    for (int i = 0; i < n; ++i) {
      if (!toUpdate[i] || !alive[i]) continue;
      const double d = degree[i];
      const int chg = charge[i];
      const string& eRaw = el(i);
      // Fast dispatch for the 10 exact (element, charge, integer degree) product charge rules.
      if (d >= 0.0 && d <= 100.0 && d == (double)(int)d) {
        const int di = (int)d;
        if (eRaw.size() == 1) {
          const char uc = (eRaw[0] >= 'a' && eRaw[0] <= 'z') ? (char)(eRaw[0] - 32) : eRaw[0];
          if (uc == 'C') { if (chg == 1 && di == 4) charge[i] = 0; continue; }
          if (uc == 'N') { if (chg == 0 && di == 4) charge[i] = 1; continue; }
          if (uc == 'O') {
            if (chg == -1 && di == 2) charge[i] = 0;
            else if (chg == 0 && di == 1) charge[i] = -1;
            else if (chg == 0 && di == 3) {
              bool oxygen = false;
              bonds.adj[(size_t)i].forEach([&](int slot) {
                const auto& r = bonds.entries[(size_t)slot];
                const int x = r.i == i ? r.j : r.i;
                if (r.t != COORDINATION && el(x) == "O") oxygen = true;
              });
              if (!oxygen) charge[i] = 1;
            }
            continue;
          }
          if (uc == 'B') { if (chg == 0 && di == 4) charge[i] = -1; continue; }
          if (uc == 'P') { if (chg == 0 && di == 4) charge[i] = 1; continue; }
          if (uc == 'S') { if (chg == 0 && di == 3) charge[i] = 1; continue; }
          continue;
        }
      }
      char deg[32];
      snprintf(deg, sizeof deg, "%g", d);
      const string key = upper(eRaw) + "," + std::to_string(chg) + "," + deg;
      auto it = PRODUCT.find(key);
      if (it != PRODUCT.end()) charge[i] = it->second;
      else if (key == "O,0,3") {
        bool oxygen = false;
        for (const auto& [x, t] : bonds.of(i)) oxygen = oxygen || (t != COORDINATION && el(x) == "O");
        if (!oxygen) charge[i] = 1;
      }
    }
  }

  /** `_has_amide_bond`. */
  bool hasAmideBond(int nIdx) const {
    for (const auto& [c, ct] : bonds.of(nIdx)) {
      if (el(c) != "C") continue;
      for (const auto& [o, ot] : bonds.of(c)) if (el(o) == "O" && ot == DOUBLE) return true;
    }
    return false;
  }

  /** `_normalize_linked_amides`. */
  void normalizeLinkedAmides(vector<bool>& toUpdate) {
    std::set<int> removed;
    for (int i = 0; i < n; ++i) {
      if (!toUpdate[i] || !alive[i] || el(i) != "N" || charge[i] != 1) continue;
      if (!hasAmideBond(i)) continue;
      if (!displaceHydrogens(i, 1, removed)) {
        refuse("Cannot neutralize amide nitrogen " + std::to_string(index(i)) + ": no removable hydrogen");
      }
      charge[i] -= 1;
    }
    for (const int h : removed) {
      kill(h);
      toUpdate[h] = false;
    }
  }

  /** `_validate_link_valence`. */
  void validateLinkValence(const vector<bool>& impacted) {
    vector<double> degreeScratch;
    const vector<double>& degree = liveDegrees(degreeScratch);
    for (int i = 0; i < n; ++i) {
      if (!impacted[i] || !alive[i] || validValence(i)) continue;
      bool completable = false;
      if (degree[i] >= 0.0 && degree[i] <= 16.0) {
        const int di = (int)degree[i];
        for (int h = 1; h <= 4 && di + h <= 16 && !completable; ++h) {
          completable = isValidRdkitValence(el(i), charge[i], di + h);
        }
      }
      if (completable) continue;
      char deg[32];
      snprintf(deg, sizeof deg, "%g", degree[i]);
      refuse("Unresolved link valence at " + a.chainId[i] + "/" + std::to_string(a.resId[i]) + "/" + a.resName[i] + "/" +
             a.atomName[i] + " (element=" + a.element[i] + ", charge=" + std::to_string(charge[i]) +
             ", bond-order sum=" + deg + ")");
    }
  }

  Product result() const {
    Product p{alive, charge, {}};
    p.bonds.reserve(bonds.live);
    for (const auto& r : bonds.entries) if (r.seq >= 0) p.bonds.push_back({r.i, r.j, r.t});
    return p;
  }
};

/** `resolve_link_chemistry` (links.js `resolveLinkChemistry`) over bonds in upstream's row order. */
template <class Site, class Dict>
Product resolveLinkChemistry(const Site& a, Dict& dict, const vector<std::array<int, 3>>& rows) {
  LinkState<Site, Dict> L(a, dict, rows);
  const auto inter = L.interResidueBonds();
  if (inter.empty()) return L.result();
  const bool removedAny = L.removeCcdLeavingAtomsImpl(inter);
  L.restoreLeavingBondOrdersOrRaiseImpl(removedAny ? nullptr : &inter);
  vector<bool> impacted = L.resolveOvervalentAtoms();
  bool any = false;
  for (int i = 0; i < L.n; ++i) any = any || (impacted[i] && L.alive[i]);
  if (!any) return L.result();
  L.applyLinkProductCharges(impacted);
  L.normalizeLinkedAmides(impacted);
  L.validateLinkValence(impacted);
  return L.result();
}

}  // namespace links
}  // namespace rfd4p
