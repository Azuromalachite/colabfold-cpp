// A raw structure, PREPARED as upstream prepares a condition spec's `input:` that is not an
// annotated CIF (atomworks' `parse` with RCSB_WITH_METALS and no assembly) - a line-for-line port
// of shared/rfd4p/pipeline/fresh.js, which carries the account of why each step exists.
//
// 🔴 THE MODEL SEES WHAT THIS DOES, SO IT IS NOT A CLEAN-UP: unmodeled residues and truncated side
// chains added without coordinates, one alternate conformer per residue chosen by upstream's seeded
// solver, waters, hydrogens and unbonded crystallization aids dropped, MSE as MET, each residue in
// the dictionary's atom order with the dictionary's charges. It rewrites the `_atom_site` rows of a
// block and hands the block back, so the reader that follows derives the chemistry as it does for
// any other file. tools/check-rfd4p-load.py holds the page to atomworks; gate.py holds this to the
// page byte for byte.
#pragma once
#include "cif.h"
#include "bcif.h"
#include "../../featurise/ccd.h"
#include <charconv>
#include <climits>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include "../../featurise/jsmath.h"

namespace rfd4p {
namespace fresh {

using std::string;
using std::vector;

/** Python's `random.Random(seed)`, as far as atomworks draws from it (pyrandom.js). */
struct PyRandom {
  uint32_t mt[624];
  int mti = 625;
  explicit PyRandom(uint64_t seed) {
    vector<uint32_t> key;
    do { key.push_back((uint32_t)(seed & 0xffffffffu)); seed >>= 32; } while (seed);
    initByArray(key);
  }
  void initGenrand(uint32_t s) {
    mt[0] = s;
    for (int i = 1; i < 624; ++i) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
    mti = 624;
  }
  void initByArray(const vector<uint32_t>& key) {
    initGenrand(19650218u);
    int i = 1, j = 0;
    for (int k = std::max<int>(624, (int)key.size()); k > 0; --k) {
      mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
      ++i; ++j;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
      if (j >= (int)key.size()) j = 0;
    }
    for (int k = 623; k > 0; --k) {
      mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
      ++i;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000u;
  }
  uint32_t genrand() {
    if (mti >= 624) {
      auto mag = [](uint32_t y) { return (y & 1u) ? 0x9908b0dfu : 0u; };
      int kk = 0;
      for (; kk < 624 - 397; ++kk) {
        const uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        mt[kk] = mt[kk + 397] ^ (y >> 1) ^ mag(y);
      }
      for (; kk < 623; ++kk) {
        const uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
        mt[kk] = mt[kk + (397 - 624)] ^ (y >> 1) ^ mag(y);
      }
      const uint32_t y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
      mt[623] = mt[396] ^ (y >> 1) ^ mag(y);
      mti = 0;
    }
    uint32_t y = mt[mti++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
  }
  uint32_t getrandbits(int k) { return genrand() >> (32 - k); }
  uint32_t randbelow(uint32_t n) {
    int k = 0;
    for (uint32_t v = n; v; v >>= 1) ++k;
    uint32_t r = getrandbits(k);
    while (r >= n) r = getrandbits(k);
    return r;
  }
  template <class T>
  void shuffle(vector<T>& x) {
    for (int i = (int)x.size() - 1; i > 0; --i) std::swap(x[i], x[randbelow((uint32_t)i + 1)]);
  }
};

struct TAtom { string name, alt, element; int charge = 0; bool leaving = false; };
struct Template { string type; vector<TAtom> atoms; };

inline const vector<string>* col(const cif::Block& b, const string& cat, const string& key) {
  auto c = b.find(cat);
  if (c == b.end()) return nullptr;
  auto it = c->second.find(key);
  return it == c->second.end() ? nullptr : &it->second;
}
inline string cell(const vector<string>* v, size_t i, const string& fallback = string()) {
  return v && i < v->size() ? (*v)[i] : fallback;
}
inline bool unsetValue(const string& v) { return v.empty() || v == "." || v == "?"; }
inline string upperOf(string s) { for (char& c : s) c = (char)toupper((unsigned char)c); return s; }
inline string lowerOf(string s) { for (char& c : s) c = (char)tolower((unsigned char)c); return s; }

/** A component's template: the generated standard set, else a fetched or the file's `_chem_comp_atom`. */
struct Lookup {
  struct FastTemplate {
    string type;
    vector<TAtom> atoms;
    vector<string> chargeStr;
    std::unordered_map<string, int> byName;
    std::unordered_map<string, int> byAlt;
  };
  static const std::unordered_map<string, FastTemplate>& stdTemplates() {
    static const auto tbl = [] {
      std::unordered_map<string, FastTemplate> m;
      m.reserve(tables::CCD_TEMPLATES.size() * 2);
      for (const auto& [code, st] : tables::CCD_TEMPLATES) {
        FastTemplate ft;
        ft.type = st.type;
        ft.atoms.reserve(st.atoms.size());
        ft.chargeStr.reserve(st.atoms.size());
        ft.byName.reserve(st.atoms.size() * 2);
        ft.byAlt.reserve(st.atoms.size() * 2);
        for (size_t i = 0; i < st.atoms.size(); ++i) {
          const auto& a = st.atoms[i];
          ft.atoms.push_back({a.name, a.alt, a.element, a.charge, a.leaving});
          ft.chargeStr.push_back(std::to_string(a.charge));
          ft.byName.emplace(a.name, (int)i);
          ft.byAlt.emplace(a.alt, (int)i);
        }
        m.emplace(code, std::move(ft));
      }
      return m;
    }();
    return tbl;
  }
  std::map<string, FastTemplate> fromCat;
  std::map<string, string> types;
  void add(const cif::Block& b) {
    const vector<string>* ids = col(b, "chem_comp_atom", "comp_id");
    if (!ids) return;
    const vector<string>* typeSym = col(b, "chem_comp_atom", "type_symbol");
    const vector<string>* atomId = col(b, "chem_comp_atom", "atom_id");
    const vector<string>* alts = col(b, "chem_comp_atom", "alt_atom_id");
    const vector<string>* charges = col(b, "chem_comp_atom", "charge");
    const vector<string>* leavings = col(b, "chem_comp_atom", "pdbx_leaving_atom_flag");
    std::set<string> taken;
    for (const auto& [k, v] : fromCat) taken.insert(k);
    for (size_t r = 0; r < ids->size(); ++r) {
      const string& id = (*ids)[r];
      if (tables::CCD_TEMPLATES.count(id) || taken.count(id)) continue;
      const string element = upperOf(cell(typeSym, r));
      FastTemplate& t = fromCat[id];
      const string atom = cell(atomId, r);
      const string alt = alts ? cell(alts, r) : atom;
      const string charge = cell(charges, r);
      const int ch = unsetValue(charge) ? 0 : (int)strtol(charge.c_str(), nullptr, 10);
      const int idx = (int)t.atoms.size();
      t.atoms.push_back({atom, alt, element, ch, cell(leavings, r) == "Y"});
      t.chargeStr.push_back(std::to_string(ch));
      t.byName.emplace(atom, idx);
      t.byAlt.emplace(alt, idx);
    }
  }
  void addTypes(const cif::Block& b) {
    const vector<string>* ids = col(b, "chem_comp", "id");
    const vector<string>* tcol = col(b, "chem_comp", "type");
    for (size_t r = 0; ids && r < ids->size(); ++r) types[(*ids)[r]] = upperOf(cell(tcol, r));
  }
  const FastTemplate* findFast(const string& code) const {
    const auto& st = stdTemplates();
    auto sit = st.find(code);
    if (sit != st.end()) return &sit->second;
    auto it = fromCat.find(code);
    return it == fromCat.end() ? nullptr : &it->second;
  }
  string typeOfFast(const string& code) const {
    const FastTemplate* ft = findFast(code);
    if (!ft) return string();
    if (!ft->type.empty()) return ft->type;
    auto ty = types.find(code);
    return ty != types.end() ? ty->second : string();
  }
  std::optional<Template> operator()(const string& code) const {
    const FastTemplate* ft = findFast(code);
    if (!ft) return std::nullopt;
    Template t{ft->type, ft->atoms};
    if (t.type.empty()) {
      auto ty = types.find(code);
      if (ty != types.end()) t.type = ty->second;
    }
    return t;
  }
};

inline std::pair<string, string> polymerizationAtoms(const string& type) {
  if (type.find("PEPTIDE") != string::npos) return {"C", "N"};
  if (type.find("DNA") != string::npos || type.find("RNA") != string::npos) return {"O3'", "P"};
  return {"", ""};
}

struct Row {
  string group, element, atom, alt, comp, chain, entity, auth, occupancy, b, charge;
  int seq = 0;
  bool labelled = false;
  double xyz[3];
};

[[noreturn]] inline void refuse(const string& what) {
  throw std::runtime_error(what);
}

/** `_validate_label_seq_ids`. */
inline void validateLabelSeqIds(const cif::Block& b) {
  const vector<string>* asym = col(b, "atom_site", "label_asym_id");
  const vector<string>* seq = col(b, "atom_site", "label_seq_id");
  const vector<string>* ent = col(b, "atom_site", "label_entity_id");
  if (!asym || !seq) return;
  static const string EMPTY_S;
  auto atRef = [](const vector<string>* v, size_t i) -> const string& {
    return v && i < v->size() ? (*v)[i] : EMPTY_S;
  };
  struct E { bool missing = false, present = false; string firstEnt; bool multiEnt = false; bool hasEnt = false; };
  std::map<string, E> byAsym;
  string prevAsym;
  E* curE = nullptr;
  const size_t n = asym->size();
  for (size_t i = 0; i < n; ++i) {
    const string& a = (*asym)[i];
    if (!curE || a != prevAsym) {
      prevAsym = a;
      curE = &byAsym[a];
    }
    const string& s = atRef(seq, i);
    if (s == "." || s == "?") curE->missing = true; else curE->present = true;
    if (ent) {
      const string& ev = atRef(ent, i);
      if (!curE->hasEnt) { curE->firstEnt = ev; curE->hasEnt = true; }
      else if (curE->firstEnt != ev) curE->multiEnt = true;
    }
  }
  for (const auto& [a, e] : byAsym) {
    if (e.missing && e.present) {
      refuse("CIF label_asym_id '" + a + "' mixes defined and missing label_seq_id values. Polymer members, "
             "including noncanonical monomers, require label_seq_id; standalone non-polymers must use a separate label_asym_id.");
    }
    if (ent && (!e.hasEnt || e.multiEnt)) refuse("CIF label_asym_id '" + a + "' maps to multiple label_entity_id values.");
  }
  std::unordered_map<string, string> types;
  const vector<string>* ids = col(b, "entity", "id");
  const vector<string>* etypes = col(b, "entity", "type");
  for (size_t r = 0; ids && r < ids->size(); ++r) {
    string t = lowerOf(cell(etypes, r));
    while (!t.empty() && isspace((unsigned char)t.back())) t.pop_back();
    while (!t.empty() && isspace((unsigned char)t.front())) t.erase(t.begin());
    types[(*ids)[r]] = std::move(t);
  }
  if (!ent || types.empty()) return;
  for (size_t i = 0; i < n; ++i) {
    const string& s = atRef(seq, i);
    if (s == "." || s == "?") {
      auto it = types.find(atRef(ent, i));
      if (it != types.end() && it->second == "polymer") {
        refuse("CIF polymer label_asym_id '" + (*asym)[i] + "' has missing label_seq_id values. Every polymer member, "
               "including noncanonical monomers, must have a sequence ID.");
      }
    }
  }
}

/** `select_altlocs_clash_aware(seed=0)` (fresh.js `selectAltlocsClashAware`). */
inline vector<Row> selectAltlocsClashAware(const vector<Row>& rows, const cif::Block& b, const Lookup& lookup) {
  auto isDefault = [](const string& a) { return a.empty() || a == "." || a == "?" || a == " "; };
  vector<char> isAlt(rows.size());
  bool any = false;
  for (size_t i = 0; i < rows.size(); ++i) { isAlt[i] = !isDefault(rows[i].alt); any = any || isAlt[i]; }
  if (!any) return rows;
  struct Group { string chain; int seq; vector<string> letterOrder; std::map<string, vector<size_t>> letters; };
  vector<Group> residues;
  std::map<std::pair<string, int>, size_t> index;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!isAlt[i]) continue;
    auto key = std::make_pair(rows[i].chain, rows[i].seq);
    auto it = index.find(key);
    if (it == index.end()) { index[key] = residues.size(); residues.push_back({rows[i].chain, rows[i].seq, {}, {}}); it = index.find(key); }
    Group& g = residues[it->second];
    if (!g.letters.count(rows[i].alt)) g.letterOrder.push_back(rows[i].alt);
    g.letters[rows[i].alt].push_back(i);
  }
  std::set<string> scBonds;
  if (const vector<string>* a1 = col(b, "struct_conn", "ptnr1_label_asym_id")) {
    for (size_t k = 0; k < a1->size(); ++k) {
      auto side = [&](int p) {
        const string pre = "ptnr" + std::to_string(p);
        string s = cell(col(b, "struct_conn", pre + "_label_seq_id"), k);
        if (s == ".") { const vector<string>* au = col(b, "struct_conn", pre + "_auth_seq_id"); if (au) s = cell(au, k); }
        return cell(col(b, "struct_conn", pre + "_label_asym_id"), k) + '\x00' + s + '\x00' +
               cell(col(b, "struct_conn", pre + "_label_atom_id"), k);
      };
      scBonds.insert(side(1) + '\x01' + side(2));
      scBonds.insert(side(2) + '\x01' + side(1));
    }
  }
  auto typeOf = [&](const string& comp) { return lookup.typeOfFast(comp); };
  auto bonded = [&](size_t i, size_t j) {
    const Row& a = rows[i];
    const Row& c = rows[j];
    const auto [outA, inA] = polymerizationAtoms(typeOf(a.comp));
    const auto [outB, inB] = polymerizationAtoms(typeOf(c.comp));
    if ((!outA.empty() && a.atom == outA && c.atom == inB) || (!outB.empty() && c.atom == outB && a.atom == inA)) return true;
    return scBonds.count(a.chain + '\x00' + std::to_string(a.seq) + '\x00' + a.atom + '\x01' + c.chain + '\x00' +
                         std::to_string(c.seq) + '\x00' + c.atom) > 0;
  };
  struct Item { size_t i, g; string letter; };
  vector<Item> valid;
  for (size_t g = 0; g < residues.size(); ++g) {
    for (const string& l : residues[g].letterOrder) {
      for (size_t i : residues[g].letters[l]) {
        if (std::isfinite(rows[i].xyz[0]) && std::isfinite(rows[i].xyz[1]) && std::isfinite(rows[i].xyz[2])) valid.push_back({i, g, l});
      }
    }
  }
  std::map<std::array<int64_t, 3>, vector<size_t>> grid;
  auto cellOf = [](const double* c) {
    std::array<int64_t, 3> out{};
    for (int k = 0; k < 3; ++k) {
      const double q = std::floor(c[k] / 5.0);
      // Keep +/-1 neighbour lookups inside signed int64 range.
      if (!std::isfinite(q) || q < (double)(INT64_MIN / 2) || q > (double)(INT64_MAX / 2))
        refuse("Coordinates out of range for altloc clash grid");
      out[k] = (int64_t)q;
    }
    return out;
  };
  for (size_t k = 0; k < valid.size(); ++k) grid[cellOf(rows[valid[k].i].xyz)].push_back(k);
  struct Clash { size_t gi; string li; size_t gj; string lj; };
  vector<Clash> clashList;
  std::set<string> seenClash, prefSeen;
  vector<std::pair<size_t, size_t>> prefs;
  for (size_t k = 0; k < valid.size(); ++k) {
    const double* c = rows[valid[k].i].xyz;
    const auto base = cellOf(c);
    for (int64_t dx = -1; dx <= 1; ++dx) for (int64_t dy = -1; dy <= 1; ++dy) for (int64_t dz = -1; dz <= 1; ++dz) {
      auto it = grid.find({base[0] + dx, base[1] + dy, base[2] + dz});
      if (it == grid.end()) continue;
      for (size_t m : it->second) {
        if (m <= k) continue;
        const Item& v = valid[k];
        const Item& w = valid[m];
        if (w.g == v.g) continue;
        const double* d2 = rows[w.i].xyz;
        const double d = lf::jsmath::hypot(c[0] - d2[0], c[1] - d2[1], c[2] - d2[2]);
        if (d <= 1.5 && !bonded(v.i, w.i)) {
          const string e1 = std::to_string(v.g) + "|" + v.letter + "|" + std::to_string(w.g) + "|" + w.letter;
          const string e2 = std::to_string(w.g) + "|" + w.letter + "|" + std::to_string(v.g) + "|" + v.letter;
          if (!seenClash.count(e1) && !seenClash.count(e2)) { seenClash.insert(e1); clashList.push_back({v.g, v.letter, w.g, w.letter}); }
        }
        if (d <= 5) {
          const Group& gv = residues[v.g];
          const Group& gw = residues[w.g];
          const bool less = gv.chain < gw.chain || (gv.chain == gw.chain && gv.seq < gw.seq);
          const size_t a = less ? v.g : w.g, c2 = less ? w.g : v.g;
          const string pk = std::to_string(a) + "|" + std::to_string(c2);
          if (!prefSeen.count(pk)) { prefSeen.insert(pk); prefs.push_back({a, c2}); }
        }
      }
    }
  }
  std::set<std::pair<size_t, size_t>> prefPairs;
  for (auto [a, c2] : prefs) { prefPairs.insert({a, c2}); prefPairs.insert({c2, a}); }
  std::map<std::pair<size_t, string>, std::set<std::pair<size_t, string>>> clashes;
  for (const Clash& c : clashList) {
    if (prefPairs.count({c.gi, c.gj})) continue;
    clashes[{c.gi, c.li}].insert({c.gj, c.lj});
    clashes[{c.gj, c.lj}].insert({c.gi, c.li});
  }
  PyRandom rng(0);
  vector<vector<string>> options(residues.size());
  for (size_t g = 0; g < residues.size(); ++g) { options[g] = residues[g].letterOrder; rng.shuffle(options[g]); }
  vector<size_t> parent(residues.size());
  for (size_t g = 0; g < residues.size(); ++g) parent[g] = g;
  std::function<size_t(size_t)> find = [&](size_t x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (auto [a, c2] : prefs) parent[find(a)] = find(c2);
  vector<size_t> rootOrder;
  std::map<size_t, vector<size_t>> groupMap;
  for (size_t g = 0; g < residues.size(); ++g) {
    const size_t r = find(g);
    if (!groupMap.count(r)) rootOrder.push_back(r);
    groupMap[r].push_back(g);
  }
  vector<vector<size_t>> unions;
  for (size_t r : rootOrder) unions.push_back(groupMap[r]);
  rng.shuffle(unions);
  std::map<size_t, string> assignment;
  auto countClashes = [&](size_t g, const string& l) {
    int n = 0;
    auto it = clashes.find({g, l});
    if (it == clashes.end()) return 0;
    for (const auto& [og, ol] : it->second) {
      auto a = assignment.find(og);
      if (a != assignment.end() && a->second == ol) ++n;
    }
    return n;
  };
  for (auto& group : unions) {
    rng.shuffle(group);
    if (group.size() == 1) {
      const size_t g = group[0];
      string best = options[g][0];
      int bestScore = countClashes(g, best);
      for (size_t q = 1; q < options[g].size(); ++q) {
        const int s = countClashes(g, options[g][q]);
        if (s < bestScore) { best = options[g][q]; bestScore = s; }
      }
      assignment[g] = best;
    } else {
      std::set<string> all;
      for (size_t g : group) for (const string& l : options[g]) all.insert(l);
      vector<string> candidates(all.begin(), all.end());
      rng.shuffle(candidates);
      auto score = [&](const string& l) {
        int supporters = 0, total = 0;
        for (size_t g : group) {
          if (std::find(options[g].begin(), options[g].end(), l) != options[g].end()) { ++supporters; total += countClashes(g, l); }
        }
        return std::make_pair(-supporters, total);
      };
      string best = candidates[0];
      auto bestScore = score(best);
      for (size_t q = 1; q < candidates.size(); ++q) {
        const auto s = score(candidates[q]);
        if (s < bestScore) { best = candidates[q]; bestScore = s; }
      }
      for (size_t g : group) {
        if (std::find(options[g].begin(), options[g].end(), best) != options[g].end()) assignment[g] = best;
      }
    }
  }
  int unresolved = 0;
  for (const auto& [g, l] : assignment) unresolved += countClashes(g, l);
  if (unresolved > 0) {
    refuse("No fully clash-free altloc assignment found for " + std::to_string(residues.size()) + " residues. " +
           std::to_string(unresolved / 2) + " unresolved clashes remain.");
  }
  vector<char> keep(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) keep[i] = !isAlt[i];
  for (const auto& [g, l] : assignment) for (size_t i : residues[g].letters.at(l)) keep[i] = 1;
  vector<Row> out;
  for (size_t i = 0; i < rows.size(); ++i) if (keep[i]) out.push_back(rows[i]);
  return out;
}

/** `prepareFreshBlock`: the block with its `_atom_site` rewritten as upstream prepares a raw structure. */
inline cif::Block prepareFreshBlock(const cif::Block& block, const vector<cif::Block>& ccdBlocks) {
  if (!block.count("atom_site")) refuse("CIF block does not contain _atom_site category");
  cif::requireCoordinates(block);
  validateLabelSeqIds(block);
  Lookup lookup;
  for (const cif::Block& b : ccdBlocks) lookup.add(b);
  lookup.add(block);
  lookup.addTypes(block);
  for (const cif::Block& b : ccdBlocks) lookup.addTypes(b);

  auto site = [&](const char* k) { return col(block, "atom_site", k); };
  const vector<string>* label = site("label_atom_id");
  const vector<string>* authAtom = site("auth_atom_id");
  const size_t nRows = label ? label->size() : (authAtom ? authAtom->size() : 0);
  const vector<string>* models = site("pdbx_PDB_model_num");
  const vector<string>* colGroup = site("group_PDB");
  const vector<string>* colElem = site("type_symbol");
  const vector<string>* colAlt = site("label_alt_id");
  const vector<string>* colLabelComp = site("label_comp_id");
  const vector<string>* colAuthComp = site("auth_comp_id");
  const vector<string>* colLabelAsym = site("label_asym_id");
  const vector<string>* colAuthAsym = site("auth_asym_id");
  const vector<string>* colEnt = site("label_entity_id");
  const vector<string>* colLabelSeq = site("label_seq_id");
  const vector<string>* colAuthSeq = site("auth_seq_id");
  const vector<string>* colX = site("Cartn_x");
  const vector<string>* colY = site("Cartn_y");
  const vector<string>* colZ = site("Cartn_z");
  const vector<string>* colOcc = site("occupancy");
  const vector<string>* colB = site("B_iso_or_equiv");
  const vector<string>* colCharge = site("pdbx_formal_charge");
  static const string S_ATOM = "ATOM", S_C = "C", S_EMPTY, S_DOT = ".", S_A = "A", S_Q = "?", S_1 = "1";
  auto atOr = [](const vector<string>* v, size_t r, const string& fb) -> const string& {
    return v && r < v->size() ? (*v)[r] : fb;
  };
  const string firstModel = models && !models->empty() ? (*models)[0] : S_EMPTY;
  const bool filterModel = models && !models->empty();
  vector<Row> rows;
  rows.reserve(nRows);
  for (size_t r = 0; r < nRows; ++r) {
    if (filterModel && atOr(models, r, S_EMPTY) != firstModel) continue;
    Row w;
    w.group = atOr(colGroup, r, S_ATOM);
    const string& rawEl = atOr(colElem, r, S_C);
    w.element = rawEl;
    for (char& c : w.element) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    const string& la = atOr(label, r, S_EMPTY);
    w.atom = !la.empty() ? la : atOr(authAtom, r, S_EMPTY);
    w.alt = atOr(colAlt, r, S_DOT);
    const string& lc = atOr(colLabelComp, r, S_EMPTY);
    w.comp = !lc.empty() ? lc : atOr(colAuthComp, r, S_EMPTY);
    const string& lch = atOr(colLabelAsym, r, S_EMPTY);
    w.chain = !lch.empty() ? lch : atOr(colAuthAsym, r, S_A);
    w.entity = atOr(colEnt, r, S_Q);
    const string& seqText = atOr(colLabelSeq, r, S_DOT);
    w.auth = atOr(colAuthSeq, r, S_Q);
    w.labelled = !unsetValue(seqText);
    const string& seqSrc = w.labelled ? seqText : w.auth;
    w.seq = cif::safeInt(seqSrc, 0);
    const vector<string>* xyzCols[3] = {colX, colY, colZ};
    auto fastStrtod = [](const string& s) -> double {
      const char* p = s.data();
      const char* end = p + s.size();
      while (p < end && (*p == ' ' || *p == '\t')) ++p;
      bool neg = false;
      if (p < end && (*p == '-' || *p == '+')) { neg = (*p == '-'); ++p; }
      unsigned long long mant = 0;
      int digits = 0, frac = 0;
      bool seenDot = false;
      const char* q = p;
      while (q < end) {
        const char c = *q;
        if (c >= '0' && c <= '9') {
          if (digits < 18) { mant = mant * 10 + (unsigned long long)(c - '0'); ++digits; if (seenDot) ++frac; }
          else break;
          ++q;
        } else if (c == '.' && !seenDot) { seenDot = true; ++q; }
        else break;
      }
      if (digits > 0 && digits <= 15 && q == end && frac <= 22) {
        static constexpr double pow10[23] = {
            1e0,1e1,1e2,1e3,1e4,1e5,1e6,1e7,1e8,1e9,1e10,1e11,1e12,1e13,1e14,1e15,1e16,1e17,1e18,1e19,1e20,1e21,1e22
        };
        const double v = (frac == 0) ? (double)mant : ((double)mant / pow10[frac]);
        return neg ? -v : v;
      }
      return strtod(s.c_str(), nullptr);
    };
    for (int c = 0; c < 3; ++c) {
      const string& v = atOr(xyzCols[c], r, S_Q);
      w.xyz[c] = unsetValue(v) ? NAN : fastStrtod(v);
    }
    w.occupancy = atOr(colOcc, r, S_1);
    w.b = atOr(colB, r, S_Q);
    w.charge = atOr(colCharge, r, S_Q);
    rows.push_back(std::move(w));
  }
  if (colAlt) rows = selectAltlocsClashAware(rows, block, lookup);
  {
    size_t write = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      // Hydrogens stay until the link products are built (links.h), which count them.
      if (rows[i].comp == "HOH" || rows[i].comp == "DOD") continue;
      if (write != i) rows[write] = std::move(rows[i]);
      ++write;
    }
    rows.resize(write);
  }

  std::unordered_map<string, string> entityPolyType, entityType;
  if (const vector<string>* ids = col(block, "entity_poly", "entity_id")) {
    const vector<string>* pt = col(block, "entity_poly", "type");
    for (size_t r = 0; r < ids->size(); ++r) entityPolyType[(*ids)[r]] = lowerOf(cell(pt, r));
  }
  if (const vector<string>* ids = col(block, "entity", "id")) {
    const vector<string>* et = col(block, "entity", "type");
    for (size_t r = 0; r < ids->size(); ++r) {
      string t = lowerOf(cell(et, r));
      while (!t.empty() && isspace((unsigned char)t.back())) t.pop_back();
      while (!t.empty() && isspace((unsigned char)t.front())) t.erase(t.begin());
      entityType[(*ids)[r]] = std::move(t);
    }
  }
  vector<string> chainOrder;
  std::unordered_map<string, vector<size_t>> chainRowIdx;
  string prevCh;
  vector<size_t>* curChVec = nullptr;
  for (size_t i = 0; i < rows.size(); ++i) {
    const string& ch = rows[i].chain;
    if (!curChVec || ch != prevCh) {
      prevCh = ch;
      auto [it, ins] = chainRowIdx.try_emplace(ch);
      if (ins) chainOrder.push_back(ch);
      curChVec = &it->second;
    }
    curChVec->push_back(i);
  }
  struct Mon { int num; string mon; };
  std::unordered_map<string, vector<Mon>> polySeq;
  if (const vector<string>* ents = col(block, "entity_poly_seq", "entity_id")) {
    const vector<string>* nums = col(block, "entity_poly_seq", "num");
    const vector<string>* mons = col(block, "entity_poly_seq", "mon_id");
    for (size_t k = 0; k < ents->size(); ++k) {
      polySeq[(*ents)[k]].push_back({cif::safeInt(atOr(nums, k, S_EMPTY), 0),
                                     atOr(mons, k, S_EMPTY)});
    }
  }

  // `String(x)` of a parsed coordinate: the shortest text that reads back as the same double.
  // Stream directly into the 21 output _atom_site columns (eliminates intermediate 535k-string Out vector).
  // When crystallization aids are present (rare), compact the columns in place after union-find filtering.
  auto fmtCoord = [](double x) -> string {
    if (!std::isfinite(x)) return S_Q;
    return lf::toCharsShortest(x);
  };
  const size_t estOut = rows.size() * 3 + 16;
  std::map<string, vector<string>> as;
  auto makeCol = [&](const char* name) -> vector<string>& {
    auto& v = as[name];
    v.reserve(estOut);
    return v;
  };
  auto& cGroup = makeCol("group_PDB");
  auto& cId = makeCol("id");
  auto& cType = makeCol("type_symbol");
  auto& cLAtom = makeCol("label_atom_id");
  auto& cLAlt = makeCol("label_alt_id");
  auto& cLComp = makeCol("label_comp_id");
  auto& cLAsym = makeCol("label_asym_id");
  auto& cLEnt = makeCol("label_entity_id");
  auto& cLSeq = makeCol("label_seq_id");
  auto& cIns = makeCol("pdbx_PDB_ins_code");
  auto& cX = makeCol("Cartn_x");
  auto& cY = makeCol("Cartn_y");
  auto& cZ = makeCol("Cartn_z");
  auto& cOcc = makeCol("occupancy");
  auto& cB = makeCol("B_iso_or_equiv");
  auto& cChg = makeCol("pdbx_formal_charge");
  auto& cASeq = makeCol("auth_seq_id");
  auto& cAComp = makeCol("auth_comp_id");
  auto& cAAsym = makeCol("auth_asym_id");
  auto& cAAtom = makeCol("auth_atom_id");
  auto& cModel = makeCol("pdbx_PDB_model_num");
  vector<int> outSeqVec;
  outSeqVec.reserve(estOut);
  vector<uint8_t> outIsPoly;
  outIsPoly.reserve(estOut);

  static const std::unordered_set<std::string_view> aids(tables::CRYSTALLIZATION_AIDS.begin(), tables::CRYSTALLIZATION_AIDS.end());
  bool anyAid = false;
  char numBuf[32];

  struct Residue { int seq; string comp, auth, group; vector<size_t> atomIdx; };
  vector<const Row*> slotRow;
  vector<const Row*> extra;
  for (const string& chain : chainOrder) {
    const vector<size_t>& list = chainRowIdx[chain];
    const string& entity = rows[list[0]].entity;
    const auto etIt = entityType.find(entity);
    const bool isPolymer = entityPolyType.count(entity) || (etIt != entityType.end() && etIt->second == "polymer") ||
                           (etIt == entityType.end() && rows[list[0]].labelled);
    vector<Residue> residues;
    residues.reserve(list.size() / 6 + 4);
    for (const size_t ri : list) {
      const Row& w = rows[ri];
      if (!residues.empty() && residues.back().seq == w.seq && residues.back().comp == w.comp) residues.back().atomIdx.push_back(ri);
      else {
        residues.push_back({w.seq, w.comp, w.auth, w.group, {}});
        residues.back().atomIdx.push_back(ri);
      }
    }
    struct Entry { const Residue* res; int num; string mon; };
    vector<Entry> sequence;
    sequence.reserve(residues.size());
    for (const Residue& r : residues) sequence.push_back({&r, r.seq, string()});
    auto psIt = isPolymer ? polySeq.find(entity) : polySeq.end();
    if (psIt != polySeq.end()) {
      std::unordered_set<int> have;
      have.reserve(residues.size() * 2 + 4);
      for (const Residue& r : residues) have.insert(r.seq);
      vector<Entry> missing;
      for (const Mon& m : psIt->second) if (!have.count(m.num)) missing.push_back({nullptr, m.num, m.mon});
      if (!missing.empty()) {
        sequence.insert(sequence.end(), missing.begin(), missing.end());
        std::stable_sort(sequence.begin(), sequence.end(), [](const Entry& a, const Entry& c) { return a.num < c.num; });
      }
    }
    static const string S_ZERO = "0", S_S = "S";
    for (size_t k = 0; k < sequence.size(); ++k) {
      const Residue* res = sequence[k].res;
      const bool isMse = res && res->comp == "MSE";
      const string comp = (res ? res->comp : sequence[k].mon) == "MSE" ? string("MET") : (res ? res->comp : sequence[k].mon);
      if (!anyAid && aids.count(comp)) anyAid = true;
      const Lookup::FastTemplate* tmpl = lookup.findFast(comp);
      const bool hasPrev = isPolymer && k > 0;
      const bool hasNext = isPolymer && k + 1 < sequence.size();
      // A leaving atom at a polymer bond (an OXT, an OP3, the H2 they take with them) is added like
      // any other and leaves with the bond, when links.h builds it.
      const int resId = res ? res->seq : sequence[k].num;
      const string auth = res ? res->auth : std::to_string(sequence[k].num);
      const string& group = res ? (isMse ? S_ATOM : res->group) : S_ATOM;
      const int outSeq = isPolymer ? resId : -1;
      string outSeqStr;
      if (!isPolymer) {
        outSeqStr = S_DOT;
      } else {
        auto [sp, sec] = std::to_chars(numBuf, numBuf + sizeof numBuf, outSeq);
        (void)sec;
        outSeqStr.assign(numBuf, (size_t)(sp - numBuf));
      }
      auto emit = [&](const string& atom, const string& element, const double* xyz, bool hasCoords,
                      const string& occ, const string& b, const string& charge) {
        cGroup.push_back(group);
        cType.push_back(element);
        cLAtom.push_back(atom);
        cLAlt.push_back(S_DOT);
        cLComp.push_back(comp);
        cLAsym.push_back(chain);
        cLEnt.push_back(entity);
        cLSeq.push_back(outSeqStr);
        cIns.push_back(S_Q);
        if (hasCoords) {
          cX.push_back(fmtCoord(xyz[0]));
          cY.push_back(fmtCoord(xyz[1]));
          cZ.push_back(fmtCoord(xyz[2]));
        } else {
          cX.push_back(S_Q);
          cY.push_back(S_Q);
          cZ.push_back(S_Q);
        }
        cOcc.push_back(occ);
        cB.push_back(b);
        cChg.push_back(charge);
        cASeq.push_back(auth);
        cAComp.push_back(comp);
        cAAsym.push_back(chain);
        cAAtom.push_back(atom);
        cModel.push_back(S_1);
        outSeqVec.push_back(outSeq);
        outIsPoly.push_back(isPolymer ? 1 : 0);
      };
      if (res && (hasPrev || hasNext)) {
        for (const size_t ri : res->atomIdx) {
          const Row& a = rows[ri];
          if (a.element == "X") {
            refuse("Unresolved link valence at " + chain + "/" + std::to_string(res->seq) + "/" + res->comp + "/" + a.atom +
                   " (element=X, charge=0): a raw structure cannot carry an atom of no element inside a polymer - load an "
                   "annotated CIF with input_as_annotated_cif: true");
          }
        }
      }
      if (!tmpl) {
        if (!res) continue;
        for (const size_t ri : res->atomIdx) {
          const Row& a = rows[ri];
          emit(a.atom, a.element, a.xyz, true, a.occupancy, a.b, unsetValue(a.charge) ? S_ZERO : a.charge);
        }
        continue;
      }
      const size_t nT = tmpl->atoms.size();
      slotRow.assign(nT, nullptr);
      extra.clear();
      if (res) {
        for (const size_t ri : res->atomIdx) {
          const Row& a = rows[ri];
          static const string S_SD = "SD";
          const string& name = (isMse && a.atom == "SE") ? S_SD : a.atom;
          int idx = -1;
          auto itN = tmpl->byName.find(name);
          if (itN != tmpl->byName.end()) idx = itN->second;
          else {
            auto itA = tmpl->byAlt.find(name);
            if (itA != tmpl->byAlt.end()) idx = itA->second;
          }
          if (idx >= 0) { if (!slotRow[(size_t)idx]) slotRow[(size_t)idx] = &a; }
          else extra.push_back(&a);
        }
      }
      for (size_t ti = 0; ti < nT; ++ti) {
        const TAtom& t = tmpl->atoms[ti];
        const Row* hit = slotRow[ti];
        if (hit) {
          const string& el = (isMse && hit->atom == "SE") ? S_S : hit->element;
          emit(t.name, el, hit->xyz, true, hit->occupancy, hit->b, tmpl->chargeStr[ti]);
        } else {
          emit(t.name, t.element, nullptr, false, S_ZERO, S_Q, tmpl->chargeStr[ti]);
        }
      }
      for (const Row* a : extra) {
        emit(a->atom, a->element, a->xyz, true, a->occupancy, a->b, unsetValue(a->charge) ? S_ZERO : a->charge);
      }
    }
  }

  // Crystallization aids go, unless covalently joined to something that stays.
  size_t np = outSeqVec.size();
  if (anyAid) {
    auto resKey = [&](size_t idx) {
      const int sq = outSeqVec[idx];
      return cLAsym[idx] + '\x00' + std::to_string(!outIsPoly[idx] ? (int)strtol(cASeq[idx].c_str(), nullptr, 10) : sq);
    };
    std::map<string, string> parentOf;
    std::function<string(string)> find = [&](string x) { while (parentOf[x] != x) x = parentOf[x]; return x; };
    for (size_t idx = 0; idx < np; ++idx) { const string rk = resKey(idx); parentOf[rk] = rk; }
    if (const vector<string>* types = col(block, "struct_conn", "conn_type_id")) {
      for (size_t k = 0; k < types->size(); ++k) {
        if (lowerOf((*types)[k]) != "covale") continue;
        auto key = [&](int p) {
          const string pre = "ptnr" + std::to_string(p);
          string s = cell(col(block, "struct_conn", pre + "_label_seq_id"), k);
          if (s == ".") s = cell(col(block, "struct_conn", pre + "_auth_seq_id"), k);
          return cell(col(block, "struct_conn", pre + "_label_asym_id"), k) + '\x00' +
                 std::to_string((int)strtol(s.c_str(), nullptr, 10));
        };
        const string a = key(1), c = key(2);
        if (parentOf.count(a) && parentOf.count(c)) parentOf[find(a)] = find(c);
      }
    }
    std::set<string> keepRoot;
    for (size_t idx = 0; idx < np; ++idx) if (!aids.count(cLComp[idx])) keepRoot.insert(find(resKey(idx)));
    vector<uint8_t> keepRow(np, 0);
    size_t keptCount = 0;
    for (size_t idx = 0; idx < np; ++idx) {
      if (!aids.count(cLComp[idx]) || keepRoot.count(find(resKey(idx)))) { keepRow[idx] = 1; ++keptCount; }
    }
    if (keptCount < np) {
      for (auto& [colName, vec] : as) {
        if (colName == "id") continue;
        size_t w = 0;
        for (size_t idx = 0; idx < np; ++idx) {
          if (keepRow[idx]) { if (w != idx) vec[w] = std::move(vec[idx]); ++w; }
        }
        vec.resize(w);
      }
      np = keptCount;
    }
  }

  cId.resize(np);
  for (size_t k = 0; k < np; ++k) {
    auto [ip, iec] = std::to_chars(numBuf, numBuf + sizeof numBuf, k + 1);
    (void)iec;
    cId[k].assign(numBuf, (size_t)(ip - numBuf));
  }
  if (np == 0) as.clear();
  cif::Block result;
  for (const auto& [k, v] : block) if (k != "atom_site") result.emplace(k, v);
  result["atom_site"] = std::move(as);
  return result;
}

/**
 * `ccdBlocksForRawStructure` (ccd.js): every dictionary entry preparing this structure needs - each
 * component outside the generated templates that is not water - from a local CCD when one is
 * given (`--ccd=`), else from RCSB through the shared cache (cpp/featurise/ccd.h). A component
 * that cannot be had is a refusal, never a structure prepared without it.
 */
inline vector<cif::Block> ccdBlocksForRawBlock(const cif::Block& b, const string& ccdFile) {
  // Check structures before fetching components. A bare list of component IDs is also
  // accepted here for dictionary lookup and has no atom rows to prepare.
  if (col(b, "atom_site", "label_atom_id") || col(b, "atom_site", "auth_atom_id"))
    cif::requireCoordinates(b);
  const vector<string>* names = col(b, "atom_site", "label_comp_id");
  if (!names) names = col(b, "atom_site", "auth_comp_id");
  std::set<string> ids;
  for (size_t i = 0; names && i < names->size(); ++i) {
    const string& n = (*names)[i];
    if (n.empty() || tables::CCD_TEMPLATES.count(n)) continue;
    if (std::find(tables::WATER_LIKE_CCDS.begin(), tables::WATER_LIKE_CCDS.end(), n) != tables::WATER_LIKE_CCDS.end()) continue;
    bool ok = n.size() <= 5;
    for (const char c : n) ok = ok && isalnum((unsigned char)c);
    if (ok) ids.insert(n);
  }
  vector<cif::Block> blocks;
  vector<string> failed;
  for (const string& id : ids) {
    try {
      cif::Block entry = cif::parseBlock(ccdFile.empty() ? lf::ccdText(id) : lf::ccdFileText(ccdFile, id));
      if (!entry.count("chem_comp_atom")) throw std::runtime_error("no _chem_comp_atom");
      blocks.push_back(std::move(entry));
    } catch (const std::exception&) {
      failed.push_back(id);
    }
  }
  if (!failed.empty()) {
    string list;
    for (const string& f : failed) list += (list.empty() ? "" : ", ") + f;
    refuse(string("could not fetch the Chemical Component Dictionary entr") + (failed.size() == 1 ? "y" : "ies") +
           " for " + list + " from RCSB, which preparing this structure needs");
  }
  return blocks;
}

inline vector<cif::Block> ccdBlocksForRawStructure(const string& text, const string& ccdFile) {
  return ccdBlocksForRawBlock(bcif::parseStructure(text), ccdFile);
}

}  // namespace fresh
}  // namespace rfd4p
