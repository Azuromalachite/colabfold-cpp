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

inline uint8_t polyKindOfType(const string& type) {
  if (type.find("PEPTIDE") != string::npos) return 1;
  if (type.find("DNA") != string::npos || type.find("RNA") != string::npos) return 2;
  return 0;
}

inline const std::unordered_set<std::string_view>& crystAidSet() {
  static const std::unordered_set<std::string_view> s(
      tables::CRYSTALLIZATION_AIDS.begin(), tables::CRYSTALLIZATION_AIDS.end());
  return s;
}

/** A component's template: the generated standard set, else a fetched or the file's `_chem_comp_atom`. */
struct Lookup {
  struct FastTemplate {
    string type;
    vector<TAtom> atoms;
    vector<string> chargeStr;
    std::unordered_map<string, int> byName;
    std::unordered_map<string, int> byAlt;
    uint8_t polyKind = 0;
    bool isAid = false;
  };
  static const std::unordered_map<string, FastTemplate>& stdTemplates() {
    static const auto tbl = [] {
      const auto& aids = crystAidSet();
      std::unordered_map<string, FastTemplate> m;
      m.reserve(tables::CCD_TEMPLATES.size() * 2);
      for (const auto& [code, st] : tables::CCD_TEMPLATES) {
        FastTemplate ft;
        ft.type = st.type;
        ft.polyKind = polyKindOfType(ft.type);
        ft.isAid = aids.count(code) > 0;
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
    const auto& stdTbl = stdTemplates();
    const auto& aids = crystAidSet();
    std::unordered_set<const FastTemplate*> addedThisCall;
    string prevId;
    bool havePrev = false, prevSkip = false;
    FastTemplate* prevTmpl = nullptr;
    for (size_t r = 0; r < ids->size(); ++r) {
      const string& id = (*ids)[r];
      FastTemplate* tp = nullptr;
      if (havePrev && id == prevId) {
        if (prevSkip) continue;
        tp = prevTmpl;
      } else {
        prevId = id;
        havePrev = true;
        if (stdTbl.count(id)) { prevSkip = true; prevTmpl = nullptr; continue; }
        auto [it, inserted] = fromCat.try_emplace(id);
        if (inserted) {
          it->second.isAid = aids.count(id) > 0;
          addedThisCall.insert(&it->second);
        } else if (!addedThisCall.count(&it->second)) {
          prevSkip = true;
          prevTmpl = nullptr;
          continue;
        }
        prevSkip = false;
        prevTmpl = &it->second;
        tp = prevTmpl;
      }
      const string element = upperOf(cell(typeSym, r));
      FastTemplate& t = *tp;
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
  uint8_t polyKindOfFast(const string& code) const {
    const FastTemplate* ft = findFast(code);
    if (!ft) return 0;
    if (!ft->type.empty()) return ft->polyKind;
    auto ty = types.find(code);
    return ty != types.end() ? polyKindOfType(ty->second) : 0;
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
  bool anyMissing = false;
  for (size_t i = 0; i < n; ++i) {
    const string& a = (*asym)[i];
    if (!curE || a != prevAsym) {
      prevAsym = a;
      curE = &byAsym[a];
    }
    const string& s = atRef(seq, i);
    if (s.size() == 1 && (s[0] == '.' || s[0] == '?')) { curE->missing = true; anyMissing = true; }
    else curE->present = true;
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
  if (!anyMissing || !ent) return;
  std::unordered_map<string, string> types;
  const vector<string>* ids = col(b, "entity", "id");
  const vector<string>* etypes = col(b, "entity", "type");
  for (size_t r = 0; ids && r < ids->size(); ++r) {
    string t = lowerOf(cell(etypes, r));
    while (!t.empty() && isspace((unsigned char)t.back())) t.pop_back();
    while (!t.empty() && isspace((unsigned char)t.front())) t.erase(t.begin());
    types[(*ids)[r]] = std::move(t);
  }
  if (types.empty()) return;
  string prevEnt;
  bool havePrevEnt = false, prevIsPoly = false;
  for (size_t i = 0; i < n; ++i) {
    const string& s = atRef(seq, i);
    if (s.size() == 1 && (s[0] == '.' || s[0] == '?')) {
      const string& ev = atRef(ent, i);
      if (!havePrevEnt || ev != prevEnt) {
        prevEnt = ev;
        havePrevEnt = true;
        auto it = types.find(ev);
        prevIsPoly = (it != types.end() && it->second == "polymer");
      }
      if (prevIsPoly) {
        refuse("CIF polymer label_asym_id '" + (*asym)[i] + "' has missing label_seq_id values. Every polymer member, "
               "including noncanonical monomers, must have a sequence ID.");
      }
    }
  }
}

/** `select_altlocs_clash_aware(seed=0)` (fresh.js `selectAltlocsClashAware`). */
inline vector<Row> selectAltlocsClashAware(const vector<Row>& rows, const cif::Block& b, const Lookup& lookup) {
  auto isDefault = [](const string& a) { return a.empty() || (a.size() == 1 && (a[0] == '.' || a[0] == '?' || a[0] == ' ')); };
  vector<char> isAlt(rows.size());
  bool any = false;
  for (size_t i = 0; i < rows.size(); ++i) { isAlt[i] = !isDefault(rows[i].alt); any = any || isAlt[i]; }
  if (!any) return rows;

  struct ChainSeqKey {
    std::string_view chain;
    int seq;
    bool operator==(const ChainSeqKey& o) const noexcept { return seq == o.seq && chain == o.chain; }
  };
  struct ChainSeqHash {
    size_t operator()(const ChainSeqKey& k) const noexcept {
      uint64_t h = (uint64_t)std::hash<std::string_view>{}(k.chain);
      h ^= (uint64_t)(uint32_t)k.seq * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return (size_t)h;
    }
  };
  struct IntPairKey {
    size_t a, c;
    bool operator==(const IntPairKey& o) const noexcept { return a == o.a && c == o.c; }
  };
  struct IntPairHash {
    size_t operator()(const IntPairKey& k) const noexcept {
      uint64_t x = (uint64_t)k.a * 0x9e3779b97f4a7c15ULL;
      uint64_t y = (uint64_t)k.c * 0xbf58476d1ce4e5b9ULL;
      x ^= (y + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2));
      return (size_t)x;
    }
  };
  struct CellKey {
    int64_t x, y, z;
    bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const noexcept {
      uint64_t h = (uint64_t)k.x * 73856093ULL;
      h ^= (uint64_t)k.y * 19349663ULL;
      h ^= (uint64_t)k.z * 83492791ULL;
      h ^= h >> 33;
      h *= 0xff51afd7ed558ccdULL;
      h ^= h >> 33;
      return (size_t)h;
    }
  };

  struct Group { string chain; int seq; vector<string> letterOrder; std::map<string, vector<size_t>> letters; };
  vector<Group> residues;
  std::unordered_map<ChainSeqKey, size_t, ChainSeqHash> index;
  std::string_view prevChain;
  int prevSeq = 0;
  size_t prevG = 0;
  bool havePrevG = false;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!isAlt[i]) continue;
    const std::string_view ch(rows[i].chain);
    const int sq = rows[i].seq;
    size_t gIdx;
    if (havePrevG && sq == prevSeq && ch == prevChain) {
      gIdx = prevG;
    } else {
      auto [it, inserted] = index.try_emplace(ChainSeqKey{ch, sq}, residues.size());
      if (inserted) residues.push_back({rows[i].chain, sq, {}, {}});
      gIdx = it->second;
      prevChain = ch;
      prevSeq = sq;
      prevG = gIdx;
      havePrevG = true;
    }
    Group& g = residues[gIdx];
    auto [lit, lIns] = g.letters.try_emplace(rows[i].alt);
    if (lIns) g.letterOrder.push_back(rows[i].alt);
    lit->second.push_back(i);
  }
  std::unordered_set<string> scBonds;
  if (const vector<string>* a1 = col(b, "struct_conn", "ptnr1_label_asym_id")) {
    const vector<string>* s1L = col(b, "struct_conn", "ptnr1_label_seq_id");
    const vector<string>* s1A = col(b, "struct_conn", "ptnr1_auth_seq_id");
    const vector<string>* at1 = col(b, "struct_conn", "ptnr1_label_atom_id");
    const vector<string>* a2 = col(b, "struct_conn", "ptnr2_label_asym_id");
    const vector<string>* s2L = col(b, "struct_conn", "ptnr2_label_seq_id");
    const vector<string>* s2A = col(b, "struct_conn", "ptnr2_auth_seq_id");
    const vector<string>* at2 = col(b, "struct_conn", "ptnr2_label_atom_id");
    scBonds.reserve(a1->size() * 2 + 4);
    auto side = [](const vector<string>* asym, const vector<string>* lseq, const vector<string>* aseq,
                   const vector<string>* atom, size_t k) {
      string s = cell(lseq, k);
      if (s == "." && aseq) s = cell(aseq, k);
      string out = cell(asym, k);
      out.push_back('\x00');
      out.append(s);
      out.push_back('\x00');
      out.append(cell(atom, k));
      return out;
    };
    for (size_t k = 0; k < a1->size(); ++k) {
      const string p1 = side(a1, s1L, s1A, at1, k);
      const string p2 = side(a2, s2L, s2A, at2, k);
      string k1 = p1; k1.push_back('\x01'); k1.append(p2);
      string k2 = p2; k2.push_back('\x01'); k2.append(p1);
      scBonds.insert(std::move(k1));
      scBonds.insert(std::move(k2));
    }
  }
  const size_t nG = residues.size();
  vector<size_t> resOptOffset(nG + 1, 0);
  for (size_t g = 0; g < nG; ++g) resOptOffset[g + 1] = resOptOffset[g] + residues[g].letterOrder.size();
  const size_t totalOpts = resOptOffset[nG];
  vector<size_t> optGroup(totalOpts);
  vector<const string*> optLetter(totalOpts);
  vector<const vector<size_t>*> optAtoms(totalOpts);
  for (size_t g = 0; g < nG; ++g) {
    const Group& gr = residues[g];
    const size_t off = resOptOffset[g];
    for (size_t li = 0; li < gr.letterOrder.size(); ++li) {
      const size_t opt = off + li;
      const string& l = gr.letterOrder[li];
      optGroup[opt] = g;
      optLetter[opt] = &l;
      optAtoms[opt] = &gr.letters.at(l);
    }
  }
  string scKeyBuf;
  char numBuf[32];
  auto bonded = [&](size_t i, uint8_t pkA, size_t j, uint8_t pkB) {
    const Row& a = rows[i];
    const Row& c = rows[j];
    auto polyOut = [](uint8_t pk) -> std::string_view {
      return pk == 1 ? std::string_view("C") : (pk == 2 ? std::string_view("O3'") : std::string_view{});
    };
    auto polyIn = [](uint8_t pk) -> std::string_view {
      return pk == 1 ? std::string_view("N") : (pk == 2 ? std::string_view("P") : std::string_view{});
    };
    const std::string_view outA = polyOut(pkA), inA = polyIn(pkA);
    const std::string_view outB = polyOut(pkB), inB = polyIn(pkB);
    if ((!outA.empty() && a.atom == outA && c.atom == inB) || (!outB.empty() && c.atom == outB && a.atom == inA)) return true;
    if (scBonds.empty()) return false;
    auto appendKey = [&](const Row& r) {
      scKeyBuf.append(r.chain);
      scKeyBuf.push_back('\x00');
      auto [p, ec] = std::to_chars(numBuf, numBuf + sizeof numBuf, r.seq);
      (void)ec;
      scKeyBuf.append(numBuf, (size_t)(p - numBuf));
      scKeyBuf.push_back('\x00');
      scKeyBuf.append(r.atom);
    };
    scKeyBuf.clear();
    appendKey(a);
    scKeyBuf.push_back('\x01');
    appendKey(c);
    return scBonds.count(scKeyBuf) > 0;
  };
  struct Item { size_t i, g, opt; uint8_t polyKind; };
  vector<Item> valid;
  valid.reserve(rows.size());
  string prevComp;
  uint8_t prevPolyKind = 0;
  bool havePrevComp = false;
  for (size_t g = 0; g < nG; ++g) {
    const size_t off = resOptOffset[g];
    const size_t nL = residues[g].letterOrder.size();
    for (size_t li = 0; li < nL; ++li) {
      const size_t opt = off + li;
      for (size_t ri : *optAtoms[opt]) {
        const Row& r = rows[ri];
        if (std::isfinite(r.xyz[0]) && std::isfinite(r.xyz[1]) && std::isfinite(r.xyz[2])) {
          if (!havePrevComp || r.comp != prevComp) {
            prevComp = r.comp;
            prevPolyKind = lookup.polyKindOfFast(r.comp);
            havePrevComp = true;
          }
          valid.push_back({ri, g, opt, prevPolyKind});
        }
      }
    }
  }
  auto cellOf = [](const double* c) {
    CellKey out{0, 0, 0};
    int64_t* dst[3] = {&out.x, &out.y, &out.z};
    for (int k = 0; k < 3; ++k) {
      const double q = std::floor(c[k] / 5.0);
      // Keep +/-1 neighbour lookups inside signed int64 range.
      if (!std::isfinite(q) || q < (double)(INT64_MIN / 2) || q > (double)(INT64_MAX / 2))
        refuse("Coordinates out of range for altloc clash grid");
      *dst[k] = (int64_t)q;
    }
    return out;
  };
  vector<CellKey> validCells(valid.size());
  std::unordered_map<CellKey, vector<size_t>, CellHash> grid;
  grid.reserve(valid.size() + 16);
  for (size_t k = 0; k < valid.size(); ++k) {
    validCells[k] = cellOf(rows[valid[k].i].xyz);
    grid[validCells[k]].push_back(k);
  }
  struct Clash { size_t oi, oj, gi, gj; };
  vector<Clash> clashList;
  std::unordered_set<IntPairKey, IntPairHash> seenClash, prefSeen;
  vector<std::pair<size_t, size_t>> prefs;
  for (size_t k = 0; k < valid.size(); ++k) {
    const Item& v = valid[k];
    const double* c = rows[v.i].xyz;
    const CellKey base = validCells[k];
    for (int64_t dx = -1; dx <= 1; ++dx) for (int64_t dy = -1; dy <= 1; ++dy) for (int64_t dz = -1; dz <= 1; ++dz) {
      auto it = grid.find({base.x + dx, base.y + dy, base.z + dz});
      if (it == grid.end()) continue;
      for (size_t m : it->second) {
        if (m <= k) continue;
        const Item& w = valid[m];
        if (w.g == v.g) continue;
        const double* d2 = rows[w.i].xyz;
        const double dx0 = c[0] - d2[0];
        if (std::abs(dx0) > 5.0) continue;
        const double dy0 = c[1] - d2[1];
        if (std::abs(dy0) > 5.0) continue;
        const double dz0 = c[2] - d2[2];
        if (std::abs(dz0) > 5.0) continue;
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 > 26.0) continue;
        const double d = lf::jsmath::hypot(dx0, dy0, dz0);
        if (d <= 1.5 && !bonded(v.i, v.polyKind, w.i, w.polyKind)) {
          const size_t lo = v.opt < w.opt ? v.opt : w.opt;
          const size_t hi = v.opt < w.opt ? w.opt : v.opt;
          if (seenClash.insert({lo, hi}).second) clashList.push_back({v.opt, w.opt, v.g, w.g});
        }
        if (d <= 5) {
          const Group& gv = residues[v.g];
          const Group& gw = residues[w.g];
          const bool less = gv.chain < gw.chain || (gv.chain == gw.chain && gv.seq < gw.seq);
          const size_t a = less ? v.g : w.g, c2 = less ? w.g : v.g;
          if (prefSeen.insert({a, c2}).second) prefs.push_back({a, c2});
        }
      }
    }
  }
  vector<vector<size_t>> clashAdj(totalOpts);
  for (const Clash& c : clashList) {
    const size_t lo = c.gi < c.gj ? c.gi : c.gj;
    const size_t hi = c.gi < c.gj ? c.gj : c.gi;
    if (prefSeen.count({lo, hi})) continue;
    clashAdj[c.oi].push_back(c.oj);
    clashAdj[c.oj].push_back(c.oi);
  }
  PyRandom rng(0);
  vector<vector<size_t>> options(nG);
  for (size_t g = 0; g < nG; ++g) {
    const size_t off = resOptOffset[g];
    const size_t nL = residues[g].letterOrder.size();
    options[g].resize(nL);
    for (size_t li = 0; li < nL; ++li) options[g][li] = off + li;
    rng.shuffle(options[g]);
  }
  vector<size_t> parent(nG);
  for (size_t g = 0; g < nG; ++g) parent[g] = g;
  auto find = [&](size_t x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (auto [a, c2] : prefs) parent[find(a)] = find(c2);
  vector<size_t> rootOrder;
  vector<vector<size_t>> groupMap(nG);
  vector<uint8_t> hasGroup(nG, 0);
  for (size_t g = 0; g < nG; ++g) {
    const size_t r = find(g);
    if (!hasGroup[r]) { hasGroup[r] = 1; rootOrder.push_back(r); }
    groupMap[r].push_back(g);
  }
  vector<vector<size_t>> unions;
  unions.reserve(rootOrder.size());
  for (size_t r : rootOrder) unions.push_back(std::move(groupMap[r]));
  rng.shuffle(unions);
  vector<int64_t> assignedOpt(nG, -1);
  auto countClashes = [&](size_t opt) {
    int n = 0;
    for (size_t other : clashAdj[opt]) {
      if (assignedOpt[optGroup[other]] == (int64_t)other) ++n;
    }
    return n;
  };
  auto findOptForLetter = [&](size_t g, const string& l) -> int64_t {
    for (size_t opt : options[g]) if (*optLetter[opt] == l) return (int64_t)opt;
    return -1;
  };
  for (auto& group : unions) {
    rng.shuffle(group);
    if (group.size() == 1) {
      const size_t g = group[0];
      size_t best = options[g][0];
      int bestScore = countClashes(best);
      for (size_t q = 1; q < options[g].size(); ++q) {
        const int s = countClashes(options[g][q]);
        if (s < bestScore) { best = options[g][q]; bestScore = s; }
      }
      assignedOpt[g] = (int64_t)best;
    } else {
      std::set<string> all;
      for (size_t g : group) for (size_t opt : options[g]) all.insert(*optLetter[opt]);
      vector<string> candidates(all.begin(), all.end());
      rng.shuffle(candidates);
      auto score = [&](const string& l) {
        int supporters = 0, total = 0;
        for (size_t g : group) {
          const int64_t opt = findOptForLetter(g, l);
          if (opt >= 0) { ++supporters; total += countClashes((size_t)opt); }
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
        const int64_t opt = findOptForLetter(g, best);
        if (opt >= 0) assignedOpt[g] = opt;
      }
    }
  }
  int unresolved = 0;
  for (size_t g = 0; g < nG; ++g) if (assignedOpt[g] >= 0) unresolved += countClashes((size_t)assignedOpt[g]);
  if (unresolved > 0) {
    refuse("No fully clash-free altloc assignment found for " + std::to_string(nG) + " residues. " +
           std::to_string(unresolved / 2) + " unresolved clashes remain.");
  }
  vector<char> keep(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) keep[i] = !isAlt[i];
  for (size_t g = 0; g < nG; ++g) {
    if (assignedOpt[g] >= 0) for (size_t i : *optAtoms[(size_t)assignedOpt[g]]) keep[i] = 1;
  }
  vector<Row> out;
  out.reserve(rows.size());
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
  if (colAlt) {
    bool anyAlt = false;
    for (size_t i = 0; i < rows.size(); ++i) {
      const string& a = rows[i].alt;
      if (!a.empty() && !(a.size() == 1 && (a[0] == '.' || a[0] == '?' || a[0] == ' '))) { anyAlt = true; break; }
    }
    if (anyAlt) rows = selectAltlocsClashAware(rows, block, lookup);
  }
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

  const auto& aids = crystAidSet();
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
    struct AidResKey {
      std::string_view asym;
      int seq;
      bool operator==(const AidResKey& o) const noexcept { return seq == o.seq && asym == o.asym; }
    };
    struct AidResHash {
      size_t operator()(const AidResKey& k) const noexcept {
        uint64_t h = (uint64_t)std::hash<std::string_view>{}(k.asym);
        h ^= (uint64_t)(uint32_t)k.seq * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return (size_t)h;
      }
    };
    std::unordered_map<AidResKey, int, AidResHash> resIdMap;
    resIdMap.reserve(np / 8 + 16);
    vector<int> rowResId(np);
    vector<uint8_t> rowIsAid(np);
    int nRes = 0;
    std::string_view prevAsym, prevRawAuth, prevComp;
    int prevSeq = 0, prevId = 0;
    uint8_t prevPoly = 0, prevAid = 0;
    bool havePrev = false;
    for (size_t idx = 0; idx < np; ++idx) {
      const std::string_view asym(cLAsym[idx]);
      const uint8_t poly = outIsPoly[idx];
      int id;
      if (havePrev && poly == prevPoly && asym == prevAsym &&
          (poly ? outSeqVec[idx] == prevSeq : std::string_view(cASeq[idx]) == prevRawAuth)) {
        id = prevId;
      } else {
        const int sq = poly ? outSeqVec[idx] : (int)strtol(cASeq[idx].c_str(), nullptr, 10);
        auto [it, ins] = resIdMap.try_emplace(AidResKey{asym, sq}, nRes);
        if (ins) ++nRes;
        id = it->second;
        prevAsym = asym;
        prevPoly = poly;
        prevSeq = sq;
        prevRawAuth = poly ? std::string_view{} : std::string_view(cASeq[idx]);
        prevId = id;
        havePrev = true;
      }
      rowResId[idx] = id;
      const std::string_view comp(cLComp[idx]);
      if (idx == 0 || comp != prevComp) {
        prevComp = comp;
        prevAid = (uint8_t)(aids.count(comp) > 0);
      }
      rowIsAid[idx] = prevAid;
    }
    vector<int> parent(nRes);
    for (int i = 0; i < nRes; ++i) parent[i] = i;
    auto findInt = [&](int x) {
      while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    if (const vector<string>* types = col(block, "struct_conn", "conn_type_id")) {
      const vector<string>* p1Asym = col(block, "struct_conn", "ptnr1_label_asym_id");
      const vector<string>* p1LSeq = col(block, "struct_conn", "ptnr1_label_seq_id");
      const vector<string>* p1ASeq = col(block, "struct_conn", "ptnr1_auth_seq_id");
      const vector<string>* p2Asym = col(block, "struct_conn", "ptnr2_label_asym_id");
      const vector<string>* p2LSeq = col(block, "struct_conn", "ptnr2_label_seq_id");
      const vector<string>* p2ASeq = col(block, "struct_conn", "ptnr2_auth_seq_id");
      static const string EMPTY_SC;
      auto scAt = [](const vector<string>* v, size_t k) -> const string& {
        return v && k < v->size() ? (*v)[k] : EMPTY_SC;
      };
      auto eqCovale = [](const string& s) {
        if (s.size() != 6) return false;
        static constexpr char pat[7] = "covale";
        for (size_t i = 0; i < 6; ++i) if ((char)tolower((unsigned char)s[i]) != pat[i]) return false;
        return true;
      };
      for (size_t k = 0; k < types->size(); ++k) {
        if (!eqCovale((*types)[k])) continue;
        const string& s1 = scAt(p1LSeq, k);
        const string& sq1 = (s1 == ".") ? scAt(p1ASeq, k) : s1;
        const string& s2 = scAt(p2LSeq, k);
        const string& sq2 = (s2 == ".") ? scAt(p2ASeq, k) : s2;
        auto it1 = resIdMap.find({scAt(p1Asym, k), (int)strtol(sq1.c_str(), nullptr, 10)});
        auto it2 = resIdMap.find({scAt(p2Asym, k), (int)strtol(sq2.c_str(), nullptr, 10)});
        if (it1 != resIdMap.end() && it2 != resIdMap.end()) {
          parent[findInt(it1->second)] = findInt(it2->second);
        }
      }
    }
    vector<uint8_t> keepRoot(nRes, 0);
    for (size_t idx = 0; idx < np; ++idx) if (!rowIsAid[idx]) keepRoot[findInt(rowResId[idx])] = 1;
    vector<uint8_t> keepRow(np, 0);
    size_t keptCount = 0;
    for (size_t idx = 0; idx < np; ++idx) {
      if (!rowIsAid[idx] || keepRoot[findInt(rowResId[idx])]) { keepRow[idx] = 1; ++keptCount; }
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
