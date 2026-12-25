// mmCIF, read natively: the tokeniser, the block reader and the `_atom_site` loop.
//
// Ported from `shared/rfd4p/pipeline/cif.js`'s `tokenizeCif`, `parseCifBlock` and the
// `_atom_site` half of `parseCifToAtomArray`. This is the FIRST half of the structure path - what
// comes straight out of the file. The second half is the chemistry the reference derives from it
// (`is_polymer`, `chem_comp_type`, `atomic_number`, the leaving-atom flags, the id and entity
// annotations and the bonds, which need the CCD tables), and it is not here yet.
//
// 🔴 ITS BAR IS THE REFERENCE'S OWN COLUMNS, FIELD BY FIELD - `gate.py`'s `cif` arm dumps what
// `parseCifToAtomArray` produces and compares every column this reads. A reader that is merely
// plausible is the worst kind: a mis-parsed occupancy or a dropped annotation reaches the model as
// a number rather than as an error.
#pragma once
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "tables.inc"
#include "links.h"
#include "../../featurise/jsnum.h"

namespace rfd4p {
namespace cif {

using std::string;
using std::vector;

struct Token {
  string value;
  bool quoted = false;
};

inline string asciiLower(string s) {
  for (char& c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
  return s;
}

/**
 * mmCIF's lexical rules, which are not a shell's:
 *   - a `;` in COLUMN ZERO opens a multi-line value, closed by the next `;` in column zero;
 *   - a quote closes only when the character after it is whitespace, so `O5'` is one token and
 *     `'a b'` is another - this is why a naive split on quotes mangles nucleic atom names;
 *   - `#` starts a comment, but only outside a quoted value.
 */
inline vector<Token> tokenize(const string& text, bool strict = false) {
  vector<Token> out;
  const size_t n = text.size();
  out.reserve(n / 8 + 16);
  const char* d = text.data();
  size_t i = 0;
  bool atLineStart = true;
  auto eqCI = [](const char* p, const char* target, size_t len) {
    for (size_t k = 0; k < len; ++k) {
      char c = p[k];
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
      if (c != target[k]) return false;
    }
    return true;
  };
  while (i < n) {
    if (atLineStart && d[i] == ';') {
      size_t end = i + 1;
      bool closed = false;
      while (end < n) {
        if ((d[end] == '\n' || d[end] == '\r') && end + 1 < n) {
          size_t next = end + 1;
          if (d[end] == '\r' && next < n && d[next] == '\n') ++next;
          if (next < n && d[next] == ';') {
            out.push_back({string(d + i + 1, end - i - 1), true});
            i = next + 1;
            atLineStart = false;
            closed = true;
            break;
          }
        }
        ++end;
      }
      if (!closed) {
        if (strict) throw std::runtime_error("Unterminated CIF multiline value");
        break;
      }
      continue;
    }
    const char ch = d[i];
    if (ch == '\n' || ch == '\r') { atLineStart = true; ++i; continue; }
    if (ch == ' ' || ch == '\t') { ++i; continue; }
    atLineStart = false;
    if (ch == '#') {
      while (i < n && d[i] != '\n' && d[i] != '\r') ++i;
      continue;
    }
    if (ch == '\'' || ch == '"') {
      const char quote = ch;
      size_t j = i + 1;
      while (j < n) {
        if (d[j] == quote) {
          const char next = j + 1 < n ? d[j + 1] : ' ';
          if (next == ' ' || next == '\t' || next == '\n' || next == '\r') break;
        }
        ++j;
      }
      if (strict && j == n) throw std::runtime_error("Unterminated CIF quoted value");
      out.push_back({string(d + i + 1, j - i - 1), true});
      i = j + 1;
      continue;
    }
    size_t j = i;
    while (j < n) {
      const char c = d[j];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '#') break;
      ++j;
    }
    // Only unquoted control words are reserved. Keep block/frame identifiers and values intact.
    const size_t wlen = j - i;
    string word(d + i, wlen);
    if (wlen >= 5 && word[4] == '_') {
      if (eqCI(word.data(), "data_", 5)) std::memcpy(word.data(), "data_", 5);
      else if (eqCI(word.data(), "save_", 5)) std::memcpy(word.data(), "save_", 5);
      else if (wlen == 5 && eqCI(word.data(), "loop_", 5)) std::memcpy(word.data(), "loop_", 5);
      else if (wlen == 5 && eqCI(word.data(), "stop_", 5)) std::memcpy(word.data(), "stop_", 5);
    } else if (wlen == 7 && eqCI(word.data(), "global_", 7)) {
      std::memcpy(word.data(), "global_", 7);
    }
    out.push_back({std::move(word), false});
    i = j;
  }
  return out;
}

/** `block[category][column]` -> the column's values, a single-valued item being a column of one. */
using Block = std::map<string, std::map<string, vector<string>>>;

// Fold at the text boundary. Keep the existing spelling of keys shared with BinaryCIF,
// the raw structure builder, the CCD reader and the case-sensitive annotation registry.
inline string dataName(const string& name) {
  static const auto canonical = [] {
    std::map<string, string> keys;
    auto add = [&](const string& key) { keys[asciiLower(key)] = key; };
    for (const char* key : {"group_PDB", "pdbx_PDB_model_num", "pdbx_PDB_ins_code", "B_iso_or_equiv",
                            "Cartn_x", "Cartn_y", "Cartn_z", "database_PDB_rev",
                            "model_Cartn_x", "model_Cartn_y", "model_Cartn_z",
                            "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"})
      add(key);
    for (const auto& entry : tables::ANNOTATIONS_1BODY) add(entry.first);
    for (const char* residue : tables::STANDARD_POLYMER_RESIDUES) {
      add(string("condition_sequence-probability-") + residue + "_1_residue");
      add(string("mask_sequence-probability-") + residue + "_1_residue");
    }
    return keys;
  }();
  const string lower = asciiLower(name);
  const auto it = canonical.find(lower);
  return it == canonical.end() ? lower : it->second;
}

inline Block parseBlockFromTokens(vector<Token> tokens) {
  // Validate the original tokens before moving strings out, even if an incomplete loop consumed a header as a value.
  bool seenData = false;
  for (const Token& t : tokens) {
    if (t.quoted || t.value.size() < 5 || t.value[4] != '_' || t.value.compare(0, 5, "data_") != 0) continue;
    if (seenData) links::refuse("multiple data_ blocks: split the mmCIF before reading a single structure");
    seenData = true;
  }
  Block block;
  const size_t n = tokens.size();
  size_t i = 0;
  std::set<std::pair<string, string>> fields;
  auto split = [&](const string& name, string& cat, string& col) {
    const size_t dot = name.find('.');
    cat = dataName(name.substr(1, dot == string::npos ? string::npos : dot - 1));
    col = dot == string::npos ? "" : name.substr(dot + 1);
    // The standalone input adapter uses the chain ID itself as a key here.
    if (cat != "msa_paths_by_chain_id") col = dataName(col);
    if (!fields.emplace(cat, asciiLower(col)).second) throw std::runtime_error("Duplicate CIF field " + name);
  };
  auto boundary = [](const string& word) {
    return word.rfind("data_", 0) == 0 || word.rfind("save_", 0) == 0 || word == "global_";
  };
  vector<vector<string>*> colPtrs;
  while (i < n) {
    const Token& tok = tokens[i];
    if (!tok.quoted && boundary(tok.value)) { fields.clear(); ++i; continue; }
    if (!tok.quoted && tok.value == "loop_") {
      ++i;
      colPtrs.clear();
      while (i < n && !tokens[i].quoted && !tokens[i].value.empty() && tokens[i].value[0] == '_') {
        string cat, col;
        split(tokens[i].value, cat, col);
        colPtrs.push_back(&block[cat][col]);
        ++i;
      }
      const size_t ncols = colPtrs.size();
      if (!ncols) continue;
      // Count loop values once so column vectors can reserve exact capacity.
      size_t end = i;
      while (end < n) {
        const Token& t = tokens[end];
        if (!t.quoted && (t.value == "loop_" || t.value == "stop_" || boundary(t.value) ||
                          (!t.value.empty() && t.value[0] == '_'))) {
          break;
        }
        ++end;
      }
      const size_t nrows = (end - i + ncols - 1) / ncols;
      for (auto* vp : colPtrs) vp->reserve(vp->size() + nrows);
      while (i < end) {
        for (size_t c = 0; c < ncols && i < end; ++c, ++i) {
          colPtrs[c]->push_back(std::move(tokens[i].value));
        }
      }
      continue;
    }
    if (!tok.quoted && !tok.value.empty() && tok.value[0] == '_') {
      string cat, col;
      split(tok.value, cat, col);
      auto& dst = block[cat][col];
      dst.clear();
      dst.push_back(i + 1 < n ? std::move(tokens[i + 1].value) : string());
      i += 2;
      continue;
    }
    ++i;
  }
  return block;
}

// Single-pass streaming block parser: zero intermediate vector<Token> and zero per-cell std::map lookups.
inline Block parseBlock(const string& text) {
  Block block;
  const size_t n = text.size();
  const char* data = text.data();
  size_t pos = 0;
  bool atLineStart = true;
  bool seenData = false;

  auto eqCI = [](const char* p, const char* target, size_t len) {
    for (size_t k = 0; k < len; ++k) {
      char c = p[k];
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
      if (c != target[k]) return false;
    }
    return true;
  };

  struct TokView {
    std::string_view sv;
    bool quoted = false;
    bool isData = false, isSave = false, isLoop = false, isStop = false, isGlobalWord = false;
    bool isBoundary() const { return !quoted && (isData || isSave || isGlobalWord); }
    bool isLoopStop() const { return !quoted && (isLoop || isStop || isBoundary() || (!sv.empty() && sv[0] == '_')); }
  };

  auto nextToken = [&](TokView& tv) -> bool {
    tv = TokView{};
    while (pos < n) {
      if (atLineStart && data[pos] == ';') {
        size_t end = pos + 1;
        bool closed = false;
        while (end < n) {
          if ((data[end] == '\n' || data[end] == '\r') && end + 1 < n) {
            size_t next = end + 1;
            if (data[end] == '\r' && next < n && data[next] == '\n') ++next;
            if (next < n && data[next] == ';') {
              tv.sv = std::string_view(data + pos + 1, end - pos - 1);
              tv.quoted = true;
              pos = next + 1;
              atLineStart = false;
              closed = true;
              break;
            }
          }
          ++end;
        }
        if (!closed) { pos = n; return false; }
        return true;
      }
      const char ch = data[pos];
      if (ch == '\n' || ch == '\r') { atLineStart = true; ++pos; continue; }
      if (ch == ' ' || ch == '\t') { ++pos; continue; }
      atLineStart = false;
      if (ch == '#') {
        while (pos < n && data[pos] != '\n' && data[pos] != '\r') ++pos;
        continue;
      }
      if (ch == '\'' || ch == '"') {
        const char quote = ch;
        size_t j = pos + 1;
        while (j < n) {
          if (data[j] == quote) {
            const char next = j + 1 < n ? data[j + 1] : ' ';
            if (next == ' ' || next == '\t' || next == '\n' || next == '\r') break;
          }
          ++j;
        }
        tv.sv = std::string_view(data + pos + 1, j - pos - 1);
        tv.quoted = true;
        pos = j < n ? j + 1 : n;
        return true;
      }
      size_t j = pos;
      while (j < n) {
        const char c = data[j];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '#') break;
        ++j;
      }
      tv.sv = std::string_view(data + pos, j - pos);
      tv.quoted = false;
      pos = j;
      if (tv.sv.size() >= 5 && tv.sv[4] == '_') {
        if (eqCI(tv.sv.data(), "data_", 5)) {
          tv.isData = true;
          if (seenData) links::refuse("multiple data_ blocks: split the mmCIF before reading a single structure");
          seenData = true;
        } else if (eqCI(tv.sv.data(), "save_", 5)) tv.isSave = true;
        else if (tv.sv.size() == 5 && eqCI(tv.sv.data(), "loop_", 5)) tv.isLoop = true;
        else if (tv.sv.size() == 5 && eqCI(tv.sv.data(), "stop_", 5)) tv.isStop = true;
      } else if (tv.sv.size() == 7 && tv.sv[6] == '_' && eqCI(tv.sv.data(), "global_", 7)) {
        tv.isGlobalWord = true;
      }
      return true;
    }
    return false;
  };

  auto normalizeUnquoted = [&](const TokView& tv) -> string {
    string s(tv.sv);
    if (!tv.quoted) {
      if (tv.isData) std::memcpy(s.data(), "data_", 5);
      else if (tv.isSave) std::memcpy(s.data(), "save_", 5);
      else if (tv.isLoop) std::memcpy(s.data(), "loop_", 5);
      else if (tv.isStop) std::memcpy(s.data(), "stop_", 5);
      else if (tv.isGlobalWord) std::memcpy(s.data(), "global_", 7);
    }
    return s;
  };

  std::set<std::pair<string, string>> fields;
  auto split = [&](std::string_view name, string& cat, string& col) {
    const size_t dot = name.find('.');
    cat = dataName(string(name.substr(1, dot == std::string_view::npos ? std::string_view::npos : dot - 1)));
    col = dot == std::string_view::npos ? string() : string(name.substr(dot + 1));
    // The standalone input adapter uses the chain ID itself as a key here.
    if (cat != "msa_paths_by_chain_id") col = dataName(col);
    if (!fields.emplace(cat, asciiLower(col)).second) throw std::runtime_error("Duplicate CIF field " + string(name));
  };

  vector<vector<string>*> colPtrs;
  TokView cur;
  bool hasCur = nextToken(cur);
  while (hasCur) {
    if (cur.isBoundary()) { fields.clear(); hasCur = nextToken(cur); continue; }
    if (!cur.quoted && cur.isLoop) {
      hasCur = nextToken(cur);
      colPtrs.clear();
      while (hasCur && !cur.quoted && !cur.sv.empty() && cur.sv[0] == '_') {
        string cat, col;
        split(cur.sv, cat, col);
        colPtrs.push_back(&block[cat][col]);
        hasCur = nextToken(cur);
      }
      const size_t ncols = colPtrs.size();
      if (!ncols) continue;
      while (hasCur && !cur.isLoopStop()) {
        for (size_t c = 0; c < ncols && hasCur && !cur.isLoopStop(); ++c) {
          colPtrs[c]->emplace_back(cur.sv);
          hasCur = nextToken(cur);
        }
      }
      continue;
    }
    if (!cur.quoted && !cur.sv.empty() && cur.sv[0] == '_') {
      string cat, col;
      split(cur.sv, cat, col);
      auto& dst = block[cat][col];
      dst.clear();
      TokView val;
      if (nextToken(val)) {
        dst.push_back(normalizeUnquoted(val));
        hasCur = nextToken(cur);
      } else {
        dst.emplace_back();
        hasCur = false;
      }
      continue;
    }
    hasCur = nextToken(cur);
  }
  return block;
}

// `.`, `?` and the empty string are mmCIF's "not given", and each kind has its own fallback.
inline bool unset(const string& s) { return s.empty() || s == "." || s == "?"; }
// A wrapped or partially parsed index could silently point at a different atom (often zero).
inline int basepairIndex(std::string_view s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == s.npos) return -1;
  s = s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
  if (s == "." || s == "?" || s == "-1") return -1;
  int index = 0;
  const char* end = s.data() + s.size();
  // from_chars accepts a minus but not a plus. Only skip a plus followed by a digit.
  const bool plus = s.size() > 1 && s[0] == '+' && s[1] >= '0' && s[1] <= '9';
  const auto parsed = std::from_chars(s.data() + plus, end, index);
  if (parsed.ec != std::errc{} || parsed.ptr != end || index < 0)
    throw std::runtime_error("Invalid basepair atom index '" + string(s) + "'");
  return index;
}

inline vector<int> basepairPartners(std::string_view list) {
  vector<int> partners;
  while (!list.empty()) {
    const auto comma = list.find(',');
    const int index = basepairIndex(list.substr(0, comma));
    if (index >= 0) partners.push_back(index);
    if (comma == list.npos) break;
    list.remove_prefix(comma + 1);
  }
  return partners;
}

inline int safeInt(const string& s, int fallback = 0) {
  if (unset(s)) return fallback;
  long v = 0;
  const char* p = s.data();
  const char* e = p + s.size();
  auto res = std::from_chars(p, e, v);
  if (res.ec == std::errc{} && res.ptr == e) return (int)v;
  char* end = nullptr;
  const long lv = strtol(s.c_str(), &end, 10);
  return end == s.c_str() ? fallback : (int)lv;
}
inline double safeFloat(const string& s, double fallback = NAN) {
  if (unset(s) || s == "nan" || s == "NaN") return fallback;
  // Exact IEEE-754 double fast path for plain decimals with <= 15 digits and <= 22 fractional digits:
  // mantissa < 10^15 < 2^53 and 10^0..10^22 are all exact in double, so one division is correctly rounded.
  {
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
  }
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  double v = 0;
  const char* p = s.data();
  const char* e = p + s.size();
  auto res = std::from_chars(p, e, v);
  if (res.ec == std::errc{} && res.ptr == e) return v;
#endif
  char* end = nullptr;
  const double dv = strtod(s.c_str(), &end);
  return end == s.c_str() ? fallback : dv;
}
inline bool safeBool(const string& s, bool fallback = false) {
  if (unset(s)) return fallback;
  if (s == "True" || s == "true" || s == "1" || s == "Y") return true;
  if (s == "False" || s == "false" || s == "0" || s == "N") return false;
  return fallback;
}

/**
 * The `_atom_site` loop as the reference reads it - the columns that come STRAIGHT FROM THE FILE,
 * and the `condition_*` / `annotation_*` columns beside them, which is how an annotated structure
 * carries its job.
 */
struct AtomSite {
  size_t n = 0;
  vector<string> element, atomName, resName, chainId, insCode, labelAltId;
  vector<int> labelEntityId;
  vector<int> resId, authSeqId, atomId, charge;
  // 🔴 DOUBLE, NOT FLOAT. The reference parses these with `parseFloat` and keeps them as
  // JavaScript numbers all the way into the chirality fit, which is sensitive enough that
  // narrowing them here moves the fitted rotation in the sixth figure. Nothing about an mmCIF's
  // three decimals needs double - what needs it is agreeing with the reference bit for bit.
  vector<double> x, y, z, bFactor, occupancy;
  vector<uint8_t> hetero;
  // Upstream's selection namespace has no `b_factor` when the file had no B column; `bFactor` is
  // NaN either way, so the absence is recorded rather than inferred (cif.js `noBFactorColumn`).
  bool noBFactorColumn = false;
  // Every `_atom_site.<name>` this reader does not have a field for, kept by name: the annotation
  // columns are exactly these, and a job's conditioning lives in them.
  std::map<string, vector<string>> extra;
  // The rows of the file this reader kept, which an annotation column must be indexed by.
  vector<size_t> selected;

  // Derived, not read: the chemistry `parseCifToAtomArray` works out from the columns above and
  // from the file's own `_chem_comp` / `_chem_comp_atom` / `_entity_poly` tables.
  vector<int> atomicNumber, chainType;
  vector<uint8_t> isPolymer, isAromatic, isLeavingAtom;
  vector<string> chemCompType;
};

/**
 * `parseCifToAtomArray`'s derived half: the atomic number, the component type, the aromatic and
 * leaving-atom flags, the charge fallbacks and the per-chain type.
 *
 * 🔴 THE FILE'S OWN TABLES WIN OVER THE STANDARD ONES. `_chem_comp_atom` carries an aromatic flag
 * and a leaving flag per component atom, and a structure that has them means them - the built-in
 * tables are the fallback for a component the file says nothing about. (Its charges are no longer
 * read here: upstream's annotated reader keeps `pdbx_formal_charge` as written, and a raw
 * structure's charges are the dictionary's, written in by fresh.h.)
 *
 * 🔴 AND "THE FILE'S OWN TABLES WIN" MEANT THEY WIN EVERY TIME: THE WHOLE FALLBACK HALF OF THIS
 * FUNCTION WAS DEAD. Found by gcov over the corpus rather than by reading - zero hits on the
 * fallback, because every shipped structure carries `_chem_comp_atom`, `_chem_comp` and
 * `_entity_poly`. `withoutChemTables` in `check-cif.mjs` strips the tables, and each rule is
 * watched failing: the chain-type rule, the leaving-atom rule, the aromatic table and
 * `chemCompType`. The leaving-atom rule needs a file that HAS an OXT or an OP3 - reaching a line
 * is not exercising the rule on it.
 *
 * 🔴 AND A NON-POLYMER CHAIN TAKES `auth_seq_id` AS ITS RESIDUE NUMBER (`update_nonpoly_seq_ids`),
 * which is not cosmetic: a ligand's `label_seq_id` is `.` and so -1 for every one of its atoms,
 * which would collapse a whole het group into one residue.
 */
inline void deriveChemistry(AtomSite& a, const Block& block) {
  auto table = [&](const char* cat, const char* col) -> const vector<string>* {
    auto c = block.find(cat);
    if (c == block.end()) return nullptr;
    auto it = c->second.find(col);
    return it == c->second.end() ? nullptr : &it->second;
  };
  // `_chem_comp.type`, by component id.
  std::unordered_map<string, string> compType;
  if (const vector<string>* ids = table("chem_comp", "id")) {
    const vector<string>* types = table("chem_comp", "type");
    if (!types) types = table("chem_comp", "pdbx_type");
    if (types) compType.reserve(std::min(ids->size(), types->size()));
    for (size_t i = 0; types && i < ids->size() && i < types->size(); ++i) {
      if (unset((*types)[i])) continue;
      string up = (*types)[i];
      for (char& ch : up) ch = (char)toupper((unsigned char)ch);
      compType[(*ids)[i]] = std::move(up);
    }
  }
  // `_chem_comp_atom`, by `<comp>:<atom>`.
  std::unordered_map<string, bool> ccaArom, ccaLeaving;
  if (const vector<string>* cids = table("chem_comp_atom", "comp_id")) {
    const vector<string>* aids = table("chem_comp_atom", "atom_id");
    const vector<string>* aroms = table("chem_comp_atom", "pdbx_aromatic_flag");
    const vector<string>* leavs = table("chem_comp_atom", "pdbx_leaving_atom_flag");
    if (aids) {
      const size_t lim = std::min(cids->size(), aids->size());
      if (aroms) ccaArom.reserve(lim);
      if (leavs) ccaLeaving.reserve(lim);
    }
    for (size_t i = 0; aids && i < cids->size() && i < aids->size(); ++i) {
      // An unset flag says nothing: a raw RCSB file's `_chem_comp_atom` has no flag columns, and
      // a fetched entry merged into it pads them with '?'.
      auto flag = [](const vector<string>* v, size_t idx) { return v && idx < v->size() && ((*v)[idx] == "Y" || (*v)[idx] == "N"); };
      const bool hasAr = flag(aroms, i), hasLv = flag(leavs, i);
      if (!hasAr && !hasLv) continue;
      const string key = (*cids)[i] + ":" + (*aids)[i];
      if (hasAr) ccaArom[key] = (*aroms)[i] == "Y";
      if (hasLv) ccaLeaving[key] = (*leavs)[i] == "Y";
    }
  }
  // `_entity.type` and `_entity_poly`, which say what KIND of chain each one is.
  std::unordered_map<string, string> entityType, entityPolyType, chainToPolyType;
  if (const vector<string>* ids = table("entity", "id")) {
    if (const vector<string>* types = table("entity", "type")) {
      for (size_t i = 0; i < ids->size() && i < types->size(); ++i) {
        string low = (*types)[i];
        for (char& ch : low) ch = (char)tolower((unsigned char)ch);
        entityType[(*ids)[i]] = std::move(low);
      }
    }
  }
  if (const vector<string>* eids = table("entity_poly", "entity_id")) {
    const vector<string>* ptypes = table("entity_poly", "type");
    const vector<string>* strands = table("entity_poly", "pdbx_strand_id");
    for (size_t i = 0; i < eids->size(); ++i) {
      string pt = ptypes && i < ptypes->size() ? (*ptypes)[i] : string();
      for (char& ch : pt) ch = (char)tolower((unsigned char)ch);
      entityPolyType[(*eids)[i]] = pt;
      if (strands && i < strands->size()) {
        string list = (*strands)[i];
        size_t from = 0;
        while (from <= list.size()) {
          const size_t comma = list.find(',', from);
          string one = list.substr(from, comma == string::npos ? string::npos : comma - from);
          while (!one.empty() && isspace((unsigned char)one.front())) one.erase(one.begin());
          while (!one.empty() && isspace((unsigned char)one.back())) one.pop_back();
          if (!one.empty()) chainToPolyType[one] = pt;
          if (comma == string::npos) break;
          from = comma + 1;
        }
      }
    }
  }

  a.atomicNumber.assign(a.n, 0);
  a.chemCompType.resize(a.n);
  a.isAromatic.assign(a.n, 0);
  a.isLeavingAtom.assign(a.n, 0);
  a.chainType.assign(a.n, 0);
  a.isPolymer.assign(a.n, 0);
  const bool hasCcaArom = !ccaArom.empty();
  const bool hasCcaLeaving = !ccaLeaving.empty();
  string key, up;
  key.reserve(16);
  up.reserve(4);
  string prevRes;
  bool havePrevRes = false;
  bool prevIsAA = false, prevIsDNA = false, prevIsRNA = false, prevHasStdArom = false;
  string prevCompType;
  for (size_t k = 0; k < a.n; ++k) {
    const string& rn = a.resName[k];
    const string& an = a.atomName[k];
    if (!havePrevRes || rn != prevRes) {
      prevRes = rn;
      havePrevRes = true;
      prevIsAA = tables::AA_RESIDUES.count(rn) != 0;
      prevIsDNA = !prevIsAA && tables::DNA_RESIDUES.count(rn) != 0;
      prevIsRNA = !prevIsAA && !prevIsDNA && tables::RNA_RESIDUES.count(rn) != 0;
      prevHasStdArom = (rn == "HIS" || rn == "PHE" || rn == "TRP" || rn == "TYR" ||
                        rn == "A" || rn == "G" || rn == "DA" || rn == "DG");
      auto ct = compType.find(rn);
      if (ct != compType.end()) prevCompType = ct->second;
      else if (rn == "GLY") prevCompType = "PEPTIDE LINKING";
      else if (prevIsAA) prevCompType = "L-PEPTIDE LINKING";
      else if (prevIsDNA) prevCompType = "DNA LINKING";
      else if (prevIsRNA) prevCompType = "RNA LINKING";
      else prevCompType = "NON-POLYMER";
    }
    if (hasCcaArom || hasCcaLeaving || prevHasStdArom) {
      key.clear();
      key.append(rn);
      key.push_back(':');
      key.append(an);
    }
    if (hasCcaArom) {
      auto ar = ccaArom.find(key);
      a.isAromatic[k] = ar != ccaArom.end() ? (ar->second ? 1 : 0)
                                            : (prevHasStdArom && tables::STD_RESIDUE_AROMATIC.count(key) ? 1 : 0);
    } else if (prevHasStdArom) {
      a.isAromatic[k] = tables::STD_RESIDUE_AROMATIC.count(key) ? 1 : 0;
    }
    bool foundLeaving = false;
    if (hasCcaLeaving) {
      auto lv = ccaLeaving.find(key);
      if (lv != ccaLeaving.end()) {
        a.isLeavingAtom[k] = lv->second ? 1 : 0;
        foundLeaving = true;
      }
    }
    if (!foundLeaving) {
      const bool aa = prevIsAA && an == "OXT";
      const bool na = (prevIsRNA || prevIsDNA) && an == "OP3";
      a.isLeavingAtom[k] = (aa || na) ? 1 : 0;
    }
    const string& el = a.element[k];
    int zVal = -1;
    if (el.size() == 1) {
      switch (el[0]) {
        case 'C': case 'c': zVal = 6; break;
        case 'N': case 'n': zVal = 7; break;
        case 'O': case 'o': zVal = 8; break;
        case 'H': case 'h': zVal = 1; break;
        case 'S': case 's': zVal = 16; break;
        case 'P': case 'p': zVal = 15; break;
        default: break;
      }
    }
    if (zVal >= 0) {
      a.atomicNumber[k] = zVal;
    } else {
      up.assign(el);
      for (char& ch : up) ch = (char)toupper((unsigned char)ch);
      auto z = tables::ELEMENT_TO_ATOMIC_NUMBER.find(up);
      a.atomicNumber[k] = z == tables::ELEMENT_TO_ATOMIC_NUMBER.end() ? 0 : z->second;
    }
    a.chemCompType[k] = prevCompType;
  }

  // The chain type is decided ONCE a chain, from its FIRST atom, and applied to all of them.
  std::unordered_map<string, int> byChain;
  string prevChain;
  bool havePrevChain = false;
  for (size_t k = 0; k < a.n; ++k) {
    const string& cid = a.chainId[k];
    if (havePrevChain && cid == prevChain) continue;
    prevChain = cid;
    havePrevChain = true;
    if (byChain.count(cid)) continue;
    const string eid = std::to_string(a.labelEntityId[k]);
    string poly;
    // The entity decides, as upstream: `pdbx_strand_id` holds AUTHOR chain ids and `chainId` is the label's.
    if (auto e = entityPolyType.find(eid); e != entityPolyType.end()) poly = e->second;
    if (poly.empty()) { auto e = entityType.find(eid); if (e != entityType.end()) poly = e->second; }
    if (poly.empty()) { auto e = chainToPolyType.find(cid); if (e != chainToPolyType.end()) poly = e->second; }
    int type = -1;
    if (!poly.empty()) {
      auto m = tables::MMCIF_CHAIN_TYPE_MAP.find(poly);
      if (m != tables::MMCIF_CHAIN_TYPE_MAP.end()) type = m->second;
    }
    if (type < 0) {
      const string& res = a.resName[k];
      // 🔴 `5-20` AND `<M>` ARE POLYPEPTIDE, which is not a curiosity: an expandable segment's
      // sentinel is named by its length range and a masked residue by `<M>`, and both must come
      // out as protein or a contig's own chain is typed NON-POLYMER.
      //
      // 🔴 AND THIS NOTE SAT ON A LINE THAT HAD NEVER EXECUTED. `_entity_poly` types every chain
      // in every shipped file, so `type < 0` was never true; the justification above was read
      // out of the reference rather than measured. It is right - dropping `range || res ==
      // "<M>"` is 2 of 27 differing on the stripped files - but it was a guess until then.
      bool range = !res.empty() && res.find('-') != string::npos;
      for (char ch : res) range = range && (isdigit((unsigned char)ch) || ch == '-');
      if (tables::DNA_RESIDUES.count(res)) type = tables::CT_DNA;
      else if (tables::RNA_RESIDUES.count(res)) type = tables::CT_RNA;
      else if (tables::AA_RESIDUES.count(res) || range || res == "<M>")
        type = tables::CT_POLYPEPTIDE_L;
      else type = tables::CT_NON_POLYMER;
    }
    byChain[cid] = type;
  }
  havePrevChain = false;
  int prevChainType = 0;
  for (size_t k = 0; k < a.n; ++k) {
    const string& cid = a.chainId[k];
    if (!havePrevChain || cid != prevChain) {
      prevChain = cid;
      havePrevChain = true;
      prevChainType = byChain[cid];
    }
    a.chainType[k] = prevChainType;
    a.isPolymer[k] = prevChainType <= tables::CT_RNA ? 1 : 0;
    if (!a.isPolymer[k]) a.resId[k] = a.authSeqId[k];
  }
}



// Raw preparation rebuilds _atom_site, so check before it can manufacture a missing column.
inline void requireCoordinates(const Block& block) {
  const auto& site = block.at("atom_site");
  for (const char* key : {"Cartn_x", "Cartn_y", "Cartn_z"}) {
    if (!site.count(key)) throw std::runtime_error(string("Missing coordinate column _atom_site.") + key);
  }
}

inline AtomSite readAtomSite(const Block& block) {
  auto cat = block.find("atom_site");
  if (cat == block.end()) {
    fprintf(stderr, "this mmCIF has no _atom_site loop\n");
    exit(1);
  }
  requireCoordinates(block);
  const auto& cols = cat->second;
  auto column = [&](const char* name) -> const vector<string>* {
    auto it = cols.find(name);
    return it == cols.end() ? nullptr : &it->second;
  };

  const vector<string>* labelAtom = column("label_atom_id");
  const vector<string>* authAtom = column("auth_atom_id");
  const vector<string>* labelAsym = column("label_asym_id");
  const vector<string>* authAsym = column("auth_asym_id");
  const vector<string>* labelComp = column("label_comp_id");
  const vector<string>* authComp = column("auth_comp_id");
  const vector<string>* groupPdb = column("group_PDB");
  const vector<string>* typeSym = column("type_symbol");
  const vector<string>* labelEntity = column("label_entity_id");
  const vector<string>* labelSeq = column("label_seq_id");
  const vector<string>* authSeq = column("auth_seq_id");
  const vector<string>* colId = column("id");
  const vector<string>* colB = column("B_iso_or_equiv");
  const vector<string>* colOcc = column("occupancy");
  const vector<string>* colX = column("Cartn_x");
  const vector<string>* colY = column("Cartn_y");
  const vector<string>* colZ = column("Cartn_z");
  const vector<string>* colCharge = column("pdbx_formal_charge");
  const size_t rows = labelAtom ? labelAtom->size() : (authAtom ? authAtom->size() : 0);

  // Model one and atomworks' `altloc="first"`: per CHAIN, the alphabetically first alternate-location LETTER is kept with
  // every atom that has none - an atom whose only conformer is another letter is dropped, and a non-letter location (`1`)
  // is never chosen (tools/check-rfd4p-load.py; no shipped structure has either, `sm_sam+twomodels` and
  // `motif_idx_1prw+altloc` are built to).
  static const string EMPTY_STR;
  static const string DEFAULT_CHAIN = "A";
  static const string DEFAULT_ALT = ".";
  auto atRef = [](const vector<string>* c, size_t i) -> const string& {
    return c && i < c->size() ? (*c)[i] : EMPTY_STR;
  };
  const vector<string>* modelNums = column("pdbx_PDB_model_num");
  const vector<string>* altIds = column("label_alt_id");
  const string firstModel = modelNums && !modelNums->empty() ? (*modelNums)[0] : string();
  auto isDefaultAlt = [](const string& alt) { return alt.empty() || alt == "." || alt == "?" || alt == " "; };
  auto isLetters = [](const string& alt) {
    for (const char c : alt) if (!isalpha((unsigned char)c)) return false;
    return !alt.empty();
  };
  auto chainOf = [&](size_t i) -> const string& {
    const string& l = atRef(labelAsym, i);
    if (!l.empty()) return l;
    const string& u = atRef(authAsym, i);
    return u.empty() ? DEFAULT_CHAIN : u;
  };
  std::map<string, string> chosenAlt;
  if (altIds) {
    for (size_t i = 0; i < rows; ++i) {
      if (modelNums && !modelNums->empty() && atRef(modelNums, i) != firstModel) continue;
      const string& alt = atRef(altIds, i);
      if (isDefaultAlt(alt) || !isLetters(alt)) continue;
      const string& ch = chainOf(i);
      auto it = chosenAlt.find(ch);
      if (it == chosenAlt.end() || alt < it->second) chosenAlt[ch] = alt;
    }
  }
  std::vector<size_t> selected;
  selected.reserve(rows);
  for (size_t i = 0; i < rows; ++i) {
    if (modelNums && !modelNums->empty() && atRef(modelNums, i) != firstModel) continue;
    const string& alt = altIds ? atRef(altIds, i) : DEFAULT_ALT;
    if (!isDefaultAlt(alt)) {
      auto it = chosenAlt.find(chainOf(i));
      if (it == chosenAlt.end() || it->second != alt) continue;
    }
    selected.push_back(i);
  }

  // `label_*` wins, not `auth_*`: the reference reads `label_atom_id || auth_atom_id` and `safeInt(label_seq_id, -1)`. The
  // other way round renumbers every residue a contig names, wherever the two differ (`motif_idx_1prw+authnum`).
  AtomSite a;
  a.n = selected.size();
  a.noBFactorColumn = colB == nullptr;
  a.hetero.reserve(a.n); a.element.reserve(a.n); a.atomName.reserve(a.n); a.resName.reserve(a.n);
  a.chainId.reserve(a.n); a.labelEntityId.reserve(a.n); a.resId.reserve(a.n); a.insCode.assign(a.n, "");   // (atomworks reads none from an mmCIF)
  a.authSeqId.reserve(a.n); a.atomId.reserve(a.n); a.bFactor.reserve(a.n); a.occupancy.reserve(a.n);
  a.labelAltId.reserve(a.n); a.x.reserve(a.n); a.y.reserve(a.n); a.z.reserve(a.n); a.charge.reserve(a.n);
  static const string DEFAULT_ELEM = "C";
  for (size_t k = 0; k < a.n; ++k) {
    const size_t i = selected[k];
    auto pick = [&](const vector<string>* first, const vector<string>* second, const char* fallback) -> const string& {
      const string& v = atRef(first, i);
      if (!v.empty()) return v;
      const string& w = atRef(second, i);
      if (!w.empty()) return w;
      static const string FALLBACK_EMPTY, FALLBACK_A = "A";
      return fallback[0] == 'A' ? FALLBACK_A : FALLBACK_EMPTY;
    };
    a.hetero.push_back(atRef(groupPdb, i) == "HETATM" ? 1 : 0);
    const string& el = atRef(typeSym, i);
    a.element.push_back(el.empty() ? DEFAULT_ELEM : el);
    a.atomName.push_back(pick(labelAtom, authAtom, ""));
    a.resName.push_back(pick(labelComp, authComp, ""));
    a.chainId.push_back(pick(labelAsym, authAsym, "A"));
    a.labelEntityId.push_back(safeInt(atRef(labelEntity, i), 0));
    const int resId = safeInt(atRef(labelSeq, i), -1);
    a.resId.push_back(resId);
    a.authSeqId.push_back(safeInt(atRef(authSeq, i), resId));
    a.atomId.push_back(safeInt(atRef(colId, i), (int)k + 1));
    a.bFactor.push_back(safeFloat(atRef(colB, i)));
    a.occupancy.push_back(safeFloat(atRef(colOcc, i), 1.0));
    const string& alt = atRef(altIds, i);
    a.labelAltId.push_back(alt.empty() ? DEFAULT_ALT : alt);
    a.x.push_back(safeFloat(atRef(colX, i)));
    a.y.push_back(safeFloat(atRef(colY, i)));
    a.z.push_back(safeFloat(atRef(colZ, i)));
    // (the file's formal charge as written; a raw structure's charges are the dictionary's, written in by fresh.h)
    a.charge.push_back(safeInt(atRef(colCharge, i), 0));
  }
  static const char* KNOWN[] = {
      "group_PDB", "type_symbol", "label_atom_id", "auth_atom_id", "label_comp_id",
      "auth_comp_id", "label_asym_id", "auth_asym_id", "label_seq_id", "auth_seq_id",
      "label_alt_id", "label_entity_id", "pdbx_PDB_ins_code", "id", "pdbx_formal_charge",
      "Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv", "occupancy", "pdbx_PDB_model_num"};
  for (const auto& [name, values] : cols) {
    bool known = false;
    for (const char* k : KNOWN) known = known || name == k;
    if (!known) {
      vector<string>& dst = a.extra[name];
      dst.reserve(selected.size());
      for (size_t k : selected) dst.push_back(k < values.size() ? values[k] : string());
    }
  }
  a.selected = std::move(selected);
  return a;
}

/**
 * The annotation columns, typed. A structure that carries its job carries it HERE - the
 * conditioning the page would otherwise build from a contig.
 *
 * 🔴 EVERY VALUE HAS ITS OWN DEFAULT AND A `.` MEANS IT. An int column defaults to -1 or 0, a
 * bool to true or false, `condition_sequence_1_residue` to `<M>`; filling a missing entry with
 * zero instead would be conditioning the model on something the file did not say.
 *
 * 🔴 AND THE LEGACY `mask_*` COLUMNS REWRITE THE `condition_*` ONES. `mask_index_1_residue`
 * BECOMES `condition_index_1_residue`, and `mask_sequence_1_residue` turns the residue's own name
 * into its sequence condition where the mask is set and `<M>` where it is not - so a file written
 * the old way means the opposite of what reading the columns separately would give.
 *
 * 🔴 AND NO SHIPPED STRUCTURE CARRIES ONE, so all three rewrites were ported from the reference
 * and gated by nothing. `motif_idx_1prw+legacymask` writes the three columns in place of the
 * conditions, and skipping the index rewrite alone is watched failing on the ANNOTATION KEY SET
 * (`mask_index_1_residue` left where `condition_index_1_residue` should be) and on five contigs'
 * `condition_index`. A port that merely ignored a column it did not know would be green on
 * every file here and would condition the model on nothing where the file conditions it on
 * everything.
 */
struct Annotations {
  std::map<string, vector<int>> ints;        // int and bool columns
  // 🔴 DOUBLE, for the coordinates' reason: `condition_coordinate_1_atom` feeds the chirality
  // fit, and a float there moves the fitted rotation in the sixth figure on any input that uses
  // conditioned coordinates. None of the shipped examples does, which is exactly why it is
  // written down rather than left to be found.
  std::map<string, vector<double>> floats;
  std::map<string, vector<string>> strings;
};

inline Annotations readAnnotations(const AtomSite& a, Block block,
                                   const vector<size_t>& selected) {
  Annotations out;
  auto cat = block.find("atom_site");
  // An older file keeps a one-value annotation in a `loop_` of its own, keyed by `idx0`: it becomes an
  // `_atom_site` column here. (Such a file's `mask_*` loops have no effect upstream, so they are left.)
  for (auto c = block.begin(); c != block.end();) {
    const auto& [name, loop] = *c;
    const bool annotation = name.rfind("condition_", 0) == 0 || name.rfind("annotation_", 0) == 0;
    if (!annotation || loop.size() != 2 || !loop.count("idx0") || !loop.count("val0")) { ++c; continue; }
    const vector<string>& idx0 = loop.at("idx0");
    const vector<string>& val0 = loop.at("val0");
    vector<string>& column = cat->second[name];
    const bool pair = name == "annotation_src-atom-index_1_atom" || name == "condition_basepair-partners_1_atom";
    for (size_t r = 0; r < idx0.size() && r < val0.size(); ++r) {
      const int i = pair ? basepairIndex(idx0[r]) : safeInt(idx0[r], -1);
      if (i < 0) continue;
      if ((size_t)i >= selected.size()) {
        if (pair) throw std::runtime_error("Basepair atom index outside input");
        continue;
      }
      column.resize(selected.back() + 1);
      column[selected[i]] = val0[r];
    }
    c = block.erase(c);
  }
  const auto& cols = cat->second;
  for (const auto& [name, values] : cols) {
    const tables::AnnotationSpec* spec = nullptr;
    tables::AnnotationSpec derived{"", 1, 0, ""};
    auto known = tables::ANNOTATIONS_1BODY.find(name);
    // (the table's CATH entry is the three-index form; in `_atom_site` the label is text, read below)
    if (known != tables::ANNOTATIONS_1BODY.end() && known->second.cols == 1) {
      spec = &known->second;
    } else if (name.rfind("condition_sequence-probability-", 0) == 0) {
      derived = {"float", 1, NAN, ""};
      spec = &derived;
    } else if (name.rfind("mask_sequence-probability-", 0) == 0 || name == "atomize") {
      derived = {"bool", 1, 0, ""};
      spec = &derived;
    } else if (name == "condition_cath-label_1_residue" && !block.count(name)) {
      derived = {"str", 1, 0, "x.x.x.x"};
      spec = &derived;
    }
    if (!spec || spec->cols != 1) continue;
    const string type = spec->type;
    for (size_t k = 0; k < selected.size(); ++k) {
      const string raw = selected[k] < values.size() ? values[selected[k]] : string();
      if (name == "annotation_src-atom-index_1_atom") out.ints[name].push_back(basepairIndex(raw));
      else if (type == "int") out.ints[name].push_back(safeInt(raw, (int)spec->fallback));
      else if (type == "bool") out.ints[name].push_back(safeBool(raw, spec->fallback != 0) ? 1 : 0);
      else if (type == "float") out.floats[name].push_back(safeFloat(raw, spec->fallback));
      else out.strings[name].push_back(unset(raw) ? string(spec->text) : raw);
    }
  }
  // The three-wide categories, each its own `loop_` keyed by `idx0`.
  for (const auto& [name, spec] : tables::ANNOTATIONS_1BODY) {
    if (spec.cols == 1) continue;
    auto c = block.find(name);
    if (c == block.end()) continue;
    vector<double>& arr = out.floats[name];
    arr.assign(a.n * spec.cols, spec.fallback);
    auto col = [&](const string& key) -> const vector<string>* {
      auto it = c->second.find(key);
      return it == c->second.end() ? nullptr : &it->second;
    };
    const vector<string>* idx0 = col("idx0");
    const vector<string>* val0 = col("val0");
    const size_t rows = idx0 ? idx0->size() : (val0 ? val0->size() : 0);
    for (size_t r = 0; r < rows; ++r) {
      const int atomIdx = idx0 ? safeInt((*idx0)[r], -1) : (int)r;
      if (atomIdx < 0 || atomIdx >= (int)a.n) continue;
      for (int ch = 0; ch < spec.cols; ++ch) {
        const vector<string>* v = col("val" + std::to_string(ch));
        const string raw = v && r < v->size() ? (*v)[r] : string();
        arr[(size_t)atomIdx * spec.cols + ch] =
            string(spec.type) == "int" ? (double)safeInt(raw, (int)spec.fallback)
                                       : safeFloat(raw, spec.fallback);
      }
    }
  }
  // 🔴 THE BASE PAIRS, a TWO-body annotation (`_condition_basepair_2_residue`, atom indices
  // `idx0`/`idx1`), carried as two per-atom columns every slice and concatenation keeps: the
  // atom's index in this file, and its partners' (comma-joined). The condition is SYMMETRIC and
  // upstream's reader stores each row both ways, so each atom lists the other.
  {
    auto c = block.find("condition_basepair_2_residue");
    if (c != block.end() && c->second.count("idx0") && c->second.count("idx1")) {
      if (a.n > std::numeric_limits<int>::max()) throw std::runtime_error("Too many atoms for basepair indices");
      const vector<string>& i0 = c->second.at("idx0");
      const vector<string>& i1 = c->second.at("idx1");
      vector<string> partners(a.n);
      auto add = [&](int at, int other) {
        if (!partners[at].empty()) partners[at] += ",";
        partners[at] += std::to_string(other);
      };
      for (size_t r = 0; r < i0.size() && r < i1.size(); ++r) {
        const int i = basepairIndex(i0[r]), j = basepairIndex(i1[r]);
        if (i < 0 || j < 0) continue;
        if (i >= (int)a.n || j >= (int)a.n) throw std::runtime_error("Basepair atom index outside input");
        add(i, j);
        add(j, i);
      }
      vector<int>& src = out.ints["annotation_src-atom-index_1_atom"];
      src.resize(a.n);
      for (size_t k = 0; k < a.n; ++k) src[k] = (int)k;
      out.strings["condition_basepair-partners_1_atom"] = partners;
    }
  }
  // Upstream's read aliases (conditions.py), which its first release's binder inputs are written in.
  for (const string what : {"hotspot_1_atom", "pistack_1_atom", "hydrophobic_1_atom"}) {
    const auto it = cols.find("mask_" + what);
    if (it == cols.end() || out.ints.count("condition_" + what)) continue;
    vector<int>& flags = out.ints["condition_" + what];
    for (const size_t row : selected) flags.push_back(row < it->second.size() && safeBool(it->second[row]));
  }
  // The legacy masks, which REPLACE the condition columns they shadow.
  if (out.ints.count("mask_index_1_residue")) {
    out.ints["condition_index_1_residue"] = out.ints["mask_index_1_residue"];
    out.ints.erase("mask_index_1_residue");
  }
  if (out.ints.count("mask_sequence_1_residue")) {
    const vector<int> mask = out.ints["mask_sequence_1_residue"];
    vector<string> seq(a.n);
    auto existing = out.strings.find("condition_sequence_1_residue");
    for (size_t i = 0; i < a.n; ++i) {
      if (!mask[i]) { seq[i] = "<M>"; continue; }
      const bool have = existing != out.strings.end() && existing->second[i] != "<M>";
      seq[i] = have ? existing->second[i] : a.resName[i];
    }
    out.strings["condition_sequence_1_residue"] = seq;
    out.ints.erase("mask_sequence_1_residue");
  }
  if (out.ints.count("mask_coordinate_1_atom")) {
    const vector<int> mask = out.ints["mask_coordinate_1_atom"];
    vector<double>& crd = out.floats["condition_coordinate_1_atom"];
    const vector<double> existing = crd;
    crd.assign(a.n * 3, NAN);
    for (size_t i = 0; i < a.n; ++i) {
      if (!mask[i]) continue;
      if (existing.size() == a.n * 3) {
        for (int ch = 0; ch < 3; ++ch) crd[i * 3 + ch] = existing[i * 3 + ch];
      } else {
        crd[i * 3] = a.x[i];
        crd[i * 3 + 1] = a.y[i];
        crd[i * 3 + 2] = a.z[i];
      }
    }
    out.ints.erase("mask_coordinate_1_atom");
  }
  return out;
}

/** `getResidueSegments`: the index where each residue starts, plus `n`. */
inline vector<int> residueSegments(const AtomSite& a) {
  if (a.n == 0) return {0};
  vector<int> starts{0};
  for (size_t i = 1; i < a.n; ++i) {
    if (a.chainId[i] != a.chainId[i - 1] || a.resId[i] != a.resId[i - 1] ||
        a.resName[i] != a.resName[i - 1] || a.insCode[i] != a.insCode[i - 1]) {
      starts.push_back((int)i);
    }
  }
  starts.push_back((int)a.n);
  return starts;
}

/** `getPolymerizationAtoms`: the atom that leaves one residue and the one that enters the next. */
inline std::pair<string, string> polymerizationAtoms(const string& resName, int chainType) {
  if (chainType == tables::CT_POLYPEPTIDE_L || chainType == tables::CT_POLYPEPTIDE_D ||
      chainType == tables::CT_CYCLIC_PSEUDO_PEPTIDE || tables::AA_RESIDUES.count(resName)) {
    return {"C", "N"};
  }
  if (chainType == tables::CT_DNA || chainType == tables::CT_RNA ||
      chainType == tables::CT_DNA_RNA_HYBRID || tables::RNA_RESIDUES.count(resName) ||
      tables::DNA_RESIDUES.count(resName)) {
    return {"O3'", "P"};
  }
  return {"", ""};
}

struct Bond {
  int u = 0, v = 0, type = 0;
};

/**
 * `add_polymer_bonds` (cif.js `polymerBondsToAdd`): the backbone bond between consecutive residues
 * of one chain, where neither site already reaches the other residue (an authored link, either
 * way round) and the numbering jumps by no MORE than one - 52 to 52A is bonded.
 */
template <class Dict>
vector<std::pair<int, int>> polymerBondsToAdd(const AtomSite& a, const vector<Bond>& bonds, const vector<int>& starts,
                                              const vector<int>& atomToRes, Dict& dict) {
  // `_validate_inferred_polymer_bond` reads the degree before any backbone bond is added.
  vector<double> degree(a.n, 0.0);
  for (const Bond& b : bonds) {
    degree[b.u] += links::degreeWeight(b.type);
    degree[b.v] += links::degreeWeight(b.type);
  }
  std::map<int, vector<int>> neighbours;
  for (const Bond& b : bonds) {
    if (b.type == tables::BT_COORDINATION) continue;
    neighbours[b.u].push_back(b.v);
    neighbours[b.v].push_back(b.u);
  }
  auto find = [&](int s, int e, const string& name) {
    for (int i = s; i < e; ++i) if (a.atomName[i] == name) return i;
    return -1;
  };
  auto reaches = [&](int atom, int residue) {
    const auto it = neighbours.find(atom);
    if (it == neighbours.end()) return false;
    for (const int x : it->second) if (atomToRes[x] == residue) return true;
    return false;
  };
  vector<std::pair<int, int>> out;
  for (size_t r = 0; r + 2 < starts.size(); ++r) {
    const int s1 = starts[r], e1 = starts[r + 1], s2 = starts[r + 1], e2 = starts[r + 2];
    if (a.chainId[s1] != a.chainId[s2]) continue;
    if (a.resId[s2] - a.resId[s1] > 1) continue;
    const std::pair<string, string> atoms1 = polymerizationAtoms(a.resName[s1], a.chainType[s1]);
    const std::pair<string, string> atoms2 = polymerizationAtoms(a.resName[s2], a.chainType[s2]);
    if (atoms1.first.empty() || atoms2.second.empty()) continue;
    const int idxIn = find(s2, e2, atoms2.second), idxOut = find(s1, e1, atoms1.first);
    if (idxIn < 0 || idxOut < 0) continue;
    if (reaches(idxOut, (int)r + 1) || reaches(idxIn, (int)r)) continue;
    const int reverseIn = atoms1.second.empty() ? -1 : find(s1, e1, atoms1.second);
    const int reverseOut = atoms2.first.empty() ? -1 : find(s2, e2, atoms2.first);
    if (reverseIn >= 0 && reverseOut >= 0) {
      const auto it = neighbours.find(reverseIn);
      if (it != neighbours.end() && std::find(it->second.begin(), it->second.end(), reverseOut) != it->second.end()) {
        continue;
      }
    }
    links::validateInferredPolymerBond(a, idxOut, idxIn, degree, [&](int i) {
      const auto it = neighbours.find(i);
      if (it == neighbours.end()) return false;
      for (const int x : it->second) if (links::isHydrogen(a.element[x])) return true;
      return false;
    }, dict);
    out.push_back({idxOut, idxIn});
  }
  return out;
}

/** The link dictionary over this reader's blocks (links.js `linkDictionary`). */
inline links::Dictionary<Block> linkDictionary(const vector<Block>* ccdBlocks) {
  links::Dictionary<Block> d;
  d.ccdBlocks = ccdBlocks;
  d.polymerizationAtoms = polymerizationAtoms;
  return d;
}

/** The site without the atoms `keep` is false for (cif.js `keepAtoms`). */
inline void keepSite(AtomSite& a, const vector<bool>& keep) {
  auto pick = [&](auto& v) {
    if (v.size() != a.n) return;
    size_t k = 0;
    for (size_t i = 0; i < a.n; ++i) if (keep[i]) v[k++] = v[i];
    v.resize(k);
  };
  pick(a.element); pick(a.atomName); pick(a.resName); pick(a.chainId); pick(a.insCode); pick(a.labelAltId);
  pick(a.labelEntityId); pick(a.resId); pick(a.authSeqId); pick(a.atomId); pick(a.charge);
  pick(a.x); pick(a.y); pick(a.z); pick(a.bFactor); pick(a.occupancy); pick(a.hetero);
  pick(a.selected); pick(a.atomicNumber); pick(a.chainType); pick(a.isPolymer); pick(a.isAromatic);
  pick(a.isLeavingAtom); pick(a.chemCompType);
  for (auto& [name, v] : a.extra) pick(v);
  size_t k = 0;
  for (size_t i = 0; i < a.n; ++i) k += keep[i] ? 1 : 0;
  a.n = k;
}

/**
 * `buildBondsForAtomArray` (cif.js): atomworks' `_add_bonds`, in its order. With `sanitize` (a raw
 * structure being prepared) the authored links' products are built (links.h) and the hydrogens
 * that held them dropped - from `a` itself, which is why it is not const.
 *
 * 🔴 THE BONDS ARE IN biotite's ROW ORDER, because link chemistry takes the first match in several
 * places and later stages index the list: `merge` puts the INCOMING list first, so the backbone
 * bonds come first, then each residue's dictionary bonds, then the `struct_conn` links they do not
 * repeat - where a link repeats a residue's own bond, the dictionary's type wins.
 */
inline vector<Bond> buildBonds(AtomSite& a, const Block& block, const vector<Block>* ccdBlocks = nullptr,
                               bool sanitize = false) {
  const int n = (int)a.n;
  links::Dictionary<Block> dict = linkDictionary(ccdBlocks);
  auto table = [&](const char* cat, const char* col) -> const vector<string>* {
    auto c = block.find(cat);
    if (c == block.end()) return nullptr;
    auto it = c->second.find(col);
    return it == c->second.end() ? nullptr : &it->second;
  };

  // Each residue's bonds: the dictionary's (hydrogens too), overlaid by the file's `_chem_comp_bond`.
  std::map<string, std::map<string, int>> resBonds;
  for (const auto& [res, t] : tables::CCD_TEMPLATES) {
    for (const auto& b : t.bonds) {
      const string x = t.atoms[b[0]].name, y = t.atoms[b[1]].name;
      resBonds[res][x < y ? x + ":" + y : y + ":" + x] = b[2];
    }
  }
  if (const vector<string>* comps = table("chem_comp_bond", "comp_id")) {
    const vector<string>* a1s = table("chem_comp_bond", "atom_id_1");
    const vector<string>* a2s = table("chem_comp_bond", "atom_id_2");
    const vector<string>* orders = table("chem_comp_bond", "value_order");
    const vector<string>* aroms = table("chem_comp_bond", "pdbx_aromatic_flag");
    for (size_t i = 0; a1s && a2s && i < comps->size() && i < a1s->size() && i < a2s->size(); ++i) {
      const string& x = (*a1s)[i];
      const string& y = (*a2s)[i];
      string order = orders && i < orders->size() && !(*orders)[i].empty() ? (*orders)[i] : "SING";
      string arom = aroms && i < aroms->size() && !(*aroms)[i].empty() ? (*aroms)[i] : "N";
      for (char& ch : order) ch = (char)toupper((unsigned char)ch);
      for (char& ch : arom) ch = (char)toupper((unsigned char)ch);
      auto it = tables::COMP_BOND_ORDER_TO_TYPE.find(order + ":" + arom);
      resBonds[(*comps)[i]][x < y ? x + ":" + y : y + ":" + x] =
          it == tables::COMP_BOND_ORDER_TO_TYPE.end() ? tables::BT_ANY : it->second;
    }
  }

  const vector<int> starts = residueSegments(a);
  vector<int> atomToRes(a.n, 0);
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    for (int i = starts[r]; i < starts[r + 1]; ++i) atomToRes[i] = (int)r;
  }

  // 1. `_struct_conn`: covalent links and metal coordination at the identity symmetry, an unset
  // order inferred from the two reactants (`infer_link_order`).
  vector<Bond> linkRows;
  if (const vector<string>* types = table("struct_conn", "conn_type_id")) {
    const vector<string>* s1 = table("struct_conn", "ptnr1_symmetry");
    const vector<string>* s2 = table("struct_conn", "ptnr2_symmetry");
    const vector<string>* ord = table("struct_conn", "pdbx_value_order");
    const vector<string>* pAsym[2] = {table("struct_conn", "ptnr1_label_asym_id"), table("struct_conn", "ptnr2_label_asym_id")};
    const vector<string>* pComp[2] = {table("struct_conn", "ptnr1_label_comp_id"), table("struct_conn", "ptnr2_label_comp_id")};
    const vector<string>* pSeq[2] = {table("struct_conn", "ptnr1_label_seq_id"), table("struct_conn", "ptnr2_label_seq_id")};
    const vector<string>* pAuth[2] = {table("struct_conn", "ptnr1_auth_seq_id"), table("struct_conn", "ptnr2_auth_seq_id")};
    const vector<string>* pAtom[2] = {table("struct_conn", "ptnr1_label_atom_id"), table("struct_conn", "ptnr2_label_atom_id")};
    struct AtomKey {
      std::string_view ch, res, atom;
      int seq;
      bool operator==(const AtomKey& o) const { return seq == o.seq && ch == o.ch && res == o.res && atom == o.atom; }
    };
    struct AtomKeyHash {
      size_t operator()(const AtomKey& k) const {
        size_t h = std::hash<std::string_view>{}(k.ch);
        h ^= std::hash<std::string_view>{}(k.res) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<std::string_view>{}(k.atom) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.seq) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
      }
    };
    std::unordered_map<AtomKey, int, AtomKeyHash> lastAtomIdx;
    bool builtIndex = false;
    for (size_t row = 0; row < types->size(); ++row) {
      if ((*types)[row] != "covale" && (*types)[row] != "metalc") continue;   // add_bond_types_from_struct_conn, both presets
      if (s1 && row < s1->size() && (*s1)[row] != "1_555") continue;
      if (s2 && row < s2->size() && (*s2)[row] != "1_555") continue;
      if (!builtIndex) {
        lastAtomIdx.reserve((size_t)n);
        // Last match wins, matching the original forward scan.
        for (int i = 0; i < n; ++i) lastAtomIdx[{a.chainId[i], a.resName[i], a.atomName[i], a.resId[i]}] = i;
        builtIndex = true;
      }
      int found[2] = {-1, -1};
      for (int p = 0; p < 2; ++p) {
        static const string EMPTY_S;
        const string& asym = pAsym[p] && row < pAsym[p]->size() ? (*pAsym[p])[row] : EMPTY_S;
        const string& comp = pComp[p] && row < pComp[p]->size() ? (*pComp[p])[row] : EMPTY_S;
        const string& lseq = pSeq[p] && row < pSeq[p]->size() ? (*pSeq[p])[row] : EMPTY_S;
        const string& aseq = pAuth[p] && row < pAuth[p]->size() ? (*pAuth[p])[row] : EMPTY_S;
        const string& seq = (lseq == "." && !aseq.empty()) ? aseq : lseq;
        const int seqInt = safeInt(seq, -999999);
        const string& atomName = pAtom[p] && row < pAtom[p]->size() ? (*pAtom[p])[row] : EMPTY_S;
        auto it = lastAtomIdx.find({asym, comp, atomName, seqInt});
        if (it != lastAtomIdx.end()) found[p] = it->second;
      }
      if (found[0] >= 0 && found[1] >= 0 && found[0] != found[1]) {
        int bt;
        if ((*types)[row] == "metalc") bt = tables::BT_COORDINATION;
        else {
          const string o = ord && row < ord->size() ? (*ord)[row] : string("?");
          auto it = tables::STRUCT_CONN_ORDER_TO_TYPE.find(o);
          if (it != tables::STRUCT_CONN_ORDER_TO_TYPE.end()) bt = it->second;
          else if (o == "?" || o == "." || o.empty()) bt = links::inferLinkOrder(a, found[0], found[1], dict, !sanitize);
          else links::refuse("Unsupported struct_conn bond order: '" + o + "'");
        }
        // Chemical preparation needs concrete orders.
        if (sanitize && bt == tables::BT_ANY) bt = tables::BT_SINGLE;
        linkRows.push_back({std::min(found[0], found[1]), std::max(found[0], found[1]), bt});
      }
    }
  }

  // 2. Each residue's own bonds, from the dictionary, merged over the links.
  vector<Bond> residueRows;
  residueRows.reserve((size_t)n);
  std::unordered_set<long long> residuePairs;
  const bool needResiduePairs = !linkRows.empty();
  if (needResiduePairs) residuePairs.reserve((size_t)n);
  string pairKey;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    auto m = resBonds.find(a.resName[s]);
    if (m == resBonds.end()) continue;
    for (int i = s; i < e; ++i) {
      for (int j = i + 1; j < e; ++j) {
        const string& x = a.atomName[i];
        const string& y = a.atomName[j];
        pairKey.clear();
        if (x < y) { pairKey.append(x); pairKey.push_back(':'); pairKey.append(y); }
        else { pairKey.append(y); pairKey.push_back(':'); pairKey.append(x); }
        auto bt = m->second.find(pairKey);
        if (bt == m->second.end()) continue;
        residueRows.push_back({i, j, bt->second});
        if (needResiduePairs) residuePairs.insert((long long)i * n + j);
      }
    }
  }
  links::BondRows merged(n);
  for (const Bond& b : residueRows) merged.add(b.u, b.v, b.type);
  for (const Bond& b : linkRows) if (!residuePairs.count((long long)b.u * n + b.v)) merged.add(b.u, b.v, b.type);
  vector<Bond> current;
  for (const auto& r : merged.list()) current.push_back({r.i, r.j, r.t});

  // 3. `add_polymer_bonds`, merged in front.
  links::BondRows rows(n);
  for (const auto& [u, v] : polymerBondsToAdd(a, current, starts, atomToRes, dict)) rows.add(u, v, tables::BT_SINGLE);
  for (const Bond& b : current) rows.add(b.u, b.v, b.type);
  vector<Bond> bonds;
  for (const auto& r : rows.list()) bonds.push_back({r.i, r.j, r.t});

  // 4. The authored links' products (`resolve_link_chemistry`), then the hydrogens go.
  if (sanitize) {
    vector<std::array<int, 3>> in;
    for (const Bond& b : bonds) in.push_back({b.u, b.v, b.type});
    const links::Product product = links::resolveLinkChemistry(a, dict, in);
    a.charge = product.charge;
    vector<bool> keep(a.n);
    for (size_t i = 0; i < a.n; ++i) keep[i] = product.alive[i] && !links::isHydrogen(a.element[i]);
    vector<int> index(a.n, -1);
    int k = 0;
    for (size_t i = 0; i < a.n; ++i) if (keep[i]) index[i] = k++;
    bonds.clear();
    for (const auto& b : product.bonds) {
      if (keep[b[0]] && keep[b[1]]) bonds.push_back({index[b[0]], index[b[1]], b[2]});
    }
    keepSite(a, keep);
  }

  // 5. Anything touching a metal is a COORDINATION bond, whatever it was.
  for (Bond& b : bonds) {
    string eu = a.element[b.u], ev = a.element[b.v];
    for (char& ch : eu) ch = (char)toupper((unsigned char)ch);
    for (char& ch : ev) ch = (char)toupper((unsigned char)ch);
    if (tables::METAL_ELEMENTS.count(eu) || tables::METAL_ELEMENTS.count(ev)) {
      b.type = tables::BT_COORDINATION;
    }
  }
  return bonds;
}

/**
 * `computeIdAndEntityAnnotations`: the pn-unit, molecule and entity ids, and the instance ids.
 *
 * Three levels, each a connected-component pass over the bonds plus a Weisfeiler-Lehman hash that
 * decides which instances are the SAME entity - two chains with the same residues in the same
 * arrangement get one id, which is what makes a homodimer a homodimer.
 *
 * 🔴 COORDINATION BONDS ARE EXCLUDED EVERYWHERE HERE. A metal touching two chains does not make
 * them one molecule, and leaving them in merges a protein with whatever its zinc also touches.
 *
 * 🔴 AND THE SORT IS NUMERIC WHERE THE COLUMN IS. `molecule_id` and `res_id` are numbers and
 * `chain_id` and `pn_unit_id` are strings; sorting the numeric ones as text puts 10 before 9 and
 * renumbers every entity past the ninth.
 */
struct Ids {
  vector<string> pnUnitId, chainIid, pnUnitIid;
  vector<int> moleculeId, chainEntity, pnUnitEntity, moleculeEntity, moleculeIid;
};

inline Ids computeIds(const AtomSite& a, const vector<Bond>& bonds) {
  const int n = (int)a.n;
  Ids out;
  if (n == 0) return out;
  vector<std::pair<int, int>> links;
  for (const Bond& b : bonds) {
    if (b.type != tables::BT_COORDINATION) links.push_back({b.u, b.v});
  }

  // 1. pn_unit_id: the chain, with connected NON-POLYMER chains merged into one comma-joined name.
  out.pnUnitId = a.chainId;
  {
    vector<string> nonPoly;
    for (int i = 0; i < n; ++i) {
      if (!a.isPolymer[i] &&
          std::find(nonPoly.begin(), nonPoly.end(), a.chainId[i]) == nonPoly.end()) {
        nonPoly.push_back(a.chainId[i]);
      }
    }
    std::sort(nonPoly.begin(), nonPoly.end());
    if (!nonPoly.empty()) {
      std::map<string, int> idx;
      for (size_t k = 0; k < nonPoly.size(); ++k) idx[nonPoly[k]] = (int)k;
      vector<std::set<int>> adj(nonPoly.size());
      for (size_t k = 0; k < nonPoly.size(); ++k) adj[k].insert((int)k);
      for (const auto& [u, v] : links) {
        if (a.isPolymer[u] || a.isPolymer[v]) continue;
        auto cu = idx.find(a.chainId[u]), cv = idx.find(a.chainId[v]);
        if (cu == idx.end() || cv == idx.end() || cu->second == cv->second) continue;
        adj[cu->second].insert(cv->second);
        adj[cv->second].insert(cu->second);
      }
      vector<uint8_t> seen(nonPoly.size(), 0);
      for (size_t i = 0; i < nonPoly.size(); ++i) {
        if (seen[i]) continue;
        vector<string> comp;
        vector<int> queue{(int)i};
        seen[i] = 1;
        for (size_t q = 0; q < queue.size(); ++q) {
          comp.push_back(nonPoly[queue[q]]);
          for (int nb : adj[queue[q]]) {
            if (!seen[nb]) { seen[nb] = 1; queue.push_back(nb); }
          }
        }
        vector<string> sorted = comp;
        std::sort(sorted.begin(), sorted.end());
        string joined;
        for (size_t k = 0; k < sorted.size(); ++k) joined += (k ? "," : "") + sorted[k];
        std::set<string> members(comp.begin(), comp.end());
        for (int k = 0; k < n; ++k) if (members.count(a.chainId[k])) out.pnUnitId[k] = joined;
      }
    }
  }

  // 2. molecule_id: the connected components of the pn-units.
  {
    vector<string> units;
    for (int i = 0; i < n; ++i) {
      if (std::find(units.begin(), units.end(), out.pnUnitId[i]) == units.end()) {
        units.push_back(out.pnUnitId[i]);
      }
    }
    std::sort(units.begin(), units.end());
    std::map<string, int> idx;
    for (size_t k = 0; k < units.size(); ++k) idx[units[k]] = (int)k;
    vector<std::set<int>> adj(units.size());
    for (size_t k = 0; k < units.size(); ++k) adj[k].insert((int)k);
    for (const auto& [u, v] : links) {
      const int pu = idx[out.pnUnitId[u]], pv = idx[out.pnUnitId[v]];
      if (pu == pv) continue;
      adj[pu].insert(pv);
      adj[pv].insert(pu);
    }
    std::map<string, int> unitToMol;
    vector<uint8_t> seen(units.size(), 0);
    int counter = 0;
    for (size_t i = 0; i < units.size(); ++i) {
      if (seen[i]) continue;
      vector<int> queue{(int)i};
      seen[i] = 1;
      for (size_t q = 0; q < queue.size(); ++q) {
        unitToMol[units[queue[q]]] = counter;
        for (int nb : adj[queue[q]]) {
          if (!seen[nb]) { seen[nb] = 1; queue.push_back(nb); }
        }
      }
      ++counter;
    }
    out.moleculeId.assign(n, 0);
    for (int i = 0; i < n; ++i) out.moleculeId[i] = unitToMol[out.pnUnitId[i]];
  }

  // 3. The entity at each level: a Weisfeiler-Lehman hash over the level below.
  auto levelEntities = [&](const vector<string>& level, bool levelNumeric,
                           const vector<string>& lowerId, bool lowerNumeric,
                           const vector<string>& lowerEntity, bool includeInterBonds) {
    auto less = [](bool numeric) {
      return [numeric](const string& x, const string& y) {
        return numeric ? atof(x.c_str()) < atof(y.c_str()) : x < y;
      };
    };
    std::unordered_map<std::string_view, vector<int>> membersByInst;
    vector<string> instances;
    for (int i = 0; i < n; ++i) {
      auto [it, inserted] = membersByInst.try_emplace(level[i]);
      if (inserted) instances.push_back(level[i]);
      it->second.push_back(i);
    }
    std::sort(instances.begin(), instances.end(), less(levelNumeric));
    std::unordered_map<string, int> hashToEntity;
    int next = 0;
    vector<int> result(n, 0);
    vector<int> instOfAtom(n, -1);
    for (size_t ii = 0; ii < instances.size(); ++ii) {
      for (int g : membersByInst[instances[ii]]) instOfAtom[g] = (int)ii;
    }
    vector<vector<std::pair<int, int>>> linksByInst(instances.size());
    for (const auto& [u, v] : links) {
      const int iu = instOfAtom[u];
      if (iu >= 0 && iu == instOfAtom[v]) linksByInst[iu].push_back({u, v});
    }
    for (size_t ii = 0; ii < instances.size(); ++ii) {
      const vector<int>& members = membersByInst[instances[ii]];
      std::unordered_set<std::string_view> seenNodes;
      seenNodes.reserve(members.size());
      vector<string> nodes;
      for (int g : members) {
        if (seenNodes.emplace(lowerId[g]).second) nodes.push_back(lowerId[g]);
      }
      std::sort(nodes.begin(), nodes.end(), less(lowerNumeric));
      std::unordered_map<std::string_view, int> nodeIdx;
      nodeIdx.reserve(nodes.size());
      for (size_t k = 0; k < nodes.size(); ++k) nodeIdx[nodes[k]] = (int)k;
      vector<string> labels(nodes.size());
      vector<uint8_t> hasLabel(nodes.size(), 0);
      for (int g : members) {
        const int k = nodeIdx[lowerId[g]];
        if (!hasLabel[k]) { labels[k] = lowerEntity[g]; hasLabel[k] = 1; }
      }
      vector<std::set<int>> adj(nodes.size());
      for (size_t k = 0; k < nodes.size(); ++k) adj[k].insert((int)k);
      vector<string> inter;
      for (const auto& [u, v] : linksByInst[ii]) {
        const int nu = nodeIdx[lowerId[u]], nv = nodeIdx[lowerId[v]];
        if (nu == nv) continue;
        adj[nu].insert(nv);
        adj[nv].insert(nu);
        if (includeInterBonds) {
          const string t1 = lowerEntity[u] + ":" + std::to_string(a.resId[u]) + ":" +
                            a.resName[u] + ":" + a.atomName[u];
          const string t2 = lowerEntity[v] + ":" + std::to_string(a.resId[v]) + ":" +
                            a.resName[v] + ":" + a.atomName[v];
          inter.push_back(t1 < t2 ? t1 + "|" + t2 : t2 + "|" + t1);
        }
      }
      vector<string> cur = labels;
      for (int iter = 0; iter < 3; ++iter) {
        vector<string> nextLabels(nodes.size());
        for (size_t k = 0; k < nodes.size(); ++k) {
          vector<string> nb;
          nb.reserve(adj[k].size());
          for (int j : adj[k]) nb.push_back(cur[j]);
          std::sort(nb.begin(), nb.end());
          string joined;
          for (size_t q = 0; q < nb.size(); ++q) { if (q) joined.push_back(','); joined += nb[q]; }
          nextLabels[k] = cur[k] + "(" + joined + ")";
        }
        cur = std::move(nextLabels);
      }
      vector<string> sortedLabels = std::move(cur);
      std::sort(sortedLabels.begin(), sortedLabels.end());
      string wl;
      for (size_t k = 0; k < sortedLabels.size(); ++k) { if (k) wl.push_back(';'); wl += sortedLabels[k]; }
      std::map<string, int> counts;
      for (const string& l : labels) counts[l] += 1;
      string countPart;
      bool first = true;
      for (const auto& [label, c] : counts) {
        if (!first) countPart.push_back(',');
        countPart += label; countPart.push_back(':'); countPart += std::to_string(c);
        first = false;
      }
      std::sort(inter.begin(), inter.end());
      string interPart;
      for (size_t k = 0; k < inter.size(); ++k) { if (k) interPart.push_back('&'); interPart += inter[k]; }
      const string hash =
          wl + "_" + std::to_string(nodes.size()) + "_" + countPart + "_" + interPart;
      auto it = hashToEntity.find(hash);
      int eid;
      if (it == hashToEntity.end()) { eid = next++; hashToEntity[hash] = eid; }
      else eid = it->second;
      for (int g : members) result[g] = eid;
    }
    return result;
  };

  auto asText = [](const vector<int>& v) {
    vector<string> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = std::to_string(v[i]);
    return out;
  };
  const vector<string> resIdText = asText(a.resId);
  const vector<string> moleculeIdText = asText(out.moleculeId);
  out.chainEntity = levelEntities(a.chainId, false, resIdText, true, a.resName, false);
  out.pnUnitEntity =
      levelEntities(out.pnUnitId, false, a.chainId, false, asText(out.chainEntity), true);
  out.moleculeEntity =
      levelEntities(moleculeIdText, true, out.pnUnitId, false, asText(out.pnUnitEntity), true);

  // The instance ids. `transformation_id` is "1" throughout for every file this reads.
  out.chainIid.resize(n);
  out.pnUnitIid.resize(n);
  vector<string> molIid(n);
  for (int i = 0; i < n; ++i) {
    out.chainIid[i] = a.chainId[i] + "_1";
    string joined;
    size_t from = 0;
    const string& p = out.pnUnitId[i];
    while (from <= p.size()) {
      const size_t comma = p.find(',', from);
      joined += (from ? "," : "") + p.substr(from, comma == string::npos ? string::npos : comma - from) + "_1";
      if (comma == string::npos) break;
      from = comma + 1;
    }
    out.pnUnitIid[i] = joined;
    molIid[i] = std::to_string(out.moleculeId[i]) + "1";
  }
  vector<string> uniqueMol;
  for (const string& m : molIid) {
    if (std::find(uniqueMol.begin(), uniqueMol.end(), m) == uniqueMol.end()) uniqueMol.push_back(m);
  }
  std::sort(uniqueMol.begin(), uniqueMol.end());
  std::map<string, int> molMap;
  for (size_t k = 0; k < uniqueMol.size(); ++k) molMap[uniqueMol[k]] = (int)k;
  out.moleculeIid.assign(n, 0);
  for (int i = 0; i < n; ++i) out.moleculeIid[i] = molMap[molIid[i]];
  return out;
}

}  // namespace cif
}  // namespace rfd4p
