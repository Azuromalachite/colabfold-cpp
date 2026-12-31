// mmCIF, read natively: the tokeniser, the block reader and the `_atom_site` loop.
//
// Ported from `shared/rfd4p/pipeline/cif.js`'s `tokenizeCif`, `parseCifBlock` and the
// `_atom_site` reader, derived chemistry (`deriveChemistry`), bonds (`buildBonds`) and chain/entity
// ids (`computeIds`) of `parseCifToAtomArray`: both what comes straight out of the file and the
// chemistry derived from it (`is_polymer`, `chem_comp_type`, `atomic_number`, leaving-atom flags,
// id/entity annotations and bonds from the CCD tables).
//
// 🔴 ITS BAR IS THE REFERENCE'S OWN COLUMNS, FIELD BY FIELD - `gate.py`'s `cif` arm dumps what
// `parseCifToAtomArray` produces and compares every column this reads. A reader that is merely
// plausible is the worst kind: a mis-parsed occupancy or a dropped annotation reaches the model as
// a number rather than as an error.
#pragma once
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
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
#include <tuple>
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
  out.reserve(n / 4 + 16);
  const char* const d = text.data();
  size_t i = 0;
  bool atLineStart = true;
  // 0=word char, 1=space/tab, 2=cr/lf, 3='#', 4=quote (' or ")
  static constexpr uint8_t kCharCls[256] = {
    0,0,0,0,0,0,0,0, 0,1,2,0,0,2,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,4,3,0,0,0,4, 0,0,0,0,0,0,0,0,
  };
  // 1 for characters that terminate an unquoted word: ' ', '\t', '\n', '\r'
  static constexpr uint8_t kWordStop[256] = {
    0,0,0,0,0,0,0,0, 0,1,1,0,0,1,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
  };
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
            Token& tok = out.emplace_back();
            tok.value.assign(d + i + 1, end - i - 1);
            tok.quoted = true;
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
    const uint8_t cls = kCharCls[(unsigned char)d[i]];
    if (cls == 1) { atLineStart = false; ++i; continue; }
    if (cls == 2) { atLineStart = true; ++i; continue; }
    atLineStart = false;
    if (cls == 0) {
      size_t j = i + 1;
      while (j < n && kWordStop[(unsigned char)d[j]] == 0) ++j;
      // Only unquoted control words are reserved. Keep block/frame identifiers and values intact.
      const size_t wlen = j - i;
      Token& tok = out.emplace_back();
      tok.value.assign(d + i, wlen);
      tok.quoted = false;
      if (wlen >= 5 && d[i + 4] == '_') {
        if (eqCI(d + i, "data_", 5)) std::memcpy(tok.value.data(), "data_", 5);
        else if (eqCI(d + i, "save_", 5)) std::memcpy(tok.value.data(), "save_", 5);
        else if (wlen == 5 && eqCI(d + i, "loop_", 5)) std::memcpy(tok.value.data(), "loop_", 5);
        else if (wlen == 5 && eqCI(d + i, "stop_", 5)) std::memcpy(tok.value.data(), "stop_", 5);
      } else if (wlen == 7 && d[i + 6] == '_' && eqCI(d + i, "global_", 7)) {
        std::memcpy(tok.value.data(), "global_", 7);
      }
      i = j;
      continue;
    }
    if (cls == 3) {
      const char* nl = (const char*)std::memchr(d + i, '\n', n - i);
      const char* cr = (const char*)std::memchr(d + i, '\r', nl ? (size_t)(nl - (d + i)) : (n - i));
      if (cr) i = (size_t)(cr - d);
      else if (nl) i = (size_t)(nl - d);
      else i = n;
      continue;
    }
    // cls == 4: quoted token (' or ")
    const char quote = d[i];
    size_t j = i + 1;
    while (j < n) {
      const char* q = (const char*)std::memchr(d + j, quote, n - j);
      if (!q) { j = n; break; }
      j = (size_t)(q - d);
      const char next = j + 1 < n ? d[j + 1] : ' ';
      if (next == ' ' || next == '\t' || next == '\n' || next == '\r') break;
      ++j;
    }
    if (strict && j == n) throw std::runtime_error("Unterminated CIF quoted value");
    Token& tok = out.emplace_back();
    tok.value.assign(d + i + 1, j - i - 1);
    tok.quoted = true;
    i = j < n ? j + 1 : n;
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
  const size_t n = tokens.size();
  Token* const tp = tokens.data();
  for (size_t k = 0; k < n; ++k) {
    const Token& t = tp[k];
    if (t.quoted || t.value.size() < 5) continue;
    const char* p = t.value.data();
    if (p[4] != '_' || p[0] != 'd' || std::memcmp(p, "data_", 5) != 0) continue;
    if (seenData) links::refuse("multiple data_ blocks: split the mmCIF before reading a single structure");
    seenData = true;
  }
  Block block;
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
    const size_t sz = word.size();
    if (sz < 5) return false;
    const char c0 = word[0];
    if (c0 == 'd') return std::memcmp(word.data(), "data_", 5) == 0;
    if (c0 == 's') return std::memcmp(word.data(), "save_", 5) == 0;
    if (c0 == 'g') return sz == 7 && std::memcmp(word.data(), "global_", 7) == 0;
    return false;
  };
  auto isLoopEnd = [&](const Token& t) {
    if (t.quoted || t.value.empty()) return false;
    const char c0 = t.value[0];
    if (c0 == '_') return true;
    const size_t sz = t.value.size();
    if (sz < 5) return false;
    if (c0 == 'l') return sz == 5 && std::memcmp(t.value.data(), "loop_", 5) == 0;
    if (c0 == 's') return (sz == 5 && std::memcmp(t.value.data(), "stop_", 5) == 0) || std::memcmp(t.value.data(), "save_", 5) == 0;
    if (c0 == 'd') return std::memcmp(t.value.data(), "data_", 5) == 0;
    if (c0 == 'g') return sz == 7 && std::memcmp(t.value.data(), "global_", 7) == 0;
    return false;
  };
  vector<vector<string>*> colPtrs;
  while (i < n) {
    const Token& tok = tp[i];
    if (!tok.quoted && boundary(tok.value)) { fields.clear(); ++i; continue; }
    if (!tok.quoted && tok.value.size() == 5 && std::memcmp(tok.value.data(), "loop_", 5) == 0) {
      ++i;
      colPtrs.clear();
      while (i < n && !tp[i].quoted && !tp[i].value.empty() && tp[i].value[0] == '_') {
        string cat, col;
        split(tp[i].value, cat, col);
        colPtrs.push_back(&block[cat][col]);
        ++i;
      }
      const size_t ncols = colPtrs.size();
      if (!ncols) continue;
      // Count loop values once so column vectors can reserve exact capacity.
      size_t end = i;
      while (end < n && !isLoopEnd(tp[end])) ++end;
      const size_t nrows = (end - i + ncols - 1) / ncols;
      vector<string>** const cols = colPtrs.data();
      for (size_t c = 0; c < ncols; ++c) cols[c]->reserve(cols[c]->size() + nrows);
      for (; i + ncols <= end; i += ncols) {
        for (size_t c = 0; c < ncols; ++c) {
          cols[c]->push_back(std::move(tp[i + c].value));
        }
      }
      for (size_t c = 0; i < end; ++c, ++i) {
        cols[c]->push_back(std::move(tp[i].value));
      }
      continue;
    }
    if (!tok.quoted && !tok.value.empty() && tok.value[0] == '_') {
      string cat, col;
      split(tok.value, cat, col);
      auto& dst = block[cat][col];
      dst.clear();
      dst.push_back(i + 1 < n ? std::move(tp[i + 1].value) : string());
      i += 2;
      continue;
    }
    ++i;
  }
  return block;
}

// Single-pass streaming block parser: zero intermediate vector<Token> and zero per-cell std::map lookups.
inline Block parseBlock(const string& text, bool strict = false) {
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
        if (!closed) {
          if (strict) throw std::runtime_error("Unterminated CIF multiline value");
          pos = n;
          return false;
        }
        return true;
      }
      const char ch = data[pos];
      if (ch == '\n' || ch == '\r') { atLineStart = true; ++pos; continue; }
      if (ch == ' ' || ch == '\t') { atLineStart = false; ++pos; continue; }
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
        if (strict && j == n) throw std::runtime_error("Unterminated CIF quoted value");
        tv.sv = std::string_view(data + pos + 1, j - pos - 1);
        tv.quoted = true;
        pos = j < n ? j + 1 : n;
        return true;
      }
      size_t j = pos;
      while (j < n) {
        const char c = data[j];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') break;
        ++j;
      }
      tv.sv = std::string_view(data + pos, j - pos);
      tv.quoted = false;
      pos = j;
      if (tv.sv.size() >= 5 && tv.sv[4] == '_') {
        if (eqCI(tv.sv.data(), "data_", 5)) {
          tv.isData = true;
          if (!strict) {
            if (seenData) links::refuse("multiple data_ blocks: split the mmCIF before reading a single structure");
            seenData = true;
          }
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
  std::unordered_set<std::string_view> strictFields;
  auto split = [&](std::string_view name, string& cat, string& col) {
    const size_t dot = name.find('.');
    if (strict && (dot == std::string_view::npos || !strictFields.emplace(name).second))
      throw std::runtime_error("Invalid or duplicate CIF field " + string(name));
    cat = dataName(string(name.substr(1, dot == std::string_view::npos ? std::string_view::npos : dot - 1)));
    col = dot == std::string_view::npos ? string() : string(name.substr(dot + 1));
    // The standalone input adapter uses the chain ID itself as a key here.
    if (cat != "msa_paths_by_chain_id") col = dataName(col);
    if (!fields.emplace(cat, asciiLower(col)).second) throw std::runtime_error("Duplicate CIF field " + string(name));
  };

  vector<vector<string>*> colPtrs;
  // 0=word char, 1=space/tab, 2=cr/lf, 3='#', 4=quote (' or ")
  static constexpr uint8_t kLineCls[256] = {
    0,0,0,0,0,0,0,0, 0,1,2,0,0,2,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,4,3,0,0,0,4, 0,0,0,0,0,0,0,0,
  };
  static constexpr uint8_t kWordEnd[256] = {
    0,0,0,0,0,0,0,0, 0,1,1,0,0,1,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
  };
  auto estimateLoopRows = [&](size_t startPos) -> size_t {
    size_t rowsEst = 0;
    size_t p = startPos;
    while (p < n) {
      if (data[p] == ';') break;
      size_t q = p;
      while (q < n && (data[q] == ' ' || data[q] == '\t')) ++q;
      if (q < n) {
        const char ch = data[q];
        if (ch == '_') break;
        if (ch == 'l' || ch == 'L' || ch == 's' || ch == 'S' || ch == 'd' || ch == 'D' || ch == 'g' || ch == 'G') {
          if ((q + 5 <= n && data[q + 4] == '_') || (q + 7 <= n && data[q + 6] == '_')) break;
        }
        if (ch != '\n' && ch != '\r' && ch != '#') ++rowsEst;
      }
      const char* nl = (const char*)std::memchr(data + q, '\n', n - q);
      if (!nl) break;
      p = (size_t)(nl - data) + 1;
    }
    return rowsEst;
  };
  size_t blocks = 0;
  TokView cur;
  bool hasCur = nextToken(cur);
  while (hasCur) {
    if (!cur.quoted && cur.isData) {
      ++blocks;
      fields.clear();
      hasCur = nextToken(cur);
      continue;
    }
    if (strict) {
      if (!blocks) throw std::runtime_error("Expected a CIF data block before " + string(cur.sv));
    } else if (cur.isBoundary()) {
      fields.clear();
      hasCur = nextToken(cur);
      continue;
    }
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
      if (!ncols) {
        if (strict) throw std::runtime_error("Incomplete CIF loop");
        continue;
      }
      size_t valCount = 0;
      if (hasCur && !cur.isLoopStop()) {
        const size_t maxTokens = (n - pos) / 2 + 2;
        const size_t maxRows = (maxTokens - 1) / ncols + 1;
        const size_t estRows = std::min(estimateLoopRows(pos) + 1, maxRows);
        vector<string>** const cols = colPtrs.data();
        for (size_t c = 0; c < ncols; ++c) cols[c]->reserve(cols[c]->size() + estRows);
        std::string_view fastRow[64];
        while (hasCur && !cur.isLoopStop()) {
          for (size_t c = 0; c < ncols && hasCur && !cur.isLoopStop(); ++c) {
            cols[c]->emplace_back(cur.sv);
            ++valCount;
            if (c + 1 < ncols) {
              hasCur = nextToken(cur);
            } else {
              // Fast-path subsequent complete plain unquoted loop rows directly from the buffer.
              while (ncols <= 64 && pos < n) {
                size_t p = pos;
                bool ls = atLineStart;
                while (p < n && (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n')) {
                  if (data[p] == '\n' || data[p] == '\r') ls = true;
                  ++p;
                }
                if (p >= n || !ls || data[p] == ';') break;
                const char* nl = (const char*)std::memchr(data + p, '\n', n - p);
                const size_t lineEnd = nl ? (size_t)(nl - data) : n;
                size_t q = p;
                size_t cnt = 0;
                bool plainOk = true;
                while (q < lineEnd) {
                  const uint8_t cls = kLineCls[(unsigned char)data[q]];
                  if (cls == 1) { ++q; continue; }
                  if (cls == 2) {
                    if (q + 1 == lineEnd) { ++q; continue; }
                    plainOk = false;
                    break;
                  }
                  if (cls >= 3) { plainOk = false; break; }
                  size_t e = q + 1;
                  while (e < lineEnd && kWordEnd[(unsigned char)data[e]] == 0) ++e;
                  const size_t wlen = e - q;
                  if (data[q] == '_' || (wlen >= 5 && data[q + 4] == '_') || (wlen == 7 && data[q + 6] == '_') || cnt >= ncols) {
                    plainOk = false;
                    break;
                  }
                  fastRow[cnt++] = std::string_view(data + q, wlen);
                  q = e;
                }
                if (!plainOk || cnt != ncols) break;
                for (size_t fc = 0; fc < ncols; ++fc) cols[fc]->emplace_back(fastRow[fc]);
                valCount += ncols;
                pos = nl ? lineEnd + 1 : n;
                atLineStart = nl != nullptr;
              }
              hasCur = nextToken(cur);
            }
          }
        }
      }
      if (strict && (valCount == 0 || valCount % ncols != 0))
        throw std::runtime_error("Incomplete CIF loop");
      continue;
    }
    if (!cur.quoted && !cur.sv.empty() && cur.sv[0] == '_') {
      string cat, col;
      split(cur.sv, cat, col);
      auto& dst = block[cat][col];
      dst.clear();
      TokView val;
      if (nextToken(val)) {
        if (strict && val.isLoopStop())
          throw std::runtime_error("Missing CIF value for " + string(cur.sv));
        dst.push_back(normalizeUnquoted(val));
        hasCur = nextToken(cur);
      } else {
        if (strict) throw std::runtime_error("Missing CIF value for " + string(cur.sv));
        dst.emplace_back();
        hasCur = false;
      }
      continue;
    }
    if (strict) throw std::runtime_error("Unexpected CIF token " + string(cur.sv));
    hasCur = nextToken(cur);
  }
  if (strict && blocks != 1) throw std::runtime_error("Folding input must contain exactly one CIF data block");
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
  const char* p = s.data();
  const size_t sz = s.size();
  if (sz <= 10) {
    size_t i = 0;
    bool neg = false;
    if (p[0] == '-') { neg = true; i = 1; }
    if (i < sz && sz - i <= 9) {
      int acc = 0;
      bool allDigits = true;
      for (; i < sz; ++i) {
        const unsigned d = (unsigned)(unsigned char)(p[i] - '0');
        if (d > 9u) { allDigits = false; break; }
        acc = acc * 10 + (int)d;
      }
      if (allDigits) return neg ? -acc : acc;
    }
  }
  int iv = 0;
  const char* e = p + sz;
  auto res = std::from_chars(p, e, iv);
  if (res.ec == std::errc{} && res.ptr == e) return iv;
  errno = 0;
  char* end = nullptr;
  const long lv = strtol(s.c_str(), &end, 10);
  if (end == s.c_str() || errno == ERANGE || lv < INT_MIN || lv > INT_MAX) return fallback;
  return (int)lv;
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
inline uint64_t packAtomKey7(std::string_view s) {
  const size_t n = s.size();
  if (n > 7) return 0;
  uint64_t k = (uint64_t)(n + 1) << 56;
  for (size_t i = 0; i < n; ++i) k |= (uint64_t)(unsigned char)s[i] << (8 * i);
  return k;
}

inline int compBondTypeFast(std::string_view orderRaw, std::string_view aromRaw) {
  const std::string_view o = orderRaw.empty() ? std::string_view("SING") : orderRaw;
  const std::string_view a = aromRaw.empty() ? std::string_view("N") : aromRaw;
  if (o.size() != 4 || a.size() != 1) return tables::BT_ANY;
  const char a0 = (a[0] >= 'a' && a[0] <= 'z') ? (char)(a[0] - 32) : a[0];
  if (a0 != 'N' && a0 != 'Y') return tables::BT_ANY;
  auto up = [](char c) -> char { return (c >= 'a' && c <= 'z') ? (char)(c - 32) : c; };
  const uint32_t tag = ((uint32_t)(unsigned char)up(o[0]) << 24) |
                       ((uint32_t)(unsigned char)up(o[1]) << 16) |
                       ((uint32_t)(unsigned char)up(o[2]) << 8) |
                       (uint32_t)(unsigned char)up(o[3]);
  constexpr uint32_t kSING = ((uint32_t)'S' << 24) | ((uint32_t)'I' << 16) | ((uint32_t)'N' << 8) | 'G';
  constexpr uint32_t kDOUB = ((uint32_t)'D' << 24) | ((uint32_t)'O' << 16) | ((uint32_t)'U' << 8) | 'B';
  constexpr uint32_t kTRIP = ((uint32_t)'T' << 24) | ((uint32_t)'R' << 16) | ((uint32_t)'I' << 8) | 'P';
  constexpr uint32_t kQUAD = ((uint32_t)'Q' << 24) | ((uint32_t)'U' << 16) | ((uint32_t)'A' << 8) | 'D';
  constexpr uint32_t kAROM = ((uint32_t)'A' << 24) | ((uint32_t)'R' << 16) | ((uint32_t)'O' << 8) | 'M';
  if (a0 == 'N') {
    if (tag == kSING) return tables::BT_SINGLE;
    if (tag == kDOUB) return tables::BT_DOUBLE;
    if (tag == kTRIP) return tables::BT_TRIPLE;
    if (tag == kQUAD) return tables::BT_QUADRUPLE;
    if (tag == kAROM) return tables::BT_AROMATIC;
  } else {
    if (tag == kSING) return tables::BT_AROMATIC_SINGLE;
    if (tag == kDOUB) return tables::BT_AROMATIC_DOUBLE;
    if (tag == kTRIP) return tables::BT_AROMATIC_TRIPLE;
    if (tag == kAROM) return tables::BT_AROMATIC;
  }
  return tables::BT_ANY;
}

struct StdAromaticSet {
  std::unordered_set<uint64_t> packed;
  std::unordered_set<string> wide;
  bool contains(const string& atomName) const {
    if (const uint64_t pk = packAtomKey7(atomName)) return packed.count(pk) != 0;
    return wide.count(atomName) != 0;
  }
};

inline const std::unordered_map<string, StdAromaticSet>& staticStdAromaticByRes() {
  static const auto tbl = [] {
    std::unordered_map<string, StdAromaticSet> m;
    for (const string& entry : tables::STD_RESIDUE_AROMATIC) {
      const size_t colon = entry.find(':');
      if (colon == string::npos) continue;
      const string res = entry.substr(0, colon);
      const string atom = entry.substr(colon + 1);
      auto& s = m[res];
      if (const uint64_t pk = packAtomKey7(atom)) s.packed.insert(pk);
      else s.wide.insert(atom);
    }
    return m;
  }();
  return tbl;
}

inline void deriveChemistry(AtomSite& a, const Block& block) {
  auto table = [&](const char* cat, const char* col) -> const vector<string>* {
    auto c = block.find(cat);
    if (c == block.end()) return nullptr;
    auto it = c->second.find(col);
    return it == c->second.end() ? nullptr : &it->second;
  };
  // `_chem_comp.type`, by component id.
  std::unordered_map<std::string_view, string> compType;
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
  // `_chem_comp_atom`, grouped by `comp_id` with packed uint64_t atom keys (bits: 1=hasAr, 2=isAr, 4=hasLv, 8=isLv).
  struct CompAtomFlags {
    std::unordered_map<uint64_t, uint8_t> packed;
    std::unordered_map<std::string_view, uint8_t> wide;
    uint8_t lookup(const string& atomName) const {
      if (const uint64_t pk = packAtomKey7(atomName)) {
        auto it = packed.find(pk);
        return it == packed.end() ? 0 : it->second;
      }
      auto it = wide.find(atomName);
      return it == wide.end() ? 0 : it->second;
    }
  };
  std::unordered_map<std::string_view, CompAtomFlags> ccaByComp;
  if (const vector<string>* cids = table("chem_comp_atom", "comp_id")) {
    const vector<string>* aids = table("chem_comp_atom", "atom_id");
    const vector<string>* aroms = table("chem_comp_atom", "pdbx_aromatic_flag");
    const vector<string>* leavs = table("chem_comp_atom", "pdbx_leaving_atom_flag");
    std::string_view prevCid;
    CompAtomFlags* prevFlags = nullptr;
    for (size_t i = 0; aids && i < cids->size() && i < aids->size(); ++i) {
      // An unset flag says nothing: a raw RCSB file's `_chem_comp_atom` has no flag columns, and
      // a fetched entry merged into it pads them with '?'.
      auto flag = [](const vector<string>* v, size_t idx) { return v && idx < v->size() && ((*v)[idx] == "Y" || (*v)[idx] == "N"); };
      const bool hasAr = flag(aroms, i), hasLv = flag(leavs, i);
      if (!hasAr && !hasLv) continue;
      const std::string_view cid = (*cids)[i];
      if (!prevFlags || cid != prevCid) {
        prevCid = cid;
        prevFlags = &ccaByComp[cid];
      }
      uint8_t& slot = [&]() -> uint8_t& {
        if (const uint64_t pk = packAtomKey7((*aids)[i])) return prevFlags->packed[pk];
        return prevFlags->wide[(*aids)[i]];
      }();
      if (hasAr) slot = (uint8_t)((slot & ~3u) | 1u | ((*aroms)[i] == "Y" ? 2u : 0u));
      if (hasLv) slot = (uint8_t)((slot & ~12u) | 4u | ((*leavs)[i] == "Y" ? 8u : 0u));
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
  const bool hasCca = !ccaByComp.empty();
  const auto& stdAromTbl = staticStdAromaticByRes();
  string up;
  up.reserve(4);
  std::string_view prevRes;
  bool havePrevRes = false;
  bool prevIsAA = false, prevIsDNA = false, prevIsRNA = false;
  const CompAtomFlags* prevCca = nullptr;
  const StdAromaticSet* prevStdArom = nullptr;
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
      if (hasCca) {
        auto it = ccaByComp.find(rn);
        prevCca = it == ccaByComp.end() ? nullptr : &it->second;
      } else {
        prevCca = nullptr;
      }
      auto sa = stdAromTbl.find(rn);
      prevStdArom = sa == stdAromTbl.end() ? nullptr : &sa->second;
      auto ct = compType.find(rn);
      if (ct != compType.end()) prevCompType = ct->second;
      else if (rn == "GLY") prevCompType = "PEPTIDE LINKING";
      else if (prevIsAA) prevCompType = "L-PEPTIDE LINKING";
      else if (prevIsDNA) prevCompType = "DNA LINKING";
      else if (prevIsRNA) prevCompType = "RNA LINKING";
      else prevCompType = "NON-POLYMER";
    }
    const uint8_t flags = prevCca ? prevCca->lookup(an) : 0;
    if (flags & 1u) {
      a.isAromatic[k] = (flags & 2u) ? 1 : 0;
    } else if (prevStdArom) {
      a.isAromatic[k] = prevStdArom->contains(an) ? 1 : 0;
    }
    if (flags & 4u) {
      a.isLeavingAtom[k] = (flags & 8u) ? 1 : 0;
    } else {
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
  std::unordered_map<std::string_view, int> byChain;
  std::string_view prevChain;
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
  bool anyNonDefaultAlt = false;
  if (altIds) {
    const size_t altSz = std::min(rows, altIds->size());
    for (size_t i = 0; i < altSz; ++i) {
      if (!isDefaultAlt((*altIds)[i])) { anyNonDefaultAlt = true; break; }
    }
  }
  if (anyNonDefaultAlt) {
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
  if (!anyNonDefaultAlt && (!modelNums || modelNums->empty())) {
    selected.resize(rows);
    for (size_t i = 0; i < rows; ++i) selected[i] = i;
  } else {
    for (size_t i = 0; i < rows; ++i) {
      if (modelNums && !modelNums->empty() && atRef(modelNums, i) != firstModel) continue;
      const string& alt = anyNonDefaultAlt ? atRef(altIds, i) : DEFAULT_ALT;
      if (anyNonDefaultAlt && !isDefaultAlt(alt)) {
        auto it = chosenAlt.find(chainOf(i));
        if (it == chosenAlt.end() || it->second != alt) continue;
      }
      selected.push_back(i);
    }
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

inline Annotations readAnnotations(const AtomSite& a, const Block& block,
                                   const vector<size_t>& selected) {
  Annotations out;
  auto cat = block.find("atom_site");
  if (cat == block.end()) return out;
  // An older file keeps a one-value annotation in a `loop_` of its own, keyed by `idx0`: promote it
  // into a local overlay instead of deep-copying the entire mmCIF `Block`.
  std::map<string, vector<string>> promoted;
  for (const auto& [name, loop] : block) {
    const bool annotation = name.rfind("condition_", 0) == 0 || name.rfind("annotation_", 0) == 0;
    if (!annotation || loop.size() != 2 || !loop.count("idx0") || !loop.count("val0")) continue;
    const vector<string>& idx0 = loop.at("idx0");
    const vector<string>& val0 = loop.at("val0");
    vector<string>& column = promoted[name];
    if (auto ex = cat->second.find(name); ex != cat->second.end()) column = ex->second;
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
  }
  static const string EMPTY_S;
  const size_t nSel = selected.size();
  auto consume1Body = [&](const string& name, const vector<string>& values) {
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
    } else if (name == "condition_cath-label_1_residue" && (!block.count(name) || promoted.count(name))) {
      derived = {"str", 1, 0, "x.x.x.x"};
      spec = &derived;
    }
    if (!spec || spec->cols != 1 || nSel == 0) return;
    const size_t vSize = values.size();
    const char* const type = spec->type;
    if (name == "annotation_src-atom-index_1_atom") {
      vector<int>& dst = out.ints[name];
      dst.reserve(dst.size() + nSel);
      for (size_t k = 0; k < nSel; ++k) {
        const size_t row = selected[k];
        dst.push_back(basepairIndex(row < vSize ? values[row] : EMPTY_S));
      }
    } else if (std::strcmp(type, "int") == 0) {
      const int fb = (int)spec->fallback;
      vector<int>& dst = out.ints[name];
      dst.reserve(dst.size() + nSel);
      for (size_t k = 0; k < nSel; ++k) {
        const size_t row = selected[k];
        dst.push_back(safeInt(row < vSize ? values[row] : EMPTY_S, fb));
      }
    } else if (std::strcmp(type, "bool") == 0) {
      const bool fb = spec->fallback != 0;
      vector<int>& dst = out.ints[name];
      dst.reserve(dst.size() + nSel);
      for (size_t k = 0; k < nSel; ++k) {
        const size_t row = selected[k];
        dst.push_back(safeBool(row < vSize ? values[row] : EMPTY_S, fb) ? 1 : 0);
      }
    } else if (std::strcmp(type, "float") == 0) {
      const double fb = spec->fallback;
      vector<double>& dst = out.floats[name];
      dst.reserve(dst.size() + nSel);
      for (size_t k = 0; k < nSel; ++k) {
        const size_t row = selected[k];
        dst.push_back(safeFloat(row < vSize ? values[row] : EMPTY_S, fb));
      }
    } else {
      const string fbText(spec->text);
      vector<string>& dst = out.strings[name];
      dst.reserve(dst.size() + nSel);
      for (size_t k = 0; k < nSel; ++k) {
        const size_t row = selected[k];
        const string& raw = row < vSize ? values[row] : EMPTY_S;
        dst.push_back(unset(raw) ? fbText : raw);
      }
    }
  };
  const auto& cols = cat->second;
  for (const auto& [name, values] : cols) {
    if (!promoted.empty() && promoted.count(name)) continue;
    consume1Body(name, values);
  }
  for (const auto& [name, values] : promoted) {
    consume1Body(name, values);
  }
  // The three-wide categories, each its own `loop_` keyed by `idx0`.
  for (const auto& [name, spec] : tables::ANNOTATIONS_1BODY) {
    if (spec.cols == 1) continue;
    if (!promoted.empty() && promoted.count(name)) continue;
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
    vector<const vector<string>*> valCols((size_t)spec.cols, nullptr);
    for (int ch = 0; ch < spec.cols; ++ch) valCols[(size_t)ch] = col("val" + std::to_string(ch));
    const bool isInt = std::strcmp(spec.type, "int") == 0;
    const int fbInt = isInt ? (int)spec.fallback : 0;   // (a float column falls back to NaN)
    for (size_t r = 0; r < rows; ++r) {
      const int atomIdx = idx0 ? safeInt((*idx0)[r], -1) : (int)r;
      if (atomIdx < 0 || atomIdx >= (int)a.n) continue;
      double* dst = arr.data() + (size_t)atomIdx * (size_t)spec.cols;
      for (int ch = 0; ch < spec.cols; ++ch) {
        const vector<string>* v = valCols[(size_t)ch];
        const string& raw = v && r < v->size() ? (*v)[r] : EMPTY_S;
        dst[ch] = isInt ? (double)safeInt(raw, fbInt) : safeFloat(raw, spec.fallback);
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
      out.strings["condition_basepair-partners_1_atom"] = std::move(partners);
    }
  }
  // Upstream's read aliases (conditions.py), which its first release's binder inputs are written in.
  for (const char* what : {"hotspot_1_atom", "pistack_1_atom", "hydrophobic_1_atom"}) {
    const string maskKey = string("mask_") + what;
    const auto it = cols.find(maskKey);
    const string condKey = string("condition_") + what;
    if (it == cols.end() || out.ints.count(condKey)) continue;
    vector<int>& flags = out.ints[condKey];
    flags.reserve(flags.size() + nSel);
    for (const size_t row : selected) flags.push_back(row < it->second.size() && safeBool(it->second[row]));
  }
  // The legacy masks, which REPLACE the condition columns they shadow.
  if (auto mi = out.ints.find("mask_index_1_residue"); mi != out.ints.end()) {
    out.ints["condition_index_1_residue"] = std::move(mi->second);
    out.ints.erase(mi);
  }
  if (auto ms = out.ints.find("mask_sequence_1_residue"); ms != out.ints.end()) {
    const vector<int>& mask = ms->second;
    vector<string> seq(a.n);
    auto existing = out.strings.find("condition_sequence_1_residue");
    for (size_t i = 0; i < a.n; ++i) {
      if (!mask[i]) { seq[i] = "<M>"; continue; }
      const bool have = existing != out.strings.end() && existing->second[i] != "<M>";
      seq[i] = have ? existing->second[i] : a.resName[i];
    }
    out.strings["condition_sequence_1_residue"] = std::move(seq);
    out.ints.erase(ms);
  }
  if (auto mc = out.ints.find("mask_coordinate_1_atom"); mc != out.ints.end()) {
    const vector<int>& mask = mc->second;
    vector<double>& crd = out.floats["condition_coordinate_1_atom"];
    const bool hasExisting = crd.size() == a.n * 3;
    vector<double> existing;
    if (hasExisting) existing = std::move(crd);
    crd.assign(a.n * 3, NAN);
    for (size_t i = 0; i < a.n; ++i) {
      if (!mask[i]) continue;
      if (hasExisting) {
        for (int ch = 0; ch < 3; ++ch) crd[i * 3 + ch] = existing[i * 3 + ch];
      } else {
        crd[i * 3] = a.x[i];
        crd[i * 3 + 1] = a.y[i];
        crd[i * 3 + 2] = a.z[i];
      }
    }
    out.ints.erase(mc);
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
  const size_t n = a.n;
  vector<double> degree(n, 0.0);
  vector<uint32_t> degCnt(n, 0);
  for (const Bond& b : bonds) {
    const double w = links::degreeWeight(b.type);
    degree[(size_t)b.u] += w;
    degree[(size_t)b.v] += w;
    if (b.type != tables::BT_COORDINATION) {
      ++degCnt[(size_t)b.u];
      ++degCnt[(size_t)b.v];
    }
  }
  // Flat CSR non-coordination adjacency (2 allocations instead of O(N) std::map<int, vector<int>> nodes).
  vector<uint32_t> off(n + 1, 0);
  for (size_t i = 0; i < n; ++i) off[i + 1] = off[i] + degCnt[i];
  vector<int> adj(off[n]);
  vector<uint32_t> cur(off.begin(), off.end() - 1);
  for (const Bond& b : bonds) {
    if (b.type == tables::BT_COORDINATION) continue;
    adj[cur[(size_t)b.u]++] = b.v;
    adj[cur[(size_t)b.v]++] = b.u;
  }
  auto find = [&](int s, int e, const string& name) {
    for (int i = s; i < e; ++i) if (a.atomName[i] == name) return i;
    return -1;
  };
  auto reaches = [&](int atom, int residue) {
    const uint32_t lo = off[(size_t)atom], hi = off[(size_t)atom + 1];
    for (uint32_t q = lo; q < hi; ++q) if (atomToRes[(size_t)adj[q]] == residue) return true;
    return false;
  };
  vector<std::pair<int, int>> out;
  out.reserve(starts.size());
  for (size_t r = 0; r + 2 < starts.size(); ++r) {
    const int s1 = starts[r], e1 = starts[r + 1], s2 = starts[r + 1], e2 = starts[r + 2];
    if (a.chainId[s1] != a.chainId[s2]) continue;
    if ((int64_t)a.resId[s2] - (int64_t)a.resId[s1] > 1) continue;
    const int ct1 = s1 < (int)a.chainType.size() ? a.chainType[s1] : -1;
    const int ct2 = s2 < (int)a.chainType.size() ? a.chainType[s2] : -1;
    const std::pair<string, string> atoms1 = polymerizationAtoms(a.resName[s1], ct1);
    const std::pair<string, string> atoms2 = polymerizationAtoms(a.resName[s2], ct2);
    if (atoms1.first.empty() || atoms2.second.empty()) continue;
    const int idxIn = find(s2, e2, atoms2.second), idxOut = find(s1, e1, atoms1.first);
    if (idxIn < 0 || idxOut < 0) continue;
    if (reaches(idxOut, (int)r + 1) || reaches(idxIn, (int)r)) continue;
    const int reverseIn = atoms1.second.empty() ? -1 : find(s1, e1, atoms1.second);
    const int reverseOut = atoms2.first.empty() ? -1 : find(s2, e2, atoms2.first);
    if (reverseIn >= 0 && reverseOut >= 0) {
      const uint32_t lo = off[(size_t)reverseIn], hi = off[(size_t)reverseIn + 1];
      bool revHit = false;
      for (uint32_t q = lo; q < hi; ++q) if (adj[q] == reverseOut) { revHit = true; break; }
      if (revHit) continue;
    }
    links::validateInferredPolymerBond(a, idxOut, idxIn, degree, [&](int i) {
      const uint32_t lo = off[(size_t)i], hi = off[(size_t)i + 1];
      for (uint32_t q = lo; q < hi; ++q) if (links::isHydrogen(a.element[(size_t)adj[q]])) return true;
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
    for (size_t i = 0; i < a.n; ++i) {
      if (keep[i]) {
        if (k != i) v[k] = std::move(v[i]);
        ++k;
      }
    }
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
struct ResBondMatrix {
  int numAtoms = 0;
  std::unordered_map<string, int> atomSlot;
  vector<uint64_t> packedKeys;
  vector<int> packedVals;
  uint32_t packedMask = 0;
  vector<int8_t> mat;  // numAtoms x numAtoms, -1 if unbonded else bond type

  void buildPackedIndex() {
    size_t cap = 8;
    while (cap < atomSlot.size() * 2 + 2) cap <<= 1;
    packedKeys.assign(cap, 0);
    packedVals.assign(cap, -1);
    packedMask = (uint32_t)(cap - 1);
    for (const auto& [nm, slot] : atomSlot) {
      const uint64_t pk = packAtomKey7(nm);
      if (!pk) continue;
      uint32_t h = (uint32_t)((pk * 11400714819323198485ULL) >> 32) & packedMask;
      while (packedKeys[h] != 0) h = (h + 1) & packedMask;
      packedKeys[h] = pk;
      packedVals[h] = slot;
    }
  }

  int findSlot(const string& nm) const {
    if (const uint64_t pk = packAtomKey7(nm)) {
      if (!packedKeys.empty()) {
        uint32_t h = (uint32_t)((pk * 11400714819323198485ULL) >> 32) & packedMask;
        while (true) {
          const uint64_t cur = packedKeys[h];
          if (cur == pk) return packedVals[h];
          if (cur == 0) return -1;
          h = (h + 1) & packedMask;
        }
      }
    }
    auto it = atomSlot.find(nm);
    return it == atomSlot.end() ? -1 : it->second;
  }
};

inline const std::unordered_map<string, ResBondMatrix>& staticCcdBondMatrices() {
  static const auto tbl = [] {
    std::unordered_map<string, ResBondMatrix> m;
    m.reserve(tables::CCD_TEMPLATES.size() * 2);
    for (const auto& [res, t] : tables::CCD_TEMPLATES) {
      ResBondMatrix rbm;
      rbm.atomSlot.reserve(t.atoms.size() * 2);
      for (const auto& a : t.atoms) {
        if (!rbm.atomSlot.count(a.name)) rbm.atomSlot[a.name] = rbm.numAtoms++;
      }
      rbm.mat.assign((size_t)rbm.numAtoms * (size_t)rbm.numAtoms, (int8_t)-1);
      for (const auto& b : t.bonds) {
        const int u = rbm.atomSlot[t.atoms[b[0]].name];
        const int v = rbm.atomSlot[t.atoms[b[1]].name];
        rbm.mat[(size_t)u * (size_t)rbm.numAtoms + (size_t)v] = (int8_t)b[2];
        rbm.mat[(size_t)v * (size_t)rbm.numAtoms + (size_t)u] = (int8_t)b[2];
      }
      rbm.buildPackedIndex();
      m.emplace(res, std::move(rbm));
    }
    return m;
  }();
  return tbl;
}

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
  const auto& staticBonds = staticCcdBondMatrices();
  std::unordered_map<string, ResBondMatrix> overlayBonds;
  if (const vector<string>* comps = table("chem_comp_bond", "comp_id")) {
    const vector<string>* a1s = table("chem_comp_bond", "atom_id_1");
    const vector<string>* a2s = table("chem_comp_bond", "atom_id_2");
    const vector<string>* orders = table("chem_comp_bond", "value_order");
    const vector<string>* aroms = table("chem_comp_bond", "pdbx_aromatic_flag");
    std::unordered_map<std::string_view, vector<std::tuple<std::string_view, std::string_view, int>>> fileEdges;
    for (size_t i = 0; a1s && a2s && i < comps->size() && i < a1s->size() && i < a2s->size(); ++i) {
      const std::string_view orderSv = orders && i < orders->size() ? std::string_view((*orders)[i]) : std::string_view();
      const std::string_view aromSv = aroms && i < aroms->size() ? std::string_view((*aroms)[i]) : std::string_view();
      const int bt = compBondTypeFast(orderSv, aromSv);
      fileEdges[(*comps)[i]].emplace_back((*a1s)[i], (*a2s)[i], bt);
    }
    for (const auto& [compSv, edges] : fileEdges) {
      const string comp(compSv);
      ResBondMatrix rbm;
      auto stIt = staticBonds.find(comp);
      if (stIt != staticBonds.end()) {
        rbm.atomSlot = stIt->second.atomSlot;
        rbm.numAtoms = stIt->second.numAtoms;
      }
      for (const auto& [x, y, bt] : edges) {
        (void)bt;
        const string xs(x), ys(y);
        if (!rbm.atomSlot.count(xs)) rbm.atomSlot[xs] = rbm.numAtoms++;
        if (!rbm.atomSlot.count(ys)) rbm.atomSlot[ys] = rbm.numAtoms++;
      }
      rbm.mat.assign((size_t)rbm.numAtoms * (size_t)rbm.numAtoms, (int8_t)-1);
      if (stIt != staticBonds.end()) {
        const int oldM = stIt->second.numAtoms;
        const int newM = rbm.numAtoms;
        for (int u = 0; u < oldM; ++u) {
          std::memcpy(rbm.mat.data() + (size_t)u * (size_t)newM,
                      stIt->second.mat.data() + (size_t)u * (size_t)oldM, (size_t)oldM);
        }
      }
      for (const auto& [x, y, bt] : edges) {
        const int u = rbm.atomSlot[string(x)], v = rbm.atomSlot[string(y)];
        rbm.mat[(size_t)u * (size_t)rbm.numAtoms + (size_t)v] = (int8_t)bt;
        rbm.mat[(size_t)v * (size_t)rbm.numAtoms + (size_t)u] = (int8_t)bt;
      }
      rbm.buildPackedIndex();
      overlayBonds.emplace(comp, std::move(rbm));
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
    struct ConnQuery {
      size_t row;
      AtomKey end[2];
    };
    vector<ConnQuery> queries;
    static const string EMPTY_S;
    for (size_t row = 0; row < types->size(); ++row) {
      if ((*types)[row] != "covale" && (*types)[row] != "metalc") continue;   // add_bond_types_from_struct_conn, both presets
      if (s1 && row < s1->size() && (*s1)[row] != "1_555") continue;
      if (s2 && row < s2->size() && (*s2)[row] != "1_555") continue;
      ConnQuery q{row, {}};
      for (int p = 0; p < 2; ++p) {
        const string& asym = pAsym[p] && row < pAsym[p]->size() ? (*pAsym[p])[row] : EMPTY_S;
        const string& comp = pComp[p] && row < pComp[p]->size() ? (*pComp[p])[row] : EMPTY_S;
        const string& lseq = pSeq[p] && row < pSeq[p]->size() ? (*pSeq[p])[row] : EMPTY_S;
        const string& aseq = pAuth[p] && row < pAuth[p]->size() ? (*pAuth[p])[row] : EMPTY_S;
        const string& seq = (lseq == "." && !aseq.empty()) ? aseq : lseq;
        const int seqInt = safeInt(seq, -999999);
        const string& atomName = pAtom[p] && row < pAtom[p]->size() ? (*pAtom[p])[row] : EMPTY_S;
        q.end[p] = {asym, comp, atomName, seqInt};
      }
      queries.push_back(q);
    }
    if (!queries.empty()) {
      vector<std::pair<int, int>> matched(queries.size(), {-1, -1});
      if (queries.size() <= 4) {
        // Direct single-pass scan avoids an O(n) hash map for the typical 1-4 covalent/metal links.
        for (int i = 0; i < n; ++i) {
          const int ri = a.resId[i];
          const string& ci = a.chainId[i];
          const string& rni = a.resName[i];
          const string& ani = a.atomName[i];
          for (size_t qi = 0; qi < queries.size(); ++qi) {
            for (int p = 0; p < 2; ++p) {
              const AtomKey& k = queries[qi].end[p];
              if (ri == k.seq && ci == k.ch && rni == k.res && ani == k.atom) {
                (p == 0 ? matched[qi].first : matched[qi].second) = i;
              }
            }
          }
        }
      } else {
        std::unordered_map<AtomKey, int, AtomKeyHash> lastAtomIdx;
        lastAtomIdx.reserve((size_t)n);
        for (int i = 0; i < n; ++i) lastAtomIdx[{a.chainId[i], a.resName[i], a.atomName[i], a.resId[i]}] = i;
        for (size_t qi = 0; qi < queries.size(); ++qi) {
          auto it0 = lastAtomIdx.find(queries[qi].end[0]);
          auto it1 = lastAtomIdx.find(queries[qi].end[1]);
          if (it0 != lastAtomIdx.end()) matched[qi].first = it0->second;
          if (it1 != lastAtomIdx.end()) matched[qi].second = it1->second;
        }
      }
      for (size_t qi = 0; qi < queries.size(); ++qi) {
        const size_t row = queries[qi].row;
        const int f0 = matched[qi].first, f1 = matched[qi].second;
        if (f0 >= 0 && f1 >= 0 && f0 != f1) {
          int bt;
          if ((*types)[row] == "metalc") bt = tables::BT_COORDINATION;
          else {
            const string o = ord && row < ord->size() ? (*ord)[row] : string("?");
            auto it = tables::STRUCT_CONN_ORDER_TO_TYPE.find(o);
            if (it != tables::STRUCT_CONN_ORDER_TO_TYPE.end()) bt = it->second;
            else if (o == "?" || o == "." || o.empty()) bt = links::inferLinkOrder(a, f0, f1, dict, !sanitize);
            else links::refuse("Unsupported struct_conn bond order: '" + o + "'");
          }
          // Chemical preparation needs concrete orders.
          if (sanitize && bt == tables::BT_ANY) bt = tables::BT_SINGLE;
          linkRows.push_back({std::min(f0, f1), std::max(f0, f1), bt});
        }
      }
    }
  }

  // 2. Each residue's own bonds, from the dictionary, merged over the links.
  vector<Bond> residueRows;
  residueRows.reserve((size_t)n + (size_t)n / 4);
  std::unordered_set<long long> residuePairs;
  const bool needResiduePairs = !linkRows.empty();
  if (needResiduePairs) residuePairs.reserve((size_t)n);
  const bool hasOverlay = !overlayBonds.empty();
  vector<int> slotScratch;
  int stackSlots[128];
  const ResBondMatrix* prevRbm = nullptr;
  string prevResName;
  bool hasPrevRes = false;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int s = starts[r], e = starts[r + 1];
    const string& rn = a.resName[(size_t)s];
    const ResBondMatrix* rbm = nullptr;
    if (hasPrevRes && rn == prevResName) {
      rbm = prevRbm;
    } else {
      if (hasOverlay) {
        auto ov = overlayBonds.find(rn);
        if (ov != overlayBonds.end()) rbm = &ov->second;
      }
      if (!rbm) {
        auto st = staticBonds.find(rn);
        if (st != staticBonds.end()) rbm = &st->second;
      }
      prevResName = rn;
      prevRbm = rbm;
      hasPrevRes = true;
    }
    if (!rbm || rbm->numAtoms == 0) continue;
    const int cnt = e - s;
    int* slots = stackSlots;
    if (cnt > 128) { slotScratch.resize((size_t)cnt); slots = slotScratch.data(); }
    for (int k = 0; k < cnt; ++k) {
      slots[k] = rbm->findSlot(a.atomName[(size_t)(s + k)]);
    }
    const int M = rbm->numAtoms;
    const int8_t* mat = rbm->mat.data();
    for (int ki = 0; ki < cnt; ++ki) {
      const int si = slots[ki];
      if (si < 0) continue;
      const int8_t* rowMat = mat + (size_t)si * (size_t)M;
      const int ai = s + ki;
      for (int kj = ki + 1; kj < cnt; ++kj) {
        const int sj = slots[kj];
        if (sj < 0) continue;
        const int bt = rowMat[sj];
        if (bt < 0) continue;
        const int aj = s + kj;
        residueRows.push_back({ai, aj, bt});
        if (needResiduePairs) residuePairs.insert((long long)ai * n + aj);
      }
    }
  }
  vector<Bond> current;
  if (linkRows.empty()) {
    // residueRows already has unique (i < j) pairs in exact order when no linkRows exist.
    current = std::move(residueRows);
  } else {
    links::BondRows merged(n);
    for (const Bond& b : residueRows) merged.add(b.u, b.v, b.type);
    for (const Bond& b : linkRows) if (!residuePairs.count((long long)b.u * n + b.v)) merged.add(b.u, b.v, b.type);
    const auto mlist = merged.list();
    current.reserve(mlist.size());
    for (const auto& r : mlist) current.push_back({r.i, r.j, r.t});
  }

  // 3. `add_polymer_bonds`, merged in front.
  const auto polyAdded = polymerBondsToAdd(a, current, starts, atomToRes, dict);
  vector<Bond> bonds;
  if (linkRows.empty()) {
    // Polymer bonds are strictly inter-residue (never overlap residueRows), so prepend directly.
    bonds.reserve(polyAdded.size() + current.size());
    for (const auto& [u, v] : polyAdded) bonds.push_back({std::min(u, v), std::max(u, v), tables::BT_SINGLE});
    bonds.insert(bonds.end(), current.begin(), current.end());
  } else {
    links::BondRows rows(n);
    for (const auto& [u, v] : polyAdded) rows.add(u, v, tables::BT_SINGLE);
    for (const Bond& b : current) rows.add(b.u, b.v, b.type);
    const auto blist = rows.list();
    bonds.reserve(blist.size());
    for (const auto& r : blist) bonds.push_back({r.i, r.j, r.t});
  }

  // 4. The authored links' products (`resolve_link_chemistry`), then the hydrogens go.
  if (sanitize) {
    vector<std::array<int, 3>> in;
    in.reserve(bonds.size());
    for (const Bond& b : bonds) in.push_back({b.u, b.v, b.type});
    const links::Product product = links::resolveLinkChemistry(a, dict, in);
    a.charge = product.charge;
    vector<bool> keep(a.n);
    for (size_t i = 0; i < a.n; ++i) keep[i] = product.alive[i] && !links::isHydrogen(a.element[i]);
    vector<int> index(a.n, -1);
    int k = 0;
    for (size_t i = 0; i < a.n; ++i) if (keep[i]) index[i] = k++;
    bonds.clear();
    bonds.reserve(product.bonds.size());
    for (const auto& b : product.bonds) {
      if (keep[b[0]] && keep[b[1]]) bonds.push_back({index[b[0]], index[b[1]], b[2]});
    }
    keepSite(a, keep);
  }

  // 5. Anything touching a metal is a COORDINATION bond, whatever it was.
  auto isMetalElem = [](const string& el) -> bool {
    if (el.size() == 1) {
      const char u = (el[0] >= 'a' && el[0] <= 'z') ? (char)(el[0] - 32) : el[0];
      return u == 'K' || u == 'V' || u == 'Y' || u == 'W';
    }
    string up = el;
    for (char& ch : up) ch = (char)toupper((unsigned char)ch);
    return tables::METAL_ELEMENTS.count(up) != 0;
  };
  vector<uint8_t> atomIsMetal(a.n, 0);
  bool anyMetal = false;
  for (size_t i = 0; i < a.n; ++i) {
    if (isMetalElem(a.element[i])) { atomIsMetal[i] = 1; anyMetal = true; }
  }
  if (anyMetal) {
    for (Bond& b : bonds) {
      if (atomIsMetal[(size_t)b.u] || atomIsMetal[(size_t)b.v]) b.type = tables::BT_COORDINATION;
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
  links.reserve(bonds.size());
  for (const Bond& b : bonds) {
    if (b.type != tables::BT_COORDINATION) links.push_back({b.u, b.v});
  }

  // 1. pn_unit_id: the chain, with connected NON-POLYMER chains merged into one comma-joined name.
  out.pnUnitId = a.chainId;
  {
    std::unordered_set<std::string_view> nonPolySet;
    vector<string> nonPoly;
    for (int i = 0; i < n; ++i) {
      if (!a.isPolymer[i] && nonPolySet.emplace(a.chainId[i]).second) {
        nonPoly.push_back(a.chainId[i]);
      }
    }
    std::sort(nonPoly.begin(), nonPoly.end());
    if (!nonPoly.empty()) {
      std::unordered_map<std::string_view, int> idx;
      idx.reserve(nonPoly.size() * 2);
      for (size_t k = 0; k < nonPoly.size(); ++k) idx[nonPoly[k]] = (int)k;
      vector<vector<int>> adj(nonPoly.size());
      for (const auto& [u, v] : links) {
        if (a.isPolymer[u] || a.isPolymer[v]) continue;
        auto cu = idx.find(a.chainId[u]), cv = idx.find(a.chainId[v]);
        if (cu == idx.end() || cv == idx.end() || cu->second == cv->second) continue;
        adj[cu->second].push_back(cv->second);
        adj[cv->second].push_back(cu->second);
      }
      vector<uint8_t> seen(nonPoly.size(), 0);
      vector<string> compName(nonPoly.size());
      bool anyMerged = false;
      for (size_t i = 0; i < nonPoly.size(); ++i) {
        if (seen[i]) continue;
        vector<int> queue{(int)i};
        seen[i] = 1;
        for (size_t q = 0; q < queue.size(); ++q) {
          for (int nb : adj[queue[q]]) {
            if (!seen[nb]) { seen[nb] = 1; queue.push_back(nb); }
          }
        }
        if (queue.size() == 1) {
          compName[queue[0]] = nonPoly[queue[0]];
        } else {
          anyMerged = true;
          vector<string> sorted;
          sorted.reserve(queue.size());
          for (int member : queue) sorted.push_back(nonPoly[member]);
          std::sort(sorted.begin(), sorted.end());
          string joined;
          for (size_t k = 0; k < sorted.size(); ++k) { if (k) joined.push_back(','); joined += sorted[k]; }
          for (int member : queue) compName[member] = joined;
        }
      }
      if (anyMerged) {
        for (int k = 0; k < n; ++k) {
          if (a.isPolymer[k]) continue;
          auto it = idx.find(a.chainId[k]);
          if (it != idx.end()) out.pnUnitId[k] = compName[it->second];
        }
      }
    }
  }

  // 2. molecule_id: the connected components of the pn-units.
  {
    std::unordered_set<std::string_view> unitSet;
    vector<string> units;
    for (int i = 0; i < n; ++i) {
      if (i > 0 && out.pnUnitId[i] == out.pnUnitId[i - 1]) continue;
      if (unitSet.emplace(out.pnUnitId[i]).second) units.push_back(out.pnUnitId[i]);
    }
    std::sort(units.begin(), units.end());
    std::unordered_map<std::string_view, int> idx;
    idx.reserve(units.size() * 2);
    for (size_t k = 0; k < units.size(); ++k) idx[units[k]] = (int)k;
    vector<int> atomUnit(n);
    for (int i = 0; i < n; ++i) {
      if (i > 0 && out.pnUnitId[i] == out.pnUnitId[i - 1]) atomUnit[i] = atomUnit[i - 1];
      else atomUnit[i] = idx[out.pnUnitId[i]];
    }
    vector<vector<int>> adj(units.size());
    for (const auto& [u, v] : links) {
      const int pu = atomUnit[u], pv = atomUnit[v];
      if (pu == pv) continue;
      adj[pu].push_back(pv);
      adj[pv].push_back(pu);
    }
    vector<int> unitToMol(units.size(), 0);
    vector<uint8_t> seen(units.size(), 0);
    int counter = 0;
    for (size_t i = 0; i < units.size(); ++i) {
      if (seen[i]) continue;
      vector<int> queue{(int)i};
      seen[i] = 1;
      for (size_t q = 0; q < queue.size(); ++q) {
        unitToMol[queue[q]] = counter;
        for (int nb : adj[queue[q]]) {
          if (!seen[nb]) { seen[nb] = 1; queue.push_back(nb); }
        }
      }
      ++counter;
    }
    out.moleculeId.resize(n);
    for (int i = 0; i < n; ++i) out.moleculeId[i] = unitToMol[atomUnit[i]];
  }

  // 3. The entity at each level: a Weisfeiler-Lehman hash over the level below.
  // Isomorphic uint32_t WL color refinement: mathematically identical to string WL whenever base labels
  // contain none of the grammar delimiters `(),;_&:`, with exact string WL fallback otherwise.
  struct VecU32Hash {
    size_t operator()(const vector<uint32_t>& v) const {
      uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)v.size() * 0xbf58476d1ce4e5b9ULL;
      for (uint32_t x : v) {
        h ^= (uint64_t)x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      }
      return (size_t)h;
    }
  };
  struct InstSig {
    vector<uint32_t> wlColors;
    vector<std::pair<uint32_t, int>> counts;
    vector<string> inter;
    bool operator==(const InstSig& o) const {
      return wlColors == o.wlColors && counts == o.counts && inter == o.inter;
    }
  };
  struct InstSigHash {
    size_t operator()(const InstSig& s) const {
      uint64_t h = VecU32Hash{}(s.wlColors);
      for (const auto& [k, c] : s.counts) {
        h ^= ((uint64_t)k << 32 | (uint32_t)c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      }
      for (const string& iv : s.inter) {
        h ^= std::hash<string>{}(iv) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      }
      return (size_t)h;
    }
  };

  auto hasGrammarDelim = [](const string& s) {
    for (char c : s) {
      if (c == '(' || c == ')' || c == ',' || c == ';' || c == '_' || c == '&' || c == ':') return true;
    }
    return false;
  };

  struct SmallWlKey {
    uint8_t len = 0;
    uint32_t v[5] = {0, 0, 0, 0, 0};
    bool operator==(const SmallWlKey& o) const {
      return len == o.len && v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2] && v[3] == o.v[3] && v[4] == o.v[4];
    }
  };
  struct SmallWlKeyHash {
    size_t operator()(const SmallWlKey& k) const {
      uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)k.len * 0xbf58476d1ce4e5b9ULL;
      for (uint8_t i = 0; i < k.len; ++i) {
        h ^= (uint64_t)k.v[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      }
      return (size_t)h;
    }
  };
  auto sortSmallNb = [](uint32_t* a, size_t m) {
    auto sw = [](uint32_t& x, uint32_t& y) { if (x > y) std::swap(x, y); };
    if (m == 2) { sw(a[0], a[1]); }
    else if (m == 3) { sw(a[0], a[1]); sw(a[1], a[2]); sw(a[0], a[1]); }
    else if (m == 4) { sw(a[0], a[1]); sw(a[2], a[3]); sw(a[0], a[2]); sw(a[1], a[3]); sw(a[1], a[2]); }
  };

  // Generic fast levelEntities accepting integer or string keys for level/lowerId/lowerEntity.
  auto levelEntitiesIntLower = [&](const vector<string>& level,
                                   const vector<int>& lowerId,
                                   const vector<string>& lowerEntity) -> vector<int> {
    std::unordered_map<std::string_view, vector<int>> membersByInst;
    vector<string> instances;
    std::string_view prevLvl;
    vector<int>* prevVec = nullptr;
    for (int i = 0; i < n; ++i) {
      if (prevVec && level[i] == prevLvl) {
        prevVec->push_back(i);
        continue;
      }
      prevLvl = level[i];
      auto [it, inserted] = membersByInst.try_emplace(prevLvl);
      if (inserted) instances.push_back(level[i]);
      prevVec = &it->second;
      prevVec->push_back(i);
    }
    std::sort(instances.begin(), instances.end());
    vector<int> instOfAtom(n, -1);
    for (size_t ii = 0; ii < instances.size(); ++ii) {
      for (int g : membersByInst[instances[ii]]) instOfAtom[g] = (int)ii;
    }
    vector<vector<std::pair<int, int>>> linksByInst(instances.size());
    for (const auto& [u, v] : links) {
      const int iu = instOfAtom[u];
      if (iu >= 0 && iu == instOfAtom[v]) linksByInst[iu].push_back({u, v});
    }
    // Check if all base labels are free of WL grammar delimiters.
    std::unordered_map<std::string_view, uint32_t> labelIntern;
    uint32_t nextBaseId = 0;
    bool safeIntWl = true;
    std::string_view prevEnt;
    bool hasPrevEnt = false;
    for (int i = 0; i < n; ++i) {
      if (hasPrevEnt && lowerEntity[i] == prevEnt) continue;
      prevEnt = lowerEntity[i];
      hasPrevEnt = true;
      auto [it, ins] = labelIntern.try_emplace(prevEnt, nextBaseId);
      if (ins) {
        if (hasGrammarDelim(lowerEntity[i])) { safeIntWl = false; break; }
        ++nextBaseId;
      }
    }
    vector<int> result(n, 0);
    if (safeIntWl) {
      std::unordered_map<SmallWlKey, uint32_t, SmallWlKeyHash> smallDict[3];
      std::unordered_map<vector<uint32_t>, uint32_t, VecU32Hash> iterDict[3];
      uint32_t nextWlColor[3] = {0, 0, 0};
      std::unordered_map<InstSig, int, InstSigHash> sigToEntity;
      int nextEid = 0;
      vector<uint32_t> tupBuf;
      vector<int> atomToNode(n, -1);
      for (size_t ii = 0; ii < instances.size(); ++ii) {
        const vector<int>& members = membersByInst[instances[ii]];
        std::unordered_map<int, int> nodeIdx;
        nodeIdx.reserve(members.size() / 4 + 16);
        vector<int> nodes;
        nodes.reserve(members.size() / 4 + 16);
        int prevLid = 0;
        bool hasPrevLid = false;
        for (int g : members) {
          const int lid = lowerId[g];
          if (hasPrevLid && lid == prevLid) continue;
          prevLid = lid;
          hasPrevLid = true;
          if (nodeIdx.try_emplace(lid, 0).second) nodes.push_back(lid);
        }
        std::sort(nodes.begin(), nodes.end());
        for (size_t k = 0; k < nodes.size(); ++k) nodeIdx[nodes[k]] = (int)k;
        const size_t V = nodes.size();
        vector<uint32_t> baseColors(V, 0);
        vector<uint8_t> hasLabel(V, 0);
        hasPrevLid = false;
        int prevNode = -1;
        for (int g : members) {
          const int lid = lowerId[g];
          int k;
          if (hasPrevLid && lid == prevLid) {
            k = prevNode;
          } else {
            prevLid = lid;
            hasPrevLid = true;
            k = nodeIdx[lid];
            prevNode = k;
          }
          atomToNode[g] = k;
          if (!hasLabel[k]) { baseColors[k] = labelIntern[lowerEntity[g]]; hasLabel[k] = 1; }
        }
        vector<vector<int>> adj(V);
        for (size_t k = 0; k < V; ++k) adj[k].push_back((int)k);
        for (const auto& [u, v] : linksByInst[ii]) {
          const int nu = atomToNode[u], nv = atomToNode[v];
          if (nu == nv) continue;
          adj[nu].push_back(nv);
          adj[nv].push_back(nu);
        }
        for (size_t k = 0; k < V; ++k) {
          auto& nb = adj[k];
          if (nb.size() > 1) {
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
          }
        }
        vector<uint32_t> cur = baseColors;
        vector<uint32_t> nxt(V);
        for (int iter = 0; iter < 3; ++iter) {
          auto& sdict = smallDict[iter];
          auto& dict = iterDict[iter];
          uint32_t& nxtCol = nextWlColor[iter];
          for (size_t k = 0; k < V; ++k) {
            const auto& nb = adj[k];
            const size_t deg = nb.size();
            if (deg <= 4) {
              SmallWlKey sk;
              sk.len = (uint8_t)(1 + deg);
              sk.v[0] = cur[k];
              for (size_t q = 0; q < deg; ++q) sk.v[1 + q] = cur[nb[q]];
              sortSmallNb(sk.v + 1, deg);
              auto [it, ins] = sdict.try_emplace(sk, nxtCol);
              if (ins) ++nxtCol;
              nxt[k] = it->second;
            } else {
              tupBuf.resize(1 + deg);
              tupBuf[0] = cur[k];
              for (size_t q = 0; q < deg; ++q) tupBuf[1 + q] = cur[nb[q]];
              std::sort(tupBuf.begin() + 1, tupBuf.end());
              auto [it, ins] = dict.try_emplace(tupBuf, nxtCol);
              if (ins) ++nxtCol;
              nxt[k] = it->second;
            }
          }
          cur.swap(nxt);
        }
        std::sort(cur.begin(), cur.end());
        vector<int> cntByBase(nextBaseId, 0);
        for (uint32_t bc : baseColors) ++cntByBase[bc];
        InstSig sig;
        sig.wlColors = std::move(cur);
        for (uint32_t bc = 0; bc < nextBaseId; ++bc) if (cntByBase[bc] > 0) sig.counts.emplace_back(bc, cntByBase[bc]);
        auto [it, ins] = sigToEntity.try_emplace(std::move(sig), nextEid);
        const int eid = ins ? nextEid++ : it->second;
        for (int g : members) result[g] = eid;
      }
      return result;
    }
    // Exact string WL fallback when any base label contains a grammar delimiter.
    std::unordered_map<string, int> hashToEntity;
    int next = 0;
    for (size_t ii = 0; ii < instances.size(); ++ii) {
      const vector<int>& members = membersByInst[instances[ii]];
      std::unordered_set<int> seenNodes;
      vector<int> nodes;
      for (int g : members) if (seenNodes.insert(lowerId[g]).second) nodes.push_back(lowerId[g]);
      std::sort(nodes.begin(), nodes.end());
      std::unordered_map<int, int> nodeIdx;
      for (size_t k = 0; k < nodes.size(); ++k) nodeIdx[nodes[k]] = (int)k;
      vector<string> labels(nodes.size());
      vector<uint8_t> hasLabel(nodes.size(), 0);
      for (int g : members) {
        const int k = nodeIdx[lowerId[g]];
        if (!hasLabel[k]) { labels[k] = lowerEntity[g]; hasLabel[k] = 1; }
      }
      vector<std::set<int>> adj(nodes.size());
      for (size_t k = 0; k < nodes.size(); ++k) adj[k].insert((int)k);
      for (const auto& [u, v] : linksByInst[ii]) {
        const int nu = nodeIdx[lowerId[u]], nv = nodeIdx[lowerId[v]];
        if (nu == nv) continue;
        adj[nu].insert(nv); adj[nv].insert(nu);
      }
      vector<string> cur = labels;
      for (int iter = 0; iter < 3; ++iter) {
        vector<string> nextLabels(nodes.size());
        for (size_t k = 0; k < nodes.size(); ++k) {
          vector<string> nb; nb.reserve(adj[k].size());
          for (int j : adj[k]) nb.push_back(cur[j]);
          std::sort(nb.begin(), nb.end());
          string joined;
          for (size_t q = 0; q < nb.size(); ++q) { if (q) joined.push_back(','); joined += nb[q]; }
          nextLabels[k] = cur[k] + "(" + joined + ")";
        }
        cur = std::move(nextLabels);
      }
      std::sort(cur.begin(), cur.end());
      string wl;
      for (size_t k = 0; k < cur.size(); ++k) { if (k) wl.push_back(';'); wl += cur[k]; }
      std::map<string, int> counts;
      for (const string& l : labels) counts[l] += 1;
      string countPart; bool first = true;
      for (const auto& [label, c] : counts) {
        if (!first) countPart.push_back(',');
        countPart += label; countPart.push_back(':'); countPart += std::to_string(c);
        first = false;
      }
      const string hash = wl + "_" + std::to_string(nodes.size()) + "_" + countPart + "_";
      auto [it, ins] = hashToEntity.try_emplace(hash, next);
      const int eid = ins ? next++ : it->second;
      for (int g : members) result[g] = eid;
    }
    return result;
  };

  auto levelEntitiesIntEnt = [&](const vector<string>* levelStr, const vector<int>* levelInt,
                                 const vector<string>& lowerId, const vector<int>& lowerEntity) -> vector<int> {
    vector<int> instOfAtom(n, -1);
    vector<vector<int>> instMembers;
    if (levelStr) {
      std::unordered_map<std::string_view, vector<int>> membersByInst;
      vector<string> instances;
      std::string_view prevLvl;
      vector<int>* prevVec = nullptr;
      for (int i = 0; i < n; ++i) {
        if (prevVec && (*levelStr)[i] == prevLvl) {
          prevVec->push_back(i);
          continue;
        }
        prevLvl = (*levelStr)[i];
        auto [it, inserted] = membersByInst.try_emplace(prevLvl);
        if (inserted) instances.push_back((*levelStr)[i]);
        prevVec = &it->second;
        prevVec->push_back(i);
      }
      std::sort(instances.begin(), instances.end());
      instMembers.resize(instances.size());
      for (size_t ii = 0; ii < instances.size(); ++ii) {
        instMembers[ii] = std::move(membersByInst[instances[ii]]);
        for (int g : instMembers[ii]) instOfAtom[g] = (int)ii;
      }
    } else {
      std::unordered_map<int, vector<int>> membersByInst;
      vector<int> instances;
      int prevLvl = 0;
      vector<int>* prevVec = nullptr;
      for (int i = 0; i < n; ++i) {
        const int cur = (*levelInt)[i];
        if (prevVec && cur == prevLvl) {
          prevVec->push_back(i);
          continue;
        }
        prevLvl = cur;
        auto [it, inserted] = membersByInst.try_emplace(cur);
        if (inserted) instances.push_back(cur);
        prevVec = &it->second;
        prevVec->push_back(i);
      }
      std::sort(instances.begin(), instances.end());
      instMembers.resize(instances.size());
      for (size_t ii = 0; ii < instances.size(); ++ii) {
        instMembers[ii] = std::move(membersByInst[instances[ii]]);
        for (int g : instMembers[ii]) instOfAtom[g] = (int)ii;
      }
    }
    const size_t nInst = instMembers.size();
    vector<vector<std::pair<int, int>>> linksByInst(nInst);
    for (const auto& [u, v] : links) {
      const int iu = instOfAtom[u];
      if (iu >= 0 && iu == instOfAtom[v]) linksByInst[iu].push_back({u, v});
    }
    // lowerEntity is non-negative ints (no grammar delimiters); safe for isomorphic uint32_t WL.
    std::unordered_map<SmallWlKey, uint32_t, SmallWlKeyHash> smallDict[3];
    std::unordered_map<vector<uint32_t>, uint32_t, VecU32Hash> iterDict[3];
    uint32_t nextWlColor[3] = {0, 0, 0};
    std::unordered_map<InstSig, int, InstSigHash> sigToEntity;
    int nextEid = 0;
    vector<int> result(n, 0);
    vector<uint32_t> tupBuf;
    vector<int> atomToNode(n, -1);
    for (size_t ii = 0; ii < nInst; ++ii) {
      const vector<int>& members = instMembers[ii];
      std::unordered_map<std::string_view, int> nodeIdx;
      vector<std::string_view> nodes;
      std::string_view prevLid;
      bool hasPrevLid = false;
      for (int g : members) {
        if (hasPrevLid && lowerId[g] == prevLid) continue;
        prevLid = lowerId[g];
        hasPrevLid = true;
        if (nodeIdx.try_emplace(prevLid, 0).second) nodes.push_back(prevLid);
      }
      std::sort(nodes.begin(), nodes.end());
      for (size_t k = 0; k < nodes.size(); ++k) nodeIdx[nodes[k]] = (int)k;
      const size_t V = nodes.size();
      vector<uint32_t> baseColors(V, 0);
      vector<uint8_t> hasLabel(V, 0);
      hasPrevLid = false;
      int prevNode = -1;
      for (int g : members) {
        int k;
        if (hasPrevLid && lowerId[g] == prevLid) {
          k = prevNode;
        } else {
          prevLid = lowerId[g];
          hasPrevLid = true;
          k = nodeIdx[prevLid];
          prevNode = k;
        }
        atomToNode[g] = k;
        if (!hasLabel[k]) { baseColors[k] = (uint32_t)lowerEntity[g]; hasLabel[k] = 1; }
      }
      vector<vector<int>> adj(V);
      for (size_t k = 0; k < V; ++k) adj[k].push_back((int)k);
      vector<string> inter;
      for (const auto& [u, v] : linksByInst[ii]) {
        const int nu = atomToNode[u], nv = atomToNode[v];
        if (nu == nv) continue;
        adj[nu].push_back(nv);
        adj[nv].push_back(nu);
        const string t1 = std::to_string(lowerEntity[u]) + ":" + std::to_string(a.resId[u]) + ":" +
                          a.resName[u] + ":" + a.atomName[u];
        const string t2 = std::to_string(lowerEntity[v]) + ":" + std::to_string(a.resId[v]) + ":" +
                          a.resName[v] + ":" + a.atomName[v];
        inter.push_back(t1 < t2 ? t1 + "|" + t2 : t2 + "|" + t1);
      }
      for (size_t k = 0; k < V; ++k) {
        auto& nb = adj[k];
        if (nb.size() > 1) {
          std::sort(nb.begin(), nb.end());
          nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        }
      }
      vector<uint32_t> cur = baseColors;
      vector<uint32_t> nxt(V);
      for (int iter = 0; iter < 3; ++iter) {
        auto& sdict = smallDict[iter];
        auto& dict = iterDict[iter];
        uint32_t& nxtCol = nextWlColor[iter];
        for (size_t k = 0; k < V; ++k) {
          const auto& nb = adj[k];
          const size_t deg = nb.size();
          if (deg <= 4) {
            SmallWlKey sk;
            sk.len = (uint8_t)(1 + deg);
            sk.v[0] = cur[k];
            for (size_t q = 0; q < deg; ++q) sk.v[1 + q] = cur[nb[q]];
            sortSmallNb(sk.v + 1, deg);
            auto [it, ins] = sdict.try_emplace(sk, nxtCol);
            if (ins) ++nxtCol;
            nxt[k] = it->second;
          } else {
            tupBuf.resize(1 + deg);
            tupBuf[0] = cur[k];
            for (size_t q = 0; q < deg; ++q) tupBuf[1 + q] = cur[nb[q]];
            std::sort(tupBuf.begin() + 1, tupBuf.end());
            auto [it, ins] = dict.try_emplace(tupBuf, nxtCol);
            if (ins) ++nxtCol;
            nxt[k] = it->second;
          }
        }
        cur.swap(nxt);
      }
      std::sort(cur.begin(), cur.end());
      std::sort(inter.begin(), inter.end());
      std::map<uint32_t, int> cntMap;
      for (uint32_t bc : baseColors) ++cntMap[bc];
      InstSig sig;
      sig.wlColors = std::move(cur);
      sig.counts.reserve(cntMap.size());
      for (const auto& [bc, c] : cntMap) sig.counts.emplace_back(bc, c);
      sig.inter = std::move(inter);
      auto [it, ins] = sigToEntity.try_emplace(std::move(sig), nextEid);
      const int eid = ins ? nextEid++ : it->second;
      for (int g : members) result[g] = eid;
    }
    return result;
  };

  out.chainEntity = levelEntitiesIntLower(a.chainId, a.resId, a.resName);
  out.pnUnitEntity = levelEntitiesIntEnt(&out.pnUnitId, nullptr, a.chainId, out.chainEntity);
  out.moleculeEntity = levelEntitiesIntEnt(nullptr, &out.moleculeId, out.pnUnitId, out.pnUnitEntity);

  // The instance ids. `transformation_id` is "1" throughout for every file this reads.
  out.chainIid.resize(n);
  out.pnUnitIid.resize(n);
  for (int i = 0; i < n; ++i) {
    if (i > 0 && a.chainId[i] == a.chainId[i - 1]) {
      out.chainIid[i] = out.chainIid[i - 1];
    } else {
      out.chainIid[i] = a.chainId[i] + "_1";
    }
    if (i > 0 && out.pnUnitId[i] == out.pnUnitId[i - 1]) {
      out.pnUnitIid[i] = out.pnUnitIid[i - 1];
    } else {
      string joined;
      size_t from = 0;
      const string& p = out.pnUnitId[i];
      while (from <= p.size()) {
        const size_t comma = p.find(',', from);
        if (from) joined.push_back(',');
        joined.append(p, from, comma == string::npos ? string::npos : comma - from);
        joined.append("_1", 2);
        if (comma == string::npos) break;
        from = comma + 1;
      }
      out.pnUnitIid[i] = std::move(joined);
    }
  }
  // moleculeIid ranks unique `to_string(moleculeId) + "1"` lexicographically (same as upstream).
  int maxMol = 0;
  for (int i = 0; i < n; ++i) if (out.moleculeId[i] > maxMol) maxMol = out.moleculeId[i];
  vector<uint8_t> molPresent((size_t)maxMol + 1, 0);
  for (int i = 0; i < n; ++i) molPresent[(size_t)out.moleculeId[i]] = 1;
  vector<std::pair<string, int>> uniqueMol;
  uniqueMol.reserve((size_t)maxMol + 1);
  for (int m = 0; m <= maxMol; ++m) if (molPresent[(size_t)m]) uniqueMol.emplace_back(std::to_string(m) + "1", m);
  std::sort(uniqueMol.begin(), uniqueMol.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
  vector<int> molRank((size_t)maxMol + 1, 0);
  for (size_t k = 0; k < uniqueMol.size(); ++k) molRank[(size_t)uniqueMol[k].second] = (int)k;
  out.moleculeIid.resize(n);
  for (int i = 0; i < n; ++i) out.moleculeIid[i] = molRank[(size_t)out.moleculeId[i]];
  return out;
}

}  // namespace cif
}  // namespace rfd4p
