// A chemical component from the CCD, as shared/af3/featurise/ccd-component.js reads one: its heavy atoms with
// ideal coordinates, its bonds, its parent - and the two reshapings the featuriser makes of one (a residue's
// leaving atoms dropped, several bonded components as one ligand chain). Fetched from the RCSB, as the page
// fetches it, into a cache (--ccd-dir=<dir>, default ~/.cache/localfold/ccd) - or, given a local CCD file
// (--ccd=<components.cif[.gz]>, wwPDB's whole dictionary; `fetch-weights ccd` downloads it), read from that alone.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <array>
#include <charconv>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <vector>

#ifndef LF_CCD_AVX2
#  if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#    define LF_CCD_AVX2 1
#  else
#    define LF_CCD_AVX2 0
#  endif
#endif
#ifndef LF_CCD_NEON
#  if !defined(__CUDACC__) && defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && \
      (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#    define LF_CCD_NEON 1
#  else
#    define LF_CCD_NEON 0
#  endif
#endif
#if LF_CCD_AVX2
#  include <immintrin.h>
#endif
#if LF_CCD_NEON
#  include <arm_neon.h>
#endif

#include "cif_lines.h"
#include "jsnum.h"
#include "parallel_pool.h"
#include "tables.h"
#include "ccd_metal.h"

namespace lf {

struct CompAtom {
  std::string name;
  int element = 0;
  double charge = 0;
  bool leaving = false;
  bool stereo = false;             // a CCD stereocentre, pdbx_stereo_config R or S (featurise.h chiralKeysOf)
  double x = 0, y = 0, z = 0;
  int componentSlot = -1;          // polymerResidue's: the atom's index in its component
};
struct CompBond { int from, to, order; };
// a bond the job declares (bondedAtomPairs), by chain (asym, from 0), residue (from 1) and atom name
struct BondEnd { int asym; int residue; bool hasAtom; std::string atom; };
struct DeclaredBond { BondEnd from, to; int linkOrder = 1; };   // (the job's bondedAtomOrders - rf3's link chemistry)
// the whole CCD bond graph, hydrogens included (rf3's declaredBondCharge; ccd-component.js graph)
struct CompGraph {
  std::vector<std::string> names, elements; std::vector<bool> leaving;
  std::vector<int> charges;                        // each atom's formal charge, int(float(c)), else 0 (rf3's link chemistry)
  std::vector<std::array<std::string, 3>> bonds;   // atom_id_1, atom_id_2, value_order (upper-cased)
  std::vector<bool> aromatic;                      // each bond's pdbx_aromatic_flag
  bool fromCcd = false;                            // read from a CCD entry (parseCcdComponent), not built
  bool hasConformer = false;                       // conformer: every atom's ideal coordinates, else its model ones,
  std::vector<std::array<double, 3>> conformer;    // else none (featurise.h componentStereoCentres; ccd-component.js)
};
struct CompPart { std::string code; int from, count; bool glycan = false; CompGraph graph; std::string type, oneLetter; bool fromUser = false; };
struct Component {
  std::string code;
  std::vector<CompAtom> atoms;
  std::vector<CompBond> bonds;
  std::string parent;              // "" is null
  std::string type;                // upper-cased _chem_comp.type; empty when unknown
  std::vector<CompPart> residues;  // ligandChain's; empty for one component
  bool smiles = false;             // built from a SMILES (shared/chem), not read from the dictionary
  std::string smilesText;          // ...and that SMILES, for a family that names its atoms by canonical rank
  bool glycan = false;             // _chem_comp.type names a saccharide (parseCcdComponent)
  std::string oneLetter;           // _chem_comp.one_letter_code, "" for ? or absent
  CompGraph graph;
  bool standard = false;           // a standard residue rf3 atomises for its ligand bond (featurise.js)
  bool fromUser = false;           // read from the job's userCCD
};

inline std::string trimWs(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}
inline std::string upper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }
inline std::vector<std::string> splitLines(const std::string& text) {   // text.split(/\r?\n/)
  std::vector<std::string> out;
  size_t start = 0;
  for (size_t i = 0; i <= text.size(); ++i) {
    if (i == text.size() || text[i] == '\n') {
      size_t end = i;
      if (end > start && text[end - 1] == '\r') --end;
      out.push_back(text.substr(start, end - start));
      start = i + 1;
    }
  }
  return out;
}
// a quoted value's quotes (an unquoted C1' keeps its prime)
inline std::string stripQuotes(std::string v) {
  if (v.empty() || (v[0] != '\'' && v[0] != '"')) return v;
  v.erase(0, 1);
  if (!v.empty() && (v.back() == '\'' || v.back() == '"')) v.pop_back();
  return v;
}
// a line's values: a quoted one ends at the first such quote that a space follows ('C1'' is C1')
inline std::vector<std::string> cifFields(const std::string& line) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < line.size()) {
    char c = line[i];
    if (c == '\'' || c == '"') {
      size_t close = line.find(c, i + 1);
      while (close < line.size() - 1 && !std::isspace((unsigned char)line[close + 1])) close = line.find(c, close + 1);
      if (close != std::string::npos) { out.push_back(line.substr(i, close - i + 1)); i = close + 1; continue; }
    }
    if (std::isspace((unsigned char)c)) { ++i; continue; }
    size_t j = i;
    while (j < line.size() && !std::isspace((unsigned char)line[j])) ++j;
    out.push_back(line.substr(i, j - i));
    i = j;
  }
  return out;
}
inline std::string_view stripQuotesView(std::string_view v) {
  if (v.empty() || (v[0] != '\'' && v[0] != '"')) return v;
  v.remove_prefix(1);
  if (!v.empty() && (v.back() == '\'' || v.back() == '"')) v.remove_suffix(1);
  return v;
}
// Split mmCIF text into `data_` blocks, ignoring `data_` lines inside `;...;` multiline text blocks.
inline std::vector<std::string> splitCifDataBlocks(const std::string& text) {
  std::vector<size_t> starts;
  bool inSemi = false;
  for (size_t at = 0; at < text.size();) {
    size_t nl = text.find('\n', at);
    size_t end = nl == std::string::npos ? text.size() : nl;
    bool semi = at < end && text[at] == ';';
    if (inSemi) {
      if (semi) inSemi = false;
    } else if (semi) {
      inSemi = true;
    } else {
      size_t p = at;
      while (p < end && (text[p] == ' ' || text[p] == '\t')) ++p;
      if (end - p >= 5 && cif_detail::ciStartsWith(std::string_view(text).substr(p, end - p), "data_"))
        starts.push_back(at);
    }
    at = nl == std::string::npos ? text.size() : nl + 1;
  }
  std::vector<std::string> out;
  for (size_t i = 0; i < starts.size(); ++i)
    out.push_back(text.substr(starts[i], (i + 1 < starts.size() ? starts[i + 1] : text.size()) - starts[i]));
  return out;
}
struct CifLoop { std::vector<std::string> columns; std::vector<std::vector<std::string>> rows; };
struct CifLoopView {
  std::vector<std::string_view> columns;
  std::vector<std::string_view> cells;    // flat row-major: row r, col c -> cells[r * ncols + c]
  std::deque<std::string> singleStorage;  // owns joined single-row / multiline values (stable addresses)
  size_t numRows() const { return columns.empty() ? 0 : cells.size() / columns.size(); }
  std::string_view cell(size_t r, size_t c) const { return cells[r * columns.size() + c]; }
  int col(std::string_view name) const {
    for (size_t i = 0; i < columns.size(); ++i) if (columns[i] == name) return (int)i;
    return -1;
  }
};
inline bool ccdIsSpace(unsigned char c) { return c == ' ' || (unsigned)(c - '\t') <= 4; }
inline bool ccdIsDigit(unsigned char c) { return (unsigned)(c - '0') <= 9; }
inline char ccdToUpper(unsigned char c) { return (unsigned)(c - 'a') <= 25 ? (char)(c - 32) : (char)c; }
inline char ccdToLower(unsigned char c) { return (unsigned)(c - 'A') <= 25 ? (char)(c + 32) : (char)c; }
inline bool ccdIsWord(unsigned char c) {
  return (unsigned)(c - 'a') <= 25 || (unsigned)(c - 'A') <= 25 || (unsigned)(c - '0') <= 9 || c == '_';
}
inline double ccdPow10(int e) {
  static constexpr double kPow10[23] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
    1e20, 1e21, 1e22
  };
  return kPow10[e];
}
inline double ccdFinishDecimal(const char* begin, const char* end, bool neg,
                               uint64_t mant, bool mantExact, bool sawNonZero,
                               int exp10, bool expSafe) {
  if (!sawNonZero) return neg ? -0.0 : 0.0;
  // Exact single-rounding IEEE 754 binary64 conversion (Clinger's theorem).
  if (mantExact && mant <= 9007199254740991ULL && expSafe && exp10 >= -22 && exp10 <= 22) {
    const double v = exp10 >= 0 ? (double)mant * ccdPow10(exp10) : (double)mant / ccdPow10(-exp10);
    return neg ? -v : v;
  }
#ifndef __APPLE__
  const char* p = (begin < end && (*begin == '+' || *begin == '-')) ? begin + 1 : begin;
  double out = 0.0;
  auto r = std::from_chars(p, end, out);
  if (r.ec == std::errc() && r.ptr == end) return neg ? -out : out;
#endif
  const size_t len = (size_t)(end - begin);
  char buf[64];
  if (len < sizeof(buf)) {
    std::memcpy(buf, begin, len);
    buf[len] = '\0';
    return std::strtod(buf, nullptr);
  }
  std::string tmp(begin, len);
  return std::strtod(tmp.c_str(), nullptr);
}
inline bool ccdParseStrictDouble(std::string_view sv, double& out) {
  const char* const data = sv.data();
  const size_t n = sv.size();
  if (n == 0) return false;
  size_t i = 0;
  bool neg = false;
  if (data[i] == '+' || data[i] == '-') { neg = (data[i] == '-'); ++i; }
  uint64_t mant = 0;
  int sigDigits = 0;
  int exp10 = 0;
  bool mantExact = true;
  bool sawNonZero = false;
  bool any = false;
  while (i < n && ccdIsDigit((unsigned char)data[i])) {
    const unsigned d = (unsigned)(data[i] - '0');
    ++i;
    any = true;
    if (d != 0 || sawNonZero) {
      sawNonZero = true;
      if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; }
      else { mantExact = false; if (exp10 < 10000) ++exp10; }
    }
  }
  if (i < n && data[i] == '.') {
    ++i;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      const unsigned d = (unsigned)(data[i] - '0');
      ++i;
      any = true;
      if (d != 0 || sawNonZero) {
        sawNonZero = true;
        if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; if (exp10 > -10000) --exp10; }
        else { mantExact = false; }
      } else if (exp10 > -10000) {
        --exp10;
      }
    }
  }
  if (!any) return false;
  bool expSafe = (exp10 > -10000 && exp10 < 10000);
  if (i < n && (data[i] == 'e' || data[i] == 'E')) {
    ++i;
    bool eNeg = false;
    if (i < n && (data[i] == '+' || data[i] == '-')) { eNeg = (data[i] == '-'); ++i; }
    const size_t ed = i;
    int eVal = 0;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      if (eVal < 10000) eVal = eVal * 10 + (data[i] - '0');
      else expSafe = false;
      ++i;
    }
    if (i == ed) return false;
    exp10 += eNeg ? -eVal : eVal;
  }
  if (i != n) return false;
  out = ccdFinishDecimal(data, data + n, neg, mant, mantExact, sawNonZero, exp10, expSafe);
  return std::isfinite(out);
}
// (each atom's coordinates as Python's float() reads them: colabfold-jax _cif_centres, ccd-component.js conformerOf)
inline bool ccdPythonFloat(std::string_view sv, double& out) {
  size_t b = 0, e = sv.size();
  while (b < e && (sv[b] == ' ' || sv[b] == '\t')) ++b;
  while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t')) --e;
  if (b == e) return false;
  return ccdParseStrictDouble(sv.substr(b, e - b), out);
}
inline int ccdParseGraphCharge(std::string_view q) {
  const size_t n = q.size();
  if (n == 0) return 0;
  if (n == 1) return ccdIsDigit((unsigned char)q[0]) ? (int)(q[0] - '0') : 0;
  if (n == 2 && (q[0] == '+' || q[0] == '-')) {
    if (!ccdIsDigit((unsigned char)q[1])) return 0;
    const int d = (int)(q[1] - '0');
    return q[0] == '-' ? -d : d;
  }
  double v = NAN;
  if (!ccdParseStrictDouble(q, v) || v < -99.0 || v > 99.0) return 0;
  return (int)std::trunc(v);
}
inline CifLoopView loopViewOf(std::string_view text, std::string_view prefix) {
  CifLoopView loop;
  std::vector<std::pair<std::string_view, size_t>> single;
  bool inHeader = false, inBody = false, loopHeader = false;
  const char* const data = text.data();
  const size_t n = text.size();
  const size_t plen = prefix.size();
  auto hasTagPrefix = [&](std::string_view sv) {
    return sv.size() > plen && sv[plen] == '.' && cif_detail::ciStartsWith(sv, prefix);
  };
  auto isEnd = [&](std::string_view sv) {
    if (sv.empty()) return false;
    if (sv[0] == '_') return true;
    const bool end5 = sv.size() == 5 || (sv.size() > 5 && ccdIsSpace((unsigned char)sv[5]));
    const bool isGlobal = sv.size() >= 7 && cif_detail::ciStartsWith(sv, "global_") &&
                          (sv.size() == 7 || ccdIsSpace((unsigned char)sv[7]));
    return cif_detail::ciStartsWith(sv, "data_") || cif_detail::ciStartsWith(sv, "save_") || isGlobal ||
           (cif_detail::ciStartsWith(sv, "stop_") && end5) || (cif_detail::ciStartsWith(sv, "loop_") && end5);
  };
  auto appendRowTokens = [&](std::string_view sv, size_t curPos) {
    const size_t ncols = loop.columns.size();
    if (!inBody && ncols > 0) {
      const size_t rem = curPos <= n ? n - curPos : 0;
      const size_t estCells = std::min<size_t>(rem / 4 + ncols, ncols * 2048);
      if (estCells > loop.cells.capacity()) loop.cells.reserve(estCells);
    }
    static constexpr uint8_t kCifDelim[256] = {
      0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0, // \t \n \v \f \r
      0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
      1,0,2,3,0,0,0,2,0,0,0,0,0,0,0,0, // ' '=1, '"'=2, '#'=3, '\''=2
    };
    size_t i = 0;
    const char* const td = sv.data();
    const size_t tn = sv.size();
    while (i < tn) {
      const uint8_t cls = kCifDelim[(unsigned char)td[i]];
      if (cls == 1) { ++i; continue; }
      if (cls == 3) break;
      if (cls == 2) {
        const char qc = td[i];
        size_t close = sv.find(qc, i + 1);
        while (close != std::string_view::npos && close + 1 < tn &&
               !ccdIsSpace((unsigned char)td[close + 1]))
          close = sv.find(qc, close + 1);
        if (close != std::string_view::npos) {
          loop.cells.push_back(stripQuotesView(sv.substr(i, close - i + 1)));
          inBody = true;
          i = close + 1;
          continue;
        }
      }
      size_t j = i + 1;
      while (j < tn && kCifDelim[(unsigned char)td[j]] != 1) ++j;
      loop.cells.push_back(stripQuotesView(sv.substr(i, j - i)));   // (a quote never closed: stripped all the same)
      inBody = true;
      i = j;
    }
  };
  size_t pos = 0;
  while (pos <= n) {
    if (!inHeader && pos < n) {
      const char c0 = data[pos];
      if ((unsigned char)c0 > 32 && c0 != ';' && c0 != 'l' && c0 != 'L' && c0 != '_') {
        const void* nl = std::memchr(data + pos, '\n', n - pos);
        pos = nl ? (size_t)((const char*)nl - data) + 1 : n + 1;
        continue;
      }
    }
    const std::string_view raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw.front() == ';') {
      std::string block(raw.substr(1));
      if (!block.empty() && block.back() == '\r') block.pop_back();
      bool closed = false;
      std::string_view afterClose;
      while (pos <= n) {
        const auto next = cif_detail::nextRawLine(text, pos);
        if (!next.empty() && next.front() == ';') {
          closed = true;
          afterClose = cif_detail::trimView(next.substr(1));
          break;
        }
        std::string_view part = next;
        if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
        if (!block.empty()) block += '\n';
        block.append(part.data(), part.size());
      }
      if (!closed) throw std::runtime_error(std::string(prefix) + " has an unterminated mmCIF text field");
      if (!inHeader) continue;
      if (loopHeader) {
        loop.singleStorage.push_back(trimWs(block));
        loop.cells.emplace_back(loop.singleStorage.back());
        inBody = true;
        if (!afterClose.empty() && afterClose[0] != '#') {
          if (isEnd(afterClose)) break;
          appendRowTokens(afterClose, pos);
        }
      } else {
        if (single.empty() || single.back().first != loop.columns.back()) {
          loop.singleStorage.push_back(trimWs(block));
          single.emplace_back(loop.columns.back(), loop.singleStorage.size() - 1);
        }
        if (!afterClose.empty() && afterClose[0] != '#') {
          if (hasTagPrefix(afterClose)) {
            std::string_view rest = afterClose.substr(plen + 1);
            size_t colEnd = 0;
            while (colEnd < rest.size() && !ccdIsSpace((unsigned char)rest[colEnd])) ++colEnd;
            std::string_view colName = rest.substr(0, colEnd);
            if (!colName.empty()) {
              loop.columns.push_back(colName);
              size_t p = colEnd;
              while (p < rest.size() && ccdIsSpace((unsigned char)rest[p])) ++p;
              if (p < rest.size() && rest[p] != '#') {
                std::string joined;
                for (const auto& f : cifFields(std::string(rest.substr(p)))) {
                  if (f[0] == '#') break;
                  if (!joined.empty()) joined += ' ';
                  joined += f;
                }
                if (!joined.empty()) {
                  loop.singleStorage.push_back(stripQuotes(std::move(joined)));
                  single.emplace_back(colName, loop.singleStorage.size() - 1);
                }
              }
            }
          } else if (isEnd(afterClose)) {
            break;
          }
        }
      }
      continue;
    }
    std::vector<std::string_view> tags;
    if (cif_detail::loopColumns(text, raw, pos, tags)) {
      if (!loop.columns.empty()) break;
      if (tags.empty() || !hasTagPrefix(tags.front())) continue;
      loop.columns.reserve(tags.size());
      for (auto tag : tags) {
        if (!hasTagPrefix(tag)) throw std::runtime_error(std::string(prefix) + ": mixed categories in loop");
        loop.columns.push_back(tag.substr(plen + 1));
      }
      inHeader = true;
      loopHeader = true;
      continue;
    }
    const std::string_view trimmed = cif_detail::trimView(raw);
    if (trimmed.empty() || trimmed[0] == '#') continue;   // (a blank line or a comment does not end a loop)
    if (hasTagPrefix(trimmed)) {
      if (inBody) break;
      if (!inHeader) loop.columns.reserve(16);
      std::string_view rest = trimmed.substr(plen + 1);
      size_t colEnd = 0;
      while (colEnd < rest.size() && !ccdIsSpace((unsigned char)rest[colEnd])) ++colEnd;
      std::string_view colName = rest.substr(0, colEnd);
      if (colName.empty()) continue;
      loop.columns.push_back(colName);
      loopHeader = false;
      inHeader = true;
      size_t p = colEnd;
      while (p < rest.size() && ccdIsSpace((unsigned char)rest[p])) ++p;
      if (p < rest.size() && rest[p] != '#') {
        std::string joined;
        for (const auto& f : cifFields(std::string(rest.substr(p)))) {
          if (f[0] == '#') break;
          if (!joined.empty()) joined += ' ';
          joined += f;
        }
        if (!joined.empty()) {
          single.emplace_back(colName, loop.singleStorage.size());
          loop.singleStorage.push_back(stripQuotes(std::move(joined)));
        }
      }
      continue;
    }
    if (!inHeader) continue;
    if (isEnd(trimmed)) break;
    if (!loopHeader) {
      if (!single.empty() && single.back().first == loop.columns.back()) continue;
      auto nextFields = cifFields(std::string(trimmed));
      if (!nextFields.empty() && nextFields[0][0] != '#') {
        single.emplace_back(loop.columns.back(), loop.singleStorage.size());
        loop.singleStorage.push_back(stripQuotes(nextFields[0]));
      }
      continue;
    }
    appendRowTokens(trimmed, pos);
  }
  // CIF 1.1 section 63 groups the entire loop body by column count.
  // Physical lines can split a row or contain several complete rows.
  if (!loop.columns.empty() && loop.cells.size() % loop.columns.size() != 0)
    throw std::runtime_error(std::string(prefix) + " row " + std::to_string(loop.numRows() + 1) + " does not have one value for each of the " + std::to_string(loop.columns.size()) + " columns");
  if (loop.cells.empty() && !single.empty()) {
    loop.cells.reserve(loop.columns.size());
    for (std::string_view item : loop.columns) {
      std::string_view v;
      for (const auto& [k, idx] : single) if (k == item) { v = loop.singleStorage[idx]; break; }
      loop.cells.push_back(v);
    }
  }
  return loop;
}
inline CifLoop loopOf(const std::string& text, const std::string& prefix) {
  CifLoopView v = loopViewOf(text, prefix);
  CifLoop loop;
  loop.columns.reserve(v.columns.size());
  for (std::string_view c : v.columns) loop.columns.emplace_back(c);
  const size_t nrows = v.numRows(), ncols = v.columns.size();
  loop.rows.reserve(nrows);
  for (size_t r = 0; r < nrows; ++r) {
    std::vector<std::string> row;
    row.reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) row.emplace_back(v.cell(r, c));
    loop.rows.push_back(std::move(row));
  }
  return loop;
}
// Read a scalar value outside comments, loop headers and unrelated text fields, falling back to
// the first row of a `<prefix>` `loop_` table (matching shared/af3/featurise/ccd-component.js chemCompValue).
inline std::string cifValue(const std::string& text, const std::string& key) {
  // A component ID usually precedes all the atom and bond rows. Scan views up
  // to the requested value instead of splitting and copying the entire block.
  const std::string_view tv(text);
  const size_t dot = key.find('.');
  const std::string_view keyPrefix = (dot != std::string::npos && dot > 0 && dot + 1 < key.size())
                                         ? std::string_view(key).substr(0, dot + 1)
                                         : std::string_view();
  auto tagCategory = [](std::string_view tag) -> std::string_view {
    const size_t d = tag.find('.');
    return d == std::string_view::npos ? tag : tag.substr(0, d + 1);
  };
  auto firstValue = [](std::string_view value) {
    return stripQuotes(cifFields(std::string(value)).front());
  };
  size_t firstMatchingLoopPos = std::string_view::npos;
  const size_t n = tv.size();
  for (size_t pos = 0; pos <= n; ) {
    const size_t lineStart = pos;
    const auto raw = cif_detail::nextRawLine(tv, pos);
    if (!raw.empty() && raw.front() == ';') { cif_detail::skipTextField(tv, pos); continue; }
    const auto line = cif_detail::trimView(raw);
    if (line.empty() || line[0] == '#') continue;
    if (cif_detail::ciStartsWith(line, "loop_") && (line.size() == 5 || ccdIsSpace((unsigned char)line[5]))) {
      std::vector<std::string_view> tags;
      size_t loopPos = pos;
      cif_detail::loopColumns(tv, raw, loopPos, tags);
      // If a different-category tag appears with an inline value on the same line (e.g. an empty
      // `loop_\n_x.a` followed by scalar `_chem_comp.id inline`), stop the loop header before it.
      if (tags.size() >= 2) {
        const std::string_view firstCat = tagCategory(tags.front());
        const std::string_view lastTag = tags.back();
        if (!cif_detail::ciStartsWith(lastTag, firstCat) || tagCategory(lastTag).size() != firstCat.size()) {
          const size_t lastEnd = (size_t)(lastTag.data() - tv.data()) + lastTag.size();
          size_t eol = tv.find('\n', lastEnd);
          if (eol == std::string_view::npos) eol = n;
          const std::string_view tail = cif_detail::trimView(tv.substr(lastEnd, eol - lastEnd));
          if (!tail.empty() && tail[0] != '#') {
            pos = (size_t)(lastTag.data() - tv.data());
            continue;
          }
        }
      }
      pos = loopPos;
      if (firstMatchingLoopPos == std::string_view::npos && !keyPrefix.empty() && !tags.empty()) {
        bool allMatch = true;
        for (auto tag : tags) {
          if (!cif_detail::ciStartsWith(tag, keyPrefix)) { allMatch = false; break; }
        }
        if (allMatch) firstMatchingLoopPos = lineStart;
      }
      continue;
    }
    if (line[0] != '_' || !cif_detail::ciStartsWith(line, key)) continue;
    if (line.size() > key.size() && !ccdIsSpace((unsigned char)line[key.size()])) continue;
    std::string_view rest = line.substr(key.size());
    while (!rest.empty() && ccdIsSpace((unsigned char)rest.front())) rest.remove_prefix(1);
    if (!rest.empty() && rest.front() != '#') return firstValue(rest);
    while (pos <= n) {
      const size_t saved = pos;
      const auto next = cif_detail::nextRawLine(tv, pos);
      if (!next.empty() && next.front() == ';') {
        std::string block(next.substr(1));
        if (!block.empty() && block.back() == '\r') block.pop_back();
        bool closed = false;
        while (pos <= n) {
          const auto nl = cif_detail::nextRawLine(tv, pos);
          if (!nl.empty() && nl.front() == ';') { closed = true; break; }
          std::string_view part = nl;
          if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
          if (!block.empty()) block += '\n';
          block.append(part.data(), part.size());
        }
        if (!closed) throw std::runtime_error(key + " has an unterminated mmCIF semicolon text block");
        return trimWs(block);
      }
      const auto nextTrimmed = cif_detail::trimView(next);
      if (nextTrimmed.empty() || nextTrimmed[0] == '#') continue;
      const bool nextLoop = cif_detail::ciStartsWith(nextTrimmed, "loop_") &&
                            (nextTrimmed.size() == 5 || ccdIsSpace((unsigned char)nextTrimmed[5]));
      if (nextTrimmed[0] == '_' || nextLoop || cif_detail::ciStartsWith(nextTrimmed, "data_")) {
        pos = saved;
        break;
      }
      return firstValue(nextTrimmed);
    }
  }
  if (firstMatchingLoopPos != std::string_view::npos) {
    const std::string_view prefix = std::string_view(key).substr(0, dot);
    const std::string_view field = std::string_view(key).substr(dot + 1);
    const CifLoopView loop = loopViewOf(tv.substr(firstMatchingLoopPos), prefix);
    if (loop.numRows() > 0) {
      for (size_t idx = 0; idx < loop.columns.size(); ++idx) {
        if (loop.columns[idx].size() == field.size() && cif_detail::ciStartsWith(loop.columns[idx], field))
          return std::string(loop.cell(0, idx));
      }
    }
  }
  return "";
}

inline int elementNumber(const std::string& symbol) {      // ELEMENT_SYMBOLS.indexOf(symbol) + 1
  static const std::array<std::array<int, 27>, 26> table = [] {
    std::array<std::array<int, 27>, 26> t{};
    const auto& s = elementSymbols();
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i].size() == 1 && s[i][0] >= 'A' && s[i][0] <= 'Z') t[s[i][0] - 'A'][0] = (int)i + 1;
      else if (s[i].size() == 2 && s[i][0] >= 'A' && s[i][0] <= 'Z' && s[i][1] >= 'A' && s[i][1] <= 'Z')
        t[s[i][0] - 'A'][s[i][1] - 'A' + 1] = (int)i + 1;
    }
    return t;
  }();
  if (symbol.size() == 1 && symbol[0] >= 'A' && symbol[0] <= 'Z') return table[symbol[0] - 'A'][0];
  if (symbol.size() == 2 && symbol[0] >= 'A' && symbol[0] <= 'Z' && symbol[1] >= 'A' && symbol[1] <= 'Z')
    return table[symbol[0] - 'A'][symbol[1] - 'A' + 1];
  const auto& s = elementSymbols();
  for (size_t i = 0; i < s.size(); ++i) if (s[i] == symbol) return (int)i + 1;
  return 0;
}

inline double parseFloatView(std::string_view text) {
  const char* const data = text.data();
  const size_t n = text.size();
  size_t i = 0;
  while (i < n && ccdIsSpace((unsigned char)data[i])) ++i;
  const size_t start = i;
  bool neg = false;
  if (i < n && (data[i] == '+' || data[i] == '-')) { neg = (data[i] == '-'); ++i; }
  if (n - i >= 8 && std::memcmp(data + i, "Infinity", 8) == 0) return neg ? -INFINITY : INFINITY;
  uint64_t mant = 0;
  int sigDigits = 0;
  int exp10 = 0;
  bool mantExact = true;
  bool sawNonZero = false;
  bool any = false;
  while (i < n && ccdIsDigit((unsigned char)data[i])) {
    const unsigned d = (unsigned)(data[i] - '0');
    ++i;
    any = true;
    if (d != 0 || sawNonZero) {
      sawNonZero = true;
      if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; }
      else { mantExact = false; if (exp10 < 10000) ++exp10; }
    }
  }
  if (i < n && data[i] == '.') {
    ++i;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      const unsigned d = (unsigned)(data[i] - '0');
      ++i;
      any = true;
      if (d != 0 || sawNonZero) {
        sawNonZero = true;
        if (sigDigits < 15) { mant = mant * 10 + d; ++sigDigits; if (exp10 > -10000) --exp10; }
        else { mantExact = false; }
      } else if (exp10 > -10000) {
        --exp10;
      }
    }
  }
  if (!any) return NAN;
  bool expSafe = (exp10 > -10000 && exp10 < 10000);
  if (i < n && (data[i] == 'e' || data[i] == 'E')) {
    const size_t save = i++;
    bool eNeg = false;
    if (i < n && (data[i] == '+' || data[i] == '-')) { eNeg = (data[i] == '-'); ++i; }
    const size_t ed = i;
    int eVal = 0;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      if (eVal < 10000) eVal = eVal * 10 + (data[i] - '0');
      else expSafe = false;
      ++i;
    }
    if (i == ed) i = save;
    else exp10 += eNeg ? -eVal : eVal;
  }
  return ccdFinishDecimal(data + start, data + i, neg, mant, mantExact, sawNonZero, exp10, expSafe);
}
inline std::string upperView(std::string_view sv) {
  std::string out(sv);
  for (auto& c : out) c = ccdToUpper((unsigned char)c);
  return out;
}
inline int elementNumberView(std::string_view sym) {
  static const std::array<std::array<int, 27>, 26> table = [] {
    std::array<std::array<int, 27>, 26> t{};
    const auto& s = elementSymbols();
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i].size() == 1 && s[i][0] >= 'A' && s[i][0] <= 'Z') t[s[i][0] - 'A'][0] = (int)i + 1;
      else if (s[i].size() == 2 && s[i][0] >= 'A' && s[i][0] <= 'Z' && s[i][1] >= 'A' && s[i][1] <= 'Z')
        t[s[i][0] - 'A'][s[i][1] - 'A' + 1] = (int)i + 1;
    }
    return t;
  }();
  if (sym.size() == 1) {
    char c0 = ccdToUpper((unsigned char)sym[0]);
    if (c0 >= 'A' && c0 <= 'Z') return table[c0 - 'A'][0];
  } else if (sym.size() == 2) {
    char c0 = ccdToUpper((unsigned char)sym[0]), c1 = ccdToUpper((unsigned char)sym[1]);
    if (c0 >= 'A' && c0 <= 'Z' && c1 >= 'A' && c1 <= 'Z') return table[c0 - 'A'][c1 - 'A' + 1];
  }
  return elementNumber(upperView(sym));
}
inline void rejectDeclaredCcdMetalBondsWithId(const CifLoopView& metalBonds, const std::string& compId) {
  const int iCoord = metalBonds.col("pdbx_metal_coordination_flag");
  const int iPi = metalBonds.col("pdbx_metal_pi_flag");
  if (iCoord < 0 && iPi < 0) return;
  const size_t nrows = metalBonds.numRows();
  for (size_t r = 0; r < nrows; ++r) {
    rejectDeclaredCcdMetalBond(iCoord >= 0 ? upperView(metalBonds.cell(r, (size_t)iCoord)) : std::string(),
                               iPi >= 0 ? upperView(metalBonds.cell(r, (size_t)iPi)) : std::string(),
                               compId);
  }
}
inline void rejectDeclaredCcdMetalBonds(const CifLoopView& metalBonds, const std::string& text) {
  if (metalBonds.col("pdbx_metal_coordination_flag") < 0 && metalBonds.col("pdbx_metal_pi_flag") < 0) return;
  rejectDeclaredCcdMetalBondsWithId(metalBonds, cifValue(text, "_chem_comp.id"));
}
inline void rejectDeclaredCcdMetalBonds(const std::string& text) {
  rejectDeclaredCcdMetalBonds(loopViewOf(text, "_chem_comp_bond"), text);
}

struct ChemCompMeta {
  std::string code, parent, type, oneLetter;
  bool glycan = false;
};
inline ChemCompMeta scanChemCompMeta(std::string_view text) {
  ChemCompMeta meta;
  bool haveId = false, haveParent = false, haveType = false, haveLetter = false;
  auto checkGlycan = [&](std::string_view tv) {
    if (tv.empty() || tv == "?" || tv == ".") return;
    constexpr std::string_view kSac = "saccharide";
    if (tv.size() < kSac.size()) return;
    const size_t limit = tv.size() - kSac.size();
    for (size_t p = 0; p <= limit; ++p) {
      if (ccdToLower((unsigned char)tv[p]) != 's') continue;
      bool ok = true;
      for (size_t k = 1; k < kSac.size(); ++k)
        if (ccdToLower((unsigned char)tv[p + k]) != kSac[k]) { ok = false; break; }
      if (!ok) continue;
      const bool leftOk = (p == 0 || !ccdIsWord((unsigned char)tv[p - 1]));
      const bool rightOk = (p + kSac.size() >= tv.size() || !ccdIsWord((unsigned char)tv[p + kSac.size()]));
      if (leftOk && rightOk) { meta.glycan = true; break; }
    }
  };
  auto ciEq = [](std::string_view a, std::string_view b) {
    return a.size() == b.size() && cif_detail::ciStartsWith(a, b);
  };
  auto assignField = [&](int which, std::string val) {
    if (which == 1) { haveId = true; meta.code = std::move(val); }
    else if (which == 2) { haveParent = true; meta.parent = std::move(val); }
    else if (which == 3) { haveType = true; checkGlycan(val); meta.type = std::move(val); }
    else if (which == 4) { haveLetter = true; meta.oneLetter = std::move(val); }
  };
  constexpr std::string_view kPrefix = "_chem_comp.";
  const size_t n = text.size();
  size_t firstChemCompLoopPos = std::string_view::npos;
  size_t pos = 0;
  while (pos <= n) {
    const size_t lineStart = pos;
    const std::string_view raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw.front() == ';') { cif_detail::skipTextField(text, pos); continue; }
    std::vector<std::string_view> tags;
    size_t loopPos = pos;
    if (cif_detail::loopColumns(text, raw, loopPos, tags)) {
      auto tagCategory = [](std::string_view tag) -> std::string_view {
        const size_t d = tag.find('.');
        return d == std::string_view::npos ? tag : tag.substr(0, d + 1);
      };
      if (tags.size() >= 2) {
        const std::string_view firstCat = tagCategory(tags.front());
        const std::string_view lastTag = tags.back();
        if (!cif_detail::ciStartsWith(lastTag, firstCat) || tagCategory(lastTag).size() != firstCat.size()) {
          const size_t lastEnd = (size_t)(lastTag.data() - text.data()) + lastTag.size();
          size_t eol = text.find('\n', lastEnd);
          if (eol == std::string_view::npos) eol = n;
          const std::string_view tail = cif_detail::trimView(text.substr(lastEnd, eol - lastEnd));
          if (!tail.empty() && tail[0] != '#') {
            pos = (size_t)(lastTag.data() - text.data());
            continue;
          }
        }
      }
      pos = loopPos;
      if (firstChemCompLoopPos == std::string_view::npos && !tags.empty()) {
        bool allMatch = true;
        for (auto tag : tags) {
          if (!cif_detail::ciStartsWith(tag, kPrefix)) { allMatch = false; break; }
        }
        if (allMatch) firstChemCompLoopPos = lineStart;
      }
      continue;
    }
    const std::string_view trimmed = cif_detail::trimView(raw);
    if (trimmed.empty() || trimmed[0] != '_') continue;
    size_t kEnd = 0;
    while (kEnd < trimmed.size() && !ccdIsSpace((unsigned char)trimmed[kEnd])) ++kEnd;
    const std::string_view tag = trimmed.substr(0, kEnd);
    if (tag.size() <= kPrefix.size() || !cif_detail::ciStartsWith(tag, kPrefix)) continue;
    const std::string_view suf = tag.substr(kPrefix.size());
    int which = 0;
    if (!haveId && ciEq(suf, "id")) which = 1;
    else if (!haveParent && ciEq(suf, "mon_nstd_parent_comp_id")) which = 2;
    else if (!haveType && ciEq(suf, "type")) which = 3;
    else if (!haveLetter && ciEq(suf, "one_letter_code")) which = 4;
    if (!which) continue;
    size_t vStart = kEnd;
    while (vStart < trimmed.size() && ccdIsSpace((unsigned char)trimmed[vStart])) ++vStart;
    if (vStart < trimmed.size() && trimmed[vStart] != '#') {
      std::string_view rest = trimmed.substr(vStart);
      std::string_view tok;
      if (rest[0] == '\'' || rest[0] == '"') {
        const char qc = rest[0];
        size_t close = rest.find(qc, 1);
        while (close != std::string_view::npos && close + 1 < rest.size() && !ccdIsSpace((unsigned char)rest[close + 1]))
          close = rest.find(qc, close + 1);
        if (close != std::string_view::npos) tok = rest.substr(1, close - 1);
        else {
          size_t j = 0;
          while (j < rest.size() && !ccdIsSpace((unsigned char)rest[j])) ++j;
          tok = stripQuotesView(rest.substr(0, j));
        }
      } else {
        size_t j = 0;
        while (j < rest.size() && !ccdIsSpace((unsigned char)rest[j])) ++j;
        tok = stripQuotesView(rest.substr(0, j));
      }
      assignField(which, std::string(tok));
      if (haveId && haveParent && haveType && haveLetter) break;
      continue;
    }
    while (pos <= n) {
      const size_t saved = pos;
      const auto next = cif_detail::nextRawLine(text, pos);
      if (!next.empty() && next.front() == ';') {
        std::string block(next.substr(1));
        if (!block.empty() && block.back() == '\r') block.pop_back();
        bool closed = false;
        while (pos <= n) {
          const auto nl = cif_detail::nextRawLine(text, pos);
          if (!nl.empty() && nl.front() == ';') { closed = true; break; }
          std::string_view part = nl;
          if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
          if (!block.empty()) block += '\n';
          block.append(part.data(), part.size());
        }
        if (!closed) throw std::runtime_error("_chem_comp has an unterminated mmCIF semicolon text block");
        assignField(which, trimWs(block));
        break;
      }
      const auto nextTrimmed = cif_detail::trimView(next);
      if (nextTrimmed.empty() || nextTrimmed[0] == '#') continue;
      const bool nextLoop = cif_detail::ciStartsWith(nextTrimmed, "loop_") &&
                            (nextTrimmed.size() == 5 || ccdIsSpace((unsigned char)nextTrimmed[5]));
      if (nextTrimmed[0] == '_' || nextLoop || cif_detail::ciStartsWith(nextTrimmed, "data_")) {
        pos = saved;
        break;
      }
      auto nextFields = cifFields(std::string(nextTrimmed));
      if (!nextFields.empty() && nextFields[0][0] != '#')
        assignField(which, stripQuotes(nextFields[0]));
      break;
    }
    if (haveId && haveParent && haveType && haveLetter) break;
  }
  if (firstChemCompLoopPos != std::string_view::npos && !(haveId && haveParent && haveType && haveLetter)) {
    const CifLoopView loop = loopViewOf(text.substr(firstChemCompLoopPos), "_chem_comp");
    if (loop.numRows() > 0) {
      for (size_t idx = 0; idx < loop.columns.size(); ++idx) {
        const std::string_view col = loop.columns[idx];
        if (!haveId && ciEq(col, "id")) assignField(1, std::string(loop.cell(0, idx)));
        else if (!haveParent && ciEq(col, "mon_nstd_parent_comp_id")) assignField(2, std::string(loop.cell(0, idx)));
        else if (!haveType && ciEq(col, "type")) assignField(3, std::string(loop.cell(0, idx)));
        else if (!haveLetter && ciEq(col, "one_letter_code")) assignField(4, std::string(loop.cell(0, idx)));
      }
    }
  }
  return meta;
}

enum class CcdCoordinates { CentredRounded, RawIdeal };
inline Component parseCcdComponentView(std::string_view text, bool annotated = false,
                                       CcdCoordinates coordinates = CcdCoordinates::CentredRounded) {
  ChemCompMeta meta = scanChemCompMeta(text);
  CifLoopView bondLoop;
  bool haveBondLoop = false;
  if (annotated) {
    bondLoop = loopViewOf(text, "_chem_comp_bond");
    haveBondLoop = true;
    rejectDeclaredCcdMetalBondsWithId(bondLoop, meta.code);
  }
  Component c;
  c.code = std::move(meta.code);
  if (c.code.empty() || c.code == "?" || c.code == ".") throw std::runtime_error("this mmCIF has no _chem_comp.id");
  CifLoopView atomLoop = loopViewOf(text, "_chem_comp_atom");
  const size_t nAtomRows = atomLoop.numRows();
  const int cAtomId = atomLoop.col("atom_id"), cTypeSym = atomLoop.col("type_symbol"), cCharge = atomLoop.col("charge"),
            cLeaving = atomLoop.col("pdbx_leaving_atom_flag"), cStereo = atomLoop.col("pdbx_stereo_config");
  const int cIdeal[3] = {atomLoop.col("pdbx_model_Cartn_x_ideal"), atomLoop.col("pdbx_model_Cartn_y_ideal"), atomLoop.col("pdbx_model_Cartn_z_ideal")};
  const int cModel[3] = {atomLoop.col("model_Cartn_x"), atomLoop.col("model_Cartn_y"), atomLoop.col("model_Cartn_z")};
  auto isHydrogenSym = [](std::string_view sym) {
    return sym.size() == 1 && (sym[0] == 'H' || sym[0] == 'h' || sym[0] == 'D' || sym[0] == 'd');
  };
  const bool hasIdealCols = cIdeal[0] >= 0 && cIdeal[1] >= 0 && cIdeal[2] >= 0;
  const bool hasModelCols = cModel[0] >= 0 && cModel[1] >= 0 && cModel[2] >= 0;
  const size_t nAtomCols = atomLoop.columns.size();
  const std::string_view* const atomCells = atomLoop.cells.data();

  std::vector<size_t> heavyIdx;
  heavyIdx.reserve(nAtomRows);
  for (size_t r = 0; r < nAtomRows; ++r) {
    if (cTypeSym < 0 || !isHydrogenSym(atomCells[r * nAtomCols + (size_t)cTypeSym])) heavyIdx.push_back(r);
  }
  if (heavyIdx.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  const bool monatomic = heavyIdx.size() == 1;

  // Single-pass coordinate parse: if every row passes Python's float() on ideal (or model),
  // reuse the same parsed doubles for both heavy-atom coordinates and graph.conformer.
  bool ideal = hasIdealCols;
  bool conformerReady = false;
  std::vector<std::array<double, 3>> allCoords;
  std::vector<std::array<double, 3>> heavyCoords;
  auto tryAllRowsStrict = [&](const int cols[3]) -> bool {
    allCoords.resize(nAtomRows);
    for (size_t r = 0; r < nAtomRows; ++r) {
      const std::string_view* row = atomCells + r * nAtomCols;
      if (!ccdPythonFloat(row[cols[0]], allCoords[r][0]) ||
          !ccdPythonFloat(row[cols[1]], allCoords[r][1]) ||
          !ccdPythonFloat(row[cols[2]], allCoords[r][2])) {
        return false;
      }
    }
    return true;
  };
  const bool reuseIdeal = hasIdealCols && tryAllRowsStrict(cIdeal);
  bool reuseModel = false;
  if (reuseIdeal) {
    ideal = true;
    conformerReady = true;
  } else {
    if (hasIdealCols) {
      heavyCoords.resize(heavyIdx.size(), {NAN, NAN, NAN});
      for (size_t h = 0; h < heavyIdx.size(); ++h) {
        const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
        for (int a = 0; a < 3; ++a) {
          const double v = parseFloatView(row[cIdeal[a]]);
          heavyCoords[h][a] = v;
          if (!std::isfinite(v)) ideal = false;
        }
      }
    }
    if (!ideal) {
      if (hasModelCols && tryAllRowsStrict(cModel)) {
        reuseModel = true;
        conformerReady = true;
      } else {
        heavyCoords.resize(heavyIdx.size(), {NAN, NAN, NAN});
        for (size_t h = 0; h < heavyIdx.size(); ++h) {
          const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
          for (int a = 0; a < 3; ++a) heavyCoords[h][a] = cModel[a] >= 0 ? parseFloatView(row[cModel[a]]) : NAN;
        }
      }
    } else if (hasModelCols && tryAllRowsStrict(cModel)) {
      conformerReady = true;
    }
  }
  const bool useAllForHeavy = reuseIdeal || reuseModel;
  double centre[3] = {0, 0, 0};
  if (!monatomic) {   // (the ideal coordinates too: some lie far from the origin, rifaximin's by 147 A)
    if (useAllForHeavy) {
      for (size_t h = 0; h < heavyIdx.size(); ++h) {
        const auto& p = allCoords[heavyIdx[h]];
        centre[0] += p[0]; centre[1] += p[1]; centre[2] += p[2];
      }
    } else {
      for (size_t h = 0; h < heavyIdx.size(); ++h) {
        const auto& p = heavyCoords[h];
        centre[0] += p[0]; centre[1] += p[1]; centre[2] += p[2];
      }
    }
    centre[0] /= (double)heavyIdx.size();
    centre[1] /= (double)heavyIdx.size();
    centre[2] /= (double)heavyIdx.size();
  }
  auto coordinate = [&](size_t h, int axis) {
    const char* axes[3] = {"x", "y", "z"};
    const double parsed = useAllForHeavy ? allCoords[heavyIdx[h]][axis] : heavyCoords[h][axis];
    if (monatomic) return 0.0;
    const double centred = parsed - centre[axis];      // (each has to fit the float32 it is written as)
    const bool fits = std::isfinite(parsed) && std::fabs(parsed) <= (double)FLT_MAX && std::isfinite(centred) && std::fabs(centred) <= (double)FLT_MAX;
    if (fits) return ideal && coordinates == CcdCoordinates::RawIdeal ? parsed : jsRound(centred * 1000) / 1000;
    throw std::runtime_error(c.code + " has no usable " + axes[axis] + " coordinate");
  };

  // Flat open-addressing map from atom_id to heavy-atom index (zero node allocations).
  struct NameSlot { std::string_view key; int val = -1; };
  size_t mapCap = 16;
  while (mapCap < heavyIdx.size() * 2) mapCap <<= 1;
  const size_t mapMask = mapCap - 1;
  NameSlot stackMap[256];
  std::vector<NameSlot> heapMap;
  NameSlot* byNameData = stackMap;
  if (mapCap > 256) {
    heapMap.assign(mapCap, NameSlot{});
    byNameData = heapMap.data();
  } else {
    for (size_t k = 0; k < mapCap; ++k) byNameData[k].val = -1;
  }
  auto hashName = [](std::string_view sv) -> uint32_t {
    uint32_t h = 2166136261u;
    for (unsigned char ch : sv) { h ^= ch; h *= 16777619u; }
    return h;
  };

  c.atoms.reserve(heavyIdx.size());
  for (size_t h = 0; h < heavyIdx.size(); ++h) {
    const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
    CompAtom a;
    const std::string_view nameView = cAtomId >= 0 ? row[cAtomId] : std::string_view();
    a.name.assign(nameView.data(), nameView.size());
    size_t slot = hashName(nameView) & mapMask;
    while (byNameData[slot].val != -1 && byNameData[slot].key != nameView) slot = (slot + 1) & mapMask;
    byNameData[slot].key = nameView;
    byNameData[slot].val = (int)c.atoms.size();
    const std::string_view symView = cTypeSym >= 0 ? row[cTypeSym] : std::string_view();
    a.element = elementNumberView(symView);
    if (annotated && !a.element && !(symView.size() == 1 && (symView[0] == 'X' || symView[0] == 'x')))
      throw std::runtime_error(c.code + ": no atomic number for element " + std::string(symView));
    double q = cCharge >= 0 ? parseFloatView(row[cCharge]) : 0.0;
    a.charge = (std::isnan(q) || q == 0) ? 0 : q;      // (one that is no number is 0, as atomworks has it below)
    if (std::fabs(a.charge) > 100) throw std::runtime_error(c.code + ": no formal charge: " + std::string(row[cCharge]));
    const std::string_view lv = cLeaving >= 0 ? row[cLeaving] : std::string_view();
    a.leaving = lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y');
    const std::string_view st = cStereo >= 0 ? row[cStereo] : std::string_view();
    a.stereo = st.size() == 1 && (st[0] == 'R' || st[0] == 'r' || st[0] == 'S' || st[0] == 's');
    a.x = coordinate(h, 0); a.y = coordinate(h, 1); a.z = coordinate(h, 2);
    c.atoms.push_back(std::move(a));
  }
  if (c.atoms.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  if (!haveBondLoop) bondLoop = loopViewOf(text, "_chem_comp_bond");
  const size_t nBondRows = bondLoop.numRows();
  const size_t nBondCols = bondLoop.columns.size();
  const std::string_view* const bondCells = bondLoop.cells.data();
  const int bAtom1 = bondLoop.col("atom_id_1"), bAtom2 = bondLoop.col("atom_id_2"),
            bArom = bondLoop.col("pdbx_aromatic_flag"), bOrder = bondLoop.col("value_order");
  auto lookupAtom = [&](std::string_view key) -> int {
    size_t slot = hashName(key) & mapMask;
    while (byNameData[slot].val != -1) {
      if (byNameData[slot].key == key) return byNameData[slot].val;
      slot = (slot + 1) & mapMask;
    }
    return -1;
  };
  auto bondOrderInt = [](std::string_view ord) -> int {
    if (ord.size() == 4) {
      char u[4] = {ccdToUpper((unsigned char)ord[0]), ccdToUpper((unsigned char)ord[1]),
                   ccdToUpper((unsigned char)ord[2]), ccdToUpper((unsigned char)ord[3])};
      if (std::memcmp(u, "DOUB", 4) == 0) return 2;
      if (std::memcmp(u, "TRIP", 4) == 0) return 3;
      if (std::memcmp(u, "QUAD", 4) == 0) return 4;
    }
    return 1;
  };
  if (bAtom1 >= 0 && bAtom2 >= 0) c.bonds.reserve(nBondRows);
  c.graph.bonds.reserve(nBondRows);
  c.graph.aromatic.reserve(nBondRows);
  for (size_t r = 0; r < nBondRows; ++r) {
    const std::string_view* row = bondCells + r * nBondCols;
    const std::string_view a1 = bAtom1 >= 0 ? row[bAtom1] : std::string_view();
    const std::string_view a2 = bAtom2 >= 0 ? row[bAtom2] : std::string_view();
    const std::string_view ov = bOrder >= 0 ? row[bOrder] : std::string_view("SING");
    const std::string_view av = bArom >= 0 ? row[bArom] : std::string_view();
    const bool aromatic = av.size() == 1 && (av[0] == 'Y' || av[0] == 'y');
    if (bAtom1 >= 0 && bAtom2 >= 0) {
      const int f = lookupAtom(a1), t = lookupAtom(a2);
      if (f >= 0 && t >= 0) {
        const int o = bOrder < 0 ? 1 : bondOrderInt(ov);
        c.bonds.push_back({f, t, aromatic ? 4 : o});
      }
    }
    c.graph.bonds.push_back({std::string(a1), std::string(a2), upperView(ov)});
    c.graph.aromatic.push_back(aromatic);
  }
  if (!meta.parent.empty() && meta.parent != "?" && meta.parent != ".") {
    c.parent = upper(meta.parent.substr(0, meta.parent.find(',')));
  }
  if (!meta.type.empty() && meta.type != "?" && meta.type != ".") {
    c.type = upper(std::move(meta.type));
  }
  c.graph.fromCcd = true;
  if (conformerReady) {
    c.graph.conformer = std::move(allCoords);
    c.graph.hasConformer = true;
  }
  c.graph.names.reserve(nAtomRows);
  c.graph.elements.reserve(nAtomRows);
  c.graph.leaving.reserve(nAtomRows);
  c.graph.charges.reserve(nAtomRows);
  for (size_t r = 0; r < nAtomRows; ++r) {
    const std::string_view* row = atomCells + r * nAtomCols;
    c.graph.names.emplace_back(cAtomId >= 0 ? row[cAtomId] : std::string_view());
    c.graph.elements.emplace_back(cTypeSym >= 0 ? row[cTypeSym] : std::string_view());
    const std::string_view lv = cLeaving >= 0 ? row[cLeaving] : std::string_view();
    c.graph.leaving.push_back(lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y'));
    // (atomworks' parse_ccd_cif, unknown_charge_policy "zero": Python's int(float(c)), and 0 where that fails)
    const std::string_view q = cCharge >= 0 ? row[cCharge] : std::string_view("0");
    c.graph.charges.push_back(ccdParseGraphCharge(q));
  }
  if (!meta.oneLetter.empty() && meta.oneLetter != "?" && meta.oneLetter != ".") {
    c.oneLetter = upper(std::move(meta.oneLetter));
  }
  // a glycan by its dictionary type, /\bsaccharide\b/ on the lowercased value (quoted, usually)
  c.glycan = meta.glycan;
  return c;
}
inline Component parseCcdComponent(const std::string& text, bool annotated = false,
                                   CcdCoordinates coordinates = CcdCoordinates::CentredRounded) {
  return parseCcdComponentView(text, annotated, coordinates);
}

// several bonded components as ONE ligand chain (a glycan), one residue each
inline Component ligandChain(const std::vector<Component>& components) {
  if (components.size() == 1) return components[0];
  Component out;
  for (auto& comp : components) {
    int from = (int)out.atoms.size();
    out.residues.push_back({comp.code, from, (int)comp.atoms.size(), comp.glycan, comp.graph, comp.type, comp.oneLetter, comp.fromUser});
    out.atoms.insert(out.atoms.end(), comp.atoms.begin(), comp.atoms.end());
    for (auto& b : comp.bonds) out.bonds.push_back({b.from + from, b.to + from, b.order});
    out.code += (out.code.empty() ? "" : "-") + comp.code;
    out.fromUser |= comp.fromUser;
  }
  return out;
}

// a modified residue's parent as its chain's letter, or 0
inline char parentLetter(const std::string& parent, const std::string& kind) {
  if (parent.empty()) return 0;
  if (kind == "protein") {
    static const std::map<std::string, char> amino = {{"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'},
      {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'}, {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'},
      {"MET", 'M'}, {"PHE", 'F'}, {"PRO", 'P'}, {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
    auto it = amino.find(parent);
    return it == amino.end() ? 0 : it->second;
  }
  if (kind == "dna") {
    static const std::map<std::string, char> deoxy = {{"DA", 'A'}, {"DC", 'C'}, {"DG", 'G'}, {"DT", 'T'}};
    auto it = deoxy.find(parent);
    return it == deoxy.end() ? 0 : it->second;
  }
  return parent == "A" || parent == "C" || parent == "G" || parent == "U" ? parent[0] : 0;
}

// a component as a residue of a chain: its leaving atoms gone but the terminal one at the chain's end
inline Component polymerResidue(const Component& comp, bool isTerminal, const std::string& terminalAtom) {
  Component out;
  out.code = comp.code;
  out.parent = comp.parent;
  out.type = comp.type;
  out.oneLetter = comp.oneLetter;
  out.graph = comp.graph; out.standard = comp.standard;
  std::vector<int> renumbered(comp.atoms.size(), -1);
  int next = 0;
  for (size_t i = 0; i < comp.atoms.size(); ++i) {
    bool keep = !comp.atoms[i].leaving || (isTerminal && comp.atoms[i].name == terminalAtom);
    if (!keep) continue;
    renumbered[i] = next++;
    CompAtom a = comp.atoms[i];
    a.componentSlot = (int)i;
    out.atoms.push_back(a);
  }
  for (auto& b : comp.bonds)
    if (renumbered[b.from] >= 0 && renumbered[b.to] >= 0) out.bonds.push_back({renumbered[b.from], renumbered[b.to], b.order});
  return out;
}

// ccdUrl's check, then the dictionary entry: the cache, else the RCSB
inline std::string ccdCode(const std::string& code) {
  std::string u = upper(trimWs(code));
  bool ok = !u.empty() && u.size() <= 5;
  for (char ch : u) if (!std::isalnum((unsigned char)ch)) ok = false;
  if (!ok) throw std::runtime_error(code + " is not a CCD code: expected 1-5 letters or digits");
  return u;
}
namespace detail {

// Move-only RAII read-only mmap helper for large regular files (falls back cleanly to readFile when unavailable).
class MappedReadFile {
 public:
  MappedReadFile() noexcept = default;
  ~MappedReadFile() noexcept { reset(); }
  MappedReadFile(const MappedReadFile&) = delete;
  MappedReadFile& operator=(const MappedReadFile&) = delete;
  MappedReadFile(MappedReadFile&& o) noexcept : ptr_(o.ptr_), len_(o.len_) { o.ptr_ = nullptr; o.len_ = 0; }
  MappedReadFile& operator=(MappedReadFile&& o) noexcept {
    if (this != &o) { reset(); ptr_ = o.ptr_; len_ = o.len_; o.ptr_ = nullptr; o.len_ = 0; }
    return *this;
  }
  bool open(const std::string& path, size_t minBytes = 65536) noexcept {
    reset();
#ifndef _WIN32
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)minBytes) return false;      // (a pipe is opened once, by readFile)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)minBytes) {
      ::close(fd);
      return false;
    }
    const size_t sz = (size_t)st.st_size;
    void* p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    ptr_ = p;
    len_ = sz;
    return true;
#else
    (void)path; (void)minBytes;
    return false;
#endif
  }
  void reset() noexcept {
#ifndef _WIN32
    if (ptr_) { ::munmap(ptr_, len_); ptr_ = nullptr; len_ = 0; }
#endif
  }
  std::string_view view() const noexcept { return {static_cast<const char*>(ptr_), len_}; }
  size_t size() const noexcept { return len_; }
  bool mapped() const noexcept { return ptr_ != nullptr; }

 private:
  void* ptr_ = nullptr;
  size_t len_ = 0;
};

}  // namespace detail

inline std::string readFile(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot read " + path);
  struct FileGuard {
    FILE* fp;
    ~FileGuard() { if (fp) std::fclose(fp); }
  } guard{f};
#ifdef _WIN32
  struct __stat64 st;
  const bool hasStat = (_fstat64(_fileno(f), &st) == 0);
  const bool isDir = hasStat && ((st.st_mode & _S_IFMT) == _S_IFDIR);
  const bool isReg = hasStat && ((st.st_mode & _S_IFMT) == _S_IFREG);
#else
  struct stat st;
  const bool hasStat = (::fstat(::fileno(f), &st) == 0);
  const bool isDir = hasStat && S_ISDIR(st.st_mode);
  const bool isReg = hasStat && S_ISREG(st.st_mode);
#endif
  // Match stock std::ifstream + rdbuf() on directories (POSIX fopen succeeds, read yields EISDIR -> "").
  if (isDir) return {};
  std::string out;
  if (isReg && st.st_size >= 0 && (uint64_t)st.st_size <= (uint64_t)out.max_size()) {
    const size_t sz = (size_t)st.st_size;
    out.resize(sz);
    size_t off = 0;
    while (off < sz) {
      const size_t req = sz - off;
      const size_t got = std::fread(out.data() + off, 1, req, f);
      off += got;
      if (got < req) {
        if (std::ferror(f)) {
          if (errno == EINTR) { std::clearerr(f); continue; }
          throw std::runtime_error("cannot read " + path);
        }
        out.resize(off);
        return out;
      }
    }
    char tail[4096];
    for (;;) {
      const size_t got = std::fread(tail, 1, sizeof tail, f);
      const int err = errno;
      if (got > 0) out.append(tail, got);
      if (got < sizeof tail) {
        if (std::ferror(f)) {
          if (err == EINTR) { std::clearerr(f); continue; }
          throw std::runtime_error("cannot read " + path);
        }
        break;
      }
    }
    return out;
  }
  char buf[65536];
  for (;;) {
    const size_t got = std::fread(buf, 1, sizeof buf, f);
    const int err = errno;
    if (got > 0) out.append(buf, got);
    if (got < sizeof buf) {
      if (std::ferror(f)) {
        if (err == EINTR) { std::clearerr(f); continue; }
        if (err == EISDIR) break;
        throw std::runtime_error("cannot read " + path);
      }
      break;
    }
  }
  return out;
}
// an alignment's text, its line ends '\n' (a file saved on Windows: its markers, ">101" among them, were not recognised)
inline std::string readAlignment(const std::string& path) {
  std::string s = readFile(path);
  for (size_t at = s.find("\r\n"), to = at, from = at; at != std::string::npos;) {      // (in one pass: an alignment can be gigabytes)
    from = at + 1; at = s.find("\r\n", from);
    const size_t end = at == std::string::npos ? s.size() : at;
    std::copy(s.begin() + from, s.begin() + end, s.begin() + to); to += end - from;
    if (at == std::string::npos) s.resize(to);
  }
  // (an entry copied out of an MMseqs2 database keeps the zero byte that closes it: not a residue)
  while (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}
inline std::string ccdQuote(const std::string& s) {     // a path for /bin/sh, whatever it holds
  std::string out = "'";
  for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; }
  return out + "'";
}
// where fetched components are cached: a command's --ccd-dir=<dir> (set once, at startup, before any featurisation),
// else ~/.cache/localfold/ccd
inline std::string& ccdCacheDir() { static std::string dir; return dir; }
inline void setCcdCacheDir(const std::string& dir) {
  if (dir.empty()) throw std::runtime_error("--ccd-dir= names no directory");
  ccdCacheDir() = dir;
}
inline std::string ccdText(const std::string& code, bool fetch = true) {
  std::string u = ccdCode(code);
  std::string dir = !ccdCacheDir().empty() ? ccdCacheDir()
                    : std::string(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") + "/.cache/localfold/ccd";
  std::string path = dir + "/" + u + ".cif";
  struct stat st;
  if (stat(path.c_str(), &st) == 0 && st.st_size > 0) return readFile(path);
  if (!fetch) return {}; // Optional metadata recovery must not fetch custom component names.
  std::string mk = "mkdir -p -- " + ccdQuote(dir);
  if (std::system(mk.c_str()) != 0) throw std::runtime_error("cannot create " + dir);
  std::string part = path + ".part" + std::to_string(::getpid());
  std::string cmd = "curl -sS -L --proto =https,http --proto-redir =https,http -o " + ccdQuote(part) +
                    " -w '%{http_code}' -- https://files.rcsb.org/ligands/download/" + u + ".cif";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) throw std::runtime_error("could not fetch " + u + ": curl did not start");
  char status[16] = {0};
  size_t got = fread(status, 1, sizeof status - 1, p);
  int rc = pclose(p);
  std::string code3(status, got);
  if (rc != 0 || code3 != "200") {
    std::remove(part.c_str());
    throw std::runtime_error("could not fetch " + u + ": " + (code3.empty() ? "no answer" : code3));
  }
  std::rename(part.c_str(), path.c_str());
  return readFile(path);
}

// A local CCD - wwPDB's components.cif, plain (mapped) or gzipped (decompressed once) - indexed by its data_ lines on
// first use and kept for the process (a resident server reads each version of the file once). A code it lacks is refused: a run that names
// a dictionary folds from that dictionary, never from the network behind it, and its blocks never enter the cache
// above, so a custom dictionary cannot leak into a later run without it.
struct CcdFileIdentity {
  uint64_t dev = 0;
  uint64_t ino = 0;
  int64_t mtimeSec = 0;
  int64_t mtimeNsec = 0;
  int64_t ctimeSec = 0;
  int64_t ctimeNsec = 0;
  uint64_t stSize = 0;

  static CcdFileIdentity fromStat(const struct stat& st) {
    CcdFileIdentity id;
    id.dev = (uint64_t)st.st_dev;
    id.ino = (uint64_t)st.st_ino;
#ifdef __APPLE__
    id.mtimeSec = (int64_t)st.st_mtimespec.tv_sec;
    id.mtimeNsec = (int64_t)st.st_mtimespec.tv_nsec;
    id.ctimeSec = (int64_t)st.st_ctimespec.tv_sec;
    id.ctimeNsec = (int64_t)st.st_ctimespec.tv_nsec;
#else
    id.mtimeSec = (int64_t)st.st_mtim.tv_sec;
    id.mtimeNsec = (int64_t)st.st_mtim.tv_nsec;
    id.ctimeSec = (int64_t)st.st_ctim.tv_sec;
    id.ctimeNsec = (int64_t)st.st_ctim.tv_nsec;
#endif
    id.stSize = (uint64_t)st.st_size;
    return id;
  }

  bool operator==(const CcdFileIdentity& o) const {
    return dev == o.dev && ino == o.ino && mtimeSec == o.mtimeSec && mtimeNsec == o.mtimeNsec &&
           ctimeSec == o.ctimeSec && ctimeNsec == o.ctimeNsec && stSize == o.stSize;
  }
  bool operator<(const CcdFileIdentity& o) const {
    if (dev != o.dev) return dev < o.dev;
    if (ino != o.ino) return ino < o.ino;
    if (mtimeSec != o.mtimeSec) return mtimeSec < o.mtimeSec;
    if (mtimeNsec != o.mtimeNsec) return mtimeNsec < o.mtimeNsec;
    if (ctimeSec != o.ctimeSec) return ctimeSec < o.ctimeSec;
    if (ctimeNsec != o.ctimeNsec) return ctimeNsec < o.ctimeNsec;
    return stSize < o.stSize;
  }
};

struct CcdIndexEntry {
  uint64_t start = 0;      // byte offset of "data_..." in buffer
  uint64_t end = 0;        // exclusive byte offset of block end (0 == empty slot)
  uint64_t inlineKey = 0;  // first <= 8 bytes of code packed little-endian (0-padded)
  uint32_t nameLen = 0;    // exact length if < UINT32_MAX; UINT32_MAX sentinel recomputes length
  uint32_t hash = 0;       // mixed 32-bit hash of code
};

struct CcdSortedEntry {
  uint64_t key = 0;        // <=7 code bytes packed big-endian in top 56 bits | len in low 8 bits
  uint64_t start = 0;      // byte offset of "data_..." in buffer (trailing sentinel holds size)
};

struct CcdBlockIndex {
  std::vector<CcdSortedEntry> sorted;  // active fast path when strictly sorted with 1..7-byte keys
  std::vector<CcdIndexEntry> slots;
  size_t count = 0;

  // Bijective total order on all 1..7-byte keys (normalized ASCII uppercase when bytes are non-NUL).
  static uint64_t packSortedKey(const char* p, size_t n) {
    uint64_t k = (uint64_t)n;
    for (size_t i = 0; i < n; ++i) k |= (uint64_t)(uint8_t)ccdToUpper((unsigned char)p[i]) << (56 - 8 * i);
    return k;
  }
  static uint64_t packInlineKey(const char* p, size_t n) {
    uint64_t k = 0;
    const size_t m = n < 8 ? n : 8;
    for (size_t i = 0; i < m; ++i) k |= (uint64_t)(uint8_t)ccdToUpper((unsigned char)p[i]) << (8 * i);
    return k;
  }
  static uint32_t hashCode(const char* p, size_t n, uint64_t inlineKey) {
    uint64_t h = inlineKey ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);
    if (n > 8) {
      for (size_t i = 8; i < n; ++i) {
        h ^= (uint8_t)ccdToUpper((unsigned char)p[i]);
        h *= 1099511628211ULL;
      }
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return (uint32_t)h;
  }
  static size_t exactNameLen(const char* data, size_t size, const CcdIndexEntry& e) {
    if (e.nameLen != UINT32_MAX) return (size_t)e.nameLen;
    size_t p = (size_t)e.start + 5;
    while (p < size && !ccdIsSpace((unsigned char)data[p])) ++p;
    return p - ((size_t)e.start + 5);
  }
  static bool entryMatches(const char* data, size_t size, const CcdIndexEntry& e,
                           const char* key, size_t len, uint64_t inlineKey, uint32_t h) {
    if (e.hash != h || e.inlineKey != inlineKey) return false;
    if (len <= 8) return e.nameLen == (uint32_t)len;
    if (exactNameLen(data, size, e) != len) return false;
    const char* stored = data + e.start + 5;
    for (size_t i = 8; i < len; ++i) {
      if (ccdToUpper((unsigned char)stored[i]) != ccdToUpper((unsigned char)key[i])) return false;
    }
    return true;
  }

  void initCapacity(size_t expectedBlocks) {
    size_t cap = 16;
    const size_t target = expectedBlocks > (SIZE_MAX / 2) ? SIZE_MAX : expectedBlocks * 2;
    while (cap < target && cap <= (SIZE_MAX / 2)) cap <<= 1;
    slots.assign(cap, CcdIndexEntry{});
    count = 0;
  }

  void insertOrOverwrite(const char* data, size_t size, uint64_t start, uint64_t end) {
    size_t e = (size_t)start + 5;
    while (e < size && !ccdIsSpace((unsigned char)data[e])) ++e;
    const size_t nlen = e - ((size_t)start + 5);
    if (nlen == 0) return;
    const char* key = data + start + 5;
    const uint64_t ik = packInlineKey(key, nlen);
    const uint32_t h = hashCode(key, nlen, ik);
    const uint32_t storedLen = nlen >= (size_t)UINT32_MAX ? UINT32_MAX : (uint32_t)nlen;
    const size_t mask = slots.size() - 1;
    size_t idx = (size_t)h & mask;
    for (;;) {
      CcdIndexEntry& slot = slots[idx];
      if (slot.end == 0) {
        slot.start = start;
        slot.end = end;
        slot.inlineKey = ik;
        slot.nameLen = storedLen;
        slot.hash = h;
        ++count;
        return;
      }
      if (entryMatches(data, size, slot, key, nlen, ik, h)) {
        slot.start = start;
        slot.end = end;
        return;
      }
      idx = (idx + 1) & mask;
    }
  }

  bool find(const char* data, size_t size, std::string_view code, size_t& outStart, size_t& outEnd) const {
    if (code.empty()) return false;
    if (!sorted.empty()) {
      if (code.size() > 7) return false;
      const uint64_t qk = packSortedKey(code.data(), code.size());
      size_t lo = 0, hi = count;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if (sorted[mid].key < qk) lo = mid + 1;
        else hi = mid;
      }
      if (lo < count && sorted[lo].key == qk) {
        outStart = (size_t)sorted[lo].start;
        outEnd = (size_t)sorted[lo + 1].start;
        return true;
      }
      return false;
    }
    if (slots.empty()) return false;
    const uint64_t ik = packInlineKey(code.data(), code.size());
    const uint32_t h = hashCode(code.data(), code.size(), ik);
    const size_t mask = slots.size() - 1;
    size_t idx = (size_t)h & mask;
    for (;;) {
      const CcdIndexEntry& slot = slots[idx];
      if (slot.end == 0) return false;
      if (entryMatches(data, size, slot, code.data(), code.size(), ik, h)) {
        outStart = (size_t)slot.start;
        outEnd = (size_t)slot.end;
        return true;
      }
      idx = (idx + 1) & mask;
    }
  }
};

namespace detail {

inline bool ccdHasAvx2() {
#if LF_CCD_AVX2
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
#else
  return false;
#endif
}

struct CcdChunkScan {
  std::vector<CcdSortedEntry> entries[2];
  uint64_t lastKey[2] = {0, 0};
  bool sorted[2] = {true, true};
  uint8_t totalParity = 0;

  inline void push(uint8_t p, const char* data, size_t size, size_t pos) {
    size_t e = pos + 5;
    while (e < size && !ccdIsSpace((unsigned char)data[e])) ++e;
    const size_t nlen = e - (pos + 5);
    uint64_t key = 0;
    if (nlen >= 1 && nlen <= 7) {
      key = CcdBlockIndex::packSortedKey(data + pos + 5, nlen);
      if (!entries[p].empty() && key <= lastKey[p]) sorted[p] = false;
      lastKey[p] = key;
    } else {
      sorted[p] = false;
    }
    entries[p].push_back({key, (uint64_t)pos});
  }
};

inline bool ccdIsDataPrefix(const char* p) noexcept {
  return (p[0] == 'd' || p[0] == 'D') &&
         (p[1] == 'a' || p[1] == 'A') &&
         (p[2] == 't' || p[2] == 'T') &&
         (p[3] == 'a' || p[3] == 'A') &&
         p[4] == '_';
}

inline void ccdScanChunkScalar(const char* data, size_t size, size_t cStart, size_t cEnd, CcdChunkScan& out) {
  if (cStart >= cEnd) {
    out.totalParity = 0;
    return;
  }
  uint8_t parity = 0;
  if (cStart == 0 || data[cStart - 1] == '\n') {
    const char ch = data[cStart];
    if (ch == ';') {
      parity ^= 1;
    } else if ((ch == 'd' || ch == 'D') && cStart + 5 <= size && ccdIsDataPrefix(data + cStart)) {
      out.push(parity, data, size, cStart);
    }
  }
  size_t scanPos = cStart;
  const size_t nlLimit = cEnd - 1;
  while (scanPos < nlLimit) {
    const void* hit = std::memchr(data + scanPos, '\n', nlLimit - scanPos);
    if (!hit) break;
    const size_t i = (size_t)((const char*)hit - data) + 1;
    const char ch = data[i];
    if (ch == ';') {
      parity ^= 1;
    } else if ((ch == 'd' || ch == 'D') && i + 5 <= size && ccdIsDataPrefix(data + i)) {
      out.push(parity, data, size, i);
    }
    scanPos = i;
  }
  out.totalParity = parity;
}

#if LF_CCD_AVX2
__attribute__((target("avx2"), always_inline))
inline __m256i ccdMatch32Avx2(const char* p, __m256i vNl, __m256i vSemi, __m256i vD, __m256i vLowerMask) {
  const __m256i nxt = _mm256_loadu_si256((const __m256i*)(p + 1));
  const __m256i nxtLower = _mm256_or_si256(nxt, vLowerMask);
  return _mm256_and_si256(
      _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)p), vNl),
      _mm256_or_si256(_mm256_cmpeq_epi8(nxt, vSemi), _mm256_cmpeq_epi8(nxtLower, vD)));
}

__attribute__((target("avx2")))
inline void ccdScanChunkAvx2(const char* data, size_t size, size_t cStart, size_t cEnd, CcdChunkScan& out) {
  if (cStart >= cEnd) {
    out.totalParity = 0;
    return;
  }
  uint8_t parity = 0;
  if (cStart == 0 || data[cStart - 1] == '\n') {
    const char ch = data[cStart];
    if (ch == ';') {
      parity ^= 1;
    } else if ((ch == 'd' || ch == 'D') && cStart + 5 <= size && ccdIsDataPrefix(data + cStart)) {
      out.push(parity, data, size, cStart);
    }
  }
  const __m256i vNl = _mm256_set1_epi8('\n');
  const __m256i vSemi = _mm256_set1_epi8(';');
  const __m256i vD = _mm256_set1_epi8('d');
  const __m256i vLowerMask = _mm256_set1_epi8(0x20);
  const size_t vecEnd = cEnd - 1;
  const char* p = data + cStart;
  const char* const pEnd = data + vecEnd;
  auto drainMask = [&](size_t base, uint64_t m) {
    while (m) {
      const unsigned bit = (unsigned)__builtin_ctzll(m);
      const size_t i = base + bit + 1;
      if (data[i] == ';') {
        parity ^= 1;
      } else if (i + 5 <= size && ccdIsDataPrefix(data + i)) {
        out.push(parity, data, size, i);
      }
      m &= m - 1;
    }
  };
  for (; pEnd - p >= 256; p += 256) {
    const __m256i q0 = _mm256_or_si256(ccdMatch32Avx2(p, vNl, vSemi, vD, vLowerMask), ccdMatch32Avx2(p + 32, vNl, vSemi, vD, vLowerMask));
    const __m256i q1 = _mm256_or_si256(ccdMatch32Avx2(p + 64, vNl, vSemi, vD, vLowerMask), ccdMatch32Avx2(p + 96, vNl, vSemi, vD, vLowerMask));
    const __m256i q2 = _mm256_or_si256(ccdMatch32Avx2(p + 128, vNl, vSemi, vD, vLowerMask), ccdMatch32Avx2(p + 160, vNl, vSemi, vD, vLowerMask));
    const __m256i q3 = _mm256_or_si256(ccdMatch32Avx2(p + 192, vNl, vSemi, vD, vLowerMask), ccdMatch32Avx2(p + 224, vNl, vSemi, vD, vLowerMask));
    const __m256i any = _mm256_or_si256(_mm256_or_si256(q0, q1), _mm256_or_si256(q2, q3));
    if (__builtin_expect(!_mm256_testz_si256(any, any), 0)) {
      const size_t k = (size_t)(p - data);
      const __m256i qs[4] = {q0, q1, q2, q3};
      for (size_t q = 0; q < 4; ++q) {
        if (!_mm256_testz_si256(qs[q], qs[q])) {
          const size_t off = q * 64;
          const uint64_t m =
              (uint64_t)(uint32_t)_mm256_movemask_epi8(ccdMatch32Avx2(p + off, vNl, vSemi, vD, vLowerMask)) |
              ((uint64_t)(uint32_t)_mm256_movemask_epi8(ccdMatch32Avx2(p + off + 32, vNl, vSemi, vD, vLowerMask)) << 32);
          drainMask(k + off, m);
        }
      }
    }
  }
  for (size_t k = (size_t)(p - data); k < vecEnd; ++k) {
    if (data[k] == '\n') {
      const size_t i = k + 1;
      const char ch = data[i];
      if (ch == ';') {
        parity ^= 1;
      } else if ((ch == 'd' || ch == 'D') && i + 5 <= size && ccdIsDataPrefix(data + i)) {
        out.push(parity, data, size, i);
      }
    }
  }
  out.totalParity = parity;
}
#endif

#if LF_CCD_NEON
inline void ccdScanChunkNeon(const char* data, size_t size, size_t cStart, size_t cEnd, CcdChunkScan& out) {
  if (cStart >= cEnd) {
    out.totalParity = 0;
    return;
  }
  uint8_t parity = 0;
  const uint8_t initPrev = (cStart == 0 || data[cStart - 1] == '\n') ? (uint8_t)'\n' : 0u;
  uint8x16_t prevVec = vdupq_n_u8(initPrev);
  const uint8x16_t vNl = vdupq_n_u8((uint8_t)'\n');
  const uint8x16_t vSemi = vdupq_n_u8((uint8_t)';');
  const uint8x16_t vD = vdupq_n_u8((uint8_t)'d');
  const uint8x16_t vLowerMask = vdupq_n_u8(0x20u);

  auto drainHits16 = [&](uint8x16_t h, size_t base) {
    uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(h), 4)), 0);
    while (m) {
      const unsigned lane = (unsigned)__builtin_ctzll(m) >> 2;
      const size_t i = base + lane;
      if (data[i] == ';') {
        parity ^= 1;
      } else if (i + 5 <= size && ccdIsDataPrefix(data + i)) {
        out.push(parity, data, size, i);
      }
      m &= ~(0xFULL << (lane << 2));
    }
  };

  size_t k = cStart;
  for (; k + 64 <= cEnd; k += 64) {
    const uint8_t* p = (const uint8_t*)(data + k);
    const uint8x16_t v0 = vld1q_u8(p);
    const uint8x16_t v1 = vld1q_u8(p + 16);
    const uint8x16_t v2 = vld1q_u8(p + 32);
    const uint8x16_t v3 = vld1q_u8(p + 48);
    const uint8x16_t p0 = vextq_u8(prevVec, v0, 15);
    const uint8x16_t p1 = vextq_u8(v0, v1, 15);
    const uint8x16_t p2 = vextq_u8(v1, v2, 15);
    const uint8x16_t p3 = vextq_u8(v2, v3, 15);
    prevVec = v3;

    const uint8x16_t h0 = vandq_u8(vceqq_u8(p0, vNl), vorrq_u8(vceqq_u8(v0, vSemi), vceqq_u8(vorrq_u8(v0, vLowerMask), vD)));
    const uint8x16_t h1 = vandq_u8(vceqq_u8(p1, vNl), vorrq_u8(vceqq_u8(v1, vSemi), vceqq_u8(vorrq_u8(v1, vLowerMask), vD)));
    const uint8x16_t h2 = vandq_u8(vceqq_u8(p2, vNl), vorrq_u8(vceqq_u8(v2, vSemi), vceqq_u8(vorrq_u8(v2, vLowerMask), vD)));
    const uint8x16_t h3 = vandq_u8(vceqq_u8(p3, vNl), vorrq_u8(vceqq_u8(v3, vSemi), vceqq_u8(vorrq_u8(v3, vLowerMask), vD)));

    if (__builtin_expect(vmaxvq_u8(vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3))) != 0, 0)) {
      if (vmaxvq_u8(h0) != 0) drainHits16(h0, k);
      if (vmaxvq_u8(h1) != 0) drainHits16(h1, k + 16);
      if (vmaxvq_u8(h2) != 0) drainHits16(h2, k + 32);
      if (vmaxvq_u8(h3) != 0) drainHits16(h3, k + 48);
    }
  }
  bool prevWasNl = (k == cStart) ? (initPrev == (uint8_t)'\n') : (data[k - 1] == '\n');
  for (; k < cEnd; ++k) {
    const char ch = data[k];
    if (prevWasNl) {
      if (ch == ';') {
        parity ^= 1;
      } else if ((ch == 'd' || ch == 'D') && k + 5 <= size && ccdIsDataPrefix(data + k)) {
        out.push(parity, data, size, k);
      }
    }
    prevWasNl = (ch == '\n');
  }
  out.totalParity = parity;
}
#endif

inline CcdBlockIndex ccdIndexBuffer(const char* data, size_t size,
                                    size_t forceThreads = 0, bool forceScalar = false) {
  CcdBlockIndex index;
  if (!data || size == 0) return index;

  size_t nThreads = 1;
  if (forceThreads > 0) {
    nThreads = std::min(forceThreads, size);
  } else if (size >= (2u << 20)) {
    const size_t hw = maxParallelThreads();
    nThreads = std::min<size_t>(hw, std::min<size_t>(8, size / (1u << 20)));
  }
  if (nThreads < 1) nThreads = 1;

#if LF_CCD_AVX2
  const bool useAvx2 = !forceScalar && ccdHasAvx2();
#elif LF_CCD_NEON
  const bool useNeon = !forceScalar;
#else
  (void)forceScalar;
#endif
  auto scanRange = [&](size_t cStart, size_t cEnd, CcdChunkScan& out) {
    if (cEnd > cStart && (cEnd - cStart) > 4096) out.entries[0].reserve((cEnd - cStart) / 4096);
#if LF_CCD_AVX2
    if (useAvx2) {
      ccdScanChunkAvx2(data, size, cStart, cEnd, out);
      return;
    }
#elif LF_CCD_NEON
    if (useNeon) {
      ccdScanChunkNeon(data, size, cStart, cEnd, out);
      return;
    }
#endif
    ccdScanChunkScalar(data, size, cStart, cEnd, out);
  };

  std::vector<CcdChunkScan> scans(nThreads);
  if (nThreads == 1) {
    scanRange(0, size, scans[0]);
  } else {
    std::vector<size_t> bounds(nThreads + 1, 0);
    bounds[0] = 0;
    bounds[nThreads] = size;
    for (size_t t = 1; t < nThreads; ++t) {
      size_t b = (size / nThreads) * t + ((size % nThreads) * t) / nThreads;
      if (forceThreads == 0) {
        b = (b + 63u) & ~size_t(63u);
        if (b > size) b = size;
      }
      if (b < bounds[t - 1]) b = bounds[t - 1];
      bounds[t] = b;
    }

    std::vector<std::exception_ptr> workerErrs(nThreads - 1);
    std::exception_ptr mainErr;
    std::vector<std::thread> workers;
    workers.reserve(nThreads - 1);
    // Declared last so JoinGuard runs first on any unwind, joining all spawned threads
    // before workers, workerErrs, mainErr, bounds, or scans are destroyed.
    struct JoinGuard {
      std::vector<std::thread>& ws;
      ~JoinGuard() {
        for (auto& w : ws) {
          if (w.joinable()) w.join();
        }
      }
    } joinGuard{workers};
    size_t started = 0;
    try {
      for (; started + 1 < nThreads; ++started) {
        workers.emplace_back([&, t = started]() {
          try {
            scanRange(bounds[t], bounds[t + 1], scans[t]);
          } catch (...) {
            workerErrs[t] = std::current_exception();
          }
        });
      }
    } catch (const std::system_error&) {}   // (no more threads to be had: the scans left are this one's)
    try {
      for (size_t t = started; t + 1 < nThreads; ++t) scanRange(bounds[t], bounds[t + 1], scans[t]);
      scanRange(bounds[nThreads - 1], bounds[nThreads], scans[nThreads - 1]);
    } catch (...) {
      mainErr = std::current_exception();
    }
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
    if (mainErr) std::rethrow_exception(mainErr);
    for (auto& e : workerErrs) {
      if (e) std::rethrow_exception(e);
    }
  }

  std::vector<uint8_t> inParity(nThreads, 0);
  uint8_t runningParity = 0;
  size_t totalLive = 0;
  bool isSorted = true;
  bool havePrevKey = false;
  uint64_t prevKey = 0;
  for (size_t t = 0; t < nThreads; ++t) {
    inParity[t] = runningParity;
    const auto& v = scans[t].entries[runningParity];
    if (!scans[t].sorted[runningParity]) isSorted = false;
    if (!v.empty()) {
      if (havePrevKey && v.front().key <= prevKey) isSorted = false;
      prevKey = v.back().key;
      havePrevKey = true;
    }
    totalLive += v.size();
    runningParity ^= scans[t].totalParity;
  }
  if (totalLive == 0) return index;

  if (isSorted) {
    if (nThreads == 1) {
      index.sorted = std::move(scans[0].entries[inParity[0]]);
    } else {
      index.sorted.reserve(totalLive + 1);
      for (size_t t = 0; t < nThreads; ++t) {
        const auto& v = scans[t].entries[inParity[t]];
        index.sorted.insert(index.sorted.end(), v.begin(), v.end());
      }
    }
    index.sorted.push_back({0, (uint64_t)size});
    index.count = totalLive;
    return index;
  }

  index.initCapacity(totalLive);
  bool havePrev = false;
  uint64_t prevStart = 0;
  for (size_t t = 0; t < nThreads; ++t) {
    for (const CcdSortedEntry& e : scans[t].entries[inParity[t]]) {
      if (havePrev) index.insertOrOverwrite(data, size, prevStart, e.start);
      prevStart = e.start;
      havePrev = true;
    }
  }
  if (havePrev) index.insertOrOverwrite(data, size, prevStart, (uint64_t)size);
  return index;
}

}  // namespace detail

struct CcdFile {
  const char* data = nullptr;
  size_t size = 0;
  std::string inflated;  // (a .gz's text)
  CcdFileIdentity identity;
  CcdBlockIndex index;
  bool mapped = false;

  CcdFile() = default;
  CcdFile(const CcdFile&) = delete;
  CcdFile& operator=(const CcdFile&) = delete;
  CcdFile(CcdFile&& o) noexcept
      : data(o.data),
        size(o.size),
        inflated(std::move(o.inflated)),
        identity(o.identity),
        index(std::move(o.index)),
        mapped(o.mapped) {
    if (!inflated.empty()) data = inflated.data();
    o.data = nullptr;
    o.size = 0;
    o.mapped = false;
  }
  CcdFile& operator=(CcdFile&& o) noexcept {
    if (this == &o) return *this;
    if (mapped && data && size) ::munmap((void*)data, size);
    data = o.data;
    size = o.size;
    inflated = std::move(o.inflated);
    identity = o.identity;
    index = std::move(o.index);
    mapped = o.mapped;
    if (!inflated.empty()) data = inflated.data();
    o.data = nullptr;
    o.size = 0;
    o.mapped = false;
    return *this;
  }
  ~CcdFile() {
    if (mapped && data && size) ::munmap((void*)data, size);
  }

  bool find(std::string_view code, size_t& start, size_t& end) const {
    return index.find(data, size, code, start, end);
  }
  size_t blockCount() const { return index.count; }
};

inline const CcdFile& ccdFile(const std::string& path) {
  static std::shared_mutex openMu;
  static std::mutex loadMu;
  static std::map<CcdFileIdentity, CcdFile> open;

  struct stat probeSt;
  if (::stat(path.c_str(), &probeSt) != 0 || !S_ISREG(probeSt.st_mode)) {
    throw std::runtime_error("cannot read the CCD " + path);
  }
  const CcdFileIdentity probeId = CcdFileIdentity::fromStat(probeSt);
  {
    std::shared_lock<std::shared_mutex> rlock(openMu);
    auto it = open.find(probeId);
    if (it != open.end()) return it->second;
  }

  // Serialize cold-miss loads (single-flight) without blocking concurrent readers of already-loaded files.
  std::lock_guard<std::mutex> loadLock(loadMu);
  {
    std::shared_lock<std::shared_mutex> rlock(openMu);
    auto it = open.find(probeId);
    if (it != open.end()) return it->second;
  }

  char resolved[PATH_MAX];
  const std::string key = ::realpath(path.c_str(), resolved) ? std::string(resolved) : path;
  // A FIFO without a writer must not block every reader behind the index lock.
  int fd = ::open(key.c_str(), O_RDONLY | O_NONBLOCK);
  struct stat st;
  char magic[2] = {};
  if (fd < 0 || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      (st.st_size >= 2 && ::read(fd, magic, 2) != 2)) {
    if (fd >= 0) ::close(fd);
    throw std::runtime_error("cannot read the CCD " + path);
  }
  const CcdFileIdentity fdId = CcdFileIdentity::fromStat(st);
  {
    std::shared_lock<std::shared_mutex> rlock(openMu);
    auto it = open.find(fdId);
    if (it != open.end()) {
      ::close(fd);
      return it->second;
    }
  }

  CcdFile f;
  f.identity = fdId;
  // A symlink can hide the gzip suffix. Keep rejecting malformed .gz files.
  if (std::memcmp(magic, "\x1f\x8b", 2) == 0 || (key.size() > 3 && key.compare(key.size() - 3, 3, ".gz") == 0)) {
    ::close(fd);
    FILE* p = popen(("gzip -dc < " + ccdQuote(key)).c_str(), "r");
    if (!p) throw std::runtime_error("cannot read " + path);
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) f.inflated.append(buf, n);
    if (pclose(p) != 0) throw std::runtime_error(path + " did not decompress");
    f.data = f.inflated.data();
    f.size = f.inflated.size();
  } else {
    f.size = (size_t)st.st_size;
    void* m = f.size ? ::mmap(nullptr, f.size, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (m == MAP_FAILED) throw std::runtime_error("cannot map the CCD " + path);
    f.data = (const char*)m;
    f.mapped = f.size != 0;
  }

  f.index = detail::ccdIndexBuffer(f.data, f.size);
  if (f.index.count == 0) {
    throw std::runtime_error(path + " holds no data_ blocks: not a CCD (wwPDB's components.cif)");
  }

  std::unique_lock<std::shared_mutex> wlock(openMu);
  auto [it, inserted] = open.emplace(fdId, std::move(f));
  if (inserted && !it->second.inflated.empty()) it->second.data = it->second.inflated.data();
  return it->second;
}

inline std::string ccdFileText(const std::string& path, const std::string& code) {
  std::string u = ccdCode(code);
  const CcdFile& f = ccdFile(path);
  size_t start = 0, end = 0;
  if (!f.find(u, start, end)) throw std::runtime_error(u + " is not in the CCD " + path);
  return std::string(f.data + start, end - start);
}

}  // namespace lf
