// A chemical component from the CCD, as shared/af3/featurise/ccd-component.js reads one: its heavy atoms with
// ideal coordinates, its bonds, its parent - and the two reshapings the featuriser makes of one (a residue's
// leaving atoms dropped, several bonded components as one ligand chain). Fetched from the RCSB, as the page
// fetches it, into a cache (--ccd-dir=<dir>, default ~/.cache/localfold/ccd) - or, given a local CCD file
// (--ccd=<components.cif[.gz]>, wwPDB's whole dictionary; `fetch-weights ccd` downloads it), read from that alone.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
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
#include <utility>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <vector>

#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#  undef LF_CCD_AVX2
#  define LF_CCD_AVX2 0
#elif !defined(LF_CCD_AVX2)
#  define LF_CCD_AVX2 1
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
#include "zstd.h"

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
// stereo: the dictionary's own E/Z for a double bond (_chem_comp_bond.pdbx_stereo_config, 'E',
// 'Z', or 'N' for none). 0 where the column is absent or empty.
struct CompBond { int from, to, order; char stereo = 0; };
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
struct CompPart { std::string code; int from, count; bool glycan = false; CompGraph graph{}; std::string type{}, oneLetter{}; bool fromUser = false; };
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

inline bool ccdIsSpace(unsigned char c) noexcept { return c == ' ' || (unsigned)(c - '\t') <= 4; }
inline bool ccdIsDigit(unsigned char c) noexcept { return (unsigned)(c - '0') <= 9; }
inline char ccdToUpper(unsigned char c) noexcept { return (unsigned)(c - 'a') <= 25 ? (char)(c - 32) : (char)c; }
inline char ccdToLower(unsigned char c) noexcept { return (unsigned)(c - 'A') <= 25 ? (char)(c + 32) : (char)c; }
inline bool ccdIsWord(unsigned char c) noexcept {
  return (unsigned)(c - 'a') <= 25 || (unsigned)(c - 'A') <= 25 || (unsigned)(c - '0') <= 9 || c == '_';
}

namespace ccd_detail {

// Bit-encoded CIF line/token byte class:
//   0 = normal token char (bit 0 clear)
//   1 = horizontal/CR whitespace: ' ', '\t', '\r', '\v', '\f' (bit 0 set)
//   2 = quote: '\'' or '"' (bit 0 clear)
//   4 = comment: '#' (bit 0 clear)
//   5 = newline: '\n' (bit 0 set -> unquoted token scan stops on any whitespace incl. '\n')
//   8 = underscore '_' (bit 0 clear; leading '_' starts a CIF tag terminator)
constexpr std::array<uint8_t, 256> makeCifLineClass() noexcept {
  std::array<uint8_t, 256> t{};
  t[(unsigned char)' '] = 1u;
  t[(unsigned char)'\t'] = 1u;
  t[(unsigned char)'\r'] = 1u;
  t[(unsigned char)'\v'] = 1u;
  t[(unsigned char)'\f'] = 1u;
  t[(unsigned char)'\n'] = 5u;
  t[(unsigned char)'\''] = 2u;
  t[(unsigned char)'"'] = 2u;
  t[(unsigned char)'#'] = 4u;
  t[(unsigned char)'_'] = 8u;
  return t;
}
inline constexpr auto kCifLineClass = makeCifLineClass();

inline bool ciStartsWith(std::string_view s, std::string_view pfx) noexcept {
  const size_t pn = pfx.size();
  if (s.size() < pn) return false;
  const char* a = s.data();
  const char* b = pfx.data();
  for (size_t i = 0; i < pn; ++i) {
    if (ccdToLower((unsigned char)a[i]) != ccdToLower((unsigned char)b[i])) return false;
  }
  return true;
}

inline bool ciEq(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && ciStartsWith(a, b);
}

inline std::string_view trimView(std::string_view s) noexcept {
  const char* d = s.data();
  size_t a = 0, b = s.size();
  while (a < b && ccdIsSpace((unsigned char)d[a])) ++a;
  while (b > a && ccdIsSpace((unsigned char)d[b - 1])) --b;
  return s.substr(a, b - a);
}

inline bool isDataPrefix(const char* p) noexcept {
  return ((unsigned char)p[0] | 0x20u) == 'd' &&
         ((unsigned char)p[1] | 0x20u) == 'a' &&
         ((unsigned char)p[2] | 0x20u) == 't' &&
         ((unsigned char)p[3] | 0x20u) == 'a' &&
         p[4] == '_';
}

inline bool isLoopKeyword(std::string_view sv) noexcept {
  if (sv.size() < 5) return false;
  const char* p = sv.data();
  return ((unsigned char)p[0] | 0x20u) == 'l' &&
         ((unsigned char)p[1] | 0x20u) == 'o' &&
         ((unsigned char)p[2] | 0x20u) == 'o' &&
         ((unsigned char)p[3] | 0x20u) == 'p' &&
         p[4] == '_' &&
         (sv.size() == 5 || ccdIsSpace((unsigned char)p[5]));
}

inline bool isLoopEnd(std::string_view sv) noexcept {
  if (sv.empty()) return false;
  const char* p = sv.data();
  const char c0 = p[0];
  if (c0 == '_') return true;
  const unsigned char lc = (unsigned char)c0 | 0x20u;
  if (lc != 'd' && lc != 's' && lc != 'g' && lc != 'l') return false;
  const size_t n = sv.size();
  if (lc == 'd') return n >= 5 && isDataPrefix(p);
  if (lc == 'l') return isLoopKeyword(sv);
  if (lc == 's') {
    if (n < 5) return false;
    if (((unsigned char)p[1] | 0x20u) == 'a') {
      return ((unsigned char)p[2] | 0x20u) == 'v' && ((unsigned char)p[3] | 0x20u) == 'e' && p[4] == '_';
    }
    return ((unsigned char)p[1] | 0x20u) == 't' && ((unsigned char)p[2] | 0x20u) == 'o' &&
           ((unsigned char)p[3] | 0x20u) == 'p' && p[4] == '_' && (n == 5 || ccdIsSpace((unsigned char)p[5]));
  }
  return n >= 7 &&
         ((unsigned char)p[1] | 0x20u) == 'l' &&
         ((unsigned char)p[2] | 0x20u) == 'o' &&
         ((unsigned char)p[3] | 0x20u) == 'b' &&
         ((unsigned char)p[4] | 0x20u) == 'a' &&
         ((unsigned char)p[5] | 0x20u) == 'l' &&
         p[6] == '_' &&
         (n == 7 || ccdIsSpace((unsigned char)p[7]));
}

inline std::string_view nextRawLine(std::string_view text, size_t& pos) noexcept {
  const size_t n = text.size();
  const char* const d = text.data();
  if (pos >= n) {
    pos = n + 1;
    return {};
  }
  const void* nl = std::memchr(d + pos, '\n', n - pos);
  const size_t e = nl ? (size_t)((const char*)nl - d) : n;
  const std::string_view line(d + pos, e - pos);
  pos = e < n ? e + 1 : n + 1;
  return line;
}

using cif_detail::skipTextFieldChecked;
using cif_detail::skipTextField;
using cif_detail::rewindEmptyLoopTrailingScalar;

struct TextFieldResult {
  std::string value;
  std::string_view afterClose;
  size_t afterClosePos = 0;
  bool closed = false;
  bool validAfterClose = false;
};

// Read a CIF 1.1 semicolon-delimited text field (§17-18) whose opening column-1 ';' line `openRaw` was just consumed.
// Advances `pos` past the closing ';' line without rewinding for trailing tokens.
inline TextFieldResult readTextField(std::string_view text, std::string_view openRaw, size_t& pos) {
  TextFieldResult res;
  res.value.assign(openRaw.substr(1));
  if (!res.value.empty() && res.value.back() == '\r') res.value.pop_back();
  const size_t n = text.size();
  while (pos <= n) {
    const size_t closeStart = pos;
    const std::string_view nl = nextRawLine(text, pos);
    if (!nl.empty() && nl.front() == ';') {
      res.closed = true;
      res.afterClosePos = closeStart + 1;
      if (nl.size() > 1 && ccdIsSpace((unsigned char)nl[1])) {
        res.validAfterClose = true;
        res.afterClose = trimView(nl.substr(1));
      }
      break;
    }
    std::string_view part = nl;
    if (!part.empty() && part.back() == '\r') part.remove_suffix(1);
    if (!res.value.empty()) res.value += '\n';
    res.value.append(part.data(), part.size());
  }
  return res;
}

inline bool isCi4(const char* p, char a, char b, char c, char d) noexcept {
  return ((unsigned char)p[0] | 0x20u) == (unsigned char)a &&
         ((unsigned char)p[1] | 0x20u) == (unsigned char)b &&
         ((unsigned char)p[2] | 0x20u) == (unsigned char)c &&
         ((unsigned char)p[3] | 0x20u) == (unsigned char)d;
}

struct LineToken {
  std::string_view value;
  size_t start = 0;
  size_t end = 0;
  bool quoted = false;
  bool valid = false;
};

inline LineToken nextLineToken(std::string_view sv, size_t from) noexcept {
  const char* const d = sv.data();
  const size_t n = sv.size();
  size_t i = from;
  while (i < n && ccdIsSpace((unsigned char)d[i])) ++i;
  if (i >= n || d[i] == '#') return {};
  const bool startedQuote = d[i] == '\'' || d[i] == '"';
  if (startedQuote) {
    const char qc = d[i];
    size_t close = sv.find(qc, i + 1);
    while (close != std::string_view::npos && close + 1 < n && !ccdIsSpace((unsigned char)d[close + 1]))
      close = sv.find(qc, close + 1);
    if (close != std::string_view::npos)
      return {sv.substr(i + 1, close - i - 1), i, close + 1, true, true};
  }
  size_t j = i + 1;
  while (j < n && !ccdIsSpace((unsigned char)d[j])) ++j;
  std::string_view tok(d + i, j - i);
  if (startedQuote) {
    tok.remove_prefix(1);
    if (!tok.empty() && (tok.back() == '\'' || tok.back() == '"')) tok.remove_suffix(1);
  }
  return {tok, i, j, startedQuote, true};
}

inline bool isSaveStart(const LineToken& tok) noexcept {
  return !tok.quoted && tok.value.size() > 5 && ciStartsWith(tok.value, "save_");
}
inline bool isSaveEnd(const LineToken& tok) noexcept {
  return !tok.quoted && ciEq(tok.value, "save_");
}
inline bool isSaveFrameBoundary(const LineToken& tok) noexcept {
  return !tok.quoted &&
         ((tok.value.size() > 5 && ciStartsWith(tok.value, "data_")) ||
          ciEq(tok.value, "global_"));
}

// Advance pos to the start of the earliest line (at or after pos) containing a column-1 ';'
// or an underscore that can belong to `tagPrefix` (if non-empty and starting with '_'), `loop_`,
// `save_`, `data_`, or `global_`. Returns false (with pos = n + 1) when none remain.
inline bool skipToStarOrSemi(std::string_view tv, size_t& pos, std::string_view tagPrefix = {},
                             bool wantLoop = true, bool wantSave = true,
                             bool wantData = false, bool wantGlobal = false) noexcept {
  const char* const data = tv.data();
  const size_t n = tv.size();
  while (pos < n) {
    const char c = data[pos];
    if (c == '\n') { ++pos; continue; }
    if (c == '#') {
      if (pos + 1 < n && data[pos + 1] == '\n') { pos += 2; continue; }
      const void* nl = std::memchr(data + pos, '\n', n - pos);
      if (!nl) { pos = n + 1; return false; }
      pos = (size_t)((const char*)nl - data) + 1;
      continue;
    }
    if (!wantData && (c == 'd' || c == 'D') && n - pos >= 6 && isDataPrefix(data + pos)) {
      size_t q = pos + 5;
      while (q < n && !ccdIsSpace((unsigned char)data[q])) ++q;
      while (q < n && data[q] != '\n' && ccdIsSpace((unsigned char)data[q])) ++q;
      if (q < n && data[q] == '\n') { pos = q + 1; continue; }
    }
    break;
  }
  if (pos >= n) { pos = n + 1; return false; }
  const char c0 = data[pos];
  if (c0 == ';' && (pos == 0 || data[pos - 1] == '\n')) return true;
  const bool checkTag = !tagPrefix.empty() && tagPrefix[0] == '_';
  const size_t tlen = tagPrefix.size();
  if (checkTag && c0 == '_' && tlen <= n - pos && ciStartsWith(tv.substr(pos, tlen), tagPrefix)) return true;
  if (wantLoop && (c0 == 'l' || c0 == 'L') && n - pos >= 5 && isLoopKeyword(tv.substr(pos))) return true;
  if (wantSave && (c0 == 's' || c0 == 'S') && n - pos >= 5 &&
      isCi4(data + pos, 's', 'a', 'v', 'e') && data[pos + 4] == '_') return true;
  // Scan in progressively growing windows so semicolon-dense files stay strictly O(N)
  // while large semicolon-free loop bodies still run at full memchr throughput.
  for (size_t w = pos, win = 128; w < n; ) {
    const size_t wEnd = (n - w > win) ? (w + win) : n;
    size_t uPos = wEnd;
    for (size_t search = w; search < wEnd; ) {
      const void* hit = std::memchr(data + search, '_', wEnd - search);
      if (!hit) break;
      const size_t u = (size_t)((const char*)hit - data);
      if (checkTag && (u == pos || ccdIsSpace((unsigned char)data[u - 1])) &&
          tlen <= n - u && ciStartsWith(tv.substr(u, tlen), tagPrefix)) {
        uPos = u;
        break;
      }
      if (u >= pos + 4 && (u == pos + 4 || ccdIsSpace((unsigned char)data[u - 5]))) {
        const char* kw = data + u - 4;
        if ((wantLoop && isCi4(kw, 'l', 'o', 'o', 'p') && (u + 1 == n || ccdIsSpace((unsigned char)data[u + 1]))) ||
            (wantSave && isCi4(kw, 's', 'a', 'v', 'e')) ||
            (wantData && isCi4(kw, 'd', 'a', 't', 'a') && u + 1 < n && !ccdIsSpace((unsigned char)data[u + 1]))) {
          uPos = u;
          break;
        }
      }
      if (wantGlobal && u >= pos + 6 && (u == pos + 6 || ccdIsSpace((unsigned char)data[u - 7])) &&
          (u + 1 == n || ccdIsSpace((unsigned char)data[u + 1])) &&
          isCi4(data + u - 6, 'g', 'l', 'o', 'b') &&
          ((unsigned char)data[u - 2] | 0x20u) == 'a' && ((unsigned char)data[u - 1] | 0x20u) == 'l') {
        uPos = u;
        break;
      }
      search = u + 1;
    }
    for (size_t s = w; s < uPos; ) {
      const void* hit = std::memchr(data + s, ';', uPos - s);
      if (!hit) break;
      const size_t sp = (size_t)((const char*)hit - data);
      if (sp == 0 || data[sp - 1] == '\n') { pos = sp; return true; }
      s = sp + 1;
    }
    if (uPos < wEnd) {
      size_t ls = uPos;
      while (ls > pos && data[ls - 1] != '\n') --ls;
      pos = ls;
      return true;
    }
    w = wEnd;
    if (win < 65536) win <<= 1;
  }
  pos = n + 1;
  return false;
}

// Advance past a DDL2 `save_<framecode> ... save_` frame whose opening token was just consumed.
inline void skipSaveFrame(std::string_view text, size_t& pos, size_t lineStart,
                          std::string_view raw, size_t afterOpen) noexcept {
  size_t cur = afterOpen;
  for (auto tok = nextLineToken(raw, cur); tok.valid; tok = nextLineToken(raw, cur)) {
    cur = tok.end;
    if (isSaveEnd(tok)) {
      if (nextLineToken(raw, cur).valid) pos = lineStart + cur;
      return;
    }
    if (isSaveFrameBoundary(tok)) {
      pos = lineStart + tok.start;
      return;
    }
  }
  const size_t n = text.size();
  while (pos <= n) {
    if (!skipToStarOrSemi(text, pos, {}, /*wantLoop=*/false, /*wantSave=*/true,
                          /*wantData=*/true, /*wantGlobal=*/true)) return;
    const size_t ls = pos;
    const std::string_view r = nextRawLine(text, pos);
    if ((ls == 0 || text[ls - 1] == '\n') && !r.empty() && r.front() == ';') {
      skipTextField(text, pos);
      continue;
    }
    size_t k = 0;
    for (auto tok = nextLineToken(r, k); tok.valid; tok = nextLineToken(r, k)) {
      k = tok.end;
      if (isSaveEnd(tok)) {
        if (nextLineToken(r, k).valid) pos = ls + k;
        return;
      }
      if (isSaveFrameBoundary(tok)) {
        pos = ls + tok.start;
        return;
      }
    }
  }
}

inline bool loopColumnsTrimmed(std::string_view text, std::string_view trimmed,
                               size_t& pos, std::vector<std::string_view>& columns) {
  if (!isLoopKeyword(trimmed)) return false;
  const char* const d = text.data();
  const size_t n = text.size();
  size_t i = (size_t)(trimmed.data() - d) + 5;
  while (i < n) {
    const char ch = d[i];
    if (ccdIsSpace((unsigned char)ch)) { ++i; continue; }
    if (ch == '#') {
      const void* nl = std::memchr(d + i, '\n', n - i);
      i = nl ? (size_t)((const char*)nl - d) + 1 : n + 1;
      continue;
    }
    if (ch != '_') break;
    const size_t tag = i++;
    while (i < n && !ccdIsSpace((unsigned char)d[i])) ++i;
    columns.emplace_back(d + tag, i - tag);
  }
  pos = i < n && d[i] == ';' && i && d[i - 1] != '\n' ? i - 1 : i;
  return true;
}

inline bool appendRowTokens(const char* td, size_t tn, std::vector<std::string_view>& cells, bool& inBody) {
  std::string_view batch[64];
  size_t cnt = 0;
  size_t i = 0;
  for (;;) {
    while (i < tn && (kCifLineClass[(unsigned char)td[i]] & 1u) != 0) ++i;
    if (i >= tn) break;
    const uint8_t cls = kCifLineClass[(unsigned char)td[i]];
    if (cls == 0u) {
      const size_t start = i++;
      while (i < tn && (kCifLineClass[(unsigned char)td[i]] & 1u) == 0u) ++i;
      const size_t len = i - start;
      if (len >= 5 && (td[start + 4] == '_' || (len == 7 && td[start + 6] == '_')) &&
          isLoopEnd(std::string_view(td + start, len))) {
        if (cnt > 0) {
          cells.insert(cells.end(), batch, batch + cnt);
          inBody = true;
        }
        return true;
      }
      batch[cnt++] = std::string_view(td + start, len);
    } else if (cls == 8u) {
      if (cnt > 0) {
        cells.insert(cells.end(), batch, batch + cnt);
        inBody = true;
      }
      return true;
    } else if (cls == 4u) {
      break;
    } else {
      const char qc = td[i];
      const std::string_view sv(td, tn);
      size_t close = sv.find(qc, i + 1);
      while (close != std::string_view::npos && close + 1 < tn && !ccdIsSpace((unsigned char)td[close + 1]))
        close = sv.find(qc, close + 1);
      if (close != std::string_view::npos) {
        batch[cnt++] = std::string_view(td + i + 1, close - i - 1);
        i = close + 1;
      } else {
        size_t j = i + 1;
        while (j < tn && (kCifLineClass[(unsigned char)td[j]] & 1u) == 0) ++j;
        std::string_view tok(td + i + 1, j - i - 1);
        if (!tok.empty() && (tok.back() == '\'' || tok.back() == '"')) tok.remove_suffix(1);
        batch[cnt++] = tok;
        i = j;
      }
    }
    if (cnt == 64) {
      cells.insert(cells.end(), batch, batch + 64);
      inBody = true;
      cnt = 0;
    }
  }
  if (cnt > 0) {
    cells.insert(cells.end(), batch, batch + cnt);
    inBody = true;
  }
  return false;
}

// Single-pass line-end + token scan starting at first non-space byte `p` on a data row.
// Advances `pos` past the terminating '\n' (or to `n + 1` at EOF) without a separate memchr pass.
// Returns true (leaving `pos` at the terminator) if an unquoted mid-line STAR terminator is encountered.
inline bool scanLineTokensDirect(const char* data, size_t n, size_t p, size_t& pos,
                                 std::vector<std::string_view>& cells, bool& inBody) {
  std::string_view batch[64];
  size_t cnt = 0;
  for (;;) {
    while (p < n && kCifLineClass[(unsigned char)data[p]] == 1u) ++p;
    if (p >= n) { pos = n + 1; break; }
    const uint8_t cls = kCifLineClass[(unsigned char)data[p]];
    if (cls == 0u) {
      const size_t start = p++;
      while (p < n && (kCifLineClass[(unsigned char)data[p]] & 1u) == 0u) ++p;
      const size_t len = p - start;
      if (len >= 5 && (data[start + 4] == '_' || (len == 7 && data[start + 6] == '_')) &&
          isLoopEnd(std::string_view(data + start, len))) {
        if (cnt > 0) {
          cells.insert(cells.end(), batch, batch + cnt);
          inBody = true;
        }
        pos = start;
        return true;
      }
      batch[cnt++] = std::string_view(data + start, len);
    } else if (cls == 5u) {
      pos = p + 1;
      break;
    } else if (cls == 8u) {
      if (cnt > 0) {
        cells.insert(cells.end(), batch, batch + cnt);
        inBody = true;
      }
      pos = p;
      return true;
    } else if (cls == 4u) {
      const void* nl = std::memchr(data + p, '\n', n - p);
      pos = nl ? (size_t)((const char*)nl - data) + 1 : n + 1;
      break;
    } else {
      const char qc = data[p];
      size_t close = std::string_view::npos;
      for (size_t q = p + 1; q < n; ++q) {
        const char ch = data[q];
        if (ch == '\n') break;
        if (ch == qc) {
          if (q + 1 >= n || (kCifLineClass[(unsigned char)data[q + 1]] & 1u) != 0u) {
            close = q;
            break;
          }
        }
      }
      if (close != std::string_view::npos) {
        batch[cnt++] = std::string_view(data + p + 1, close - p - 1);
        p = close + 1;
      } else {
        size_t j = p + 1;
        while (j < n && (kCifLineClass[(unsigned char)data[j]] & 1u) == 0u) ++j;
        std::string_view tok(data + p + 1, j - p - 1);
        if (!tok.empty() && (tok.back() == '\'' || tok.back() == '"')) tok.remove_suffix(1);
        batch[cnt++] = tok;
        p = j;
      }
    }
    if (cnt == 64) {
      cells.insert(cells.end(), batch, batch + 64);
      inBody = true;
      cnt = 0;
    }
  }
  if (cnt > 0) {
    cells.insert(cells.end(), batch, batch + cnt);
    inBody = true;
  }
  return false;
}

template <typename Fn>
inline void forEachCategoryLoop(std::string_view tv, size_t startPos, std::string_view keyPrefix, Fn&& onLoop) {
  const size_t n = tv.size();
  std::vector<std::string_view> tags;
  for (size_t lpos = startPos; lpos <= n; ) {
    if (!skipToStarOrSemi(tv, lpos)) break;
    const size_t ls = lpos;
    const auto raw = nextRawLine(tv, lpos);
    if ((ls == 0 || tv[ls - 1] == '\n') && !raw.empty() && raw.front() == ';') {
      skipTextField(tv, lpos);
      continue;
    }
    for (size_t i = 0; ;) {
      const LineToken tok = nextLineToken(raw, i);
      if (!tok.valid) break;
      if (isSaveStart(tok)) {
        skipSaveFrame(tv, lpos, ls, raw, tok.end);
        break;
      }
      if (!tok.quoted && ciEq(tok.value, "loop_")) {
        tags.clear();
        size_t loopPos = lpos;
        loopColumnsTrimmed(tv, trimView(raw.substr(tok.start)), loopPos, tags);
        if (rewindEmptyLoopTrailingScalar(tv, tags, lpos)) break;
        lpos = loopPos;
        if (!tags.empty()) {
          bool allMatch = true;
          for (auto tag : tags) {
            if (!ciStartsWith(tag, keyPrefix)) { allMatch = false; break; }
          }
          if (allMatch && onLoop(ls + tok.start, tags)) return;
        }
        break;
      }
      i = tok.end;
    }
  }
}

// Compile-time atomic-number table matching `elementSymbols()` (elements 1..103, H..LR).
constexpr std::array<std::array<int, 27>, 26> makeElementNumTable() noexcept {
  constexpr const char* kSyms[103] = {
    "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE", "NA", "MG", "AL", "SI", "P", "S", "CL", "AR",
    "K", "CA", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "GA", "GE", "AS", "SE", "BR", "KR",
    "RB", "SR", "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "SB", "TE", "I", "XE",
    "CS", "BA", "LA", "CE", "PR", "ND", "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU",
    "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB", "BI", "PO", "AT", "RN",
    "FR", "RA", "AC", "TH", "PA", "U", "NP", "PU", "AM", "CM", "BK", "CF", "ES", "FM", "MD", "NO", "LR"
  };
  std::array<std::array<int, 27>, 26> t{};
  for (int i = 0; i < 103; ++i) {
    const char* s = kSyms[i];
    if (s[1] == '\0') t[s[0] - 'A'][0] = i + 1;
    else t[s[0] - 'A'][s[1] - 'A' + 1] = i + 1;
  }
  return t;
}
inline constexpr auto kElementNumTable = makeElementNumTable();

}  // namespace ccd_detail

inline std::string trimWs(const std::string& s) {
  const char* d = s.data();
  size_t a = 0, b = s.size();
  while (a < b && ccdIsSpace((unsigned char)d[a])) ++a;
  while (b > a && ccdIsSpace((unsigned char)d[b - 1])) --b;
  return s.substr(a, b - a);
}
inline std::string upper(std::string s) { for (auto& c : s) c = ccdToUpper((unsigned char)c); return s; }
inline std::vector<std::string> splitLines(const std::string& text) {   // text.split(/\r?\n/)
  std::vector<std::string> out;
  const char* const d = text.data();
  const size_t n = text.size();
  if (n >= 128) {
    size_t nlines = 1;
    size_t s = 0;
    while (s < n) {
      const void* nl = std::memchr(d + s, '\n', n - s);
      if (!nl) break;
      ++nlines;
      s = (size_t)((const char*)nl - d) + 1;
    }
    out.reserve(nlines);
  }
  size_t start = 0;
  for (;;) {
    const void* nl = start < n ? std::memchr(d + start, '\n', n - start) : nullptr;
    const size_t i = nl ? (size_t)((const char*)nl - d) : n;
    size_t end = i;
    if (end > start && d[end - 1] == '\r') --end;
    out.emplace_back(d + start, end - start);
    if (!nl) break;
    start = i + 1;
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
  const char* const d = line.data();
  const size_t n = line.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char uc = (unsigned char)d[i];
    if (ccdIsSpace(uc)) { ++i; continue; }
    if (uc == '\'' || uc == '"') {
      size_t close = line.find((char)uc, i + 1);
      while (close < n - 1 && !ccdIsSpace((unsigned char)d[close + 1])) close = line.find((char)uc, close + 1);
      if (close != std::string::npos) { out.emplace_back(d + i, close - i + 1); i = close + 1; continue; }
    }
    size_t j = i + 1;
    while (j < n && !ccdIsSpace((unsigned char)d[j])) ++j;
    out.emplace_back(d + i, j - i);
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
// Split mmCIF text into `data_` blocks, ignoring `data_` inside `;...;` multiline text blocks, quotes, or comments.
inline std::vector<std::string> splitCifDataBlocks(const std::string& text) {
  std::vector<size_t> starts;
  const std::string_view tv(text);
  const char* const d = text.data();
  const size_t n = text.size();
  for (size_t at = 0; at < n;) {
    if (!ccd_detail::skipToStarOrSemi(tv, at, {}, /*wantLoop=*/false, /*wantSave=*/false, /*wantData=*/true)) break;
    const void* nlPtr = std::memchr(d + at, '\n', n - at);
    const size_t end = nlPtr ? (size_t)((const char*)nlPtr - d) : n;
    if (at < end && d[at] == ';' && (at == 0 || d[at - 1] == '\n')) {
      at = nlPtr ? end + 1 : n + 1;
      ccd_detail::skipTextField(tv, at);
      continue;
    }
    const std::string_view slice = tv.substr(at, end - at);
    size_t cur = 0;
    bool firstAtBol = (at == 0 || d[at - 1] == '\n');
    for (auto tok = ccd_detail::nextLineToken(slice, cur); tok.valid; tok = ccd_detail::nextLineToken(slice, cur)) {
      cur = tok.end;
      if (!tok.quoted && tok.value.size() > 5 && ccd_detail::isDataPrefix(tok.value.data()))
        starts.push_back(firstAtBol ? at : at + tok.start);
      firstAtBol = false;
    }
    at = nlPtr ? end + 1 : n;
  }
  std::vector<std::string> out;
  out.reserve(starts.size());
  for (size_t i = 0; i < starts.size(); ++i) {
    const size_t s = starts[i];
    const size_t e = i + 1 < starts.size() ? starts[i + 1] : n;
    out.emplace_back(d + s, e - s);
  }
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
    for (size_t i = 0; i < columns.size(); ++i) if (ccd_detail::ciEq(columns[i], name)) return (int)i;
    return -1;
  }
};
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
  // Fast exact single-rounding path for short decimals (<= 15 chars -> <= 15 digits,
  // mant <= 999,999,999,999,999 < 2^53, fracDigits <= 14 <= 22: identical Clinger IEEE-754 op).
  if (n <= 15) {
    const char* p = data + i;
    const char* const end = data + n;
    uint64_t mant = 0;
    const char* const d0 = p;
    while (p < end) {
      const unsigned d = (unsigned)(unsigned char)(*p - '0');
      if (d > 9u) break;
      mant = mant * 10u + d;
      ++p;
    }
    const size_t intDigits = (size_t)(p - d0);
    size_t fracDigits = 0;
    if (p < end && *p == '.') {
      ++p;
      const char* const f0 = p;
      while (p < end) {
        const unsigned d = (unsigned)(unsigned char)(*p - '0');
        if (d > 9u) break;
        mant = mant * 10u + d;
        ++p;
      }
      fracDigits = (size_t)(p - f0);
    }
    if (p == end) {
      if (intDigits + fracDigits == 0) return false;
      if (mant == 0) { out = neg ? -0.0 : 0.0; return true; }
      const double v = fracDigits == 0 ? (double)mant : (double)mant / ccdPow10((int)fracDigits);
      out = neg ? -v : v;
      return true;
    }
    if (*p != 'e' && *p != 'E') return false;
  }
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
  const size_t n = sv.size();
  if (n == 0) return false;
  const char* const d = sv.data();
  if (d[0] != ' ' && d[0] != '\t' && d[n - 1] != ' ' && d[n - 1] != '\t')
    return ccdParseStrictDouble(sv, out);
  size_t b = 0, e = n;
  while (b < e && (d[b] == ' ' || d[b] == '\t')) ++b;
  while (e > b && (d[e - 1] == ' ' || d[e - 1] == '\t')) --e;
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
  std::vector<std::string_view> tags;
  bool inHeader = false, inBody = false, loopHeader = false;
  const char* const data = text.data();
  const size_t n = text.size();
  const size_t plen = prefix.size();
  auto hasTagPrefix = [&](std::string_view sv) noexcept {
    return sv.size() > plen && sv[plen] == '.' && ccd_detail::ciStartsWith(sv, prefix);
  };
  auto appendRow = [&](const char* td, size_t tn, size_t curPos) -> bool {
    const size_t ncols = loop.columns.size();
    if (!inBody && ncols > 0) {
      const size_t rem = curPos <= n ? n - curPos : 0;
      const size_t estCells = std::min<size_t>(rem / 4 + ncols, ncols * 2048);
      if (estCells > loop.cells.capacity()) loop.cells.reserve(estCells);
    }
    return ccd_detail::appendRowTokens(td, tn, loop.cells, inBody);
  };
  auto parseSingleLine = [&](std::string_view sv) -> bool {
    for (size_t i = 0; ;) {
      const ccd_detail::LineToken t = ccd_detail::nextLineToken(sv, i);
      if (!t.valid) return false;
      if (!t.quoted && hasTagPrefix(t.value)) {
        if (inBody) return true;
        if (!inHeader) loop.columns.reserve(16);
        const std::string_view colName = t.value.substr(plen + 1);
        if (colName.empty()) { i = t.end; continue; }
        loop.columns.push_back(colName);
        loopHeader = false;
        inHeader = true;
        std::string joined;
        bool haveVal = false;
        size_t nextPos = t.end;
        for (;;) {
          const ccd_detail::LineToken v = ccd_detail::nextLineToken(sv, nextPos);
          if (!v.valid) { i = sv.size(); break; }
          if (!v.quoted && ccd_detail::isLoopEnd(v.value)) { i = v.start; break; }
          if (haveVal) joined += ' ';
          joined.append(v.value.data(), v.value.size());
          haveVal = true;
          nextPos = v.end;
        }
        if (haveVal) {
          loop.singleStorage.push_back(std::move(joined));
          single.emplace_back(colName, loop.singleStorage.size() - 1);
        }
        continue;
      }
      if (!t.quoted && ccd_detail::isLoopEnd(t.value)) return true;
      i = t.end;
    }
  };
  size_t pos = 0;
  while (pos <= n) {
    if (!inHeader && !ccd_detail::skipToStarOrSemi(text, pos, prefix)) break;
    // Fast single-pass steady-state loop_ row scan (zero memchr on data rows, stack-batched cell insert).
    if (inHeader && loopHeader && pos < n && !(data[pos] == ';' && (pos == 0 || data[pos - 1] == '\n'))) {
      size_t p = pos;
      while (p < n && ccd_detail::kCifLineClass[(unsigned char)data[p]] == 1u) ++p;
      if (p >= n) { pos = n + 1; break; }
      const char c0 = data[p];
      if (c0 == '\n') { pos = p + 1; continue; }
      if (c0 == '#') {
        const void* nl = std::memchr(data + p, '\n', n - p);
        pos = nl ? (size_t)((const char*)nl - data) + 1 : n + 1;
        continue;
      }
      if (c0 == '_') break;
      const unsigned char lc = (unsigned char)c0 | 0x20u;
      if ((lc == 'd' || lc == 's' || lc == 'g' || lc == 'l') &&
          ccd_detail::isLoopEnd(std::string_view(data + p, n - p)))
        break;
      if (!inBody) {
        const size_t ncols = loop.columns.size();
        if (ncols > 0) {
          const size_t rem = n - p;
          const size_t div = rem > 4096 ? 6 : 4;
          const size_t estCells = std::min<size_t>(rem / div + ncols, ncols * 2048);
          if (estCells > loop.cells.capacity()) loop.cells.reserve(estCells);
        }
      }
      if (ccd_detail::scanLineTokensDirect(data, n, p, pos, loop.cells, inBody)) break;
      continue;
    }
    const size_t lineStart = pos;
    const std::string_view raw = ccd_detail::nextRawLine(text, pos);
    if ((lineStart == 0 || data[lineStart - 1] == '\n') && !raw.empty() && raw.front() == ';') {
      const auto tf = ccd_detail::readTextField(text, raw, pos);
      if (!tf.closed) throw std::runtime_error(std::string(prefix) + " has an unterminated mmCIF text field");
      if (!inHeader) {
        if (tf.validAfterClose && !tf.afterClose.empty() && tf.afterClose[0] != '#')
          pos = tf.afterClosePos;
        continue;
      }
      if (loopHeader) {
        loop.singleStorage.push_back(trimWs(tf.value));
        loop.cells.emplace_back(loop.singleStorage.back());
        inBody = true;
        if (tf.validAfterClose && !tf.afterClose.empty() && tf.afterClose[0] != '#') {
          if (ccd_detail::isLoopEnd(tf.afterClose)) break;
          if (appendRow(tf.afterClose.data(), tf.afterClose.size(), pos)) break;
        }
      } else {
        if (single.empty() || !ccd_detail::ciEq(single.back().first, loop.columns.back())) {
          loop.singleStorage.push_back(trimWs(tf.value));
          single.emplace_back(loop.columns.back(), loop.singleStorage.size() - 1);
        }
        if (tf.validAfterClose && !tf.afterClose.empty() && tf.afterClose[0] != '#') {
          if (parseSingleLine(tf.afterClose)) break;
        }
      }
      continue;
    }
    if (!inHeader) {
      bool startedLoop = false;
      bool stopLoop = false;
      for (size_t i = 0; ;) {
        const ccd_detail::LineToken tok = ccd_detail::nextLineToken(raw, i);
        if (!tok.valid) break;
        if (ccd_detail::isSaveStart(tok)) {
          ccd_detail::skipSaveFrame(text, pos, lineStart, raw, tok.end);
          break;
        }
        if (!tok.quoted && ccd_detail::ciEq(tok.value, "loop_")) {
          tags.clear();
          size_t loopPos = pos;
          ccd_detail::loopColumnsTrimmed(text, ccd_detail::trimView(raw.substr(tok.start)), loopPos, tags);
          if (tags.empty()) { pos = loopPos; break; }
          if (!hasTagPrefix(tags.front())) {
            if (!ccd_detail::rewindEmptyLoopTrailingScalar(text, tags, pos)) pos = loopPos;
            break;
          }
          pos = loopPos;
          loop.columns.reserve(tags.size());
          for (auto tag : tags) {
            if (!hasTagPrefix(tag)) throw std::runtime_error(std::string(prefix) + ": mixed categories in loop");
            loop.columns.push_back(tag.substr(plen + 1));
          }
          inHeader = true;
          loopHeader = true;
          startedLoop = true;
          break;
        }
        if (!tok.quoted && hasTagPrefix(tok.value)) {
          if (parseSingleLine(raw.substr(tok.start))) stopLoop = true;
          startedLoop = true;
          break;
        }
        if (!tok.quoted && !tok.value.empty() && tok.value[0] == '_') {
          const ccd_detail::LineToken val = ccd_detail::nextLineToken(raw, tok.end);
          if (val.valid && (val.quoted || !ccd_detail::isLoopEnd(val.value))) {
            i = val.end;
            continue;
          }
          if (val.valid) {
            i = val.start;
            continue;
          }
          break;
        }
        i = tok.end;
      }
      if (stopLoop) break;
      if (startedLoop || !inHeader) continue;
    }
    const std::string_view trimmed = ccd_detail::trimView(raw);
    if (trimmed.empty() || trimmed[0] == '#') continue;   // (a blank line or a comment does not end a loop)
    if (hasTagPrefix(trimmed)) {
      if (inBody || loopHeader) break;
      if (parseSingleLine(trimmed)) break;
      continue;
    }
    if (ccd_detail::isLoopEnd(trimmed)) break;
    if (!loopHeader) {
      if (!single.empty() && ccd_detail::ciEq(single.back().first, loop.columns.back())) {
        if (parseSingleLine(trimmed)) break;
        continue;
      }
      const ccd_detail::LineToken valTok = ccd_detail::nextLineToken(trimmed, 0);
      if (valTok.valid) {
        if (!valTok.quoted && ccd_detail::isLoopEnd(valTok.value)) break;
        loop.singleStorage.emplace_back(valTok.value);
        single.emplace_back(loop.columns.back(), loop.singleStorage.size() - 1);
        if (ccd_detail::nextLineToken(trimmed, valTok.end).valid && parseSingleLine(trimmed.substr(valTok.end))) break;
      }
      continue;
    }
    if (appendRow(trimmed.data(), trimmed.size(), pos)) break;
  }
  // CIF 1.1 section 63 groups the entire loop body by column count.
  // Physical lines can split a row or contain several complete rows.
  if (!loop.columns.empty() && loop.cells.size() % loop.columns.size() != 0)
    throw std::runtime_error(std::string(prefix) + " row " + std::to_string(loop.numRows() + 1) + " does not have one value for each of the " + std::to_string(loop.columns.size()) + " columns");
  if (loop.cells.empty() && !single.empty()) {
    loop.cells.reserve(loop.columns.size());
    for (std::string_view item : loop.columns) {
      std::string_view v;
      for (const auto& [k, idx] : single) if (ccd_detail::ciEq(k, item)) { v = loop.singleStorage[idx]; break; }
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
// Read a scalar value outside comments, save_ frames, loop headers and unrelated text fields, falling back to
// the first row of a `<prefix>` `loop_` table (matching shared/af3/featurise/ccd-component.js chemCompValue).
inline std::string cifValue(const std::string& text, const std::string& key) {
  // A component ID usually precedes all the atom and bond rows. Scan views up
  // to the requested value instead of splitting and copying the entire block.
  const std::string_view tv(text);
  const size_t dot = key.find('.');
  const std::string_view keyPrefix = (dot != std::string::npos && dot > 0 && dot + 1 < key.size())
                                         ? std::string_view(key).substr(0, dot + 1)
                                         : std::string_view();
  size_t firstMatchingLoopPos = std::string_view::npos;
  std::vector<std::string_view> tags;
  const size_t n = tv.size();
  for (size_t pos = 0; pos <= n; ) {
    if (!ccd_detail::skipToStarOrSemi(tv, pos, key)) break;
    const size_t lineStart = pos;
    const auto raw = ccd_detail::nextRawLine(tv, pos);
    if ((lineStart == 0 || tv[lineStart - 1] == '\n') && !raw.empty() && raw.front() == ';') {
      ccd_detail::skipTextField(tv, pos);
      continue;
    }
    for (size_t i = 0; ;) {
      const ccd_detail::LineToken tok = ccd_detail::nextLineToken(raw, i);
      if (!tok.valid) break;
      if (ccd_detail::isSaveStart(tok)) {
        ccd_detail::skipSaveFrame(tv, pos, lineStart, raw, tok.end);
        break;
      }
      if (!tok.quoted && ccd_detail::ciEq(tok.value, "loop_")) {
        tags.clear();
        size_t loopPos = pos;
        ccd_detail::loopColumnsTrimmed(tv, ccd_detail::trimView(raw.substr(tok.start)), loopPos, tags);
        if (ccd_detail::rewindEmptyLoopTrailingScalar(tv, tags, pos)) break;
        pos = loopPos;
        if (!keyPrefix.empty() && !tags.empty() && firstMatchingLoopPos == std::string_view::npos) {
          bool allMatch = true;
          for (auto tag : tags) {
            if (!ccd_detail::ciStartsWith(tag, keyPrefix)) { allMatch = false; break; }
          }
          if (allMatch) firstMatchingLoopPos = lineStart + tok.start;
        }
        break;
      }
      if (tok.quoted || tok.value.empty() || tok.value[0] != '_') {
        i = tok.end;
        continue;
      }
      const bool isTarget = ccd_detail::ciEq(tok.value, key);
      const ccd_detail::LineToken val = ccd_detail::nextLineToken(raw, tok.end);
      if (val.valid) {
        if (!val.quoted && ccd_detail::isLoopEnd(val.value)) {
          i = val.start;
          continue;
        }
        if (isTarget) return std::string(val.value);
        i = val.end;
        continue;
      }
      if (!isTarget) break;
      while (pos <= n) {
        const size_t saved = pos;
        const auto next = ccd_detail::nextRawLine(tv, pos);
        if (!next.empty() && next.front() == ';') {
          const auto tf = ccd_detail::readTextField(tv, next, pos);
          if (!tf.closed) throw std::runtime_error(key + " has an unterminated mmCIF semicolon text block");
          return trimWs(tf.value);
        }
        const ccd_detail::LineToken nextTok = ccd_detail::nextLineToken(next, 0);
        if (!nextTok.valid) continue;
        if (!nextTok.quoted && ccd_detail::isLoopEnd(nextTok.value)) {
          pos = saved;
          break;
        }
        return std::string(nextTok.value);
      }
      break;
    }
  }
  if (firstMatchingLoopPos != std::string_view::npos) {
    const std::string_view prefix = std::string_view(key).substr(0, dot);
    const std::string_view field = std::string_view(key).substr(dot + 1);
    std::string found;
    ccd_detail::forEachCategoryLoop(tv, firstMatchingLoopPos, keyPrefix,
                                    [&](size_t loopStart, const std::vector<std::string_view>& loopTags) -> bool {
                                      bool hasField = false;
                                      for (auto tag : loopTags) {
                                        if (ccd_detail::ciEq(tag.substr(keyPrefix.size()), field)) { hasField = true; break; }
                                      }
                                      if (!hasField) return false;
                                      const CifLoopView loop = loopViewOf(tv.substr(loopStart), prefix);
                                      if (loop.numRows() > 0) {
                                        for (size_t idx = 0; idx < loop.columns.size(); ++idx) {
                                          if (ccd_detail::ciEq(loop.columns[idx], field)) {
                                            found = std::string(loop.cell(0, idx));
                                            return true;
                                          }
                                        }
                                      }
                                      return false;
                                    });
    return found;
  }
  return "";
}

inline int elementNumber(const std::string& symbol) {      // ELEMENT_SYMBOLS.indexOf(symbol) + 1
  if (symbol.size() == 1 && (unsigned)(symbol[0] - 'A') <= 25u)
    return ccd_detail::kElementNumTable[(unsigned)(symbol[0] - 'A')][0];
  if (symbol.size() == 2 && (unsigned)(symbol[0] - 'A') <= 25u && (unsigned)(symbol[1] - 'A') <= 25u)
    return ccd_detail::kElementNumTable[(unsigned)(symbol[0] - 'A')][(unsigned)(symbol[1] - 'A') + 1];
  return 0;
}

inline double parseFloatView(std::string_view text) {
  const char* const data = text.data();
  const size_t n = text.size();
  size_t i = 0;
  while (i < n && ccdIsSpace((unsigned char)data[i])) ++i;
  if (i >= n) return NAN;
  const size_t start = i;
  bool neg = false;
  if (data[i] == '+' || data[i] == '-') { neg = (data[i] == '-'); ++i; }
  if (n - i >= 8 && data[i] == 'I' && std::memcmp(data + i, "Infinity", 8) == 0)
    return neg ? -INFINITY : INFINITY;
  // Exact single-rounding fast path for short decimals (<= 15 chars after sign -> <= 15 digits).
  if (n - i <= 15) {
    uint64_t mant = 0;
    const size_t d0 = i;
    while (i < n && ccdIsDigit((unsigned char)data[i])) {
      mant = mant * 10u + (unsigned)(data[i] - '0');
      ++i;
    }
    const size_t intDigits = i - d0;
    size_t fracDigits = 0;
    if (i < n && data[i] == '.') {
      ++i;
      const size_t f0 = i;
      while (i < n && ccdIsDigit((unsigned char)data[i])) {
        mant = mant * 10u + (unsigned)(data[i] - '0');
        ++i;
      }
      fracDigits = i - f0;
    }
    if (intDigits + fracDigits == 0) return NAN;
    if (i == n || (data[i] != 'e' && data[i] != 'E')) {
      if (mant == 0) return neg ? -0.0 : 0.0;
      const double v = fracDigits == 0 ? (double)mant : (double)mant / ccdPow10((int)fracDigits);
      return neg ? -v : v;
    }
    i = start + ((data[start] == '+' || data[start] == '-') ? 1 : 0);
  }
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
  if (sym.size() == 1) {
    const unsigned c0 = (unsigned)(ccdToUpper((unsigned char)sym[0]) - 'A');
    if (c0 <= 25u) return ccd_detail::kElementNumTable[c0][0];
  } else if (sym.size() == 2) {
    const unsigned c0 = (unsigned)(ccdToUpper((unsigned char)sym[0]) - 'A');
    const unsigned c1 = (unsigned)(ccdToUpper((unsigned char)sym[1]) - 'A');
    if (c0 <= 25u && c1 <= 25u) return ccd_detail::kElementNumTable[c0][c1 + 1];
  }
  return 0;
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
  auto assignField = [&](int which, std::string val) {
    if (which == 1) { haveId = true; meta.code = std::move(val); }
    else if (which == 2) { haveParent = true; meta.parent = std::move(val); }
    else if (which == 3) { haveType = true; checkGlycan(val); meta.type = std::move(val); }
    else if (which == 4) { haveLetter = true; meta.oneLetter = std::move(val); }
  };
  constexpr std::string_view kPrefix = "_chem_comp.";
  const size_t n = text.size();
  size_t firstChemCompLoopPos = std::string_view::npos;
  std::vector<std::string_view> tags;
  size_t pos = 0;
  while (pos <= n && !(haveId && haveParent && haveType && haveLetter)) {
    if (!ccd_detail::skipToStarOrSemi(text, pos, kPrefix)) break;
    const size_t lineStart = pos;
    const std::string_view raw = ccd_detail::nextRawLine(text, pos);
    if ((lineStart == 0 || text[lineStart - 1] == '\n') && !raw.empty() && raw.front() == ';') {
      ccd_detail::skipTextField(text, pos);
      continue;
    }
    for (size_t i = 0; !(haveId && haveParent && haveType && haveLetter); ) {
      const ccd_detail::LineToken tok = ccd_detail::nextLineToken(raw, i);
      if (!tok.valid) break;
      if (ccd_detail::isSaveStart(tok)) {
        ccd_detail::skipSaveFrame(text, pos, lineStart, raw, tok.end);
        break;
      }
      if (!tok.quoted && ccd_detail::ciEq(tok.value, "loop_")) {
        tags.clear();
        size_t loopPos = pos;
        ccd_detail::loopColumnsTrimmed(text, ccd_detail::trimView(raw.substr(tok.start)), loopPos, tags);
        if (ccd_detail::rewindEmptyLoopTrailingScalar(text, tags, pos)) break;
        pos = loopPos;
        if (!tags.empty() && firstChemCompLoopPos == std::string_view::npos) {
          bool allMatch = true;
          for (auto tag : tags) {
            if (!ccd_detail::ciStartsWith(tag, kPrefix)) { allMatch = false; break; }
          }
          if (allMatch) firstChemCompLoopPos = lineStart + tok.start;
        }
        break;
      }
      if (tok.quoted || tok.value.empty() || tok.value[0] != '_') {
        i = tok.end;
        continue;
      }
      int which = 0;
      if (tok.value.size() > kPrefix.size() && ccd_detail::ciStartsWith(tok.value, kPrefix)) {
        const std::string_view suf = tok.value.substr(kPrefix.size());
        if (!haveId && ccd_detail::ciEq(suf, "id")) which = 1;
        else if (!haveParent && ccd_detail::ciEq(suf, "mon_nstd_parent_comp_id")) which = 2;
        else if (!haveType && ccd_detail::ciEq(suf, "type")) which = 3;
        else if (!haveLetter && ccd_detail::ciEq(suf, "one_letter_code")) which = 4;
      }
      const ccd_detail::LineToken val = ccd_detail::nextLineToken(raw, tok.end);
      if (val.valid) {
        if (!val.quoted && ccd_detail::isLoopEnd(val.value)) {
          i = val.start;
          continue;
        }
        if (which) assignField(which, std::string(val.value));
        i = val.end;
        continue;
      }
      if (!which) break;
      while (pos <= n) {
        const size_t saved = pos;
        const auto next = ccd_detail::nextRawLine(text, pos);
        if (!next.empty() && next.front() == ';') {
          const auto tf = ccd_detail::readTextField(text, next, pos);
          if (!tf.closed) throw std::runtime_error("_chem_comp has an unterminated mmCIF semicolon text block");
          if (tf.validAfterClose && !tf.afterClose.empty() && tf.afterClose[0] != '#')
            pos = tf.afterClosePos;
          assignField(which, trimWs(tf.value));
          break;
        }
        const ccd_detail::LineToken nextTok = ccd_detail::nextLineToken(next, 0);
        if (!nextTok.valid) continue;
        if (!nextTok.quoted && ccd_detail::isLoopEnd(nextTok.value)) {
          pos = saved;
          break;
        }
        assignField(which, std::string(nextTok.value));
        if (ccd_detail::nextLineToken(next, nextTok.end).valid) pos = saved + nextTok.end;
        break;
      }
      break;
    }
  }
  if (firstChemCompLoopPos != std::string_view::npos && !(haveId && haveParent && haveType && haveLetter)) {
    ccd_detail::forEachCategoryLoop(
        text, firstChemCompLoopPos, kPrefix,
        [&](size_t loopStart, const std::vector<std::string_view>& loopTags) -> bool {
          bool hasNeeded = false;
          for (auto tag : loopTags) {
            const std::string_view suf = tag.substr(kPrefix.size());
            if ((!haveId && ccd_detail::ciEq(suf, "id")) ||
                (!haveParent && ccd_detail::ciEq(suf, "mon_nstd_parent_comp_id")) ||
                (!haveType && ccd_detail::ciEq(suf, "type")) ||
                (!haveLetter && ccd_detail::ciEq(suf, "one_letter_code"))) {
              hasNeeded = true;
              break;
            }
          }
          if (!hasNeeded) return false;
          const CifLoopView loop = loopViewOf(text.substr(loopStart), "_chem_comp");
          if (loop.numRows() > 0) {
            for (size_t idx = 0; idx < loop.columns.size(); ++idx) {
              const std::string_view col = loop.columns[idx];
              if (!haveId && ccd_detail::ciEq(col, "id")) assignField(1, std::string(loop.cell(0, idx)));
              else if (!haveParent && ccd_detail::ciEq(col, "mon_nstd_parent_comp_id")) assignField(2, std::string(loop.cell(0, idx)));
              else if (!haveType && ccd_detail::ciEq(col, "type")) assignField(3, std::string(loop.cell(0, idx)));
              else if (!haveLetter && ccd_detail::ciEq(col, "one_letter_code")) assignField(4, std::string(loop.cell(0, idx)));
            }
          }
          return haveId && haveParent && haveType && haveLetter;
        });
  }
  return meta;
}

namespace ccd_detail {

inline bool scanLoopBodyFast(std::string_view text, size_t& pos, CifLoopView& loop) {
  const char* const data = text.data();
  const size_t n = text.size();
  const size_t ncols = loop.columns.size();
  bool inBody = false;
  if (ncols > 0) {
    const size_t rem = pos <= n ? n - pos : 0;
    const size_t div = rem > 4096 ? 6 : 4;
    const size_t estCells = std::min<size_t>(rem / div + ncols, ncols * 2048);
    if (estCells > loop.cells.capacity()) loop.cells.reserve(estCells);
  }
  while (pos < n) {
    if (data[pos] == ';' && (pos == 0 || data[pos - 1] == '\n')) return false;
    const size_t lineStart = pos;
    size_t p = pos;
    while (p < n && kCifLineClass[(unsigned char)data[p]] == 1u) ++p;
    if (p >= n) { pos = n + 1; break; }
    const char c0 = data[p];
    if (c0 == '\n') { pos = p + 1; continue; }
    if (c0 == '#') {
      const void* nl = std::memchr(data + p, '\n', n - p);
      pos = nl ? (size_t)((const char*)nl - data) + 1 : n + 1;
      continue;
    }
    if (c0 == '_') { pos = lineStart; break; }
    const unsigned char lc = (unsigned char)c0 | 0x20u;
    if ((lc == 'd' || lc == 's' || lc == 'g' || lc == 'l') &&
        isLoopEnd(std::string_view(data + p, n - p))) {
      pos = lineStart;
      break;
    }
    if (scanLineTokensDirect(data, n, p, pos, loop.cells, inBody)) return false;
  }
  if (ncols > 0 && loop.cells.size() % ncols != 0) return false;
  return true;
}

// Single-pass fused scanner for standard CCD blocks: collects _chem_comp meta + _chem_comp_atom +
// _chem_comp_bond in one scan and stops before trailing descriptor/identifier/audit sections.
// Returns false on any malformed syntax, save_ frame, mid-line STAR keyword/multi-tag line, or
// single-row non-loop atom/bond table so caller falls back to the exact canonical 3-pass sequence.
inline bool scanCcdComponentFast(std::string_view text, ChemCompMeta& meta,
                                 CifLoopView& atomLoop, CifLoopView& bondLoop) {
  uint8_t metaMask = 0;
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
  auto assignField = [&](int which, std::string val) {
    if (which == 1) { metaMask |= 1u; meta.code = std::move(val); }
    else if (which == 2) { metaMask |= 2u; meta.parent = std::move(val); }
    else if (which == 3) { metaMask |= 4u; checkGlycan(val); meta.type = std::move(val); }
    else if (which == 4) { metaMask |= 8u; meta.oneLetter = std::move(val); }
  };
  constexpr std::string_view kMetaPfx = "_chem_comp.";
  constexpr std::string_view kAtomPfx = "_chem_comp_atom";
  constexpr std::string_view kBondPfx = "_chem_comp_bond";
  auto hasPfx = [](std::string_view sv, std::string_view pfx) noexcept {
    return sv.size() > pfx.size() && sv[pfx.size()] == '.' && ciStartsWith(sv, pfx);
  };
  const char* const data = text.data();
  const size_t n = text.size();
  bool haveAtomLoop = false, haveBondLoop = false;
  std::vector<std::string_view> tags;
  size_t pos = 0;
  while (pos <= n) {
    if (metaMask == 0xFu && haveAtomLoop && haveBondLoop) break;
    if (!skipToStarOrSemi(text, pos, "_chem_comp", /*wantLoop=*/true, /*wantSave=*/true)) break;
    const size_t lineStart = pos;
    const std::string_view raw = nextRawLine(text, pos);
    if ((lineStart == 0 || data[lineStart - 1] == '\n') && !raw.empty() && raw.front() == ';') {
      if (!skipTextFieldChecked(text, pos)) return false;
      continue;
    }
    const std::string_view trimmed = trimView(raw);
    if (trimmed.empty() || trimmed[0] == '#') continue;
    if ((trimmed[0] == 's' || trimmed[0] == 'S') && trimmed.size() > 5 && ciStartsWith(trimmed, "save_"))
      return false;
    if ((trimmed[0] == 'l' || trimmed[0] == 'L') && isLoopKeyword(trimmed)) {
      tags.clear();
      size_t loopPos = pos;
      loopColumnsTrimmed(text, trimmed, loopPos, tags);
      if (tags.empty()) { pos = loopPos; continue; }
      const std::string_view firstTag = tags.front();
      if (!haveAtomLoop && hasPfx(firstTag, kAtomPfx)) {
        atomLoop.columns.reserve(tags.size());
        for (auto tag : tags) {
          if (!hasPfx(tag, kAtomPfx)) return false;
          atomLoop.columns.push_back(tag.substr(kAtomPfx.size() + 1));
        }
        pos = loopPos;
        if (!scanLoopBodyFast(text, pos, atomLoop)) return false;
        haveAtomLoop = true;
        continue;
      }
      if (!haveBondLoop && hasPfx(firstTag, kBondPfx)) {
        bondLoop.columns.reserve(tags.size());
        for (auto tag : tags) {
          if (!hasPfx(tag, kBondPfx)) return false;
          bondLoop.columns.push_back(tag.substr(kBondPfx.size() + 1));
        }
        pos = loopPos;
        if (!scanLoopBodyFast(text, pos, bondLoop)) return false;
        haveBondLoop = true;
        continue;
      }
      if (rewindEmptyLoopTrailingScalar(text, tags, pos)) continue;
      for (auto tag : tags) {
        if (ciStartsWith(tag, kMetaPfx)) return false;
      }
      pos = loopPos;
      continue;
    }
    if (trimmed[0] != '_') return false;
    size_t kEnd = 0;
    while (kEnd < trimmed.size() && !ccdIsSpace((unsigned char)trimmed[kEnd])) ++kEnd;
    const std::string_view tag = trimmed.substr(0, kEnd);
    if ((!haveAtomLoop && hasPfx(tag, kAtomPfx)) || (!haveBondLoop && hasPfx(tag, kBondPfx))) return false;
    size_t vStart = kEnd;
    while (vStart < trimmed.size() && ccdIsSpace((unsigned char)trimmed[vStart])) ++vStart;
    const bool hasInlineVal = vStart < trimmed.size() && trimmed[vStart] != '#';
    if (hasInlineVal) {
      const LineToken valTok = nextLineToken(trimmed, vStart);
      if (!valTok.valid || (!valTok.quoted && isLoopEnd(valTok.value)) ||
          nextLineToken(trimmed, valTok.end).valid)
        return false;
      if (tag.size() > kMetaPfx.size() && ciStartsWith(tag, kMetaPfx)) {
        const std::string_view suf = tag.substr(kMetaPfx.size());
        int which = 0;
        if (!(metaMask & 1u) && ciEq(suf, "id")) which = 1;
        else if (!(metaMask & 2u) && ciEq(suf, "mon_nstd_parent_comp_id")) which = 2;
        else if (!(metaMask & 4u) && ciEq(suf, "type")) which = 3;
        else if (!(metaMask & 8u) && ciEq(suf, "one_letter_code")) which = 4;
        if (which) assignField(which, std::string(valTok.value));
      }
      continue;
    }
    if (tag.size() <= kMetaPfx.size() || !ciStartsWith(tag, kMetaPfx)) continue;
    const std::string_view suf = tag.substr(kMetaPfx.size());
    int which = 0;
    if (!(metaMask & 1u) && ciEq(suf, "id")) which = 1;
    else if (!(metaMask & 2u) && ciEq(suf, "mon_nstd_parent_comp_id")) which = 2;
    else if (!(metaMask & 4u) && ciEq(suf, "type")) which = 3;
    else if (!(metaMask & 8u) && ciEq(suf, "one_letter_code")) which = 4;
    if (!which) continue;
    while (pos <= n) {
      const size_t saved = pos;
      const auto next = nextRawLine(text, pos);
      if (!next.empty() && next.front() == ';') {
        const auto tf = readTextField(text, next, pos);
        if (!tf.closed) return false;
        if (tf.validAfterClose && !tf.afterClose.empty() && tf.afterClose[0] != '#')
          pos = tf.afterClosePos;
        assignField(which, trimWs(tf.value));
        break;
      }
      const LineToken nextTok = nextLineToken(next, 0);
      if (!nextTok.valid) continue;
      if (!nextTok.quoted && isLoopEnd(nextTok.value)) {
        pos = saved;
        break;
      }
      if (nextLineToken(next, nextTok.end).valid) return false;
      assignField(which, std::string(nextTok.value));
      break;
    }
  }
  return true;
}

}  // namespace ccd_detail

enum class CcdCoordinates { CentredRounded, RawIdeal };
LF_PART_FN(7) Component parseCcdComponentView(std::string_view text, bool annotated = false,
                                       CcdCoordinates coordinates = CcdCoordinates::CentredRounded)
#if LF_PART_HAS(7)
{
  ChemCompMeta meta;
  CifLoopView atomLoop;
  CifLoopView bondLoop;
  bool haveAtomLoop = false;
  bool haveBondLoop = false;
  if (ccd_detail::scanCcdComponentFast(text, meta, atomLoop, bondLoop)) {
    haveAtomLoop = true;
    haveBondLoop = true;
    if (annotated) rejectDeclaredCcdMetalBondsWithId(bondLoop, meta.code);
  } else {
    meta = scanChemCompMeta(text);
    atomLoop = CifLoopView{};
    bondLoop = CifLoopView{};
    if (annotated) {
      bondLoop = loopViewOf(text, "_chem_comp_bond");
      haveBondLoop = true;
      rejectDeclaredCcdMetalBondsWithId(bondLoop, meta.code);
    }
  }
  Component c;
  c.code = std::move(meta.code);
  if (c.code.empty() || c.code == "?" || c.code == ".") throw std::runtime_error("this mmCIF has no _chem_comp.id");
  if (!haveAtomLoop) atomLoop = loopViewOf(text, "_chem_comp_atom");
  const size_t nAtomRows = atomLoop.numRows();
  int cAtomId = -1, cTypeSym = -1, cCharge = -1, cLeaving = -1, cStereo = -1;
  int cIdeal[3] = {-1, -1, -1};
  int cModel[3] = {-1, -1, -1};
  for (size_t i = 0; i < atomLoop.columns.size(); ++i) {
    const std::string_view col = atomLoop.columns[i];
    switch (col.size()) {
      case 6:
        if (cCharge < 0 && ccd_detail::ciEq(col, "charge")) cCharge = (int)i;
        break;
      case 7:
        if (cAtomId < 0 && ccd_detail::ciEq(col, "atom_id")) cAtomId = (int)i;
        break;
      case 11:
        if (cTypeSym < 0 && ccd_detail::ciEq(col, "type_symbol")) cTypeSym = (int)i;
        break;
      case 13:
        if (cModel[0] < 0 && ccd_detail::ciEq(col, "model_Cartn_x")) cModel[0] = (int)i;
        else if (cModel[1] < 0 && ccd_detail::ciEq(col, "model_Cartn_y")) cModel[1] = (int)i;
        else if (cModel[2] < 0 && ccd_detail::ciEq(col, "model_Cartn_z")) cModel[2] = (int)i;
        break;
      case 18:
        if (cStereo < 0 && ccd_detail::ciEq(col, "pdbx_stereo_config")) cStereo = (int)i;
        break;
      case 22:
        if (cLeaving < 0 && ccd_detail::ciEq(col, "pdbx_leaving_atom_flag")) cLeaving = (int)i;
        break;
      case 24:
        if (cIdeal[0] < 0 && ccd_detail::ciEq(col, "pdbx_model_Cartn_x_ideal")) cIdeal[0] = (int)i;
        else if (cIdeal[1] < 0 && ccd_detail::ciEq(col, "pdbx_model_Cartn_y_ideal")) cIdeal[1] = (int)i;
        else if (cIdeal[2] < 0 && ccd_detail::ciEq(col, "pdbx_model_Cartn_z_ideal")) cIdeal[2] = (int)i;
        break;
      default:
        break;
    }
  }
  auto isHydrogenSym = [](std::string_view sym) noexcept {
    return sym.size() == 1 && (sym[0] == 'H' || sym[0] == 'h' || sym[0] == 'D' || sym[0] == 'd');
  };
  const bool hasIdealCols = cIdeal[0] >= 0 && cIdeal[1] >= 0 && cIdeal[2] >= 0;
  const bool hasModelCols = cModel[0] >= 0 && cModel[1] >= 0 && cModel[2] >= 0;
  const size_t nAtomCols = atomLoop.columns.size();
  const std::string_view* const atomCells = atomLoop.cells.data();

  size_t stackHeavy[256];
  std::vector<size_t> heapHeavy;
  size_t* heavyIdx = stackHeavy;
  size_t nHeavy = 0;
  if (nAtomRows > 256) {
    heapHeavy.resize(nAtomRows);
    heavyIdx = heapHeavy.data();
  }
  if (cTypeSym < 0) {
    for (size_t r = 0; r < nAtomRows; ++r) heavyIdx[nHeavy++] = r;
  } else {
    const size_t symOff = (size_t)cTypeSym;
    for (size_t r = 0; r < nAtomRows; ++r) {
      if (!isHydrogenSym(atomCells[r * nAtomCols + symOff])) heavyIdx[nHeavy++] = r;
    }
  }
  if (nHeavy == 0) throw std::runtime_error(c.code + " has no heavy atoms");
  const bool monatomic = nHeavy == 1;

  // Single-pass coordinate parse: if every row passes Python's float() on ideal (or model),
  // reuse the same parsed doubles for both heavy-atom coordinates and graph.conformer.
  bool ideal = hasIdealCols;
  bool conformerReady = false;
  std::vector<std::array<double, 3>> allCoords;
  std::vector<std::array<double, 3>> heavyCoords;
  auto tryAllRowsStrict = [&](const int cols[3]) -> bool {
    allCoords.resize(nAtomRows);
    const size_t c0 = (size_t)cols[0], c1 = (size_t)cols[1], c2 = (size_t)cols[2];
    for (size_t r = 0; r < nAtomRows; ++r) {
      const std::string_view* row = atomCells + r * nAtomCols;
      if (!ccdPythonFloat(row[c0], allCoords[r][0]) ||
          !ccdPythonFloat(row[c1], allCoords[r][1]) ||
          !ccdPythonFloat(row[c2], allCoords[r][2])) {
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
      heavyCoords.resize(nHeavy, {NAN, NAN, NAN});
      for (size_t h = 0; h < nHeavy; ++h) {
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
        heavyCoords.resize(nHeavy, {NAN, NAN, NAN});
        for (size_t h = 0; h < nHeavy; ++h) {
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
      for (size_t h = 0; h < nHeavy; ++h) {
        const auto& p = allCoords[heavyIdx[h]];
        centre[0] += p[0]; centre[1] += p[1]; centre[2] += p[2];
      }
    } else {
      for (size_t h = 0; h < nHeavy; ++h) {
        const auto& p = heavyCoords[h];
        centre[0] += p[0]; centre[1] += p[1]; centre[2] += p[2];
      }
    }
    centre[0] /= (double)nHeavy;
    centre[1] /= (double)nHeavy;
    centre[2] /= (double)nHeavy;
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
  while (mapCap < nHeavy * 2) mapCap <<= 1;
  const size_t mapMask = mapCap - 1;
  NameSlot stackMap[512];
  std::vector<NameSlot> heapMap;
  NameSlot* byNameData = stackMap;
  if (mapCap > 512) {
    heapMap.assign(mapCap, NameSlot{});
    byNameData = heapMap.data();
  } else {
    for (size_t k = 0; k < mapCap; ++k) byNameData[k].val = -1;
  }
  auto hashName = [](std::string_view sv) noexcept -> uint32_t {
    uint32_t h = 2166136261u;
    for (unsigned char ch : sv) { h ^= ch; h *= 16777619u; }
    return h;
  };
  auto parseAtomCharge = [&](std::string_view qv) -> double {
    const size_t qn = qv.size();
    if (qn == 1) {
      const char ch = qv[0];
      if (ccdIsDigit((unsigned char)ch)) return (double)(ch - '0');
      if (ch == '?' || ch == '.') return 0.0;
    } else if (qn == 2 && (qv[0] == '+' || qv[0] == '-') && ccdIsDigit((unsigned char)qv[1])) {
      const int d = qv[1] - '0';
      return d == 0 ? 0.0 : (qv[0] == '-' ? -(double)d : (double)d);
    }
    const double q = parseFloatView(qv);
    const double out = (std::isnan(q) || q == 0) ? 0 : q;
    if (std::fabs(out) > 100) throw std::runtime_error(c.code + ": no formal charge: " + std::string(qv));
    return out;
  };

  c.atoms.reserve(nHeavy);
  for (size_t h = 0; h < nHeavy; ++h) {
    const std::string_view* row = atomCells + heavyIdx[h] * nAtomCols;
    CompAtom& a = c.atoms.emplace_back();
    const std::string_view nameView = cAtomId >= 0 ? row[cAtomId] : std::string_view();
    a.name.assign(nameView.data(), nameView.size());
    size_t slot = hashName(nameView) & mapMask;
    while (byNameData[slot].val != -1 && byNameData[slot].key != nameView) slot = (slot + 1) & mapMask;
    byNameData[slot].key = nameView;
    byNameData[slot].val = (int)h;
    const std::string_view symView = cTypeSym >= 0 ? row[cTypeSym] : std::string_view();
    a.element = elementNumberView(symView);
    if (annotated && !a.element && !(symView.size() == 1 && (symView[0] == 'X' || symView[0] == 'x')))
      throw std::runtime_error(c.code + ": no atomic number for element " + std::string(symView));
    a.charge = cCharge >= 0 ? parseAtomCharge(row[cCharge]) : 0.0;
    const std::string_view lv = cLeaving >= 0 ? row[cLeaving] : std::string_view();
    a.leaving = lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y');
    const std::string_view st = cStereo >= 0 ? row[cStereo] : std::string_view();
    a.stereo = st.size() == 1 && (st[0] == 'R' || st[0] == 'r' || st[0] == 'S' || st[0] == 's');
    a.x = coordinate(h, 0); a.y = coordinate(h, 1); a.z = coordinate(h, 2);
  }
  if (c.atoms.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  if (!haveBondLoop) bondLoop = loopViewOf(text, "_chem_comp_bond");
  const size_t nBondRows = bondLoop.numRows();
  const size_t nBondCols = bondLoop.columns.size();
  const std::string_view* const bondCells = bondLoop.cells.data();
  int bAtom1 = -1, bAtom2 = -1, bArom = -1, bOrder = -1, bStereo = -1;
  for (size_t i = 0; i < nBondCols; ++i) {
    const std::string_view col = bondLoop.columns[i];
    switch (col.size()) {
      case 9:
        if (bAtom1 < 0 && ccd_detail::ciEq(col, "atom_id_1")) bAtom1 = (int)i;
        else if (bAtom2 < 0 && ccd_detail::ciEq(col, "atom_id_2")) bAtom2 = (int)i;
        break;
      case 11:
        if (bOrder < 0 && ccd_detail::ciEq(col, "value_order")) bOrder = (int)i;
        break;
      case 18:
        if (bArom < 0 && ccd_detail::ciEq(col, "pdbx_aromatic_flag")) bArom = (int)i;
        else if (bStereo < 0 && ccd_detail::ciEq(col, "pdbx_stereo_config")) bStereo = (int)i;
        break;
      default:
        break;
    }
  }
  auto lookupAtom = [&](std::string_view key) noexcept -> int {
    size_t slot = hashName(key) & mapMask;
    while (byNameData[slot].val != -1) {
      if (byNameData[slot].key == key) return byNameData[slot].val;
      slot = (slot + 1) & mapMask;
    }
    return -1;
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
    const std::string_view sv = bStereo >= 0 ? row[bStereo] : std::string_view();
    const char stereo = bStereo < 0 || sv.empty() || sv == "?" || sv == "." ? (char)0
                      : sv.size() == 1 && (sv[0] == 'E' || sv[0] == 'e') ? 'E'
                      : sv.size() == 1 && (sv[0] == 'Z' || sv[0] == 'z') ? 'Z' : 'N';
    auto& gb = c.graph.bonds.emplace_back();
    gb[0].assign(a1.data(), a1.size());
    gb[1].assign(a2.data(), a2.size());
    int ordInt = 1;
    if (ov.size() == 4) {
      char u[4] = {ccdToUpper((unsigned char)ov[0]), ccdToUpper((unsigned char)ov[1]),
                   ccdToUpper((unsigned char)ov[2]), ccdToUpper((unsigned char)ov[3])};
      gb[2].assign(u, 4);
      if (bOrder >= 0) {
        if (std::memcmp(u, "DOUB", 4) == 0) ordInt = 2;
        else if (std::memcmp(u, "TRIP", 4) == 0) ordInt = 3;
        else if (std::memcmp(u, "QUAD", 4) == 0) ordInt = 4;
      }
    } else {
      gb[2] = upperView(ov);
    }
    if (bAtom1 >= 0 && bAtom2 >= 0) {
      const int f = lookupAtom(a1), t = lookupAtom(a2);
      if (f >= 0 && t >= 0) c.bonds.push_back({f, t, aromatic ? 4 : ordInt, stereo});
    }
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
#else
;
#endif
inline Component parseCcdComponent(const std::string& text, bool annotated = false,
                                   CcdCoordinates coordinates = CcdCoordinates::CentredRounded) {
  return parseCcdComponentView(text, annotated, coordinates);
}

// several bonded components as ONE ligand chain (a glycan), one residue each
inline Component ligandChain(const std::vector<Component>& components) {
  if (components.size() == 1) {
    const auto& comp = components[0];
    const size_t nAtoms = comp.atoms.size();
    for (const auto& b : comp.bonds) {
      if (b.from < 0 || (size_t)b.from >= nAtoms || b.to < 0 || (size_t)b.to >= nAtoms) {
        throw std::out_of_range("ligandChain: bond atom index out of range");
      }
    }
    return comp;
  }
  Component out;
  size_t totalAtoms = 0, totalBonds = 0, totalCodeLen = 0;
  for (const auto& comp : components) {
    if (comp.atoms.size() > (size_t)INT_MAX - totalAtoms) {
      throw std::out_of_range("ligandChain: total atom count exceeds INT_MAX");
    }
    totalAtoms += comp.atoms.size();
    totalBonds += comp.bonds.size();
    totalCodeLen += comp.code.size() + 1;
  }
  out.residues.reserve(components.size());
  out.atoms.reserve(totalAtoms);
  out.bonds.reserve(totalBonds);
  out.code.reserve(totalCodeLen);
  for (const auto& comp : components) {
    const int from = (int)out.atoms.size();
    const size_t nAtoms = comp.atoms.size();
    out.residues.push_back({comp.code, from, (int)nAtoms, comp.glycan, comp.graph, comp.type, comp.oneLetter, comp.fromUser});
    out.atoms.insert(out.atoms.end(), comp.atoms.begin(), comp.atoms.end());
    for (const auto& b : comp.bonds) {
      if (b.from < 0 || (size_t)b.from >= nAtoms || b.to < 0 || (size_t)b.to >= nAtoms) {
        throw std::out_of_range("ligandChain: bond atom index out of range");
      }
      out.bonds.push_back({b.from + from, b.to + from, b.order, b.stereo});
    }
    if (!out.code.empty()) out.code.push_back('-');
    out.code.append(comp.code);
    out.fromUser |= comp.fromUser;
  }
  return out;
}

// a modified residue's parent as its chain's letter, or 0
inline char parentLetter(const std::string& parent, const std::string& kind) {
  if (parent.empty()) return 0;
  if (kind == "protein") {
    if (parent.size() != 3) return 0;
    const uint32_t k = ((uint32_t)(unsigned char)parent[0] << 16) |
                       ((uint32_t)(unsigned char)parent[1] << 8) |
                       (uint32_t)(unsigned char)parent[2];
    switch (k) {
      case (uint32_t('A') << 16) | (uint32_t('L') << 8) | 'A': return 'A';
      case (uint32_t('A') << 16) | (uint32_t('R') << 8) | 'G': return 'R';
      case (uint32_t('A') << 16) | (uint32_t('S') << 8) | 'N': return 'N';
      case (uint32_t('A') << 16) | (uint32_t('S') << 8) | 'P': return 'D';
      case (uint32_t('C') << 16) | (uint32_t('Y') << 8) | 'S': return 'C';
      case (uint32_t('G') << 16) | (uint32_t('L') << 8) | 'N': return 'Q';
      case (uint32_t('G') << 16) | (uint32_t('L') << 8) | 'U': return 'E';
      case (uint32_t('G') << 16) | (uint32_t('L') << 8) | 'Y': return 'G';
      case (uint32_t('H') << 16) | (uint32_t('I') << 8) | 'S': return 'H';
      case (uint32_t('I') << 16) | (uint32_t('L') << 8) | 'E': return 'I';
      case (uint32_t('L') << 16) | (uint32_t('E') << 8) | 'U': return 'L';
      case (uint32_t('L') << 16) | (uint32_t('Y') << 8) | 'S': return 'K';
      case (uint32_t('M') << 16) | (uint32_t('E') << 8) | 'T': return 'M';
      case (uint32_t('P') << 16) | (uint32_t('H') << 8) | 'E': return 'F';
      case (uint32_t('P') << 16) | (uint32_t('R') << 8) | 'O': return 'P';
      case (uint32_t('S') << 16) | (uint32_t('E') << 8) | 'R': return 'S';
      case (uint32_t('T') << 16) | (uint32_t('H') << 8) | 'R': return 'T';
      case (uint32_t('T') << 16) | (uint32_t('R') << 8) | 'P': return 'W';
      case (uint32_t('T') << 16) | (uint32_t('Y') << 8) | 'R': return 'Y';
      case (uint32_t('V') << 16) | (uint32_t('A') << 8) | 'L': return 'V';
      default: return 0;
    }
  }
  if (kind == "dna") {
    if (parent.size() == 2 && parent[0] == 'D') {
      const char c = parent[1];
      if (c == 'A' || c == 'C' || c == 'G' || c == 'T') return c;
    }
    return 0;
  }
  return parent.size() == 1 && (parent[0] == 'A' || parent[0] == 'C' || parent[0] == 'G' || parent[0] == 'U') ? parent[0] : 0;
}

// a component as a residue of a chain: its leaving atoms gone but the terminal one at the chain's end
inline Component polymerResidue(const Component& comp, bool isTerminal, const std::string& terminalAtom) {
  Component out;
  out.code = comp.code;
  out.parent = comp.parent;
  out.type = comp.type;
  out.oneLetter = comp.oneLetter;
  out.graph = comp.graph; out.standard = comp.standard;
  const size_t nAtoms = comp.atoms.size();
  int stackRen[256];
  std::vector<int> heapRen;
  int* renumbered = stackRen;
  if (nAtoms > 256) {
    heapRen.assign(nAtoms, -1);
    renumbered = heapRen.data();
  } else {
    for (size_t i = 0; i < nAtoms; ++i) renumbered[i] = -1;
  }
  out.atoms.reserve(nAtoms);
  int next = 0;
  for (size_t i = 0; i < nAtoms; ++i) {
    const CompAtom& src = comp.atoms[i];
    if (src.leaving && (!isTerminal || src.name != terminalAtom)) continue;
    renumbered[i] = next++;
    out.atoms.push_back(src);
    out.atoms.back().componentSlot = (int)i;
  }
  out.bonds.reserve(comp.bonds.size());
  for (const auto& b : comp.bonds) {
    if (b.from < 0 || (size_t)b.from >= nAtoms || b.to < 0 || (size_t)b.to >= nAtoms) {
      throw std::out_of_range("polymerResidue: bond atom index out of range");
    }
    if (renumbered[b.from] >= 0 && renumbered[b.to] >= 0) {
      out.bonds.push_back({renumbered[b.from], renumbered[b.to], b.order, b.stereo});
    }
  }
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
// - plain or zstd-compressed (zstd.h)
inline std::string readAlignment(const std::string& path) {
  std::string s = readFile(path);
  if (zstd::isCompressed(s)) s = zstd::decompress(s, path.c_str());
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
#elif defined(_WIN32)
    id.mtimeSec = (int64_t)st.st_mtime;
    id.mtimeNsec = 0;
    id.ctimeSec = (int64_t)st.st_ctime;
    id.ctimeNsec = 0;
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

#if LF_CCD_AVX2
inline bool ccdHasAvx2() noexcept { return hasAvx2(); }
#else
static constexpr bool ccdHasAvx2() noexcept { return false; }
#endif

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
#ifndef _WIN32
    if (mapped && data && size) ::munmap((void*)data, size);
#endif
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
#ifndef _WIN32
    if (mapped && data && size) ::munmap((void*)data, size);
#endif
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

#ifdef _WIN32
  const std::string key = path;
  int fd = ::open(key.c_str(), O_RDONLY | O_BINARY);
#else
  char resolved[PATH_MAX];
  const std::string key = ::realpath(path.c_str(), resolved) ? std::string(resolved) : path;
  // A FIFO without a writer must not block every reader behind the index lock.
  int fd = ::open(key.c_str(), O_RDONLY | O_NONBLOCK);
#endif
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
#ifdef _WIN32
    ::close(fd);
    f.inflated = readFile(key);
    f.data = f.inflated.data();
    f.size = f.inflated.size();
    f.mapped = false;
#else
    f.size = (size_t)st.st_size;
    void* m = f.size ? ::mmap(nullptr, f.size, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (m == MAP_FAILED) throw std::runtime_error("cannot map the CCD " + path);
    f.data = (const char*)m;
    f.mapped = f.size != 0;
#endif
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
