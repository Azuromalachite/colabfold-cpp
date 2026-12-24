// A chemical component from the CCD, as shared/af3/featurise/ccd-component.js reads one: its heavy atoms with
// ideal coordinates, its bonds, its parent - and the two reshapings the featuriser makes of one (a residue's
// leaving atoms dropped, several bonded components as one ligand chain). Fetched from the RCSB, as the page
// fetches it, into a cache (--ccd-dir=<dir>, default ~/.cache/localfold/ccd) - or, given a local CCD file
// (--ccd=<components.cif[.gz]>, wwPDB's whole dictionary; `fetch-weights ccd` downloads it), read from that alone.
#pragma once
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <array>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#include "jsnum.h"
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
struct CompPart { std::string code; int from, count; bool glycan = false; CompGraph graph; std::string type, oneLetter; };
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
struct CifLoop { std::vector<std::string> columns; std::vector<std::vector<std::string>> rows; };
struct CifLoopView {
  std::vector<std::string_view> columns;
  std::vector<std::string_view> cells;   // flat row-major: row r, col c -> cells[r * ncols + c]
  std::vector<std::string> singleStorage; // owns joined single-row values (if any)
  size_t numRows() const { return columns.empty() ? 0 : cells.size() / columns.size(); }
  std::string_view cell(size_t r, size_t c) const { return cells[r * columns.size() + c]; }
  int col(std::string_view name) const {
    for (size_t i = 0; i < columns.size(); ++i) if (columns[i] == name) return (int)i;
    return -1;
  }
};
inline CifLoopView loopViewOf(const std::string& text, std::string_view prefix) {
  CifLoopView loop;
  std::vector<std::pair<std::string_view, size_t>> single;
  size_t curRowFields = 0;
  bool inHeader = false, inBody = false;
  const char* const data = text.data();
  const size_t n = text.size();
  const size_t plen = prefix.size();
  for (size_t start = 0; start <= n;) {
    const void* nl = start < n ? std::memchr(data + start, '\n', n - start) : nullptr;
    size_t end = nl ? (size_t)((const char*)nl - data) : n;
    const size_t nextStart = nl ? end + 1 : n + 1;
    if (end > start && data[end - 1] == '\r') --end;
    size_t a = start, b = end;
    while (a < b && std::isspace((unsigned char)data[a])) ++a;
    while (b > a && std::isspace((unsigned char)data[b - 1])) --b;
    std::string_view trimmed(data + a, b - a);
    start = nextStart;

    if (trimmed.size() > plen && trimmed[plen] == '.' && trimmed.compare(0, plen, prefix) == 0) {
      if (inBody) break;
      std::string_view rest = trimmed.substr(plen + 1);
      size_t colEnd = 0;
      while (colEnd < rest.size() && !std::isspace((unsigned char)rest[colEnd])) ++colEnd;
      std::string_view colName = rest.substr(0, colEnd);
      loop.columns.push_back(colName);
      size_t p = colEnd;
      while (p < rest.size() && std::isspace((unsigned char)rest[p])) ++p;
      if (p < rest.size() && rest[p] != '#') {
        std::string joined;
        while (p < rest.size()) {
          size_t wStart = p;
          while (p < rest.size() && !std::isspace((unsigned char)rest[p])) ++p;
          if (!joined.empty()) joined += ' ';
          joined.append(rest.data() + wStart, p - wStart);
          while (p < rest.size() && std::isspace((unsigned char)rest[p])) ++p;
        }
        single.emplace_back(colName, loop.singleStorage.size());
        loop.singleStorage.push_back(stripQuotes(std::move(joined)));
      }
      inHeader = true;
      continue;
    }
    if (!inHeader || trimmed.empty() || trimmed[0] == '#') continue;   // (a blank line or a comment does not end a loop)
    char kw[5];
    const size_t kwLen = std::min<size_t>(5, trimmed.size());
    for (size_t k = 0; k < kwLen; ++k) kw[k] = (char)std::toupper((unsigned char)trimmed[k]);
    if (kwLen == 5 && std::memcmp(kw, "LOOP_", 5) == 0) {
      if (inBody) break;
      continue;
    }
    if (trimmed[0] == '_' || (kwLen == 5 && std::memcmp(kw, "DATA_", 5) == 0)) break;
    if (!single.empty()) continue;
    size_t i = 0;
    while (i < trimmed.size()) {
      char c = trimmed[i];
      if (c == '\'' || c == '"') {
        size_t close = trimmed.find(c, i + 1);
        while (close != std::string_view::npos && close + 1 < trimmed.size() &&
               !std::isspace((unsigned char)trimmed[close + 1]))
          close = trimmed.find(c, close + 1);
        if (close != std::string_view::npos) {
          loop.cells.push_back(stripQuotesView(trimmed.substr(i, close - i + 1)));
          ++curRowFields;
          i = close + 1;
          continue;
        }
      }
      if (std::isspace((unsigned char)c)) { ++i; continue; }
      size_t j = i;
      while (j < trimmed.size() && !std::isspace((unsigned char)trimmed[j])) ++j;
      if (trimmed[i] == '#') break;
      loop.cells.push_back(stripQuotesView(trimmed.substr(i, j - i)));
      ++curRowFields;
      i = j;
    }
    inBody = true;
    const size_t ncols = loop.columns.size();
    if (curRowFields > ncols) break;
    if (curRowFields == ncols) curRowFields = 0;
  }
  if (curRowFields != 0)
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
// text.match(/<key>\s+(\S+)/)?.[1]?.replace(/['"]/g, ""); "" when absent
inline std::string cifValue(const std::string& text, const std::string& key) {
  size_t at = 0;
  while ((at = text.find(key, at)) != std::string::npos) {
    size_t i = at + key.size();
    size_t ws = i;
    while (i < text.size() && std::isspace((unsigned char)text[i])) ++i;
    if (i > ws && i < text.size()) {
      size_t j = i;
      while (j < text.size() && !std::isspace((unsigned char)text[j])) ++j;
      std::string v;
      for (char c : text.substr(i, j - i)) if (c != '\'' && c != '"') v += c;
      return v;
    }
    at += 1;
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
  size_t i = 0;
  while (i < text.size() && std::isspace((unsigned char)text[i])) ++i;
  size_t start = i;
  if (i < text.size() && (text[i] == '+' || text[i] == '-')) ++i;
  if (text.size() - i >= 8 && text.compare(i, 8, "Infinity") == 0) return text[start] == '-' ? -INFINITY : INFINITY;
  size_t digitsStart = i;
  while (i < text.size() && std::isdigit((unsigned char)text[i])) ++i;
  bool any = i > digitsStart;
  if (i < text.size() && text[i] == '.') {
    ++i;
    size_t f = i;
    while (i < text.size() && std::isdigit((unsigned char)text[i])) ++i;
    any = any || i > f;
  }
  if (!any) return NAN;
  if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
    size_t save = i++;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) ++i;
    size_t ed = i;
    while (i < text.size() && std::isdigit((unsigned char)text[i])) ++i;
    if (i == ed) i = save;
  }
  const size_t len = i - start;
  char buf[64];
  if (len < sizeof(buf)) {
    std::memcpy(buf, text.data() + start, len);
    buf[len] = '\0';
    return std::strtod(buf, nullptr);
  }
  std::string tmp(text.data() + start, len);
  return std::strtod(tmp.c_str(), nullptr);
}
inline std::string upperView(std::string_view sv) {
  std::string out(sv);
  for (auto& c : out) c = (char)std::toupper((unsigned char)c);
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
  auto up = [](char c) { return (char)std::toupper((unsigned char)c); };
  if (sym.size() == 1) {
    char c0 = up(sym[0]);
    if (c0 >= 'A' && c0 <= 'Z') return table[c0 - 'A'][0];
  } else if (sym.size() == 2) {
    char c0 = up(sym[0]), c1 = up(sym[1]);
    if (c0 >= 'A' && c0 <= 'Z' && c1 >= 'A' && c1 <= 'Z') return table[c0 - 'A'][c1 - 'A' + 1];
  }
  return elementNumber(upperView(sym));
}
inline void rejectDeclaredCcdMetalBonds(const CifLoopView& metalBonds, const std::string& text) {
  const int iCoord = metalBonds.col("pdbx_metal_coordination_flag");
  const int iPi = metalBonds.col("pdbx_metal_pi_flag");
  if (iCoord < 0 && iPi < 0) return;
  const std::string compId = cifValue(text, "_chem_comp.id");
  const size_t nrows = metalBonds.numRows();
  for (size_t r = 0; r < nrows; ++r) {
    rejectDeclaredCcdMetalBond(iCoord >= 0 ? upperView(metalBonds.cell(r, (size_t)iCoord)) : std::string(),
                               iPi >= 0 ? upperView(metalBonds.cell(r, (size_t)iPi)) : std::string(),
                               compId);
  }
}
inline void rejectDeclaredCcdMetalBonds(const std::string& text) {
  rejectDeclaredCcdMetalBonds(loopViewOf(text, "_chem_comp_bond"), text);
}

enum class CcdCoordinates { CentredRounded, RawIdeal };
inline Component parseCcdComponent(const std::string& text, bool annotated = false,
                                   CcdCoordinates coordinates = CcdCoordinates::CentredRounded) {
  CifLoopView bondLoop;
  bool haveBondLoop = false;
  if (annotated) {
    bondLoop = loopViewOf(text, "_chem_comp_bond");
    haveBondLoop = true;
    rejectDeclaredCcdMetalBonds(bondLoop, text);
  }
  Component c;
  c.code = cifValue(text, "_chem_comp.id");
  if (c.code.empty()) throw std::runtime_error("this mmCIF has no _chem_comp.id");
  CifLoopView atomLoop = loopViewOf(text, "_chem_comp_atom");
  const size_t nAtomRows = atomLoop.numRows();
  const int cAtomId = atomLoop.col("atom_id"), cTypeSym = atomLoop.col("type_symbol"), cCharge = atomLoop.col("charge"),
            cLeaving = atomLoop.col("pdbx_leaving_atom_flag"), cStereo = atomLoop.col("pdbx_stereo_config");
  const int cIdeal[3] = {atomLoop.col("pdbx_model_Cartn_x_ideal"), atomLoop.col("pdbx_model_Cartn_y_ideal"), atomLoop.col("pdbx_model_Cartn_z_ideal")};
  const int cModel[3] = {atomLoop.col("model_Cartn_x"), atomLoop.col("model_Cartn_y"), atomLoop.col("model_Cartn_z")};
  auto isHydrogenSym = [](std::string_view sym) {
    return sym.size() == 1 && (sym[0] == 'H' || sym[0] == 'h' || sym[0] == 'D' || sym[0] == 'd');
  };
  std::vector<size_t> heavyIdx;
  heavyIdx.reserve(nAtomRows);
  for (size_t r = 0; r < nAtomRows; ++r)
    if (cTypeSym < 0 || !isHydrogenSym(atomLoop.cell(r, (size_t)cTypeSym))) heavyIdx.push_back(r);
  const bool monatomic = heavyIdx.size() == 1;
  bool ideal = cIdeal[0] >= 0 && cIdeal[1] >= 0 && cIdeal[2] >= 0;
  std::vector<std::array<double, 3>> heavyCoords(heavyIdx.size(), {NAN, NAN, NAN});
  if (ideal) {
    for (size_t h = 0; h < heavyIdx.size(); ++h) {
      const size_t r = heavyIdx[h];
      for (int a = 0; a < 3; ++a) {
        double v = parseFloatView(atomLoop.cell(r, (size_t)cIdeal[a]));
        heavyCoords[h][a] = v;
        if (!std::isfinite(v)) ideal = false;
      }
    }
  }
  if (!ideal) {
    for (size_t h = 0; h < heavyIdx.size(); ++h) {
      const size_t r = heavyIdx[h];
      for (int a = 0; a < 3; ++a) heavyCoords[h][a] = cModel[a] >= 0 ? parseFloatView(atomLoop.cell(r, (size_t)cModel[a])) : NAN;
    }
  }
  double centre[3] = {0, 0, 0};
  if (!monatomic) {   // (the ideal coordinates too: some lie far from the origin, rifaximin's by 147 A)
    for (int a = 0; a < 3; ++a) {
      double sum = 0;
      for (size_t h = 0; h < heavyIdx.size(); ++h) sum += heavyCoords[h][a];
      centre[a] = sum / (double)heavyIdx.size();
    }
  }
  auto coordinate = [&](size_t h, int axis) {
    const char* axes[3] = {"x", "y", "z"};
    const double parsed = heavyCoords[h][axis];
    if (monatomic) return 0.0;
    const double centred = parsed - centre[axis];      // (each has to fit the float32 it is written as)
    const bool fits = std::isfinite(parsed) && std::fabs(parsed) <= (double)FLT_MAX && std::isfinite(centred) && std::fabs(centred) <= (double)FLT_MAX;
    if (fits) return ideal && coordinates == CcdCoordinates::RawIdeal ? parsed : jsRound(centred * 1000) / 1000;
    throw std::runtime_error(c.code + " has no usable " + axes[axis] + " coordinate");
  };
  std::unordered_map<std::string_view, int> byName;
  byName.reserve(heavyIdx.size() * 2 + 1);
  c.atoms.reserve(heavyIdx.size());
  for (size_t h = 0; h < heavyIdx.size(); ++h) {
    const size_t r = heavyIdx[h];
    CompAtom a;
    const std::string_view nameView = cAtomId >= 0 ? atomLoop.cell(r, (size_t)cAtomId) : std::string_view();
    a.name.assign(nameView.data(), nameView.size());
    byName[nameView] = (int)c.atoms.size();
    const std::string_view symView = cTypeSym >= 0 ? atomLoop.cell(r, (size_t)cTypeSym) : std::string_view();
    a.element = elementNumberView(symView);
    if (annotated && !a.element && !(symView.size() == 1 && (symView[0] == 'X' || symView[0] == 'x')))
      throw std::runtime_error(c.code + ": no atomic number for element " + std::string(symView));
    double q = cCharge >= 0 ? parseFloatView(atomLoop.cell(r, (size_t)cCharge)) : 0.0;
    a.charge = (std::isnan(q) || q == 0) ? 0 : q;      // (one that is no number is 0, as atomworks has it below)
    if (std::fabs(a.charge) > 100) throw std::runtime_error(c.code + ": no formal charge: " + std::string(atomLoop.cell(r, (size_t)cCharge)));
    const std::string_view lv = cLeaving >= 0 ? atomLoop.cell(r, (size_t)cLeaving) : std::string_view();
    a.leaving = lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y');
    const std::string_view st = cStereo >= 0 ? atomLoop.cell(r, (size_t)cStereo) : std::string_view();
    a.stereo = st.size() == 1 && (st[0] == 'R' || st[0] == 'r' || st[0] == 'S' || st[0] == 's');
    a.x = coordinate(h, 0); a.y = coordinate(h, 1); a.z = coordinate(h, 2);
    c.atoms.push_back(std::move(a));
  }
  if (c.atoms.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  if (!haveBondLoop) bondLoop = loopViewOf(text, "_chem_comp_bond");
  const size_t nBondRows = bondLoop.numRows();
  const int bAtom1 = bondLoop.col("atom_id_1"), bAtom2 = bondLoop.col("atom_id_2"),
            bArom = bondLoop.col("pdbx_aromatic_flag"), bOrder = bondLoop.col("value_order");
  auto bondOrderInt = [](std::string_view ord) -> int {
    if (ord.size() == 4) {
      char u[4] = {(char)std::toupper((unsigned char)ord[0]), (char)std::toupper((unsigned char)ord[1]),
                   (char)std::toupper((unsigned char)ord[2]), (char)std::toupper((unsigned char)ord[3])};
      if (std::memcmp(u, "DOUB", 4) == 0) return 2;
      if (std::memcmp(u, "TRIP", 4) == 0) return 3;
      if (std::memcmp(u, "QUAD", 4) == 0) return 4;
    }
    return 1;
  };
  if (bAtom1 >= 0 && bAtom2 >= 0) {
    c.bonds.reserve(nBondRows);
    for (size_t r = 0; r < nBondRows; ++r) {
      auto f = byName.find(bondLoop.cell(r, (size_t)bAtom1)), t = byName.find(bondLoop.cell(r, (size_t)bAtom2));
      if (f == byName.end() || t == byName.end()) continue;
      const std::string_view av = bArom >= 0 ? bondLoop.cell(r, (size_t)bArom) : std::string_view();
      const bool aromatic = av.size() == 1 && (av[0] == 'Y' || av[0] == 'y');
      const int o = bOrder < 0 ? 1 : bondOrderInt(bondLoop.cell(r, (size_t)bOrder));
      c.bonds.push_back({f->second, t->second, aromatic ? 4 : o});
    }
  }
  std::string named = cifValue(text, "_chem_comp.mon_nstd_parent_comp_id");
  if (!named.empty() && named != "?" && named != ".") c.parent = upper(named.substr(0, named.find(',')));
  const std::string type = cifValue(text, "_chem_comp.type");
  if (!type.empty() && type != "?" && type != ".") c.type = upper(type);
  c.graph.fromCcd = true;
  {   // (each atom's coordinates as Python's float() reads them: colabfold-jax _cif_centres, ccd-component.js conformerOf)
    auto pythonFloat = [](std::string_view sv, double& out) -> bool {
      size_t b = 0, e = sv.size();
      while (b < e && (sv[b] == ' ' || sv[b] == '\t')) ++b;
      while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t')) --e;
      if (b == e) return false;
      size_t p = b;
      if (sv[p] == '+' || sv[p] == '-') ++p;
      size_t intDigits = 0, fracDigits = 0;
      while (p < e && (unsigned char)(sv[p] - '0') <= 9) { ++p; ++intDigits; }
      if (p < e && sv[p] == '.') {
        ++p;
        while (p < e && (unsigned char)(sv[p] - '0') <= 9) { ++p; ++fracDigits; }
      }
      if (intDigits == 0 && fracDigits == 0) return false;
      if (p < e && (sv[p] == 'e' || sv[p] == 'E')) {
        ++p;
        if (p < e && (sv[p] == '+' || sv[p] == '-')) ++p;
        size_t expDigits = 0;
        while (p < e && (unsigned char)(sv[p] - '0') <= 9) { ++p; ++expDigits; }
        if (expDigits == 0) return false;
      }
      if (p != e) return false;
      char buf[64];
      const size_t len = e - b;
      if (len < sizeof(buf)) {
        std::memcpy(buf, sv.data() + b, len);
        buf[len] = '\0';
        out = std::strtod(buf, nullptr);
      } else {
        std::string tmp(sv.data() + b, len);
        out = std::strtod(tmp.c_str(), nullptr);
      }
      return std::isfinite(out);
    };
    const int* coordCols[2] = {cIdeal, cModel};
    for (int pass = 0; pass < 2; ++pass) {
      const int* cols = coordCols[pass];
      if (cols[0] < 0 || cols[1] < 0 || cols[2] < 0) continue;
      std::vector<std::array<double, 3>> xyz;
      xyz.reserve(nAtomRows);
      bool ok = true;
      for (size_t r = 0; r < nAtomRows; ++r) {
        std::array<double, 3> p{};
        for (int a = 0; a < 3; ++a) {
          if (!pythonFloat(atomLoop.cell(r, (size_t)cols[a]), p[a])) { ok = false; break; }
        }
        if (!ok) break;
        xyz.push_back(p);
      }
      if (ok) { c.graph.conformer = std::move(xyz); c.graph.hasConformer = true; break; }
    }
  }
  c.graph.names.reserve(nAtomRows);
  c.graph.elements.reserve(nAtomRows);
  c.graph.leaving.reserve(nAtomRows);
  c.graph.charges.reserve(nAtomRows);
  for (size_t r = 0; r < nAtomRows; ++r) {
    c.graph.names.emplace_back(cAtomId >= 0 ? atomLoop.cell(r, (size_t)cAtomId) : std::string_view());
    c.graph.elements.emplace_back(cTypeSym >= 0 ? atomLoop.cell(r, (size_t)cTypeSym) : std::string_view());
    const std::string_view lv = cLeaving >= 0 ? atomLoop.cell(r, (size_t)cLeaving) : std::string_view();
    c.graph.leaving.push_back(lv.size() == 1 && (lv[0] == 'Y' || lv[0] == 'y'));
    // (atomworks' parse_ccd_cif, unknown_charge_policy "zero": Python's int(float(c)), and 0 where that fails)
    const std::string_view q = cCharge >= 0 ? atomLoop.cell(r, (size_t)cCharge) : std::string_view("0");
    bool numeric = !q.empty();
    for (char ch : q) {
      if (!((unsigned char)(ch - '0') <= 9 || ch == '+' || ch == '-' || ch == '.' || ch == 'e' || ch == 'E')) {
        numeric = false; break;
      }
    }
    int parsedCharge = 0;
    if (numeric) {
      char buf[64];
      char* end = nullptr;
      double v = NAN;
      if (q.size() < sizeof(buf)) {
        std::memcpy(buf, q.data(), q.size());
        buf[q.size()] = '\0';
        v = std::strtod(buf, &end);
      } else {
        std::string qs(q);
        v = std::strtod(qs.c_str(), &end);
      }
      if (end != nullptr && *end == '\0' && std::fabs(v) <= 100) parsedCharge = (int)std::trunc(v);
    }
    c.graph.charges.push_back(parsedCharge);
  }
  c.graph.bonds.reserve(nBondRows);
  c.graph.aromatic.reserve(nBondRows);
  for (size_t r = 0; r < nBondRows; ++r) {
    c.graph.bonds.push_back({bAtom1 < 0 ? std::string() : std::string(bondLoop.cell(r, (size_t)bAtom1)),
                             bAtom2 < 0 ? std::string() : std::string(bondLoop.cell(r, (size_t)bAtom2)),
                             bOrder < 0 ? std::string("SING") : upperView(bondLoop.cell(r, (size_t)bOrder))});
    const std::string_view av = bArom >= 0 ? bondLoop.cell(r, (size_t)bArom) : std::string_view();
    c.graph.aromatic.push_back(av.size() == 1 && (av[0] == 'Y' || av[0] == 'y'));
  }
  std::string letter = cifValue(text, "_chem_comp.one_letter_code");
  if (!letter.empty() && letter != "?" && letter != ".") c.oneLetter = upper(letter);
  // a glycan by its dictionary type, /\bsaccharide\b/ on the lowercased value (quoted, usually)
  const std::string key = "_chem_comp.type";
  for (size_t at = text.find(key); at != std::string::npos; at = text.find(key, at + 1)) {
    size_t i = at + key.size(), ws = i;
    while (i < text.size() && std::isspace((unsigned char)text[i])) ++i;
    if (i == ws || i >= text.size()) continue;
    std::string v;
    size_t close = (text[i] == '"' || text[i] == '\'') ? text.find(text[i], i + 1) : std::string::npos;
    if (close != std::string::npos) {
      v = text.substr(i + 1, close - i - 1);
    } else {   // (unquoted, or a quote never closed: the regex's \S+ arm)
      size_t j = i;
      while (j < text.size() && !std::isspace((unsigned char)text[j])) ++j;
      v = text.substr(i, j - i);
    }
    for (auto& ch : v) ch = (char)std::tolower((unsigned char)ch);
    auto word = [](char ch) { return std::isalnum((unsigned char)ch) || ch == '_'; };
    for (size_t s = v.find("saccharide"); s != std::string::npos; s = v.find("saccharide", s + 1))
      if ((s == 0 || !word(v[s - 1])) && (s + 10 >= v.size() || !word(v[s + 10]))) { c.glycan = true; break; }
    break;
  }
  return c;
}

// several bonded components as ONE ligand chain (a glycan), one residue each
inline Component ligandChain(const std::vector<Component>& components) {
  if (components.size() == 1) return components[0];
  Component out;
  for (auto& comp : components) {
    int from = (int)out.atoms.size();
    out.residues.push_back({comp.code, from, (int)comp.atoms.size(), comp.glycan, comp.graph, comp.type, comp.oneLetter});
    out.atoms.insert(out.atoms.end(), comp.atoms.begin(), comp.atoms.end());
    for (auto& b : comp.bonds) out.bonds.push_back({b.from + from, b.to + from, b.order});
    out.code += (out.code.empty() ? "" : "-") + comp.code;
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
inline std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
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
  std::string mk = "mkdir -p " + ccdQuote(dir);
  if (std::system(mk.c_str()) != 0) throw std::runtime_error("cannot create " + dir);
  std::string part = path + ".part" + std::to_string(::getpid());
  std::string cmd = "curl -sS -L -o " + ccdQuote(part) + " -w '%{http_code}' https://files.rcsb.org/ligands/download/" + u + ".cif";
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
// first use and kept for the process (a resident server reads it once). A code it lacks is refused: a run that names
// a dictionary folds from that dictionary, never from the network behind it, and its blocks never enter the cache
// above, so a custom dictionary cannot leak into a later run without it.
struct CcdFile {
  const char* data = nullptr; size_t size = 0;
  std::string inflated;                              // (a .gz's text)
  std::unordered_map<std::string, std::pair<size_t, size_t>> at;   // code -> [start, end) of its block
};
inline const CcdFile& ccdFile(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, CcdFile> open;
  std::lock_guard<std::mutex> lock(mu);
  char resolved[PATH_MAX];
  const std::string key = ::realpath(path.c_str(), resolved) ? std::string(resolved) : path;
  auto it = open.find(key);
  if (it != open.end()) return it->second;
  CcdFile f;
  bool mapped = false;
  // A FIFO without a writer must not block every reader behind the index lock.
  int fd = ::open(key.c_str(), O_RDONLY | O_NONBLOCK);
  struct stat st;
  char magic[2] = {};
  if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      (st.st_size >= 2 && ::read(fd, magic, 2) != 2)) {
    if (fd >= 0) ::close(fd);
    throw std::runtime_error("cannot read the CCD " + path);
  }
  // A symlink can hide the gzip suffix. Keep rejecting malformed .gz files.
  if (std::memcmp(magic, "\x1f\x8b", 2) == 0 || (key.size() > 3 && key.compare(key.size() - 3, 3, ".gz") == 0)) {
    ::close(fd);
    FILE* p = popen(("gzip -dc < " + ccdQuote(key)).c_str(), "r");
    if (!p) throw std::runtime_error("cannot read " + path);
    char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, p)) > 0) f.inflated.append(buf, n);
    if (pclose(p) != 0) throw std::runtime_error(path + " did not decompress");
    f.data = f.inflated.data(); f.size = f.inflated.size();
  } else {
    f.size = (size_t)st.st_size;
    void* m = f.size ? mmap(nullptr, f.size, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (m == MAP_FAILED) throw std::runtime_error("cannot map the CCD " + path);
    f.data = (const char*)m;
    mapped = f.size != 0;
  }
  if (f.size > (1u << 20)) f.at.reserve(f.size / 4096);
  std::string last; size_t lastAt = 0;
  const std::string_view sv(f.data, f.size);
  size_t pos = 0;
  auto recordHeader = [&](size_t i) {
    size_t e = i + 5;
    while (e < f.size && f.data[e] != '\n' && f.data[e] != '\r' && f.data[e] != ' ') ++e;
    if (!last.empty()) f.at[last] = {lastAt, i};
    last.assign(f.data + i + 5, e - i - 5);
    lastAt = i;
    pos = e;
  };
  if (f.size >= 5 && std::memcmp(f.data, "data_", 5) == 0) recordHeader(0);
  while (pos < f.size) {
    size_t found = sv.find("\ndata_", pos);
    if (found == std::string_view::npos) break;
    recordHeader(found + 1);
  }
  if (!last.empty()) f.at[last] = {lastAt, f.size};
  if (f.at.empty()) {
    if (mapped && f.data) munmap((void*)f.data, f.size);
    throw std::runtime_error(path + " holds no data_ blocks: not a CCD (wwPDB's components.cif)");
  }
  auto& entry = open.emplace(key, std::move(f)).first->second;
  if (!entry.inflated.empty()) entry.data = entry.inflated.data();
  return entry;
}
inline std::string ccdFileText(const std::string& path, const std::string& code) {
  std::string u = ccdCode(code);
  const CcdFile& f = ccdFile(path);
  auto it = f.at.find(u);
  if (it == f.at.end()) throw std::runtime_error(u + " is not in the CCD " + path);
  return std::string(f.data + it->second.first, it->second.second - it->second.first);
}

}  // namespace lf
