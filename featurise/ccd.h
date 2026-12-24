// A chemical component from the CCD, as shared/af3/featurise/ccd-component.js reads one: its heavy atoms with
// ideal coordinates, its bonds, its parent - and the two reshapings the featuriser makes of one (a residue's
// leaving atoms dropped, several bonded components as one ligand chain). Fetched from the RCSB, as the page
// fetches it, into a cache (--ccd-dir=<dir>, default ~/.cache/localfold/ccd) - or, given a local CCD file
// (--ccd=<components.cif[.gz]>, wwPDB's whole dictionary; `fetch-weights ccd` downloads it), read from that alone.
#pragma once
#include <cerrno>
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
#include <regex>
#include <string>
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
struct CifLoop { std::vector<std::string> columns; std::vector<std::vector<std::string>> rows; };
inline CifLoop loopOf(const std::string& text, const std::string& prefix) {
  CifLoop loop;
  std::vector<std::pair<std::string, std::string>> single;
  std::vector<std::string> fields;   // (the row so far: it may run over several lines)
  bool inHeader = false, inBody = false;
  for (const auto& line : splitLines(text)) {
    std::string trimmed = trimWs(line);
    if (trimmed.compare(0, prefix.size() + 1, prefix + ".") == 0) {
      if (inBody) break;
      std::string rest = trimmed.substr(prefix.size() + 1);
      std::vector<std::string> parts;                       // .split(/\s+/)
      {
        size_t i = 0, start = 0;
        for (; i <= rest.size(); ++i) {
          if (i == rest.size() || std::isspace((unsigned char)rest[i])) {
            parts.push_back(rest.substr(start, i - start));
            while (i < rest.size() && std::isspace((unsigned char)rest[i])) ++i;
            start = i;
            if (i == rest.size()) break;
            --i;
          }
        }
      }
      loop.columns.push_back(parts[0]);
      if (parts.size() > 1 && parts[1][0] != '#') {
        std::string joined;
        for (size_t k = 1; k < parts.size(); ++k) joined += (k > 1 ? " " : "") + parts[k];
        single.emplace_back(parts[0], joined);
      }
      inHeader = true;
      continue;
    }
    if (!inHeader || trimmed.empty() || trimmed[0] == '#') continue;   // (a blank line or a comment does not end a loop)
    const std::string keyword = upper(trimmed.substr(0, 5));
    if (keyword == "LOOP_") {
      if (inBody) break;
      continue;
    }
    if (trimmed[0] == '_' || keyword == "DATA_") break;
    if (!single.empty()) continue;
    for (auto& f : cifFields(trimmed)) {
      if (f[0] == '#') break;
      fields.push_back(stripQuotes(f));
    }
    inBody = true;
    if (fields.size() > loop.columns.size()) break;
    if (fields.size() == loop.columns.size()) { loop.rows.push_back(fields); fields.clear(); }
  }
  if (!fields.empty())
    throw std::runtime_error(prefix + " row " + std::to_string(loop.rows.size() + 1) + " does not have one value for each of the " + std::to_string(loop.columns.size()) + " columns");
  if (loop.rows.empty() && !single.empty()) {
    std::vector<std::string> row;
    for (auto& item : loop.columns) {
      std::string v;
      for (auto& [k, val] : single) if (k == item) { v = val; break; }
      row.push_back(stripQuotes(v));
    }
    loop.rows.push_back(row);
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
  const auto& s = elementSymbols();
  for (size_t i = 0; i < s.size(); ++i) if (s[i] == symbol) return (int)i + 1;
  return 0;
}

inline void rejectDeclaredCcdMetalBonds(const std::string& text) {
  const auto metalBonds = loopOf(text, "_chem_comp_bond");
  for (const auto& row : metalBonds.rows) {
    auto flag = [&](const std::string& name) {
      for (size_t i = 0; i < metalBonds.columns.size(); ++i)
        if (metalBonds.columns[i] == name) return upper(row.at(i));
      return std::string();
    };
    rejectDeclaredCcdMetalBond(flag("pdbx_metal_coordination_flag"), flag("pdbx_metal_pi_flag"),
                              cifValue(text, "_chem_comp.id"));
  }
}

inline double parseCcdCharge(const std::string& raw, const std::string& code) {
  const size_t a = raw.find_first_not_of(" \t\r\n"), b = raw.find_last_not_of(" \t\r\n");
  if (a == std::string::npos) return 0.0;
  const std::string q = raw.substr(a, b - a + 1);
  if (q == "?" || q == ".") return 0.0;
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(q.c_str(), &end);
  if (end == q.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v < -100.0 || v > 100.0)
    throw std::runtime_error(code + ": invalid formal charge \"" + q + "\"");
  return v == 0.0 ? 0.0 : v;
}

enum class CcdCoordinates { CentredRounded, RawIdeal };
inline Component parseCcdComponent(const std::string& text, bool annotated = false,
                                   CcdCoordinates coordinates = CcdCoordinates::CentredRounded) {
  if (annotated) rejectDeclaredCcdMetalBonds(text);
  Component c;
  c.code = cifValue(text, "_chem_comp.id");
  if (c.code.empty()) throw std::runtime_error("this mmCIF has no _chem_comp.id");
  CifLoop atomLoop = loopOf(text, "_chem_comp_atom");
  auto col = [&](const std::string& name) {
    for (size_t i = 0; i < atomLoop.columns.size(); ++i) if (atomLoop.columns[i] == name) return (int)i;
    return -1;
  };
  auto at = [&](const std::vector<std::string>& row, const std::string& name, bool& present) -> std::string {
    int i = col(name);
    present = i >= 0;
    return i < 0 ? std::string() : row[i];
  };
  auto atOr = [&](const std::vector<std::string>& row, const std::string& name, const std::string& fallback) {
    bool p; std::string v = at(row, name, p); return p ? v : fallback;
  };
  // parseFloat of a column, NaN where the column is absent (Number.parseFloat(undefined))
  auto num = [&](const std::vector<std::string>& row, const std::string& name) {
    bool p; std::string v = at(row, name, p); return p ? jsParseFloat(v) : NAN;
  };
  auto isHydrogen = [&](const std::vector<std::string>& row) {
    std::string s = upper(atOr(row, "type_symbol", ""));
    return s == "H" || s == "D";
  };
  std::vector<const std::vector<std::string>*> heavy;
  for (auto& row : atomLoop.rows) if (!isHydrogen(row)) heavy.push_back(&row);
  bool monatomic = heavy.size() == 1;
  bool ideal = true;
  for (auto* row : heavy)
    for (const char* axis : {"x", "y", "z"})
      if (!std::isfinite(num(*row, std::string("pdbx_model_Cartn_") + axis + "_ideal"))) ideal = false;
  double centre[3] = {0, 0, 0};
  if (!monatomic) {   // (the ideal coordinates too: some lie far from the origin, rifaximin's by 147 A)
    const char* axes[3] = {"x", "y", "z"};
    for (int a = 0; a < 3; ++a) {
      double sum = 0;
      for (auto* row : heavy) sum += num(*row, ideal ? std::string("pdbx_model_Cartn_") + axes[a] + "_ideal" : std::string("model_Cartn_") + axes[a]);
      centre[a] = sum / (double)heavy.size();
    }
  }
  auto coordinate = [&](const std::vector<std::string>& row, int axis) {
    const char* axes[3] = {"x", "y", "z"};
    std::string column = ideal ? std::string("pdbx_model_Cartn_") + axes[axis] + "_ideal" : std::string("model_Cartn_") + axes[axis];
    double parsed = num(row, column);
    if (monatomic) return 0.0;
    if (!std::isfinite(parsed) || std::fabs(parsed) > (double)FLT_MAX)
      throw std::runtime_error(c.code + " has no usable " + axes[axis] + " coordinate");
    if (ideal && coordinates == CcdCoordinates::RawIdeal) return parsed;
    const double centered = parsed - centre[axis];
    if (std::isfinite(centered) && std::fabs(centered) <= (double)FLT_MAX) return jsRound(centered * 1000) / 1000;
    throw std::runtime_error(c.code + " has no usable " + axes[axis] + " coordinate");
  };
  auto parseCharge = [&](const std::vector<std::string>& row) -> double {
    return parseCcdCharge(atOr(row, "charge", "0"), c.code);
  };
  std::map<std::string, int> byName;
  for (auto& row : atomLoop.rows) {
    if (isHydrogen(row)) continue;
    CompAtom a;
    a.name = atOr(row, "atom_id", "");
    byName[a.name] = (int)c.atoms.size();
    a.element = elementNumber(upper(atOr(row, "type_symbol", "")));
    if (annotated && !a.element && upper(atOr(row, "type_symbol", "")) != "X") throw std::runtime_error(c.code + ": no atomic number for element " + atOr(row, "type_symbol", ""));
    a.charge = parseCharge(row);
    a.leaving = upper(atOr(row, "pdbx_leaving_atom_flag", "N")) == "Y";
    { std::string st = upper(atOr(row, "pdbx_stereo_config", "N")); a.stereo = st == "R" || st == "S"; }
    a.x = coordinate(row, 0); a.y = coordinate(row, 1); a.z = coordinate(row, 2);
    c.atoms.push_back(a);
  }
  if (c.atoms.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  CifLoop bondLoop = loopOf(text, "_chem_comp_bond");
  auto bcol = [&](const std::string& name) {
    for (size_t i = 0; i < bondLoop.columns.size(); ++i) if (bondLoop.columns[i] == name) return (int)i;
    return -1;
  };
  for (auto& row : bondLoop.rows) {
    int i1 = bcol("atom_id_1"), i2 = bcol("atom_id_2");
    if (i1 < 0 || i2 < 0) continue;
    auto f = byName.find(row[i1]), t = byName.find(row[i2]);
    if (f == byName.end() || t == byName.end()) continue;
    int ia = bcol("pdbx_aromatic_flag"), io = bcol("value_order");
    bool aromatic = upper(ia < 0 ? "N" : row[ia]) == "Y";
    std::string order = io < 0 ? "SING" : upper(row[io]);
    int o = order == "SING" ? 1 : order == "DOUB" ? 2 : order == "TRIP" ? 3 : order == "QUAD" ? 4 : 1;   // AROM and the rest: 1
    c.bonds.push_back({f->second, t->second, aromatic ? 4 : o});
  }
  std::string named = cifValue(text, "_chem_comp.mon_nstd_parent_comp_id");
  if (!named.empty() && named != "?" && named != ".") c.parent = upper(named.substr(0, named.find(',')));
  const std::string type = cifValue(text, "_chem_comp.type");
  if (!type.empty() && type != "?" && type != ".") c.type = upper(type);
  c.graph.fromCcd = true;
  {   // (each atom's coordinates as Python's float() reads them: colabfold-jax _cif_centres, ccd-component.js conformerOf)
    auto pythonFloat = [](std::string t, double& out) {
      const size_t b = t.find_first_not_of(" \t"), e = t.find_last_not_of(" \t");
      if (b == std::string::npos) return false;
      t = t.substr(b, e - b + 1);
      static const std::regex number(R"(^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$)");
      if (!std::regex_match(t, number)) return false;
      out = std::strtod(t.c_str(), nullptr);
      return std::isfinite(out);
    };
    for (const char* pattern : {"pdbx_model_Cartn_%_ideal", "model_Cartn_%"}) {
      std::vector<std::array<double, 3>> xyz;
      bool ok = true;
      for (auto& row : atomLoop.rows) {
        std::array<double, 3> p{};
        for (int a = 0; a < 3 && ok; ++a) {
          std::string column(pattern);
          column.replace(column.find('%'), 1, std::string(1, "xyz"[a]));
          bool present; const std::string v = at(row, column, present);
          ok = present && pythonFloat(v, p[a]);
        }
        if (!ok) break;
        xyz.push_back(p);
      }
      if (ok) { c.graph.conformer = xyz; c.graph.hasConformer = true; break; }
    }
  }
  for (auto& row : atomLoop.rows) {
    c.graph.names.push_back(atOr(row, "atom_id", "")); c.graph.elements.push_back(atOr(row, "type_symbol", ""));
    c.graph.leaving.push_back(upper(atOr(row, "pdbx_leaving_atom_flag", "N")) == "Y");
    c.graph.charges.push_back((int)std::trunc(parseCharge(row)));
  }
  for (auto& row : bondLoop.rows) {
    int i1 = bcol("atom_id_1"), i2 = bcol("atom_id_2"), io = bcol("value_order");
    c.graph.bonds.push_back({i1 < 0 ? std::string() : row[i1], i2 < 0 ? std::string() : row[i2],
                             upper(io < 0 ? std::string("SING") : row[io])});
    const int ia = bcol("pdbx_aromatic_flag");
    c.graph.aromatic.push_back(upper(ia < 0 ? std::string("N") : row[ia]) == "Y");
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
  std::map<std::string, std::pair<size_t, size_t>> at;   // code -> [start, end) of its block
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
  std::string last; size_t lastAt = 0;
  for (size_t i = 0; i + 5 <= f.size;) {
    if ((i == 0 || f.data[i - 1] == '\n') && std::memcmp(f.data + i, "data_", 5) == 0) {
      size_t e = i + 5; while (e < f.size && f.data[e] != '\n' && f.data[e] != '\r' && f.data[e] != ' ') ++e;
      if (!last.empty()) f.at[last] = {lastAt, i};
      last = std::string(f.data + i + 5, e - i - 5); lastAt = i;
      i = e;
    } else {
      const void* nl = std::memchr(f.data + i, '\n', f.size - i);
      if (!nl) break;
      i = (const char*)nl - f.data + 1;
    }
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
