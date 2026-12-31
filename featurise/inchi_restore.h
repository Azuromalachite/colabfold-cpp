// The InChI library's structure restoration and RDKit's MolFromInchi, without either: LocalFold's shared/chem -
// inchi-parse.js (the layers of a standard InChI), inchi-bns.js (the balanced network search), inchi-restore.js
// (GetStructFromINCHI's restoration, InChI 1.07.3), inchi-rdkit.js (InchiToMol's cleanUp, RDKit 2026.03.6) and
// inchi-order.js (restoreInchi, the stereo marks, the molecule RDKit builds and BioEmu2's names) - line for line, held
// to the JavaScript byte for byte. The InChI library and RDKit are oracles of the JavaScript, never dependencies.
//
// Conventions, so that it reads against the JavaScript: a plain JS array of numbers is a std::vector<int>, a typed
// array a std::vector of its element type, a JS number an int (a double where the JS does real arithmetic), an object
// a struct, and `throw new Error(m)` is `throw std::runtime_error(m)` with the same words.
//
// Two steps of restoreParsed are SEAMS (RestoreHooks): fixMobileHRestored (inchi-fixmobh.js) and restoreProtons
// (inchi-protons.js), ported in inchi_fixmobh.h (nativeRestoreHooks()) via inchi_norm.h. By default each refuses.
// Included by inchi_order.h, after chem.h and canon_rank.h (rdkitViewOfGraph, rankMolAtoms, rdkitCleanUp,
// rdkitBondOrder, parseSmiles).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "inchi_elements.h"

#include "chem.h"
#include "canon_rank.h"

namespace lf::chem::inchi {

// ------------------------------------------------------------------ parseInchi's structure (inchi-parse.js)
struct MobileGroup { int hydrogens = 0, minus = 0; std::vector<int> endpoints; };
struct ParsedStereoBond { int a = 0, b = 0; std::string parity; };
struct ParsedStereoCentre { int atom = 0; std::string parity; };
struct ParsedComponent {
  std::vector<std::string> atoms;      // element symbols in written (Hill) order, H counted apart
  int hydrogens = 0;
  std::vector<std::pair<int, int>> bonds;
  std::vector<int> fixedH;
  std::vector<MobileGroup> groups;
  int charge = 0;
  std::string stereoB, stereoT, stereoM;   // comp.stereo = {b, t, m}
  bool inverted = false;
  std::vector<ParsedStereoBond> stereoBonds;
  std::vector<ParsedStereoCentre> stereoCentres;
};
struct Parsed {
  std::vector<ParsedComponent> components;
  int protons = 0;
  std::string stereoS;
  std::map<char, std::string> layers;  // the first layer of each key; absent = JS undefined
};

// ------------------------------------------------------------------ restoreInchi's molecule (and inchiCleanUp's)
struct MolAtom { int z = 0, charge = 0, hs = 0, radical = 0; };
struct MolBond { int a = 0, b = 0, type = 0; };
struct Mol { std::vector<MolAtom> atoms; std::vector<MolBond> bonds; };

}  // namespace lf::chem::inchi
// ---------------------------------------------------------------- inchi-parse.js: the layers of a standard InChI
namespace lf::chem::inchi {
namespace parse_detail {

inline bool isDigit(char c) { return c >= '0' && c <= '9'; }

inline bool isAllDigits(const std::string& s) {
  if (s.empty()) return false;
  for (char ch : s) if (!isDigit(ch)) return false;
  return true;
}

// JavaScript's Number(text) for the strings this parser hands it: an optional sign and decimal digits, "" -> 0
inline int jsNumber(const std::string& text) {
  if (text.empty()) return 0;
  size_t i = 0;
  bool neg = false;
  if (text[0] == '+' || text[0] == '-') {
    neg = text[0] == '-';
    i = 1;
  }
  if (i == text.size()) throw std::runtime_error("inchi-parse: not a number: " + text);
  const uint64_t limit = neg ? ((uint64_t)INT32_MAX + 1ULL) : (uint64_t)INT32_MAX;
  uint64_t v = 0;
  for (; i < text.size(); ++i) {
    if (!isDigit(text[i])) throw std::runtime_error("inchi-parse: not a number: " + text);
    const uint64_t d = (uint64_t)(text[i] - '0');
    if (v > (limit - d) / 10ULL)
      throw std::runtime_error("inchi-parse: number out of range: " + text);
    v = v * 10ULL + d;
  }
  if (neg) {
    if (v == (uint64_t)INT32_MAX + 1ULL) return INT32_MIN;
    return -(int)v;
  }
  return (int)v;
}

inline std::vector<std::string> split(const std::string& s, char sep) {   // String.prototype.split(sep)
  std::vector<std::string> out;
  size_t start = 0;
  for (;;) {
    size_t at = s.find(sep, start);
    if (at == std::string::npos) {
      out.push_back(s.substr(start));
      return out;
    }
    out.push_back(s.substr(start, at - start));
    start = at + 1;
  }
}

struct Formula { std::vector<std::string> atoms; int hydrogens = 0; };

inline constexpr int MAX_INCHI_ATOMS = 65536;
inline constexpr int MAX_INCHI_COMPONENTS = 65536;

inline int checkedAddInt(int a, int b) {
  const int64_t s = (int64_t)a + (int64_t)b;
  if (s < INT32_MIN || s > INT32_MAX) throw std::runtime_error("inchi-restore: integer overflow");
  return (int)s;
}

inline int checkedSubInt(int a, int b) {
  const int64_t d = (int64_t)a - (int64_t)b;
  if (d < INT32_MIN || d > INT32_MAX) throw std::runtime_error("inchi-restore: integer overflow");
  return (int)d;
}

// One component's formula: element symbols in written (Hill) order, H counted apart (/([A-Z][a-z]?)(\d*)/g).
inline Formula parseFormula(const std::string& text) {
  Formula f;
  size_t i = 0;
  while (i < text.size()) {
    if (!(text[i] >= 'A' && text[i] <= 'Z')) {
      i += 1;
      continue;
    }
    std::string symbol(1, text[i++]);
    if (i < text.size() && text[i] >= 'a' && text[i] <= 'z') symbol += text[i++];
    size_t j = i;
    while (j < text.size() && isDigit(text[j])) j += 1;
    const std::string count = text.substr(i, j - i);
    i = j;
    const int n = count.empty() ? 1 : jsNumber(count);
    if (n < 0) throw std::runtime_error("inchi-parse: negative atom count");
    if (symbol == "H") {
      if ((int64_t)f.hydrogens + (int64_t)n > INT32_MAX)
        throw std::runtime_error("inchi-parse: hydrogen count overflow");
      f.hydrogens += n;
    } else {
      if ((int64_t)f.atoms.size() + (int64_t)n > MAX_INCHI_ATOMS)
        throw std::runtime_error("inchi-parse: atom count exceeds limit");
      for (int k = 0; k < n; k += 1) f.atoms.push_back(symbol);
    }
  }
  return f;
}

// "2*a;b" style component lists, expanded to `count` entries (absent layer: `count` empty strings).
inline std::vector<std::string> expandComponents(const std::optional<std::string>& text, int count) {
  if (count < 0 || count > MAX_INCHI_COMPONENTS)
    throw std::runtime_error("inchi-parse: component count out of range");
  std::vector<std::string> out;
  if (!text) return std::vector<std::string>((size_t)count, "");
  for (const auto& part : split(*text, ';')) {
    // /^(\d+)\*(.*)$/
    size_t j = 0;
    while (j < part.size() && isDigit(part[j])) j += 1;
    if (j > 0 && j < part.size() && part[j] == '*') {
      const int times = jsNumber(part.substr(0, j));
      if (times < 0 || (int64_t)out.size() + (int64_t)times > MAX_INCHI_COMPONENTS)
        throw std::runtime_error("inchi-parse: component multiplier exceeds limit");
      for (int k = 0; k < times; k += 1) out.push_back(part.substr(j + 1));
    } else {
      if ((int64_t)out.size() + 1 > MAX_INCHI_COMPONENTS)
        throw std::runtime_error("inchi-parse: component count exceeds limit");
      out.push_back(part);
    }
  }
  while ((int)out.size() < count) out.push_back("");
  return out;
}

inline std::vector<std::pair<int, int>> parseConnections(const std::string& text) {
  std::vector<std::pair<int, int>> bonds;
  std::vector<int> stack;   // -1 is JS null
  int prev = -1;
  size_t i = 0;
  while (i < text.size()) {
    const char c = text[i];
    if (isDigit(c)) {
      size_t j = i;
      while (j < text.size() && isDigit(text[j])) j += 1;
      const int n = jsNumber(text.substr(i, j - i)) - 1;
      if (prev != -1) bonds.push_back({prev, n});
      prev = n;
      i = j;
      continue;
    }
    if (c == '(') stack.push_back(prev);
    else if (c == ',') {
      if (stack.empty()) throw std::runtime_error("inchi-parse: ',' outside a branch");
      prev = stack.back();
    } else if (c == ')') {
      if (stack.empty()) throw std::runtime_error("inchi-parse: ')' outside a branch");
      prev = stack.back();
      stack.pop_back();
    }
    i += 1;
  }
  return bonds;
}

inline std::vector<int> parseAtomList(const std::string& text) {
  std::vector<int> out;
  for (const auto& part : split(text, ',')) {
    if (part.empty()) continue;
    // /^(\d+)-(\d+)$/
    const size_t dash = part.find('-');
    if (dash != std::string::npos && dash > 0 && dash + 1 < part.size()) {
      const int from = jsNumber(part.substr(0, dash));
      const int to = jsNumber(part.substr(dash + 1));
      if (to >= from) {
        const int64_t span = (int64_t)to - (int64_t)from;
        if (span > 1000000) throw std::runtime_error("inchi-parse: atom range too large: " + part);
        for (int64_t k = from; k <= (int64_t)to; k += 1) {
          const int64_t idx = k - 1;
          if (idx < INT32_MIN || idx > INT32_MAX)
            throw std::runtime_error("inchi-parse: atom index out of range: " + part);
          out.push_back((int)idx);
        }
      }
    } else {
      const int64_t idx = (int64_t)jsNumber(part) - 1;
      if (idx < INT32_MIN || idx > INT32_MAX)
        throw std::runtime_error("inchi-parse: atom index out of range: " + part);
      out.push_back((int)idx);
    }
  }
  return out;
}

// fixedH entries JavaScript would hold as a hole or NaN (written past a component's atoms)
constexpr int JS_HOLE = INT32_MIN;
constexpr int JS_NAN = INT32_MIN + 1;

struct Hydrogens { std::vector<int> fixedH; std::vector<MobileGroup> groups; };

// "/h" of one component: fixed H per atom and the mobile groups.
inline Hydrogens parseHydrogens(const std::string& text, int n) {
  if (n < 0) throw std::runtime_error("inchi-parse: negative atom count");
  Hydrogens out;
  out.fixedH.assign(n, 0);
  // mobile groups "(H2,3,4)", "(H-,12,17)", "(H3-2,1,2,3)": /\(H(\d*)(-(\d*))?,([0-9,]+)\)/g, removed from the text
  std::string rest;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = i;
    bool ok = text.compare(j, 2, "(H") == 0;
    std::string h, m, list;
    bool minus = false;
    if (ok) {
      j += 2;
      size_t k = j;
      while (k < text.size() && isDigit(text[k])) k += 1;
      h = text.substr(j, k - j);
      j = k;
      if (j < text.size() && text[j] == '-') {
        minus = true;
        j += 1;
        k = j;
        while (k < text.size() && isDigit(text[k])) k += 1;
        m = text.substr(j, k - j);
        j = k;
      }
      if (j < text.size() && text[j] == ',') {
        j += 1;
        k = j;
        while (k < text.size() && (isDigit(text[k]) || text[k] == ',')) k += 1;
        list = text.substr(j, k - j);
        j = k;
        ok = !list.empty() && j < text.size() && text[j] == ')';
      } else {
        ok = false;
      }
    }
    if (!ok) {
      rest += text[i];
      i += 1;
      continue;
    }
    MobileGroup g;
    g.hydrogens = h.empty() ? 1 : jsNumber(h);
    g.minus = !minus ? 0 : (m.empty() ? 1 : jsNumber(m));
    for (const auto& x : split(list, ',')) {
      if (!isAllDigits(x))
        throw std::runtime_error("inchi-parse: malformed mobile-H endpoint list: " + list);
      g.endpoints.push_back(jsNumber(x) - 1);
    }
    out.groups.push_back(g);
    i = j + 1;
  }
  // "3-7H,2H2,1,4H3": a list then H<count> (/([0-9,\-]+)H(\d*)/g)
  auto inClass = [](char c) { return isDigit(c) || c == ',' || c == '-'; };
  i = 0;
  while (i < rest.size()) {
    if (!inClass(rest[i])) {
      i += 1;
      continue;
    }
    size_t j = i;
    while (j < rest.size() && inClass(rest[j])) j += 1;
    if (j >= rest.size() || rest[j] != 'H') {
      i = j;   // no start inside this run can be followed by H either
      continue;
    }
    const std::string atoms = rest.substr(i, j - i);
    size_t k = j + 1;
    while (k < rest.size() && isDigit(rest[k])) k += 1;
    const std::string digits = rest.substr(j + 1, k - j - 1);
    const int count = digits.empty() ? 1 : jsNumber(digits);
    for (int a : parseAtomList(atoms)) {
      // JS: a negative index is a property no one reads; past the end the array grows with holes, and
      // `undefined + count` is NaN (the formula "H2" has no atoms and an "1H" layer)
      if (a < 0) continue;
      const size_t idx = (size_t)a;
      if (idx >= out.fixedH.size()) {
        const size_t maxFixedH = std::max<size_t>((size_t)n, 16) + 16;
        if (idx >= maxFixedH)
          throw std::runtime_error("inchi-parse: hydrogen atom index out of range");
        out.fixedH.resize(idx + 1, JS_HOLE);
      }
      if (out.fixedH[idx] == JS_HOLE || out.fixedH[idx] == JS_NAN) {
        out.fixedH[idx] = JS_NAN;
      } else {
        const int64_t sum = (int64_t)out.fixedH[idx] + (int64_t)count;
        if (sum < 0 || sum > INT32_MAX)
          throw std::runtime_error("inchi-parse: fixed hydrogen count overflow");
        out.fixedH[idx] = (int)sum;
      }
    }
    i = k;
  }
  return out;
}

inline const char* PARITY_CHARS = "-+?u";

}  // namespace parse_detail

// A standard InChI as components in canonical order (inchi-parse.js parseInchi).
inline Parsed parseInchi(const std::string& inchi) {
  using namespace parse_detail;
  std::string body = inchi;
  if (body.rfind("InChI=1S/", 0) == 0) body = body.substr(9);
  else if (body.rfind("InChI=1/", 0) == 0) body = body.substr(8);
  // a bare proton is "InChI=1S/p+1": no formula, only the /p layer
  std::vector<std::string> layers = split(body, '/');
  if (layers[0].rfind("p", 0) == 0) layers.insert(layers.begin(), "");
  const std::string formula = layers[0];
  Parsed parsed;
  std::vector<ParsedComponent>& comps = parsed.components;
  if (!formula.empty()) {
    for (const auto& part : split(formula, '.')) {
      // /^(\d+)([A-Z].*)$/
      size_t j = 0;
      while (j < part.size() && isDigit(part[j])) j += 1;
      const bool multiplied = j > 0 && j < part.size() && part[j] >= 'A' && part[j] <= 'Z';
      const int times = multiplied ? jsNumber(part.substr(0, j)) : 1;
      if (times < 0 || (int64_t)comps.size() + (int64_t)times > MAX_INCHI_COMPONENTS)
        throw std::runtime_error("inchi-parse: component count exceeds limit");
      const Formula f = parseFormula(multiplied ? part.substr(j) : part);
      for (int k = 0; k < times; k += 1) {
        ParsedComponent c;
        c.atoms = f.atoms;
        c.hydrogens = f.hydrogens;
        comps.push_back(c);
      }
    }
  }
  for (size_t li = 1; li < layers.size(); ++li) {
    const std::string& l = layers[li];
    if (l.empty()) continue;
    const char key = l[0];
    if (!parsed.layers.count(key)) parsed.layers[key] = l.substr(1);
  }
  auto layer = [&](char key) -> std::optional<std::string> {
    auto it = parsed.layers.find(key);
    if (it == parsed.layers.end()) return std::nullopt;
    return it->second;
  };
  const int n = (int)comps.size();
  const auto c = expandComponents(layer('c'), n);
  const auto h = expandComponents(layer('h'), n);
  const auto q = expandComponents(layer('q'), n);
  const auto b = expandComponents(layer('b'), n);
  const auto t = expandComponents(layer('t'), n);
  // /m is ONE character per component, '.' where it has no /t ("0..", "11..." for two copies of a 2* component)
  std::vector<std::string> mm;
  if (const auto m = layer('m'))
    for (char ch : *m) mm.push_back(std::string(1, ch));
  for (int i = 0; i < n; ++i) {
    ParsedComponent& comp = comps[i];
    comp.bonds = parseConnections(i < (int)c.size() ? c[i] : "");
    const Hydrogens hy = parseHydrogens(i < (int)h.size() ? h[i] : "", (int)comp.atoms.size());
    comp.fixedH = hy.fixedH;
    comp.groups = hy.groups;
    comp.charge = i < (int)q.size() && !q[i].empty() ? jsNumber(q[i]) : 0;
    comp.stereoB = i < (int)b.size() ? b[i] : "";
    comp.stereoT = i < (int)t.size() ? t[i] : "";
    comp.stereoM = i < (int)mm.size() ? mm[i] : "";
    comp.inverted = i < (int)mm.size() && mm[i] == "1";
    for (const auto& x : split(comp.stereoB, ',')) {
      if (x.empty()) continue;
      // /^(\d+)-(\d+)([-+?u])$/
      const size_t dash = x.find('-');
      if (dash == std::string::npos || dash == 0 || x.size() < dash + 3 ||
          !std::strchr(PARITY_CHARS, x.back()))
        throw std::runtime_error("inchi-parse: a malformed /b entry " + x);
      const std::string aStr = x.substr(0, dash);
      const std::string bStr = x.substr(dash + 1, x.size() - dash - 2);
      if (!isAllDigits(aStr) || !isAllDigits(bStr))
        throw std::runtime_error("inchi-parse: a malformed /b entry " + x);
      ParsedStereoBond s;
      s.a = jsNumber(aStr) - 1;
      s.b = jsNumber(bStr) - 1;
      s.parity = x.substr(x.size() - 1);
      comp.stereoBonds.push_back(s);
    }
    for (const auto& x : split(comp.stereoT, ',')) {
      if (x.empty()) continue;
      // /^(\d+)([-+?u])$/
      if (x.size() < 2 || !std::strchr(PARITY_CHARS, x.back()))
        throw std::runtime_error("inchi-parse: a malformed /t entry " + x);
      const std::string atomStr = x.substr(0, x.size() - 1);
      if (!isAllDigits(atomStr))
        throw std::runtime_error("inchi-parse: a malformed /t entry " + x);
      ParsedStereoCentre s;
      s.atom = jsNumber(atomStr) - 1;
      s.parity = x.substr(x.size() - 1);
      comp.stereoCentres.push_back(s);
    }
  }
  parsed.protons = layer('p') && !layer('p')->empty() ? jsNumber(*layer('p')) : 0;
  parsed.stereoS = layer('s') ? *layer('s') : "";
  return parsed;
}

}  // namespace lf::chem::inchi
namespace lf::chem::inchi {

/* ===================================================================== */
/*                 inchi-bns.js: the balanced network search              */
/* ===================================================================== */

constexpr int NO_VERTEX = -2;
constexpr int BNS_ERROR = -9999;
constexpr int MAX_ALTP = 16;

namespace restore_detail {
constexpr int BLOSSOM_BASE = -1;
constexpr int TREE_NOT_IN_M = 0;
constexpr int TREE_IN_2 = 1;
constexpr int TREE_IN_2BLOSS = 2;
constexpr int TREE_IN_1 = 3;
constexpr int PATH_MARK = 0x4000;
constexpr int FLOW_MASK = 0x3fff;
inline int prim(int v) { return v ^ 1; }
}  // namespace restore_detail

// Inline-storage int vector for BnsVertex::edges (avoids per-vertex heap alloc for degree <= 8).
struct SmallEdgeVec {
  static constexpr size_t kInline = 8;
  int buf[kInline]{};
  size_t len = 0;
  std::vector<int> heap;
  bool spilled = false;

  size_t size() const noexcept { return spilled ? heap.size() : len; }
  bool empty() const noexcept { return size() == 0; }
  int* data() noexcept { return spilled ? heap.data() : buf; }
  const int* data() const noexcept { return spilled ? heap.data() : buf; }
  int* begin() noexcept { return data(); }
  int* end() noexcept { return data() + size(); }
  const int* begin() const noexcept { return data(); }
  const int* end() const noexcept { return data() + size(); }
  int& operator[](size_t i) noexcept { return data()[i]; }
  const int& operator[](size_t i) const noexcept { return data()[i]; }
  void clear() noexcept {
    len = 0;
    heap.clear();
    spilled = false;
  }
  void spillTo(size_t cap) {
    if (spilled) return;
    heap.reserve(cap);
    heap.assign(buf, buf + len);
    spilled = true;
  }
  void reserve(size_t n) {
    if (spilled) {
      heap.reserve(n);
    } else if (n > kInline) {
      spillTo(n);
    }
  }
  void assign(size_t n, int val) {
    if (n <= kInline && !spilled) {
      len = n;
      for (size_t i = 0; i < n; ++i) buf[i] = val;
    } else {
      spilled = true;
      heap.assign(n, val);
    }
  }
  void push_back(int v) {
    if (!spilled) {
      if (len < kInline) {
        buf[len++] = v;
        return;
      }
      spillTo(kInline * 2);
    }
    heap.push_back(v);
  }
};

// the cap and flow a vertex (of its edge to s or t) and an edge both carry: edgePointer returns either
struct CapFlow { int cap = 0, flow = 0; };
struct BnsVertex : CapFlow {
  int cap0 = 0, flow0 = 0, type = 0;
  SmallEdgeVec edges;
};
struct BnsEdge : CapFlow {
  int n1 = 0, n12 = 0, cap0 = 0, flow0 = 0, forbidden = 0;
};

// A balanced network: vertices[i] = {cap, flow, type, edges: [edge index]} (cap and flow of the edge to s or t),
// edges[k] = {n1, n12, cap, flow, forbidden} with n12 = neighbour1 ^ neighbour2. The JS object also carries the
// search's bookkeeping, here as members.
struct Network {
  std::vector<BnsVertex> vertices;
  std::vector<BnsEdge> edges;
  int notSimple = 0;
  bool hasAltPath = false;          // JS: net.altPath is an array (a caller asks for the path), else undefined
  std::vector<int> altPath;
  int altStart = 0, altEnd = 0, altDelta = 0;   // JS: undefined until the search sets them
  int edgePlus = -1, edgeMinus = -1;            // buildRestoreNetwork's; JS: undefined unless it sets them

  int addVertex(int cap, int flow, int type = 0) {
    BnsVertex v;
    v.cap = cap; v.flow = flow; v.cap0 = cap; v.flow0 = flow; v.type = type;
    vertices.push_back(v);
    return (int)vertices.size() - 1;
  }
  int addEdge(int a, int b, int cap, int flow) {
    const int e = (int)edges.size();
    BnsEdge ed;
    ed.n1 = std::min(a, b); ed.n12 = a ^ b; ed.cap = cap; ed.flow = flow; ed.cap0 = cap; ed.flow0 = flow;
    ed.forbidden = 0;
    edges.push_back(ed);
    vertices[a].edges.push_back(e);
    vertices[b].edges.push_back(e);
    return e;
  }
  int other(int e, int v) const { return edges[e].n12 ^ v; }
};

namespace restore_detail {

using SE = std::pair<int, int>;   // a switch edge [vertex, edge index]

inline int degreeOf(Network& net, int v) {
  const int i = (v >> 1) - 1;
  if (i >= 0) return net.vertices[i].cap > 0 ? (int)net.vertices[i].edges.size() + 1 : 0;
  return (int)net.vertices.size();
}

inline SE neighbourOf(Network& net, int v, int neigh) {
  const int i = v - 2;
  if (i >= 0) {
    if (neigh) {
      const int ie = net.vertices[i >> 1].edges[neigh - 1];
      const BnsEdge& e = net.edges[ie];
      if (!(e.cap & FLOW_MASK) || e.forbidden) return {NO_VERTEX, ie};
      return {(i ^ (2 * e.n12 + 1)) + 2, ie};
    }
    const int n = v & 1;
    return {n, -(n + 1)};
  }
  if (!(net.vertices[neigh].cap & FLOW_MASK)) return {NO_VERTEX, 0};
  const int n = 2 * neigh + 2 + (v & 1);
  return {n, -(n + 1)};
}

inline int secondVertex(Network& net, const SE& se) {
  const int u = se.first, ie = se.second;
  if (ie >= 0) return ((u - 2) ^ (2 * net.edges[ie].n12 + 1)) + 2;
  if (u <= 1) return -(1 + ie);
  return u % 2;
}

// [edge object, backward, s_or_t] for the directed edge u -> v.
struct EdgeRef { CapFlow* e; int back; int sOrT; };
inline EdgeRef edgePointer(Network& net, int u, int v, int iuv) {
  const int i = (u >> 1) - 1;
  const int j = (v >> 1) - 1;
  if (i >= 0) {
    if (j >= 0) {
      if ((u + v) % 2) return {&net.edges[iuv], u & 1, 0};
    } else if (v >= 0 && !((u + v) % 2)) {
      return {&net.vertices[i], !(v & 1) ? 1 : 0, v + 3};
    }
  } else if (j >= 0 && u >= 0 && !((u + v) % 2)) {
    return {&net.vertices[j], u & 1, u + 1};
  }
  throw std::runtime_error("inchi-bns: wrong edge");
}

inline int rescap(Network& net, int u, int v, int iuv) {
  EdgeRef r = edgePointer(net, u, v, iuv);
  const int f = r.e->flow & FLOW_MASK;
  return r.back ? f : r.e->cap - f;
}

inline int rescapMark(Network& net, int u, int v, int iuv) {
  EdgeRef r = edgePointer(net, u, v, iuv);
  int f = r.e->flow & FLOW_MASK;
  if (!r.back) f = r.e->cap - f;
  if (r.e->flow & PATH_MARK) {
    net.notSimple += 1;
    f = f / 2;   // Math.trunc
  } else {
    r.e->flow |= PATH_MARK;
  }
  return f;
}

inline int augmentEdge(Network& net, int u, int v, int iuv, int deltaIn, int reverse, bool change) {
  EdgeRef r = edgePointer(net, u, v, iuv);
  CapFlow* e = r.e;
  const int sOrT = r.sOrT;
  int delta = r.back ? -deltaIn : deltaIn;
  int f = (e->flow & FLOW_MASK) + delta;
  if (!delta) {
    e->flow &= ~PATH_MARK;
    return f;
  }
  if (f < 0 || f > e->cap) throw std::runtime_error("inchi-bns: flow out of range");
  if (!change) f -= delta;
  e->flow = (e->flow & ~(PATH_MARK | FLOW_MASK)) + f;
  // the ALTP record (RunBnsTestOnce reads the path): the edges between vertices in path order, only while a
  // caller asks for them
  if (!sOrT && net.hasAltPath) net.altPath.push_back(iuv);
  if (sOrT) {
    auto atom = [](int x) { return (x >> 1) - 1; };
    if (reverse) {
      if (sOrT == 1) net.altEnd = atom(v);
      else if (sOrT == 4) { net.altStart = atom(u); net.altDelta = delta; }
    } else if (sOrT == 1) { net.altStart = atom(v); net.altDelta = delta; }
    else if (sOrT == 4) net.altEnd = atom(u);
  }
  return f;
}

inline int findBase(int u, std::vector<int>& base) {
  int* bp = base.data();
  int p = bp[u];
  if (p == NO_VERTEX) return NO_VERTEX;
  if (p == BLOSSOM_BASE) return u;
  int r = p;
  while (bp[r] != BLOSSOM_BASE && bp[r] != NO_VERTEX) r = bp[r];
  const int res = (bp[r] == NO_VERTEX) ? NO_VERTEX : r;
  while (u != r) {
    const int nxt = bp[u];
    bp[u] = res;
    u = nxt;
  }
  return res;
}

inline void pathToSInto(int x, std::vector<SE>& sw, std::vector<int>& base, std::vector<int>& path) {
  path.clear();
  path.push_back(x);
  while (x != 0) {
    x = findBase(sw[x].first, base);
    path.push_back(x);
    if (path.size() > 100000) throw std::runtime_error("inchi-bns: path");
  }
}

struct SearchState {
  std::vector<SE> sw;
  std::vector<int> base, tree, scanQ;
  std::vector<int> pu, pv;
  int initSize = 0;
};

inline int makeBlossom(Network& net, SearchState& st, int u, int v, int iuv, int bu, int bv) {
  auto& sw = st.sw;
  auto& base = st.base;
  auto& tree = st.tree;
  auto& scanQ = st.scanQ;
  pathToSInto(bu, sw, base, st.pu);
  pathToSInto(bv, sw, base, st.pv);
  const auto& pu = st.pu;
  const auto& pv = st.pv;
  int i = (int)pu.size() - 1;
  int j = (int)pv.size() - 1;
  while (i >= 0 && j >= 0 && pu[i] == pv[j]) { i -= 1; j -= 1; }
  i += 1;
  int w = pu[i];
  int z = sw[w].first;
  int izw = sw[w].second;
  while (w != 0 && rescap(net, z, w, izw) >= 2) {
    i += 1;
    w = pu[i];
    z = sw[w].first;
    izw = sw[w].second;
  }
  auto mark = [&](int x, int m) { if (tree[x] < m) tree[x] = m; };
  for (int k = i - 1; k >= 0; k -= 1) {
    const int zz = pu[k];
    base[zz] = w;
    base[prim(zz)] = w;
    if (!(tree[prim(zz)] >= TREE_IN_2BLOSS)) {
      sw[prim(zz)] = {prim(v), iuv};
      scanQ.push_back(prim(zz));
      mark(prim(zz), TREE_IN_2BLOSS);
    }
  }
  for (int k = j; k >= 0; k -= 1) {
    const int zz = pv[k];
    base[zz] = w;
    base[prim(zz)] = w;
    if (!(tree[prim(zz)] >= TREE_IN_2BLOSS)) {
      sw[prim(zz)] = {u, iuv};
      scanQ.push_back(prim(zz));
      mark(prim(zz), TREE_IN_2BLOSS);
    }
  }
  if (!(tree[prim(w)] >= TREE_IN_2BLOSS)) {
    sw[prim(w)] = {u, iuv};
    scanQ.push_back(prim(w));
    mark(prim(w), TREE_IN_2BLOSS);
  }
  return w;
}

inline int findPathCap(Network& net, std::vector<SE>& sw, int x, int y, int deltaIn) {
  int delta = deltaIn;
  const int w = sw[y].first;
  const int z = secondVertex(net, sw[y]);
  const int cap = rescapMark(net, w, z, sw[y].second);
  if (cap < delta) delta = cap;
  if (w != x) delta = std::min(findPathCap(net, sw, x, w, delta), delta);
  if (z != y) delta = std::min(findPathCap(net, sw, prim(y), prim(z), delta), delta);
  return delta;
}

inline void pullFlow(Network& net, std::vector<SE>& sw, int x, int y, int delta, int reverse, bool change) {
  const int w = sw[y].first;
  const int z = secondVertex(net, sw[y]);
  const int iwz = sw[y].second;
  if (reverse) {
    if (z != y) pullFlow(net, sw, prim(y), prim(z), delta, 1 - reverse, change);
    augmentEdge(net, w, z, iwz, delta, reverse, change);
    if (w != x) pullFlow(net, sw, x, w, delta, reverse, change);
  } else {
    if (w != x) pullFlow(net, sw, x, w, delta, reverse, change);
    augmentEdge(net, w, z, iwz, delta, reverse, change);
    if (z != y) pullFlow(net, sw, prim(y), prim(z), delta, 1 - reverse, change);
  }
}

}  // namespace restore_detail

inline int balancedNetworkSearchWithState(Network& net, restore_detail::SearchState& st, bool change = true) {
  using namespace restore_detail;
  const int nVerts = (int)net.vertices.size();
  const int n2 = 2 * nVerts + 2;
  if (n2 > st.initSize) {
    st.sw.resize(n2, SE{NO_VERTEX, 0});
    st.base.resize(n2, NO_VERTEX);
    st.tree.resize(n2, TREE_NOT_IN_M);
    st.initSize = n2;
  }
  if ((int)st.scanQ.capacity() < n2) st.scanQ.reserve(n2);
  st.scanQ.clear();
  st.scanQ.push_back(0);
  auto& sw = st.sw;
  auto& base = st.base;
  auto& tree = st.tree;
  auto& scanQ = st.scanQ;
  struct ResetGuard {
    SearchState& s;
    ~ResetGuard() {
      auto* bp = s.base.data();
      auto* tp = s.tree.data();
      auto* sp = s.sw.data();
      for (int x : s.scanQ) {
        const int px = prim(x);
        bp[x] = NO_VERTEX;
        bp[px] = NO_VERTEX;
        tp[x] = TREE_NOT_IN_M;
        tp[px] = TREE_NOT_IN_M;
        sp[x] = SE{NO_VERTEX, 0};
        sp[px] = SE{NO_VERTEX, 0};
      }
    }
  } resetGuard{st};
  base[1] = 0;
  base[0] = BLOSSOM_BASE;
  tree[0] = TREE_IN_1;
  net.notSimple = 0;
  auto mark = [&](int x, int m) { if (tree[x] < m) tree[x] = m; };
  const BnsVertex* verts = net.vertices.data();
  const BnsEdge* edges = net.edges.data();

  auto visitNeighbor = [&](int u, int& bu, int v, int iuv, int rc) -> int {
    if (rc <= 0) return -1;
    if (sw[u].first == v && secondVertex(net, sw[u]) == u) return -1;
    const int bv = findBase(v, base);
    if (bv == NO_VERTEX) {
      scanQ.push_back(v);
      mark(v, TREE_IN_1);
      mark(prim(v), TREE_IN_2);
      sw[v] = {u, iuv};
      base[prim(v)] = v;
      base[v] = BLOSSOM_BASE;
    } else if (tree[prim(v)] >= TREE_IN_2BLOSS &&
               !(sw[prim(u)].first == prim(v) && secondVertex(net, sw[prim(u)]) == prim(u)) && bu != bv) {
      const int w = makeBlossom(net, st, u, v, iuv, bu, bv);
      bu = w;
      if (prim(w) == 1) {
        const int delta = findPathCap(net, sw, 0, 1, 10000);
        pullFlow(net, sw, 0, 1, delta, 0, change);
        return delta;
      }
    }
    return -1;
  };

  for (size_t k = 0; k < scanQ.size(); k += 1) {
    const int u = scanQ[k];
    int bu = findBase(u, base);
    const int iu = u - 2;
    if (iu >= 0) {
      const BnsVertex& vu = verts[iu >> 1];
      if (vu.cap <= 0) continue;
      // neigh == 0: s/t edge
      {
        const int v = u & 1;
        const int iuv = -(v + 1);
        const int f = vu.flow & FLOW_MASK;
        const int rc = !(v & 1) ? f : (vu.cap - f);
        const int res = visitNeighbor(u, bu, v, iuv, rc);
        if (res >= 0) return res;
      }
      // neigh >= 1: graph edges
      const int uBack = u & 1;
      const int* eList = vu.edges.data();
      const int nE = (int)vu.edges.size();
      for (int j = 0; j < nE; j += 1) {
        const int ie = eList[j];
        const BnsEdge& e = edges[ie];
        if (!(e.cap & FLOW_MASK) || e.forbidden) continue;
        const int f = e.flow & FLOW_MASK;
        const int rc = uBack ? f : (e.cap - f);
        if (rc <= 0) continue;
        const int v = (iu ^ (2 * e.n12 + 1)) + 2;
        const int res = visitNeighbor(u, bu, v, ie, rc);
        if (res >= 0) return res;
      }
    } else {
      const int uBit = u & 1;
      for (int i = 0; i < nVerts; i += 1) {
        const BnsVertex& vi = verts[i];
        if (!(vi.cap & FLOW_MASK)) continue;
        const int f = vi.flow & FLOW_MASK;
        const int rc = uBit ? f : (vi.cap - f);
        if (rc <= 0) continue;
        const int v = 2 * i + 2 + uBit;
        const int iuv = -(v + 1);
        const int res = visitNeighbor(u, bu, v, iuv, rc);
        if (res >= 0) return res;
      }
    }
  }
  return 0;
}

// BalancedNetworkSearch: one augmenting path, breadth first from s. Returns the augmentation (0 when none exists).
// `change` false finds the path and leaves the flows as they were.
inline int balancedNetworkSearch(Network& net, bool change = true) {
  restore_detail::SearchState st;
  return balancedNetworkSearchWithState(net, st, change);
}

// RunBalancedNetworkSearch: up to MAX_ALTP augmentations; their sum.
inline int runBalancedNetworkSearch(Network& net, bool change = true) {
  restore_detail::SearchState st;
  int sum = 0;
  for (int pass = 0; pass < MAX_ALTP; pass += 1) {
    const int delta = balancedNetworkSearchWithState(net, st, change);
    if (delta > 0) sum += std::abs(delta);
    else break;
  }
  return sum;
}

}  // namespace lf::chem::inchi
namespace lf::chem::inchi {

/* ===================================================================== */
/*          inchi-restore.js: the library's structure restoration         */
/* ===================================================================== */

namespace restore_detail {


static const int cnPNPN[][16] = {{1,3,3,1,2,3,0,3,0,0,0,0,0,0,0,0}, {192,3,3,3,3,1,0,0,4,2,0,0,0,0,0,0}, {192,2,2,3,5,1,0,0,4,2,0,2,0,0,0,0}, {192,2,2,2,0,0,0,0,0,0,0,0,0,0,0,0}, {16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNPNP[][16] = {{1,3,3,1,2,3,0,3,0,0,0,0,0,0,0,0}, {192,3,3,3,3,2,0,0,4,1,0,0,0,0,0,0}, {192,2,2,3,5,1,0,1,4,1,0,1,0,0,0,0}, {192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0}, {16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNPN[][16] = {{1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0}, {192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0}, {192,2,2,3,5,1,0,1,4,1,0,1,0,0,0,0}, {192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0}, {16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnPNP[][16] = {{1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0}, {192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0}, {192,1,1,3,5,1,0,0,4,1,0,1,0,0,0,0}, {192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0}, {16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnMNP[][16] = {{1,2,1,2,2,1,0,1,3,1,0,0,0,0,0,0}, {16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnPNM[][16] = {{1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0}, {192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0}, {16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnEN[][16] = {{1,1,0,1,2,1,0,0,0,0,0,0,0,0,0,0}, {192,1,1,2,3,1,0,1,0,0,0,0,0,0,0,0}, {192,1,1,3,4,1,0,0,6,1,0,0,0,0,0,0}, {192,1,1,2,5,1,0,1,0,0,0,0,0,0,0,0}, {1040,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}, {1296,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNMN[][16] = {{1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0}, {192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0}, {192,1,1,3,5,1,0,0,4,1,0,1,0,0,0,0}, {192,1,1,2,0,0,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNE[][16] = {{1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0}, {192,1,1,3,3,1,0,0,5,1,0,0,0,0,0,0}, {192,1,1,2,4,1,0,1,0,0,0,0,0,0,0,0}, {16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNEN[][16] = {{1,2,2,1,2,2,0,2,0,0,0,0,0,0,0,0}, {192,2,2,3,3,1,0,0,4,1,0,0,0,0,0,0}, {192,2,2,3,5,1,0,1,4,1,0,1,0,0,0,0}, {192,1,1,3,6,1,0,0,0,0,0,0,0,0,0,0}, {16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNP[][16] = {{1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0}, {16,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnPN[][16] = {{1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0}, {192,1,1,2,3,1,0,0,0,0,0,0,0,0,0,0}, {16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnNM[][16] = {{1,1,1,1,2,1,0,1,0,0,0,0,0,0,0,0}, {192,1,1,2,3,1,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnMN[][16] = {{1,1,0,1,2,1,0,0,0,0,0,0,0,0,0,0}, {272,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnP_[][16] = {{1,0,0,1,2,1,1,0,0,0,0,0,0,0,0,0}, {16,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnM_[][16] = {{1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnN_[][16] = {{1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
static const int cnMe[][16] = {{1,0,0,3,2,16,0,0,4,16,0,0,0,0,0,0}, {192,16,16,2,3,16,0,16,0,0,0,0,0,0,0,0}, {2064,16,16,1,0,0,0,0,0,0,0,2,0,0,0,0}, {2320,16,0,1,0,0,0,0,0,0,0,0,0,0,0,0}, {2048,0,0,3,1,3,0,0,0,0,0,0,0,0,0,0}};


}  // namespace restore_detail
}  // namespace lf::chem::inchi
namespace lf::chem::inchi {

// the JS `at[i]` atomsFromComponent builds (restoreParsed's one-atom component has the same fields, symbol empty)
struct RestoreAtom {
  int z = 0;
  std::string symbol;
  int valence = 0;
  std::vector<int> neighbor, bondType;
  int chemBondsValence = 0, numH = 0, endpoint = 0;
  std::vector<int> sbOrd;
  int sbCount = 0, pParity = 0, charge = 0, radical = 0;
};

// VAL_AT, the per-atom restore info (pVA)
struct ValAt {
  int cNumValenceElectrons = 0, cPeriodicRowNumber = 0, cPeriodicNumber = 0, cMetal = 0, cMinRingSize = 0;
  int cInitFreeValences = 0, cnListIndex = 0, cInitCharge = 0, cNumBondsToMetal = 0;
  int nCMinusGroupEdge = 0, nCPlusGroupEdge = 0, nTautGroupEdge = 0;
  int cInitFlowToMetal = 0, cInitValenceToMetal = 0, cInitOrigValenceToMetal = 0;
  int cDoNotAddH = 0;   // JS: undefined until getAtomRestoreInfo sets it
};

// TC_GROUP (pTCG)
struct TCGroup {
  int type = 0, ordNum = 0, numEdges = 0, stCap = 0, stFlow = 0, edgesCap = 0, edgesFlow = 0;
  int vertex = -1, forwardEdge = -1, backwardEdge = -1, tgNumH = 0, tgNumMinus = 0;
  int restoreFlags = 0, setMinus = 0;   // set only by FixMobileHRestoredStructure; JS: undefined (read `?? 0`)
};

// what buildRestoreNetwork returns
struct Built {
  Network net;
  std::vector<ValAt> pVA;
  std::vector<TCGroup> pTCG;
  std::vector<int> nGroup;
  int numTGroups = 0, addedCharge = 0, chargeOnAtoms = 0, tgroupCharge = 0;
};

namespace restore_detail {

inline int Z_OF(const std::string& symbol) {
  return lf::chem::inchi::atomicNumberForSym(symbol);
}

}  // namespace restore_detail

inline int elementNumber(const std::string& symbol) { return restore_detail::Z_OF(symbol); }   // Z_OF.get ?? 0
inline std::string elementSymbol(int z) {
  if (z < 1 || z >= kElTableLen - 1) return {};
  return kElTable[elTableIndexForZ(z)].sym;
}

namespace restore_detail {

inline int getElValence(int z, int charge, int k) {
  if (z < 1 || z >= kElTableLen - 1 || charge < -2 || charge > 2 || k < 0 || k >= 5) return 0;
  const auto& e = kElTable[elTableIndexForZ(z)];
  return k < e.valLen[charge + 2] ? e.val[charge + 2][k] : 0;   // `?? 0`
}
inline bool isMetal(int z) {
  return z >= 1 && z < kElTableLen - 1 && (kElTable[elTableIndexForZ(z)].type & 3) != 0;
}
inline int skipAddH(int z) {
  return (z >= 1 && z < kElTableLen - 1) ? kElTable[elTableIndexForZ(z)].doNotAddH : 0;
}

}  // namespace restore_detail

// get_sp_element_type: [type, row].
inline std::pair<int, int> spElementType(int z) {
  int type = 0;
  int row = 0;
  if (z == 1) { type = 1; row = 0; } else if (z == 2) { type = 0; row = 0; }
  else if (z <= 10) { type = z - 1; row = 1; } else if (z <= 18) { type = z - 9; row = 2; }
  else if (z <= 20) { type = z - 17; row = 3; } else if (z <= 30) { type = 0; row = 3; }
  else if (z <= 36) { type = z - 27; row = 3; } else if (z <= 38) { type = z - 35; row = 4; }
  else if (z <= 48) { type = 0; row = 4; } else if (z <= 54) { type = z - 45; row = 4; }
  else if (z <= 56) { type = z - 53; row = 5; } else if (z <= 80) { type = 0; row = 5; }
  else if (z <= 86) { type = z - 77; row = 5; } else if (z <= 88) { type = z - 85; row = 6; }
  else { type = 0; row = 6; }
  return {type == 9 ? 0 : type, row};
}

// ichi_bns.h vertex types
constexpr int VT_ATOM = 0x1;
constexpr int VT_ENDPOINT = 0x2;
constexpr int VT_TGROUP = 0x4;
constexpr int EDGE_FORBIDDEN_MASK = 1;
constexpr int EDGE_FORBIDDEN_TEMP = 2;

namespace restore_detail {

constexpr int VT_C_GROUP = 0x10;
constexpr int VT_SUPER_TGROUP = 0x20;
constexpr int VT_TEMP = 0x40;
constexpr int VT_AUX = 0x80;
constexpr int VT_C_NEGATIVE = 0x100;
constexpr int VT_METAL_GR = 0x800;
constexpr int VT_C_POS = VT_C_GROUP;
constexpr int VT_C_NEG = VT_C_GROUP | VT_C_NEGATIVE;
constexpr int VT_C_POS_C = VT_C_POS | 0x400;
constexpr int VT_C_NEG_C = VT_C_NEG | 0x400;
constexpr int VT_C_POS_M = VT_C_POS | VT_METAL_GR;
constexpr int VT_C_NEG_M = VT_C_NEG | VT_METAL_GR;
constexpr int VT_C_POS_ALL = VT_SUPER_TGROUP | VT_C_GROUP;
constexpr int VT_C_NEG_ALL = VT_C_POS_ALL | VT_C_NEGATIVE;
constexpr int VT_CHRG_STRUCT = VT_AUX | VT_TEMP;
constexpr int VT_YVCONNECTOR = VT_AUX;
inline bool isCGroup(int t) { return (t & VT_C_POS_ALL) == VT_C_GROUP; }
inline bool isMGroup(int t) { return t == VT_METAL_GR; }
inline bool isChrgStruct(int t) { return (t & VT_AUX) != 0 && (t & VT_TEMP) != 0; }

constexpr int N_ = 1;
constexpr int P_ = 2;
constexpr int M_ = 4;
inline int bits(int a, int b = 0, int c = 0, int d = 0) { return ((((((d << 3) | c) << 3) | b) << 3) | a); }

// ichirvr1.c cnList: [type, cap, flow, valence, n1, cap1, forbidden1, flow1, n2, ...]
struct CnEdge { int neigh, cap, forbidden, flow; };
struct CnVertex { int type, cap, flow, valence; std::vector<CnEdge> e; };
struct CnEntry { int len, bits, charge; std::vector<CnVertex> pCN; };

template <size_t R>
inline CnEntry cnEntry(const int (&rows)[R][16], int b, int charge) {
  CnEntry c;
  c.len = (int)R;
  c.bits = b;
  c.charge = charge;
  for (size_t i = 0; i < R; ++i) {
    const int* r = rows[i];
    CnVertex v{r[0], r[1], r[2], r[3], {}};
    for (int k = 0; k < 3; ++k) {
      CnEdge e{r[4 + 4 * k], r[5 + 4 * k], r[6 + 4 * k], r[7 + 4 * k]};
      if (e.neigh) v.e.push_back(e);
    }
    c.pCN.push_back(v);
  }
  return c;
}
inline const std::vector<CnEntry>& CN_LIST() {
  static const std::vector<CnEntry> list = {
      cnEntry(cnPNPN, bits(P_, N_, P_, N_), 0), cnEntry(cnNPNP, bits(N_, P_, N_, P_), 0),
      cnEntry(cnNPN, bits(N_, P_, N_), 0),      cnEntry(cnPNP, bits(P_, N_, P_), 0),
      cnEntry(cnMNP, bits(M_, N_, P_), 0),      cnEntry(cnPNM, bits(P_, N_, M_), 0),
      cnEntry(cnEN, bits(P_ | M_, N_), 0),      cnEntry(cnNMN, bits(N_, M_, N_), 0),
      cnEntry(cnNE, bits(N_, P_ | M_), 0),      cnEntry(cnNEN, bits(N_, M_ | N_, N_), 0),
      cnEntry(cnNP, bits(N_, P_), 0),           cnEntry(cnPN, bits(P_, N_), 0),
      cnEntry(cnNM, bits(N_, M_), 0),           cnEntry(cnMN, bits(M_, N_), 0),
      cnEntry(cnP_, bits(P_), 0),               cnEntry(cnM_, bits(M_), -1),
      cnEntry(cnN_, bits(N_), 0),               cnEntry(cnMe, -1, 0),
  };
  return list;
}

}  // namespace restore_detail

inline const int CN_BITS_MNP = restore_detail::bits(restore_detail::M_, restore_detail::N_, restore_detail::P_);
inline const int CN_BITS_MN = restore_detail::bits(restore_detail::M_, restore_detail::N_);

namespace restore_detail {

constexpr int TREAT_ATOM_AS_METAL = 99;
constexpr int BOND_SINGLE = 1;
constexpr int BOND_DOUBLE = 2;
constexpr int BOND_TRIPLE = 3;
constexpr int BOND_ALTERN = 4;
constexpr int BOND_STEREO = 0x11;   // ichirvrs.h BOND_TYPE_STEREO, replaced before any BNS

// bMayBeACationInMobileHLayer.
inline bool mayBeCation(std::vector<RestoreAtom>& at, std::vector<ValAt>& pVA, int iat, bool mobileH) {
  if (!mobileH || !at[iat].numH) return true;
  int cVal;
  switch (at[iat].z) {
    case 7: case 15: cVal = 4; break;
    case 8: case 16: case 34: case 52: cVal = 3; break;
    default: return true;
  }
  if (at[iat].valence + at[iat].numH <= cVal) {
    for (int n : at[iat].neighbor) {
      if (at[n].valence == 4 && at[n].chemBondsValence == 4 && !at[n].numH && pVA[n].cNumValenceElectrons == 3 &&
          pVA[n].cPeriodicRowNumber == 1)
        return true;
    }
    return false;
  }
  return true;
}

struct ChargeVal { int nValence = 0, nCharge = 0, nValenceOrderingNumber = 0; };

inline int cmpChargeVal(const ChargeVal& a, const ChargeVal& b) {
  int r;
  if ((r = a.nValence - b.nValence)) return r;
  if ((r = std::abs(a.nCharge) - std::abs(b.nCharge))) return r;
  if ((r = b.nCharge - a.nCharge)) return r;
  return a.nValenceOrderingNumber - b.nValenceOrderingNumber;
}

// clean_charge_val; sorts in place (insertion sort, stable) and returns the new length.
inline int cleanChargeValBuf(ChargeVal* cv, int cvSize, std::vector<RestoreAtom>& at, std::vector<ValAt>& pVA, int iat,
                             int isMetalAtom, bool mobileH) {
  const RestoreAtom& a = at[iat];
  const int z = a.z;
  const int numBonds = a.valence;
  const int minValence = a.valence + a.numH;
  const bool tautomeric = a.endpoint != 0;
  const bool fixedHTautomeric = false;   // mobile-H only
  const int doNotAddH = skipAddH(z);
  const int nNumValenceEl = pVA[iat].cNumValenceElectrons;
  const int nPeriod = pVA[iat].cPeriodicRowNumber;
  if (cvSize <= 0) return 0;
  for (int k = 1; k < cvSize; k += 1) {
    for (int j = k; j > 0 && cmpChargeVal(cv[j - 1], cv[j]) > 0; j -= 1) std::swap(cv[j - 1], cv[j]);
  }
  if (isMetalAtom && doNotAddH) return std::min(1, cvSize);
  int nNumEqAbsCharges = 0;
  int j = 0;
  for (int i = 0; i < cvSize && j < (nNumEqAbsCharges ? 3 + nNumEqAbsCharges : 4); i += 1) {
    const ChargeVal c = cv[i];
    if (std::abs(c.nCharge) > 1) continue;
    if (BOND_TRIPLE + BOND_DOUBLE * (minValence - 1) < c.nValence) continue;
    if ((tautomeric || (j && fixedHTautomeric)) && c.nCharge < 0) continue;
    if ((tautomeric || fixedHTautomeric) && c.nCharge > 0) continue;
    if (j && !mayBeCation(at, pVA, iat, mobileH) && c.nCharge > 0) {
      if (i + 1 < cvSize && c.nValence == cv[i + 1].nValence && c.nCharge == -cv[i + 1].nCharge) i += 1;
      continue;
    }
    if (j && !tautomeric && c.nValence == cv[j - 1].nValence && c.nCharge == -cv[j - 1].nCharge) {
      if (nNumValenceEl == 4 && c.nCharge && !nNumEqAbsCharges) {
        cv[j] = c;
        j += 1;
        nNumEqAbsCharges += 1;
      }
      continue;
    }
    if (nNumValenceEl == 5 && nPeriod == 1 && a.numH && j && !mobileH && c.nValence == 5 && !c.nCharge) continue;
    if (j && c.nValence > cv[j - 1].nValence + 1) break;
    cv[j] = c;
    j += 1;
  }
  int len = j;
  if (!nNumEqAbsCharges && numBonds < 3 && len == 4) len -= 1;
  return len;
}
inline int cleanChargeVal(std::vector<ChargeVal>& cv, std::vector<RestoreAtom>& at, std::vector<ValAt>& pVA, int iat,
                          int isMetalAtom, bool mobileH) {
  return cleanChargeValBuf(cv.data(), (int)cv.size(), at, pVA, iat, isMetalAtom, mobileH);
}

// O(1) lookup table from 12-bit ChargeStruct pattern `bits` to CN_LIST() index (-1 if absent)
inline int cnListIndexForBits(int b) {
  static const std::array<int8_t, 4096> lut = [] {
    std::array<int8_t, 4096> t;
    t.fill(-1);
    const auto& list = CN_LIST();
    for (size_t q = 0; q < list.size(); ++q) {
      if (list[q].bits >= 0 && list[q].bits < 4096 && t[list[q].bits] < 0) t[list[q].bits] = (int8_t)q;
    }
    return t;
  }();
  return (b >= 0 && b < 4096) ? (int)lut[b] : -1;
}

// GetAtomRestoreInfo: pVA.cnListIndex, cInitCharge, cInitFreeValences.
inline int getAtomRestoreInfo(std::vector<RestoreAtom>& at, int iat, std::vector<ValAt>& pVA, bool mobileH) {
  RestoreAtom& a = at[iat];
  ValAt& va = pVA[iat];
  const int z = a.z;
  va.cDoNotAddH = skipAddH(z);
  int metalBonds = 0;
  int nonMetalBonds = 0;
  int nToMetal = 0;
  for (int i = 0; i < a.valence; i += 1) {
    const int bt = a.bondType[i];
    const int v = bt <= BOND_TRIPLE ? std::max(BOND_SINGLE, bt) : BOND_SINGLE;
    if (pVA[a.neighbor[i]].cMetal) { nToMetal += 1; metalBonds += v; } else nonMetalBonds += v;
  }
  if (va.cMetal) { metalBonds += nonMetalBonds; nonMetalBonds = 0; nToMetal = a.valence; }
  const int bondsChemValence = metalBonds + nonMetalBonds;
  int altDelta = 0;
  if (a.chemBondsValence > bondsChemValence) {
    if (a.chemBondsValence - bondsChemValence > 1) a.chemBondsValence = bondsChemValence + 1;
    altDelta = a.chemBondsValence - bondsChemValence;
  }
  va.cNumBondsToMetal = nToMetal;
  if (z == 1) return 0;
  const int numH = a.numH;
  const int numBonds = a.valence;
  if (!numBonds && !numH) return 0;
  const int curChemValence = bondsChemValence + altDelta + numH;
  // pSrm->bMetalAddFlower = 1, nMetalInitBondOrder = 1, nMetalMinBondOrder = 0, nMetalInitEdgeFlow = 1
  const int curFixed = curChemValence;
  va.cInitOrigValenceToMetal = metalBonds;
  va.cInitValenceToMetal = metalBonds;
  va.cInitFlowToMetal = metalBonds;   // - nToMetal * nMetalMinBondOrder(0)
  if (va.cMetal) {
    va.cInitFreeValences += altDelta;
    va.cnListIndex = 17 + 1;
    return 0;
  }
  if (!getElValence(z, 0, 0)) {
    va.cInitFreeValences = a.chemBondsValence - a.valence;
    return TREAT_ATOM_AS_METAL;
  }
  ChargeVal cv[32];
  int cvSize = 0;
  const int maxAllowed = BOND_TRIPLE + BOND_DOUBLE * (numBonds - 1) + numH;
  for (int charge = -2; charge <= 2; charge += 1) {
    for (int i = 0; i < 5; i += 1) {
      const int known = getElValence(z, charge, i);
      if (curFixed > known || !known) continue;
      if (maxAllowed < known) continue;
      cv[cvSize++] = ChargeVal{known, charge, i};
    }
  }
  int nSel = cleanChargeValBuf(cv, cvSize, at, pVA, iat, va.cMetal, mobileH);
  if (!nSel) return TREAT_ATOM_AS_METAL;
  int arr[5] = {0, 0, 0, 0, 0};
  int len = 0;
  for (int i = 0; i < nSel && len < 4; i += 1) {
    switch (cv[i].nCharge) {
      case -1: arr[len] |= M_; break;
      case 0: arr[len] |= N_; break;
      case 1: arr[len] |= P_; break;
      default: throw std::runtime_error("inchi-restore: charge state");
    }
    if (!(i + 1 < nSel && cv[i].nValence == cv[i + 1].nValence && cv[i].nCharge &&
          cv[i].nCharge == -cv[i + 1].nCharge))
      len += 1;
  }
  if (!len || len > 4) throw std::runtime_error("inchi-restore: charge states");
  if (len + 1 == nSel && nSel == 4) { len -= 1; nSel -= 1; arr[len] = 0; }
  if (len == 1 && arr[0] == (P_ | M_) && cv[0].nValence + 1 > maxAllowed) {
    arr[len] = N_;
    len += 1;
    cv[nSel] = ChargeVal{cv[nSel - 1].nValence, 0, 0};
  }
  const auto& cnList = CN_LIST();
  for (;;) {
    const int b = bits(arr[0], arr[1], arr[2], arr[3]);
    const int j = cnListIndexForBits(b);
    if (j >= 0) {
      va.cnListIndex = j + 1;
      va.cInitCharge = cnList[j].charge;
      const int free = cv[0].nValence - curFixed;
      if (free < 0) throw std::runtime_error("inchi-restore: free valence");
      va.cInitFreeValences = free;
      return 1;
    }
    if (len > 1 && len + 1 == nSel) { len -= 1; arr[len] = 0; continue; }
    if (nSel == 4) { len -= 1; arr[len] = 0; nSel -= 1; continue; }
    throw std::runtime_error("inchi-restore: no ChargeStruct");
  }
}

// The vertex/edge store the search runs on (inchi-bns.js reads these fields).
inline int newVertex(Network& net, int type = 0) {
  BnsVertex v;
  v.type = type;
  net.vertices.push_back(v);
  return (int)net.vertices.size() - 1;
}
inline int connect(Network& net, int a, int b, int cap, int flow, int forbidden = 0) {
  const int e = (int)net.edges.size();
  BnsEdge ed;
  ed.n1 = std::min(a, b); ed.n12 = a ^ b; ed.cap = cap; ed.flow = flow; ed.cap0 = cap; ed.flow0 = flow;
  ed.forbidden = forbidden;
  net.edges.push_back(ed);
  net.vertices[a].edges.push_back(e);
  net.vertices[b].edges.push_back(e);
  return e;
}
inline void addStCapFlow(BnsVertex& v, int cap, int flow) {
  v.cap += cap; v.flow += flow; v.cap0 = v.cap; v.flow0 = v.flow;
}
inline void addEdgeFlow(Network& net, int edgeCap, int edgeFlow, int e, int src, int dst) {
  BnsEdge& ed = net.edges[e];
  ed.cap += edgeCap; ed.flow += edgeFlow; ed.cap0 = ed.cap; ed.flow0 = ed.flow;
  BnsVertex& d = net.vertices[dst];
  d.cap += edgeCap; d.cap0 = d.cap; d.flow += edgeFlow; d.flow0 = d.flow;
  BnsVertex& s = net.vertices[src];
  s.flow += edgeFlow; s.flow0 = s.flow;
}

// TCGR_TYPE
namespace TCG {
constexpr int Plus0 = 0, Minus0 = 2, Plus_C0 = 4, Minus_C0 = 6, Plus_M0 = 8, Minus_M0 = 10, MeFlower0 = 12,
              MeFlower1 = 13, MeFlower2 = 14, MeFlower3 = 15, Plus = 16, Minus = 17;
}

inline int indexOf(const std::vector<int>& v, int x) {
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i] == x) return (int)i;
  return -1;
}
inline bool includes(const std::vector<int>& v, int x) { return indexOf(v, x) >= 0; }

// The smallest ring through bond `ord` of atom `a` (is_bond_in_Nmax_memb_ring), 0 if none.
inline int minRingThroughBond(std::vector<RestoreAtom>& at, int a, int ord, int max) {
  const int b = at[a].neighbor[ord];
  const int n = (int)at.size();
  int distStack[256];
  int queueStack[256];
  std::vector<int> distHeap, queueHeap;
  int* dist = distStack;
  int* queue = queueStack;
  if (n <= 256) {
    std::memset(distStack, 0, (size_t)n * sizeof(int));
  } else {
    distHeap.assign(n, 0);
    queueHeap.resize(n);
    dist = distHeap.data();
    queue = queueHeap.data();
  }
  int qHead = 0, qTail = 0;
  dist[b] = 1;
  queue[qTail++] = b;
  while (qHead < qTail) {
    const int u = queue[qHead++];
    const int du = dist[u];
    if (du >= max) break;
    for (int w : at[u].neighbor) {
      if (u == b && w == a) continue;
      if (w == a) return du + 1;
      if (!dist[w]) { dist[w] = du + 1; queue[qTail++] = w; }
    }
  }
  return 0;
}

// nTautEndpointEdgeCap.
inline int tautEndpointEdgeCap(std::vector<RestoreAtom>& at, std::vector<ValAt>& pVA, int i) {
  int cap = pVA[i].cInitFreeValences;
  if (pVA[i].cnListIndex > 0) {
    const auto& pCN = CN_LIST()[pVA[i].cnListIndex - 1].pCN;
    cap += pCN[0].cap - pCN[0].flow;
  }
  int excess = 0;
  for (int k : at[i].sbOrd) {
    if (at[i].bondType[k] < BOND_TRIPLE) excess += at[i].bondType[k] - BOND_SINGLE;
  }
  const int bv = (at[i].chemBondsValence - at[i].valence) - excess;
  if (bv < 0) throw std::runtime_error("inchi-restore: endpoint cap");
  return cap + bv;
}

// Edge indices of a vertex that `forbid` marks, as ForbidCarbonChargeEdges & co. return.
inline std::vector<int> forbidEdges(Network& net, const std::vector<int>& list, int mask) {
  std::vector<int> out;
  for (int e : list) {
    if (e >= 0 && !(net.edges[e].forbidden & mask)) { net.edges[e].forbidden |= mask; out.push_back(e); }
  }
  return out;
}
inline void unforbid(Network& net, const std::vector<int>& list, int mask) {
  for (int e : list) net.edges[e].forbidden &= ~mask;
}

}  // namespace restore_detail

// RestoreAtomMakeBNS's network for one component: GetAtomRestoreInfo, nCountBnsSizes, nAddSuperCGroups,
// AllocateAndInitTCGBnStruct, AddTGroups2TCGBnStruct and AddCGroups2TCGBnStruct.
inline Built buildRestoreNetwork(std::vector<RestoreAtom>& at, const std::vector<MobileGroup>& groups, int totalCharge,
                                 bool mobileH = true) {
  using namespace restore_detail;
  const int n = (int)at.size();
  for (int i = 0; i < n; i += 1) {
    if (at[i].valence < 0 || at[i].valence > (int)at[i].neighbor.size() || at[i].valence > (int)at[i].bondType.size()) {
      throw std::runtime_error("inchi-restore: atom valence exceeds neighbor or bondType size");
    }
    for (int nb : at[i].neighbor) {
      if (nb < 0 || nb >= n) throw std::runtime_error("inchi-restore: neighbor index out of range");
    }
  }
  std::vector<ValAt> pVA;
  pVA.reserve(n);
  for (const auto& a : at) {
    const auto tr = spElementType(a.z);
    ValAt v;
    v.cNumValenceElectrons = tr.first - 1;
    v.cPeriodicRowNumber = tr.second;
    v.cPeriodicNumber = a.z;
    v.cMetal = isMetal(a.z) ? 1 : 0;
    pVA.push_back(v);
  }
  for (int i = 0; i < n; i += 1) {
    if (pVA[i].cMetal && (at[i].pParity || at[i].sbCount)) pVA[i].cMetal = 0;   // bStereoRemovesMetalFlag = 0: no
    if (at[i].valence == 2 && !at[i].numH) pVA[i].cMinRingSize = minRingThroughBond(at, i, 0, 99);
  }
  for (int i = 0; i < n; i += 1) {
    if (pVA[i].cMetal && at[i].valence) throw std::runtime_error("inchi-restore: a metal bonded in a molecule is not ported");
  }
  int chargeOnAtoms = 0;
  bool moreMetals = false;
  for (int i = 0; i < n; i += 1) {
    pVA[i].cInitFreeValences = 0;
    const int r = getAtomRestoreInfo(at, i, pVA, mobileH);
    if (r == TREAT_ATOM_AS_METAL && !pVA[i].cMetal) moreMetals = true;
    chargeOnAtoms += pVA[i].cInitCharge;
  }
  if (moreMetals) throw std::runtime_error("inchi-restore: an atom the library treats as a metal is not ported");

  // ---- nCountBnsSizes
  const auto& cnList = CN_LIST();
  std::vector<TCGroup> pTCG;
  pTCG.reserve(groups.size() + 8);
  auto registerG = [&](int type, int ord, int vcap, int vflow, int ecap, int eflow, int nEdges) {
    int i = -1;
    for (size_t q = 0; q < pTCG.size(); ++q)
      if (pTCG[q].type == type && pTCG[q].ordNum == ord) { i = (int)q; break; }
    int created = 0;
    if (i < 0) {
      TCGroup g;
      g.type = type;
      g.ordNum = ord;
      pTCG.push_back(g);
      i = (int)pTCG.size() - 1;
      created = i + 1;
    }
    TCGroup& g = pTCG[i];
    g.numEdges += nEdges; g.stCap += vcap; g.stFlow += vflow; g.edgesCap += ecap; g.edgesFlow += eflow;
    return created;
  };
  int tgroupCharge = 0;
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& g = groups[i];
    const int stCap = parse_detail::checkedAddInt(g.hydrogens, g.minus);
    const int r = registerG(VT_TGROUP, (int)i + 1, stCap, 0, 0, 0, (int)g.endpoints.size());
    tgroupCharge = parse_detail::checkedSubInt(tgroupCharge, g.minus);
    if (r > 0) { pTCG[r - 1].tgNumH = g.hydrogens; pTCG[r - 1].tgNumMinus = g.minus; }
  }
  for (int i = 0; i < n; i += 1) {
    if (pVA[i].cnListIndex) {
      const CnEntry& cn = cnList[pVA[i].cnListIndex - 1];
      if (cn.bits != -1) {
        for (const auto& v : cn.pCN) {
          for (const auto& e : v.e) {
            const int nt = cn.pCN[e.neigh - 1].type;
            if (isCGroup(nt)) {
              if (registerG(nt, 0, 0, 0, e.cap, e.flow, 1) > 0) registerG(nt, 0, 0, 0, 0, 0, 1);
            }
            if (isCGroup(v.type)) {
              if (registerG(v.type, 0, 0, 0, e.cap, e.flow, 1) > 0) registerG(v.type, 0, 0, 0, 0, 0, 1);
            }
          }
          if (v.type & VT_ATOM) continue;
          if (isChrgStruct(v.type)) continue;
          if (!isCGroup(v.type)) throw std::runtime_error("inchi-restore: ChargeStruct vertex");
          registerG(v.type, 0, v.cap, v.flow, 0, 0, 0);
        }
      }
    }
    // JS: `continue` on a metal ChargeStruct skips the endpoint registration below
    if (pVA[i].cnListIndex && cnList[pVA[i].cnListIndex - 1].bits == -1) continue;
    if (at[i].endpoint < 0) throw std::runtime_error("inchi-restore: an endpoint of no tautomeric group");
    if (at[i].endpoint) {
      registerG(VT_TGROUP, at[i].endpoint, 0, 0, tautEndpointEdgeCap(at, pVA, i), 0, 0);
    }
  }
  const int numTGroups = (int)groups.size();

  // ---- nAddSuperCGroups
  std::vector<int> nGroup(18, -1);
  for (size_t i = 0; i < pTCG.size(); ++i) {
    const TCGroup& g = pTCG[i];
    if (g.type & VT_TGROUP) continue;
    int k;
    if (g.type == VT_C_POS) k = TCG::Plus0;
    else if (g.type == VT_C_NEG) k = TCG::Minus0;
    else if (g.type == VT_C_POS_C) k = TCG::Plus_C0;
    else if (g.type == VT_C_NEG_C) k = TCG::Minus_C0;
    else if (g.type == VT_C_POS_M) k = TCG::Plus_M0;
    else if (g.type == VT_C_NEG_M) k = TCG::Minus_M0;
    else throw std::runtime_error("inchi-restore: group type");
    nGroup[k] = (int)i;
  }
  if (nGroup[TCG::Plus0] >= 0 || nGroup[TCG::Plus_C0] >= 0 || nGroup[TCG::Plus_M0] >= 0) {
    nGroup[TCG::Plus] = registerG(VT_C_POS_ALL, 0, 0, 0, 0, 0, 1) - 1;
  }
  if (nGroup[TCG::Minus0] >= 0 || nGroup[TCG::Minus_C0] >= 0 || nGroup[TCG::Minus_M0] >= 0) {
    nGroup[TCG::Minus] = registerG(VT_C_NEG_ALL, 0, 0, 0, 0, 0, 1) - 1;
  }

  // ---- AllocateAndInitTCGBnStruct: atoms and bonds
  Network net;
  net.vertices.reserve(n * 2 + pTCG.size() + 16);
  net.edges.reserve(n * 3 + 32);
  for (int i = 0; i < n; i += 1) {
    const int v = newVertex(net, VT_ATOM);
    net.vertices[v].cap = net.vertices[v].cap0 = (at[i].chemBondsValence - at[i].valence) + pVA[i].cInitFreeValences;
    net.vertices[v].edges.reserve(at[i].valence + 2);
    net.vertices[v].edges.assign(at[i].valence, -1);
  }
  for (int i = 0; i < n; i += 1) {
    int stFlow = 0;
    for (int j = 0; j < at[i].valence; j += 1) {
      const int nb = at[i].neighbor[j];
      if (nb < 0 || nb >= n) throw std::runtime_error("inchi-restore: neighbor index out of range");
      if (at[i].bondType[j] != BOND_SINGLE && at[i].bondType[j] != BOND_DOUBLE && at[i].bondType[j] != BOND_TRIPLE) {
        at[i].bondType[j] = BOND_SINGLE;
      }
      if (nb > i) {
        const int k = indexOf(at[nb].neighbor, i);
        if (k < 0 || k >= (int)net.vertices[nb].edges.size())
          throw std::runtime_error("inchi-restore: asymmetric neighbor list");
        const int flow = at[i].bondType[j] - 1;
        int forbidden = 0;
        if (at[i].bondType[j] == BOND_DOUBLE && includes(at[i].sbOrd, j)) forbidden = EDGE_FORBIDDEN_MASK;
        const int e = (int)net.edges.size();
        BnsEdge ed;
        ed.n1 = i; ed.n12 = i ^ nb; ed.cap = 2; ed.flow = flow; ed.cap0 = 2; ed.flow0 = flow; ed.forbidden = forbidden;
        net.edges.push_back(ed);
        net.vertices[i].edges[j] = e;
        net.vertices[nb].edges[k] = e;
        stFlow += flow;
      } else {
        const int e = net.vertices[i].edges[j];
        if (e < 0 || e >= (int)net.edges.size())
          throw std::runtime_error("inchi-restore: missing reciprocal bond edge");
        stFlow += net.edges[e].flow;
      }
    }
    net.vertices[i].flow = net.vertices[i].flow0 = stFlow;
  }

  // ---- AddTGroups2TCGBnStruct
  std::vector<int> tVertex(numTGroups + 1, -1);
  for (auto& g : pTCG) {
    if (!(g.type & VT_TGROUP)) continue;
    if (g.ordNum <= 0) throw std::runtime_error("inchi-restore: invalid tautomeric group ordinal");
    const int v = newVertex(net, g.type);
    net.vertices[v].cap = net.vertices[v].cap0 = g.stCap;
    g.vertex = v;
    if (g.ordNum >= (int)tVertex.size()) tVertex.resize(g.ordNum + 1, -1);
    tVertex[g.ordNum] = v;
  }
  for (int i = 0; i < n; i += 1) {
    if (!at[i].endpoint) continue;
    const int vt = at[i].endpoint > 0 && at[i].endpoint < (int)tVertex.size() ? tVertex[at[i].endpoint] : -1;
    if (vt < 0) throw std::runtime_error("inchi-restore: an endpoint of no tautomeric group");
    BnsVertex& ve = net.vertices[i];
    ve.type |= VT_ENDPOINT;
    int cap = ve.cap - ve.flow;
    cap = std::max(std::min(cap, 2), 0);
    connect(net, i, vt, cap, 0);
    pVA[i].nTautGroupEdge = (int)net.edges.size();
  }

  // ---- AddCGroups2TCGBnStruct
  const int fstCgGroup = numTGroups;
  const int numCg = (int)pTCG.size() - numTGroups;
  int addedCharge = 0;
  if (numCg > 0) {
    const int fstCgVertex = (int)net.vertices.size();
    for (int i = 0; i < numCg; i += 1) {
      TCGroup& g = pTCG[i + fstCgGroup];
      const int v = newVertex(net, g.type);
      addStCapFlow(net.vertices[v], g.stCap, g.stFlow);
      g.vertex = v;
    }
    auto cgVertexOfType = [&](int type) {
      for (int j = 0; j < numCg; j += 1) {
        if (net.vertices[fstCgVertex + j].type == type) return fstCgVertex + j;
      }
      return -1;
    };
    for (int c = 0; c < n; c += 1) {
      if (!pVA[c].cnListIndex) continue;
      const CnEntry& cn = cnList[pVA[c].cnListIndex - 1];
      if (cn.bits == -1) throw std::runtime_error("inchi-restore: metal ChargeStruct");
      const int base = (int)net.vertices.size() - 1;
      int vOfBuf[16];
      std::vector<int> vOfHeap;
      int* vOf = vOfBuf;
      if (cn.len <= 16) {
        for (int q = 0; q < cn.len; ++q) vOfBuf[q] = -1;
      } else {
        vOfHeap.assign(cn.len, -1);
        vOf = vOfHeap.data();
      }
      for (int i1 = 0; i1 < cn.len; i1 += 1) {
        const CnVertex& t = cn.pCN[i1];
        if (!isChrgStruct(t.type)) continue;
        while ((int)net.vertices.size() <= base + i1) newVertex(net, 0);
        const int v = base + i1;
        net.vertices[v].type = t.type;
        addStCapFlow(net.vertices[v], t.cap, t.flow);
        vOf[i1] = v;
      }
      for (int i1 = 0; i1 < cn.len; i1 += 1) {
        const CnVertex& t1 = cn.pCN[i1];
        int pv1 = -1;
        if (t1.type & VT_ATOM) {
          pv1 = c;
          addStCapFlow(net.vertices[c], t1.cap, t1.flow);
        } else if (isCGroup(t1.type)) pv1 = cgVertexOfType(t1.type);
        else if (isChrgStruct(t1.type)) pv1 = vOf[i1];
        if (pv1 < 0) throw std::runtime_error("inchi-restore: ChargeStruct vertex");
        for (const auto& e : t1.e) {
          const CnVertex& t2 = cn.pCN[e.neigh - 1];
          int pv2 = -1;
          if (t2.type & VT_ATOM) {
            pv2 = c;
            addStCapFlow(net.vertices[c], t2.cap, t2.flow);
          } else if (isCGroup(t2.type)) pv2 = cgVertexOfType(t2.type);
          else if (isChrgStruct(t2.type)) pv2 = vOf[e.neigh - 1];
          if (pv2 < 0 || pv1 == pv2) throw std::runtime_error("inchi-restore: ChargeStruct edge");
          const int ie = connect(net, pv1, pv2, e.cap, e.flow, e.forbidden ? EDGE_FORBIDDEN_MASK : 0);
          const int type = isCGroup(net.vertices[pv1].type)   ? net.vertices[pv1].type
                           : isCGroup(net.vertices[pv2].type) ? net.vertices[pv2].type
                                                              : 0;
          if (type) {
            if (type & VT_C_NEGATIVE) pVA[c].nCMinusGroupEdge = ie + 1;
            else pVA[c].nCPlusGroupEdge = ie + 1;
          }
        }
      }
    }
    for (int c = 0; c < n; c += 1) {
      BnsVertex& pv1 = net.vertices[c];
      for (size_t k = 0; k < pv1.edges.size(); k += 1) {
        BnsEdge& edge = net.edges[pv1.edges[k]];
        const int nb = edge.n12 ^ c;
        if (nb > c || !(net.vertices[nb].type & VT_ATOM)) continue;
        const int max = std::min({pv1.cap, net.vertices[nb].cap, 2});
        // JS: at[c].bondType[k] past the bonds is undefined, never BOND_SINGLE
        if (k < at[c].bondType.size() && at[c].bondType[k] == BOND_SINGLE) { edge.cap = max; edge.cap0 = max; }
      }
    }
    // ConnectSuperCGroup(TCG_Plus), (TCG_Minus), then the (+)/(-) connector
    auto superConnect = [&](int superK, std::vector<int> addKs) {
      int i1 = -1;
      int fst = 0;
      if (superK >= 0) {
        i1 = nGroup[superK];
        if (i1 < 0) return 0;
      } else fst = 1;
      std::vector<int> iX{i1};
      for (int k : addKs) {
        const int ixx = nGroup[k];
        if (ixx >= 0 && ixx != i1) iX.push_back(ixx);
      }
      const int numGroups = (int)iX.size() - 1;
      if (numGroups < 1) return 0;
      const int pv0 = newVertex(net, VT_YVCONNECTOR);
      std::vector<int> e0X(numGroups + 1, -1);
      for (int i = fst; i <= numGroups; i += 1) {
        const int e = connect(net, pv0, pTCG[iX[i]].vertex, 0, 0);
        e0X[i] = e;
        if (i) pTCG[iX[i]].forwardEdge = e; else pTCG[iX[i]].backwardEdge = e;
      }
      for (int i = 1; i <= numGroups; i += 1) {
        const TCGroup& g = pTCG[iX[i]];
        const int nDelta = g.stCap - g.edgesCap;
        addEdgeFlow(net, g.edgesCap + nDelta, g.edgesCap - g.edgesFlow, e0X[i], g.vertex, pv0);
      }
      BnsVertex& v0 = net.vertices[pv0];
      if (fst == 0) {
        const int edgeCap = v0.cap;
        const int edgeFlow = v0.cap - v0.flow;
        addEdgeFlow(net, edgeCap, edgeFlow, e0X[0], pv0, pTCG[iX[0]].vertex);
        TCGroup& g = pTCG[iX[0]];
        g.edgesCap += edgeCap; g.edgesFlow += edgeFlow; g.stCap += edgeCap; g.stFlow += edgeFlow;
      } else {
        v0.cap += v0.flow - v0.cap;
        v0.cap0 = v0.cap;
      }
      return numGroups;
    };
    superConnect(TCG::Plus, {TCG::Plus0, TCG::Plus_C0, TCG::Plus_M0});
    superConnect(TCG::Minus, {TCG::Minus0, TCG::Minus_C0, TCG::Minus_M0});
    const int ret3 = superConnect(-1, {TCG::Plus, TCG::Minus});
    const int cgCharge = parse_detail::checkedSubInt(
        parse_detail::checkedSubInt(totalCharge, tgroupCharge), chargeOnAtoms);
    if (ret3 > 0) {
      const int nPM = (int)net.vertices.size() - 1;
      BnsVertex& vPM = net.vertices[nPM];
      const bool hasP = nGroup[TCG::Plus] >= 0;
      const bool hasM = nGroup[TCG::Minus] >= 0;
      int ePlus = -1;
      int eMinus = -1;
      if (vPM.edges.size() == 2 && hasP && hasM) { ePlus = vPM.edges[0]; eMinus = vPM.edges[1]; }
      else if (vPM.edges.size() == 1 && (int)hasP + (int)hasM == 1) {
        if (hasP) ePlus = vPM.edges[0]; else eMinus = vPM.edges[0];
      } else if (hasP || hasM) throw std::runtime_error("inchi-restore: charge connector");
      const int e = ePlus >= 0 ? ePlus : eMinus;
      const int vv = e >= 0 ? (net.edges[e].n12 ^ nPM) : -1;
      if (vv >= 0 && e >= 0) {
        if (cgCharge > 0) { vPM.cap = parse_detail::checkedAddInt(vPM.cap, cgCharge); vPM.cap0 = vPM.cap; }
        if (cgCharge < 0) {
          net.vertices[vv].cap = parse_detail::checkedSubInt(net.vertices[vv].cap, cgCharge);
          net.vertices[vv].cap0 = net.vertices[vv].cap;
          BnsEdge& ed = net.edges[e];
          const int64_t avail = (int64_t)ed.cap - (int64_t)ed.flow + (int64_t)cgCharge;
          if (avail < 0) ed.cap = parse_detail::checkedSubInt(ed.flow, cgCharge);
        }
        addedCharge = cgCharge;
      }
      net.edgePlus = ePlus;
      net.edgeMinus = eMinus;
    }
  }
  Built built;
  built.net = std::move(net);
  built.pVA = std::move(pVA);
  built.pTCG = std::move(pTCG);
  built.nGroup = std::move(nGroup);
  built.numTGroups = numTGroups;
  built.addedCharge = addedCharge;
  built.chargeOnAtoms = chargeOnAtoms;
  built.tgroupCharge = tgroupCharge;
  return built;
}

// RunBnsRestoreOnce (with reusable SearchState).
inline int runBnsRestoreOnceWithState(Network& net, restore_detail::SearchState& st) {
  int total = 0;
  for (;;) {
    int delta = 0;
    for (int pass = 0; pass < MAX_ALTP; pass += 1) {
      const int d = balancedNetworkSearchWithState(net, st, true);
      if (d > 0) delta += d; else break;
    }
    total += delta;
    if (delta <= 0) break;
  }
  return total;
}

inline int runBnsRestoreOnce(Network& net) {
  restore_detail::SearchState st;
  return runBnsRestoreOnceWithState(net, st);
}

namespace restore_detail {

// set_bond_type: a DOUBLE set directly adds to both chem_bonds_valence.
inline void setBondType(std::vector<RestoreAtom>& at, int a, int b, int type, bool adjust = true) {
  const int ia = indexOf(at[a].neighbor, b);
  const int ib = indexOf(at[b].neighbor, a);
  if (ia < 0 || ib < 0) throw std::runtime_error("inchi-restore: set_bond_type on atoms that are not bonded");
  if (adjust && type == BOND_DOUBLE) {
    at[a].chemBondsValence += BOND_DOUBLE - at[a].bondType[ia];
    at[b].chemBondsValence += BOND_DOUBLE - at[b].bondType[ib];
  }
  at[a].bondType[ia] = type;
  at[b].bondType[ib] = type;
}

// The atoms from a to b through a cumulene's middle atoms (a, b adjacent for a plain double bond); empty = JS null.
inline std::vector<int> cumulenePath(std::vector<RestoreAtom>& at, int a, int b) {
  if (includes(at[a].neighbor, b)) return {a, b};
  for (int first : at[a].neighbor) {
    std::vector<int> path{a, first};
    int prev = a;
    int cur = first;
    while (at[cur].valence == 2 && !at[cur].numH && !at[cur].endpoint && path.size() < 22) {
      const int next = at[cur].neighbor[0] == prev ? at[cur].neighbor[1] : at[cur].neighbor[0];
      path.push_back(next);
      if (next == b) return path;
      prev = cur;
      cur = next;
    }
  }
  return {};
}

inline int countOf(const std::vector<int>& v, int x) { return (int)std::count(v.begin(), v.end(), x); }

}  // namespace restore_detail

// The atoms of one parsed InChI component as RestoreAtomConnectionsSetStereo and SetStereoBondTypesFrom0DStereo leave
// them: neighbours in canonical order, every bond single except the isolated stereo double bonds, the fixed
// hydrogens, the mobile groups' endpoints.
inline std::vector<RestoreAtom> atomsFromComponent(const ParsedComponent& comp) {
  using namespace restore_detail;
  const int n = (int)comp.atoms.size();
  if ((int)comp.fixedH.size() < n)
    throw std::runtime_error("inchi-restore: fixedH shorter than atoms");
  std::vector<RestoreAtom> at;
  at.reserve(n);
  for (int i = 0; i < n; ++i) {
    RestoreAtom& a = at.emplace_back();
    a.z = elementNumber(comp.atoms[i]);
    a.symbol = comp.atoms[i];
    a.numH = comp.fixedH[i];
  }
  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(comp.bonds.size());
  for (const auto& p : comp.bonds) {
    if (p.first < 0 || p.first >= n || p.second < 0 || p.second >= n || p.first == p.second)
      throw std::runtime_error("inchi-restore: bond atom index out of range");
    pairs.push_back(p.first < p.second ? p : std::make_pair(p.second, p.first));
  }
  std::sort(pairs.begin(), pairs.end(), [](const std::pair<int, int>& x, const std::pair<int, int>& y) {
    return x.second != y.second ? x.second < y.second : x.first < y.first;
  });
  for (const auto& p : pairs) { at[p.second].neighbor.push_back(p.first); at[p.first].neighbor.push_back(p.second); }
  for (auto& a : at) {
    const int deg = (int)a.neighbor.size();
    for (int i = 1; i < deg; ++i) {
      const int v = a.neighbor[i];
      int j = i - 1;
      while (j >= 0 && a.neighbor[j] > v) {
        a.neighbor[j + 1] = a.neighbor[j];
        --j;
      }
      a.neighbor[j + 1] = v;
    }
    a.valence = deg;
    a.bondType.assign(deg, BOND_SINGLE);
    a.chemBondsValence = deg;
  }
  for (size_t gi = 0; gi < comp.groups.size(); ++gi) {
    for (int e : comp.groups[gi].endpoints) {
      if (e < 0 || e >= n) throw std::runtime_error("inchi-restore: tautomeric group endpoint out of range");
      at[e].endpoint = (int)gi + 1;
    }
  }
  // stereo double bonds (/b): mark both ends, then set the bond types
  for (const auto& sb : comp.stereoBonds) {
    if (sb.a < 0 || sb.a >= n || sb.b < 0 || sb.b >= n || sb.a == sb.b)
      throw std::runtime_error("inchi-restore: stereo bond atom index out of range");
    const std::vector<int> path = cumulenePath(at, sb.a, sb.b);
    if (path.empty()) continue;
    at[sb.a].sbCount += 1;
    at[sb.b].sbCount += 1;
    at[sb.a].sbOrd.push_back(indexOf(at[sb.a].neighbor, path[1]));
    at[sb.b].sbOrd.push_back(indexOf(at[sb.b].neighbor, path[path.size() - 2]));
    const int type = path.size() == 2 ? BOND_STEREO : BOND_DOUBLE;
    for (size_t j = 1; j < path.size(); j += 1) setBondType(at, path[j - 1], path[j], type);
  }
  if (!comp.stereoBonds.empty()) {
    for (int i = 0; i < n; i += 1) {
      const int st = countOf(at[i].bondType, BOND_STEREO);
      const int al = countOf(at[i].bondType, BOND_ALTERN);
      if (st + al > 1 && st) {
        for (int j = 0; j < at[i].valence; j += 1) {
          if (at[i].bondType[j] == BOND_STEREO) setBondType(at, i, at[i].neighbor[j], BOND_ALTERN);
        }
      }
    }
    for (int i = 0; i < n; i += 1) {
      const int st = countOf(at[i].bondType, BOND_STEREO);
      const int al = countOf(at[i].bondType, BOND_ALTERN);
      if (!st && al) at[i].chemBondsValence += 1;
      else if (st == 1) {
        for (int j = 0; j < at[i].valence; j += 1) {
          if (at[i].bondType[j] == BOND_STEREO) {
            const int nb = at[i].neighbor[j];
            setBondType(at, i, nb, BOND_DOUBLE, false);
            at[i].chemBondsValence += 1;
            at[nb].chemBondsValence += 1;
          }
        }
      } else if (st + al) throw std::runtime_error("inchi-restore: stereo bond types");
    }
  }
  for (const auto& sc : comp.stereoCentres) {
    if (sc.atom < 0 || sc.atom >= n)
      throw std::runtime_error("inchi-restore: stereo centre atom index out of range");
  }
  return at;
}

// RunBnsRestore1's first part: the forbidden-edge passes, then the search proper.
inline void restoreBonds(Built& built, std::vector<RestoreAtom>& at) {
  using namespace restore_detail;
  Network& net = built.net;
  auto& pVA = built.pVA;
  auto& pTCG = built.pTCG;
  auto& nGroup = built.nGroup;
  std::vector<int> carbon;
  for (int k : {TCG::Plus_C0, TCG::Minus_C0}) {
    const int g = nGroup[k];
    if (g >= 0) carbon.push_back(pTCG[g].forwardEdge);
  }
  const std::vector<int> carbonEdges = forbidEdges(net, carbon, EDGE_FORBIDDEN_TEMP);
  restore_detail::SearchState st;
  const auto& cnList = CN_LIST();
  for (int ring : {6, 8}) {
    std::vector<int> list;
    for (size_t i = 0; i < at.size(); ++i) {
      const RestoreAtom& a = at[i];
      if (a.valence == 2 && !a.numH && !a.endpoint && pVA[i].cNumValenceElectrons == 5 &&
          pVA[i].cPeriodicRowNumber == 1 && pVA[i].nCPlusGroupEdge > 0 && pVA[i].cnListIndex > 0 &&
          cnList[pVA[i].cnListIndex - 1].bits == CN_BITS_MNP && pVA[i].cMinRingSize && pVA[i].cMinRingSize <= ring)
        list.push_back(pVA[i].nCPlusGroupEdge - 1);
    }
    const std::vector<int> nplus = forbidEdges(net, list, EDGE_FORBIDDEN_TEMP);
    if (!nplus.empty()) {
      runBnsRestoreOnceWithState(net, st);
      unforbid(net, nplus, EDGE_FORBIDDEN_TEMP);
    }
  }
  if (!carbonEdges.empty()) {
    runBnsRestoreOnceWithState(net, st);
    unforbid(net, carbonEdges, EDGE_FORBIDDEN_TEMP);
  }
  runBnsRestoreOnceWithState(net, st);
}

// CopyBnsToAtom: bond orders, charges and the mobile groups' H and (-) onto the atoms.
inline void copyBnsToAtom(Built& built, std::vector<RestoreAtom>& at, bool allowZeroBondOrder = true) {
  Network& net = built.net;
  auto& pVA = built.pVA;
  auto& pTCG = built.pTCG;
  const int n = (int)at.size();
  for (int i = 0; i < n; i += 1) {
    const BnsVertex& pv = net.vertices[i];
    int cbv = 0;
    for (int j = 0; j < at[i].valence; j += 1) {
      int order = net.edges[pv.edges[j]].flow + 1;
      if (!allowZeroBondOrder && !order) order = 1;
      cbv += order;
      at[i].bondType[j] = order;
    }
    at[i].chemBondsValence = cbv;
    at[i].charge = pVA[i].cInitCharge;
    if (pVA[i].nCMinusGroupEdge) at[i].charge -= net.edges[pVA[i].nCMinusGroupEdge - 1].flow;
    if (pVA[i].nCPlusGroupEdge) {
      const BnsEdge& e = net.edges[pVA[i].nCPlusGroupEdge - 1];
      at[i].charge += e.cap - e.flow;
    }
    if (pv.cap > pv.flow) at[i].radical = 1 + (pv.cap - pv.flow);
  }
  for (int i = 0; i < built.numTGroups; i += 1) {
    const TCGroup& g = pTCG[i];
    int numH = g.tgNumH;
    int numMinus = g.tgNumMinus;
    const BnsVertex& pv = net.vertices[g.vertex];
    // tg_RestoreFlags (TGRF_MINUS_FIRST = 1) and tg_set_Minus are set only by FixMobileHRestoredStructure
    // (inchi-fixmobh.js); without them the edges are read backwards and no endpoint is chosen for a (-)
    const int minusFirst = g.restoreFlags & 1;
    int vMinus = -2;
    if (g.setMinus > 0 && numMinus > 0) {
      vMinus = g.setMinus - 1;
      numMinus -= 1;
    }
    const int m = (int)pv.edges.size();
    for (int jj = 0; jj < m; jj += 1) {
      const int j = minusFirst ? jj : m - 1 - jj;
      const BnsEdge& e = net.edges[pv.edges[j]];
      const int v1 = e.n1;
      int add = e.flow;
      if (v1 == vMinus) {
        if (add) { at[v1].charge = -1; add -= 1; } else numMinus += 1;
        vMinus = -2;
      }
      if (add > 0) {
        if (numMinus && !at[v1].charge && at[v1].valence == at[v1].chemBondsValence) {
          at[v1].charge -= 1;
          add -= 1;
          numMinus -= 1;
        }
        if (add > 0) { at[v1].numH += add; numH -= add; }
      }
      at[v1].endpoint = i + 1;
    }
    (void)numH;
  }
}

}  // namespace lf::chem::inchi
/* ===================================================================== */
/*          inchi-rdkit.js: what RDKit's MolFromInchi does (cleanUp)       */
/* ===================================================================== */
// What RDKit's MolFromInchi does to the InChI library's restored structure before anyone sees it
// (External/INCHI-API/inchi.cpp, RDKit 2026.03.6): InchiToMol's cleanUp and the _Valence*CleanUp* rules it
// dispatches to, with findAlternatingBonds and SubstructMatch over a query of at most seven atoms re-derived. The S, Cl
// and Br rules are not ported: a structure that would reach one throws, rather than come back unchanged.

namespace lf::chem::inchi {
namespace rdkit_detail {

constexpr int SINGLE = 1;
constexpr int DOUBLE = 2;
constexpr int TRIPLE = 3;
constexpr int UNSPECIFIED = 0;
constexpr int NO_BOND = -1;   // JS: lastBond === null

struct Ctx {
  Mol& mol;
  std::vector<size_t> bondOff;
  std::vector<int> bondAdj;
  int other(int k, int i) const { return mol.bonds[k].a == i ? mol.bonds[k].b : mol.bonds[k].a; }
};

// JS `ctx.mol.bonds[k]` where k may be undefined (an index nothing found): a TypeError there
inline MolBond& bondAt(Ctx& ctx, int k) {
  if (k < 0 || k >= (int)ctx.mol.bonds.size()) throw std::runtime_error("inchi-rdkit: no such bond");
  return ctx.mol.bonds[k];
}
inline int lastOf(const std::vector<int>& path) { return path.empty() ? -1 : path.back(); }

// findAlternatingBonds: depth first from `current` through bonds alternating nextType, then the other of
// SINGLE/DOUBLE, to an atom of element `z` and charge `charge` reached by `endType`, at most `maxLen` bonds. Returns
// the target and fills `path` (a stack, as RDKit pushes it: the bond into the target first, the bond out of the start
// last).
inline int findAlternatingBonds(Ctx& ctx, int current, int z, int charge, int nextType, int endType, int len,
                                int maxLen, int lastBond, std::vector<int>& path, std::vector<uint8_t>& visited) {
  Mol& mol = ctx.mol;
  if (lastBond == NO_BOND) {
    visited.assign(mol.atoms.size(), 0);
    path.clear();
  }
  visited[current] = 1;
  if (lastBond != NO_BOND && mol.atoms[current].z == z && mol.bonds[lastBond].type == endType &&
      mol.atoms[current].charge == charge) {
    if (path.size() == 0 || (int)path.size() > len) {
      path.clear();
      path.push_back(lastBond);
      return current;
    }
    return -1;
  }
  if (maxLen <= len) return -1;
  int target = -1;
  for (size_t idx = ctx.bondOff[current]; idx < ctx.bondOff[current + 1]; ++idx) {
    const int k = ctx.bondAdj[idx];
    const int nb = ctx.other(k, current);
    if (visited[nb]) continue;
    const int type = mol.bonds[k].type;
    if (type == nextType) {
      const int following = nextType == SINGLE ? DOUBLE : SINGLE;
      const int t = findAlternatingBonds(ctx, nb, z, charge, following, endType, len + 1, maxLen, k, path, visited);
      if (t >= 0) target = t;
    } else if (endType != SINGLE && endType != DOUBLE && type == endType) {
      const int t = findAlternatingBonds(ctx, nb, z, charge, UNSPECIFIED, endType, len + 1, 0, k, path, visited);
      if (t >= 0) target = t;
    }
  }
  if (target >= 0) {
    if (lastBond != NO_BOND) path.push_back(lastBond);
    return target;
  }
  return -1;
}

// Flip every bond of a path between SINGLE and DOUBLE (RDKit pops its stack: top first).
inline void flipPath(Ctx& ctx, const std::vector<int>& path) {
  for (int s = (int)path.size() - 1; s >= 0; s -= 1) {
    MolBond& b = ctx.mol.bonds[path[s]];
    b.type = b.type == DOUBLE ? SINGLE : DOUBLE;
  }
}
inline int bondBetween(Ctx& ctx, int x, int y) {
  for (size_t idx = ctx.bondOff[x]; idx < ctx.bondOff[x + 1]; ++idx) {
    const int k = ctx.bondAdj[idx];
    if (ctx.other(k, x) == y) return k;
  }
  return -1;   // JS: undefined
}

struct Query { std::vector<int> atoms; std::vector<std::array<int, 3>> bonds; };

// SubstructMatch(mol, query) with RDKit's defaults (uniquify): the distinct atom sets, each as the first mapping
// found. A query atom matches on atomic number alone, a query bond of UNSPECIFIED type matches any bond.
inline std::vector<std::vector<int>> substructMatches(Ctx& ctx, const Query& query) {
  Mol& mol = ctx.mol;
  const int qn = (int)query.atoms.size();
  std::vector<std::vector<std::pair<int, int>>> qAdj(qn);
  for (const auto& qb : query.bonds) {
    qAdj[qb[0]].push_back({qb[1], qb[2]});
    qAdj[qb[1]].push_back({qb[0], qb[2]});
  }
  std::vector<std::vector<int>> seenKeys;
  std::vector<std::vector<int>> out;
  std::vector<int> map(qn, -1);
  std::vector<uint8_t> used(mol.atoms.size(), 0);
  auto bondOk = [&](int x, int y, int type) {
    const int k = bondBetween(ctx, x, y);
    if (k < 0) return false;
    return type == UNSPECIFIED || mol.bonds[k].type == type;
  };
  std::function<void(int)> extend = [&](int qi) {
    if (qi == qn) {
      std::vector<int> key = map;
      std::sort(key.begin(), key.end());
      if (std::find(seenKeys.begin(), seenKeys.end(), key) == seenKeys.end()) {
        seenKeys.push_back(std::move(key));
        out.push_back(map);
      }
      return;
    }
    for (int t = 0; t < (int)mol.atoms.size(); t += 1) {
      if (used[t] || mol.atoms[t].z != query.atoms[qi]) continue;
      bool ok = true;
      for (const auto& [qj, type] : qAdj[qi]) {
        if (qj < qi && !bondOk(map[qj], t, type)) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      map[qi] = t;
      used[t] = 1;
      extend(qi + 1);
      used[t] = 0;
      map[qi] = -1;
    }
  };
  extend(0);
  return out;
}

// Connected-query unique match helper for valence cleanup queries (qn <= 8, trivial
// automorphism group, anchored at rarest query atomic number such as Sn tag z == 50).
// Returns true iff there is exactly one distinct matched atom set, storing its mapping in `out`.
inline bool substructMatchUnique(Ctx& ctx, const Query& query, std::array<int, 8>& out) {
  const Mol& mol = ctx.mol;
  const int n = (int)mol.atoms.size();
  const int qn = (int)query.atoms.size();
  if (qn <= 0 || qn > 8 || n < qn) return false;

  int root = 0;
  int bestCount = n + 1;
  for (int qi = 0; qi < qn; ++qi) {
    int cnt = 0;
    const int qz = query.atoms[qi];
    for (int t = 0; t < n; ++t) if (mol.atoms[t].z == qz) ++cnt;
    if (cnt == 0) return false;
    if (cnt < bestCount) { bestCount = cnt; root = qi; }
  }

  // Build adjacency and BFS spanning tree of the connected query starting from `root`.
  int qDeg[8]{};
  int qNbr[8][8]{};
  int qBType[8][8]{};
  for (const auto& qb : query.bonds) {
    const int u = qb[0], v = qb[1], bt = qb[2];
    qNbr[u][qDeg[u]] = v; qBType[u][qDeg[u]] = bt; ++qDeg[u];
    qNbr[v][qDeg[v]] = u; qBType[v][qDeg[v]] = bt; ++qDeg[v];
  }
  int order[8]{};
  int posOf[8]{-1, -1, -1, -1, -1, -1, -1, -1};
  int parentIdx[8]{-1, -1, -1, -1, -1, -1, -1, -1};
  int parentBond[8]{};
  int qHead = 0, qTail = 0;
  order[qTail] = root;
  posOf[root] = qTail++;
  while (qHead < qTail) {
    const int u = order[qHead++];
    for (int e = 0; e < qDeg[u]; ++e) {
      const int v = qNbr[u][e];
      if (posOf[v] < 0) {
        order[qTail] = v;
        posOf[v] = qTail;
        parentIdx[qTail] = u;
        parentBond[qTail] = qBType[u][e];
        ++qTail;
      }
    }
  }
  if (qTail != qn) return false;  // disconnected fallback not expected here

  // Precompute back-edges for each BFS depth.
  int backCnt[8]{};
  int backOther[8][8]{};
  int backType[8][8]{};
  for (int d = 1; d < qn; ++d) {
    const int qi = order[d];
    for (int e = 0; e < qDeg[qi]; ++e) {
      const int qj = qNbr[qi][e];
      if (posOf[qj] < d && qj != parentIdx[d]) {
        backOther[d][backCnt[d]] = qj;
        backType[d][backCnt[d]] = qBType[qi][e];
        ++backCnt[d];
      }
    }
  }

  std::vector<uint8_t> used((size_t)n, 0);
  int map[8]{-1, -1, -1, -1, -1, -1, -1, -1};
  std::array<int, 8> firstKey{};
  int foundCount = 0;

  auto bondOk = [&](int x, int y, int type) -> bool {
    const int k = bondBetween(ctx, x, y);
    if (k < 0) return false;
    return type == UNSPECIFIED || mol.bonds[k].type == type;
  };

  auto dfs = [&](auto& self, int d) -> void {
    if (foundCount > 1) return;
    if (d == qn) {
      std::array<int, 8> key{};
      for (int k = 0; k < qn; ++k) {
        const int v = map[k];
        int j = k;
        while (j > 0 && key[j - 1] > v) { key[j] = key[j - 1]; --j; }
        key[j] = v;
      }
      if (foundCount == 0) {
        firstKey = key;
        for (int k = 0; k < qn; ++k) out[k] = map[k];
        foundCount = 1;
      } else {
        bool same = true;
        for (int k = 0; k < qn; ++k) if (key[k] != firstKey[k]) { same = false; break; }
        // Extra edges can give one atom set several embeddings. The original
        // query-order search kept the lexicographically first mapping.
        if (!same) foundCount = 2;
        else if (std::lexicographical_compare(map, map + qn, out.begin(), out.begin() + qn))
          std::copy_n(map, qn, out.begin());
      }
      return;
    }
    const int qi = order[d];
    const int qz = query.atoms[qi];
    const int pAtom = map[parentIdx[d]];
    const int pType = parentBond[d];
    for (size_t idx = ctx.bondOff[pAtom]; idx < ctx.bondOff[pAtom + 1]; ++idx) {
      const MolBond& mb = mol.bonds[ctx.bondAdj[idx]];
      if (pType != UNSPECIFIED && mb.type != pType) continue;
      const int t = mb.a == pAtom ? mb.b : mb.a;
      if (used[t] || mol.atoms[t].z != qz) continue;
      bool ok = true;
      for (int b = 0; b < backCnt[d]; ++b) {
        if (!bondOk(map[backOther[d][b]], t, backType[d][b])) { ok = false; break; }
      }
      if (!ok) continue;
      map[qi] = t;
      used[t] = 1;
      self(self, d + 1);
      used[t] = 0;
      map[qi] = -1;
      if (foundCount > 1) return;
    }
  };

  const int rootZ = query.atoms[root];
  for (int t = 0; t < n && foundCount <= 1; ++t) {
    if (mol.atoms[t].z != rootZ) continue;
    map[root] = t;
    used[t] = 1;
    dfs(dfs, 1);
    used[t] = 0;
    map[root] = -1;
  }
  return foundCount == 1;
}

inline void setBond(Ctx& ctx, int x, int y, int t) { bondAt(ctx, bondBetween(ctx, x, y)).type = t; }

inline bool valence4NCleanUp1(Ctx& ctx, int i) {
  MolAtom& a = ctx.mol.atoms[i];
  if (a.z != 7 || a.charge != -1) return false;
  a.z = 50;
  a.charge = 0;
  std::array<int, 8> q{};
  if (!substructMatchUnique(
          ctx, Query{{6, 7, 50, 7, 7}, {{0, 1, SINGLE}, {1, 2, DOUBLE}, {2, 3, DOUBLE}, {3, 4, SINGLE}, {4, 0, DOUBLE}}},
          q)) {
    a.z = 7;
    a.charge = -1;
    return false;
  }
  const int q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4];
  setBond(ctx, q0, q1, DOUBLE);
  setBond(ctx, q1, q2, SINGLE);
  setBond(ctx, q2, q3, SINGLE);
  setBond(ctx, q3, q4, DOUBLE);
  setBond(ctx, q4, q0, SINGLE);
  a.z = 7;
  a.charge = -1;
  return true;
}

inline bool valence4NCleanUp2(Ctx& ctx, int i) {
  std::vector<int> path;
  std::vector<uint8_t> visited;
  const int t = findAlternatingBonds(ctx, i, 7, 0, DOUBLE, DOUBLE, 0, 1, NO_BOND, path, visited);
  if (t < 0) return false;
  bondAt(ctx, lastOf(path)).type = SINGLE;
  ctx.mol.atoms[i].charge = 0;
  ctx.mol.atoms[t].charge = -1;
  return true;
}

inline bool isN5(Ctx& ctx, int i) {
  const MolAtom& a = ctx.mol.atoms[i];
  int v = 0;
  for (size_t idx = ctx.bondOff[i]; idx < ctx.bondOff[i + 1]; ++idx)
    v += ctx.mol.bonds[ctx.bondAdj[idx]].type;
  v += a.hs;
  return a.z == 7 && a.charge == 0 && v == 5;
}

inline bool valence5NCleanUp6(Ctx& ctx, int i) {
  if (!isN5(ctx, i)) return false;
  MolAtom& a = ctx.mol.atoms[i];
  a.z = 50;
  std::array<int, 8> q{};
  if (!substructMatchUnique(ctx, Query{{6, 6, 50, 6, 6, 7, 6},
                                       {{0, 1, SINGLE}, {1, 2, DOUBLE}, {2, 3, DOUBLE}, {3, 4, UNSPECIFIED},
                                        {4, 5, SINGLE}, {5, 0, DOUBLE}, {2, 6, SINGLE}}},
                            q)) {
    a.z = 7;
    return false;
  }
  setBond(ctx, q[0], q[1], DOUBLE);
  setBond(ctx, q[1], q[2], SINGLE);
  setBond(ctx, q[4], q[5], DOUBLE);
  setBond(ctx, q[5], q[0], SINGLE);
  a.z = 7;
  a.charge = 1;
  return true;
}

inline bool valence5NCleanUp7(Ctx& ctx, int i) {
  std::vector<int> path;
  std::vector<uint8_t> visited;
  const int target = findAlternatingBonds(ctx, i, 8, 0, DOUBLE, DOUBLE, 0, 5, NO_BOND, path, visited);
  if (target < 0) return false;
  if (!isN5(ctx, i)) return false;
  MolAtom& a = ctx.mol.atoms[i];
  a.z = 50;
  std::array<int, 8> q{};
  if (!substructMatchUnique(ctx, Query{{6, 6, 50, 7, 6, 8, 6},
                                       {{0, 1, UNSPECIFIED}, {1, 2, DOUBLE}, {2, 3, DOUBLE}, {3, 4, SINGLE},
                                        {4, 5, SINGLE}, {5, 0, SINGLE}, {2, 6, SINGLE}}},
                            q)) {
    a.z = 7;
    return false;
  }
  setBond(ctx, q[1], q[2], SINGLE);
  flipPath(ctx, path);
  ctx.mol.atoms[target].charge = -1;
  a.z = 7;
  return true;
}

inline bool valence5NCleanUp8(Ctx& ctx, int i) {
  if (!isN5(ctx, i)) return false;
  MolAtom& a = ctx.mol.atoms[i];
  a.z = 50;
  std::array<int, 8> q{};
  if (!substructMatchUnique(
          ctx, Query{{6, 7, 6, 7, 7, 50},
                     {{0, 1, SINGLE}, {1, 2, DOUBLE}, {2, 3, SINGLE}, {3, 4, DOUBLE}, {4, 0, SINGLE}, {5, 0, DOUBLE}}},
          q)) {
    a.z = 7;
    return false;
  }
  setBond(ctx, q[1], q[2], SINGLE);
  setBond(ctx, q[2], q[3], DOUBLE);
  setBond(ctx, q[3], q[4], SINGLE);
  setBond(ctx, q[4], q[0], DOUBLE);
  setBond(ctx, q[5], q[0], SINGLE);
  ctx.mol.atoms[q[1]].charge = -1;
  a.z = 7;
  a.charge = 1;
  return true;
}

inline bool valence5NCleanUp9(Ctx& ctx, int i) {
  if (!isN5(ctx, i)) return false;
  MolAtom& a = ctx.mol.atoms[i];
  a.z = 50;
  std::array<int, 8> q{};
  if (!substructMatchUnique(
          ctx, Query{{6, 7, 7, 6, 6, 50},
                     {{0, 1, SINGLE}, {1, 2, DOUBLE}, {2, 3, SINGLE}, {3, 4, DOUBLE}, {4, 0, SINGLE}, {5, 0, DOUBLE}}},
          q)) {
    a.z = 7;
    return false;
  }
  setBond(ctx, q[0], q[1], DOUBLE);
  setBond(ctx, q[1], q[2], SINGLE);
  setBond(ctx, q[5], q[0], SINGLE);
  ctx.mol.atoms[q[2]].charge = -1;
  a.z = 7;
  a.charge = 1;
  return true;
}

inline bool valence5NCleanUpA(Ctx& ctx, int i) {
  if (!isN5(ctx, i)) return false;
  const int n = (int)ctx.mol.atoms.size();
  bool hasBest = false;   // JS: best === null
  std::vector<int> best;
  std::vector<int> nbrs;
  for (int m0 = 0; m0 < n; ++m0) {
    if (m0 == i || ctx.mol.atoms[m0].z != 7) continue;
    nbrs.clear();
    for (size_t idx = ctx.bondOff[m0]; idx < ctx.bondOff[m0 + 1]; ++idx) {
      const MolBond& mb = ctx.mol.bonds[ctx.bondAdj[idx]];
      if (mb.type != DOUBLE) continue;
      const int m1 = mb.a == m0 ? mb.b : mb.a;
      if (m1 > m0 && m1 != i && ctx.mol.atoms[m1].z == 7) nbrs.push_back(m1);
    }
    if (nbrs.empty()) continue;
    if (nbrs.size() > 1) {
      std::sort(nbrs.begin(), nbrs.end());
      nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }
    for (int m1 : nbrs) {
      ctx.mol.atoms[m0].z = 50;
      ctx.mol.atoms[m1].z = 50;
      std::vector<int> path;
      std::vector<uint8_t> visited;
      const int t = findAlternatingBonds(ctx, i, 50, 0, DOUBLE, DOUBLE, 0, 9, NO_BOND, path, visited);
      if (t >= 0 && (!hasBest || path.size() < best.size())) {
        best = std::move(path);
        hasBest = true;
      }
      ctx.mol.atoms[m0].z = 7;
      ctx.mol.atoms[m1].z = 7;
    }
  }
  if (hasBest && !best.empty()) {
    flipPath(ctx, best);
    ctx.mol.atoms[i].charge = 1;
    return true;
  }
  return false;
}

inline bool valence5NCleanUp1(Ctx& ctx, int i) {
  std::vector<int> path;
  std::vector<uint8_t> visited;
  const int t = findAlternatingBonds(ctx, i, 7, 1, DOUBLE, DOUBLE, 0, 5, NO_BOND, path, visited);
  if (t < 0) return false;
  ctx.mol.atoms[t].charge = 0;
  flipPath(ctx, path);
  ctx.mol.atoms[i].charge = 1;
  return true;
}

inline bool valence5NCleanUp2(Ctx& ctx, int i) {
  std::vector<int> path;
  std::vector<uint8_t> visited;
  const int t = findAlternatingBonds(ctx, i, 7, -1, TRIPLE, SINGLE, 0, 2, NO_BOND, path, visited);
  if (t < 0) return false;
  const int top = lastOf(path);
  MolBond& bond = bondAt(ctx, top);
  bond.type = SINGLE;
  ctx.mol.atoms[bond.a == i ? bond.b : bond.a].charge = -1;
  if (!path.empty()) path.pop_back();
  bondAt(ctx, lastOf(path)).type = DOUBLE;
  ctx.mol.atoms[t].charge = 0;
  return true;
}

inline bool valence5NCleanUp3(Ctx& ctx, int i) {
  std::vector<int> path;
  std::vector<uint8_t> visited;
  const int t = findAlternatingBonds(ctx, i, 7, 0, DOUBLE, DOUBLE, 0, 1, NO_BOND, path, visited);
  if (t < 0) return false;
  std::vector<int> path2;
  std::vector<uint8_t> visited2;
  const int t2 = findAlternatingBonds(ctx, i, 8, 0, DOUBLE, DOUBLE, 0, 1, NO_BOND, path2, visited2);
  if (t2 < 0) {
    ctx.mol.atoms[t].charge = -1;
    bondAt(ctx, lastOf(path)).type = SINGLE;
    ctx.mol.atoms[i].charge = 1;
  }
  return true;
}

inline bool valence5NCleanUp4(Ctx& ctx, int i) {
  std::vector<std::pair<int, int>> found;
  for (size_t idx = ctx.bondOff[i]; idx < ctx.bondOff[i + 1]; ++idx) {
    const int k = ctx.bondAdj[idx];
    const int nb = ctx.other(k, i);
    if (ctx.mol.atoms[nb].z == 14 && ctx.mol.atoms[nb].charge == -1 && ctx.mol.bonds[k].type == DOUBLE) {
      if (found.size() >= 2) return false;
      found.push_back({nb, k});
    }
  }
  if (found.size() != 2) return false;
  for (const auto& [nb, k] : found) {
    ctx.mol.atoms[nb].charge = 0;
    ctx.mol.bonds[k].type = SINGLE;
  }
  return true;
}

inline bool valence5NCleanUp5(Ctx& ctx, int i, int z) {
  std::vector<uint8_t> visited;
  std::vector<int> pathU, pathC;
  const int unchargedO = findAlternatingBonds(ctx, i, z, 0, DOUBLE, DOUBLE, 0, 7, NO_BOND, pathU, visited);
  const int chargedO = findAlternatingBonds(ctx, i, z, 1, DOUBLE, DOUBLE, 0, 7, NO_BOND, pathC, visited);
  if (unchargedO < 0 && chargedO < 0) return false;
  const std::vector<int>& path = unchargedO < 0 ? pathC : pathU;
  if (unchargedO >= 0 && chargedO >= 0) {
    ctx.mol.atoms[chargedO].charge = 0;
    ctx.mol.atoms[chargedO].hs = 0;
  }
  ctx.mol.atoms[i].charge = 1;
  flipPath(ctx, path);
  if (unchargedO >= 0 && chargedO >= 0) ctx.mol.atoms[unchargedO].hs = 1;
  else if (unchargedO >= 0) ctx.mol.atoms[unchargedO].charge = -1;
  else ctx.mol.atoms[chargedO].charge = 0;
  return true;
}

inline bool valence5NCleanUpB(Ctx& ctx, int i) {
  std::vector<int> path;
  std::vector<uint8_t> visited;
  const int t = findAlternatingBonds(ctx, i, 6, 0, DOUBLE, DOUBLE, 0, 1, NO_BOND, path, visited);
  if (t < 0) return false;
  ctx.mol.atoms[t].charge = -1;
  bondAt(ctx, lastOf(path)).type = SINGLE;
  ctx.mol.atoms[i].charge = 1;
  return true;
}

}  // namespace rdkit_detail

// mol = {atoms: [{z, charge, hs, radical}], bonds: [{a, b, type}]}; the bonds in RDKit's order. Rewritten in place.
inline void inchiCleanUp(Mol& mol) {
  using namespace rdkit_detail;
  const int n = (int)mol.atoms.size();
  bool hasTarget = false;
  for (int i = 0; i < n; ++i) {
    const int z = mol.atoms[i].z;
    if (z == 7 || z == 16 || z == 17 || z == 35) { hasTarget = true; break; }
  }
  if (!hasTarget) return;
  Ctx ctx{mol, std::vector<size_t>(mol.atoms.size() + 1, 0), {}};
  for (const auto& b : mol.bonds) {
    if (b.a < 0 || b.a >= n || b.b < 0 || b.b >= n)
      throw std::runtime_error("inchi-rdkit: bond atom index out of range");
    ++ctx.bondOff[b.a];
    ++ctx.bondOff[b.b];
  }
  // Inclusive ends become row starts as we fill backward. Keep the final
  // sentinel and the original visit order, even for repeated endpoints.
  for (size_t i = 1; i < ctx.bondOff.size(); ++i) ctx.bondOff[i] += ctx.bondOff[i - 1];
  ctx.bondAdj.resize(ctx.bondOff.back());
  for (size_t k = mol.bonds.size(); k > 0;) {
    const auto& b = mol.bonds[--k];
    ctx.bondAdj[--ctx.bondOff[b.b]] = (int)k;
    ctx.bondAdj[--ctx.bondOff[b.a]] = (int)k;
  }
  auto valence = [&](int i) {
    int s = 0;
    for (size_t idx = ctx.bondOff[i]; idx < ctx.bondOff[i + 1]; ++idx)
      s += mol.bonds[ctx.bondAdj[idx]].type;
    return s + mol.atoms[i].hs;
  };
  for (int i = 0; i < n; i += 1) {
    MolAtom& atom = mol.atoms[i];
    switch (atom.z) {
      case 7: {
        if (valence(i) == 4) {
          if (valence4NCleanUp1(ctx, i)) continue;
          if (atom.charge == -1 && valence4NCleanUp2(ctx, i)) continue;
          continue;
        }
        if (atom.charge) continue;
        if (valence(i) == 5) {
          (void)(valence5NCleanUp6(ctx, i) || valence5NCleanUp7(ctx, i) || valence5NCleanUp8(ctx, i) ||
                 valence5NCleanUp9(ctx, i) || valence5NCleanUpA(ctx, i) || valence5NCleanUp1(ctx, i) ||
                 valence5NCleanUp2(ctx, i) || valence5NCleanUp3(ctx, i) || valence5NCleanUp4(ctx, i) ||
                 valence5NCleanUp5(ctx, i, 8) || valence5NCleanUp5(ctx, i, 16) || valence5NCleanUp5(ctx, i, 9) ||
                 valence5NCleanUp5(ctx, i, 17) || valence5NCleanUpB(ctx, i));
        }
        break;
      }
      case 17: {
        const int v = valence(i);
        if (v == 8 || v == 5 || v == 3)
          throw std::runtime_error("inchi-rdkit: Cl valence " + std::to_string(v) + " clean-up is not ported");
        break;
      }
      case 16: {
        const int v = valence(i);
        if (v == 7 || v == 8)
          throw std::runtime_error("inchi-rdkit: S valence " + std::to_string(v) + " clean-up is not ported");
        break;
      }
      case 35: {
        if (valence(i) == 3 && atom.charge == 0 && ctx.bondOff[i + 1] - ctx.bondOff[i] == 1 &&
            mol.atoms[ctx.other(ctx.bondAdj[ctx.bondOff[i]], i)].z == 34) {
          mol.bonds[ctx.bondAdj[ctx.bondOff[i]]].type = SINGLE;
        }
        break;
      }
      default:
        break;
    }
  }
}

}  // namespace lf::chem::inchi
// ---------------------------------------------------------------- inchi-order.js
namespace lf::chem::inchi {

// the result of fixMobileHRestored (inchi-fixmobh.js): {at2, byRevrs}
struct FixedComponent { std::vector<RestoreAtom> at2; int byRevrs = 0; };

// The two steps of restoreParsed that re-InChIfy (ported in inchi_fixmobh.h via inchi_norm.h). Each has the JS
// function's arguments and result: fixMobileHRestored(comp, at, built) -> {at2, byRevrs} (the JS also passes
// stereoMarks(comp).sbParity, which a port computes from comp), and restoreProtons(parsed, restored, byRevrs) -> the
// number of bare protons, rewriting `restored` in place. The defaults refuse.
struct RestoreHooks {
  std::function<FixedComponent(const ParsedComponent&, std::vector<RestoreAtom>&, Built&)> fixMobileHRestored =
      [](const ParsedComponent&, std::vector<RestoreAtom>&, Built&) -> FixedComponent {
    throw std::runtime_error("inchi-order: fixMobileHRestored is not ported (inchi-fixmobh.js needs inchi-norm.js)");
  };
  std::function<int(const Parsed&, std::vector<std::vector<RestoreAtom>>&, std::vector<int>&)> restoreProtons =
      [](const Parsed&, std::vector<std::vector<RestoreAtom>>&, std::vector<int>&) -> int {
    throw std::runtime_error("inchi-order: restoreProtons is not ported (inchi-protons.js needs inchi-norm.js)");
  };
};

// The same from parseInchi's structure.
inline Mol restoreParsed(const Parsed& parsed, const RestoreHooks& hooks = RestoreHooks()) {
  if (parsed.layers.count('i')) throw std::runtime_error("inchi-order: an isotopic layer (/i) is not ported");
  // every component restored first: the /p layer's protons are placed after, across all of them
  // (AddProtonAndIsoHBalanceToMobHStruct)
  std::vector<std::vector<RestoreAtom>> restored;
  std::vector<int> byRevrs;
  auto lone = [](int z, int numH, int charge) {
    RestoreAtom a;
    a.z = z;
    a.valence = 0;
    a.neighbor.clear();
    a.bondType.clear();
    a.chemBondsValence = 0;
    a.numH = numH;
    a.endpoint = 0;
    a.charge = charge;
    a.radical = 0;
    return a;
  };
  auto validateStereo = [](const ParsedComponent& comp, int n) {
    for (const auto& sb : comp.stereoBonds) {
      if (sb.a < 0 || sb.a >= n || sb.b < 0 || sb.b >= n || sb.a == sb.b)
        throw std::runtime_error("inchi-restore: stereo bond atom index out of range");
    }
    for (const auto& sc : comp.stereoCentres) {
      if (sc.atom < 0 || sc.atom >= n)
        throw std::runtime_error("inchi-restore: stereo centre atom index out of range");
    }
  };
  for (const ParsedComponent& comp : parsed.components) {
    const int n = (int)comp.atoms.size();
    if (n == 0) {
      // a component of hydrogens only (H2, a hydride): InChI's connection table holds ONE hydrogen atom, carrying
      // the rest as its hydrogens
      if (comp.hydrogens < 1) throw std::runtime_error("inchi-order: an empty component");
      validateStereo(comp, 0);
      restored.push_back({lone(1, comp.hydrogens - 1, comp.charge)});
      byRevrs.push_back(0);
      continue;
    }
    if (n == 1) {
      if (comp.fixedH.empty()) throw std::runtime_error("inchi-restore: fixedH shorter than atoms");
      validateStereo(comp, 1);
      restored.push_back({lone(elementNumber(comp.atoms[0]), comp.fixedH[0], comp.charge)});
      byRevrs.push_back(0);
      continue;
    }
    std::vector<RestoreAtom> at = atomsFromComponent(comp);
    Built built = buildRestoreNetwork(at, comp.groups, comp.charge);
    restoreBonds(built, at);
    // NormalizeAndCompare: the restored component re-InChIfied and compared (the seam)
    FixedComponent fixed = hooks.fixMobileHRestored(comp, at, built);
    // a component's charge the network could not place (it is left as a radical) is what MoveRadToAtomsAddCharges
    // moves onto atoms: not ported
    int placed = 0;
    for (const auto& a : fixed.at2) placed += a.charge;
    if (placed != comp.charge - fixed.byRevrs) {
      throw std::runtime_error(
          "inchi-order: a charge the restoration leaves as a radical (MoveRadToAtomsAddCharges) is not ported");
    }
    restored.push_back(std::move(fixed.at2));
    byRevrs.push_back(fixed.byRevrs);
  }
  const int bareProtons = hooks.restoreProtons(parsed, restored, byRevrs);   // the seam
  Mol mol;
  std::vector<MolAtom>& atoms = mol.atoms;
  std::vector<MolBond>& bonds = mol.bonds;
  std::vector<int> pendingH;
  for (size_t c = 0; c < parsed.components.size(); ++c) {
    const ParsedComponent& comp = parsed.components[c];
    std::vector<RestoreAtom>& out = restored[c];
    const int offset = (int)atoms.size();
    const int n = (int)out.size();
    for (int i = 0; i < n; i += 1) atoms.push_back(MolAtom{out[i].z, out[i].charge, out[i].numH, out[i].radical});
    if (n == 1) continue;
    for (int i = 0; i < n; i += 1) {
      for (size_t k = 0; k < out[i].neighbor.size(); ++k) {
        const int j = out[i].neighbor[k];
        if (j > i) bonds.push_back(MolBond{offset + i, offset + j, out[i].bondType[k]});
      }
    }
    // A STEREO DOUBLE BOND'S END WITH NO OTHER HEAVY NEIGHBOUR (=N-H) is given its hydrogen as an atom, which
    // RDKit's removeHs keeps because it is the only thing that says which side is which
    for (const auto& sb : comp.stereoBonds) {
      if (sb.parity != "+" && sb.parity != "-") continue;
      const int pairs[2][2] = {{sb.a, sb.b}, {sb.b, sb.a}};
      for (const auto& pr : pairs) {
        const int end = pr[0], partner = pr[1];
        bool other = false;
        for (int x : out[end].neighbor)
          if (x != partner) other = true;
        if (other || !atoms[offset + end].hs) continue;
        pendingH.push_back(offset + end);
      }
    }
  }
  // MakeProtonComponent: an InChI of bare protons (InChI=1S/p+1) restores as H+ atoms
  for (int i = 0; i < bareProtons; i += 1) atoms.push_back(MolAtom{1, 1, 0, 0});
  std::stable_sort(pendingH.begin(), pendingH.end());
  for (int end : pendingH) {
    atoms[end].hs -= 1;
    atoms.push_back(MolAtom{1, 0, 0, 0});
    bonds.push_back(MolBond{end, (int)atoms.size() - 1, 1});
  }
  if (!pendingH.empty())
    std::stable_sort(bonds.begin(), bonds.end(), [](const MolBond& x, const MolBond& y) {
      return x.a != y.a ? x.a < y.a : x.b < y.b;
    });
  return mol;
}

// The InChI library's GetStructFromINCHI for a standard InChI: atoms in canonical order, component after component,
// with bond orders, hydrogens and charges restored, the bonds as RDKit's InchiToMol adds them.
inline Mol restoreInchi(const std::string& inchi, const RestoreHooks& hooks = RestoreHooks()) {
  return restoreParsed(parseInchi(inchi), hooks);
}

// ---- stereo marks

struct StereoCentreMark { int atom = 0; bool plus = false; };
struct DoubleMark { int a = 0, b = 0; bool cis = false, any = false; };
struct StereoMarks { std::vector<StereoCentreMark> centres; std::vector<DoubleMark> doubles; };

// The InChI's stereo as RDKit's tags and double-bond marks on the restored molecule (stereoOfParsed).
inline StereoMarks stereoOfParsed(const Parsed& parsed) {
  StereoMarks out;
  int offset = 0;
  for (const auto& comp : parsed.components) {
    const int n = (int)comp.atoms.size();
    for (const auto& c : comp.stereoCentres) {
      if (c.atom < 0 || c.atom >= n)
        throw std::runtime_error("inchi-order: stereo centre atom index out of range");
      if (c.parity != "+" && c.parity != "-") continue;
      bool plus = c.parity == "+";
      if (comp.inverted) plus = !plus;
      out.centres.push_back(StereoCentreMark{offset + c.atom, plus});
    }
    for (const auto& b : comp.stereoBonds) {
      if (b.a < 0 || b.a >= n || b.b < 0 || b.b >= n || b.a == b.b)
        throw std::runtime_error("inchi-order: stereo bond atom index out of range");
      if (b.parity == "?") {
        out.doubles.push_back(DoubleMark{offset + b.a, offset + b.b, false, true});
        continue;
      }
      if (b.parity != "+" && b.parity != "-") continue;
      out.doubles.push_back(DoubleMark{offset + b.a, offset + b.b, b.parity == "-", false});
    }
    offset += comp.atoms.empty() ? (comp.hydrogens > 0 ? 1 : 0) : n;
  }
  return out;
}
inline StereoMarks stereoOfInchi(const std::string& inchi) { return stereoOfParsed(parseInchi(inchi)); }

namespace order_detail {

inline int indexOf(const std::vector<int>& v, int x) {
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i] == x) return (int)i;
  return -1;
}

inline int permutationParity(const std::vector<int>& from, const std::vector<int>& to) {
  std::vector<int> p;
  for (int x : to) p.push_back(indexOf(from, x));
  int parity = 0;
  std::vector<bool> seen(p.size(), false);
  for (size_t i = 0; i < p.size(); i += 1) {
    if (seen[i]) continue;
    int len = 0;
    for (int j = (int)i; !seen[j]; j = p[j]) {
      seen[j] = true;
      len += 1;
    }
    parity ^= (len - 1) & 1;
  }
  return parity;
}

// Bond directions ('/' '\\' relative to each bond's first atom) that make every stereo double bond cis or trans in
// its higher-numbered neighbours, the way a SMILES writes them; RDKit's legacy perception then labels the bond E or Z
// by CIP, as it does after InchiToMol's assignBondDirs.
inline void setDirections(Graph& graph, const std::vector<DoubleMark>& doubles) {
  if (doubles.empty()) return;
  const int n = (int)graph.atoms.size();
  for (const auto& d : doubles) {
    if (d.a < 0 || d.a >= n || d.b < 0 || d.b >= n || d.a == d.b)
      throw std::runtime_error("inchi-order: stereo bond atom index out of range");
  }
  std::vector<int> deg((size_t)n, 0);
  for (const Bond& b : graph.bonds) {
    if (b.from < 0 || b.from >= n || b.to < 0 || b.to >= n)
      throw std::runtime_error("inchi-order: bond atom index out of range");
    ++deg[(size_t)b.from];
    ++deg[(size_t)b.to];
  }
  std::vector<int> off((size_t)n + 1, 0);
  for (int i = 0; i < n; ++i) off[(size_t)i + 1] = off[(size_t)i] + deg[(size_t)i];
  struct AdjSlot { int nbr, bondIdx; };
  std::vector<AdjSlot> adj((size_t)off[(size_t)n]);
  std::vector<int> cur(off.begin(), off.begin() + n);
  for (size_t k = 0; k < graph.bonds.size(); ++k) {
    const Bond& b = graph.bonds[k];
    adj[(size_t)cur[(size_t)b.from]++] = {b.to, (int)k};
    adj[(size_t)cur[(size_t)b.to]++] = {b.from, (int)k};
  }
  auto findBond = [&](int x, int y) -> int {
    // Scan in reverse to preserve last-writer-wins semantics matching bondOf[key(x,y)] = k.
    for (int p = off[(size_t)x + 1]; p-- > off[(size_t)x];) {
      if (adj[(size_t)p].nbr == y) return adj[(size_t)p].bondIdx;
    }
    throw std::out_of_range("inchi-order: missing bond between stereo neighbours");
  };
  auto flip = [](char d) { return d == '/' ? '\\' : '/'; };
  auto going = [&](int x, int y) -> char {   // direction of the bond read x -> y, or 0 (JS null)
    const Bond& b = graph.bonds[(size_t)findBond(x, y)];
    if (b.direction == 0) return 0;
    return b.from == x ? b.direction : flip(b.direction);
  };
  auto setGoing = [&](int x, int y, char d) {
    Bond& b = graph.bonds[(size_t)findBond(x, y)];
    b.direction = b.from == x ? d : flip(d);
  };
  std::vector<int> sideA, sideB;
  sideA.reserve(8);
  sideB.reserve(8);
  for (auto todo = doubles; !todo.empty();) {
    // a polyene in chain order: two of its bonds marked independently can leave the one between them no choice
    auto next = std::find_if(todo.begin(), todo.end(), [&](const auto& e) {
      for (int end : {e.a, e.b}) {
        for (int p = off[(size_t)end]; p < off[(size_t)end + 1]; ++p)
          if (going(end, adj[(size_t)p].nbr) != 0) return true;
      }
      return false;
    });
    if (next == todo.end()) next = todo.begin();
    const auto d = *next;
    todo.erase(next);
    const int a = d.a, b = d.b;
    const bool cis = d.cis;
    sideA.clear();
    sideB.clear();
    for (int p = off[(size_t)a]; p < off[(size_t)a + 1]; ++p)
      if (adj[(size_t)p].nbr != b) sideA.push_back(adj[(size_t)p].nbr);
    for (int p = off[(size_t)b]; p < off[(size_t)b + 1]; ++p)
      if (adj[(size_t)p].nbr != a) sideB.push_back(adj[(size_t)p].nbr);
    if (sideA.empty() || sideB.empty()) continue;
    const int la = *std::max_element(sideA.begin(), sideA.end());
    const int rb = *std::max_element(sideB.begin(), sideB.end());
    // read each side through a bond that already carries a direction (a conjugated neighbour set it) if there is
    // one; the other neighbour on a side is trans to the higher-numbered one, so the relation flips
    int refA = la, refB = rb;
    for (int x : sideA)
      if (going(x, a) != 0) {
        refA = x;
        break;
      }
    for (int x : sideB)
      if (going(b, x) != 0) {
        refB = x;
        break;
      }
    const bool want = cis != ((refA != la) != (refB != rb));   // cis between refA and refB
    const char da = going(refA, a);
    const char db = going(b, refB);
    if (da == 0 && db == 0) {
      setGoing(refA, a, '/');
      setGoing(b, refB, want ? '\\' : '/');
    } else if (da != 0 && db == 0) {
      setGoing(b, refB, want ? flip(da) : da);
    } else if (da == 0) {
      setGoing(refA, a, want ? flip(db) : db);
    } else if ((da == db) == want) {
      throw std::runtime_error("inchi-order: conflicting double-bond directions");
    }
    // each end's other bond too, which may be the one that leads to the next double bond
    for (int x : sideA)
      if (going(x, a) == 0) setGoing(x, a, flip(going(refA, a)));
    for (int x : sideB)
      if (going(b, x) == 0) setGoing(b, x, flip(going(b, refB)));
  }
}

// Each atom's fragment label (smiles.js fragmentsOf): ring perception counts fragments off it.
inline std::vector<int> fragmentLabels(int n, const std::vector<MolBond>& bonds) {
  if (n < 0) throw std::runtime_error("inchi-order: negative atom count");
  std::vector<int> label(n, -1);
  if (n == 0) {
    if (!bonds.empty()) throw std::runtime_error("inchi-order: bond atom index out of range");
    return label;
  }
  std::vector<int> off(n + 1, 0);
  for (const auto& b : bonds) {
    if (b.a < 0 || b.a >= n || b.b < 0 || b.b >= n)
      throw std::runtime_error("inchi-order: bond atom index out of range");
    ++off[b.a + 1];
    ++off[b.b + 1];
  }
  for (int i = 0; i < n; ++i) off[i + 1] += off[i];
  std::vector<int> adj(off[n]);
  std::vector<int> cur(off.begin(), off.begin() + n);
  for (const auto& b : bonds) {
    adj[cur[b.a]++] = b.b;
    adj[cur[b.b]++] = b.a;
  }
  std::vector<int> stack;
  stack.reserve(n);
  int next = 0;
  for (int i = 0; i < n; i += 1) {
    if (label[i] >= 0) continue;
    label[i] = next;
    stack.push_back(i);
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      for (int idx = off[u]; idx < off[u + 1]; ++idx) {
        const int w = adj[idx];
        if (label[w] < 0) {
          label[w] = next;
          stack.push_back(w);
        }
      }
    }
    next += 1;
  }
  return label;
}

inline const std::string& upperSymbol(int z) {   // ELEMENT_SYMBOLS[z - 1].toUpperCase()
  const auto& s = lf::elementSymbols();
  if (z < 1 || z > (int)s.size()) throw std::runtime_error("Cannot read properties of undefined (reading 'toUpperCase')");
  return s[z - 1];
}

inline int permutationParitySmall(const int* from, const int* to, int len) {
  int p[8];
  for (int i = 0; i < len; ++i) {
    int pos = -1;
    for (int j = 0; j < len; ++j) if (from[j] == to[i]) { pos = j; break; }
    p[i] = pos;
  }
  int parity = 0;
  uint8_t seen[8] = {};
  for (int i = 0; i < len; ++i) {
    if (seen[i]) continue;
    int clen = 0;
    for (int j = i; !seen[j]; j = p[j]) {
      seen[j] = 1;
      ++clen;
    }
    parity ^= (clen - 1) & 1;
  }
  return parity;
}

}  // namespace order_detail

// RDKit tags (CHI_CW 1, CHI_CCW 2) for the centres; neighbour order = RDKit's around each atom.
inline std::vector<int> tagsFor(const Mol& mol, const std::vector<StereoCentreMark>& centres) {
  const int n = (int)mol.atoms.size();
  std::vector<int> tags(n, 0);
  if (centres.empty()) return tags;
  std::vector<int> slot(n, -1);
  int nSlots = 0;
  for (const auto& c : centres) {
    if (c.atom < 0 || c.atom >= n)
      throw std::runtime_error("inchi-order: stereo centre atom index out of range");
    if (slot[c.atom] < 0) slot[c.atom] = nSlots++;
  }
  std::vector<std::vector<int>> around(nSlots);
  for (int s = 0; s < nSlots; ++s) around[s].reserve(4);
  for (const auto& b : mol.bonds) {
    if (b.a < 0 || b.a >= n || b.b < 0 || b.b >= n)
      throw std::runtime_error("inchi-order: bond atom index out of range");
    const int sa = slot[b.a];
    if (sa >= 0) around[sa].push_back(b.b);
    const int sb = slot[b.b];
    if (sb >= 0) around[sb].push_back(b.a);
  }
  for (const auto& c : centres) {
    const int atom = c.atom;
    const auto& nbrs = around[slot[atom]];
    const int deg = (int)nbrs.size();
    const int hasH = mol.atoms[atom].hs == 1 ? 1 : 0;
    const int len = deg + hasH;
    int odd = 0;
    if (len <= 8) {
      int ref[8], sorted[8];
      for (int k = 0; k < deg; ++k) ref[k] = nbrs[k];
      if (hasH) ref[deg] = -1;
      for (int k = 0; k < len; ++k) sorted[k] = ref[k];
      for (int k = 1; k < len; ++k) {
        int v = sorted[k];
        int j = k;
        while (j > 0 && v < sorted[j - 1]) { sorted[j] = sorted[j - 1]; --j; }
        sorted[j] = v;
      }
      odd = order_detail::permutationParitySmall(sorted, ref, len);
    } else {
      std::vector<int> ref = nbrs;
      if (hasH) ref.push_back(-1);   // the implicit H, last in RDKit, lowest in InChI
      std::vector<int> sorted = ref;
      std::stable_sort(sorted.begin(), sorted.end());
      odd = order_detail::permutationParity(sorted, ref);
    }
    // InchiToMol: a three-coordinate centre without a hydrogen (S, P, N+) takes one more swap
    if (deg == 3 && mol.atoms[atom].hs == 0) odd ^= 1;
    const bool cw = c.plus != (odd == 1);
    tags[atom] = cw ? 1 : 2;
  }
  return tags;
}

// RDKit's molecule after InchiToMol's cleanUp and sanitisation, as a View. Rewrites `mol` (inchiCleanUp), as the JS.
inline canon::View rdkitMoleculeOf(Mol& mol, const std::vector<int>* tags = nullptr,
                                   const std::vector<DoubleMark>& doubles = {}) {
  using namespace order_detail;
  inchiCleanUp(mol);
  Graph graph;
  graph.atoms.reserve(mol.atoms.size());
  for (const auto& a : mol.atoms) {
    Atom x;
    x.symbol = upperSymbol(a.z);
    x.element = a.z;
    x.aromatic = false;
    x.charge = a.charge;
    x.isotope = 0;
    x.hasHydrogens = true;
    x.hydrogens = a.hs;
    x.chirality = 0;
    x.mapClass = 0;
    x.bracket = true;
    graph.atoms.push_back(std::move(x));
  }
  graph.bonds.reserve(mol.bonds.size());
  for (const auto& b : mol.bonds) {
    Bond x;
    x.from = b.a;
    x.to = b.b;
    x.order = b.type;
    x.direction = 0;
    x.ring = false;
    graph.bonds.push_back(x);
  }
  graph.writtenNeighbours.assign(mol.atoms.size(), {});
  graph.components = fragmentLabels((int)mol.atoms.size(), mol.bonds);
  rdkitCleanUp(graph);
  bool hasAny = false;
  if (!doubles.empty()) {
    std::vector<DoubleMark> directed;
    directed.reserve(doubles.size());
    for (const auto& d : doubles) {
      if (d.any) hasAny = true;
      else directed.push_back(d);
    }
    if (!directed.empty()) setDirections(graph, directed);
  }
  canon::View view = canon::rdkitViewOfGraph(graph, tags);
  // an undefined ('?') double bond: InchiToMol's STEREOANY, which no perception clears
  if (hasAny) {
    for (const auto& d : doubles) {
      if (!d.any) continue;
      int k = -1;
      for (size_t q = 0; q < graph.bonds.size(); ++q) {
        const Bond& b = graph.bonds[q];
        if ((b.from == d.a && b.to == d.b) || (b.from == d.b && b.to == d.a)) {
          k = (int)q;
          break;
        }
      }
      if (k >= 0) view.m.bonds[view.m.rdOf[k]].stereo = canon::STEREOANY;
    }
  }
  return view;
}

// BioEmu2's names: element + counter, visiting atoms in CanonicalRankAtoms' rank VALUES as indices.
inline std::vector<std::string> bioemu2Names(const canon::View& view) {
  const std::vector<int> ranks = canon::rankMolAtoms(view);
  std::vector<std::string> names(view.m.atoms.size());
  int fastCounts[128] = {};
  std::vector<std::string> extraKeys;
  std::vector<int> extraCounts;
  for (int idx : ranks) {
    const int z = view.m.atoms[idx].element;
    const std::string& el = order_detail::upperSymbol(z);
    int count;
    if (z >= 0 && z < 128) {
      count = ++fastCounts[z];
    } else {
      auto it = std::find(extraKeys.begin(), extraKeys.end(), el);
      if (it == extraKeys.end()) {
        extraKeys.push_back(el);
        extraCounts.push_back(1);
        count = 1;
      } else {
        count = ++extraCounts[it - extraKeys.begin()];
      }
    }
    std::string nm;
    nm.reserve(el.size() + 4);
    nm.append(el);
    nm.append(std::to_string(count));
    names[idx] = std::move(nm);
  }
  // RemoveAllHs: every hydrogen goes, a kept stereo [H] included
  std::vector<std::string> out;
  out.reserve(view.heavyCount);
  for (int i = 0; i < view.heavyCount && i < (int)names.size(); ++i)
    if (view.m.atoms[i].element != 1) out.push_back(std::move(names[i]));
  return out;
}

namespace order_detail {

inline int jsRound(double x) { return (int)std::floor(x + 0.5); }   // Math.round

inline int defaultRadicalValence(int isoZ) {
  switch (isoZ) {
    case 5: return 3;
    case 6: return 4;
    case 7: return 3;
    case 8: return 2;
    case 9: return 1;
    case 14: return 4;
    case 15: return 3;
    case 16: return 2;
    case 17: return 1;
    case 35: return 1;
    case 53: return 1;
    default: return -1;
  }
}

inline bool isLetInchiCount(int z) {
  return z == 6 || z == 7 || z == 8 || z == 9 || z == 17 || z == 35 || z == 53;
}

// RDKit's assignRadicals, for the case MolToInchi reads: a bracket atom of C N O F Cl Br I whose valence (bond orders
// + hydrogens) falls short of the default valence of its isoelectronic neutral element carries radicals.
inline bool hasRadical(const Graph& graph, int i) {
  const Atom& a = graph.atoms[i];
  if (!a.bracket) return false;
  const int dv = defaultRadicalValence(a.element - a.charge);
  if (dv < 0) return false;
  int valence = a.hasHydrogens ? a.hydrogens : 0;
  for (const auto& b : graph.bonds)
    if (b.from == i || b.to == i) valence += jsRound(b.order);
  return valence < dv;
}

}  // namespace order_detail

// The molecule RDKit's MolToInchi hands the InChI library for a SMILES (inchiInput).
struct InputAtom { int z = 0, charge = 0, isotope = 0, implicitH = 0, radical = 0; };
struct InputBond { int a = 0, b = 0, order = 0, begin = 0; };
struct InchiInput { std::vector<InputAtom> atoms; std::vector<InputBond> bonds; Graph graph; canon::View view; };

namespace order_detail {

// MolToInchi's rCleanUp: RDKit's perchlorate [O-][Cl+3]([O-])([O-])O goes back to OCl(=O)(=O)=O before the library
// sees it - every O but the one neutral one double-bonded and neutral, the Cl neutral.
inline void reverseCleanUp(std::vector<InputAtom>& atoms, std::vector<InputBond>& bonds) {
  for (size_t i = 0; i < atoms.size(); ++i) {
    InputAtom& cl = atoms[i];
    if (cl.z != 17 || cl.charge != 3) continue;
    std::vector<InputBond*> around;
    for (auto& b : bonds)
      if (b.a == (int)i || b.b == (int)i) around.push_back(&b);
    std::vector<int> os;
    for (auto* b : around) os.push_back(b->a == (int)i ? b->b : b->a);
    bool allO = os.size() == 4;
    for (int o : os)
      if (atoms[o].z != 8) allO = false;
    if (!allO) continue;
    std::vector<int> neutral;
    for (int o : os)
      if (atoms[o].charge == 0) neutral.push_back(o);
    if (neutral.size() > 1) continue;
    if (neutral.empty()) throw std::runtime_error("inchi-order: a perchlorate with no neutral oxygen is not ported");
    for (size_t k = 0; k < around.size(); ++k) {
      if (os[k] == neutral[0]) continue;
      around[k]->order = 2;
      atoms[os[k]].charge = 0;
    }
    cl.charge = 0;
  }
}

}  // namespace order_detail
inline InchiInput inchiInput(const std::string& smiles) {
  InchiInput in;
  in.graph = parseSmiles(smiles, true);
  in.view = canon::rdkitViewOfGraph(in.graph);
  const size_t nAtoms = in.graph.atoms.size();
  const size_t nBonds = in.graph.bonds.size();
  bool needBondSum = false;
  for (size_t i = 0; i < nAtoms; ++i) {
    const Atom& a = in.graph.atoms[i];
    if (a.bracket && order_detail::isLetInchiCount(a.element) &&
        order_detail::defaultRadicalValence(a.element - a.charge) >= 0) {
      needBondSum = true;
      break;
    }
  }
  std::vector<int> bondOrderSum;
  if (needBondSum) {
    bondOrderSum.assign(nAtoms, 0);
    for (const auto& b : in.graph.bonds) {
      const int ord = order_detail::jsRound(b.order);
      bondOrderSum[b.from] += ord;
      bondOrderSum[b.to] += ord;
    }
  }
  in.atoms.reserve(nAtoms);
  for (size_t i = 0; i < nAtoms; ++i) {
    const Atom& a = in.graph.atoms[i];
    InputAtom x;
    x.z = a.element;
    x.charge = a.charge;
    x.isotope = a.isotope;
    // RDKit hands over its own count where it sees a radical (a bracket atom short of its valence, `[O]`):
    // MolToInchi's getNumRadicalElectrons branch
    bool rad = false;
    if (a.bracket && order_detail::isLetInchiCount(a.element)) {
      const int dv = order_detail::defaultRadicalValence(a.element - a.charge);
      if (dv >= 0) rad = ((a.hasHydrogens ? a.hydrogens : 0) + bondOrderSum[i]) < dv;
    }
    x.implicitH = order_detail::isLetInchiCount(a.element) && !rad
                      ? -1 : (a.hasHydrogens ? a.hydrogens : 0);
    x.radical = 0;
    in.atoms.push_back(x);
  }
  in.bonds.reserve(nBonds);
  for (size_t rd = 0; rd < nBonds; ++rd) {
    const int k = in.view.m.bonds[rd].ours;
    const Bond& b = in.graph.bonds[k];
    const int rdFrom = b.ring && !b.fromOpener ? b.to : b.from;
    const int rdTo = b.ring && !b.fromOpener ? b.from : b.to;
    in.bonds.push_back(InputBond{std::min(rdFrom, rdTo), std::max(rdFrom, rdTo), order_detail::jsRound(b.order), rdFrom});
  }
  order_detail::reverseCleanUp(in.atoms, in.bonds);
  return in;
}

}  // namespace lf::chem::inchi
