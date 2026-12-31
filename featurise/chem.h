// A ligand from its SMILES, as the page builds one: shared/chem - smiles.js (the graph), kekulize.js (integer
// orders, resonance), rings.js (the smallest set of smallest rings), stereo.js (tetrahedral centres),
// geometry-tables.js (lengths and angles), conformer.js (distance bounds, smoothing, embedding, refinement) and
// component.js (sixteen seeded starts, the best kept, named and rounded). Every step in the JavaScript's order and
// arithmetic, its Math through jsmath.h, so the conformer is the page's to the last bit; every refusal in its words.
// canon_rank.h (rdkit-view.js and canon-rank.js) is RDKit's molecule and CanonicalRankAtoms over this graph; the
// component's bond orders are RDKit's perceived types from it.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#ifndef LF_CHEM_SSE2
#if !defined(__CUDACC__) && (defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))))
#define LF_CHEM_SSE2 1
#else
#define LF_CHEM_SSE2 0
#endif
#endif
#include "simd_detect.h"
#if (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || \
    defined(_WIN32) || defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define LF_CHEM_LITTLE_ENDIAN 1
#else
#define LF_CHEM_LITTLE_ENDIAN 0
#endif
#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_CHEM_X86_AVX2
#define LF_CHEM_X86_AVX2 0
#elif !defined(LF_CHEM_X86_AVX2)
#define LF_CHEM_X86_AVX2 1
#endif
#if LF_SIMD_X86_AVX512_CAPABLE && LF_CHEM_X86_AVX2 && !defined(__CUDACC__) && !defined(LF_CHEM_X86_AVX512F)
#define LF_CHEM_X86_AVX512F 1
#elif !defined(LF_CHEM_X86_AVX512F) || !LF_SIMD_X86_AVX512_CAPABLE || !LF_CHEM_X86_AVX2 || defined(__CUDACC__)
#undef LF_CHEM_X86_AVX512F
#define LF_CHEM_X86_AVX512F 0
#endif
#if !(defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && LF_CHEM_LITTLE_ENDIAN)
#undef LF_CHEM_ARM_NEON
#define LF_CHEM_ARM_NEON 0
#elif !defined(LF_CHEM_ARM_NEON)
#define LF_CHEM_ARM_NEON 1
#endif
#if LF_CHEM_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#elif LF_CHEM_SSE2 && !defined(__CUDACC__)
#include <emmintrin.h>
#endif
#if LF_CHEM_ARM_NEON
#include <arm_neon.h>
#endif

#include "ccd.h"
#include "jsmath.h"
#include "tables.h"

namespace lf::chem {

// JavaScript's Math.max / Math.min of two: NaN wins, and +0 is larger than -0
inline double jmax(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return NAN;
  if (a == 0 && b == 0) return std::signbit(a) ? b : a;
  return a > b ? a : b;
}
inline double jmin(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return NAN;
  if (a == 0 && b == 0) return std::signbit(a) ? a : b;
  return a < b ? a : b;
}
inline double hypotOf(const std::vector<double>& v) {   // Math.hypot(...v)
  if (v.empty()) return 0;
  double max = 0;
  bool nan = false;
  for (double x : v) { if (std::isnan(x)) nan = true; else if (std::fabs(x) > max) max = std::fabs(x); }
  if (max == INFINITY) return INFINITY;
  if (nan) return NAN;
  if (max == 0) return 0;
  double sum = 0, compensation = 0;
  for (double x : v) {
    double n = std::fabs(x) / max, summand = n * n - compensation, preliminary = sum + summand;
    compensation = (preliminary - sum) - summand;
    sum = preliminary;
  }
  return std::sqrt(sum) * max;
}

struct Atom {
  std::string symbol;
  int element = 0;
  bool aromatic = false;
  int charge = 0;
  int isotope = 0;
  bool hasHydrogens = false;   // null hydrogens: "derive it"
  int hydrogens = 0;
  int chirality = 0;           // 0 none, 1 "@", 2 "@@"
  int mapClass = 0;
  bool bracket = false;
};
struct Bond {
  int from, to;
  double order;
  char direction = 0;          // '/' or '\\', 0 for none
  bool ring = false;
  bool aromatic = false;
  int label = 0;               // a ring closure's digit (RDKit adds closures in digit order)
  bool fromOpener = false;     // RDKit begins a closure at its opener when the opening digit carried a bond order
  bool hasGeometryOrder = false;
  double geometryOrder = 0;
  double geo() const { return hasGeometryOrder ? geometryOrder : order; }
  int side[2] = {0, 0};        // how the direction marks have it leave its two ends: 1 up, -1 down, 0 unmarked
  int sideAt(int atom) const { return side[atom != from]; }
};
struct Graph {
  std::vector<Atom> atoms;
  std::vector<Bond> bonds;
  std::vector<std::vector<int>> writtenNeighbours;   // bond indices, in the order written
  std::vector<int> components;
};
struct Step { int atom; double order; int bond; };

inline std::vector<std::vector<Step>> adjacency(const Graph& g) {
  const size_t n = g.atoms.size();
  std::vector<std::vector<Step>> lists(n);
  for (size_t i = 0; i < g.bonds.size(); ++i) {
    const int from = g.bonds[i].from, to = g.bonds[i].to;
    if (from < 0 || (size_t)from >= n)
      throw std::runtime_error("adjacency: bond from index out of range");
    if (to < 0 || (size_t)to >= n)
      throw std::runtime_error("adjacency: bond to index out of range");
    lists[(size_t)from].push_back({to, g.bonds[i].order, (int)i});
    lists[(size_t)to].push_back({from, g.bonds[i].order, (int)i});
  }
  return lists;
}

inline int elementIndex(const std::string& symbol) {   // ELEMENT_SYMBOLS.indexOf(symbol)
  const size_t len = symbol.size();
  if (len == 1) {
    switch (symbol[0]) {
      case 'H': return 0;  case 'B': return 4;  case 'C': return 5;  case 'N': return 6;
      case 'O': return 7;  case 'F': return 8;  case 'P': return 14; case 'S': return 15;
      case 'K': return 18; case 'V': return 22; case 'Y': return 38; case 'I': return 52;
      case 'W': return 73; case 'U': return 91; default: break;
    }
  } else if (len == 2) {
    if (symbol[0] == 'C' && symbol[1] == 'L') return 16;
    if (symbol[0] == 'B' && symbol[1] == 'R') return 34;
    if (symbol[0] == 'N' && symbol[1] == 'A') return 10;
    if (symbol[0] == 'M' && symbol[1] == 'G') return 11;
    if (symbol[0] == 'S' && symbol[1] == 'I') return 13;
    if (symbol[0] == 'C' && symbol[1] == 'A') return 19;
    if (symbol[0] == 'F' && symbol[1] == 'E') return 25;
    if (symbol[0] == 'Z' && symbol[1] == 'N') return 29;
    if (symbol[0] == 'S' && symbol[1] == 'E') return 33;
  }
  const auto& s = elementSymbols();
  for (size_t i = 0; i < s.size(); ++i) if (s[i] == symbol) return (int)i;
  return -1;
}

// ---------------------------------------------------------------- kekulize.js
inline int aromaticValenceOf(int element) {
  switch (element) {
    case 5: return 3;   // B
    case 6: return 4;   // C
    case 7: return 3;   // N
    case 8: return 2;   // O
    case 15: return 3;  // P
    case 16: return 2;  // S
    case 33: return 3;  // AS
    case 34: return 2;  // SE
    default: return -1;
  }
}

inline void kekulize(Graph& g) {
  std::vector<int> aromaticBonds;
  aromaticBonds.reserve(g.bonds.size());
  for (size_t i = 0; i < g.bonds.size(); ++i) if (g.bonds[i].order == 1.5) aromaticBonds.push_back((int)i);
  if (aromaticBonds.empty()) return;
  for (int i : aromaticBonds) g.bonds[i].aromatic = true;
  const size_t n = g.atoms.size();
  std::vector<int> inAromatic;                 // a Set, in insertion order
  inAromatic.reserve(std::min(n, aromaticBonds.size() * 2));
  std::vector<uint8_t> seen(n, 0);
  for (int i : aromaticBonds)
    for (int a : {g.bonds[i].from, g.bonds[i].to}) if (!seen[a]) { seen[a] = 1; inAromatic.push_back(a); }
  // Single O(B) pass for bond-order sums & aromatic neighbour counts
  std::vector<double> usedOrder(n, 0.0);
  std::vector<int> aroNbrs(n, 0);
  for (const auto& b : g.bonds) {
    if (b.order == 1.5) {
      usedOrder[b.from] += 1.0; usedOrder[b.to] += 1.0;
      ++aroNbrs[b.from]; ++aroNbrs[b.to];
    } else {
      usedOrder[b.from] += b.order; usedOrder[b.to] += b.order;
    }
  }
  std::vector<int> needsDouble;
  needsDouble.reserve(inAromatic.size());
  for (int atom : inAromatic) {
    const Atom& info = g.atoms[atom];
    const int baseVal = aromaticValenceOf(info.element);
    if (baseVal < 0) continue;
    const double used = usedOrder[atom] + (info.hasHydrogens ? info.hydrogens : 0);
    const double target = baseVal + (info.element == 5 ? -info.charge : info.charge);
    if (used < target && aroNbrs[atom] > 0) needsDouble.push_back(atom);
  }
  // perfectMatching with flat arrays (zero std::set / std::map allocations)
  std::vector<uint8_t> matched(g.bonds.size(), 0);
  bool ok;
  if (needsDouble.empty()) ok = true;
  else if (needsDouble.size() % 2 == 1) ok = false;
  else {
    std::vector<uint8_t> need(n, 0);
    for (int a : needsDouble) need[a] = 1;
    std::vector<std::vector<int>> options(n);
    for (int i : aromaticBonds) {
      const int f = g.bonds[i].from, t = g.bonds[i].to;
      if (need[f] && need[t]) { options[f].push_back(i); options[t].push_back(i); }
    }
    std::vector<uint8_t> used(n, 0);
    struct Matcher {
      const std::vector<Bond>& bonds;
      const std::vector<int>& needsDouble;
      const std::vector<std::vector<int>>& options;
      std::vector<uint8_t>& used;
      std::vector<uint8_t>& matched;
      bool search() {
        int next = -1;
        int fewest = INT32_MAX;
        for (int atom : needsDouble) {
          if (used[atom]) continue;
          int open = 0;
          for (int i : options[atom]) if (!used[bonds[i].from] && !used[bonds[i].to]) ++open;
          if (open < fewest) { fewest = open; next = atom; if (fewest == 0) return false; }
        }
        if (next < 0) return true;
        for (int i : options[next]) {
          const int f = bonds[i].from, t = bonds[i].to;
          if (used[f] || used[t]) continue;
          used[f] = 1; used[t] = 1; matched[i] = 1;
          if (search()) return true;
          used[f] = 0; used[t] = 0; matched[i] = 0;
        }
        return false;
      }
    } matcher{g.bonds, needsDouble, options, used, matched};
    ok = matcher.search();
  }
  if (!ok) {
    std::string symbols;
    for (size_t k = 0; k < needsDouble.size(); ++k)
      symbols += (k ? ", " : "") + g.atoms[needsDouble[k]].symbol + std::to_string(needsDouble[k]);
    throw std::runtime_error("this aromatic ring system cannot be kekulised: no way to give each of " + symbols
                             + " exactly one double bond. An aromatic atom written lower case must be able to take one, or be"
                               " written with its hydrogen in brackets (`[nH]`)");
  }
  for (int i : aromaticBonds) g.bonds[i].order = matched[i] ? 2 : 1;
}

inline void delocalizeCharges(Graph& g) {
  const size_t n = g.atoms.size();
  std::vector<int> degree(n, 0);
  for (const auto& b : g.bonds) { ++degree[b.from]; ++degree[b.to]; }
  // Fast pre-check: count terminal unprotonated O/S atoms bonded to C/N/S/P centres
  std::vector<uint8_t> termCnt(n, 0);
  bool anyCentre = false;
  for (const auto& b : g.bonds) {
    auto checkEnd = [&](int c, int o) {
      if (degree[o] != 1) return;
      const int ce = g.atoms[c].element;
      if (ce != 6 && ce != 7 && ce != 16 && ce != 15) return;
      const Atom& oa = g.atoms[o];
      if ((oa.element != 8 && oa.element != 16) || (oa.hasHydrogens && oa.hydrogens > 0)) return;
      if (++termCnt[c] >= 2) anyCentre = true;
    };
    checkEnd(b.from, b.to);
    checkEnd(b.to, b.from);
  }
  if (!anyCentre) return;
  std::vector<std::vector<int>> incident(n);
  for (size_t i = 0; i < g.bonds.size(); ++i) {
    const Bond& b = g.bonds[i];
    if (termCnt[b.from] >= 2) incident[b.from].push_back((int)i);
    if (termCnt[b.to] >= 2) incident[b.to].push_back((int)i);
  }
  for (int centre = 0; centre < (int)n; ++centre) {
    if (termCnt[centre] < 2) continue;
    struct Arm { int index; double order; };
    std::vector<Arm> arms;
    for (int bi : incident[centre]) {
      const Bond& b = g.bonds[bi];
      const int other = b.from == centre ? b.to : b.from;
      if (degree[other] != 1) continue;
      const Atom& oa = g.atoms[other];
      if ((oa.element != 8 && oa.element != 16) || (oa.hasHydrogens && oa.hydrogens > 0)) continue;
      arms.push_back({bi, b.order});
    }
    if (arms.size() < 2) continue;
    bool hasDouble = false, hasSingle = false;
    for (auto& a : arms) { if (a.order >= 2) hasDouble = true; if (a.order == 1) hasSingle = true; }
    if (!hasDouble || !hasSingle) continue;
    double total = 0;
    for (auto& a : arms) total += a.order;
    const double mean = total / arms.size();
    for (auto& a : arms) { g.bonds[a.index].hasGeometryOrder = true; g.bonds[a.index].geometryOrder = mean; }
  }
}

// ---------------------------------------------------------------- smiles.js
// rdkitBondOrder: chain bonds as created, then the ring closures by digit and then as they closed (RDKit's order)
inline std::vector<int> rdkitBondOrder(const std::vector<Bond>& bonds) {
  std::vector<int> chain, closures;
  for (size_t i = 0; i < bonds.size(); ++i) (bonds[i].ring ? closures : chain).push_back((int)i);
  std::stable_sort(closures.begin(), closures.end(), [&](int x, int y) {
    if (bonds[x].label != bonds[y].label) return bonds[x].label < bonds[y].label;
    return x < y;
  });
  chain.insert(chain.end(), closures.begin(), closures.end());
  return chain;
}

// rdkitCleanUp: RDKit's MolOps::cleanUp (nitro and N#N zwitterions, C=P(=O)X, perchlorate-like halogens)
inline void rdkitCleanUp(Graph& g) {
  auto& atoms = g.atoms;
  auto& bonds = g.bonds;
  // Fast O(N+B) pre-check: skip bond reordering & adjacency allocation when no atom qualifies
  {
    const size_t n = atoms.size();
    std::vector<double> accum(n, 0.0);
    for (const auto& b : bonds) { accum[b.from] += b.order; accum[b.to] += b.order; }
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
      const Atom& a = atoms[i];
      if (a.charge != 0) continue;
      const int el = a.element;
      if (el != 7 && el != 15 && el != 17 && el != 35 && el != 53) continue;
      const double raw = accum[i] + (a.hasHydrogens ? a.hydrogens : 0);
      const double v = std::floor(raw) == raw ? raw : std::ceil(raw);
      if ((el == 7 || el == 15) ? (v == 5) : (v == 7 || v == 5 || v == 3)) { any = true; break; }
    }
    if (!any) return;
  }
  std::vector<int> order = rdkitBondOrder(bonds);
  std::vector<std::vector<int>> around(atoms.size());
  for (int index : order) { around[bonds[index].from].push_back(index); around[bonds[index].to].push_back(index); }
  auto other = [&](int index, int atom) { return bonds[index].from == atom ? bonds[index].to : bonds[index].from; };
  auto valence = [&](int atom) {
    double accum = atoms[atom].hasHydrogens ? atoms[atom].hydrogens : 0;
    for (int index : around[atom]) accum += bonds[index].order;
    return std::floor(accum) == accum ? accum : std::ceil(accum);
  };
  std::vector<int> considered;
  for (int i = 0; i < (int)atoms.size(); ++i) {
    Atom& atom = atoms[i];
    if (atom.symbol != "N" || atom.charge != 0 || valence(i) != 5) continue;
    considered.push_back(i);
    for (int index : around[i]) {
      int o = other(index, i);
      if (atoms[o].symbol == "O" && atoms[o].charge == 0 && bonds[index].order == 2) {
        bonds[index].order = 1; atom.charge = 1; atoms[o].charge = -1;
        break;
      }
    }
  }
  for (int i : considered) {
    for (int index : around[i]) {
      int o = other(index, i);
      if (atoms[o].symbol == "N" && atoms[o].charge == 0 && bonds[index].order == 3) {
        bonds[index].order = 2; atoms[i].charge = 1; atoms[o].charge = -1;
        break;
      }
    }
  }
  for (int i = 0; i < (int)atoms.size(); ++i) {
    Atom& atom = atoms[i];
    if (atom.symbol == "P") {
      if (atom.charge != 0 || valence(i) != 5 || around[i].size() != 3) continue;
      int toOxygen = -1;
      bool toCarbonOrNitrogen = false;
      for (int index : around[i]) {
        int o = other(index, i);
        if (atoms[o].symbol == "O" && atoms[o].charge == 0 && bonds[index].order == 2) toOxygen = index;
        else if ((atoms[o].symbol == "C" || atoms[o].symbol == "N") && around[o].size() >= 2 && bonds[index].order == 2)
          toCarbonOrNitrogen = true;
      }
      if (toCarbonOrNitrogen && toOxygen >= 0) {
        atoms[other(toOxygen, i)].charge = -1; bonds[toOxygen].order = 1; atom.charge = 1;
      }
    } else if (atom.symbol == "CL" || atom.symbol == "BR" || atom.symbol == "I") {
      double ev = valence(i);
      if (atom.charge != 0 || (ev != 7 && ev != 5 && ev != 3)) continue;
      bool allO = true;
      for (int index : around[i]) if (atoms[other(index, i)].symbol != "O") allO = false;
      if (!allO) continue;
      int charge = 0;
      for (int index : around[i]) {
        if (bonds[index].order != 2) continue;
        bonds[index].order = 1; ++charge; atoms[other(index, i)].charge = -1;
      }
      atom.charge = charge;
    }
  }
}

inline Graph parseSmiles(const std::string& text, bool rdkitHydrogens = false) {
  std::string smiles = trimWs(text);
  if (smiles.empty()) throw std::runtime_error("an empty SMILES");
  if (smiles.find('>') != std::string::npos) throw std::runtime_error("reaction SMILES (`>`) is not a ligand");
  auto bondSymbolOrder = [](char c) -> double {
    switch (c) {
      case '-': case '/': case '\\': return 1.0;
      case '=': return 2.0;
      case '#': return 3.0;
      case '$': return 4.0;
      case ':': return 1.5;
      default: return 0.0;
    }
  };
  Graph g;
  g.atoms.reserve(smiles.size());
  g.bonds.reserve(smiles.size());
  g.writtenNeighbours.reserve(smiles.size());
  struct Open { std::string label; int atom; char symbol; size_t slot; };
  std::vector<Open> openRings;       // a Map, in insertion order
  std::vector<int> branches;
  int previous = -1;
  char pending = 0;
  size_t position = 0;
  auto fail = [&](const std::string& message) -> void {
    throw std::runtime_error(message + " at position " + std::to_string(position) + " of \"" + smiles + "\"");
  };
  auto isDirection = [](char s) { return s == '/' || s == '\\'; };
  auto addBond = [&](int from, int to, double order, char direction, bool ring) {
    if (from == to) fail("an atom bonded to itself");
    for (int bi : g.writtenNeighbours[from]) {
      if (bi < 0) continue;
      const Bond& b = g.bonds[bi];
      if ((b.from == from && b.to == to) || (b.from == to && b.to == from))
        fail("atoms " + std::to_string(from) + " and " + std::to_string(to) + " are bonded twice");
    }
    Bond b{from, to, order};
    b.direction = direction;
    b.ring = ring;
    g.bonds.push_back(b);
  };
  auto makeAtom = [&](const std::string& symbol, bool aromatic, int charge, int isotope, bool hasH, int hydrogens, int chirality,
                      int mapClass, bool bracket) {
    Atom a;
    a.symbol = symbol; a.element = elementIndex(symbol) + 1; a.aromatic = aromatic; a.charge = charge; a.isotope = isotope;
    a.hasHydrogens = hasH; a.hydrogens = hydrogens; a.chirality = chirality; a.mapClass = mapClass; a.bracket = bracket;
    return a;
  };
  auto makeOrganic = [](const char* sym, int elem, bool aromatic) -> Atom {
    Atom a;
    a.symbol = sym; a.element = elem; a.aromatic = aromatic;
    return a;
  };
  auto readAtom = [&](size_t start, size_t& next) -> Atom {
    const char one = smiles[start];
    if (one != '[') {
      if (one == 'C' && start + 1 < smiles.size() && smiles[start + 1] == 'l') { next = start + 2; return makeOrganic("CL", 17, false); }
      if (one == 'B' && start + 1 < smiles.size() && smiles[start + 1] == 'r') { next = start + 2; return makeOrganic("BR", 35, false); }
      switch (one) {
        case 'C': next = start + 1; return makeOrganic("C", 6, false);
        case 'N': next = start + 1; return makeOrganic("N", 7, false);
        case 'O': next = start + 1; return makeOrganic("O", 8, false);
        case 'S': next = start + 1; return makeOrganic("S", 16, false);
        case 'F': next = start + 1; return makeOrganic("F", 9, false);
        case 'P': next = start + 1; return makeOrganic("P", 15, false);
        case 'B': next = start + 1; return makeOrganic("B", 5, false);
        case 'I': next = start + 1; return makeOrganic("I", 53, false);
        case 'c': next = start + 1; return makeOrganic("C", 6, true);
        case 'n': next = start + 1; return makeOrganic("N", 7, true);
        case 'o': next = start + 1; return makeOrganic("O", 8, true);
        case 's': next = start + 1; return makeOrganic("S", 16, true);
        case 'p': next = start + 1; return makeOrganic("P", 15, true);
        case 'b': next = start + 1; return makeOrganic("B", 5, true);
        case '*': fail("`*` (any atom) has no element and cannot be folded"); break;
        default: fail("\"" + std::string(1, one) + "\" is not an organic-subset atom; bracket it");
      }
    }
    size_t close = smiles.find(']', start);
    if (close == std::string::npos) fail("a `[` with no `]`");
    std::string body = smiles.substr(start + 1, close - start - 1);
    auto badBracket = [&]() {
      const std::string preview = body.size() > 64 ? body.substr(0, 64) + "..." : body;
      fail("cannot read the bracket atom \"[" + preview + "]\"");
    };
    size_t bi = 0, bn = body.size();
    const size_t iso0 = bi;
    while (bi < bn && std::isdigit((unsigned char)body[bi])) ++bi;
    const std::string isotope = body.substr(iso0, bi - iso0);
    if (bi >= bn || !std::isalpha((unsigned char)body[bi])) badBracket();
    const size_t sym0 = bi++;
    if (bi < bn && std::islower((unsigned char)body[bi])) ++bi;
    const std::string written = body.substr(sym0, bi - sym0);
    std::string stereoRaw;
    if (bi < bn && body[bi] == '@') {
      const size_t st0 = bi++;
      if (bi < bn && body[bi] == '@') ++bi;
      for (const char* cls : {"TH", "AL", "SP", "TB", "OH"})
        if (body.compare(bi, 2, cls) == 0) { bi += 2; break; }
      while (bi < bn && std::isdigit((unsigned char)body[bi])) ++bi;
      stereoRaw = body.substr(st0, bi - st0);
    }
    bool hasHGroup = false;
    std::string hDigits;
    if (bi < bn && body[bi] == 'H') {
      hasHGroup = true;
      ++bi;
      const size_t h0 = bi;
      while (bi < bn && std::isdigit((unsigned char)body[bi])) ++bi;
      hDigits = body.substr(h0, bi - h0);
    }
    std::string chargeRaw;
    if (bi < bn && (body[bi] == '+' || body[bi] == '-')) {
      const size_t ch0 = bi;
      const char sign = body[bi++];
      if (bi < bn && std::isdigit((unsigned char)body[bi])) {
        while (bi < bn && std::isdigit((unsigned char)body[bi])) ++bi;
      } else if (bi < bn && body[bi] == sign) {
        while (bi < bn && body[bi] == sign) ++bi;
      }
      chargeRaw = body.substr(ch0, bi - ch0);
    }
    bool hasMap = false;
    std::string mapDigits;
    if (bi < bn && body[bi] == ':') {
      ++bi;
      const size_t m0 = bi;
      while (bi < bn && std::isdigit((unsigned char)body[bi])) ++bi;
      if (bi == m0) badBracket();
      hasMap = true;
      mapDigits = body.substr(m0, bi - m0);
    }
    if (bi != bn) badBracket();
    auto parseBounded = [&](const std::string& raw, int lo, int hi, const char* what) -> int {
      char* end = nullptr;
      errno = 0;
      const long long v = std::strtoll(raw.c_str(), &end, 10);
      if (raw.empty() || *end != '\0' || errno == ERANGE || v < lo || v > hi)
        fail(std::string("out-of-range ") + what + " in bracket atom");
      return (int)v;
    };
    bool aromatic = std::islower((unsigned char)written[0]) != 0;
    std::string symbol = upper(written);
    if (elementIndex(symbol) < 0) fail("\"" + written + "\" is not an element");
    int chirality = 0;
    if (!stereoRaw.empty()) {
      if (stereoRaw == "@") chirality = 1;
      else if (stereoRaw == "@@") chirality = 2;
      else fail("stereo class \"" + stereoRaw + "\" is not supported; only @ and @@ are");
    }
    int hydrogens = 0;
    if (hasHGroup) hydrogens = hDigits.empty() ? 1 : parseBounded(hDigits, 0, 64, "hydrogen count");
    int charge = 0;
    if (!chargeRaw.empty()) {
      if (chargeRaw.size() > 1 && std::isdigit((unsigned char)chargeRaw[1]))
        charge = parseBounded(chargeRaw, -100, 100, "charge");
      else {
        if (chargeRaw.size() > 100) fail("out-of-range charge in bracket atom");
        charge = (chargeRaw[0] == '+' ? 1 : -1) * (int)chargeRaw.size();
      }
    }
    next = close + 1;
    return makeAtom(symbol, aromatic, charge, isotope.empty() ? 0 : parseBounded(isotope, 0, 100000, "isotope"), true,
                    hydrogens, chirality, hasMap ? parseBounded(mapDigits, 0, INT32_MAX, "atom map") : 0, true);
  };

  while (position < smiles.size()) {
    char c = smiles[position];
    if (c == '(') {
      if (previous < 0) fail("a branch before any atom");
      branches.push_back(previous);
      ++position;
      continue;
    }
    if (c == ')') {
      if (branches.empty()) fail("a `)` with no `(`");
      previous = branches.back();
      branches.pop_back();
      ++position;
      continue;
    }
    if (c == '.') { previous = -1; pending = 0; ++position; continue; }
    if (bondSymbolOrder(c) != 0.0) {
      if (pending != 0) fail("two bond symbols in a row");
      pending = c;
      ++position;
      continue;
    }
    if (c == '%' || (c >= '0' && c <= '9')) {
      if (previous < 0) fail("a ring closure before any atom");
      std::string label;
      if (c == '%') {
        std::string digits = smiles.substr(position + 1, 2);
        if (digits.size() != 2 || !std::isdigit((unsigned char)digits[0]) || !std::isdigit((unsigned char)digits[1]))
          fail("`%` needs two digits");
        label = digits;
        position += 3;
      } else {
        label = std::string(1, c);
        position += 1;
      }
      auto open = std::find_if(openRings.begin(), openRings.end(), [&](const Open& o) { return o.label == label; });
      if (open == openRings.end()) {
        size_t slot = g.writtenNeighbours[previous].size();
        g.writtenNeighbours[previous].push_back(-1);    // reserved here, filled when the ring closes
        openRings.push_back({label, previous, pending, slot});
        pending = 0;
        continue;
      }
      Open o = *open;
      openRings.erase(open);
      char here = pending;
      pending = 0;
      // A ring bond written with a different symbol at each end takes the OPENER's, which is what
      // RDKit's SMILES parser does and so what genuine Boltz-2 produces: "C=1CCC#1" closes double,
      // "C#1CCC=1" closes triple. An aromatic opener stays aromatic and is kekulised later, so
      // "C:1CCC-1" also closes double. Refusing the molecule here lost the one fixture row
      // "C=1CCC#1" that Boltz-2 standardises, and silently dropping to the closer's symbol
      // would change the order.
      char symbol = o.symbol != 0 ? o.symbol : here;
      bool bothAromatic = g.atoms[o.atom].aromatic && g.atoms[previous].aromatic;
      double order = symbol == 0 ? (bothAromatic ? 1.5 : 1) : bondSymbolOrder(symbol);
      // A direction mark only ever belongs to a single bond. Once the opener has named a double,
      // triple or aromatic bond, a direction written at the closing digit must not become this
      // bond's direction: RDKit keeps it as a raw mark but derives the same E/Z with or without
      // it, whereas here `direction` feeds `side` and so the embedded geometry. Without the order
      // test, "C=1CCC/1" would give a DOUBLE ring bond carrying side -1/+1, and "F/C=1.C(\Cl)/1"
      // would embed differently from "F/C=1.C(\Cl)1" though both are the same Z molecule.
      char direction = order != 1
                           ? 0
                           : (isDirection(o.symbol) ? o.symbol
                                                    : (isDirection(here) ? (here == '/' ? '\\' : '/') : 0));
      addBond(o.atom, previous, order, direction, true);
      int created = (int)g.bonds.size() - 1;
      g.bonds[created].label = std::stoi(label);
      g.bonds[created].fromOpener = o.symbol != 0 && !isDirection(o.symbol);
      g.writtenNeighbours[o.atom][o.slot] = created;
      g.writtenNeighbours[previous].push_back(created);
      continue;
    }
    size_t next = 0;
    Atom atom = readAtom(position, next);
    position = next;
    constexpr size_t MAX_WRITTEN_SMILES_ATOMS = 8192;
    if (g.atoms.size() >= MAX_WRITTEN_SMILES_ATOMS)
      throw std::runtime_error("SMILES ligand has too many atoms (limit " + std::to_string(MAX_WRITTEN_SMILES_ATOMS) + ")");
    int index = (int)g.atoms.size();
    g.atoms.push_back(atom);
    g.writtenNeighbours.emplace_back();
    if (previous >= 0) {
      bool bothAromatic = g.atoms[previous].aromatic && atom.aromatic;
      double order = pending == 0 ? (bothAromatic ? 1.5 : 1) : bondSymbolOrder(pending);
      addBond(previous, index, order, isDirection(pending) ? pending : 0, false);
      g.writtenNeighbours[previous].push_back((int)g.bonds.size() - 1);
      g.writtenNeighbours[index].push_back((int)g.bonds.size() - 1);
    } else if (pending != 0) {
      fail("a bond symbol at the start of a fragment");
    }
    pending = 0;
    previous = index;
  }
  if (!branches.empty()) fail("a `(` with no `)`");
  if (!openRings.empty()) {
    std::string labels;
    for (size_t i = 0; i < openRings.size(); ++i) labels += (i ? ", " : "") + openRings[i].label;
    throw std::runtime_error(std::string("ring closure") + (openRings.size() == 1 ? "" : "s") + " " + labels + " never closed in \"" + smiles + "\"");
  }
  if (pending != 0) fail("a bond symbol at the end");
  if (g.atoms.empty()) throw std::runtime_error("no atoms in \"" + smiles + "\"");

  // the direction marks as sides, before a [H] that carries one is merged: an atom's other bond leaves the other way
  for (const Bond& marked : g.bonds) {
    if (marked.direction == 0) continue;
    for (int atom : {marked.from, marked.to}) {
      int up = (marked.direction == '/') == (atom == marked.from) ? 1 : -1;
      for (int e : g.writtenNeighbours[atom]) g.bonds[e].side[atom != g.bonds[e].from] = &g.bonds[e] == &marked ? up : -up;
    }
  }
  // mergeExplicitHydrogens: a [H] with one non-hydrogen neighbour folds into its count
  bool hasExplicitH = false;
  for (const auto& a : g.atoms) if (a.element == 1) { hasExplicitH = true; break; }
  if (hasExplicitH) {
    auto lists = adjacency(g);
    std::vector<char> drop(g.atoms.size(), 0);
    bool any = false;
    for (size_t index = 0; index < g.atoms.size(); ++index) {
      const Atom& a = g.atoms[index];
      if (a.symbol != "H" || lists[index].size() != 1) continue;
      int host = lists[index][0].atom;
      if (g.atoms[host].symbol == "H" || a.charge != 0) continue;
      if (rdkitHydrogens) {        // what RDKit's RemoveHs keeps: an isotope, a mark that defines a double bond's stereo
        if (a.isotope != 0) continue;
        const Bond& bond = g.bonds[lists[index][0].bond];
        bool definesStereo = false;
        if (bond.direction != 0 && lists[host].size() == 2)
          for (auto& st : lists[host]) if (g.bonds[st.bond].order == 2) definesStereo = true;
        if (definesStereo) continue;
      }
      if (const Bond& own = g.bonds[lists[index][0].bond]; own.direction != 0)   // its / or \ passes to the host's other single bond
        for (auto& st : lists[host])
          if (Bond& other = g.bonds[st.bond]; other.order == 1 && other.direction == 0)
            other.direction = (own.direction == '/') == ((own.from == host) != (other.from == host)) ? '/' : '\\';
      const int curH = g.atoms[host].hasHydrogens ? g.atoms[host].hydrogens : 0;
      if (curH >= INT_MAX) fail("SMILES hydrogen count overflow");
      g.atoms[host].hydrogens = curH + 1;
      g.atoms[host].hasHydrogens = true;
      drop[index] = 1;
      any = true;
    }
    if (any) {
      std::vector<int> moved(g.atoms.size(), -1), bondMoved;
      int next = 0;
      for (size_t i = 0; i < g.atoms.size(); ++i) if (!drop[i]) moved[i] = next++;
      std::vector<Bond> kept;
      for (auto& b : g.bonds) {
        if (drop[b.from] || drop[b.to]) { bondMoved.push_back(-1); continue; }
        bondMoved.push_back((int)kept.size());
        Bond k = b; k.from = moved[b.from]; k.to = moved[b.to];
        kept.push_back(k);
      }
      std::vector<std::vector<int>> written;
      std::vector<Atom> atoms;
      for (size_t i = 0; i < g.atoms.size(); ++i) {
        if (drop[i]) continue;
        std::vector<int> list;
        for (int e : g.writtenNeighbours[i]) list.push_back(bondMoved[e] == -1 ? -2 : bondMoved[e]);   // -2: a merged [H], in its place
        written.push_back(list);
        atoms.push_back(g.atoms[i]);
      }
      g.atoms = atoms; g.bonds = kept; g.writtenNeighbours = written;
    }
  }
  constexpr size_t MAX_SMILES_ATOMS = 4096;
  if (g.atoms.size() > MAX_SMILES_ATOMS)
    throw std::runtime_error("SMILES ligand has " + std::to_string(g.atoms.size()) +
                             " heavy atoms (limit " + std::to_string(MAX_SMILES_ATOMS) + ")");
  rdkitCleanUp(g);
  kekulize(g);
  // fillImplicitHydrogens
  {
    std::vector<double> order(g.atoms.size(), 0.0);
    for (const auto& b : g.bonds) { order[b.from] += b.order; order[b.to] += b.order; }
    for (size_t i = 0; i < g.atoms.size(); ++i) {
      Atom& a = g.atoms[i];
      if (a.bracket) continue;       // (an unbracketed atom is filled up beyond any [H] merged into it)
      a.hasHydrogens = true;
      int vals[3];
      int nvals = 0;
      switch (a.element) {
        case 5: vals[0] = 3; nvals = 1; break;                                   // B
        case 6: vals[0] = 4; nvals = 1; break;                                   // C
        case 7: case 15: vals[0] = 3; vals[1] = 5; nvals = 2; break;             // N, P
        case 8: vals[0] = 2; nvals = 1; break;                                   // O
        case 16: vals[0] = 2; vals[1] = 4; vals[2] = 6; nvals = 3; break;        // S
        case 9: case 17: case 35: case 53: vals[0] = 1; nvals = 1; break;        // F, CL, BR, I
        default: a.hydrogens = 0; continue;
      }
      const double used = std::ceil(order[i] - 1e-9) + a.hydrogens;
      const int shift = a.element == 5 ? -a.charge : a.charge;
      int target = INT32_MIN;
      for (int k = 0; k < nvals; ++k) if (vals[k] + shift >= used) { target = vals[k]; break; }
      a.hydrogens += target == INT32_MIN ? 0 : (int)jmax(0, target + shift - used);
    }
  }
  delocalizeCharges(g);
  // fragmentsOf (union-find + first-seen component numbering, zero per-atom adjacency vectors)
  {
    const int n = (int)g.atoms.size();
    std::vector<int> parent(n);
    for (int i = 0; i < n; ++i) parent[i] = i;
    auto findRoot = [&](int x) {
      while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
      return x;
    };
    for (const auto& b : g.bonds) {
      const int ra = findRoot(b.from), rb = findRoot(b.to);
      if (ra != rb) parent[rb] = ra;
    }
    g.components.assign(n, -1);
    std::vector<int> rootComp(n, -1);
    int next = 0;
    for (int i = 0; i < n; ++i) {
      const int r = findRoot(i);
      if (rootComp[r] < 0) rootComp[r] = next++;
      g.components[i] = rootComp[r];
    }
  }
  return g;
}

// ---------------------------------------------------------------- rings.js (a BigInt bond vector as words)
struct Bits {
  uint64_t s[2] = {0, 0};
  uint32_t nw = 0;
  std::vector<uint64_t> w;
  explicit Bits(size_t bits = 0) : nw((uint32_t)((bits + 63) / 64)) {
    if (nw > 2) w.assign(nw, 0);
  }
  void set(size_t i) {
    const size_t wi = i >> 6;
    const uint64_t bit = 1ull << (i & 63);
    if (nw <= 2) s[wi] |= bit;
    else w[wi] |= bit;
  }
  bool zero() const {
    if (nw <= 2) return (s[0] | s[1]) == 0;
    for (auto x : w) if (x) return false;
    return true;
  }
  Bits operator^(const Bits& o) const {
    Bits r = *this;
    if (nw <= 2) { r.s[0] ^= o.s[0]; r.s[1] ^= o.s[1]; }
    else for (size_t i = 0; i < w.size(); ++i) r.w[i] ^= o.w[i];
    return r;
  }
  bool operator<(const Bits& o) const {
    if (nw <= 2) {
      if (s[1] != o.s[1]) return s[1] < o.s[1];
      return s[0] < o.s[0];
    }
    for (size_t i = w.size(); i-- > 0;) if (w[i] != o.w[i]) return w[i] < o.w[i];
    return false;
  }
  bool operator>(const Bits& o) const { return o < *this; }
};

inline std::vector<std::vector<int>> smallestRings(const Graph& g) {
  const int n = (int)g.atoms.size(), m = (int)g.bonds.size();
  if (n < 3 || m < 3) return {};
  // Flat CSR adjacency (2 allocations instead of n per-atom vectors)
  struct AdjEdge { int atom; int bond; };
  std::vector<int> adjOff(n + 1, 0);
  for (int i = 0; i < m; ++i) { ++adjOff[g.bonds[i].from + 1]; ++adjOff[g.bonds[i].to + 1]; }
  for (int i = 0; i < n; ++i) adjOff[i + 1] += adjOff[i];
  std::vector<AdjEdge> adjData((size_t)adjOff[n]);
  {
    std::vector<int> cur(adjOff.begin(), adjOff.begin() + n);
    for (int i = 0; i < m; ++i) {
      const int u = g.bonds[i].from, v = g.bonds[i].to;
      adjData[cur[u]++] = {v, i};
      adjData[cur[v]++] = {u, i};
    }
  }
  // Every simple cycle of length >= 3 lies strictly inside one biconnected component (block) of >= 3 edges.
  // Iterative Tarjan finds all cyclic blocks in O(V + E) with O(1) call-stack depth; trees/acyclic chains exit here.
  std::vector<int> disc(n, 0), low(n, 0), bondBlock(m, -1);
  std::vector<std::vector<int>> blockBonds;
  std::vector<int> edgeStack;
  edgeStack.reserve(m);
  struct TarjanFrame { int u, parentBond, idx; };
  std::vector<TarjanFrame> dfs;
  dfs.reserve(n);
  int timer = 0;
  for (int start = 0; start < n; ++start) {
    if (disc[start] != 0) continue;
    disc[start] = low[start] = ++timer;
    dfs.push_back({start, -1, adjOff[start]});
    while (!dfs.empty()) {
      auto& f = dfs.back();
      const int u = f.u;
      if (f.idx < adjOff[u + 1]) {
        const AdjEdge st = adjData[f.idx++];
        if (st.bond == f.parentBond) continue;
        const int v = st.atom;
        if (disc[v] == 0) {
          edgeStack.push_back(st.bond);
          disc[v] = low[v] = ++timer;
          dfs.push_back({v, st.bond, adjOff[v]});
        } else if (disc[v] < disc[u]) {
          edgeStack.push_back(st.bond);
          if (disc[v] < low[u]) low[u] = disc[v];
        }
      } else {
        const int child = u, childBond = f.parentBond;
        dfs.pop_back();
        if (!dfs.empty()) {
          const int parent = dfs.back().u;
          if (low[child] < low[parent]) low[parent] = low[child];
          if (low[child] >= disc[parent]) {
            std::vector<int> blk;
            for (;;) {
              int e = edgeStack.back();
              edgeStack.pop_back();
              blk.push_back(e);
              if (e == childBond) break;
            }
            if (blk.size() >= 3) {
              const int bid = (int)blockBonds.size();
              std::sort(blk.begin(), blk.end());
              for (int e : blk) bondBlock[e] = bid;
              blockBonds.push_back(std::move(blk));
            }
          }
        }
      }
    }
  }
  const int numBlocks = (int)blockBonds.size();
  if (numBlocks == 0) return {};
  // Flat per-atom block membership (most ring atoms belong to 1 block)
  std::vector<int> firstBlock(n, -1);
  std::vector<std::vector<int>> extraBlocks;
  for (int bid = 0; bid < numBlocks; ++bid) {
    for (int e : blockBonds[bid]) {
      for (int u : {g.bonds[e].from, g.bonds[e].to}) {
        if (firstBlock[u] < 0) firstBlock[u] = bid;
        else if (firstBlock[u] != bid) {
          if (extraBlocks.empty()) extraBlocks.resize(n);
          auto& eb = extraBlocks[u];
          if (eb.empty() || eb.back() != bid) eb.push_back(bid);
        }
      }
    }
  }

  struct Candidate { std::vector<int> atoms; std::vector<int> sorted; Bits vector; uint64_t hash; };
  std::vector<Candidate> candidates;
  candidates.reserve((size_t)numBlocks * 4);
  // Open-addressed hash table over candidate indices (avoids std::set<std::vector<int>> copies & tree nodes)
  std::vector<int> ht(64, -1);
  auto hashSorted = [](const std::vector<int>& v) -> uint64_t {
    uint64_t h = (uint64_t)v.size() * 0x9e3779b97f4a7c15ULL;
    for (int x : v) h ^= (uint64_t)x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  };
  auto insertUnique = [&](uint64_t h, const std::vector<int>& sorted) -> bool {
    if ((candidates.size() + 1) * 2 >= ht.size()) {
      std::vector<int> nht(ht.size() * 2, -1);
      const size_t mask = nht.size() - 1;
      for (size_t ci = 0; ci < candidates.size(); ++ci) {
        size_t pos = (size_t)candidates[ci].hash & mask;
        while (nht[pos] >= 0) pos = (pos + 1) & mask;
        nht[pos] = (int)ci;
      }
      ht.swap(nht);
    }
    const size_t mask = ht.size() - 1;
    size_t pos = (size_t)h & mask;
    while (ht[pos] >= 0) {
      const Candidate& c = candidates[ht[pos]];
      if (c.hash == h && c.sorted == sorted) return false;
      pos = (pos + 1) & mask;
    }
    ht[pos] = (int)candidates.size();
    return true;
  };
  std::vector<int> prev(n, -2), prevBond(n, -1), depth(n, -1), branchId(n, -1);
  std::vector<int> queue, blockMark(numBlocks, 0), rootBonds, rightPath;
  queue.reserve(n);
  for (int root = 0; root < n; ++root) {
    const int fb = firstBlock[root];
    if (fb < 0) continue;
    const bool hasExtra = !extraBlocks.empty() && !extraBlocks[root].empty();
    const int mark = root + 1;
    blockMark[fb] = mark;
    if (hasExtra) for (int bid : extraBlocks[root]) blockMark[bid] = mark;
    prev[root] = -1;
    depth[root] = 0;
    branchId[root] = -1;
    queue.push_back(root);
    for (size_t head = 0; head < queue.size(); ++head) {
      const int atom = queue[head];
      const int nextDepth = depth[atom] + 1;
      for (int ei = adjOff[atom], ee = adjOff[atom + 1]; ei < ee; ++ei) {
        const AdjEdge s = adjData[ei];
        const int bb = bondBlock[s.bond];
        if (bb < 0 || blockMark[bb] != mark) continue;
        if (depth[s.atom] >= 0) continue;
        prev[s.atom] = atom;
        prevBond[s.atom] = s.bond;
        depth[s.atom] = nextDepth;
        branchId[s.atom] = atom == root ? s.atom : branchId[atom];
        queue.push_back(s.atom);
      }
    }
    const std::vector<int>* checkBonds = &blockBonds[fb];
    if (hasExtra) {
      rootBonds = blockBonds[fb];
      for (int bid : extraBlocks[root])
        rootBonds.insert(rootBonds.end(), blockBonds[bid].begin(), blockBonds[bid].end());
      std::sort(rootBonds.begin(), rootBonds.end());
      checkBonds = &rootBonds;
    }
    for (int bIdx : *checkBonds) {
      const Bond& b = g.bonds[bIdx];
      const int u = b.from, v = b.to;
      if (u == root || v == root) continue;
      if (depth[u] < 0 || depth[v] < 0) continue;
      if (branchId[u] == branchId[v]) continue;
      // pathTo(u) and pathTo(v) intersect exclusively at root (LCA == root), forming a simple cycle of length >= 3.
      std::vector<int> atoms;
      atoms.reserve((size_t)depth[u] + depth[v] + 1);
      Bits vec((size_t)m);
      vec.set((size_t)bIdx);
      for (int at = u; at != root; at = prev[at]) {
        atoms.push_back(at);
        vec.set((size_t)prevBond[at]);
      }
      atoms.push_back(root);
      rightPath.clear();
      for (int at = v; at != root; at = prev[at]) {
        rightPath.push_back(at);
        vec.set((size_t)prevBond[at]);
      }
      for (size_t k = rightPath.size(); k-- > 0;) atoms.push_back(rightPath[k]);
      std::vector<int> sorted = atoms;
      std::sort(sorted.begin(), sorted.end());
      const uint64_t h = hashSorted(sorted);
      if (!insertUnique(h, sorted)) continue;
      candidates.push_back({std::move(atoms), std::move(sorted), std::move(vec), h});
    }
    for (int x : queue) {
      prev[x] = -2;
      prevBond[x] = -1;
      depth[x] = -1;
      branchId[x] = -1;
    }
    queue.clear();
  }
  std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.atoms.size() < b.atoms.size(); });
  int fragments = 0;
  if (g.components.empty()) {
    fragments = n > 0 ? 1 : 0;
  } else {
    int maxC = -1;
    bool nonNeg = true;
    for (int c : g.components) {
      if (c < 0) { nonNeg = false; break; }
      if (c > maxC) maxC = c;
    }
    if (nonNeg && maxC >= 0 && maxC < n) {
      std::vector<uint8_t> seenC((size_t)maxC + 1, 0);
      for (int c : g.components) if (!seenC[c]) { seenC[c] = 1; ++fragments; }
    } else {
      std::set<int> labels(g.components.begin(), g.components.end());
      fragments = (int)labels.size();
    }
  }
  int rank = m - n + fragments;
  struct Row { Bits vector; size_t size; };
  std::vector<Row> basis;
  std::vector<std::vector<int>> chosen, chosenSorted;
  int independent = 0;
  auto reduce = [&](const Bits& start, double limit) {
    Bits v = start;
    for (auto& row : basis) {
      if ((double)row.size > limit) continue;
      Bits next = v ^ row.vector;
      if (next < v) v = std::move(next);
    }
    return v;
  };
  for (auto& c : candidates) {
    size_t size = c.atoms.size();
    Bits full = reduce(c.vector, INFINITY);
    if (!full.zero()) {
      if (independent >= rank) continue;
      basis.push_back({std::move(full), size});
      std::stable_sort(basis.begin(), basis.end(), [](const Row& a, const Row& b) { return a.vector > b.vector; });
      chosen.push_back(std::move(c.atoms));
      chosenSorted.push_back(std::move(c.sorted));
      ++independent;
      continue;
    }
    if (reduce(c.vector, (double)size - 1).zero()) continue;
    bool dup = false;
    for (const auto& s : chosenSorted) if (s == c.sorted) { dup = true; break; }
    if (dup) continue;
    chosen.push_back(std::move(c.atoms));
    chosenSorted.push_back(std::move(c.sorted));
  }
  return chosen;
}

inline std::vector<bool> bondsInRings(const Graph& g, const std::vector<std::vector<int>>& rings) {
  std::set<std::pair<int, int>> inRing;
  for (auto& r : rings)
    for (size_t i = 0; i < r.size(); ++i) {
      int a = r[i], b = r[(i + 1) % r.size()];
      inRing.insert(a < b ? std::make_pair(a, b) : std::make_pair(b, a));
    }
  std::vector<bool> out;
  for (auto& b : g.bonds) out.push_back(inRing.count(b.from < b.to ? std::make_pair(b.from, b.to) : std::make_pair(b.to, b.from)) > 0);
  return out;
}

// ---------------------------------------------------------------- stereo.js
// writtenNeighbourOrder: the neighbours as written, -1 standing for the hydrogen (a merged [H] in its written place,
// else an implicit one after the preceding atom); false when a bond is unaccounted for
inline bool writtenNeighbourOrder(const Graph& g, const std::vector<std::vector<Step>>& lists, int index, std::vector<int>& order) {
  order.clear();
  size_t numbers = 0;
  bool marker = false;
  for (int e : g.writtenNeighbours[index]) {
    if (e >= 0) { ++numbers; order.push_back(g.bonds[e].from == index ? g.bonds[e].to : g.bonds[e].from); }
    else if (e == -2) { marker = true; order.push_back(-1); }
  }
  if (numbers != lists[index].size()) return false;
  const Atom& atom = g.atoms[index];
  int hydrogens = atom.hasHydrogens ? atom.hydrogens : 0;
  if (hydrogens > 0 && !marker) {
    bool hasPreceding = !order.empty() && order[0] != -1 && order[0] < index;
    order.insert(order.begin() + (hasPreceding ? 1 : 0), -1);
  }
  return true;
}

struct Centre { int atom; int neighbours[4]; int sign; };
inline std::vector<Centre> chiralCentres(const Graph& g) {
  auto lists = adjacency(g);
  std::vector<Centre> centres;
  for (int index = 0; index < (int)g.atoms.size(); ++index) {
    const Atom& atom = g.atoms[index];
    if (atom.chirality == 0) continue;
    std::vector<int> order;
    if (!writtenNeighbourOrder(g, lists, index, order)) continue;
    int hydrogens = atom.hasHydrogens ? atom.hydrogens : 0;
    // a sulfoxide, sulfonium or phosphine: the lone pair is the fourth neighbour
    if (order.size() == 3 && hydrogens == 0 && (atom.symbol == "S" || atom.symbol == "SE" || atom.symbol == "P" || atom.symbol == "AS")) {
      order.push_back(-1);
      int closures = 0, multiple = 0;
      for (auto& s : lists[index]) { closures += g.bonds[s.bond].ring; multiple += s.order > 1; }
      if (closures == 1 && multiple == 0) std::swap(order[0], order[1]);   // (RDKit's chiralAtomNeedsTagInversion)
    }
    if (order.size() != 4 || hydrogens > 1) continue;
    Centre c;
    c.atom = index;
    for (int k = 0; k < 4; ++k) c.neighbours[k] = order[k] == -1 ? index : order[k];
    c.sign = atom.chirality == 1 ? 1 : -1;
    centres.push_back(c);
  }
  return centres;
}

// ---------------------------------------------------------------- geometry-tables.js
inline double radiusIn(const std::map<std::string, double>& t, const std::string& s, bool& found) {
  auto it = t.find(s);
  found = it != t.end();
  return found ? it->second : 0;
}
inline double singleRadiusFast(const std::string& s, bool& found) noexcept {
  found = true;
  const size_t len = s.size();
  if (len == 1) {
    switch (s[0]) {
      case 'H': return 0.31; case 'B': return 0.84; case 'C': return 0.76; case 'N': return 0.71;
      case 'O': return 0.66; case 'F': return 0.57; case 'P': return 1.07; case 'S': return 1.05;
      case 'K': return 2.03; case 'V': return 1.53; case 'Y': return 1.90; case 'I': return 1.39;
      default: found = false; return 0.0;
    }
  }
  if (len == 2) {
    const uint16_t k = (uint16_t)(((unsigned char)s[0] << 8) | (unsigned char)s[1]);
    switch (k) {
      case ('H' << 8) | 'E': return 0.28; case ('L' << 8) | 'I': return 1.28; case ('B' << 8) | 'E': return 0.96;
      case ('N' << 8) | 'E': return 0.58; case ('N' << 8) | 'A': return 1.66; case ('M' << 8) | 'G': return 1.41;
      case ('A' << 8) | 'L': return 1.21; case ('S' << 8) | 'I': return 1.11; case ('C' << 8) | 'L': return 1.02;
      case ('A' << 8) | 'R': return 1.06; case ('C' << 8) | 'A': return 1.76; case ('S' << 8) | 'C': return 1.70;
      case ('T' << 8) | 'I': return 1.60; case ('C' << 8) | 'R': return 1.39; case ('M' << 8) | 'N': return 1.39;
      case ('F' << 8) | 'E': return 1.32; case ('C' << 8) | 'O': return 1.26; case ('N' << 8) | 'I': return 1.24;
      case ('C' << 8) | 'U': return 1.32; case ('Z' << 8) | 'N': return 1.22; case ('G' << 8) | 'A': return 1.22;
      case ('G' << 8) | 'E': return 1.20; case ('A' << 8) | 'S': return 1.19; case ('S' << 8) | 'E': return 1.20;
      case ('B' << 8) | 'R': return 1.20; case ('K' << 8) | 'R': return 1.16; case ('R' << 8) | 'B': return 2.20;
      case ('S' << 8) | 'R': return 1.95; case ('Z' << 8) | 'R': return 1.75; case ('N' << 8) | 'B': return 1.64;
      case ('M' << 8) | 'O': return 1.54; case ('T' << 8) | 'C': return 1.47; case ('R' << 8) | 'U': return 1.46;
      case ('R' << 8) | 'H': return 1.42; case ('P' << 8) | 'D': return 1.39; case ('A' << 8) | 'G': return 1.45;
      case ('C' << 8) | 'D': return 1.44; case ('I' << 8) | 'N': return 1.42; case ('S' << 8) | 'N': return 1.39;
      case ('S' << 8) | 'B': return 1.39; case ('T' << 8) | 'E': return 1.38; case ('X' << 8) | 'E': return 1.40;
      case ('C' << 8) | 'S': return 2.44; case ('B' << 8) | 'A': return 2.15; case ('P' << 8) | 'T': return 1.36;
      case ('A' << 8) | 'U': return 1.36; case ('H' << 8) | 'G': return 1.32; case ('T' << 8) | 'L': return 1.45;
      case ('P' << 8) | 'B': return 1.46; case ('B' << 8) | 'I': return 1.48;
      default: break;
    }
  }
  found = false;
  return 0.0;
}
inline const std::map<std::string, double>& singleRadii() {
  static const std::map<std::string, double> t = {{"H", 0.31}, {"HE", 0.28}, {"LI", 1.28}, {"BE", 0.96}, {"B", 0.84}, {"C", 0.76},
    {"N", 0.71}, {"O", 0.66}, {"F", 0.57}, {"NE", 0.58}, {"NA", 1.66}, {"MG", 1.41}, {"AL", 1.21}, {"SI", 1.11}, {"P", 1.07},
    {"S", 1.05}, {"CL", 1.02}, {"AR", 1.06}, {"K", 2.03}, {"CA", 1.76}, {"SC", 1.70}, {"TI", 1.60}, {"V", 1.53}, {"CR", 1.39},
    {"MN", 1.39}, {"FE", 1.32}, {"CO", 1.26}, {"NI", 1.24}, {"CU", 1.32}, {"ZN", 1.22}, {"GA", 1.22}, {"GE", 1.20}, {"AS", 1.19},
    {"SE", 1.20}, {"BR", 1.20}, {"KR", 1.16}, {"RB", 2.20}, {"SR", 1.95}, {"Y", 1.90}, {"ZR", 1.75}, {"NB", 1.64}, {"MO", 1.54},
    {"TC", 1.47}, {"RU", 1.46}, {"RH", 1.42}, {"PD", 1.39}, {"AG", 1.45}, {"CD", 1.44}, {"IN", 1.42}, {"SN", 1.39}, {"SB", 1.39},
    {"TE", 1.38}, {"I", 1.39}, {"XE", 1.40}, {"CS", 2.44}, {"BA", 2.15}, {"PT", 1.36}, {"AU", 1.36}, {"HG", 1.32}, {"TL", 1.45},
    {"PB", 1.46}, {"BI", 1.48}};
  return t;
}
inline double covalentRadius(const std::string& symbol, double order, bool aromatic) {
  bool f = false;
  double single = singleRadiusFast(symbol, f);
  if (!f) return 1.5;
  double dbl = single;
  const size_t len = symbol.size();
  if (len == 1) {
    switch (symbol[0]) {
      case 'B': dbl = 0.75; break; case 'C': dbl = 0.67; break; case 'N': dbl = 0.60; break;
      case 'O': dbl = 0.57; break; case 'F': dbl = 0.59; break; case 'P': dbl = 1.02; break;
      case 'S': dbl = 0.94; break; case 'I': dbl = 1.25; break;
      default: break;
    }
  } else if (len == 2) {
    const uint16_t k = (uint16_t)(((unsigned char)symbol[0] << 8) | (unsigned char)symbol[1]);
    switch (k) {
      case ('S' << 8) | 'I': dbl = 1.07; break; case ('C' << 8) | 'L': dbl = 0.95; break;
      case ('A' << 8) | 'S': dbl = 1.06; break; case ('S' << 8) | 'E': dbl = 1.07; break;
      case ('B' << 8) | 'R': dbl = 1.09; break; case ('F' << 8) | 'E': dbl = 1.16; break;
      case ('Z' << 8) | 'N': dbl = 1.18; break;
      default: break;
    }
  }
  if (aromatic) return (single + dbl) / 2;
  if (order >= 3) {
    if (len == 1) {
      switch (symbol[0]) {
        case 'B': return 0.73; case 'C': return 0.60; case 'N': return 0.54; case 'O': return 0.53;
        case 'P': return 0.94; case 'S': return 0.95; case 'I': return 1.25;
        default: return dbl;
      }
    } else if (len == 2) {
      const uint16_t k = (uint16_t)(((unsigned char)symbol[0] << 8) | (unsigned char)symbol[1]);
      switch (k) {
        case ('S' << 8) | 'I': return 1.00; case ('A' << 8) | 'S': return 1.14;
        case ('S' << 8) | 'E': return 1.07; case ('B' << 8) | 'R': return 1.10;
        default: return dbl;
      }
    }
    return dbl;
  }
  if (order >= 2) return dbl;
  if (order > 1) return single + (dbl - single) * (order - 1);
  return single;
}
inline std::string isoelectronic(const std::string& symbol, int charge) {
  if (charge == 0 || symbol.size() != 1) return symbol;
  int at = -1;
  switch (symbol[0]) {
    case 'B': at = 0; break; case 'C': at = 1; break; case 'N': at = 2; break; case 'O': at = 3; break; case 'F': at = 4; break;
    default: return symbol;
  }
  static const char PERIOD[5] = {'B', 'C', 'N', 'O', 'F'};
  const int moved = at - charge;
  return moved >= 0 && moved < 5 ? std::string(1, PERIOD[moved]) : symbol;
}
inline double bondLength(const std::string& a, const std::string& b, double order, bool aromatic, int chargeA, int chargeB) {
  if (chargeA == 0 && chargeB == 0) {
    const std::string& lo = a < b ? a : b;
    const std::string& hi = a < b ? b : a;
    const char bk = aromatic ? 'a' : order < 1.25 ? 's' : order < 1.75 ? 'p' : 'd';
    if (lo.size() == 1) {
      if (lo[0] == 'C') {
        if (hi.size() == 1) {
          if (hi[0] == 'C' && bk == 'a') return 1.398;
          if (hi[0] == 'F' && bk == 's') return 1.363;
          if (hi[0] == 'N') { if (bk == 's') return 1.429; if (bk == 'a') return 1.354; }
          if (hi[0] == 'O') { if (bk == 'p') return 1.263; if (bk == 'a') return 1.367; }
          if (hi[0] == 'S' && bk == 'a') return 1.714;
        } else if (hi == "SE" && bk == 'a') {
          return 1.855;
        }
      } else if (lo[0] == 'N' && hi.size() == 1) {
        if (hi[0] == 'N' && bk == 'a') return 1.340;
        if (hi[0] == 'O' && bk == 'p') return 1.240;
      } else if (lo[0] == 'O' && hi.size() == 1) {
        if (hi[0] == 'P') { if (bk == 's') return 1.593; if (bk == 'p') return 1.540; if (bk == 'd') return 1.491; }
        if (hi[0] == 'S') { if (bk == 's') return 1.520; if (bk == 'p') return 1.470; if (bk == 'd') return 1.455; }
      }
    }
  }
  if (chargeA != 0 || chargeB != 0) {
    const std::string ia = isoelectronic(a, chargeA), ib = isoelectronic(b, chargeB);
    return covalentRadius(ia, order, aromatic) + covalentRadius(ib, order, aromatic);
  }
  double sum = covalentRadius(a, order, aromatic) + covalentRadius(b, order, aromatic);
  return sum - 0 * 0;    // POLARITY is 0: sum - 0 * |electronegativity difference|, which is sum exactly
}
inline double vanDerWaalsRadius(const std::string& s) {
  const size_t len = s.size();
  if (len == 1) {
    switch (s[0]) {
      case 'H': return 1.10; case 'C': return 1.70; case 'N': return 1.55; case 'O': return 1.52;
      case 'F': return 1.47; case 'P': return 1.80; case 'S': return 1.80; case 'I': return 1.98;
      case 'B': return 1.92; case 'K': return 2.75;
      default: return 1.8;
    }
  }
  if (len == 2) {
    const uint16_t k = (uint16_t)(((unsigned char)s[0] << 8) | (unsigned char)s[1]);
    switch (k) {
      case ('S' << 8) | 'I': return 2.10; case ('C' << 8) | 'L': return 1.75; case ('S' << 8) | 'E': return 1.90;
      case ('B' << 8) | 'R': return 1.83; case ('N' << 8) | 'A': return 2.27; case ('M' << 8) | 'G': return 1.73;
      case ('C' << 8) | 'A': return 2.31; case ('Z' << 8) | 'N': return 1.39; case ('F' << 8) | 'E': return 2.00;
      default: return 1.8;
    }
  }
  return 1.8;
}
// pi: 0 false, 1 true, 2 "two"
inline double idealAngle(int sigmaCount, const std::string& symbol, int pi) {
  auto degrees = [](double v) { return (v * M_PI) / 180; };
  if (sigmaCount >= 4) return degrees(109.47);
  if (sigmaCount == 3) {
    if (symbol == "S" || symbol == "SE" || symbol == "P" || symbol == "AS") return degrees(106.0);
    if (pi == 1) return degrees(120);
    if (symbol == "N" || symbol == "P" || symbol == "AS") return degrees(107.0);
    return degrees(109.47);
  }
  if (sigmaCount == 2) {
    if (pi == 2) return degrees(180);
    if (pi == 1) return degrees(120);
    if (symbol == "O" || symbol == "S" || symbol == "SE") return degrees(104.5);
    return degrees(109.47);
  }
  return M_PI;
}
inline double polygonAngle(int size) { return ((size - 2) * M_PI) / size; }
inline double lawOfCosines(double a, double b, double angle) { return std::sqrt(a * a + b * b - 2 * a * b * jsmath::cos(angle)); }
inline double substituentWeight(double order, bool aromatic) {
  if (aromatic) return 0.5;
  if (order >= 3) return 1.5;
  if (order > 1) return order - 1;
  return 0;
}

// ---------------------------------------------------------------- conformer.js
struct Bounds {
  std::vector<double> lower, upper;
  int n = 0;
  std::vector<std::vector<int>> rings;
  std::vector<int> sigma, pi;
  std::vector<std::array<int, 5>> torsions;   // four atoms across a marked double bond, then 1 for cis or -1 for trans
};

inline int smallestSharedRing(const std::vector<std::vector<int>>& rings, int centre, int first, int second) {
  int best = -1;
  for (auto& r : rings) {
    auto has = [&](int a) { return std::find(r.begin(), r.end(), a) != r.end(); };
    if (!has(centre) || !has(first) || !has(second)) continue;
    if (best < 0 || (int)r.size() < best) best = (int)r.size();
  }
  return best;
}
inline bool ringBond(const std::vector<std::vector<int>>& rings, int a, int b) {
  for (auto& r : rings) {
    auto it = std::find(r.begin(), r.end(), a);
    if (it == r.end()) continue;
    int i = (int)(it - r.begin()), m = (int)r.size();
    if (r[(i + 1) % m] == b || r[(i - 1 + m) % m] == b) return true;
  }
  return false;
}
inline bool flatDoubleBond(const Graph& g, const Bond& b) {   // C=C, C=N or N=N
  auto flat = [&](int atom) { return g.atoms[atom].symbol == "C" || g.atoms[atom].symbol == "N"; };
  return b.order == 2 && !b.aromatic && flat(b.from) && flat(b.to);
}
inline bool isPlanarRing(const Graph& g, const std::vector<int>& ring) {
  for (int atom : ring) {
    if (g.atoms[atom].aromatic) continue;
    int sigma = 0;
    bool hasDouble = false;
    for (auto& b : g.bonds) if (b.from == atom || b.to == atom) { ++sigma; if (b.geo() >= 2) hasDouble = true; }
    sigma += g.atoms[atom].hasHydrogens ? g.atoms[atom].hydrogens : 0;
    if (!(sigma == 3 && hasDouble)) return false;
  }
  return true;
}

// each amide, thioamide, urea and carbamate as {O, C, N}: its nitrogen is trigonal and its C-N bond does not twist
inline std::vector<std::array<int, 3>> amideGroups(const Graph& g, const std::vector<std::vector<Step>>& lists) {
  std::vector<std::array<int, 3>> groups;
  for (int c = 0; c < (int)g.atoms.size(); ++c) {
    if (g.atoms[c].symbol != "C" || g.atoms[c].aromatic) continue;
    for (auto& o : lists[c]) {
      if (o.order != 2 || (g.atoms[o.atom].symbol != "O" && g.atoms[o.atom].symbol != "S")) continue;
      for (auto& s : lists[c])
        if (s.order == 1 && g.atoms[s.atom].symbol == "N" && lists[s.atom].size() > 1 && lists[s.atom].size() + g.atoms[s.atom].hydrogens == 3)
          groups.push_back({o.atom, c, s.atom});
    }
  }
  return groups;
}

inline Bounds distanceBounds(const Graph& g) {
  const double BOND_SLACK = 0.01, ANGLE_SLACK = 0.04, CHAIN_ANGLE_SLACK = (2.5 * M_PI) / 180, RING_ANGLE_SLACK = (1.2 * M_PI) / 180,
               RING_SLACK = 0.10, CLASH_FRACTION = 0.8, VSEPR_STRENGTH = 11;
  int n = (int)g.atoms.size();
  Bounds B;
  B.n = n;
  B.lower.assign((size_t)n * n, 0);
  B.upper.assign((size_t)n * n, 1000);
  auto lists = adjacency(g);
  B.rings = smallestRings(g);
  const auto& rings = B.rings;
  auto setBound = [&](int i, int j, double low, double high) {
    size_t at = (size_t)i * n + j, back = (size_t)j * n + i;
    double newLow = jmax(B.lower[at], low), newHigh = jmin(B.upper[at], high);
    B.lower[at] = newLow; B.lower[back] = newLow;
    B.upper[at] = newHigh; B.upper[back] = newHigh;
  };
  for (int i = 0; i < n; ++i) { B.lower[(size_t)i * n + i] = 0; B.upper[(size_t)i * n + i] = 0; }
  // Depth-3 capped topological neighborhood (exact equivalent of hops[i*n+j] < 4, O(N) with zero per-atom allocs).
  std::vector<uint8_t> near3((size_t)n * n, 0);
  {
    std::vector<int> qCur, qNxt;
    qCur.reserve(32);
    qNxt.reserve(32);
    for (int start = 0; start < n; ++start) {
      uint8_t* row = near3.data() + (size_t)start * n;
      row[start] = 1;
      qCur.clear();
      qCur.push_back(start);
      for (int depth = 0; depth < 3 && !qCur.empty(); ++depth) {
        qNxt.clear();
        for (int atom : qCur) {
          for (const auto& s : lists[atom]) {
            if (!row[s.atom]) {
              row[s.atom] = 1;
              if (depth < 2) qNxt.push_back(s.atom);
            }
          }
        }
        qCur.swap(qNxt);
      }
    }
  }
  // Precompute per-atom ring membership (CSR) for O(1) ring queries.
  std::vector<int> atomRingOff((size_t)n + 1, 0);
  for (size_t ri = 0; ri < rings.size(); ++ri) {
    for (int a : rings[ri]) ++atomRingOff[(size_t)a + 1];
  }
  for (int i = 0; i < n; ++i) atomRingOff[(size_t)i + 1] += atomRingOff[(size_t)i];
  std::vector<int> atomRingIds((size_t)atomRingOff[(size_t)n]);
  {
    std::vector<int> cur(atomRingOff.begin(), atomRingOff.begin() + n);
    for (size_t ri = 0; ri < rings.size(); ++ri) {
      for (int a : rings[ri]) atomRingIds[(size_t)cur[(size_t)a]++] = (int)ri;
    }
  }
  auto smallestSharedRingFast = [&](int centre, int first, int second) -> int {
    int best = -1;
    const int beg = atomRingOff[(size_t)centre], end = atomRingOff[(size_t)centre + 1];
    for (int idx = beg; idx < end; ++idx) {
      const auto& r = rings[(size_t)atomRingIds[(size_t)idx]];
      const int sz = (int)r.size();
      if (best >= 0 && sz >= best) continue;
      bool hasF = false, hasS = false;
      for (int a : r) {
        if (a == first) hasF = true;
        if (a == second) hasS = true;
      }
      if (hasF && hasS) best = sz;
    }
    return best;
  };
  auto ringBondFast = [&](int a, int b) -> bool {
    const int beg = atomRingOff[(size_t)a], end = atomRingOff[(size_t)a + 1];
    for (int idx = beg; idx < end; ++idx) {
      const auto& r = rings[(size_t)atomRingIds[(size_t)idx]];
      const int m = (int)r.size();
      for (int i = 0; i < m; ++i) {
        if (r[i] == a) {
          if (r[(i + 1) % m] == b || r[(i - 1 + m) % m] == b) return true;
        }
      }
    }
    return false;
  };

  std::vector<double> bondLen(g.bonds.size());
  for (size_t bi = 0; bi < g.bonds.size(); ++bi) {
    const auto& b = g.bonds[bi];
    double length = bondLength(g.atoms[b.from].symbol, g.atoms[b.to].symbol, b.geo(), b.aromatic, g.atoms[b.from].charge, g.atoms[b.to].charge);
    setBound(b.from, b.to, length - BOND_SLACK, length + BOND_SLACK);
    bondLen[bi] = length;
  }
  auto distance = [&](int a, int b, double& out) -> bool {
    const auto& nb = lists[a];
    for (int k = (int)nb.size() - 1; k >= 0; --k) {
      if (nb[(size_t)k].atom == b) { out = bondLen[(size_t)nb[(size_t)k].bond]; return true; }
    }
    return false;
  };
  B.sigma.resize(n); B.pi.resize(n);
  for (int i = 0; i < n; ++i) {
    B.sigma[i] = (int)lists[i].size() + (g.atoms[i].hasHydrogens ? g.atoms[i].hydrogens : 0);
    if (g.atoms[i].aromatic) { B.pi[i] = 1; continue; }
    int extra = 0;
    for (auto& s : lists[i]) {
      double order = g.bonds[s.bond].geo();
      if (order >= 3) extra += 2;
      else if (order > 1) extra += 1;
    }
    B.pi[i] = extra >= 2 ? 2 : extra == 1 ? 1 : 0;
  }
  const auto& sigma = B.sigma;
  const auto& pi = B.pi;
  const auto amides = amideGroups(g, lists);
  for (auto& amide : amides) B.pi[amide[2]] = 1;
  // cyclicRingAngles: flat 4*n table for ring sizes 3..6 (the first ring that sets it).
  std::vector<double> ringAngleVal((size_t)n * 4, 0.0);
  std::vector<uint8_t> hasRingAngle((size_t)n * 4, 0);
  for (auto& ring : rings) {
    int m = (int)ring.size();
    if (m < 3 || m > 6) continue;
    double sides[6];
    bool missing = false;
    for (int i = 0; i < m; ++i) { double d; if (!distance(ring[i], ring[(i + 1) % m], d)) { missing = true; break; } sides[i] = d; }
    if (missing) continue;
    double longest = -INFINITY;
    for (int i = 0; i < m; ++i) longest = jmax(longest, sides[i]);
    double low = longest / 2, high = longest * m;
    auto turn = [&](double radius) {
      double total = 0;
      for (int i = 0; i < m; ++i) total = total + 2 * jsmath::asin(jmin(1, sides[i] / (2 * radius)));
      return total;
    };
    if (turn(high) > 2 * M_PI) continue;
    for (int step = 0; step < 60; ++step) {
      double middle = (low + high) / 2;
      if (turn(middle) > 2 * M_PI) low = middle; else high = middle;
    }
    double radius = (low + high) / 2;
    double half[6];
    for (int i = 0; i < m; ++i) half[i] = jsmath::asin(jmin(1, sides[i] / (2 * radius)));
    const size_t rowOff = (size_t)(m - 3) * (size_t)n;
    for (int i = 0; i < m; ++i) {
      double before = half[(i - 1 + m) % m], after = half[i];
      const size_t slot = rowOff + (size_t)ring[i];
      if (!hasRingAngle[slot]) { hasRingAngle[slot] = 1; ringAngleVal[slot] = M_PI - before - after; }
    }
  }
  auto vseprAngle = [&](int centre, int first, int second) {
    double base = idealAngle(sigma[centre], g.atoms[centre].symbol, pi[centre]);
    const auto& nb = lists[centre];
    if (nb.size() < 3) return base;
    auto weightOf = [&](const Step& s) { return substituentWeight(g.bonds[s.bond].geo(), g.bonds[s.bond].aromatic); };
    double total = 0;
    for (auto& s : nb) total += weightOf(s);
    double mean = total / nb.size();
    const Step *a = nullptr, *b = nullptr;
    for (auto& s : nb) if (s.atom == first) { a = &s; break; }
    for (auto& s : nb) if (s.atom == second) { b = &s; break; }
    if (!a || !b) return base;
    double shift = (weightOf(*a) + weightOf(*b) - 2 * mean) * VSEPR_STRENGTH;
    double deg = jmax(60, jmin(180, (base * 180) / M_PI + shift));
    return (deg * M_PI) / 180;
  };
  struct Estimate { int first, second; double low, high; int shared; double da, db; };
  std::vector<Estimate> estimates;
  estimates.reserve((size_t)n * 3);
  // Flat open-addressed table mapping packed (min(first,second), max(first,second)) -> estimates index.
  struct PairIdxMap {
    std::vector<uint64_t> keys;
    std::vector<size_t> vals;
    size_t mask = 0, count = 0;
    static inline uint64_t mix(uint64_t x) noexcept {
      x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x;
    }
    void init(size_t expected) {
      size_t cap = 32;
      while (cap < expected * 2 + 16) cap <<= 1;
      keys.assign(cap, UINT64_MAX);
      vals.assign(cap, 0);
      mask = cap - 1;
      count = 0;
    }
    void grow() {
      std::vector<uint64_t> ok = std::move(keys);
      std::vector<size_t> ov = std::move(vals);
      const size_t cap = ok.size() * 2;
      keys.assign(cap, UINT64_MAX);
      vals.assign(cap, 0);
      mask = cap - 1;
      count = 0;
      for (size_t i = 0; i < ok.size(); ++i) {
        if (ok[i] == UINT64_MAX) continue;
        size_t p = (size_t)mix(ok[i]) & mask;
        while (keys[p] != UINT64_MAX) p = (p + 1) & mask;
        keys[p] = ok[i]; vals[p] = ov[i]; ++count;
      }
    }
    size_t findOrInsert(uint64_t k, size_t newVal, bool& inserted) {
      if ((count + 1) * 2 >= keys.size()) grow();
      size_t p = (size_t)mix(k) & mask;
      while (keys[p] != UINT64_MAX) {
        if (keys[p] == k) { inserted = false; return vals[p]; }
        p = (p + 1) & mask;
      }
      keys[p] = k; vals[p] = newVal; ++count; inserted = true; return newVal;
    }
  };
  PairIdxMap estimateAt;
  estimateAt.init((size_t)n * 3);
  for (int centre = 0; centre < n; ++centre) {
    const auto& nb = lists[centre];
    for (size_t a = 0; a < nb.size(); ++a)
      for (size_t b = a + 1; b < nb.size(); ++b) {
        int first = nb[a].atom, second = nb[b].atom;
        double da, db;
        if (!distance(centre, first, da) || !distance(centre, second, db)) continue;
        int shared = smallestSharedRingFast(centre, first, second);
        double angle;
        if (shared >= 0 && shared <= 5) {
          const size_t slot = shared >= 3 ? (size_t)(shared - 3) * (size_t)n + (size_t)centre : 0;
          angle = (shared >= 3 && hasRingAngle[slot]) ? ringAngleVal[slot] : polygonAngle(shared);
        } else {
          angle = vseprAngle(centre, first, second);
        }
        double d = lawOfCosines(da, db, angle);
        const uint32_t u = (uint32_t)(first < second ? first : second);
        const uint32_t v = (uint32_t)(first < second ? second : first);
        bool inserted = false;
        const size_t idx = estimateAt.findOrInsert(((uint64_t)u << 32) | v, estimates.size(), inserted);
        if (inserted) {
          estimates.push_back({first, second, d, d, shared, da, db});
        } else {
          Estimate& s = estimates[idx];
          s.low = jmin(s.low, d);
          s.high = jmax(s.high, d);
          s.shared = s.shared < 0 ? shared : shared < 0 ? s.shared : std::min(s.shared, shared);
        }
      }
  }
  for (auto& e : estimates) {
    double tolerance = e.shared >= 0 ? RING_ANGLE_SLACK : CHAIN_ANGLE_SLACK;
    auto spread = [&](double d, int sign) {
      double a = e.da, b = e.db;
      double cosine = (a * a + b * b - d * d) / (2 * a * b);
      double angle = jsmath::acos(jmax(-1, jmin(1, cosine)));
      double widened = jmax(0, jmin(M_PI, angle + sign * tolerance));
      return lawOfCosines(a, b, widened);
    };
    bool linear = e.high > 0.999 * (e.da + e.db);
    if (linear) setBound(e.first, e.second, e.da + e.db - 2 * BOND_SLACK, e.da + e.db + 2 * BOND_SLACK);
    else setBound(e.first, e.second, spread(e.low, -1), spread(e.high, 1));
  }
  auto isPlanarRingFast = [&](const std::vector<int>& ring) -> bool {
    for (int atom : ring) {
      if (g.atoms[atom].aromatic) continue;
      int sig = 0;
      bool hasDouble = false;
      for (const auto& s : lists[atom]) { ++sig; if (g.bonds[s.bond].geo() >= 2) hasDouble = true; }
      sig += g.atoms[atom].hasHydrogens ? g.atoms[atom].hydrogens : 0;
      if (!(sig == 3 && hasDouble)) return false;
    }
    return true;
  };
  for (auto& ring : rings) {
    int m = (int)ring.size();
    if (m > 7 || !isPlanarRingFast(ring)) continue;
    double total = 0;
    bool missing = false;
    for (int i = 0; i < m; ++i) { double d; if (!distance(ring[i], ring[(i + 1) % m], d)) { missing = true; break; } total += d; }
    if (missing) continue;
    double side = total / m, radius = side / (2 * jsmath::sin(M_PI / m));
    for (int a = 0; a < m; ++a)
      for (int b = a + 1; b < m; ++b) {
        int separation = std::min(b - a, m - (b - a));
        if (separation < 3) continue;
        double angle = (2 * M_PI * separation) / m, d = 2 * radius * jsmath::sin(angle / 2);
        setBound(ring[a], ring[b], d - RING_SLACK, d + RING_SLACK);
      }
  }
  auto ringAwareAngle = [&](int centre, int first, int second) {
    int shared = smallestSharedRingFast(centre, first, second);
    return shared >= 0 && shared <= 5 ? polygonAngle(shared) : idealAngle(sigma[centre], g.atoms[centre].symbol, pi[centre]);
  };
  const double cos0 = jsmath::cos(0.0), sin0 = jsmath::sin(0.0);
  const double cosPi = jsmath::cos(M_PI), sinPi = jsmath::sin(M_PI);
  auto distanceCisTrans = [&](int i, int j, int k, int l, double& cisOut, double& transOut) -> bool {
    double dij, djk, dkl;
    if (!distance(i, j, dij) || !distance(j, k, djk) || !distance(k, l, dkl)) return false;
    double angleIJK = ringAwareAngle(j, i, k), angleJKL = ringAwareAngle(k, j, l);
    double kp0 = djk;
    double ip0 = dij * jsmath::cos(angleIJK), ip1 = dij * jsmath::sin(angleIJK), ip2 = 0;
    double lx = kp0 - dkl * jsmath::cos(angleJKL), radial = dkl * jsmath::sin(angleJKL);
    cisOut = jsmath::hypot(ip0 - lx, ip1 - radial * cos0, ip2 - radial * sin0);
    transOut = jsmath::hypot(ip0 - lx, ip1 - radial * cosPi, ip2 - radial * sinPi);
    return true;
  };
  auto distanceAt = [&](int i, int j, int k, int l, double dihedral, double& out) {
    double dij, djk, dkl;
    if (!distance(i, j, dij) || !distance(j, k, djk) || !distance(k, l, dkl)) return false;
    double angleIJK = ringAwareAngle(j, i, k), angleJKL = ringAwareAngle(k, j, l);
    double kp0 = djk;
    double ip0 = dij * jsmath::cos(angleIJK), ip1 = dij * jsmath::sin(angleIJK), ip2 = 0;
    double lx = kp0 - dkl * jsmath::cos(angleJKL), radial = dkl * jsmath::sin(angleJKL);
    double lp0 = lx, lp1 = radial * jsmath::cos(dihedral), lp2 = radial * jsmath::sin(dihedral);
    out = jsmath::hypot(ip0 - lp0, ip1 - lp1, ip2 - lp2);
    return true;
  };
  for (auto& bond : g.bonds) {
    bool inRing = ringBondFast(bond.from, bond.to);
    bool rotatable = bond.geo() < 1.5 && !inRing;
    bool stereo = flatDoubleBond(g, bond) && (!inRing || smallestSharedRingFast(bond.from, bond.to, bond.to) >= 8);
    for (auto& first : lists[bond.from]) {
      if (first.atom == bond.to) continue;
      for (auto& second : lists[bond.to]) {
        if (second.atom == bond.from || second.atom == first.atom) continue;
        double cis, trans;
        if (!distanceCisTrans(first.atom, bond.from, bond.to, second.atom, cis, trans)) continue;
        int same = stereo ? g.bonds[first.bond].sideAt(bond.from) * g.bonds[second.bond].sideAt(bond.to) : 0;
        if (same != 0) B.torsions.push_back({first.atom, bond.from, bond.to, second.atom, same});
        if (same > 0) setBound(first.atom, second.atom, cis - ANGLE_SLACK, cis + 4 * ANGLE_SLACK);
        else if (same < 0) setBound(first.atom, second.atom, trans - ANGLE_SLACK, trans + 2 * ANGLE_SLACK);
        else if (rotatable || !inRing) setBound(first.atom, second.atom, jmin(cis, trans) - ANGLE_SLACK, jmax(cis, trans) + ANGLE_SLACK);
      }
    }
  }
  // Precompute per-atom VdW radii once in O(N) and fuse clash + floor passes over upper triangle.
  std::vector<double> vdw((size_t)n);
  for (int i = 0; i < n; ++i) vdw[(size_t)i] = vanDerWaalsRadius(g.atoms[i].symbol);
  for (int i = 0; i < n; ++i) {
    const double vdwi = vdw[(size_t)i];
    const uint8_t* nearRow = near3.data() + (size_t)i * n;
    double* lowRow = B.lower.data() + (size_t)i * n;
    const double* upRow = B.upper.data() + (size_t)i * n;
    for (int j = i + 1; j < n; ++j) {
      double lo = lowRow[j];
      const double up = upRow[j];
      if (!nearRow[j]) {
        double clash = CLASH_FRACTION * (vdwi + vdw[(size_t)j]);
        double capped = jmin(clash, up);
        if (capped > lo) lo = capped;
      }
      if (!(lo > 0.1)) lo = jmin(1.0, up * 0.5);
      if (lo != lowRow[j]) {
        lowRow[j] = lo;
        B.lower[(size_t)j * n + i] = lo;
      }
    }
  }
  for (auto [o, c, nitrogen] : amides) {     // a secondary amide outside a ring is trans
    if (lists[nitrogen].size() != 2 || ringBondFast(c, nitrogen)) continue;
    int next = lists[nitrogen][lists[nitrogen][0].atom == c].atom;
    double cis;
    if (distanceAt(o, c, nitrogen, next, 0, cis)) setBound(o, next, 0, cis + 2 * ANGLE_SLACK);
  }
  return B;
}

#if LF_CHEM_X86_AVX512F
__attribute__((target("avx512f"), noinline))
inline void smoothUpperRowAvx512F(double* uRow, const double* ukp, double ik, int jBeg, int n) noexcept {
  const __m512d vIk = _mm512_set1_pd(ik);
  int j = jBeg;
  for (; j + 8 <= n; j += 8) {
    const __m512d through = _mm512_add_pd(vIk, _mm512_loadu_pd(ukp + j));
    const __m512d cur = _mm512_loadu_pd(uRow + j);
    const __mmask8 lt = _mm512_cmp_pd_mask(through, cur, _CMP_LT_OQ);
    if (lt) _mm512_storeu_pd(uRow + j, _mm512_mask_mov_pd(cur, lt, through));
  }
  for (; j < n; ++j) {
    const double through = ik + ukp[j];
    if (through < uRow[j]) uRow[j] = through;
  }
}
__attribute__((target("avx512f"), noinline))
inline void smoothLowerRowAvx512F(double* lRow, const double* lkp, const double* ukp,
                                  double lik, double uik, int jBeg, int n) noexcept {
  const __m512d vLik = _mm512_set1_pd(lik);
  const __m512d vUik = _mm512_set1_pd(uik);
  int j = jBeg;
  for (; j + 8 <= n; j += 8) {
    const __m512d a = _mm512_sub_pd(vLik, _mm512_loadu_pd(ukp + j));
    const __m512d b = _mm512_sub_pd(_mm512_loadu_pd(lkp + j), vUik);
    const __m512d best = _mm512_mask_mov_pd(b, _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ), a);
    const __m512d cur = _mm512_loadu_pd(lRow + j);
    const __mmask8 gt = _mm512_cmp_pd_mask(best, cur, _CMP_GT_OQ);
    if (gt) _mm512_storeu_pd(lRow + j, _mm512_mask_mov_pd(cur, gt, best));
  }
  for (; j < n; ++j) {
    const double a = lik - ukp[j], b = lkp[j] - uik;
    const double best = a > b ? a : b;
    if (best > lRow[j]) lRow[j] = best;
  }
}
#endif
#if LF_CHEM_X86_AVX2
__attribute__((target("avx2"), noinline))
inline void smoothUpperRowAvx2(double* uRow, const double* ukp, double ik, int jBeg, int n) noexcept {
  const __m256d vIk = _mm256_set1_pd(ik);
  int j = jBeg;
  for (; j + 4 <= n; j += 4) {
    const __m256d through = _mm256_add_pd(vIk, _mm256_loadu_pd(ukp + j));
    const __m256d cur = _mm256_loadu_pd(uRow + j);
    const __m256d lt = _mm256_cmp_pd(through, cur, _CMP_LT_OQ);
    if (_mm256_movemask_pd(lt)) _mm256_storeu_pd(uRow + j, _mm256_blendv_pd(cur, through, lt));
  }
  for (; j < n; ++j) {
    const double through = ik + ukp[j];
    if (through < uRow[j]) uRow[j] = through;
  }
}
__attribute__((target("avx2"), noinline))
inline void smoothLowerRowAvx2(double* lRow, const double* lkp, const double* ukp,
                               double lik, double uik, int jBeg, int n) noexcept {
  const __m256d vLik = _mm256_set1_pd(lik);
  const __m256d vUik = _mm256_set1_pd(uik);
  int j = jBeg;
  for (; j + 4 <= n; j += 4) {
    const __m256d a = _mm256_sub_pd(vLik, _mm256_loadu_pd(ukp + j));
    const __m256d b = _mm256_sub_pd(_mm256_loadu_pd(lkp + j), vUik);
    const __m256d best = _mm256_blendv_pd(b, a, _mm256_cmp_pd(a, b, _CMP_GT_OQ));
    const __m256d cur = _mm256_loadu_pd(lRow + j);
    const __m256d gt = _mm256_cmp_pd(best, cur, _CMP_GT_OQ);
    if (_mm256_movemask_pd(gt)) _mm256_storeu_pd(lRow + j, _mm256_blendv_pd(cur, best, gt));
  }
  for (; j < n; ++j) {
    const double a = lik - ukp[j], b = lkp[j] - uik;
    const double best = a > b ? a : b;
    if (best > lRow[j]) lRow[j] = best;
  }
}
#endif

inline void checkBoundsMatrix(const char* fn, const Bounds& B) {
  if (B.n < 0)
    throw std::runtime_error(std::string(fn) + ": negative atom count");
  const size_t n = (size_t)B.n;
  if (n > 0 && n > std::numeric_limits<size_t>::max() / n)
    throw std::runtime_error(std::string(fn) + ": atom pair count overflow");
  const size_t nn = n * n;
  if (B.lower.size() < nn)
    throw std::runtime_error(std::string(fn) + ": lower bounds shorter than n * n");
  if (B.upper.size() < nn)
    throw std::runtime_error(std::string(fn) + ": upper bounds shorter than n * n");
}

inline int smoothBounds(Bounds& B) {
  checkBoundsMatrix("smoothBounds", B);
  int n = B.n;
  auto& lower = B.lower;
  auto& upper = B.upper;
  bool fastPath = true;
  for (int i = 0; i < n && fastPath; ++i) {
    if (!(upper[(size_t)i * n + i] == 0.0 && lower[(size_t)i * n + i] == 0.0)) { fastPath = false; break; }
    for (int j = i + 1; j < n; ++j) {
      double lo = lower[(size_t)i * n + j], hi = upper[(size_t)i * n + j];
      if (!(lo >= 0.0 && hi >= 0.0 && std::isfinite(lo) && std::isfinite(hi)
            && lo == lower[(size_t)j * n + i] && hi == upper[(size_t)j * n + i])) {
        fastPath = false;
        break;
      }
    }
  }
  if (!fastPath) {
    for (int k = 0; k < n; ++k)
      for (int i = 0; i < n; ++i) {
        double ik = upper[(size_t)i * n + k];
        for (int j = i + 1; j < n; ++j) {
          double through = ik + upper[(size_t)k * n + j];
          if (through < upper[(size_t)i * n + j]) { upper[(size_t)i * n + j] = through; upper[(size_t)j * n + i] = through; }
        }
      }
    for (int k = 0; k < n; ++k)
      for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
          double a = lower[(size_t)i * n + k] - upper[(size_t)k * n + j], b = lower[(size_t)k * n + j] - upper[(size_t)i * n + k];
          double best = jmax(a, b);
          if (best > lower[(size_t)i * n + j]) { lower[(size_t)i * n + j] = best; lower[(size_t)j * n + i] = best; }
        }
    int contradictions = 0;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j)
        if (lower[(size_t)i * n + j] > upper[(size_t)i * n + j] + 1e-9) ++contradictions;
    return contradictions;
  }
  // Symmetric non-negative finite matrices: row/col k are invariant during step k (since diag == 0),
  // so only the contiguous upper triangle is updated during O(N^3) smoothing and mirrored once at the end.
#if LF_CHEM_X86_AVX512F
  const bool useAvx512F = n >= 16 && lf::detail::hasAvx512F();
#endif
#if LF_CHEM_X86_AVX2
  const bool useAvx2 = n >= 8 && lf::detail::hasAvx2();
#endif
  std::vector<double> uk(n), lk(n);
  for (int k = 0; k < n; ++k) {
    for (int m = 0; m < k; ++m) uk[m] = upper[(size_t)m * n + k];
    uk[k] = 0.0;
    for (int m = k + 1; m < n; ++m) uk[m] = upper[(size_t)k * n + m];
    const double* ukp = uk.data();
    for (int i = 0; i < n; ++i) {
      if (i == k) continue;
      const double ik = ukp[i];
      double* uRow = upper.data() + (size_t)i * n;
#if LF_CHEM_X86_AVX512F
      if (useAvx512F && n - (i + 1) >= 8) { smoothUpperRowAvx512F(uRow, ukp, ik, i + 1, n); continue; }
#endif
#if LF_CHEM_X86_AVX2
      if (useAvx2 && n - (i + 1) >= 4) { smoothUpperRowAvx2(uRow, ukp, ik, i + 1, n); continue; }
#endif
#if LF_CHEM_ARM_NEON
      {
        const float64x2_t vIk = vdupq_n_f64(ik);
        int j = i + 1;
        for (; j + 2 <= n; j += 2) {
          const float64x2_t through = vaddq_f64(vIk, vld1q_f64(ukp + j));
          const float64x2_t cur = vld1q_f64(uRow + j);
          const uint64x2_t lt = vcltq_f64(through, cur);
          if (vgetq_lane_u64(lt, 0) | vgetq_lane_u64(lt, 1))
            vst1q_f64(uRow + j, vbslq_f64(lt, through, cur));
        }
        for (; j < n; ++j) {
          const double through = ik + ukp[j];
          if (through < uRow[j]) uRow[j] = through;
        }
        continue;
      }
#endif
      for (int j = i + 1; j < n; ++j) {
        const double through = ik + ukp[j];
        if (through < uRow[j]) uRow[j] = through;
      }
    }
  }
  for (int k = 0; k < n; ++k) {
    for (int m = 0; m < k; ++m) { lk[m] = lower[(size_t)m * n + k]; uk[m] = upper[(size_t)m * n + k]; }
    lk[k] = 0.0; uk[k] = 0.0;
    for (int m = k + 1; m < n; ++m) { lk[m] = lower[(size_t)k * n + m]; uk[m] = upper[(size_t)k * n + m]; }
    const double* lkp = lk.data();
    const double* ukp = uk.data();
    for (int i = 0; i < n; ++i) {
      if (i == k) continue;
      const double lik = lkp[i], uik = ukp[i];
      double* lRow = lower.data() + (size_t)i * n;
#if LF_CHEM_X86_AVX512F
      if (useAvx512F && n - (i + 1) >= 8) { smoothLowerRowAvx512F(lRow, lkp, ukp, lik, uik, i + 1, n); continue; }
#endif
#if LF_CHEM_X86_AVX2
      if (useAvx2 && n - (i + 1) >= 4) { smoothLowerRowAvx2(lRow, lkp, ukp, lik, uik, i + 1, n); continue; }
#endif
#if LF_CHEM_ARM_NEON
      {
        const float64x2_t vLik = vdupq_n_f64(lik);
        const float64x2_t vUik = vdupq_n_f64(uik);
        int j = i + 1;
        for (; j + 2 <= n; j += 2) {
          const float64x2_t a = vsubq_f64(vLik, vld1q_f64(ukp + j));
          const float64x2_t b = vsubq_f64(vld1q_f64(lkp + j), vUik);
          const float64x2_t best = vbslq_f64(vcgtq_f64(a, b), a, b);
          const float64x2_t cur = vld1q_f64(lRow + j);
          const uint64x2_t gt = vcgtq_f64(best, cur);
          if (vgetq_lane_u64(gt, 0) | vgetq_lane_u64(gt, 1))
            vst1q_f64(lRow + j, vbslq_f64(gt, best, cur));
        }
        for (; j < n; ++j) {
          const double a = lik - ukp[j], b = lkp[j] - uik;
          const double best = a > b ? a : b;
          if (best > lRow[j]) lRow[j] = best;
        }
        continue;
      }
#endif
      for (int j = i + 1; j < n; ++j) {
        const double a = lik - ukp[j], b = lkp[j] - uik;
        const double best = a > b ? a : b;
        if (best > lRow[j]) lRow[j] = best;
      }
    }
  }
  int contradictions = 0;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double lo = lower[(size_t)i * n + j], hi = upper[(size_t)i * n + j];
      lower[(size_t)j * n + i] = lo;
      upper[(size_t)j * n + i] = hi;
      if (lo > hi + 1e-9) ++contradictions;
    }
  }
  return contradictions;
}

inline std::vector<std::array<int, 4>> planarQuadruples(const Graph& g, const std::vector<std::vector<int>>& rings) {
  std::vector<std::array<int, 4>> q;
  for (auto& r : rings) {
    int m = (int)r.size();
    if (m < 4 || m > 7 || !isPlanarRing(g, r)) continue;
    for (int i = 0; i < m; ++i) q.push_back({r[i], r[(i + 1) % m], r[(i + 2) % m], r[(i + 3) % m]});
  }
  auto lists = adjacency(g);
  for (auto [o, c, nitrogen] : amideGroups(g, lists)) {
    if (smallestSharedRing(rings, c, nitrogen, nitrogen) == 4) continue;     // (a beta-lactam's nitrogen is pyramidal)
    const auto& nb = lists[nitrogen];
    q.push_back({o, c, nitrogen, nb[nb[0].atom == c].atom});
    if (nb.size() == 3) q.push_back({nb[0].atom, nb[1].atom, nb[2].atom, nitrogen});
  }
  for (int index = 0; index < (int)g.atoms.size(); ++index) {
    const Atom& a = g.atoms[index];
    int sigma = (int)lists[index].size() + (a.hasHydrogens ? a.hydrogens : 0);
    if (sigma != 3 || lists[index].size() != 3) continue;
    if (a.symbol == "S" || a.symbol == "SE" || a.symbol == "P" || a.symbol == "AS") continue;
    bool hasPi = a.aromatic;
    for (auto& s : lists[index]) if (g.bonds[s.bond].geo() > 1) hasPi = true;
    if (!hasPi) continue;
    q.push_back({lists[index][0].atom, lists[index][1].atom, lists[index][2].atom, index});
  }
  for (auto& b : g.bonds) {      // an unmarked double bond is flat, either way round
    if (!flatDoubleBond(g, b) || (b.side[0] && b.side[1]) || lists[b.from].size() < 2 || lists[b.to].size() < 2) continue;
    q.push_back({lists[b.from][lists[b.from][0].atom == b.to].atom, b.from, b.to, lists[b.to][lists[b.to][0].atom == b.from].atom});
  }
  return q;
}

inline std::vector<std::array<int, 3>> linearTriples(const Graph& g, const std::vector<int>& sigma, const std::vector<int>& pi) {
  auto lists = adjacency(g);
  std::vector<std::array<int, 3>> t;
  for (int index = 0; index < (int)g.atoms.size(); ++index) {
    if (lists[index].size() != 2) continue;
    if (idealAngle(sigma[index], g.atoms[index].symbol, pi[index]) < M_PI - 0.01) continue;
    t.push_back({lists[index][0].atom, index, lists[index][1].atom});
  }
  return t;
}

// generator(seed): xorshift - with JavaScript's ARITHMETIC `>>` in its middle step, mirrored
struct Xorshift {
  uint32_t state;
  explicit Xorshift(double seed) {
    uint32_t s = 0;
    if (std::isfinite(seed)) {
      const double r = std::fmod(std::trunc(seed), 4294967296.0);
      if (std::isfinite(r)) s = (uint32_t)(int64_t)r;
    }
    state = s ? s : 1;
  }
  double operator()() {
    state ^= state << 13;
    state ^= (uint32_t)((int32_t)state >> 17);
    state ^= state << 5;
    return state / 4294967296.0;
  }
};

inline void cross3(const double* p, const double* q, double* r) {
  r[0] = p[1] * q[2] - p[2] * q[1]; r[1] = p[2] * q[0] - p[0] * q[2]; r[2] = p[0] * q[1] - p[1] * q[0];
}
struct Restraints { std::vector<std::array<int, 4>> planar; std::vector<std::array<int, 3>> linear; std::vector<Centre> chiral; };
struct Refined { std::vector<double> coordinates; double error; int steps; };

namespace detail {

#if LF_CHEM_SSE2
inline double fastSqrtBase(double x) noexcept {
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
}
#else
inline double fastSqrtBase(double x) noexcept {
  return std::sqrt(x);
}
#endif

// Bit-exact Math.hypot over a contiguous array when max = max_i |v[i]| and hasNan are already known.
inline double hypotPreMax(const double* v, int n, double maxVal, bool hasNan) {
  if (maxVal == INFINITY) return INFINITY;
  if (hasNan) return NAN;
  if (maxVal == 0.0) return 0.0;
  double sum = 0.0, compensation = 0.0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    // Computing 4 divisions/squares together lets the compiler vectorize divpd/mulpd
    // while keeping the Kahan summation strictly sequential and bit-exact.
    double q[4];
    for (int k = 0; k < 4; ++k) {
      double d = std::fabs(v[i + k]) / maxVal;
      q[k] = d * d;
    }
    for (int k = 0; k < 4; ++k) {
      double summand = q[k] - compensation;
      double preliminary = sum + summand;
      compensation = (preliminary - sum) - summand;
      sum = preliminary;
    }
  }
  for (; i < n; ++i) {
    double d = std::fabs(v[i]) / maxVal;
    double summand = d * d - compensation;
    double preliminary = sum + summand;
    compensation = (preliminary - sum) - summand;
    sum = preliminary;
  }
  return fastSqrtBase(sum) * maxVal;
}

#if LF_CHEM_X86_AVX2
inline bool chemHasAvx2() noexcept { return lf::detail::hasAvx2(); }
#define LF_CHEM_AVX2_FN inline __attribute__((target("avx2"), noinline))
#define LF_CHEM_AVX2_INLINE __attribute__((always_inline, target("avx2"))) inline
#endif
#if defined(__GNUC__) || defined(__clang__)
#define LF_CHEM_ALWAYS_INLINE __attribute__((always_inline)) inline
#define LF_CHEM_RESTRICT __restrict__
#define LF_CHEM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LF_CHEM_ALWAYS_INLINE inline
#define LF_CHEM_RESTRICT
#define LF_CHEM_UNLIKELY(x) (x)
#endif

// 32-byte aligned 3D vector (w == 0.0 invariant) for aligned 256-bit AVX2 loads/stores without cache-line splits.
struct alignas(32) Vec4d {
  double x, y, z, w;
};

#if LF_CHEM_X86_AVX2
LF_CHEM_AVX2_INLINE double fastSqrtAvx2(double x) noexcept {
  const __m128d v = _mm_set_sd(x);
  return _mm_cvtsd_f64(_mm_sqrt_sd(v, v));
}

// Exact non-FMA (dx*dx + dy*dy) + dz*dz preserving left-to-right IEEE-754 summation order.
LF_CHEM_AVX2_INLINE __m128d dot3VecAvx2(__m256d d) noexcept {
  const __m256d sq = _mm256_mul_pd(d, d);
  const __m128d lo = _mm256_castpd256_pd128(sq);
  const __m128d hi = _mm256_extractf128_pd(sq, 1);
  const __m128d xy = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
  return _mm_add_sd(xy, hi);
}

LF_CHEM_AVX2_INLINE double dot3Avx2(__m256d d) noexcept {
  return _mm_cvtsd_f64(dot3VecAvx2(d));
}

// 4-wide batched dot3 over 4 Vec4d difference vectors (w == 0.0 invariant):
// returns [((x0^2+y0^2)+z0^2), ((x1^2+y1^2)+z1^2), ((x2^2+y2^2)+z2^2), ((x3^2+y3^2)+z3^2)] bit-exact.
LF_CHEM_AVX2_INLINE __m256d dot3x4Avx2(__m256d d0, __m256d d1, __m256d d2, __m256d d3) noexcept {
  const __m256d s0 = _mm256_mul_pd(d0, d0);
  const __m256d s1 = _mm256_mul_pd(d1, d1);
  const __m256d s2 = _mm256_mul_pd(d2, d2);
  const __m256d s3 = _mm256_mul_pd(d3, d3);
  const __m256d xy01 = _mm256_add_pd(_mm256_unpacklo_pd(s0, s1), _mm256_unpackhi_pd(s0, s1));
  const __m256d xy23 = _mm256_add_pd(_mm256_unpacklo_pd(s2, s3), _mm256_unpackhi_pd(s2, s3));
  const __m256d xy = _mm256_permute2f128_pd(xy01, xy23, 0x20);
  const __m256d zz = _mm256_permute2f128_pd(xy01, xy23, 0x31);
  return _mm256_add_pd(xy, zz);
}
#endif

// Bit-exact Math.hypot over Vec4d coordinates (exact AoS order: g[0].x, g[0].y, g[0].z, g[1].x, ...).
inline double hypotVec4Base(const Vec4d* LF_CHEM_RESTRICT g, int n) {
  if (n <= 0) return 0.0;
  double maxVal = 0.0;
  int hasNan = 0;
  for (int i = 0; i < n; ++i) {
    const double x = g[i].x, y = g[i].y, z = g[i].z;
    hasNan |= (x != x) | (y != y) | (z != z);
    const double ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z);
    if (ax > maxVal) maxVal = ax;
    if (ay > maxVal) maxVal = ay;
    if (az > maxVal) maxVal = az;
  }
  if (maxVal == INFINITY) return INFINITY;
  if (hasNan) return NAN;
  if (maxVal == 0.0) return 0.0;
  double sum = 0.0, compensation = 0.0;
  for (int i = 0; i < n; ++i) {
    const double dx = std::fabs(g[i].x) / maxVal;
    const double dy = std::fabs(g[i].y) / maxVal;
    const double dz = std::fabs(g[i].z) / maxVal;
    const double q[3] = {dx * dx, dy * dy, dz * dz};
    for (int k = 0; k < 3; ++k) {
      const double summand = q[k] - compensation;
      const double preliminary = sum + summand;
      compensation = (preliminary - sum) - summand;
      sum = preliminary;
    }
  }
  return fastSqrtBase(sum) * maxVal;
}

#if LF_CHEM_X86_AVX2
LF_CHEM_AVX2_INLINE void kahanStepAvx2(double qk, double& sum, double& compensation) noexcept {
  const double summand = qk - compensation;
  const double preliminary = sum + summand;
  compensation = (preliminary - sum) - summand;
  sum = preliminary;
}

LF_CHEM_AVX2_FN double hypotVec4Avx2(const Vec4d* LF_CHEM_RESTRICT g, int n) {
  if (n <= 0) return 0.0;
  const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  __m256d vmax0 = _mm256_setzero_pd(), vmax1 = _mm256_setzero_pd();
  __m256d nanAcc = _mm256_setzero_pd();
  int i = 0;
  for (; i + 2 <= n; i += 2) {
    const __m256d v0 = _mm256_load_pd(&g[i].x);
    const __m256d v1 = _mm256_load_pd(&g[i + 1].x);
    nanAcc = _mm256_or_pd(nanAcc, _mm256_or_pd(_mm256_cmp_pd(v0, v0, _CMP_UNORD_Q),
                                               _mm256_cmp_pd(v1, v1, _CMP_UNORD_Q)));
    vmax0 = _mm256_max_pd(_mm256_and_pd(v0, absMask), vmax0);
    vmax1 = _mm256_max_pd(_mm256_and_pd(v1, absMask), vmax1);
  }
  if (i < n) {
    const __m256d v0 = _mm256_load_pd(&g[i].x);
    nanAcc = _mm256_or_pd(nanAcc, _mm256_cmp_pd(v0, v0, _CMP_UNORD_Q));
    vmax0 = _mm256_max_pd(_mm256_and_pd(v0, absMask), vmax0);
  }
  const int hasNan = _mm256_movemask_pd(nanAcc) & 0x7;
  vmax0 = _mm256_max_pd(vmax0, vmax1);
  alignas(32) double mv[4];
  _mm256_store_pd(mv, vmax0);
  double maxVal = mv[0];
  if (mv[1] > maxVal) maxVal = mv[1];
  if (mv[2] > maxVal) maxVal = mv[2];
  if (maxVal == INFINITY) return INFINITY;
  if (hasNan) return NAN;
  if (maxVal == 0.0) return 0.0;
  const __m256d vMax = _mm256_set1_pd(maxVal);
  double sum = 0.0, compensation = 0.0;
  for (int k = 0; k < n; ++k) {
    const __m256d d0 = _mm256_div_pd(_mm256_and_pd(_mm256_load_pd(&g[k].x), absMask), vMax);
    const __m256d qv = _mm256_mul_pd(d0, d0);
    const __m128d lo = _mm256_castpd256_pd128(qv);
    const __m128d hi = _mm256_extractf128_pd(qv, 1);
    kahanStepAvx2(_mm_cvtsd_f64(lo), sum, compensation);
    kahanStepAvx2(_mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)), sum, compensation);
    kahanStepAvx2(_mm_cvtsd_f64(hi), sum, compensation);
  }
  return fastSqrtAvx2(sum) * maxVal;
}

LF_CHEM_AVX2_FN double hypotPreMaxAvx2(const double* LF_CHEM_RESTRICT v, int n, double maxVal, bool hasNan) {
  if (maxVal == INFINITY) return INFINITY;
  if (hasNan) return NAN;
  if (maxVal == 0.0) return 0.0;
  const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  const __m256d vMax = _mm256_set1_pd(maxVal);
  double sum = 0.0, compensation = 0.0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d d = _mm256_div_pd(_mm256_and_pd(_mm256_loadu_pd(v + i), absMask), vMax);
    const __m256d qv = _mm256_mul_pd(d, d);
    const __m128d lo = _mm256_castpd256_pd128(qv);
    const __m128d hi = _mm256_extractf128_pd(qv, 1);
    kahanStepAvx2(_mm_cvtsd_f64(lo), sum, compensation);
    kahanStepAvx2(_mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)), sum, compensation);
    kahanStepAvx2(_mm_cvtsd_f64(hi), sum, compensation);
    kahanStepAvx2(_mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi)), sum, compensation);
  }
  for (; i < n; ++i) {
    const double d = std::fabs(v[i]) / maxVal;
    kahanStepAvx2(d * d, sum, compensation);
  }
  return fastSqrtAvx2(sum) * maxVal;
}
#endif

// 64-byte cache-line aligned 8-double strip so every j-slice in stripMatvec8/stripQuotient8/deflateStrip8
// occupies a single L1D cache line with aligned 256-bit AVX2 loads/stores and zero cross-line splits.
struct alignas(64) Strip8 {
  double v[8];
};

inline void stripBlockDot8Base(const Strip8* LF_CHEM_RESTRICT wp, const double* LF_CHEM_RESTRICT vec, int n, double s[8]) {
#if LF_CHEM_SSE2
  __m128d a0 = _mm_setzero_pd(), a1 = _mm_setzero_pd(), a2 = _mm_setzero_pd(), a3 = _mm_setzero_pd();
  for (int j = 0; j < n; ++j, ++wp) {
    const __m128d vj = _mm_set1_pd(vec[j]);
    a0 = _mm_add_pd(a0, _mm_mul_pd(_mm_load_pd(wp->v + 0), vj));
    a1 = _mm_add_pd(a1, _mm_mul_pd(_mm_load_pd(wp->v + 2), vj));
    a2 = _mm_add_pd(a2, _mm_mul_pd(_mm_load_pd(wp->v + 4), vj));
    a3 = _mm_add_pd(a3, _mm_mul_pd(_mm_load_pd(wp->v + 6), vj));
  }
  _mm_storeu_pd(s + 0, a0); _mm_storeu_pd(s + 2, a1);
  _mm_storeu_pd(s + 4, a2); _mm_storeu_pd(s + 6, a3);
#else
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
  for (int j = 0; j < n; ++j, ++wp) {
    const double vj = vec[j];
    s0 += wp->v[0] * vj; s1 += wp->v[1] * vj; s2 += wp->v[2] * vj; s3 += wp->v[3] * vj;
    s4 += wp->v[4] * vj; s5 += wp->v[5] * vj; s6 += wp->v[6] * vj; s7 += wp->v[7] * vj;
  }
  s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
  s[4] = s4; s[5] = s5; s[6] = s6; s[7] = s7;
#endif
}

inline void stripMatvec8Base(const Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                             double* LF_CHEM_RESTRICT nxt, int n, int nBlocks, double& maxVal, int& hasNan) {
  maxVal = 0.0;
  hasNan = 0;
  for (int b = 0; b < nBlocks; ++b) {
    double s[8];
    stripBlockDot8Base(wpBase + (size_t)b * n, vec, n, s);
    const int base = b * 8, lim = (base + 8 <= n) ? 8 : (n - base);
    for (int r = 0; r < lim; ++r) {
      const double val = s[r];
      nxt[base + r] = val;
      hasNan |= (val != val);
      const double a = std::fabs(val);
      if (a > maxVal) maxVal = a;
    }
  }
}

inline double stripQuotient8Base(const Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec, int n, int nBlocks) {
  double quotient = 0.0;
  for (int b = 0; b < nBlocks; ++b) {
    double s[8];
    stripBlockDot8Base(wpBase + (size_t)b * n, vec, n, s);
    const int base = b * 8, lim = (base + 8 <= n) ? 8 : (n - base);
    for (int r = 0; r < lim; ++r) quotient += vec[base + r] * s[r];
  }
  return quotient;
}

inline void deflateStrip8Base(Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                              double quotient, int n, int nBlocks) {
  for (int b = 0; b < nBlocks; ++b) {
    const int base = b * 8;
    const int lim = (base + 8 <= n) ? 8 : (n - base);
    double qv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < lim; ++r) qv[r] = quotient * vec[base + r];
    Strip8* wp = wpBase + (size_t)b * n;
    for (int j = 0; j < n; ++j, ++wp) {
      const double vj = vec[j];
      wp->v[0] -= qv[0] * vj; wp->v[1] -= qv[1] * vj; wp->v[2] -= qv[2] * vj; wp->v[3] -= qv[3] * vj;
      wp->v[4] -= qv[4] * vj; wp->v[5] -= qv[5] * vj; wp->v[6] -= qv[6] * vj; wp->v[7] -= qv[7] * vj;
    }
  }
}

#if LF_CHEM_X86_AVX2
// Dual-block (16 rows per j-sweep) matvec over 64B-aligned 8-row strips: hides FP add latency with
// 4 independent accumulators while reading vec[j] once and preserving exact left-to-right FP order.
LF_CHEM_AVX2_FN void stripMatvec8Avx2(const Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                                      double* LF_CHEM_RESTRICT nxt, int n, int nBlocks, double& maxVal, int& hasNan) {
  const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  __m256d vmax = _mm256_setzero_pd();
  __m256d nanAcc = _mm256_setzero_pd();
  const size_t blockStride = (size_t)n;
  int b = 0;
  for (; b + 2 <= nBlocks; b += 2) {
    const Strip8* wp0 = wpBase + (size_t)b * blockStride;
    const Strip8* wp1 = wp0 + blockStride;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    for (int j = 0; j < n; ++j, ++wp0, ++wp1) {
      const __m256d vj = _mm256_set1_pd(vec[j]);
      a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_load_pd(wp0->v + 0), vj));
      a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_load_pd(wp0->v + 4), vj));
      a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_load_pd(wp1->v + 0), vj));
      a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_load_pd(wp1->v + 4), vj));
    }
    const int base = b * 8;
    if (base + 16 <= n) {
      _mm256_storeu_pd(nxt + base + 0, a0);
      _mm256_storeu_pd(nxt + base + 4, a1);
      _mm256_storeu_pd(nxt + base + 8, a2);
      _mm256_storeu_pd(nxt + base + 12, a3);
      nanAcc = _mm256_or_pd(nanAcc, _mm256_or_pd(
          _mm256_or_pd(_mm256_cmp_pd(a0, a0, _CMP_UNORD_Q), _mm256_cmp_pd(a1, a1, _CMP_UNORD_Q)),
          _mm256_or_pd(_mm256_cmp_pd(a2, a2, _CMP_UNORD_Q), _mm256_cmp_pd(a3, a3, _CMP_UNORD_Q))));
      vmax = _mm256_max_pd(_mm256_and_pd(a0, absMask), vmax);
      vmax = _mm256_max_pd(_mm256_and_pd(a1, absMask), vmax);
      vmax = _mm256_max_pd(_mm256_and_pd(a2, absMask), vmax);
      vmax = _mm256_max_pd(_mm256_and_pd(a3, absMask), vmax);
    } else {
      alignas(32) double s[16];
      _mm256_store_pd(s + 0, a0);
      _mm256_store_pd(s + 4, a1);
      _mm256_store_pd(s + 8, a2);
      _mm256_store_pd(s + 12, a3);
      const int lim = n - base;
      int tailNan = 0;
      double tailMax = 0.0;
      for (int r = 0; r < lim; ++r) {
        const double val = s[r];
        nxt[base + r] = val;
        tailNan |= (val != val);
        const double a = std::fabs(val);
        if (a > tailMax) tailMax = a;
      }
      vmax = _mm256_max_pd(_mm256_set1_pd(tailMax), vmax);
      if (tailNan) nanAcc = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    }
  }
  for (; b < nBlocks; ++b) {
    const Strip8* wp = wpBase + (size_t)b * blockStride;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (int j = 0; j < n; ++j, ++wp) {
      const __m256d vj = _mm256_set1_pd(vec[j]);
      a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_load_pd(wp->v + 0), vj));
      a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_load_pd(wp->v + 4), vj));
    }
    const int base = b * 8;
    if (base + 8 <= n) {
      _mm256_storeu_pd(nxt + base + 0, a0);
      _mm256_storeu_pd(nxt + base + 4, a1);
      nanAcc = _mm256_or_pd(nanAcc, _mm256_or_pd(_mm256_cmp_pd(a0, a0, _CMP_UNORD_Q),
                                                 _mm256_cmp_pd(a1, a1, _CMP_UNORD_Q)));
      vmax = _mm256_max_pd(_mm256_and_pd(a0, absMask), vmax);
      vmax = _mm256_max_pd(_mm256_and_pd(a1, absMask), vmax);
    } else {
      alignas(32) double s[8];
      _mm256_store_pd(s + 0, a0);
      _mm256_store_pd(s + 4, a1);
      const int lim = n - base;
      int tailNan = 0;
      double tailMax = 0.0;
      for (int r = 0; r < lim; ++r) {
        const double val = s[r];
        nxt[base + r] = val;
        tailNan |= (val != val);
        const double a = std::fabs(val);
        if (a > tailMax) tailMax = a;
      }
      vmax = _mm256_max_pd(_mm256_set1_pd(tailMax), vmax);
      if (tailNan) nanAcc = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    }
  }
  alignas(32) double mv[4];
  _mm256_store_pd(mv, vmax);
  double m = mv[0];
  if (mv[1] > m) m = mv[1];
  if (mv[2] > m) m = mv[2];
  if (mv[3] > m) m = mv[3];
  maxVal = m;
  hasNan = _mm256_movemask_pd(nanAcc) != 0;
}

LF_CHEM_AVX2_FN double stripQuotient8Avx2(const Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                                          int n, int nBlocks) {
  double quotient = 0.0;
  const size_t blockStride = (size_t)n;
  int b = 0;
  for (; b + 2 <= nBlocks; b += 2) {
    const Strip8* wp0 = wpBase + (size_t)b * blockStride;
    const Strip8* wp1 = wp0 + blockStride;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    for (int j = 0; j < n; ++j, ++wp0, ++wp1) {
      const __m256d vj = _mm256_set1_pd(vec[j]);
      a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_load_pd(wp0->v + 0), vj));
      a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_load_pd(wp0->v + 4), vj));
      a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_load_pd(wp1->v + 0), vj));
      a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_load_pd(wp1->v + 4), vj));
    }
    alignas(32) double s[16];
    _mm256_store_pd(s + 0, a0);
    _mm256_store_pd(s + 4, a1);
    _mm256_store_pd(s + 8, a2);
    _mm256_store_pd(s + 12, a3);
    const int base = b * 8, lim = (base + 16 <= n) ? 16 : (n - base);
    for (int r = 0; r < lim; ++r) quotient += vec[base + r] * s[r];
  }
  for (; b < nBlocks; ++b) {
    const Strip8* wp = wpBase + (size_t)b * blockStride;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (int j = 0; j < n; ++j, ++wp) {
      const __m256d vj = _mm256_set1_pd(vec[j]);
      a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_load_pd(wp->v + 0), vj));
      a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_load_pd(wp->v + 4), vj));
    }
    alignas(32) double s[8];
    _mm256_store_pd(s + 0, a0);
    _mm256_store_pd(s + 4, a1);
    const int base = b * 8, lim = (base + 8 <= n) ? 8 : (n - base);
    for (int r = 0; r < lim; ++r) quotient += vec[base + r] * s[r];
  }
  return quotient;
}

LF_CHEM_AVX2_FN void deflateStrip8Avx2(Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                                       double quotient, int n, int nBlocks) {
  for (int b = 0; b < nBlocks; ++b) {
    const int base = b * 8;
    const int lim = (base + 8 <= n) ? 8 : (n - base);
    alignas(32) double qv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < lim; ++r) qv[r] = quotient * vec[base + r];
    const __m256d q0 = _mm256_load_pd(qv + 0);
    const __m256d q1 = _mm256_load_pd(qv + 4);
    Strip8* wp = wpBase + (size_t)b * n;
    for (int j = 0; j < n; ++j, ++wp) {
      const __m256d vj = _mm256_set1_pd(vec[j]);
      _mm256_store_pd(wp->v + 0, _mm256_sub_pd(_mm256_load_pd(wp->v + 0), _mm256_mul_pd(q0, vj)));
      _mm256_store_pd(wp->v + 4, _mm256_sub_pd(_mm256_load_pd(wp->v + 4), _mm256_mul_pd(q1, vj)));
    }
  }
}

LF_CHEM_AVX2_FN double normAndChangeAvx2(double* LF_CHEM_RESTRICT nxt, const double* LF_CHEM_RESTRICT vec,
                                         int n, double length) {
  const __m256d vLen = _mm256_set1_pd(length);
  const __m256d absMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
  __m256d vchg = _mm256_setzero_pd();
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d q = _mm256_div_pd(_mm256_loadu_pd(nxt + i), vLen);
    _mm256_storeu_pd(nxt + i, q);
    const __m256d diff = _mm256_and_pd(_mm256_sub_pd(q, _mm256_loadu_pd(vec + i)), absMask);
    vchg = _mm256_max_pd(diff, vchg);
  }
  alignas(32) double cv[4];
  _mm256_store_pd(cv, vchg);
  double change = cv[0];
  if (cv[1] > change) change = cv[1];
  if (cv[2] > change) change = cv[2];
  if (cv[3] > change) change = cv[3];
  for (; i < n; ++i) {
    nxt[i] /= length;
    const double diff = std::fabs(nxt[i] - vec[i]);
    if (diff > change) change = diff;
  }
  return change;
}
#endif

#if LF_CHEM_ARM_NEON
LF_CHEM_ALWAYS_INLINE double dot3Neon(double dx, double dy, double dz) noexcept {
  return (dx * dx + dy * dy) + dz * dz;
}

LF_CHEM_ALWAYS_INLINE float64x2_t dot3x2Neon(const Vec4d& a, const Vec4d& b, const Vec4d& c) noexcept {
  // Exact non-FMA ((dx*dx) + (dy*dy)) + (dz*dz) for 2 pairs (a-b, a-c) in parallel (when -ffp-contract=off).
  const float64x2_t dx = vsetq_lane_f64(a.x - c.x, vdupq_n_f64(a.x - b.x), 1);
  const float64x2_t dy = vsetq_lane_f64(a.y - c.y, vdupq_n_f64(a.y - b.y), 1);
  const float64x2_t dz = vsetq_lane_f64(a.z - c.z, vdupq_n_f64(a.z - b.z), 1);
  return vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
}

LF_CHEM_ALWAYS_INLINE void kahanStepNeon(double qk, double& sum, double& compensation) noexcept {
  const double summand = qk - compensation;
  const double preliminary = sum + summand;
  compensation = (preliminary - sum) - summand;
  sum = preliminary;
}

inline double hypotVec4Neon(const Vec4d* LF_CHEM_RESTRICT g, int n) {
  if (n <= 0) return 0.0;
  float64x2_t vmax0 = vdupq_n_f64(0.0), vmax1 = vdupq_n_f64(0.0);
  uint64x2_t nanXY = vdupq_n_u64(0), nanZW = vdupq_n_u64(0);
  for (int i = 0; i < n; ++i) {
    const float64x2_t xy = vld1q_f64(&g[i].x);
    const float64x2_t zw = vld1q_f64(&g[i].z);
    nanXY = vorrq_u64(nanXY, vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(xy, xy)))));
    nanZW = vorrq_u64(nanZW, vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(zw, zw)))));
    vmax0 = vmaxnmq_f64(vmax0, vabsq_f64(xy));
    vmax1 = vmaxnmq_f64(vmax1, vabsq_f64(zw));
  }
  const int hasNan = (vgetq_lane_u64(nanXY, 0) | vgetq_lane_u64(nanXY, 1) | vgetq_lane_u64(nanZW, 0)) != 0;
  double maxVal = vgetq_lane_f64(vmax0, 0);
  const double m1 = vgetq_lane_f64(vmax0, 1), m2 = vgetq_lane_f64(vmax1, 0);
  if (m1 > maxVal) maxVal = m1;
  if (m2 > maxVal) maxVal = m2;
  if (maxVal == INFINITY) return INFINITY;
  if (hasNan) return NAN;
  if (maxVal == 0.0) return 0.0;
  const float64x2_t vMax = vdupq_n_f64(maxVal);
  double sum = 0.0, compensation = 0.0;
  for (int i = 0; i < n; ++i) {
    const float64x2_t dxy = vdivq_f64(vabsq_f64(vld1q_f64(&g[i].x)), vMax);
    const float64x2_t qxy = vmulq_f64(dxy, dxy);
    const double dz = std::fabs(g[i].z) / maxVal;
    kahanStepNeon(vgetq_lane_f64(qxy, 0), sum, compensation);
    kahanStepNeon(vgetq_lane_f64(qxy, 1), sum, compensation);
    kahanStepNeon(dz * dz, sum, compensation);
  }
  return fastSqrtBase(sum) * maxVal;
}

inline double hypotPreMaxNeon(const double* LF_CHEM_RESTRICT v, int n, double maxVal, bool hasNan) {
  if (maxVal == INFINITY) return INFINITY;
  if (hasNan) return NAN;
  if (maxVal == 0.0) return 0.0;
  const float64x2_t vMax = vdupq_n_f64(maxVal);
  double sum = 0.0, compensation = 0.0;
  int i = 0;
  for (; i + 2 <= n; i += 2) {
    const float64x2_t d = vdivq_f64(vabsq_f64(vld1q_f64(v + i)), vMax);
    const float64x2_t q = vmulq_f64(d, d);
    kahanStepNeon(vgetq_lane_f64(q, 0), sum, compensation);
    kahanStepNeon(vgetq_lane_f64(q, 1), sum, compensation);
  }
  for (; i < n; ++i) {
    const double d = std::fabs(v[i]) / maxVal;
    kahanStepNeon(d * d, sum, compensation);
  }
  return fastSqrtBase(sum) * maxVal;
}

inline void stripMatvec8Neon(const Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                             double* LF_CHEM_RESTRICT nxt, int n, int nBlocks, double& maxVal, int& hasNan) {
  float64x2_t vmax = vdupq_n_f64(0.0);
  uint64x2_t nanAcc = vdupq_n_u64(0);
  const size_t blockStride = (size_t)n;
  for (int b = 0; b < nBlocks; ++b) {
    const Strip8* wp = wpBase + (size_t)b * blockStride;
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    for (int j = 0; j < n; ++j, ++wp) {
      const float64x2_t vj = vdupq_n_f64(vec[j]);
      a0 = vaddq_f64(a0, vmulq_f64(vld1q_f64(wp->v + 0), vj));
      a1 = vaddq_f64(a1, vmulq_f64(vld1q_f64(wp->v + 2), vj));
      a2 = vaddq_f64(a2, vmulq_f64(vld1q_f64(wp->v + 4), vj));
      a3 = vaddq_f64(a3, vmulq_f64(vld1q_f64(wp->v + 6), vj));
    }
    const int base = b * 8;
    if (base + 8 <= n) {
      vst1q_f64(nxt + base + 0, a0);
      vst1q_f64(nxt + base + 2, a1);
      vst1q_f64(nxt + base + 4, a2);
      vst1q_f64(nxt + base + 6, a3);
      nanAcc = vorrq_u64(nanAcc, vorrq_u64(
          vorrq_u64(vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a0, a0)))),
                    vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a1, a1))))),
          vorrq_u64(vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a2, a2)))),
                    vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a3, a3)))))));
      vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(vmaxnmq_f64(vabsq_f64(a0), vabsq_f64(a1)),
                                           vmaxnmq_f64(vabsq_f64(a2), vabsq_f64(a3))));
    } else {
      double s[8];
      vst1q_f64(s + 0, a0); vst1q_f64(s + 2, a1); vst1q_f64(s + 4, a2); vst1q_f64(s + 6, a3);
      const int lim = n - base;
      double m = 0.0;
      int hn = 0;
      for (int r = 0; r < lim; ++r) {
        const double val = s[r];
        nxt[base + r] = val;
        hn |= (val != val);
        const double a = std::fabs(val);
        if (a > m) m = a;
      }
      if (hn) nanAcc = vorrq_u64(nanAcc, vdupq_n_u64(1));
      vmax = vmaxnmq_f64(vmax, vdupq_n_f64(m));
    }
  }
  double m = vgetq_lane_f64(vmax, 0);
  const double m1 = vgetq_lane_f64(vmax, 1);
  if (m1 > m) m = m1;
  maxVal = m;
  hasNan = (vgetq_lane_u64(nanAcc, 0) | vgetq_lane_u64(nanAcc, 1)) != 0;
}

inline double stripQuotient8Neon(const Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                                 int n, int nBlocks) {
  double quotient = 0.0;
  const size_t blockStride = (size_t)n;
  for (int b = 0; b < nBlocks; ++b) {
    const Strip8* wp = wpBase + (size_t)b * blockStride;
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    for (int j = 0; j < n; ++j, ++wp) {
      const float64x2_t vj = vdupq_n_f64(vec[j]);
      a0 = vaddq_f64(a0, vmulq_f64(vld1q_f64(wp->v + 0), vj));
      a1 = vaddq_f64(a1, vmulq_f64(vld1q_f64(wp->v + 2), vj));
      a2 = vaddq_f64(a2, vmulq_f64(vld1q_f64(wp->v + 4), vj));
      a3 = vaddq_f64(a3, vmulq_f64(vld1q_f64(wp->v + 6), vj));
    }
    double s[8];
    vst1q_f64(s + 0, a0); vst1q_f64(s + 2, a1); vst1q_f64(s + 4, a2); vst1q_f64(s + 6, a3);
    const int base = b * 8, lim = (base + 8 <= n) ? 8 : (n - base);
    for (int r = 0; r < lim; ++r) quotient += vec[base + r] * s[r];
  }
  return quotient;
}

inline void deflateStrip8Neon(Strip8* LF_CHEM_RESTRICT wpBase, const double* LF_CHEM_RESTRICT vec,
                              double quotient, int n, int nBlocks) {
  for (int b = 0; b < nBlocks; ++b) {
    const int base = b * 8;
    const int lim = (base + 8 <= n) ? 8 : (n - base);
    double qv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < lim; ++r) qv[r] = quotient * vec[base + r];
    const float64x2_t q0 = vld1q_f64(qv + 0), q1 = vld1q_f64(qv + 2);
    const float64x2_t q2 = vld1q_f64(qv + 4), q3 = vld1q_f64(qv + 6);
    Strip8* wp = wpBase + (size_t)b * n;
    for (int j = 0; j < n; ++j, ++wp) {
      const float64x2_t vj = vdupq_n_f64(vec[j]);
      vst1q_f64(wp->v + 0, vsubq_f64(vld1q_f64(wp->v + 0), vmulq_f64(q0, vj)));
      vst1q_f64(wp->v + 2, vsubq_f64(vld1q_f64(wp->v + 2), vmulq_f64(q1, vj)));
      vst1q_f64(wp->v + 4, vsubq_f64(vld1q_f64(wp->v + 4), vmulq_f64(q2, vj)));
      vst1q_f64(wp->v + 6, vsubq_f64(vld1q_f64(wp->v + 6), vmulq_f64(q3, vj)));
    }
  }
}

inline double normAndChangeNeon(double* LF_CHEM_RESTRICT nxt, const double* LF_CHEM_RESTRICT vec,
                                int n, double length) {
  const float64x2_t vLen = vdupq_n_f64(length);
  float64x2_t vchg = vdupq_n_f64(0.0);
  int i = 0;
  for (; i + 2 <= n; i += 2) {
    const float64x2_t q = vdivq_f64(vld1q_f64(nxt + i), vLen);
    vst1q_f64(nxt + i, q);
    vchg = vmaxnmq_f64(vchg, vabsq_f64(vsubq_f64(q, vld1q_f64(vec + i))));
  }
  double change = vgetq_lane_f64(vchg, 0);
  const double c1 = vgetq_lane_f64(vchg, 1);
  if (c1 > change) change = c1;
  for (; i < n; ++i) {
    nxt[i] /= length;
    const double diff = std::fabs(nxt[i] - vec[i]);
    if (diff > change) change = diff;
  }
  return change;
}
#endif

struct EmbedWorkspace {
  std::vector<double> chosen2, toCentre, metric, vec, next;
  std::vector<Strip8> workP;
};

inline bool embedBoundsWith(const Bounds& B, double seed, EmbedWorkspace& ws, std::vector<double>& coordinates,
                            const std::atomic<int>* cancelAt = nullptr, int attemptIdx = 0) {
  const int n = B.n;
  Xorshift random(seed);
  if (n == 1) { coordinates.assign(3, 0.0); return true; }
  const size_t nn = (size_t)n * n;
  ws.chosen2.assign(nn, 0.0);
  double* c2 = ws.chosen2.data();
  for (int i = 0; i < n; ++i) {
    const size_t row = (size_t)i * n;
    for (int j = i + 1; j < n; ++j) {
      const double low = B.lower[row + j], high = jmin(B.upper[row + j], low + 50);
      const double value = low + (high - low) * random();
      const double sq = value * value;
      c2[row + j] = sq;
      c2[(size_t)j * n + i] = sq;
    }
  }
  double total = 0.0;
  for (size_t k = 0; k < nn; ++k) total += c2[k];
  total /= 2.0 * n * n;
  ws.toCentre.resize(n);
  double* tc = ws.toCentre.data();
  for (int i = 0; i < n; ++i) {
    const double* rowPtr = c2 + (size_t)i * n;
    double row = 0.0;
    for (int j = 0; j < n; ++j) row += rowPtr[j];
    tc[i] = row / n - total;
  }
  ws.metric.resize(nn);
  double* met = ws.metric.data();
  double shift = 0.0;
  for (int i = 0; i < n; ++i) {
    const double tci = tc[i];
    const double* c2Row = c2 + (size_t)i * n;
    double* mRow = met + (size_t)i * n;
    double row = 0.0;
    for (int j = 0; j < n; ++j) {
      const double val = (tci + tc[j] - c2Row[j]) / 2;
      mRow[j] = val;
      row += std::fabs(val);
    }
    if (row > shift) shift = row;
  }
  // Pack shifted work matrix into contiguous 8-row strips so 8 independent row dot products
  // saturate SIMD FP pipelines while preserving exact left-to-right FP summation order.
  const int nBlocks = (n + 7) / 8;
  ws.workP.resize((size_t)nBlocks * n);
  if (!ws.workP.empty()) std::memset(ws.workP.data(), 0, ws.workP.size() * sizeof(Strip8));
  Strip8* wpBase = ws.workP.data();
  for (int b = 0; b < nBlocks; ++b) {
    const int base = b * 8;
    const int lim = (base + 8 <= n) ? 8 : (n - base);
    Strip8* strip = wpBase + (size_t)b * n;
    for (int r = 0; r < lim; ++r) {
      const int i = base + r;
      const double* mRow = met + (size_t)i * n;
      for (int j = 0; j < n; ++j) strip[j].v[r] = mRow[j] + (i == j ? shift : 0.0);
    }
  }
#if LF_CHEM_X86_AVX2
  const bool useAvx2 = chemHasAvx2();
#endif
  coordinates.assign(3 * (size_t)n, 0.0);
  ws.vec.resize(n);
  ws.next.resize(n);
  for (int axis = 0; axis < 3; ++axis) {
    if (cancelAt && attemptIdx >= cancelAt->load(std::memory_order_relaxed)) return false;
    // dominantEigenvector
    double* vec = ws.vec.data();
    double* nxt = ws.next.data();
    double initMax = 0.0;
    bool initNan = false;
    for (int i = 0; i < n; ++i) {
      const double v = random() - 0.5;
      vec[i] = v;
      if (std::isnan(v)) initNan = true;
      else { double a = std::fabs(v); if (a > initMax) initMax = a; }
    }
    {
#if LF_CHEM_X86_AVX2
      double length = useAvx2 ? hypotPreMaxAvx2(vec, n, initMax, initNan) : hypotPreMax(vec, n, initMax, initNan);
#elif LF_CHEM_ARM_NEON
      double length = hypotPreMaxNeon(vec, n, initMax, initNan);
#else
      double length = hypotPreMax(vec, n, initMax, initNan);
#endif
      if (length > 0) for (int i = 0; i < n; ++i) vec[i] /= length;
    }
    for (int step = 0; step < 200; ++step) {
      if ((step & 7) == 0 && cancelAt && attemptIdx >= cancelAt->load(std::memory_order_relaxed)) return false;
      double maxVal = 0.0;
      int hasNan = 0;
#if LF_CHEM_X86_AVX2
      if (useAvx2) stripMatvec8Avx2(wpBase, vec, nxt, n, nBlocks, maxVal, hasNan);
      else
#endif
#if LF_CHEM_ARM_NEON
      stripMatvec8Neon(wpBase, vec, nxt, n, nBlocks, maxVal, hasNan);
#else
      stripMatvec8Base(wpBase, vec, nxt, n, nBlocks, maxVal, hasNan);
#endif
#if LF_CHEM_X86_AVX2
      const double length = useAvx2 ? hypotPreMaxAvx2(nxt, n, maxVal, hasNan != 0)
                                    : hypotPreMax(nxt, n, maxVal, hasNan != 0);
#elif LF_CHEM_ARM_NEON
      const double length = hypotPreMaxNeon(nxt, n, maxVal, hasNan != 0);
#else
      const double length = hypotPreMax(nxt, n, maxVal, hasNan != 0);
#endif
      if (length < 1e-12) break;
      double change = 0.0;
      if (!hasNan && std::isfinite(length)) {
#if LF_CHEM_X86_AVX2
        if (useAvx2) {
          change = normAndChangeAvx2(nxt, vec, n, length);
        } else
#endif
#if LF_CHEM_ARM_NEON
        change = normAndChangeNeon(nxt, vec, n, length);
#else
        {
          for (int i = 0; i < n; ++i) nxt[i] /= length;
          for (int i = 0; i < n; ++i) {
            const double diff = std::fabs(nxt[i] - vec[i]);
            if (diff > change) change = diff;
          }
        }
#endif
      } else {
        for (int i = 0; i < n; ++i) nxt[i] /= length;
        for (int i = 0; i < n; ++i) change = jmax(change, std::fabs(nxt[i] - vec[i]));
      }
      ws.vec.swap(ws.next);
      vec = ws.vec.data();
      nxt = ws.next.data();
      if (change < 1e-10) break;
    }
#if LF_CHEM_X86_AVX2
    const double quotient = useAvx2 ? stripQuotient8Avx2(wpBase, vec, n, nBlocks)
                                    : stripQuotient8Base(wpBase, vec, n, nBlocks);
#elif LF_CHEM_ARM_NEON
    const double quotient = stripQuotient8Neon(wpBase, vec, n, nBlocks);
#else
    const double quotient = stripQuotient8Base(wpBase, vec, n, nBlocks);
#endif
    const double original = quotient - shift, scale = original > 0 ? std::sqrt(original) : 0;
    for (int i = 0; i < n; ++i) coordinates[(size_t)i * 3 + axis] = scale > 0 ? vec[i] * scale : (random() - 0.5) * 0.5;
    if (axis < 2) {
#if LF_CHEM_X86_AVX2
      if (useAvx2) deflateStrip8Avx2(wpBase, vec, quotient, n, nBlocks);
      else
#endif
#if LF_CHEM_ARM_NEON
      deflateStrip8Neon(wpBase, vec, quotient, n, nBlocks);
#else
      deflateStrip8Base(wpBase, vec, quotient, n, nBlocks);
#endif
    }
  }
  return true;
}

struct PackedBounds {
  int n = 0;
  std::vector<size_t> rowStart;
  std::vector<double> low, high, low2, high2, lowGuard, highGuard;

  explicit PackedBounds(const Bounds& B) : n(B.n), rowStart((size_t)B.n + 1, 0) {
    const size_t m = (size_t)n * (n > 0 ? (size_t)(n - 1) : 0) / 2;
    low.resize(m);
    high.resize(m);
    low2.resize(m);
    high2.resize(m);
    lowGuard.resize(m);
    highGuard.resize(m);
    size_t k = 0;
    for (int i = 0; i < n; ++i) {
      rowStart[i] = k;
      const size_t row = (size_t)i * n;
      for (int j = i + 1; j < n; ++j, ++k) {
        const double lo = B.lower[row + j], hi = B.upper[row + j];
        const double lo2 = lo * lo, hi2 = hi * hi;
        low[k] = lo;
        high[k] = hi;
        low2[k] = lo2;
        high2[k] = hi2;
        // Conservative squared-distance guard: d2 > lowGuard && d2 < highGuard guarantees
        // low < sqrt(d2) < high even across rounding/FMA differences.
        lowGuard[k] = (std::isfinite(lo) && lo >= 0.0) ? (lo == 0.0 ? -1.0 : lo2 * (1.0 + 1e-12) + 1e-30) : INFINITY;
        highGuard[k] = (std::isfinite(hi) && hi > 0.0) ? (hi2 * (1.0 - 1e-12) - 1e-30) : -INFINITY;
      }
    }
    rowStart[n] = k;
  }
};

struct PreparedChiral {
  int n0, n1, n2, n3;
  double wanted, target, weight;
};
struct PreparedTorsion {
  int a, b, c, d;
  double negHalfSame;
};
struct PreparedRestraints {
  const std::vector<std::array<int, 4>>* planar = nullptr;
  const std::vector<std::array<int, 3>>* linear = nullptr;
  std::vector<PreparedTorsion> torsions;
  std::vector<PreparedChiral> chiral;

  PreparedRestraints(const Restraints& R, const std::vector<std::array<int, 5>>& rawTorsions)
      : planar(&R.planar), linear(&R.linear) {
    torsions.reserve(rawTorsions.size());
    for (const auto& t : rawTorsions) torsions.push_back({t[0], t[1], t[2], t[3], -0.5 * t[4]});
    chiral.reserve(R.chiral.size());
    for (const auto& c : R.chiral) {
      const double wanted = c.sign;
      const double target = std::count(c.neighbours, c.neighbours + 4, c.atom) ? 2.0 : 8.0;
      const double weight = 1.0 / (target * target);
      chiral.push_back({c.neighbours[0], c.neighbours[1], c.neighbours[2], c.neighbours[3], wanted, target, weight});
    }
  }
};

struct alignas(16) GuardPair {
  double lowGuard, highGuard;
};
struct alignas(16) BoundPair {
  double low, high;
};

struct ActiveProjList {
  std::vector<size_t> rowStart;
  std::vector<GuardPair> guard;
  std::vector<BoundPair> lh;
  std::vector<int> idx;
  size_t count = 0;

  void ensureCapacity(size_t maxPairs) {
    if (idx.size() < maxPairs) {
      guard.resize(maxPairs);
      lh.resize(maxPairs);
      idx.resize(maxPairs);
    }
  }
};

struct ActiveErrList {
  std::vector<size_t> rowStart;
  std::vector<double> low2, high2;
  std::vector<int> idx;
  size_t count = 0;

  void ensureCapacity(size_t maxPairs) {
    if (idx.size() < maxPairs) {
      low2.resize(maxPairs);
      high2.resize(maxPairs);
      idx.resize(maxPairs);
    }
  }
};

struct RefineWorkspace {
  std::vector<Vec4d> p, p0, t, g, tg;
  std::vector<double> moved;
  ActiveProjList projAct;
  ActiveErrList errAct;
};

inline double projectOntoBoundsVec4Base(Vec4d* LF_CHEM_RESTRICT p, const PackedBounds& PB,
                                        int rounds, RefineWorkspace& ws,
                                        const std::atomic<int>* cancelAt = nullptr, int attemptIdx = 0) {
  const int n = PB.n;
  if (n <= 1 || rounds <= 0) return 0.0;
  const size_t totalPairs = PB.low.size();
  const double* LF_CHEM_RESTRICT pbLow = PB.low.data();
  const double* LF_CHEM_RESTRICT pbHigh = PB.high.data();
  const double* LF_CHEM_RESTRICT pbLowG = PB.lowGuard.data();
  const double* LF_CHEM_RESTRICT pbHighG = PB.highGuard.data();
  const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();

  auto runFullFrom = [&](int startI, int startJ, double& worstOut) {
    double w = worstOut;
    for (int i = startI; i < n; ++i) {
      double xi = p[i].x, yi = p[i].y, zi = p[i].z;
      const int j0 = (i == startI) ? startJ : (i + 1);
      size_t k = pbRow[i] + (size_t)(j0 - i - 1);
      for (int j = j0; j < n; ++j, ++k) {
        const double dx = xi - p[j].x, dy = yi - p[j].y, dz = zi - p[j].z;
        const double d2 = (dx * dx + dy * dy) + dz * dz;
        if ((d2 > pbLowG[k]) & (d2 < pbHighG[k])) continue;
        const double distance = fastSqrtBase(d2);
        const double low = pbLow[k], high = pbHigh[k];
        const bool below = distance < low;
        const bool above = distance > high;
        if (LF_CHEM_UNLIKELY(!(below | above))) continue;
        const double target = below ? low : high;
        const double diff = target - distance;
        const double violation = std::fabs(diff);
        if (violation > w) w = violation;
        if (LF_CHEM_UNLIKELY(distance < 1e-9)) { xi += 0.01; continue; }
        const double scale = (0.5 * diff) / distance;
        const double sx = scale * dx, sy = scale * dy, sz = scale * dz;
        xi += sx; yi += sy; zi += sz;
        p[j].x -= sx; p[j].y -= sy; p[j].z -= sz;
      }
      p[i].x = xi; p[i].y = yi; p[i].z = zi;
    }
    worstOut = w;
  };

  if (n <= 12) {
    double worst = 0.0;
    for (int round = 0; round < rounds; ++round) {
      worst = 0.0;
      runFullFrom(0, 1, worst);
      if (worst < 1e-6) break;
    }
    return worst;
  }

  ws.p0.resize(n);
  ws.moved.resize(n);
  auto& act = ws.projAct;
  act.rowStart.resize((size_t)n + 1);
  act.ensureCapacity(totalPairs);

  double skin = 0.0;
  bool useActive = false;
  int roundsSinceBuild = 0;
  auto rebuildActive = [&](double prevWorst) {
    roundsSinceBuild = 0;
    skin = std::min(1.0, std::max(0.02, 2.0 * prevWorst));
    std::copy(p, p + n, ws.p0.data());
    std::fill(ws.moved.begin(), ws.moved.end(), 0.0);
    GuardPair* LF_CHEM_RESTRICT aGuard = act.guard.data();
    BoundPair* LF_CHEM_RESTRICT aLh = act.lh.data();
    int* LF_CHEM_RESTRICT aIdx = act.idx.data();
    size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
    size_t cnt = 0;
    const double twoSkin = 2.0 * skin;
    for (int i = 0; i < n; ++i) {
      aRow[i] = cnt;
      const double xi = p[i].x, yi = p[i].y, zi = p[i].z;
      size_t k = pbRow[i];
      for (int j = i + 1; j < n; ++j, ++k) {
        const double lo = pbLow[k], hi = pbHigh[k];
        if (std::isfinite(lo) && std::isfinite(hi)) {
          const double margin = twoSkin + 1e-6 * (1.0 + hi);
          const double loCut = lo + margin, hiCut = hi - margin;
          if (hiCut > loCut) {
            const double dx = xi - p[j].x, dy = yi - p[j].y, dz = zi - p[j].z;
            const double d2 = (dx * dx + dy * dy) + dz * dz;
            if ((d2 > loCut * loCut) & (d2 < hiCut * hiCut)) continue;
          }
        }
        aGuard[cnt] = {pbLowG[k], pbHighG[k]};
        aLh[cnt] = {lo, hi};
        aIdx[cnt] = j;
        ++cnt;
      }
    }
    aRow[n] = cnt;
    act.count = cnt;
    useActive = cnt <= (totalPairs * 7) / 8;
  };

  double worst = 0.0;
  for (int round = 0; round < rounds; ++round) {
    if ((round & 15) == 0 && cancelAt && attemptIdx >= cancelAt->load(std::memory_order_relaxed)) return -1.0;
    worst = 0.0;
    if (!useActive) {
      runFullFrom(0, 1, worst);
      if (worst < 1e-6) break;
      if (round + 1 < rounds) rebuildActive(worst);
      continue;
    }

    ++roundsSinceBuild;
    bool bailed = false;
    double* LF_CHEM_RESTRICT moved = ws.moved.data();
    const Vec4d* LF_CHEM_RESTRICT p0 = ws.p0.data();
    const size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
    const GuardPair* LF_CHEM_RESTRICT guard = act.guard.data();
    const BoundPair* LF_CHEM_RESTRICT lh = act.lh.data();
    const int* LF_CHEM_RESTRICT idx = act.idx.data();
    const double skinLim = 2.0 * skin * (1.0 - 1e-5) - 1e-9;

    for (int i = 0; i < n; ++i) {
      double xi = p[i].x, yi = p[i].y, zi = p[i].z;
      double mi = moved[i];
      const size_t aEnd = aRow[i + 1];
      for (size_t a = aRow[i]; a < aEnd; ++a) {
        const int j = idx[a];
        const double dx = xi - p[j].x, dy = yi - p[j].y, dz = zi - p[j].z;
        const double d2 = (dx * dx + dy * dy) + dz * dz;
        double distance, diff, violation;
        if (d2 <= guard[a].lowGuard) {
          distance = fastSqrtBase(d2);
          const double low = lh[a].low;
          if (!LF_CHEM_UNLIKELY(!(distance < low))) {
            diff = low - distance;
            violation = diff;
          } else {
            const double high = lh[a].high;
            if (LF_CHEM_UNLIKELY(distance > high)) { diff = high - distance; violation = -diff; }
            else continue;
          }
        } else if (d2 >= guard[a].highGuard) {
          distance = fastSqrtBase(d2);
          const double high = lh[a].high;
          if (!LF_CHEM_UNLIKELY(!(distance > high))) {
            diff = high - distance;
            violation = -diff;
          } else {
            const double low = lh[a].low;
            if (LF_CHEM_UNLIKELY(distance < low)) { diff = low - distance; violation = diff; }
            else continue;
          }
        } else {
          continue;
        }
        if (violation > worst) worst = violation;
        double mj = moved[j];
        if (LF_CHEM_UNLIKELY(distance < 1e-9)) {
          xi += 0.01;
          mi += 0.020002;
        } else {
          const double scale = (0.5 * diff) / distance;
          const double sx = scale * dx, sy = scale * dy, sz = scale * dz;
          xi += sx; yi += sy; zi += sz;
          p[j].x -= sx; p[j].y -= sy; p[j].z -= sz;
          mi += violation;
          mj += violation;
          moved[j] = mj;
        }
        if (LF_CHEM_UNLIKELY(!((mi < skinLim) & (mj < skinLim)))) {
          const double dxi = xi - p0[i].x, dyi = yi - p0[i].y, dzi = zi - p0[i].z;
          mi = 2.0 * (fastSqrtBase((dxi * dxi + dyi * dyi) + dzi * dzi) * (1.0 + 1e-12) + 1e-12);
          const double dxj = p[j].x - p0[j].x, dyj = p[j].y - p0[j].y, dzj = p[j].z - p0[j].z;
          mj = 2.0 * (fastSqrtBase((dxj * dxj + dyj * dyj) + dzj * dzj) * (1.0 + 1e-12) + 1e-12);
          moved[j] = mj;
          if (!((mi < skinLim) & (mj < skinLim))) {
            p[i].x = xi; p[i].y = yi; p[i].z = zi;
            if (j + 1 < n) runFullFrom(i, j + 1, worst);
            else if (i + 1 < n) runFullFrom(i + 1, i + 2, worst);
            bailed = true;
            break;
          }
        }
      }
      if (bailed) break;
      p[i].x = xi; p[i].y = yi; p[i].z = zi;
      moved[i] = mi;
    }
    if (worst < 1e-6) break;
    if (round + 1 < rounds) {
      if (bailed) {
        rebuildActive(worst);
      } else if (roundsSinceBuild >= 4 && skin > std::max(0.03, 5.0 * worst)) {
        rebuildActive(worst);
      } else {
        bool needRebuild = false;
        for (int a = 0; a < n; ++a) {
          if (moved[a] > skin) {
            const double dxa = p[a].x - p0[a].x, dya = p[a].y - p0[a].y, dza = p[a].z - p0[a].z;
            const double d = 2.0 * (fastSqrtBase((dxa * dxa + dya * dya) + dza * dza) * (1.0 + 1e-12) + 1e-12);
            moved[a] = d;
            if (!(d < skinLim)) needRebuild = true;
          }
        }
        if (needRebuild) rebuildActive(worst);
      }
    }
  }
  return worst;
}

#if LF_CHEM_X86_AVX2
LF_CHEM_AVX2_INLINE void projectRunFullFromVec4Avx2(Vec4d* LF_CHEM_RESTRICT p, const PackedBounds& PB,
                                                    int startI, int startJ, double& worstOut) noexcept {
  const int n = PB.n;
  const double* LF_CHEM_RESTRICT pbLow = PB.low.data();
  const double* LF_CHEM_RESTRICT pbHigh = PB.high.data();
  const double* LF_CHEM_RESTRICT pbLowG = PB.lowGuard.data();
  const double* LF_CHEM_RESTRICT pbHighG = PB.highGuard.data();
  const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
  const __m256d bumpX = _mm256_set_pd(0.0, 0.0, 0.0, 0.01);
  double w = worstOut;
  for (int i = startI; i < n; ++i) {
    __m256d pi = _mm256_load_pd(&p[i].x);
    const int j0 = (i == startI) ? startJ : (i + 1);
    size_t k = pbRow[i] + (size_t)(j0 - i - 1);
    int j = j0;
    for (; j + 4 <= n; ) {
      const __m256d p0 = _mm256_load_pd(&p[j + 0].x);
      const __m256d p1 = _mm256_load_pd(&p[j + 1].x);
      const __m256d p2 = _mm256_load_pd(&p[j + 2].x);
      const __m256d p3 = _mm256_load_pd(&p[j + 3].x);
      const __m256d d0 = _mm256_sub_pd(pi, p0);
      const __m256d d1 = _mm256_sub_pd(pi, p1);
      const __m256d d2 = _mm256_sub_pd(pi, p2);
      const __m256d d3 = _mm256_sub_pd(pi, p3);
      const __m256d d2v = dot3x4Avx2(d0, d1, d2, d3);
      const __m256d pass = _mm256_and_pd(_mm256_cmp_pd(d2v, _mm256_loadu_pd(pbLowG + k), _CMP_GT_OQ),
                                         _mm256_cmp_pd(d2v, _mm256_loadu_pd(pbHighG + k), _CMP_LT_OQ));
      const int failMask = _mm256_movemask_pd(pass) ^ 0xF;
      if (failMask == 0) { j += 4; k += 4; continue; }
      const int lane = __builtin_ctz(failMask);
      j += lane;
      k += (size_t)lane;
      const __m256d pj = _mm256_load_pd(&p[j].x);
      const __m256d d = _mm256_sub_pd(pi, pj);
      const double d2s = dot3Avx2(d);
      const double distance = fastSqrtAvx2(d2s);
      const double low = pbLow[k], high = pbHigh[k];
      const bool below = distance < low;
      const bool above = distance > high;
      if (!LF_CHEM_UNLIKELY(!(below | above))) {
        const double target = below ? low : high;
        const double diff = target - distance;
        const double violation = std::fabs(diff);
        if (violation > w) w = violation;
        if (LF_CHEM_UNLIKELY(distance < 1e-9)) {
          pi = _mm256_add_pd(pi, bumpX);
        } else {
          const double scale = (0.5 * diff) / distance;
          const __m256d s = _mm256_mul_pd(_mm256_set1_pd(scale), d);
          pi = _mm256_add_pd(pi, s);
          _mm256_store_pd(&p[j].x, _mm256_sub_pd(pj, s));
        }
      }
      ++j;
      ++k;
    }
    for (; j < n; ++j, ++k) {
      const __m256d pj = _mm256_load_pd(&p[j].x);
      const __m256d d = _mm256_sub_pd(pi, pj);
      const double d2s = dot3Avx2(d);
      if ((d2s > pbLowG[k]) & (d2s < pbHighG[k])) continue;
      const double distance = fastSqrtAvx2(d2s);
      const double low = pbLow[k], high = pbHigh[k];
      const bool below = distance < low;
      const bool above = distance > high;
      if (LF_CHEM_UNLIKELY(!(below | above))) continue;
      const double target = below ? low : high;
      const double diff = target - distance;
      const double violation = std::fabs(diff);
      if (violation > w) w = violation;
      if (LF_CHEM_UNLIKELY(distance < 1e-9)) { pi = _mm256_add_pd(pi, bumpX); continue; }
      const double scale = (0.5 * diff) / distance;
      const __m256d s = _mm256_mul_pd(_mm256_set1_pd(scale), d);
      pi = _mm256_add_pd(pi, s);
      _mm256_store_pd(&p[j].x, _mm256_sub_pd(pj, s));
    }
    _mm256_store_pd(&p[i].x, pi);
  }
  worstOut = w;
}

LF_CHEM_AVX2_FN void projectRebuildActiveVec4Avx2(const Vec4d* LF_CHEM_RESTRICT p, const PackedBounds& PB,
                                                  double prevWorst, size_t totalPairs,
                                                  RefineWorkspace& ws, double& skin,
                                                  bool& useActive, int& roundsSinceBuild) {
  const int n = PB.n;
  const double* LF_CHEM_RESTRICT pbLow = PB.low.data();
  const double* LF_CHEM_RESTRICT pbHigh = PB.high.data();
  const double* LF_CHEM_RESTRICT pbLowG = PB.lowGuard.data();
  const double* LF_CHEM_RESTRICT pbHighG = PB.highGuard.data();
  const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
  auto& act = ws.projAct;
  roundsSinceBuild = 0;
  skin = std::min(1.0, std::max(0.03, 2.5 * prevWorst));
  std::copy(p, p + n, ws.p0.data());
  std::fill(ws.moved.begin(), ws.moved.end(), 0.0);
  GuardPair* LF_CHEM_RESTRICT aGuard = act.guard.data();
  BoundPair* LF_CHEM_RESTRICT aLh = act.lh.data();
  int* LF_CHEM_RESTRICT aIdx = act.idx.data();
  size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
  size_t cnt = 0;
  const double twoSkin = 2.0 * skin;
  const __m256d vTwoSkin = _mm256_set1_pd(twoSkin);
  const __m256d vEps = _mm256_set1_pd(1e-6);
  const __m256d vOne = _mm256_set1_pd(1.0);
  const __m256d vZero = _mm256_setzero_pd();
  for (int i = 0; i < n; ++i) {
    aRow[i] = cnt;
    const __m256d pi = _mm256_load_pd(&p[i].x);
    size_t k = pbRow[i];
    int j = i + 1;
    for (; j + 4 <= n; j += 4, k += 4) {
      const __m256d lo = _mm256_loadu_pd(pbLow + k);
      const __m256d hi = _mm256_loadu_pd(pbHigh + k);
      const __m256d fin = _mm256_and_pd(_mm256_cmp_pd(_mm256_sub_pd(lo, lo), vZero, _CMP_EQ_OQ),
                                        _mm256_cmp_pd(_mm256_sub_pd(hi, hi), vZero, _CMP_EQ_OQ));
      const __m256d margin = _mm256_add_pd(vTwoSkin, _mm256_mul_pd(vEps, _mm256_add_pd(vOne, hi)));
      const __m256d loCut = _mm256_add_pd(lo, margin);
      const __m256d hiCut = _mm256_sub_pd(hi, margin);
      const __m256d valid = _mm256_and_pd(fin, _mm256_cmp_pd(hiCut, loCut, _CMP_GT_OQ));
      int keepMask = 0xF;
      if (_mm256_movemask_pd(valid) != 0) {
        const __m256d d0 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 0].x));
        const __m256d d1 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 1].x));
        const __m256d d2 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 2].x));
        const __m256d d3 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 3].x));
        const __m256d d2v = dot3x4Avx2(d0, d1, d2, d3);
        const __m256d skip = _mm256_and_pd(valid,
            _mm256_and_pd(_mm256_cmp_pd(d2v, _mm256_mul_pd(loCut, loCut), _CMP_GT_OQ),
                          _mm256_cmp_pd(d2v, _mm256_mul_pd(hiCut, hiCut), _CMP_LT_OQ)));
        keepMask = _mm256_movemask_pd(skip) ^ 0xF;
      }
      while (keepMask) {
        const int lane = __builtin_ctz(keepMask);
        keepMask &= keepMask - 1;
        const size_t kl = k + (size_t)lane;
        aGuard[cnt] = {pbLowG[kl], pbHighG[kl]};
        aLh[cnt] = {pbLow[kl], pbHigh[kl]};
        aIdx[cnt] = j + lane;
        ++cnt;
      }
    }
    for (; j < n; ++j, ++k) {
      const double lo = pbLow[k], hi = pbHigh[k];
      if (std::isfinite(lo) && std::isfinite(hi)) {
        const double margin = twoSkin + 1e-6 * (1.0 + hi);
        const double loCut = lo + margin, hiCut = hi - margin;
        if (hiCut > loCut) {
          const double d2 = dot3Avx2(_mm256_sub_pd(pi, _mm256_load_pd(&p[j].x)));
          if ((d2 > loCut * loCut) & (d2 < hiCut * hiCut)) continue;
        }
      }
      aGuard[cnt] = {pbLowG[k], pbHighG[k]};
      aLh[cnt] = {lo, hi};
      aIdx[cnt] = j;
      ++cnt;
    }
  }
  aRow[n] = cnt;
  act.count = cnt;
  useActive = cnt <= (totalPairs * 7) / 8;
}

LF_CHEM_AVX2_FN double projectOntoBoundsVec4Avx2(Vec4d* LF_CHEM_RESTRICT p, const PackedBounds& PB,
                                                 int rounds, RefineWorkspace& ws,
                                                 const std::atomic<int>* cancelAt = nullptr, int attemptIdx = 0) {
  const int n = PB.n;
  if (n <= 1 || rounds <= 0) return 0.0;
  const size_t totalPairs = PB.low.size();
  const __m256d bumpX = _mm256_set_pd(0.0, 0.0, 0.0, 0.01);

  if (n <= 12) {
    double worst = 0.0;
    for (int round = 0; round < rounds; ++round) {
      worst = 0.0;
      projectRunFullFromVec4Avx2(p, PB, 0, 1, worst);
      if (worst < 1e-6) break;
    }
    return worst;
  }

  ws.p0.resize(n);
  ws.moved.resize(n);
  auto& act = ws.projAct;
  act.rowStart.resize((size_t)n + 1);
  act.ensureCapacity(totalPairs);

  double skin = 0.0;
  bool useActive = false;
  int roundsSinceBuild = 0;

  double worst = 0.0;
  for (int round = 0; round < rounds; ++round) {
    if ((round & 15) == 0 && cancelAt && attemptIdx >= cancelAt->load(std::memory_order_relaxed)) return -1.0;
    worst = 0.0;
    if (!useActive) {
      projectRunFullFromVec4Avx2(p, PB, 0, 1, worst);
      if (worst < 1e-6) break;
      if (round + 1 < rounds) projectRebuildActiveVec4Avx2(p, PB, worst, totalPairs, ws, skin, useActive, roundsSinceBuild);
      continue;
    }

    ++roundsSinceBuild;
    bool bailed = false;
    double* LF_CHEM_RESTRICT moved = ws.moved.data();
    const Vec4d* LF_CHEM_RESTRICT p0 = ws.p0.data();
    const size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
    const GuardPair* LF_CHEM_RESTRICT guard = act.guard.data();
    const BoundPair* LF_CHEM_RESTRICT lh = act.lh.data();
    const int* LF_CHEM_RESTRICT idx = act.idx.data();
    const double skinLim = 2.0 * skin * (1.0 - 1e-5) - 1e-9;

    for (int i = 0; i < n; ++i) {
      const size_t aStart = aRow[i];
      const size_t aEnd = aRow[i + 1];
      if (aStart == aEnd) continue;
      __m256d pi = _mm256_load_pd(&p[i].x);
      double mi = moved[i];
      for (size_t a = aStart; a < aEnd; ++a) {
        const int j = idx[a];
        const __m256d pj = _mm256_load_pd(&p[j].x);
        const __m256d d = _mm256_sub_pd(pi, pj);
        const __m128d d2v = dot3VecAvx2(d);
        const double d2 = _mm_cvtsd_f64(d2v);
        double distance, diff, violation;
        if (d2 <= guard[a].lowGuard) {
          distance = _mm_cvtsd_f64(_mm_sqrt_sd(d2v, d2v));
          const double low = lh[a].low;
          if (!LF_CHEM_UNLIKELY(!(distance < low))) {
            diff = low - distance;
            violation = diff;
          } else {
            const double high = lh[a].high;
            if (LF_CHEM_UNLIKELY(distance > high)) {
              diff = high - distance;
              violation = -diff;
            } else {
              continue;
            }
          }
        } else if (d2 >= guard[a].highGuard) {
          distance = _mm_cvtsd_f64(_mm_sqrt_sd(d2v, d2v));
          const double high = lh[a].high;
          if (!LF_CHEM_UNLIKELY(!(distance > high))) {
            diff = high - distance;
            violation = -diff;
          } else {
            const double low = lh[a].low;
            if (LF_CHEM_UNLIKELY(distance < low)) {
              diff = low - distance;
              violation = diff;
            } else {
              continue;
            }
          }
        } else {
          continue;
        }
        if (violation > worst) worst = violation;
        double mj = moved[j];
        if (LF_CHEM_UNLIKELY(distance < 1e-9)) {
          pi = _mm256_add_pd(pi, bumpX);
          mi += 0.020002;
        } else {
          const double scale = (0.5 * diff) / distance;
          const __m256d s = _mm256_mul_pd(_mm256_set1_pd(scale), d);
          pi = _mm256_add_pd(pi, s);
          _mm256_store_pd(&p[j].x, _mm256_sub_pd(pj, s));
          mi += violation;
          mj += violation;
          moved[j] = mj;
        }
        if (LF_CHEM_UNLIKELY(!((mi < skinLim) & (mj < skinLim)))) {
          mi = 2.0 * (fastSqrtAvx2(dot3Avx2(_mm256_sub_pd(pi, _mm256_load_pd(&p0[i].x)))) * (1.0 + 1e-12) + 1e-12);
          mj = 2.0 * (fastSqrtAvx2(dot3Avx2(_mm256_sub_pd(_mm256_load_pd(&p[j].x), _mm256_load_pd(&p0[j].x)))) * (1.0 + 1e-12) + 1e-12);
          moved[j] = mj;
          if (!((mi < skinLim) & (mj < skinLim))) {
            _mm256_store_pd(&p[i].x, pi);
            if (j + 1 < n) projectRunFullFromVec4Avx2(p, PB, i, j + 1, worst);
            else if (i + 1 < n) projectRunFullFromVec4Avx2(p, PB, i + 1, i + 2, worst);
            bailed = true;
            break;
          }
        }
      }
      if (bailed) break;
      _mm256_store_pd(&p[i].x, pi);
      moved[i] = mi;
    }
    if (worst < 1e-6) break;
    if (round + 1 < rounds) {
      if (bailed) {
        projectRebuildActiveVec4Avx2(p, PB, worst, totalPairs, ws, skin, useActive, roundsSinceBuild);
      } else if (roundsSinceBuild >= 4 && skin > std::max(0.03, 5.0 * worst)) {
        projectRebuildActiveVec4Avx2(p, PB, worst, totalPairs, ws, skin, useActive, roundsSinceBuild);
      } else {
        bool needRebuild = false;
        for (int a = 0; a < n; ++a) {
          if (moved[a] > skin) {
            const double d = 2.0 * (fastSqrtAvx2(dot3Avx2(_mm256_sub_pd(_mm256_load_pd(&p[a].x), _mm256_load_pd(&p0[a].x)))) * (1.0 + 1e-12) + 1e-12);
            moved[a] = d;
            if (!(d < skinLim)) needRebuild = true;
          }
        }
        if (needRebuild) projectRebuildActiveVec4Avx2(p, PB, worst, totalPairs, ws, skin, useActive, roundsSinceBuild);
      }
    }
  }
  return worst;
}
#endif

LF_CHEM_ALWAYS_INLINE void addTetVolGradVec4Base(double ux, double uy, double uz,
                                                 double vx, double vy, double vz,
                                                 double wx, double wy, double wz,
                                                 double t0, double t1, double t2,
                                                 int a, int b, int c, int d, double push,
                                                 Vec4d* LF_CHEM_RESTRICT g) noexcept {
  const double dax = t0, day = -t1, daz = t2;
  const double dbx = wy * uz - wz * uy, dby = wz * ux - wx * uz, dbz = wx * uy - wy * ux;
  const double dcx = uy * vz - uz * vy, dcy = uz * vx - ux * vz, dcz = ux * vy - uy * vx;
  g[a].x += push * dax; g[a].y += push * day; g[a].z += push * daz;
  g[b].x += push * dbx; g[b].y += push * dby; g[b].z += push * dbz;
  g[c].x += push * dcx; g[c].y += push * dcy; g[c].z += push * dcz;
  g[d].x -= push * (dax + dbx + dcx);
  g[d].y -= push * (day + dby + dcy);
  g[d].z -= push * (daz + dbz + dcz);
}

template <bool WithGrad, bool HasLimit>
inline double boundsErrorNonPlanarRestraintsVec4(const Vec4d* LF_CHEM_RESTRICT p,
                                                 const PreparedRestraints& PR, double errorLimit,
                                                 double error, Vec4d* LF_CHEM_RESTRICT g) {
  const double LINEARITY_WEIGHT = 0.5;
  for (const auto& t : PR.torsions) {
    const int a = t.a, b = t.b, c = t.c, d = t.d;
    const double u[3] = {p[a].x - p[b].x, p[a].y - p[b].y, p[a].z - p[b].z};
    const double v[3] = {p[c].x - p[b].x, p[c].y - p[b].y, p[c].z - p[b].z};
    const double w[3] = {p[d].x - p[c].x, p[d].y - p[c].y, p[d].z - p[c].z};
    double x[3], y[3];
    cross3(u, v, x); cross3(w, v, y);
    const double xx = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + 1e-6;
    const double yy = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + 1e-6;
    const double xy = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    const double scale = t.negHalfSame / fastSqrtBase(xx * yy);
    error += 0.5 + scale * xy;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return error; }
    if constexpr (WithGrad) {
      double dxv[3], dyv[3], du[3], dw[3], dvx[3], dvy[3];
      for (int k = 0; k < 3; ++k) {
        dxv[k] = scale * (y[k] - x[k] * xy / xx);
        dyv[k] = scale * (x[k] - y[k] * xy / yy);
      }
      cross3(v, dxv, du); cross3(dxv, u, dvx); cross3(v, dyv, dw); cross3(dyv, w, dvy);
      g[a].x += du[0]; g[a].y += du[1]; g[a].z += du[2];
      g[b].x -= du[0] + dvx[0] + dvy[0]; g[b].y -= du[1] + dvx[1] + dvy[1]; g[b].z -= du[2] + dvx[2] + dvy[2];
      g[d].x += dw[0]; g[d].y += dw[1]; g[d].z += dw[2];
      g[c].x += dvx[0] + dvy[0] - dw[0]; g[c].y += dvx[1] + dvy[1] - dw[1]; g[c].z += dvx[2] + dvy[2] - dw[2];
    }
  }
  for (const auto& t : *PR.linear) {
    const int a = t[0], centre = t[1], b = t[2];
    const double u[3] = {p[a].x - p[centre].x, p[a].y - p[centre].y, p[a].z - p[centre].z};
    const double v[3] = {p[b].x - p[centre].x, p[b].y - p[centre].y, p[b].z - p[centre].z};
    double w[3];
    cross3(u, v, w);
    error += (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) * LINEARITY_WEIGHT;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return error; }
    if constexpr (WithGrad) {
      double du[3], dv[3];
      cross3(v, w, du); cross3(w, u, dv);
      const double pUx = 2 * LINEARITY_WEIGHT * du[0], pVx = 2 * LINEARITY_WEIGHT * dv[0];
      const double pUy = 2 * LINEARITY_WEIGHT * du[1], pVy = 2 * LINEARITY_WEIGHT * dv[1];
      const double pUz = 2 * LINEARITY_WEIGHT * du[2], pVz = 2 * LINEARITY_WEIGHT * dv[2];
      g[a].x += pUx; g[a].y += pUy; g[a].z += pUz;
      g[b].x += pVx; g[b].y += pVy; g[b].z += pVz;
      g[centre].x -= pUx + pVx; g[centre].y -= pUy + pVy; g[centre].z -= pUz + pVz;
    }
  }
  for (const auto& c : PR.chiral) {
    const int a = c.n0, b = c.n1, k = c.n2, d = c.n3;
    const double ux = p[a].x - p[d].x, uy = p[a].y - p[d].y, uz = p[a].z - p[d].z;
    const double vx = p[b].x - p[d].x, vy = p[b].y - p[d].y, vz = p[b].z - p[d].z;
    const double wx = p[k].x - p[d].x, wy = p[k].y - p[d].y, wz = p[k].z - p[d].z;
    const double t0 = vy * wz - vz * wy, t1 = vx * wz - vz * wx, t2 = vx * wy - vy * wx;
    const double volume = ux * t0 - uy * t1 + uz * t2;
    if (volume * c.wanted >= c.target) continue;
    const double shortBy = c.target - volume * c.wanted;
    error += shortBy * shortBy * c.weight;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return error; }
    if constexpr (WithGrad)
      addTetVolGradVec4Base(ux, uy, uz, vx, vy, vz, wx, wy, wz, t0, t1, t2, a, b, k, d, -2.0 * c.weight * shortBy * c.wanted, g);
  }
  return error;
}

template <bool WithGrad, bool HasLimit>
inline double boundsErrorRestraintsVec4(const Vec4d* LF_CHEM_RESTRICT p,
                                        const PreparedRestraints& PR, double errorLimit,
                                        double error, Vec4d* LF_CHEM_RESTRICT g) {
  const double PLANARITY_WEIGHT = 0.05;
  for (const auto& q : *PR.planar) {
    const int a = q[0], b = q[1], c = q[2], d = q[3];
    const double ux = p[a].x - p[d].x, uy = p[a].y - p[d].y, uz = p[a].z - p[d].z;
    const double vx = p[b].x - p[d].x, vy = p[b].y - p[d].y, vz = p[b].z - p[d].z;
    const double wx = p[c].x - p[d].x, wy = p[c].y - p[d].y, wz = p[c].z - p[d].z;
    const double t0 = vy * wz - vz * wy, t1 = vx * wz - vz * wx, t2 = vx * wy - vy * wx;
    const double volume = ux * t0 - uy * t1 + uz * t2;
    error += volume * volume * PLANARITY_WEIGHT;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return error; }
    if constexpr (WithGrad)
      addTetVolGradVec4Base(ux, uy, uz, vx, vy, vz, wx, wy, wz, t0, t1, t2, a, b, c, d, 2.0 * volume * PLANARITY_WEIGHT, g);
  }
  return boundsErrorNonPlanarRestraintsVec4<WithGrad, HasLimit>(p, PR, errorLimit, error, g);
}

#if LF_CHEM_X86_AVX2
LF_CHEM_AVX2_INLINE void transpose4x3Avx2(__m256d v0, __m256d v1, __m256d v2, __m256d v3,
                                          __m256d& ox, __m256d& oy, __m256d& oz) noexcept {
  const __m256d t0 = _mm256_unpacklo_pd(v0, v1);
  const __m256d t1 = _mm256_unpackhi_pd(v0, v1);
  const __m256d t2 = _mm256_unpacklo_pd(v2, v3);
  const __m256d t3 = _mm256_unpackhi_pd(v2, v3);
  ox = _mm256_permute2f128_pd(t0, t2, 0x20);
  oy = _mm256_permute2f128_pd(t1, t3, 0x20);
  oz = _mm256_permute2f128_pd(t0, t2, 0x31);
}

LF_CHEM_AVX2_INLINE void transpose3x4Avx2(__m256d vx, __m256d vy, __m256d vz,
                                          __m256d& o0, __m256d& o1, __m256d& o2, __m256d& o3) noexcept {
  const __m256d z0 = _mm256_setzero_pd();
  const __m256d xy0 = _mm256_unpacklo_pd(vx, vy);
  const __m256d xy1 = _mm256_unpackhi_pd(vx, vy);
  const __m256d zz0 = _mm256_unpacklo_pd(vz, z0);
  const __m256d zz1 = _mm256_unpackhi_pd(vz, z0);
  o0 = _mm256_permute2f128_pd(xy0, zz0, 0x20);
  o1 = _mm256_permute2f128_pd(xy1, zz1, 0x20);
  o2 = _mm256_permute2f128_pd(xy0, zz0, 0x31);
  o3 = _mm256_permute2f128_pd(xy1, zz1, 0x31);
}

LF_CHEM_AVX2_INLINE void scatterQuadGradAvx2(Vec4d* LF_CHEM_RESTRICT g, int a, int b, int c, int d,
                                             __m256d pda, __m256d pdb, __m256d pdc, __m256d pdd) noexcept {
  _mm256_store_pd(&g[a].x, _mm256_add_pd(_mm256_load_pd(&g[a].x), pda));
  _mm256_store_pd(&g[b].x, _mm256_add_pd(_mm256_load_pd(&g[b].x), pdb));
  _mm256_store_pd(&g[c].x, _mm256_add_pd(_mm256_load_pd(&g[c].x), pdc));
  _mm256_store_pd(&g[d].x, _mm256_sub_pd(_mm256_load_pd(&g[d].x), pdd));
}

// 4-wide vertical AVX2 planar quadruples (97% of restraint Ir), preserving exact IEEE-754
// volume, energy, gradient parenthesization, and sequential error/grad accumulation order.
template <bool WithGrad, bool HasLimit>
LF_CHEM_AVX2_FN double boundsErrorPlanarVec4Avx2(const Vec4d* LF_CHEM_RESTRICT p,
                                                 const std::vector<std::array<int, 4>>& planar,
                                                 double errorLimit, double error, Vec4d* LF_CHEM_RESTRICT g) {
  const double PLANARITY_WEIGHT = 0.05;
  const __m256d vPlanarW = _mm256_set1_pd(PLANARITY_WEIGHT);
  const __m256d vTwo = _mm256_set1_pd(2.0);
  const __m256d vSignBit = _mm256_set1_pd(-0.0);
  const size_t nPlanar = planar.size();
  size_t pi = 0;
  for (; pi + 4 <= nPlanar; pi += 4) {
    const auto& q0 = planar[pi + 0];
    const auto& q1 = planar[pi + 1];
    const auto& q2 = planar[pi + 2];
    const auto& q3 = planar[pi + 3];
    const __m256d pd0 = _mm256_load_pd(&p[q0[3]].x);
    const __m256d pd1 = _mm256_load_pd(&p[q1[3]].x);
    const __m256d pd2 = _mm256_load_pd(&p[q2[3]].x);
    const __m256d pd3 = _mm256_load_pd(&p[q3[3]].x);
    __m256d ux, uy, uz, vx, vy, vz, wx, wy, wz;
    transpose4x3Avx2(_mm256_sub_pd(_mm256_load_pd(&p[q0[0]].x), pd0),
                     _mm256_sub_pd(_mm256_load_pd(&p[q1[0]].x), pd1),
                     _mm256_sub_pd(_mm256_load_pd(&p[q2[0]].x), pd2),
                     _mm256_sub_pd(_mm256_load_pd(&p[q3[0]].x), pd3), ux, uy, uz);
    transpose4x3Avx2(_mm256_sub_pd(_mm256_load_pd(&p[q0[1]].x), pd0),
                     _mm256_sub_pd(_mm256_load_pd(&p[q1[1]].x), pd1),
                     _mm256_sub_pd(_mm256_load_pd(&p[q2[1]].x), pd2),
                     _mm256_sub_pd(_mm256_load_pd(&p[q3[1]].x), pd3), vx, vy, vz);
    transpose4x3Avx2(_mm256_sub_pd(_mm256_load_pd(&p[q0[2]].x), pd0),
                     _mm256_sub_pd(_mm256_load_pd(&p[q1[2]].x), pd1),
                     _mm256_sub_pd(_mm256_load_pd(&p[q2[2]].x), pd2),
                     _mm256_sub_pd(_mm256_load_pd(&p[q3[2]].x), pd3), wx, wy, wz);
    const __m256d t0 = _mm256_sub_pd(_mm256_mul_pd(vy, wz), _mm256_mul_pd(vz, wy));
    const __m256d t1 = _mm256_sub_pd(_mm256_mul_pd(vx, wz), _mm256_mul_pd(vz, wx));
    const __m256d t2 = _mm256_sub_pd(_mm256_mul_pd(vx, wy), _mm256_mul_pd(vy, wx));
    const __m256d vol = _mm256_add_pd(_mm256_sub_pd(_mm256_mul_pd(ux, t0), _mm256_mul_pd(uy, t1)),
                                      _mm256_mul_pd(uz, t2));
    const __m256d term = _mm256_mul_pd(_mm256_mul_pd(vol, vol), vPlanarW);
    alignas(32) double termBuf[4];
    _mm256_store_pd(termBuf, term);
    int gradCount = 4;
    bool hitLimit = false;
    for (int r = 0; r < 4; ++r) {
      error += termBuf[r];
      if constexpr (HasLimit) {
        if (!(error < errorLimit)) { gradCount = r; hitLimit = true; break; }
      }
    }
    if constexpr (WithGrad) {
      if (gradCount > 0) {
        const __m256d push = _mm256_mul_pd(_mm256_mul_pd(vTwo, vol), vPlanarW);
        const __m256d dax = t0;
        const __m256d day = _mm256_xor_pd(t1, vSignBit);
        const __m256d daz = t2;
        const __m256d dbx = _mm256_sub_pd(_mm256_mul_pd(wy, uz), _mm256_mul_pd(wz, uy));
        const __m256d dby = _mm256_sub_pd(_mm256_mul_pd(wz, ux), _mm256_mul_pd(wx, uz));
        const __m256d dbz = _mm256_sub_pd(_mm256_mul_pd(wx, uy), _mm256_mul_pd(wy, ux));
        const __m256d dcx = _mm256_sub_pd(_mm256_mul_pd(uy, vz), _mm256_mul_pd(uz, vy));
        const __m256d dcy = _mm256_sub_pd(_mm256_mul_pd(uz, vx), _mm256_mul_pd(ux, vz));
        const __m256d dcz = _mm256_sub_pd(_mm256_mul_pd(ux, vy), _mm256_mul_pd(uy, vx));
        const __m256d ddx = _mm256_add_pd(_mm256_add_pd(dax, dbx), dcx);
        const __m256d ddy = _mm256_add_pd(_mm256_add_pd(day, dby), dcy);
        const __m256d ddz = _mm256_add_pd(_mm256_add_pd(daz, dbz), dcz);
        __m256d pda0, pda1, pda2, pda3, pdb0, pdb1, pdb2, pdb3;
        __m256d pdc0, pdc1, pdc2, pdc3, pdd0, pdd1, pdd2, pdd3;
        transpose3x4Avx2(_mm256_mul_pd(push, dax), _mm256_mul_pd(push, day), _mm256_mul_pd(push, daz), pda0, pda1, pda2, pda3);
        transpose3x4Avx2(_mm256_mul_pd(push, dbx), _mm256_mul_pd(push, dby), _mm256_mul_pd(push, dbz), pdb0, pdb1, pdb2, pdb3);
        transpose3x4Avx2(_mm256_mul_pd(push, dcx), _mm256_mul_pd(push, dcy), _mm256_mul_pd(push, dcz), pdc0, pdc1, pdc2, pdc3);
        transpose3x4Avx2(_mm256_mul_pd(push, ddx), _mm256_mul_pd(push, ddy), _mm256_mul_pd(push, ddz), pdd0, pdd1, pdd2, pdd3);
        scatterQuadGradAvx2(g, q0[0], q0[1], q0[2], q0[3], pda0, pdb0, pdc0, pdd0);
        if (gradCount > 1) scatterQuadGradAvx2(g, q1[0], q1[1], q1[2], q1[3], pda1, pdb1, pdc1, pdd1);
        if (gradCount > 2) scatterQuadGradAvx2(g, q2[0], q2[1], q2[2], q2[3], pda2, pdb2, pdc2, pdd2);
        if (gradCount > 3) scatterQuadGradAvx2(g, q3[0], q3[1], q3[2], q3[3], pda3, pdb3, pdc3, pdd3);
      }
    }
    if constexpr (HasLimit) { if (hitLimit) return error; }
  }
  for (; pi < nPlanar; ++pi) {
    const auto& q = planar[pi];
    const int a = q[0], b = q[1], c = q[2], d = q[3];
    const double ux = p[a].x - p[d].x, uy = p[a].y - p[d].y, uz = p[a].z - p[d].z;
    const double vx = p[b].x - p[d].x, vy = p[b].y - p[d].y, vz = p[b].z - p[d].z;
    const double wx = p[c].x - p[d].x, wy = p[c].y - p[d].y, wz = p[c].z - p[d].z;
    const double t0 = vy * wz - vz * wy, t1 = vx * wz - vz * wx, t2 = vx * wy - vy * wx;
    const double volume = ux * t0 - uy * t1 + uz * t2;
    error += volume * volume * PLANARITY_WEIGHT;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return error; }
    if constexpr (WithGrad)
      addTetVolGradVec4Base(ux, uy, uz, vx, vy, vz, wx, wy, wz, t0, t1, t2, a, b, c, d, 2.0 * volume * PLANARITY_WEIGHT, g);
  }
  return error;
}
#endif

template <bool WithGrad, bool UseActive, bool HasLimit>
inline double boundsErrorPairsVec4Base(const Vec4d* LF_CHEM_RESTRICT p,
                                       const PackedBounds& PB, const ActiveErrList& act,
                                       double errorLimit, Vec4d* LF_CHEM_RESTRICT g) {
  const int n = PB.n;
  if constexpr (WithGrad) {
    if (n > 0) std::memset(g, 0, (size_t)n * sizeof(Vec4d));
  }
  double error = 0.0;
  auto evalPair = [&](double xi, double yi, double zi, int j, double low2, double high2,
                      double& gxi, double& gyi, double& gzi) -> bool {
    const double dx = xi - p[j].x, dy = yi - p[j].y, dz = zi - p[j].z;
    const double squared = (dx * dx + dy * dy) + dz * dz;
    if (squared > high2) {
      const double over = squared / high2 - 1.0;
      error += over * over;
      if constexpr (HasLimit) { if (!(error < errorLimit)) return false; }
      if constexpr (WithGrad) {
        const double scale = (4.0 * over) / high2;
        const double sx = scale * dx, sy = scale * dy, sz = scale * dz;
        gxi += sx; gyi += sy; gzi += sz;
        g[j].x -= sx; g[j].y -= sy; g[j].z -= sz;
      }
    } else if (squared < low2) {
      const double ratio = (2.0 * low2) / (low2 + squared), over = ratio - 1.0;
      error += over * over;
      if constexpr (HasLimit) { if (!(error < errorLimit)) return false; }
      if constexpr (WithGrad) {
        const double scale = (-2.0 * over * ratio * ratio) / low2;
        const double sx = scale * dx, sy = scale * dy, sz = scale * dz;
        gxi += sx; gyi += sy; gzi += sz;
        g[j].x -= sx; g[j].y -= sy; g[j].z -= sz;
      }
    }
    return true;
  };
  if constexpr (UseActive) {
    const size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
    const double* LF_CHEM_RESTRICT aLo2 = act.low2.data();
    const double* LF_CHEM_RESTRICT aHi2 = act.high2.data();
    const int* LF_CHEM_RESTRICT idx = act.idx.data();
    for (int i = 0; i < n; ++i) {
      const double xi = p[i].x, yi = p[i].y, zi = p[i].z;
      double gxi = 0.0, gyi = 0.0, gzi = 0.0;
      if constexpr (WithGrad) { gxi = g[i].x; gyi = g[i].y; gzi = g[i].z; }
      const size_t aEnd = aRow[i + 1];
      for (size_t a = aRow[i]; a < aEnd; ++a)
        if (!evalPair(xi, yi, zi, idx[a], aLo2[a], aHi2[a], gxi, gyi, gzi)) return error;
      if constexpr (WithGrad) { g[i].x = gxi; g[i].y = gyi; g[i].z = gzi; }
    }
  } else {
    const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
    const double* LF_CHEM_RESTRICT pbLow2 = PB.low2.data();
    const double* LF_CHEM_RESTRICT pbHigh2 = PB.high2.data();
    for (int i = 0; i < n; ++i) {
      const double xi = p[i].x, yi = p[i].y, zi = p[i].z;
      double gxi = 0.0, gyi = 0.0, gzi = 0.0;
      if constexpr (WithGrad) { gxi = g[i].x; gyi = g[i].y; gzi = g[i].z; }
      size_t k = pbRow[i];
      for (int j = i + 1; j < n; ++j, ++k)
        if (!evalPair(xi, yi, zi, j, pbLow2[k], pbHigh2[k], gxi, gyi, gzi)) return error;
      if constexpr (WithGrad) { g[i].x = gxi; g[i].y = gyi; g[i].z = gzi; }
    }
  }
  return error;
}

#if LF_CHEM_ARM_NEON
template <bool WithGrad, bool UseActive, bool HasLimit>
inline double boundsErrorPairsVec4Neon(const Vec4d* LF_CHEM_RESTRICT p,
                                       const PackedBounds& PB, const ActiveErrList& act,
                                       double errorLimit, Vec4d* LF_CHEM_RESTRICT g) {
  const int n = PB.n;
  if constexpr (WithGrad) {
    if (n > 0) std::memset(g, 0, (size_t)n * sizeof(Vec4d));
  }
  double error = 0.0;
  auto evalOne = [&](const Vec4d& pi, int j, double low2, double high2, double sq,
                     double& gxi, double& gyi, double& gzi) -> bool {
    if (sq > high2) {
      const double over = sq / high2 - 1.0;
      error += over * over;
      if constexpr (HasLimit) { if (!(error < errorLimit)) return false; }
      if constexpr (WithGrad) {
        const double scale = (4.0 * over) / high2;
        const double sx = scale * (pi.x - p[j].x), sy = scale * (pi.y - p[j].y), sz = scale * (pi.z - p[j].z);
        gxi += sx; gyi += sy; gzi += sz;
        g[j].x -= sx; g[j].y -= sy; g[j].z -= sz;
      }
    } else if (sq < low2) {
      const double ratio = (2.0 * low2) / (low2 + sq), over = ratio - 1.0;
      error += over * over;
      if constexpr (HasLimit) { if (!(error < errorLimit)) return false; }
      if constexpr (WithGrad) {
        const double scale = (-2.0 * over * ratio * ratio) / low2;
        const double sx = scale * (pi.x - p[j].x), sy = scale * (pi.y - p[j].y), sz = scale * (pi.z - p[j].z);
        gxi += sx; gyi += sy; gzi += sz;
        g[j].x -= sx; g[j].y -= sy; g[j].z -= sz;
      }
    }
    return true;
  };
  if constexpr (UseActive) {
    const size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
    const double* LF_CHEM_RESTRICT aLo2 = act.low2.data();
    const double* LF_CHEM_RESTRICT aHi2 = act.high2.data();
    const int* LF_CHEM_RESTRICT idx = act.idx.data();
    for (int i = 0; i < n; ++i) {
      size_t a = aRow[i];
      const size_t aEnd = aRow[i + 1];
      if (a == aEnd) continue;
      const Vec4d pi = p[i];
      double gxi = 0.0, gyi = 0.0, gzi = 0.0;
      if constexpr (WithGrad) { gxi = g[i].x; gyi = g[i].y; gzi = g[i].z; }
      for (; a + 2 <= aEnd; a += 2) {
        const int j0 = idx[a], j1 = idx[a + 1];
        const float64x2_t sqv = dot3x2Neon(pi, p[j0], p[j1]);
        const uint64x2_t fail = vorrq_u64(vcgtq_f64(sqv, vld1q_f64(aHi2 + a)),
                                          vcltq_f64(sqv, vld1q_f64(aLo2 + a)));
        const uint64_t f0 = vgetq_lane_u64(fail, 0), f1 = vgetq_lane_u64(fail, 1);
        if (!(f0 | f1)) continue;
        if (f0 && !evalOne(pi, j0, aLo2[a], aHi2[a], vgetq_lane_f64(sqv, 0), gxi, gyi, gzi)) return error;
        if (f1 && !evalOne(pi, j1, aLo2[a + 1], aHi2[a + 1], vgetq_lane_f64(sqv, 1), gxi, gyi, gzi)) return error;
      }
      for (; a < aEnd; ++a) {
        const int j = idx[a];
        const double sq = dot3Neon(pi.x - p[j].x, pi.y - p[j].y, pi.z - p[j].z);
        if (!evalOne(pi, j, aLo2[a], aHi2[a], sq, gxi, gyi, gzi)) return error;
      }
      if constexpr (WithGrad) { g[i].x = gxi; g[i].y = gyi; g[i].z = gzi; }
    }
  } else {
    const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
    const double* LF_CHEM_RESTRICT pbLow2 = PB.low2.data();
    const double* LF_CHEM_RESTRICT pbHigh2 = PB.high2.data();
    for (int i = 0; i < n; ++i) {
      const Vec4d pi = p[i];
      double gxi = 0.0, gyi = 0.0, gzi = 0.0;
      if constexpr (WithGrad) { gxi = g[i].x; gyi = g[i].y; gzi = g[i].z; }
      size_t k = pbRow[i];
      int j = i + 1;
      for (; j + 2 <= n; j += 2, k += 2) {
        const float64x2_t sqv = dot3x2Neon(pi, p[j], p[j + 1]);
        const uint64x2_t fail = vorrq_u64(vcgtq_f64(sqv, vld1q_f64(pbHigh2 + k)),
                                          vcltq_f64(sqv, vld1q_f64(pbLow2 + k)));
        const uint64_t f0 = vgetq_lane_u64(fail, 0), f1 = vgetq_lane_u64(fail, 1);
        if (!(f0 | f1)) continue;
        if (f0 && !evalOne(pi, j, pbLow2[k], pbHigh2[k], vgetq_lane_f64(sqv, 0), gxi, gyi, gzi)) return error;
        if (f1 && !evalOne(pi, j + 1, pbLow2[k + 1], pbHigh2[k + 1], vgetq_lane_f64(sqv, 1), gxi, gyi, gzi)) return error;
      }
      for (; j < n; ++j, ++k) {
        const double sq = dot3Neon(pi.x - p[j].x, pi.y - p[j].y, pi.z - p[j].z);
        if (!evalOne(pi, j, pbLow2[k], pbHigh2[k], sq, gxi, gyi, gzi)) return error;
      }
      if constexpr (WithGrad) { g[i].x = gxi; g[i].y = gyi; g[i].z = gzi; }
    }
  }
  return error;
}
#endif

#if LF_CHEM_X86_AVX2
template <bool WithGrad, bool HasLimit>
LF_CHEM_AVX2_INLINE bool accumViolPairVec4Avx2(double squared, __m256d d, int j, double low2, double high2,
                                               bool isOver, double errorLimit, double& error,
                                               __m256d& gi, Vec4d* LF_CHEM_RESTRICT g) noexcept {
  if (isOver) {
    const double over = squared / high2 - 1.0;
    error += over * over;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return false; }
    if constexpr (WithGrad) {
      const double scale = (4.0 * over) / high2;
      const __m256d s = _mm256_mul_pd(_mm256_set1_pd(scale), d);
      gi = _mm256_add_pd(gi, s);
      _mm256_store_pd(&g[j].x, _mm256_sub_pd(_mm256_load_pd(&g[j].x), s));
    }
  } else {
    const double ratio = (2.0 * low2) / (low2 + squared), over = ratio - 1.0;
    error += over * over;
    if constexpr (HasLimit) { if (!(error < errorLimit)) return false; }
    if constexpr (WithGrad) {
      const double scale = (-2.0 * over * ratio * ratio) / low2;
      const __m256d s = _mm256_mul_pd(_mm256_set1_pd(scale), d);
      gi = _mm256_add_pd(gi, s);
      _mm256_store_pd(&g[j].x, _mm256_sub_pd(_mm256_load_pd(&g[j].x), s));
    }
  }
  return true;
}

template <bool WithGrad, bool UseActive, bool HasLimit>
LF_CHEM_AVX2_FN double boundsErrorPairsVec4Avx2(const Vec4d* LF_CHEM_RESTRICT p,
                                                const PackedBounds& PB, const ActiveErrList& act,
                                                double errorLimit, Vec4d* LF_CHEM_RESTRICT g) {
  const int n = PB.n;
  if constexpr (WithGrad) {
    if (n > 0) std::memset(g, 0, (size_t)n * sizeof(Vec4d));
  }
  double error = 0.0;
  if constexpr (UseActive) {
    const size_t* LF_CHEM_RESTRICT aRow = act.rowStart.data();
    const double* LF_CHEM_RESTRICT aLo2 = act.low2.data();
    const double* LF_CHEM_RESTRICT aHi2 = act.high2.data();
    const int* LF_CHEM_RESTRICT idx = act.idx.data();
    for (int i = 0; i < n; ++i) {
      size_t a = aRow[i];
      const size_t aEnd = aRow[i + 1];
      if (a == aEnd) continue;
      const __m256d pi = _mm256_load_pd(&p[i].x);
      __m256d gi = _mm256_setzero_pd();
      if constexpr (WithGrad) gi = _mm256_load_pd(&g[i].x);
      for (; a + 4 <= aEnd; a += 4) {
        const int j0 = idx[a], j1 = idx[a + 1], j2 = idx[a + 2], j3 = idx[a + 3];
        const __m256d d0 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j0].x));
        const __m256d d1 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j1].x));
        const __m256d d2 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j2].x));
        const __m256d d3 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j3].x));
        const __m256d sqv = dot3x4Avx2(d0, d1, d2, d3);
        const int overM = _mm256_movemask_pd(_mm256_cmp_pd(sqv, _mm256_loadu_pd(aHi2 + a), _CMP_GT_OQ));
        const int underM = _mm256_movemask_pd(_mm256_cmp_pd(sqv, _mm256_loadu_pd(aLo2 + a), _CMP_LT_OQ));
        int mask = overM | underM;
        if (mask == 0) continue;
        alignas(32) double sqBuf[4];
        _mm256_store_pd(sqBuf, sqv);
        if (mask & 1) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[0], d0, j0, aLo2[a + 0], aHi2[a + 0], (overM & 1) != 0, errorLimit, error, gi, g)) return error;
        }
        if (mask & 2) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[1], d1, j1, aLo2[a + 1], aHi2[a + 1], (overM & 2) != 0, errorLimit, error, gi, g)) return error;
        }
        if (mask & 4) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[2], d2, j2, aLo2[a + 2], aHi2[a + 2], (overM & 4) != 0, errorLimit, error, gi, g)) return error;
        }
        if (mask & 8) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[3], d3, j3, aLo2[a + 3], aHi2[a + 3], (overM & 8) != 0, errorLimit, error, gi, g)) return error;
        }
      }
      for (; a < aEnd; ++a) {
        const int j = idx[a];
        const __m256d d = _mm256_sub_pd(pi, _mm256_load_pd(&p[j].x));
        const double sq = dot3Avx2(d);
        if (sq > aHi2[a]) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sq, d, j, aLo2[a], aHi2[a], true, errorLimit, error, gi, g)) return error;
        } else if (sq < aLo2[a]) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sq, d, j, aLo2[a], aHi2[a], false, errorLimit, error, gi, g)) return error;
        }
      }
      if constexpr (WithGrad) _mm256_store_pd(&g[i].x, gi);
    }
  } else {
    const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
    const double* LF_CHEM_RESTRICT pbLow2 = PB.low2.data();
    const double* LF_CHEM_RESTRICT pbHigh2 = PB.high2.data();
    for (int i = 0; i < n; ++i) {
      const __m256d pi = _mm256_load_pd(&p[i].x);
      __m256d gi = _mm256_setzero_pd();
      if constexpr (WithGrad) gi = _mm256_load_pd(&g[i].x);
      size_t k = pbRow[i];
      int j = i + 1;
      for (; j + 4 <= n; j += 4, k += 4) {
        const __m256d d0 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 0].x));
        const __m256d d1 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 1].x));
        const __m256d d2 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 2].x));
        const __m256d d3 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 3].x));
        const __m256d sqv = dot3x4Avx2(d0, d1, d2, d3);
        const int overM = _mm256_movemask_pd(_mm256_cmp_pd(sqv, _mm256_loadu_pd(pbHigh2 + k), _CMP_GT_OQ));
        const int underM = _mm256_movemask_pd(_mm256_cmp_pd(sqv, _mm256_loadu_pd(pbLow2 + k), _CMP_LT_OQ));
        int mask = overM | underM;
        if (mask == 0) continue;
        alignas(32) double sqBuf[4];
        _mm256_store_pd(sqBuf, sqv);
        if (mask & 1) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[0], d0, j + 0, pbLow2[k + 0], pbHigh2[k + 0], (overM & 1) != 0, errorLimit, error, gi, g)) return error;
        }
        if (mask & 2) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[1], d1, j + 1, pbLow2[k + 1], pbHigh2[k + 1], (overM & 2) != 0, errorLimit, error, gi, g)) return error;
        }
        if (mask & 4) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[2], d2, j + 2, pbLow2[k + 2], pbHigh2[k + 2], (overM & 4) != 0, errorLimit, error, gi, g)) return error;
        }
        if (mask & 8) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sqBuf[3], d3, j + 3, pbLow2[k + 3], pbHigh2[k + 3], (overM & 8) != 0, errorLimit, error, gi, g)) return error;
        }
      }
      for (; j < n; ++j, ++k) {
        const __m256d d = _mm256_sub_pd(pi, _mm256_load_pd(&p[j].x));
        const double sq = dot3Avx2(d);
        if (sq > pbHigh2[k]) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sq, d, j, pbLow2[k], pbHigh2[k], true, errorLimit, error, gi, g)) return error;
        } else if (sq < pbLow2[k]) {
          if (!accumViolPairVec4Avx2<WithGrad, HasLimit>(sq, d, j, pbLow2[k], pbHigh2[k], false, errorLimit, error, gi, g)) return error;
        }
      }
      if constexpr (WithGrad) _mm256_store_pd(&g[i].x, gi);
    }
  }
  return error;
}

LF_CHEM_AVX2_FN double trialStepVec4Avx2(const Vec4d* LF_CHEM_RESTRICT p, const Vec4d* LF_CHEM_RESTRICT g,
                                         const Vec4d* LF_CHEM_RESTRICT p0, Vec4d* LF_CHEM_RESTRICT t,
                                         int n, double factor, bool trackDisp) {
  const __m256d vf = _mm256_set1_pd(factor);
  double maxDisp2 = 0.0;
  if (trackDisp) {
    __m256d vmax = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
      const __m256d n0 = _mm256_sub_pd(_mm256_load_pd(&p[i + 0].x), _mm256_mul_pd(vf, _mm256_load_pd(&g[i + 0].x)));
      const __m256d n1 = _mm256_sub_pd(_mm256_load_pd(&p[i + 1].x), _mm256_mul_pd(vf, _mm256_load_pd(&g[i + 1].x)));
      const __m256d n2 = _mm256_sub_pd(_mm256_load_pd(&p[i + 2].x), _mm256_mul_pd(vf, _mm256_load_pd(&g[i + 2].x)));
      const __m256d n3 = _mm256_sub_pd(_mm256_load_pd(&p[i + 3].x), _mm256_mul_pd(vf, _mm256_load_pd(&g[i + 3].x)));
      _mm256_store_pd(&t[i + 0].x, n0);
      _mm256_store_pd(&t[i + 1].x, n1);
      _mm256_store_pd(&t[i + 2].x, n2);
      _mm256_store_pd(&t[i + 3].x, n3);
      const __m256d d2v = dot3x4Avx2(_mm256_sub_pd(n0, _mm256_load_pd(&p0[i + 0].x)),
                                     _mm256_sub_pd(n1, _mm256_load_pd(&p0[i + 1].x)),
                                     _mm256_sub_pd(n2, _mm256_load_pd(&p0[i + 2].x)),
                                     _mm256_sub_pd(n3, _mm256_load_pd(&p0[i + 3].x)));
      vmax = _mm256_max_pd(d2v, vmax);
    }
    alignas(32) double mv[4];
    _mm256_store_pd(mv, vmax);
    maxDisp2 = mv[0];
    if (mv[1] > maxDisp2) maxDisp2 = mv[1];
    if (mv[2] > maxDisp2) maxDisp2 = mv[2];
    if (mv[3] > maxDisp2) maxDisp2 = mv[3];
    for (; i < n; ++i) {
      const __m256d nv = _mm256_sub_pd(_mm256_load_pd(&p[i].x), _mm256_mul_pd(vf, _mm256_load_pd(&g[i].x)));
      _mm256_store_pd(&t[i].x, nv);
      const double d2 = dot3Avx2(_mm256_sub_pd(nv, _mm256_load_pd(&p0[i].x)));
      if (d2 > maxDisp2) maxDisp2 = d2;
    }
  } else {
    for (int i = 0; i < n; ++i)
      _mm256_store_pd(&t[i].x, _mm256_sub_pd(_mm256_load_pd(&p[i].x), _mm256_mul_pd(vf, _mm256_load_pd(&g[i].x))));
  }
  return maxDisp2;
}

LF_CHEM_AVX2_FN bool rebuildErrActVec4Avx2(const Vec4d* LF_CHEM_RESTRICT p, const PackedBounds& PB,
                                           double twoSkin, size_t totalPairs,
                                           std::vector<Vec4d>& p0Out, ActiveErrList& errAct) {
  const int n = PB.n;
  std::copy(p, p + n, p0Out.data());
  const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
  const double* LF_CHEM_RESTRICT pbLow = PB.low.data();
  const double* LF_CHEM_RESTRICT pbHigh = PB.high.data();
  const double* LF_CHEM_RESTRICT pbLow2 = PB.low2.data();
  const double* LF_CHEM_RESTRICT pbHigh2 = PB.high2.data();
  double* LF_CHEM_RESTRICT aLo2 = errAct.low2.data();
  double* LF_CHEM_RESTRICT aHi2 = errAct.high2.data();
  int* LF_CHEM_RESTRICT aIdx = errAct.idx.data();
  size_t* LF_CHEM_RESTRICT aRow = errAct.rowStart.data();
  size_t cnt = 0;
  const __m256d vTwoSkin = _mm256_set1_pd(twoSkin);
  const __m256d vEps = _mm256_set1_pd(1e-6);
  const __m256d vOne = _mm256_set1_pd(1.0);
  const __m256d vZero = _mm256_setzero_pd();
  for (int i = 0; i < n; ++i) {
    aRow[i] = cnt;
    const __m256d pi = _mm256_load_pd(&p[i].x);
    size_t k = pbRow[i];
    int j = i + 1;
    for (; j + 4 <= n; j += 4, k += 4) {
      const __m256d lo = _mm256_loadu_pd(pbLow + k);
      const __m256d hi = _mm256_loadu_pd(pbHigh + k);
      const __m256d fin = _mm256_and_pd(_mm256_cmp_pd(_mm256_sub_pd(lo, lo), vZero, _CMP_EQ_OQ),
                                        _mm256_cmp_pd(_mm256_sub_pd(hi, hi), vZero, _CMP_EQ_OQ));
      const __m256d margin = _mm256_add_pd(vTwoSkin, _mm256_mul_pd(vEps, _mm256_add_pd(vOne, hi)));
      const __m256d loCut = _mm256_add_pd(lo, margin);
      const __m256d hiCut = _mm256_sub_pd(hi, margin);
      const __m256d valid = _mm256_and_pd(fin, _mm256_cmp_pd(hiCut, loCut, _CMP_GT_OQ));
      int keepMask = 0xF;
      if (_mm256_movemask_pd(valid) != 0) {
        const __m256d d0 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 0].x));
        const __m256d d1 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 1].x));
        const __m256d d2 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 2].x));
        const __m256d d3 = _mm256_sub_pd(pi, _mm256_load_pd(&p[j + 3].x));
        const __m256d d2v = dot3x4Avx2(d0, d1, d2, d3);
        const __m256d skip = _mm256_and_pd(valid,
            _mm256_and_pd(_mm256_cmp_pd(d2v, _mm256_mul_pd(loCut, loCut), _CMP_GT_OQ),
                          _mm256_cmp_pd(d2v, _mm256_mul_pd(hiCut, hiCut), _CMP_LT_OQ)));
        keepMask = _mm256_movemask_pd(skip) ^ 0xF;
      }
      while (keepMask) {
        const int lane = __builtin_ctz(keepMask);
        keepMask &= keepMask - 1;
        const size_t kl = k + (size_t)lane;
        aLo2[cnt] = pbLow2[kl];
        aHi2[cnt] = pbHigh2[kl];
        aIdx[cnt] = j + lane;
        ++cnt;
      }
    }
    for (; j < n; ++j, ++k) {
      const double lo = pbLow[k], hi = pbHigh[k];
      if (std::isfinite(lo) && std::isfinite(hi)) {
        const double margin = twoSkin + 1e-6 * (1.0 + hi);
        const double loCut = lo + margin, hiCut = hi - margin;
        if (hiCut > loCut) {
          const double d2 = dot3Avx2(_mm256_sub_pd(pi, _mm256_load_pd(&p[j].x)));
          if ((d2 > loCut * loCut) & (d2 < hiCut * hiCut)) continue;
        }
      }
      aLo2[cnt] = pbLow2[k];
      aHi2[cnt] = pbHigh2[k];
      aIdx[cnt] = j;
      ++cnt;
    }
  }
  aRow[n] = cnt;
  errAct.count = cnt;
  return cnt <= (totalPairs * 7) / 8;
}
#endif

inline Refined refineCoordinatesWith(const std::vector<double>& coordinates, const PackedBounds& PB,
                                     const PreparedRestraints& PR, RefineWorkspace& ws,
                                     const std::atomic<int>* cancelAt = nullptr, int attemptIdx = 0) {
  const int n = PB.n, maxSteps = 400;
  ws.p.resize(n);
  for (int i = 0; i < n; ++i)
    ws.p[i] = {coordinates[(size_t)i * 3], coordinates[(size_t)i * 3 + 1], coordinates[(size_t)i * 3 + 2], 0.0};
#if LF_CHEM_X86_AVX2
  const bool useAvx2 = chemHasAvx2();
  const double projWorst = useAvx2
      ? projectOntoBoundsVec4Avx2(ws.p.data(), PB, 1000, ws, cancelAt, attemptIdx)
      : projectOntoBoundsVec4Base(ws.p.data(), PB, 1000, ws, cancelAt, attemptIdx);
#else
  const double projWorst = projectOntoBoundsVec4Base(ws.p.data(), PB, 1000, ws, cancelAt, attemptIdx);
#endif
  if (projWorst < 0.0) return {};

  ws.t.resize(n);
  ws.g.resize(n);
  ws.tg.resize(n);

  const double errSkin = 0.15;
  const double errSkin2 = (errSkin * 0.999999) * (errSkin * 0.999999);
  const size_t totalPairs = PB.low.size();
  ws.p0.resize(n);
  auto& errAct = ws.errAct;
  errAct.rowStart.resize((size_t)n + 1);
  errAct.ensureCapacity(totalPairs);
  bool hasErrAct = false;

  auto rebuildErrAct = [&]() {
    if (n <= 12) { hasErrAct = false; return; }
    const double twoSkin = 2.0 * errSkin;
#if LF_CHEM_X86_AVX2
    if (useAvx2) {
      hasErrAct = rebuildErrActVec4Avx2(ws.p.data(), PB, twoSkin, totalPairs, ws.p0, errAct);
      return;
    }
#endif
    const Vec4d* LF_CHEM_RESTRICT p = ws.p.data();
    std::copy(p, p + n, ws.p0.data());
    const size_t* LF_CHEM_RESTRICT pbRow = PB.rowStart.data();
    const double* LF_CHEM_RESTRICT pbLow = PB.low.data();
    const double* LF_CHEM_RESTRICT pbHigh = PB.high.data();
    const double* LF_CHEM_RESTRICT pbLow2 = PB.low2.data();
    const double* LF_CHEM_RESTRICT pbHigh2 = PB.high2.data();
    double* LF_CHEM_RESTRICT aLo2 = errAct.low2.data();
    double* LF_CHEM_RESTRICT aHi2 = errAct.high2.data();
    int* LF_CHEM_RESTRICT aIdx = errAct.idx.data();
    size_t* LF_CHEM_RESTRICT aRow = errAct.rowStart.data();
    size_t cnt = 0;
    for (int i = 0; i < n; ++i) {
      aRow[i] = cnt;
      const double xi = p[i].x, yi = p[i].y, zi = p[i].z;
      size_t k = pbRow[i];
      for (int j = i + 1; j < n; ++j, ++k) {
        const double lo = pbLow[k], hi = pbHigh[k];
        if (std::isfinite(lo) && std::isfinite(hi)) {
          const double margin = twoSkin + 1e-6 * (1.0 + hi);
          const double loCut = lo + margin, hiCut = hi - margin;
          if (hiCut > loCut) {
            const double dx = xi - p[j].x, dy = yi - p[j].y, dz = zi - p[j].z;
            const double d2 = (dx * dx + dy * dy) + dz * dz;
            if ((d2 > loCut * loCut) & (d2 < hiCut * hiCut)) continue;
          }
        }
        aLo2[cnt] = pbLow2[k];
        aHi2[cnt] = pbHigh2[k];
        aIdx[cnt] = j;
        ++cnt;
      }
    }
    aRow[n] = cnt;
    errAct.count = cnt;
    hasErrAct = cnt <= (totalPairs * 7) / 8;
  };

  auto evalBounds = [&](auto tagWG, auto tagUA, auto tagHL, const Vec4d* p, double lim, Vec4d* g) {
    constexpr bool WG = decltype(tagWG)::value;
    constexpr bool UA = decltype(tagUA)::value;
    constexpr bool HL = decltype(tagHL)::value;
    double err;
#if LF_CHEM_X86_AVX2
    if (useAvx2) {
      err = boundsErrorPairsVec4Avx2<WG, UA, HL>(p, PB, errAct, lim, g);
      if constexpr (HL) { if (!(err < lim)) return err; }
      err = boundsErrorPlanarVec4Avx2<WG, HL>(p, *PR.planar, lim, err, g);
      if constexpr (HL) { if (!(err < lim)) return err; }
      return boundsErrorNonPlanarRestraintsVec4<WG, HL>(p, PR, lim, err, g);
    }
#endif
#if LF_CHEM_ARM_NEON
    err = boundsErrorPairsVec4Neon<WG, UA, HL>(p, PB, errAct, lim, g);
#else
    err = boundsErrorPairsVec4Base<WG, UA, HL>(p, PB, errAct, lim, g);
#endif
    if constexpr (HL) { if (!(err < lim)) return err; }
    return boundsErrorRestraintsVec4<WG, HL>(p, PR, lim, err, g);
  };

  rebuildErrAct();
  double step = 0.05;
  double error = hasErrAct
      ? evalBounds(std::true_type{}, std::true_type{}, std::false_type{}, ws.p.data(), INFINITY, ws.g.data())
      : evalBounds(std::true_type{}, std::false_type{}, std::false_type{}, ws.p.data(), INFINITY, ws.g.data());
  int taken = 0, restarts = 0;
  double cachedSize = -1.0;
  for (; taken < maxSteps; ++taken) {
    if ((taken & 7) == 0 && cancelAt && attemptIdx >= cancelAt->load(std::memory_order_relaxed)) return {};
    double size = cachedSize;
    if (size < 0.0) {
#if LF_CHEM_X86_AVX2
      size = useAvx2 ? hypotVec4Avx2(ws.g.data(), n) : hypotVec4Base(ws.g.data(), n);
#elif LF_CHEM_ARM_NEON
      size = hypotVec4Neon(ws.g.data(), n);
#else
      size = hypotVec4Base(ws.g.data(), n);
#endif
    }
    if (size < 1e-9) break;
    bool improved = false, haveGrad = false, usedAct = false;
    for (int attempt = 0; attempt < 20; ++attempt) {
      const double factor = step / size;
      double maxDisp2 = 0.0;
#if LF_CHEM_X86_AVX2
      if (useAvx2) {
        maxDisp2 = trialStepVec4Avx2(ws.p.data(), ws.g.data(), ws.p0.data(), ws.t.data(), n, factor, hasErrAct);
      } else
#endif
      {
        const Vec4d* LF_CHEM_RESTRICT p = ws.p.data();
        const Vec4d* LF_CHEM_RESTRICT g = ws.g.data();
        Vec4d* LF_CHEM_RESTRICT t = ws.t.data();
        if (hasErrAct) {
          const Vec4d* LF_CHEM_RESTRICT r0 = ws.p0.data();
          for (int i = 0; i < n; ++i) {
            const double nx = p[i].x - factor * g[i].x;
            const double ny = p[i].y - factor * g[i].y;
            const double nz = p[i].z - factor * g[i].z;
            t[i] = {nx, ny, nz, 0.0};
            const double dx = nx - r0[i].x, dy = ny - r0[i].y, dz = nz - r0[i].z;
            const double d2 = (dx * dx + dy * dy) + dz * dz;
            if (d2 > maxDisp2) maxDisp2 = d2;
          }
        } else {
          for (int i = 0; i < n; ++i) {
            t[i] = {p[i].x - factor * g[i].x, p[i].y - factor * g[i].y, p[i].z - factor * g[i].z, 0.0};
          }
        }
      }
      const bool useAct = hasErrAct && (maxDisp2 < errSkin2);
      double next;
      if (attempt <= 1) {
        next = useAct
            ? evalBounds(std::true_type{}, std::true_type{}, std::true_type{}, ws.t.data(), error, ws.tg.data())
            : evalBounds(std::true_type{}, std::false_type{}, std::true_type{}, ws.t.data(), error, ws.tg.data());
        if (next < error) {
          ws.p.swap(ws.t);
          ws.g.swap(ws.tg);
          error = next; step *= 1.3; improved = true; haveGrad = true; usedAct = useAct;
          break;
        }
      } else {
        next = useAct
            ? evalBounds(std::false_type{}, std::true_type{}, std::true_type{}, ws.t.data(), error, nullptr)
            : evalBounds(std::false_type{}, std::false_type{}, std::true_type{}, ws.t.data(), error, nullptr);
        if (next < error) {
          ws.p.swap(ws.t);
          error = next; step *= 1.3; improved = true; haveGrad = false; usedAct = useAct;
          break;
        }
      }
      step *= 0.4;
    }
    if (!improved) {
      if (restarts >= 4) break;
      ++restarts;
      step = 0.05;
      cachedSize = size;
      continue;
    }
    cachedSize = -1.0;
    if (hasErrAct && !usedAct) rebuildErrAct();
    if (!haveGrad) {
      if (hasErrAct) {
        evalBounds(std::true_type{}, std::true_type{}, std::false_type{}, ws.p.data(), INFINITY, ws.g.data());
      } else {
        evalBounds(std::true_type{}, std::false_type{}, std::false_type{}, ws.p.data(), INFINITY, ws.g.data());
      }
    }
    if (error < 1e-8) break;
  }
  std::vector<double> out(3 * (size_t)n);
  for (int i = 0; i < n; ++i) {
    out[(size_t)i * 3] = ws.p[i].x;
    out[(size_t)i * 3 + 1] = ws.p[i].y;
    out[(size_t)i * 3 + 2] = ws.p[i].z;
  }
  return {std::move(out), error, taken};
}

}  // namespace detail

#undef LF_CHEM_ALWAYS_INLINE
#undef LF_CHEM_RESTRICT
#undef LF_CHEM_UNLIKELY
#if LF_CHEM_X86_AVX2
#undef LF_CHEM_AVX2_FN
#undef LF_CHEM_AVX2_INLINE
#endif

inline std::vector<double> embedBounds(const Bounds& B, double seed) {
  detail::EmbedWorkspace ws;
  std::vector<double> coordinates;
  detail::embedBoundsWith(B, seed, ws, coordinates);
  return coordinates;
}

inline void checkCoordsAndRestraints(const char* fn, const std::vector<double>& p, const Bounds& B,
                                     const Restraints* R, const std::vector<double>* gradient) {
  checkBoundsMatrix(fn, B);
  const size_t n = (size_t)B.n;
  if (n > std::numeric_limits<size_t>::max() / 3)
    throw std::runtime_error(std::string(fn) + ": coordinate buffer size overflow");
  const size_t coords = n * 3;
  if (p.size() < coords)
    throw std::runtime_error(std::string(fn) + ": coordinates shorter than n * 3");
  if (gradient && gradient->size() < coords)
    throw std::runtime_error(std::string(fn) + ": gradient shorter than n * 3");
  if (R) {
    for (const auto& q : R->planar)
      for (int k = 0; k < 4; ++k)
        if (q[k] < 0 || q[k] >= B.n)
          throw std::runtime_error(std::string(fn) + ": planar restraint atom index out of range");
    for (const auto& t : B.torsions)
      for (int k = 0; k < 4; ++k)
        if (t[k] < 0 || t[k] >= B.n)
          throw std::runtime_error(std::string(fn) + ": torsion atom index out of range");
    for (const auto& t : R->linear)
      for (int k = 0; k < 3; ++k)
        if (t[k] < 0 || t[k] >= B.n)
          throw std::runtime_error(std::string(fn) + ": linear restraint atom index out of range");
    for (const auto& c : R->chiral)
      for (int k = 0; k < 4; ++k)
        if (c.neighbours[k] < 0 || c.neighbours[k] >= B.n)
          throw std::runtime_error(std::string(fn) + ": chiral restraint atom index out of range");
  }
}

inline double projectOntoBounds(std::vector<double>& p, const Bounds& B, int rounds) {
  checkCoordsAndRestraints("projectOntoBounds", p, B, nullptr, nullptr);
  const int n = B.n;
  detail::PackedBounds PB(B);
  detail::RefineWorkspace ws;
  ws.p.resize(n);
  for (int i = 0; i < n; ++i)
    ws.p[i] = {p[(size_t)i * 3], p[(size_t)i * 3 + 1], p[(size_t)i * 3 + 2], 0.0};
#if LF_CHEM_X86_AVX2
  double worst = detail::chemHasAvx2()
      ? detail::projectOntoBoundsVec4Avx2(ws.p.data(), PB, rounds, ws)
      : detail::projectOntoBoundsVec4Base(ws.p.data(), PB, rounds, ws);
#else
  double worst = detail::projectOntoBoundsVec4Base(ws.p.data(), PB, rounds, ws);
#endif
  for (int i = 0; i < n; ++i) {
    p[(size_t)i * 3] = ws.p[i].x;
    p[(size_t)i * 3 + 1] = ws.p[i].y;
    p[(size_t)i * 3 + 2] = ws.p[i].z;
  }
  return worst;
}

inline double signedVolume(const std::vector<double>& p, int a, int b, int c, int d) {
  double ax = p[a * 3] - p[d * 3], ay = p[a * 3 + 1] - p[d * 3 + 1], az = p[a * 3 + 2] - p[d * 3 + 2];
  double bx = p[b * 3] - p[d * 3], by = p[b * 3 + 1] - p[d * 3 + 1], bz = p[b * 3 + 2] - p[d * 3 + 2];
  double cx = p[c * 3] - p[d * 3], cy = p[c * 3 + 1] - p[d * 3 + 1], cz = p[c * 3 + 2] - p[d * 3 + 2];
  return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
}
inline void addVolumeGradient(const std::vector<double>& p, int a, int b, int c, int d, double push, std::vector<double>& gradient) {
  double u[3], v[3], w[3];
  for (int k = 0; k < 3; ++k) { u[k] = p[a * 3 + k] - p[d * 3 + k]; v[k] = p[b * 3 + k] - p[d * 3 + k]; w[k] = p[c * 3 + k] - p[d * 3 + k]; }
  double da[3], db[3], dc[3];
  cross3(v, w, da); cross3(w, u, db); cross3(u, v, dc);
  for (int k = 0; k < 3; ++k) {
    gradient[a * 3 + k] += push * da[k];
    gradient[b * 3 + k] += push * db[k];
    gradient[c * 3 + k] += push * dc[k];
    gradient[d * 3 + k] -= push * (da[k] + db[k] + dc[k]);
  }
}

inline double boundsError(const std::vector<double>& p, const Bounds& B, const Restraints& R, std::vector<double>* gradient) {
  checkCoordsAndRestraints("boundsError", p, B, &R, gradient);
  const double PLANARITY_WEIGHT = 0.05, LINEARITY_WEIGHT = 0.5;   // (stiffer planes stall the descent)
  int n = B.n;
  if (gradient) std::fill(gradient->begin(), gradient->end(), 0.0);
  double error = 0;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      double dx = p[i * 3] - p[j * 3], dy = p[i * 3 + 1] - p[j * 3 + 1], dz = p[i * 3 + 2] - p[j * 3 + 2];
      double squared = dx * dx + dy * dy + dz * dz;
      double high = B.upper[(size_t)i * n + j], low = B.lower[(size_t)i * n + j];
      double scale = 0;
      if (squared > high * high) {
        double over = squared / (high * high) - 1;
        error += over * over;
        scale = (4 * over) / (high * high);
      } else if (squared < low * low) {
        double ratio = (2 * low * low) / (low * low + squared), over = ratio - 1;
        error += over * over;
        scale = (-2 * over * ratio * ratio) / (low * low);
      }
      if (gradient && scale != 0) {
        auto& gr = *gradient;
        gr[i * 3] += scale * dx; gr[i * 3 + 1] += scale * dy; gr[i * 3 + 2] += scale * dz;
        gr[j * 3] -= scale * dx; gr[j * 3 + 1] -= scale * dy; gr[j * 3 + 2] -= scale * dz;
      }
    }
  for (auto& q : R.planar) {
    double volume = signedVolume(p, q[0], q[1], q[2], q[3]);
    error += volume * volume * PLANARITY_WEIGHT;
    if (gradient) addVolumeGradient(p, q[0], q[1], q[2], q[3], 2 * volume * PLANARITY_WEIGHT, *gradient);
  }
  for (auto [a, b, c, d, same] : B.torsions) {     // (1 - cos(the torsion's distance from the written isomer)) / 2
    double u[3], v[3], w[3], x[3], y[3], dx[3], dy[3], du[3], dw[3], dvx[3], dvy[3];
    for (int k = 0; k < 3; ++k) { u[k] = p[a * 3 + k] - p[b * 3 + k]; v[k] = p[c * 3 + k] - p[b * 3 + k]; w[k] = p[d * 3 + k] - p[c * 3 + k]; }
    cross3(u, v, x); cross3(w, v, y);
    auto dot = [](const double* s, const double* t) { return s[0] * t[0] + s[1] * t[1] + s[2] * t[2]; };
    double xx = dot(x, x) + 1e-6, yy = dot(y, y) + 1e-6, xy = dot(x, y), scale = -0.5 * same / std::sqrt(xx * yy);
    error += 0.5 + scale * xy;
    if (!gradient) continue;
    for (int k = 0; k < 3; ++k) { dx[k] = scale * (y[k] - x[k] * xy / xx); dy[k] = scale * (x[k] - y[k] * xy / yy); }
    cross3(v, dx, du); cross3(dx, u, dvx); cross3(v, dy, dw); cross3(dy, w, dvy);
    auto& gr = *gradient;
    for (int k = 0; k < 3; ++k) {
      gr[a * 3 + k] += du[k]; gr[b * 3 + k] -= du[k] + dvx[k] + dvy[k];
      gr[d * 3 + k] += dw[k]; gr[c * 3 + k] += dvx[k] + dvy[k] - dw[k];
    }
  }
  for (auto& t : R.linear) {
    int a = t[0], centre = t[1], b = t[2];
    double u[3], v[3], w[3];
    for (int k = 0; k < 3; ++k) { u[k] = p[a * 3 + k] - p[centre * 3 + k]; v[k] = p[b * 3 + k] - p[centre * 3 + k]; }
    cross3(u, v, w);
    error += (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) * LINEARITY_WEIGHT;
    if (gradient) {
      double du[3], dv[3];
      cross3(v, w, du); cross3(w, u, dv);
      for (int k = 0; k < 3; ++k) {
        double pushU = 2 * LINEARITY_WEIGHT * du[k], pushV = 2 * LINEARITY_WEIGHT * dv[k];
        (*gradient)[a * 3 + k] += pushU;
        (*gradient)[b * 3 + k] += pushV;
        (*gradient)[centre * 3 + k] -= pushU + pushV;
      }
    }
  }
  for (auto& c : R.chiral) {
    double volume = signedVolume(p, c.neighbours[0], c.neighbours[1], c.neighbours[2], c.neighbours[3]);
    // a tetrahedral centre spans about 2.5 A^3 with three of its neighbours, and its four neighbours about 10
    double wanted = c.sign, target = std::count(c.neighbours, c.neighbours + 4, c.atom) ? 2 : 8, weight = 1 / (target * target);
    if (volume * wanted >= target) continue;
    double shortBy = target - volume * wanted;
    error += shortBy * shortBy * weight;
    if (gradient) addVolumeGradient(p, c.neighbours[0], c.neighbours[1], c.neighbours[2], c.neighbours[3], -2 * weight * shortBy * wanted, *gradient);
  }
  return error;
}

inline Refined refineCoordinates(const std::vector<double>& coordinates, const Bounds& B, const Restraints& R) {
  checkCoordsAndRestraints("refineCoordinates", coordinates, B, &R, nullptr);
  detail::PackedBounds PB(B);
  detail::PreparedRestraints PR(R, B.torsions);
  detail::RefineWorkspace ws;
  return detail::refineCoordinatesWith(coordinates, PB, PR, ws);
}

// ---------------------------------------------------------------- component.js
inline uint32_t hashOf(const std::string& text) {      // FNV-1a over the UTF-16 code units (ASCII here)
  uint32_t hash = 0x811c9dc5u;
  for (unsigned char c : text) { hash ^= c; hash *= 0x01000193u; }
  return hash ? hash : 1;
}

}  // namespace lf::chem
#include "canon_rank.h"
namespace lf::chem {

// Shared batch builder for 1+ SMILES ligands: prepares unique graphs in first-appearance order (exact error precedence),
// then schedules all U * 16 conformer attempts immediately in one flat worker wave with per-ligand earlyStop.
LF_PART_FN(7) std::vector<Component> smilesComponentsBatch(const std::vector<std::pair<std::string, std::string>>& items)
#if LF_PART_HAS(7)
{
  const size_t K = items.size();
  std::vector<Component> out;
  out.reserve(K);
  if (K == 0) return out;
  struct Prep {
    Graph g;
    std::vector<int> orders;
    Bounds bounds;
    Restraints R;
    double seed = 0.0;
    std::unique_ptr<detail::PackedBounds> PB;
    std::unique_ptr<detail::PreparedRestraints> PR;
  };
  std::unordered_map<std::string_view, size_t> seen;
  seen.reserve(K);
  std::vector<size_t> itemToUnique(K);
  std::vector<size_t> uniqueFirstItem;
  std::vector<size_t> uniqueLastItem;
  uniqueFirstItem.reserve(K);
  uniqueLastItem.reserve(K);
  std::vector<Prep> preps;
  preps.reserve(K);
  size_t maxAtoms = 0;
  for (size_t k = 0; k < K; ++k) {
    auto [it, inserted] = seen.emplace(items[k].first, preps.size());
    if (!inserted) {
      const size_t u = it->second;
      itemToUnique[k] = u;
      uniqueLastItem[u] = k;
      continue;
    }
    const size_t u = preps.size();
    itemToUnique[k] = u;
    uniqueFirstItem.push_back(k);
    uniqueLastItem.push_back(k);
    preps.emplace_back();
    Prep& p = preps.back();
    p.g = parseSmiles(items[k].first);
    // the geometry follows the perceived aromaticity, not the letter case: a Kekule SMILES (PubChem's) is the same molecule
    p.orders = rdkitBondOrders(p.g);
    for (size_t b = 0; b < p.g.bonds.size(); ++b)
      if (p.orders[b] == 4) p.g.bonds[b].aromatic = p.g.atoms[p.g.bonds[b].from].aromatic = p.g.atoms[p.g.bonds[b].to].aromatic = true;
    p.bounds = distanceBounds(p.g);
    int contradictions = smoothBounds(p.bounds);
    if (contradictions > 0)
      throw std::runtime_error(items[k].second + ": " + std::to_string(contradictions) + " distance bound" + (contradictions == 1 ? "" : "s")
                               + " contradict themselves after smoothing; this molecule's geometry rules disagree");
    p.R.chiral = chiralCentres(p.g);
    p.R.planar = planarQuadruples(p.g, p.bounds.rings);
    p.R.linear = linearTriples(p.g, p.bounds.sigma, p.bounds.pi);
    p.seed = hashOf(items[k].first);
    p.PB = std::make_unique<detail::PackedBounds>(p.bounds);
    p.PR = std::make_unique<detail::PreparedRestraints>(p.R, p.bounds.torsions);
    if (p.g.atoms.size() > maxAtoms) maxAtoms = p.g.atoms.size();
  }
  const size_t U = preps.size();
  const int attempts = 16;
  const size_t totalTasks = U * (size_t)attempts;
  std::vector<Refined> results(totalTasks);
  std::vector<uint8_t> done(totalTasks, 0);
  struct alignas(64) AlignedAtomicInt { std::atomic<int> v; };
  auto earlyStop = std::make_unique<AlignedAtomicInt[]>(U);
  for (size_t u = 0; u < U; ++u) earlyStop[u].v.store(attempts, std::memory_order_relaxed);
  std::atomic<size_t> nextTask{0};

  const size_t maxThreads = lf::detail::maxParallelThreads();
  const size_t nWorkers = maxAtoms >= 12 ? std::min<size_t>(maxThreads, totalTasks) : 1;

  std::vector<size_t> order(U);
  for (size_t u = 0; u < U; ++u) order[u] = u;
  if (U > 1) {
    // Schedule larger molecules first (LPT) to avoid tail load imbalance across worker threads.
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return preps[a].g.atoms.size() > preps[b].g.atoms.size();
    });
  }

  std::mutex errMu;
  std::exception_ptr err;
  auto worker = [&](detail::EmbedWorkspace& ews, detail::RefineWorkspace& rws, std::vector<double>& st) {
    try {
      for (;;) {
        const size_t t = nextTask.fetch_add(1, std::memory_order_relaxed);
        if (t >= totalTasks) break;
        const int a = (int)(t / U);
        const size_t u = order[t % U];
        if (a >= earlyStop[u].v.load(std::memory_order_acquire)) continue;
        const Prep& p = preps[u];
        const std::atomic<int>* stopPtr = &earlyStop[u].v;
        if (!detail::embedBoundsWith(p.bounds, p.seed + a * 7919.0, ews, st, stopPtr, a)) continue;
        Refined one = detail::refineCoordinatesWith(st, *p.PB, *p.PR, rws, stopPtr, a);
        if (one.coordinates.empty() && p.bounds.n > 0) continue;
        const bool converged = one.error < 1e-3;
        results[u * (size_t)attempts + (size_t)a] = std::move(one);
        done[u * (size_t)attempts + (size_t)a] = 1;
        if (converged) {
          int prev = earlyStop[u].v.load(std::memory_order_relaxed);
          while (a < prev && !earlyStop[u].v.compare_exchange_weak(prev, a, std::memory_order_release, std::memory_order_relaxed)) {}
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(errMu);
      if (!err) err = std::current_exception();
    }
  };
  if (nWorkers <= 1) {
    detail::EmbedWorkspace ews;
    detail::RefineWorkspace rws;
    std::vector<double> st;
    worker(ews, rws, st);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nWorkers - 1);
    struct JoinGuard {
      std::vector<std::thread>& p;
      ~JoinGuard() { for (auto& th : p) if (th.joinable()) th.join(); }
    } guard{pool};
    for (size_t w = 1; w < nWorkers; ++w) {
      pool.emplace_back([&]() {
        detail::EmbedWorkspace wEmb;
        detail::RefineWorkspace wRef;
        std::vector<double> wStart;
        worker(wEmb, wRef, wStart);
      });
    }
    detail::EmbedWorkspace ews;
    detail::RefineWorkspace rws;
    std::vector<double> st;
    worker(ews, rws, st);
    for (auto& th : pool) if (th.joinable()) th.join();
  }
  if (err) std::rethrow_exception(err);

  const auto& symbols = elementSymbols();
  static const std::string unknownSymbol = "X";
  std::vector<Component> uniqueComps;
  uniqueComps.reserve(U);
  for (size_t u = 0; u < U; ++u) {
    const Prep& p = preps[u];
    const size_t firstK = uniqueFirstItem[u];
    const size_t base = u * (size_t)attempts;
    Refined best = std::move(results[base]);
    if (!(best.error < 1e-3)) {
      for (int a = 1; a < attempts; ++a) {
        if (!done[base + (size_t)a]) break;
        if (results[base + (size_t)a].error < best.error) best = std::move(results[base + (size_t)a]);
        if (best.error < 1e-3) break;
      }
    }
    Component c;
    c.code = items[firstK].second;
    c.smiles = true;
    c.smilesText = items[firstK].first;
    c.atoms.reserve(p.g.atoms.size());
    std::array<int, 128> counts{};
    for (size_t i = 0; i < p.g.atoms.size(); ++i) {
      CompAtom a;
      a.element = p.g.atoms[i].element;
      a.charge = p.g.atoms[i].charge;
      auto round = [](double v) { return jsmath::round(v * 1000) / 1000; };
      a.x = round(best.coordinates[i * 3]); a.y = round(best.coordinates[i * 3 + 1]); a.z = round(best.coordinates[i * 3 + 2]);
      a.leaving = false;
      const int e = p.g.atoms[i].element;
      const int symIdx = (e >= 1 && e <= (int)symbols.size() && e < 128) ? e : 0;
      const std::string& symbol = symIdx ? symbols[(size_t)(symIdx - 1)] : unknownSymbol;
      a.name = symbol + std::to_string(++counts[(size_t)symIdx]);
      c.atoms.push_back(std::move(a));
    }
    for (const auto& centre : p.R.chiral) c.atoms[centre.atom].stereo = true;   // (rf3's chirality features: featurise.h chiralKeysOf)
    // AROMATIC only where RDKit's aromaticity model perceives it (component.js): an aryl-aryl bond is SINGLE
    // Which double bonds the SMILES actually gives a geometry to. RDKit tags one E or Z only
    // where a direction mark (/ or \) reaches both ends, and Protenix holds the tagged ones
    // alone - so `CC=CC`, written without marks, and a symmetric `CC(C)=C(C)C`, which cannot
    // carry any, are free there and were held here.
    //
    // 'N' says the source was asked and gives no geometry. A marked bond keeps 0 rather than
    // claiming 'E' or 'Z': telling those apart is a CIP question the marks alone do not settle,
    // and the gate does not need it, since the orientation is measured on the reference
    // conformer either way.
    std::vector<std::vector<size_t>> incident(p.g.atoms.size());
    for (size_t b = 0; b < p.g.bonds.size(); ++b) {
      incident[(size_t)p.g.bonds[b].from].push_back(b);
      incident[(size_t)p.g.bonds[b].to].push_back(b);
    }
    auto marked = [&](int atom, size_t self) {
      for (size_t e : incident[(size_t)atom])
        if (e != self && p.g.bonds[e].sideAt(atom) != 0) return true;
      return false;
    };
    c.bonds.reserve(p.g.bonds.size());
    for (size_t b = 0; b < p.g.bonds.size(); ++b) {
      const Bond& bd = p.g.bonds[b];
      bool closer = bd.ring && !bd.fromOpener;
      const char stereo = p.orders[b] == 2 && !(marked(bd.from, b) && marked(bd.to, b)) ? 'N' : (char)0;
      c.bonds.push_back({closer ? bd.to : bd.from, closer ? bd.from : bd.to, p.orders[b], stereo});
    }
    uniqueComps.push_back(std::move(c));
  }
  if (U == K) return uniqueComps;
  for (size_t k = 0; k < K; ++k) {
    const size_t u = itemToUnique[k];
    if (k == uniqueLastItem[u]) out.push_back(std::move(uniqueComps[u]));
    else out.push_back(uniqueComps[u]);
    out.back().code = items[k].second;
  }
  return out;
}
#else
;
#endif

inline Component smilesComponent(const std::string& smiles, const std::string& code) {
  return std::move(smilesComponentsBatch({{smiles, code}})[0]);
}


// canonicallyNamed (canon-rank.js): a SMILES component's heavy atoms renamed SYMBOL + (RDKit canonical rank + 1), the
// rank over Chem.AddHs(Chem.MolFromSmiles(smiles)) - how Boltz-2 (parse/schema.py), IntelliFold-2 (its Boltz fork) and
// ESMFold2 (esm's tokenize_ligand_smiles) name a SMILES ligand's atoms, where AlphaFold 3 counts each element. The names
// are a model input (ref_atom_name_chars). A dictionary component is returned unchanged.
inline Component canonicallyNamed(Component c, std::map<std::string, std::string>* rename = nullptr) {
  if (!c.smiles || c.smilesText.empty()) return c;
  CanonRanks r = canonicalRankAtoms(c.smilesText);
  size_t heavy = 0;
  for (auto& a : c.atoms) heavy += a.element != 1;
  if (heavy != r.heavyAtomNames.size())
    throw std::runtime_error("canonicallyNamed: " + c.smilesText + " has " + std::to_string(heavy) + " heavy atoms and its ranking " +
                             std::to_string(r.heavyAtomNames.size()));
  size_t k = 0;
  for (auto& a : c.atoms)
    if (a.element != 1) {
      if (rename) (*rename)[a.name] = r.heavyAtomNames[k];
      a.name = r.heavyAtomNames[k++];
    }
  return c;
}

// a dictionary component's bonds typed by RDKit's aromaticity, as Boltz-2's mols/ hold them: pdbx_aromatic_flag is N on
// guanine's six-ring, uracil, a pyridone. A metal complex is returned unchanged.
inline Component rdkitAromatic(Component c) {
  static const std::set<int> organic = {5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 52, 53};
  Graph g;
  std::map<std::string, int> index;
  for (auto& a : c.atoms) {
    if (!organic.count(a.element)) return c;
    index[a.name] = (int)g.atoms.size();
    Atom atom;
    atom.element = a.element; atom.charge = (int)a.charge; atom.hasHydrogens = true;
    g.atoms.push_back(atom);
  }
  if (c.graph.bonds.empty()) return c;
  for (auto& [x, y, order] : c.graph.bonds) {
    const bool hx = !index.count(x), hy = !index.count(y);      // (hydrogens)
    if (!hx && !hy) {
      // CCD AROM and QUAD share the output code 4 but have distinct orders
      // in the intermediate graph used for aromaticity perception.
      const double value = order == "AROM" ? 1.5 : order == "DOUB" ? 2.0 :
                           order == "TRIP" ? 3.0 : order == "QUAD" ? 4.0 : 1.0;
      g.bonds.push_back({index[x], index[y], value});
    } else if (!hx || !hy) ++g.atoms[index[hx ? y : x]].hydrogens;
  }
  const std::vector<int> orders = rdkitBondOrders(g);
  if (orders.size() != g.bonds.size()) return c;
  bool aligned = (orders.size() == c.bonds.size());
  if (aligned) {
    for (size_t k = 0; k < c.bonds.size(); ++k) {
      const int u = std::min(c.bonds[k].from, c.bonds[k].to);
      const int v = std::max(c.bonds[k].from, c.bonds[k].to);
      const int gu = std::min(g.bonds[k].from, g.bonds[k].to);
      const int gv = std::max(g.bonds[k].from, g.bonds[k].to);
      if (u != gu || v != gv) { aligned = false; break; }
    }
  }
  if (aligned) {
    for (size_t k = 0; k < c.bonds.size(); ++k) c.bonds[k].order = orders[k];
  } else {
    std::map<std::pair<int, int>, int> byPair;
    for (size_t k = 0; k < g.bonds.size(); ++k) {
      const int u = std::min(g.bonds[k].from, g.bonds[k].to);
      const int v = std::max(g.bonds[k].from, g.bonds[k].to);
      byPair[{u, v}] = orders[k];
    }
    for (auto& b : c.bonds) {
      const auto it = byPair.find({std::min(b.from, b.to), std::max(b.from, b.to)});
      if (it != byPair.end()) b.order = it->second;
    }
  }
  return c;
}

}  // namespace lf::chem
