// RDKit's InChI round trip without RDKit or the InChI library: LocalFold's shared/chem/inchi-roundtrip.js, line for
// line -
//
//     Chem.MolFromInchi(Chem.MolToInchi(Chem.MolFromSmiles(smiles)))
//
// for BioEmu2's SMILES ligands (bioemu2_features.py `smiles_template`). The generation half - the molecule RDKit
// hands the library (inchi_restore.h inchiInput), its normalisation (inchi_norm.h), the canonical numbering
// (inchi_canon.h) - produces what a standard InChI says, in canonical numbering, without writing the string; the
// restoration half (inchi_restore.h restoreParsed, its two seams filled by inchi_fixmobh.h) rebuilds the molecule as the
// library and RDKit's InchiToMol do; the BioEmu2 names come off RDKit's CanonicalRankAtoms of it (canon_rank.h).
// Held to the JavaScript by LocalFold's tools/check-inchi-order.mjs --native=<chem-probe> (chem-probe inchi-order).
#pragma once
#include "feat_parts.h"
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "inchi_canon.h"
#include "inchi_restore.h"
#include "inchi_fixmobh.h"   // inchi_norm.h's inchiNormalize, and nativeRestoreHooks()

namespace lf::chem::inchi {

namespace roundtrip_detail {

inline const std::string& symbolOf(int z) {   // ELEMENT_SYMBOLS[z - 1] as the InChI writes it: "Cl", not "CL"
  static const std::vector<std::string> table = [] {
    const auto& s = lf::elementSymbols();
    std::vector<std::string> t;
    t.reserve(s.size());
    for (const auto& raw : s) {
      std::string sym = raw;
      for (size_t i = 1; i < sym.size(); ++i) sym[i] = (char)std::tolower((unsigned char)sym[i]);
      t.push_back(std::move(sym));
    }
    return t;
  }();
  if (z < 1 || z > (int)table.size()) throw std::runtime_error("Cannot read properties of undefined (reading 'length')");
  return table[z - 1];
}

// MolToInchi's stereo0D for RDKit's molecule: a tetrahedral entry per tagged centre (neighbours in RDKit's order, the
// centre itself first when it has three; CW is EVEN at four explicit neighbours, CCW at three) and a double-bond entry
// [L, a, b, R] per E/Z bond, ODD when L and R are cis.
inline std::vector<Stereo0D> stereo0DOf(const InchiInput& input) {
  const Graph& graph = input.graph;
  const canon::View& view = input.view;
  const auto& m = view.m;
  const int n = view.heavyCount;
  std::vector<Stereo0D> out;
  for (int i = 0; i < n; i += 1) {
    const int tag = m.atoms[i].tag;
    if (tag != 1 && tag != 2) continue;
    const int total = (int)m.atomBonds[i].size();
    if (total < 3 || total > 4) continue;
    int nb[4];
    int nbLen = 0;
    for (int b : m.atomBonds[i]) {
      const int x = m.bonds[b].a == i ? m.bonds[b].b : m.bonds[b].a;
      if (x < n) nb[nbLen++] = x;
    }
    if (nbLen < 3 || nbLen > 4) continue;
    Stereo0D s;
    s.type = 't';
    s.central = i;
    s.neighbor.reserve(4);
    if (nbLen == 3) s.neighbor.push_back(i);
    for (int k = 0; k < nbLen; ++k) s.neighbor.push_back(nb[k]);
    s.parity = nbLen == 4 ? (tag == 1 ? "even" : "odd") : (tag == 2 ? "even" : "odd");
    out.push_back(std::move(s));
  }
  bool hasEZ = false;
  for (const auto& b : m.bonds) {
    if ((b.stereo == 2 || b.stereo == 3) && b.a < n && b.b < n) {
      hasEZ = true;
      break;
    }
  }
  if (!hasEZ) return out;
  const int ng = (int)graph.atoms.size();
  auto flip = [](char d) noexcept -> char { return d == '/' ? '\\' : '/'; };
  const auto& gb = graph.bonds;
  if (ng <= 48 && gb.size() <= 96) {
    auto going = [&](int x, int y) noexcept -> char {
      for (const auto& e : gb) {
        if (e.from == x && e.to == y) return e.direction;
        if (e.to == x && e.from == y) return e.direction ? flip(e.direction) : 0;
      }
      return 0;
    };
    for (const auto& b : m.bonds) {
      if (b.stereo != 2 && b.stereo != 3) continue;
      if (b.a >= n || b.b >= n) continue;
      const int a = std::min(b.a, b.b);
      const int c = std::max(b.a, b.b);
      int L = -1, R = -1;
      char dLa = 0, dcR = 0;
      for (const auto& e : gb) {
        int x = -1;
        if (e.from == a && e.to != c) x = e.to;
        else if (e.to == a && e.from != c) x = e.from;
        if (x < 0) continue;
        const char d = going(x, a);
        if (d != 0) { L = x; dLa = d; break; }
      }
      for (const auto& e : gb) {
        int x = -1;
        if (e.from == c && e.to != a) x = e.to;
        else if (e.to == c && e.from != a) x = e.from;
        if (x < 0) continue;
        const char d = going(c, x);
        if (d != 0) { R = x; dcR = d; break; }
      }
      if (L == -1 || R == -1) throw std::runtime_error("inchi-roundtrip: a double bond's E/Z without marks");
      const bool cis = dLa != dcR;
      Stereo0D s;
      s.type = 'b';
      s.central = 0;   // JS: undefined
      s.neighbor = {L, a, c, R};
      s.parity = cis ? "odd" : "even";
      out.push_back(std::move(s));
    }
    return out;
  }
  struct AdjDir { int to; char dir; };
  std::vector<int> off(ng + 1, 0);
  for (const auto& b : graph.bonds) { ++off[b.from + 1]; ++off[b.to + 1]; }
  for (int i = 0; i < ng; ++i) off[i + 1] += off[i];
  std::vector<AdjDir> adj(off[ng]);
  std::vector<int> cur(off.begin(), off.begin() + ng);
  for (const auto& b : graph.bonds) {
    const char dFwd = b.direction;
    const char dRev = dFwd ? flip(dFwd) : 0;
    adj[cur[b.from]++] = {b.to, dFwd};
    adj[cur[b.to]++] = {b.from, dRev};
  }
  auto going = [&](int x, int y) -> char {
    for (int idx = off[x]; idx < off[x + 1]; ++idx)
      if (adj[idx].to == y) return adj[idx].dir;
    return 0;
  };
  for (const auto& b : m.bonds) {
    if (b.stereo != 2 && b.stereo != 3) continue;
    if (b.a >= n || b.b >= n) continue;
    const int a = std::min(b.a, b.b);
    const int c = std::max(b.a, b.b);
    int L = -1, R = -1;
    char dLa = 0, dcR = 0;
    for (int idx = off[a]; idx < off[a + 1]; ++idx) {
      const int x = adj[idx].to;
      if (x == c) continue;
      // Preserve first-match bond semantics of going(x, a)
      const char d = going(x, a);
      if (d != 0) { L = x; dLa = d; break; }
    }
    for (int idx = off[c]; idx < off[c + 1]; ++idx) {
      const int x = adj[idx].to;
      if (x == a) continue;
      const char d = going(c, x);
      if (d != 0) { R = x; dcR = d; break; }
    }
    if (L == -1 || R == -1) throw std::runtime_error("inchi-roundtrip: a double bond's E/Z without marks");
    const bool cis = dLa != dcR;
    Stereo0D s;
    s.type = 'b';
    s.central = 0;   // JS: undefined
    s.neighbor = {L, a, c, R};
    s.parity = cis ? "odd" : "even";
    out.push_back(std::move(s));
  }
  return out;
}

}  // namespace roundtrip_detail

// The standard InChI's content for a SMILES (inchiLayers): its components as parseInchi would return them, in the
// InChI's order, plus `order` - for each canonical atom (components concatenated) its input (SMILES, RDKit-order) atom.
struct InchiLayers {
  std::vector<OrderComponent> components;
  int protons = 0;
  std::vector<int> order;
  InchiInput input;
};

inline InchiLayers inchiLayers(const std::string& smiles) {
  using namespace roundtrip_detail;
  InchiLayers L;
  L.input = inchiInput(smiles);
  for (const auto& a : L.input.atoms)
    if (a.isotope) throw std::runtime_error("inchi-roundtrip: isotopes are not ported");
  NormInputMol nin;
  nin.atoms.reserve(L.input.atoms.size());
  for (const auto& a : L.input.atoms) {
    NormInputAtom x;
    x.z = a.z;
    x.charge = a.charge;
    x.isotope = a.isotope;
    x.implicitH = a.implicitH;
    x.radical = a.radical;
    nin.atoms.push_back(x);
  }
  nin.bonds.reserve(L.input.bonds.size());
  for (const auto& b : L.input.bonds) nin.bonds.push_back(NormInputBond{b.a, b.b, b.order});
  NormResult norm = inchiNormalize(nin);
  const std::vector<Stereo0D> stereo0D = stereo0DOf(L.input);
  const size_t nComps = norm.components.size();
  std::vector<OrderComponent> components;
  std::vector<std::vector<int>> orders;
  components.reserve(nComps);
  orders.reserve(nComps);
  std::vector<int> local;
  if (!stereo0D.empty()) local.assign(L.input.atoms.size(), -1);
  for (NormComponent& c : norm.components) {
    // componentView's comp as canonicalNumbering reads it, and an endpoint whose group did not survive
    // (CountTautomerGroups) is an ordinary atom with its own hydrogens
    Comp comp;
    comp.atoms.reserve(c.comp.atoms.size());
    for (NormAtomView& v : c.comp.atoms) {
      CompAtom a;
      a.z = v.z;
      a.neighbors = std::move(v.neighbors);
      a.bondTypes = std::move(v.bondTypes);
      a.numH = v.numH;
      a.endpoint = v.endpoint;
      a.charge = v.charge;
      a.chemBondsValence = v.chemBondsValence;
      a.radical = v.radical;
      a.cPoint = v.cPoint;
      if (v.endpoint > (int)c.comp.tgroups.size()) {
        a.endpoint = 0;
        a.numH = v.totalH;
      }
      a.hTotal = v.totalH;
      a.inpEndpoint = v.endpoint;
      comp.atoms.push_back(std::move(a));
    }
    comp.tgroups.reserve(c.comp.tgroups.size());
    for (auto& g : c.comp.tgroups) comp.tgroups.push_back(CompTGroup{g.numH, g.numMinus, std::move(g.endpoints)});
    comp.removedH.reserve(c.comp.removedH.size());
    for (const auto& h : c.comp.removedH) comp.removedH.push_back(CompRemovedH{h.neighbor, h.origIndex});
    comp.considerTaut = false;   // JS: undefined (componentView never sets it)
    const int n = (int)comp.atoms.size();
    auto& s0s = comp.stereo0D.emplace();
    if (!stereo0D.empty()) {
      for (size_t i = 0; i < c.atoms.size(); ++i) {
        const int orig = c.atoms[i];
        if (orig >= 0) {
          if (orig >= (int)local.size()) local.resize((size_t)orig + 1, -1);
          local[orig] = (int)i;
        }
      }
      // an explicit [H] the library removed is atom atoms.length + k to the stereo
      for (size_t k = 0; k < c.comp.removedH.size(); ++k) {
        const int orig = c.comp.removedH[k].origIndex;
        if (orig >= 0) {
          if (orig >= (int)local.size()) local.resize((size_t)orig + 1, -1);
          local[orig] = (int)c.comp.atoms.size() + (int)k;
        }
      }
      const int locSz = (int)local.size();
      s0s.reserve(stereo0D.size());
      for (const auto& s0 : stereo0D) {
        bool all = true;
        for (int x : s0.neighbor)
          if (x < 0 || x >= locSz || local[x] < 0) { all = false; break; }
        if (!all) continue;
        if (s0.type == 't' && (s0.central < 0 || s0.central >= locSz || local[s0.central] < 0)) continue;
        Stereo0D s = s0;
        if (s0.type == 't') s.central = local[s0.central];
        for (auto& x : s.neighbor) x = local[x];
        s0s.push_back(std::move(s));
      }
      for (size_t i = 0; i < c.atoms.size(); ++i) if (c.atoms[i] >= 0) local[c.atoms[i]] = -1;
      for (size_t k = 0; k < c.comp.removedH.size(); ++k) if (c.comp.removedH[k].origIndex >= 0) local[c.comp.removedH[k].origIndex] = -1;
    }
    Numbering can = canonicalNumbering(comp);
    std::vector<int> at(n);
    for (int i = 0; i < n; i += 1) at[can.rank[i] - 1] = i;
    OrderComponent out;
    out.atoms.reserve(n);
    for (int i : at) out.atoms.push_back(symbolOf(comp.atoms[i].z));
    out.fixedH.reserve(n);
    for (int i : at) out.fixedH.push_back(comp.atoms[i].endpoint ? 0 : comp.atoms[i].numH);
    out.charge = c.charge;
    out.stereoBonds.reserve(can.stereoBonds.size());
    for (auto& b : can.stereoBonds) out.stereoBonds.push_back(OrderBond{b.rankA - 1, b.rankB - 1, std::move(b.parity)});
    out.stereoCentres.reserve(can.stereoCentres.size());
    for (auto& t : can.stereoCentres) out.stereoCentres.push_back(OrderCentre{t.rank - 1, std::move(t.parity)});
    out.inverted = can.inverted;
    out.compInv2Abs = can.compInv2Abs ? *can.compInv2Abs : 0;
    out.bonds.reserve((size_t)n + 8);
    for (int i = 0; i < n; i += 1) {
      const int ri = can.rank[i] - 1;
      for (int j : comp.atoms[i].neighbors) {
        if (i < j) out.bonds.push_back({ri, can.rank[j] - 1});
      }
    }
    if (comp.tgroups.size() == 1) {
      const CompTGroup& g = comp.tgroups[0];
      OrderGroup og;
      og.hydrogens = g.numH;
      og.minus = g.numMinus;
      og.endpoints.reserve(g.endpoints->size());
      for (int e : *g.endpoints) og.endpoints.push_back(can.rank[e] - 1);
      if (og.endpoints.size() > 1) std::stable_sort(og.endpoints.begin(), og.endpoints.end());
      out.groups.push_back(std::move(og));
    } else if (!comp.tgroups.empty()) {
      std::vector<int> tg(comp.tgroups.size());
      for (size_t k = 0; k < comp.tgroups.size(); ++k) tg[k] = (int)k;
      std::stable_sort(tg.begin(), tg.end(), [&](int x, int y) { return can.tgroupRank[x] < can.tgroupRank[y]; });
      out.groups.reserve(tg.size());
      for (int k : tg) {
        const CompTGroup& g = comp.tgroups[k];
        OrderGroup og;
        og.hydrogens = g.numH;
        og.minus = g.numMinus;
        og.endpoints.reserve(g.endpoints->size());
        for (int e : *g.endpoints) og.endpoints.push_back(can.rank[e] - 1);
        if (og.endpoints.size() > 1) std::stable_sort(og.endpoints.begin(), og.endpoints.end());
        out.groups.push_back(std::move(og));
      }
    }
    components.push_back(std::move(out));
    std::vector<int> ord;
    ord.reserve(n);
    for (int i : at) ord.push_back(c.atoms[i]);
    orders.push_back(std::move(ord));
  }
  // the library writes components in CompINChI2 order, not in input order
  if (components.size() == 1) {
    L.order = std::move(orders[0]);
    L.components = std::move(components);
  } else {
    const std::vector<int> sorted = orderComponents(components);
    size_t totalOrd = 0;
    for (int k : sorted) totalOrd += orders[k].size();
    L.order.reserve(totalOrd);
    L.components.reserve(sorted.size());
    for (int k : sorted) L.order.insert(L.order.end(), orders[k].begin(), orders[k].end());
    for (int k : sorted) L.components.push_back(std::move(components[k]));
  }
  L.protons = norm.protons;
  return L;
}

// inchiLayers' structure as restoreParsed and stereoOfParsed read it (the JS hands them the layers object itself)
inline Parsed parsedOfLayers(const InchiLayers& L) {
  Parsed p;
  p.components.reserve(L.components.size());
  for (const auto& c : L.components) {
    ParsedComponent pc;
    pc.atoms = c.atoms;
    pc.hydrogens = 0;   // JS: undefined (restoreParsed reads it only for a component without atoms, which this never is)
    pc.bonds = c.bonds;
    pc.fixedH = c.fixedH;
    pc.groups.reserve(c.groups.size());
    for (const auto& g : c.groups) pc.groups.push_back(MobileGroup{g.hydrogens, g.minus, g.endpoints});
    pc.charge = c.charge;
    pc.inverted = c.inverted;
    pc.stereoBonds.reserve(c.stereoBonds.size());
    for (const auto& b : c.stereoBonds) pc.stereoBonds.push_back(ParsedStereoBond{b.a, b.b, b.parity});
    pc.stereoCentres.reserve(c.stereoCentres.size());
    for (const auto& t : c.stereoCentres) pc.stereoCentres.push_back(ParsedStereoCentre{t.atom, t.parity});
    p.components.push_back(std::move(pc));
  }
  p.protons = L.protons;
  return p;   // layers {} : no /i
}

namespace roundtrip_detail {
inline Parsed parsedOfLayersMove(InchiLayers&& L) {
  Parsed p;
  p.components.reserve(L.components.size());
  for (auto& c : L.components) {
    ParsedComponent pc;
    pc.atoms = std::move(c.atoms);
    pc.hydrogens = 0;
    pc.bonds = std::move(c.bonds);
    pc.fixedH = std::move(c.fixedH);
    pc.groups.reserve(c.groups.size());
    for (auto& g : c.groups) pc.groups.push_back(MobileGroup{g.hydrogens, g.minus, std::move(g.endpoints)});
    pc.charge = c.charge;
    pc.inverted = c.inverted;
    pc.stereoBonds.reserve(c.stereoBonds.size());
    for (auto& b : c.stereoBonds) pc.stereoBonds.push_back(ParsedStereoBond{b.a, b.b, std::move(b.parity)});
    pc.stereoCentres.reserve(c.stereoCentres.size());
    for (auto& t : c.stereoCentres) pc.stereoCentres.push_back(ParsedStereoCentre{t.atom, std::move(t.parity)});
    p.components.push_back(std::move(pc));
  }
  p.protons = L.protons;
  return p;
}
}  // namespace roundtrip_detail

// The round trip's molecule in its own atom order (InChI's canonical numbering), each atom's SMILES atom in `order`
// (-1 for a hydrogen the round trip adds as an atom), and the BioEmu2 template.
struct RoundTripAtom { int element = 0, charge = 0; };
struct RoundTripBond { int from = 0, to = 0, order = 0; };
struct BioEmu2Template {
  std::vector<std::string> names;
  std::vector<int> element, charge;
  std::vector<std::pair<int, int>> bonds;
};
struct RoundTrip {
  std::vector<RoundTripAtom> atoms;
  std::vector<RoundTripBond> bonds;
  std::vector<int> order;
  canon::View view;
  Mol mol;
  BioEmu2Template bioemu2;
};

LF_PART_FN(2) RoundTrip inchiRoundTrip(const std::string& smiles, const RestoreHooks& hooks = nativeRestoreHooks())
#if LF_PART_HAS(2)
{
  InchiLayers layers = inchiLayers(smiles);
  std::vector<int> layerOrder = std::move(layers.order);
  const Parsed parsed = roundtrip_detail::parsedOfLayersMove(std::move(layers));
  RoundTrip x;
  x.mol = restoreParsed(parsed, hooks);
  const StereoMarks st = stereoOfParsed(parsed);
  const std::vector<int> tags = tagsFor(x.mol, st.centres);
  x.view = rdkitMoleculeOf(x.mol, &tags, st.doubles);
  const int n = x.view.heavyCount;
  const auto& m = x.view.m;
  x.atoms.reserve(n);
  bool allHeavy = true;
  for (int i = 0; i < n; i += 1) {
    const int el = m.atoms[i].element;
    if (el == 1) allHeavy = false;
    x.atoms.push_back(RoundTripAtom{el, m.atoms[i].charge});
  }
  x.bonds.reserve(m.bonds.size());
  for (const auto& b : m.bonds)
    if (b.a < n && b.b < n) x.bonds.push_back(RoundTripBond{b.a, b.b, b.aromatic ? 4 : b.type});
  x.order.reserve(n);
  const int ordSz = (int)layerOrder.size();
  for (int i = 0; i < n; i += 1) x.order.push_back(i < ordSz ? layerOrder[i] : -1);
  x.bioemu2.names = bioemu2Names(x.view);
  if (allHeavy) {
    x.bioemu2.element.reserve(n);
    x.bioemu2.charge.reserve(n);
    for (int i = 0; i < n; ++i) {
      x.bioemu2.element.push_back(m.atoms[i].element);
      x.bioemu2.charge.push_back(m.atoms[i].charge);
    }
    x.bioemu2.bonds.reserve(x.bonds.size());
    for (const auto& b : x.bonds)
      if (b.from >= 0 && b.from < n && b.to >= 0 && b.to < n)
        x.bioemu2.bonds.push_back({b.from, b.to});
  } else {
    std::vector<int> heavy;
    heavy.reserve(n);
    std::vector<int> index(n, -1);
    for (int i = 0; i < n; i += 1) {
      if (m.atoms[i].element != 1) {
        index[i] = (int)heavy.size();
        heavy.push_back(i);
      }
    }
    x.bioemu2.element.reserve(heavy.size());
    x.bioemu2.charge.reserve(heavy.size());
    for (int i : heavy) {
      x.bioemu2.element.push_back(m.atoms[i].element);
      x.bioemu2.charge.push_back(m.atoms[i].charge);
    }
    x.bioemu2.bonds.reserve(x.bonds.size());
    for (const auto& b : x.bonds)
      if (b.from >= 0 && b.from < n && b.to >= 0 && b.to < n && index[b.from] >= 0 && index[b.to] >= 0)
        x.bioemu2.bonds.push_back({index[b.from], index[b.to]});
  }
  return x;
}
#else
;
#endif

namespace roundtrip_detail {
struct JsonBuf {
  std::string& out;
  char buf[512];
  size_t len = 0;

  explicit JsonBuf(std::string& s) : out(s) {}
  void flush() {
    if (len) {
      out.append(buf, len);
      len = 0;
    }
  }
  void ensure(size_t need) {
    if (len + need > sizeof(buf)) flush();
  }
  void putChar(char c) {
    if (len == sizeof(buf)) flush();
    buf[len++] = c;
  }
  template <size_t N>
  void putLit(const char (&lit)[N]) {
    constexpr size_t n = N - 1;
    if (n <= sizeof(buf)) {
      ensure(n);
      std::memcpy(buf + len, lit, n);
      len += n;
    } else {
      flush();
      out.append(lit, n);
    }
  }
  void putStr(const std::string& s) {
    const size_t n = s.size();
    if (n <= 128) {
      ensure(n);
      if (n) std::memcpy(buf + len, s.data(), n);
      len += n;
    } else {
      flush();
      out.append(s);
    }
  }
  void putInt(int v) {
    static constexpr char kDigits[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";
    ensure(16);
    char* p = buf + len;
    unsigned int u;
    if (v < 0) {
      *p++ = '-';
      u = 0u - (unsigned int)v;
    } else {
      u = (unsigned int)v;
    }
    if (u < 10u) {
      *p++ = (char)('0' + u);
    } else if (u < 100u) {
      const char* d = kDigits + u * 2u;
      p[0] = d[0];
      p[1] = d[1];
      p += 2;
    } else {
      char tmp[16];
      char* e = tmp + sizeof(tmp);
      char* q = e;
      while (u >= 100u) {
        const unsigned int r = (u % 100u) * 2u;
        u /= 100u;
        q -= 2;
        q[0] = kDigits[r];
        q[1] = kDigits[r + 1];
      }
      if (u >= 10u) {
        const char* d = kDigits + u * 2u;
        q -= 2;
        q[0] = d[0];
        q[1] = d[1];
      } else {
        *--q = (char)('0' + u);
      }
      const size_t n = (size_t)(e - q);
      std::memcpy(p, q, n);
      p += n;
    }
    len = (size_t)(p - buf);
  }
  void putIntList(const std::vector<int>& v) {
    putChar('[');
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) putChar(',');
      putInt(v[i]);
    }
    putChar(']');
  }
};
}  // namespace roundtrip_detail

// tools/check-inchi-order.mjs's summary(x), as JSON.stringify writes it: what chem-probe inchi-order prints
inline std::string roundTripSummaryJson(const RoundTrip& x) {
  std::string s;
  s.reserve(96 + x.atoms.size() * 10 + x.bonds.size() * 10 + x.order.size() * 4 +
            x.bioemu2.names.size() * 6 + x.bioemu2.element.size() * 4 + x.bioemu2.charge.size() * 3 +
            x.bioemu2.bonds.size() * 8);
  roundtrip_detail::JsonBuf jb(s);
  jb.putLit("{\"atoms\":[");
  for (size_t i = 0; i < x.atoms.size(); ++i) {
    if (i) jb.putChar(',');
    jb.putChar('[');
    jb.putInt(x.atoms[i].element);
    jb.putChar(',');
    jb.putInt(x.atoms[i].charge);
    jb.putChar(',');
    jb.putInt(x.mol.atoms[i].hs);
    jb.putChar(']');
  }
  jb.putLit("],\"bonds\":[");
  for (size_t i = 0; i < x.bonds.size(); ++i) {
    if (i) jb.putChar(',');
    jb.putChar('[');
    jb.putInt(x.bonds[i].from);
    jb.putChar(',');
    jb.putInt(x.bonds[i].to);
    jb.putChar(',');
    jb.putInt(x.bonds[i].order);
    jb.putChar(']');
  }
  jb.putLit("],\"order\":");
  jb.putIntList(x.order);
  jb.putLit(",\"bioemu2\":{\"names\":[");
  for (size_t i = 0; i < x.bioemu2.names.size(); ++i) {
    if (i) jb.putChar(',');
    jb.putChar('"');
    jb.putStr(x.bioemu2.names[i]);
    jb.putChar('"');
  }
  jb.putLit("],\"element\":");
  jb.putIntList(x.bioemu2.element);
  jb.putLit(",\"charge\":");
  jb.putIntList(x.bioemu2.charge);
  jb.putLit(",\"bonds\":[");
  for (size_t i = 0; i < x.bioemu2.bonds.size(); ++i) {
    if (i) jb.putChar(',');
    jb.putChar('[');
    jb.putInt(x.bioemu2.bonds[i].first);
    jb.putChar(',');
    jb.putInt(x.bioemu2.bonds[i].second);
    jb.putChar(']');
  }
  jb.putLit("]}}");
  jb.flush();
  return s;
}

}  // namespace lf::chem::inchi
