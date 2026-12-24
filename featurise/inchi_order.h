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
#include <map>
#include <string>
#include <vector>

#include "inchi_canon.h"
#include "inchi_restore.h"
#include "inchi_fixmobh.h"   // inchi_norm.h's inchiNormalize, and nativeRestoreHooks()

namespace lf::chem::inchi {

namespace roundtrip_detail {

inline std::string symbolOf(int z) {   // ELEMENT_SYMBOLS[z - 1] as the InChI writes it: "Cl", not "CL"
  const auto& s = lf::elementSymbols();
  if (z < 1 || z > (int)s.size()) throw std::runtime_error("Cannot read properties of undefined (reading 'length')");
  std::string sym = s[z - 1];
  for (size_t i = 1; i < sym.size(); ++i) sym[i] = (char)std::tolower((unsigned char)sym[i]);
  return sym;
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
    std::vector<int> nb;
    for (int b : m.atomBonds[i]) {
      const int x = m.bonds[b].a == i ? m.bonds[b].b : m.bonds[b].a;
      if (x < n) nb.push_back(x);
    }
    const int total = (int)m.atomBonds[i].size();
    if (total < 3 || total > 4 || nb.size() < 3 || nb.size() > 4) continue;
    Stereo0D s;
    s.type = 't';
    s.central = i;
    if (nb.size() == 3) s.neighbor.push_back(i);
    for (int x : nb) s.neighbor.push_back(x);
    s.parity = nb.size() == 4 ? (tag == 1 ? "even" : "odd") : (tag == 2 ? "even" : "odd");
    out.push_back(s);
  }
  std::vector<std::vector<int>> around(graph.atoms.size());
  for (const auto& b : graph.bonds) {
    around[b.from].push_back(b.to);
    around[b.to].push_back(b.from);
  }
  auto flip = [](char d) { return d == '/' ? '\\' : '/'; };
  auto going = [&](int x, int y) -> char {   // 0 is JS null
    for (const auto& q : graph.bonds) {
      if ((q.from == x && q.to == y) || (q.from == y && q.to == x)) {
        if (!q.direction) return 0;
        return q.from == x ? q.direction : flip(q.direction);
      }
    }
    return 0;
  };
  for (const auto& b : m.bonds) {
    if (b.stereo != 2 && b.stereo != 3) continue;
    if (b.a >= n || b.b >= n) continue;
    const int a = std::min(b.a, b.b);
    const int c = std::max(b.a, b.b);
    int L = -1, R = -1;
    for (int x : around[a])
      if (x != c && going(x, a) != 0) {
        L = x;
        break;
      }
    for (int x : around[c])
      if (x != a && going(c, x) != 0) {
        R = x;
        break;
      }
    if (L == -1 || R == -1) throw std::runtime_error("inchi-roundtrip: a double bond's E/Z without marks");
    const bool cis = going(L, a) != going(c, R);
    Stereo0D s;
    s.type = 'b';
    s.central = 0;   // JS: undefined
    s.neighbor = {L, a, c, R};
    s.parity = cis ? "odd" : "even";
    out.push_back(s);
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
  for (const auto& a : L.input.atoms) {
    NormInputAtom x;
    x.z = a.z;
    x.charge = a.charge;
    x.isotope = a.isotope;
    x.implicitH = a.implicitH;
    x.radical = a.radical;
    nin.atoms.push_back(x);
  }
  for (const auto& b : L.input.bonds) nin.bonds.push_back(NormInputBond{b.a, b.b, b.order});
  const NormResult norm = inchiNormalize(nin);
  const std::vector<Stereo0D> stereo0D = stereo0DOf(L.input);
  std::vector<OrderComponent> components;
  std::vector<std::vector<int>> orders;
  for (const NormComponent& c : norm.components) {
    // componentView's comp as canonicalNumbering reads it, and an endpoint whose group did not survive
    // (CountTautomerGroups) is an ordinary atom with its own hydrogens
    Comp comp;
    for (const NormAtomView& v : c.comp.atoms) {
      CompAtom a;
      a.z = v.z;
      a.neighbors = v.neighbors;
      a.bondTypes = v.bondTypes;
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
      comp.atoms.push_back(a);
    }
    for (const auto& g : c.comp.tgroups) comp.tgroups.push_back(CompTGroup{g.numH, g.numMinus, g.endpoints});
    for (const auto& h : c.comp.removedH) comp.removedH.push_back(CompRemovedH{h.neighbor, h.origIndex});
    comp.considerTaut = false;   // JS: undefined (componentView never sets it)
    const int n = (int)comp.atoms.size();
    std::map<int, int> local;
    for (size_t i = 0; i < c.atoms.size(); ++i) local[c.atoms[i]] = (int)i;
    // an explicit [H] the library removed is atom atoms.length + k to the stereo
    for (size_t k = 0; k < c.comp.removedH.size(); ++k) local[c.comp.removedH[k].origIndex] = (int)c.comp.atoms.size() + (int)k;
    std::vector<Stereo0D> s0s;
    for (const auto& s0 : stereo0D) {
      bool all = true;
      for (int x : s0.neighbor)
        if (!local.count(x)) all = false;
      if (!all) continue;
      if (s0.type == 't' && !local.count(s0.central)) continue;   // a centre in another component
      Stereo0D s = s0;
      if (s0.type == 't') s.central = local.at(s0.central);
      for (auto& x : s.neighbor) x = local.at(x);
      s0s.push_back(s);
    }
    comp.stereo0D = s0s;
    const Numbering can = canonicalNumbering(comp);
    std::vector<int> at(n);
    for (int i = 0; i < n; i += 1) at[can.rank[i] - 1] = i;
    OrderComponent out;
    for (int i : at) out.atoms.push_back(symbolOf(comp.atoms[i].z));
    for (int i : at) out.fixedH.push_back(comp.atoms[i].endpoint ? 0 : comp.atoms[i].numH);
    out.charge = c.charge;
    for (const auto& b : can.stereoBonds) out.stereoBonds.push_back(OrderBond{b.rankA - 1, b.rankB - 1, b.parity});
    for (const auto& t : can.stereoCentres) out.stereoCentres.push_back(OrderCentre{t.rank - 1, t.parity});
    out.inverted = can.inverted;
    out.compInv2Abs = can.compInv2Abs ? *can.compInv2Abs : 0;
    for (int i = 0; i < n; i += 1) {
      for (int j : comp.atoms[i].neighbors) {
        if (i < j) out.bonds.push_back({can.rank[i] - 1, can.rank[j] - 1});
      }
    }
    std::vector<int> tg;
    for (size_t k = 0; k < comp.tgroups.size(); ++k) tg.push_back((int)k);
    std::stable_sort(tg.begin(), tg.end(), [&](int x, int y) { return can.tgroupRank[x] < can.tgroupRank[y]; });
    for (int k : tg) {
      const CompTGroup& g = comp.tgroups[k];
      OrderGroup og;
      og.hydrogens = g.numH;
      og.minus = g.numMinus;
      for (int e : *g.endpoints) og.endpoints.push_back(can.rank[e] - 1);
      std::stable_sort(og.endpoints.begin(), og.endpoints.end());
      out.groups.push_back(og);
    }
    components.push_back(out);
    std::vector<int> ord;
    for (int i : at) ord.push_back(c.atoms[i]);
    orders.push_back(ord);
  }
  // the library writes components in CompINChI2 order, not in input order
  const std::vector<int> sorted = orderComponents(components);
  for (int k : sorted) L.order.insert(L.order.end(), orders[k].begin(), orders[k].end());
  for (int k : sorted) L.components.push_back(components[k]);
  L.protons = norm.protons;
  return L;
}

// inchiLayers' structure as restoreParsed and stereoOfParsed read it (the JS hands them the layers object itself)
inline Parsed parsedOfLayers(const InchiLayers& L) {
  Parsed p;
  for (const auto& c : L.components) {
    ParsedComponent pc;
    pc.atoms = c.atoms;
    pc.hydrogens = 0;   // JS: undefined (restoreParsed reads it only for a component without atoms, which this never is)
    pc.bonds = c.bonds;
    pc.fixedH = c.fixedH;
    for (const auto& g : c.groups) pc.groups.push_back(MobileGroup{g.hydrogens, g.minus, g.endpoints});
    pc.charge = c.charge;
    pc.inverted = c.inverted;
    for (const auto& b : c.stereoBonds) pc.stereoBonds.push_back(ParsedStereoBond{b.a, b.b, b.parity});
    for (const auto& t : c.stereoCentres) pc.stereoCentres.push_back(ParsedStereoCentre{t.atom, t.parity});
    p.components.push_back(pc);
  }
  p.protons = L.protons;
  return p;   // layers {} : no /i
}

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

inline RoundTrip inchiRoundTrip(const std::string& smiles, const RestoreHooks& hooks = nativeRestoreHooks()) {
  const InchiLayers layers = inchiLayers(smiles);
  const Parsed parsed = parsedOfLayers(layers);
  RoundTrip x;
  x.mol = restoreParsed(parsed, hooks);
  const StereoMarks st = stereoOfParsed(parsed);
  const std::vector<int> tags = tagsFor(x.mol, st.centres);
  x.view = rdkitMoleculeOf(x.mol, &tags, st.doubles);
  const int n = x.view.heavyCount;
  const auto& m = x.view.m;
  for (int i = 0; i < n; i += 1) x.atoms.push_back(RoundTripAtom{m.atoms[i].element, m.atoms[i].charge});
  for (const auto& b : m.bonds)
    if (b.a < n && b.b < n) x.bonds.push_back(RoundTripBond{b.a, b.b, b.aromatic ? 4 : b.type});
  for (int i = 0; i < n; i += 1) x.order.push_back(i < (int)layers.order.size() ? layers.order[i] : -1);
  std::vector<int> heavy;
  for (int i = 0; i < n; i += 1)
    if (m.atoms[i].element != 1) heavy.push_back(i);
  std::map<int, int> index;
  for (size_t k = 0; k < heavy.size(); ++k) index[heavy[k]] = (int)k;
  x.bioemu2.names = bioemu2Names(x.view);
  for (int i : heavy) x.bioemu2.element.push_back(m.atoms[i].element);
  for (int i : heavy) x.bioemu2.charge.push_back(m.atoms[i].charge);
  for (const auto& b : x.bonds)
    if (index.count(b.from) && index.count(b.to)) x.bioemu2.bonds.push_back({index[b.from], index[b.to]});
  return x;
}

// tools/check-inchi-order.mjs's summary(x), as JSON.stringify writes it: what chem-probe inchi-order prints
inline std::string roundTripSummaryJson(const RoundTrip& x) {
  auto list = [](const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
  };
  std::string s = "{\"atoms\":[";
  for (size_t i = 0; i < x.atoms.size(); ++i)
    s += std::string(i ? "," : "") + "[" + std::to_string(x.atoms[i].element) + "," + std::to_string(x.atoms[i].charge) +
         "," + std::to_string(x.mol.atoms[i].hs) + "]";
  s += "],\"bonds\":[";
  for (size_t i = 0; i < x.bonds.size(); ++i)
    s += std::string(i ? "," : "") + "[" + std::to_string(x.bonds[i].from) + "," + std::to_string(x.bonds[i].to) + "," +
         std::to_string(x.bonds[i].order) + "]";
  s += "],\"order\":" + list(x.order) + ",\"bioemu2\":{\"names\":[";
  for (size_t i = 0; i < x.bioemu2.names.size(); ++i) s += std::string(i ? "," : "") + "\"" + x.bioemu2.names[i] + "\"";
  s += "],\"element\":" + list(x.bioemu2.element) + ",\"charge\":" + list(x.bioemu2.charge) + ",\"bonds\":[";
  for (size_t i = 0; i < x.bioemu2.bonds.size(); ++i)
    s += std::string(i ? "," : "") + "[" + std::to_string(x.bioemu2.bonds[i].first) + "," +
         std::to_string(x.bioemu2.bonds[i].second) + "]";
  return s + "]}}";
}

}  // namespace lf::chem::inchi
