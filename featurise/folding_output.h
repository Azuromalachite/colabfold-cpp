// Publish native predictions using the identities and chemistry of their input.
// This never adds predicted atoms, changes coordinates, or invents model edges.
#pragma once
#include "folding_input.h"
#include "bioemu2_physicality.h"

namespace lf::input {
inline std::vector<std::string> chainIdsOf(const Json& body) {
  // a chain's ids, one or a list; an entry without one is refused rather than read through a null
  const auto* id = body.get("id");
  std::vector<std::string> ids;
  if (id && id->isArray()) for (const auto& v : id->a) ids.push_back(string(&v, "chain ID"));
  else ids.push_back(string(id, "chain ID"));
  return ids;
}
inline std::vector<std::string> orderedChains(const Json& job) {
  std::vector<std::string> polymers, ligands;
  const auto* seq = job.get("sequences");
  if (!seq || !seq->isArray()) throw std::runtime_error("Prepared job lacks sequences");
  for (const auto& e : seq->a) {
    const auto& [kind, body] = e.o.at(0);
    auto& ids = kind == "ligand" ? ligands : polymers;
    for (auto& c : chainIdsOf(body)) ids.push_back(c);
  }
  polymers.insert(polymers.end(), ligands.begin(), ligands.end());
  return polymers;
}
inline int numbered(const Json& job, const char* key, const std::string& chain, int position) {
  const auto* map = job.get(key);
  const auto* vals = map ? map->get(chain) : nullptr;
  return vals ? integer(vals->a.at(position-1), key, INT32_MIN) : position;
}
using Endpoint = std::tuple<std::string, int, std::string>;
using Edge = std::pair<Endpoint, Endpoint>;
inline Edge edge(Endpoint a, Endpoint b) { return b < a ? Edge{b,a} : Edge{a,b}; }
inline Endpoint endpoint(const Category& cat, const std::string& prefix, size_t row) {
  const auto author = at(cat, prefix + "auth_seq_id", row);
  const auto label = at(cat, prefix + "label_seq_id", row);
  return {at(cat, prefix + "label_asym_id", row),
      integer(number(jsNumberOf(absent(author) ? label : author)), "output residue", INT32_MIN),
      at(cat, prefix + "label_atom_id", row)};
}

inline void publishCif(Block& predicted, const Json& job, const std::map<std::string,std::string>& chains) {
  for (auto& [name, cat] : predicted) for (auto& [key, values] : cat)
    if ((key.size() >= 7 && key.substr(key.size()-7) == "asym_id") || (name == "struct_asym" && key == "id"))
      for (auto& v : values) {
        auto it = chains.find(v);
        if (it == chains.end()) throw std::runtime_error("Unexpected native output chain " + v);
        v = it->second;
      }
  if (!predicted.count("atom_site")) throw std::runtime_error("Native output has no atom sites");
  const auto& sites = predicted.at("atom_site");
  if (!sites.count("id") || sites.at("id").empty()) throw std::runtime_error("Native output has no atom IDs");
  std::set<std::string> ids;
  std::map<Endpoint, size_t> atoms;
  std::map<std::pair<std::string, int>, int> nonpolyToNative;
  std::map<std::string, int> nonpolyNext;
  for (size_t i = 0; i < sites.at("id").size(); ++i) {
    const auto ep = endpoint(sites, "", i);
    if (!ids.insert(sites.at("id")[i]).second || !atoms.emplace(ep, i).second)
      throw std::runtime_error("Duplicate predicted atom identity");
    if (absent(at(sites, "label_seq_id", i))) {
      const std::pair<std::string, int> key{std::get<0>(ep), std::get<1>(ep)};
      if (!nonpolyToNative.count(key)) nonpolyToNative[key] = ++nonpolyNext[key.first];
    }
    for (const auto* axis : {"Cartn_x", "Cartn_y", "Cartn_z"})
      if (!std::isfinite(jsNumberOf(at(sites, axis, i)))) throw std::runtime_error("Native output has missing/nonfinite coordinates");
  }
  const auto* jobNumbering = job.get("residueNumbering");
  auto nativeEndpoint = [&](const Endpoint& ep) -> Endpoint {
    if (jobNumbering && jobNumbering->get(std::get<0>(ep))) return ep;
    auto it = nonpolyToNative.find({std::get<0>(ep), std::get<1>(ep)});
    return it == nonpolyToNative.end() ? ep : Endpoint{std::get<0>(ep), it->second, std::get<2>(ep)};
  };
  std::map<Edge, std::pair<std::string,std::string>> declared;
  if (const auto* pairs = job.get("bondedAtomPairs"); !Json::absent(pairs)) {
    const auto *types = job.get("bondedAtomTypes"), *orders = job.get("bondedAtomOrders");
    // Only some families convert MSE. Require both the input site and the actual MET.SD
    // emitted by the exporter, so a retained selenium never aliases another atom.
    auto convertedMse = [&](const std::string& chain, int position, int residue) {
      const auto sd = atoms.find({chain, residue, "SD"});
      if (sd == atoms.end() || at(sites, "label_comp_id", sd->second) != "MET" || atoms.count({chain, residue, "SE"})) return false;
      auto mse = [](const Json* v) {
        const auto code = v ? upper(trimWs(v->s)) : "";
        return code == "MSE" || code == "CCD_MSE";
      };
      for (const auto& entry : job.get("sequences")->a) {
        const auto& [kind, body] = entry.o.at(0);
        const auto ids = chainIdsOf(body);
        if (std::find(ids.begin(), ids.end(), chain) == ids.end()) continue;
        if (kind == "ligand") {
          const auto* codes = body.get("ccdCodes");
          if (codes && codes->isArray()) codes = codes->a.size() == 1 ? &codes->a[0] : nullptr;
          return position == 1 && mse(codes);
        }
        if (const auto* mods = body.get("modifications")) for (const auto& mod : mods->a) {
          const auto* type = Json::absent(mod.get("ptmType")) ? mod.get("modificationType") : mod.get("ptmType");
          const auto* pos = Json::absent(mod.get("ptmPosition")) ? mod.get("basePosition") : mod.get("ptmPosition");
          if (mse(type) && jsToNumber(pos) == position) return true;
        }
      }
      return false;
    };
    for (size_t i = 0; i < pairs->a.size(); ++i) {
      auto end = [&](const Json& v) -> Endpoint {
        auto chain = string(&v.a.at(0), "bond chain");
        const int position = integer(v.a.at(1), "bond residue", 1);
        const int residue = numbered(job, "residueNumbering", chain, position);
        auto atom = string(&v.a.at(2), "bond atom");
        if (atom == "SE" && convertedMse(chain, position, residue)) atom = "SD";
        return {chain, residue, atom};
      };
      const auto key = edge(end(pairs->a[i].a.at(0)), end(pairs->a[i].a.at(1)));
      std::pair<std::string,std::string> metadata{Json::absent(types) ? "covale" : types->a.at(i).s,
                                               Json::absent(orders) ? "?" : orders->a.at(i).s};
      if (declared.count(key) && declared.at(key) != metadata) throw std::runtime_error("Conflicting input bond metadata");
      declared[key] = metadata;
    }
  }
  if (predicted.count("struct_conn")) {
    // Ordinary polymer links are implicit in the sequence. Use job positions,
    // not authored-number adjacency; nonconsecutive and cyclic links remain.
    // Structural neighbors can span crop gaps: only declared edges become implicit.
    const auto* topology = job.get("_bondsAreTopology");
    std::set<Edge> backbone;
    for (const auto& entry : job.get("sequences")->a) {
      const auto& [kind, body] = entry.o.at(0);
      if (kind != "protein" && kind != "rna" && kind != "dna") continue;
      const auto* sequence = body.get("sequence");
      if (!sequence || !sequence->isString()) continue;
      for (const auto& chain : chainIdsOf(body)) for (size_t i = 1; i < sequence->s.size(); ++i)
        backbone.insert(edge({chain, numbered(job, "residueNumbering", chain, i), kind == "protein" ? "C" : "O3'"},
                             {chain, numbered(job, "residueNumbering", chain, i+1), kind == "protein" ? "N" : "P"}));
    }
    auto& links = predicted.at("struct_conn");
    const size_t n = links.at("id").size();
    if (!links.count("pdbx_value_order")) links["pdbx_value_order"].assign(n, "?");
    std::set<std::string> kinds;
    std::vector<size_t> keep;
    for (size_t i = 0; i < n; ++i) {
      const auto a = endpoint(links, "ptnr1_", i), b = endpoint(links, "ptnr2_", i);
      if (!atoms.count(a) || !atoms.count(b)) throw std::runtime_error("Emitted bond refers to absent atoms");
      auto it = declared.find(edge(nativeEndpoint(a), nativeEndpoint(b)));
      if (it == declared.end()) it = declared.find(edge(a,b));
      if (it != declared.end()) {
        auto& type = links.at("conn_type_id")[i]; auto& order = links.at("pdbx_value_order")[i];
        const auto& [kind, expected] = it->second;
        if (type == "covale" && kind == "metalc" && absent(order)) type = "metalc";
        if (type != kind && !(type == "disulf" && kind == "covale")) throw std::runtime_error("Predicted bond type conflicts with input");
        if (!absent(expected)) {
          std::string current = order;
          std::transform(current.begin(), current.end(), current.begin(), [](unsigned char c) { return std::tolower(c); });
          if (!absent(current) && current != expected) throw std::runtime_error("Predicted bond order conflicts with input");
          order = expected;
        }
      }
      auto& type = links.at("conn_type_id")[i];
      const auto& order = links.at("pdbx_value_order")[i];
      if (type == "covale" && backbone.count(edge(a,b)) && (absent(order) || upper(order) == "SING") &&
          (!topology || !topology->b || it != declared.end())) continue;
      auto cysteineSulfur = [&](const Endpoint& atom) {
        return std::get<2>(atom) == "SG" && at(sites, "label_comp_id", atoms.at(atom)) == "CYS" &&
               at(sites, "type_symbol", atoms.at(atom)) == "S";
      };
      if (type == "covale" && cysteineSulfur(a) && cysteineSulfur(b) && (absent(order) || upper(order) == "SING"))
        type = "disulf";
      keep.push_back(i);
      kinds.insert(type);
    }
    for (auto& [name, values] : links) {
      std::vector<std::string> selected;
      for (size_t i : keep) selected.push_back(values.at(i));
      values = std::move(selected);
    }
    if (keep.empty()) predicted.erase("struct_conn");
    // Keep any pre-existing type definitions, adding only types now present.
    if (!kinds.empty()) {
      auto& type = predicted["struct_conn_type"];
      auto& known = type["id"];
      for (const auto& k : kinds) if (std::find(known.begin(), known.end(), k) == known.end()) {
        for (auto& [col, vals] : type) if (col != "id") vals.push_back("?");
        known.push_back(k);
      }
    }
  }
  if (const auto* user = job.get("userCCD"); user && user->isString()) {
    std::set<std::string> present(sites.at("label_comp_id").begin(), sites.at("label_comp_id").end());
    std::vector<size_t> starts;
    const auto& text = user->s;
    for (size_t p = 0; p < text.size();) {
      if (text.compare(p, 5, "data_") == 0) starts.push_back(p);
      auto next = text.find('\n', p); p = next == std::string::npos ? text.size() : next+1;
    }
    for (size_t b = 0; b < starts.size(); ++b) {
      auto block = cif(text.substr(starts[b], (b+1 < starts.size() ? starts[b+1] : text.size()) - starts[b]));
      if (!block.count("chem_comp")) continue;
      const auto code = at(block.at("chem_comp"), "id", 0);
      if (!present.count(code)) continue;
      if (block.at("chem_comp").at("id").size() != 1)
        throw std::runtime_error("Expected one _chem_comp.id per userCCD block");
      for (const auto* cat : {"chem_comp", "chem_comp_atom", "chem_comp_bond"}) {
        if (!block.count(cat)) continue;
        auto& replacement = block.at(cat);
        const auto id = std::string(cat) == "chem_comp" ? "id" : "comp_id";
        // A single-component block can leave the parent ID implicit in its atom and bond loops.
        const size_t rows = replacement.begin()->second.size();
        if (!replacement.count(id)) replacement[id].assign(rows, code);
        for (const auto& owner : replacement.at(id))
          if (owner != code) throw std::runtime_error(std::string(cat) + ".comp_id conflicts with _chem_comp.id " + code);
        auto& target = predicted[cat];
        std::set<std::string> columns;
        for (const auto& [k,v] : target) columns.insert(k);
        for (const auto& [k,v] : replacement) {
          if (v.size() != rows) throw std::runtime_error(std::string("Ragged userCCD category ") + cat);
          columns.insert(k);
        }
        Category merged;
        size_t old = target.count(id) ? target.at(id).size() : 0;
        for (size_t i = 0; i < old; ++i) if (target.at(id)[i] != code)
          for (const auto& k : columns) merged[k].push_back(at(target, k, i));
        for (size_t i = 0; i < rows; ++i)
          for (const auto& k : columns) merged[k].push_back(at(replacement, k, i));
        target = std::move(merged);
      }
    }
  }
}

inline Json mean(const std::vector<const Json*>& vals, double scale = 1) {
  if (vals.empty()) return {};
  double sum = 0;
  for (const auto* v : vals) { if (!v->isNumber() || !std::isfinite(v->n)) return {}; sum += v->n; }
  return number(std::round(sum / vals.size() / scale * 10000) / 10000);
}
inline void aggregate(Json& summary, const Json& full, bool hasConfidence) {
  std::vector<std::string> chains;
  const auto& tokens = full.get("token_chain_ids")->a;
  for (const auto& c : tokens) if (std::find(chains.begin(), chains.end(), c.s) == chains.end()) chains.push_back(c.s);
  field(summary, "chain_ids") = array();
  for (const auto& c : chains) field(summary, "chain_ids").a.push_back(value(c));
  for (const auto* k : {"chain_plddt", "chain_pae", "chain_pair_pae", "overall_plddt", "overall_pae"}) field(summary, k) = {};
  if (!hasConfidence) {
    for (const auto* k : {"chain_pair_pae_min", "chain_pair_iptm", "chain_ptm", "chain_iptm"}) field(summary, k) = {};
    return;
  }
  const auto &atomChains = full.get("atom_chain_ids")->a, &plddts = full.get("atom_plddts")->a;
  const auto* pae = full.get("pae");
  if (!pae || !pae->isArray() || pae->a.size() != tokens.size() || plddts.size() != atomChains.size())
    throw std::runtime_error("Confidence arrays do not match their atom/token identities");
  auto finishMean = [](double sum, size_t cnt, bool ok, double scale = 1) -> Json {
    if (!ok || cnt == 0) return {};
    return number(std::round(sum / (double)cnt / scale * 10000) / 10000);
  };
  {
    double sum = 0; bool ok = true;
    for (const auto& p : plddts) {
      if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
      sum += p.n;
    }
    field(summary, "overall_plddt") = finishMean(sum, plddts.size(), ok, 100);
  }
  {
    double sum = 0; size_t cnt = 0; bool ok = true;
    for (const auto& row : pae->a) {
      if (!row.isArray() || row.a.size() != tokens.size()) throw std::runtime_error("PAE must be a square token array");
      if (ok) {
        for (const auto& p : row.a) {
          if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
          sum += p.n;
          ++cnt;
        }
      }
    }
    field(summary, "overall_pae") = finishMean(sum, cnt, ok);
  }
  std::unordered_map<std::string_view, size_t> chainIdx;
  chainIdx.reserve(chains.size());
  for (size_t c = 0; c < chains.size(); ++c) chainIdx[chains[c]] = c;
  std::vector<std::vector<size_t>> chainAtoms(chains.size()), chainTokens(chains.size());
  for (size_t i = 0; i < atomChains.size(); ++i) {
    auto it = chainIdx.find(atomChains[i].s);
    if (it != chainIdx.end()) chainAtoms[it->second].push_back(i);
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    auto it = chainIdx.find(tokens[i].s);
    if (it != chainIdx.end()) chainTokens[it->second].push_back(i);
  }
  Json chainPlddt = array(), chainPae = array(), pair = array();
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    {
      double sum = 0; bool ok = true;
      for (size_t idx : chainAtoms[ci]) {
        const auto& p = plddts[idx];
        if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
        sum += p.n;
      }
      chainPlddt.a.push_back(finishMean(sum, chainAtoms[ci].size(), ok, 100));
    }
    Json row = array();
    const auto& ti = chainTokens[ci];
    for (size_t cj = 0; cj < chains.size(); ++cj) {
      const auto& tj = chainTokens[cj];
      double sum = 0; size_t cnt = 0; bool ok = true;
      for (size_t i : ti) {
        const auto& paeRow = pae->a[i].a;
        for (size_t j : tj) {
          const auto& p = paeRow[j];
          if (!p.isNumber() || !std::isfinite(p.n)) { ok = false; break; }
          sum += p.n;
          ++cnt;
        }
        if (!ok) break;
      }
      row.a.push_back(finishMean(sum, cnt, ok));
    }
    chainPae.a.push_back(row.a[pair.a.size()]); pair.a.push_back(std::move(row));
  }
  field(summary, "chain_plddt") = std::move(chainPlddt); field(summary, "chain_pae") = std::move(chainPae); field(summary, "chain_pair_pae") = std::move(pair);
}

inline bool optionalTerminalOxt(const Block& source, size_t row, const Json& job,
                                const rfd4p::cif::AtomSite& atoms, const std::vector<rfd4p::cif::Bond>& bonds) {
  const auto& sites = source.at("atom_site");
  const auto [chain, residue, atom] = endpoint(sites, "", row);
  const auto aa = aminoAcids().find(at(sites, "label_comp_id", row));
  if (atom != "OXT" || at(sites, "type_symbol", row) != "O" || aa == aminoAcids().end() ||
      !absent(at(sites, "pdbx_PDB_ins_code", row))) return false;
  for (const auto& entry : job.get("sequences")->a) {
    const auto* protein = entry.get("protein");
    if (!protein) continue;
    const auto* id = protein->get("id");
    bool matches = id->isString() && id->s == chain;
    if (id->isArray()) for (const auto& v : id->a) matches |= v.s == chain;
    if (!matches) continue;
    const auto sequence = string(protein->get("sequence"), "sequence");
    const int last = (int)sequence.size();
    if (!last || sequence.back() != aa->second || numbered(job, "residueNumbering", chain, last) != residue) return false;
    if (const auto* mods = protein->get("modifications")) for (const auto& mod : mods->a) {
      const auto* position = mod.get("ptmPosition");
      if (!position) throw std::runtime_error("Modification lacks ptmPosition");
      if (integer(*position, "ptmPosition", 1) == last) return false;
    }
    if (const auto* pairs = job.get("bondedAtomPairs")) for (const auto& pair : pairs->a)
      for (int end = 0; end < 2; ++end) {
        const auto& a = pair.a.at(end).a; const auto& b = pair.a.at(1-end).a;
        if (a.at(0).s == chain && a.at(1).n == last && a.at(2).s == "OXT" &&
            (b.at(0).s != chain || b.at(1).n != last)) return false;
      }
    const auto selected = std::find(atoms.selected.begin(), atoms.selected.end(), row);
    if (selected == atoms.selected.end()) return false;
    const int index = (int)(selected - atoms.selected.begin());
    int neighbors = 0;
    for (const auto& bond : bonds) {
      if (bond.u != index && bond.v != index) continue;
      const int other = bond.u == index ? bond.v : bond.u;
      if (bond.type != rfd4p::tables::BT_SINGLE || atoms.atomName[other] != "C" ||
          atoms.chainId[other] != atoms.chainId[index] || atoms.resId[other] != atoms.resId[index]) return false;
      ++neighbors;
    }
    return neighbors == 1;
  }
  return false;
}

inline void restoreAnnotations(Block& predicted, const Block& source, const Json& job) {
  if (!source.count("atom_site")) return;
  const auto& original = source.at("atom_site");
  bool annotated = false;
  for (const auto& [name, vals] : original) annotated |= designAnnotation(name);
  for (const auto& [name, category] : source) annotated |= designAnnotation(name);
  if (!annotated) return;
  auto sourceAtoms = rfd4p::cif::readAtomSite(source);
  rfd4p::cif::deriveChemistry(sourceAtoms, source);
  const auto sourceBonds = structuralBonds(sourceAtoms, source);
  auto& sites = predicted.at("atom_site");
  const size_t oldCount = original.begin()->second.size();
  size_t newCount = sites.at("id").size();
  // A ligand uses either its authored IDs or positions 1..K in source order.
  // Choosing per atom can send both C3 atoms to residue 2 for NAG IDs [2,3].
  struct LigandChain {
    size_t length = 0;
    std::map<int, std::string> native;
    std::map<int, int> positions;
    bool exact = true, ordinal = true;
  };
  std::map<std::string, LigandChain> ligands;
  if (const auto* seqs = job.get("sequences"); seqs && seqs->isArray()) {
    for (const auto& entry : seqs->a) {
      const auto& [kind, body] = entry.o.at(0);
      if (kind != "ligand") continue;
      const auto* codes = body.get("ccdCodes");
      const size_t count = codes && codes->isArray() ? codes->a.size() : 1;
      for (const auto& c : chainIdsOf(body)) ligands[c].length = count;
    }
  }
  std::map<Endpoint, size_t> destination;
  for (size_t i = 0; i < newCount; ++i) {
    const auto key = endpoint(sites, "", i);
    if (!destination.emplace(key, i).second) throw std::runtime_error("Duplicate predicted atom identity");
    auto ligand = ligands.find(std::get<0>(key));
    if (ligand == ligands.end()) continue;
    const auto code = at(sites, "label_comp_id", i);
    const auto entry = ligand->second.native.emplace(std::get<1>(key), code).first;
    if (absent(code) || entry->second != code) throw std::runtime_error("Ambiguous predicted ligand component");
  }
  if (!ligands.empty()) for (size_t i = 0; i < oldCount; ++i) {
    const auto [chain, residue, atom] = endpoint(original, "", i);
    const auto it = ligands.find(chain);
    if (it == ligands.end()) continue;
    auto& ligand = it->second;
    auto& positions = ligand.positions;
    const int position = positions.emplace(residue, (int)positions.size() + 1).first->second;
    const auto code = at(original, "label_comp_id", i);
    const auto& native = ligand.native;
    ligand.exact &= native.count(residue) && native.at(residue) == code;
    ligand.ordinal &= native.count(position) && native.at(position) == code;
  }
  for (const auto& [chain, ligand] : ligands) {
    if (ligand.positions.empty()) continue;
    if (ligand.positions.size() != ligand.length || ligand.native.size() != ligand.length ||
        (!ligand.exact && !ligand.ordinal))
      throw std::runtime_error("Ambiguous ligand residue mapping for annotations on chain " + chain);
    // With repeated components, a permutation of 1..K can fit both conventions.
    if (ligand.exact && ligand.ordinal) for (const auto& [id, position] : ligand.positions)
      if (id != position) throw std::runtime_error("Conflicting ligand numberings for annotations on chain " + chain);
  }
  std::set<Endpoint> seen;
  std::vector<int> mapping(oldCount, -1);
  for (size_t i = 0; i < oldCount; ++i) {
    auto key = endpoint(original, "", i);
    auto ligand = ligands.find(std::get<0>(key));
    if (ligand != ligands.end() && !ligand->second.exact)
      std::get<1>(key) = ligand->second.positions.at(std::get<1>(key));
    if (!seen.insert(key).second) throw std::runtime_error("Ambiguous atom identity for annotation transport");
    const auto found = destination.find(key);
    if (ligand != ligands.end() && found != destination.end()) {
      const auto element = at(original, "type_symbol", i), emitted = at(sites, "type_symbol", found->second);
      if (!absent(element) && !absent(emitted) && upper(element) != upper(emitted))
        throw std::runtime_error("Ligand atom element differs from prediction");
    }
    const auto carbon = destination.find({std::get<0>(key), std::get<1>(key), "C"});
    if (found != destination.end()) mapping[i] = (int)found->second;
    else if (optionalTerminalOxt(source, i, job, sourceAtoms, sourceBonds) && carbon != destination.end() &&
             at(sites, "label_comp_id", carbon->second) == at(original, "label_comp_id", i)) {
      // Preserve the annotation endpoint, not a fabricated atom prediction.
      for (const auto* name : {"B_iso_or_equiv", "occupancy"})
        if (!sites.count(name)) sites[name].assign(newCount, "?");
      size_t next = newCount + 1;
      while (std::find(sites.at("id").begin(), sites.at("id").end(), std::to_string(next)) != sites.at("id").end()) ++next;
      // Use the published residue labels/entity, which may differ from the source.
      // Keep the missing atom within that residue's contiguous atom rows.
      const size_t position = carbon->second + 1;
      for (auto& [name, values] : sites) values.insert(values.begin() + position, values.at(carbon->second));
      for (const auto* name : {"label_atom_id", "auth_atom_id", "type_symbol", "pdbx_formal_charge"})
        if (sites.count(name)) sites.at(name).at(position) = at(original, name, i);
      sites.at("id").at(position) = std::to_string(next);
      for (const auto* name : {"Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"}) sites.at(name).at(position) = "?";
      sites.at("occupancy").at(position) = "0";
      for (auto& [identity, index] : destination) if (index >= position) ++index;
      for (auto& index : mapping) if (index >= (int)position) ++index;
      destination.emplace(key, position);
      mapping[i] = (int)position;
      ++newCount;
    }
  }
  for (const auto& [name, vals] : original) if (designAnnotation(name)) {
    if (vals.size() != oldCount) throw std::runtime_error("Annotation column length differs from source atoms");
    auto& column = sites[name]; column.assign(newCount, "?");
    for (size_t i = 0; i < oldCount; ++i) {
      if (mapping[i] >= 0) column[mapping[i]] = vals[i];
      else if (!absent(vals[i])) throw std::runtime_error("Annotated source atom is absent from prediction: " + name);
    }
  }
  for (const auto& [name, category] : source) if (designAnnotation(name)) {
    Category restored = category;
    bool indexed = false;
    for (auto& [key, vals] : restored) if (key.rfind("idx", 0) == 0) {
      indexed = true;
      for (auto& val : vals) {
        const int index = integer(number(jsNumberOf(val)), "annotation atom index");
        if (index >= (int)oldCount || mapping[index] < 0)
          throw std::runtime_error("Sparse annotation endpoint is absent from prediction: " + name);
        val = std::to_string(mapping[index]);
      }
    }
    if (!indexed) throw std::runtime_error("Annotation category has no atom indices: " + name);
    predicted[name] = std::move(restored);
  }
}

inline std::map<std::string,std::string> mapChains(const std::vector<std::string>& native, const Json& job, const std::string& model) {
  const auto requested = orderedChains(job);
  if (native.size() != requested.size()) throw std::runtime_error("Native output chain count does not match the request");
  std::map<std::string,std::string> chains;
  for (size_t c = 0; c < native.size(); ++c) chains[native[c]] = model == "bioemu2" ? native[c] : requested[c];
  if (model == "bioemu2") for (const auto& id : native)
    if (std::find(requested.begin(), requested.end(), id) == requested.end()) throw std::runtime_error("Unexpected BioEmu chain ID");
  return chains;
}

inline void finalizeOne(const Json& job, const Block* annotationSource, const Json* bioemuRef,
                        const fs::path& output, const std::string& model, const std::string& physicalityMode = "high_quality") {
  auto predicted = cif(read(output));
  const fs::path stem = output.parent_path() / output.stem();
  const fs::path fullPath = stem.string() + "_confidences.json", summaryPath = stem.string() + "_summary_confidences.json";
  auto full = json(read(fullPath)), summary = json(read(summaryPath));
  auto& tokens = field(full, "token_chain_ids");
  if (!tokens.isArray() || tokens.a.empty()) throw std::runtime_error("Native confidence output has no token identities");
  std::vector<std::string> native;
  for (const auto& c : tokens.a) {
    const auto id = string(&c, "token chain");
    if (std::find(native.begin(), native.end(), id) == native.end()) native.push_back(id);
  }
  const auto chains = mapChains(native, job, model);
  publishCif(predicted, job, chains);
  for (auto& c : tokens.a) c.s = chains.at(c.s);
  auto& resids = field(full, "token_res_ids");
  if (!resids.isArray() || resids.a.size() != tokens.a.size()) throw std::runtime_error("Token residue identities have the wrong length");
  if (!af2(model) && model != "bioemu2") for (size_t i = 0; i < resids.a.size(); ++i) {
    const auto& chain = tokens.a[i].s;
    const auto* byChain = job.get("modelResidueNumbering");
    const auto* modelIds = byChain ? byChain->get(chain) : nullptr;
    int id = integer(resids.a[i], "token residue", INT32_MIN), position = id;
    if (modelIds) {
      auto p = std::find_if(modelIds->a.begin(), modelIds->a.end(), [&](const auto& v) { return v.n == id; });
      if (p == modelIds->a.end()) throw std::runtime_error("Token residue absent from prepared input");
      position = (int)(p-modelIds->a.begin()) + 1;
    }
    resids.a[i] = number(numbered(job, "residueNumbering", chain, position));
  }
  const auto& sites = predicted.at("atom_site");
  Json atomChains = array(), plddts = array();
  for (size_t i = 0; i < sites.at("id").size(); ++i) {
    atomChains.a.push_back(value(at(sites, "label_asym_id", i)));
    const auto b = at(sites, "B_iso_or_equiv", i);
    plddts.a.push_back(model == "bioemu2" || absent(b) ? Json{} : number(jsNumberOf(b)));
  }
  field(full, "atom_chain_ids") = atomChains; field(full, "atom_plddts") = plddts;
  aggregate(summary, full, model != "bioemu2");
  Json physicality;
  if (model == "bioemu2") {
    const auto* topology = bioemuRef ? bioemuRef->get("physicality") : nullptr;
    if (!topology) throw std::runtime_error("Native BioEmu2 input lacks expected physicality topology; rebuild its featurizer");
    std::map<Endpoint,bioemu2::physicality::Point> emitted;
    for (size_t i=0;i<sites.at("id").size();++i)
      emitted[endpoint(sites,"",i)]={jsNumberOf(at(sites,"Cartn_x",i)),jsNumberOf(at(sites,"Cartn_y",i)),jsNumberOf(at(sites,"Cartn_z",i))};
    std::vector<bioemu2::physicality::Point> coordinates;
    for (const auto& row:topology->get("atomKeys")->a) {
      const Endpoint key{row.a.at(0).s,integer(row.a.at(1),"physicality residue",INT32_MIN),row.a.at(2).s};
      const auto found=emitted.find(key);
      coordinates.push_back(found==emitted.end()?bioemu2::physicality::Point{NAN,NAN,NAN}:found->second);
    }
    physicality=bioemu2::physicality::check(*topology,coordinates,physicalityMode);
  }
  // Confidence and physicality describe predicted atoms only. An unresolved
  // canonical terminal OXT can still retain its authored annotation endpoint.
  if (annotationSource) restoreAnnotations(predicted, *annotationSource, job);
  // Validate everything before replacing any native output.
  const auto cifText = serialize(predicted), fullText = dump(full), summaryText = dump(summary);
  write(output, cifText); write(fullPath, fullText); write(summaryPath, summaryText);
  if(model=="bioemu2") write(stem.string()+"_physicality.json",dump(physicality));
}

// Finalize a BioEmu2 ensemble sidecar CIF (<stem>_sample-<k>.cif), which has no per-sample confidence JSON.
inline void finalizeCifOnly(const Json& job, const Block* annotationSource, const fs::path& output, const std::string& model) {
  auto predicted = cif(read(output));
  const auto& sites = predicted.at("atom_site");
  std::vector<std::string> native;
  for (const auto& c : sites.at("label_asym_id"))
    if (std::find(native.begin(), native.end(), c) == native.end()) native.push_back(c);
  publishCif(predicted, job, mapChains(native, job, model));
  if (annotationSource) restoreAnnotations(predicted, *annotationSource, job);
  write(output, serialize(predicted));
}

inline void finalize(const fs::path& source, const fs::path& output, const std::string& model, const std::string& physicalityMode = "high_quality") {
  const auto job = json(read(source));
  const auto annPath = source.parent_path() / "annotation_source.cif";
  Block ann;
  const Block* annPtr = nullptr;
  if (fs::exists(annPath)) { ann = cif(read(annPath)); annPtr = &ann; }
  Json bioemuRef;
  const Json* refPtr = nullptr;
  if (model == "bioemu2") { bioemuRef = json(read(source.parent_path() / "confidence.template.json")); refPtr = &bioemuRef; }
  finalizeOne(job, annPtr, refPtr, output, model, physicalityMode);
}

struct PreparedDir {
  fs::path jobPath;
  std::vector<std::string> flags;
  std::vector<int> seeds;
};

// Shared prepare-input directory writer used by both `cf-fetch prepare-input`
// and standalone port commands (`cf-af3 --job=input.cif`).
inline PreparedDir prepareToDir(const fs::path& source, const fs::path& out, const Args& args,
                                const std::string& preparedOut = "") {
  auto prepared = prepare(source, args);
  fs::create_directories(out);
  if (!preparedOut.empty()) {
    if (auto parent = fs::path(preparedOut).parent_path(); !parent.empty()) fs::create_directories(parent);
    auto publicSource = prepared.source;
    if (publicSource.empty()) publicSource["folding_input"] = {
        {"version", {"1"}}, {"mode", {"json"}}, {"json", {dump(prepared.job)}}};
    write(preparedOut, serialize(publicSource));
  }
  PreparedDir info;
  const bool structural = !prepared.source.empty();
  for (const auto& s : prepared.job.get("modelSeeds")->a) info.seeds.push_back(integer(s, "model seed"));
  if (structural) info.flags.push_back("--annotated-topology");
  if (af2(args.option("family"))) {
    std::vector<std::string> unpaired, paired;
    bool hasPaired = false;
    for (auto& entry : field(prepared.job, "sequences").a) {
      if (entry.o[0].first != "protein") throw std::runtime_error("AlphaFold 2 folds protein chains only");
      auto& body = entry.o[0].second;
      const auto* ids = body.get("id");
      const size_t copies = ids->isArray() ? ids->a.size() : 1;
      for (size_t copy = 0; copy < copies; ++copy) {
        const auto index = unpaired.size();
        for (const char* key : {"unpairedMsa", "pairedMsa"}) {
          const auto* msa = body.get(key);
          const bool supplied = msa && msa->isString() && !msa->s.empty();
          const auto text = supplied ? msa->s : ">query\n" + body.get("sequence")->s + "\n";
          const auto path = fs::absolute(out / (std::to_string(index) + "_" + key + ".a3m"));
          write(path, text);
          if (std::string(key) == "unpairedMsa") unpaired.push_back(path.string());
          else { paired.push_back(path.string()); hasPaired |= supplied; }
        }
      }
      erase(body, "unpairedMsa"); erase(body, "pairedMsa");
    }
    auto join = [](const std::vector<std::string>& v) {
      std::string s;
      for (const auto& p : v) {
        if (p.find(',') != std::string::npos) throw std::runtime_error("AF2 MSA paths cannot contain commas");
        s += (s.empty() ? "" : ",") + p;
      }
      return s;
    };
    info.flags.push_back("--a3m=" + join(unpaired));
    if (hasPaired) info.flags.push_back("--paired-a3m=" + join(paired));
  }
  Json flags = array();
  for (const auto& f : info.flags) flags.a.push_back(value(f));
  write(out / "featurise-flags.json", dump(flags));
  info.jobPath = out / "job.json";
  write(info.jobPath, dump(prepared.job));
  // Always overwrite the private reference, including for a later JSON job.
  write(out / "annotation_source.cif", serialize(prepared.source));
  return info;
}

inline bool isDigits(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
}
inline bool isAf3SidecarTail(const std::string& tail) {
  if (tail.rfind("sample", 0) == 0) return isDigits(tail.substr(6));
  if (tail.rfind("seed", 0) == 0) {
    const size_t sep = tail.find("_sample", 4);
    return sep != std::string::npos && isDigits(tail.substr(4, sep - 4)) && isDigits(tail.substr(sep + 7));
  }
  return false;
}
inline bool isBioemuSidecarTail(const std::string& tail) {
  return tail.rfind("sample-", 0) == 0 && isDigits(tail.substr(7));
}

// Finalize the primary output CIF plus any multi-sample/multi-seed sidecar CIFs
// in a single pass, parsing job.json and annotation_source.cif once.
inline void finalizeAll(const fs::path& jobPath, const fs::path& output, const std::string& model,
                        const std::string& physicalityMode = "high_quality") {
  const auto job = json(read(jobPath));
  const auto annPath = jobPath.parent_path() / "annotation_source.cif";
  Block ann;
  const Block* annPtr = nullptr;
  if (fs::exists(annPath)) { ann = cif(read(annPath)); annPtr = &ann; }
  Json bioemuRef;
  const Json* refPtr = nullptr;
  if (model == "bioemu2") { bioemuRef = json(read(jobPath.parent_path() / "confidence.template.json")); refPtr = &bioemuRef; }
  finalizeOne(job, annPtr, refPtr, output, model, physicalityMode);
  const fs::path dir = output.parent_path().empty() ? fs::path(".") : output.parent_path();
  const std::string prefix = output.stem().string() + "_";
  if (!fs::exists(dir)) return;
  std::vector<fs::path> sidecars;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string fname = entry.path().filename().string();
    if (fname.rfind(prefix, 0) != 0 || entry.path().extension() != ".cif") continue;
    const std::string tail = fname.substr(prefix.size(), fname.size() - prefix.size() - 4);
    // (only this fold's: a sample file older than the job this fold was prepared from is a previous run's, and finalising
    // it again would renumber its residues a second time or refuse after a fold that succeeded)
    if ((model == "bioemu2" ? isBioemuSidecarTail(tail) : isAf3SidecarTail(tail))
        && fs::last_write_time(entry.path()) >= fs::last_write_time(jobPath))
      sidecars.push_back(entry.path());
  }
  std::sort(sidecars.begin(), sidecars.end());
  for (const auto& sc : sidecars) {
    if (model == "bioemu2") finalizeCifOnly(job, annPtr, sc, model);
    else finalizeOne(job, annPtr, refPtr, sc, model, physicalityMode);
  }
}
}  // namespace lf::input
