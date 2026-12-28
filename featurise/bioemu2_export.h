// bioemu2/export_input.mjs, natively: BioEmu2's input for the CUDA port - shared/bioemu2/featurise.js's features
// (bioemu2_features.h, byte for byte the JavaScript's) in af3's model.idx/model.bin format, with pdb.template and
// confidence.template.json beside them. Every convention is documented in the JavaScript; this transcribes.
//
//   bioemu2-featurise <out dir> (--job=<AF3 job.json> | --sequence=<SEQ>[:<SEQ>...]) [--mode=structure|equilibrium]
//                     [--contacts=<contacts.json>] [--propagate-from=<pdb|cif>] [--lag-ns=1] [--propagation-steps=1]
//                     [--a3m=<merged.a3m> | --a3m=<a.a3m>,<b.a3m>,...] [--paired-a3m=...] [--ccd=<components.cif>]
//
// (--ccd is this side's alone: the worker's offline dictionary. The JavaScript reads the fixtures, then the cache.)
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "bioemu2_features.h"
#include "af3_export.h"
#include "inchi_order.h"   // (BioEmu2's SMILES ligand: the InChI round trip)
#include "bioemu2_steering.h"
#include "bioemu2_physicality.h"
#include "entries.h"
#include "fetch.h"
#include "jsmath.h"
#include "pdb.h"

namespace lf {

struct Bioemu2Export { Entries entries; std::string pdb, confidence, said; };

namespace bioemu2x {

// splitA3mByChains (shared/bioemu2/inputs.js)
inline std::vector<std::string> splitA3mByChains(const std::string& a3m, const std::vector<int>& lengths) {
  std::vector<std::string> texts(lengths.size());
  if (lengths.empty()) return texts;
  size_t used = 0;
  bioemu2::detail::forEachA3mRecord(a3m, [&](const std::string& header, const std::string& row) {
    for (auto& text : texts) text += header + "\n";
    size_t chain = 0;
    int column = 0;
    for (char c : row) {
      if (!bioemu2::detail::a3mInsertion(c)) {
        while (chain < lengths.size() - 1 && column >= lengths[chain]) { chain += 1; column = 0; }
        column += 1;
      }
      texts[chain] += c;
    }
    for (auto& text : texts) text += '\n';
    used = std::max(used, chain + 1);
  });
  // A one-copy homomer omits whole chains. A missing piece in just one
  // record must remain an empty row so it fails the width check.
  for (size_t i = used; i < texts.size(); ++i) texts[i].clear();
  return texts;
}

// smilesTemplates (shared/bioemu2/inputs.js): BioEmu2's template (af3-any-model's smiles_template) - the molecule
// RDKit's InChI round trip returns, MolFromInchi(MolToInchi(MolFromSmiles)), in InChI's canonical atom order with its
// normalised charges and bonds, named as smiles_template names it (inchi_order.h, held to RDKit and to af3-any-model's own
// template) - on this port's conformer, each round-trip atom at its SMILES atom (`order`), centred. BioEmu2 embeds an
// unseeded RDKit conformer, a random draw no port reproduces.
inline bioemu2::Template smilesTemplate(const std::string& smiles) {
  Component c = chem::smilesComponent(smiles, "LIG");
  const chem::inchi::RoundTrip trip = chem::inchi::inchiRoundTrip(smiles);
  bioemu2::Template t;
  t.names = trip.bioemu2.names;
  t.element = trip.bioemu2.element;
  t.charge.assign(trip.bioemu2.charge.begin(), trip.bioemu2.charge.end());   // (the template keeps charges as doubles)
  std::vector<const CompAtom*> placed;
  // (the round trip's order counts a [H] that RDKit keeps, as in [H]/N=C, which the component has merged)
  std::vector<int> componentAtom;
  int at = 0;
  for (auto& a : chem::parseSmiles(smiles, true).atoms)
    componentAtom.push_back(at < (int)c.atoms.size() && c.atoms[at].element == a.element ? at++ : -1);
  for (size_t i = 0, k = 0; i < trip.atoms.size(); ++i) {
    if (trip.atoms[i].element == 1) continue;
    const int from = trip.order[i] < 0 ? -1 : componentAtom[trip.order[i]];
    if (from < 0 || from >= (int)c.atoms.size() || c.atoms[from].element != trip.bioemu2.element[k])
      throw std::runtime_error("BioEmu2: SMILES " + smiles + ": the InChI round trip's atom " + std::to_string(i) +
                               " has no matching SMILES atom");
    placed.push_back(&c.atoms[from]);
    ++k;
  }
  double n = (double)placed.size(), mean[3] = {0, 0, 0};
  for (auto* a : placed) { mean[0] += a->x / n; mean[1] += a->y / n; mean[2] += a->z / n; }
  for (auto* a : placed) {
    t.coords.push_back((float)(a->x - mean[0]));
    t.coords.push_back((float)(a->y - mean[1]));
    t.coords.push_back((float)(a->z - mean[2]));
  }
  for (auto& b : trip.bioemu2.bonds) t.bonds.push_back({b.first, b.second});
  return t;
}

// Keep the original atom records until a complete mapping has been chosen. Comparing
// their identities (even for coincident atoms) makes ambiguity independent of row order.
struct FrameAtom {
  std::array<std::string, 3> xyz;
  std::string alt;
  bool duplicate = false;
};
struct FrameResidue {
  std::string component;
  bool hetero;
  std::optional<int> labelSeq;
  std::map<std::string, FrameAtom> atoms;
};
struct FrameChain {
  using Number = std::optional<int>;
  using Index = std::map<int, std::vector<const FrameResidue*>>;
  Index auth, label;
  std::map<std::tuple<Number, Number, std::string, std::string, bool>, FrameResidue> residues;

  void add(Number authSeq, Number labelSeq, const std::string& insertion, const std::string& comp, bool hetero,
           const std::string& name, const std::string& alt, const std::array<std::string, 3>& xyz) {
    auto [it, fresh] = residues.try_emplace({authSeq, labelSeq, insertion, comp, hetero},
                                            FrameResidue{comp, hetero, labelSeq, {}});
    auto& residue = it->second;
    if (fresh) {
      if (authSeq) auth[*authSeq].push_back(&residue);
      if (labelSeq) label[*labelSeq].push_back(&residue);
    }
    auto [atom, inserted] = residue.atoms.emplace(name, FrameAtom{xyz, alt, false});
    if (!inserted) {
      if (atom->second.alt == alt) atom->second.duplicate = true;
      else if (alt.empty() || (!atom->second.alt.empty() && atom->second.alt != "A" && alt == "A"))
        atom->second = FrameAtom{xyz, alt, false};
    }
  }
};

inline FrameChain::Number frameNumber(const std::string& s) {
  if (s.empty()) return {};
  char* end = nullptr;
  long n = std::strtol(s.c_str(), &end, 10);
  if (end != s.data() + s.size() || n < std::numeric_limits<int>::min() || n > std::numeric_limits<int>::max()) return {};
  return (int)n;
}

// One source per (auth_asym_id, label_asym_id) pair. In particular several distinct
// label chains can share an author ID, e.g. a protein and its ligands.
using FrameSources = std::map<std::pair<std::string, std::string>, FrameChain>;
inline FrameSources readFrame(const std::string& path, bool& cif) {
  const auto text = readFile(path);
  cif = text.find("data_") != std::string::npos && text.find("_atom_site.") != std::string::npos;
  FrameSources sources;
  if (cif) {
    const auto site = loopOf(text, "_atom_site");
    auto col = [&](const std::string& name) {
      auto it = std::find(site.columns.begin(), site.columns.end(), name);
      return it == site.columns.end() ? -1 : (int)(it - site.columns.begin());
    };
    for (auto axis : {"Cartn_x", "Cartn_y", "Cartn_z"})
      if (col(axis) < 0) throw std::runtime_error(path + " lacks _atom_site." + axis);
    const int group = col("group_PDB"), atom = col("label_atom_id"), ins = col("pdbx_PDB_ins_code");
    const int alt = col("label_alt_id");
    const int auth = col("auth_asym_id"), label = col("label_asym_id");
    const int authSeq = col("auth_seq_id"), labelSeq = col("label_seq_id");
    const int comp = col("label_comp_id"), authComp = col("auth_comp_id");
    const int x = col("Cartn_x"), y = col("Cartn_y"), z = col("Cartn_z");
    for (const auto& row : site.rows) {
      auto at = [&](int i) { return i < 0 || row[i] == "." || row[i] == "?" ? std::string() : row[i]; };
      if (group >= 0 && at(group) != "ATOM" && at(group) != "HETATM") continue;
      sources[{at(auth), at(label)}].add(frameNumber(at(authSeq)), frameNumber(at(labelSeq)), at(ins),
          at(comp).empty() ? at(authComp) : at(comp), at(group) == "HETATM", at(atom), at(alt),
          {row[x], row[y], row[z]});
    }
  } else {
    for (const auto& line : splitLines(text)) {
      const bool het = line.compare(0, 6, "HETATM") == 0;
      if (!het && line.compare(0, 6, "ATOM  ") != 0) continue;
      auto field = [&](size_t start, size_t width) {
        return start + width <= line.size() ? trimWs(line.substr(start, width)) : std::string();
      };
      // The exporter's five-digit residue numbers occupy the insertion column too.
      bool extended = line.size() > 26 && std::isdigit((unsigned char)line[26]);
      sources[{field(21, 1), ""}].add(frameNumber(field(22, extended ? 5 : 4)), {}, extended ? "" : field(26, 1),
          field(17, 3), het, field(12, 4), field(16, 1), {field(30, 8), field(38, 8), field(46, 8)});
    }
  }
  return sources;
}

struct FrameTarget {
  int output;
  std::string component;
  std::vector<std::string> atoms;
};
using FrameTargets = std::map<int, FrameTarget>;
using FrameMatch = std::map<int, const FrameResidue*>;

// Try a single numbering convention for every atom of this chain. A residue must
// supply all its own atoms, including modified polymer components written as HETATM.
inline FrameMatch matchFrameChain(const FrameTargets& targets, const FrameChain::Index& index, bool positional,
                                  bool& ambiguous) {
  FrameMatch match;
  std::set<const FrameResidue*> usedResidues;
  std::set<int> usedLabels;
  bool multiple = false;
  for (const auto& [r, target] : targets) {
    const int number = positional ? r : target.output;
    auto found = index.find(number);
    if (found == index.end()) return {};
    const FrameResidue* selected = nullptr;
    for (auto* residue : found->second) {
      // Minimal ATOM loops may omit the component. HETATM always requires a positive match.
      if (residue->hetero && (target.component.empty() || residue->component.empty())) continue;
      if (!target.component.empty() && !residue->component.empty() && residue->component != target.component) continue;
      if (!std::all_of(target.atoms.begin(), target.atoms.end(),
                       [residue](const std::string& name) { return residue->atoms.count(name); })) continue;
      if (selected) multiple = true;
      selected = residue;
    }
    if (!selected) return {};
    // Distinct target positions must map to distinct physical residues (including by mmCIF label_seq_id).
    if (!usedResidues.insert(selected).second) return {};
    if (selected->labelSeq && !usedLabels.insert(*selected->labelSeq).second) return {};
    match[r] = selected;
  }
  ambiguous |= multiple;
  return match;
}

template <typename OutputResidue>
inline std::vector<float> propagationFrame(const std::string& path, const bioemu2::Features& F,
                                           const OutputResidue& outputResidue,
                                           const std::map<std::string, std::string>& chainLetter = {}) {
  bool cif;
  const auto sources = readFrame(path, cif);
  std::map<std::string, FrameTargets> targets;
  for (size_t i = 0; i < F.atomKeys.size(); ++i) {
    const auto& [chain, r, name] = F.atomKeys[i];
    auto& target = targets[chain][r];
    if (target.atoms.empty()) {
      target.output = outputResidue(chain, r);
      // PDB output above three characters is truncated by the exporter.
      if (!F.labels.empty()) target.component = cif ? F.labels.at(i) : F.labels.at(i).substr(0, 3);
    }
    target.atoms.push_back(name);
  }

  // A namespace is a candidate only if it covers the entire job bijectively.
  // Never mix an author's match for one chain with a label match for another.
  std::map<std::string, FrameMatch> chosen;
  std::string failure;
  for (bool byLabel : {false, true}) {
    if (byLabel && !cif) break;
    std::map<std::string, FrameMatch> mapping;
    std::set<std::pair<bool, std::string>> usedChains;
    bool ambiguous = false;
    for (const auto& [chain, positions] : targets) {
      auto letter = chainLetter.find(chain);
      const auto& id = !cif && letter != chainLetter.end() ? letter->second : chain;
      FrameMatch best;
      std::pair<bool, std::string> sourceId;
      for (const auto& [ids, source] : sources) {
        if ((byLabel ? ids.second : ids.first) != id) continue;
        // With just one residue-number column (including PDB), try both
        // conventions on that column. Otherwise pair auth with output and label with position.
        for (bool positional : {false, true}) {
          const bool labelSeq = source.auth.empty() || (positional && !source.label.empty());
          auto match = matchFrameChain(positions, labelSeq ? source.label : source.auth, positional, ambiguous);
          if (match.empty()) continue;
          if (!best.empty() && best != match) ambiguous = true;
          best = std::move(match);
          sourceId = {!ids.second.empty(), ids.second.empty() ? ids.first : ids.second};
        }
      }
      if (best.empty() || !usedChains.insert(sourceId).second) {
        failure += (byLabel ? " label" : cif ? " auth" : " PDB") + std::string(" chain ") + chain
                 + (best.empty() ? " missing or incomplete" : " reuses a source chain");
        break;
      }
      mapping.emplace(chain, std::move(best));
    }
    if (mapping.size() != targets.size()) continue;
    if (ambiguous || (!chosen.empty() && chosen != mapping))
      throw std::runtime_error(path + " has ambiguous chain or residue mappings for this input");
    chosen = std::move(mapping);
  }
  if (chosen.empty())
    throw std::runtime_error(path + " lacks a complete one-to-one atom mapping for this input:" + failure);

  std::vector<float> flat;
  flat.reserve(F.atomKeys.size() * 3);
  for (const auto& [chain, r, name] : F.atomKeys) {
    const auto& atom = chosen.at(chain).at(r)->atoms.at(name);
    const auto key = chain + ":" + std::to_string(targets.at(chain).at(r).output) + ":" + name;
    if (atom.duplicate) throw std::runtime_error(path + " has ambiguous duplicate atom " + key);
    for (int axis = 0; axis < 3; ++axis) {
      const auto s = trimWs(atom.xyz[axis]);
      const double value = s.empty() || s.find_first_not_of("0123456789+-.eE") != std::string::npos
                         ? NAN : lf::jsNumberOf(s);
      if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        throw std::runtime_error(path + " has invalid Cartn_" + "xyz"[axis] + " coordinate for " + key);
      flat.push_back((float)value);
    }
  }
  return flat;
}

using bioemu2::jsonQuote;

inline std::string fixed3(double v) { char b[64]; snprintf(b, sizeof b, "%.3f", v); return b; }
inline std::string bxPadStart(const std::string& s, size_t n) { return s.size() >= n ? s : std::string(n - s.size(), ' ') + s; }
inline std::string bxPadEnd(const std::string& s, size_t n) { return s.size() >= n ? s : s + std::string(n - s.size(), ' '); }

}  // namespace bioemu2x

inline Bioemu2Export exportBioemu2(const Args& args) {
  using namespace bioemu2x;
  Bioemu2Export out;
  std::string jobPath = args.option("job"), sequence = args.option("sequence");
  if (args.positional.empty() || (jobPath.empty() && sequence.empty()))
    throw std::runtime_error("usage: bioemu2-featurise <out dir> --job=<job.json> | --sequence=<SEQ>[:<SEQ>...]"
                             " [--mode=structure|equilibrium] [--contacts=<json>] [--propagate-from=<pdb|cif>] [--lag-ns=1]"
                             " [--propagation-steps=1] [--a3m=...] [--paired-a3m=...] [--max-msa=4092]");
  Json json;
  if (!jobPath.empty()) json = parseJson(readFile(jobPath));
  else {
    std::string text = "{\"sequences\":[";
    size_t i = 0, at = 0;
    while (true) {
      size_t colon = sequence.find(':', at);
      std::string s = upper(sequence.substr(at, colon == std::string::npos ? std::string::npos : colon - at));
      text += std::string(i ? "," : "") + "{\"protein\":{\"id\":" + jsonQuote(bioemu2::chainLetterAt((int)i)) + ",\"sequence\":" + jsonQuote(s) + "}}";
      ++i;
      if (colon == std::string::npos) break;
      at = colon + 1;
    }
    json = parseJson(text + "]}");
  }
  bioemu2::Job job = bioemu2::jobFromAf3Json(json, !args.option("a3m").empty(), !args.option("paired-a3m").empty());
  // (--propagate-from implies equilibrium mode)
  const bool propagating = !args.option("propagate-from").empty();
  std::string mode = args.option("mode", propagating ? "equilibrium" : "structure");
  if (propagating && mode != "equilibrium") throw std::runtime_error("--propagate-from samples in equilibrium mode, not --mode=" + mode);
  if (mode != "structure" && mode != "equilibrium") throw std::runtime_error("--mode=" + mode + ": structure or equilibrium");

  // the components: the job's userCCD, standard/crosslinkers, fixtures, a local dictionary (--ccd), else RCSB cache
  std::map<std::string, std::string> user = job.userCcd;
  std::string fixtures = fetch::home() + "/tools/fixtures/ccd", dictionary = args.option("ccd");
  std::map<std::string, std::string> cache;
  bioemu2::CcdReader ccd = [user, fixtures, dictionary, cache](const std::string& raw) mutable {
    std::string code = upper(raw);
    auto u = user.find(code);
    if (u != user.end()) return u->second;
    auto& standard = standardComponentTexts();
    auto s = standard.find(code);
    if (s != standard.end()) return s->second;
    if (const std::string* bridge = crosslinkerComponent(code)) return *bridge;
    auto c = cache.find(code);
    if (c != cache.end()) return c->second;
    std::string text, path = fixtures + "/" + code + ".cif";
    if (fetch::exists(path)) text = readFile(path);
    else text = dictionary.empty() ? ccdText(code) : ccdFileText(dictionary, code);
    cache[code] = text;
    return text;
  };

  std::map<std::string, bioemu2::Template> smiles;
  for (auto& chain : job.chains)
    if (chain.hasSmiles) smiles[chain.id] = smilesTemplate(chain.smiles);

  // the alignments, as the page hands them over
  std::vector<bioemu2::Chain*> proteins;
  for (auto& c : job.chains) if (c.kind == "protein") proteins.push_back(&c);
  auto alignmentsOf = [&](const std::string& arg, std::vector<std::string>& texts) {
    if (arg.empty()) return false;
    std::vector<std::string> paths = splitNonEmpty(arg, ',');
    if (paths.size() == 1) {
      std::vector<int> lengths;
      for (auto* c : proteins) lengths.push_back((int)c->sequence.size());
      texts = splitA3mByChains(readAlignment(paths[0]), lengths);
    } else {
      if (paths.size() != proteins.size())
        throw std::runtime_error(std::to_string(paths.size()) + " alignments for " + std::to_string(proteins.size())
                                 + " protein chain(s): name one a chain, or one merged");
      for (auto& p : paths) texts.push_back(readAlignment(p));
    }
    return true;
  };
  std::vector<std::string> unpaired, paired;
  bool haveUnpaired = alignmentsOf(args.option("a3m"), unpaired);
  bool havePaired = alignmentsOf(args.option("paired-a3m"), paired);
  if (havePaired && !haveUnpaired) throw std::runtime_error("--paired-a3m needs --a3m beside it");
  if (haveUnpaired) {
    bool merged = splitNonEmpty(args.option("a3m"), ',').size() == 1;
    std::map<std::string, size_t> bySequence;
    std::vector<bool> hasRows(proteins.size(), false);
    for (size_t at = 0; at < proteins.size(); ++at) {     // (a homomer's alignment may be one copy wide: the later pieces are empty)
      hasRows[at] = !bioemu2::detail::a3mRows(unpaired[at]).empty();
      if (hasRows[at]) bySequence.emplace(upper(proteins[at]->sequence), at);
    }
    for (size_t at = 0; at < proteins.size(); ++at) {
      if (merged && !bySequence.count(upper(proteins[at]->sequence)))
        throw std::runtime_error("the merged alignment has no columns for chain " + proteins[at]->id);
      size_t from = merged ? (hasRows[at] ? at : bySequence[upper(proteins[at]->sequence)]) : at;
      size_t fromPaired = !havePaired ? 0 : (merged && bioemu2::detail::a3mRows(paired[at]).empty() ? from : at);
      proteins[at]->hasUnpaired = true;
      proteins[at]->unpairedMsa = unpaired[from];
      proteins[at]->hasPaired = havePaired;
      proteins[at]->pairedMsa = havePaired ? paired[fromPaired] : "";
    }
  }

  std::vector<bioemu2::Contact> contacts;
  std::string contactsPath = args.option("contacts");
  if (!contactsPath.empty()) contacts = bioemu2::parseContacts(parseJson(readFile(contactsPath)));
  // the page's Max MSA, when it overrides BioEmu2's own 4092 rows (shared/bioemu2/featurise.js `maxMsa`)
  int maxMsa = bioemu2::MAX_SEQS;
  if (!args.option("max-msa").empty()) {
    double asked = lf::jsNumberOf(args.option("max-msa"));
    if (!std::isfinite(asked) || !(asked >= 1) || asked > INT32_MAX || asked != std::floor(asked))
      throw std::runtime_error("BioEmu2 Max MSA " + args.option("max-msa") + ": want a whole number of rows");
    maxMsa = (int)asked;
  }
  bioemu2::Features F = bioemu2::featurise(job, ccd, mode, contactsPath.empty() ? nullptr : &contacts, smiles, maxMsa);
  const int T = F.tokens, N = F.atomsPadded;
  const auto numbering = readResidueNumbering(args);
  std::map<std::string, int> polymerAsym;
  int polymer = 0;
  for (auto& chain : job.chains)
    if (chain.kind == "protein" || chain.kind == "rna" || chain.kind == "dna") polymerAsym[chain.id] = ++polymer;
  auto outputResidue = [&](const std::string& chain, int residue) {
    auto c = polymerAsym.find(chain);
    if (c == polymerAsym.end()) return residue;
    auto n = numbering.output.find(c->second);
    return n == numbering.output.end() ? residue : n->second.at(residue - 1);
  };
  // Preserve the original chain origin; only explicit within-chain gaps affect positions.
  for (size_t atom = 0; atom < F.atomKeys.size(); ++atom) {
    const auto& [chain, residue, name] = F.atomKeys[atom];
    auto c = polymerAsym.find(chain);
    if (c == polymerAsym.end()) continue;
    auto n = numbering.model.find(c->second);
    if (n != numbering.model.end())
      F.ints["residue_index"][F.tokenIdxAtAtom[atom]] =
          F.residueIdx[atom] + (n->second.at(residue - 1) - n->second.at(0)) - (residue - 1);
  }

  std::string propagateFrom = args.option("propagate-from");
  double propagationSteps = 1.0;
  if (!args.option("propagation-steps").empty()) {
    const std::string raw = args.option("propagation-steps");
    propagationSteps = lf::jsNumberOf(raw);
    if (!std::isfinite(propagationSteps) || propagationSteps < 1 || propagationSteps > INT32_MAX || propagationSteps != std::floor(propagationSteps))
      throw std::runtime_error("BioEmu2 --propagation-steps=" + raw + ": want a whole number >= 1");
  }
  std::vector<float> x0;
  if (!propagateFrom.empty()) {
    const std::string rawLag = args.option("lag-ns", "1");
    const double lagNs = lf::jsNumberOf(rawLag);
    if (!std::isfinite(lagNs) || !(lagNs > 0))
      throw std::runtime_error("BioEmu2 --lag-ns=" + rawLag + ": want a positive finite number");
    static const std::string PROPAGATE_CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::map<std::string, std::string> letterOf;
    for (size_t c = 0; c < job.chains.size(); ++c)
      letterOf[job.chains[c].id] = job.chains[c].id.size() == 1
          ? job.chains[c].id : std::string(1, PROPAGATE_CHAINS[c % PROPAGATE_CHAINS.size()]);
    std::vector<float> flat = propagationFrame(propagateFrom, F, outputResidue, letterOf);
    std::vector<double> asDoubles(flat.begin(), flat.end());
    bioemu2::addPropagation(F, asDoubles, lagNs);
    // Even finite float inputs at opposite extremes can overflow when centred.
    for (float v : F.floats.at("coords_cond"))
      if (!std::isfinite(v)) throw std::runtime_error(propagateFrom + " has overflowing centred coordinates");
    x0.assign((size_t)N * 3, 0.f);
    std::copy(flat.begin(), flat.end(), x0.begin());
  }

  // Compute nValid and optional steering tables before moving tensors out of F into Entries.
  const int S = F.msaRows;
  int nValid = 0;
  {
    const auto& mask = F.ints.at("msa_mask");
    for (int s = 0; s < S; ++s) {
      bool any = false;
      for (int t = 0; t < T; ++t) any = any || mask[(size_t)s * T + t] != 0;
      nValid += any ? 1 : 0;
    }
  }
  bool steering = false;
  std::string stereoPath;
  for (auto& a : args.list) {
    if (a == "--steering") steering = true;
    else if (a.rfind("--steering=", 0) == 0) { steering = true; stereoPath = a.substr(11); }
  }
  bioemu2::SteeringTables steerTables;
  if (steering) {
    if (stereoPath.empty()) {
      const char* home = getenv("HOME");
      stereoPath = std::string(home ? home : ".") + "/.cache/alphafold3/bioemu2/stereo_chemistry.7846769.yaml";
      if (!fetch::exists(stereoPath)) {
        fetch::makeDirs(stereoPath.substr(0, stereoPath.rfind('/')));
        fetch::download("https://raw.githubusercontent.com/microsoft/bioemu2/7846769/src/bioemu2/assets/stereo_chemistry.yaml",
                        stereoPath);
      }
    }
    steerTables = bioemu2::steeringTables(F, bioemu2::parseStereoTables(readFile(stereoPath)), &ccd, 10.0, &job.userCcd);
  }
  const bool needPhysicality = args.has("physicality");

  // the entries, in export_input.mjs's order (move vectors directly into Entries; only retain residue_index if --physicality reads it)
  Entries& E = out.entries;
  for (const char* name : {"res_type", "residue_index", "asym_id", "entity_id", "sym_id", "token_center_atom_index",
                           "token_pad_mask", "method_feature", "pocket_feature", "msa", "msa_paired", "has_deletion", "msa_mask",
                           "element", "name_encoding", "token_idx_at_atom", "ref_space_uid", "atom_pad_mask", "atom_mask"}) {
    if (needPhysicality && std::strcmp(name, "residue_index") == 0) E.i(name, F.ints.at(name));
    else E.i(name, std::move(F.ints.at(name)));
  }
  for (const char* name : {"deletion_mean", "profile", "token_bonds", "contact_threshold", "deletion_value",
                           "template_coords", "charge", "coords_cond"})
    E.t(name, std::move(F.floats.at(name)));
  const auto& cc = F.ints.at("contact_conditioning");
  std::vector<int> cls((size_t)T * T, 0);
  for (size_t p = 0; p < (size_t)T * T; ++p) for (int k = 0; k < 5; ++k) if (cc[p * 5 + k]) cls[p] = k;
  E.i("contact_class", std::move(cls));
  const bool hasX0 = !x0.empty();
  if (hasX0) E.t("x0", std::move(x0));
  // the steering potentials' tables, before hostTables (export_input.mjs's header)
  if (steering) {
    for (const char* name : {"atom_pad_mask", "atom_chain_id", "chain_sizes", "symmetric_chain_index", "interchain_steric_atom_mask",
                             "interchain_bonded_pair_key", "polymer_steric_atom_mask", "polymer_bonded_pair_key",
                             "polymer_local_clash_index", "bond_index", "angle_index", "rdkit_bounds_index",
                             "rdkit_bounds_bond_mask", "rdkit_bounds_angle_mask", "chiral_atom_index", "chiral_atom_orientations",
                             "stereo_bond_index", "stereo_bond_orientations", "planar_bond_index"})
      E.i(std::string("steer/") + name, std::move(steerTables.ints.at(name)));
    for (const char* name : {"atom_vdw_radius", "rdkit_upper_bounds", "rdkit_lower_bounds"})
      E.t(std::string("steer/") + name, std::move(steerTables.floats.at(name)));
    for (const char* name : {"bond_ref", "angle_ref"}) {
      const auto& d = steerTables.doubles.at(name);
      std::vector<int> words(d.size() * 2);
      if (!d.empty()) std::memcpy(words.data(), d.data(), d.size() * 8);
      E.i(std::string("steer/") + name + ".bits", std::move(words));
    }
  }
  // the job's modelSeeds[0] (af3's job.seed): the port folds with it unless --seed (jobFromJson's rule: the first, >= 0)
  if (const Json* seeds = json.get("modelSeeds"); !Json::absent(seeds)) {
    const Json* first = seeds->isArray() ? (seeds->a.empty() ? nullptr : &seeds->a[0]) : seeds;
    if (first) {
      const double v = jsToNumber(first);
      if (!std::isfinite(v) || v < 0) throw std::runtime_error("modelSeeds: " + jsNumber(v) + " is not a seed");
      E.m("job.seed", std::floor(v));
    }
  }
  E.m("meta/tokens", T);
  E.m("meta/atoms", N);
  E.m("meta/real_atoms", F.atoms);
  E.m("meta/msa_rows", S);
  E.m("meta/n_valid_rows", std::max(nValid, 1));
  E.m("meta/mode", mode == "equilibrium" ? 1 : 0);
  E.m("meta/dt", F.dt);
  E.m("meta/is_dynamics_conditioned", F.isDynamicsConditioned ? 1 : 0);
  E.m("meta/propagation_steps", !hasX0 ? 0 : propagationSteps);

  // the structure's records and the output's tokens, in the job's chain order
  std::vector<std::string> chainOrder;
  for (auto& c : job.chains) chainOrder.push_back(c.id);
  std::map<std::string, std::vector<int>> atomsOfChain;
  for (size_t atom = 0; atom < F.atomKeys.size(); ++atom) atomsOfChain[std::get<0>(F.atomKeys[atom])].push_back((int)atom);
  static const std::string CHAIN_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const auto& symbols = elementSymbols();
  std::string pdb;
  std::vector<int> outTokens;
  std::vector<std::string> tokenChainIds;
  std::vector<int> tokenResIds;
  std::string atomMetadata;
  std::map<std::tuple<std::string, int, std::string>, int> atomOrder;
  int serial = 1;
  for (size_t c = 0; c < chainOrder.size(); ++c) {
    const std::string& id = chainOrder[c];
    const bioemu2::Chain& chain = job.chains[c];
    bool polymer = chain.kind == "protein" || chain.kind == "rna" || chain.kind == "dna";
    std::set<int> modified;
    for (auto& m : chain.modifications) modified.insert(m.position);
    std::string letter = id.size() == 1 ? id : std::string(1, CHAIN_CHARACTERS[c % CHAIN_CHARACTERS.size()]);
    int lastToken = -1;
    for (int atom : atomsOfChain[id]) {
      int residue = std::get<1>(F.atomKeys[atom]);
      const std::string& name = std::get<2>(F.atomKeys[atom]);
      int token = F.tokenIdxAtAtom[atom];
      if (token != lastToken) { outTokens.push_back(token); tokenChainIds.push_back(id); tokenResIds.push_back(outputResidue(id, residue)); lastToken = token; }
      bool het = !polymer || modified.count(residue);
      std::string resName = F.labels[atom];
      if (!het && (chain.kind == "dna" || chain.kind == "rna") && resName != "UNK") resName = bxPadStart(resName, 3);
      int z = F.element[atom];
      std::string element = z == 0 ? "X" : (z - 1 < (int)symbols.size() ? symbols[z - 1] : "X");
      std::string symbol = element.size() == 1 ? element : element.substr(0, 1) + [&] {
        std::string r = element.substr(1); for (auto& ch : r) ch = (char)std::tolower((unsigned char)ch); return r; }();
      std::string field = name.size() < 4 && symbol.size() == 1 ? bxPadEnd(" " + name, 4) : bxPadEnd(name, 4).substr(0, 4);
      atomOrder[F.atomKeys[atom]] = (int)atomOrder.size();
      atomMetadata += (atomMetadata.empty() ? "" : ",") + std::string("[") + std::to_string(atom) + "," + jsonQuote(id)
        + "," + std::to_string(outputResidue(id, residue)) + "," + jsonQuote(resName) + "," + jsonQuote(name)
        + "," + jsonQuote(upper(symbol)) + "," + std::to_string(F.molType[atom] + 1) + "," + (het ? "1" : "0") + "]";
      pdb += std::string(het ? "HETATM" : "ATOM  ") + bxPadStart(std::to_string(serial % 100000), 5) + " " + field + " "
           + bxPadStart(resName.substr(0, 3), 3) + " " + letter + bxPadEnd(bxPadStart(std::to_string(outputResidue(id, residue)), 4), 8)
           + bxPadStart(fixed3(std::floor(atom / 1000.0)), 8) + bxPadStart(fixed3(atom % 1000), 8) + bxPadStart(fixed3(0), 8)
           + "  1.00  0.00          " + bxPadStart(upper(symbol), 2) + "\n";
      serial += 1;
    }
    pdb += "TER\n";
  }
  // (every declared bond, a coordination bond's too: the model never read one, the structure states it)
  auto declared = job.bonds;
  declared.insert(declared.end(), job.coordination.begin(), job.coordination.end());
  // ...and a LINK record for each declared bond (a crosslink's two among them), first (export_input.mjs): the native
  // port copies every line that is not an atom record, so the fold's PDB carries them
  {
    std::map<std::string, std::string> letterOf;
    for (size_t c = 0; c < chainOrder.size(); ++c)
      letterOf[chainOrder[c]] = chainOrder[c].size() == 1 ? chainOrder[c] : std::string(1, CHAIN_CHARACTERS[c % CHAIN_CHARACTERS.size()]);
    auto letter = [&](const std::string& id) { auto it = letterOf.find(id); return it == letterOf.end() ? id : it->second; };
    std::vector<std::pair<LinkEnd, LinkEnd>> bonds;
    for (auto& [a, b] : declared)
      bonds.push_back({LinkEnd{letter(a.chain), outputResidue(a.chain, a.residue), a.atom}, LinkEnd{letter(b.chain), outputResidue(b.chain, b.residue), b.atom}});
    std::vector<std::string> records;
    for (size_t at = 0; at < pdb.size();) {
      size_t end = pdb.find('\n', at);
      records.push_back(pdb.substr(at, end - at));
      at = end == std::string::npos ? pdb.size() : end + 1;
    }
    std::string links;
    for (auto& line : pdbLinkRecords(records, bonds)) links += line + "\n";
    pdb = links + pdb;
  }
  out.pdb = pdb + "END\n";
  std::string conf = "{\"tokens\":[";
  for (size_t i = 0; i < outTokens.size(); ++i) conf += (i ? "," : "") + std::to_string(outTokens[i]);
  conf += "],\"token_chain_ids\":[";
  for (size_t i = 0; i < tokenChainIds.size(); ++i) conf += (i ? "," : "") + jsonQuote(tokenChainIds[i]);
  conf += "],\"token_res_ids\":[";
  for (size_t i = 0; i < tokenResIds.size(); ++i) conf += (i ? "," : "") + std::to_string(tokenResIds[i]);
  conf += "],\"atoms\":[" + atomMetadata + "],\"bonds\":[";
  bool firstBond = true;
  for (auto& [a, b] : declared) {
    auto ai = atomOrder.find({a.chain, a.residue, a.atom}), bi = atomOrder.find({b.chain, b.residue, b.atom});
    if (ai == atomOrder.end() || bi == atomOrder.end()) throw std::runtime_error("Output bond references a missing atom");
    conf += std::string(firstBond ? "" : ",") + "[" + std::to_string(ai->second) + "," + std::to_string(bi->second) + "]";
    firstBond = false;
  }
  out.confidence = conf + "]";
  if (needPhysicality) out.confidence += ",\"physicality\":" +
      input::dump(bioemu2::physicality::metadata(F, job, outputResidue));
  out.confidence += "}";
  out.said = std::to_string(T) + " tokens, " + std::to_string(F.atoms) + " atoms (" + std::to_string(N) + " padded), "
           + std::to_string(S) + " MSA rows, " + mode
           + (!hasX0 ? "" : ", propagating " + jsNumber(propagationSteps) + " step(s)") + " -> " + args.positional;
  return out;
}

}  // namespace lf
