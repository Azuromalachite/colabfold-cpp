// Standalone 0-ULP / byte-exact parity, edge-case, and paired ABBA benchmark test for
// featurise/bioemu2_export.h (splitA3mByChains, propagationFrame CIF/PDB, and exportBioemu2).
//
// Compile & run (default < 2 s; pass --bench for paired ABBA timings):
//   g++ -std=c++17 -O2 -ffp-contract=off -pthread -Wall -Wextra featurise/bioemu2_export_perf_parity_test.cpp -ldl -o bioemu2_export_perf_parity_test && ./bioemu2_export_perf_parity_test --bench
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "bioemu2_export.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

// ---- Verbatim unmodified pre-optimization reference implementations (f1f9220) ----
namespace ref {
using namespace lf;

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
  for (size_t i = used; i < texts.size(); ++i) texts[i].clear();
  return texts;
}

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
      if (residue->hetero && (target.component.empty() || residue->component.empty())) continue;
      if (!target.component.empty() && !residue->component.empty() && residue->component != target.component) continue;
      if (!std::all_of(target.atoms.begin(), target.atoms.end(),
                       [residue](const std::string& name) { return residue->atoms.count(name); })) continue;
      if (selected) multiple = true;
      selected = residue;
    }
    if (!selected) return {};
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
      if (!F.labels.empty()) target.component = cif ? F.labels.at(i) : F.labels.at(i).substr(0, 3);
    }
    target.atoms.push_back(name);
  }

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

inline std::string fixed3(double v) { char b[64]; std::snprintf(b, sizeof b, "%.3f", v); return b; }
inline std::string bxPadStart(const std::string& s, size_t n) { return s.size() >= n ? s : std::string(n - s.size(), ' ') + s; }
inline std::string bxPadEnd(const std::string& s, size_t n) { return s.size() >= n ? s : s + std::string(n - s.size(), ' '); }

// A..Z, then AA, AB, ...: frozen here, so the reference names a --sequence input's chains by itself. While both
// sides called bioemu2::chainLetterAt, any change to it moved both and the >26-chain case compared it with itself.
inline std::string chainLetterAt(int index) {
  std::string out;
  for (int n = index + 1; n > 0; n = (n - 1) / 26) out = std::string(1, (char)('A' + (n - 1) % 26)) + out;
  return out;
}

inline Bioemu2Export exportBioemu2(const Args& args) {
  using bioemu2::jsonQuote;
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
      text += std::string(i ? "," : "") + "{\"protein\":{\"id\":" + jsonQuote(ref::chainLetterAt((int)i)) + ",\"sequence\":" + jsonQuote(s) + "}}";
      ++i;
      if (colon == std::string::npos) break;
      at = colon + 1;
    }
    json = parseJson(text + "]}");
  }
  bioemu2::Job job = bioemu2::jobFromAf3Json(json, !args.option("a3m").empty(), !args.option("paired-a3m").empty());
  const bool propagating = !args.option("propagate-from").empty();
  std::string mode = args.option("mode", propagating ? "equilibrium" : "structure");
  if (propagating && mode != "equilibrium") throw std::runtime_error("--propagate-from samples in equilibrium mode, not --mode=" + mode);
  if (mode != "structure" && mode != "equilibrium") throw std::runtime_error("--mode=" + mode + ": structure or equilibrium");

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
    if (chain.hasSmiles) smiles[chain.id] = bioemu2x::smilesTemplate(chain.smiles);

  std::vector<bioemu2::Chain*> proteins;
  for (auto& c : job.chains) if (c.kind == "protein") proteins.push_back(&c);
  auto alignmentsOf = [&](const std::string& arg, std::vector<std::string>& texts) {
    if (arg.empty()) return false;
    std::vector<std::string> paths = splitNonEmpty(arg, ',');
    if (paths.size() == 1) {
      std::vector<int> lengths;
      for (auto* c : proteins) lengths.push_back((int)c->sequence.size());
      texts = ref::splitA3mByChains(readAlignment(paths[0]), lengths);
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
    for (size_t at = 0; at < proteins.size(); ++at) {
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
    std::vector<float> flat = ref::propagationFrame(propagateFrom, F, outputResidue, letterOf);
    std::vector<double> asDoubles(flat.begin(), flat.end());
    bioemu2::addPropagation(F, asDoubles, lagNs);
    for (float v : F.floats.at("coords_cond"))
      if (!std::isfinite(v)) throw std::runtime_error(propagateFrom + " has overflowing centred coordinates");
    x0.assign((size_t)N * 3, 0.f);
    std::copy(flat.begin(), flat.end(), x0.begin());
  }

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
  const bool needPhysicality = args.has("physicality");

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
  auto declared = job.bonds;
  declared.insert(declared.end(), job.coordination.begin(), job.coordination.end());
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

}  // namespace ref

// ---- Strict 0-byte / 0-ULP comparison helpers ----
void assertEntriesBitExact(const lf::Entries& a, const lf::Entries& b, const std::string& label) {
  check(a.list.size() == b.list.size(), label + ": entries count mismatch (" +
        std::to_string(a.list.size()) + " vs " + std::to_string(b.list.size()) + ")");
  for (size_t i = 0; i < a.list.size(); ++i) {
    const auto& ea = a.list[i];
    const auto& eb = b.list[i];
    check(ea.kind == eb.kind, label + ": entry[" + std::to_string(i) + "] kind mismatch");
    check(ea.name == eb.name, label + ": entry[" + std::to_string(i) + "] name mismatch (" + ea.name + " vs " + eb.name + ")");
    check(ea.value == eb.value, label + ": meta " + ea.name + " mismatch (" + ea.value + " vs " + eb.value + ")");
    check(ea.size() == eb.size(), label + ": tensor " + ea.name + " size mismatch");
    if (ea.size() > 0) {
      check(std::memcmp(ea.data(), eb.data(), ea.size() * 4) == 0,
            label + ": tensor " + ea.name + " 0-ULP byte mismatch");
    }
  }
}

void assertExportBitExact(const lf::Bioemu2Export& got, const lf::Bioemu2Export& want, const std::string& label) {
  assertEntriesBitExact(got.entries, want.entries, label);
  check(got.pdb == want.pdb, label + ": pdb.template byte mismatch (sizes " +
        std::to_string(got.pdb.size()) + " vs " + std::to_string(want.pdb.size()) + ")");
  check(got.confidence == want.confidence, label + ": confidence.template.json byte mismatch (sizes " +
        std::to_string(got.confidence.size()) + " vs " + std::to_string(want.confidence.size()) + ")");
  check(got.said == want.said, label + ": said mismatch (" + got.said + " vs " + want.said + ")");
}

void writeFileText(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  out.write(s.data(), (std::streamsize)s.size());
}

std::string makeProtSeq(int len, uint32_t seed) {
  static constexpr char AA[] = "ACDEFGHIKLMNPQRSTVWY";
  std::mt19937 rng(seed);
  std::string s;
  s.reserve((size_t)len);
  for (int i = 0; i < len; ++i) s.push_back(AA[rng() % 20]);
  return s;
}

std::string makeMergedA3m(const std::vector<std::string>& chains, int nRows, uint32_t seed, bool wrapAndComments) {
  static constexpr char AA[] = "ACDEFGHIKLMNPQRSTVWY-";
  static constexpr char INS[] = "acdefghiklmnpqrstvwy";
  std::mt19937 rng(seed);
  std::string query;
  for (const auto& c : chains) query += c;
  std::string out;
  if (wrapAndComments) out += "#merged\t1\r\n";
  out += ">query\n" + query + "\n";
  for (int r = 1; r < nRows; ++r) {
    out += ">hit_" + std::to_string(r) + "\tUniRef100_P" + std::to_string(10000 + r) + "\n";
    std::string row;
    row.reserve(query.size() + 16);
    for (size_t i = 0; i < query.size(); ++i) {
      if ((rng() % 37) == 0) row.push_back(INS[rng() % 20]);
      row.push_back((rng() % 5) == 0 ? AA[rng() % 21] : query[i]);
    }
    if ((rng() % 29) == 0) row.push_back(INS[rng() % 20]);
    if (wrapAndComments && (r % 7) == 0 && row.size() > 10) {
      const size_t cut = row.size() / 2;
      out += row.substr(0, cut) + "\r\n# mid-record comment\r\n" + row.substr(cut) + "\r\n";
    } else {
      out += row + "\n";
    }
  }
  return out;
}

// Convert an exported pdb.template into a realistic starting frame (mmCIF and PDB) matching every atom in F.
std::string makeCifFrameFromFeatures(const lf::bioemu2::Features& F, uint32_t seed, bool withAltLoc = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-45.0, 45.0);
  std::string cif =
      "data_frame\nloop_\n_atom_site.group_PDB\n_atom_site.label_asym_id\n_atom_site.auth_asym_id\n"
      "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
      "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
      "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n";
  cif.reserve(F.atomKeys.size() * 72 + 512);
  char buf[192];
  for (size_t i = 0; i < F.atomKeys.size(); ++i) {
    const auto& [chain, res, name] = F.atomKeys[i];
    const std::string& comp = F.labels[i];
    const bool het = F.molType[i] == 3;
    const double x = dist(rng), y = dist(rng), z = dist(rng);
    if (withAltLoc && (i % 19) == 0) {
      const int n1 = std::snprintf(buf, sizeof buf, "%s %s %s %d %d ? %s %s B %.3f %.3f %.3f\n",
                                   het ? "HETATM" : "ATOM", chain.c_str(), chain.c_str(),
                                   res, res, comp.c_str(), name.c_str(), x + 99.0, y - 99.0, z + 50.0);
      cif.append(buf, (size_t)n1);
      const int n2 = std::snprintf(buf, sizeof buf, "%s %s %s %d %d ? %s %s A %.3f %.3f %.3f\n",
                                   het ? "HETATM" : "ATOM", chain.c_str(), chain.c_str(),
                                   res, res, comp.c_str(), name.c_str(), x, y, z);
      cif.append(buf, (size_t)n2);
    } else {
      const int n = std::snprintf(buf, sizeof buf, "%s %s %s %d %d ? %s %s . %.3f %.3f %.3f\n",
                                  het ? "HETATM" : "ATOM", chain.c_str(), chain.c_str(),
                                  res, res, comp.c_str(), name.c_str(), x, y, z);
      cif.append(buf, (size_t)n);
    }
  }
  return cif;
}

std::string makePdbFrameFromTemplate(const std::string& pdbTemplate, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-45.0, 45.0);
  std::string out;
  out.reserve(pdbTemplate.size() + 128);
  const char* d = pdbTemplate.data();
  const size_t total = pdbTemplate.size();
  char cbuf[32];
  for (size_t at = 0; at < total;) {
    const void* nl = std::memchr(d + at, '\n', total - at);
    const size_t end = nl ? (size_t)((const char*)nl - d) : total;
    const size_t len = end - at;
    if (len >= 54 && (std::memcmp(d + at, "ATOM  ", 6) == 0 || std::memcmp(d + at, "HETATM", 6) == 0)) {
      out.append(d + at, 30);
      std::snprintf(cbuf, sizeof cbuf, "%8.3f%8.3f%8.3f", dist(rng), dist(rng), dist(rng));
      out.append(cbuf, 24);
      out.append(d + at + 54, len - 54);
      out.push_back('\n');
    } else if (len > 0) {
      out.append(d + at, len);
      out.push_back('\n');
    }
    at = nl ? end + 1 : total;
  }
  return out;
}

void runParitySuite(const fs::path& dir) {
  // 1. splitA3mByChains parity across edge cases & deep wrapped/commented alignments
  {
    check(lf::bioemu2x::splitA3mByChains("", {}) == ref::splitA3mByChains("", {}), "split empty lengths");
    check(lf::bioemu2x::splitA3mByChains("", {4, 5}) == ref::splitA3mByChains("", {4, 5}), "split empty a3m");
    check(lf::bioemu2x::splitA3mByChains("# comment only\r\n  \n", {4, 5}) ==
          ref::splitA3mByChains("# comment only\r\n  \n", {4, 5}), "split comment-only a3m");

    const std::string headerless = "aACbDEcFG\n--X--YZ\n";
    check(lf::bioemu2x::splitA3mByChains(headerless, {0, 2, 0, 3}) ==
          ref::splitA3mByChains(headerless, {0, 2, 0, 3}), "split zero-length chains + headerless + insertions");

    const std::string oneCopyHomo = "#4\t2\n>q\nAC\nDE\n>h1\nAaaC\nDbbE\n";
    check(lf::bioemu2x::splitA3mByChains(oneCopyHomo, {4, 4}) ==
          ref::splitA3mByChains(oneCopyHomo, {4, 4}), "split one-copy homomer");

    const std::string singleChainA3m = makeMergedA3m({makeProtSeq(35, 77)}, 60, 88, /*wrapAndComments=*/true);
    check(lf::bioemu2x::splitA3mByChains(singleChainA3m, {35}) ==
          ref::splitA3mByChains(singleChainA3m, {35}), "split 1-chain wrapped/commented A3M");

    const std::vector<std::string> seqs = {makeProtSeq(60, 11), makeProtSeq(45, 22), makeProtSeq(80, 33)};
    const std::string merged = makeMergedA3m(seqs, 250, 101, /*wrapAndComments=*/true);
    const std::vector<int> lens = {60, 45, 80};
    check(lf::bioemu2x::splitA3mByChains(merged, lens) == ref::splitA3mByChains(merged, lens),
          "split 3-chain wrapped/commented A3M");
  }

  // 2. End-to-end exportBioemu2 parity: >28 chains --sequence
  {
    std::string seq;
    for (int c = 0; c < 30; ++c) {
      if (c) seq.push_back(':');
      seq += makeProtSeq(4 + (c % 3), 200u + (uint32_t)c);
    }
    const lf::Args args({(dir / "out_30ch").string(), "--sequence=" + seq});
    const auto got30 = lf::exportBioemu2(args);
    assertExportBitExact(got30, ref::exportBioemu2(args), "30-chain --sequence");

    // Parity alone holds for two exports that are wrong together, so the ids this case is here for are also
    // spelled out: 30 chains, A..Z then AA..AD in the JSON, and A..Z then a..d in the PDB's one-letter column.
    const lf::Json conf = lf::parseJson(got30.confidence);
    const lf::Json* ids = conf.get("token_chain_ids");
    check(ids && ids->isArray() && !ids->a.empty(), "30-chain --sequence: token_chain_ids present");
    std::vector<std::string> seen;
    for (const auto& id : ids->a)
      if (seen.empty() || seen.back() != id.s) seen.push_back(id.s);
    std::vector<std::string> want;
    for (char c = 'A'; c <= 'Z'; ++c) want.emplace_back(1, c);
    for (const char* two : {"AA", "AB", "AC", "AD"}) want.emplace_back(two);
    std::string seenText;
    for (const auto& id : seen) seenText += id + " ";
    check(seen == want, "30-chain --sequence: chain ids are A..Z, AA..AD, got " + seenText);
    std::string letters;
    for (size_t at = 0; at < got30.pdb.size();) {
      size_t e = got30.pdb.find('\n', at);
      if (e == std::string::npos) e = got30.pdb.size();
      if (e - at >= 22 && got30.pdb.compare(at, 6, "ATOM  ") == 0 &&
          (letters.empty() || letters.back() != got30.pdb[at + 21]))
        letters.push_back(got30.pdb[at + 21]);
      at = e + 1;
    }
    check(letters == "ABCDEFGHIJKLMNOPQRSTUVWXYZabcd", "30-chain --sequence: PDB chain letters, got " + letters);
  }

  // 3. Complex job: multi-chain protein + DNA + RNA + crosslinks (DSSO -> HETATM + LINK + bonds)
  //    + custom chain IDs + residueNumbering + modelResidueNumbering + --contacts + --physicality
  {
    const fs::path jobPath = dir / "complex_job.json";
    const fs::path contactsPath = dir / "contacts.json";
    const std::string jobJson = R"({
      "name": "complex_parity",
      "modelSeeds": [7],
      "dialect": "alphafold3",
      "version": 4,
      "sequences": [
        {"protein": {"id": ["A", "B"], "sequence": "ACDEFGHIKLMNPQRSTVWY",
                     "unpairedMsa": ">q\nACDEFGHIKLMNPQRSTVWY\n>h1\nACDEFaaGHIKLMNPQRST-WY\n>h2\n-CDEFGHIKLMNPQRSTVWY\n",
                     "pairedMsa": "", "templates": []}},
        {"dna": {"id": "D", "sequence": "ACGTAC"}},
        {"rna": {"id": "R", "sequence": "ACGUAC"}}
      ],
      "crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 9], ["B", 16]]]}],
      "residueNumbering": {
        "A": [101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120],
        "B": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
      },
      "modelResidueNumbering": {
        "A": [5,6,7,8,9,10,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
      }
    })";
    const std::string contactsJson = R"([
      {"token1": {"asym_id": "A", "res_id": 3}, "token2": {"asym_id": "B", "res_id": 8}, "max_distance": 8.5}
    ])";
    writeFileText(jobPath, jobJson);
    writeFileText(contactsPath, contactsJson);

    const lf::Args argsPlain({(dir / "out_cx").string(), "--job=" + jobPath.string()});
    assertExportBitExact(lf::exportBioemu2(argsPlain), ref::exportBioemu2(argsPlain), "complex crosslink job");

    const lf::Args argsPhysContacts({(dir / "out_cx_pc").string(), "--job=" + jobPath.string(),
                                     "--contacts=" + contactsPath.string(), "--physicality"});
    const auto gotPC = lf::exportBioemu2(argsPhysContacts);
    const auto wantPC = ref::exportBioemu2(argsPhysContacts);
    assertExportBitExact(gotPC, wantPC, "complex crosslink + contacts + physicality");

    // Verify propagationFrame + equilibrium exportBioemu2 on PDB frame (including multi-char ChainA -> 'A' mapping)
    const fs::path pdbFramePath = dir / "complex_frame.pdb";
    writeFileText(pdbFramePath, makePdbFrameFromTemplate(gotPC.pdb, 777));
    const lf::Args argsPropPdb({(dir / "out_prop_pdb").string(), "--job=" + jobPath.string(),
                                "--propagate-from=" + pdbFramePath.string(), "--lag-ns=2.5", "--propagation-steps=4"});
    assertExportBitExact(lf::exportBioemu2(argsPropPdb), ref::exportBioemu2(argsPropPdb),
                         "equilibrium --propagate-from PDB");
  }

  // 4. Merged --a3m + --paired-a3m (heteromer & one-copy homomer) + mmCIF --propagate-from with altLocs
  {
    const std::string sA = makeProtSeq(32, 301), sB = makeProtSeq(28, 302);
    const fs::path jobPath = dir / "hetero_job.json";
    writeFileText(jobPath, "{\"name\":\"het\",\"modelSeeds\":[3],\"sequences\":["
                           "{\"protein\":{\"id\":\"A\",\"sequence\":\"" + sA + "\"}},"
                           "{\"protein\":{\"id\":\"B\",\"sequence\":\"" + sB + "\"}}]}");
    const fs::path uPath = dir / "merged_u.a3m", pPath = dir / "merged_p.a3m";
    writeFileText(uPath, makeMergedA3m({sA, sB}, 120, 401, true));
    writeFileText(pPath, makeMergedA3m({sA, sB}, 80, 402, true));

    const lf::Args argsMsa({(dir / "out_het_msa").string(), "--job=" + jobPath.string(),
                            "--a3m=" + uPath.string(), "--paired-a3m=" + pPath.string()});
    const auto baseOut = lf::exportBioemu2(argsMsa);
    assertExportBitExact(baseOut, ref::exportBioemu2(argsMsa), "heteromer merged --a3m + --paired-a3m");

    // Build Features directly to generate an mmCIF frame with altLoc B/A pairs and verify propagationFrame + export
    lf::bioemu2::Job job = lf::bioemu2::jobFromAf3Json(lf::parseJson(lf::readFile(jobPath.string())), true, true);
    lf::bioemu2::CcdReader noCcd = [](const std::string& c) -> std::string {
      return lf::standardComponentTexts().at(lf::upper(c));
    };
    lf::bioemu2::Features F = lf::bioemu2::featurise(job, noCcd, "equilibrium", nullptr, {});
    const fs::path cifFramePath = dir / "hetero_frame.cif";
    writeFileText(cifFramePath, makeCifFrameFromFeatures(F, 888, /*withAltLoc=*/true));

    const auto gotCoords = lf::bioemu2x::propagationFrame(cifFramePath.string(), F,
                                                          [](const std::string&, int r) { return r; });
    const auto wantCoords = ref::propagationFrame(cifFramePath.string(), F,
                                                  [](const std::string&, int r) { return r; });
    check(gotCoords.size() == wantCoords.size() &&
          std::memcmp(gotCoords.data(), wantCoords.data(), gotCoords.size() * sizeof(float)) == 0,
          "propagationFrame mmCIF with altLoc 0-ULP parity");

    const lf::Args argsPropCif({(dir / "out_het_cif").string(), "--job=" + jobPath.string(),
                                "--a3m=" + uPath.string(), "--paired-a3m=" + pPath.string(),
                                "--propagate-from=" + cifFramePath.string()});
    assertExportBitExact(lf::exportBioemu2(argsPropCif), ref::exportBioemu2(argsPropCif),
                         "equilibrium merged A3M + mmCIF propagation");

    // One-copy homomer merged --a3m
    const fs::path homoJobPath = dir / "homo_job.json";
    writeFileText(homoJobPath, "{\"name\":\"homo\",\"modelSeeds\":[5],\"sequences\":["
                               "{\"protein\":{\"id\":[\"A\",\"B\",\"C\"],\"sequence\":\"" + sA + "\"}}]}");
    const fs::path homoUPath = dir / "homo_1copy.a3m";
    writeFileText(homoUPath, makeMergedA3m({sA}, 90, 501, false));
    const lf::Args argsHomo({(dir / "out_homo").string(), "--job=" + homoJobPath.string(),
                             "--a3m=" + homoUPath.string()});
    assertExportBitExact(lf::exportBioemu2(argsHomo), ref::exportBioemu2(argsHomo),
                         "one-copy homomer merged --a3m");
  }

  // 5. Negative / exception message parity on propagationFrame
  {
    lf::bioemu2::Features mini;
    for (const char* nm : {"N", "CA", "C", "O"}) {
      mini.atomKeys.emplace_back("A", 1, nm);
      mini.labels.emplace_back("GLY");
      mini.molType.push_back(0);
    }
    const std::vector<std::pair<std::string, std::string>> badFrames = {
      {"no_z.cif", "data_x\nloop_\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n1.0 2.0\n"},
      {"bad_coord.cif", "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.auth_asym_id\n"
                        "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.label_comp_id\n"
                        "_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
                        "A A 1 1 GLY N 1.0 2.0 3.0x\nA A 1 1 GLY CA 1 2 3\nA A 1 1 GLY C 1 2 3\nA A 1 1 GLY O 1 2 3\n"},
      {"dup_atom.cif", "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.auth_asym_id\n"
                       "_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.label_comp_id\n"
                       "_atom_site.label_atom_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
                       "A A 1 1 GLY N 1 2 3\nA A 1 1 GLY N 4 5 6\nA A 1 1 GLY CA 1 2 3\nA A 1 1 GLY C 1 2 3\nA A 1 1 GLY O 1 2 3\n"},
    };
    for (const auto& [fname, content] : badFrames) {
      const fs::path fpath = dir / fname;
      writeFileText(fpath, content);
      std::string errCand, errRef;
      try { (void)lf::bioemu2x::propagationFrame(fpath.string(), mini, [](const std::string&, int r) { return r; }); }
      catch (const std::exception& e) { errCand = e.what(); }
      try { (void)ref::propagationFrame(fpath.string(), mini, [](const std::string&, int r) { return r; }); }
      catch (const std::exception& e) { errRef = e.what(); }
      check(!errCand.empty() && errCand == errRef,
            "error message parity for " + fname + ": '" + errCand + "' vs '" + errRef + "'");
    }
  }
}

template <typename FnRef, typename FnCand>
void runPairedAbba(const char* name, int rounds, int innerIters, FnRef&& fnRef, FnCand&& fnCand) {
  // Warmup both
  fnRef();
  fnCand();
  std::vector<double> refTimes, candTimes;
  refTimes.reserve((size_t)rounds * 2);
  candTimes.reserve((size_t)rounds * 2);
  for (int r = 0; r < rounds; ++r) {
    // A1
    auto t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnRef();
    auto t1 = Clock::now();
    refTimes.push_back(elapsedMs(t0, t1) / innerIters);

    // B1
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnCand();
    t1 = Clock::now();
    candTimes.push_back(elapsedMs(t0, t1) / innerIters);

    // B2
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnCand();
    t1 = Clock::now();
    candTimes.push_back(elapsedMs(t0, t1) / innerIters);

    // A2
    t0 = Clock::now();
    for (int i = 0; i < innerIters; ++i) fnRef();
    t1 = Clock::now();
    refTimes.push_back(elapsedMs(t0, t1) / innerIters);
  }
  std::sort(refTimes.begin(), refTimes.end());
  std::sort(candTimes.begin(), candTimes.end());
  const double medRef = refTimes[refTimes.size() / 2];
  const double medCand = candTimes[candTimes.size() / 2];
  std::printf("  %-44s  base=%8.3f ms   cand=%8.3f ms   speedup=%6.2fx\n",
              name, medRef, medCand, medRef / std::max(medCand, 1e-6));
}

void runBenchmarks(const fs::path& dir) {
  std::printf("\nPaired ABBA benchmarks (5 ABBA rounds = 10 warm samples each, median ms):\n");

  // Setup realistic 4-chain 1,000-residue complex (~7,800 heavy atoms) + 2,048-row merged A3M + CIF/PDB frames
  std::vector<std::string> seqs = {
    makeProtSeq(280, 1001), makeProtSeq(240, 1002), makeProtSeq(260, 1003), makeProtSeq(220, 1004)
  };
  seqs[0][14] = 'K';
  seqs[1][19] = 'K';
  const std::vector<int> lengths = {280, 240, 260, 220};
  const std::string mergedA3m = makeMergedA3m(seqs, 2048, 2026, false);
  const std::string mergedPaired = makeMergedA3m(seqs, 512, 2027, false);

  const fs::path jobPath = dir / "bench_job.json";
  const fs::path uPath = dir / "bench_u.a3m";
  const fs::path pPath = dir / "bench_p.a3m";
  writeFileText(jobPath,
      "{\"name\":\"bench_4ch\",\"modelSeeds\":[1],\"dialect\":\"alphafold3\",\"version\":4,\"sequences\":["
      "{\"protein\":{\"id\":\"A\",\"sequence\":\"" + seqs[0] + "\"}},"
      "{\"protein\":{\"id\":\"B\",\"sequence\":\"" + seqs[1] + "\"}},"
      "{\"protein\":{\"id\":\"C\",\"sequence\":\"" + seqs[2] + "\"}},"
      "{\"protein\":{\"id\":\"D\",\"sequence\":\"" + seqs[3] + "\"}}],"
      "\"crosslinks\":[{\"name\":\"DSSO\",\"residue_pairs\":[[[\"A\",15],[\"B\",20]]]}]}");
  writeFileText(uPath, mergedA3m);
  writeFileText(pPath, mergedPaired);

  // Build baseline export once to verify 0-ULP parity on the benchmark workload and extract frames
  const lf::Args argsNoMsa({(dir / "bench_nomsa").string(), "--job=" + jobPath.string()});
  const auto expCand0 = lf::exportBioemu2(argsNoMsa);
  const auto expRef0 = ref::exportBioemu2(argsNoMsa);
  assertExportBitExact(expCand0, expRef0, "bench_4ch no-MSA parity");

  lf::Json parsedJob = lf::parseJson(lf::readFile(jobPath.string()));
  lf::bioemu2::Job bJob = lf::bioemu2::jobFromAf3Json(parsedJob);
  lf::bioemu2::CcdReader benchCcd = [](const std::string& raw) -> std::string {
    const std::string code = lf::upper(raw);
    auto& stds = lf::standardComponentTexts();
    auto it = stds.find(code);
    if (it != stds.end()) return it->second;
    if (const std::string* xl = lf::crosslinkerComponent(code)) return *xl;
    throw std::runtime_error("unexpected bench CCD " + code);
  };
  const lf::bioemu2::Features benchF = lf::bioemu2::featurise(bJob, benchCcd, "equilibrium", nullptr, {});

  const fs::path cifPath = dir / "bench_frame.cif";
  const fs::path pdbPath = dir / "bench_frame.pdb";
  writeFileText(cifPath, makeCifFrameFromFeatures(benchF, 9001, true));
  writeFileText(pdbPath, makePdbFrameFromTemplate(expCand0.pdb, 9002));

  // Verify parity on full benchmark workloads before timing
  {
    const auto c1 = lf::bioemu2x::splitA3mByChains(mergedA3m, lengths);
    const auto r1 = ref::splitA3mByChains(mergedA3m, lengths);
    check(c1 == r1, "bench splitA3mByChains parity");

    const auto c2 = lf::bioemu2x::propagationFrame(cifPath.string(), benchF, [](const std::string&, int r) { return r; });
    const auto r2 = ref::propagationFrame(cifPath.string(), benchF, [](const std::string&, int r) { return r; });
    check(c2.size() == r2.size() && std::memcmp(c2.data(), r2.data(), c2.size() * 4) == 0,
          "bench propagationFrame mmCIF parity");

    const auto c3 = lf::bioemu2x::propagationFrame(pdbPath.string(), benchF, [](const std::string&, int r) { return r; });
    const auto r3 = ref::propagationFrame(pdbPath.string(), benchF, [](const std::string&, int r) { return r; });
    check(c3.size() == r3.size() && std::memcmp(c3.data(), r3.data(), c3.size() * 4) == 0,
          "bench propagationFrame PDB parity");

    const lf::Args fullArgs({(dir / "bench_full").string(), "--job=" + jobPath.string(),
                             "--a3m=" + uPath.string(), "--paired-a3m=" + pPath.string(),
                             "--propagate-from=" + cifPath.string()});
    assertExportBitExact(lf::exportBioemu2(fullArgs), ref::exportBioemu2(fullArgs), "bench full equilibrium export parity");
  }

  size_t sink = 0;
  runPairedAbba("splitA3mByChains (1000 res x 2048 rows)", 5, 3,
    [&]() { auto v = ref::splitA3mByChains(mergedA3m, lengths); sink += v[0].size(); },
    [&]() { auto v = lf::bioemu2x::splitA3mByChains(mergedA3m, lengths); sink += v[0].size(); });

  runPairedAbba("propagationFrame mmCIF (~7800 atoms)", 5, 3,
    [&]() { auto v = ref::propagationFrame(cifPath.string(), benchF, [](const std::string&, int r) { return r; }); sink += v.size(); },
    [&]() { auto v = lf::bioemu2x::propagationFrame(cifPath.string(), benchF, [](const std::string&, int r) { return r; }); sink += v.size(); });

  runPairedAbba("propagationFrame PDB (~7800 atoms)", 5, 4,
    [&]() { auto v = ref::propagationFrame(pdbPath.string(), benchF, [](const std::string&, int r) { return r; }); sink += v.size(); },
    [&]() { auto v = lf::bioemu2x::propagationFrame(pdbPath.string(), benchF, [](const std::string&, int r) { return r; }); sink += v.size(); });

  runPairedAbba("exportBioemu2 structure (1000 res + DSSO)", 5, 3,
    [&]() { auto e = ref::exportBioemu2(argsNoMsa); sink += e.pdb.size() + e.confidence.size(); },
    [&]() { auto e = lf::exportBioemu2(argsNoMsa); sink += e.pdb.size() + e.confidence.size(); });

  const lf::Args propArgs({(dir / "bench_prop").string(), "--job=" + jobPath.string(),
                           "--propagate-from=" + cifPath.string()});
  runPairedAbba("exportBioemu2 equilibrium + CIF frame", 5, 2,
    [&]() { auto e = ref::exportBioemu2(propArgs); sink += e.pdb.size() + e.confidence.size(); },
    [&]() { auto e = lf::exportBioemu2(propArgs); sink += e.pdb.size() + e.confidence.size(); });

  const lf::Args fullArgs({(dir / "bench_full").string(), "--job=" + jobPath.string(),
                           "--a3m=" + uPath.string(), "--paired-a3m=" + pPath.string(),
                           "--propagate-from=" + cifPath.string()});
  runPairedAbba("exportBioemu2 full (merged A3M + CIF frame)", 5, 1,
    [&]() { auto e = ref::exportBioemu2(fullArgs); sink += e.pdb.size() + e.confidence.size(); },
    [&]() { auto e = lf::exportBioemu2(fullArgs); sink += e.pdb.size() + e.confidence.size(); });

  if (sink == 0) std::fprintf(stderr, "sink=%zu\n", sink);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;

  std::string pattern = (fs::temp_directory_path() / "bioemu2_export_perf_parity_XXXXXX").string();
  if (!mkdtemp(pattern.data())) {
    std::fprintf(stderr, "cannot create temp dir\n");
    return 1;
  }
  const fs::path dir = pattern;
  struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{dir};

  runParitySuite(dir);
  std::printf("bioemu2_export_perf_parity_test: 0-ULP / byte-exact parity checks passed\n");
  if (bench) runBenchmarks(dir);
  return 0;
}
