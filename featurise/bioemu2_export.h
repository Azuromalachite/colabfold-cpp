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
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "chain_letters.h"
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
  if (lengths.empty() || a3m.empty()) return texts;
  const size_t nChains = lengths.size();
  size_t totalCols = 0;
  for (int len : lengths) if (len > 0) totalCols += (size_t)len;
  if (totalCols > 0) {
    const size_t estRows = std::max<size_t>(1, a3m.size() / (totalCols + 8));
    const size_t hdrAllowance = std::min(a3m.size(), estRows * 16);
    for (size_t c = 0; c < nChains; ++c) {
      const size_t colBytes = lengths[c] > 0 ? (size_t)lengths[c] : 1;
      texts[c].reserve(a3m.size() * colBytes / totalCols + hdrAllowance + 64);
    }
  }
  size_t used = 0;
  bioemu2::detail::forEachA3mRecordView(a3m, [&](std::string_view header, std::string_view row) {
    for (auto& text : texts) {
      text.append(header.data(), header.size());
      text.push_back('\n');
    }
    const char* rd = row.data();
    const size_t rn = row.size();
    size_t chain = 0, runStart = 0, i = 0;
    int column = 0;
    int curLen = lengths[0];
    while (i < rn && chain < nChains - 1) {
      const int need = curLen - column;
      if (need > 1) {
        const size_t step = std::min((size_t)need, rn - i);
        int nonIns = 0;
        const char* p = rd + i;
        for (size_t k = 0; k < step; ++k)
          nonIns += ((unsigned)((unsigned char)p[k] - (unsigned char)'a') > 25u && p[k] != '.') ? 1 : 0;
        column += nonIns;
        i += step;
        continue;
      }
      if (!bioemu2::detail::a3mInsertion(rd[i]) && rd[i] != '.') {
        if (column >= curLen) {
          if (i > runStart) texts[chain].append(rd + runStart, i - runStart);
          runStart = i;
          do {
            ++chain;
            column = 0;
            curLen = lengths[chain];
          } while (chain < nChains - 1 && column >= curLen);
        }
        ++column;
      }
      ++i;
    }
    if (rn > runStart) texts[chain].append(rd + runStart, rn - runStart);
    for (auto& text : texts) text.push_back('\n');
    if (chain + 1 > used) used = chain + 1;
  });
  // A one-copy homomer omits whole chains. A missing piece in just one
  // record must remain an empty row so it fails the width check.
  for (size_t i = used; i < texts.size(); ++i) texts[i].clear();
  return texts;
}

inline bool hasAnyA3mRecord(std::string_view a3m) noexcept {
  const char* d = a3m.data();
  const size_t n = a3m.size();
  for (size_t at = 0; at < n;) {
    const void* nl = std::memchr(d + at, '\n', n - at);
    const size_t end = nl ? (size_t)((const char*)nl - d) : n;
    size_t a = at, b = end;
    if (b > a && d[b - 1] == '\r') --b;
    while (a < b && std::isspace((unsigned char)d[a])) ++a;
    while (b > a && std::isspace((unsigned char)d[b - 1])) --b;
    if (a < b && d[a] != '#') return true;
    at = nl ? end + 1 : n;
  }
  return false;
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
inline std::string_view trimWsView(std::string_view sv) noexcept {
  size_t a = 0, b = sv.size();
  while (a < b && std::isspace((unsigned char)sv[a])) ++a;
  while (b > a && std::isspace((unsigned char)sv[b - 1])) --b;
  return sv.substr(a, b - a);
}

inline uint64_t packShortAtomName(std::string_view sv) noexcept {
  const size_t n = sv.size();
  if (n > 7) return ~uint64_t(0);
  uint64_t v = (uint64_t)n;
  for (size_t i = 0; i < n; ++i) v |= (uint64_t)(unsigned char)sv[i] << ((i + 1) * 8);
  return v;
}

inline bool sameAtomName(uint64_t ka, std::string_view sa, uint64_t kb, std::string_view sb) noexcept {
  return ka == kb && (ka != ~uint64_t(0) || sa == sb);
}

inline std::optional<int> frameNumberView(std::string_view s) noexcept {
  const char* p = s.data();
  const char* const e = p + s.size();
  if (p == e) return {};
  while (p < e && std::isspace((unsigned char)*p)) ++p;
  if (p == e) return {};
  if (*p == '+') {
    ++p;
    if (p == e || !ccdIsDigit((unsigned char)*p)) return {};
  }
  int val = 0;
  auto [ptr, ec] = std::from_chars(p, e, val, 10);
  if (ec != std::errc{} || ptr != e) return {};
  return val;
}

struct FastFrameAtom {
  uint64_t nameKey = 0;
  std::string_view name;
  std::array<std::string_view, 3> xyz;
  std::string_view alt;
  bool duplicate = false;
};

struct FastFrameResidue {
  std::string_view component;
  bool hetero = false;
  bool hasLabelSeq = false;
  int labelSeq = 0;
  bool sorted = false;
  std::vector<FastFrameAtom> atoms;

  static bool atomLess(const FastFrameAtom& a, const FastFrameAtom& b) noexcept {
    return a.nameKey != b.nameKey ? a.nameKey < b.nameKey : a.name < b.name;
  }

  void finalize() {
    if (atoms.size() > 16) {
      std::sort(atoms.begin(), atoms.end(), atomLess);
      sorted = true;
    }
  }

  const FastFrameAtom* findAtom(uint64_t key, std::string_view name) const noexcept {
    if (sorted) {
      size_t lo = 0, hi = atoms.size();
      while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        const auto& m = atoms[mid];
        if (m.nameKey < key || (m.nameKey == key && key == ~uint64_t(0) && m.name < name)) lo = mid + 1;
        else hi = mid;
      }
      return (lo < atoms.size() && sameAtomName(atoms[lo].nameKey, atoms[lo].name, key, name)) ? &atoms[lo] : nullptr;
    }
    for (const auto& a : atoms)
      if (sameAtomName(a.nameKey, a.name, key, name)) return &a;
    return nullptr;
  }
};

struct FastResKey {
  int authSeq = 0;
  int labelSeq = 0;
  std::string_view insertion;
  std::string_view comp;
  bool hasAuth = false;
  bool hasLabel = false;
  bool hetero = false;

  bool operator==(const FastResKey& o) const noexcept {
    return hasAuth == o.hasAuth && (!hasAuth || authSeq == o.authSeq) &&
           hasLabel == o.hasLabel && (!hasLabel || labelSeq == o.labelSeq) &&
           hetero == o.hetero && comp == o.comp && insertion == o.insertion;
  }
};

struct FastResKeyHash {
  size_t operator()(const FastResKey& k) const noexcept {
    size_t h = (size_t)(k.hasAuth ? (uint32_t)k.authSeq * 2654435761u : 0x9e3779b9u);
    h ^= (size_t)(k.hasLabel ? (uint32_t)k.labelSeq * 2246822519u : 0x85ebca6bu) + (h << 6) + (h >> 2);
    h ^= std::hash<std::string_view>{}(k.comp) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    if (!k.insertion.empty()) h ^= std::hash<std::string_view>{}(k.insertion) + (h << 6) + (h >> 2);
    return h ^ (size_t)k.hetero;
  }
};

struct FastFrameChain {
  using SeqIndex = std::unordered_map<int, std::vector<uint32_t>>;
  std::string_view authId, labelId;
  SeqIndex auth, label;
  std::vector<FastFrameResidue> residues;
  std::unordered_map<FastResKey, uint32_t, FastResKeyHash> resByKey;
  // Large residues alone get a build-time index. Names are views into the stable input.
  std::unordered_map<uint32_t, std::unordered_map<std::string_view, size_t>> atomIndex;
  bool hasLastRes = false;
  FastResKey lastResKey;
  uint32_t lastResIdx = 0;

  void add(std::optional<int> authSeq, std::optional<int> labelSeq, std::string_view insertion,
           std::string_view comp, bool hetero, std::string_view name, std::string_view alt,
           const std::array<std::string_view, 3>& xyz) {
    const FastResKey key{authSeq ? *authSeq : 0, labelSeq ? *labelSeq : 0, insertion, comp,
                         authSeq.has_value(), labelSeq.has_value(), hetero};
    uint32_t resIdx = 0;
    if (hasLastRes && lastResKey == key) {
      resIdx = lastResIdx;
    } else {
      auto [it, fresh] = resByKey.try_emplace(key, (uint32_t)residues.size());
      resIdx = it->second;
      if (fresh) {
        residues.push_back(FastFrameResidue{comp, hetero, key.hasLabel, key.labelSeq, false, {}});
        residues.back().atoms.reserve(8);
        if (key.hasAuth) auth[key.authSeq].push_back(resIdx);
        if (key.hasLabel) label[key.labelSeq].push_back(resIdx);
      }
      lastResKey = key;
      lastResIdx = resIdx;
      hasLastRes = true;
    }
    auto& atoms = residues[resIdx].atoms;
    const uint64_t nameKey = packShortAtomName(name);
    FastFrameAtom* existing = nullptr;
    if (atoms.size() <= 16) {
      for (auto& a : atoms) {
        if (sameAtomName(a.nameKey, a.name, nameKey, name)) { existing = &a; break; }
      }
    } else {
      // Keep indices across vector growth and interleaved residues. Compare full
      // names here since names longer than seven bytes share the sentinel.
      auto [pos, fresh] = atomIndex.try_emplace(resIdx);
      auto& byName = pos->second;
      if (fresh) {
        byName.reserve(atoms.size() * 2);
        for (size_t i = 0; i < atoms.size(); ++i) byName.emplace(atoms[i].name, i);
      }
      auto [it, added] = byName.try_emplace(name, atoms.size());
      if (!added) existing = &atoms[it->second];
    }
    if (!existing) atoms.push_back(FastFrameAtom{nameKey, name, xyz, alt, false});
    else if (existing->alt == alt) existing->duplicate = true;
    else if (alt.empty() || (!existing->alt.empty() && existing->alt != "A" && alt == "A"))
      *existing = FastFrameAtom{nameKey, name, xyz, alt, false};
  }
};

// One source per (auth_asym_id, label_asym_id) pair. In particular several distinct
// label chains can share an author ID, e.g. a protein and its ligands.
struct FastChainPairHash {
  size_t operator()(const std::pair<std::string_view, std::string_view>& p) const noexcept {
    const size_t h1 = std::hash<std::string_view>{}(p.first);
    const size_t h2 = std::hash<std::string_view>{}(p.second);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

struct FastFrameStore {
  std::string text;
  CifLoopView cifSite;
  bool cif = false;
  std::vector<FastFrameChain> chains;
  std::vector<size_t> sortedOrder;
  std::unordered_map<std::pair<std::string_view, std::string_view>, size_t, FastChainPairHash> byIds;
  bool hasLastChain = false;
  std::string_view lastAuth, lastLabel;
  size_t lastChainIdx = 0;

  FastFrameChain& chainFor(std::string_view authId, std::string_view labelId) {
    if (hasLastChain && lastAuth == authId && lastLabel == labelId) return chains[lastChainIdx];
    auto [it, fresh] = byIds.try_emplace({authId, labelId}, chains.size());
    if (fresh) {
      chains.emplace_back();
      chains.back().authId = authId;
      chains.back().labelId = labelId;
    }
    hasLastChain = true;
    lastAuth = authId;
    lastLabel = labelId;
    lastChainIdx = it->second;
    return chains[lastChainIdx];
  }

  void parse(const std::string& path) {
    text = readFile(path);
    cif = text.find("_atom_site.") != std::string::npos && text.find("data_") != std::string::npos;
    if (cif) {
      cifSite = loopViewOf(text, "_atom_site");
      auto col = [&](std::string_view name) -> int {
        for (size_t i = 0; i < cifSite.columns.size(); ++i)
          if (cifSite.columns[i] == name) return (int)i;
        return -1;
      };
      for (const char* axis : {"Cartn_x", "Cartn_y", "Cartn_z"})
        if (col(axis) < 0) throw std::runtime_error(path + " lacks _atom_site." + axis);
      const int group = col("group_PDB"), atom = col("label_atom_id"), ins = col("pdbx_PDB_ins_code");
      const int alt = col("label_alt_id");
      const int auth = col("auth_asym_id"), label = col("label_asym_id");
      const int authSeq = col("auth_seq_id"), labelSeq = col("label_seq_id");
      const int comp = col("label_comp_id"), authComp = col("auth_comp_id");
      const int x = col("Cartn_x"), y = col("Cartn_y"), z = col("Cartn_z");
      const size_t nrows = cifSite.numRows(), ncols = cifSite.columns.size();
      const std::string_view* cells = cifSite.cells.data();
      for (size_t r = 0; r < nrows; ++r) {
        const std::string_view* row = cells + r * ncols;
        auto at = [&](int i) noexcept -> std::string_view {
          if (i < 0) return {};
          const std::string_view sv = row[(size_t)i];
          return (sv == "." || sv == "?") ? std::string_view{} : sv;
        };
        const std::string_view grp = at(group);
        if (group >= 0 && grp != "ATOM" && grp != "HETATM") continue;
        const std::string_view compVal = at(comp);
        chainFor(at(auth), at(label)).add(frameNumberView(at(authSeq)), frameNumberView(at(labelSeq)), at(ins),
            compVal.empty() ? at(authComp) : compVal, grp == "HETATM", at(atom), at(alt),
            {row[(size_t)x], row[(size_t)y], row[(size_t)z]});
      }
    } else {
      const char* d = text.data();
      const size_t total = text.size();
      for (size_t at = 0; at <= total;) {
        const void* nl = at < total ? std::memchr(d + at, '\n', total - at) : nullptr;
        const size_t end = nl ? (size_t)((const char*)nl - d) : total;
        size_t len = end - at;
        if (len > 0 && d[at + len - 1] == '\r') --len;
        const char* lp = d + at;
        at = nl ? end + 1 : total + 1;
        if (len < 6) continue;
        const bool het = std::memcmp(lp, "HETATM", 6) == 0;
        if (!het && std::memcmp(lp, "ATOM  ", 6) != 0) continue;
        const std::string_view line(lp, len);
        auto field = [&](size_t start, size_t width) noexcept -> std::string_view {
          return start + width <= len ? trimWsView(line.substr(start, width)) : std::string_view{};
        };
        // The exporter's five-digit residue numbers occupy the insertion column too.
        const bool extended = len > 26 && std::isdigit((unsigned char)lp[26]);
        chainFor(field(21, 1), {}).add(frameNumberView(field(22, extended ? 5 : 4)), {},
            extended ? std::string_view{} : field(26, 1), field(17, 3), het, field(12, 4), field(16, 1),
            {field(30, 8), field(38, 8), field(46, 8)});
      }
    }
    for (auto& ch : chains) {
      ch.atomIndex.clear();  // finalize can reorder atoms
      for (auto& res : ch.residues) res.finalize();
    }
    sortedOrder.resize(chains.size());
    for (size_t i = 0; i < chains.size(); ++i) sortedOrder[i] = i;
    std::sort(sortedOrder.begin(), sortedOrder.end(), [&](size_t a, size_t b) {
      return std::tie(chains[a].authId, chains[a].labelId) < std::tie(chains[b].authId, chains[b].labelId);
    });
  }
};

struct FastTargetAtom {
  uint64_t nameKey = 0;
  std::string_view name;
};

struct FastTargetRes {
  int r = 0;
  int output = 0;
  std::string component;
  std::vector<FastTargetAtom> atoms;
};

using FastFrameMatch = std::vector<const FastFrameResidue*>;

// Try a single numbering convention for every atom of this chain. A residue must
// supply all its own atoms, including modified polymer components written as HETATM.
inline FastFrameMatch matchFastFrameChain(const std::vector<FastTargetRes>& targets, const FastFrameChain& source,
                                          bool useLabelIndex, bool positional, bool& ambiguous) {
  const auto& index = useLabelIndex ? source.label : source.auth;
  FastFrameMatch match;
  match.reserve(targets.size());
  std::unordered_set<const FastFrameResidue*> usedResidues;
  std::unordered_set<int> usedLabels;
  usedResidues.reserve(targets.size() * 2 + 1);
  usedLabels.reserve(targets.size() * 2 + 1);
  bool multiple = false;
  for (const auto& target : targets) {
    const int number = positional ? target.r : target.output;
    auto found = index.find(number);
    if (found == index.end()) return {};
    const FastFrameResidue* selected = nullptr;
    for (uint32_t resIdx : found->second) {
      const FastFrameResidue* residue = &source.residues[resIdx];
      // Minimal ATOM loops may omit the component. HETATM always requires a positive match.
      if (residue->hetero && (target.component.empty() || residue->component.empty())) continue;
      if (!target.component.empty() && !residue->component.empty() && residue->component != target.component) continue;
      bool allAtoms = true;
      for (const auto& need : target.atoms) {
        if (!residue->findAtom(need.nameKey, need.name)) { allAtoms = false; break; }
      }
      if (!allAtoms) continue;
      if (selected) multiple = true;
      selected = residue;
    }
    if (!selected) return {};
    // Distinct target positions must map to distinct physical residues (including by mmCIF label_seq_id).
    if (!usedResidues.insert(selected).second) return {};
    if (selected->hasLabelSeq && !usedLabels.insert(selected->labelSeq).second) return {};
    match.push_back(selected);
  }
  ambiguous |= multiple;
  return match;
}

template <typename OutputResidue>
inline std::vector<float> propagationFrame(const std::string& path, const bioemu2::Features& F,
                                           const OutputResidue& outputResidue,
                                           const std::map<std::string, std::string>& chainLetter = {}) {
  FastFrameStore store;
  store.parse(path);
  const bool cif = store.cif;

  struct RawTargetChain {
    std::string id;
    std::vector<FastTargetRes> positions;
    std::unordered_map<int, uint32_t> posByR;
    bool hasLastR = false;
    int lastR = 0;
    uint32_t lastPosIdx = 0;
  };
  struct AtomRefSlot {
    uint32_t chainIdx = 0;
    uint32_t posIdx = 0;
    uint64_t nameKey = 0;
  };

  const size_t nAtoms = F.atomKeys.size();
  std::vector<RawTargetChain> rawChains;
  std::unordered_map<std::string_view, uint32_t> chainById;
  std::vector<AtomRefSlot> atomSlots(nAtoms);
  bool hasLastChain = false;
  std::string_view lastChainView;
  uint32_t lastChainIdx = 0;

  for (size_t i = 0; i < nAtoms; ++i) {
    const auto& [chain, r, name] = F.atomKeys[i];
    const std::string_view cv(chain);   // backed by const F.atomKeys (stable across rawChains growth)
    uint32_t cIdx = 0;
    if (hasLastChain && lastChainView == cv) {
      cIdx = lastChainIdx;
    } else {
      auto it = chainById.find(cv);
      if (it == chainById.end()) {
        cIdx = (uint32_t)rawChains.size();
        rawChains.push_back(RawTargetChain{chain, {}, {}, false, 0, 0});
        chainById.emplace(cv, cIdx);
      } else {
        cIdx = it->second;
      }
      hasLastChain = true;
      lastChainView = cv;
      lastChainIdx = cIdx;
    }
    auto& tc = rawChains[cIdx];
    uint32_t pIdx = 0;
    if (tc.hasLastR && tc.lastR == r) {
      pIdx = tc.lastPosIdx;
    } else {
      auto [pit, fresh] = tc.posByR.try_emplace(r, (uint32_t)tc.positions.size());
      pIdx = pit->second;
      if (fresh) {
        std::string comp;
        if (!F.labels.empty()) comp = cif ? F.labels.at(i) : F.labels.at(i).substr(0, 3);
        tc.positions.push_back(FastTargetRes{r, outputResidue(chain, r), std::move(comp), {}});
        tc.positions.back().atoms.reserve(8);
      }
      tc.hasLastR = true;
      tc.lastR = r;
      tc.lastPosIdx = pIdx;
    }
    const uint64_t nk = packShortAtomName(name);
    tc.positions[pIdx].atoms.push_back(FastTargetAtom{nk, name});
    atomSlots[i] = AtomRefSlot{cIdx, pIdx, nk};
  }

  // Sort target chains by ID and target residues by r to preserve exact std::map matching & failure order.
  const size_t nTargetChains = rawChains.size();
  std::vector<uint32_t> chainPerm(nTargetChains);
  for (size_t c = 0; c < nTargetChains; ++c) chainPerm[c] = (uint32_t)c;
  if (!std::is_sorted(chainPerm.begin(), chainPerm.end(),
                      [&](uint32_t a, uint32_t b) { return rawChains[a].id < rawChains[b].id; })) {
    std::sort(chainPerm.begin(), chainPerm.end(),
              [&](uint32_t a, uint32_t b) { return rawChains[a].id < rawChains[b].id; });
  }
  std::vector<uint32_t> newChainOf(nTargetChains);
  std::vector<std::vector<uint32_t>> newPosOf(nTargetChains);
  bool anyRemap = false;
  for (size_t sortedC = 0; sortedC < nTargetChains; ++sortedC) {
    const uint32_t rawC = chainPerm[sortedC];
    newChainOf[rawC] = (uint32_t)sortedC;
    if (rawC != sortedC) anyRemap = true;
    auto& pos = rawChains[rawC].positions;
    if (!std::is_sorted(pos.begin(), pos.end(), [](const FastTargetRes& a, const FastTargetRes& b) { return a.r < b.r; })) {
      anyRemap = true;
      const size_t m = pos.size();
      std::vector<uint32_t> pPerm(m);
      for (size_t k = 0; k < m; ++k) pPerm[k] = (uint32_t)k;
      std::sort(pPerm.begin(), pPerm.end(), [&](uint32_t a, uint32_t b) { return pos[a].r < pos[b].r; });
      std::vector<FastTargetRes> sortedPos;
      sortedPos.reserve(m);
      newPosOf[rawC].resize(m);
      for (size_t k = 0; k < m; ++k) {
        newPosOf[rawC][pPerm[k]] = (uint32_t)k;
        sortedPos.push_back(std::move(pos[pPerm[k]]));
      }
      pos = std::move(sortedPos);
    }
  }
  if (anyRemap) {
    for (auto& slot : atomSlots) {
      const uint32_t rawC = slot.chainIdx;
      if (!newPosOf[rawC].empty()) slot.posIdx = newPosOf[rawC][slot.posIdx];
      slot.chainIdx = newChainOf[rawC];
    }
  }

  // A namespace is a candidate only if it covers the entire job bijectively.
  // Never mix an author's match for one chain with a label match for another.
  std::vector<FastFrameMatch> chosen;
  std::string failure;
  for (bool byLabel : {false, true}) {
    if (byLabel && !cif) break;
    std::vector<FastFrameMatch> mapping;
    mapping.reserve(nTargetChains);
    std::set<std::pair<bool, std::string_view>> usedChains;
    bool ambiguous = false;
    for (size_t sc = 0; sc < nTargetChains; ++sc) {
      const auto& tc = rawChains[chainPerm[sc]];
      const std::string& chain = tc.id;
      auto letter = chainLetter.find(chain);
      const std::string_view id = !cif && letter != chainLetter.end() ? std::string_view(letter->second)
                                                                      : std::string_view(chain);
      FastFrameMatch best;
      std::pair<bool, std::string_view> sourceId;
      for (size_t ordIdx : store.sortedOrder) {
        const auto& source = store.chains[ordIdx];
        if ((byLabel ? source.labelId : source.authId) != id) continue;
        // With just one residue-number column (including PDB), try both
        // conventions on that column. Otherwise pair auth with output and label with position.
        for (bool positional : {false, true}) {
          const bool labelSeq = source.auth.empty() || (positional && !source.label.empty());
          auto match = matchFastFrameChain(tc.positions, source, labelSeq, positional, ambiguous);
          if (match.empty()) continue;
          if (!best.empty() && best != match) ambiguous = true;
          best = std::move(match);
          sourceId = {!source.labelId.empty(), source.labelId.empty() ? source.authId : source.labelId};
        }
      }
      if (best.empty() || !usedChains.insert(sourceId).second) {
        failure += (byLabel ? " label" : cif ? " auth" : " PDB") + std::string(" chain ") + chain
                 + (best.empty() ? " missing or incomplete" : " reuses a source chain");
        break;
      }
      mapping.push_back(std::move(best));
    }
    if (mapping.size() != nTargetChains || nTargetChains == 0) continue;
    if (ambiguous || (!chosen.empty() && chosen != mapping))
      throw std::runtime_error(path + " has ambiguous chain or residue mappings for this input");
    chosen = std::move(mapping);
  }
  if (chosen.empty())
    throw std::runtime_error(path + " lacks a complete one-to-one atom mapping for this input:" + failure);

  std::vector<float> flat(nAtoms * 3);
  float* dst = flat.data();
  for (size_t i = 0; i < nAtoms; ++i) {
    const auto& slot = atomSlots[i];
    const std::string_view nameView = std::get<2>(F.atomKeys[i]);
    const FastFrameAtom* atom = chosen[slot.chainIdx][slot.posIdx]->findAtom(slot.nameKey, nameView);
    auto makeErrKey = [&]() {
      const auto& tc = rawChains[chainPerm[slot.chainIdx]];
      return tc.id + ":" + std::to_string(tc.positions[slot.posIdx].output) + ":" + std::string(nameView);
    };
    if (atom->duplicate) throw std::runtime_error(path + " has ambiguous duplicate atom " + makeErrKey());
    for (int axis = 0; axis < 3; ++axis) {
      const std::string_view sv = trimWsView(atom->xyz[axis]);
      double value = NAN;
      if (!ccdParseStrictDouble(sv, value) || std::abs(value) > std::numeric_limits<float>::max())
        throw std::runtime_error(path + " has invalid Cartn_" + "xyz"[axis] + " coordinate for " + makeErrKey());
      dst[i * 3 + (size_t)axis] = (float)value;
    }
  }
  return flat;
}

using bioemu2::jsonQuote;

inline void appendJsonQuote(std::string& o, std::string_view s) {
  o.push_back('"');
  const char* d = s.data();
  const size_t n = s.size();
  size_t run = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = (unsigned char)d[i];
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    if (i > run) o.append(d + run, i - run);
    if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back((char)c); }
    else if (c == '\n') o.append("\\n", 2);
    else if (c == '\r') o.append("\\r", 2);
    else if (c == '\t') o.append("\\t", 2);
    else if (c == '\b') o.append("\\b", 2);
    else if (c == '\f') o.append("\\f", 2);
    else { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o.append(b, 6); }
    run = i + 1;
  }
  if (n > run) o.append(d + run, n - run);
  o.push_back('"');
}

inline void appendIntFast(std::string& o, int v) {
  if (v >= 0) {
    char buf[16];
    char* end = pdb_detail::writeUintDigits(buf, (uint32_t)v);
    o.append(buf, (size_t)(end - buf));
    return;
  }
  char buf[16];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof buf, v);
  (void)ec;
  o.append(buf, (size_t)(ptr - buf));
}

struct BxElemInfo {
  std::string quotedUpper;
  char pdbCol[4];
  uint8_t pdbColLen = 2;
  bool oneChar = true;
};

inline const std::vector<BxElemInfo>& bxElemTable() {
  static const std::vector<BxElemInfo> table = [] {
    const auto& syms = elementSymbols();
    std::vector<BxElemInfo> t(syms.size() + 1);
    auto fill = [](BxElemInfo& e, const std::string& raw) {
      std::string up = upper(raw);
      e.oneChar = raw.size() == 1;
      e.quotedUpper = jsonQuote(up);
      if (up.size() == 1) {
        e.pdbCol[0] = ' '; e.pdbCol[1] = up[0]; e.pdbColLen = 2;
      } else {
        const size_t n = std::min<size_t>(up.size(), sizeof(e.pdbCol));
        std::memcpy(e.pdbCol, up.data(), n);
        e.pdbColLen = (uint8_t)n;
      }
    };
    fill(t[0], "X");
    for (size_t i = 0; i < syms.size(); ++i) fill(t[i + 1], syms[i]);
    return t;
  }();
  return table;
}

}  // namespace bioemu2x

LF_PART_FN(2) Bioemu2Export exportBioemu2(const Args& args)
#if LF_PART_HAS(2)
{
  using namespace bioemu2x;
  Bioemu2Export out;
  std::string jobPath = args.option("job"), sequence = args.option("sequence");
  if (args.positional.empty() || (jobPath.empty() && sequence.empty()))
    throw std::runtime_error("usage: bioemu2-featurise <out dir> --job=<job.json> | --sequence=<SEQ>[:<SEQ>...]"
                             " [--mode=structure|equilibrium] [--contacts=<json>] [--propagate-from=<pdb|cif>] [--lag-ns=1]"
                             " [--propagation-steps=1] [--a3m=...] [--paired-a3m=...] [--max-msa=4092]");
  Json json;
  if (!jobPath.empty()) {
    detail::MappedReadFile mapped;
    if (mapped.open(jobPath)) json = parseJobJson(mapped.view());
    else json = parseJobJson(readFile(jobPath));
  } else {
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
  // (--lag-ns and --propagation-steps are read for a --propagate-from frame alone: without one the lag was never even
  //  parsed - --lag-ns=banana passed - and --propagation-steps=5 wrote meta/propagation_steps 0, a structure-mode input,
  //  and exited 0. A frame named and left empty, --propagate-from=, dropped the propagation the same way)
  if (args.given("propagate-from") && !propagating)
    throw std::runtime_error("--propagate-from=: a value left empty (give --propagate-from=<pdb|cif>, or leave the flag out)");
  if (!propagating)
    for (const char* n : {"lag-ns", "propagation-steps"})
      if (args.given(n)) throw std::runtime_error(std::string("--") + n + " describes a --propagate-from frame, and there is none");
  std::string mode = args.option("mode", propagating ? "equilibrium" : "structure");
  if (propagating && mode != "equilibrium") throw std::runtime_error("--propagate-from samples in equilibrium mode, not --mode=" + mode);
  if (mode != "structure" && mode != "equilibrium") throw std::runtime_error("--mode=" + mode + ": structure or equilibrium");

  // the components: the job's userCCD, standard/crosslinkers, fixtures, a local dictionary (--ccd), else RCSB cache
  std::map<std::string, std::string> user = job.userCcd;
  const char* homeEnv = std::getenv("HOME");
  std::string fixtures = (homeEnv && *homeEnv) ? std::string(homeEnv) + "/.cache/localfold/tools/fixtures/ccd" : "";
  std::string dictionary = args.option("ccd");
  std::map<std::string, std::string> cache;
  bioemu2::CcdReader ccd = [user, fixtures, dictionary, cache](const std::string& raw) mutable {
    std::string code = upper(raw);
    auto u = user.find(code);
    if (u != user.end()) return u->second;
    auto& standard = standardComponentTexts();
    auto s = standard.find(code);
    if (s != standard.end()) return s->second;
    if (const std::string* bridge = crosslinkerComponent(code)) return *bridge;
    code = ccdCode(raw);
    auto c = cache.find(code);
    if (c != cache.end()) return c->second;
    std::string text;
    if (!dictionary.empty()) text = ccdFileText(dictionary, code);
    else if (!fixtures.empty() && fetch::exists(fixtures + "/" + code + ".cif")) text = readFile(fixtures + "/" + code + ".cif");
    else text = ccdText(code);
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
    const bool merged = splitNonEmpty(args.option("a3m"), ',').size() == 1;
    std::map<std::string, size_t> bySequence;
    std::vector<uint8_t> hasRows(proteins.size(), 0);
    std::vector<std::string> upSeqs(proteins.size());
    for (size_t at = 0; at < proteins.size(); ++at) {     // (a homomer's alignment may be one copy wide: the later pieces are empty)
      hasRows[at] = hasAnyA3mRecord(unpaired[at]) ? 1 : 0;
      if (merged) upSeqs[at] = upper(proteins[at]->sequence);
      if (hasRows[at] && merged) bySequence.emplace(upSeqs[at], at);
    }
    std::vector<size_t> uFrom(proteins.size(), 0), pFrom(proteins.size(), 0);
    std::vector<size_t> uRefCount(unpaired.size(), 0), pRefCount(paired.size(), 0);
    for (size_t at = 0; at < proteins.size(); ++at) {
      if (merged && !bySequence.count(upSeqs[at]))
        throw std::runtime_error("the merged alignment has no columns for chain " + proteins[at]->id);
      const size_t from = merged ? (hasRows[at] ? at : bySequence[upSeqs[at]]) : at;
      const size_t fromPaired = !havePaired ? 0 : (merged && !hasAnyA3mRecord(paired[at]) ? from : at);
      uFrom[at] = from;
      ++uRefCount[from];
      if (havePaired) {
        pFrom[at] = fromPaired;
        ++pRefCount[fromPaired];
      }
    }
    for (size_t at = 0; at < proteins.size(); ++at) {
      const size_t fu = uFrom[at];
      proteins[at]->hasUnpaired = true;
      proteins[at]->unpairedMsa = (--uRefCount[fu] == 0) ? std::move(unpaired[fu]) : unpaired[fu];
      proteins[at]->hasPaired = havePaired;
      if (havePaired) {
        const size_t fp = pFrom[at];
        proteins[at]->pairedMsa = (--pRefCount[fp] == 0) ? std::move(paired[fp]) : paired[fp];
      } else {
        proteins[at]->pairedMsa.clear();
      }
    }
  }

  std::vector<bioemu2::Contact> contacts;
  std::string contactsPath = args.option("contacts");
  if (!contactsPath.empty()) contacts = bioemu2::parseContacts(parseJson(readFile(contactsPath)));
  // the page's Max MSA, when it overrides BioEmu2's own 4092 rows (shared/bioemu2/featurise.js `maxMsa`)
  if (args.has("max-msa"))
    throw std::runtime_error("BioEmu2 Max MSA : want a whole number of rows");
  const std::string rawMaxMsa = args.option("max-msa", std::to_string(bioemu2::MAX_SEQS));
  const double asked = lf::jsFlagNumberOf(rawMaxMsa);
  if (!std::isfinite(asked) || !(asked >= 1) || asked > INT32_MAX || asked != std::floor(asked))
    throw std::runtime_error("BioEmu2 Max MSA " + rawMaxMsa + ": want a whole number of rows");
  const int maxMsa = (int)asked;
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
  if (!numbering.model.empty()) {
    auto& resIdxVec = F.ints["residue_index"];
    const std::string* prevChain = nullptr;
    const std::vector<int>* prevModel = nullptr;
    for (size_t atom = 0; atom < F.atomKeys.size(); ++atom) {
      const auto& [chain, residue, name] = F.atomKeys[atom];
      if (!prevChain || *prevChain != chain) {
        prevChain = &chain;
        auto c = polymerAsym.find(chain);
        if (c == polymerAsym.end()) prevModel = nullptr;
        else {
          auto n = numbering.model.find(c->second);
          prevModel = (n != numbering.model.end()) ? &n->second : nullptr;
        }
      }
      if (prevModel)
        resIdxVec[F.tokenIdxAtAtom[atom]] =
            F.residueIdx[atom] + (prevModel->at(residue - 1) - prevModel->at(0)) - (residue - 1);
    }
  }

  // each chain's letter in the PDB records and the bonds (chain_letters.h)
  std::vector<std::string> chainIdsInOrder;
  for (const auto& ch : job.chains) chainIdsInOrder.push_back(ch.id);
  const std::vector<char> pdbLetters = pdbChainLetters(chainIdsInOrder);

  std::string propagateFrom = args.option("propagate-from");
  double propagationSteps = 1.0;
  if (args.given("propagation-steps")) {             // (as above: --propagation-steps= asked for a number)
    const std::string raw = args.option("propagation-steps");
    propagationSteps = lf::jsFlagNumberOf(raw);
    if (!std::isfinite(propagationSteps) || propagationSteps < 1 || propagationSteps > INT32_MAX || propagationSteps != std::floor(propagationSteps))
      throw std::runtime_error("BioEmu2 --propagation-steps=" + raw + ": want a whole number >= 1");
  }
  std::vector<float> x0;
  if (!propagateFrom.empty()) {
    const std::string rawLag = args.option("lag-ns", "1");
    const double lagNs = lf::jsNumberOf(rawLag);
    if (!std::isfinite(lagNs) || !(lagNs > 0))
      throw std::runtime_error("BioEmu2 --lag-ns=" + rawLag + ": want a positive finite number");
    std::map<std::string, std::string> letterOf;
    for (size_t c = 0; c < job.chains.size(); ++c)
      letterOf[job.chains[c].id] = std::string(1, pdbLetters[c]);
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
  if (T > 0) {
    const int* maskPtr = F.ints.at("msa_mask").data();
    for (int s = 0; s < S; ++s) {
      const int* row = maskPtr + (size_t)s * (size_t)T;
      for (int t = 0; t < T; ++t) {
        if (row[t] != 0) { ++nValid; break; }
      }
    }
  }
  bool steering = false;
  std::string stereoPath;
  for (auto& a : args.list) {
    if (a == "--steering") steering = true;
    else if (a.rfind("--steering=", 0) == 0) {
      // (--steering= is a table the caller meant to name and did not: an empty path read as the bare flag, so the run
      //  fetched BioEmu2's own stereo_chemistry.yaml, steered with it and exited 0)
      steering = true; stereoPath = a.substr(11);
      if (stereoPath.empty())
        throw std::runtime_error("--steering=: a value left empty (--steering=<stereo_chemistry.yaml>, or --steering on its own for BioEmu2's table)");
    }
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
  {
    auto& cc = F.ints.at("contact_conditioning");
    const size_t nPairs = (size_t)T * (size_t)T;
    if (contactsPath.empty()) {
      std::vector<int>{}.swap(cc);
      E.iRaw("contact_class", RawWords::zeroed(nPairs));
    } else {
      RawWords cls = RawWords::zeroed(nPairs);
      int* cp = cls.asInt();
      const int* src = cc.data();
      for (size_t p = 0; p < nPairs; ++p) {
        const int* row = src + p * 5;
        if (row[4]) cp[p] = 4;
        else if (row[3]) cp[p] = 3;
        else if (row[2]) cp[p] = 2;
        else if (row[1]) cp[p] = 1;
      }
      std::vector<int>{}.swap(cc);
      E.iRaw("contact_class", std::move(cls));
    }
  }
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

  // (every declared bond, a coordination bond's too: the model never read one, the structure states it; and a cyclic
  // chain's ring bond, which the featuriser declared - shared/bioemu2/featurise.js bioemu2DeclaredBonds's twin)
  auto declared = job.bonds;
  declared.insert(declared.end(), job.coordination.begin(), job.coordination.end());
  for (auto& ring : ringBonds(job)) declared.push_back(ring);
  const bool hasDeclared = !declared.empty();

  // the structure's records and the output's tokens, in the job's chain order
  const size_t nChains = job.chains.size();
  const size_t nAtomKeys = F.atomKeys.size();
  std::vector<std::vector<int>> atomsOfChain(nChains);
  std::unordered_map<std::string_view, size_t> chainIdxById;
  chainIdxById.reserve(nChains * 2 + 1);
  for (size_t c = 0; c < nChains; ++c) chainIdxById.emplace(job.chains[c].id, c);
  {
    bool hasPrev = false;
    std::string_view prevId;
    size_t prevIdx = 0;
    for (size_t atom = 0; atom < nAtomKeys; ++atom) {
      const std::string_view cid = std::get<0>(F.atomKeys[atom]);
      if (!hasPrev || prevId != cid) {
        auto it = chainIdxById.find(cid);
        if (it == chainIdxById.end()) continue;
        prevId = cid;
        prevIdx = it->second;
        hasPrev = true;
      }
      atomsOfChain[prevIdx].push_back((int)atom);
    }
  }

  std::vector<std::pair<LinkEnd, LinkEnd>> linkBonds;
  std::unordered_set<uint64_t> linkResidueTargets;
  auto packLinkRes = [](char ch, int res) noexcept -> uint64_t {
    return ((uint64_t)(unsigned char)ch << 32) | (uint32_t)res;
  };
  if (hasDeclared) {
    auto letterFor = [&](const std::string& id) -> std::string {
      auto it = chainIdxById.find(id);
      if (it == chainIdxById.end()) return id;
      const size_t c = it->second;
      return std::string(1, pdbLetters[c]);
    };
    linkBonds.reserve(declared.size());
    linkResidueTargets.reserve(declared.size() * 2 + 1);
    for (const auto& [a, b] : declared) {
      LinkEnd la{letterFor(a.chain), outputResidue(a.chain, a.residue), a.atom};
      LinkEnd lb{letterFor(b.chain), outputResidue(b.chain, b.residue), b.atom};
      if (la.chain.size() == 1) linkResidueTargets.insert(packLinkRes(la.chain[0], la.residue));
      if (lb.chain.size() == 1) linkResidueTargets.insert(packLinkRes(lb.chain[0], lb.residue));
      linkBonds.emplace_back(std::move(la), std::move(lb));
    }
  }
  const bool collectLinks = !linkResidueTargets.empty();
  std::map<std::string, std::string> linkHeads;

  struct AtomKeyView {
    std::string_view chain;
    int residue;
    std::string_view atom;
    bool operator==(const AtomKeyView& o) const noexcept {
      return residue == o.residue && chain == o.chain && atom == o.atom;
    }
  };
  struct AtomKeyViewHash {
    size_t operator()(const AtomKeyView& k) const noexcept {
      size_t h = std::hash<std::string_view>{}(k.chain);
      h ^= (size_t)(uint32_t)k.residue * 2654435761u + (h << 6) + (h >> 2);
      h ^= std::hash<std::string_view>{}(k.atom) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    }
  };
  std::unordered_map<AtomKeyView, int, AtomKeyViewHash> atomOrder;
  if (hasDeclared) atomOrder.reserve(nAtomKeys * 2 + 1);

  const auto& elemTbl = bxElemTable();
  const int maxElemZ = (int)elemTbl.size() - 1;
  std::vector<std::string> quotedChainIds(nChains);
  for (size_t c = 0; c < nChains; ++c) quotedChainIds[c] = jsonQuote(job.chains[c].id);

  std::string pdb, atomMetadata;
  pdb.reserve(nAtomKeys * 81 + nChains * 4 + 32);
  atomMetadata.reserve(nAtomKeys * 44 + 32);
  std::vector<int> outTokens;
  std::vector<uint32_t> tokenChainIdx;
  std::vector<int> tokenResIds;
  outTokens.reserve((size_t)std::max(T, 0));
  tokenChainIdx.reserve((size_t)std::max(T, 0));
  tokenResIds.reserve((size_t)std::max(T, 0));

  int serial = 1;
  for (size_t c = 0; c < nChains; ++c) {
    const bioemu2::Chain& chain = job.chains[c];
    const std::string& id = chain.id;
    const std::string& qId = quotedChainIds[c];
    const bool polymerChain = chain.kind == "protein" || chain.kind == "rna" || chain.kind == "dna";
    const bool nucleicChain = chain.kind == "dna" || chain.kind == "rna";
    std::vector<int> modPositions;
    if (!chain.modifications.empty()) {
      modPositions.reserve(chain.modifications.size());
      for (const auto& m : chain.modifications) modPositions.push_back(m.position);
      std::sort(modPositions.begin(), modPositions.end());
    }
    const std::vector<int>* outResMap = nullptr;
    if (polymerChain && !numbering.output.empty()) {
      auto pa = polymerAsym.find(id);
      if (pa != polymerAsym.end()) {
        auto nm = numbering.output.find(pa->second);
        if (nm != numbering.output.end()) outResMap = &nm->second;
      }
    }
    const char letterChar = pdbLetters[c];
    int lastToken = -1;
    for (int atom : atomsOfChain[c]) {
      const auto& ak = F.atomKeys[(size_t)atom];
      const int residue = std::get<1>(ak);
      const std::string& name = std::get<2>(ak);
      const int outRes = outResMap ? outResMap->at((size_t)(residue - 1)) : residue;
      const int token = F.tokenIdxAtAtom[(size_t)atom];
      if (token != lastToken) {
        outTokens.push_back(token);
        tokenChainIdx.push_back((uint32_t)c);
        tokenResIds.push_back(outRes);
        lastToken = token;
      }
      const bool het = !polymerChain ||
                       (!modPositions.empty() && std::binary_search(modPositions.begin(), modPositions.end(), residue));
      const std::string& rawLabel = F.labels[(size_t)atom];
      char paddedResBuf[3];
      std::string_view resView(rawLabel);
      if (!het && nucleicChain && rawLabel != "UNK" && rawLabel.size() < 3) {
        const size_t pad = 3 - rawLabel.size();
        std::memset(paddedResBuf, ' ', pad);
        std::memcpy(paddedResBuf + pad, rawLabel.data(), rawLabel.size());
        resView = std::string_view(paddedResBuf, 3);
      }
      const int z = F.element[(size_t)atom];
      const BxElemInfo& elem = elemTbl[(z >= 1 && z <= maxElemZ) ? (size_t)z : 0];
      if (hasDeclared) {
        const int ord = (int)atomOrder.size();
        atomOrder[AtomKeyView{std::get<0>(ak), residue, name}] = ord;
      }

      if (!atomMetadata.empty()) atomMetadata.push_back(',');
      atomMetadata.push_back('[');
      appendIntFast(atomMetadata, atom);
      atomMetadata.push_back(',');
      atomMetadata.append(qId);
      atomMetadata.push_back(',');
      appendIntFast(atomMetadata, outRes);
      atomMetadata.push_back(',');
      appendJsonQuote(atomMetadata, resView);
      atomMetadata.push_back(',');
      appendJsonQuote(atomMetadata, name);
      atomMetadata.push_back(',');
      atomMetadata.append(elem.quotedUpper);
      atomMetadata.push_back(',');
      appendIntFast(atomMetadata, F.molType[(size_t)atom] + 1);
      atomMetadata.append(het ? ",1]" : ",0]", 3);

      char line[128];
      char* p = line;
      std::memcpy(p, het ? "HETATM" : "ATOM  ", 6);
      p += 6;
      p = pdb_detail::writeUintPadded5(p, (uint32_t)(serial % 100000));
      *p++ = ' ';
      if (name.size() < 4 && elem.oneChar) {
        *p++ = ' ';
        std::memcpy(p, name.data(), name.size());
        p += name.size();
        if (name.size() < 3) { std::memset(p, ' ', 3 - name.size()); p += 3 - name.size(); }
      } else {
        const size_t nCopy = std::min<size_t>(name.size(), 4);
        std::memcpy(p, name.data(), nCopy);
        p += nCopy;
        if (nCopy < 4) { std::memset(p, ' ', 4 - nCopy); p += 4 - nCopy; }
      }
      *p++ = ' ';
      {
        const size_t rnLen = std::min<size_t>(resView.size(), 3);
        if (rnLen < 3) { std::memset(p, ' ', 3 - rnLen); p += 3 - rnLen; }
        std::memcpy(p, resView.data(), rnLen);
        p += rnLen;
      }
      *p++ = ' ';
      *p++ = letterChar;
      char rbuf[16];
      auto [rptr, rec] = std::to_chars(rbuf, rbuf + sizeof rbuf, outRes);
      (void)rec;
      const size_t rlen = (size_t)(rptr - rbuf);
      if (rlen < 4) {
        const size_t lp = 4 - rlen;
        std::memset(p, ' ', lp);
        std::memcpy(p + lp, rbuf, rlen);
        std::memset(p + 4, ' ', 4);
        p += 8;
      } else if (rlen < 8) {
        std::memcpy(p, rbuf, rlen);
        std::memset(p + rlen, ' ', 8 - rlen);
        p += 8;
      } else {
        std::memcpy(p, rbuf, rlen);
        p += rlen;
      }
      if (collectLinks) {
        const int linkRes = (rlen <= 5) ? outRes : std::stoi(std::string(line + 22, 5));
        if (linkResidueTargets.count(packLinkRes(letterChar, linkRes))) {
          const std::string_view atomField = trimWsView(std::string_view(line + 12, 4));
          std::string key;
          key.reserve(20);
          key.push_back(letterChar);
          key.push_back(':');
          appendIntFast(key, linkRes);
          key.push_back(':');
          key.append(atomField.data(), atomField.size());
          linkHeads.emplace(std::move(key), std::string(line, 27));
        }
      }
      p = pdb_detail::writeExactIntPadded8(p, (uint32_t)(atom / 1000));
      p = pdb_detail::writeExactIntPadded8(p, (uint32_t)(atom % 1000));
      std::memcpy(p, "   0.000  1.00  0.00          ", 30);
      p += 30;
      std::memcpy(p, elem.pdbCol, elem.pdbColLen);
      p += elem.pdbColLen;
      *p++ = '\n';
      pdb.append(line, (size_t)(p - line));
      ++serial;
    }
    pdb.append("TER\n", 4);
  }
  // ...and a LINK record for each declared bond (a crosslink's two among them), first (export_input.mjs): the native
  // port copies every line that is not an atom record, so the fold's PDB carries them
  if (hasDeclared && !linkHeads.empty()) {
    std::string links;
    links.reserve(linkBonds.size() * 74);
    for (const auto& [from, to] : linkBonds) {
      auto a = linkHeads.find(from.chain + ":" + std::to_string(from.residue) + ":" + from.atom);
      auto b = linkHeads.find(to.chain + ":" + std::to_string(to.residue) + ":" + to.atom);
      if (a != linkHeads.end() && b != linkHeads.end()) {
        links += linkLine(a->second, b->second);
        links.push_back('\n');
      }
    }
    if (!links.empty()) {
      pdb.append("END\n", 4);
      links.append(pdb);
      out.pdb = std::move(links);
    } else {
      pdb.append("END\n", 4);
      out.pdb = std::move(pdb);
    }
  } else {
    pdb.append("END\n", 4);
    out.pdb = std::move(pdb);
  }

  std::string conf;
  conf.reserve(outTokens.size() * 16 + atomMetadata.size() + declared.size() * 16 + 128);
  conf.append("{\"tokens\":[", 11);
  for (size_t i = 0; i < outTokens.size(); ++i) {
    if (i) conf.push_back(',');
    appendIntFast(conf, outTokens[i]);
  }
  conf.append("],\"token_chain_ids\":[", 21);
  for (size_t i = 0; i < tokenChainIdx.size(); ++i) {
    if (i) conf.push_back(',');
    conf.append(quotedChainIds[tokenChainIdx[i]]);
  }
  conf.append("],\"token_res_ids\":[", 19);
  for (size_t i = 0; i < tokenResIds.size(); ++i) {
    if (i) conf.push_back(',');
    appendIntFast(conf, tokenResIds[i]);
  }
  conf.append("],\"atoms\":[", 11);
  conf.append(atomMetadata);
  conf.append("],\"bonds\":[", 11);
  bool firstBond = true;
  for (const auto& [a, b] : declared) {
    auto ai = atomOrder.find(AtomKeyView{a.chain, a.residue, a.atom});
    auto bi = atomOrder.find(AtomKeyView{b.chain, b.residue, b.atom});
    if (ai == atomOrder.end() || bi == atomOrder.end()) throw std::runtime_error("Output bond references a missing atom");
    if (!firstBond) conf.push_back(',');
    conf.push_back('[');
    appendIntFast(conf, ai->second);
    conf.push_back(',');
    appendIntFast(conf, bi->second);
    conf.push_back(']');
    firstBond = false;
  }
  conf.push_back(']');
  if (needPhysicality) {
    conf.append(",\"physicality\":", 15);
    conf.append(input::dump(bioemu2::physicality::metadata(F, job, outputResidue)));
  }
  conf.push_back('}');
  out.confidence = std::move(conf);
  out.said = std::to_string(T) + " tokens, " + std::to_string(F.atoms) + " atoms (" + std::to_string(N) + " padded), "
           + std::to_string(S) + " MSA rows, " + mode
           + (!hasX0 ? "" : ", propagating " + jsNumber(propagationSteps) + " step(s)") + " -> " + args.positional;
  return out;
}
#else
;
#endif

}  // namespace lf
