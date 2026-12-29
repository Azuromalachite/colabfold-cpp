// Each family's conventions, from ONE table (dialects.inc: a convention a row, a family a column) and its variants
// (variants.h). Everything else is derived here, by name:
//   dialectRows()     each family's and variant's stated conventions, in the table's order
//   familyFor(name)   the featuriser's FamilyFlags, every field converted strictly (an unknown value is refused)
//   dialectWalk(row)  the weight walk's `trunk.dialect.*` metadata lines (af3_weights.h)
// (included by tables.h inside namespace lf, after FamilyFlags)

struct DialectKey { const char* key; std::vector<const char*> cells; };   // a cell per dialectFamilies() column
#include "dialects.inc"

struct DialectRow {
  std::string name, base;                                    // base: a variant's family, else empty
  std::vector<std::pair<std::string, std::string>> values;   // the stated conventions (an undefined one is absent)
  std::string_view valueView(std::string_view key) const noexcept {
    for (const auto& [k, v] : values) if (k == key) return v;
    return {};                                               // undefined
  }
  std::string value(const std::string& key) const {
    const std::string_view v = valueView(key);
    return std::string(v);                                   // undefined -> ""
  }
};

#include "variants.h"

namespace dialect_detail {
inline uint64_t hashSv(std::string_view s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}
}  // namespace dialect_detail

inline const std::vector<DialectRow>& dialectRows() {
  static const std::vector<DialectRow> rows = [] {
    std::vector<DialectRow> t;
    const auto& fams = dialectFamilies();
    const auto& vars = familyVariants();
    const auto& keys = dialectKeys();
    t.reserve(fams.size() + vars.size());
    for (size_t c = 0; c < fams.size(); ++c) {
      DialectRow r{fams[c], "", {}};
      r.values.reserve(keys.size());
      for (const auto& k : keys) {
        if (k.cells.size() != fams.size()) throw std::runtime_error(std::string("dialects.inc: ") + k.key + " has " +
            std::to_string(k.cells.size()) + " cells for " + std::to_string(fams.size()) + " families");
        if (*k.cells[c]) r.values.emplace_back(k.key, k.cells[c]);
      }
      t.push_back(std::move(r));
    }
    for (const auto& v : vars) {
      const DialectRow* b = nullptr;
      for (const auto& r : t) if (r.name == v.base) b = &r;
      if (!b) throw std::runtime_error(std::string("variant ") + v.name + ": no family " + v.base);
      DialectRow r = *b;
      r.name = v.name;
      r.base = v.base;
      for (const auto& [key, value] : v.set) {
        bool found = false;
        for (auto& kv : r.values) if (kv.first == key) { kv.second = value; found = true; }
        if (!found) throw std::runtime_error(std::string("variant ") + v.name + " overrides " + key +
                                             ", which dialects.inc does not have: add the row first");
      }
      t.push_back(std::move(r));
    }
    return t;
  }();
  return rows;
}

namespace dialect_detail {
inline size_t dialectRowIndex(std::string_view model) {
  struct NameTable {
    struct Entry { std::string_view name; size_t idx = 0; uint8_t used = 0; };
    std::vector<Entry> slots;
    size_t mask = 0;
    void insert(std::string_view name, size_t idx) {
      const uint64_t h = hashSv(name);
      size_t p = (size_t)h & mask;
      while (slots[p].used) {
        if (slots[p].name == name) return;
        p = (p + 1u) & mask;
      }
      slots[p] = {name, idx, 1};
    }
    size_t find(std::string_view name) const noexcept {
      if (slots.empty()) return SIZE_MAX;
      size_t p = (size_t)hashSv(name) & mask;
      while (slots[p].used) {
        if (slots[p].name == name) return slots[p].idx;
        p = (p + 1u) & mask;
      }
      return SIZE_MAX;
    }
  };
  static const NameTable table = [] {
    const auto& rows = dialectRows();
    const auto& aliases = familyAliases();
    size_t cap = 16;
    while (cap < (rows.size() + aliases.size()) * 2u + 1u) cap <<= 1;
    NameTable nt;
    nt.slots.assign(cap, {});
    nt.mask = cap - 1u;
    for (size_t i = 0; i < rows.size(); ++i) nt.insert(rows[i].name, i);
    for (const auto& [alias, name] : aliases) {
      for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].name == name) { nt.insert(alias, i); break; }
      }
    }
    return nt;
  }();
  const size_t hit = table.find(model);
  if (hit != SIZE_MAX) return hit;
  std::string known;
  for (const auto& r : dialectRows()) known += (known.empty() ? "" : ", ") + r.name;
  throw std::runtime_error("no AF3 dialect for model \"" + std::string(model) + "\"; known: " + known);
}
}  // namespace dialect_detail

inline const DialectRow& dialectRow(std::string_view model) {
  return dialectRows()[dialect_detail::dialectRowIndex(model)];
}

// the name a family-keyed choice goes by: a variant's family, else the name itself
inline std::string familyBase(std::string_view name) {
  const DialectRow& r = dialectRow(name);
  return r.base.empty() ? r.name : r.base;
}

// ---------------------------------------------------------------- the featuriser's view
namespace dialect_detail {
inline std::string cell(const DialectRow& r, const std::string& key) { return r.value(key); }
[[noreturn]] inline void refuse(const DialectRow& r, std::string_view key, std::string_view v) {
  throw std::runtime_error("dialects.inc: " + r.name + "." + std::string(key) + " is " +
                           (v.empty() ? std::string("undefined") : std::string(v)) +
                           ", which the featuriser does not read");
}

struct RowKeyIndex {
  const DialectRow& r;
  uint16_t stackSlots[256];
  std::vector<uint32_t> heapSlots;
  size_t mask = 0;
  bool useHeap = false;

  explicit RowKeyIndex(const DialectRow& row) : r(row) {
    const size_t n = r.values.size();
    size_t cap = 16;
    while (cap < n * 2u + 1u) cap <<= 1;
    mask = cap - 1u;
    if (cap <= 256u && n < 0xffffu) {
      std::memset(stackSlots, 0, cap * sizeof(uint16_t));
      for (size_t i = 0; i < n; ++i) {
        const std::string_view key = r.values[i].first;
        size_t p = (size_t)hashSv(key) & mask;
        while (stackSlots[p] != 0) {
          if (r.values[stackSlots[p] - 1u].first == key) break;
          p = (p + 1u) & mask;
        }
        if (stackSlots[p] == 0) stackSlots[p] = (uint16_t)(i + 1u);
      }
    } else {
      useHeap = true;
      heapSlots.assign(cap, 0u);
      for (size_t i = 0; i < n; ++i) {
        const std::string_view key = r.values[i].first;
        size_t p = (size_t)hashSv(key) & mask;
        while (heapSlots[p] != 0u) {
          if (r.values[heapSlots[p] - 1u].first == key) break;
          p = (p + 1u) & mask;
        }
        if (heapSlots[p] == 0u) heapSlots[p] = (uint32_t)(i + 1u);
      }
    }
  }

  std::string_view get(std::string_view key) const noexcept {
    size_t p = (size_t)hashSv(key) & mask;
    if (!useHeap) {
      while (const uint16_t e = stackSlots[p]) {
        const auto& kv = r.values[e - 1u];
        if (kv.first == key) return kv.second;
        p = (p + 1u) & mask;
      }
    } else {
      while (const uint32_t e = heapSlots[p]) {
        const auto& kv = r.values[e - 1u];
        if (kv.first == key) return kv.second;
        p = (p + 1u) & mask;
      }
    }
    return {};
  }
};

inline bool flagView(const DialectRow& r, std::string_view key, std::string_view v) {
  if (v == "true") return true;
  if (v == "false") return false;
  refuse(r, key, v);
}
inline bool flag(const DialectRow& r, const std::string& key) {
  return flagView(r, key, r.valueView(key));
}
inline int codeView(const DialectRow& r, std::string_view key, std::string_view v,
                    std::initializer_list<std::pair<const char*, int>> codes) {
  for (const auto& [text, n] : codes) if (v == text) return n;
  refuse(r, key, v);
}
inline int code(const DialectRow& r, const std::string& key, std::initializer_list<std::pair<const char*, int>> codes) {
  return codeView(r, key, r.valueView(key), codes);
}
inline int parseIntView(std::string_view v) {
  size_t i = 0;
  const size_t n = v.size();
  while (i < n && std::isspace((unsigned char)v[i])) ++i;
  if (i < n) {
    bool neg = false;
    size_t s = i;
    if (v[s] == '-' || v[s] == '+') { neg = v[s] == '-'; ++s; }
    if (s < n && (unsigned)(v[s] - '0') < 10u) {
      int64_t val = 0;
      bool ok = true;
      size_t j = s;
      while (j < n && (unsigned)(v[j] - '0') < 10u) {
        val = val * 10 + (v[j] - '0');
        if (val > 2147483648LL) { ok = false; break; }
        ++j;
      }
      if (ok) {
        const int64_t signedVal = neg ? -val : val;
        if (signedVal >= INT32_MIN && signedVal <= INT32_MAX) return (int)signedVal;
      }
    }
  }
  return std::stoi(std::string(v));
}
inline int numberView(const DialectRow& r, std::string_view key, std::string_view v, int ifNull) {   // a number, or null
  if (v == "null") return ifNull;
  if (!v.empty() && (std::isdigit((unsigned char)v[0]) || v[0] == '-')) return parseIntView(v);
  refuse(r, key, v);
}
inline int number(const DialectRow& r, const std::string& key, int ifNull) {
  return numberView(r, key, r.valueView(key), ifNull);
}
inline std::vector<int> listView(std::string_view v) {   // "[71, 103]"
  std::vector<int> out;
  const std::string_view body = v.substr(1, v.size() - 2);
  size_t at = 0;
  while (at < body.size()) {
    const size_t end = body.find(',', at);
    const std::string_view one = body.substr(at, end == std::string_view::npos ? std::string_view::npos : end - at);
    if (one.find_first_not_of(' ') != std::string_view::npos) out.push_back(parseIntView(one));
    if (end == std::string_view::npos) break;
    at = end + 1;
  }
  return out;
}
inline std::vector<int> list(const std::string& v) { return listView(v); }
}  // namespace dialect_detail

inline FamilyFlags familyFlagsOf(const DialectRow& r) {
  using namespace dialect_detail;
  const RowKeyIndex idx(r);
  auto gflag = [&](std::string_view k) { return flagView(r, k, idx.get(k)); };
  auto gcode = [&](std::string_view k, std::initializer_list<std::pair<const char*, int>> codes) {
    return codeView(r, k, idx.get(k), codes);
  };
  auto gnum = [&](std::string_view k, int ifNull) { return numberView(r, k, idx.get(k), ifNull); };
  FamilyFlags f;
  f.name = r.name;
  f.base = r.base;
  f.symmetriseBonds = gflag("symmetriseBonds");
  f.centreRefConformers = gflag("centreRefConformers");
  f.paddedAtomKeys = gflag("paddedAtomKeys");
  f.qblockAtomKeys = gflag("qblockAtomKeys");
  f.dropTerminalAtoms = gcode("dropTerminalAtoms", {{"false", 0}, {"true", 1}, {"s:nucleic", 2}, {"s:protein", 3}, {"s:all", 4}});
  f.dedupeSelfMsa = gcode("dedupeSelfMsa", {{"", -1}, {"false", 0}, {"true", 1}});
  f.atomizedElementNames = gflag("atomizedElementNames");
  f.atomizedUnknownRestype = gcode("atomizedUnknownRestype",
                                   {{"false", 0}, {"true", 1}, {"s:nucleic", 2}, {"s:chai", 3}, {"s:aatype", 4}});
  f.atomizedUnknownMsa = gflag("atomizedUnknownMsa");
  f.atomizedBackboneBonds = gcode("atomizedBackboneBonds", {{"false", 0}, {"true", 1}, {"s:both", 2}});
  f.modifiedAsOneToken = gflag("modifiedAsOneToken");
  f.entityKey = gcode("entityKey", {{"s:letters", 0}, {"s:kind", 1}, {"s:residues", 2}, {"s:helico", 3}, {"s:chain", 4}});
  f.chaiMsaFeatures = gflag("chaiMsaFeatures");
  const bool fused = idx.get("fusedTemplateLayout") != "null";
  f.fusedDistogramBins = fused ? gnum("fusedTemplateLayout.distogramBins", 0) : 0;
  f.fusedRestypes = fused ? gnum("fusedTemplateLayout.restypes", 0) : 0;
  f.boltz2TemplateFeatures = gflag("boltz2TemplateFeatures");
  f.rosettafold3TemplateFeatures = gflag("rosettafold3TemplateFeatures");
  f.templateFeatureMeanOnePass = gflag("templateFeatureMeanOnePass");
  f.emptyTemplateAatype = gnum("emptyTemplateAatype", -1);
  f.templateVisibilityByCoverage = gflag("templateVisibilityByCoverage");
  f.chaiTemplates = gflag("chaiTemplates");
  f.templateStackOuterResidual = gflag("templateStackOuterResidual");
  f.chaiTokenEmbedding = gflag("chaiTokenEmbedding");
  f.structuralTokens = gflag("structuralTokens");
  f.chiralCentres = gflag("chiralCentres");
  {
    const std::string_view v = idx.get("emptyTemplateRestypeColumns");
    if (v.empty()) f.emptyColumnsState = 0;
    else if (v == "null") f.emptyColumnsState = 1;
    else if (v.front() == '[' && v.back() == ']') { f.emptyColumnsState = 2; f.emptyColumns = listView(v); }
    else refuse(r, "emptyTemplateRestypeColumns", v);
  }
  f.rawLastConformer = gflag("rawLastConformer");
  f.declaredPolymerBonds = gcode("declaredPolymerBonds", {{"null", 0}, {"s:all", 1}, {"s:discontinuous", 2}, {"s:ligand", 3}});
  f.templateGapWhereNoAtoms = gflag("templateGapWhereNoAtoms");
  f.ccdUnknownResidue = gcode("ccdUnknownResidue", {{"false", 0}, {"true", 1}, {"s:cb", 2}});
  f.mainMsaCap = gnum("mainMsaCap", 0);
  f.mainMsaKeepRepeats = gflag("mainMsaKeepRepeats");
  f.declaredBondFeature = gflag("declaredBondFeature");
  f.chaiConformers = gflag("chaiConformers");
  f.nativeNonproteinMsa = gflag("nativeNonproteinMsa");
  f.translateConformers = gcode("translateConformers", {{"false", 0}, {"true", 1}, {"s:normal", 2}, {"s:global", 3}});
  f.declaredBondLeavingAtoms = gflag("declaredBondLeavingAtoms");
  f.keepLigandLeavingAtoms = gflag("keepLigandLeavingAtoms");
  f.dnaGapMsa = gflag("dnaGapMsa");
  f.modifiedLeavingAtEnds = gflag("modifiedLeavingAtEnds");
  f.modifiedNucleotideKeepsOp3 = gflag("modifiedNucleotideKeepsOp3");
  f.modifiedProteinLetter = gflag("modifiedProteinLetter");
  f.unresolvedLeavingAtoms = gflag("unresolvedLeavingAtoms");
  f.ligandMsaUnk = gflag("ligandMsaUnk");
  f.ligandResidueRestype = gflag("ligandResidueRestype");
  f.mseResidue = gcode("mseResidue", {{"s:met", 0}, {"s:atomised", 1}, {"null", 2}});
  f.proteinOnlyMsa = gflag("proteinOnlyMsa");
  f.zeroDeletions = gflag("zeroDeletions");
  f.profileOverAllRows = gflag("profileOverAllRows");
  f.protenixUnpairedMsa = gflag("protenixUnpairedMsa");
  f.atomizeLigandBonded = gflag("atomizeLigandBonded");
  f.declaredBondCharge = gflag("declaredBondCharge");
  f.rf3ProfileMsa = gflag("rf3ProfileMsa");
  f.if2ProfileMsa = gflag("if2ProfileMsa");
  f.templateModified = gcode("templateModified", {{"null", 0}, {"s:parent", 0}, {"s:unk_n", 1}, {"s:drop_hit", 2}, {"s:unk_restype", 3}});
  f.templateAltlocFirst = gflag("templateAltlocFirst");
  f.templateBoltzOffsets = gflag("templateBoltzOffsets");
  {
    const std::string_view v = idx.get("constraintFamily");
    if (v == "null") f.constraintFamily = "";
    else if (v.size() >= 2 && v[0] == 's' && v[1] == ':') f.constraintFamily.assign(v.data() + 2, v.size() - 2);
    else refuse(r, "constraintFamily", v);
  }
  f.protenixConformers = gflag("protenixConformers");
  f.boltz2ConformerSets = gflag("boltz2ConformerSets");
  f.intellifold2Conformers = gflag("intellifold2Conformers");
  f.helixfold3Conformers = gflag("helixfold3Conformers");
  f.hf3EmptyTemplates = gflag("hf3EmptyTemplates");
  f.hf3Features = gflag("hf3Features");
  f.hf3TemplateFeatures = gflag("hf3TemplateFeatures");
  f.dedupeUnpairedMsa = gflag("dedupeUnpairedMsa");
  f.canonicalSmilesNames = gflag("canonicalSmilesNames");
  f.emptyTemplateGapAll = gflag("emptyTemplateGapAll");
  f.unknownMasked = gflag("unknownMasked");
  f.msaFree = gflag("msaFree");
  f.ccdIdealConformers = gflag("ccdIdealConformers");
  f.nucleicUnknownRepC1 = gflag("nucleicUnknownRepC1");
  f.noTemplateEmbedder = gflag("noTemplateEmbedder");
  f.templateResolvedOnly = gflag("templateResolvedOnly");
  f.templateUncoveredChainGap = gflag("templateUncoveredChainGap");
  f.protenixTemplateSlots = gflag("protenixTemplateSlots");
  f.rdkitCcdBonds = gflag("rdkitCcdBonds");
  f.ccdRestype = gflag("ccdRestype");
  f.targetDnClass = gflag("targetDnClass");
  f.protenixDnClass = gflag("protenixDnClass");
  {
    const std::string_view v = idx.get("familyMsa");
    if (v == "null") f.familyMsa = "";
    else if (v == "s:boltz2" || v == "s:intellifold2" || v == "s:rosettafold3" || v == "s:protenix" || v == "s:nucleo")
      f.familyMsa.assign(v.data() + 2, v.size() - 2);
    else refuse(r, "familyMsa", v);
  }
  return f;
}

inline const std::vector<FamilyFlags>& familyFlags() {
  static const std::vector<FamilyFlags> t = [] {
    const auto& rows = dialectRows();
    std::vector<FamilyFlags> out;
    out.reserve(rows.size());
    for (const auto& r : rows) out.push_back(familyFlagsOf(r));
    return out;
  }();
  return t;
}

// shared/af3/dialect.js dialectFor: an unknown name raises
inline const FamilyFlags& familyFor(std::string_view model) {
  return familyFlags()[dialect_detail::dialectRowIndex(model)];
}

// The models that ship inference-time guidance of their own, and so can honour
// --physical-guidance. One predicate for all three places that ask - the refusal, the key
// selection and the tables - so that a model can never be refused the flag and then handed the
// tables, or handed the tables it was refused.
inline bool guidanceFamily(const FamilyFlags& f) {
  return f.constraintFamily == "boltz2" || f.name == "protenix2";
}

// ---------------------------------------------------------------- the weight walk's view
namespace dialect_detail {
inline bool isFeaturiserOnlyKeyView(std::string_view key) noexcept {
  switch (key.size()) {
    case 10: return key == "ccdRestype";
    case 11: return key == "hf3Features";
    case 13: return key == "rdkitCcdBonds" || key == "unknownMasked";
    case 15: return key == "protenixDnClass";
    case 17: return key == "dedupeUnpairedMsa" || key == "hf3EmptyTemplates";
    case 18: return key == "ccdIdealConformers" || key == "mainMsaKeepRepeats" || key == "protenixConformers";
    case 19: return key == "boltz2ConformerSets" || key == "emptyTemplateGapAll" || key == "hf3TemplateFeatures" ||
                    key == "nucleicUnknownRepC1";
    case 20: return key == "canonicalSmilesNames" || key == "helixfold3Conformers" || key == "ligandResidueRestype" ||
                    key == "templateBoltzOffsets" || key == "templateResolvedOnly";
    case 21: return key == "protenixTemplateSlots";
    case 22: return key == "intellifold2Conformers";
    case 25: return key == "templateUncoveredChainGap";
    default: return false;
  }
}
}  // namespace dialect_detail

// The conventions the featuriser alone reads: not `trunk.dialect.*` lines.
inline bool featuriserOnlyKey(const std::string& key) {
  return dialect_detail::isFeaturiserOnlyKeyView(key);
}
// `m trunk.dialect.<key> <value>`: a boolean as 1 or 0, a number as written; a null, a list or a string is not a
// line - but for translateConformers, whose strings the port reads as codes
inline std::vector<std::pair<std::string, std::string>> dialectWalk(const DialectRow& r) {
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(r.values.size());
  for (const auto& [k, v] : r.values) {
    if (dialect_detail::isFeaturiserOnlyKeyView(k) || v == "null" || v.empty() || v.front() == '[') continue;
    if (v == "true") out.emplace_back(k, "1");
    else if (v == "false") out.emplace_back(k, "0");
    else if (v.size() >= 2 && v[0] == 's' && v[1] == ':') {
      if (k != "translateConformers") continue;
      if (v == "s:normal") out.emplace_back(k, "2");
      else if (v == "s:global") out.emplace_back(k, "3");
      else dialect_detail::refuse(r, k, v);
    } else out.emplace_back(k, v);
  }
  return out;
}
