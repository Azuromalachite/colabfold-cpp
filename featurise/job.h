// An AlphaFold 3 job, read as the page reads one: web/job-json.js jobFromJson (both dialects, every refusal in
// its own words), web/entities.js entitiesProblem / expandEntities / parseBond, web/sequence.js cleanSequence.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ccd.h"
#include "constraints.h"
#include "crosslinks.h"
#include "chem.h"
#include "json.h"
#include "jsnum.h"

namespace lf {

struct Refusal : std::runtime_error { using std::runtime_error::runtime_error; };
[[noreturn]] inline void refuse(const std::string& m) { throw Refusal(m); }

// JavaScript's String(value) and Number(value) for a JSON value
inline std::string jsString(const Json* v) {
  if (v == nullptr) return "undefined";
  switch (v->kind) {
    case Json::Null: return "null";
    case Json::Bool: return v->b ? "true" : "false";
    case Json::Number: return jsNumber(v->n);
    case Json::String: return v->s;
    case Json::Array: {
      std::string out;
      for (size_t i = 0; i < v->a.size(); ++i) out += (i ? "," : "") + (v->a[i].isNull() ? std::string() : jsString(&v->a[i]));
      return out;
    }
    default: return "[object Object]";
  }
}
inline double jsToNumber(const Json* v) {
  if (v == nullptr) return NAN;
  switch (v->kind) {
    case Json::Null: return 0;
    case Json::Bool: return v->b ? 1 : 0;
    case Json::Number: return v->n;
    case Json::String: {
      std::string s = trimWs(v->s);
      if (s.empty()) return 0;
      char* end = nullptr;
      double d = std::strtod(s.c_str(), &end);
      return (end && *end == 0) ? d : NAN;
    }
    case Json::Array: return v->a.empty() ? 0 : (v->a.size() == 1 ? jsToNumber(&v->a[0]) : NAN);
    default: return NAN;
  }
}
inline bool jsIsInteger(double d) { return std::isfinite(d) && std::floor(d) == d; }
inline int checkedInt(double v, int lo, int hi, const std::string& error) {
  if (!jsIsInteger(v) || v < (double)lo || v > (double)hi) throw std::runtime_error(error);
  return (int)v;
}

// ---------------------------------------------------------------- web/sequence.js
inline bool startsTrimmedView(std::string_view line, char c) noexcept {
  size_t i = 0;
  while (i < line.size() && std::isspace((unsigned char)line[i])) ++i;
  return i < line.size() && line[i] == c;
}
inline bool startsTrimmed(const std::string& line, char c) { return startsTrimmedView(line, c); }
inline std::string cleanSequence(const std::string& text) {
  const char* data = text.data();
  const size_t n = text.size();
  auto nextLine = [&](size_t& pos, std::string_view& line) -> bool {
    if (pos > n) return false;
    const void* nl = (pos < n) ? std::memchr(data + pos, '\n', n - pos) : nullptr;
    const size_t lineEnd = nl ? (size_t)((const char*)nl - data) : n;
    size_t e = lineEnd;
    if (e > pos && data[e - 1] == '\r') --e;
    line = std::string_view(data + pos, e - pos);
    pos = nl ? (lineEnd + 1) : (n + 1);
    return true;
  };
  size_t pos = 0, bodyStart = 0;
  std::string_view line;
  while (nextLine(pos, line)) {
    if (startsTrimmedView(line, ';')) continue;
    if (startsTrimmedView(line, '>')) { bodyStart = pos; break; }
  }
  std::string out;
  if (bodyStart < n) out.reserve(n - bodyStart);
  pos = bodyStart;
  while (nextLine(pos, line)) {
    if (startsTrimmedView(line, ';')) continue;
    if (startsTrimmedView(line, '>')) break;
    for (unsigned char c : line)
      if (!(std::isspace(c) || std::isdigit(c) || c == '.' || c == '-' || c == '*'))
        out.push_back((char)std::toupper(c));
  }
  return out;
}
inline std::string joinSet(const std::vector<char>& bad, const std::string& sep) {
  std::string out;
  for (size_t i = 0; i < bad.size(); ++i) out += (i ? sep : "") + std::string(1, bad[i]);
  return out;
}
inline constexpr std::array<uint8_t, 256> makeAlphaMask(const char* chars) noexcept {
  std::array<uint8_t, 256> t{};
  for (size_t i = 0; chars[i] != '\0'; ++i) t[(unsigned char)chars[i]] = 1u;
  return t;
}
inline std::optional<std::string> sequenceProblem(const std::string& s) {
  if (s.empty()) return "Enter a protein sequence";
  static constexpr auto kOk = makeAlphaMask("ARNDCQEGHILKMFPSTWYVX");
  uint8_t seen[256] = {};
  std::vector<char> bad;
  for (unsigned char c : s) {
    if (!kOk[c] && !seen[c]) { seen[c] = 1; bad.push_back((char)c); }
  }
  if (bad.empty()) return std::nullopt;
  return bad.size() == 1 ? std::string(1, bad[0]) + " is not one of the twenty amino acids"
                         : joinSet(bad, ", ") + " are not among the twenty amino acids";
}
inline std::optional<std::string> nucleicProblem(const std::string& s, const std::string& kind) {
  const bool isDna = (kind == "dna");
  static constexpr auto kDnaOk = makeAlphaMask("ACGTN");
  static constexpr auto kRnaOk = makeAlphaMask("ACGUN");
  const auto& ok = isDna ? kDnaOk : kRnaOk;
  std::string label = upper(kind);
  if (s.empty()) return "Enter a " + label + " sequence";
  uint8_t seen[256] = {};
  std::vector<char> bad;
  for (unsigned char c : s) {
    if (!ok[c] && !seen[c]) { seen[c] = 1; bad.push_back((char)c); }
  }
  if (bad.empty()) return std::nullopt;
  std::string_view bases = isDna ? "ACGTN" : "ACGUN";
  std::string listed = joinSet(std::vector<char>(bases.begin(), bases.end()), ", ");
  char swapped = kind == "rna" ? 'T' : 'U';
  if (bad.size() == 1 && bad[0] == swapped) {
    std::string instead = kind == "rna" ? "U (uracil)" : "T (thymine)";
    return std::string(1, swapped) + " is not " + (kind == "rna" ? "an" : "a") + " " + label + " base - " + label + " uses "
           + instead + ". Change the entity type if this is " + (kind == "rna" ? "DNA" : "RNA");
  }
  return bad.size() == 1 ? std::string(1, bad[0]) + " is not one of " + listed : joinSet(bad, ", ") + " are not among " + listed;
}

// ---------------------------------------------------------------- web/entities.js
struct Modification { std::string code; double position; };
struct OptText { bool present = false; std::string text; };     // null / a string ("" is the asked-for none)
// a row's template: "search", or "upload" - an inline mmCIF and, where the job gives one, its residue mapping
struct EntityTemplate { std::string kind; std::string text{}; bool hasMapping = false; std::vector<std::pair<int, int>> mapping{}; };
// For a structural crop, the tower still reads all original CCD residues.
// indices maps each retained sequence position (not an author ID) to its source.
struct ProteinContext {
  std::vector<std::string> residues;
  std::vector<int> indices;
};

struct Entity {
  std::string type, value;
  // a ligand's codes the job's userCCD defines, which need not look like the dictionary's (web/job-json.js)
  std::vector<std::string> userCodes;
  double copies = 1;
  std::vector<Modification> modifications;
  std::vector<std::string> ids;
  bool hasInlineMsa = false;
  // a pocket or contact row's `force` (boltz2's sampler steering), carried to the resolved Constraint below
  bool force = false;
  OptText unpairedMsa, pairedMsa;
  std::optional<EntityTemplate> templ;
  std::optional<ProteinContext> proteinContext;
  // a head-to-tail cyclic polymer: every copy's relative-position offset wraps at its residue count (colabfold-jax
  // cyclic_period); from the job's `cyclicChains` or the entry's `"cyclic": true`
  bool cyclic = false;
};

struct BondRowEnd { std::string chain; int residue; bool hasAtom; std::string atom; };
inline std::optional<std::pair<BondRowEnd, BondRowEnd>> parseBond(const std::string& value) {
  size_t tb = 0, te = value.size();
  while (tb < te && std::isspace((unsigned char)value[tb])) ++tb;
  while (te > tb && std::isspace((unsigned char)value[te - 1])) --te;
  if (tb == te) return std::nullopt;
  const std::string_view text(value.data() + tb, te - tb);
  static constexpr auto isOrder = makeAlphaMask("-=#$~*");
  // (a coordination bond keeps its order too, written straight after the `>` - `>=`, `>~`; `>` alone single)
  size_t skipIdx = std::string_view::npos;
  if (const size_t arrow = text.find('>'); arrow != std::string_view::npos && arrow + 1 < text.size() &&
      isOrder[(unsigned char)text[arrow + 1]])
    skipIdx = arrow + 1;
  size_t delimPos = std::string_view::npos;
  int delimCount = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (i == skipIdx) continue;
    const unsigned char c = (unsigned char)text[i];
    if (isOrder[c] || c == '>') {
      if (++delimCount > 1) return std::nullopt;
      delimPos = i;
    }
  }
  if (delimCount != 1) return std::nullopt;
  const std::string_view side0 = text.substr(0, delimPos);
  const std::string_view side1 = (skipIdx == delimPos + 1) ? text.substr(delimPos + 2) : text.substr(delimPos + 1);
  auto upperStr = [](std::string_view sv) {
    std::string s(sv);
    for (char& c : s) c = (char)std::toupper((unsigned char)c);
    return s;
  };
  auto one = [&](std::string_view side) -> std::optional<BondRowEnd> {
    size_t i = 0, n = side.size();
    auto skipWs = [&]() { while (i < n && std::isspace((unsigned char)side[i])) ++i; };
    skipWs();
    const size_t c0 = i;
    while (i < n && std::isalpha((unsigned char)side[i])) ++i;
    if (i == c0) return std::nullopt;
    const std::string_view chainSv = side.substr(c0, i - c0);
    skipWs();
    const size_t d0 = i;
    uint64_t num = 0;
    bool overflow = false;
    while (i < n && std::isdigit((unsigned char)side[i])) {
      num = num * 10u + (uint64_t)(unsigned char)(side[i] - '0');
      if (num > (uint64_t)INT32_MAX) overflow = true;
      ++i;
    }
    if (i == d0) return std::nullopt;
    skipWs();
    bool hasAtom = false;
    std::string_view atomSv;
    if (i < n && side[i] == ':') {
      ++i;
      skipWs();
      const size_t a0 = i;
      while (i < n && (std::isalnum((unsigned char)side[i]) || side[i] == '\'')) ++i;
      if (i == a0) return std::nullopt;
      hasAtom = true;
      atomSv = side.substr(a0, i - a0);
      skipWs();
    }
    if (i != n || overflow || num < 1) return std::nullopt;
    return BondRowEnd{upperStr(chainSv), (int)num, hasAtom, hasAtom ? std::string(atomSv) : std::string()};
  };
  auto from = one(side0), to = one(side1);
  if (!from || !to) return std::nullopt;
  return std::make_pair(std::move(*from), std::move(*to));
}
// a bond row's order: `=` a double, `#` a triple, `$` a quadruple, `~` 0 (the job's "?", inferred), `*` -1 (its "arom"),
// `>` -2 (a coordination bond, its bondedAtomTypes metalc), else single (the job's bondedAtomOrders; only RoseTTAFold3's
// link chemistry reads it)
inline int bondRowOrder(const std::string& value) {
  bool hasEq = false, hasHash = false, hasDollar = false, hasTilde = false, hasStar = false;
  for (char c : value) {
    switch (c) {
      case '>': return -2;   // (first: `>=` is a coordination bond whose order is double)
      case '=': hasEq = true; break;
      case '#': hasHash = true; break;
      case '$': hasDollar = true; break;
      case '~': hasTilde = true; break;
      case '*': hasStar = true; break;
      default: break;
    }
  }
  return hasEq ? 2 : hasHash ? 3 : hasDollar ? 4 : hasTilde ? 0 : hasStar ? -1 : 1;
}
// AlphaFold 3's bond orders (folding_input.py, lowercased as it reads them) and what each is to this reader
inline const std::map<std::string, int>& bondOrders() {
  static const std::map<std::string, int> m = {{"sing", 1}, {"doub", 2}, {"trip", 3}, {"quad", 4}, {"?", 0}, {".", 0},
                                               {"arom", -1}, {"delo", -1}, {"pi", -1}, {"poly", -1}};
  return m;
}

struct CommonModification { const char* code; char parent; };
inline const std::vector<CommonModification>& commonModifications() {
  static const std::vector<CommonModification> m = {{"SEP", 'S'}, {"TPO", 'T'}, {"PTR", 'Y'}, {"HYP", 'P'}, {"MLY", 'K'},
    {"M3L", 'K'}, {"ALY", 'K'}, {"KCX", 'K'}, {"CSO", 'C'}, {"CME", 'C'}, {"OCS", 'C'}, {"SNC", 'C'}, {"NEP", 'H'},
    {"AGM", 'R'}, {"PCA", 'E'}};
  return m;
}
// shared/af3/featurise/ccd-component.js userCcdCodes: each data_ block's `_chem_comp.id`, upper-cased
inline std::vector<std::string> userCcdCodes(const std::string& text) {
  std::vector<std::string> out;
  for (const auto& block : splitCifDataBlocks(text)) {
    std::string code = upper(stripQuotes(cifValue(block, "_chem_comp.id")));
    if (!code.empty() && code != "?" && code != ".") out.push_back(code);
  }
  return out;
}
inline bool ccdShaped(const std::string& code) {
  if (code.empty() || code.size() > 5) return false;
  for (char c : code) if (!std::isalnum((unsigned char)c) || std::islower((unsigned char)c)) return false;
  return true;
}
inline const std::map<char, std::string>& proteinCodes() {
  static const std::map<char, std::string> three = {
      {'A', "ALA"}, {'R', "ARG"}, {'N', "ASN"}, {'D', "ASP"}, {'C', "CYS"}, {'Q', "GLN"}, {'E', "GLU"}, {'G', "GLY"},
      {'H', "HIS"}, {'I', "ILE"}, {'L', "LEU"}, {'K', "LYS"}, {'M', "MET"}, {'F', "PHE"}, {'P', "PRO"}, {'S', "SER"},
      {'T', "THR"}, {'W', "TRP"}, {'Y', "TYR"}, {'V', "VAL"}};
  return three;
}
inline ProteinContext readProteinContext(const Json& context, const std::vector<std::string>& retained,
                                         const std::string& where,
                                         const std::vector<std::string>& userCodes = {}) {
  const auto error = where + ": invalid proteinContext";
  if (!context.isObject() || context.o.size() != 2) refuse(error);
  const auto *residues = context.get("residues"), *indices = context.get("indices");
  if (!residues || !residues->isArray() || !indices || !indices->isArray() ||
      indices->a.size() != retained.size()) refuse(error);
  ProteinContext full;
  for (const auto& code : residues->a) {
    if (!code.isString() ||
        (!ccdShaped(code.s) && std::find(userCodes.begin(), userCodes.end(), code.s) == userCodes.end()))
      refuse(error + " CCD code");
    full.residues.push_back(code.s);
  }
  for (const auto& index : indices->a) {
    if (!index.isNumber() || !jsIsInteger(index.n) || index.n < 0 || index.n >= full.residues.size() ||
        (!full.indices.empty() && index.n <= full.indices.back())) refuse(error + " indices");
    if (full.residues[(size_t)index.n] != retained[full.indices.size()])
      refuse(error + ": retained residue does not match the structure");
    full.indices.push_back((int)index.n);
  }
  return full;
}
inline std::optional<std::string> modificationProblem(const Modification& m, const std::string& sequence,
                                                     const std::vector<std::string>& userCodes = {},
                                                     const std::string& kind = "protein") {
  std::string code = upper(trimWs(m.code));
  if (kind == "rna" || kind == "dna")
    for (auto& known : commonModifications())
      if (code == known.code) return code + " is a modified amino acid, not a base of a " + upper(kind) + " chain";
  if (code.empty()) return "Choose a modification";
  if (!ccdShaped(code) && std::find(userCodes.begin(), userCodes.end(), code) == userCodes.end())
    return "A CCD code is 1-5 letters or digits, like SEP or PTR, or a defined userCCD component";
  if (!jsIsInteger(m.position) || m.position < 1 || m.position > INT32_MAX) return "A position is a whole number, counting from 1";
  if (m.position > (double)sequence.size())
    return "Position " + jsNumber(m.position) + " is past the end of a " + std::to_string(sequence.size()) + "-residue sequence";
  char parent = sequence[(size_t)m.position - 1];
  for (auto& known : commonModifications())
    if (code == known.code && parent != known.parent && !(code == "PCA" && parent == 'Q'))   // (pyroglutamate forms from Q too)
      return code + " modifies " + std::string(1, known.parent) + ", but position " + jsNumber(m.position) + " is " + std::string(1, parent);
  return std::nullopt;
}
// a SMILES ligand's heavy-atom count, or a refusal in the parser's words (set by the SMILES module)
inline int SMILES_ATOM_COUNT(const std::string& smiles) { return (int)chem::parseSmiles(smiles).atoms.size(); }
inline constexpr int MAX_ENTITY_COPIES = 10000;

inline std::optional<std::string> entityProblem(const Entity& e) {
  static const std::vector<std::string> types = {"protein", "dna", "rna", "ligand", "smiles", "bond", "crosslink",
                                                  "pocket", "contact"};
  if (std::find(types.begin(), types.end(), e.type) == types.end()) return "Unknown entity type " + e.type;
  if (e.cyclic && e.type != "protein" && e.type != "dna" && e.type != "rna")
    return "Only a protein, RNA or DNA chain can be cyclic";
  if (e.type == "pocket") {
    if (!parsePocket(e.value))
      return std::string("A pocket is a binder chain and the residues it sits by, as B: A9, A12, A16 @ 6 (Angstrom)");
    return std::nullopt;
  }
  if (e.type == "contact") {
    auto parsed = parseContact(e.value);
    if (!parsed) return std::string("A contact is two residues and a bound, as A10 - B44 @ 8 (a ligand atom as B1:PG)");
    if (parsed->token1.chain == parsed->token2.chain && parsed->token1.residue == parsed->token2.residue
        && parsed->token1.atom == parsed->token2.atom)
      return std::string("A contact joins two different tokens");
    return std::nullopt;
  }
  if (e.type == "crosslink") {
    auto parsed = parseCrosslink(e.value);
    if (!parsed) return std::string("A crosslink is a crosslinker and two residues, as DSSO: A2 - B30");
    if (crosslinker(parsed->name) == nullptr) {
      std::string known;
      for (auto& x : crosslinkerTable()) known += (known.empty() ? "" : ", ") + x.name;
      return "Unknown crosslinker " + parsed->name + "; known: " + known;
    }
    if (parsed->from.chain == parsed->to.chain && parsed->from.residue == parsed->to.residue)
      return std::string("A crosslink joins two different residues");
    return std::nullopt;
  }
  if (e.type == "bond") {
    auto parsed = parseBond(e.value);
    if (!parsed) return "A bond is two residues, as A12:SG - B1:C25 (the atoms optional)";
    if (parsed->first.chain == parsed->second.chain && parsed->first.residue == parsed->second.residue)
      return "A bond joins two different residues";
    return std::nullopt;
  }
  if (!jsIsInteger(e.copies) || e.copies < 1) return "Copies must be a whole number, at least 1";
  if (e.copies > MAX_ENTITY_COPIES) return "At most 10,000 copies";
  std::string value = trimWs(e.value);
  if (value.empty()) {
    if (e.type == "ligand") return "Enter a CCD code";
    if (e.type == "smiles") return "Enter a SMILES string";
    return e.type == "protein" ? std::string("Enter a protein sequence") : "Enter a " + upper(e.type) + " sequence";
  }
  if (e.type == "ligand") {
    size_t s = 0, d;
    std::vector<std::string> codes;
    while ((d = value.find(',', s)) != std::string::npos) { codes.push_back(value.substr(s, d - s)); s = d + 1; }
    codes.push_back(value.substr(s));
    for (auto& c : codes) {
      std::string t = trimWs(c);
      bool ok = !t.empty() && t.size() <= 5;
      for (char ch : t) if (!std::isalnum((unsigned char)ch)) ok = false;
      // a code the job's own userCCD defines is whatever that file calls it (AlphaFold 3's rule)
      if (std::find(e.userCodes.begin(), e.userCodes.end(), upper(t)) != e.userCodes.end()) ok = true;
      if (!ok) return "A CCD code is 1-5 letters or digits, like HEM or ATP";
    }
    return std::nullopt;
  }
  if (e.type == "smiles") {
    try {
      int atoms = SMILES_ATOM_COUNT(value);
      if (atoms > 150) return "That is " + std::to_string(atoms) + " heavy atoms; at most 150 here";
    } catch (const std::exception& error) {
      return std::string(error.what());
    }
    return std::nullopt;
  }
  if (value.find(':') != std::string::npos) return "One sequence per entity - use Add entity for another chain";
  std::string cleaned = cleanSequence(value);
  bool nucleic = e.type == "dna" || e.type == "rna";
  // a modified position's letter is not read: its modification's CCD code is the residue (AlphaFold 3's rule). AF3's own
  // from_mmcif writes the component's one-letter code there - I for 2'-deoxyinosine (DI) - so only the letters of
  // unmodified positions must be bases or amino acids (FoldBench 8t9u, 8ski)
  std::string letters;
  const std::string* checkSeq = &cleaned;
  if (!e.modifications.empty()) {
    letters = cleaned;
    for (auto& m : e.modifications)
      if (jsIsInteger(m.position) && m.position >= 1 && m.position <= (double)letters.size())
        letters[(size_t)m.position - 1] = nucleic ? 'N' : 'X';
    checkSeq = &letters;
  }
  auto fault = nucleic ? nucleicProblem(*checkSeq, e.type) : sequenceProblem(*checkSeq);
  if (fault) return fault;
  if (e.modifications.size() == 1) {
    return modificationProblem(e.modifications[0], cleaned, e.userCodes, e.type);
  }
  if (!e.modifications.empty()) {
    std::unordered_set<int> seen;
    seen.reserve(e.modifications.size());
    for (auto& m : e.modifications) {
      auto f = modificationProblem(m, cleaned, e.userCodes, e.type);
      if (f) return f;
      if (!seen.insert((int)m.position).second) return "Two modifications on residue " + jsNumber(m.position);
    }
  }
  return std::nullopt;
}
inline std::optional<std::string> templateProblem(const Entity& e) {
  if (!e.templ) return std::nullopt;
  if (e.type != "protein") return "Only a protein chain can take a template";
  return std::nullopt;
}
inline std::optional<std::string> entitiesProblem(const std::vector<Entity>& entities) {
  if (entities.empty()) return "Add an entity to fold";
  for (size_t i = 0; i < entities.size(); ++i) {
    auto p = entityProblem(entities[i]);
    if (!p) p = templateProblem(entities[i]);
    if (!p) continue;
    return entities.size() == 1 ? *p : "Entity " + std::to_string(i + 1) + ": " + *p;
  }
  // a residue carries one crosslink (web/entities.js)
  std::unordered_set<std::string> crosslinked;
  for (auto& e : entities) {
    if (e.type != "crosslink") continue;
    auto parsed = parseCrosslink(e.value);
    for (auto* end : {&parsed->from, &parsed->to}) {
      std::string key = end->chain + std::to_string(end->residue);
      if (!crosslinked.insert(key).second) return "Residue " + key + " carries two crosslinks";
    }
  }
  return std::nullopt;
}

inline std::string ligandName(size_t index) {
  if (index == 0) return "LIG";
  if (index < 9) return "LG" + std::to_string(index + 1);
  if (index < 99) return "L" + std::to_string(index + 1);
  throw std::runtime_error("at most 99 distinct SMILES ligands in one job");
}

struct LigandRef {                 // expandEntities' ligandCodes entry
  enum Kind { Code, Chain, Smiles } kind = Code;
  std::string code;                // a CCD code, or a SMILES ligand's given name
  std::vector<std::string> codes;  // a chain of components
  std::string smiles;
};
struct ChainModification { int chain; double position; std::string code; };
struct Expanded {
  std::map<int, ProteinContext> proteinContexts;
  std::vector<std::string> chains, chainKinds;
  std::vector<LigandRef> ligands;
  // every chain's id as the job names it, in asym order (the polymers, then the ligands: jobFromJson sorts them so),
  // "" for a chain the job gives no id (a --sequence input, a count of copies) - chainIdsByAsym fills those
  std::vector<std::string> polymerIds, ligandIds;
  std::vector<char> polymerCyclic;          // one a polymer chain (chains' order): its offset wraps (cyclic_period)
  std::vector<ChainModification> modifications;
  std::vector<std::pair<int, EntityTemplate>> templates;
  std::vector<DeclaredBond> bonds;
  // a coordination bond (metalc) is kept apart: colabfold-jax leaves it out of every gather but rf3's (entities.js)
  std::vector<DeclaredBond> coordinationBonds;
  std::vector<Constraint> constraints;    // the pocket and contact rows, resolved (constraints.h)
  std::string sequence;
};

// The chains' ids in asym order: the job's own, and for a chain it names none the first of A, B, ..., Z, AA, ... no
// other chain holds - what AlphaFold 3 writes, so an output's chains are the input's (FoldBench pairs them by id)
inline std::string asymChainLabel(size_t a) {
  std::string s;
  for (long at = (long)a; at >= 0; at = at / 26 - 1) s.push_back((char)('A' + at % 26));
  std::reverse(s.begin(), s.end());
  return s;
}
inline std::vector<std::string> chainIdsByAsym(const Expanded& x) {
  std::vector<std::string> ids = x.polymerIds;
  ids.insert(ids.end(), x.ligandIds.begin(), x.ligandIds.end());
  std::unordered_set<std::string> used;
  used.reserve(ids.size());
  for (const auto& id : ids) if (!id.empty()) used.insert(id);
  size_t next = 0;
  for (auto& id : ids)
    if (id.empty()) {
      std::string l;
      do { l = asymChainLabel(next++); } while (!used.insert(l).second);
      id = std::move(l);
    }
  return ids;
}
// ...and a chain the command line appends to a job (--ligands, --smiles) the same way, after the job's own: labelled by
// its position it could take a job chain's id, and was written into that chain. No ids (no job): every chain is
// labelled by its position, which then collides with nothing
inline void appendChainIds(std::vector<std::string>& ids, size_t count) {
  if (ids.empty()) return;
  std::unordered_set<std::string> used;
  used.reserve(ids.size() + count);
  for (const auto& id : ids) used.insert(id);
  ids.reserve(ids.size() + count);
  size_t next = 0;
  for (size_t k = 0; k < count; ++k) {
    std::string l;
    do { l = asymChainLabel(next++); } while (!used.insert(l).second);
    ids.push_back(std::move(l));
  }
}
LF_PART_FN(7) Expanded expandEntities(const std::vector<Entity>& entities)
#if LF_PART_HAS(7)
{
  if (auto p = entitiesProblem(entities)) throw Refusal(*p);
  Expanded x;
  std::vector<std::pair<std::string, std::string>> smilesCodes;
  bool hasCrosslinks = false;
  for (auto& e : entities) {
    if (e.type == "crosslink") { hasCrosslinks = true; continue; }
    if (e.type == "bond" || e.type == "pocket" || e.type == "contact") continue;
    const bool isPoly = (e.type == "protein" || e.type == "dna" || e.type == "rna");
    std::string cleanedSeq;
    if (isPoly) {
      cleanedSeq = cleanSequence(e.value);
      // a modified nucleotide whose one-letter code is not a base (DI's I) is the unknown nucleotide as AlphaFold 3
      // types it (fix_non_standard_polymer_res: DN / N), its modification's CCD code still its atoms
      if (e.type != "protein") {
        std::string_view bases = (e.type == "dna") ? "ACGTN" : "ACGUN";
        for (auto& m : e.modifications) {
          const size_t at = (size_t)m.position - 1;
          if (at < cleanedSeq.size() && bases.find(cleanedSeq[at]) == std::string_view::npos) cleanedSeq[at] = 'N';
        }
      }
    }
    const int copies = (int)e.copies;
    std::vector<std::string> normModCodes;
    if (isPoly && !e.modifications.empty()) {
      normModCodes.reserve(e.modifications.size());
      for (const auto& m : e.modifications) normModCodes.push_back(upper(trimWs(m.code)));
    }
    for (int copy = 0; copy < copies; ++copy) {
      const std::string id = copy < (int)e.ids.size() ? e.ids[copy] : std::string();
      if (isPoly) { x.polymerIds.push_back(id); x.polymerCyclic.push_back(e.cyclic); }
      else x.ligandIds.push_back(id);
      if (isPoly) {
        const int chainIdx = (int)x.chains.size();
        for (size_t mi = 0; mi < e.modifications.size(); ++mi)
          x.modifications.push_back({chainIdx, e.modifications[mi].position, normModCodes[mi]});
        if (e.proteinContext) x.proteinContexts[chainIdx] = *e.proteinContext;
        x.chainKinds.push_back(e.type);
        if (e.templ && e.type == "protein") x.templates.push_back({chainIdx, *e.templ});
        x.chains.push_back(copy + 1 == copies ? std::move(cleanedSeq) : cleanedSeq);
      } else if (e.type == "smiles") {
        std::string text = trimWs(e.value);
        std::string code;
        for (auto& [t, c] : smilesCodes) if (t == text) code = c;
        if (code.empty()) { code = ligandName(smilesCodes.size()); smilesCodes.push_back({text, code}); }
        LigandRef r; r.kind = LigandRef::Smiles; r.smiles = std::move(text); r.code = std::move(code);
        x.ligands.push_back(std::move(r));
      } else {
        std::string v = upper(trimWs(e.value));
        std::vector<std::string> codes;
        size_t s = 0, d;
        while ((d = v.find(',', s)) != std::string::npos) { codes.push_back(trimWs(v.substr(s, d - s))); s = d + 1; }
        codes.push_back(trimWs(v.substr(s)));
        LigandRef r;
        if (codes.size() == 1) { r.kind = LigandRef::Code; r.code = std::move(codes[0]); }
        else { r.kind = LigandRef::Chain; r.codes = std::move(codes); }
        x.ligands.push_back(std::move(r));
      }
    }
  }
  auto letterAsym = [](const std::string& letters) -> int {
    if (letters.empty()) return -1;
    int64_t total = 0;
    for (char c : letters) {
      int digit = (c >= 'a' && c <= 'z') ? (c - 'a' + 1) : (c - 'A' + 1);
      if (digit < 1 || digit > 26) return -1;
      total = total * 26 + digit;
      if (total > (int64_t)INT_MAX + 1) return INT_MAX;
    }
    return (int)(total - 1);
  };
  for (auto& e : entities) {
    if (e.type != "bond") continue;
    auto parsed = parseBond(e.value);
    if (!parsed) continue;
    auto end = [&](const BondRowEnd& side) { return BondEnd{letterAsym(side.chain), side.residue, side.hasAtom, side.atom}; };
    const int order = bondRowOrder(e.value);
    (order == -2 ? x.coordinationBonds : x.bonds).push_back({end(parsed->first), end(parsed->second), order});
  }
  // the crosslinks after every other ligand, each bonded to its two residues (web/entities.js)
  const auto& three = proteinCodes();
  std::unordered_map<uint64_t, size_t> modIdxMap;
  if (hasCrosslinks && !x.modifications.empty()) {
    modIdxMap.reserve(x.modifications.size());
    for (size_t mi = 0; mi < x.modifications.size(); ++mi) {
      const auto& m = x.modifications[mi];
      if (m.chain >= 0 && m.position >= 1 && m.position <= (double)INT32_MAX) {
        const uint64_t key = ((uint64_t)(uint32_t)m.chain << 32) | (uint64_t)(uint32_t)(int)m.position;
        modIdxMap.emplace(key, mi);
      }
    }
  }
  for (auto& e : entities) {
    if (e.type != "crosslink") continue;
    auto parsed = parseCrosslink(e.value);
    const CrosslinkerEntry* xl = crosslinker(parsed->name);
    int ligandAsym = (int)(x.chains.size() + x.ligands.size());
    std::vector<BondEnd> ends;
    int k = 0;
    for (auto* side : {&parsed->from, &parsed->to}) {
      int asym = letterAsym(side->chain);
      std::string where = "crosslink " + parsed->name + ": " + side->chain + std::to_string(side->residue);
      if (asym < 0 || asym >= (int)x.chains.size() || x.chainKinds[asym] != "protein") throw Refusal(where + " is not a protein residue");
      if (side->residue < 1 || side->residue > (int)x.chains[asym].size()) throw Refusal(where + " is past the chain's end");
      std::string restype;
      if (!modIdxMap.empty()) {
        const uint64_t key = ((uint64_t)(uint32_t)asym << 32) | (uint64_t)(uint32_t)side->residue;
        auto mit = modIdxMap.find(key);
        if (mit != modIdxMap.end()) restype = x.modifications[mit->second].code;
      }
      if (restype.empty()) {
        auto it = three.find(x.chains[asym][side->residue - 1]);
        restype = it == three.end() ? "UNK" : it->second;
      }
      std::string atom;
      if ((k == 0 ? xl->end1 : xl->end2) == "nhs") {
        if (auto* a = crosslinkLookup(crosslinkNhsAtoms(), restype)) atom = *a;
        else if (side->residue == 1) atom = "N";
        else throw Refusal(where + ": an NHS ester reacts with K, S, T, Y or the N-terminus, not " + restype);
      } else {
        auto* a = crosslinkLookup(crosslinkDiazirineAtoms(), restype);
        if (a == nullptr) throw Refusal(where + ": no side-chain atom known for " + restype);
        atom = *a;
      }
      ends.push_back(BondEnd{asym, side->residue, true, atom});
      ++k;
    }
    LigandRef r; r.kind = LigandRef::Code; r.code = xl->code;
    x.ligands.push_back(r);
    x.ligandIds.push_back("");
    x.bonds.push_back({ends[0], BondEnd{ligandAsym, 1, true, xl->attach1}});
    x.bonds.push_back({ends[1], BondEnd{ligandAsym, 1, true, xl->attach2}});
  }
  // ...and the constraints, in row order (web/entities.js)
  auto resolved = [&](const ConstraintEnd& e) { return ResolvedEnd{letterAsym(e.chain), e.residue, e.hasAtom, e.atom}; };
  for (auto& e : entities) {
    if (e.type == "pocket") {
      if (auto p = parsePocket(e.value)) {
        Constraint c; c.kind = Constraint::Pocket; c.binder = letterAsym(p->binder); c.maxDistance = p->maxDistance;
        c.force = e.force;
        for (auto& end : p->contacts) c.contacts.push_back(resolved(end));
        x.constraints.push_back(c);
      }
    } else if (e.type == "contact") {
      if (auto r = parseContact(e.value)) {
        Constraint c; c.kind = Constraint::Contact; c.token1 = resolved(r->token1); c.token2 = resolved(r->token2);
        c.maxDistance = r->maxDistance;
        c.force = e.force;
        x.constraints.push_back(c);
      }
    }
  }
  for (size_t i = 0; i < x.chains.size(); ++i) x.sequence += (i ? ":" : "") + x.chains[i];
  return x;
}
#else
;
#endif

// ---------------------------------------------------------------- web/job-json.js
struct Job {
  std::string name;
  bool hasSeed = false;
  double seed = 0;
  std::vector<Entity> entities;
  std::vector<std::string> notes;
  bool hasAlignments = false;
  std::vector<OptText> unpaired, paired;      // one a polymer chain copy
  std::string userCcd;
};

inline std::string ptmCode(const Json* type, const std::string& where,
                           const std::vector<std::string>& userCodes = {}) {
  std::string raw = upper(trimWs(Json::absent(type) ? std::string() : jsString(type)));
  std::string code = raw.compare(0, 4, "CCD_") == 0 ? raw.substr(4) : raw;
  if (!ccdShaped(code) && std::find(userCodes.begin(), userCodes.end(), code) == userCodes.end())
    refuse(where + ": \"" + (Json::absent(type) ? std::string() : jsString(type)) + "\" is not a CCD code");
  return code;
}

// A template the job carries inline (AF3's `templates` of a protein chain): the exporter lifts every one out
// before the page's reader sees the job - up to four a chain, chain i's k-th in slot k - and builds them itself
struct JobTemplate { std::string text; int chain = 0; std::string label; bool hasMapping = false, coordinateTarget = false; std::vector<std::pair<int, int>> mapping; };

// A structural prepare-input job (`_bondsAreTopology`) lists every bond of the structure, the polymer backbone's
// own links among them - which a sequence input leaves implicit. One rule for every featuriser that projects
// declared bonds into features (esmfold2_export.h, bioemu2_features.h), so a CIF folds as the sequence does: a
// single covalent link from residue i to i+1 of one chain, both standard and unmodified, between C and N of a
// protein or O3' and P of RNA/DNA. Positions are sequence positions; either order of the two ends.
inline bool implicitBackboneLink(const std::string& kind, char letterA, char letterB, bool modifiedA, bool modifiedB,
                                 int residueA, const std::string& atomA, int residueB, const std::string& atomB) {
  if (residueB < residueA) return implicitBackboneLink(kind, letterB, letterA, modifiedB, modifiedA, residueB, atomB, residueA, atomA);
  if (residueB != residueA + 1 || modifiedA || modifiedB) return false;
  const std::string letters = kind == "protein" ? "ACDEFGHIKLMNPQRSTVWY" : kind == "rna" ? "ACGU" : kind == "dna" ? "ACGT" : "";
  if (letters.empty() || letters.find(letterA) == std::string::npos || letters.find(letterB) == std::string::npos) return false;
  return kind == "protein" ? atomA == "C" && atomB == "N" : atomA == "O3'" && atomB == "P";
}

// Typed bonds must not silently become ordinary covalent edges in any native
// entrypoint. Orders are publication metadata; model features retain their
// existing per-family bond encoding.
inline void validateTypedBonds(const Json& job) {
  const auto* pairs = job.get("bondedAtomPairs");
  if (!Json::absent(pairs) && !pairs->isArray()) refuse("bondedAtomPairs must be a list");
  const size_t count = Json::absent(pairs) ? 0 : pairs->a.size();
  std::string folded;
  for (const auto* key : {"bondedAtomTypes", "bondedAtomOrders"}) {
    const auto* values = job.get(key);
    if (Json::absent(values)) continue;
    if (!values->isArray() || values->a.size() != count)
      refuse(std::string(key) + " must match bondedAtomPairs");
    const bool isTypes = (std::strcmp(key, "bondedAtomTypes") == 0);
    for (const auto& value : values->a) {
      if (!value.isString()) refuse(std::string(key) + ": a value that is not a string");
      if (isTypes) {
        if (value.s != "covale" && value.s != "metalc") refuse("bondedAtomTypes: \"" + value.s + "\" is not covale or metalc");
      } else {
        folded.assign(value.s);
        for (auto& c : folded) c = (char)std::tolower((unsigned char)c);
        if (!bondOrders().count(folded))
          refuse("bondedAtomOrders: \"" + value.s + "\" is not one of sing, doub, trip, quad, arom, delo, pi, poly, ? or .");
      }
    }
  }
}

inline std::string resolveJobPath(const std::string& rawPath, const std::string& baseDir, const std::string& where, const char* field) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(rawPath);
  if (p.is_absolute()) {
    if (fs::is_regular_file(p, ec)) return p.string();
    refuse(where + ": " + field + " \"" + rawPath + "\" does not exist");
  }
  if (baseDir.empty())
    refuse(where + ": " + field + " \"" + rawPath + "\" requires a job base directory");
  const fs::path base = fs::absolute(fs::path(baseDir), ec).lexically_normal();
  if (ec) refuse(where + ": " + field + " \"" + rawPath + "\" cannot resolve base directory \"" + baseDir + "\"");
  ec.clear();
  const fs::path target = (base / p).lexically_normal();
  if (fs::is_regular_file(target, ec)) return target.string();
  refuse(where + ": " + field + " \"" + rawPath + "\" not found beside " + base.string());
}

// (maxTemplates: a chain's templates read, the four a fold reads - more only for a training entry, --template-slots;
// msaBaseDir: non-empty on the CLI job path to resolve unpairedMsaPath/pairedMsaPath relative to the job JSON)
LF_PART_FN(7) Job jobFromJson(Json& parsed, std::vector<std::vector<JobTemplate>>* lifted = nullptr, size_t maxTemplates = 4,
                       const std::string& msaBaseDir = "", bool consumeMsa = false)
#if LF_PART_HAS(7)
{
  auto checkKeys = [](const Json& body, const auto& allowed, const std::string& where) {
    std::vector<std::string> unknown;
    for (auto& [k, v] : body.o) {
      bool ok = false;
      for (std::string_view ak : allowed) if (ak == k) { ok = true; break; }
      if (!ok) unknown.push_back(k);
    }
    if (!unknown.empty()) {
      std::string u, a;
      for (size_t i = 0; i < unknown.size(); ++i) u += (i ? ", " : "") + unknown[i];
      size_t ai = 0;
      for (std::string_view ak : allowed) { if (ai++) a += ", "; a.append(ak.data(), ak.size()); }
      refuse(where + ": " + u + " is not a field of this entry - AlphaFold 3 takes " + a);
    }
  };
  if (lifted != nullptr) {          // af3/export-model.mjs: jobTemplates, then `delete body.templates`
    Json* first = parsed.isArray() ? (parsed.a.empty() ? nullptr : &parsed.a[0]) : &parsed;
    Json* seqs = nullptr;
    if (first != nullptr && first->isObject()) for (auto& [k, v] : first->o) if (k == "sequences") seqs = &v;
    int polymerCopy = 0;
    auto advancePolymerCopy = [&](int delta) {
      if (delta > INT_MAX - polymerCopy) refuse("At most 10,000 copies");
      polymerCopy += delta;
    };
    if (seqs != nullptr && seqs->isArray()) for (auto& entry : seqs->a) {
      if (!entry.isObject() || entry.o.empty()) continue;
      auto& [kind, body] = entry.o[0];
      if (!body.isObject()) continue;
      if (kind == "proteinChain" || kind == "rnaSequence" || kind == "dnaSequence") {
        const Json* count = body.get("count");
        int copies = 1;
        if (count != nullptr) {
          const double n = jsToNumber(count);
          if (jsIsInteger(n) && n >= 1 && n <= MAX_ENTITY_COPIES) copies = (int)n;
        }
        advancePolymerCopy(copies);
        continue;
      }
      if (kind != "protein" && kind != "rna" && kind != "dna") continue;
      const Json* id = body.get("id");
      if (id && id->isArray() && id->a.size() > MAX_ENTITY_COPIES) refuse("At most 10,000 copies");
      const int copies = id != nullptr && id->isArray() ? (int)std::max<size_t>(1, id->a.size()) : 1;
      if (kind != "protein") { advancePolymerCopy(copies); continue; }
      const Json* list = body.get("templates");
      if (!Json::absent(list) && !list->isArray()) refuse("chain " + std::to_string(polymerCopy) + ": templates is not a list");
      for (int c = 0; c < copies; ++c) {
        if (list != nullptr && list->isArray())
          for (size_t k = 0; k < std::min<size_t>(maxTemplates, list->a.size()); ++k) {
            const Json& t = list->a[k];
            const std::string where = "template " + std::to_string(k) + " of chain " + std::to_string(polymerCopy);
            if (!t.isObject()) refuse(where + " is not a JSON object");
            checkKeys(t, std::initializer_list<std::string_view>{"mmcif", "mmcifPath", "queryIndices", "templateIndices", "coordinateTarget"}, where);
            const Json* mmcif = t.get("mmcif");
            if (mmcif == nullptr || !mmcif->isString() || trimWs(mmcif->s).empty())
              throw std::runtime_error("template " + std::to_string(k) + " of chain " + std::to_string(polymerCopy) + ": give the mmCIF inline");
            const Json* q = t.get("queryIndices");
            const Json* ti = t.get("templateIndices");
            // AlphaFold < 3.0.4's empty map, templateIndices: null, reads as [] (alphafold3 2546145)
            static const Json emptyIndices = [] { Json j; j.kind = Json::Array; return j; }();
            if (ti != nullptr && ti->kind == Json::Null && q != nullptr && q->isArray() && q->a.empty()) ti = &emptyIndices;
            const bool hasIndices = !Json::absent(q) || !Json::absent(ti);
            if (hasIndices && (Json::absent(q) || Json::absent(ti) || !q->isArray() || !ti->isArray() || q->a.size() != ti->a.size()))
              throw std::runtime_error("template " + std::to_string(k) + " of chain " + std::to_string(polymerCopy)
                                       + ": queryIndices and templateIndices are two lists of one length");
            JobTemplate jt;
            jt.text = mmcif->s; jt.chain = polymerCopy; jt.label = "job template " + std::to_string(k);
            if (const Json* target = t.get("coordinateTarget"); !Json::absent(target)) {
              if (target->kind != Json::Bool) throw std::runtime_error("coordinateTarget must be boolean");
              jt.coordinateTarget = target->b;
            }
            if (hasIndices) {
              for (const Json* idxList : {q, ti})
                for (const Json& v : idxList->a)
                  if (!v.isNumber() || !jsIsInteger(v.n) || v.n < 0 || v.n > (double)INT32_MAX)
                    throw std::runtime_error("template " + std::to_string(k) + " of chain " + std::to_string(polymerCopy)
                                             + ": queryIndices and templateIndices hold whole numbers from 0");
              jt.hasMapping = true;
              for (size_t i = 0; i < q->a.size(); ++i) jt.mapping.push_back({(int)q->a[i].n, (int)ti->a[i].n});
            }
            if (lifted->size() <= k) lifted->resize(k + 1);
            (*lifted)[k].push_back(std::move(jt));
          }
        advancePolymerCopy(1);
      }
      body.o.erase(std::remove_if(body.o.begin(), body.o.end(), [](auto& kv) { return kv.first == "templates"; }), body.o.end());
    }
  }
  std::vector<Json*> jobs;
  if (parsed.isArray()) for (auto& j : parsed.a) jobs.push_back(&j);
  else jobs.push_back(&parsed);
  if (jobs.empty()) refuse("that file holds no jobs");
  Job out;
  if (jobs.size() > 1) out.notes.push_back(std::to_string(jobs.size()) + " jobs in the file; loaded the first");
  Json emptyObject;
  emptyObject.kind = Json::Object;
  Json& job = jobs[0]->isObject() ? *jobs[0] : emptyObject;
  validateTypedBonds(job);
  if (!Json::absent(job.get("userCCDPath")))
    refuse("userCCDPath points at a file beside the JSON, which this reader cannot open - inline it as userCCD");
  if (!Json::absent(job.get("userCCD")) && !job.get("userCCD")->isString()) refuse("userCCD is mmCIF text");
  const std::vector<std::string> userCodes =
      Json::absent(job.get("userCCD")) ? std::vector<std::string>() : userCcdCodes(job.get("userCCD")->s);
  const Json* dialectValue = job.get("dialect");
  std::string dialectText = Json::absent(dialectValue) ? "" : jsString(dialectValue);
  if (!Json::absent(dialectValue) && dialectText != "alphafoldserver" && dialectText != "alphafold3")
    refuse("dialect \"" + dialectText + "\" is not one this page reads (alphafoldserver, alphafold3)");
  std::string dialect = dialectText == "alphafold3" ? "alphafold3" : "alphafoldserver";
  {
    bool hasDialect = !Json::absent(dialectValue), hasVersion = !Json::absent(job.get("version"));
    if (hasDialect != hasVersion)
      refuse(std::string("a job carries both `dialect` and `version` or neither, and this one has only `")
             + (hasDialect ? "dialect" : "version") + "`");
    if (hasVersion) {
      double v = jsToNumber(job.get("version"));
      std::vector<double> known = dialect == "alphafoldserver" ? std::vector<double>{1, 3} : std::vector<double>{1, 2, 3, 4};
      if (std::find(known.begin(), known.end(), v) == known.end()) {
        std::string list;
        for (size_t i = 0; i < known.size(); ++i) list += (i ? ", " : "") + jsNumber(known[i]);
        refuse("version " + jsString(job.get("version")) + " of the " + dialect + " dialect is not one this page reads (" + list + ")");
      }
    }
  }
  Json* entries = job.getMut("sequences");
  if (entries == nullptr || !entries->isArray() || entries->a.empty()) refuse("no `sequences` in that job");
  bool sawEmpty = false, singleSequence = false;

  static const std::map<std::string, std::pair<std::string, std::string>> ENTRY_TYPES = {
    {"proteinChain", {"protein", "alphafoldserver"}}, {"dnaSequence", {"dna", "alphafoldserver"}},
    {"rnaSequence", {"rna", "alphafoldserver"}}, {"ion", {"ligand", "alphafoldserver"}}, {"ligand", {"ligand", ""}},
    {"protein", {"protein", "alphafold3"}}, {"dna", {"dna", "alphafold3"}}, {"rna", {"rna", "alphafold3"}}};
  static const std::map<std::string, std::map<std::string, std::vector<std::string>>> ALLOWED = {
    {"alphafoldserver", {{"protein", {"sequence", "glycans", "modifications", "count", "maxTemplateDate", "useStructureTemplate"}},
                         {"dna", {"sequence", "modifications", "count"}}, {"rna", {"sequence", "modifications", "count"}},
                         {"ligand", {"ligand", "ion", "count"}}}},
    {"alphafold3", {{"protein", {"id", "sequence", "modifications", "description", "unpairedMsa", "unpairedMsaPath", "pairedMsa",
                                 "pairedMsaPath", "templates", "proteinContext", "cyclic"}},
                    {"dna", {"id", "sequence", "modifications", "description", "cyclic"}},
                    {"rna", {"id", "sequence", "modifications", "description", "unpairedMsa", "unpairedMsaPath", "cyclic"}},
                    {"ligand", {"id", "ccdCodes", "smiles", "description"}}}}};
  auto idsOf = [](const Json& body) {
    std::vector<std::string> ids;
    const Json* id = body.get("id");
    if (id != nullptr && id->isArray()) for (auto& v : id->a) ids.push_back(jsString(&v));
    else if (id != nullptr) ids.push_back(jsString(id));
    return ids;
  };
  auto copiesOf = [](const Json& body, const std::string& where) -> double {
    const Json* count = body.get("count");
    if (count != nullptr) {
      double n = jsToNumber(count);
      if (!jsIsInteger(n) || n < 1) refuse(where + ": count " + jsString(count));
      if (n > MAX_ENTITY_COPIES) refuse(where + ": At most 10,000 copies");
      return (double)checkedInt(n, 1, MAX_ENTITY_COPIES, where + ": At most 10,000 copies");
    }
    const Json* id = body.get("id");
    if (id != nullptr && id->isArray()) {
      if (id->a.size() > MAX_ENTITY_COPIES) refuse(where + ": At most 10,000 copies");
      return (double)std::max<size_t>(1, id->a.size());
    }
    return 1.0;
  };

  out.entities.reserve(entries->a.size());
  for (size_t index = 0; index < entries->a.size(); ++index) {
    Json& entry = entries->a[index];
    size_t keys = entry.isObject() ? entry.o.size() : 0;
    if (keys != 1) refuse("sequences[" + std::to_string(index) + "] has " + std::to_string(keys) + " keys, and an entry names one kind of chain");
    const std::string& key = entry.o[0].first;
    auto type = ENTRY_TYPES.find(key);
    if (type == ENTRY_TYPES.end()) refuse("sequences[" + std::to_string(index) + "]: \"" + key + "\" is not a chain kind this page reads");
    Json emptyBody;
    emptyBody.kind = Json::Object;
    Json& body = entry.o[0].second.isObject() ? entry.o[0].second : emptyBody;
    std::string where = "sequences[" + std::to_string(index) + "] (" + key + ")";
    std::string entryDialect = type->second.second.empty()
      ? ((body.get("ligand") != nullptr || body.get("ion") != nullptr) ? "alphafoldserver" : "alphafold3") : type->second.second;
    checkKeys(body, ALLOWED.at(entryDialect).at(type->second.first), where);
    if (!Json::absent(body.get("glycans"))) refuse(where + ": `glycans` is not supported in this dialect, upstream included");
    if (!Json::absent(body.get("maxTemplateDate")))
      refuse(where + ": `maxTemplateDate` chooses which template is found, and this page has no such control");
    Entity e;
    e.copies = copiesOf(body, where);
    e.ids = idsOf(body);
    if (type->second.first == "ligand") {
      if (!Json::absent(body.get("smiles"))) {
        if (!Json::absent(body.get("ccdCodes")))
          refuse(where + ": a ligand with both `smiles` and `ccdCodes` names itself twice, and this page cannot tell which was meant");
        std::string smiles = trimWs(jsString(body.get("smiles")));
        if (smiles.empty()) refuse(where + ": an empty `smiles`");
        try { SMILES_ATOM_COUNT(smiles); } catch (const std::exception& error) { refuse(where + ": `smiles` " + error.what()); }
        e.type = "smiles"; e.value = std::move(smiles);
        out.entities.push_back(std::move(e));
        continue;
      }
      const Json* named = body.get("ligand") != nullptr ? body.get("ligand") : body.get("ion");
      std::vector<std::string> list;
      const Json* codes = body.get("ccdCodes");
      if (!Json::absent(codes)) {
        if (codes->isArray()) for (auto& c : codes->a) list.push_back(jsString(&c));
        else list.push_back(jsString(codes));
      } else if (named != nullptr) {
        list.push_back(jsString(named));
      }
      if (list.empty()) refuse(where + ": a ligand with no code");
      std::string code;
      for (size_t i = 0; i < list.size(); ++i) {
        std::string c = upper(trimWs(list[i]));
        if (c.compare(0, 4, "CCD_") == 0) c = c.substr(4);
        code += (i ? "," : "") + c;
      }
      e.type = "ligand"; e.value = code;
      // the codes the job's userCCD defines (web/job-json.js)
      for (size_t s = 0, d;; s = d + 1) {
        d = code.find(',', s);
        const std::string one = code.substr(s, d == std::string::npos ? std::string::npos : d - s);
        if (std::find(userCodes.begin(), userCodes.end(), one) != userCodes.end()) e.userCodes.push_back(one);
        if (d == std::string::npos) break;
      }
      out.entities.push_back(std::move(e));
      continue;
    }
    const Json* sequence = body.get("sequence");
    if (sequence == nullptr || !sequence->isString() || trimWs(sequence->s).empty()) refuse(where + ": no sequence");
    e.userCodes = userCodes;
    if (const Json* cyclic = body.get("cyclic"); !Json::absent(cyclic)) {
      if (cyclic->kind != Json::Bool) refuse(where + ": cyclic is true or false");
      e.cyclic = cyclic->b;
    }
    if (const Json* mods = body.get("modifications"); !Json::absent(mods)) {
      // (written as an object instead of a list, it was dropped in silence, so a job asking for a phosphoserine
      //  folded a plain serine. OFold's own reader refuses it, and so does BioEmu2's; templates below says it this way)
      if (!mods->isArray()) refuse(where + ": modifications is not a list");
      for (auto& m : mods->a) {
        const Json* t = Json::absent(m.get("ptmType")) ? m.get("modificationType") : m.get("ptmType");
        std::string code = ptmCode(t, where, userCodes);
        const Json* p = Json::absent(m.get("ptmPosition")) ? m.get("basePosition") : m.get("ptmPosition");
        double position = jsToNumber(Json::absent(p) ? nullptr : p);
        if (Json::absent(p)) position = NAN;
        if (!jsIsInteger(position)) refuse(where + ": modification " + code + " has no whole-number position");
        e.modifications.push_back({code, position});
      }
    }
    auto isBlankText = [](const std::string& s) noexcept {
      for (unsigned char c : s) if (!std::isspace(c)) return false;
      return true;
    };
    auto readMsa = [&](const char* inlineField, const char* pathField) {
      OptText t;
      Json* v = body.getMut(inlineField);
      const Json* p = body.get(pathField);
      if (!Json::absent(v) && !Json::absent(p))
        refuse(where + ": give either " + inlineField + " or " + pathField + ", not both");
      if (!Json::absent(p)) {
        if (msaBaseDir.empty())
          refuse(where + ": " + pathField + " points at a file beside the JSON, which a page cannot read - paste the alignment or use the upload box");
        if (!p->isString()) refuse(where + ": " + pathField + " is a file path");
        t.present = true;
        const std::string trimmed = trimWs(p->s);
        if (trimmed.empty()) { sawEmpty = true; }
        else {
          t.text = readAlignment(resolveJobPath(trimmed, msaBaseDir, where, pathField));
          if (isBlankText(t.text)) { sawEmpty = true; t.text.clear(); }
        }
        return t;
      }
      if (Json::absent(v)) return t;
      if (!v->isString()) refuse(where + ": " + inlineField + " is A3M text");
      t.present = true;
      if (isBlankText(v->s)) { sawEmpty = true; }
      else { t.text = consumeMsa ? std::move(v->s) : v->s; }
      return t;
    };
    e.hasInlineMsa = true;
    e.unpairedMsa = readMsa("unpairedMsa", "unpairedMsaPath");
    e.pairedMsa = readMsa("pairedMsa", "pairedMsaPath");
    if (type->second.first == "protein") {
      const Json* ust = body.get("useStructureTemplate");
      // (written "true" or 1 it failed the Bool test below and the chain folded with no template and nothing said, where
      //  true asks for the search)
      if (!Json::absent(ust) && ust->kind != Json::Bool) refuse(where + ": useStructureTemplate is true or false");
      if (ust != nullptr && ust->kind == Json::Bool && ust->b) e.templ = EntityTemplate{"search"};
      else if (const Json* t = body.get("templates"); !Json::absent(t)) {
        // readTemplates
        if (!t->isArray()) refuse(where + ": templates is not a list");
        if (t->a.size() > 1) refuse(where + ": " + std::to_string(t->a.size()) + " templates, and this page takes one per chain");
        if (t->a.size() == 1) {
          const Json& tm = t->a[0];
          if (!Json::absent(tm.get("mmcifPath")))
            refuse(where + ": mmcifPath points at a file beside the JSON, which a page cannot read - inline the mmCIF or pick a template on the row");
          checkKeys(tm, std::initializer_list<std::string_view>{"mmcif", "mmcifPath", "queryIndices", "templateIndices"}, where + " template");
          EntityTemplate et{"upload"};
          const Json *q = tm.get("queryIndices"), *ti = tm.get("templateIndices");
          // AlphaFold < 3.0.4 wrote an empty map as templateIndices: null, which AlphaFold 3 reads as []
          // (google-deepmind/alphafold3 2546145) - paired with an empty queryIndices and nothing else
          static const Json emptyList = [] { Json j; j.kind = Json::Array; return j; }();
          if (ti != nullptr && ti->kind == Json::Null && q != nullptr && q->isArray() && q->a.empty()) ti = &emptyList;
          if (!Json::absent(q) || !Json::absent(ti)) {
            if (!q || !ti || !q->isArray() || !ti->isArray() || q->a.size() != ti->a.size())
              refuse(where + ": queryIndices and templateIndices are two lists of one length");
            for (auto* list : {q, ti})
              for (auto& v : list->a)
                if (!v.isNumber() || !jsIsInteger(v.n) || v.n < 0 || v.n > (double)INT32_MAX)
                  refuse(where + ": queryIndices and templateIndices hold whole numbers from 0");
            et.hasMapping = true;
            const std::string idxErr = where + ": queryIndices and templateIndices hold whole numbers from 0";
            for (size_t k = 0; k < q->a.size(); ++k)
              et.mapping.push_back({checkedInt(q->a[k].n, 0, INT32_MAX, idxErr),
                                    checkedInt(ti->a[k].n, 0, INT32_MAX, idxErr)});
          }
          const Json* mm = tm.get("mmcif");
          if (!mm || !mm->isString() || isBlankText(mm->s)) refuse(where + ": a template with no mmcif in it");
          et.text = mm->s;
          e.templ = std::move(et);
        }
      }
    }
    e.type = type->second.first;
    e.value = upper(trimWs(sequence->s));
    if (const auto* context = body.get("proteinContext"); !Json::absent(context)) {
      const auto& pCodes = proteinCodes();
      std::string cleanedVal = cleanSequence(e.value);
      std::vector<std::string> retained;
      retained.reserve(cleanedVal.size());
      for (char c : cleanedVal) {
        auto it = pCodes.find(c);
        retained.push_back(it != pCodes.end() ? it->second : "UNK");
      }
      for (const auto& m : e.modifications) {
        if (m.position < 1 || m.position > (double)retained.size()) refuse(where + ": invalid modification position");
        retained[(size_t)m.position - 1] = m.code;
      }
      e.proteinContext = readProteinContext(*context, retained, where, userCodes);
    }
    out.entities.push_back(std::move(e));
  }
  // checkChainIds: a chain id is upper-case ASCII letters and names one chain - AlphaFold 3's rule
  // (re.fullmatch(r'[A-Z]+', id), no duplicate; google-deepmind/alphafold3 f43dfb8). Read leniently, a
  // duplicate resolved a bondedAtomPairs end to whichever chain carried it last. File order, so the first
  // offender is the one named; web/job-json.js says the same sentences.
  {
    std::unordered_set<std::string_view> seen;
    seen.reserve(out.entities.size());
    for (auto& e : out.entities)
      for (auto& id : e.ids) {
        bool letters = !id.empty() && std::all_of(id.begin(), id.end(), [](char c) { return c >= 'A' && c <= 'Z'; });
        if (!letters) refuse("chain id \"" + id + "\" is not upper-case letters A-Z, which AlphaFold 3 requires");
        if (!seen.insert(id).second)
          refuse("chain id \"" + id + "\" names two chains, and AlphaFold 3 refuses a duplicate id");
      }
  }
  // cyclicChains: the polymer chains to fold head-to-tail cyclic, by id (colabfold-jax --cyclic; folding_input.py
  // cyclic_chains). A row folds every copy alike, so a list naming some copies of an entry and not others is refused.
  if (const Json* list = job.get("cyclicChains"); !Json::absent(list)) {
    if (!list->isArray()) refuse("cyclicChains is a list of chain ids");
    std::unordered_map<std::string_view, Entity*> ownerOfId;
    ownerOfId.reserve(out.entities.size());
    for (auto& e : out.entities) for (const auto& id : e.ids) ownerOfId[id] = &e;
    std::unordered_set<std::string_view> named;
    named.reserve(list->a.size());
    for (auto& v : list->a) {
      if (!v.isString()) refuse("cyclicChains: chain id " + jsString(&v) + " is not a string");
      auto oit = ownerOfId.find(v.s);
      if (oit == ownerOfId.end()) refuse("cyclicChains: no chain \"" + v.s + "\" in this job");
      Entity* owner = oit->second;
      if (owner->type != "protein" && owner->type != "dna" && owner->type != "rna")
        refuse("cyclicChains: chain " + v.s + " is a ligand; only a protein, RNA or DNA chain can be cyclic");
      named.insert(v.s);
    }
    for (auto& e : out.entities) {
      int hits = 0;
      for (auto& id : e.ids) hits += named.count(id) ? 1 : 0;
      if (hits == 0) continue;
      if (hits != (int)e.ids.size() && !e.cyclic) {
        std::string ids;
        for (auto& id : e.ids) ids += (ids.empty() ? "" : ", ") + id;
        refuse("cyclicChains names some of the copies " + ids + " and not the others; copies of one entry fold alike - "
               "name every copy, or give the cyclic chain its own entry");
      }
      e.cyclic = true;
    }
  }
  // ligands after polymers, the order the featuriser builds chains in (Array.prototype.sort is stable)
  std::stable_sort(out.entities.begin(), out.entities.end(), [](const Entity& a, const Entity& b) {
    auto lig = [](const Entity& e) { return e.type == "ligand" || e.type == "smiles"; };
    return !lig(a) && lig(b);
  });
  std::vector<std::pair<std::string, int>> asymOfId;
  std::unordered_map<std::string, int> asymMap;
  asymOfId.reserve(out.entities.size());
  asymMap.reserve(out.entities.size());
  auto setAsym = [&](const std::string& id, int asym) {
    auto [it, inserted] = asymMap.emplace(id, asym);
    if (!inserted) {
      it->second = asym;
      for (auto& [k, v] : asymOfId) if (k == id) { v = asym; return; }
    }
    asymOfId.push_back({id, asym});
  };
  int polymerChains = 0;
  for (auto& e : out.entities) {
    if (e.type == "ligand" || e.type == "smiles") continue;
    for (auto& id : e.ids) setAsym(id, polymerChains++);
    if (e.ids.empty()) polymerChains += checkedInt(e.copies, 1, 10000, "At most 10,000 copies");
  }
  int ligandAt = polymerChains;
  std::unordered_map<std::string, int> residuesMap;   // (a ligand chain's components: one for a SMILES, one a code)
  residuesMap.reserve(out.entities.size());
  for (auto& e : out.entities) {
    if (e.type != "ligand" && e.type != "smiles") continue;
    const int residues = e.type == "smiles" ? 1 : 1 + (int)std::count(e.value.begin(), e.value.end(), ',');
    for (auto& id : e.ids) residuesMap[id] = residues;
    for (auto& id : e.ids) setAsym(id, ligandAt++);
    if (e.ids.empty()) ligandAt += checkedInt(e.copies, 1, 10000, "At most 10,000 copies");
  }
  struct Pair { int fromAsym, fromResidue; std::string fromAtom; int toAsym, toResidue; std::string toAtom; int order = 1, metalcOrder = 1; };
  std::vector<Pair> bonds;
  if (const Json* pairs = job.get("bondedAtomPairs"); !Json::absent(pairs) && pairs->isArray()) {
    const Json* orders = job.get("bondedAtomOrders");
    const Json* types = job.get("bondedAtomTypes");
    const bool hasOrders = !Json::absent(orders);
    const bool hasTypes = !Json::absent(types);
    bonds.reserve(pairs->a.size());
    std::string foldedOrder;
    const auto& bOrders = bondOrders();
    for (size_t index = 0; index < pairs->a.size(); ++index) {
      std::string where = "bondedAtomPairs[" + std::to_string(index) + "]";
      const Json& pair = pairs->a[index];
      if (!pair.isArray() || pair.a.size() != 2) refuse(where + ": a bond is two atoms");
      auto end = [&](const Json& side, const char* which, int& asym, int& residue, std::string& atom) {
        if (!side.isArray() || side.a.size() != 3) refuse(where + " " + which + ": an atom is [chain, residue, atom]");
        std::string chain = jsString(&side.a[0]);
        auto ait = asymMap.find(chain);
        if (ait == asymMap.end()) {
          std::string have;
          for (size_t i = 0; i < asymOfId.size(); ++i) have += (i ? ", " : "") + asymOfId[i].first;
          refuse(where + " " + which + ": no chain \"" + chain + "\" in this job (it has " + (have.empty() ? "none named" : have) + ")");
        }
        const int found = ait->second;
        const Json& r = side.a[1];
        if (!r.isNumber() || !jsIsInteger(r.n) || r.n < 1 || r.n > (double)INT32_MAX) refuse(where + " " + which + ": residue " + jsString(&r) + " is not a position");
        // (a ligand chain has as many residues as components - AlphaFold 3's "Invalid residue ID(s) in bond")
        auto rit = residuesMap.find(chain);
        if (rit != residuesMap.end() && r.n > rit->second)
          refuse(where + " " + which + ": Invalid residue ID(s) in bond - ligand " + chain + " has " + std::to_string(rit->second)
                 + " residue" + (rit->second == 1 ? "" : "s") + ", not " + jsString(&r));
        asym = found; residue = (int)r.n; atom = jsString(&side.a[2]);
      };
      Pair p;
      end(pair.a[0], "from", p.fromAsym, p.fromResidue, p.fromAtom);
      end(pair.a[1], "to", p.toAsym, p.toResidue, p.toAtom);
      if (hasOrders && index < orders->a.size()) {
        foldedOrder.assign(orders->a[index].s);
        for (auto& c : foldedOrder) c = (char)std::tolower((unsigned char)c);
        p.order = bOrders.at(foldedOrder);
      }
      if (hasTypes && index < types->a.size() && types->a[index].s == "metalc")
        { p.metalcOrder = p.order; p.order = -2; }
      bonds.push_back(std::move(p));
    }
  }
  // every bond a bond row: the featuriser applies the family's rule for a polymer-polymer one (web/job-json.js)
  size_t polymerPolymer = 0;
  size_t coordination = 0;
  for (const auto& b : bonds) {
    if (b.order == -2) { ++coordination; continue; }
    if (b.fromAsym < polymerChains && b.toAsym < polymerChains) ++polymerPolymer;
  }
  if (coordination > 0)
    out.notes.push_back(std::to_string(coordination) + " of " + std::to_string(bonds.size())
                        + " bonded pairs are coordination bonds (metalc): left out of every model's features but RoseTTAFold3's,"
                        " which refuses them (as colabfold-jax)");
  if (polymerPolymer > 0)
    out.notes.push_back(std::to_string(polymerPolymer) + " of " + std::to_string(bonds.size())
                        + " bonded pairs join two polymer residues: their token-bond features follow the selected model's policy");
  // ("modelSeeds": null read as an empty list and pinned seed 0, where leaving the key out takes the
  //  default. af3_export.h, bioemu2_export.h and ofold_features.h all read this key as absent)
  if (const Json* seeds = job.get("modelSeeds"); !Json::absent(seeds)) {
    std::vector<const Json*> list;
    if (seeds->isArray()) for (auto& s : seeds->a) list.push_back(&s);
    else list.push_back(seeds);
    if (list.size() > 1) out.notes.push_back(std::to_string(list.size()) + " seeds in the file; folding the first");
    if (!list.empty()) {
      double first = jsToNumber(list[0]);
      if (!std::isfinite(first) || first < 0) refuse("seed " + jsString(list[0]));
      out.hasSeed = true;
      out.seed = std::floor(first);
    }
  }
  bool carried = false;
  for (auto& e : out.entities) {
    if (!e.hasInlineMsa) continue;
    const int copies = checkedInt(e.copies, 1, 10000, "At most 10,000 copies");
    if ((e.unpairedMsa.present && !e.unpairedMsa.text.empty()) || (e.pairedMsa.present && !e.pairedMsa.text.empty())) carried = true;
    for (int c = 0; c < copies; ++c) {
      if (c + 1 == copies) {
        out.unpaired.push_back(std::move(e.unpairedMsa));
        out.paired.push_back(std::move(e.pairedMsa));
      } else {
        out.unpaired.push_back(e.unpairedMsa);
        out.paired.push_back(e.pairedMsa);
      }
    }
  }
  if (carried) {
    out.hasAlignments = true;
    size_t bare = 0;
    for (size_t i = 0; i < out.unpaired.size(); ++i)
      if ((!out.unpaired[i].present || out.unpaired[i].text.empty()) && (!out.paired[i].present || out.paired[i].text.empty())) ++bare;
    out.notes.push_back("the file's own alignments for " + std::to_string(out.unpaired.size() - bare) + " of " + std::to_string(out.unpaired.size())
                        + " chains" + (bare == 0 ? std::string() : " - the other " + std::to_string(bare) + " fold" + (bare == 1 ? "s" : "")
                        + " from " + (bare == 1 ? "its" : "their") + " own sequence"));
  } else if (sawEmpty) {
    singleSequence = true;
  }
  if (singleSequence) out.notes.push_back("the file asks for no alignment on one chain or more");
  if (auto p = entitiesProblem(out.entities)) refuse(*p);
  auto pageLabel = [](int asym) { return asymChainLabel((size_t)asym); };
  out.entities.reserve(out.entities.size() + bonds.size());
  for (const auto& b : bonds) {
    auto side = [&](int asym, int residue, const std::string& atom) {
      return pageLabel(asym) + std::to_string(residue) + (atom.empty() ? std::string() : ":" + atom);
    };
    Entity c;
    c.type = "bond";
    auto mark = [](int order) {
      return order == 2 ? "=" : order == 3 ? "#" : order == 4 ? "$" : order == 0 ? "~" : order == -1 ? "*" : "";
    };
    // (a coordination bond `>` then its own order unless single: web/entities.js bondSeparator)
    c.value = side(b.fromAsym, b.fromResidue, b.fromAtom)
              + " " + (b.order == -2 ? std::string(">") + mark(b.metalcOrder) : *mark(b.order) ? mark(b.order) : "-") + " "
              + side(b.toAsym, b.toResidue, b.toAtom);
    out.entities.push_back(std::move(c));
  }
  // the constraints as rows with the page's letters (web/job-json.js; af3-any-model folding_input.py _parse_constraint)
  if (const Json* list = job.get("constraints"); !Json::absent(list)) {
    if (!list->isArray()) refuse("constraints: a list of {\"pocket\": ...} and {\"contact\": ...}");
    auto asymOfChain = [&](const Json* id, const std::string& where) {
      std::string chain = jsString(id);
      auto ait = asymMap.find(chain);
      if (ait != asymMap.end()) return ait->second;
      refuse(where + ": no chain \"" + chain + "\" in this job");
      return -1;
    };
    auto endText = [&](const Json& raw, const std::string& where) {
      if (!raw.isArray() || (raw.a.size() != 2 && raw.a.size() != 3))
        refuse(where + ": a token is [chain, residue] or [chain, residue, atom]");
      int asym = asymOfChain(&raw.a[0], where);
      const Json& r = raw.a[1];
      if (!r.isNumber() || !jsIsInteger(r.n) || r.n < 1 || r.n > (double)INT32_MAX) refuse(where + ": residue " + jsString(&r) + " is not a position");
      return pageLabel(asym) + jsNumber(r.n) + (raw.a.size() == 3 ? ":" + jsString(&raw.a[2]) : std::string());
    };
    out.entities.reserve(out.entities.size() + list->a.size());
    for (size_t index = 0; index < list->a.size(); ++index) {
      std::string where = "constraints[" + std::to_string(index) + "]";
      const Json& raw = list->a[index];
      if (!raw.isObject() || raw.o.size() != 1 || (raw.o[0].first != "pocket" && raw.o[0].first != "contact"))
        refuse(where + ": expected {\"pocket\": {...}} or {\"contact\": {...}}");
      const std::string& kind = raw.o[0].first;
      const Json& body = raw.o[0].second;
      if (!body.isObject()) refuse(where + ": expected {\"pocket\": {...}} or {\"contact\": {...}}");
      if (kind == "pocket")
        checkKeys(body, std::initializer_list<std::string_view>{"binder", "contacts", "maxDistance", "force"}, where);
      else
        checkKeys(body, std::initializer_list<std::string_view>{"token1", "token2", "maxDistance", "force"}, where);
      const Json* d = body.get("maxDistance");
      if (Json::absent(d) || !d->isNumber() || !constraintDistanceOk(d->n)) refuse(where + ": maxDistance must be a finite positive number of Angstrom a float32 holds");
      bool forced = false;
      // (a force that is not a boolean - "true", 1 - failed the Bool test below and was read as no force at all, where
      //  force: true is refused or steers the sampler. cyclic and coordinateTarget above are held to a boolean the same way)
      if (const Json* f = body.get("force"); !Json::absent(f) && f->kind != Json::Bool)
        refuse(where + ": force is true or false");
      if (const Json* f = body.get("force"); !Json::absent(f) && f->kind == Json::Bool && f->b) {
#if LF_BOLTZ2_FORCE
        // boltz2 steers its sampler toward a forced constraint as well as conditioning its trunk on it. Whether this
        // model can honour it is settled later, with the family known (constraints.h checkConstraints).
        forced = true;
#else
        refuse(where + ": force (steering the sampler toward the constraint) is not implemented here");
#endif
      }
      Entity c;
      c.force = forced;
      if (kind == "pocket") {
        int binder = asymOfChain(body.get("binder"), where);
        const Json* contacts = body.get("contacts");
        if (Json::absent(contacts) || !contacts->isArray() || contacts->a.empty())
          refuse(where + ": a pocket needs at least one contact residue");
        std::string listed;
        for (size_t k = 0; k < contacts->a.size(); ++k)
          listed += (k ? ", " : "") + endText(contacts->a[k], where + " contacts[" + std::to_string(k) + "]");
        c.type = "pocket";
        c.value = pageLabel(binder) + ": " + listed + " @ " + jsNumber(d->n);
      } else {
        const Json* t1 = body.get("token1");
        const Json* t2 = body.get("token2");
        if (Json::absent(t1) || Json::absent(t2)) refuse(where + ": a contact needs token1 and token2");
        c.type = "contact";
        c.value = endText(*t1, where + " token1") + " - " + endText(*t2, where + " token2") + " @ " + jsNumber(d->n);
      }
      out.entities.push_back(std::move(c));
    }
  }
  // ...and the crosslinks, af3x's `crosslinks`, one row per pair; a pair on a residue already crosslinked is dropped,
  // and said (web/job-json.js)
  if (const Json* list = job.get("crosslinks"); !Json::absent(list)) {
    if (!list->isArray()) refuse("crosslinks: a list of {name, residue_pairs}");
    std::unordered_set<std::string> used;
    std::vector<std::string> dropped;
    for (size_t index = 0; index < list->a.size(); ++index) {
      std::string where = "crosslinks[" + std::to_string(index) + "]";
      const Json& raw = list->a[index];
      if (!raw.isObject()) refuse(where + ": expected {name, residue_pairs}");
      checkKeys(raw, std::initializer_list<std::string_view>{"name", "residue_pairs"}, where);
      const Json* name = raw.get("name");
      if (Json::absent(name) || !name->isString()) refuse(where + ": name is the crosslinker's name");
      if (crosslinker(name->s) == nullptr) refuse(where + ": unknown crosslinker " + name->s);
      const Json* pairs = raw.get("residue_pairs");
      if (Json::absent(pairs) || !pairs->isArray())
        refuse(where + ": residue_pairs is a list of [[chain, residue], [chain, residue]]");
      for (size_t p = 0; p < pairs->a.size(); ++p) {
        std::string at = where + ".residue_pairs[" + std::to_string(p) + "]";
        const Json& pair = pairs->a[p];
        if (!pair.isArray() || pair.a.size() != 2) refuse(at + ": expected [[chain, residue], [chain, residue]]");
        std::string ends[2];
        for (size_t ei = 0; ei < 2; ++ei) {
          const auto& end = pair.a[ei];
          if (!end.isArray() || end.a.size() != 2 || !end.a[1].isNumber() || !jsIsInteger(end.a[1].n) ||
              end.a[1].n < 1 || end.a[1].n > (double)INT32_MAX)
            refuse(at + ": expected [[chain, residue], [chain, residue]]");
          std::string chain = jsString(&end.a[0]);
          auto ait = asymMap.find(chain);
          if (ait == asymMap.end()) refuse(at + ": no chain \"" + chain + "\" in this job");
          ends[ei] = pageLabel(ait->second) + jsNumber(end.a[1].n);
        }
        if (used.count(ends[0]) || used.count(ends[1])) {
          dropped.push_back(name->s + " " + ends[0] + "-" + ends[1]);
          continue;
        }
        used.insert(ends[0]);
        used.insert(ends[1]);
        Entity c;
        c.type = "crosslink";
        c.value = name->s + ": " + ends[0] + " - " + ends[1];
        out.entities.push_back(std::move(c));
      }
    }
    if (!dropped.empty()) {
      std::string listed;
      for (auto& d : dropped) listed += (listed.empty() ? "" : ", ") + d;
      out.notes.push_back("dropped " + std::to_string(dropped.size()) + " crosslink" + (dropped.size() == 1 ? "" : "s")
                          + " on a residue already crosslinked (" + listed + ")");
    }
  }
  if (const Json* n = job.get("name"); n != nullptr && n->isString()) out.name = n->s;
  if (const Json* u = job.get("userCCD"); u != nullptr && u->isString()) {
    bool blank = true;
    for (unsigned char c : u->s) if (!std::isspace(c)) { blank = false; break; }
    if (!blank) out.userCcd = u->s;
  }
  return out;
}
#else
;
#endif

inline Job jobFromJson(const std::string& text, std::vector<std::vector<JobTemplate>>* lifted = nullptr, size_t maxTemplates = 4,
                       const std::string& msaBaseDir = "") {
  Json parsed;
  try { parsed = parseJobJson(text); } catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
  return jobFromJson(parsed, lifted, maxTemplates, msaBaseDir, true);
}

}  // namespace lf
