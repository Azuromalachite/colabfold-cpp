// shared/bioemu2/featurise.js, natively: BioEmu2's own feature dict from an AlphaFold 3 job, byte for byte the
// JavaScript's (tools/check-native-bioemu2.mjs holds the two together). Every convention is documented there; this
// file only transcribes. Doubles where the JavaScript computes in doubles, a float rounding where it stores into a
// Float32Array, and jsmath's V8 atan where it calls Math.atan.
#pragma once
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ccd.h"
#include "crosslinks.h"
#include "json.h"
#include "job.h"
#include <array>
#include <functional>
#include <tuple>
#include "jsmath.h"
#include "simd_detect.h"
#include "featurise.h"   // (standardComponentTexts, in tables.inc, which featurise.h includes inside lf)

#if !(LF_SIMD_X86_AVX2_CAPABLE && !defined(__CUDACC__))
#  undef LF_BIOEMU2_AVX2
#  define LF_BIOEMU2_AVX2 0
#elif !defined(LF_BIOEMU2_AVX2)
#  define LF_BIOEMU2_AVX2 1
#endif
#if LF_BIOEMU2_AVX2
#  include <immintrin.h>
#endif
#if !(defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
      (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
      (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#  undef LF_BIOEMU2_NEON
#  define LF_BIOEMU2_NEON 0
#elif !defined(LF_BIOEMU2_NEON)
#  define LF_BIOEMU2_NEON 1
#endif
#if LF_BIOEMU2_NEON
#  include <arm_neon.h>
#endif

namespace lf::bioemu2 {

constexpr int MAX_SEQS = 4092, MAX_PAIRED_SEQS = 8192, NUM_TOKENS = 33, GAP = 1, UNK_PROT = 22, WINDOW = 32;
inline int methodOf(const std::string& mode) {
  if (mode == "equilibrium") return 4;
  if (mode == "structure") return 7;
  throw std::runtime_error("BioEmu2 mode " + mode + ": want structure or equilibrium");
}
enum { CONTACT_UNSPECIFIED = 0, CONTACT_UNSELECTED = 1, CONTACT_CONTACT = 4 };
enum { MOL_PROTEIN = 0, MOL_DNA = 1, MOL_RNA = 2, MOL_LIGAND = 3 };

inline const std::array<int8_t, 256>& protCodeLut() {
  static const std::array<int8_t, 256> lut = [] {
    std::array<int8_t, 256> t;
    t.fill(-1);
    static constexpr char letters[] = "ARNDCEQGHILKMFPSTWYV";
    static constexpr int8_t codes[] = {2, 3, 4, 5, 6, 8, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    for (int i = 0; i < 20; ++i) t[(unsigned char)letters[i]] = codes[i];
    static constexpr char unk[] = "XJBZOU";
    for (int i = 0; i < 6; ++i) t[(unsigned char)unk[i]] = (int8_t)UNK_PROT;
    t[(unsigned char)'-'] = (int8_t)GAP;
    return t;
  }();
  return lut;
}
inline int protCode(char c) {
  return (int)protCodeLut()[(unsigned char)c];
}
inline int rnaCode(char c) { switch (c) { case 'A': return 23; case 'G': return 24; case 'C': return 25; case 'U': return 26; case 'N': return 27; } return -1; }
inline int dnaCode(char c) { switch (c) { case 'A': return 28; case 'G': return 29; case 'C': return 30; case 'T': return 31; case 'N': return 32; } return -1; }
inline const char* threeOfCstr(char c) {
  switch (c) {
    case 'A': return "ALA"; case 'R': return "ARG"; case 'N': return "ASN"; case 'D': return "ASP";
    case 'C': return "CYS"; case 'E': return "GLU"; case 'Q': return "GLN"; case 'G': return "GLY";
    case 'H': return "HIS"; case 'I': return "ILE"; case 'L': return "LEU"; case 'K': return "LYS";
    case 'M': return "MET"; case 'F': return "PHE"; case 'P': return "PRO"; case 'S': return "SER";
    case 'T': return "THR"; case 'W': return "TRP"; case 'Y': return "TYR"; case 'V': return "VAL";
    default: return "";
  }
}
inline std::string threeOf(char c) {
  return std::string(threeOfCstr(c));
}
inline std::string unknownCcd(const std::string& kind) { return kind == "protein" ? "UNK" : kind == "dna" ? "DN" : "N"; }

struct Template {
  std::vector<std::string> names;
  std::vector<int> element;
  std::vector<double> charge;
  std::vector<float> coords;          // a Float32Array in the JavaScript
  std::vector<std::pair<int, int>> bonds;
};

inline int atomicNumber(const std::string& symbol) {
  std::string u = upper(symbol);
  if (u == "X") return 0;
  int z = elementNumber(u);
  if (z <= 0) throw std::runtime_error("BioEmu2: no atomic number for element " + symbol);
  return z;
}

inline bool finiteNumber(const std::string& v) {      // Number.isFinite(Number(v)) && v !== "?" && v !== "."
  if (v.empty() || v == "?" || v == ".") return false;
  char* end = nullptr;
  double d = std::strtod(v.c_str(), &end);
  return end != v.c_str() && end == v.c_str() + v.size() && std::isfinite(d);
}

inline Template ccdTemplate(const std::string& text, const std::string& code, bool removeLeaving = false) {
  CifLoop loop = loopOf(text, "_chem_comp_atom");
  auto col = [&](const std::string& name) {
    auto it = std::find(loop.columns.begin(), loop.columns.end(), name);
    return it == loop.columns.end() ? -1 : (int)(it - loop.columns.begin());
  };
  auto colAt = [](const std::vector<std::string>& row, int at) -> const std::string& {
    static const std::string empty;
    return at < 0 || at >= (int)row.size() ? empty : row[at];
  };
  if (loop.rows.empty()) throw std::runtime_error(code + " has no atoms in the CCD");
  const int cAtomId = col("atom_id");
  const int cSym = col("type_symbol");
  const int cCharge = col("charge");
  const int cLeaving = col("pdbx_leaving_atom_flag");
  const int cIdeal[3] = {col("pdbx_model_Cartn_x_ideal"), col("pdbx_model_Cartn_y_ideal"), col("pdbx_model_Cartn_z_ideal")};
  const int cModel[3] = {col("model_Cartn_x"), col("model_Cartn_y"), col("model_Cartn_z")};
  auto isHD = [](const std::string& s) {
    return s.size() == 1 && (s[0] == 'H' || s[0] == 'h' || s[0] == 'D' || s[0] == 'd');
  };
  auto keep = [&](const std::vector<std::string>& row) {
    if (isHD(colAt(row, cSym))) return false;
    return !(removeLeaving && colAt(row, cLeaving) == "Y");
  };
  size_t keptCount = 0;
  bool ideal = true;
  for (auto& row : loop.rows) {
    if (keep(row)) ++keptCount;
    if (ideal) {
      for (int a = 0; a < 3; ++a) {
        if (!finiteNumber(colAt(row, cIdeal[a]))) { ideal = false; break; }
      }
    }
  }
  const bool singleAtom = keptCount == 1;
  const int* cCoord = ideal ? cIdeal : cModel;
  Template t;
  t.names.reserve(keptCount);
  t.element.reserve(keptCount);
  t.charge.reserve(keptCount);
  t.coords.reserve(keptCount * 3);
  std::unordered_map<std::string, int> index;
  index.reserve(keptCount + 1);
  std::vector<std::array<double, 3>> xyz;
  xyz.reserve(keptCount);
  for (auto& row : loop.rows) {
    if (!keep(row)) continue;
    const std::string& name = colAt(row, cAtomId);
    index[name] = (int)t.names.size();
    t.names.push_back(name);
    const std::string& ts = colAt(row, cSym);
    t.element.push_back(atomicNumber(ts.empty() ? "X" : ts));
    const std::string& q = colAt(row, cCharge);
    if (q.empty() || q == "?" || q == ".") {
      t.charge.push_back(0.0);
    } else {
      if (!finiteNumber(q)) throw std::runtime_error(code + ": atom " + name + " has invalid charge " + q);
      const double chg = std::strtod(q.c_str(), nullptr);
      if (!std::isfinite(chg) || std::fabs(chg) > (double)FLT_MAX)
        throw std::runtime_error(code + ": atom " + name + " has out-of-range charge " + q);
      t.charge.push_back(chg);
    }
    std::array<double, 3> p{};
    // One retained heavy atom has no internal geometry: centering gives zero
    // even when its authored CCD omits both ideal and model coordinates.
    if (!singleAtom) for (int a = 0; a < 3; ++a) {
      const std::string& v = colAt(row, cCoord[a]);
      if (!finiteNumber(v)) throw std::runtime_error(code + ": atom " + name + " has no usable coordinates");
      const double coord = std::strtod(v.c_str(), nullptr);
      if (std::fabs(coord) > (double)FLT_MAX)
        throw std::runtime_error(code + ": atom " + name + " has out-of-range coordinate " + v);
      p[a] = coord;
    }
    xyz.push_back(p);
  }
  if (xyz.empty()) throw std::runtime_error(code + ": component has no heavy atoms");
  double mean[3];
  for (int a = 0; a < 3; ++a) {
    double s = 0;
    for (auto& p : xyz) s += p[a];
    mean[a] = s / (double)xyz.size();
  }
  for (size_t i = 0; i < xyz.size(); ++i)
    for (int a = 0; a < 3; ++a) {
      const double centered = xyz[i][a] - mean[a];
      if (std::fabs(centered) > (double)FLT_MAX)
        throw std::runtime_error(code + ": atom " + t.names[i] + " centred coordinate overflows float32");
      t.coords.push_back((float)centered);
    }
  CifLoop bonds = loopOf(text, "_chem_comp_bond");
  auto b1 = std::find(bonds.columns.begin(), bonds.columns.end(), "atom_id_1") - bonds.columns.begin();
  auto b2 = std::find(bonds.columns.begin(), bonds.columns.end(), "atom_id_2") - bonds.columns.begin();
  t.bonds.reserve(bonds.rows.size());
  for (auto& row : bonds.rows) {
    if ((size_t)b1 >= row.size() || (size_t)b2 >= row.size()) continue;
    auto a = index.find(row[b1]);
    auto b = index.find(row[b2]);
    if (a != index.end() && b != index.end()) t.bonds.push_back({a->second, b->second});
  }
  return t;
}

inline void validateTemplate(const Template& t, const std::string& context) {
  const size_t n = t.names.size();
  if (t.element.size() < n)
    throw std::runtime_error(context + ": element count (" + std::to_string(t.element.size()) +
                             ") is smaller than atom count (" + std::to_string(n) + ")");
  if (t.charge.size() < n)
    throw std::runtime_error(context + ": charge count (" + std::to_string(t.charge.size()) +
                             ") is smaller than atom count (" + std::to_string(n) + ")");
  if (n > SIZE_MAX / 3 || t.coords.size() < n * 3)
    throw std::runtime_error(context + ": coordinate count (" + std::to_string(t.coords.size()) +
                             ") is smaller than required " + std::to_string(n * 3));
  for (size_t i = 0; i < t.bonds.size(); ++i) {
    const auto [a, b] = t.bonds[i];
    if (a < 0 || (size_t)a >= n || b < 0 || (size_t)b >= n)
      throw std::runtime_error(context + ": bond " + std::to_string(i) + " (" + std::to_string(a) +
                               ", " + std::to_string(b) + ") out of range for " + std::to_string(n) + " atoms");
  }
}

inline Template dropAtoms(const Template& t, const std::vector<std::string>& drop) {
  validateTemplate(t, "BioEmu2: dropAtoms template");
  Template out;
  std::vector<int> map;
  for (size_t i = 0; i < t.names.size(); ++i) {
    if (std::find(drop.begin(), drop.end(), t.names[i]) != drop.end()) { map.push_back(-1); continue; }
    map.push_back((int)out.names.size());
    out.names.push_back(t.names[i]);
    out.element.push_back(t.element[i]);
    out.charge.push_back(t.charge[i]);
    for (int a = 0; a < 3; ++a) out.coords.push_back(t.coords[i * 3 + a]);
  }
  for (auto& [a, b] : t.bonds)
    if (map[a] >= 0 && map[b] >= 0) out.bonds.push_back({map[a], map[b]});
  return out;
}

inline bool isLeavingAtomDonor(const std::string& text, const std::vector<std::string>& bondAtomNames) {
  CifLoop loop = loopOf(text, "_chem_comp_atom");
  auto col = [](const CifLoop& l, const std::string& name) -> int {
    auto it = std::find(l.columns.begin(), l.columns.end(), name);
    return it == l.columns.end() ? -1 : (int)(it - l.columns.begin());
  };
  const int cSym = col(loop, "type_symbol");
  const int cLeave = col(loop, "pdbx_leaving_atom_flag");
  const int cId = col(loop, "atom_id");
  if (cSym < 0 || cLeave < 0 || cId < 0) return false;
  std::set<std::string> leaving;
  for (auto& row : loop.rows) {
    if ((size_t)cSym >= row.size() || (size_t)cLeave >= row.size() || (size_t)cId >= row.size()) continue;
    std::string sym = upper(row[cSym]);
    if (row[cLeave] == "Y" && sym != "H" && sym != "D") leaving.insert(row[cId]);
  }
  if (leaving.empty()) return false;
  CifLoop bonds = loopOf(text, "_chem_comp_bond");
  const int b1 = col(bonds, "atom_id_1");
  const int b2 = col(bonds, "atom_id_2");
  if (b1 < 0 || b2 < 0) return false;
  std::set<std::string> names(bondAtomNames.begin(), bondAtomNames.end());
  for (auto& row : bonds.rows) {
    if ((size_t)b1 >= row.size() || (size_t)b2 >= row.size()) continue;
    if ((names.count(row[b1]) && leaving.count(row[b2])) || (names.count(row[b2]) && leaving.count(row[b1]))) return true;
  }
  return false;
}

// a job's userCCD, by upper-cased _chem_comp.id
inline std::map<std::string, std::string> parseUserCcdBlocks(const std::string& text) {
  std::map<std::string, std::string> out;
  for (auto& block : splitCifDataBlocks(text)) {
    std::string code = upper(stripQuotes(cifValue(block, "_chem_comp.id")));
    if (!code.empty() && code != "?" && code != ".") out[code] = std::move(block);
  }
  return out;
}

// a component's text: userCCD first, then the standard table / crosslinkers, then the caller's dictionary
using CcdReader = std::function<std::string(const std::string&)>;
inline std::string componentText(const CcdReader& ccd, const std::string& code,
                                 const std::map<std::string, std::string>* userCcd = nullptr) {
  const std::string key = upper(code);
  if (userCcd) {
    auto u = userCcd->find(key);
    if (u != userCcd->end()) return u->second;
  }
  auto& standard = standardComponentTexts();
  auto it = standard.find(key);
  if (it != standard.end()) return it->second;
  // (a crosslinker's bridge is built in, as on the AF3 path: XL-<name> is no CCD entry)
  if (const std::string* bridge = crosslinkerComponent(key)) return *bridge;
  if (ccd) {
    std::string text = ccd(key);
    if (!text.empty()) return text;
  }
  throw std::runtime_error("BioEmu2: component " + code + " not found");
}

struct Residue { Template t; int restype; bool perAtom; std::string centre; std::string label; };
struct Modification { std::string code; int position; };

inline std::vector<Residue> polymerResidues(const CcdReader& ccd, const std::string& kind, const std::string& sequence,
                                            const std::vector<Modification>& modifications,
                                            std::unordered_map<std::string, Template>* stdCache = nullptr,
                                            const std::map<std::string, std::string>* userCcd = nullptr) {
  bool hasMods = !modifications.empty();
  std::map<int, std::string> mods;
  if (hasMods) for (auto& m : modifications) mods[m.position] = m.code;
  const bool hasUserCcd = userCcd != nullptr && !userCcd->empty();
  char unknownLetter = kind == "protein" ? 'X' : 'N';
  std::unordered_map<std::string, Template> localCache;
  auto& cache = stdCache ? *stdCache : localCache;
  const auto& standard = standardComponentTexts();
  std::string keyBuf;
  auto cachedStandard = [&](const std::string& ccdCode, const std::vector<std::string>& drop, char tag) -> Template {
    const bool userOverride = hasUserCcd && userCcd->count(upper(ccdCode)) != 0;
    if (!userOverride) {
      keyBuf.clear();
      keyBuf.reserve(ccdCode.size() + 2);
      keyBuf.push_back(tag);
      keyBuf.push_back('\x1f');
      keyBuf += ccdCode;
      auto it = cache.find(keyBuf);
      if (it != cache.end()) return it->second;
      Template t = dropAtoms(ccdTemplate(componentText(ccd, ccdCode, userCcd), ccdCode), drop);
      if (standard.count(ccdCode)) cache.emplace(keyBuf, t);
      return t;
    }
    return dropAtoms(ccdTemplate(componentText(ccd, ccdCode, userCcd), ccdCode), drop);
  };
  static const std::vector<std::string> kDropOxt = {"OXT"};
  static const std::vector<std::string> kDropOp3 = {"OP3"};
  static const std::vector<std::string> kDropBoth = {"OXT", "OP3"};
  std::vector<Residue> out;
  out.reserve(sequence.size());
  const std::string unkCcd = unknownCcd(kind);
  const bool isProt = kind == "protein";
  const bool isRna = kind == "rna";
  for (size_t at = 0; at < sequence.size(); ++at) {
    int position = (int)at + 1;
    char letter = sequence[at];
    std::string code;
    bool haveCode = false;
    if (hasMods) {
      auto mod = mods.find(position);
      if (mod != mods.end()) { code = mod->second; haveCode = true; }
    }
    if (!haveCode && letter == unknownLetter) { code = unkCcd; haveCode = true; }
    if (haveCode && code != unkCcd) {
      out.push_back({cachedStandard(code, kDropBoth, 'B'), UNK_PROT, true, "", code});
      continue;
    }
    if (isProt) {
      const char* three = threeOfCstr(letter);
      std::string ccdCode = haveCode || three[0] == '\0' ? "ALA" : three;
      Template t = cachedStandard(ccdCode, kDropOxt, 'O');
      int p = protCode(letter);
      int restype = !haveCode ? (p < 0 ? UNK_PROT : p) : UNK_PROT;
      out.push_back({std::move(t), restype, false, "CA", restype == UNK_PROT ? "UNK" : ccdCode});
    } else {
      std::string ccdCode = isRna ? std::string(1, letter) : "D" + std::string(1, letter);
      if (haveCode) ccdCode = unkCcd;
      Template t = cachedStandard(ccdCode, kDropOp3, 'P');
      bool unknown = haveCode || letter == 'N';
      int restype = isRna ? rnaCode(unknown ? 'N' : letter) : dnaCode(unknown ? 'N' : letter);
      if (restype < 0) throw std::runtime_error(std::string("BioEmu2: ") + letter + " is not a " + upper(kind) + " residue");
      std::string label = unknown ? (hasMods ? ccdCode : "UNK") : ccdCode;
      out.push_back({std::move(t), restype, false, "C1'", label});
    }
  }
  return out;
}

struct Chain {
  std::string id, kind, sequence, smiles;
  bool hasSmiles = false;
  std::vector<std::string> ccdCodes;
  std::vector<Modification> modifications;
  bool hasUnpaired = false, hasPaired = false;
  std::string unpairedMsa, pairedMsa;
  bool cyclic = false;     // head to tail: told of by its ring's bond (ringBonds), its offsets left as they are
};
struct AtomRef { std::string chain; int residue; std::string atom; };
// (`coordination`: the job's metalc bonds, kept apart - colabfold-jax's bioemu2_features reads covalent_bond_pairs,
// which leaves them out, and only the physicality report and the output read every declared bond)
struct Job {
  std::vector<Chain> chains;
  std::vector<std::pair<AtomRef, AtomRef>> bonds, coordination;
  std::map<std::string, std::string> userCcd;
};
// The head-to-tail bond of each cyclic chain, as a declared bond (colabfold-jax bioemu2_features.ring_bonds): the
// last residue's C to the first's N, O3' to P for a nucleic acid. BioEmu2 is told of a ring by this bond alone, a token
// bond as any declared covalent link is (the vendor's System.bonds), its residue offsets unwrapped: wrapping the
// trunk's relative position instead (AF3's cyclic_period) held the termini 2.8 A apart on every sample and target
// measured, and told of the bond the same rings close.
inline std::vector<std::pair<AtomRef, AtomRef>> ringBonds(const Job& job) {
  std::vector<std::pair<AtomRef, AtomRef>> out;
  for (auto& c : job.chains) {
    if (!c.cyclic) continue;
    const int n = (int)c.sequence.size();
    if (n < 2) throw std::runtime_error("BioEmu2: cyclic chain " + c.id + " has one residue; a ring needs two");
    const bool protein = c.kind == "protein";
    out.push_back({AtomRef{c.id, n, protein ? "C" : "O3'"}, AtomRef{c.id, 1, protein ? "N" : "P"}});
  }
  return out;
}

struct ContactToken { std::string chain; int residue; bool hasAtom; std::string atom; };
struct Contact { ContactToken a, b; double distance; };

// A..Z, then AA, AB, ... (shared/bioemu2/featurise.js chainLetterAt)
inline std::string chainLetterAt(int index) {
  std::string out;
  for (int64_t n = (int64_t)index + 1; n > 0; n = (n - 1) / 26)
    out = std::string(1, (char)('A' + (n - 1) % 26)) + out;
  return out;
}

// Apply prepare-input's residue occupancy rule before expanding each kept pair into a bridge
// (XL-<name>) and two declared bonds as in shared/bioemu2/featurise.js crosslinkChains.
inline void crosslinkChains(const Json* crosslinks, Job& job) {
  if (Json::absent(crosslinks)) return;
  if (!crosslinks->isArray()) throw std::runtime_error("BioEmu2: crosslinks must be a list");
  // jobFromJson names dropped pairs by polymer-first chain label, even for nonconsecutive input IDs.
  std::map<std::string, int> asymOfId;
  for (bool ligands : {false, true}) for (const auto& c : job.chains)
    if ((c.kind == "ligand") == ligands) asymOfId.emplace(c.id, (int)asymOfId.size());
  using Anchor = std::pair<std::string, int>;
  std::set<Anchor> occupied;
  size_t dropped = 0;
  std::string listed;
  auto label = [&](const Anchor& end) {
    return chainLetterAt(asymOfId.at(end.first)) + std::to_string(end.second);
  };
  int next = 0;
  for (size_t index = 0; index < crosslinks->a.size(); ++index) {
    const Json& entry = crosslinks->a[index];
    if (!entry.isObject())
      throw std::runtime_error("BioEmu2: crosslinks[" + std::to_string(index) + "] must be an object");
    const Json* nameJson = entry.get("name");
    std::string name = (Json::absent(nameJson) || !nameJson->isString()) ? std::string() : nameJson->s;
    const CrosslinkerEntry* xl = crosslinker(name);
    if (xl == nullptr) throw std::runtime_error("BioEmu2: crosslinks[" + std::to_string(index) + "]: unknown crosslinker " + name);
    const Json* pairs = entry.get("residue_pairs");
    if (Json::absent(pairs)) continue;
    if (!pairs->isArray()) throw std::runtime_error("BioEmu2: crosslinks[" + std::to_string(index) + "].residue_pairs must be a list");
    for (size_t p = 0; p < pairs->a.size(); ++p) {
      const auto& pair = pairs->a[p];
      const auto at = "crosslinks[" + std::to_string(index) + "].residue_pairs[" + std::to_string(p) + "]";
      // Validate both keys before filtering, but only resolve attachment atoms for retained pairs.
      if (!pair.isArray() || pair.a.size() != 2) throw std::runtime_error(at + ": expected [[chain, residue], [chain, residue]]");
      auto anchor = [&](const Json& raw) -> Anchor {
        if (!raw.isArray()) throw std::runtime_error(at + ": expected [[chain, residue], [chain, residue]]");
        const auto& end = raw.a;
        if (end.size() != 2 || !end[0].isString() || !end[1].isNumber() || !jsIsInteger(end[1].n) || end[1].n < 1 || end[1].n > INT32_MAX)
          throw std::runtime_error(at + ": expected [[chain, residue], [chain, residue]]");
        if (!asymOfId.count(end[0].s)) throw std::runtime_error(at + ": no chain \"" + end[0].s + "\" in this job");
        return {end[0].s, (int)end[1].n};
      };
      const auto first = anchor(pair.a[0]), second = anchor(pair.a[1]);
      if (occupied.count(first) || occupied.count(second)) {
        if (dropped) listed += ", ";
        listed += name + " " + label(first) + "-" + label(second);
        ++dropped;
        continue;
      }
      if (first == second) throw std::runtime_error("BioEmu2: A crosslink joins two different residues");
      occupied.insert(first);
      occupied.insert(second);
      std::vector<AtomRef> ends;
      for (int k = 0; k < 2; ++k) {
        const auto& [chainId, residue] = k == 0 ? first : second;
        std::string where = "crosslink " + name + ": " + chainId + std::to_string(residue);
        const Chain* chain = nullptr;
        for (auto& c : job.chains) if (c.id == chainId) { chain = &c; break; }
        if (chain == nullptr || chain->kind != "protein") throw std::runtime_error("BioEmu2: " + where + " is not a protein residue");
        if (!(residue >= 1 && residue <= (int)chain->sequence.size()))
          throw std::runtime_error("BioEmu2: " + where + " is past the chain's end");
        std::string restype;
        for (auto& m : chain->modifications) if (m.position == residue) { restype = m.code; break; }
        if (restype.empty()) {
          const char* t3 = threeOfCstr(chain->sequence[residue - 1]);
          restype = t3[0] == '\0' ? "UNK" : t3;
        }
        std::string atom;
        if ((k == 0 ? xl->end1 : xl->end2) == "nhs") {
          if (auto* a = crosslinkLookup(crosslinkNhsAtoms(), restype)) atom = *a;
          else if (residue == 1) atom = "N";
          else throw std::runtime_error("BioEmu2: " + where + ": an NHS ester reacts with K, S, T, Y or the N-terminus, not " + restype);
        } else {
          auto* a = crosslinkLookup(crosslinkDiazirineAtoms(), restype);
          if (a == nullptr) throw std::runtime_error("BioEmu2: " + where + ": no side-chain atom known for " + restype);
          atom = *a;
        }
        ends.push_back(AtomRef{chainId, residue, atom});
      }
      while (asymOfId.count(chainLetterAt(next))) ++next;
      std::string id = chainLetterAt(next++);
      Chain bridge;
      bridge.id = id;
      bridge.kind = "ligand";
      bridge.ccdCodes = {xl->code};
      job.chains.push_back(bridge);
      job.bonds.push_back({ends[0], AtomRef{id, 1, xl->attach1}});
      job.bonds.push_back({ends[1], AtomRef{id, 1, xl->attach2}});
    }
  }
  if (dropped) std::fprintf(stderr, "job: dropped %zu crosslink%s on a residue already crosslinked (%s)\n",
                            dropped, dropped == 1 ? "" : "s", listed.c_str());
}

inline std::string jsonQuote(const std::string& s) {      // JSON.stringify of a string
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (c == '\b') o += "\\b";
    else if (c == '\f') o += "\\f";
    else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += (char)c;
  }
  return o + "\"";
}

// a declared bond as the JavaScript's JSON.stringify([first, second]) writes it, for its refusal
inline std::string declaredBondText(const AtomRef& a, const AtomRef& b) {
  auto end = [](const AtomRef& e) { return "[" + jsonQuote(e.chain) + "," + std::to_string(e.residue) + "," + jsonQuote(e.atom) + "]"; };
  return "[" + end(a) + "," + end(b) + "]";
}

// bioemu2JobFromAf3Json
inline Job jobFromAf3Json(const Json& json, bool a3mGiven = false, bool pairedA3mGiven = false) {
  validateTypedBonds(json);
  Job job;
  auto text = [](const Json* v, const char* field) -> std::string {
    if (Json::absent(v)) return std::string();
    if (!v->isString()) throw std::runtime_error(std::string("BioEmu2: ") + field + " must be a string");
    return v->s;
  };
  const Json* sequences = json.get("sequences");
  if (sequences == nullptr || !sequences->isArray()) throw std::runtime_error("BioEmu2: the job has no sequences");
  // (`version` was read as absent here too: a job of a dialect version this reader does not know was folded under
  //  version 1's rules, exit 0, nothing said. job.h's jobFromJson refuses it for every other family, in these words)
  if (const Json* v = json.get("version"); !Json::absent(v)) {
    const double n = jsToNumber(v);
    static const std::vector<double> KNOWN = {1, 2, 3, 4};
    if (std::find(KNOWN.begin(), KNOWN.end(), n) == KNOWN.end())
      throw std::runtime_error("BioEmu2: version " + jsString(v) + " of the alphafold3 dialect is not one this reader reads (1, 2, 3, 4)");
  }
  // (`dialect` was not read at all: "alphafoldserver", "chai", 7 - each folded as an alphafold3 job, exit 0. OFold's
  //  reader refuses any dialect but alphafold3, in these words, and job.h's one it does not know. A job that states none
  //  is still read: this reader has always taken one, and --sequence builds one)
  if (const Json* d = json.get("dialect"); !Json::absent(d) && (!d->isString() || d->s != "alphafold3"))
    throw std::runtime_error("BioEmu2 reads an AlphaFold 3 job in the alphafold3 dialect (\"dialect\": \"alphafold3\")");
  // (paths to other files, and constraints, are refused by name rather than folded without)
  if (!text(json.get("userCCDPath"), "userCCDPath").empty()) throw std::runtime_error("BioEmu2: userCCDPath is not read - inline it as userCCD");
  // (an object is not an array, so .a is empty and a constraints block written {…} instead of [{…}] walked
  //  past this and was folded without the contacts it asked for. The three readers in job.h refuse it)
  if (const Json* list = json.get("constraints"); !Json::absent(list) && (!list->isArray() || !list->a.empty()))
    throw std::runtime_error("BioEmu2: a job's constraints are not read - remove them and give the contacts with --contacts");
  const Json* cyclicChains = json.get("cyclicChains");
  if (!Json::absent(cyclicChains) && !cyclicChains->isArray()) throw std::runtime_error("BioEmu2: cyclicChains is a list of chain ids");
  // (`"sequences": []` was a fold of 0 tokens, exit 0, with an output directory written)
  if (sequences->a.empty()) throw std::runtime_error("BioEmu2: the job has no sequences");
  std::set<std::string> proteins; bool pairedPath = false;
  std::set<std::string> named;
  // (a modification may name a userCCD component of any shape - MY_SEP folds - so the rule below is told of them)
  const Json* userCcd = json.get("userCCD");
  if (!Json::absent(userCcd) && !userCcd->isString())
    throw std::runtime_error("BioEmu2: userCCD must be mmCIF text");
  const auto userCodes = userCcd && userCcd->isString() ? userCcdCodes(userCcd->s) : std::vector<std::string>();
  for (auto& entry : sequences->a) {
    const std::string where = "sequences[" + std::to_string(&entry - sequences->a.data()) + "]";
    if (!entry.isObject() || entry.o.size() != 1)
      throw std::runtime_error("BioEmu2: " + where + " has " + std::to_string(entry.o.size())
                               + " keys, and an entry names one kind of chain");
    const std::string& kind = entry.o.at(0).first;
    const Json& e = entry.o.at(0).second;
    // (a field this reader does not know was dropped without a word: "modification" for "modifications" folded the
    //  plain residue, exit 0, and templates on an RNA chain went nowhere. job.h's checkKeys refuses it for every other
    //  family, in this sentence. The alignment fields stay on every entry - an empty one is read as absent and a
    //  supplied one refused by name below - and count stays for the count of 1 this reader takes)
    if (kind == "protein" || kind == "rna" || kind == "dna" || kind == "ligand") {
      static const std::vector<std::string> POLYMER = {"id", "sequence", "modifications", "description", "unpairedMsa",
                                                       "unpairedMsaPath", "pairedMsa", "pairedMsaPath", "cyclic", "count"};
      static const std::vector<std::string> PROTEIN_ONLY = {"templates", "proteinContext"};
      static const std::vector<std::string> LIGAND = {"id", "ccdCodes", "smiles", "description", "count", "unpairedMsa",
                                                      "unpairedMsaPath", "pairedMsa", "pairedMsaPath"};
      auto list = [&]() {
        std::string s;
        for (const auto& k : (kind == "ligand" ? LIGAND : POLYMER)) { if (!s.empty()) s += ", "; s += k; }
        if (kind == "protein") for (const auto& k : PROTEIN_ONLY) { s += ", "; s += k; }
        return s;
      };
      auto known = [&](const std::string& k) {
        if (kind == "ligand") return std::find(LIGAND.begin(), LIGAND.end(), k) != LIGAND.end();
        return std::find(POLYMER.begin(), POLYMER.end(), k) != POLYMER.end()
               || (kind == "protein" && std::find(PROTEIN_ONLY.begin(), PROTEIN_ONLY.end(), k) != PROTEIN_ONLY.end());
      };
      if (e.isObject())
        for (const auto& [k, v] : e.o)
          if (!known(k)) throw std::runtime_error("BioEmu2: " + where + " (" + kind + "): " + k
                                             + " is not a field of this entry - BioEmu2 takes " + list());
    }
    std::vector<std::string> ids;
    if (const Json* cnt = e.get("count"); !Json::absent(cnt))
      if (!cnt->isNumber() || !jsIsInteger(cnt->n) || cnt->n != 1)
        throw std::runtime_error("BioEmu2: " + where + " count is not supported (name each copy in id)");
    const Json* id = e.get("id");
    if (id && id->isArray()) {
      for (auto& i : id->a) {
        if (!i.isString()) throw std::runtime_error("BioEmu2: " + where + " chain id must be a string");
        ids.push_back(i.s);
      }
    } else if (id) {
      if (!id->isString()) throw std::runtime_error("BioEmu2: " + where + " chain id must be a string");
      ids.push_back(id->s);
    }
    if (ids.empty()) throw std::runtime_error("BioEmu2: " + where + " (" + kind + ") has no id");
    for (auto& cid : ids) {
      // (every table here is keyed by the id, so two chains sharing one took each other's records)
      if (cid.empty() || !named.insert(cid).second)
        throw std::runtime_error("BioEmu2: chain id \"" + cid + "\" names two chains, or none");
      Chain c;
      c.id = cid;
      c.kind = kind;
      if (kind == "protein" || kind == "rna" || kind == "dna") {
        if (const Json* cyc = e.get("cyclic"); !Json::absent(cyc)) {
          if (cyc->kind != Json::Bool) throw std::runtime_error("BioEmu2: cyclic must be boolean");
          c.cyclic = cyc->b;
        }
        if (!Json::absent(e.get("proteinContext")))
          throw std::runtime_error("BioEmu2: proteinContext is not supported");
        c.sequence = text(e.get("sequence"), "sequence");
        if (c.sequence.empty())
          throw std::runtime_error("BioEmu2: " + where + " (" + kind + ") has no sequence");
        if (kind == "protein") {
          // (same shape as the constraints check above: "templates" written as an object failed isArray() and
          //  was dropped, where a one-element list is refused by the very next line)
          if (const Json* tmpls = e.get("templates"); !Json::absent(tmpls) && (!tmpls->isArray() || !tmpls->a.empty()))
            throw std::runtime_error("BioEmu2: chain " + cid + " has templates, but BioEmu2 has no template stack");
          if (!a3mGiven && !text(e.get("unpairedMsaPath"), "unpairedMsaPath").empty())
            throw std::runtime_error("BioEmu2: unpairedMsaPath is not read - inline the alignment instead, or give it with --a3m");
          proteins.insert(c.sequence); pairedPath |= !text(e.get("pairedMsaPath"), "pairedMsaPath").empty();
          if (const Json* u = e.get("unpairedMsa"); !Json::absent(u)) {
            if (!u->isString()) throw std::runtime_error("BioEmu2: unpairedMsa must be a string");
            c.hasUnpaired = true; c.unpairedMsa = u->s;
          }
          if (const Json* p = e.get("pairedMsa"); !Json::absent(p)) {
            if (!p->isString()) throw std::runtime_error("BioEmu2: pairedMsa must be a string");
            c.hasPaired = true; c.pairedMsa = p->s;
          }
        }
        if (const Json* mods = e.get("modifications"); !Json::absent(mods)) {
          if (!mods->isArray())
            throw std::runtime_error("BioEmu2: modifications of chain " + cid + " must be an array");
          const std::string field = kind == "protein" ? "ptmPosition" : "basePosition";
          const std::string type = kind == "protein" ? "ptmType" : "modificationType";
          std::set<int> positions;
          for (const auto& m : mods->a) {
            const Json* at = m.get(field);
            if (at == nullptr || !at->isNumber() || !jsIsInteger(at->n) || at->n < 1 || at->n > (double)c.sequence.size())
              throw std::runtime_error("BioEmu2: a modification of chain " + cid + " needs a " + field + ", a number from 1 to " + std::to_string(c.sequence.size()));
            if (!positions.insert((int)at->n).second)
              throw std::runtime_error("BioEmu2: two modifications on residue "
                                       + std::to_string((int)at->n) + " of chain " + cid);
            const Json* code = m.get(type);
            if (!code || !code->isString() || trimWs(code->s).empty())
              throw std::runtime_error("BioEmu2: a modification of chain " + cid + " needs a nonempty " + type);
            // (SEP on a threonine folded, exit 0, with the phosphoserine built. A job's is refused in
            //  modificationProblem, job.h, whose words these are, as AlphaFold 3 and ESMFold2 give them)
            if (const auto problem = modificationProblem({code->s, at->n}, c.sequence, userCodes, kind))
              throw std::runtime_error(*problem);
            c.modifications.push_back({code->s, (int)at->n});
          }
        }
      } else if (kind == "ligand") {
        if (const Json* codes = e.get("ccdCodes"); !Json::absent(codes)) {
          if (!codes->isArray())
            throw std::runtime_error("BioEmu2: ccdCodes of chain " + cid + " must be an array");
          for (const auto& k : codes->a) {
            if (!k.isString() || trimWs(k.s).empty())
              throw std::runtime_error("BioEmu2: chain " + cid + " needs a nonempty string for each CCD code");
            c.ccdCodes.push_back(k.s);
          }
        }
        if (const Json* smiles = e.get("smiles"); !Json::absent(smiles)) {
          if (!smiles->isString() || trimWs(smiles->s).empty())
            throw std::runtime_error("BioEmu2: smiles of chain " + cid + " must be a nonempty string");
          c.hasSmiles = true;
          c.smiles = smiles->s;
        }
        if (c.hasSmiles ? !c.ccdCodes.empty() : c.ccdCodes.empty())
          throw std::runtime_error("BioEmu2: " + where + " (ligand) is its ccdCodes or its smiles, one of them");
      } else {
        throw std::runtime_error("BioEmu2: a " + kind + " entry is not an input it takes");
      }
      // Only protein chains consume alignments. Treat empty fields as absent
      // and report any supplied alignment that would otherwise be discarded.
      if (kind != "protein")
        for (const char* field : {"unpairedMsa", "pairedMsa", "unpairedMsaPath", "pairedMsaPath"})
          if (!text(e.get(field), field).empty())
            throw std::runtime_error("BioEmu2 has no encoder for supplied " + upper(kind) + " MSA");
      job.chains.push_back(std::move(c));
    }
  }
  // cyclicChains (job.h's rule): polymer chains by id
  if (!Json::absent(cyclicChains))
    for (auto& v : cyclicChains->a) {
      if (!v.isString()) throw std::runtime_error("BioEmu2: cyclicChains must be a string");
      Chain* found = nullptr;
      for (auto& c : job.chains) if (c.id == v.s) found = &c;
      if (found == nullptr) throw std::runtime_error("BioEmu2: cyclicChains names no chain of this job (" + v.s + ")");
      if (found->kind != "protein" && found->kind != "rna" && found->kind != "dna")
        throw std::runtime_error("BioEmu2: cyclicChains: chain " + v.s + " is a ligand; only a protein, RNA or DNA chain can be cyclic");
      found->cyclic = true;
    }
  if (pairedPath && !pairedA3mGiven && proteins.size() > 1)     // (only a heteromer has paired rows)
    throw std::runtime_error("BioEmu2: pairedMsaPath is not read - inline the alignments instead, or give them with --a3m and --paired-a3m");
  const Json* bonds = json.get("bondedAtomPairs");
  // A structural prepare-input job lists the backbone's own links too: dropped here as a sequence input never has
  // them (implicitBackboneLink, job.h - ESMFold2's rule), or every one becomes a token bond and the fold moves
  const Json* topology = json.get("_bondsAreTopology");
  if (topology && topology->kind != Json::Bool) throw std::runtime_error("_bondsAreTopology must be boolean");
  const bool isTopology = topology && topology->b;
  const Json *orders = json.get("bondedAtomOrders"), *types = json.get("bondedAtomTypes");
  auto chainNamed = [&](const std::string& id) -> const Chain* {
    for (auto& c : job.chains) if (c.id == id) return &c;
    return nullptr;
  };
  auto letter = [](const Chain* c, int r) { return c && r >= 1 && r <= (int)c->sequence.size() ? c->sequence[r - 1] : '\0'; };
  auto modified = [](const Chain* c, int r) {
    for (auto& m : c->modifications) if (m.position == r) return true;
    return false;
  };
  if (!Json::absent(bonds)) {
    if (!bonds->isArray()) throw std::runtime_error("bondedAtomPairs must be a list");
    for (size_t i = 0; i < bonds->a.size(); ++i) {
      const std::string where = "bondedAtomPairs[" + std::to_string(i) + "]";
      if (!bonds->a[i].isArray() || bonds->a[i].a.size() != 2)
        throw std::runtime_error(where + ": a bond is two atoms");
      auto end = [&](const Json& p, const char* which) {
        if (!p.isArray() || p.a.size() != 3 || !p.a[0].isString() || !p.a[2].isString())
          throw std::runtime_error(where + " " + which + ": an atom is [chain, residue, atom]");
        const Json& r = p.a[1];
        if (!r.isNumber() || !jsIsInteger(r.n) || r.n < 1 || r.n > INT32_MAX)
          throw std::runtime_error(where + " " + which + ": residue " + jsString(&r) + " is not a position");
        return AtomRef{p.a[0].s, (int)r.n, p.a[2].s};
      };
      const AtomRef a = end(bonds->a[i].a[0], "from"), b = end(bonds->a[i].a[1], "to");
      // (a bond from a residue to itself set tokenBonds[t*T+t], a token bonded to itself, and the fold went on.
      //  The crosslink reader above refuses the same thing in its own words, as job.h does for every other family)
      if (a.chain == b.chain && a.residue == b.residue)
        throw std::runtime_error(where + ": A bond joins two different residues");
      // (a ligand chain has as many residues as components - AlphaFold 3's "Invalid residue ID(s) in bond", the
      // sentence job.h's jobFromJson gives every other family)
      for (const auto& [e, which] : {std::pair<const AtomRef*, const char*>{&a, "from"}, {&b, "to"}}) {
        const Chain* c = chainNamed(e->chain);
        if (c == nullptr || c->kind != "ligand") continue;
        const int residues = c->hasSmiles ? 1 : (int)c->ccdCodes.size();
        if (e->residue < 1 || e->residue > residues)
          throw std::runtime_error(where + " " + which + ": Invalid residue ID(s) in bond - ligand "
                                   + e->chain + " has " + std::to_string(residues) + " residue" + (residues == 1 ? "" : "s")
                                   + ", not " + std::to_string(e->residue));
      }
      std::string order = Json::absent(orders) ? std::string() : orders->a.at(i).s;
      for (auto& ch : order) ch = (char)std::tolower((unsigned char)ch);
      const bool single = order == "sing" &&
                          (Json::absent(types) || types->a.at(i).s == "covale");
      const Chain* c = chainNamed(a.chain);
      if (isTopology && single && a.chain == b.chain && letter(c, a.residue) && letter(c, b.residue) &&
          implicitBackboneLink(c->kind, letter(c, a.residue), letter(c, b.residue), modified(c, a.residue),
                               modified(c, b.residue), a.residue, a.atom, b.residue, b.atom)) continue;
      (!Json::absent(types) && types->a.at(i).s == "metalc" ? job.coordination : job.bonds).push_back({a, b});
    }
  }
  if (const Json* u = json.get("userCCD"); u && u->isString()) job.userCcd = parseUserCcdBlocks(u->s);
  crosslinkChains(json.get("crosslinks"), job);
  return job;
}

struct Features {
  int tokens = 0, atoms = 0, atomsPadded = 0, msaRows = 0;
  std::map<std::string, std::vector<int>> ints;     // the JavaScript's Int32Arrays
  std::map<std::string, std::vector<float>> floats; // ...and its Float32Arrays
  double dt = 0;
  int isDynamicsConditioned = 0;
  std::vector<std::tuple<std::string, int, std::string>> atomKeys;
  // the topology (featuriseBioemu2's `topology`)
  std::vector<std::string> names, labels;
  std::vector<int> element, residueIdx, molType, residueType, tokenIdxAtAtom, atomAsym;
  std::vector<std::pair<int, int>> bondIndex;
  std::map<int, std::string> ligandCcd;
};

namespace detail {
// Join before either encoding or splitting a merged alignment into chains. Keep
// the historical one-row-per-line interpretation for input without headers.
template <typename Emit>
inline void forEachA3mRecordViewOwned(const std::string& a3m, Emit emit) {
  const char* data = a3m.data();
  const size_t total = a3m.size();
  bool haveHeader = false;
  std::string_view headerView;
  std::string rowBuf;
  std::string_view rowView;
  bool rowInBuf = false;
  auto flush = [&]() {
    if (!haveHeader) return;
    emit(headerView, rowInBuf ? std::string_view(rowBuf) : rowView, rowInBuf);
    haveHeader = false;
    rowInBuf = false;
    rowView = {};
    rowBuf.clear();
  };
  for (size_t at = 0; at <= total;) {
    const void* nl = at < total ? std::memchr(data + at, '\n', total - at) : nullptr;
    const size_t end = nl ? (size_t)((const char*)nl - data) : total;
    size_t a = at, b = end;
    if (b > a && data[b - 1] == '\r') --b;
    while (a < b && (unsigned char)data[a] <= ' ' && std::isspace((unsigned char)data[a])) ++a;
    while (b > a && (unsigned char)data[b - 1] <= ' ' && std::isspace((unsigned char)data[b - 1])) --b;
    at = end + 1;
    if (a == b || data[a] == '#') continue;
    const std::string_view line(data + a, b - a);
    if (line[0] == '>') {
      flush();
      haveHeader = true;
      headerView = line;
    } else if (!haveHeader) {
      emit(std::string_view(">row", 4), line, false);
    } else if (!rowInBuf && rowView.empty()) {
      rowView = line;
    } else {
      if (!rowInBuf) {
        rowBuf.assign(rowView.data(), rowView.size());
        rowInBuf = true;
      }
      rowBuf.append(line.data(), line.size());
    }
  }
  flush();
}
template <typename Emit>
inline void forEachA3mRecordView(const std::string& a3m, Emit emit) {
  forEachA3mRecordViewOwned(a3m, [&](std::string_view h, std::string_view r, bool) { emit(h, r); });
}
template <typename Emit>
inline void forEachA3mRecord(const std::string& a3m, Emit emit) {
  std::string header, row;
  forEachA3mRecordView(a3m, [&](std::string_view h, std::string_view r) {
    header.assign(h.data(), h.size());
    row.assign(r.data(), r.size());
    emit(header, row);
  });
}
inline bool a3mInsertion(char c) { return c >= 'a' && c <= 'z'; }
inline void checkRowWidth(const Chain& chain, size_t row, size_t width) {
  if (width != chain.sequence.size())
    throw std::runtime_error("BioEmu2: MSA of chain " + chain.id + " row " + std::to_string(row)
                             + " has aligned length " + std::to_string(width) + ", expected "
                             + std::to_string(chain.sequence.size()));
}
#if LF_BIOEMU2_AVX2
__attribute__((target("avx2")))
inline size_t countInsertionsAvx2(const char* p, size_t n) noexcept {
  const __m256i vOff = _mm256_set1_epi8((char)('a' + 128));
  const __m256i vLim = _mm256_set1_epi8((char)(26 - 128));
  const __m256i vDot = _mm256_set1_epi8('.');
  const __m256i vZero = _mm256_setzero_si256();
  size_t i = 0, total = 0;
  while (i + 32 <= n) {
    __m256i acc = vZero;
    const size_t lim = std::min(n - (n - i) % 32, i + 255 * 32);
    for (; i < lim; i += 32) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
      const __m256i m = _mm256_or_si256(_mm256_cmpgt_epi8(vLim, _mm256_sub_epi8(v, vOff)),
                                        _mm256_cmpeq_epi8(v, vDot));
      acc = _mm256_sub_epi8(acc, m);
    }
    const __m256i s = _mm256_sad_epu8(acc, vZero);
    alignas(32) uint64_t q[4];
    _mm256_store_si256((__m256i*)q, s);
    total += (size_t)(q[0] + q[1] + q[2] + q[3]);
  }
  for (; i < n; ++i) total += (size_t)(a3mInsertion(p[i]) || p[i] == '.');
  return total;
}

__attribute__((target("avx2")))
inline bool hasNonGapAvx2(const char* p, size_t n) noexcept {
  const __m256i vGap = _mm256_set1_epi8('-');
  const __m256i vDot = _mm256_set1_epi8('.');
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
    const __m256i skip = _mm256_or_si256(_mm256_cmpeq_epi8(v, vGap), _mm256_cmpeq_epi8(v, vDot));
    if (_mm256_movemask_epi8(skip) != -1) return true;
  }
  for (; i < n; ++i) if (p[i] != '-' && p[i] != '.') return true;
  return false;
}

__attribute__((target("avx2")))
inline void widenI8ToI32Avx2(const int8_t* src, int* dst, int n) noexcept {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i s8 = _mm_loadl_epi64((const __m128i*)(src + i));
    _mm256_storeu_si256((__m256i*)(dst + i), _mm256_cvtepi8_epi32(s8));
  }
  for (; i < n; ++i) dst[i] = (int)src[i];
}

__attribute__((target("avx2")))
inline void encodeA3mRowAvx2(const char* p, size_t n, int8_t* dst, int width,
                             std::vector<std::pair<int, int>>& dels, int& outCol,
                             const std::array<int8_t, 256>& lut, int* deferredBadChar) {
  // Alphabetical protCode table indexed by (c - 64): [0..15] and [16..31], 0 = invalid or insertion.
  const __m256i lutLo = _mm256_setr_epi8(
      0, 2, 22, 6, 5, 8, 15, 9, 10, 11, 22, 13, 12, 14, 4, 22,
      0, 2, 22, 6, 5, 8, 15, 9, 10, 11, 22, 13, 12, 14, 4, 22);
  const __m256i lutHi = _mm256_setr_epi8(
      16, 7, 3, 17, 18, 22, 21, 19, 22, 20, 22, 0, 0, 0, 0, 0,
      16, 7, 3, 17, 18, 22, 21, 19, 22, 20, 22, 0, 0, 0, 0, 0);
  const __m256i v64 = _mm256_set1_epi8(64);
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i vAzOff = _mm256_set1_epi8((char)('A' + 128));
  const __m256i vAzLim = _mm256_set1_epi8((char)(26 - 128));
  const __m256i vInsOff = _mm256_set1_epi8((char)('a' + 128));
  const __m256i vGap = _mm256_set1_epi8('-');
  const __m256i vOne = _mm256_set1_epi8(1);
  const __m256i vZero = _mm256_setzero_si256();
  size_t i = 0;
  int col = 0, count = 0;
  // Clean-row fast path (no insertions expected when n == width): 4-op streaming decode.
  if (n == (size_t)width) {
    while (i + 32 <= n) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
      const __m256i u = _mm256_sub_epi8(v, v64);
      const __m256i idx = _mm256_and_si256(u, v15);
      const __m256i lo = _mm256_shuffle_epi8(lutLo, idx);
      const __m256i hi = _mm256_shuffle_epi8(lutHi, idx);
      const __m256i inAz = _mm256_cmpgt_epi8(vAzLim, _mm256_sub_epi8(v, vAzOff));
      const __m256i isHi = _mm256_cmpgt_epi8(u, v15);
      __m256i code = _mm256_and_si256(_mm256_blendv_epi8(lo, hi, isHi), inAz);
      code = _mm256_blendv_epi8(code, vOne, _mm256_cmpeq_epi8(v, vGap));
      if (__builtin_expect(_mm256_movemask_epi8(_mm256_cmpeq_epi8(code, vZero)) != 0, 0)) break;
      _mm256_storeu_si256((__m256i*)(dst + col), code);
      i += 32;
      col += 32;
    }
  }
  std::pair<int, int> rowDels[256];
  std::pair<int, int>* dPtr = rowDels;
  std::pair<int, int>* const dFlush = rowDels + 232;
  auto flushDels = [&]() {
    if (dPtr != rowDels) {
      dels.insert(dels.end(), rowDels, dPtr);
      dPtr = rowDels;
    }
  };
  // Branchless COMPACT8_LUT 32B path for rows with insertions (zero reloads, L1-local stack del buffer).
  while (i + 32 <= n && col + 32 <= width) {
    if (__builtin_expect(dPtr >= dFlush, 0)) flushDels();
    const __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
    const __m256i u = _mm256_sub_epi8(v, v64);
    const __m256i idx = _mm256_and_si256(u, v15);
    const __m256i lo = _mm256_shuffle_epi8(lutLo, idx);
    const __m256i hi = _mm256_shuffle_epi8(lutHi, idx);
    const __m256i inAz = _mm256_cmpgt_epi8(vAzLim, _mm256_sub_epi8(v, vAzOff));
    const __m256i isHi = _mm256_cmpgt_epi8(u, v15);
    __m256i code = _mm256_and_si256(_mm256_blendv_epi8(lo, hi, isHi), inAz);
    code = _mm256_blendv_epi8(code, vOne, _mm256_cmpeq_epi8(v, vGap));
    const uint32_t zMask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(code, vZero));
    const uint32_t insMask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(vAzLim, _mm256_sub_epi8(v, vInsOff)));
    if (__builtin_expect((zMask & ~insMask) != 0u, 0)) break;
    const __m128i cLo = _mm256_castsi256_si128(code);
    const __m128i cHi = _mm256_extracti128_si256(code, 1);
    const uint8_t vm0 = (uint8_t)~insMask;
    const uint8_t vm1 = (uint8_t)~(insMask >> 8);
    const uint8_t vm2 = (uint8_t)~(insMask >> 16);
    const uint8_t vm3 = (uint8_t)~(insMask >> 24);
    int out = col;
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(cLo, _mm_cvtsi64_si128((int64_t)lf::detail::COMPACT8_LUT[vm0])));
    out += lf::detail::POPCNT8_LUT[vm0];
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(_mm_srli_si128(cLo, 8), _mm_cvtsi64_si128((int64_t)lf::detail::COMPACT8_LUT[vm1])));
    out += lf::detail::POPCNT8_LUT[vm1];
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(cHi, _mm_cvtsi64_si128((int64_t)lf::detail::COMPACT8_LUT[vm2])));
    out += lf::detail::POPCNT8_LUT[vm2];
    _mm_storel_epi64((__m128i*)(dst + out), _mm_shuffle_epi8(_mm_srli_si128(cHi, 8), _mm_cvtsi64_si128((int64_t)lf::detail::COMPACT8_LUT[vm3])));
    out += lf::detail::POPCNT8_LUT[vm3];
    if ((insMask | (uint32_t)count) != 0u) {
      if (insMask == 0xFFFFFFFFu) {
        count += 32;
      } else {
        uint32_t x = insMask;
        if (count != 0 && (x & 1u) == 0u) { *dPtr++ = {col, count}; count = 0; }
        uint32_t rem = 32;
        int cpos = col;
        while (x != 0u) {
          const uint32_t z = (uint32_t)__builtin_ctz(x);
          cpos += (int)z; rem -= z; x >>= z;
          const uint32_t nx = ~x;
          const uint32_t o = nx == 0u ? 32u : (uint32_t)__builtin_ctz(nx);
          const uint32_t take = o < rem ? o : rem;
          count += (int)take; rem -= take; x = take >= 32u ? 0u : (x >> take);
          if (rem > 0u) { *dPtr++ = {cpos, count}; count = 0; }
        }
      }
    }
    col = out;
    i += 32;
  }
  flushDels();
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if (a3mInsertion((char)c)) { ++count; continue; }
    if (c == '.') continue;
    if (count) { dels.emplace_back(col, count); count = 0; }
    const int8_t code = lut[c];
    if (code < 0) {
      if (deferredBadChar) { if (*deferredBadChar < 0) *deferredBadChar = c; }
      else throw std::runtime_error(std::string("BioEmu2: ") + (char)c + " is not an MSA residue");
    }
    if (col < width) dst[col] = code;
    ++col;
  }
  outCol = col;
}
#elif LF_BIOEMU2_NEON
inline size_t countInsertionsNeon(const char* p, size_t n) noexcept {
  const uint8x16_t vA = vdupq_n_u8((uint8_t)'a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vDot = vdupq_n_u8((uint8_t)'.');
  size_t i = 0, total = 0;
  while (i + 16 <= n) {
    uint8x16_t acc = vdupq_n_u8(0);
    const size_t lim = std::min(n - (n - i) % 16, i + 255 * 16);
    for (; i < lim; i += 16) {
      const uint8x16_t v = vld1q_u8((const uint8_t*)(p + i));
      const uint8x16_t m = vorrq_u8(vcltq_u8(vsubq_u8(v, vA), v26), vceqq_u8(v, vDot));
      acc = vsubq_u8(acc, m);
    }
    total += (size_t)vaddlvq_u8(acc);
  }
  for (; i < n; ++i) total += (size_t)(a3mInsertion(p[i]) || p[i] == '.');
  return total;
}

inline bool hasNonGapNeon(const char* p, size_t n) noexcept {
  const uint8x16_t vGap = vdupq_n_u8((uint8_t)'-');
  const uint8x16_t vDot = vdupq_n_u8((uint8_t)'.');
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint8x16_t v = vld1q_u8((const uint8_t*)(p + i));
    const uint8x16_t skip = vorrq_u8(vceqq_u8(v, vGap), vceqq_u8(v, vDot));
    if (vmaxvq_u8(vmvnq_u8(skip)) != 0) return true;
  }
  for (; i < n; ++i) if (p[i] != '-' && p[i] != '.') return true;
  return false;
}

inline void widenI8ToI32Neon(const int8_t* src, int* dst, int n) noexcept {
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const int8x8_t s8 = vld1_s8(src + i);
    const int16x8_t s16 = vmovl_s8(s8);
    vst1q_s32(dst + i, vmovl_s16(vget_low_s16(s16)));
    vst1q_s32(dst + i + 4, vmovl_high_s16(s16));
  }
  for (; i < n; ++i) dst[i] = (int)src[i];
}

inline void encodeA3mRowNeon(const char* p, size_t n, int8_t* dst, int width,
                             std::vector<std::pair<int, int>>& dels, int& outCol,
                             const std::array<int8_t, 256>& lut, int* deferredBadChar) {
  static constexpr uint8_t kAzTbl[32] = {
      0, 2, 22, 6, 5, 8, 15, 9, 10, 11, 22, 13, 12, 14, 4, 22,
      16, 7, 3, 17, 18, 22, 21, 19, 22, 20, 22, 0, 0, 0, 0, 0};
  static constexpr uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16x2_t tbl = {vld1q_u8(kAzTbl), vld1q_u8(kAzTbl + 16)};
  const uint8x16_t vBits = vld1q_u8(kBits);
  const uint8x16_t v64 = vdupq_n_u8(64);
  const uint8x16_t vA = vdupq_n_u8((uint8_t)'a');
  const uint8x16_t v26 = vdupq_n_u8(26);
  const uint8x16_t vGap = vdupq_n_u8((uint8_t)'-');
  const uint8x16_t vOne = vdupq_n_u8(1);
  const uint8x16_t vZero = vdupq_n_u8(0);
  size_t i = 0;
  int col = 0, count = 0;
  // Clean-row fast path (no insertions expected when n == width): 4-op streaming decode.
  if (n == (size_t)width) {
    while (i + 16 <= n) {
      const uint8x16_t v = vld1q_u8((const uint8_t*)(p + i));
      const uint8x16_t u = vsubq_u8(v, v64);
      uint8x16_t code = vqtbl2q_u8(tbl, u);
      code = vbslq_u8(vceqq_u8(v, vGap), vOne, code);
      if (__builtin_expect(vminvq_u8(code) == 0, 0)) break;
      vst1q_u8((uint8_t*)(dst + col), code);
      i += 16;
      col += 16;
    }
  }
  std::pair<int, int> rowDels[256];
  std::pair<int, int>* dPtr = rowDels;
  std::pair<int, int>* const dFlush = rowDels + 240;
  auto flushDels = [&]() {
    if (dPtr != rowDels) {
      dels.insert(dels.end(), rowDels, dPtr);
      dPtr = rowDels;
    }
  };
  // Branchless COMPACT8_LUT 16B path for rows with insertions (zero reloads, L1-local stack del buffer).
  while (i + 16 <= n && col + 16 <= width) {
    if (__builtin_expect(dPtr >= dFlush, 0)) flushDels();
    const uint8x16_t v = vld1q_u8((const uint8_t*)(p + i));
    const uint8x16_t u = vsubq_u8(v, v64);
    uint8x16_t code = vqtbl2q_u8(tbl, u);
    code = vbslq_u8(vceqq_u8(v, vGap), vOne, code);
    const uint8x16_t isZ = vceqq_u8(code, vZero);
    const uint8x16_t isIns = vcltq_u8(vsubq_u8(v, vA), v26);
    if (__builtin_expect(vmaxvq_u8(vbicq_u8(isZ, isIns)) != 0, 0)) break;
    const uint8x16_t mb = vandq_u8(isIns, vBits);
    const uint8_t ins0 = vaddv_u8(vget_low_u8(mb));
    const uint8_t ins1 = vaddv_u8(vget_high_u8(mb));
    const uint32_t ins16 = (uint32_t)ins0 | ((uint32_t)ins1 << 8);
    const uint8_t vm0 = (uint8_t)~ins0, vm1 = (uint8_t)~ins1;
    vst1_u8((uint8_t*)(dst + col),
            vtbl1_u8(vget_low_u8(code), vreinterpret_u8_u64(vdup_n_u64(lf::detail::COMPACT8_LUT[vm0]))));
    const int n0 = lf::detail::POPCNT8_LUT[vm0];
    vst1_u8((uint8_t*)(dst + col + n0),
            vtbl1_u8(vget_high_u8(code), vreinterpret_u8_u64(vdup_n_u64(lf::detail::COMPACT8_LUT[vm1]))));
    const int n1 = lf::detail::POPCNT8_LUT[vm1];
    if ((ins16 | (uint32_t)count) != 0u) {
      uint32_t x = ins16;
      if (count != 0 && (x & 1u) == 0u) { *dPtr++ = {col, count}; count = 0; }
      uint32_t rem = 16;
      int cpos = col;
      while (x != 0u) {
        const uint32_t z = (uint32_t)__builtin_ctz(x);
        cpos += (int)z; rem -= z; x >>= z;
        const uint32_t o = (uint32_t)__builtin_ctz(~x);
        const uint32_t take = o < rem ? o : rem;
        count += (int)take; rem -= take; x >>= take;
        if (rem > 0u) { *dPtr++ = {cpos, count}; count = 0; }
      }
    }
    col += n0 + n1;
    i += 16;
  }
  flushDels();
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    if (a3mInsertion((char)c)) { ++count; continue; }
    if (c == '.') continue;
    if (count) { dels.emplace_back(col, count); count = 0; }
    const int8_t code = lut[c];
    if (code < 0) {
      if (deferredBadChar) { if (*deferredBadChar < 0) *deferredBadChar = c; }
      else throw std::runtime_error(std::string("BioEmu2: ") + (char)c + " is not an MSA residue");
    }
    if (col < width) dst[col] = code;
    ++col;
  }
  outCol = col;
}
#endif

inline size_t alignedWidth(std::string_view row, bool useAvx2 = false) {
#if LF_BIOEMU2_AVX2
  if (useAvx2 && row.size() >= 32) return row.size() - countInsertionsAvx2(row.data(), row.size());
#elif LF_BIOEMU2_NEON
  (void)useAvx2;
  if (row.size() >= 16) return row.size() - countInsertionsNeon(row.data(), row.size());
#else
  (void)useAvx2;
#endif
  size_t w = row.size();
  for (char c : row) if (a3mInsertion(c) || c == '.') --w;
  return w;
}
inline bool eqUpperNoGaps(std::string_view raw, std::string_view target) {
  size_t j = 0;
  for (unsigned char c : raw) {
    if (c == '-' || c == '.') continue;
    if (j >= target.size() || (char)std::toupper(c) != target[j]) return false;
    ++j;
  }
  return j == target.size();
}
inline bool eqUpperQuery(std::string_view raw, std::string_view target) {
  size_t j = 0;
  for (unsigned char c : raw) {
    if (a3mInsertion((char)c) || c == '-' || c == '.') continue;
    if (j >= target.size() || (char)std::toupper(c) != target[j]) return false;
    ++j;
  }
  return j == target.size();
}
inline bool hasNonGap(std::string_view row, bool useAvx2 = false) {
#if LF_BIOEMU2_AVX2
  if (useAvx2 && row.size() >= 32) return hasNonGapAvx2(row.data(), row.size());
#elif LF_BIOEMU2_NEON
  (void)useAvx2;
  if (row.size() >= 16) return hasNonGapNeon(row.data(), row.size());
#else
  (void)useAvx2;
#endif
  for (char c : row) if (c != '-' && c != '.') return true;
  return false;
}
inline std::vector<std::string> a3mRows(const std::string& a3m, const Chain* chain = nullptr) {
  std::vector<std::string> out;
  forEachA3mRecordView(a3m, [&](std::string_view, std::string_view row) {
    // Check input row numbers before pairing and depth limits drop or reorder rows.
    if (chain) checkRowWidth(*chain, out.size() + 1, alignedWidth(row));
    out.emplace_back(row.data(), row.size());
  });
  return out;
}
inline std::string queryOf(const std::string& row) {
  std::string out;
  for (char c : row) if (!a3mInsertion(c) && c != '-' && c != '.') out += c;
  return upper(out);
}
inline std::string noGaps(std::string s) {
  s.erase(std::remove_if(s.begin(), s.end(), [](char c) { return c == '-' || c == '.'; }), s.end());
  return s;
}
struct Row { std::vector<int> res; std::map<int, int> dels; };
inline std::vector<Row> encodeRows(const std::vector<std::string>& rows, const Chain& chain) {
  const auto& lut = protCodeLut();
  std::vector<Row> out;
  out.reserve(rows.size());
  for (auto& row : rows) {
    Row r;
    r.res.reserve(chain.sequence.size());
    int count = 0;
    for (unsigned char c : row) {
      if (a3mInsertion((char)c)) { count += 1; continue; }
      if (c == '.') continue;
      if (count) { r.dels[(int)r.res.size()] = count; count = 0; }
      int code = lut[c];
      if (code < 0) throw std::runtime_error(std::string("BioEmu2: ") + (char)c + " is not an MSA residue");
      r.res.push_back(code);
    }
    checkRowWidth(chain, out.size() + 1, r.res.size());
    out.push_back(std::move(r));
  }
  return out;
}
// Compact row-major MSA storage with CSR sparse deletion lists (zero per-row heap trees).
struct PackedMsa {
  int width = 0;
  int rows = 0;
  std::vector<int8_t> res;                    // rows * width
  std::vector<int> delOff;                    // rows + 1
  std::vector<std::pair<int, int>> dels;      // (col, count) sorted by col per row
  void reserve(int estRows, int w) {
    width = w;
    res.reserve((size_t)estRows * (size_t)w);
    delOff.reserve((size_t)estRows + 1);
    delOff.push_back(0);
    dels.reserve((size_t)estRows * 16);
  }
  void appendEncoded(std::string_view raw, const Chain& chain, size_t errRow,
                     int* deferredBadChar = nullptr, bool useAvx2 = false) {
    const auto& lut = protCodeLut();
    const size_t base = res.size();
    res.resize(base + (size_t)width);
    int8_t* dst = res.data() + base;
    int col = 0;
#if LF_BIOEMU2_AVX2
    if (useAvx2 && raw.size() >= 32 && width >= 32) {
      encodeA3mRowAvx2(raw.data(), raw.size(), dst, width, dels, col, lut, deferredBadChar);
    } else
#elif LF_BIOEMU2_NEON
    (void)useAvx2;
    if (raw.size() >= 16 && width >= 16) {
      encodeA3mRowNeon(raw.data(), raw.size(), dst, width, dels, col, lut, deferredBadChar);
    } else
#else
    (void)useAvx2;
#endif
    {
      int count = 0;
      for (unsigned char c : raw) {
        if (a3mInsertion((char)c)) { ++count; continue; }
        if (c == '.') continue;
        if (count) { dels.emplace_back(col, count); count = 0; }
        const int8_t code = lut[c];
        if (code < 0) {
          if (deferredBadChar) {
            if (*deferredBadChar < 0) *deferredBadChar = c;     // (-1: none yet; a NUL is a bad character too)
          } else {
            throw std::runtime_error(std::string("BioEmu2: ") + (char)c + " is not an MSA residue");
          }
        }
        if (col < width) dst[col] = code;
        ++col;
      }
    }
    checkRowWidth(chain, errRow, (size_t)col);
    delOff.push_back((int)dels.size());
    ++rows;
  }
};
inline float deletionTransform(int d) {
  static const float half = (float)(M_PI / 2);
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const float del = (float)i;
      t[i] = (float)((double)half * (double)(float)jsmath::atan((double)(float)((double)del / 3)));
    }
    return t;
  }();
  if ((unsigned)d < 256u) return lut[d];
  const float del = (float)d;
  return (float)((double)half * (double)(float)jsmath::atan((double)(float)((double)del / 3)));
}
struct ChainInfo { Chain chain; std::string kind; std::string payload; std::vector<std::string> codes; std::vector<Residue> residues; int from, to; };
struct ChainView {
  const Chain* chain = nullptr;
  std::string_view kind;
  std::string_view payload;
  const std::vector<std::string>* codes = nullptr;
  std::vector<int> restypes;
  int from = 0, to = 0;
};
inline std::vector<ChainView> viewsFromChainInfo(const std::vector<ChainInfo>& info) {
  std::vector<ChainView> views;
  views.reserve(info.size());
  for (const auto& c : info) {
    ChainView v;
    v.chain = &c.chain;
    v.kind = c.kind;
    v.payload = c.payload;
    v.codes = &c.codes;
    v.restypes.reserve(c.residues.size());
    for (const auto& r : c.residues) v.restypes.push_back(r.restype);
    v.from = c.from;
    v.to = c.to;
    views.push_back(std::move(v));
  }
  return views;
}

inline void msaFeaturesImpl(Features& F, const std::vector<ChainView>& info, int T, int maxSeqs = MAX_SEQS) {
  if (maxSeqs < 1) throw std::runtime_error("maxSeqs must be >= 1");
#if LF_BIOEMU2_AVX2
  const bool useAvx2 = lf::detail::hasAvx2();
#else
  const bool useAvx2 = false;
#endif
  const int nChains = (int)info.size();
  std::vector<int> protein;
  std::vector<uint8_t> isProt((size_t)nChains, 0);
  for (int i = 0; i < nChains; ++i) if (info[i].kind == "protein") { protein.push_back(i); isProt[i] = 1; }
  std::vector<std::string> seqs((size_t)nChains);
  for (int i : protein) seqs[i] = info[i].payload;
  auto isProtein = [&](int c) { return isProt[c] != 0; };
  std::set<std::string> distinct;
  for (int i : protein) distinct.insert(seqs[i]);
  bool heteromeric = distinct.size() > 1;
  std::vector<PackedMsa> msas((size_t)nChains);
  std::vector<uint8_t> hasMsa((size_t)nChains, 0);
  std::vector<int> pairing;      // S * nChains (row-major)
  std::vector<uint8_t> isPaired; // S * nChains (row-major)
  int S = 0;
  auto pushRow = [&](const int* pRow, const uint8_t* qRow) {
    pairing.insert(pairing.end(), pRow, pRow + nChains);
    isPaired.insert(isPaired.end(), qRow, qRow + nChains);
    ++S;
  };
  auto checkUnpairedQuery = [&](const Chain& chain, std::string_view qRow, const std::string& seq) {
    if (!eqUpperQuery(qRow, upper(seq)))
      throw std::runtime_error("MSA query of chain " + chain.id + " is not its sequence");
  };
  if (heteromeric) {
    // Zero-copy for unwrapped A3M rows (stores string_view into source); only wrapped rows copy into owned slab.
    struct RowSlab {
      struct Entry {
        union { const char* ptr; size_t off; };
        size_t len;
        uint8_t owned;
      };
      std::string ownedData;
      std::vector<Entry> entries;
      size_t size() const { return entries.size(); }
      bool empty() const { return entries.empty(); }
      std::string_view at(size_t k) const {
        const auto& e = entries[k];
        return std::string_view(e.owned ? (ownedData.data() + e.off) : e.ptr, e.len);
      }
      void push(std::string_view sv, bool isOwned) {
        Entry e{};
        e.len = sv.size();
        e.owned = isOwned ? 1 : 0;
        if (isOwned) {
          e.off = ownedData.size();
          ownedData.append(sv.data(), sv.size());
        } else {
          e.ptr = sv.data();
        }
        entries.push_back(e);
      }
      void release() {
        std::string().swap(ownedData);
        std::vector<Entry>().swap(entries);
      }
    };
    std::vector<RowSlab> pairedRows((size_t)nChains), unpaired((size_t)nChains);
    int depth = maxSeqs - 1;
    for (int i : protein) {
      const auto& chain = *info[i].chain;
      const std::string seqUp = upper(seqs[i]);
      if (chain.hasPaired && !chain.pairedMsa.empty()) {
        size_t inputRow = 0;
        auto& kept = pairedRows[i];
        kept.entries.reserve(std::min(MAX_PAIRED_SEQS, 4096));
        forEachA3mRecordViewOwned(chain.pairedMsa, [&](std::string_view, std::string_view row, bool inBuf) {
          ++inputRow;
          // Check input row numbers before pairing and depth limits drop or reorder rows.
          checkRowWidth(chain, inputRow, alignedWidth(row, useAvx2));
          if (inputRow > 1 && inputRow <= (size_t)(MAX_PAIRED_SEQS + 1) && (int)kept.size() < MAX_PAIRED_SEQS && hasNonGap(row, useAvx2))
            kept.push(row, inBuf);
        });
      }
      if (chain.hasUnpaired && !chain.unpairedMsa.empty()) {
        size_t inputRow = 0;
        auto& u = unpaired[i];
        u.entries.reserve(std::min(maxSeqs, 4096));
        forEachA3mRecordViewOwned(chain.unpairedMsa, [&](std::string_view, std::string_view row, bool inBuf) {
          ++inputRow;
          checkRowWidth(chain, inputRow, alignedWidth(row, useAvx2));
          if ((int)u.size() < maxSeqs) u.push(row, inBuf);
        });
      }
      if (unpaired[i].empty()) unpaired[i].push(seqs[i], false);
      if (!eqUpperQuery(unpaired[i].at(0), seqUp))
        throw std::runtime_error("MSA query of chain " + chain.id + " is not its sequence");
      depth = std::min(depth, (int)pairedRows[i].size());
    }
    for (int i : protein) {
      const auto& chain = *info[i].chain;
      const auto& u = unpaired[i];
      const std::string seqUp = upper(seqs[i]);
      const int start = !u.empty() && eqUpperNoGaps(u.at(0), seqUp) ? 1 : 0;
      const int uTake = std::max(0, std::min((int)u.size() - start, maxSeqs - (1 + depth)));
      const int totalRows = 1 + depth + uTake;
      auto& pm = msas[i];
      pm.reserve(totalRows, (int)chain.sequence.size());
      size_t rIdx = 0;
      pm.appendEncoded(seqs[i], chain, ++rIdx, nullptr, useAvx2);
      for (int k = 0; k < depth; ++k) pm.appendEncoded(pairedRows[i].at((size_t)k), chain, ++rIdx, nullptr, useAvx2);
      for (int k = start; k < start + uTake; ++k) pm.appendEncoded(u.at((size_t)k), chain, ++rIdx, nullptr, useAvx2);
      hasMsa[i] = 1;
      // Release per-chain temporary slabs promptly.
      pairedRows[i].release();
      unpaired[i].release();
    }
    int maxUnpaired = INT32_MIN;
    for (int c : protein) maxUnpaired = std::max(maxUnpaired, msas[c].rows - (depth + 1));
    const int estS = std::min(maxSeqs, 1 + depth + std::max(0, maxUnpaired));
    pairing.reserve((size_t)estS * (size_t)nChains);
    isPaired.reserve((size_t)estS * (size_t)nChains);
    std::vector<int> pRow((size_t)nChains);
    std::vector<uint8_t> qRow((size_t)nChains);
    std::fill(pRow.begin(), pRow.end(), 0);
    std::fill(qRow.begin(), qRow.end(), (uint8_t)1);
    pushRow(pRow.data(), qRow.data());
    for (int k = 1; k <= depth; ++k) {
      for (int c = 0; c < nChains; ++c) { pRow[c] = isProtein(c) ? k : -1; qRow[c] = isProtein(c) ? 1 : 0; }
      pushRow(pRow.data(), qRow.data());
    }
    const int offset = depth + 1;
    std::fill(qRow.begin(), qRow.end(), (uint8_t)0);
    for (int k = 0; k < maxUnpaired; ++k) {
      for (int c = 0; c < nChains; ++c) pRow[c] = isProtein(c) && offset + k < msas[c].rows ? offset + k : -1;
      pushRow(pRow.data(), qRow.data());
      if (S >= maxSeqs) break;
    }
  } else {
    for (int i : protein) {
      const auto& chain = *info[i].chain;
      // Only heteromers consume paired hits, but supplied alignments still need valid widths.
      if (chain.hasPaired && !chain.pairedMsa.empty()) {
        size_t inputRow = 0;
        forEachA3mRecordView(chain.pairedMsa, [&](std::string_view, std::string_view row) {
          ++inputRow;
          checkRowWidth(chain, inputRow, alignedWidth(row, useAvx2));
        });
      }
      auto& pm = msas[i];
      pm.reserve(std::min(maxSeqs, 4096), (int)chain.sequence.size());
      if (chain.hasUnpaired && !chain.unpairedMsa.empty()) {
        const std::string seqUp = upper(seqs[i]);
        size_t inputRow = 0;
        bool badQuery = false;
        int badChar = -1;
        forEachA3mRecordView(chain.unpairedMsa, [&](std::string_view, std::string_view row) {
          ++inputRow;
          // Single-pass encode+width check for kept rows (preserves width > query > badChar priority).
          if ((int)pm.rows < maxSeqs && !badQuery) {
            pm.appendEncoded(row, chain, inputRow, &badChar, useAvx2);
            if (inputRow == 1 && !eqUpperQuery(row, seqUp)) badQuery = true;
          } else {
            checkRowWidth(chain, inputRow, alignedWidth(row, useAvx2));
          }
        });
        if (badQuery) throw std::runtime_error("MSA query of chain " + chain.id + " is not its sequence");
        if (badChar >= 0) throw std::runtime_error(std::string("BioEmu2: ") + (char)badChar + " is not an MSA residue");
      }
      if (pm.rows == 0) {
        checkUnpairedQuery(chain, seqs[i], seqs[i]);
        pm.appendEncoded(seqs[i], chain, 1, nullptr, useAvx2);
      }
      hasMsa[i] = 1;
    }
    bool homomeric = distinct.size() == 1 && protein.size() > 1;
    int nSeqs = 1;
    if (!protein.empty()) { nSeqs = INT32_MAX; for (int c : protein) nSeqs = std::min(nSeqs, msas[c].rows); }
    nSeqs = std::min(nSeqs, maxSeqs);
    pairing.reserve((size_t)nSeqs * (size_t)nChains);
    isPaired.reserve((size_t)nSeqs * (size_t)nChains);
    std::vector<int> pRow((size_t)nChains);
    std::vector<uint8_t> qRow((size_t)nChains);
    for (int k = 0; k < nSeqs; ++k) {
      const uint8_t flag = homomeric ? 1 : (k == 0 ? 1 : 0);
      std::fill(qRow.begin(), qRow.end(), flag);
      for (int c = 0; c < nChains; ++c) pRow[c] = isProtein(c) ? k : (k == 0 ? 0 : -1);
      pushRow(pRow.data(), qRow.data());
    }
  }
  for (int c = 0; c < nChains; ++c) {
    const size_t expected = info[c].restypes.size();
    if (hasMsa[c]) {
      if ((size_t)msas[c].width != expected)
        throw std::runtime_error("BioEmu2: MSA row 0 of chain " + info[c].chain->id +
                                 " has length " + std::to_string(msas[c].width) +
                                 ", expected " + std::to_string(expected));
      continue;
    }
    auto& pm = msas[c];
    pm.width = (int)expected;
    pm.rows = 1;
    pm.res.reserve(expected);
    for (int rt : info[c].restypes) pm.res.push_back((int8_t)rt);
    pm.delOff = {0, 0};
    hasMsa[c] = 1;
  }
  std::vector<int> resAtToken(T, 0);
  for (size_t a = 0; a < F.tokenIdxAtAtom.size(); ++a) resAtToken[F.tokenIdxAtAtom[a]] = F.residueIdx[a];
  std::vector<int> local(T);
  std::vector<uint8_t> chainDense((size_t)nChains, 1);
  for (int c = 0; c < nChains; ++c) {
    const int from = info[c].from, to = info[c].to;
    const int r0 = from < to ? resAtToken[from] : 0;
    bool dense = (to - from) == msas[c].width;
    for (int t = from; t < to; ++t) {
      local[t] = resAtToken[t] - r0;
      if (local[t] != t - from) dense = false;
    }
    chainDense[c] = dense ? 1 : 0;
  }
  const size_t ST = (size_t)S * (size_t)T;
  std::vector<int> msa(ST), paired(ST, 0), hasDeletion(ST, 0);
  std::vector<float> value(ST, 0.f);
  std::vector<double> delSum((size_t)T, 0.0);
  std::vector<float> deletionMean((size_t)T), profile((size_t)T * NUM_TOKENS);

  // L1-resident column-tiled profile histogram directly from compact int8 PackedMsa (zero strided RMWs).
  constexpr int T_TILE = 128;
  int tileCounts[T_TILE * NUM_TOKENS];
  for (int c = 0; c < nChains; ++c) {
    const int from = info[c].from, to = info[c].to;
    const auto& pm = msas[c];
    const int w = pm.width;
    const int8_t* pRes = pm.res.data();
    const bool dense = chainDense[c] != 0;
    for (int t0 = from; t0 < to; t0 += T_TILE) {
      const int tw = std::min(T_TILE, to - t0);
      std::memset(tileCounts, 0, (size_t)tw * NUM_TOKENS * sizeof(int));
      int gapRows = 0;
      if (dense) {
        const int colOff = t0 - from;
        for (int s = 0; s < S; ++s) {
          const int k = pairing[(size_t)s * (size_t)nChains + (size_t)c];
          if (k == -1) { ++gapRows; continue; }
          const int8_t* row = pRes + (size_t)k * (size_t)w + (size_t)colOff;
          for (int u = 0; u < tw; ++u) ++tileCounts[(size_t)u * NUM_TOKENS + (size_t)row[u]];
        }
      } else {
        for (int s = 0; s < S; ++s) {
          const int k = pairing[(size_t)s * (size_t)nChains + (size_t)c];
          if (k == -1) { ++gapRows; continue; }
          const int8_t* row = pRes + (size_t)k * (size_t)w;
          for (int u = 0; u < tw; ++u) ++tileCounts[(size_t)u * NUM_TOKENS + (size_t)row[local[t0 + u]]];
        }
      }
      if (gapRows > 0) {
        for (int u = 0; u < tw; ++u) tileCounts[(size_t)u * NUM_TOKENS + GAP] += gapRows;
      }
      for (int u = 0; u < tw; ++u) {
        const int* col = tileCounts + (size_t)u * NUM_TOKENS;
        float* pOut = profile.data() + (size_t)(t0 + u) * NUM_TOKENS;
        for (int tok = 0; tok < NUM_TOKENS; ++tok) pOut[tok] = (float)((double)col[tok] / S);
      }
    }
  }

  // Row-major SIMD scatter fused with bit-exact deletionMean (strict s = 0..S-1 order).
  for (int s = 0; s < S; ++s) {
    const size_t sOff = (size_t)s * (size_t)T;
    const int* pRow = pairing.data() + (size_t)s * (size_t)nChains;
    const uint8_t* qRow = isPaired.data() + (size_t)s * (size_t)nChains;
    int* mDst = msa.data() + sOff;
    int* pDst = paired.data() + sOff;
    int* hdDst = hasDeletion.data() + sOff;
    float* vDst = value.data() + sOff;
    for (int c = 0; c < nChains; ++c) {
      const int from = info[c].from, to = info[c].to;
      const int len = to - from;
      const int qVal = (int)qRow[c];
      if (qVal) std::fill_n(pDst + from, len, qVal);
      const int k = pRow[c];
      if (k == -1) {
        std::fill_n(mDst + from, len, GAP);
        continue;
      }
      const auto& pm = msas[c];
      const int8_t* rowRes = pm.res.data() + (size_t)k * (size_t)pm.width;
      const int dBeg = pm.delOff[k], dEnd = pm.delOff[k + 1];
      if (chainDense[c]) {
#if LF_BIOEMU2_AVX2
        if (useAvx2 && len >= 8) widenI8ToI32Avx2(rowRes, mDst + from, len);
        else for (int u = 0; u < len; ++u) mDst[from + u] = (int)rowRes[u];
#elif LF_BIOEMU2_NEON
        if (len >= 8) widenI8ToI32Neon(rowRes, mDst + from, len);
        else for (int u = 0; u < len; ++u) mDst[from + u] = (int)rowRes[u];
#else
        for (int u = 0; u < len; ++u) mDst[from + u] = (int)rowRes[u];
#endif
        for (int di = dBeg; di < dEnd; ++di) {
          const int col = pm.dels[di].first;
          if (col < len) {
            const int t = from + col;
            const int d = pm.dels[di].second;
            const float v = deletionTransform(d);
            vDst[t] = v;
            hdDst[t] = 1;
            delSum[t] += (double)v;
          }
        }
      } else {
        int di = dBeg;
        for (int t = from; t < to; ++t) {
          const int r = local[t];
          mDst[t] = (int)rowRes[r];
          while (di < dEnd && pm.dels[di].first < r) ++di;
          if (di < dEnd && pm.dels[di].first == r) {
            const float v = deletionTransform(pm.dels[di].second);
            vDst[t] = v;
            hdDst[t] = 1;
            delSum[t] += (double)v;
          }
        }
      }
    }
  }
  for (int t = 0; t < T; ++t) deletionMean[t] = (float)(delSum[t] / S);
  F.ints["msa"] = std::move(msa);
  F.ints["msa_paired"] = std::move(paired);
  F.floats["deletion_value"] = std::move(value);
  F.ints["has_deletion"] = std::move(hasDeletion);
  F.floats["deletion_mean"] = std::move(deletionMean);
  F.floats["profile"] = std::move(profile);
  F.ints["msa_mask"] = std::vector<int>(ST, 1);
  F.msaRows = S;
}

inline void contactFeaturesImpl(Features& F, const std::vector<Contact>& contacts, const std::vector<ChainView>& info,
                                const std::vector<int>& centre, int T) {
  std::vector<int> resAtToken(T, 0), local(T, 0);
  for (size_t a = 0; a < F.tokenIdxAtAtom.size(); ++a) resAtToken[F.tokenIdxAtAtom[a]] = F.residueIdx[a];
  std::unordered_map<std::string_view, size_t> chainIdxOf;
  chainIdxOf.reserve(info.size() + 1);
  std::vector<uint8_t> chainMono(info.size(), 1);
  for (size_t ci = 0; ci < info.size(); ++ci) {
    const auto& c = info[ci];
    chainIdxOf[c.chain->id] = ci;
    const int r0 = c.from < c.to ? resAtToken[c.from] : 0;
    int prev = INT32_MIN;
    bool mono = true;
    for (int t = c.from; t < c.to; ++t) {
      const int v = resAtToken[t] - r0;
      local[t] = v;
      if (v < prev) mono = false;
      prev = v;
    }
    chainMono[ci] = mono ? 1 : 0;
  }
  auto describe = [](const ContactToken& t) {
    return "[\"" + t.chain + "\"," + std::to_string(t.residue) + "," + (t.hasAtom ? "\"" + t.atom + "\"" : "null") + "]";
  };
  auto resolve = [&](const ContactToken& token) -> int {
    auto it = chainIdxOf.find(token.chain);
    if (it == chainIdxOf.end()) throw std::runtime_error("contact token " + describe(token) + ": no chain " + token.chain);
    const size_t ci = it->second;
    const auto& c = info[ci];
    if (c.kind == "ccd" || c.kind == "smiles") {
      if (!token.hasAtom) throw std::runtime_error("contact token " + describe(token) + " addresses a ligand and must name an atom");
      if (token.residue != 1) throw std::runtime_error("contact token " + describe(token) + ": a ligand has one residue");
    } else {
      if (c.kind == "branched" && !token.hasAtom)
        throw std::runtime_error("contact token " + describe(token) + " addresses a branched entity and must name an atom");
      int length = c.kind == "branched" ? (int)c.codes->size() : (int)c.payload.size();
      if (token.residue > length)
        throw std::runtime_error("contact token " + describe(token) + ": res_id exceeds the chain length " + std::to_string(length));
    }
    const int target = token.residue - 1;
    auto selectRange = [&](int lo, int hi) -> int {
      if (token.hasAtom) {
        int found = -1, count = 0;
        for (int t = lo; t < hi; ++t) {
          if (local[t] == target && F.names[centre[t]] == token.atom) { found = t; ++count; }
        }
        if (count != 1) throw std::runtime_error("contact token " + describe(token) + " does not match exactly one token");
        return found;
      }
      int total = 0, first = -1, caCount = 0, caFound = -1;
      for (int t = lo; t < hi; ++t) {
        if (local[t] != target) continue;
        if (total == 0) first = t;
        ++total;
        const std::string& nm = F.names[centre[t]];
        if (nm == "CA" || nm == "C1'") { caFound = t; ++caCount; }
      }
      if (total == 1) return first;
      if (total > 1 && caCount == 1) return caFound;
      throw std::runtime_error("contact token " + describe(token) + " does not match exactly one token");
    };
    if (chainMono[ci]) {
      auto beg = local.begin() + c.from;
      auto end = local.begin() + c.to;
      auto lb = std::lower_bound(beg, end, target);
      auto ub = std::upper_bound(lb, end, target);
      return selectRange((int)(lb - local.begin()), (int)(ub - local.begin()));
    }
    return selectRange(c.from, c.to);
  };
  const size_t TT = (size_t)T * (size_t)T;
  std::vector<int> out(TT * 5, 0);
  for (size_t p = 0; p < TT; ++p) out[p * 5 + CONTACT_UNSELECTED] = 1;
  std::vector<float> threshold(TT, 0.f);
  for (auto& contact : contacts) {
    const int i = resolve(contact.a), j = resolve(contact.b);
    const size_t pij = (size_t)i * (size_t)T + (size_t)j;
    const size_t pji = (size_t)j * (size_t)T + (size_t)i;
    out[pij * 5 + CONTACT_UNSELECTED] = 0;
    out[pij * 5 + CONTACT_CONTACT] = 1;
    out[pji * 5 + CONTACT_UNSELECTED] = 0;
    out[pji * 5 + CONTACT_CONTACT] = 1;
    threshold[pij] = threshold[pji] = (float)contact.distance;
  }
  F.ints["contact_conditioning"] = std::move(out);
  F.floats["contact_threshold"] = std::move(threshold);
}
}  // namespace detail

// (maxSeqs: the rows kept, MAX_SEQS unless --max-msa overrides it - shared/bioemu2/featurise.js msaFeatures)
inline void msaFeatures(Features& F, const std::vector<detail::ChainInfo>& info, int T, int maxSeqs = MAX_SEQS) {
  detail::msaFeaturesImpl(F, detail::viewsFromChainInfo(info), T, maxSeqs);
}

inline void contactFeatures(Features& F, const std::vector<Contact>& contacts, const std::vector<detail::ChainInfo>& info,
                            const std::vector<int>& centre, int T) {
  detail::contactFeaturesImpl(F, contacts, detail::viewsFromChainInfo(info), centre, T);
}

// parseContacts
inline std::vector<Contact> parseContacts(const Json& raw) {
  if (!raw.isArray()) throw std::runtime_error("contacts JSON must be a list");
  std::vector<Contact> out;
  for (auto& c : raw.a) {
    if (!c.isObject()) throw std::runtime_error("each contact must be an object");
    for (auto& [k, v] : c.o)
      if (k != "token1" && k != "token2" && k != "max_distance") throw std::runtime_error("unknown contact field(s) " + k);
    auto token = [](const Json* t) {
      if (t == nullptr || !t->isObject()) throw std::runtime_error("a contact needs token1 and token2 objects");
      for (auto& [k, v] : t->o)
        if (k != "asym_id" && k != "res_id" && k != "atom_name") throw std::runtime_error("unknown contact token field(s) in " + k);
      const Json* atomField = t->get("atom_name");
      bool hasAtom = !Json::absent(atomField);
      if (hasAtom && !atomField->isString()) throw std::runtime_error("atom_name must be a string");
      const Json* resField = t->get("res_id");
      // (a raw pointer check between two Json::absent ones: "res_id": null passed it as explicitly set,
      //  then the absent() test below skipped it and the contact was pinned to residue 1 in silence)
      bool hasRes = !Json::absent(resField);
      if (!hasAtom && !hasRes) throw std::runtime_error("res_id must be explicitly set when atom_name is None");
      int resId = 1;
      if (!Json::absent(resField)) {
        if (!resField->isNumber() || !jsIsInteger(resField->n) || resField->n < 1 || resField->n > INT32_MAX)
          throw std::runtime_error("res_id must be a positive 32-bit integer");
        resId = (int)resField->n;
      }
      const Json* asymField = t->get("asym_id");
      if (Json::absent(asymField) || !asymField->isString()) throw std::runtime_error("a contact token needs a string asym_id");
      return ContactToken{asymField->s, resId, hasAtom, hasAtom ? atomField->s : ""};
    };
    double d = 6.0;
    if (const Json* dist = c.get("max_distance"); !Json::absent(dist)) {
      if (!dist->isNumber() || !std::isfinite(dist->n))
        throw std::runtime_error("max_distance must be a finite number");
      d = dist->n;
    }
    if (!(d >= 4.0 && d <= 20.0)) throw std::runtime_error("max_distance is outside [4, 20] A, the range BioEmu2 was trained on");
    out.push_back({token(c.get("token1")), token(c.get("token2")), d});
  }
  return out;
}

inline int paddedAtomCount(int64_t nAtoms) {
  if (nAtoms < 0 || nAtoms > (int64_t)INT32_MAX - (int64_t)(WINDOW - 1))
    throw std::runtime_error("BioEmu2: padded atom count overflows int32");
  const int64_t nPad = ((nAtoms + (int64_t)(WINDOW - 1)) / (int64_t)WINDOW) * (int64_t)WINDOW;
  if (nPad > (int64_t)INT32_MAX) throw std::runtime_error("BioEmu2: padded atom count overflows int32");
  return (int)nPad;
}

// featuriseBioemu2. `smiles` is a SMILES chain's template, by chain id.
inline Features featurise(const Job& job, const CcdReader& ccd, const std::string& mode, const std::vector<Contact>* contacts,
                          const std::map<std::string, Template>& smiles, int maxMsa = MAX_SEQS) {
  if (maxMsa < 1) throw std::runtime_error("maxMsa must be >= 1");
  using namespace detail;
  int method = methodOf(mode);
  Features F;
  std::unordered_set<std::string_view> bonded;
  bonded.reserve(job.bonds.size() * 2 + 1);
  for (auto& [a, b] : job.bonds) { bonded.insert(a.chain); bonded.insert(b.chain); }
  struct EntityGroup {
    std::string kind, payload;
    std::vector<std::string> codes;
    std::vector<Modification> mods;
    std::vector<const Chain*> chains;
  };
  std::vector<EntityGroup> entities;
  entities.reserve(job.chains.size());
  std::unordered_map<std::string, int> index;
  index.reserve(job.chains.size() + 1);
  for (const auto& chain : job.chains) {
    std::vector<std::pair<std::string, int>> mods;
    if (!chain.modifications.empty()) {
      mods.reserve(chain.modifications.size());
      for (auto& m : chain.modifications) mods.push_back({m.code, m.position});
      std::sort(mods.begin(), mods.end());
    }
    EntityGroup g;
    std::string key;
    if (chain.kind == "protein" || chain.kind == "rna" || chain.kind == "dna") {
      g.kind = chain.kind; g.payload = chain.sequence;
      g.mods.reserve(mods.size());
      for (auto& [c, p] : mods) g.mods.push_back({c, p});
      key.reserve(chain.kind.size() + 1 + chain.sequence.size() + mods.size() * 12);
      key += chain.kind; key.push_back('\x1f'); key += chain.sequence;
      for (auto& [c, p] : mods) { key.push_back('\x1f'); key += c; key.push_back('@'); key += std::to_string(p); }
    } else if (chain.hasSmiles) {
      g.kind = "smiles"; g.payload = chain.smiles; key = "smiles\x1f" + chain.smiles;
    } else if (chain.ccdCodes.size() == 1 && !bonded.count(chain.id)) {
      g.kind = "ccd"; g.payload = chain.ccdCodes[0]; key = "ccd\x1f" + chain.ccdCodes[0];
    } else {
      g.kind = "branched"; g.codes = chain.ccdCodes; key = "branched";
      for (auto& c : chain.ccdCodes) { key.push_back('\x1f'); key += c; }
    }
    auto [it, inserted] = index.emplace(std::move(key), (int)entities.size());
    if (inserted) entities.push_back(std::move(g));
    entities[it->second].chains.push_back(&chain);
  }

  // Pass 1: resolve templates by pointer (zero Template/Chain deep copies) and validate centre atoms in exact order.
  struct CachedTpl {
    Template t;
    int centreCa = -1;
    int centreC1p = -1;
    void indexCentres() {
      for (int i = 0; i < (int)t.names.size(); ++i) {
        if (centreCa < 0 && t.names[i] == "CA") centreCa = i;
        if (centreC1p < 0 && t.names[i] == "C1'") centreC1p = i;
      }
    }
  };
  struct ResRef {
    const Template* t = nullptr;
    int restype = 0;
    int centreIdx = -1;
    bool perAtom = false;
    std::string label;
  };
  struct ResolvedChain {
    const Chain* chain = nullptr;
    size_t entityId = 0, symId = 0;
    int mol = 0;
    std::vector<ResRef> residues;
  };

  std::unordered_map<std::string, CachedTpl> polymerCache;
  polymerCache.reserve(48);
  std::deque<CachedTpl> ownedTemplates;
  const auto& standard = standardComponentTexts();
  const bool hasUserCcd = !job.userCcd.empty();
  static const std::vector<std::string> kDropOxt = {"OXT"};
  static const std::vector<std::string> kDropOp3 = {"OP3"};
  static const std::vector<std::string> kDropBoth = {"OXT", "OP3"};
  std::string keyBuf;
  auto resolvePolymerTpl = [&](const std::string& ccdCode, const std::vector<std::string>& drop, char tag) -> const CachedTpl* {
    const bool userOverride = hasUserCcd && job.userCcd.count(upper(ccdCode)) != 0;
    if (!userOverride) {
      keyBuf.clear();
      keyBuf.reserve(ccdCode.size() + 2);
      keyBuf.push_back(tag);
      keyBuf.push_back('\x1f');
      keyBuf += ccdCode;
      auto it = polymerCache.find(keyBuf);
      if (it != polymerCache.end()) return &it->second;
      CachedTpl ct;
      ct.t = dropAtoms(ccdTemplate(componentText(ccd, ccdCode, &job.userCcd), ccdCode), drop);
      ct.indexCentres();
      if (standard.count(ccdCode)) {
        auto [ins, ok] = polymerCache.emplace(keyBuf, std::move(ct));
        return &ins->second;
      }
      ownedTemplates.push_back(std::move(ct));
      return &ownedTemplates.back();
    }
    CachedTpl ct;
    ct.t = dropAtoms(ccdTemplate(componentText(ccd, ccdCode, &job.userCcd), ccdCode), drop);
    ct.indexCentres();
    ownedTemplates.push_back(std::move(ct));
    return &ownedTemplates.back();
  };

  std::vector<ResolvedChain> resolvedChains;
  resolvedChains.reserve(job.chains.size());
  size_t totalAtoms = 0, totalTokens = 0, totalBonds = 0;
  int chainCount = 0;
  std::array<const CachedTpl*, 256> protQuick{};
  for (size_t entityId = 0; entityId < entities.size(); ++entityId) {
    const auto& g = entities[entityId];
    // Pre-resolve mods map once per polymer entity.
    const bool isPoly = (g.kind == "protein" || g.kind == "rna" || g.kind == "dna");
    const bool isProt = (g.kind == "protein");
    const bool isRna = (g.kind == "rna");
    const bool hasMods = !g.mods.empty();
    std::map<int, std::string> modsMap;
    if (isPoly && hasMods) for (const auto& m : g.mods) modsMap[m.position] = m.code;
    const std::string unkCcd = isPoly ? unknownCcd(g.kind) : std::string();
    const char unknownLetter = isProt ? 'X' : 'N';
    // For branched entities, compute atomsByRes once per entity.
    std::map<int, std::vector<std::string>> branchedAtomsByRes;
    if (g.kind == "branched") {
      std::unordered_set<std::string_view> entityIds;
      entityIds.reserve(g.chains.size() + 1);
      for (const Chain* cp : g.chains) entityIds.insert(cp->id);
      for (const auto& [a, b] : job.bonds)
        for (const AtomRef* end : {&a, &b})
          if (entityIds.count(end->chain)) branchedAtomsByRes[end->residue - 1].push_back(end->atom);
    }
    for (size_t symId = 0; symId < g.chains.size(); ++symId) {
      const Chain& chain = *g.chains[symId];
      chainCount += 1;
      ResolvedChain rc;
      rc.chain = &chain;
      rc.entityId = entityId;
      rc.symId = symId;
      if (isPoly) {
        rc.mol = isProt ? MOL_PROTEIN : (g.kind == "dna" ? MOL_DNA : MOL_RNA);
        rc.residues.reserve(g.payload.size());
        for (size_t at = 0; at < g.payload.size(); ++at) {
          const int position = (int)at + 1;
          const char letter = g.payload[at];
          std::string code;
          bool haveCode = false;
          if (hasMods) {
            auto mod = modsMap.find(position);
            if (mod != modsMap.end()) { code = mod->second; haveCode = true; }
          }
          if (!haveCode && letter == unknownLetter) { code = unkCcd; haveCode = true; }
          if (haveCode && code != unkCcd) {
            const CachedTpl* ct = resolvePolymerTpl(code, kDropBoth, 'B');
            rc.residues.push_back({&ct->t, UNK_PROT, -1, true, std::move(code)});
            totalAtoms += ct->t.names.size();
            totalTokens += ct->t.names.size();
            totalBonds += ct->t.bonds.size();
            continue;
          }
          if (isProt) {
            const CachedTpl* ct = nullptr;
            const char* three = threeOfCstr(letter);
            const char* ccdPtr = (haveCode || three[0] == '\0') ? "ALA" : three;
            if (!hasUserCcd && !haveCode) {
              const unsigned char uc = (unsigned char)letter;
              ct = protQuick[uc];
              if (!ct) {
                ct = resolvePolymerTpl(ccdPtr, kDropOxt, 'O');
                protQuick[uc] = ct;
              }
            } else {
              ct = resolvePolymerTpl(ccdPtr, kDropOxt, 'O');
            }
            const int p = protCode(letter);
            const int restype = !haveCode ? (p < 0 ? UNK_PROT : p) : UNK_PROT;
            const std::string label = restype == UNK_PROT ? std::string("UNK") : std::string(ccdPtr);
            if (ct->centreCa < 0) throw std::runtime_error("BioEmu2: " + label + " has no CA");
            rc.residues.push_back({&ct->t, restype, ct->centreCa, false, label});
            totalAtoms += ct->t.names.size();
            totalTokens += 1;
          } else {
            std::string ccdCode = isRna ? std::string(1, letter) : ("D" + std::string(1, letter));
            if (haveCode) ccdCode = unkCcd;
            const CachedTpl* ct = resolvePolymerTpl(ccdCode, kDropOp3, 'P');
            const bool unknown = haveCode || letter == 'N';
            const int restype = isRna ? rnaCode(unknown ? 'N' : letter) : dnaCode(unknown ? 'N' : letter);
            if (restype < 0) throw std::runtime_error(std::string("BioEmu2: ") + letter + " is not a " + upper(g.kind) + " residue");
            std::string label = unknown ? (hasMods ? ccdCode : std::string("UNK")) : ccdCode;
            if (ct->centreC1p < 0) throw std::runtime_error("BioEmu2: " + label + " has no C1'");
            rc.residues.push_back({&ct->t, restype, ct->centreC1p, false, std::move(label)});
            totalAtoms += ct->t.names.size();
            totalTokens += 1;
          }
        }
      } else if (g.kind == "ccd") {
        CachedTpl ct;
        ct.t = ccdTemplate(componentText(ccd, g.payload, &job.userCcd), g.payload);
        ownedTemplates.push_back(std::move(ct));
        const Template* tp = &ownedTemplates.back().t;
        rc.residues.push_back({tp, UNK_PROT, -1, true, g.payload});
        rc.mol = MOL_LIGAND;
        F.ligandCcd[chainCount - 1] = g.payload;
        totalAtoms += tp->names.size();
        totalTokens += tp->names.size();
        totalBonds += tp->bonds.size();
      } else if (g.kind == "smiles") {
        auto it = smiles.find(chain.id);
        if (it == smiles.end()) throw std::runtime_error("BioEmu2: SMILES chain " + chain.id + " needs a template");
        const Template* tp = &it->second;
        validateTemplate(*tp, "BioEmu2: SMILES chain " + chain.id + " template");
        rc.residues.push_back({tp, UNK_PROT, -1, true, "UNK"});
        rc.mol = MOL_LIGAND;
        totalAtoms += tp->names.size();
        totalTokens += tp->names.size();
        totalBonds += tp->bonds.size();
      } else {
        rc.residues.reserve(g.codes.size());
        for (size_t i = 0; i < g.codes.size(); ++i) {
          std::string text = componentText(ccd, g.codes[i], &job.userCcd);
          auto bit = branchedAtomsByRes.find((int)i);
          bool remove = bit != branchedAtomsByRes.end() ? isLeavingAtomDonor(text, bit->second) : false;
          CachedTpl ct;
          ct.t = ccdTemplate(text, g.codes[i], remove);
          ownedTemplates.push_back(std::move(ct));
          const Template* tp = &ownedTemplates.back().t;
          rc.residues.push_back({tp, UNK_PROT, -1, true, g.codes[i]});
          totalAtoms += tp->names.size();
          totalTokens += tp->names.size();
          totalBonds += tp->bonds.size();
        }
        rc.mol = MOL_LIGAND;
      }
      resolvedChains.push_back(std::move(rc));
    }
  }

  // Pass 2: single-allocation population of F and padded atom arrays.
  if (totalAtoms > (size_t)INT32_MAX)
    throw std::runtime_error("BioEmu2: padded atom count overflows int32");
  const int nPad = paddedAtomCount((int64_t)totalAtoms);
  const int nAtoms = (int)totalAtoms;
  const int nTokens = (int)totalTokens;
  F.labels.reserve(totalAtoms);
  F.element.reserve(totalAtoms);
  F.names.reserve(totalAtoms);
  F.residueIdx.reserve(totalAtoms);
  F.molType.reserve(totalAtoms);
  F.residueType.reserve(totalAtoms);
  F.tokenIdxAtAtom.reserve(totalAtoms);
  F.atomKeys.reserve(totalAtoms);
  F.atomAsym.reserve(totalAtoms);
  F.bondIndex.reserve(totalBonds + job.bonds.size() + job.chains.size());
  std::vector<float> templateCoords((size_t)nPad * 3, 0.f);
  std::vector<float> chargeOut((size_t)nPad, 0.f);
  std::vector<int> nameEncoding((size_t)nPad * 4, 0);
  std::vector<int> tokAsym, tokEntity, tokSym, tokCentre;
  tokAsym.reserve(totalTokens);
  tokEntity.reserve(totalTokens);
  tokSym.reserve(totalTokens);
  tokCentre.reserve(totalTokens);
  std::vector<ChainView> views;
  views.reserve(resolvedChains.size());

  // Per-chain residue->atom offset table for O(1) declared-bond lookup (zero O(N_atoms) hash table).
  struct ChainAtomSpan {
    std::string_view id;
    std::vector<int> resAtomOff;
  };
  std::vector<ChainAtomSpan> chainSpans;
  chainSpans.reserve(resolvedChains.size());
  int curAtom = 0, curToken = 0, curRes = 0;
  for (size_t ci = 0; ci < resolvedChains.size(); ++ci) {
    const auto& rc = resolvedChains[ci];
    const auto& g = entities[rc.entityId];
    const Chain& chain = *rc.chain;
    const int asymId = (int)ci;
    const int chainTokenStart = curToken;
    ChainAtomSpan span;
    span.id = chain.id;
    span.resAtomOff.reserve(rc.residues.size() + 1);
    ChainView view;
    view.chain = &chain;
    view.kind = g.kind;
    view.payload = g.payload;
    view.codes = &g.codes;
    view.restypes.reserve(rc.residues.size());
    for (size_t rLocal = 0; rLocal < rc.residues.size(); ++rLocal) {
      const ResRef& res = rc.residues[rLocal];
      const Template& t = *res.t;
      const int n = (int)t.names.size();
      span.resAtomOff.push_back(curAtom);
      view.restypes.push_back(res.restype);
      if (n > 0) {
        const float* srcCoords = t.coords.data();
        float* dstCoords = templateCoords.data() + (size_t)curAtom * 3;
        std::memcpy(dstCoords, srcCoords, (size_t)n * 3 * sizeof(float));
      }
      float* dstCharge = chargeOut.data() + curAtom;
      int* dstNameEnc = nameEncoding.data() + (size_t)curAtom * 4;
      for (int i = 0; i < n; ++i) {
        F.labels.push_back(res.label);
        F.element.push_back(t.element[i]);
        dstCharge[i] = (float)t.charge[i];
        const std::string& nm = t.names[i];
        F.names.push_back(nm);
        for (int k = 0; k < 4; ++k)
          dstNameEnc[i * 4 + k] = k < (int)nm.size() ? (int)(unsigned char)nm[k] - 32 : 0;
        F.residueIdx.push_back(curRes);
        F.molType.push_back(rc.mol);
        F.residueType.push_back(res.restype);
        F.tokenIdxAtAtom.push_back(res.perAtom ? curToken + i : curToken);
        F.atomKeys.emplace_back(chain.id, (int)rLocal + 1, nm);
        F.atomAsym.push_back(asymId);
      }
      if (res.perAtom) {
        for (const auto& [a, b] : t.bonds) F.bondIndex.push_back({a + curAtom, b + curAtom});
        for (int i = 0; i < n; ++i) tokCentre.push_back(curAtom + i);
        curToken += n;
      } else {
        tokCentre.push_back(curAtom + res.centreIdx);
        curToken += 1;
      }
      curAtom += n;
      curRes += 1;
    }
    span.resAtomOff.push_back(curAtom);
    chainSpans.push_back(std::move(span));
    const int chainToks = curToken - chainTokenStart;
    tokAsym.insert(tokAsym.end(), (size_t)chainToks, asymId);
    tokEntity.insert(tokEntity.end(), (size_t)chainToks, (int)rc.entityId);
    tokSym.insert(tokSym.end(), (size_t)chainToks, (int)rc.symId);
    view.from = chainTokenStart;
    view.to = curToken;
    views.push_back(std::move(view));
  }

  // Declared covalent bonds: exact last-wins atom resolution in O(B * atoms_per_residue) with zero O(N_atoms) map.
  const auto rings = ringBonds(job);
  if (!job.bonds.empty() || !job.coordination.empty() || !rings.empty()) {
    std::unordered_map<std::string_view, std::vector<size_t>> spansByChain;
    spansByChain.reserve(chainSpans.size() + 1);
    for (size_t ci = 0; ci < chainSpans.size(); ++ci) spansByChain[chainSpans[ci].id].push_back(ci);
    auto findAtom = [&](const AtomRef& e) -> int {
      if (e.residue < 1) return -1;
      auto it = spansByChain.find(e.chain);
      if (it == spansByChain.end()) return -1;
      const auto& cis = it->second;
      for (size_t idx = cis.size(); idx-- > 0;) {
        const auto& sp = chainSpans[cis[idx]];
        if ((size_t)e.residue < sp.resAtomOff.size()) {
          const int beg = sp.resAtomOff[e.residue - 1];
          const int end = sp.resAtomOff[e.residue];
          for (int a = end - 1; a >= beg; --a) {
            if (F.names[a] == e.atom) return a;
          }
        }
      }
      return -1;
    };
    // (a coordination bond is resolved as a covalent one is, and refused in the same words, then left out of the features;
    // a cyclic chain's ring bond is one more covalent one, ringBonds)
    for (const auto* list : {&job.bonds, &job.coordination, &rings})
      for (auto& [a, b] : *list) {
        const int ia = findAtom(a);
        const int ib = findAtom(b);
        if (list == &rings)
          for (auto* end : {&a, &b})
            if (findAtom(*end) < 0)
              throw std::runtime_error("BioEmu2: cyclic chain " + end->chain + ": residue " + std::to_string(end->residue) +
                                       " has no " + end->atom + " atom to close its ring on");
        if (ia < 0 || ib < 0)
          throw std::runtime_error("BioEmu2: the declared bond " + declaredBondText(a, b) + " names an atom that is not there");
        if (list != &job.coordination) F.bondIndex.push_back({ia, ib});
      }
  }
  const int T = nTokens;
  F.tokens = T;
  F.atoms = nAtoms;
  std::vector<float> tokenBonds((size_t)T * T, 0.f);
  for (auto& [a, b] : F.bondIndex) {
    int i = F.tokenIdxAtAtom[a], j = F.tokenIdxAtAtom[b];
    tokenBonds[(size_t)i * T + j] = tokenBonds[(size_t)j * T + i] = 1.f;
  }
  std::vector<int> resType(T), resIndex(T);
  for (int t = 0; t < T; ++t) { resType[t] = F.residueType[tokCentre[t]]; resIndex[t] = F.residueIdx[tokCentre[t]]; }
  F.ints["res_type"] = std::move(resType);
  F.ints["residue_index"] = std::move(resIndex);
  F.ints["asym_id"] = std::move(tokAsym);
  F.ints["entity_id"] = std::move(tokEntity);
  F.ints["sym_id"] = std::move(tokSym);
  F.ints["token_pad_mask"] = std::vector<int>(T, 1);
  F.floats["token_bonds"] = std::move(tokenBonds);
  F.ints["method_feature"] = std::vector<int>(T, method);
  F.ints["pocket_feature"] = std::vector<int>(T, 0);
  msaFeaturesImpl(F, views, T, maxMsa);
  if (contacts) {
    contactFeaturesImpl(F, *contacts, views, tokCentre, T);
  } else {
    std::vector<int> cc((size_t)T * T * 5, 0);
    for (size_t p = 0; p < (size_t)T * T; ++p) cc[p * 5] = 1;
    F.ints["contact_conditioning"] = std::move(cc);
    F.floats["contact_threshold"] = std::vector<float>((size_t)T * T, 0.f);
  }
  F.ints["token_center_atom_index"] = std::move(tokCentre);
  F.atomsPadded = nPad;
  auto padInts = [&](const std::vector<int>& v, int fill) {
    std::vector<int> out((size_t)nPad, fill);
    std::copy(v.begin(), v.end(), out.begin());
    return out;
  };
  F.floats["template_coords"] = std::move(templateCoords);
  F.ints["element"] = padInts(F.element, 0);
  F.floats["charge"] = std::move(chargeOut);
  F.ints["name_encoding"] = std::move(nameEncoding);
  F.ints["token_idx_at_atom"] = padInts(F.tokenIdxAtAtom, -1);
  F.ints["ref_space_uid"] = padInts(F.residueIdx, -1);
  std::vector<int> atomPadMask((size_t)nPad, 0);
  std::fill_n(atomPadMask.begin(), nAtoms, 1);
  F.ints["atom_mask"] = atomPadMask;
  F.ints["atom_pad_mask"] = std::move(atomPadMask);
  F.floats["coords_cond"] = std::vector<float>((size_t)nPad * 3, 0.f);
  return F;
}

// addPropagation: the frame centred, dt in ps (a float32, as Math.fround), and the flag
inline void addPropagation(Features& F, const std::vector<double>& x0, double lagNs) {
  auto checkF32 = [](double v, const char* msg) -> float {
    if (!std::isfinite(v) || std::fabs(v) > (double)FLT_MAX) throw std::runtime_error(msg);
    return (float)v;
  };
  if (!(lagNs > 0 && std::isfinite(lagNs))) throw std::runtime_error("the lag must be finite and positive");
  const float dt = checkF32(lagNs * 1000.0, "the lag in ps must fit in a finite float32");
  if (F.atoms < 0 || F.atomsPadded < 0 || F.atoms > F.atomsPadded)
    throw std::runtime_error("BioEmu2 propagation: invalid system atom counts");
  if (x0.size() % 3 != 0)
    throw std::runtime_error("BioEmu2 propagation: coordinate array length must be a multiple of 3");
  const size_t n = x0.size() / 3;
  if (n != (size_t)F.atoms)
    throw std::runtime_error("BioEmu2 propagation: frame has " + std::to_string(n) +
                             " atoms, expected " + std::to_string(F.atoms));
  for (double c : x0) (void)checkF32(c, "propagation coordinate must be a finite float32");
  double mean[3] = {0, 0, 0};
  if (n > 0) for (int a = 0; a < 3; ++a) { double s = 0; for (size_t i = 0; i < n; ++i) s += x0[i * 3 + a]; mean[a] = s / (double)n; }
  std::vector<float> cond((size_t)F.atomsPadded * 3, 0.f);
  for (size_t i = 0; i < n; ++i)
    for (int a = 0; a < 3; ++a)
      cond[i * 3 + a] = checkF32(x0[i * 3 + a] - mean[a], "propagation centred coordinate overflow: must be a finite float32");
  F.floats["coords_cond"] = cond;
  F.dt = (double)dt;
  F.isDynamicsConditioned = 1;
}

}  // namespace lf::bioemu2
