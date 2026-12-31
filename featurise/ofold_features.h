// OFold's input features, natively: colabfold-jax's pipeline/ofold_features.py `featurise(..., augment=False)`,
// transcribed - itself a transcription of OTeam's OFold processor (ofold/model/processor.py with model/layout.py,
// data/tokenization.py, msa/ and the template carriers) at parity with it. OFold is AGPL-3.0 (OTeam-AI4S/OFold); this
// file transcribes its featuriser, and is distributed under the same terms as the rest of colabfold-cpp's OFold support.
//
//   af3-featurise <out dir> --no-weights --family=ofold (--job=<AF3 job.json> | --sequence=<A>[:<B>...] [--kinds=..]
//                 [--ligands=<CCD>,...]) [--a3m=<a.a3m>,... [--paired-a3m=...] | --search] [--max-msa=<rows>]
//                 [--seed=<n>] [--ccd=<components.cif>]
//
// OFold is NOT a variant of the AF3 batch: its own 72-token vocabulary, flat atoms (no dense slots), its own MSA and
// template features. So it has its own export (no batch.*): model.idx/model.bin hold `ofold.<field>` for every field of
// the JAX dict and `ofold.template.<key>` for its template dict, integers and booleans as int32 ('i'), the rest as
// float32 ('t'), row-major; pdb.template and confidence.template.json beside them in bioemu2_export.h's format (each
// ATOM/HETATM record's x and y columns carry the OFold atom index, atom / 1000 and atom % 1000).
//
// Its conventions (ofold_features.py's docstring, which this follows line for line):
//   * a standard residue (data/tokenization's EXACT components) is one token centred on CA or C1'; anything else - a
//     modified residue (typed by its CCD parent), an unmapped polymer residue, a ligand (OTHER) - one token per heavy atom;
//   * atoms are a component's CCD heavy atoms in CCD order, less the leaving atoms at a polymer link (and at a declared
//     bond's atoms);
//   * reference positions are the CCD's ideal coordinates when every atom (hydrogens included) states them, else its
//     model ones, centred on the kept atoms - UNAUGMENTED: OFold's per-reference-space random rotation and translation
//     is applied by the fold from `ofold.seed`, so this featurisation is deterministic and exactly comparable;
//   * chains are grouped by entity (identical content, first appearance), each entity's copies in order;
//   * the MSA: the query row, any paired rows (two or more distinct protein queries), then each chain's unique unpaired
//     rows; the profile and deletion mean over the unique unpaired rows;
//   * four template slots, a chain's templates filling slots 0.. ; pseudo-beta distogram 3.25-50.75 A in 39 bins and
//     backbone unit vectors.
//
// Refused, as the JAX port refuses: SMILES ligands, a CCD component stating no coordinates, a cyclic input, an A3M query
// row with insertions or rows of differing width, a declared bond naming an atom the input lacks.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "chain_letters.h"
#include "af3_export.h"
#include "entries.h"
#include "fetch.h"
#include "pdb.h"
#include "search.h"
#include "simd_detect.h"
#include "templates.h"
#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_OFOLD_X86_AVX2
#define LF_OFOLD_X86_AVX2 0
#elif !defined(LF_OFOLD_X86_AVX2)
#define LF_OFOLD_X86_AVX2 1
#endif
#if !LF_SIMD_X86_AVX512_CAPABLE
#undef LF_OFOLD_X86_AVX512
#define LF_OFOLD_X86_AVX512 0
#elif !defined(LF_OFOLD_X86_AVX512)
#define LF_OFOLD_X86_AVX512 1
#endif
#if (LF_OFOLD_X86_AVX2 || LF_OFOLD_X86_AVX512) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace lf {

struct OfoldExport { Entries entries; std::string pdb, confidence; std::vector<std::string> chainIds; std::vector<std::string> said;
                     std::string searchA3m; };

namespace ofold {

// ---------------------------------------------------------------- data/tokenization.py
enum { NONE = 0, PROTEIN = 1, RNA = 2, DNA = 3 };
enum { EXACT = 0, PARENT = 1, CROSS_PYRIMIDINE = 2, UNMAPPED = 3, NONPOLYMER = 4 };
constexpr int NUM_TOKENS = 72, ELEMENT_VOCAB = 128, NAME_VOCAB = 64, NUM_TEMPLATE_SLOTS = 4, MAX_TEMPLATES = 4;
constexpr int MIN_EVIDENCE_CHAIN_LENGTH = 5, MAX_MSA_DEPTH = 16384;

inline const std::vector<std::string>& tokens() {
  static const std::vector<std::string> t = [] {
    std::vector<std::string> v = {"<pad>", "<cls>", "<eos>", "<unk>", "<mask>", "<null>"};
    for (char c : std::string("ACDEFGHIKLMNPQRSTVWYXZBJUO")) v.push_back(std::string(1, c));
    const std::string nucleic = "NRYSWKMBDHVIX";
    for (char c : std::string("ACGU")) v.push_back(std::string("RNA_") + c);
    for (char c : nucleic) v.push_back(std::string("RNA_") + c);
    for (char c : std::string("ACGT")) v.push_back(std::string("DNA_") + c);
    for (char c : nucleic) v.push_back(std::string("DNA_") + c);
    for (char c : std::string("|.*-?")) v.push_back(std::string(1, c));
    v.push_back("OTHER");
    return v;
  }();
  return t;
}
inline int tok(const std::string& name) {
  static const std::map<std::string, int> index = [] {
    std::map<std::string, int> m;
    for (size_t i = 0; i < tokens().size(); ++i) m[tokens()[i]] = (int)i;
    return m;
  }();
  auto it = index.find(name);
  if (it == index.end()) throw std::logic_error("OFold: no token " + name);
  return it->second;
}
inline int GAP() { static const int g = tok("-"); return g; }
inline int OTHER() { static const int o = tok("OTHER"); return o; }
inline bool isProteinLetter(const std::string& t) { return t.size() == 1 && t[0] >= 'A' && t[0] <= 'Z'; }
// CLASS_MONOMER
inline int classMonomer(int t) {
  static const std::array<int, NUM_TOKENS> M = [] {
    std::array<int, NUM_TOKENS> m{};
    for (int i = 0; i < NUM_TOKENS; ++i) {
      const std::string& n = tokens()[i];
      if (n.compare(0, 4, "RNA_") == 0) m[i] = RNA;
      else if (n.compare(0, 4, "DNA_") == 0) m[i] = DNA;
      else m[i] = isProteinLetter(n) ? PROTEIN : NONE;
    }
    return m;
  }();
  return M[t];
}
// _STANDARD, _CROSS, _UNKNOWN
inline const std::string* standardToken(int monomer, const std::string& code) {
  static const std::map<int, std::map<std::string, std::string>> S = [] {
    std::map<int, std::map<std::string, std::string>> s;
    const std::map<std::string, std::string> three = {{"ALA", "A"}, {"ARG", "R"}, {"ASN", "N"}, {"ASP", "D"}, {"CYS", "C"},
        {"GLN", "Q"}, {"GLU", "E"}, {"GLY", "G"}, {"HIS", "H"}, {"ILE", "I"}, {"LEU", "L"}, {"LYS", "K"}, {"MET", "M"},
        {"PHE", "F"}, {"PRO", "P"}, {"SER", "S"}, {"THR", "T"}, {"TRP", "W"}, {"TYR", "Y"}, {"VAL", "V"},
        {"UNK", "X"}, {"ASX", "B"}, {"GLX", "Z"}, {"XLE", "J"}, {"SEC", "U"}, {"PYL", "O"}};
    s[PROTEIN] = three;
    for (char c : std::string("ACGUIN")) s[RNA][std::string(1, c)] = std::string("RNA_") + c;
    for (char c : std::string("ACGTIN")) s[DNA][std::string("D") + c] = std::string("DNA_") + c;
    return s;
  }();
  auto m = S.find(monomer);
  if (m == S.end()) return nullptr;
  auto it = m->second.find(code);
  return it == m->second.end() ? nullptr : &it->second;
}
inline const char* unknownToken(int monomer) { return monomer == PROTEIN ? "X" : monomer == RNA ? "RNA_X" : "DNA_X"; }

// chemistry/fragments.FAMILY_TABLE: _chem_comp.type -> (monomer, first port, second port); "" is no port
struct Family { int monomer; std::string first, second; };
inline const Family* familyOfType(const std::string& type) {
  static const std::map<std::string, Family> F = [] {
    std::map<std::string, Family> f;
    for (auto t : {"L-PEPTIDE LINKING", "D-PEPTIDE LINKING", "PEPTIDE LINKING"}) f[t] = {PROTEIN, "N", "C"};
    for (auto t : {"L-PEPTIDE NH3 AMINO TERMINUS", "D-PEPTIDE NH3 AMINO TERMINUS"}) f[t] = {PROTEIN, "", "C"};
    for (auto t : {"L-PEPTIDE COOH CARBOXY TERMINUS", "D-PEPTIDE COOH CARBOXY TERMINUS"}) f[t] = {PROTEIN, "N", ""};
    for (auto t : {"L-BETA-PEPTIDE, C-GAMMA LINKING", "D-BETA-PEPTIDE, C-GAMMA LINKING"}) f[t] = {PROTEIN, "N", "CG"};
    for (auto t : {"L-GAMMA-PEPTIDE, C-DELTA LINKING", "D-GAMMA-PEPTIDE, C-DELTA LINKING"}) f[t] = {PROTEIN, "N", "CD"};
    for (auto t : {"DNA LINKING", "L-DNA LINKING"}) f[t] = {DNA, "P", "O3'"};
    for (auto t : {"RNA LINKING", "L-RNA LINKING"}) f[t] = {RNA, "P", "O3'"};
    f["DNA OH 5 PRIME TERMINUS"] = {DNA, "", "O3'"};
    f["DNA OH 3 PRIME TERMINUS"] = {DNA, "P", ""};
    f["RNA OH 5 PRIME TERMINUS"] = {RNA, "", "O3'"};
    f["RNA OH 3 PRIME TERMINUS"] = {RNA, "P", ""};
    return f;
  }();
  auto it = F.find(type);
  return it == F.end() ? nullptr : &it->second;
}

// model/layout.OFOLD_LAYOUT
inline const char* centreNameC(int monomer) { return monomer == PROTEIN ? "CA" : monomer == RNA || monomer == DNA ? "C1'" : ""; }
inline std::string centreName(int monomer) { return centreNameC(monomer); }
inline std::array<const char*, 3> frameNamesC(int monomer) {
  if (monomer == PROTEIN) return {"N", "CA", "C"};
  if (monomer == RNA || monomer == DNA) return {"C1'", "C3'", "C4'"};
  return {"", "", ""};
}
inline std::array<std::string, 3> frameNames(int monomer) {
  auto c = frameNamesC(monomer);
  return {c[0], c[1], c[2]};
}
inline const char* representativeNameC(int token, int monomer) {
  const std::string& n = tokens()[token];
  if (n == "G") return "CA";
  if (n == "RNA_A" || n == "RNA_G" || n == "DNA_A" || n == "DNA_G") return "C4";
  if (n == "RNA_C" || n == "RNA_U" || n == "DNA_C" || n == "DNA_T") return "C2";
  return monomer == PROTEIN ? "CB" : monomer == RNA || monomer == DNA ? "C1'" : "";
}
inline std::string representativeName(int token, int monomer) { return representativeNameC(token, monomer); }
// _DENSE: each standard component's atom slots
inline const std::vector<std::string>* denseSlots(const std::string& code) {
  static const std::map<std::string, std::vector<std::string>> D = [] {
    const std::vector<std::string> nuc = {"OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'"};
    auto with = [&](std::vector<std::string> tail) { std::vector<std::string> v = nuc; v.insert(v.end(), tail.begin(), tail.end()); return v; };
    std::map<std::string, std::vector<std::string>> d = {
      {"ALA", {"N", "CA", "C", "O", "CB", "OXT"}},
      {"ARG", {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "OXT"}},
      {"ASN", {"N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", "OXT"}},
      {"ASP", {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", "OXT"}},
      {"CYS", {"N", "CA", "C", "O", "CB", "SG", "OXT"}},
      {"GLN", {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", "OXT"}},
      {"GLU", {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "OXT"}},
      {"GLY", {"N", "CA", "C", "O", "OXT"}},
      {"HIS", {"N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", "OXT"}},
      {"ILE", {"N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", "OXT"}},
      {"LEU", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "OXT"}},
      {"LYS", {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "OXT"}},
      {"MET", {"N", "CA", "C", "O", "CB", "CG", "SD", "CE", "OXT"}},
      {"PHE", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OXT"}},
      {"PRO", {"N", "CA", "C", "O", "CB", "CG", "CD", "OXT"}},
      {"SER", {"N", "CA", "C", "O", "CB", "OG", "OXT"}},
      {"THR", {"N", "CA", "C", "O", "CB", "OG1", "CG2", "OXT"}},
      {"TRP", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2", "OXT"}},
      {"TYR", {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "OXT"}},
      {"VAL", {"N", "CA", "C", "O", "CB", "CG1", "CG2", "OXT"}},
      {"UNK", {"N", "CA", "C", "O", "CB", "CG", "OXT"}}};
    d["A"] = with({"O2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"});
    d["C"] = with({"O2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"});
    d["G"] = with({"O2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"});
    d["U"] = with({"O2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"});
    d["DA"] = with({"C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"});
    d["DC"] = with({"C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"});
    d["DG"] = with({"C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"});
    d["DT"] = with({"C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C7", "C6"});
    d["N"] = with({"O2'", "C1'"});
    d["DN"] = with({"C1'"});
    return d;
  }();
  auto it = D.find(code);
  return it == D.end() ? nullptr : &it->second;
}

// processor._MSA_TOKEN_ALIASES
inline const std::array<int, NUM_TOKENS>& aliasTable() {
  static const std::array<int, NUM_TOKENS> A = [] {
    std::array<int, NUM_TOKENS> a{};
    for (int i = 0; i < NUM_TOKENS; ++i) a[i] = i;
    a[tok("B")] = tok("D"); a[tok("Z")] = tok("E"); a[tok("U")] = tok("C"); a[tok("J")] = tok("X"); a[tok("O")] = tok("X");
    return a;
  }();
  return A;
}
inline int alias(int t) {
  if (t < 0 || t >= NUM_TOKENS) throw std::out_of_range("OFold: token index out of range");
  return aliasTable()[(size_t)t];
}
// _DECODE: encode_sequence over all 128 ASCII codes for one monomer type (row 0: every code <unk>)
inline const std::array<std::array<int, 128>, 4>& decodeTable() {
  static const std::array<std::array<int, 128>, 4> D = [] {
    std::array<std::array<int, 128>, 4> d{};
    for (auto& row : d) row.fill(tok("<unk>"));
    const std::string nucleic = "NRYSWKMBDHVIX";
    for (int m = 1; m <= 3; ++m) {
      for (char s : std::string("|.*-?")) d[m][(int)s] = tok(std::string(1, s));
      if (m == PROTEIN) for (char c : std::string("ACDEFGHIKLMNPQRSTVWYXZBJUO")) d[m][(int)c] = tok(std::string(1, c));
      else {
        const std::string pre = m == RNA ? "RNA_" : "DNA_";
        for (char c : (m == RNA ? std::string("ACGU") : std::string("ACGT")) + nucleic) d[m][(int)c] = tok(pre + c);
        if (m == RNA) d[m][(int)'T'] = tok("RNA_U"); else d[m][(int)'U'] = tok("DNA_T");
      }
    }
    return d;
  }();
  return D;
}
inline const std::array<std::array<int, 128>, 4>& decodeAliasedTable() {
  static const std::array<std::array<int, 128>, 4> DA = [] {
    std::array<std::array<int, 128>, 4> da = decodeTable();
    const auto& al = aliasTable();
    for (int m = 0; m < 4; ++m) for (int c = 0; c < 128; ++c) da[m][c] = al[da[m][c]];
    return da;
  }();
  return DA;
}
inline int decode(int monomer, int letter) {
  if (monomer < 0 || monomer >= 4) throw std::out_of_range("OFold: monomer type out of range");
  if (letter < 0 || letter >= 128) throw std::runtime_error("OFold: an alignment holds a character outside ASCII");
  return decodeTable()[(size_t)monomer][(size_t)letter];
}

// folding_input.h isCifPath, which is downstream of this header
inline bool cifPath(std::string lower) {
  for (auto& c : lower) c = (char)std::tolower((unsigned char)c);
  auto ends = [&](const std::string& s) { return lower.size() >= s.size() && lower.compare(lower.size() - s.size(), s.size(), s) == 0; };
  for (const char* ext : {".gz", ".zst", ".xz"}) if (ends(ext)) { lower.resize(lower.size() - std::strlen(ext)); break; }
  return ends(".cif") || ends(".mmcif");
}

// ---------------------------------------------------------------- the input, as AlphaFold 3's fold input has it
struct Template { std::string mmcif; std::vector<std::pair<int, int>> map; };   // query -> template residue, a dict's order
struct Chain {
  std::string kind, id;                 // protein / rna / dna / ligand
  std::vector<std::string> codes;       // to_ccd_sequence(), or a ligand's ccdCodes
  bool smiles = false;
  bool hasUnpaired = false, hasPaired = false;
  std::string unpaired, paired;
  std::vector<Template> templates;
  bool cyclic = false;                  // head to tail: its relative offset wraps at its residue count (cyclic.h)
};
struct AtomKey { std::string chain; int residue; std::string atom; };
inline bool operator<(const AtomKey& a, const AtomKey& b) { return std::tie(a.chain, a.residue, a.atom) < std::tie(b.chain, b.residue, b.atom); }
struct Input { std::vector<Chain> chains; std::vector<std::pair<AtomKey, AtomKey>> bonds; std::string userCcd; bool hasSeed = false; double seed = 0; };

inline std::vector<std::string> polymerCodes(const std::string& kind, const std::string& sequence) {
  static const std::map<char, std::string> three = {{'A', "ALA"}, {'R', "ARG"}, {'N', "ASN"}, {'D', "ASP"}, {'C', "CYS"},
    {'Q', "GLN"}, {'E', "GLU"}, {'G', "GLY"}, {'H', "HIS"}, {'I', "ILE"}, {'L', "LEU"}, {'K', "LYS"}, {'M', "MET"},
    {'F', "PHE"}, {'P', "PRO"}, {'S', "SER"}, {'T', "THR"}, {'W', "TRP"}, {'Y', "TYR"}, {'V', "VAL"}};
  std::vector<std::string> out;
  for (char c : sequence) {
    if (kind == "protein") { auto it = three.find(c); out.push_back(it == three.end() ? "UNK" : it->second); }
    else if (kind == "rna") out.push_back(std::string("ACGU").find(c) != std::string::npos ? std::string(1, c) : "N");
    else out.push_back(std::string("ACGT").find(c) != std::string::npos ? std::string("D") + c : "DN");
  }
  return out;
}

// an AlphaFold 3 job (the alphafold3 dialect), read as folding_input.Input.from_json reads it: chains in the file's
// order, each id of an entry a chain
inline Input inputFromJob(const std::string& text) {
  // (NOT the page's jobFromJson: it refuses what AlphaFold 3's reader takes - a Z or B in a protein sequence is UNK there)
  Json parsed = parseJobJson(text);
  const Json* job = parsed.isArray() ? (parsed.a.empty() ? nullptr : &parsed.a[0]) : &parsed;
  if (!job || !job->isObject()) throw std::runtime_error("OFold: the job is not a JSON object");
  const Json* dialect = job->get("dialect");
  if (Json::absent(dialect) || !dialect->isString() || dialect->s != "alphafold3")
    throw std::runtime_error("OFold reads an AlphaFold 3 job in the alphafold3 dialect (\"dialect\": \"alphafold3\")");
  // (`version` was read as absent: a job of a dialect version this reader does not know was folded under version 1's
  //  rules and nothing said so. job.h's jobFromJson refuses it for every other family, in these words. A job without a
  //  version is still read - this reader has always taken one, and job.h's both-or-neither rule is the page's, not its)
  if (const Json* v = job->get("version"); !Json::absent(v)) {
    const double n = jsToNumber(v);
    static const std::vector<double> KNOWN = {1, 2, 3, 4};
    if (std::find(KNOWN.begin(), KNOWN.end(), n) == KNOWN.end())
      throw std::runtime_error("OFold: version " + jsString(v) + " of the alphafold3 dialect is not one this reader reads (1, 2, 3, 4)");
  }
  Input in;
  if (!Json::absent(job->get("userCCDPath")))
    throw std::runtime_error("OFold: userCCDPath is not read - inline it as userCCD");
  // (the three fields af3_export.h's readResidueNumbering gate reads, which every other AF3-lineage entrypoint calls
  //  and this one does not: read as absent, a prepare-input job's own residue numbers were dropped - the port numbered
  //  its residues 1..n and wrote pdb.template with them - and its backbone links became declared bonds. This reader
  //  cannot honour them, so it refuses them by name; --annotated-topology and --prepared are refused the same way)
  for (const char* field : {"residueNumbering", "modelResidueNumbering"})
    if (!Json::absent(job->get(field)))
      throw std::runtime_error(std::string("OFold: ") + field + " is not read - this featuriser numbers a chain's residues 1..n");
  if (!Json::absent(job->get("_bondsAreTopology")))
    throw std::runtime_error("_bondsAreTopology is reserved for prepare-input; use its featurise-flags.json");
  if (const Json* u = job->get("userCCD"); !Json::absent(u)) {
    if (!u->isString()) throw std::runtime_error("OFold: userCCD must be mmCIF text");
    in.userCcd = u->s;
  }
  const auto userCodes = in.userCcd.empty() ? std::vector<std::string>() : userCcdCodes(in.userCcd);
  if (const Json* list = job->get("constraints"); !Json::absent(list)) {
    if (!list->isArray()) throw std::runtime_error("OFold: constraints must be a list");
    if (!list->a.empty()) throw std::runtime_error("OFold: constraints are not supported");
  }
  // (af3x's crosslinks, which every other family featurises as a bridge ligand bonded to its two residues - job.h: read
  //  as absent here, the job folded without the bridge and nothing said so)
  if (const Json* list = job->get("crosslinks"); !Json::absent(list)) {
    if (!list->isArray()) throw std::runtime_error("OFold: crosslinks must be a list");
    if (!list->a.empty()) throw std::runtime_error("OFold: crosslinks are not supported");
  }
  if (const Json* seeds = job->get("modelSeeds"); !Json::absent(seeds)) {
    const Json* first = seeds->isArray() ? (seeds->a.empty() ? nullptr : &seeds->a[0]) : seeds;
    if (first) {
      // (a seed may be written as text, "42", as FoldBench's jobs do and every other family reads)
      const double s = first->isNumber() ? first->n : first->isString() && !trimWs(first->s).empty() ? jsToNumber(first) : -1;
      if (!jsIsInteger(s) || s < 0) throw std::runtime_error("OFold: modelSeeds must be whole numbers from 0");
      in.hasSeed = true; in.seed = s;
    }
  }
  auto str = [](const Json* v) { return v && v->isString() ? v->s : std::string(); };
  const Json* sequences = job->get("sequences");
  if (Json::absent(sequences) || !sequences->isArray() || sequences->a.empty())
    throw std::runtime_error("OFold: the job lists no sequences");
  std::set<std::string> seenIds;
  // each entry's ids, with whether the entry is itself cyclic: the copies rule below needs that grouping, and
  // in.chains no longer carries it once an entry's ids have each become a chain
  std::vector<std::pair<std::vector<std::string>, bool>> entryIds;
  for (auto& entry : sequences->a) {
    if (!entry.isObject() || entry.o.size() != 1)
      throw std::runtime_error("OFold: each entry of `sequences` is an object with one key (protein, rna, dna or ligand)");
    const std::string kind = entry.o[0].first;
    if (kind != "protein" && kind != "rna" && kind != "dna" && kind != "ligand")
      throw std::runtime_error("OFold: a sequence of kind " + kind + " (protein, rna, dna and ligand are AlphaFold 3's)");
    if (!entry.o[0].second.isObject()) throw std::runtime_error("OFold: the " + kind + " entry is not an object");
    const Json& body = entry.o[0].second;
    // (a field this reader does not know was dropped without a word: count: 3 folded one copy, "modification" for
    //  "modifications" folded the plain residue, "cyclic": true on a ligand went nowhere. job.h's checkKeys refuses
    //  each for every other family, in this sentence, and these are its lists - but for templates on RNA and DNA, which
    //  this port does read, and the alignment fields on them, where an empty one asks for none and is held to that below)
    {
      static const std::map<std::string, std::vector<std::string>> ALLOWED = {
        {"protein", {"id", "sequence", "modifications", "description", "unpairedMsa", "unpairedMsaPath", "pairedMsa",
                     "pairedMsaPath", "templates", "proteinContext", "cyclic"}},
        {"rna", {"id", "sequence", "modifications", "description", "unpairedMsa", "unpairedMsaPath", "pairedMsa",
                 "pairedMsaPath", "templates", "cyclic"}},
        {"dna", {"id", "sequence", "modifications", "description", "unpairedMsa", "unpairedMsaPath", "pairedMsa",
                 "pairedMsaPath", "templates", "cyclic"}},
        {"ligand", {"id", "ccdCodes", "smiles", "description"}}};
      const auto& allowed = ALLOWED.at(kind);
      for (const auto& [k, v] : body.o)
        if (std::find(allowed.begin(), allowed.end(), k) == allowed.end()) {
          std::string list;
          for (auto& a : allowed) list += (list.empty() ? "" : ", ") + a;
          throw std::runtime_error("OFold: sequences[" + std::to_string(&entry - sequences->a.data()) + "] (" + kind + "): " + k
                                   + " is not a field of this entry - OFold takes " + list);
        }
    }
    std::vector<std::string> ids;
    const Json* id = body.get("id");
    if (id && id->isArray()) for (auto& v : id->a) ids.push_back(str(&v));
    else ids.push_back(str(id));
    if (ids.empty()) throw std::runtime_error("OFold: a " + kind + " entry has no id");
    for (auto& cid : ids) {
      if (cid.empty()) throw std::runtime_error("OFold: a " + kind + " entry has no id");
      if (!seenIds.insert(cid).second) throw std::runtime_error("OFold: chain id " + cid + " is used twice");
    }
    Chain proto;
    proto.kind = kind;
    if (kind == "ligand") {
      if (!Json::absent(body.get("smiles")))
        throw std::runtime_error("OFold: SMILES ligands are not ported (OFold embeds them with its own RDKit pipeline, "
                                 "chemistry/smiles.py); give the ligand by CCD code");
      const Json* codes = body.get("ccdCodes");
      if (codes && codes->isArray()) for (auto& c : codes->a) proto.codes.push_back(str(&c));
      else proto.codes.push_back(str(codes));
      if (proto.codes.empty() || std::any_of(proto.codes.begin(), proto.codes.end(), [](auto& c) { return c.empty(); }))
        throw std::runtime_error("OFold: a ligand needs ccdCodes (a CCD code each)");
    } else {
      if (const Json* cyc = body.get("cyclic"); !Json::absent(cyc)) {
        if (cyc->kind != Json::Bool) throw std::runtime_error("OFold: cyclic must be boolean");
        proto.cyclic = cyc->b;
      }
      // (a cropped chain's full sequence, which this featuriser has no ESM trunk to read: dropped without a word, so a
      //  job that asked for the context - a malformed one included, which job.h's readProteinContext refuses - was
      //  featurised as the crop alone. bioemu2_features.h refuses it by name, as here)
      if (!Json::absent(body.get("proteinContext")))
        throw std::runtime_error("OFold: proteinContext is not supported");
      // (an alignment named by a path, which job.h reads from beside the job: read as absent here, the chain folded
      //  from its sequence alone and nothing said so - a path to no file passed too. An empty path asks for none, as there)
      for (const std::string field : {std::string("unpairedMsa"), std::string("pairedMsa")})
        if (const Json* path = body.get(field + "Path"); !Json::absent(path)) {
          if (!path->isString()) throw std::runtime_error("OFold: " + field + "Path must be a string");
          if (!trimWs(path->s).empty())
            throw std::runtime_error("OFold: " + field + "Path is not read - inline the alignment as " + field
                                     + (kind == "protein" ? ", or give it with --a3m" : ""));
        }
      const std::string sequence = str(body.get("sequence"));
      if (sequence.empty()) throw std::runtime_error("OFold: the " + kind + " chain " + ids[0] + " has no sequence");
      proto.codes = polymerCodes(kind, sequence);
      if (const Json* mods = body.get("modifications"); !Json::absent(mods)) {
        if (!mods->isArray()) throw std::runtime_error("OFold: modifications must be a list");
        std::set<int> seenModPos;
        for (auto& m : mods->a) {
          if (!m.isObject()) throw std::runtime_error("OFold: each modification must be a JSON object");
          const Json* code = m.get(kind == "protein" ? "ptmType" : "modificationType");
          const Json* at = m.get(kind == "protein" ? "ptmPosition" : "basePosition");
          if (!at || !at->isNumber() || !jsIsInteger(at->n) || at->n < 1 || at->n > (double)proto.codes.size())
            throw std::runtime_error("OFold: modification " + str(code) + " at " +
                                     (at && at->isNumber() ? jsNumber(at->n) : std::string("NaN")) + " is not a residue of its chain");
          const double p = at->n;
          const std::string c = str(code);
          if (c.empty()) throw std::runtime_error("OFold: modification at " + jsNumber(p) + " has no CCD code");
          if (!seenModPos.insert((int)p).second)
            throw std::runtime_error("OFold: two modifications on residue " + jsNumber(p) + " of chain " + ids[0]);
          if (const auto problem = modificationProblem({c, p}, sequence, userCodes, kind))
            throw std::runtime_error("OFold: " + *problem);
          proto.codes[(size_t)p - 1] = upper(trimWs(c));
        }
      }
      if (const Json* u = body.get("unpairedMsa"); !Json::absent(u)) {
        if (!u->isString()) throw std::runtime_error("OFold: unpairedMsa must be a string");
        // (a DNA chain carries no alignment in AlphaFold 3's input, so the profile never reads one: type-checked here
        //  and then dropped, the chain folded from its sequence and nothing said. job.h refuses the field on a DNA
        //  entry and BioEmu2 a supplied one; an empty one asks for none, as on a protein)
        if (kind == "dna" && !trimWs(u->s).empty())
          throw std::runtime_error("OFold: unpairedMsa on the DNA chain " + ids[0] + " is not read (an alignment is a protein or RNA chain's)");
        proto.hasUnpaired = true; proto.unpaired = u->s;
      }
      if (const Json* p = body.get("pairedMsa"); !Json::absent(p)) {
        if (!p->isString()) throw std::runtime_error("OFold: pairedMsa must be a string");
        // (...and a paired one is read for a protein chain alone)
        if (kind != "protein" && !trimWs(p->s).empty())
          throw std::runtime_error("OFold: pairedMsa on the " + std::string(kind == "dna" ? "DNA" : "RNA") + " chain " + ids[0]
                                   + " is not read (a paired alignment is a protein chain's)");
        proto.hasPaired = true; proto.paired = p->s;
      }
      if (const Json* ts = body.get("templates"); !Json::absent(ts)) {
        if (!ts->isArray()) throw std::runtime_error("OFold: templates must be a list");
        for (auto& t : ts->a) {
          if (!t.isObject()) throw std::runtime_error("OFold: each template must be a JSON object");
          const Json* mmcif = t.get("mmcif");
          if (Json::absent(mmcif) || !mmcif->isString())
            throw std::runtime_error("OFold: a template needs an inline mmcif string");
          Template tm;
          tm.mmcif = mmcif->s;
          const Json *q = t.get("queryIndices"), *s = t.get("templateIndices");
          if (Json::absent(q) || Json::absent(s) || !q->isArray() || !s->isArray() || q->a.size() != s->a.size())
            throw std::runtime_error("OFold: a template needs queryIndices and templateIndices, two lists of one length");
          std::unordered_map<int, size_t> posIdx;
          posIdx.reserve(q->a.size() * 2 + 1);
          tm.map.reserve(q->a.size());
          for (size_t k = 0; k < q->a.size(); ++k) {
            const Json &qv = q->a[k], &sv = s->a[k];
            if (!qv.isNumber() || !sv.isNumber() || !jsIsInteger(qv.n) || !jsIsInteger(sv.n) ||
                qv.n < 0 || qv.n > INT32_MAX || sv.n < 0 || sv.n > INT32_MAX)
              throw std::runtime_error("OFold: template queryIndices and templateIndices must hold whole numbers from 0");
            const int qi = (int)qv.n, si = (int)sv.n;
            auto [it, ins] = posIdx.emplace(qi, tm.map.size());
            if (ins) tm.map.push_back({qi, si}); else tm.map[it->second].second = si;
          }
          proto.templates.push_back(tm);
        }
      }
    }
    for (auto& cid : ids) { Chain c = proto; c.id = cid; in.chains.push_back(c); }
    entryIds.push_back({ids, proto.cyclic});
  }
  // cyclicChains (job.h's rule): polymer chains by id
  if (const Json* list = job->get("cyclicChains"); !Json::absent(list)) {
    if (!list->isArray()) throw std::runtime_error("OFold: cyclicChains is a list of chain ids");
    std::vector<std::string> named;
    for (auto& v : list->a) {
      if (!v.isString()) throw std::runtime_error("OFold: cyclicChains: chain id " + jsString(&v) + " is not a string");
      auto it = std::find_if(in.chains.begin(), in.chains.end(), [&](const Chain& c) { return c.id == v.s; });
      if (it == in.chains.end()) throw std::runtime_error("OFold: cyclicChains names no chain of this job (" + str(&v) + ")");
      if (it->kind == "ligand") throw std::runtime_error("OFold: cyclicChains: chain " + v.s + " is a ligand; only a protein, RNA or DNA chain can be cyclic");
      it->cyclic = true;
      if (std::find(named.begin(), named.end(), v.s) == named.end()) named.push_back(v.s);
    }
    // copies of one entry fold alike: naming some of an entry's ids and not the others would fold two chains of one
    // entity, with one sequence and one alignment row, under different topology
    for (auto& [ids, entryCyclic] : entryIds) {
      int hits = 0;
      for (auto& id : ids) hits += std::find(named.begin(), named.end(), id) != named.end();
      if (hits == 0 || entryCyclic || hits == (int)ids.size()) continue;
      std::string all;
      for (auto& id : ids) all += (all.empty() ? "" : ", ") + id;
      throw std::runtime_error("OFold: cyclicChains names some of the copies " + all + " and not the others; copies of one "
                               "entry fold alike - name every copy, or give the cyclic chain its own entry");
    }
  }
  // covalent_bond_pairs: the declared bonds but the coordination ones (bondedAtomTypes metalc)
  const Json* pairs = job->get("bondedAtomPairs");
  const Json* types = job->get("bondedAtomTypes");
  if (!Json::absent(pairs) && !pairs->isArray())
    throw std::runtime_error("OFold: bondedAtomPairs must be a list");
  const size_t pairCount = Json::absent(pairs) ? 0 : pairs->a.size();
  if (!Json::absent(types)) {
    if (!types->isArray() || types->a.size() != pairCount)
      throw std::runtime_error("OFold: bondedAtomTypes must match bondedAtomPairs");
    for (const auto& v : types->a) {
      if (!v.isString() || (v.s != "covale" && v.s != "metalc"))
        throw std::runtime_error("OFold: bondedAtomTypes entries must be \"covale\" or \"metalc\"");
    }
  }
  // (bondedAtomOrders, the sibling of bondedAtomTypes above: not read at all here, so a list of the wrong length or
  //  holding a word that is no bond order featurised without a murmur. An order changes no feature of this port - it is
  //  publication metadata, as job.h's validateTypedBonds says - but a job that states one wrongly is a job to refuse,
  //  which job.h and bioemu2_features.h both do, in these words)
  if (const Json* orders = job->get("bondedAtomOrders"); !Json::absent(orders)) {
    if (!orders->isArray() || orders->a.size() != pairCount)
      throw std::runtime_error("OFold: bondedAtomOrders must match bondedAtomPairs");
    for (const auto& v : orders->a) {
      if (!v.isString()) throw std::runtime_error("OFold: bondedAtomOrders: a value that is not a string");
      std::string folded = v.s;
      for (auto& c : folded) c = (char)std::tolower((unsigned char)c);
      if (!bondOrders().count(folded))
        throw std::runtime_error("OFold: bondedAtomOrders: \"" + v.s + "\" is not one of sing, doub, trip, quad, arom, delo, pi, poly, ? or .");
    }
  }
  if (!Json::absent(pairs)) {
    for (size_t i = 0; i < pairs->a.size(); ++i) {
      const Json& pair = pairs->a[i];
      if (!pair.isArray() || pair.a.size() != 2)
        throw std::runtime_error("OFold: bondedAtomPairs[" + std::to_string(i) + "] must be a pair of atoms");
      auto end = [&](const Json& e) {
        if (!e.isArray() || e.a.size() != 3 || !e.a[0].isString() || !e.a[2].isString() ||
            !e.a[1].isNumber() || !jsIsInteger(e.a[1].n) || e.a[1].n < 1 || e.a[1].n > INT32_MAX)
          throw std::runtime_error("OFold: bondedAtomPairs[" + std::to_string(i) + "] atom must be [chain, residue, atom]");
        return AtomKey{e.a[0].s, (int)e.a[1].n, e.a[2].s};
      };
      AtomKey a = end(pair.a[0]), b = end(pair.a[1]);
      if (!Json::absent(types) && types->a[i].s == "metalc") continue;
      in.bonds.push_back({std::move(a), std::move(b)});
    }
  }
  return in;
}

// ---------------------------------------------------------------- the CCD: the job's userCCD, then --ccd, else the RCSB
struct CcdSource {
  std::map<std::string, std::string> user;
  std::string file;
  explicit CcdSource(const Args& args) : file(args.option("ccd")) {}
  void addUser(const std::string& text) {
    for (const auto& block : splitCifDataBlocks(text)) {
      std::string code = cifValue(block, "_chem_comp.id");
      if (code.empty()) {
        size_t p = 0;
        while (p < block.size() && (block[p] == ' ' || block[p] == '\t')) ++p;
        if (block.size() >= p + 5) {
          const size_t nl = block.find('\n', p);
          const size_t end = nl == std::string::npos ? block.size() : nl;
          code = trimWs(block.substr(p + 5, end - (p + 5)));
        }
      }
      if (!code.empty()) user[upper(trimWs(code))] = block;
    }
  }
  std::string text(const std::string& code) const {
    auto it = user.find(upper(trimWs(code)));
    if (it != user.end()) return it->second;
    return file.empty() ? ccdText(code) : ccdFileText(file, code);
  }
};

// one component's dictionary entry, as the JAX side reads decoded_ccd's dict
struct Entry {
  std::string code, type;             // type upper-cased
  std::vector<std::string> parents;   // mon_nstd_parent_comp_id, ? and . dropped
  std::vector<std::string> names, symbols;
  std::vector<bool> leaving;
  std::vector<double> charge;
  std::vector<std::pair<std::string, std::string>> bonds;
  bool hasRef = false;
  std::vector<std::array<double, 3>> ref;
};
inline bool pythonFloat(const std::string& raw, double& out) {
  const char* p = raw.data();
  const char* end = p + raw.size();
  auto isTrim = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  while (p < end && isTrim(*p)) ++p;
  while (end > p && isTrim(end[-1])) --end;
  if (p == end) return false;
  const char* const start = p;
  // (Python's float(): digits with single underscores between them, or nan / inf / infinity in any case)
  const bool negative = *p == '-';
  if (*p == '+' || negative) ++p;
  if (p == end) return false;
  const size_t rem = (size_t)(end - p);
  auto ieq = [](const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
      if ((char)std::tolower((unsigned char)a[i]) != b[i]) return false;
    return true;
  };
  if (rem == 3 && ieq(p, "nan", 3)) { out = std::nan(""); return true; }
  if ((rem == 3 && ieq(p, "inf", 3)) || (rem == 8 && ieq(p, "infinity", 8))) { out = negative ? -INFINITY : INFINITY; return true; }
  bool hasUnderscore = false;
  auto scanDigits = [&](const char*& q) -> bool {
    if (q >= end || *q < '0' || *q > '9') return false;
    ++q;
    while (q < end) {
      if (*q >= '0' && *q <= '9') { ++q; }
      else if (*q == '_' && q + 1 < end && q[1] >= '0' && q[1] <= '9') { hasUnderscore = true; q += 2; }
      else break;
    }
    return true;
  };
  const char* q = p;
  if (*q == '.') {
    ++q;
    if (!scanDigits(q)) return false;
  } else {
    if (!scanDigits(q)) return false;
    if (q < end && *q == '.') {
      ++q;
      if (q < end && *q >= '0' && *q <= '9') scanDigits(q);
    }
  }
  if (q < end && (*q == 'e' || *q == 'E')) {
    ++q;
    if (q < end && (*q == '+' || *q == '-')) ++q;
    if (!scanDigits(q)) return false;
  }
  if (q != end) return false;
  const size_t len = (size_t)(end - start);
  if (!hasUnderscore) {
#if !defined(__APPLE__) && defined(__cpp_lib_to_chars)
    const char* const fcStart = *start == '+' ? start + 1 : start;
    double val = 0.0;
    auto res = std::from_chars(fcStart, end, val);
    if (res.ec == std::errc{} && res.ptr == end) {
      out = val;
      return true;
    }
#endif
    if (len < 64) {
      char buf[64];
      std::memcpy(buf, start, len);
      buf[len] = '\0';
      out = std::strtod(buf, nullptr);
      return true;
    }
  }
  std::string digits;
  digits.reserve(len);
  for (const char* s = start; s < end; ++s) if (*s != '_') digits += *s;
  out = std::strtod(digits.c_str(), nullptr);
  return true;
}
inline Entry parseEntry(const std::string& code, const std::string& text) {
  Entry d;
  d.code = code;
  const CifLoop comp = loopOf(text, "_chem_comp");
  auto compValue = [&](const std::string& name) {
    for (size_t i = 0; i < comp.columns.size(); ++i)
      if (comp.columns[i] == name && !comp.rows.empty()) return comp.rows[0][i];
    return std::string("?");
  };
  d.type = upper(trimWs(compValue("type")));
  {
    const std::string p = trimWs(compValue("mon_nstd_parent_comp_id"));
    if (!p.empty() && p != "?" && p != ".") d.parents.push_back(p);
  }
  const CifLoop atoms = loopOf(text, "_chem_comp_atom");
  auto col = [&](const CifLoop& l, const std::string& name) {
    for (size_t i = 0; i < l.columns.size(); ++i) if (l.columns[i] == name) return (int)i;
    return -1;
  };
  const int cName = col(atoms, "atom_id"), cSym = col(atoms, "type_symbol"), cLeave = col(atoms, "pdbx_leaving_atom_flag"),
            cCharge = col(atoms, "charge");
  if (cName < 0 || cSym < 0) throw std::runtime_error("OFold: " + code + "'s dictionary entry lists no atoms");
  d.names.reserve(atoms.rows.size());
  d.symbols.reserve(atoms.rows.size());
  d.leaving.reserve(atoms.rows.size());
  d.charge.reserve(atoms.rows.size());
  for (auto& row : atoms.rows) {
    d.names.push_back(trimWs(row[cName]));
    d.symbols.push_back(row[cSym]);
    d.leaving.push_back(cLeave >= 0 && row[cLeave] == "Y");
    const std::string& q = cCharge < 0 ? std::string("?") : row[cCharge];
    double v = 0;
    if (cCharge >= 0 && q != "?" && q != ".") {
      if (!pythonFloat(q, v) || !std::isfinite(v)) throw std::runtime_error("OFold: " + code + ": atom charge " + q + " is not a number");
    }
    d.charge.push_back(v);
  }
  // definitions._draft: the first conformer kind every atom states in full
  static const char* const COORD_FIELDS[2][3] = {
    {"pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"},
    {"model_Cartn_x", "model_Cartn_y", "model_Cartn_z"}
  };
  for (int fi = 0; fi < 2; ++fi) {
    int c[3];
    bool ok = true;
    for (int a = 0; a < 3; ++a) {
      c[a] = col(atoms, COORD_FIELDS[fi][a]);
      if (c[a] < 0) ok = false;
    }
    if (!ok) continue;
    std::vector<std::array<double, 3>> xyz;
    xyz.reserve(atoms.rows.size());
    for (auto& row : atoms.rows) {
      std::array<double, 3> p{};
      for (int a = 0; a < 3 && ok; ++a) ok = pythonFloat(row[c[a]], p[a]) && std::isfinite(p[a]);
      if (!ok) break;
      xyz.push_back(p);
    }
    if (ok) { d.ref = std::move(xyz); d.hasRef = true; break; }
  }
  const CifLoop bonds = loopOf(text, "_chem_comp_bond");
  const int b1 = col(bonds, "atom_id_1"), b2 = col(bonds, "atom_id_2");
  if (b1 >= 0 && b2 >= 0) {
    d.bonds.reserve(bonds.rows.size());
    for (auto& row : bonds.rows) d.bonds.push_back({trimWs(row[b1]), trimWs(row[b2])});
  }
  return d;
}

inline int atomicNumber(const std::string& symbol, const std::string& code) {
  static const std::array<std::array<int, 27>, 27> ELEM_LUT = [] {
    std::array<std::array<int, 27>, 27> t{};
    const auto& table = elementSymbols();
    for (size_t i = 0; i < table.size(); ++i) {
      const std::string& e = table[i];
      if (e.size() == 1 && e[0] >= 'A' && e[0] <= 'Z') t[(unsigned char)(e[0] - 'A' + 1)][0] = (int)i + 1;
      else if (e.size() == 2 && e[0] >= 'A' && e[0] <= 'Z' && e[1] >= 'A' && e[1] <= 'Z')
        t[(unsigned char)(e[0] - 'A' + 1)][(unsigned char)(e[1] - 'A' + 1)] = (int)i + 1;
    }
    t['D' - 'A' + 1][0] = 1;
    t['T' - 'A' + 1][0] = 1;
    return t;
  }();
  size_t a = 0, b = symbol.size();
  while (a < b && std::isspace((unsigned char)symbol[a])) ++a;
  while (b > a && std::isspace((unsigned char)symbol[b - 1])) --b;
  const size_t len = b - a;
  if (len == 1 || len == 2) {
    const int c0 = std::toupper((unsigned char)symbol[a]);
    if (c0 >= 'A' && c0 <= 'Z') {
      if (len == 1) {
        const int z = ELEM_LUT[c0 - 'A' + 1][0];
        if (z) return z;
      } else {
        const int c1 = std::toupper((unsigned char)symbol[a + 1]);
        if (c1 >= 'A' && c1 <= 'Z') {
          const int z = ELEM_LUT[c0 - 'A' + 1][c1 - 'A' + 1];
          if (z) return z;
        }
      }
    }
  }
  std::string s = upper(trimWs(symbol));
  if (s == "D" || s == "T") return 1;
  const auto& table = elementSymbols();
  for (size_t i = 0; i < table.size(); ++i) if (table[i] == s) return (int)i + 1;
  throw std::runtime_error("OFold: " + code + " has an atom of element " + symbol + ", which OFold cannot encode");
}

// data/tokenization.token_classes for one component: (monomer, token, encoding)
inline std::tuple<int, int, int> tokenClass(const std::string& code, const Entry* d, int chainMonomer) {
  const Family* fam = d ? familyOfType(d->type) : nullptr;
  const int own = fam ? fam->monomer : NONE;
  const int monomer = own > 0 ? own : chainMonomer;
  int token = OTHER(), encoding = UNMAPPED;
  if (monomer == PROTEIN || monomer == RNA || monomer == DNA) {
    const std::string* exact = standardToken(monomer, code);
    const bool cross = monomer == DNA && code == "DU";
    int parent = -1;
    if (d && d->parents.size() == 1 && d->parents[0].find(',') == std::string::npos)
      if (const std::string* p = standardToken(monomer, d->parents[0])) parent = tok(*p);
    if (parent >= 0) { token = parent; encoding = PARENT; }
    if (cross) { token = tok("DNA_T"); encoding = CROSS_PYRIMIDINE; }
    if (exact) { token = tok(*exact); encoding = EXACT; }
    if (parent < 0 && !cross && !exact) token = tok(unknownToken(monomer));
  } else if (chainMonomer == NONE) {
    encoding = NONPOLYMER;
  }
  return {monomer, token, encoding};
}

struct Component {
  std::string code;
  std::vector<std::string> names;
  std::vector<int> element;
  std::vector<double> charge;
  std::vector<std::array<double, 3>> ref;
  std::vector<std::pair<int, int>> bonds;
  int monomer = 0, token = 0, encoding = 0;
};

// build_component: the kept heavy atoms, CCD order, and the leaving atoms reachable from each port through leaving atoms out
inline Component buildComponent(const Entry& d, int chainMonomer, const std::vector<std::string>& dropAt) {
  const size_t n = d.names.size();
  if (d.symbols.size() != n || d.charge.size() != n ||
      (d.hasRef && d.ref.size() != n) ||
      (!dropAt.empty() && d.leaving.size() != n)) {
    throw std::out_of_range("OFold: CCD component " + d.code + " has mismatched atom array sizes");
  }
  std::vector<int> z(n);
  for (size_t i = 0; i < n; ++i) z[i] = atomicNumber(d.symbols[i], d.code);
  std::unordered_map<std::string_view, int> index;
  index.reserve(n * 2 + 1);
  for (size_t i = 0; i < n; ++i) index[d.names[i]] = (int)i;   // (a repeated name: the last, as a dict comprehension)
  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(d.bonds.size());
  for (auto& [a, b] : d.bonds) {
    auto ia = index.find(a), ib = index.find(b);
    if (ia != index.end() && ib != index.end()) pairs.push_back({ia->second, ib->second});
  }
  std::vector<uint8_t> drop(n, 0);
  if (!dropAt.empty()) {
    std::vector<std::vector<int>> nbr(n);
    for (auto& [a, b] : pairs) { nbr[a].push_back(b); nbr[b].push_back(a); }
    std::vector<int> stack;
    for (auto& port : dropAt) {
      auto it = index.find(port);
      if (it == index.end()) continue;
      for (int j : nbr[it->second]) if (d.leaving[j]) stack.push_back(j);
      while (!stack.empty()) {
        const int j = stack.back(); stack.pop_back();
        if (drop[j]) continue;
        drop[j] = 1;
        for (int k : nbr[j]) if (d.leaving[k] && !drop[k]) stack.push_back(k);
      }
    }
  }
  Component c;
  c.code = d.code;
  c.names.reserve(n); c.element.reserve(n); c.charge.reserve(n);
  if (d.hasRef) c.ref.reserve(n);
  std::vector<int> renumber(n, -1);
  for (size_t i = 0; i < n; ++i) {
    if (z[i] == 1 || drop[i]) continue;
    renumber[i] = (int)c.names.size();
    c.names.push_back(d.names[i]);
    c.element.push_back(z[i]);
    c.charge.push_back(d.charge[i]);
    if (d.hasRef) c.ref.push_back(d.ref[i]);
  }
  if (!d.hasRef)
    throw std::runtime_error("OFold: CCD component " + d.code + " states no ideal or model coordinates, and embedding a "
                             "conformer for it is not ported; supply it in a userCCD with coordinates");
  c.bonds.reserve(pairs.size());
  for (auto& [a, b] : pairs) if (renumber[a] >= 0 && renumber[b] >= 0) c.bonds.push_back({renumber[a], renumber[b]});
  std::tie(c.monomer, c.token, c.encoding) = tokenClass(d.code, &d, chainMonomer);
  return c;
}

// ---------------------------------------------------------------- the A3M (msa/files, msa/alignment)
struct A3m { std::vector<std::string> seqs; std::vector<std::vector<int>> dels; };
inline std::string pyStrip(const std::string& s) {
  // Python's str.strip(): whitespace incl. \x1c-\x1f, \x85 is not ASCII
  size_t a = 0, b = s.size();
  auto ws = [](unsigned char c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f); };
  while (a < b && ws((unsigned char)s[a])) ++a;
  while (b > a && ws((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}
inline A3m readA3m(const std::string& text) {
  static const std::array<uint8_t, 256> LINE_BRK = [] {
    std::array<uint8_t, 256> t{};
    t[(unsigned char)'\n'] = 1; t[(unsigned char)'\r'] = 1; t[(unsigned char)'\v'] = 1; t[(unsigned char)'\f'] = 1;
    t[0x1c] = 1; t[0x1d] = 1; t[0x1e] = 1;
    return t;
  }();
  static const std::array<uint8_t, 256> PY_WS = [] {
    std::array<uint8_t, 256> t{};
    t[(unsigned char)' '] = 1;
    for (int c = 9; c <= 13; ++c) t[c] = 1;
    for (int c = 0x1c; c <= 0x1f; ++c) t[c] = 1;
    return t;
  }();
  A3m out;
  const char* const data = text.data();
  const size_t total = text.size();
  bool have = false, skip = false, hadInsertion = false;
  int pending = 0;
  size_t queryWidth = 0;
  std::string kept;
  std::vector<int> del;
  auto flush = [&]() {
    if (!have || skip) return;
    if (out.seqs.empty()) {
      if (hadInsertion) throw std::runtime_error("OFold: an A3M query row carries insertions");
      queryWidth = kept.size();
      if (queryWidth > 0) {
        const size_t est = total / (queryWidth + 8) + 4;
        if (est > 16) { out.seqs.reserve(est); out.dels.reserve(est); }
      }
    }
    out.seqs.push_back(std::move(kept));
    out.dels.push_back(std::move(del));
    kept.clear(); del.clear();
  };
  // str.splitlines(): \n, \r, \r\n and the rest of Python's line boundaries in ASCII (\v, \f, \x1c-\x1e)
  size_t at = 0;
  while (at < total) {
    size_t end = at;
    while (end < total && !LINE_BRK[(unsigned char)data[end]]) ++end;
    size_t next = end + 1;
    if (end < total && data[end] == '\r' && end + 1 < total && data[end + 1] == '\n') ++next;
    size_t a = at, b = end;
    while (a < b && PY_WS[(unsigned char)data[a]]) ++a;
    while (b > a && PY_WS[(unsigned char)data[b - 1]]) --b;
    at = next;
    if (a == b || data[a] == '#' || data[a] == ';') continue;
    if (data[a] == '>') {
      flush();
      size_t ha = a + 1, hb = b;
      while (ha < hb && PY_WS[(unsigned char)data[ha]]) ++ha;
      while (hb > ha && PY_WS[(unsigned char)data[hb - 1]]) --hb;
      size_t ra = ha;
      while (ra < hb && std::isspace((unsigned char)data[ra])) ++ra;
      size_t rb = ra;
      while (rb < hb && !std::isspace((unsigned char)data[rb])) ++rb;
      const std::string_view rid(data + ra, rb - ra);
      skip = !rid.empty() && (rid.compare(0, 3, "ss_") == 0 || rid.compare(0, 3, "sa_") == 0 || rid.compare(0, 3, "aa_") == 0 ||
                              (rid.size() >= 10 && rid.compare(rid.size() - 10, 10, "_consensus") == 0));
      have = true; pending = 0; hadInsertion = false;
      kept.clear(); del.clear();
      if (!skip && queryWidth > 0) { kept.reserve(queryWidth); del.reserve(queryWidth); }
    } else if (have && !skip) {
      const size_t n = b - a;
      const size_t old = kept.size();
      kept.resize(old + n);
      del.resize(old + n);
      char* const kp = kept.data();
      int* const dp = del.data();
      size_t m = old;
      for (size_t i = a; i < b; ++i) {
        const unsigned char c = (unsigned char)data[i];
        if (c == '.') continue;
        if (c >= 128) throw std::runtime_error("OFold: an A3M row holds a character outside ASCII");
        if (!(c >= 'a' && c <= 'z')) { kp[m] = (char)c; dp[m] = pending; ++m; pending = 0; }
        else { ++pending; hadInsertion = true; }
      }
      kept.resize(m);
      del.resize(m);
    }
  }
  flush();
  if (out.seqs.empty()) throw std::runtime_error("OFold: an A3M holds no rows");
  const size_t w0 = out.seqs[0].size();
  for (auto& s : out.seqs)
    if (s.size() != w0) throw std::runtime_error("OFold: A3M rows differ in aligned width");
  return out;
}
// Open-addressed flat index hash table for string_view keys (8-byte slots, zero per-entry heap allocations).
struct FlatIdxHash {
  struct Slot { uint32_t h; int idx; };
  std::vector<Slot> tab;
  size_t mask = 0;
  explicit FlatIdxHash(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 4) cap <<= 1;
    tab.assign(cap, {0u, -1});
    mask = cap - 1;
  }
  static uint32_t hashSv(std::string_view sv) {
    const size_t n = sv.size();
    const char* p = sv.data();
    uint64_t h1 = 14695981039346656037ULL ^ (uint64_t)n;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
      uint64_t w1, w2;
      std::memcpy(&w1, p + i, 8);
      std::memcpy(&w2, p + i + 8, 8);
      h1 = (h1 ^ w1) * 0xbf58476d1ce4e5b9ULL;
      h2 = (h2 ^ w2) * 0x94d049bb133111ebULL;
    }
    for (; i + 8 <= n; i += 8) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      h1 = (h1 ^ w) * 0xbf58476d1ce4e5b9ULL;
    }
    for (; i < n; ++i) h2 = (h2 ^ (uint8_t)p[i]) * 1099511628211ULL;
    uint64_t h = h1 ^ (h2 >> 1) ^ (h2 << 17);
    h ^= h >> 33;
    return (uint32_t)(h ^ (h >> 16));
  }
  template <class KeyAt>
  bool insert(int idx, std::string_view sv, const KeyAt& keyAt) {
    const uint32_t h = hashSv(sv);
    size_t pos = h & mask;
    for (;;) {
      Slot& s = tab[pos];
      if (s.idx < 0) { s.h = h; s.idx = idx; return true; }
      if (s.h == h && keyAt(s.idx) == sv) return false;
      pos = (pos + 1) & mask;
    }
  }
  template <class KeyAt>
  bool contains(std::string_view sv, const KeyAt& keyAt) const {
    const uint32_t h = hashSv(sv);
    size_t pos = h & mask;
    for (;;) {
      const Slot& s = tab[pos];
      if (s.idx < 0) return false;
      if (s.h == h && keyAt(s.idx) == sv) return true;
      pos = (pos + 1) & mask;
    }
  }
};

// unique_rows: the first occurrence of each row, rows also in `exclude` out
inline std::vector<int> uniqueRows(const std::vector<std::string>& rows, const std::set<std::string>& exclude = {}) {
  FlatIdxHash seen(rows.size());
  auto rowAt = [&](int i) -> std::string_view { return rows[(size_t)i]; };
  std::vector<int> out;
  out.reserve(rows.size());
  if (exclude.empty()) {
    for (size_t i = 0; i < rows.size(); ++i)
      if (seen.insert((int)i, rows[i], rowAt)) out.push_back((int)i);
  } else {
    std::vector<std::string_view> exclVec;
    exclVec.reserve(exclude.size());
    FlatIdxHash excl(exclude.size());
    auto exclAt = [&](int i) -> std::string_view { return exclVec[(size_t)i]; };
    for (const auto& s : exclude) {
      const int id = (int)exclVec.size();
      exclVec.emplace_back(s);
      excl.insert(id, exclVec.back(), exclAt);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      const std::string_view sv(rows[i]);
      if (seen.insert((int)i, sv, rowAt) && !excl.contains(sv, exclAt)) out.push_back((int)i);
    }
  }
  return out;
}

// Flat contiguous A3M storage used internally by featurise() to avoid O(rows) per-row heap allocations.
struct FlatA3m {
  std::vector<char> seqs;
  std::vector<uint8_t> dels8;
  std::unordered_map<size_t, int> bigDels;
  std::vector<uint8_t> rowHasDel;
  size_t rows = 0, width = 0;
  std::string_view rowView(size_t r) const { return width ? std::string_view(seqs.data() + r * width, width) : std::string_view(); }
  int delAt(size_t idx) const {
    const uint8_t v = dels8[idx];
    return v < 255 ? (int)v : bigDels.at(idx);
  }
};
inline FlatA3m readA3mFlat(const std::string& text) {
  static const std::array<uint8_t, 256> LINE_BRK = [] {
    std::array<uint8_t, 256> t{};
    t[(unsigned char)'\n'] = 1; t[(unsigned char)'\r'] = 1; t[(unsigned char)'\v'] = 1; t[(unsigned char)'\f'] = 1;
    t[0x1c] = 1; t[0x1d] = 1; t[0x1e] = 1;
    return t;
  }();
  static const std::array<uint8_t, 256> PY_WS = [] {
    std::array<uint8_t, 256> t{};
    t[(unsigned char)' '] = 1;
    for (int c = 9; c <= 13; ++c) t[c] = 1;
    for (int c = 0x1c; c <= 0x1f; ++c) t[c] = 1;
    return t;
  }();
  FlatA3m out;
  const char* const data = text.data();
  const size_t total = text.size();
  bool have = false, skip = false, hadInsertion = false, rowAnyDel = false, widthMismatch = false;
  int pending = 0;
  size_t curStart = 0;
  auto flush = [&]() {
    if (!have || skip) return;
    const size_t curLen = out.seqs.size() - curStart;
    if (out.rows == 0) {
      if (hadInsertion) throw std::runtime_error("OFold: an A3M query row carries insertions");
      out.width = curLen;
      if (curLen > 0) {
        const size_t estRows = total / (curLen + 8) + 4;
        if (estRows > 16) {
          out.seqs.reserve(estRows * curLen);
          out.dels8.reserve(estRows * curLen);
          out.rowHasDel.reserve(estRows);
        }
      }
    } else if (curLen != out.width) {
      widthMismatch = true;
    }
    out.rowHasDel.push_back(rowAnyDel ? 1 : 0);
    ++out.rows;
    curStart = out.seqs.size();
  };
  size_t at = 0;
  while (at < total) {
    size_t end = at;
    while (end < total && !LINE_BRK[(unsigned char)data[end]]) ++end;
    size_t next = end + 1;
    if (end < total && data[end] == '\r' && end + 1 < total && data[end + 1] == '\n') ++next;
    size_t a = at, b = end;
    while (a < b && PY_WS[(unsigned char)data[a]]) ++a;
    while (b > a && PY_WS[(unsigned char)data[b - 1]]) --b;
    at = next;
    if (a == b || data[a] == '#' || data[a] == ';') continue;
    if (data[a] == '>') {
      flush();
      size_t ha = a + 1, hb = b;
      while (ha < hb && PY_WS[(unsigned char)data[ha]]) ++ha;
      while (hb > ha && PY_WS[(unsigned char)data[hb - 1]]) --hb;
      size_t ra = ha;
      while (ra < hb && std::isspace((unsigned char)data[ra])) ++ra;
      size_t rb = ra;
      while (rb < hb && !std::isspace((unsigned char)data[rb])) ++rb;
      const std::string_view rid(data + ra, rb - ra);
      skip = !rid.empty() && (rid.compare(0, 3, "ss_") == 0 || rid.compare(0, 3, "sa_") == 0 || rid.compare(0, 3, "aa_") == 0 ||
                              (rid.size() >= 10 && rid.compare(rid.size() - 10, 10, "_consensus") == 0));
      have = true; pending = 0; hadInsertion = false; rowAnyDel = false;
      curStart = out.seqs.size();
    } else if (have && !skip) {
      const size_t n = b - a;
      const size_t old = out.seqs.size();
      out.seqs.resize(old + n);
      out.dels8.resize(old + n);
      char* const kp = out.seqs.data();
      uint8_t* const dp = out.dels8.data();
      size_t m = old;
      for (size_t i = a; i < b; ++i) {
        const unsigned char c = (unsigned char)data[i];
        if (c == '.') continue;
        if (c >= 128) throw std::runtime_error("OFold: an A3M row holds a character outside ASCII");
        if (!(c >= 'a' && c <= 'z')) {
          kp[m] = (char)c;
          if (pending == 0) {
            dp[m] = 0;
          } else {
            rowAnyDel = true;
            if (pending < 255) { dp[m] = (uint8_t)pending; }
            else { dp[m] = 255; out.bigDels[m] = pending; }
            pending = 0;
          }
          ++m;
        } else {
          ++pending; hadInsertion = true;
        }
      }
      out.seqs.resize(m);
      out.dels8.resize(m);
    }
  }
  flush();
  if (out.rows == 0) throw std::runtime_error("OFold: an A3M holds no rows");
  if (widthMismatch) throw std::runtime_error("OFold: A3M rows differ in aligned width");
  return out;
}

// ---------------------------------------------------------------- the features
struct Features {
  int T = 0, A = 0, S = 0;
  std::vector<int> cyclicPeriod;   // empty, or each token its cyclic chain's residue count (0 off a ring)
  std::vector<int> residueIndex, chainIndex, entityIndex, symmetryIndex, atomToToken, referenceSpaceId, atomTokenIndex,
                   representative, frameAtomIndex, frameMask, tokenBondsUnused, msaTokens, msaDeletions, atomIsPolymer;
  std::vector<float> atomFeatures, referencePositions, tokenFeatures, referenceCharges, tokenBonds;
  // the template dict
  std::vector<float> distogram, pseudoBetaMask, unitVector, backboneFrameMask;
  std::vector<int> residueTypeIds;
  // the output's records
  std::vector<AtomKey> keys;
  std::vector<std::string> atomResName;
  std::vector<int> atomElement, atomChain;
  std::vector<bool> atomHetero;
  std::vector<std::string> chainIds, chainKinds;   // OFold's chain order
  std::vector<int> tokenChain, tokenResidue;
  bool emptyTemplates = false;
};

namespace detail {

struct ActiveTemplateSoa {
  std::vector<int> j;
  std::vector<int> frame;
  std::vector<double> pbm;
  std::vector<double> bbm;
  std::vector<double> pb0, pb1, pb2;
  std::vector<double> a0, a1, a2;

  void clear() {
    j.clear();
    frame.clear();
    pbm.clear();
    bbm.clear();
    pb0.clear();
    pb1.clear();
    pb2.clear();
    a0.clear();
    a1.clear();
    a2.clear();
  }

  void reserve(size_t n) {
    j.reserve(n);
    frame.reserve(n);
    pbm.reserve(n);
    bbm.reserve(n);
    pb0.reserve(n);
    pb1.reserve(n);
    pb2.reserve(n);
    a0.reserve(n);
    a1.reserve(n);
    a2.reserve(n);
  }
};

inline int distogramBinFloat(float d2f, const float lower[39], const float upper[39]) noexcept {
  if (!(d2f > lower[0] && d2f < upper[38])) return -1;
  if (d2f > lower[38]) return 38;
  int lo = 0, hi = 38;
  int mid = 19; if (d2f >= lower[mid]) lo = mid; else hi = mid;
  mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
  mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
  mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
  mid = (lo + hi) >> 1; if (d2f >= lower[mid]) lo = mid; else hi = mid;
  if (d2f >= lower[lo + 1]) ++lo;
  return (d2f > lower[lo] && d2f < upper[lo]) ? lo : -1;
}

inline void templateGeometryRowScalar(
    size_t startIdx, size_t nAct, int fi,
    double ai0, double ai1, double ai2,
    double pbi0, double pbi1, double pbi2,
    double pbmi, double bbmi,
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
    const int* actJ, const int* actFrame,
    const double* actPbm, const double* actBbm,
    const double* actPb0, const double* actPb1, const double* actPb2,
    const double* actA0, const double* actA1, const double* actA2,
    const float lower[39], const float upper[39],
    float* distRow, float* pbmRow, float* bbmRow, float* unitRow) noexcept {
  for (size_t ajIdx = startIdx; ajIdx < nAct; ++ajIdx) {
    const size_t j = (size_t)actJ[ajIdx];
    const bool same = actFrame[ajIdx] == fi;
    const double pb2 = same ? pbmi * actPbm[ajIdx] : 0.0;
    const double bb2 = same ? bbmi * actBbm[ajIdx] : 0.0;
    if (pb2 != 0.0) {
      pbmRow[j] = (float)pb2;
      const double dx = pbi0 - actPb0[ajIdx];
      const double dy = pbi1 - actPb1[ajIdx];
      const double dz = pbi2 - actPb2[ajIdx];
      const double d2 = (dx * dx + dy * dy) + dz * dz;
      const float d2f = (float)d2;
      const int bin = distogramBinFloat(d2f, lower, upper);
      if (bin >= 0) distRow[j * 39 + (size_t)bin] = (float)pb2;
    }
    const double df0 = actA0[ajIdx] - ai0;
    const double df1 = actA1[ajIdx] - ai1;
    const double df2 = actA2[ajIdx] - ai2;
    const double l0 = (r00 * df0 + r01 * df1) + r02 * df2;
    const double l1 = (r10 * df0 + r11 * df1) + r12 * df2;
    const double l2 = (r20 * df0 + r21 * df1) + r22 * df2;
    float* const u = unitRow + j * 3;
    if (bb2 != 0.0) {
      bbmRow[j] = (float)bb2;
      const double ln = std::sqrt((l0 * l0 + l1 * l1) + l2 * l2) + 1e-06;
      u[0] = (float)((l0 / ln) * bb2);
      u[1] = (float)((l1 / ln) * bb2);
      u[2] = (float)((l2 / ln) * bb2);
    } else {
      if (std::signbit(l0)) u[0] = -0.0f;
      if (std::signbit(l1)) u[1] = -0.0f;
      if (std::signbit(l2)) u[2] = -0.0f;
    }
  }
}

#if (LF_OFOLD_X86_AVX2 || LF_OFOLD_X86_AVX512) && !defined(__CUDACC__)
__attribute__((noinline))
inline void distogramBinFixupScalar(const float* d2a, int* ba, int count, int solved,
                                    const float lower[39], const float upper[39]) noexcept {
  for (int k = 0; k < count; ++k) {
    if (!(solved & (1 << k))) ba[k] = distogramBinFloat(d2a[k], lower, upper);
  }
}
#endif

#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
__attribute__((always_inline, target("avx2")))
inline void store4x3InterleavePsAvx2(__m128 fx, __m128 fy, __m128 fz, float* dst) noexcept {
  const __m128 xy01 = _mm_unpacklo_ps(fx, fy);
  const __m128 xy23 = _mm_unpackhi_ps(fx, fy);
  const __m128 z0x1 = _mm_shuffle_ps(fz, fx, _MM_SHUFFLE(1, 1, 0, 0));
  const __m128 out0 = _mm_shuffle_ps(xy01, z0x1, _MM_SHUFFLE(2, 0, 1, 0));
  const __m128 y1z1 = _mm_shuffle_ps(fy, fz, _MM_SHUFFLE(1, 1, 1, 1));
  const __m128 out1 = _mm_shuffle_ps(y1z1, xy23, _MM_SHUFFLE(1, 0, 2, 0));
  const __m128 z2x3 = _mm_shuffle_ps(fz, fx, _MM_SHUFFLE(3, 3, 2, 2));
  const __m128 y3z3 = _mm_shuffle_ps(fy, fz, _MM_SHUFFLE(3, 3, 3, 3));
  const __m128 out2 = _mm_shuffle_ps(z2x3, y3z3, _MM_SHUFFLE(2, 0, 2, 0));
  _mm_storeu_ps(dst + 0, out0);
  _mm_storeu_ps(dst + 4, out1);
  _mm_storeu_ps(dst + 8, out2);
}

// Exact 0-ULP 4-wide float32 distogram bin lookup (all 4 IEEE rounding modes, zero gather).
// lower[b] = (3.25 + 1.25*b)^2 and upper[b] = (4.5 + 1.25*b)^2 are exact in binary32 for all b in [0, 37].
__attribute__((always_inline, target("avx2")))
inline __m128i ofoldDistogramBin4Avx2(__m128 vd2f, const float lower[39], const float upper[39]) noexcept {
  const __m128 vLow0 = _mm_set1_ps(10.5625f);
  const __m128 vLow38 = _mm_set1_ps(2575.5625f);
  const __m128 vUp38 = _mm_set1_ps(1e8f);
  const __m128 mInRange = _mm_and_ps(_mm_cmpgt_ps(vd2f, vLow0), _mm_cmplt_ps(vd2f, vUp38));
  const __m128 mGt38 = _mm_and_ps(_mm_cmpgt_ps(vd2f, vLow38), mInRange);
  const __m128 mOut = _mm_andnot_ps(mInRange, _mm_castsi128_ps(_mm_set1_epi32(-1)));
  if (__builtin_expect(_mm_movemask_ps(_mm_or_ps(mGt38, mOut)) == 0xF, 0)) {
    return _mm_blendv_epi8(_mm_set1_epi32(-1), _mm_set1_epi32(38), _mm_castps_si128(mGt38));
  }
  const __m128 vd = _mm_sqrt_ps(vd2f);
  const __m128i vEst = _mm_cvttps_epi32(_mm_mul_ps(_mm_sub_ps(vd, _mm_set1_ps(3.25f)), _mm_set1_ps(0.8f)));
  const __m128i vb = _mm_min_epi32(_mm_max_epi32(vEst, _mm_setzero_si128()), _mm_set1_epi32(37));
  const __m128 vBase = _mm_mul_ps(_mm_cvtepi32_ps(vb), _mm_set1_ps(1.25f));
  const __m128 vEdgeLo = _mm_add_ps(vBase, _mm_set1_ps(3.25f));
  const __m128 vEdgeHi = _mm_add_ps(vBase, _mm_set1_ps(4.5f));
  const __m128 vLo = _mm_mul_ps(vEdgeLo, vEdgeLo);
  const __m128 vHi = _mm_mul_ps(vEdgeHi, vEdgeHi);
  const __m128 mIn = _mm_and_ps(_mm_cmpgt_ps(vd2f, vLo), _mm_cmplt_ps(vd2f, vHi));
  __m128i vRes = _mm_blendv_epi8(vb, _mm_set1_epi32(38), _mm_castps_si128(mGt38));
  vRes = _mm_blendv_epi8(vRes, _mm_set1_epi32(-1), _mm_castps_si128(mOut));
  const int solved = _mm_movemask_ps(_mm_or_ps(_mm_or_ps(mIn, mGt38), mOut));
  if (__builtin_expect(solved != 0xF, 0)) {
    alignas(16) float d2a[4];
    alignas(16) int ba[4];
    _mm_store_ps(d2a, vd2f);
    _mm_store_si128(reinterpret_cast<__m128i*>(ba), vRes);
    distogramBinFixupScalar(d2a, ba, 4, solved, lower, upper);
    return _mm_load_si128(reinterpret_cast<const __m128i*>(ba));
  }
  return vRes;
}

// Exact IEEE-754 double 4-wide AVX2 row kernel for OFold _template_geometry (non-FMA, bit-exact with -ffp-contract=off).
__attribute__((target("avx2")))
inline void templateGeometryRowAvx2(
    size_t nAct, int fi,
    double ai0, double ai1, double ai2,
    double pbi0, double pbi1, double pbi2,
    double pbmi, double bbmi,
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
    const int* actJ, const int* actFrame,
    const double* actPbm, const double* actBbm,
    const double* actPb0, const double* actPb1, const double* actPb2,
    const double* actA0, const double* actA1, const double* actA2,
    const float lower[39], const float upper[39],
    float* distRow, float* pbmRow, float* bbmRow, float* unitRow) noexcept {
  const __m128i vFi = _mm_set1_epi32(fi);
  const __m256d vAi0 = _mm256_set1_pd(ai0), vAi1 = _mm256_set1_pd(ai1), vAi2 = _mm256_set1_pd(ai2);
  const __m256d vPbi0 = _mm256_set1_pd(pbi0), vPbi1 = _mm256_set1_pd(pbi1), vPbi2 = _mm256_set1_pd(pbi2);
  const __m256d vPbmi = _mm256_set1_pd(pbmi), vBbmi = _mm256_set1_pd(bbmi);
  const __m256d vr00 = _mm256_set1_pd(r00), vr01 = _mm256_set1_pd(r01), vr02 = _mm256_set1_pd(r02);
  const __m256d vr10 = _mm256_set1_pd(r10), vr11 = _mm256_set1_pd(r11), vr12 = _mm256_set1_pd(r12);
  const __m256d vr20 = _mm256_set1_pd(r20), vr21 = _mm256_set1_pd(r21), vr22 = _mm256_set1_pd(r22);
  const __m256d vZeroD = _mm256_setzero_pd();
  const __m256d vOneD = _mm256_set1_pd(1.0);
  const __m256d vEps = _mm256_set1_pd(1e-06);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m128 vOneF = _mm_set1_ps(1.0f);

  size_t ajIdx = 0;
  for (; ajIdx + 4 <= nAct; ajIdx += 4) {
    const int j0 = actJ[ajIdx];
    const int j1 = actJ[ajIdx + 1];
    const int j2 = actJ[ajIdx + 2];
    const int j3 = actJ[ajIdx + 3];
    const bool contig = (j3 == j0 + 3);
    const __m128i mSame32 = _mm_cmpeq_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(actFrame + ajIdx)), vFi);
    const int sameMask = _mm_movemask_ps(_mm_castsi128_ps(mSame32));

    __m256d vPb2 = vZeroD;
    __m256d vBb2 = vZeroD;
    if (sameMask != 0) {
      if (sameMask == 0xF) {
        vPb2 = _mm256_mul_pd(vPbmi, _mm256_loadu_pd(actPbm + ajIdx));
        vBb2 = _mm256_mul_pd(vBbmi, _mm256_loadu_pd(actBbm + ajIdx));
      } else {
        const __m256d mSamePd = _mm256_castsi256_pd(_mm256_cvtepi32_epi64(mSame32));
        vPb2 = _mm256_and_pd(mSamePd, _mm256_mul_pd(vPbmi, _mm256_loadu_pd(actPbm + ajIdx)));
        vBb2 = _mm256_and_pd(mSamePd, _mm256_mul_pd(vBbmi, _mm256_loadu_pd(actBbm + ajIdx)));
      }
      const __m256d mPbNz = _mm256_cmp_pd(vPb2, vZeroD, _CMP_NEQ_UQ);
      const int pbMask = _mm256_movemask_pd(mPbNz);
      if (pbMask != 0) {
        const bool allPbOne = (_mm256_movemask_pd(_mm256_cmp_pd(vPb2, vOneD, _CMP_EQ_OQ)) == 0xF);
        const __m128 vPb2F = allPbOne ? vOneF : _mm256_cvtpd_ps(_mm256_and_pd(vPb2, mPbNz));
        if (contig) {
          _mm_storeu_ps(pbmRow + j0, vPb2F);
        } else {
          alignas(16) float pbf[4];
          _mm_store_ps(pbf, vPb2F);
          if (pbMask & 1) pbmRow[j0] = pbf[0];
          if (pbMask & 2) pbmRow[j1] = pbf[1];
          if (pbMask & 4) pbmRow[j2] = pbf[2];
          if (pbMask & 8) pbmRow[j3] = pbf[3];
        }
        const __m256d dx = _mm256_sub_pd(vPbi0, _mm256_loadu_pd(actPb0 + ajIdx));
        const __m256d dy = _mm256_sub_pd(vPbi1, _mm256_loadu_pd(actPb1 + ajIdx));
        const __m256d dz = _mm256_sub_pd(vPbi2, _mm256_loadu_pd(actPb2 + ajIdx));
        const __m256d vd2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
        const __m128i vBins = ofoldDistogramBin4Avx2(_mm256_cvtpd_ps(vd2), lower, upper);
        const int negMask = _mm_movemask_ps(_mm_castsi128_ps(vBins));
        if (negMask != 0xF) {
          if (allPbOne && negMask == 0) {
            const uint64_t p01 = (uint64_t)_mm_cvtsi128_si64(vBins);
            const uint64_t p23 = (uint64_t)_mm_extract_epi64(vBins, 1);
            if (contig) {
              float* const dBase = distRow + (size_t)j0 * 39;
              dBase[0 * 39 + (uint32_t)p01] = 1.0f;
              dBase[1 * 39 + (uint32_t)(p01 >> 32)] = 1.0f;
              dBase[2 * 39 + (uint32_t)p23] = 1.0f;
              dBase[3 * 39 + (uint32_t)(p23 >> 32)] = 1.0f;
            } else {
              distRow[(size_t)j0 * 39 + (uint32_t)p01] = 1.0f;
              distRow[(size_t)j1 * 39 + (uint32_t)(p01 >> 32)] = 1.0f;
              distRow[(size_t)j2 * 39 + (uint32_t)p23] = 1.0f;
              distRow[(size_t)j3 * 39 + (uint32_t)(p23 >> 32)] = 1.0f;
            }
          } else {
            alignas(16) int bins[4];
            alignas(16) float pbf[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(bins), vBins);
            _mm_store_ps(pbf, vPb2F);
            if ((pbMask & 1) && bins[0] >= 0) distRow[(size_t)j0 * 39 + (size_t)bins[0]] = pbf[0];
            if ((pbMask & 2) && bins[1] >= 0) distRow[(size_t)j1 * 39 + (size_t)bins[1]] = pbf[1];
            if ((pbMask & 4) && bins[2] >= 0) distRow[(size_t)j2 * 39 + (size_t)bins[2]] = pbf[2];
            if ((pbMask & 8) && bins[3] >= 0) distRow[(size_t)j3 * 39 + (size_t)bins[3]] = pbf[3];
          }
        }
      }
    }

    const __m256d df0 = _mm256_sub_pd(_mm256_loadu_pd(actA0 + ajIdx), vAi0);
    const __m256d df1 = _mm256_sub_pd(_mm256_loadu_pd(actA1 + ajIdx), vAi1);
    const __m256d df2 = _mm256_sub_pd(_mm256_loadu_pd(actA2 + ajIdx), vAi2);
    const __m256d vl0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr00, df0), _mm256_mul_pd(vr01, df1)), _mm256_mul_pd(vr02, df2));
    const __m256d vl1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr10, df0), _mm256_mul_pd(vr11, df1)), _mm256_mul_pd(vr12, df2));
    const __m256d vl2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr20, df0), _mm256_mul_pd(vr21, df1)), _mm256_mul_pd(vr22, df2));

    __m128 fx, fy, fz;
    const __m256d mBbNz = _mm256_cmp_pd(vBb2, vZeroD, _CMP_NEQ_UQ);
    const int bbMask = _mm256_movemask_pd(mBbNz);
    if (bbMask == 0) {
      fx = _mm256_cvtpd_ps(_mm256_and_pd(vl0, vSignMask));
      fy = _mm256_cvtpd_ps(_mm256_and_pd(vl1, vSignMask));
      fz = _mm256_cvtpd_ps(_mm256_and_pd(vl2, vSignMask));
    } else {
      const bool allBbOne = (_mm256_movemask_pd(_mm256_cmp_pd(vBb2, vOneD, _CMP_EQ_OQ)) == 0xF);
      const __m256d vln = _mm256_add_pd(
          _mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vl0, vl0), _mm256_mul_pd(vl1, vl1)), _mm256_mul_pd(vl2, vl2))),
          vEps);
      if (allBbOne) {
        if (contig) {
          _mm_storeu_ps(bbmRow + j0, vOneF);
        } else {
          bbmRow[j0] = 1.0f; bbmRow[j1] = 1.0f; bbmRow[j2] = 1.0f; bbmRow[j3] = 1.0f;
        }
        fx = _mm256_cvtpd_ps(_mm256_div_pd(vl0, vln));
        fy = _mm256_cvtpd_ps(_mm256_div_pd(vl1, vln));
        fz = _mm256_cvtpd_ps(_mm256_div_pd(vl2, vln));
      } else {
        const __m128 vBb2F = _mm256_cvtpd_ps(_mm256_and_pd(vBb2, mBbNz));
        if (contig) {
          _mm_storeu_ps(bbmRow + j0, vBb2F);
        } else {
          alignas(16) float bbf[4];
          _mm_store_ps(bbf, vBb2F);
          if (bbMask & 1) bbmRow[j0] = bbf[0];
          if (bbMask & 2) bbmRow[j1] = bbf[1];
          if (bbMask & 4) bbmRow[j2] = bbf[2];
          if (bbMask & 8) bbmRow[j3] = bbf[3];
        }
        const __m256d u0d = _mm256_mul_pd(_mm256_div_pd(vl0, vln), vBb2);
        const __m256d u1d = _mm256_mul_pd(_mm256_div_pd(vl1, vln), vBb2);
        const __m256d u2d = _mm256_mul_pd(_mm256_div_pd(vl2, vln), vBb2);
        if (bbMask == 0xF) {
          fx = _mm256_cvtpd_ps(u0d);
          fy = _mm256_cvtpd_ps(u1d);
          fz = _mm256_cvtpd_ps(u2d);
        } else {
          fx = _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_and_pd(vl0, vSignMask), u0d, mBbNz));
          fy = _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_and_pd(vl1, vSignMask), u1d, mBbNz));
          fz = _mm256_cvtpd_ps(_mm256_blendv_pd(_mm256_and_pd(vl2, vSignMask), u2d, mBbNz));
        }
      }
    }
    if (contig) {
      store4x3InterleavePsAvx2(fx, fy, fz, unitRow + (size_t)j0 * 3);
    } else {
      alignas(16) float ux[4], uy[4], uz[4];
      _mm_store_ps(ux, fx);
      _mm_store_ps(uy, fy);
      _mm_store_ps(uz, fz);
      unitRow[(size_t)j0 * 3 + 0] = ux[0]; unitRow[(size_t)j0 * 3 + 1] = uy[0]; unitRow[(size_t)j0 * 3 + 2] = uz[0];
      unitRow[(size_t)j1 * 3 + 0] = ux[1]; unitRow[(size_t)j1 * 3 + 1] = uy[1]; unitRow[(size_t)j1 * 3 + 2] = uz[1];
      unitRow[(size_t)j2 * 3 + 0] = ux[2]; unitRow[(size_t)j2 * 3 + 1] = uy[2]; unitRow[(size_t)j2 * 3 + 2] = uz[2];
      unitRow[(size_t)j3 * 3 + 0] = ux[3]; unitRow[(size_t)j3 * 3 + 1] = uy[3]; unitRow[(size_t)j3 * 3 + 2] = uz[3];
    }
  }
  if (ajIdx < nAct) {
    templateGeometryRowScalar(
        ajIdx, nAct, fi, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
        r00, r01, r02, r10, r11, r12, r20, r21, r22,
        actJ, actFrame, actPbm, actBbm, actPb0, actPb1, actPb2, actA0, actA1, actA2,
        lower, upper, distRow, pbmRow, bbmRow, unitRow);
  }
}
#endif

#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
__attribute__((always_inline, target("avx512f")))
inline void store4x3InterleavePsAvx512(__m128 fx, __m128 fy, __m128 fz, float* dst) noexcept {
  const __m128 xy01 = _mm_unpacklo_ps(fx, fy);
  const __m128 xy23 = _mm_unpackhi_ps(fx, fy);
  const __m128 z0x1 = _mm_shuffle_ps(fz, fx, _MM_SHUFFLE(1, 1, 0, 0));
  const __m128 out0 = _mm_shuffle_ps(xy01, z0x1, _MM_SHUFFLE(2, 0, 1, 0));
  const __m128 y1z1 = _mm_shuffle_ps(fy, fz, _MM_SHUFFLE(1, 1, 1, 1));
  const __m128 out1 = _mm_shuffle_ps(y1z1, xy23, _MM_SHUFFLE(1, 0, 2, 0));
  const __m128 z2x3 = _mm_shuffle_ps(fz, fx, _MM_SHUFFLE(3, 3, 2, 2));
  const __m128 y3z3 = _mm_shuffle_ps(fy, fz, _MM_SHUFFLE(3, 3, 3, 3));
  const __m128 out2 = _mm_shuffle_ps(z2x3, y3z3, _MM_SHUFFLE(2, 0, 2, 0));
  _mm_storeu_ps(dst + 0, out0);
  _mm_storeu_ps(dst + 4, out1);
  _mm_storeu_ps(dst + 8, out2);
}

// Exact 0-ULP 8-wide float32 distogram bin lookup (all 4 IEEE rounding modes, zero gather, pure AVX2+AVX512F).
__attribute__((always_inline, target("avx512f")))
inline __m256i ofoldDistogramBin8Avx512(__m256 vd2f, const float lower[39], const float upper[39]) noexcept {
  const __m256 vLow0 = _mm256_set1_ps(10.5625f);
  const __m256 vLow38 = _mm256_set1_ps(2575.5625f);
  const __m256 vUp38 = _mm256_set1_ps(1e8f);
  const __m256 mInRange = _mm256_and_ps(_mm256_cmp_ps(vd2f, vLow0, _CMP_GT_OQ),
                                        _mm256_cmp_ps(vd2f, vUp38, _CMP_LT_OQ));
  const __m256 mGt38 = _mm256_and_ps(_mm256_cmp_ps(vd2f, vLow38, _CMP_GT_OQ), mInRange);
  const __m256 mOut = _mm256_andnot_ps(mInRange, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
  if (__builtin_expect(_mm256_movemask_ps(_mm256_or_ps(mGt38, mOut)) == 0xFF, 0)) {
    return _mm256_blendv_epi8(_mm256_set1_epi32(-1), _mm256_set1_epi32(38), _mm256_castps_si256(mGt38));
  }
  const __m256 vd = _mm256_sqrt_ps(vd2f);
  const __m256i vEst = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(vd, _mm256_set1_ps(3.25f)), _mm256_set1_ps(0.8f)));
  const __m256i vb = _mm256_min_epi32(_mm256_max_epi32(vEst, _mm256_setzero_si256()), _mm256_set1_epi32(37));
  const __m256 vBase = _mm256_mul_ps(_mm256_cvtepi32_ps(vb), _mm256_set1_ps(1.25f));
  const __m256 vEdgeLo = _mm256_add_ps(vBase, _mm256_set1_ps(3.25f));
  const __m256 vEdgeHi = _mm256_add_ps(vBase, _mm256_set1_ps(4.5f));
  const __m256 vLo = _mm256_mul_ps(vEdgeLo, vEdgeLo);
  const __m256 vHi = _mm256_mul_ps(vEdgeHi, vEdgeHi);
  const __m256 mIn = _mm256_and_ps(_mm256_cmp_ps(vd2f, vLo, _CMP_GT_OQ),
                                   _mm256_cmp_ps(vd2f, vHi, _CMP_LT_OQ));
  __m256i vRes = _mm256_blendv_epi8(vb, _mm256_set1_epi32(38), _mm256_castps_si256(mGt38));
  vRes = _mm256_blendv_epi8(vRes, _mm256_set1_epi32(-1), _mm256_castps_si256(mOut));
  const int solved = _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(mIn, mGt38), mOut));
  if (__builtin_expect(solved != 0xFF, 0)) {
    alignas(32) float d2a[8];
    alignas(32) int ba[8];
    _mm256_store_ps(d2a, vd2f);
    _mm256_store_si256(reinterpret_cast<__m256i*>(ba), vRes);
    distogramBinFixupScalar(d2a, ba, 8, solved, lower, upper);
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(ba));
  }
  return vRes;
}

// Exact IEEE-754 double 8-wide AVX-512F row kernel for OFold _template_geometry (non-FMA, bit-exact with -ffp-contract=off).
__attribute__((target("avx512f")))
inline void templateGeometryRowAvx512(
    size_t nAct, int fi,
    double ai0, double ai1, double ai2,
    double pbi0, double pbi1, double pbi2,
    double pbmi, double bbmi,
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
    const int* actJ, const int* actFrame,
    const double* actPbm, const double* actBbm,
    const double* actPb0, const double* actPb1, const double* actPb2,
    const double* actA0, const double* actA1, const double* actA2,
    const float lower[39], const float upper[39],
    float* distRow, float* pbmRow, float* bbmRow, float* unitRow) noexcept {
  const __m256i vFi = _mm256_set1_epi32(fi);
  const __m512d vAi0 = _mm512_set1_pd(ai0), vAi1 = _mm512_set1_pd(ai1), vAi2 = _mm512_set1_pd(ai2);
  const __m512d vPbi0 = _mm512_set1_pd(pbi0), vPbi1 = _mm512_set1_pd(pbi1), vPbi2 = _mm512_set1_pd(pbi2);
  const __m512d vPbmi = _mm512_set1_pd(pbmi), vBbmi = _mm512_set1_pd(bbmi);
  const __m512d vr00 = _mm512_set1_pd(r00), vr01 = _mm512_set1_pd(r01), vr02 = _mm512_set1_pd(r02);
  const __m512d vr10 = _mm512_set1_pd(r10), vr11 = _mm512_set1_pd(r11), vr12 = _mm512_set1_pd(r12);
  const __m512d vr20 = _mm512_set1_pd(r20), vr21 = _mm512_set1_pd(r21), vr22 = _mm512_set1_pd(r22);
  const __m512d vZeroD = _mm512_setzero_pd();
  const __m512d vOneD = _mm512_set1_pd(1.0);
  const __m512d vEps = _mm512_set1_pd(1e-06);
  const __m512i vSignMaskI = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL));
  const __m256 vOneF8 = _mm256_set1_ps(1.0f);

  size_t ajIdx = 0;
  for (; ajIdx + 8 <= nAct; ajIdx += 8) {
    const int j0 = actJ[ajIdx];
    const int j7 = actJ[ajIdx + 7];
    const bool contig = (j7 == j0 + 7);
    const __m256i mSame32 = _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(actFrame + ajIdx)), vFi);
    const __mmask8 kSame = (__mmask8)_mm256_movemask_ps(_mm256_castsi256_ps(mSame32));

    __m512d vPb2 = vZeroD;
    __m512d vBb2 = vZeroD;
    if (kSame != 0) {
      vPb2 = _mm512_maskz_mul_pd(kSame, vPbmi, _mm512_loadu_pd(actPbm + ajIdx));
      vBb2 = _mm512_maskz_mul_pd(kSame, vBbmi, _mm512_loadu_pd(actBbm + ajIdx));
      const __mmask8 kPbNz = _mm512_cmp_pd_mask(vPb2, vZeroD, _CMP_NEQ_UQ);
      if (kPbNz != 0) {
        const bool allPbOne = (_mm512_cmp_pd_mask(vPb2, vOneD, _CMP_EQ_OQ) == 0xFF);
        const __m256 vPb2F = allPbOne ? vOneF8 : _mm512_cvtpd_ps(_mm512_maskz_mov_pd(kPbNz, vPb2));
        if (contig) {
          _mm256_storeu_ps(pbmRow + j0, vPb2F);
        } else {
          alignas(32) float pbf[8];
          _mm256_store_ps(pbf, vPb2F);
          for (int k = 0; k < 8; ++k) {
            if (kPbNz & (1u << k)) pbmRow[actJ[ajIdx + (size_t)k]] = pbf[k];
          }
        }
        const __m512d dx = _mm512_sub_pd(vPbi0, _mm512_loadu_pd(actPb0 + ajIdx));
        const __m512d dy = _mm512_sub_pd(vPbi1, _mm512_loadu_pd(actPb1 + ajIdx));
        const __m512d dz = _mm512_sub_pd(vPbi2, _mm512_loadu_pd(actPb2 + ajIdx));
        const __m512d vd2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        const __m256i vBins = ofoldDistogramBin8Avx512(_mm512_cvtpd_ps(vd2), lower, upper);
        const int negMask = _mm256_movemask_ps(_mm256_castsi256_ps(vBins));
        if (negMask != 0xFF) {
          if (allPbOne && negMask == 0) {
            const __m128i bLo = _mm256_castsi256_si128(vBins);
            const __m128i bHi = _mm256_extracti128_si256(vBins, 1);
            const uint64_t p01 = (uint64_t)_mm_cvtsi128_si64(bLo);
            const uint64_t p23 = (uint64_t)_mm_extract_epi64(bLo, 1);
            const uint64_t p45 = (uint64_t)_mm_cvtsi128_si64(bHi);
            const uint64_t p67 = (uint64_t)_mm_extract_epi64(bHi, 1);
            if (contig) {
              float* const dBase = distRow + (size_t)j0 * 39;
              dBase[0 * 39 + (uint32_t)p01] = 1.0f;
              dBase[1 * 39 + (uint32_t)(p01 >> 32)] = 1.0f;
              dBase[2 * 39 + (uint32_t)p23] = 1.0f;
              dBase[3 * 39 + (uint32_t)(p23 >> 32)] = 1.0f;
              dBase[4 * 39 + (uint32_t)p45] = 1.0f;
              dBase[5 * 39 + (uint32_t)(p45 >> 32)] = 1.0f;
              dBase[6 * 39 + (uint32_t)p67] = 1.0f;
              dBase[7 * 39 + (uint32_t)(p67 >> 32)] = 1.0f;
            } else {
              distRow[(size_t)actJ[ajIdx + 0] * 39 + (uint32_t)p01] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 1] * 39 + (uint32_t)(p01 >> 32)] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 2] * 39 + (uint32_t)p23] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 3] * 39 + (uint32_t)(p23 >> 32)] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 4] * 39 + (uint32_t)p45] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 5] * 39 + (uint32_t)(p45 >> 32)] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 6] * 39 + (uint32_t)p67] = 1.0f;
              distRow[(size_t)actJ[ajIdx + 7] * 39 + (uint32_t)(p67 >> 32)] = 1.0f;
            }
          } else {
            alignas(32) int bins[8];
            alignas(32) float pbf[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(bins), vBins);
            _mm256_store_ps(pbf, vPb2F);
            for (int k = 0; k < 8; ++k) {
              if ((kPbNz & (1u << k)) && bins[k] >= 0) {
                distRow[(size_t)actJ[ajIdx + (size_t)k] * 39 + (size_t)bins[k]] = pbf[k];
              }
            }
          }
        }
      }
    }

    const __m512d df0 = _mm512_sub_pd(_mm512_loadu_pd(actA0 + ajIdx), vAi0);
    const __m512d df1 = _mm512_sub_pd(_mm512_loadu_pd(actA1 + ajIdx), vAi1);
    const __m512d df2 = _mm512_sub_pd(_mm512_loadu_pd(actA2 + ajIdx), vAi2);
    const __m512d vl0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr00, df0), _mm512_mul_pd(vr01, df1)), _mm512_mul_pd(vr02, df2));
    const __m512d vl1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr10, df0), _mm512_mul_pd(vr11, df1)), _mm512_mul_pd(vr12, df2));
    const __m512d vl2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vr20, df0), _mm512_mul_pd(vr21, df1)), _mm512_mul_pd(vr22, df2));

    __m256 fx, fy, fz;
    const __mmask8 kBbNz = _mm512_cmp_pd_mask(vBb2, vZeroD, _CMP_NEQ_UQ);
    if (kBbNz == 0) {
      fx = _mm512_cvtpd_ps(_mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(vl0), vSignMaskI)));
      fy = _mm512_cvtpd_ps(_mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(vl1), vSignMaskI)));
      fz = _mm512_cvtpd_ps(_mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(vl2), vSignMaskI)));
    } else {
      const bool allBbOne = (_mm512_cmp_pd_mask(vBb2, vOneD, _CMP_EQ_OQ) == 0xFF);
      const __m512d vln = _mm512_add_pd(
          _mm512_sqrt_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vl0, vl0), _mm512_mul_pd(vl1, vl1)), _mm512_mul_pd(vl2, vl2))),
          vEps);
      if (allBbOne) {
        if (contig) {
          _mm256_storeu_ps(bbmRow + j0, vOneF8);
        } else {
          for (int k = 0; k < 8; ++k) bbmRow[actJ[ajIdx + (size_t)k]] = 1.0f;
        }
        fx = _mm512_cvtpd_ps(_mm512_div_pd(vl0, vln));
        fy = _mm512_cvtpd_ps(_mm512_div_pd(vl1, vln));
        fz = _mm512_cvtpd_ps(_mm512_div_pd(vl2, vln));
      } else {
        const __m256 vBb2F = _mm512_cvtpd_ps(_mm512_maskz_mov_pd(kBbNz, vBb2));
        if (contig) {
          _mm256_storeu_ps(bbmRow + j0, vBb2F);
        } else {
          alignas(32) float bbf[8];
          _mm256_store_ps(bbf, vBb2F);
          for (int k = 0; k < 8; ++k) {
            if (kBbNz & (1u << k)) bbmRow[actJ[ajIdx + (size_t)k]] = bbf[k];
          }
        }
        const __m512d u0d = _mm512_mul_pd(_mm512_div_pd(vl0, vln), vBb2);
        const __m512d u1d = _mm512_mul_pd(_mm512_div_pd(vl1, vln), vBb2);
        const __m512d u2d = _mm512_mul_pd(_mm512_div_pd(vl2, vln), vBb2);
        if (kBbNz == 0xFF) {
          fx = _mm512_cvtpd_ps(u0d);
          fy = _mm512_cvtpd_ps(u1d);
          fz = _mm512_cvtpd_ps(u2d);
        } else {
          const __m512d s0 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(vl0), vSignMaskI));
          const __m512d s1 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(vl1), vSignMaskI));
          const __m512d s2 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(vl2), vSignMaskI));
          fx = _mm512_cvtpd_ps(_mm512_mask_mov_pd(s0, kBbNz, u0d));
          fy = _mm512_cvtpd_ps(_mm512_mask_mov_pd(s1, kBbNz, u1d));
          fz = _mm512_cvtpd_ps(_mm512_mask_mov_pd(s2, kBbNz, u2d));
        }
      }
    }
    if (contig) {
      store4x3InterleavePsAvx512(_mm256_castps256_ps128(fx), _mm256_castps256_ps128(fy), _mm256_castps256_ps128(fz),
                                 unitRow + (size_t)j0 * 3);
      store4x3InterleavePsAvx512(_mm256_extractf128_ps(fx, 1), _mm256_extractf128_ps(fy, 1), _mm256_extractf128_ps(fz, 1),
                                 unitRow + (size_t)(j0 + 4) * 3);
    } else {
      alignas(32) float ux[8], uy[8], uz[8];
      _mm256_store_ps(ux, fx);
      _mm256_store_ps(uy, fy);
      _mm256_store_ps(uz, fz);
      for (int k = 0; k < 8; ++k) {
        const size_t jk = (size_t)actJ[ajIdx + (size_t)k];
        unitRow[jk * 3 + 0] = ux[k];
        unitRow[jk * 3 + 1] = uy[k];
        unitRow[jk * 3 + 2] = uz[k];
      }
    }
  }
  if (ajIdx < nAct) {
    templateGeometryRowScalar(
        ajIdx, nAct, fi, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
        r00, r01, r02, r10, r11, r12, r20, r21, r22,
        actJ, actFrame, actPbm, actBbm, actPb0, actPb1, actPb2, actA0, actA1, actA2,
        lower, upper, distRow, pbmRow, bbmRow, unitRow);
  }
}
#endif

}  // namespace detail

inline Features featurise(const Input& in, const CcdSource& ccd, int maxMsaRows, bool skipZeroTemplateBuffers = false) {
  if (maxMsaRows < 1) throw std::runtime_error("OFold: maxMsaRows must be at least 1");
  Features F;
  // declared bonds: per (chain, residue), the atoms named, whose leaving groups go
  std::map<std::pair<std::string, int>, std::vector<std::string>> declared;
  for (auto& [a, b] : in.bonds) for (auto* e : {&a, &b}) declared[{e->chain, e->residue}].push_back(e->atom);

  // _entities: identical content one entity, in order of first appearance
  std::vector<std::pair<std::pair<std::string, std::vector<std::string>>, std::vector<int>>> entities;
  for (size_t i = 0; i < in.chains.size(); ++i) {
    const Chain& ch = in.chains[i];
    const std::string kind = ch.kind == "ligand" ? "ccd" : ch.kind;
    auto key = std::make_pair(kind, ch.codes);
    auto it = std::find_if(entities.begin(), entities.end(), [&](auto& e) { return e.first == key; });
    if (it == entities.end()) { entities.push_back({key, {}}); it = entities.end() - 1; }
    it->second.push_back((int)i);
  }
  std::map<std::string, Entry> entries;
  auto entry = [&](const std::string& code) -> const Entry& {
    auto it = entries.find(code);
    if (it != entries.end()) return it->second;
    std::string text;
    try { text = ccd.text(code); }
    catch (const std::exception& e) { throw std::runtime_error("OFold: " + code + " is not in the CCD (" + e.what() + ")"); }
    return entries.emplace(code, parseEntry(code, text)).first->second;
  };

  using CompCacheKey = std::tuple<std::string, int, std::vector<std::string>>;
  // Map insertions preserve addresses. The cache owns the immutable data for this call.
  std::map<CompCacheKey, Component> compCache;
  std::vector<const Component*> comps;
  std::vector<int> compChain, compRes;
  std::vector<const Chain*> chains;
  std::vector<int> chainEntity, chainCopy;
  size_t nComps = 0;
  for (const Chain& ch : in.chains) nComps += ch.codes.size();
  comps.reserve(nComps);
  compChain.reserve(nComps);
  compRes.reserve(nComps);
  for (size_t ent = 0; ent < entities.size(); ++ent)
    for (size_t copy = 0; copy < entities[ent].second.size(); ++copy) {
      const Chain& ch = in.chains[entities[ent].second[copy]];
      const int ci = (int)chains.size();
      chains.push_back(&ch);
      chainEntity.push_back((int)ent);
      chainCopy.push_back((int)copy);
      const int monomer = ch.kind == "protein" ? PROTEIN : ch.kind == "rna" ? RNA : ch.kind == "dna" ? DNA : NONE;
      const size_t n = ch.codes.size();
      for (size_t i = 0; i < n; ++i) {
        const Entry& d = entry(ch.codes[i]);
        std::vector<std::string> drop;
        if (monomer) {
          const Family* fam = familyOfType(d.type);
          const char* first = fam ? fam->first.c_str() : (monomer == PROTEIN ? "N" : "P");
          const char* second = fam ? fam->second.c_str() : (monomer == PROTEIN ? "C" : "O3'");
          if (i > 0 && first[0]) drop.emplace_back(first);
          if (i < n - 1 && second[0]) drop.emplace_back(second);
        }
        if (auto it = declared.find({ch.id, (int)i + 1}); it != declared.end()) drop.insert(drop.end(), it->second.begin(), it->second.end());
        auto [cit, added] = compCache.try_emplace(CompCacheKey{d.code, monomer, std::move(drop)});
        if (added) cit->second = buildComponent(d, monomer, std::get<2>(cit->first));
        comps.push_back(&cit->second);
        compChain.push_back(ci);
        compRes.push_back((int)i);
      }
    }
  for (auto* ch : chains) { F.chainIds.push_back(ch->id); F.chainKinds.push_back(ch->kind); }
  auto isPolymerKind = [](const std::string& k) { return k == "protein" || k == "rna" || k == "dna"; };

  // --- tokens (model/layout.token_layout)
  std::vector<int> atomComp, atomToken, tokenComp, tokenClass_, tokenCentre;
  std::vector<bool> tokenIsRes;
  std::vector<std::vector<int>> tokenAtoms;
  std::vector<std::string> atomNames;
  std::vector<int> atomZ;
  std::vector<double> atomCharge;
  std::vector<std::array<double, 3>> ref;
  std::vector<int> compAtom0;
  for (size_t k = 0; k < comps.size(); ++k) {
    const Component& c = *comps[k];
    const int a0 = (int)atomNames.size();
    compAtom0.push_back(a0);
    const Chain& ch = *chains[compChain[k]];
    const int rid = compRes[k] + 1;
    const std::string centre = centreName(c.monomer);
    const auto centreAt = std::find(c.names.begin(), c.names.end(), centre);
    const bool residue = c.monomer > 0 && c.encoding == EXACT && !centre.empty() && centreAt != c.names.end();
    int t = -1;
    if (residue) {
      t = (int)tokenComp.size();
      tokenComp.push_back((int)k); tokenClass_.push_back(c.token);
      tokenCentre.push_back(a0 + (int)(centreAt - c.names.begin())); tokenIsRes.push_back(true);
      std::vector<int> all(c.names.size());
      std::iota(all.begin(), all.end(), a0);
      tokenAtoms.push_back(all);
    }
    for (size_t j = 0; j < c.names.size(); ++j) {
      if (!residue) {
        t = (int)tokenComp.size();
        tokenComp.push_back((int)k); tokenClass_.push_back(c.token);
        tokenCentre.push_back(a0 + (int)j); tokenIsRes.push_back(false);
        tokenAtoms.push_back({a0 + (int)j});
      }
      atomComp.push_back((int)k);
      atomNames.push_back(c.names[j]);
      atomZ.push_back(c.element[j]);
      atomCharge.push_back(c.charge[j]);
      atomToken.push_back(t);
      F.keys.push_back({ch.id, rid, c.names[j]});
      F.atomResName.push_back(c.code);
      F.atomElement.push_back(c.element[j]);
      F.atomChain.push_back(compChain[k]);
      F.atomHetero.push_back(!isPolymerKind(ch.kind) || c.encoding != EXACT);
      ref.push_back(c.ref[j]);
    }
  }
  const int A = (int)atomNames.size(), T = (int)tokenComp.size();
  if (T == 0) throw std::runtime_error("OFold: the input has no atoms");
  F.A = A; F.T = T;
  std::vector<int> tokenChain(T), monomerOfToken(T);
  for (int t = 0; t < T; ++t) { tokenChain[t] = compChain[tokenComp[t]]; monomerOfToken[t] = classMonomer(tokenClass_[t]); }

  // --- reference positions (processor._reference_positions), unaugmented
  const int spaces = (int)comps.size();      // (space = the component; every component has atoms)
  std::vector<std::array<double, 3>> centres(spaces, {0, 0, 0});
  std::vector<int> counts(spaces, 0);
  for (int a = 0; a < A; ++a) { for (int x = 0; x < 3; ++x) centres[atomComp[a]][x] += ref[a][x]; counts[atomComp[a]] += 1; }
  std::vector<std::array<double, 3>> pos(A);
  for (int a = 0; a < A; ++a)
    for (int x = 0; x < 3; ++x) pos[a][x] = ref[a][x] - centres[atomComp[a]][x] / (double)counts[atomComp[a]];
  // (np.unique(space, return_inverse=True): components numbered in order, every one present - the inverse is the id)

  // --- frames (processor._frames)
  auto namedC = [&](const std::vector<const char*>& wanted) {
    std::vector<int> out = tokenCentre;
    for (int t = 0; t < T; ++t) {
      const char* w = wanted[t];
      for (int a : tokenAtoms[t]) if (atomNames[a] == w) { out[t] = a; break; }
    }
    return out;
  };
  std::vector<std::array<int, 3>> frames(T);
  {
    std::vector<const char*> wanted(T);
    for (int i = 0; i < 3; ++i) {
      for (int t = 0; t < T; ++t) wanted[t] = frameNamesC(monomerOfToken[t])[i];
      auto col = namedC(wanted);
      for (int t = 0; t < T; ++t) frames[t][i] = col[t];
    }
  }
  std::vector<std::vector<int>> spaceAtoms(spaces);
  for (int a = 0; a < A; ++a) spaceAtoms[atomComp[a]].push_back(a);
  for (int t = 0; t < T; ++t) {
    auto& f = frames[t];
    if (tokenIsRes[t]) {
      if (!(f[0] != f[1] && f[1] != f[2] && f[0] != f[2])) f = {-1, -1, -1};
      continue;
    }
    const int centre = tokenCentre[t];
    std::vector<int> nb;
    for (int a : spaceAtoms[atomComp[centre]]) if (a != centre) nb.push_back(a);
    if (nb.size() < 2) { f = {-1, -1, -1}; continue; }
    std::vector<double> dist(nb.size());
    for (size_t i = 0; i < nb.size(); ++i) {
      double s = 0;
      for (int x = 0; x < 3; ++x) { const double d = pos[nb[i]][x] - pos[centre][x]; s += d * d; }
      dist[i] = s;
    }
    std::vector<int> order(nb.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
      const double dx = dist[x], dy = dist[y];
      const bool nx = std::isnan(dx), ny = std::isnan(dy);
      if (nx != ny) return !nx;
      return !nx && dx < dy;
    });
    f = {nb[order[0]], centre, nb[order[1]]};
  }
  F.frameAtomIndex.resize((size_t)T * 3);
  F.frameMask.resize(T);
  {
    const double atomicSine = std::pow(1 - std::pow(1 - 0.0937, 2), 0.5);
    for (int t = 0; t < T; ++t) {
      const auto& f = frames[t];
      for (int i = 0; i < 3; ++i) F.frameAtomIndex[(size_t)t * 3 + i] = f[i];
      const int s0 = std::max(f[0], 0), s1 = std::max(f[1], 0), s2 = std::max(f[2], 0);
      double v1[3], v2[3];
      for (int x = 0; x < 3; ++x) { v1[x] = pos[s0][x] - pos[s1][x]; v2[x] = pos[s2][x] - pos[s1][x]; }
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      const double length = norm(v1) * norm(v2);
      const double cr[3] = {v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]};
      const double sine = tokenIsRes[t] ? 1e-08 : atomicSine;
      const bool usable = length > 1e-16 && norm(cr) >= sine * length;
      F.frameMask[t] = usable && f[0] >= 0 && f[1] >= 0 && f[2] >= 0;
    }
  }

  // --- atom features: 1, the element one-hot (128), the name's four characters one-hot (4 x 64)
  {
    // processor._atom_names: a name OFold cannot encode becomes element + its count within the chain
    std::map<std::pair<int, std::string>, int> seen;
    const int W = 1 + ELEMENT_VOCAB + 4 * NAME_VOCAB;
    F.atomFeatures.assign((size_t)A * W, 0.f);
    for (int a = 0; a < A; ++a) {
      const std::string& rawName = atomNames[a];
      bool encodable = rawName.size() <= 4;
      if (encodable) {
        for (unsigned char ch : rawName) if (ch < 32 || ch >= 96) { encodable = false; break; }
      }
      float* row = &F.atomFeatures[(size_t)a * W];
      row[0] = 1.f;
      if (atomZ[a] < 1 || atomZ[a] > ELEMENT_VOCAB) throw std::runtime_error("OFold: atomic number " + std::to_string(atomZ[a]) + " is past its vocabulary");
      row[atomZ[a]] = 1.f;     // (1 + (z - 1))
      if (encodable) {
        const size_t nlen = rawName.size();
        for (int c = 0; c < 4; ++c) {
          const int v = (c < (int)nlen ? (int)(unsigned char)rawName[c] : (int)' ') - 32;
          row[1 + ELEMENT_VOCAB + c * NAME_VOCAB + v] = 1.f;
        }
      } else {
        const std::string& el = elementSymbols()[atomZ[a] - 1];
        const int n = ++seen[{F.atomChain[a], el}];
        const std::string name = el + std::to_string(n);
        const size_t nlen = name.size();
        for (int c = 0; c < 4; ++c) {
          const unsigned char ch = c < (int)nlen ? (unsigned char)name[c] : (unsigned char)' ';
          const int v = std::min(63, std::max(0, (int)ch - 32));
          row[1 + ELEMENT_VOCAB + c * NAME_VOCAB + v] = 1.f;
        }
      }
    }
  }

  // --- atom_token_index (layout.atom_token_index)
  F.atomTokenIndex.assign(A, 0);
  for (int t = 0; t < T; ++t)
    for (size_t j = 0; j < tokenAtoms[t].size(); ++j) F.atomTokenIndex[tokenAtoms[t][j]] = (int)j;
  {
    std::vector<int> compTokens(comps.size(), 0);
    for (int t = 0; t < T; ++t) compTokens[tokenComp[t]] += 1;
    for (int t = 0; t < T; ++t) {
      const Component& c = *comps[tokenComp[t]];
      if (!(c.monomer > 0 && c.encoding == EXACT && compTokens[tokenComp[t]] == 1)) continue;
      if (atomNames[tokenCentre[t]] != centreName(c.monomer)) continue;
      const auto* table = denseSlots(c.code);
      if (!table) continue;
      for (int a : tokenAtoms[t]) {
        auto it = std::find(table->begin(), table->end(), atomNames[a]);
        if (it != table->end()) F.atomTokenIndex[a] = (int)(it - table->begin());
      }
    }
  }

  // --- representatives
  {
    std::vector<const char*> wanted(T);
    for (int t = 0; t < T; ++t) wanted[t] = representativeNameC(tokenClass_[t], monomerOfToken[t]);
    F.representative = namedC(wanted);
  }

  // --- token bonds (processor._token_bonds)
  F.tokenBonds.assign((size_t)T * T, 0.f);
  auto bond = [&](int ti, int tj) { if (ti != tj) F.tokenBonds[(size_t)ti * T + tj] = F.tokenBonds[(size_t)tj * T + ti] = 1.f; };
  for (size_t k = 0; k < comps.size(); ++k) {
    const Component& c = *comps[k];
    if (c.encoding == EXACT && c.monomer > 0) continue;
    for (auto& [i, j] : c.bonds) bond(atomToken[compAtom0[k] + i], atomToken[compAtom0[k] + j]);
  }
  if (!in.bonds.empty()) {
    std::map<AtomKey, int> keyIndex;
    for (int a = 0; a < A; ++a) keyIndex[F.keys[a]] = a;   // (a repeated key: the last, as Python's dict built in order keeps the LAST)
    for (auto& [ka, kb] : in.bonds) {
      auto fa = keyIndex.find(ka), fb = keyIndex.find(kb);
      if (fa == keyIndex.end() || fb == keyIndex.end()) {
        const AtomKey& missing = fa == keyIndex.end() ? ka : kb;
        throw std::runtime_error("OFold: bonded atom (" + missing.chain + ", " + std::to_string(missing.residue) + ", " + missing.atom
                                 + ") is not an atom of this input");
      }
      const int ia = fa->second, ib = fb->second, ca = atomComp[ia], cb = atomComp[ib];
      const std::string& kind = chains[compChain[ca]]->kind;
      if (compChain[ca] == compChain[cb] && std::abs(ca - cb) == 1 && isPolymerKind(kind)) {
        const int lo = ca < cb ? ia : ib, hi = ca < cb ? ib : ia;
        const std::string &ln = atomNames[lo], &rn = atomNames[hi];
        if ((kind == "protein" && (ln == "C" || ln == "CG" || ln == "CD") && rn == "N") || (kind != "protein" && ln == "O3'" && rn == "P"))
          continue;                 // a declared backbone link is still a polymer junction
      }
      bond(atomToken[ia], atomToken[ib]);
    }
  }

  // --- MSA (msa/files, msa/pairing, msa/alignment, processor._msa_features)
  std::vector<int> position(T);
  for (int t = 0; t < T; ++t) position[t] = compRes[tokenComp[t]];
  const int C = (int)chains.size();
  std::vector<int> chainMonomer(C, 0), lengths(C, 0);
  std::vector<std::vector<int>> chainTokens(C);
  for (int t = 0; t < T; ++t) chainTokens[tokenChain[t]].push_back(t);
  for (int ci = 0; ci < C; ++ci) {
    std::set<int> kinds;
    for (int t : chainTokens[ci]) if (classMonomer(tokenClass_[t])) kinds.insert(classMonomer(tokenClass_[t]));
    chainMonomer[ci] = kinds.size() == 1 ? *kinds.begin() : 0;
  }
  for (size_t k = 0; k < comps.size(); ++k) lengths[compChain[k]] += 1;
  std::vector<bool> used(C);
  for (int ci = 0; ci < C; ++ci) used[ci] = chainMonomer[ci] >= PROTEIN && chainMonomer[ci] <= DNA && lengths[ci] >= MIN_EVIDENCE_CHAIN_LENGTH;
  struct Pool { FlatA3m u, p; };
  std::map<int, Pool> pools;
  for (int ci = 0; ci < C; ++ci) {
    const Chain& ch = *chains[ci];
    if (!used[ci] || !isPolymerKind(ch.kind)) continue;
    // (a DNA chain carries no alignment in AlphaFold 3's input)
    if (ch.kind == "dna" || !ch.hasUnpaired || ch.unpaired.empty()) continue;
    Pool pool;
    pool.u = readA3mFlat(ch.unpaired);
    if (pool.u.width != ch.codes.size()) throw std::runtime_error("OFold: an unpaired A3M row's width is not its chain's");
    if (ch.kind == "protein" && ch.hasPaired && !ch.paired.empty()) pool.p = readA3mFlat(ch.paired);
    else {
      pool.p.width = pool.u.width;
      pool.p.rows = 1;
      pool.p.seqs.assign(pool.u.seqs.begin(), pool.u.seqs.begin() + pool.u.width);
      pool.p.dels8.assign(pool.u.dels8.begin(), pool.u.dels8.begin() + pool.u.width);
      pool.p.rowHasDel = {pool.u.rowHasDel[0]};
      if (!pool.u.bigDels.empty()) {
        for (const auto& [k, v] : pool.u.bigDels) if (k < pool.u.width) pool.p.bigDels[k] = v;
      }
    }
    if (pool.p.width != ch.codes.size()) throw std::runtime_error("OFold: a paired A3M row's width is not its chain's");
    pools.emplace(ci, std::move(pool));
  }
  std::vector<int> token, dele;
  int S = 1;
  std::vector<int> poolCols;
  std::vector<std::vector<int>> uniqueUnpaired;
  const int gapTok = GAP();
  const auto& decAliased = decodeAliasedTable();
  if (!pools.empty()) {
    for (auto& [c, _] : pools) poolCols.push_back(c);
    const int J = (int)poolCols.size();
    std::vector<uint8_t> protein(J);
    std::set<std::string_view> queries;
    for (int j = 0; j < J; ++j) {
      protein[j] = chainMonomer[poolCols[j]] == PROTEIN ? 1 : 0;
      if (protein[j]) queries.emplace(pools[poolCols[j]].u.rowView(0));
    }
    const size_t keptLimit = (size_t)std::max(1, maxMsaRows / 2);
    std::vector<int> blockFlat(J, 0);
    size_t blockRows = 1;
    if (queries.size() >= 2 && keptLimit > 1) {
      size_t depth = 0;
      for (int c : poolCols) depth = std::max(depth, pools[c].p.rows);
      blockFlat.reserve(std::min(depth, keptLimit) * (size_t)J);
      std::vector<int> cells(J);
      for (size_t k = 1; k < depth && blockRows < keptLimit; ++k) {
        bool any = false;
        for (int j = 0; j < J; ++j) {
          cells[j] = -1;
          if (!protein[j]) continue;
          const FlatA3m& ps = pools[poolCols[j]].p;
          if (k < ps.rows) {
            const std::string_view rowSv = ps.rowView(k);
            bool nonGap = false;
            for (char ch : rowSv) if (ch != '-') { nonGap = true; break; }
            if (nonGap) { cells[j] = (int)k; any = true; }
          }
        }
        if (any) {
          blockFlat.insert(blockFlat.end(), cells.begin(), cells.end());
          ++blockRows;
        }
      }
    }
    uniqueUnpaired.resize(J);
    std::vector<std::vector<int>> stacks(J);
    size_t stackDepth = 0;
    for (int j = 0; j < J; ++j) {
      const Pool& pool = pools[poolCols[j]];
      const FlatA3m& uA3m = pool.u;
      FlatIdxHash seen(uA3m.rows);
      auto uAt = [&](int i) -> std::string_view { return uA3m.rowView((size_t)i); };
      auto& uAll = uniqueUnpaired[j];
      uAll.reserve(uA3m.rows);
      for (size_t i = 0; i < uA3m.rows; ++i) {
        if (seen.insert((int)i, uA3m.rowView(i), uAt)) uAll.push_back((int)i);
      }
      FlatIdxHash consumed(blockRows);
      auto pAt = [&](int i) -> std::string_view { return pool.p.rowView((size_t)i); };
      for (size_t b = 0; b < blockRows; ++b) {
        const int r = blockFlat[b * (size_t)J + j];
        if (r >= 0) consumed.insert(r, pool.p.rowView((size_t)r), pAt);
      }
      auto& st = stacks[j];
      st.reserve(uAll.size());
      for (int idx : uAll) {
        if (!consumed.contains(uA3m.rowView((size_t)idx), pAt)) st.push_back(idx);
      }
      stackDepth = std::max(stackDepth, st.size());
    }
    S = (int)std::min(blockRows + stackDepth, (size_t)maxMsaRows);
    token.assign((size_t)S * T, gapTok);
    dele.assign((size_t)S * T, 0);
    for (int t = 0; t < T; ++t) token[t] = alias(tokenClass_[t]);
    for (int j = 0; j < J; ++j) {
      const int c = poolCols[j];
      const Pool& pool = pools[c];
      const size_t expectedW = pool.u.width;
      const auto& cToks = chainTokens[c];
      const int cMon = chainMonomer[c];
      bool contiguous = !cToks.empty() && cToks.size() == expectedW && cMon >= PROTEIN && cMon <= DNA;
      const int t0 = contiguous ? cToks[0] : 0;
      if (contiguous) {
        for (size_t x = 0; x < expectedW; ++x) {
          if (cToks[x] != t0 + (int)x || position[t0 + (int)x] != (int)x || monomerOfToken[t0 + (int)x] != cMon) {
            contiguous = false; break;
          }
        }
      }
      const auto& st = stacks[j];
      for (int s = 0; s < S; ++s) {
        int r = -1;
        bool pairedRow = false;
        if ((size_t)s < blockRows) {
          r = blockFlat[(size_t)s * (size_t)J + j];
          pairedRow = r >= 0;
        } else {
          const size_t si = (size_t)s - blockRows;
          if (si < st.size()) r = st[si];
        }
        const FlatA3m* src = r >= 0 ? (pairedRow ? &pool.p : &pool.u) : nullptr;
        if (contiguous) {
          if (src) {
            const size_t base = (size_t)r * expectedW;
            if (s > 0) {
              int* const tDst = token.data() + (size_t)s * T + t0;
              const char* const rPtr = src->seqs.data() + base;
              const int* const lut = decAliased[cMon].data();
              for (size_t x = 0; x < expectedW; ++x) tDst[x] = lut[(unsigned char)rPtr[x]];
            }
            if (src->rowHasDel[(size_t)r]) {
              int* const dDst = dele.data() + (size_t)s * T + t0;
              const uint8_t* const dPtr = src->dels8.data() + base;
              if (src->bigDels.empty()) {
                for (size_t x = 0; x < expectedW; ++x) dDst[x] = (int)dPtr[x];
              } else {
                for (size_t x = 0; x < expectedW; ++x) dDst[x] = src->delAt(base + x);
              }
            }
          }
        } else {
          const size_t base = src ? (size_t)r * expectedW : 0;
          const char* const rPtr = src ? src->seqs.data() + base : nullptr;
          const bool hasDel = src && src->rowHasDel[(size_t)r];
          for (int t : cToks) {
            const int at = position[t];
            if (s > 0) token[(size_t)s * T + t] = decAliased[monomerOfToken[t]][rPtr ? (unsigned char)rPtr[at] : (unsigned char)'-'];
            if (hasDel) dele[(size_t)s * T + t] = src->delAt(base + (size_t)at);
          }
        }
      }
    }
  } else {
    token.resize(T);
    for (int t = 0; t < T; ++t) token[t] = alias(tokenClass_[t]);
    dele.assign(T, 0);
  }
  std::vector<double> profile((size_t)T * NUM_TOKENS, 0.0), deletionMean(T, 0.0);
  for (int t = 0; t < T; ++t) profile[(size_t)t * NUM_TOKENS + alias(tokenClass_[t])] = 1.0;
  for (size_t j = 0; j < poolCols.size(); ++j) {
    const int c = poolCols[j];
    const FlatA3m& uA3m = pools[c].u;
    const std::vector<int>& u = uniqueUnpaired[j];
    const size_t width = uA3m.width;
    const int* const lut = decAliased[chainMonomer[c]].data();
    const double invDenom = (double)u.size();
    const bool noBig = uA3m.bigDels.empty();
    std::vector<double> colProf(width * NUM_TOKENS, 0.0), colDelMean(width, 0.0);
    constexpr size_t BX = 64;
    uint32_t countsTile[BX * NUM_TOKENS];
    int64_t dsumTile[BX];
    for (size_t x0 = 0; x0 < width; x0 += BX) {
      const size_t bxLen = std::min(BX, width - x0);
      std::memset(countsTile, 0, bxLen * NUM_TOKENS * sizeof(uint32_t));
      std::memset(dsumTile, 0, bxLen * sizeof(int64_t));
      for (int r : u) {
        const size_t base = (size_t)r * width + x0;
        const char* const rPtr = uA3m.seqs.data() + base;
        for (size_t bx = 0; bx < bxLen; ++bx) ++countsTile[bx * NUM_TOKENS + lut[(unsigned char)rPtr[bx]]];
        if (uA3m.rowHasDel[(size_t)r]) {
          if (noBig) {
            const uint8_t* const dPtr = uA3m.dels8.data() + base;
            for (size_t bx = 0; bx < bxLen; ++bx) dsumTile[bx] += dPtr[bx];
          } else {
            for (size_t bx = 0; bx < bxLen; ++bx) dsumTile[bx] += uA3m.delAt(base + bx);
          }
        }
      }
      for (size_t bx = 0; bx < bxLen; ++bx) {
        double* const dst = colProf.data() + (x0 + bx) * NUM_TOKENS;
        const uint32_t* const src = countsTile + bx * NUM_TOKENS;
        for (int k = 0; k < NUM_TOKENS; ++k) dst[k] = (double)src[k] / invDenom;
        colDelMean[x0 + bx] = (double)dsumTile[bx] / invDenom;
      }
    }
    for (int t : chainTokens[c]) {
      const size_t p = (size_t)position[t];
      std::memcpy(profile.data() + (size_t)t * NUM_TOKENS, colProf.data() + p * NUM_TOKENS, NUM_TOKENS * sizeof(double));
      deletionMean[t] = colDelMean[p];
    }
  }
  for (int ci = 0; ci < C; ++ci) {
    if (chainMonomer[ci] == PROTEIN || chainTokens[ci].empty()) continue;
    for (int s = 0; s < S; ++s) {
      bool gapped = true;
      for (int t : chainTokens[ci]) if (token[(size_t)s * T + t] != gapTok) { gapped = false; break; }
      if (gapped) for (int t : chainTokens[ci]) token[(size_t)s * T + t] = token[t];
    }
  }
  F.S = S;
  F.msaTokens = std::move(token);
  F.msaDeletions = std::move(dele);
  {
    const int W = 2 * NUM_TOKENS + 1;
    F.tokenFeatures.assign((size_t)T * W, 0.f);
    for (int t = 0; t < T; ++t) {
      float* row = &F.tokenFeatures[(size_t)t * W];
      row[tokenClass_[t]] = 1.f;
      for (int k = 0; k < NUM_TOKENS; ++k) row[NUM_TOKENS + k] = (float)profile[(size_t)t * NUM_TOKENS + k];
      row[2 * NUM_TOKENS] = (float)deletionMean[t];
    }
  }

  // --- the rest of the dict
  F.residueIndex.resize(T); F.chainIndex.resize(T); F.entityIndex.resize(T); F.symmetryIndex.resize(T);
  if (std::any_of(chains.begin(), chains.end(), [](const Chain* c) { return c->cyclic; })) {
    F.cyclicPeriod.assign(T, 0);
    for (int t = 0; t < T; ++t)
      if (chains[tokenChain[t]]->cyclic) F.cyclicPeriod[t] = (int)chains[tokenChain[t]]->codes.size();
  }
  for (int t = 0; t < T; ++t) {
    F.residueIndex[t] = position[t];
    F.chainIndex[t] = tokenChain[t];
    F.entityIndex[t] = chainEntity[tokenChain[t]];
    F.symmetryIndex[t] = chainCopy[tokenChain[t]];
  }
  auto checkedFloat = [](double v, const char* what) -> float {
    if (!std::isfinite(v) || std::fabs(v) > (double)std::numeric_limits<float>::max())
      throw std::runtime_error(std::string("OFold: ") + what + " out of float32 range");
    return (float)v;
  };
  F.atomToToken = atomToken;
  F.referencePositions.resize((size_t)A * 3);
  for (int a = 0; a < A; ++a)
    for (int x = 0; x < 3; ++x) F.referencePositions[(size_t)a * 3 + x] = checkedFloat(pos[a][x], "reference position");
  std::vector<int> spaceMap(spaces, -1);
  int nextSpace = 0;
  for (int s = 0; s < spaces; ++s) if (counts[s] > 0) spaceMap[s] = nextSpace++;
  F.referenceSpaceId.resize(A);
  for (int a = 0; a < A; ++a) F.referenceSpaceId[a] = spaceMap[atomComp[a]];
  F.referenceCharges.resize(A);
  for (int a = 0; a < A; ++a) F.referenceCharges[a] = checkedFloat(atomCharge[a], "reference charge");
  F.atomIsPolymer.resize(A);
  for (int a = 0; a < A; ++a) F.atomIsPolymer[a] = isPolymerKind(chains[F.atomChain[a]]->kind) ? 1 : 0;
  F.tokenChain = tokenChain;
  F.tokenResidue = position;

  // --- templates (processor._template_features)
  const int NT = NUM_TEMPLATE_SLOTS;
  std::vector<double> tpos((size_t)NT * T * 4 * 3, 0.0), present((size_t)NT * T * 4, 0.0);
  std::vector<int> residue((size_t)NT * T, tok("A")), frameOf((size_t)NT * T, -1);
  for (int t = 0; t < T; ++t) residue[t] = GAP();
  int packed = 0;
  std::map<std::pair<int, int>, int> packedOf;
  for (int ci = 0; ci < C; ++ci) {
    const Chain& ch = *chains[ci];
    if (ch.templates.empty() || !isPolymerKind(ch.kind)) continue;
    std::set<int> distinct;
    for (int t : chainTokens[ci]) distinct.insert(position[t]);
    if ((int)distinct.size() < MIN_EVIDENCE_CHAIN_LENGTH) continue;
    std::vector<std::vector<int>> posToTokens(lengths[ci]);
    for (int t : chainTokens[ci]) posToTokens[position[t]].push_back(t);
    for (size_t slot = 0; slot < ch.templates.size() && slot < (size_t)MAX_TEMPLATES; ++slot) {
      const Template& tm = ch.templates[slot];
      for (int t : chainTokens[ci]) residue[slot * T + t] = gapTok;
      auto pk = packedOf.find({ci, (int)slot});
      const int frame = pk != packedOf.end() ? pk->second : (packedOf[{ci, (int)slot}] = packed++);
      // _template_chain: the template's first chain, every residue (unresolved ones included), N CA C CB (or C4' C1' C3' C1')
      TemplatePolicy policy;
      policy.seqres = true;
      cif_detail::checkTemplateCif(tm.mmcif);
      const TemplateStructure s = residuesFromCif(tm.mmcif, nullptr, policy);
      const std::array<std::string, 4> names = ch.kind == "protein" ? std::array<std::string, 4>{"N", "CA", "C", "CB"}
                                                                      : std::array<std::string, 4>{"C4'", "C1'", "C3'", "C1'"};
      const int monomer = ch.kind == "protein" ? PROTEIN : ch.kind == "rna" ? RNA : DNA;
      for (auto& [q, si] : tm.map) {
        if (si < 0 || si >= (int)s.residues.size())
          throw std::runtime_error("OFold: template index " + std::to_string(si) + " is past the template chain's " + std::to_string(s.residues.size()) + " residues");
        const TemplateResidue& r = s.residues[si];
        int cls;
        if (const std::string* exact = standardToken(monomer, r.resName)) cls = tok(*exact);
        else {
          const Entry* d = nullptr;
          try { d = &entry(r.resName); } catch (const std::exception&) { d = nullptr; }   // (`ccd.get(rn) or {}`)
          cls = std::get<1>(tokenClass(r.resName, d, monomer));
        }
        if (q < 0 || q >= lengths[ci]) continue;
        const std::array<double, 3>* atomPtrs[4] = {r.atom(names[0]), r.atom(names[1]), r.atom(names[2]), r.atom(names[3])};
        for (int t : posToTokens[q]) {
          for (int i = 0; i < 4; ++i) {
            const auto* p = atomPtrs[i];
            const size_t at = (((size_t)slot * T + t) * 4 + i);
            if (p) {   // (AlphaFold 3's Structure holds coordinates as float32)
              for (int x = 0; x < 3; ++x) tpos[at * 3 + x] = (double)checkedFloat((*p)[x], "template coordinate");
              present[at] = 1.0;
            } else {
              for (int x = 0; x < 3; ++x) tpos[at * 3 + x] = 0.0;
              present[at] = 0.0;
            }
          }
          residue[slot * T + t] = cls;
          frameOf[slot * T + t] = frame;
        }
      }
    }
  }
  // _template_geometry
  std::vector<double> pb((size_t)NT * T * 3), pbm((size_t)NT * T), bbm((size_t)NT * T);
  std::vector<std::array<std::array<double, 3>, 3>> rot((size_t)NT * T);
  const int glyTok = tok("G");
  std::array<bool, NUM_TEMPLATE_SLOTS> slotActive{};
  for (int s = 0; s < NT; ++s) {
    bool active = false;
    for (int t = 0; t < T; ++t) if (frameOf[(size_t)s * T + t] >= 0) { active = true; break; }
    slotActive[s] = active;
    if (!active) continue;
    for (int t = 0; t < T; ++t) {
      const size_t st = (size_t)s * T + t;
      if (frameOf[st] < 0) continue;
      const double* n = &tpos[(st * 4 + 0) * 3];
      const double* a = &tpos[(st * 4 + 1) * 3];
      const double* c = &tpos[(st * 4 + 2) * 3];
      const double* b = &tpos[(st * 4 + 3) * 3];
      const bool gly = residue[st] == glyTok;
      for (int x = 0; x < 3; ++x) pb[st * 3 + x] = gly ? a[x] : b[x];
      pbm[st] = gly ? present[st * 4 + 1] : present[st * 4 + 3];
      double first[3], second[3];
      for (int x = 0; x < 3; ++x) { first[x] = c[x] - a[x]; second[x] = n[x] - a[x]; }
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e1[3], e2[3], e3[3];
      const double n1 = norm(first) + 1e-06;
      for (int x = 0; x < 3; ++x) e1[x] = first[x] / n1;
      const double dot = second[0] * e1[0] + second[1] * e1[1] + second[2] * e1[2];
      for (int x = 0; x < 3; ++x) e2[x] = second[x] - dot * e1[x];
      const double n2 = norm(e2) + 1e-06;
      for (int x = 0; x < 3; ++x) e2[x] = e2[x] / n2;
      e3[0] = e1[1] * e2[2] - e1[2] * e2[1]; e3[1] = e1[2] * e2[0] - e1[0] * e2[2]; e3[2] = e1[0] * e2[1] - e1[1] * e2[0];
      for (int x = 0; x < 3; ++x) { rot[st][0][x] = e1[x]; rot[st][1][x] = e2[x]; rot[st][2][x] = e3[x]; }
      bbm[st] = present[st * 4 + 0] * present[st * 4 + 1] * present[st * 4 + 2];
    }
  }
  float lower[39], upper[39];
  {
    const double step = (50.75 - 3.25) / 38.0;
    for (int i = 0; i < 39; ++i) {
      const float v = (float)(i == 38 ? 50.75 : (double)i * step + 3.25);
      lower[i] = v * v;
    }
    for (int i = 0; i < 38; ++i) upper[i] = lower[i + 1];
    upper[38] = 1e8f;
  }
  bool anyActiveTemplate = false;
  for (int s = 0; s < NT; ++s) anyActiveTemplate |= slotActive[s];
  if (skipZeroTemplateBuffers && !anyActiveTemplate) {
    F.emptyTemplates = true;
    F.residueTypeIds = std::move(residue);
    return F;
  }
  F.distogram.assign((size_t)NT * T * T * 39, 0.f);
  F.pseudoBetaMask.assign((size_t)NT * T * T, 0.f);
  F.unitVector.assign((size_t)NT * T * T * 3, 0.f);
  F.backboneFrameMask.assign((size_t)NT * T * T, 0.f);
  std::vector<int> negJList;
  detail::ActiveTemplateSoa activeJ;
  negJList.reserve(T);
  activeJ.reserve(T);
#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = lf::detail::hasAvx512F();
#else
  const bool useAvx512 = false;
#endif
#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = !useAvx512 && lf::detail::hasAvx2();
#else
  const bool useAvx2 = false;
#endif
  for (int s = 0; s < NT; ++s) {
    if (!slotActive[s]) continue;
    negJList.clear();
    activeJ.clear();
    const size_t sBase = (size_t)s * T;
    for (int j = 0; j < T; ++j) {
      const size_t sj = sBase + j;
      if (frameOf[sj] >= 0) {
        const double* const aj = &tpos[(sj * 4 + 1) * 3];
        const double* const pbj = &pb[sj * 3];
        activeJ.j.push_back(j);
        activeJ.frame.push_back(frameOf[sj]);
        activeJ.pbm.push_back(pbm[sj]);
        activeJ.bbm.push_back(bbm[sj]);
        activeJ.pb0.push_back(pbj[0]);
        activeJ.pb1.push_back(pbj[1]);
        activeJ.pb2.push_back(pbj[2]);
        activeJ.a0.push_back(aj[0]);
        activeJ.a1.push_back(aj[1]);
        activeJ.a2.push_back(aj[2]);
        if (std::signbit(aj[0]) && std::signbit(aj[1]) && std::signbit(aj[2])) negJList.push_back(j);
      }
    }
    const size_t nAct = activeJ.j.size();
    const int* const actJ = activeJ.j.data();
    const int* const actFrame = activeJ.frame.data();
    const double* const actPbm = activeJ.pbm.data();
    const double* const actBbm = activeJ.bbm.data();
    const double* const actPb0 = activeJ.pb0.data();
    const double* const actPb1 = activeJ.pb1.data();
    const double* const actPb2 = activeJ.pb2.data();
    const double* const actA0 = activeJ.a0.data();
    const double* const actA1 = activeJ.a1.data();
    const double* const actA2 = activeJ.a2.data();
    for (int i = 0; i < T; ++i) {
      const size_t si = sBase + i;
      const int fi = frameOf[si];
      const size_t rowBase = si * (size_t)T;
      if (fi < 0) {
        for (int j : negJList) {
          float* const u = &F.unitVector[(rowBase + (size_t)j) * 3];
          u[0] = -0.0f; u[1] = -0.0f; u[2] = -0.0f;
        }
        continue;
      }
      const double* const ai = &tpos[(si * 4 + 1) * 3];
      const double ai0 = ai[0], ai1 = ai[1], ai2 = ai[2];
      const double pbi0 = pb[si * 3], pbi1 = pb[si * 3 + 1], pbi2 = pb[si * 3 + 2];
      const double pbmi = pbm[si], bbmi = bbm[si];
      const double r00 = rot[si][0][0], r01 = rot[si][0][1], r02 = rot[si][0][2];
      const double r10 = rot[si][1][0], r11 = rot[si][1][1], r12 = rot[si][1][2];
      const double r20 = rot[si][2][0], r21 = rot[si][2][1], r22 = rot[si][2][2];
      if (nAct < (size_t)T) {
        const double d0n = 0.0 - ai0, d1n = 0.0 - ai1, d2n = 0.0 - ai2;
        const bool negSign0 = std::signbit(r00 * d0n + r01 * d1n + r02 * d2n);
        const bool negSign1 = std::signbit(r10 * d0n + r11 * d1n + r12 * d2n);
        const bool negSign2 = std::signbit(r20 * d0n + r21 * d1n + r22 * d2n);
        if (negSign0 || negSign1 || negSign2) {
          const float u0 = negSign0 ? -0.0f : 0.0f;
          const float u1 = negSign1 ? -0.0f : 0.0f;
          const float u2 = negSign2 ? -0.0f : 0.0f;
          for (int j = 0; j < T; ++j) {
            if (frameOf[sBase + j] >= 0) continue;
            float* const u = &F.unitVector[(rowBase + (size_t)j) * 3];
            u[0] = u0; u[1] = u1; u[2] = u2;
          }
        }
      }
      float* const distRow = F.distogram.data() + rowBase * 39;
      float* const pbmRow = F.pseudoBetaMask.data() + rowBase;
      float* const bbmRow = F.backboneFrameMask.data() + rowBase;
      float* const unitRow = F.unitVector.data() + rowBase * 3;
#if LF_OFOLD_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512 && nAct >= 8) {
        detail::templateGeometryRowAvx512(
            nAct, fi, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            actJ, actFrame, actPbm, actBbm, actPb0, actPb1, actPb2, actA0, actA1, actA2,
            lower, upper, distRow, pbmRow, bbmRow, unitRow);
      } else
#endif
#if LF_OFOLD_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && nAct >= 4) {
        detail::templateGeometryRowAvx2(
            nAct, fi, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            actJ, actFrame, actPbm, actBbm, actPb0, actPb1, actPb2, actA0, actA1, actA2,
            lower, upper, distRow, pbmRow, bbmRow, unitRow);
      } else
#endif
      {
        (void)useAvx512;
        (void)useAvx2;
        detail::templateGeometryRowScalar(
            0, nAct, fi, ai0, ai1, ai2, pbi0, pbi1, pbi2, pbmi, bbmi,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            actJ, actFrame, actPbm, actBbm, actPb0, actPb1, actPb2, actA0, actA1, actA2,
            lower, upper, distRow, pbmRow, bbmRow, unitRow);
      }
    }
  }
  F.residueTypeIds = std::move(residue);
  return F;
}

}  // namespace ofold

// ---------------------------------------------------------------- the export: model.idx/model.bin, pdb.template, confidence
LF_PART_FN(3) OfoldExport exportOfold(const Args& args, bool streamZeroTemplates = false)
#if LF_PART_HAS(3)
{
  OfoldExport out;
  if (!args.has("no-weights")) throw std::runtime_error("the native featuriser writes the input alone: pass --no-weights");
  // the input flags the other AF3-lineage featurisers read and OFold's does not: refused by name rather than dropped. (Its
  // own: job, sequence, kinds, ligands, a3m, paired-a3m, search, max-msa, seed, ccd. Every other flag on the command
  // line - the standalone binary hands its whole command line here - is the fold's, and passes.)
  static const std::set<std::string> REFUSED = {"pair-by", "search-templates", "template", "template-search-chains",
      "template-slots", "template-pad", "no-span-chains", "modify", "max-extra", "msa-mask", "contacts", "contacts-top",
      "mfold", "mfold-weights", "mfold-ensemble", "mfold-out", "max-template-date", "physicality", "prepared", "affinity",
      "affinity-binder", "affinity-coords", "atomize", "annotated-topology", "searched", "method"};
  for (auto& f : args.list) {
    if (f.compare(0, 2, "--") != 0) continue;
    const std::string n = f.substr(2, f.find('=') == std::string::npos ? std::string::npos : f.find('=') - 2);
    if (n == "smiles") throw std::runtime_error("OFold: SMILES ligands are not ported (OFold embeds them with its own RDKit pipeline); give the ligand by CCD code");
    if (n == "cyclic-chains" || n == "cyclic")
      throw std::runtime_error("ofold reads cyclic chains from the job (cyclicChains, or an entry's \"cyclic\": true), not --" + n);
    if (REFUSED.count(n)) throw std::runtime_error("ofold takes no --" + n + " (its featuriser does not read it)");
  }
  if (ofold::cifPath(args.option("job")))
    throw std::runtime_error("ofold reads an AlphaFold 3 JSON job (--job=<job.json>) or --sequence; a CIF job is not ported for it");
  ofold::Input in;
  const std::string jobPath = args.option("job"), sequence = upper(trimWs(args.option("sequence")));
  if (!jobPath.empty()) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    for (const char* n : {"kinds", "ligands"})
      if (!args.option(n).empty()) throw std::runtime_error(std::string("--") + n + " describes a --sequence input; a job names its own chains");
    in = ofold::inputFromJob(readFile(jobPath));
  } else {
    if (sequence.empty()) throw std::runtime_error("the native featuriser needs --job or --sequence");
    const auto seqs = splitNonEmpty(sequence, ':');
    auto kinds = splitNonEmpty(args.option("kinds"), ',');
    if (kinds.size() > seqs.size()) throw std::runtime_error("--kinds names more chains than --sequence has");
    kinds.resize(seqs.size(), "protein");
    std::vector<std::string> ids;
    auto label = [](size_t a) { std::string s; for (long at = (long)a; at >= 0; at = at / 26 - 1) s.insert(s.begin(), (char)('A' + at % 26)); return s; };
    for (size_t i = 0; i < seqs.size(); ++i) {
      if (kinds[i] != "protein" && kinds[i] != "rna" && kinds[i] != "dna") throw std::runtime_error("--kinds: " + kinds[i] + " is not protein, rna or dna");
      ofold::Chain c; c.kind = kinds[i]; c.id = label(i); c.codes = ofold::polymerCodes(kinds[i], seqs[i]);
      in.chains.push_back(c);
    }
    for (auto& code : splitNonEmpty(args.option("ligands"), ',')) {
      ofold::Chain c; c.kind = "ligand"; c.id = label(in.chains.size()); c.codes = {ccdCode(code)};
      in.chains.push_back(c);
    }
  }
  // --a3m / --paired-a3m: one alignment a protein chain, in chain order; --search: the ColabFold MMseqs2 server's
  {
    std::vector<ofold::Chain*> proteins;
    for (auto& c : in.chains) if (c.kind == "protein") proteins.push_back(&c);
    const auto unpaired = splitNonEmpty(args.option("a3m"), ','), paired = splitNonEmpty(args.option("paired-a3m"), ',');
    const bool given = !unpaired.empty() || !paired.empty();
    bool carried = false;
    for (auto* c : proteins) if ((c->hasUnpaired && !c->unpaired.empty()) || (c->hasPaired && !c->paired.empty())) carried = true;
    if ((given || args.has("search")) && carried) throw std::runtime_error("the job carries its alignments; --a3m/--search would replace them");
    if (given && args.has("search")) throw std::runtime_error("--search and --a3m both name the MSA");
    if (given) {
      if (unpaired.size() != proteins.size() || (!paired.empty() && paired.size() != proteins.size()))
        throw std::runtime_error("OFold takes one alignment a protein chain: --a3m=<a.a3m>,<b.a3m>,... (" + std::to_string(proteins.size()) + " protein chains)");
      for (size_t i = 0; i < proteins.size(); ++i) {
        proteins[i]->hasUnpaired = true; proteins[i]->unpaired = readAlignment(trimWs(unpaired[i]));
        if (!paired.empty()) { proteins[i]->hasPaired = true; proteins[i]->paired = readAlignment(trimWs(paired[i])); }
      }
    }
    if (args.has("search")) {
      if (proteins.empty()) throw std::runtime_error("--search: no protein chain to search for");
      auto say = [&](const std::string& m) { fprintf(stderr, "search: %s\n", m.c_str()); };
      std::vector<std::string> unique;
      // each distinct chain searched once (its letters as the job gives them), the distinct chains paired
      std::vector<std::string> letters;
      for (auto& c : in.chains) if (c.kind == "protein") {
        static const std::map<std::string, char> one = {{"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'}, {"CYS", 'C'},
          {"GLN", 'Q'}, {"GLU", 'E'}, {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'}, {"MET", 'M'},
          {"PHE", 'F'}, {"PRO", 'P'}, {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
        std::string s;
        for (auto& code : c.codes) { auto it = one.find(code); s += it == one.end() ? 'X' : it->second; }
        letters.push_back(s);
        if (std::find(unique.begin(), unique.end(), s) == unique.end()) unique.push_back(s);
      }
      std::vector<std::string> unpairedOf, pairedOf(unique.size());
      for (size_t i = 0; i < unique.size(); ++i) unpairedOf.push_back(search::searchOne(unique[i], say).a3m);
      if (unique.size() > 1) pairedOf = search::searchPaired(unique, say);
      for (size_t i = 0; i < proteins.size(); ++i) {
        const size_t u = std::find(unique.begin(), unique.end(), letters[i]) - unique.begin();
        proteins[i]->hasUnpaired = true; proteins[i]->unpaired = unpairedOf[u];
        if (unique.size() > 1) { proteins[i]->hasPaired = true; proteins[i]->paired = pairedOf[u]; }
      }
      if (unique.size() == 1) out.searchA3m = unpairedOf[0];
      out.said.push_back("search: " + std::to_string(unique.size()) + " distinct protein chains searched");
    }
  }
  int maxMsa = ofold::MAX_MSA_DEPTH;
  if (args.has("max-msa")) throw std::runtime_error("--max-msa: want a whole number of rows from 1");
  {
    const std::string rawMaxMsa = args.option("max-msa", std::to_string(ofold::MAX_MSA_DEPTH));
    const double v = jsNumberOf(rawMaxMsa);
    if (!jsIsInteger(v) || v < 1 || v > INT32_MAX) throw std::runtime_error("--max-msa=" + rawMaxMsa + ": want a whole number of rows from 1");
    maxMsa = (int)v;
  }
  double seed = 1;
  if (args.given("seed")) {
    const std::string text = args.option("seed");
    seed = text.find_first_not_of(" \t\n\r\v\f") == std::string::npos ? NAN : jsNumberOf(text);
    if (!jsIsInteger(seed) || seed < 0) throw std::runtime_error("--seed=" + args.option("seed") + ": want a whole number from 0");
  } else if (in.hasSeed) seed = in.seed;
  ofold::CcdSource ccd(args);
  if (!in.userCcd.empty()) ccd.addUser(in.userCcd);
  ofold::Features F = ofold::featurise(in, ccd, maxMsa, streamZeroTemplates);

  Entries& E = out.entries;
  const int T = F.T, A = F.A;
  E.m("ofold", 1);
  E.m("ofold.tokens", T);
  E.m("ofold.atoms", A);
  E.m("ofold.msaRows", F.S);
  E.m("ofold.templateSlots", ofold::NUM_TEMPLATE_SLOTS);
  E.m("ofold.atomFeatureWidth", 1 + ofold::ELEMENT_VOCAB + 4 * ofold::NAME_VOCAB);
  E.m("ofold.tokenFeatureWidth", 2 * ofold::NUM_TOKENS + 1);
  E.m("ofold.seed", seed);
  // (the one entry outside ofold.: the sampler reads its schedule's ending as every family's dialect states it - OFold's
  // 'replace' ending, AlphaFold 3's N + 1 points with the last set to 0: af3/src/sampler.cuh sample())
  E.m("trunk.dialect.sampler.scheduleTail", 2);
  auto ones = [](int n) { return std::vector<int>(n, 1); };
  std::vector<int> tokenIndex(T);
  std::iota(tokenIndex.begin(), tokenIndex.end(), 0);
  E.i("ofold.token_mask", ones(T));
  E.i("ofold.residue_index", std::move(F.residueIndex));
  E.i("ofold.chain_index", std::move(F.chainIndex));
  if (!F.cyclicPeriod.empty()) E.i("ofold.cyclic_period", std::move(F.cyclicPeriod));
  E.i("ofold.entity_index", std::move(F.entityIndex));
  E.i("ofold.symmetry_index", std::move(F.symmetryIndex));
  E.i("ofold.token_index", std::move(tokenIndex));
  E.t("ofold.atom_features", std::move(F.atomFeatures));
  E.i("ofold.atom_to_token", std::move(F.atomToToken));
  E.i("ofold.atom_mask", ones(A));
  E.t("ofold.reference_positions", std::move(F.referencePositions));
  E.i("ofold.reference_space_id", std::move(F.referenceSpaceId));
  E.i("ofold.atom_token_index", std::move(F.atomTokenIndex));
  E.i("ofold.token_representative_atom_index", std::move(F.representative));
  E.i("ofold.frame_atom_index", std::move(F.frameAtomIndex));
  E.i("ofold.frame_mask", std::move(F.frameMask));
  E.t("ofold.token_features", std::move(F.tokenFeatures));
  E.i("ofold.reference_mask", ones(A));
  E.t("ofold.reference_charges", std::move(F.referenceCharges));
  E.t("ofold.token_bonds", std::move(F.tokenBonds));
  E.i("ofold.msa_tokens", std::move(F.msaTokens));
  E.i("ofold.msa_deletion_counts", std::move(F.msaDeletions));
  E.i("ofold.atom_is_polymer", std::move(F.atomIsPolymer));
  if (F.emptyTemplates) {
    const size_t nPairs = (size_t)ofold::NUM_TEMPLATE_SLOTS * (size_t)T * (size_t)T;
    E.zeroFloat("ofold.template.distogram", nPairs * 39);
    E.zeroFloat("ofold.template.pseudo_beta_mask", nPairs);
    E.i("ofold.template.residue_type_ids", std::move(F.residueTypeIds));
    E.zeroFloat("ofold.template.unit_vector", nPairs * 3);
    E.zeroFloat("ofold.template.backbone_frame_mask", nPairs);
  } else {
    E.t("ofold.template.distogram", std::move(F.distogram));
    E.t("ofold.template.pseudo_beta_mask", std::move(F.pseudoBetaMask));
    E.i("ofold.template.residue_type_ids", std::move(F.residueTypeIds));
    E.t("ofold.template.unit_vector", std::move(F.unitVector));
    E.t("ofold.template.backbone_frame_mask", std::move(F.backboneFrameMask));
  }

  // the structure's records, in OFold's atom order (its chains grouped by entity), and the output's tokens
  out.chainIds = F.chainIds;
  const std::vector<char> pdbLetters = pdbChainLetters(F.chainIds);
  auto letterOf = [&](int c) -> char { return pdbLetters[c]; };
  auto appendQuote = [](std::string& o, const std::string& s) {
    o += '"';
    for (unsigned char c : s) {
      if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
      else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
      else o += (char)c;
    }
    o += '"';
  };
  auto appendInt = [](std::string& o, int v) {
    char b[16];
    char* p = b + sizeof b;
    unsigned int uv = v < 0 ? (unsigned int)(-(int64_t)v) : (unsigned int)v;
    do { *--p = (char)('0' + (uv % 10)); uv /= 10; } while (uv);
    if (v < 0) *--p = '-';
    o.append(p, (size_t)(b + sizeof b - p));
  };
  auto appendPadStart = [](std::string& o, const char* s, size_t len, size_t n) {
    if (len < n) o.append(n - len, ' ');
    o.append(s, len);
  };
  auto appendPadStartInt = [](std::string& o, int v, size_t n) {
    char b[16];
    char* p = b + sizeof b;
    unsigned int uv = v < 0 ? (unsigned int)(-(int64_t)v) : (unsigned int)v;
    do { *--p = (char)('0' + (uv % 10)); uv /= 10; } while (uv);
    if (v < 0) *--p = '-';
    const size_t len = (size_t)(b + sizeof b - p);
    if (len < n) o.append(n - len, ' ');
    o.append(p, len);
  };
  auto appendFixed3Int = [](std::string& o, int v) {
    char b[24];
    char* p = b + 20;
    unsigned int uv = (unsigned int)v;
    do { *--p = (char)('0' + (uv % 10)); uv /= 10; } while (uv);
    b[20] = '.'; b[21] = '0'; b[22] = '0'; b[23] = '0';
    const size_t len = (size_t)(b + 24 - p);
    if (len < 8) o.append(8 - len, ' ');
    o.append(p, len);
  };
  std::string pdb, atomMetadata;
  pdb.reserve((size_t)A * 82 + F.chainIds.size() * 4 + 8);
  atomMetadata.reserve((size_t)A * 48);
  const bool hasBonds = !in.bonds.empty();
  std::map<ofold::AtomKey, int> atomOrder;
  const auto& elems = elementSymbols();
  for (int a = 0; a < A; ++a) {
    const int c = F.atomChain[a];
    const std::string& kind = F.chainKinds[c];
    const bool het = F.atomHetero[a];
    const std::string& rawRes = F.atomResName[a];
    std::string resNameBuf;
    const std::string* resPtr = &rawRes;
    if (!het && (kind == "dna" || kind == "rna") && rawRes != "UNK" && rawRes.size() < 3) {
      resNameBuf.assign(3 - rawRes.size(), ' ');
      resNameBuf += rawRes;
      resPtr = &resNameBuf;
    }
    const std::string& resName = *resPtr;
    const int z = F.atomElement[a];
    const std::string& element = elems[z - 1];
    const std::string& name = F.keys[a].atom;
    const int molecule = kind == "protein" ? 1 : kind == "dna" ? 2 : kind == "rna" ? 3 : 4;
    if (hasBonds) atomOrder[F.keys[a]] = a;
    if (a) atomMetadata += ',';
    atomMetadata += '['; appendInt(atomMetadata, a); atomMetadata += ',';
    appendQuote(atomMetadata, F.keys[a].chain); atomMetadata += ',';
    appendInt(atomMetadata, F.keys[a].residue); atomMetadata += ',';
    appendQuote(atomMetadata, resName); atomMetadata += ',';
    appendQuote(atomMetadata, name); atomMetadata += ',';
    appendQuote(atomMetadata, element); atomMetadata += ',';
    atomMetadata += (char)('0' + molecule); atomMetadata += ',';
    atomMetadata += het ? '1' : '0'; atomMetadata += ']';
    pdb.append(het ? "HETATM" : "ATOM  ", 6);
    appendPadStartInt(pdb, (a + 1) % 100000, 5);
    pdb += ' ';
    if (name.size() < 4 && element.size() == 1) {
      pdb += ' ';
      pdb.append(name.data(), name.size());
      if (name.size() + 1 < 4) pdb.append(3 - name.size(), ' ');
    } else {
      const size_t nCopy = std::min<size_t>(name.size(), 4);
      pdb.append(name.data(), nCopy);
      if (nCopy < 4) pdb.append(4 - nCopy, ' ');
    }
    pdb += ' ';
    appendPadStart(pdb, resName.data(), std::min<size_t>(resName.size(), 3), 3);
    pdb += ' ';
    pdb += letterOf(c);
    {
      const size_t before = pdb.size();
      appendPadStartInt(pdb, F.keys[a].residue, 4);
      const size_t written = pdb.size() - before;
      if (written < 8) pdb.append(8 - written, ' ');
    }
    appendFixed3Int(pdb, a / 1000);
    appendFixed3Int(pdb, a % 1000);
    pdb.append("   0.000  1.00  0.00          ", 30);
    appendPadStart(pdb, element.data(), element.size(), 2);
    pdb += '\n';
    if (a + 1 == A || F.atomChain[a + 1] != c) pdb.append("TER\n", 4);
  }
  if (hasBonds) {   // a LINK record for each declared bond, first (the port copies every line that is not an atom record)
    std::vector<std::pair<LinkEnd, LinkEnd>> bonds;
    auto chainOf = [&](const std::string& id) {
      for (size_t c = 0; c < F.chainIds.size(); ++c) if (F.chainIds[c] == id) return std::string(1, letterOf((int)c));
      return id;
    };
    for (auto& [x, y] : in.bonds) bonds.push_back({LinkEnd{chainOf(x.chain), x.residue, x.atom}, LinkEnd{chainOf(y.chain), y.residue, y.atom}});
    std::vector<std::string> records;
    for (size_t at = 0; at < pdb.size();) {
      size_t end = pdb.find('\n', at);
      records.push_back(pdb.substr(at, end - at));
      at = end == std::string::npos ? pdb.size() : end + 1;
    }
    std::string links;
    for (auto& line : pdbLinkRecords(records, bonds)) links += line + "\n";
    if (!links.empty()) pdb = links + pdb;
  }
  pdb.append("END\n", 4);
  out.pdb = std::move(pdb);
  std::string conf;
  conf.reserve((size_t)T * 14 + atomMetadata.size() + in.bonds.size() * 16 + 128);
  conf += "{\"tokens\":[";
  for (int t = 0; t < T; ++t) { if (t) conf += ','; appendInt(conf, t); }
  conf += "],\"token_chain_ids\":[";
  for (int t = 0; t < T; ++t) { if (t) conf += ','; appendQuote(conf, F.chainIds[F.tokenChain[t]]); }
  conf += "],\"token_res_ids\":[";
  for (int t = 0; t < T; ++t) { if (t) conf += ','; appendInt(conf, F.tokenResidue[t] + 1); }
  conf += "],\"atoms\":[";
  conf += atomMetadata;
  conf += "],\"bonds\":[";
  for (size_t b = 0; b < in.bonds.size(); ++b) {
    if (b) conf += ',';
    conf += '['; appendInt(conf, atomOrder.at(in.bonds[b].first)); conf += ','; appendInt(conf, atomOrder.at(in.bonds[b].second)); conf += ']';
  }
  conf += "]}";
  out.confidence = std::move(conf);
  out.said.push_back("ofold: " + std::to_string(T) + " tokens, " + std::to_string(A) + " atoms, " + std::to_string(F.S) + " MSA rows, "
                     + std::to_string(F.chainIds.size()) + " chains");
  return out;
}
#else
;
#endif

inline void featuriseOfoldInto(const Args& args, const std::string& dir) {
  OfoldExport out = exportOfold(args, /*streamZeroTemplates=*/true);
  fetch::makeDirs(dir);
  auto write = [](const std::string& path, const std::string& text) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const bool whole = fwrite(text.data(), 1, text.size(), f) == text.size();
    if (fclose(f) != 0 || !whole) throw std::runtime_error("cannot write " + path);
  };
  write(dir + "/pdb.template", out.pdb);                    // (BEFORE the entries: model.idx releases a waiting fold)
  write(dir + "/confidence.template.json", out.confidence);
  std::string ids;
  for (auto& id : out.chainIds) ids += id + "\n";
  write(dir + "/chain_ids.txt", ids);
  if (!out.searchA3m.empty()) write(dir + "/search.a3m", out.searchA3m);
  out.entries.write(dir);
  for (auto& line : out.said) printf("%s\n", line.c_str());
  fflush(stdout);
}

}  // namespace lf
