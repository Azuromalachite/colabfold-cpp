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
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <map>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "af3_export.h"
#include "entries.h"
#include "fetch.h"
#include "pdb.h"
#include "search.h"
#include "templates.h"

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
inline bool isProteinLetter(const std::string& t) { return t.size() == 1 && std::string("ACDEFGHIKLMNPQRSTVWYXZBJUO").find(t[0]) != std::string::npos; }
// CLASS_MONOMER
inline int classMonomer(int t) {
  const std::string& n = tokens()[t];
  if (n.compare(0, 4, "RNA_") == 0) return RNA;
  if (n.compare(0, 4, "DNA_") == 0) return DNA;
  return isProteinLetter(n) ? PROTEIN : NONE;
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
inline std::string centreName(int monomer) { return monomer == PROTEIN ? "CA" : monomer == RNA || monomer == DNA ? "C1'" : ""; }
inline std::array<std::string, 3> frameNames(int monomer) {
  if (monomer == PROTEIN) return {"N", "CA", "C"};
  if (monomer == RNA || monomer == DNA) return {"C1'", "C3'", "C4'"};
  return {"", "", ""};
}
inline std::string representativeName(int token, int monomer) {
  const std::string& n = tokens()[token];
  if (n == "G") return "CA";
  if (n == "RNA_A" || n == "RNA_G" || n == "DNA_A" || n == "DNA_G") return "C4";
  if (n == "RNA_C" || n == "RNA_U" || n == "DNA_C" || n == "DNA_T") return "C2";
  return monomer == PROTEIN ? "CB" : monomer == RNA || monomer == DNA ? "C1'" : "";
}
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
inline int alias(int t) {
  static const std::vector<int> A = [] {
    std::vector<int> a(NUM_TOKENS);
    std::iota(a.begin(), a.end(), 0);
    a[tok("B")] = tok("D"); a[tok("Z")] = tok("E"); a[tok("U")] = tok("C"); a[tok("J")] = tok("X"); a[tok("O")] = tok("X");
    return a;
  }();
  return A[t];
}
// _DECODE: encode_sequence over all 128 ASCII codes for one monomer type (row 0: every code <unk>)
inline int decode(int monomer, int letter) {
  static const std::vector<std::array<int, 128>> D = [] {
    std::vector<std::array<int, 128>> d(4);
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
  if (letter < 0 || letter >= 128) throw std::runtime_error("OFold: an alignment holds a character outside ASCII");
  return D[monomer][letter];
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
  Json parsed = parseJson(text);
  const Json* job = parsed.isArray() ? (parsed.a.empty() ? nullptr : &parsed.a[0]) : &parsed;
  if (!job || !job->isObject()) throw std::runtime_error("OFold: the job is not a JSON object");
  const Json* dialect = job->get("dialect");
  if (Json::absent(dialect) || !dialect->isString() || dialect->s != "alphafold3")
    throw std::runtime_error("OFold reads an AlphaFold 3 job in the alphafold3 dialect (\"dialect\": \"alphafold3\")");
  Input in;
  if (const Json* u = job->get("userCCD"); !Json::absent(u)) in.userCcd = u->s;
  if (const Json* seeds = job->get("modelSeeds"); !Json::absent(seeds)) {
    const Json* first = seeds->isArray() ? (seeds->a.empty() ? nullptr : &seeds->a[0]) : seeds;
    if (first) { in.hasSeed = true; in.seed = jsToNumber(first); }
  }
  auto str = [](const Json* v) { return v && v->isString() ? v->s : std::string(); };
  const Json* sequences = job->get("sequences");
  if (Json::absent(sequences) || !sequences->isArray() || sequences->a.empty())
    throw std::runtime_error("OFold: the job lists no sequences");
  std::set<std::string> seenIds;
  for (auto& entry : sequences->a) {
    if (!entry.isObject() || entry.o.size() != 1)
      throw std::runtime_error("OFold: each entry of `sequences` is an object with one key (protein, rna, dna or ligand)");
    const std::string kind = entry.o[0].first;
    if (kind != "protein" && kind != "rna" && kind != "dna" && kind != "ligand")
      throw std::runtime_error("OFold: a sequence of kind " + kind + " (protein, rna, dna and ligand are AlphaFold 3's)");
    if (!entry.o[0].second.isObject()) throw std::runtime_error("OFold: the " + kind + " entry is not an object");
    const Json& body = entry.o[0].second;
    std::vector<std::string> ids;
    const Json* id = body.get("id");
    if (id && id->isArray()) for (auto& v : id->a) ids.push_back(str(&v));
    else ids.push_back(str(id));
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
      const std::string sequence = str(body.get("sequence"));
      if (sequence.empty()) throw std::runtime_error("OFold: the " + kind + " chain " + ids[0] + " has no sequence");
      proto.codes = polymerCodes(kind, sequence);
      if (const Json* mods = body.get("modifications"); !Json::absent(mods) && mods->isArray())
        for (auto& m : mods->a) {
          const Json* code = m.get(kind == "protein" ? "ptmType" : "modificationType");
          const Json* at = m.get(kind == "protein" ? "ptmPosition" : "basePosition");
          const double p = jsToNumber(at);
          if (!jsIsInteger(p) || p < 1 || p > (double)proto.codes.size())
            throw std::runtime_error("OFold: modification " + str(code) + " at " + jsNumber(p) + " is not a residue of its chain");
          proto.codes[(size_t)p - 1] = str(code);
        }
      if (const Json* u = body.get("unpairedMsa"); !Json::absent(u)) { proto.hasUnpaired = true; proto.unpaired = u->s; }
      if (const Json* p = body.get("pairedMsa"); !Json::absent(p)) { proto.hasPaired = true; proto.paired = p->s; }
      if (const Json* ts = body.get("templates"); !Json::absent(ts) && ts->isArray())
        for (auto& t : ts->a) {
          Template tm;
          tm.mmcif = str(t.get("mmcif"));
          const Json *q = t.get("queryIndices"), *s = t.get("templateIndices");
          if (Json::absent(q) || Json::absent(s) || q->a.size() != s->a.size())
            throw std::runtime_error("OFold: a template needs queryIndices and templateIndices, two lists of one length");
          for (size_t k = 0; k < q->a.size(); ++k) {
            const int qi = (int)q->a[k].n, si = (int)s->a[k].n;
            auto it = std::find_if(tm.map.begin(), tm.map.end(), [&](auto& e) { return e.first == qi; });
            if (it == tm.map.end()) tm.map.push_back({qi, si}); else it->second = si;
          }
          proto.templates.push_back(tm);
        }
    }
    for (auto& cid : ids) { Chain c = proto; c.id = cid; in.chains.push_back(c); }
  }
  // covalent_bond_pairs: the declared bonds but the coordination ones (bondedAtomTypes metalc)
  if (const Json* pairs = job->get("bondedAtomPairs"); !Json::absent(pairs) && pairs->isArray()) {
    const Json* types = job->get("bondedAtomTypes");
    for (size_t i = 0; i < pairs->a.size(); ++i) {
      if (!Json::absent(types) && i < types->a.size() && str(&types->a[i]) == "metalc") continue;
      auto end = [&](const Json& e) { return AtomKey{str(&e.a[0]), (int)e.a[1].n, str(&e.a[2])}; };
      in.bonds.push_back({end(pairs->a[i].a[0]), end(pairs->a[i].a[1])});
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
    std::vector<size_t> starts;
    for (size_t at = 0; at < text.size(); at = text.find('\n', at), at = at == std::string::npos ? text.size() : at + 1)
      if (text.compare(at, 5, "data_") == 0) starts.push_back(at);
    for (size_t i = 0; i < starts.size(); ++i) {
      std::string block = text.substr(starts[i], (i + 1 < starts.size() ? starts[i + 1] : text.size()) - starts[i]);
      std::string code = cifValue(block, "_chem_comp.id");
      if (code.empty()) code = trimWs(block.substr(5, block.find('\n') - 5));
      user[code] = block;
    }
  }
  std::string text(const std::string& code) const {
    auto it = user.find(code);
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
  const size_t b = raw.find_first_not_of(" \t\r\n"), e = raw.find_last_not_of(" \t\r\n");
  if (b == std::string::npos) return false;
  const std::string t = raw.substr(b, e - b + 1);
  // (Python's float(): digits with single underscores between them, or nan / inf / infinity in any case)
  static const std::regex number(R"(^[+-]?((\d(_?\d)*)(\.(\d(_?\d)*)?)?|\.\d(_?\d)*)([eE][+-]?\d(_?\d)*)?$)");
  static const std::regex special(R"(^[+-]?(nan|inf|infinity)$)", std::regex::icase);
  if (std::regex_match(t, special)) {
    const bool negative = t[0] == '-';
    const char c = (char)std::tolower((unsigned char)t[t[0] == '+' || negative ? 1 : 0]);
    out = c == 'n' ? std::nan("") : (negative ? -INFINITY : INFINITY);
    return true;
  }
  if (!std::regex_match(t, number)) return false;
  std::string digits;
  for (char ch : t) if (ch != '_') digits += ch;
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
  for (auto& row : atoms.rows) {
    d.names.push_back(trimWs(row[cName]));
    d.symbols.push_back(row[cSym]);
    d.leaving.push_back(cLeave >= 0 && row[cLeave] == "Y");
    const std::string q = cCharge < 0 ? "?" : row[cCharge];
    double v = 0;
    if (q != "?" && q != ".") {
      if (!pythonFloat(q, v)) throw std::runtime_error("OFold: " + code + ": atom charge " + q + " is not a number");
    }
    d.charge.push_back(v);
  }
  // definitions._draft: the first conformer kind every atom states in full
  for (const char* field : {"pdbx_model_Cartn_%_ideal", "model_Cartn_%"}) {
    int c[3];
    bool ok = true;
    for (int a = 0; a < 3; ++a) {
      std::string name(field);
      name.replace(name.find('%'), 1, std::string(1, "xyz"[a]));
      c[a] = col(atoms, name);
      if (c[a] < 0) ok = false;
    }
    if (!ok) continue;
    std::vector<std::array<double, 3>> xyz;
    for (auto& row : atoms.rows) {
      std::array<double, 3> p{};
      for (int a = 0; a < 3 && ok; ++a) ok = pythonFloat(row[c[a]], p[a]);
      if (!ok) break;
      xyz.push_back(p);
    }
    if (ok) { d.ref = xyz; d.hasRef = true; break; }
  }
  const CifLoop bonds = loopOf(text, "_chem_comp_bond");
  const int b1 = col(bonds, "atom_id_1"), b2 = col(bonds, "atom_id_2");
  if (b1 >= 0 && b2 >= 0)
    for (auto& row : bonds.rows) d.bonds.push_back({trimWs(row[b1]), trimWs(row[b2])});
  return d;
}

inline int atomicNumber(const std::string& symbol, const std::string& code) {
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
  std::vector<int> z(n);
  for (size_t i = 0; i < n; ++i) z[i] = atomicNumber(d.symbols[i], d.code);
  std::map<std::string, int> index;
  for (size_t i = 0; i < n; ++i) index[d.names[i]] = (int)i;   // (a repeated name: the last, as a dict comprehension)
  std::vector<std::pair<int, int>> pairs;
  for (auto& [a, b] : d.bonds) {
    auto ia = index.find(a), ib = index.find(b);
    if (ia != index.end() && ib != index.end()) pairs.push_back({ia->second, ib->second});
  }
  std::vector<std::set<int>> nbr(n);
  for (auto& [a, b] : pairs) { nbr[a].insert(b); nbr[b].insert(a); }
  std::vector<bool> drop(n, false);
  for (auto& port : dropAt) {
    auto it = index.find(port);
    if (it == index.end()) continue;
    std::vector<int> stack;
    for (int j : nbr[it->second]) if (d.leaving[j]) stack.push_back(j);
    while (!stack.empty()) {
      const int j = stack.back(); stack.pop_back();
      if (drop[j]) continue;
      drop[j] = true;
      for (int k : nbr[j]) if (d.leaving[k] && !drop[k]) stack.push_back(k);
    }
  }
  Component c;
  c.code = d.code;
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
  std::vector<std::pair<std::string, std::string>> records;
  bool have = false;
  std::string header, seq;
  // str.splitlines(): \n, \r, \r\n and the rest of Python's line boundaries in ASCII (\v, \f, \x1c-\x1e)
  size_t at = 0;
  while (at <= text.size()) {
    size_t end = at;
    while (end < text.size() && !(text[end] == '\n' || text[end] == '\r' || text[end] == '\v' || text[end] == '\f' ||
                                  (text[end] >= 0x1c && text[end] <= 0x1e))) ++end;
    if (end == text.size() && at == text.size()) break;
    const std::string line = pyStrip(text.substr(at, end - at));
    size_t next = end + 1;
    if (end < text.size() && text[end] == '\r' && end + 1 < text.size() && text[end + 1] == '\n') ++next;
    at = next;
    if (line.empty() || line[0] == '#' || line[0] == ';') { if (end >= text.size()) break; continue; }
    if (line[0] == '>') {
      if (have) records.push_back({header, seq});
      header = pyStrip(line.substr(1)); seq.clear(); have = true;
    } else if (have) {
      seq += line;
    }
    if (end >= text.size()) break;
  }
  if (have) records.push_back({header, seq});
  A3m out;
  for (auto& [h, s] : records) {
    std::string rid;
    {
      size_t a = 0;
      while (a < h.size() && std::isspace((unsigned char)h[a])) ++a;
      size_t b = a;
      while (b < h.size() && !std::isspace((unsigned char)h[b])) ++b;
      rid = h.substr(a, b - a);
    }
    if (!rid.empty() && (rid.compare(0, 3, "ss_") == 0 || rid.compare(0, 3, "sa_") == 0 || rid.compare(0, 3, "aa_") == 0 ||
                         (rid.size() >= 10 && rid.compare(rid.size() - 10, 10, "_consensus") == 0)))
      continue;
    std::string row, kept;
    for (char c : s) if (c != '.') row += c;
    std::vector<int> del;
    int pending = 0;
    for (unsigned char c : row) {
      if (c >= 128) throw std::runtime_error("OFold: an A3M row holds a character outside ASCII");
      if (c <= 'Z') { kept += (char)c; del.push_back(pending); pending = 0; }
      else ++pending;
    }
    if (out.seqs.empty() && kept.size() != row.size()) throw std::runtime_error("OFold: an A3M query row carries insertions");
    out.seqs.push_back(kept);
    out.dels.push_back(del);
  }
  if (out.seqs.empty()) throw std::runtime_error("OFold: an A3M holds no rows");
  for (auto& s : out.seqs)
    if (s.size() != out.seqs[0].size()) throw std::runtime_error("OFold: A3M rows differ in aligned width");
  return out;
}
// unique_rows: the first occurrence of each row, rows also in `exclude` out
inline std::vector<int> uniqueRows(const std::vector<std::string>& rows, const std::set<std::string>& exclude = {}) {
  std::set<std::string> seen;
  std::vector<int> out;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!seen.insert(rows[i]).second) continue;
    if (!exclude.count(rows[i])) out.push_back((int)i);
  }
  return out;
}

// ---------------------------------------------------------------- the features
struct Features {
  int T = 0, A = 0, S = 0;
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
};

inline Features featurise(const Input& in, const CcdSource& ccd, int maxMsaRows) {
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

  std::vector<Component> comps;
  std::vector<int> compChain, compRes;
  std::vector<const Chain*> chains;
  std::vector<int> chainEntity, chainCopy;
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
          std::string first = fam ? fam->first : (monomer == PROTEIN ? "N" : "P");
          std::string second = fam ? fam->second : (monomer == PROTEIN ? "C" : "O3'");
          if (i > 0 && !first.empty()) drop.push_back(first);
          if (i < n - 1 && !second.empty()) drop.push_back(second);
        }
        if (auto it = declared.find({ch.id, (int)i + 1}); it != declared.end()) drop.insert(drop.end(), it->second.begin(), it->second.end());
        comps.push_back(buildComponent(d, monomer, drop));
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
    const Component& c = comps[k];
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
  auto named = [&](const std::vector<std::string>& wanted) {
    std::vector<int> out = tokenCentre;
    for (int t = 0; t < T; ++t)
      for (int a : tokenAtoms[t]) if (atomNames[a] == wanted[t]) { out[t] = a; break; }
    return out;
  };
  std::vector<std::array<int, 3>> frames(T);
  {
    std::vector<std::vector<int>> cols(3);
    for (int i = 0; i < 3; ++i) {
      std::vector<std::string> wanted(T);
      for (int t = 0; t < T; ++t) wanted[t] = frameNames(monomerOfToken[t])[i];
      cols[i] = named(wanted);
    }
    for (int t = 0; t < T; ++t) frames[t] = {cols[0][t], cols[1][t], cols[2][t]};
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
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return dist[x] < dist[y]; });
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
      std::string name = atomNames[a];
      bool encodable = name.size() <= 4;
      for (unsigned char ch : name) if (ch < 32 || ch >= 96) encodable = false;
      if (!encodable) {
        const std::string el = elementSymbols()[atomZ[a] - 1];
        const int n = ++seen[{F.atomChain[a], el}];
        name = el + std::to_string(n);
      }
      float* row = &F.atomFeatures[(size_t)a * W];
      row[0] = 1.f;
      if (atomZ[a] < 1 || atomZ[a] > ELEMENT_VOCAB) throw std::runtime_error("OFold: atomic number " + std::to_string(atomZ[a]) + " is past its vocabulary");
      row[atomZ[a]] = 1.f;     // (1 + (z - 1))
      std::string padded = name;
      padded.resize(std::max<size_t>(4, padded.size()), ' ');
      for (int c = 0; c < 4; ++c) {
        const int v = std::min(63, std::max(0, (int)(unsigned char)padded[c] - 32));
        row[1 + ELEMENT_VOCAB + c * NAME_VOCAB + v] = 1.f;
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
      const Component& c = comps[tokenComp[t]];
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
    std::vector<std::string> wanted(T);
    for (int t = 0; t < T; ++t) wanted[t] = representativeName(tokenClass_[t], monomerOfToken[t]);
    F.representative = named(wanted);
  }

  // --- token bonds (processor._token_bonds)
  F.tokenBonds.assign((size_t)T * T, 0.f);
  auto bond = [&](int ti, int tj) { if (ti != tj) F.tokenBonds[(size_t)ti * T + tj] = F.tokenBonds[(size_t)tj * T + ti] = 1.f; };
  for (size_t k = 0; k < comps.size(); ++k) {
    const Component& c = comps[k];
    if (c.encoding == EXACT && c.monomer > 0) continue;
    for (auto& [i, j] : c.bonds) bond(atomToken[compAtom0[k] + i], atomToken[compAtom0[k] + j]);
  }
  {
    std::map<AtomKey, int> keyIndex;
    for (int a = 0; a < A; ++a) keyIndex.emplace(F.keys[a], a);   // (a repeated key: the first, as Python's dict built in order keeps the LAST)
    for (int a = 0; a < A; ++a) keyIndex[F.keys[a]] = a;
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
  struct Pool { A3m u, p; };
  std::map<int, Pool> pools;
  for (int ci = 0; ci < C; ++ci) {
    const Chain& ch = *chains[ci];
    if (!used[ci] || !isPolymerKind(ch.kind)) continue;
    // (a DNA chain carries no alignment in AlphaFold 3's input)
    if (ch.kind == "dna" || !ch.hasUnpaired || ch.unpaired.empty()) continue;
    Pool pool;
    pool.u = readA3m(ch.unpaired);
    if (ch.kind == "protein" && ch.hasPaired && !ch.paired.empty()) pool.p = readA3m(ch.paired);
    else { pool.p.seqs = {pool.u.seqs[0]}; pool.p.dels = {pool.u.dels[0]}; }
    pools.emplace(ci, std::move(pool));
  }
  std::vector<int> token, dele;
  int S = 1;
  if (!pools.empty()) {
    std::vector<int> cols;
    for (auto& [c, _] : pools) cols.push_back(c);
    const int J = (int)cols.size();
    std::vector<bool> protein(J);
    std::set<std::string> queries;
    for (int j = 0; j < J; ++j) { protein[j] = chainMonomer[cols[j]] == PROTEIN; if (protein[j]) queries.insert(pools[cols[j]].u.seqs[0]); }
    std::vector<std::vector<int>> block = {std::vector<int>(J, 0)};
    if (queries.size() >= 2) {
      size_t depth = 0;
      for (int c : cols) depth = std::max(depth, pools[c].p.seqs.size());
      for (size_t k = 1; k < depth; ++k) {
        std::vector<int> cells(J, -1);
        bool any = false;
        for (int j = 0; j < J; ++j) {
          const auto& ps = pools[cols[j]].p.seqs;
          if (protein[j] && k < ps.size() && ps[k].find_first_not_of('-') != std::string::npos) { cells[j] = (int)k; any = true; }
        }
        if (any) block.push_back(cells);
      }
    }
    const size_t keptRows = std::min(block.size(), (size_t)std::max(1, maxMsaRows / 2));
    block.resize(keptRows);
    std::vector<std::vector<int>> stacks(J);
    size_t stackDepth = 0;
    for (int j = 0; j < J; ++j) {
      std::set<std::string> consumed;
      for (auto& row : block) if (row[j] >= 0) consumed.insert(pools[cols[j]].p.seqs[row[j]]);
      stacks[j] = uniqueRows(pools[cols[j]].u.seqs, consumed);
      stackDepth = std::max(stackDepth, stacks[j].size());
    }
    std::vector<std::vector<int>> pairing = block;
    std::vector<std::vector<bool>> isPaired;
    for (auto& row : block) { std::vector<bool> f(J); for (int j = 0; j < J; ++j) f[j] = row[j] >= 0; isPaired.push_back(f); }
    for (size_t r = 0; r < stackDepth; ++r) {
      std::vector<int> row(J, -1);
      for (int j = 0; j < J; ++j) if (r < stacks[j].size()) row[j] = stacks[j][r];
      pairing.push_back(row);
      isPaired.push_back(std::vector<bool>(J, false));
    }
    if ((int)pairing.size() > maxMsaRows) { pairing.resize(maxMsaRows); isPaired.resize(maxMsaRows); }
    S = (int)pairing.size();
    token.assign((size_t)S * T, GAP());
    dele.assign((size_t)S * T, 0);
    for (int t = 0; t < T; ++t) token[t] = tokenClass_[t];
    for (int j = 0; j < J; ++j) {
      const int c = cols[j];
      const Pool& pool = pools[c];
      for (int s = 0; s < S; ++s) {
        const int r = pairing[s][j];
        const std::string* row = nullptr;
        const std::vector<int>* dl = nullptr;
        if (r >= 0) {
          const A3m& src = isPaired[s][j] ? pool.p : pool.u;
          row = &src.seqs[r]; dl = &src.dels[r];
          if (row->size() != pool.u.seqs[0].size()) throw std::runtime_error("OFold: a paired A3M row's width is not its chain's");
        }
        for (int t : chainTokens[c]) {
          const int at = position[t];
          if (s > 0) token[(size_t)s * T + t] = decode(classMonomer(tokenClass_[t]), row ? (unsigned char)(*row)[at] : '-');
          dele[(size_t)s * T + t] = row ? (*dl)[at] : 0;
        }
      }
    }
  } else {
    token.assign(tokenClass_.begin(), tokenClass_.end());
    dele.assign(T, 0);
  }
  for (auto& v : token) v = alias(v);
  for (int s = 1; s < S; ++s) for (int t = 0; t < T; ++t) if (!used[tokenChain[t]]) token[(size_t)s * T + t] = GAP();
  for (int s = 0; s < S; ++s) for (int t = 0; t < T; ++t) if (!used[tokenChain[t]]) dele[(size_t)s * T + t] = 0;
  std::vector<double> profile((size_t)T * NUM_TOKENS, 0.0), deletionMean(T, 0.0);
  for (int t = 0; t < T; ++t) profile[(size_t)t * NUM_TOKENS + alias(tokenClass_[t])] = 1.0;
  for (auto& [c, pool] : pools) {
    const std::vector<int> u = uniqueRows(pool.u.seqs);
    const size_t width = pool.u.seqs[0].size();
    std::vector<double> counts(width * NUM_TOKENS, 0.0), dsum(width, 0.0);
    for (int r : u) {
      const std::string& row = pool.u.seqs[r];
      for (size_t x = 0; x < width; ++x) {
        counts[x * NUM_TOKENS + alias(decode(chainMonomer[c], (unsigned char)row[x]))] += 1;
        dsum[x] += pool.u.dels[r][x];
      }
    }
    for (int t : chainTokens[c]) {
      for (int k = 0; k < NUM_TOKENS; ++k) profile[(size_t)t * NUM_TOKENS + k] = counts[(size_t)position[t] * NUM_TOKENS + k] / (double)u.size();
      deletionMean[t] = dsum[position[t]] / (double)u.size();
    }
  }
  for (int ci = 0; ci < C; ++ci) {
    if (chainMonomer[ci] == PROTEIN || chainTokens[ci].empty()) continue;
    for (int s = 0; s < S; ++s) {
      bool gapped = true;
      for (int t : chainTokens[ci]) if (token[(size_t)s * T + t] != GAP()) { gapped = false; break; }
      if (gapped) for (int t : chainTokens[ci]) token[(size_t)s * T + t] = token[t];
    }
  }
  F.S = S;
  F.msaTokens = token;
  F.msaDeletions = dele;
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
  for (int t = 0; t < T; ++t) {
    F.residueIndex[t] = position[t];
    F.chainIndex[t] = tokenChain[t];
    F.entityIndex[t] = chainEntity[tokenChain[t]];
    F.symmetryIndex[t] = chainCopy[tokenChain[t]];
  }
  F.atomToToken = atomToken;
  F.referencePositions.resize((size_t)A * 3);
  for (int a = 0; a < A; ++a) for (int x = 0; x < 3; ++x) F.referencePositions[(size_t)a * 3 + x] = (float)pos[a][x];
  F.referenceSpaceId = atomComp;
  F.referenceCharges.resize(A);
  for (int a = 0; a < A; ++a) F.referenceCharges[a] = (float)atomCharge[a];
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
    for (size_t slot = 0; slot < ch.templates.size() && slot < (size_t)MAX_TEMPLATES; ++slot) {
      const Template& tm = ch.templates[slot];
      for (int t : chainTokens[ci]) residue[slot * T + t] = GAP();
      auto pk = packedOf.find({ci, (int)slot});
      const int frame = pk != packedOf.end() ? pk->second : (packedOf[{ci, (int)slot}] = packed++);
      // _template_chain: the template's first chain, every residue (unresolved ones included), N CA C CB (or C4' C1' C3' C1')
      TemplatePolicy policy;
      policy.seqres = true;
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
        for (int t : chainTokens[ci]) {
          if (position[t] != q) continue;
          for (int i = 0; i < 4; ++i) {
            const auto* p = r.atom(names[i]);
            const size_t at = (((size_t)slot * T + t) * 4 + i);
            if (p) {   // (AlphaFold 3's Structure holds coordinates as float32)
              for (int x = 0; x < 3; ++x) tpos[at * 3 + x] = (double)(float)(*p)[x];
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
  std::vector<double> pb((size_t)NT * T * 3), pbm((size_t)NT * T), unit((size_t)NT * T * T * 3), bbm((size_t)NT * T);
  std::vector<std::array<std::array<double, 3>, 3>> rot((size_t)NT * T);
  for (int s = 0; s < NT; ++s)
    for (int t = 0; t < T; ++t) {
      const size_t st = (size_t)s * T + t;
      const double* n = &tpos[(st * 4 + 0) * 3];
      const double* a = &tpos[(st * 4 + 1) * 3];
      const double* c = &tpos[(st * 4 + 2) * 3];
      const double* b = &tpos[(st * 4 + 3) * 3];
      const bool gly = residue[st] == tok("G");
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
  F.distogram.assign((size_t)NT * T * T * 39, 0.f);
  F.pseudoBetaMask.assign((size_t)NT * T * T, 0.f);
  F.unitVector.assign((size_t)NT * T * T * 3, 0.f);
  F.backboneFrameMask.assign((size_t)NT * T * T, 0.f);
  for (int s = 0; s < NT; ++s)
    for (int i = 0; i < T; ++i) {
      const size_t si = (size_t)s * T + i;
      const double* ai = &tpos[(si * 4 + 1) * 3];
      for (int j = 0; j < T; ++j) {
        const size_t sj = (size_t)s * T + j;
        const double same = frameOf[si] == frameOf[sj] && frameOf[si] >= 0 ? 1.0 : 0.0;
        const double pb2 = pbm[si] * pbm[sj] * same, bb2 = bbm[si] * bbm[sj] * same;
        const size_t ij = si * T + j;
        F.pseudoBetaMask[ij] = (float)pb2;
        F.backboneFrameMask[ij] = (float)bb2;
        double d2 = 0;
        for (int x = 0; x < 3; ++x) { const double d = pb[si * 3 + x] - pb[sj * 3 + x]; d2 += d * d; }
        const float d2f = (float)d2;
        for (int k = 0; k < 39; ++k)
          F.distogram[ij * 39 + k] = (float)((d2f > lower[k] && d2f < upper[k] ? 1.0 : 0.0) * pb2);
        const double* aj = &tpos[(sj * 4 + 1) * 3];
        double diff[3], local[3];
        for (int x = 0; x < 3; ++x) diff[x] = aj[x] - ai[x];
        for (int k = 0; k < 3; ++k) local[k] = rot[si][k][0] * diff[0] + rot[si][k][1] * diff[1] + rot[si][k][2] * diff[2];
        const double ln = std::sqrt(local[0] * local[0] + local[1] * local[1] + local[2] * local[2]) + 1e-06;
        for (int k = 0; k < 3; ++k) F.unitVector[ij * 3 + k] = (float)(local[k] / ln * bb2);
      }
    }
  F.residueTypeIds = residue;
  return F;
}

}  // namespace ofold

// ---------------------------------------------------------------- the export: model.idx/model.bin, pdb.template, confidence
inline OfoldExport exportOfold(const Args& args) {
  OfoldExport out;
  if (!args.has("no-weights")) throw std::runtime_error("the native featuriser writes the input alone: pass --no-weights");
  // the input flags the other AF3-lineage featurisers read and OFold's does not: refused by name rather than dropped. (Its
  // own: job, sequence, kinds, ligands, a3m, paired-a3m, search, max-msa, seed, ccd. Every other flag on the command
  // line - the standalone binary hands its whole command line here - is the fold's, and passes.)
  static const std::set<std::string> REFUSED = {"pair-by", "search-templates", "template", "template-search-chains",
      "template-slots", "template-pad", "no-span-chains", "modify", "max-extra", "msa-mask", "contacts", "contacts-top",
      "mfold", "mfold-weights", "mfold-ensemble", "mfold-out", "max-template-date", "physicality", "prepared", "affinity",
      "affinity-binder", "affinity-coords", "atomize", "annotated-topology", "searched", "cyclic"};
  for (auto& f : args.list) {
    if (f.compare(0, 2, "--") != 0) continue;
    const std::string n = f.substr(2, f.find('=') == std::string::npos ? std::string::npos : f.find('=') - 2);
    if (n == "smiles") throw std::runtime_error("OFold: SMILES ligands are not ported (OFold embeds them with its own RDKit pipeline); give the ligand by CCD code");
    if (n == "cyclic") throw std::runtime_error("OFold has no cyclic input");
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
  if (!args.option("max-msa").empty()) {
    const double v = jsNumberOf(args.option("max-msa"));
    if (!jsIsInteger(v) || v < 1) throw std::runtime_error("--max-msa=" + args.option("max-msa") + ": want a whole number of rows from 1");
    maxMsa = (int)v;
  }
  double seed = 1;
  if (!args.option("seed").empty()) {
    seed = jsNumberOf(args.option("seed"));
    if (!jsIsInteger(seed) || seed < 0) throw std::runtime_error("--seed=" + args.option("seed") + ": want a whole number from 0");
  } else if (in.hasSeed) seed = in.seed;
  ofold::CcdSource ccd(args);
  if (!in.userCcd.empty()) ccd.addUser(in.userCcd);
  const ofold::Features F = ofold::featurise(in, ccd, maxMsa);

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
  E.i("ofold.residue_index", F.residueIndex);
  E.i("ofold.chain_index", F.chainIndex);
  E.i("ofold.entity_index", F.entityIndex);
  E.i("ofold.symmetry_index", F.symmetryIndex);
  E.i("ofold.token_index", tokenIndex);
  E.t("ofold.atom_features", F.atomFeatures);
  E.i("ofold.atom_to_token", F.atomToToken);
  E.i("ofold.atom_mask", ones(A));
  E.t("ofold.reference_positions", F.referencePositions);
  E.i("ofold.reference_space_id", F.referenceSpaceId);
  E.i("ofold.atom_token_index", F.atomTokenIndex);
  E.i("ofold.token_representative_atom_index", F.representative);
  E.i("ofold.frame_atom_index", F.frameAtomIndex);
  E.i("ofold.frame_mask", F.frameMask);
  E.t("ofold.token_features", F.tokenFeatures);
  E.i("ofold.reference_mask", ones(A));
  E.t("ofold.reference_charges", F.referenceCharges);
  E.t("ofold.token_bonds", F.tokenBonds);
  E.i("ofold.msa_tokens", F.msaTokens);
  E.i("ofold.msa_deletion_counts", F.msaDeletions);
  E.i("ofold.atom_is_polymer", F.atomIsPolymer);
  E.t("ofold.template.distogram", F.distogram);
  E.t("ofold.template.pseudo_beta_mask", F.pseudoBetaMask);
  E.i("ofold.template.residue_type_ids", F.residueTypeIds);
  E.t("ofold.template.unit_vector", F.unitVector);
  E.t("ofold.template.backbone_frame_mask", F.backboneFrameMask);

  // the structure's records, in OFold's atom order (its chains grouped by entity), and the output's tokens
  out.chainIds = F.chainIds;
  static const std::string CHAIN_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  auto letterOf = [&](int c) { const std::string& id = F.chainIds[c]; return id.size() == 1 ? id : std::string(1, CHAIN_CHARACTERS[c % CHAIN_CHARACTERS.size()]); };
  auto padStart = [](const std::string& s, size_t n) { return s.size() >= n ? s : std::string(n - s.size(), ' ') + s; };
  auto padEnd = [](const std::string& s, size_t n) { return s.size() >= n ? s : s + std::string(n - s.size(), ' '); };
  auto fixed3 = [](double v) { char b[64]; snprintf(b, sizeof b, "%.3f", v); return std::string(b); };
  auto quote = [](const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
      if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
      else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
      else o += (char)c;
    }
    return o + "\"";
  };
  std::string pdb, atomMetadata;
  std::map<ofold::AtomKey, int> atomOrder;
  for (int a = 0; a < A; ++a) {
    const int c = F.atomChain[a];
    const std::string& kind = F.chainKinds[c];
    const bool het = F.atomHetero[a];
    std::string resName = F.atomResName[a];
    if (!het && (kind == "dna" || kind == "rna") && resName != "UNK") resName = padStart(resName, 3);
    const int z = F.atomElement[a];
    const std::string element = elementSymbols()[z - 1];
    const std::string symbol = element.size() == 1 ? element : element.substr(0, 1) + [&] {
      std::string r = element.substr(1); for (auto& ch : r) ch = (char)std::tolower((unsigned char)ch); return r; }();
    const std::string& name = F.keys[a].atom;
    const std::string field = name.size() < 4 && symbol.size() == 1 ? padEnd(" " + name, 4) : padEnd(name, 4).substr(0, 4);
    const int molecule = kind == "protein" ? 1 : kind == "dna" ? 2 : kind == "rna" ? 3 : 4;
    atomOrder[F.keys[a]] = a;
    atomMetadata += (a ? "," : "") + std::string("[") + std::to_string(a) + "," + quote(F.keys[a].chain) + "," + std::to_string(F.keys[a].residue)
                  + "," + quote(resName) + "," + quote(name) + "," + quote(element) + "," + std::to_string(molecule) + "," + (het ? "1" : "0") + "]";
    pdb += std::string(het ? "HETATM" : "ATOM  ") + padStart(std::to_string((a + 1) % 100000), 5) + " " + field + " "
         + padStart(resName.substr(0, 3), 3) + " " + letterOf(c) + padEnd(padStart(std::to_string(F.keys[a].residue), 4), 8)
         + padStart(fixed3(std::floor(a / 1000.0)), 8) + padStart(fixed3(a % 1000), 8) + padStart(fixed3(0), 8)
         + "  1.00  0.00          " + padStart(element, 2) + "\n";
    if (a + 1 == A || F.atomChain[a + 1] != c) pdb += "TER\n";
  }
  {   // a LINK record for each declared bond, first (the port copies every line that is not an atom record)
    std::vector<std::pair<LinkEnd, LinkEnd>> bonds;
    auto chainOf = [&](const std::string& id) { for (size_t c = 0; c < F.chainIds.size(); ++c) if (F.chainIds[c] == id) return letterOf((int)c); return id; };
    for (auto& [x, y] : in.bonds) bonds.push_back({LinkEnd{chainOf(x.chain), x.residue, x.atom}, LinkEnd{chainOf(y.chain), y.residue, y.atom}});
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
  for (int t = 0; t < T; ++t) conf += (t ? "," : "") + std::to_string(t);
  conf += "],\"token_chain_ids\":[";
  for (int t = 0; t < T; ++t) conf += (t ? "," : "") + quote(F.chainIds[F.tokenChain[t]]);
  conf += "],\"token_res_ids\":[";
  for (int t = 0; t < T; ++t) conf += (t ? "," : "") + std::to_string(F.tokenResidue[t] + 1);
  conf += "],\"atoms\":[" + atomMetadata + "],\"bonds\":[";
  for (size_t b = 0; b < in.bonds.size(); ++b)
    conf += (b ? "," : "") + std::string("[") + std::to_string(atomOrder.at(in.bonds[b].first)) + "," + std::to_string(atomOrder.at(in.bonds[b].second)) + "]";
  out.confidence = conf + "]}";
  out.said.push_back("ofold: " + std::to_string(T) + " tokens, " + std::to_string(A) + " atoms, " + std::to_string(F.S) + " MSA rows, "
                     + std::to_string(F.chainIds.size()) + " chains");
  return out;
}

inline void featuriseOfoldInto(const Args& args, const std::string& dir) {
  OfoldExport out = exportOfold(args);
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
