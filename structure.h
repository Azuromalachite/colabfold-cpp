// Shared atom records and mmCIF output for native folding backends.
#pragma once
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

// An input directory's text files that are read after its tensors (template.pdb, components.txt, chain_ids.txt), held open from before its
// tensors are read. The directory may be gone by then: the standalone featuriser's is under /dev/shm, which systemd-logind
// empties when the user's last session closes (RemoveIPC), and a missing template.pdb reads as an older exporter's input -
// every element written C, no bonds, three-letter ligand codes. An open file outlives its name. Linux; elsewhere the path
inline std::map<std::string, int>& heldFiles() { static std::map<std::string, int> held; return held; }
inline void holdFiles(const std::string& dir, const std::vector<std::string>& names) {      // (the input before this one's: let go)
#ifdef __linux__
  for (auto& [path, fd] : heldFiles()) close(fd);
  heldFiles().clear();
  for (const std::string& n : names) { int fd = open((dir + "/" + n).c_str(), O_RDONLY | O_CLOEXEC); if (fd >= 0) heldFiles()[dir + "/" + n] = fd; }
#endif
}
inline std::string heldPath(const std::string& path) {        // where to open it now
#ifdef __linux__
  auto it = heldFiles().find(path);
  if (it != heldFiles().end()) {
    const std::string at = "/proc/self/fd/" + std::to_string(it->second);
    if (access(at.c_str(), R_OK) == 0) return at;
  }
#endif
  return path;
}

struct ScoreAtom {
  size_t slot;                 // the atom's dense slot (its coordinates: x[3 * slot ..])
  std::string chain, res, name, element;
  std::string comp;            // the residue's whole CCD code (res is the PDB's three columns of it)
  int seq; char icode; bool het;
  int molecule = 0;           // 0 unknown, 1 protein, 2 DNA, 3 RNA, 4 non-polymer
};

// The atoms as the PDB writes them: template.pdb's records when the exporter wrote one, else the
// batch's own (writePdb's fallback)
// A PDB's records: the slot from the x column (template.pdb), or (coords given) each record's own
// coordinates, its slot its index
inline std::vector<ScoreAtom> pdbAtoms(std::istream& in, std::vector<float>* coords, bool singleModel = false) {
  struct RawAtom { ScoreAtom atom; float xyz[3]; char alt; double occ; size_t resGroup; };
  std::vector<RawAtom> raw;
  auto trim = [](std::string s) { size_t a = s.find_first_not_of(' '), b = s.find_last_not_of(' ');
                                   return a == std::string::npos ? std::string() : s.substr(a, b - a + 1); };
  std::string line;
  bool seenModel = false;
  std::string lastResKey;
  size_t resGroup = 0;
  std::vector<std::pair<double, char>> chosenAlt;  // per residue: best (occupancy, altLoc)
  while (std::getline(in, line)) {
    if (singleModel && line.compare(0, 6, "MODEL ") == 0) {
      if (seenModel) throw std::runtime_error("multiple MODEL records: split the PDB before scoring");
      seenModel = true;
    }
    if (line.size() < 54 || (line.compare(0, 4, "ATOM") && line.compare(0, 6, "HETATM"))) continue;
    RawAtom r{};
    ScoreAtom& a = r.atom;
    if (coords) {
      for (int k = 0; k < 3; ++k) r.xyz[k] = std::stof(line.substr(30 + 8 * k, 8));
    } else {
      a.slot = (size_t)std::lround(std::stod(line.substr(30, 8)));
    }
    a.het = !line.compare(0, 6, "HETATM");
    a.name = trim(line.substr(12, 4)); a.res = trim(line.substr(17, 3)); a.comp = a.res; a.chain = line.substr(21, 1);
    a.seq = std::stoi(line.substr(22, 5));      // (from residue 10,000 on, the insertion code's column holds a digit: pdb.h)
    a.icode = line[26] >= '0' && line[26] <= '9' ? ' ' : line[26];
    // (to the line's end, not columns 77-78: template.pdb's x holds the atom's slot, and from slot 10,000 on it is nine
    // characters in an eight-character field - every column after it one to the right, so a chlorine read " C" and was
    // written to the mmCIF as carbon; a one-letter element read blank and fell back to its name's first letter)
    a.element = line.size() > 76 ? trim(line.substr(76)) : std::string();
    r.alt = line[16];
    r.occ = line.size() >= 60 ? std::atof(line.substr(54, 6).c_str()) : 1.0;
    const std::string resKey = a.chain + '\x1f' + std::to_string(a.seq) + a.icode;
    if (chosenAlt.empty() || resKey != lastResKey) {
      lastResKey = resKey;
      resGroup = chosenAlt.size();
      chosenAlt.push_back({-1.0, ' '});
    }
    r.resGroup = resGroup;
    if (r.alt != ' ') {
      auto& best = chosenAlt[resGroup];
      if (best.second == ' ' || r.occ > best.first || (r.occ == best.first && r.alt < best.second))
        best = {r.occ, r.alt};
    }
    raw.push_back(std::move(r));
  }
  std::vector<ScoreAtom> out;
  out.reserve(raw.size());
  for (auto& r : raw) {
    if (r.alt != ' ' && r.alt != chosenAlt[r.resGroup].second) continue;
    if (coords) {
      r.atom.slot = out.size();
      for (int k = 0; k < 3; ++k) coords->push_back(r.xyz[k]);
    }
    out.push_back(std::move(r.atom));
  }
  return out;
}
// The fold's chain ids in asym order, as its input named them (<data dir>/chain_ids.txt, one a line, which the exporter
// writes for a job): what chainLabel returns, so the structure and confidence files carry the job's own ids as AlphaFold 3's
// do. Per thread, as a resident server's lanes each fold their own input. Empty: the positional labels.
inline std::vector<std::string>& chainNames() { static thread_local std::vector<std::string> names; return names; }
inline void loadChainNames(const std::string& dir) {
  chainNames().clear();
  std::ifstream in(heldPath(dir + "/chain_ids.txt"));
  for (std::string line; std::getline(in, line);) if (!line.empty()) chainNames().push_back(line);
}
// A chain's label from its asymId (1-based): the input's id, else A ... Z, AA, AB ... - the confidence
// files' and AF3's
inline std::string outputChainLabel(int asym, const std::vector<std::string>& names) {
  if (asym >= 1 && asym <= (int)names.size()) return names[asym - 1];
  std::string s;
  for (int at = asym - 1; at >= 0; at = at / 26 - 1) s.insert(s.begin(), (char)('A' + at % 26));
  return s;
}
inline std::string chainLabel(int asym) { return outputChainLabel(asym, chainNames()); }
inline const std::map<std::string, char>& aminoAcids() {
  static const std::map<std::string, char> m = {
    {"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'}, {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'},
    {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'}, {"MET", 'M'}, {"PHE", 'F'},
    {"PRO", 'P'}, {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
  return m;
}
inline bool isNucleotide(const std::string& r) {
  return r == "A" || r == "C" || r == "G" || r == "U" || r == "DA" || r == "DC" || r == "DG" || r == "DT";
}

struct Residue { std::vector<size_t> atoms; char aa; std::string key; };

// chains in file order; a chain is a polymer if any residue is an amino acid or a nucleotide, and
// protein if any is an amino acid (a modified residue rides along with its chain, as in AF3)
struct ScoreChain { std::string id; std::vector<Residue> residues; bool protein = false, polymer = false; };
inline std::vector<ScoreChain> scoreChains(const std::vector<ScoreAtom>& atoms) {
  std::vector<ScoreChain> chains;
  for (size_t i = 0; i < atoms.size(); ++i) {
    const ScoreAtom& a = atoms[i];
    if (chains.empty() || chains.back().id != a.chain) { chains.push_back({}); chains.back().id = a.chain; }
    ScoreChain& c = chains.back();
    std::string key = std::to_string(a.seq) + a.icode + a.res;
    if (c.residues.empty() || c.residues.back().key != key) {
      auto it = aminoAcids().find(a.res);
      c.residues.push_back({ {}, it == aminoAcids().end() ? 'X' : it->second, key });
      // (UNK, a protein chain's unknown residue - an X in its sequence - is protein as AlphaFold 3 has it: a chain of them
      // was written a non-polymer entity of several residues, which a reader refuses)
      if ((it != aminoAcids().end() || a.res == "UNK") && !a.het) c.protein = c.polymer = true;
      if (isNucleotide(a.res) && !a.het) c.polymer = true;
      if (a.molecule == 1) c.protein = c.polymer = true;
      if (a.molecule == 2 || a.molecule == 3) c.polymer = true;
    }
    c.residues.back().atoms.push_back(i);
  }
  return chains;
}

// The structure as mmCIF (AlphaFold 3's own output format), for --out=*.cif: the PDB's records as
// an _atom_site table, the supplied per-atom pLDDT in B_iso_or_equiv (omitted
// when no confidence head supplied it). Each chain its own entity; a polymer
// residue carries label_seq_id - its position in its chain, 1..N, as mmCIF and AF3's own writer
// number it - and its authored number as auth_seq_id; a ligand '.'. Returns the slots in record order, as writePdb does.
inline std::vector<size_t> writeCif(const std::string& path, const std::vector<float>& x, const float* bfactors,
                                    const std::vector<ScoreAtom>& atoms,
                                    const std::vector<std::pair<size_t, size_t>>& links = {}) {
  const auto chains = scoreChains(atoms);
  bool hasPolymer = false;
  for (const auto& chain : chains) hasPolymer |= chain.polymer;
  // one ENTITY per distinct chain (its residue names in order), as mmCIF means it and AF3's own
  // writer does: copies of one sequence share it (one entity a chain also broke AF3's reader past
  // ten entities - it paired chain A with another entity's sequence)
  std::vector<int> entityOf(chains.size());
  std::vector<size_t> firstOfEntity;
  {
    std::map<std::string, int> byContent;
    for (size_t c = 0; c < chains.size(); ++c) {
      std::string key = chains[c].polymer ? "P" : "L";
      for (auto& r : chains[c].residues) key += " " + atoms[r.atoms[0]].comp;
      auto it = byContent.find(key);
      if (it == byContent.end()) { it = byContent.emplace(key, (int)firstOfEntity.size() + 1).first; firstOfEntity.push_back(c); }
      entityOf[c] = it->second;
    }
  }
  std::vector<size_t> order;
  std::string name = path.substr(path.find_last_of('/') + 1);
  name = name.substr(0, name.find_last_of('.'));
  for (char& c : name) if (c <= ' ' || c > '~') c = '_';      // (a data block's name is printable ASCII with no spaces)
  FILE* f = fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
  fprintf(f, "data_%s\n#\n_entry.id '%s'\n#\nloop_\n_entity.id\n_entity.type\n", name.c_str(), name.c_str());
  for (size_t e = 0; e < firstOfEntity.size(); ++e) fprintf(f, "%zu %s\n", e + 1, chains[firstOfEntity[e]].polymer ? "polymer" : "non-polymer");
  // the polymers' types and sequences, and the chains' entities (what AF3's own reader requires)
  auto dnaRes = [](const std::string& r) { return r == "DA" || r == "DC" || r == "DG" || r == "DT"; };
  auto polyType = [&](const ScoreChain& c) {
    if (c.protein) return "polypeptide(L)";
    for (auto& r : c.residues) if (atoms[r.atoms[0]].molecule == 2 || dnaRes(atoms[r.atoms[0]].res)) return "polydeoxyribonucleotide";
    return "polyribonucleotide";
  };
  // A loop with no rows is invalid CIF; ligand-only outputs have no polymer categories.
  if (hasPolymer) fprintf(f, "#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n");
  for (size_t e = 0; e < firstOfEntity.size(); ++e)
    if (chains[firstOfEntity[e]].polymer) fprintf(f, "%zu %s\n", e + 1, polyType(chains[firstOfEntity[e]]));
  if (hasPolymer) fprintf(f, "#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.hetero\n");
  for (size_t e = 0; e < firstOfEntity.size(); ++e) {
    const ScoreChain& chain = chains[firstOfEntity[e]];
    if (!chain.polymer) continue;
    for (auto& r : chain.residues) {
      const ScoreAtom& a = atoms[r.atoms[0]];
      fprintf(f, "%zu %zu %s n\n", e + 1, (size_t)(&r - chain.residues.data()) + 1, a.comp.c_str());
    }
  }
  fprintf(f, "#\nloop_\n_struct_asym.id\n_struct_asym.entity_id\n");
  for (size_t c = 0; c < chains.size(); ++c) fprintf(f, "%s %d\n", chains[c].id.c_str(), entityOf[c]);
  // each residue's label number beside its authored one (AF3's writer: structure_tables.py), which a reader needs
  // to place an atom whose auth_seq_id is not its label_seq_id
  auto insCode = [](char c) { return c == ' ' ? std::string(".") : std::string(1, c); };
  if (hasPolymer) {
    fprintf(f, "#\nloop_\n_pdbx_poly_seq_scheme.asym_id\n_pdbx_poly_seq_scheme.entity_id\n_pdbx_poly_seq_scheme.seq_id\n"
               "_pdbx_poly_seq_scheme.mon_id\n_pdbx_poly_seq_scheme.pdb_seq_num\n_pdbx_poly_seq_scheme.auth_seq_num\n"
               "_pdbx_poly_seq_scheme.pdb_strand_id\n_pdbx_poly_seq_scheme.pdb_ins_code\n_pdbx_poly_seq_scheme.hetero\n");
    for (size_t c = 0; c < chains.size(); ++c) {
      if (!chains[c].polymer) continue;
      for (size_t k = 0; k < chains[c].residues.size(); ++k) {
        const ScoreAtom& a = atoms[chains[c].residues[k].atoms[0]];
        fprintf(f, "%s %d %zu %s %d %d %s %s n\n", chains[c].id.c_str(), entityOf[c], k + 1, a.comp.c_str(), a.seq, a.seq,
                chains[c].id.c_str(), insCode(a.icode).c_str());
      }
    }
  }
  bool hasLigand = false;
  for (const auto& chain : chains) hasLigand |= !chain.polymer;
  if (hasLigand) {
    fprintf(f, "#\nloop_\n_pdbx_nonpoly_scheme.asym_id\n_pdbx_nonpoly_scheme.entity_id\n_pdbx_nonpoly_scheme.mon_id\n"
               "_pdbx_nonpoly_scheme.pdb_seq_num\n_pdbx_nonpoly_scheme.auth_seq_num\n_pdbx_nonpoly_scheme.pdb_strand_id\n"
               "_pdbx_nonpoly_scheme.pdb_ins_code\n");
    for (size_t c = 0; c < chains.size(); ++c) {
      if (chains[c].polymer) continue;
      for (const auto& r : chains[c].residues) {
        const ScoreAtom& a = atoms[r.atoms[0]];
        fprintf(f, "%s %d %s %d %d %s %s\n", chains[c].id.c_str(), entityOf[c], a.comp.c_str(), a.seq, a.seq,
                chains[c].id.c_str(), insCode(a.icode).c_str());
      }
    }
  }
  fprintf(f, "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
             "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
             "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
             "_atom_site.Cartn_z\n_atom_site.occupancy\n");
  if (bfactors) fprintf(f, "_atom_site.B_iso_or_equiv\n");
  fprintf(f, "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n");
  size_t serial = 1;
  std::vector<std::string> labelSeq(atoms.size(), ".");   // each atom's label_seq_id, for _struct_conn too
  for (size_t c = 0; c < chains.size(); ++c)
    for (size_t k = 0; k < chains[c].residues.size(); ++k)
      for (size_t i : chains[c].residues[k].atoms) if (chains[c].polymer) labelSeq[i] = std::to_string(k + 1);
  for (size_t c = 0; c < chains.size(); ++c)
    for (auto& r : chains[c].residues)
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        order.push_back(a.slot);
        std::string el = a.element.empty() ? a.name.substr(0, 1) : a.element;
        std::string atomId = a.name.find('\'') != std::string::npos ? "\"" + a.name + "\"" : a.name;
        const std::string& seq = labelSeq[i];
        fprintf(f, "%s %zu %s %s . %s %s %d %s %s %.3f %.3f %.3f 1.00", a.het ? "HETATM" : "ATOM", serial++,
                el.c_str(), atomId.c_str(), a.comp.c_str(), a.chain.c_str(), entityOf[c], seq.c_str(),
                a.icode == ' ' ? "?" : std::string(1, a.icode).c_str(), x[a.slot * 3], x[a.slot * 3 + 1], x[a.slot * 3 + 2]);
        if (bfactors) fprintf(f, " %.2f", bfactors[a.slot]);
        fprintf(f, " %d %s 1\n", a.seq, a.chain.c_str());
      }
  if (!links.empty()) {
    fprintf(f, "#\nloop_\n_struct_conn.id\n_struct_conn.conn_type_id\n");
    for (int p : {1, 2}) fprintf(f, "_struct_conn.ptnr%d_label_asym_id\n_struct_conn.ptnr%d_label_comp_id\n"
      "_struct_conn.ptnr%d_label_seq_id\n_struct_conn.ptnr%d_auth_seq_id\n_struct_conn.ptnr%d_label_atom_id\n"
      "_struct_conn.ptnr%d_auth_asym_id\n", p, p, p, p, p, p);   // (a glycan's sugars are told apart only by the auth ids)
    for (size_t k = 0; k < links.size(); ++k) {
      fprintf(f, "%zu covale", k + 1);
      for (size_t i : {links[k].first, links[k].second}) {
        const auto& a = atoms.at(i);
        fprintf(f, " %s %s %s %d \"%s\" %s", a.chain.c_str(), a.comp.c_str(), labelSeq.at(i).c_str(), a.seq, a.name.c_str(), a.chain.c_str());
      }
      fprintf(f, "\n");
    }
  }
  fprintf(f, "#\n");
  const bool bad = ferror(f) != 0;
  if (fclose(f) != 0 || bad) throw std::runtime_error("cannot write " + path);      // (a full disk shows at the close)
  return order;
}
inline bool cifPath(const std::string& p) { return p.size() > 4 && p.substr(p.size() - 4) == ".cif"; }

// Preserve declared links from the featuriser's atom records, including modified residues.
inline std::vector<std::pair<size_t, size_t>> pdbLinks(const std::string& path) {
  std::ifstream in(path);
  std::map<std::string, std::vector<size_t>> byAtom;
  std::vector<std::pair<std::string, std::string>> keys;
  auto key = [](const std::string& line, size_t start) { return line.substr(start, 4) + line.substr(start + 9, 6); };
  std::string line;
  size_t index = 0;
  while (std::getline(in, line)) {
    if ((!line.compare(0, 4, "ATOM") || !line.compare(0, 6, "HETATM")) && line.size() >= 27) {
      byAtom[key(line, 12)].push_back(index++);
    } else if (!line.compare(0, 4, "LINK") && line.size() >= 57) {
      keys.push_back({key(line, 12), key(line, 42)});
    }
  }
  // never throws: this runs when a finished fold is written, and a link it cannot place (an atom not in the records,
  // or two records sharing a PDB chain letter past 62 chains) costs only that _struct_conn row, not the structure
  std::vector<std::pair<size_t, size_t>> links;
  for (auto& k : keys) {
    auto a = byAtom.find(k.first), b = byAtom.find(k.second);
    if (a == byAtom.end() || b == byAtom.end() || a->second.size() != 1 || b->second.size() != 1) {
      fprintf(stderr, "warning: %s: LINK %s - %s names no single atom; left out of _struct_conn\n", path.c_str(),
              k.first.c_str(), k.second.c_str());
      continue;
    }
    links.push_back({a->second.front(), b->second.front()});
  }
  return links;
}
