#pragma once
/**
 * Upstream's refolding oracle (rfproteina/metrics/oracles), with LocalFold's own AlphaFold 3
 * (./cf-af3) where upstream runs DeepMind's in a container: each design that passes
 * the pre-oracle filters is refolded from its sequence alone and scored - the oracle's confidences,
 * the design-against-refold RMSDs (`all_refolding_metrics.yaml`) and the pass criteria
 * (`all_pass_criteria.yaml`), under the job's `metrics_tags`.
 *
 * Upstream builds a design's AF3 input by writing it as mmCIF and reading that back with AF3's own
 * `Input.from_mmcif` (folding_oracle.py `FoldingOracle._build_manifest`, af3_runtime.py `build_fold_input_from_cif`);
 * this writes the job that round trip produces, directly. tools/check-rfd4p-oracle.py holds it to
 * that round trip by featurising both with AlphaFold 3's own featuriser, and the scores to
 * upstream's oracle, refolding and pass-criteria managers run over the same refold.
 *
 * `oracle_apo` folds the design's chain of interest alone (`ApoOnlyTransform`), filed and scored
 * under its save_id `apo`. What is not ported is refused by name rather than approximated: a
 * covalently attached modifier (`_rename_covalent_modifiers_for_af3`), a non-standard polymer
 * residue and a chain id two chain instances share.
 */
#include "metrics.h"
#include "../featurise/cif.h"
#include "../../featurise/json.h"
#include "../../featurise/simd_detect.h"
#include <cctype>
#include <cerrno>
#include <cfenv>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <optional>
#include <sys/stat.h>
#include <sys/wait.h>
#include <tuple>
#include <unordered_map>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>

#if !LF_SIMD_X86_AVX2_CAPABLE || defined(__CUDACC__)
#undef LF_ORACLE_X86_AVX2
#define LF_ORACLE_X86_AVX2 0
#elif !defined(LF_ORACLE_X86_AVX2)
#define LF_ORACLE_X86_AVX2 1
#endif

#if !LF_ORACLE_X86_AVX2 || !LF_SIMD_X86_AVX512_CAPABLE
#undef LF_ORACLE_X86_AVX512
#define LF_ORACLE_X86_AVX512 0
#elif !defined(LF_ORACLE_X86_AVX512)
#define LF_ORACLE_X86_AVX512 1
#endif

#if LF_ORACLE_X86_AVX2
#include <immintrin.h>
#endif

#if !defined(LF_ORACLE_ZIV_EXPF)
#if (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 27))) || defined(__APPLE__)
#define LF_ORACLE_ZIV_EXPF 1
#else
#define LF_ORACLE_ZIV_EXPF 0
#endif
#endif

namespace rfd4p {
namespace oracle {
using metrics::Array;
using metrics::Gate;
using metrics::Values;

/**
 * One entry of `refolding_oracles/af3.yaml` or `af2.yaml`: its config key, `oracle_name`, template
 * query and tags, for AlphaFold 2 the `model_name` it folds with, and the save_id of its
 * pre-oracle transform where it has one (`apo`: `ApoOnlyTransform`, the chain of interest alone).
 */
struct Spec { std::string key, name, templateQuery; Gate gate; std::string model, saveId; };
inline const std::vector<Spec>& af3Specs() {
  static const std::vector<Spec> specs = {
      {"oracle", "af3", "", {{"af3_refolding", "unconditional_refolding", "motif_scaffold_refolding",
                               "internal_coordinate_motif_scaffold_refolding", "sm_binder_refolding", "ame_refolding",
                               "ame_no_ligand_refolding", "ame_original_benchmark_refolding", "disco_refolding"}, {}, {}}},
      {"oracle_ppi", "af3_ppi", "(sa_mask('C_CRD') | sa_mask('C_INTCRD')) & is_protein", {{"ppi_refolding", "antibody"}, {}, {}}},
      {"oracle_dna", "af3_dna", "sa_mask('C_CRD') & ~is_nucleic_acid", {{"dna_refolding"}, {}, {}}},
      {"oracle_apo", "af3_apo", "", {{"apo_refolding"}, {}, {}}, "", "apo"},
  };
  return specs;
}
inline const std::vector<Spec>& af2Specs() {
  static const std::vector<Spec> specs = {
      {"oracle", "af2", "", {{"af2_refolding", "unconditional_refolding", "motif_scaffold_refolding",
                               "internal_coordinate_motif_scaffold_refolding", "ame_no_ligand_refolding"}, {}, {}},
       "model_1_ptm"},
      {"oracle_ppi", "af2_ppi", "sa_mask('C_CRD')", {{"ppi_refolding", "antibody"}, {}, {}}, "model_1_multimer_v3"},
  };
  return specs;
}

[[noreturn]] inline void refuse(const std::string& why) { throw std::runtime_error(why); }

inline int runProcess(const std::vector<std::string>& args, const std::string& logPath) {
  if (args.empty()) return -1;
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
  argv.push_back(nullptr);
  std::fflush(nullptr);
  pid_t pid = ::fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    int fd = ::open(logPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
      ::dup2(fd, STDOUT_FILENO);
      ::dup2(fd, STDERR_FILENO);
      if (fd > STDERR_FILENO) ::close(fd);
    }
    ::execvp(argv[0], argv.data());
    ::_exit(127);
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// ------------------------------------------------------------------------------------------------
// The design as the oracle reads it.

inline bool isNucleicResidue(const Array& a, int i) { return metrics::nucleicLink(metrics::linkType(a, i)); }
inline bool isDnaResidue(const Array& a, int i) { return metrics::linkType(a, i) == "DNA LINKING"; }
inline bool isStandardPolymerResidue(const std::string& r) {
  return metrics::isStandardAa(r) || r == "UNK" || r == "A" || r == "C" || r == "G" || r == "U" || r == "N" ||
         r == "DA" || r == "DC" || r == "DG" || r == "DT" || r == "DN";
}

/** `get_chain_of_interest`: the designed chain's instance id and whether it is unambiguous. */
inline std::pair<std::string, bool> chainOfInterestOf(const Array& a) {
  if (a.n < 0) refuse("chainOfInterestOf: negative atom count");
  const size_t n = (size_t)a.n;
  if (a.chainIid.size() < n) refuse("chainOfInterestOf: chainIid shorter than n");
  std::set<std::string> set(a.chainIid.begin(), a.chainIid.begin() + (std::ptrdiff_t)n);
  std::vector<std::string> chains(set.begin(), set.end());
  if (chains.size() < 2) return {chains.empty() ? std::string() : chains[0], true};
  if (a.isProtein.size() < n) refuse("chainOfInterestOf: isProtein shorter than n");
  std::vector<std::string> protein;
  for (const auto& ch : chains) {
    bool all = true;
    for (int i = 0; i < a.n; ++i) if (a.chainIid[i] == ch && !a.isProtein[i]) all = false;
    if (all) protein.push_back(ch);
  }
  if (protein.size() == 1) return {protein[0], true};
  if (protein.empty()) return {chains[0], false};
  if (a.cSeq.size() < n) refuse("chainOfInterestOf: cSeq shorter than n");
  auto mean = [&](const std::string& ch, auto test) {
    int total = 0, hit = 0;
    for (int i = 0; i < a.n; ++i) if (a.chainIid[i] == ch) { ++total; hit += test(i); }
    return total > 0 ? (double)hit / total : 0.0;
  };
  std::vector<double> seq;
  for (const auto& ch : protein) seq.push_back(mean(ch, [&](int i) { return a.cSeq[i] != metrics::MASKED; }));
  const double m = *std::min_element(seq.begin(), seq.end());
  std::vector<std::string> least;
  for (size_t k = 0; k < protein.size(); ++k) if (seq[k] == m) least.push_back(protein[k]);
  if (least.size() == 1) return {least[0], true};
  if (a.crd.size() < n || a.internal.size() < n) refuse("chainOfInterestOf: crd/internal shorter than n");
  std::vector<double> crd;
  for (const auto& ch : least) {
    crd.push_back(mean(ch, [&](int i) { return (bool)a.crd[i]; }) + mean(ch, [&](int i) { return (bool)a.internal[i]; }));
  }
  const double mc = *std::min_element(crd.begin(), crd.end());
  std::vector<std::string> fewest;
  for (size_t k = 0; k < least.size(); ++k) if (crd[k] == mc) fewest.push_back(least[k]);
  return {fewest[0], fewest.size() == 1};
}

/**
 * The few selection strings upstream's oracle and refolding configs use, over the design's own
 * annotations (metrics.js names them: `crd` is C_CRD's mask, `internal` C_INTCRD's, `crdsrc`
 * SA_CRDSRC). A query this does not know is refused rather than guessed at.
 */
inline std::vector<uint8_t> mask(const Array& a, const std::string& query, const std::string& coi) {
  std::vector<uint8_t> m(a.n, 0);
  auto backbone = [&](int i) {
    const std::string& n = a.atomName[i];
    return a.isProtein[i] && (n == "N" || n == "CA" || n == "C" || n == "O");
  };
  auto ligand = [&](int i) { return !a.isPolymer[i] && a.resName[i] != "HOH"; };
  auto chainOfInterest = [&](int i) {
    if (coi.empty()) refuse("Cannot unambiguously determine chain of interest; use an explicit chain query.");
    return a.chainIid[i] == coi;
  };
  for (int i = 0; i < a.n; ++i) {
    bool v;
    if (query == "(sa_mask('C_CRD') | sa_mask('C_INTCRD')) & is_protein") v = (a.crd[i] || a.internal[i]) && a.isProtein[i];
    else if (query == "sa_mask('C_CRD') & ~is_nucleic_acid") v = a.crd[i] && !isNucleicResidue(a, i);
    else if (query == "sa_mask('C_CRD')") v = a.crd[i];
    else if (query == "is_protein_backbone") v = backbone(i);
    else if (query == "~is_chain_of_interest & (sa_mask('C_CRD') | is_dna)") v = !chainOfInterest(i) && (a.crd[i] || isDnaResidue(a, i));
    else if (query == "is_chain_of_interest & is_protein") v = chainOfInterest(i) && a.isProtein[i];
    else if (query == "~is_chain_of_interest & sa_mask('C_CRD') & is_protein_backbone") v = !chainOfInterest(i) && a.crd[i] && backbone(i);
    else if (query == "sa_mask('SA_CRDSRC') & is_protein") v = a.crdsrc[i] && a.isProtein[i];
    else if (query == "sa_mask('SA_CRDSRC') & is_protein & (atom_name == 'CA')") v = a.crdsrc[i] && a.isProtein[i] && a.atomName[i] == "CA";
    else if (query == "is_ligand") v = ligand(i);
    else if (query == "is_protein_backbone & ~sa_mask('C_CRD')") v = backbone(i) && !a.crd[i];
    else refuse("the oracle reads no selection '" + query + "'");
    m[i] = v;
  }
  return m;
}

/** An Array cut to `keep` (bonds among the kept atoms). */
inline Array subset(const Array& a, const std::vector<int>& keep) {
  if (a.n < 0) refuse("subset: negative atom count");
  if (a.coord.size() < (size_t)a.n * 3) refuse("subset: coord shorter than 3*n");
  if (a.bondType.size() < a.bonds.size()) refuse("subset: bondType shorter than bonds");
  for (const int i : keep) {
    if (i < 0 || i >= a.n) refuse("subset: keep index out of range");
  }
  Array o;
  o.n = (int)keep.size();
  std::map<int, int> at;
  for (size_t k = 0; k < keep.size(); ++k) at[keep[k]] = (int)k;
  auto pick = [&](auto& dst, const auto& src) {
    if (src.size() != (size_t)a.n) return;
    for (const int i : keep) dst.push_back(src[i]);
  };
  for (const int i : keep) for (int c = 0; c < 3; ++c) o.coord.push_back(a.coord[(size_t)i * 3 + c]);
  pick(o.resName, a.resName); pick(o.atomName, a.atomName); pick(o.element, a.element); pick(o.chainId, a.chainId);
  pick(o.insCode, a.insCode); pick(o.chainIid, a.chainIid); pick(o.compType, a.compType); pick(o.cSeq, a.cSeq);
  pick(o.resId, a.resId); pick(o.tokenId, a.tokenId); pick(o.cSec, a.cSec); pick(o.isPolymer, a.isPolymer);
  pick(o.isProtein, a.isProtein); pick(o.atomize, a.atomize); pick(o.crd, a.crd); pick(o.internal, a.internal);
  pick(o.hot, a.hot); pick(o.uii, a.uii); pick(o.hasInput, a.hasInput); pick(o.seqProb, a.seqProb);
  pick(o.charge, a.charge); pick(o.coordGroup, a.coordGroup); pick(o.molIid, a.molIid); pick(o.molEntity, a.molEntity);
  pick(o.condAt, a.condAt); pick(o.crdsrc, a.crdsrc); pick(o.grafted, a.grafted); pick(o.pnUnit, a.pnUnit);
  pick(o.crdValue, a.crdValue); pick(o.intCrd, a.intCrd);
  for (size_t k = 0; k < a.bonds.size(); ++k) {
    const auto p = at.find(a.bonds[k].first), q = at.find(a.bonds[k].second);
    if (p == at.end() || q == at.end()) continue;
    o.bonds.push_back({std::min(p->second, q->second), std::max(p->second, q->second)});
    o.bondType.push_back(a.bondType[k]);
  }
  return o;
}

/**
 * `remove_terminal_oxygen_atoms`: a non-atomized OXT of a multi-residue protein chain and OP3 of a
 * multi-residue nucleic chain go (the indices kept). Chains are instances (`chain_iid`).
 */
inline std::vector<int> withoutTerminalOxygens(const Array& a) {
  std::map<std::string, std::set<std::pair<int, std::string>>> residues;
  for (int i = 0; i < a.n; ++i) residues[a.chainIid[i]].insert({a.resId[i], a.insCode[i]});
  std::vector<int> keep;
  for (int i = 0; i < a.n; ++i) {
    const bool multi = residues[a.chainIid[i]].size() > 1;
    const bool oxt = a.atomName[i] == "OXT" && a.isProtein[i];
    const bool op3 = a.atomName[i] == "OP3" && isNucleicResidue(a, i);
    if (multi && (oxt || op3) && !a.atomize[i]) continue;
    keep.push_back(i);
  }
  return keep;
}

// ------------------------------------------------------------------------------------------------
// The AF3 job.

inline std::string jsonString(const std::string& s) {
  std::string o = "\"";
  for (const char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\t': o += "\\t"; break;
      case '\r': o += "\\r"; break;
      default:
        if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
  }
  return o + "\"";
}
/** A float32 as the shortest double that reads back as it (Python's repr of `float(np.float32)`). */
inline std::string reprFloat(float v) {
  return lf::toCharsShortest((double)v);
}
inline std::string fixed3(double v) { char b[64]; snprintf(b, sizeof b, "%.3f", v); return b; }

inline bool finiteAt(const Array& a, int i) {
  return std::isfinite(a.coord[(size_t)i * 3]) && std::isfinite(a.coord[(size_t)i * 3 + 1]) &&
         std::isfinite(a.coord[(size_t)i * 3 + 2]);
}

/** Residue spans `[start, end)` of `atoms` (indices into `a`), by chain, number, insertion code and name. */
inline std::vector<std::pair<int, int>> residueSpans(const Array& a, const std::vector<int>& atoms) {
  std::vector<std::pair<int, int>> out;
  for (size_t k = 0; k < atoms.size(); ++k) {
    const int i = atoms[k];
    if (k == 0) { out.push_back({0, 1}); continue; }
    const int p = atoms[k - 1];
    if (a.chainId[i] != a.chainId[p] || a.resId[i] != a.resId[p] || a.insCode[i] != a.insCode[p] ||
        a.resName[i] != a.resName[p]) {
      out.push_back({(int)k, (int)k + 1});
    } else {
      out.back().second = (int)k + 1;
    }
  }
  return out;
}

/** A user CCD component for one residue's atoms, as `_build_user_ccd_string` writes it from the design. */
inline std::string userCcdBlock(const Array& a, const std::vector<int>& atoms) {
  if (atoms.empty()) refuse("userCcdBlock: empty atom list");
  if (a.n < 0) refuse("userCcdBlock: negative atom count");
  if (a.coord.size() < (size_t)a.n * 3 || a.resName.size() < (size_t)a.n || a.compType.size() < (size_t)a.n ||
      a.atomName.size() < (size_t)a.n || a.element.size() < (size_t)a.n || a.charge.size() < (size_t)a.n)
    refuse("userCcdBlock: atom array shorter than n");
  if (a.bondType.size() < a.bonds.size()) refuse("userCcdBlock: bondType shorter than bonds");
  for (const int i : atoms) {
    if (i < 0 || i >= a.n) refuse("userCcdBlock: atom index out of range");
  }
  const std::string& code = a.resName[atoms[0]];
  std::string type = a.compType[atoms[0]];
  if (type.empty() || type == ".") type = "NON-POLYMER";
  auto quote = [](const std::string& v) {
    return v.find_first_of(" '\"") == std::string::npos ? v : "'" + v + "'";
  };
  std::string s = "data_" + code + "\n#\n_chem_comp.id " + code + "\n_chem_comp.name " + code + "\n_chem_comp.type " +
                  quote(type) + "\n_chem_comp.formula ?\n_chem_comp.mon_nstd_parent_comp_id ?\n_chem_comp.pdbx_synonyms ?\n"
                  "_chem_comp.formula_weight ?\n#\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n"
                  "_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n_chem_comp_atom.pdbx_aromatic_flag\n"
                  "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
                  "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n";
  std::map<int, int> at;
  for (size_t k = 0; k < atoms.size(); ++k) at[atoms[k]] = (int)k;
  for (const int i : atoms) {
    s += code + " " + quote(a.atomName[i]) + " " + a.element[i] + " " + std::to_string(a.charge[i]) + " N N " +
         reprFloat(a.coord[(size_t)i * 3]) + " " + reprFloat(a.coord[(size_t)i * 3 + 1]) + " " +
         reprFloat(a.coord[(size_t)i * 3 + 2]) + "\n";
  }
  s += "#\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
       "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n";
  for (size_t k = 0; k < a.bonds.size(); ++k) {
    if (!at.count(a.bonds[k].first) || !at.count(a.bonds[k].second)) continue;
    const int t = a.bondType[k];
    static const char* order[] = {"SING", "SING", "DOUB", "TRIP", "QUAD", "SING", "DOUB", "TRIP", "SING", "AROM"};
    const bool aromatic = t >= 5 && t <= 7;
    s += code + " " + quote(a.atomName[a.bonds[k].first]) + " " + quote(a.atomName[a.bonds[k].second]) + " " +
         order[t >= 0 && t <= 9 ? t : 1] + " " + (aromatic || t == 9 ? "Y" : "N") + "\n";
  }
  return s + "#\n";
}

/** A template chain as mmCIF: the residues' atoms, numbered in the chain's own order. */
inline std::string templateCif(const Array& a, const std::vector<int>& chainAtoms, const std::string& chain,
                               const std::vector<std::pair<int, int>>& spans, const std::vector<double>& coord) {
  std::string s = "data_template_chain_" + chain + "\n#\n_pdbx_audit_revision_history.revision_date 1900-01-01\n#\n"
                  "loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n"
                  "_entity_poly_seq.hetero\n";
  for (size_t r = 0; r < spans.size(); ++r) {
    s += "1 " + std::to_string(r + 1) + " " + a.resName[chainAtoms[spans[r].first]] + " n\n";
  }
  s += "#\n_entity_poly.entity_id 1\n_entity_poly.type 'polypeptide(L)'\n#\n_entity.id 1\n_entity.type polymer\n#\n"
       "_struct_asym.id " + chain + "\n_struct_asym.entity_id 1\n#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n"
       "_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
       "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
       "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
       "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int id = 1;
  for (size_t r = 0; r < spans.size(); ++r) {
    for (int k = spans[r].first; k < spans[r].second; ++k) {
      const int i = chainAtoms[k];
      const std::string name = a.atomName[i].find('\'') != std::string::npos ? "\"" + a.atomName[i] + "\"" : a.atomName[i];
      s += "ATOM " + std::to_string(id++) + " " + a.element[i] + " " + name + " . " + a.resName[i] + " " + chain + " 1 " +
           std::to_string(r + 1) + " ? " + fixed3(coord[(size_t)i * 3]) + " " + fixed3(coord[(size_t)i * 3 + 1]) +
           " " + fixed3(coord[(size_t)i * 3 + 2]) + " 1.00 0.00 " + std::to_string(r + 1) + " " + chain + " 1\n";
    }
  }
  return s + "#\n";
}

/** A code the Chemical Component Dictionary could name: 1-5 upper-case letters or digits. */
inline bool ccdShaped(const std::string& c) {
  if (c.empty() || c.size() > 5) return false;
  for (const char ch : c) if (!(std::isdigit((unsigned char)ch) || (ch >= 'A' && ch <= 'Z'))) return false;
  return true;
}

/** `input-components.cif` (featurise.cpp `componentDefinitions`) as `{code: its data_ block}`. */
inline std::map<std::string, std::string> readComponents(const std::string& path) {
  std::map<std::string, std::string> out;
  std::ifstream f(path);
  if (!f) return out;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  std::vector<size_t> starts;
  for (size_t at = 0; at < text.size(); at = text.find('\n', at), at = at == std::string::npos ? text.size() : at + 1) {
    if (text.compare(at, 5, "data_") == 0) starts.push_back(at);
  }
  for (size_t k = 0; k < starts.size(); ++k) {
    const std::string block = text.substr(starts[k], (k + 1 < starts.size() ? starts[k + 1] : text.size()) - starts[k]);
    const size_t eol = block.find('\n');
    std::string code = eol == std::string::npos ? block.substr(5) : block.substr(5, eol - 5);
    while (!code.empty() && std::isspace((unsigned char)code.back())) code.pop_back();
    out.emplace(std::move(code), block);
  }
  return out;
}

/** What the scoring needs again once the oracle has run: the design as it was handed over, and how its chains were named. */
struct Prepared {
  Array design;                                   // the design, terminal oxygens removed
  std::vector<std::string> foldChain;             // per atom of `design`, the chain the oracle is handed
  std::map<std::string, std::string> foldToIid;   // the oracle's chain -> the design's chain instance
  std::string job;                                // the job (alphafold3 dialect)
  // The job's chains in the order the oracle takes them (AF3's by id, AF2's by its assembly); our
  // folds name their output's chains by that position, where AlphaFold keeps the job's ids.
  std::vector<std::string> foldOrder;
  std::vector<int> foldLengths;                   // residues a chain, in that order (AF2)
};

/** `str_id_to_int_id`: an mmCIF chain id's place in AF3's chain order (A..Z, then AA, BA, ...). */
inline long chainOrderKey(const std::string& id) {
  if (id.empty()) refuse("String ID must be upper case letters, got empty string.");
  long out = 0, scale = 1;
  for (size_t i = 0; i < id.size(); ++i) {
    const char c = id[i];
    if (c < 'A' || c > 'Z') refuse("String ID must be upper case letters, got " + id + ".");
    const long digit = (long)(c - 'A' + 1);
    const long maxLong = std::numeric_limits<long>::max();
    if (digit > (maxLong - out) / scale) refuse("String ID overflows chainOrderKey: " + id + ".");
    out += digit * scale;
    if (i + 1 < id.size()) {
      if (scale > maxLong / 26) refuse("String ID overflows chainOrderKey: " + id + ".");
      scale *= 26;
    }
  }
  return out;
}
/** The name our AF3 (af3/src/sampler.cuh `chainId`) gives the k-th chain of its output. */
inline std::string positionalChain(int k) {
  std::string id;
  for (int a = k; ; a = a / 26 - 1) { id.insert(id.begin(), (char)('A' + a % 26)); if (a < 26) break; }
  return id;
}

/**
 * `_build_manifest` + `Input.from_mmcif`: the AF3 job for one design under one spec. `coi` is the
 * chain of interest (an instance id) or "" where ambiguous; a template query names its residues.
 */
inline Prepared prepare(const Array& full, const Spec& spec, const std::string& name, uint32_t seed,
                        const std::map<std::string, std::string>& components) {
  if (full.n < 0) refuse("prepare: negative atom count");
  for (const auto& [i, j] : full.bonds) {
    if (i < 0 || i >= full.n || j < 0 || j >= full.n) refuse("prepare: bond endpoint out of range");
  }
  Prepared p;
  p.design = subset(full, withoutTerminalOxygens(full));
  const Array& d = p.design;
  for (const auto& [i, j] : d.bonds) {
    if (i < 0 || i >= d.n || j < 0 || j >= d.n) refuse("prepare: bond endpoint out of range");
  }
  for (int i = 0; i < d.n; ++i) {
    if (d.resName[i] == "UNL") {
      refuse("Input structure for '" + name + "' contains residues named 'UNL'. AF3 treats 'UNL' as a reserved token "
             "and silently drops most ligand atoms.");
    }
  }
  const auto [coi, unambiguous] = chainOfInterestOf(d);
  const std::vector<uint8_t> templ = spec.templateQuery.empty() ? std::vector<uint8_t>(d.n, 0)
                                                                : mask(d, spec.templateQuery, unambiguous ? coi : "");
  // `_disambiguate_chain_ids`: a chain id two instances share would be renamed; every design
  // here names its chains uniquely, and the renaming is not ported.
  std::map<std::string, std::set<std::string>> iids;
  for (int i = 0; i < d.n; ++i) iids[d.chainId[i]].insert(d.chainIid[i]);
  for (const auto& [chain, set] : iids) {
    if (set.size() > 1) refuse("chain " + chain + " has several instances, whose renaming for AF3 is not ported");
    p.foldToIid[chain] = *set.begin();
  }
  p.foldChain = d.chainId;
  // `_rename_covalent_modifiers_for_af3`: a non-polymer bonded to a standard amino acid.
  for (size_t k = 0; k < d.bonds.size(); ++k) {
    const int i = d.bonds[k].first, j = d.bonds[k].second;
    for (const auto [poly, mod] : {std::make_pair(i, j), std::make_pair(j, i)}) {
      if (d.isPolymer[poly] && metrics::isStandardAa(d.resName[poly]) && !d.isPolymer[mod] &&
          !(d.chainId[poly] == d.chainId[mod] && d.resId[poly] == d.resId[mod])) {
        refuse("a covalently attached modifier (" + d.resName[mod] + " on " + d.resName[poly] +
               "), which the oracle would rename for AF3 - that renaming is not ported");
      }
    }
  }
  // NaN atoms are not handed over (AF3's reader refuses them).
  std::vector<int> valid;
  for (int i = 0; i < d.n; ++i) if (finiteAt(d, i)) valid.push_back(i);

  // 🔴 CHAINS IN AlphaFold 3's ORDER, BY ID, NOT THE ARRAY'S: AF3 sorts a job's chains
  // (`str_id_to_int_id`) and featurises them so, whatever order the job lists them in - a binder
  // designed as chain B beside a target A is A then B to the model. Our AF3 keeps the job's order
  // and puts every polymer before every ligand, so the job is written sorted, and a design whose
  // ligand sorts before a polymer - which our AF3 would reorder - is refused.
  std::vector<std::string> order;
  std::map<std::string, std::vector<int>> chainAtoms;
  for (const int i : valid) {
    if (!chainAtoms.count(d.chainId[i])) order.push_back(d.chainId[i]);
    chainAtoms[d.chainId[i]].push_back(i);
  }
  std::stable_sort(order.begin(), order.end(),
                   [](const std::string& x, const std::string& y) { return chainOrderKey(x) < chainOrderKey(y); });
  for (size_t k = 1; k < order.size(); ++k) {
    if (!d.isPolymer[chainAtoms[order[k - 1]][0]] && d.isPolymer[chainAtoms[order[k]][0]]) {
      refuse("ligand chain " + order[k - 1] + " sorts before polymer chain " + order[k] + ", which AlphaFold 3 keeps and "
             "our AF3 (polymers first) would reorder");
    }
  }
  p.foldOrder = order;
  std::string seqs;
  std::map<std::string, std::vector<int>> userComponents;   // first occurrence of each non-standard residue
  std::vector<std::string> userOrder;
  std::vector<int> af3ResId(d.n, 0);
  for (const std::string& chain : order) {
    const std::vector<int>& atoms = chainAtoms[chain];
    const auto spans = residueSpans(d, atoms);
    for (size_t r = 0; r < spans.size(); ++r) {
      const auto& [s, e] = spans[r];
      for (int k = s; k < e; ++k) af3ResId[atoms[k]] = (int)r + 1;
      const std::string& res = d.resName[atoms[s]];
      if (!isStandardPolymerResidue(res) && !userComponents.count(res)) {
        userComponents[res] = std::vector<int>(atoms.begin() + s, atoms.begin() + e);
        userOrder.push_back(res);
      }
    }
    const int first = atoms[0];
    std::string entry;
    if (!d.isPolymer[first]) {
      std::string codes;
      for (const auto& [s, e] : spans) codes += (codes.empty() ? "" : ", ") + jsonString(d.resName[atoms[s]]);
      entry = "{\"ligand\": {\"id\": " + jsonString(chain) + ", \"ccdCodes\": [" + codes + "]}}";
    } else {
      const bool protein = d.isProtein[first];
      const bool dna = !protein && isDnaResidue(d, first);
      std::string sequence;
      for (const auto& [s, e] : spans) {
        const std::string& r = d.resName[atoms[s]];
        if (!isStandardPolymerResidue(r)) {
          refuse("a non-standard polymer residue (" + r + "), which AF3 would take as a modification - not ported");
        }
        if (protein) {
          static const char* letters = "ARNDCQEGHILKMFPSTWYV";
          char c = 'X';
          for (int k = 0; k < 20; ++k) if (r == metrics::STANDARD_AA[k]) c = letters[k];
          sequence += c;
        } else {
          sequence += r.size() == 2 ? r[1] : r[0];   // DA -> A, A -> A
        }
      }
      std::string templates = "[]";
      if (protein) {
        std::vector<int> query;
        for (size_t r = 0; r < spans.size(); ++r) {
          bool any = false;
          for (int k = spans[r].first; k < spans[r].second; ++k) any = any || templ[atoms[k]];
          if (any) query.push_back((int)r);
        }
        if (!query.empty()) {
          std::string idx;
          for (size_t k = 0; k < query.size(); ++k) idx += (k ? ", " : "") + std::to_string(query[k]);
          templates = "[{\"mmcif\": " + jsonString(templateCif(d, atoms, chain, spans, std::vector<double>(d.coord.begin(), d.coord.end()))) + ", \"queryIndices\": [" + idx +
                      "], \"templateIndices\": [" + idx + "]}]";
        }
      }
      if (protein) {
        entry = "{\"protein\": {\"id\": " + jsonString(chain) + ", \"sequence\": " + jsonString(sequence) +
                ", \"modifications\": [], \"unpairedMsa\": \"\", \"pairedMsa\": \"\", \"templates\": " + templates + "}}";
      } else if (dna) {
        entry = "{\"dna\": {\"id\": " + jsonString(chain) + ", \"sequence\": " + jsonString(sequence) +
                ", \"modifications\": []}}";
      } else {
        entry = "{\"rna\": {\"id\": " + jsonString(chain) + ", \"sequence\": " + jsonString(sequence) +
                ", \"modifications\": [], \"unpairedMsa\": \"\"}}";
      }
    }
    seqs += (seqs.empty() ? "" : ", ") + entry;
  }
  // `bondedAtomPairs`: the bonds between residues the mmCIF's struct_conn carries - every
  // inter-residue bond but a polymer's own backbone link.
  std::string bonds;
  std::set<int> isValid(valid.begin(), valid.end());
  for (size_t k = 0; k < d.bonds.size(); ++k) {
    const int i = d.bonds[k].first, j = d.bonds[k].second;
    if (!isValid.count(i) || !isValid.count(j)) continue;
    if (d.chainId[i] == d.chainId[j] && af3ResId[i] == af3ResId[j]) continue;
    const bool backbone = d.isPolymer[i] && d.isPolymer[j] && d.chainId[i] == d.chainId[j] &&
                          (std::set<std::string>{d.atomName[i], d.atomName[j]} == std::set<std::string>{"C", "N"} ||
                           std::set<std::string>{d.atomName[i], d.atomName[j]} == std::set<std::string>{"O3'", "P"});
    if (backbone) continue;
    auto end = [&](int x) {
      return "[" + jsonString(d.chainId[x]) + ", " + std::to_string(af3ResId[x]) + ", " + jsonString(d.atomName[x]) + "]";
    };
    bonds += (bonds.empty() ? "" : ", ") + std::string("[") + end(i) + ", " + end(j) + "]";
  }
  // `_build_user_ccd_string`: every non-standard residue's definition as atomworks resolves it -
  // the input's own (its registry: an annotated input's `_chem_comp_atom`, hydrogens and all),
  // else the dictionary's, else the design's own atoms. A code shaped like a dictionary one is left
  // to AF3's own dictionary, which is the same entry.
  std::string ccd;
  for (const std::string& r : userOrder) {
    const auto it = components.find(r);
    if (it != components.end()) ccd += it->second;
    else if (!ccdShaped(r)) ccd += userCcdBlock(d, userComponents[r]);
  }
  p.job = "{\"dialect\": \"alphafold3\", \"version\": 4, \"name\": " + jsonString(name) + ", \"sequences\": [" + seqs +
          "], \"modelSeeds\": [" + std::to_string(seed) + "], \"bondedAtomPairs\": " +
          (bonds.empty() ? std::string("null") : "[" + bonds + "]") + ", \"userCCD\": " +
          (ccd.empty() ? std::string("null") : jsonString(ccd)) + "}";
  return p;
}

// ------------------------------------------------------------------------------------------------
// The fold, and what it says.

/**
 * numpy's float32 mean (`np.mean` of a float32 array): the pairwise sum numpy reduces with - eight
 * accumulators below its 128-element block, halves above - in float32, divided in float32.
 */
template <class T> inline T pairwiseSum(const T* a, size_t n) {
  if (n < 8) {
    T r = 0;   // numpy starts the short sum at -0.0, which adds as 0
    for (size_t i = 0; i < n; ++i) r += a[i];
    return r;
  }
  if (n <= 128) {
    T r[8];
    for (int k = 0; k < 8; ++k) r[k] = a[k];
    size_t i = 8;
    for (; i < n - (n % 8); i += 8) for (int k = 0; k < 8; ++k) r[k] += a[i + k];
    T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwiseSum(a, n2) + pairwiseSum(a + n2, n - n2);
}
inline float pairwiseSum32(const float* a, size_t n) { return pairwiseSum(a, n); }
inline float mean32(const std::vector<float>& v) { return v.empty() ? 0.0f : pairwiseSum32(v.data(), v.size()) / (float)v.size(); }
/**
 * `np.mean` of the top-left `rows x rows` of a float32 array `stride` wide, held row-major in `m`:
 * contiguous (rows == stride) it is the one pairwise sum; a strided view numpy reduces through its
 * 8192-element buffer, a whole number of rows at a time, each buffer's pairwise sum added in turn.
 */
inline float meanCorner32(const std::vector<float>& m, size_t rows, size_t stride) {
  if (rows == 0 || m.empty()) refuse("meanCorner32: empty PAE matrix");
  if (rows == stride) return mean32(m);
  const size_t step = (8192 / rows) * rows;
  if (step == 0) refuse("a " + std::to_string(rows) + "-residue PAE is wider than numpy's reduction buffer, which is not ported");
  float acc = 0.f;
  for (size_t s = 0; s < m.size(); s += step) acc += pairwiseSum32(m.data() + s, std::min(step, m.size() - s));
  return acc / (float)m.size();
}

/** Python's `round(x, 4)` (correctly rounded, as printf is). */
inline double round4(double v) { char b[64]; snprintf(b, sizeof b, "%.4f", v); return strtod(b, nullptr); }

namespace detail {
inline std::unique_ptr<FILE, int (*)(FILE*)> openInput(const std::string& path, size_t minimum = 0) {
  std::unique_ptr<FILE, int (*)(FILE*)> file(std::fopen(path.c_str(), "rb"), std::fclose);
  if (!file) refuse("cannot read " + path);
  // Check a regular file before reserving space for the complete input.
  // The read itself still has to succeed, including for non-regular files.
  struct stat info{};
  if (minimum && ::fstat(::fileno(file.get()), &info) == 0 && S_ISREG(info.st_mode) &&
      (info.st_size < 0 || (uint64_t)info.st_size < minimum))
    refuse("cannot read " + path);
  return file;
}
}  // namespace detail

inline std::string readText(const std::string& path) {
  auto file = detail::openInput(path);
  FILE* f = file.get();
  std::string out;
  if (std::fseek(f, 0, SEEK_END) == 0) {
    const long sz = std::ftell(f);
    if (sz > 0 && sz <= (256L * 1024L * 1024L) && std::fseek(f, 0, SEEK_SET) == 0) {
      out.resize((size_t)sz);
      out.resize(std::fread(out.data(), 1, (size_t)sz, f));
    } else std::fseek(f, 0, SEEK_SET);
  }
  char buf[65536];
  for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) out.append(buf, got);
  if (std::ferror(f)) refuse("cannot read " + path);
  return out;
}

namespace detail {

inline bool skipNum(lf::JsonReader& r) {
  const char* d = r.text().data();
  const size_t n = r.text().size();
  size_t p = r.pos();
  if (p < n && d[p] == '-') ++p;
  if (p >= n) return false;
  if (d[p] == '0') { if (++p < n && (unsigned)(d[p] - '0') <= 9u) return false; }
  else if ((unsigned)(d[p] - '1') <= 8u) { while (++p < n && (unsigned)(d[p] - '0') <= 9u) {} }
  else return false;
  if (p < n && d[p] == '.') {
    if (++p >= n || (unsigned)(d[p] - '0') > 9u) return false;
    while (++p < n && (unsigned)(d[p] - '0') <= 9u) {}
  }
  // At most 308 decimal digits without an exponent always fit in a finite double.
  // Let the same converter as the full parser handle every possible overflow.
  if (p - r.pos() > 308 || (p < n && (d[p] == 'e' || d[p] == 'E'))) (void)r.readNumber();
  else r.setPos(p);
  return true;
}

template <class Fn> inline bool parseJsonArray(lf::JsonReader& r, Fn&& onElem) {
  const char* d = r.text().data();
  const size_t n = r.text().size();
  if (r.pos() >= n || d[r.pos()] != '[') return false;
  r.setPos(r.pos() + 1);
  r.skipSpace();
  if (r.pos() < n && d[r.pos()] == ']') { r.setPos(r.pos() + 1); return true; }
  for (;;) {
    if (!onElem()) return false;
    r.skipSpace();
    const size_t p = r.pos();
    if (p < n && d[p] == ',') { r.setPos(p + 1); r.skipSpace(); continue; }
    if (p < n && d[p] == ']') { r.setPos(p + 1); return true; }
    return false;
  }
}

template <class Fn> inline bool parseJsonObject(lf::JsonReader& r, Fn&& onField) {
  const char* d = r.text().data();
  const size_t n = r.text().size();
  if (r.pos() >= n || d[r.pos()] != '{') return false;
  r.setPos(r.pos() + 1);
  r.skipSpace();
  if (r.pos() < n && d[r.pos()] == '}') { r.setPos(r.pos() + 1); return true; }
  for (;;) {
    r.skipSpace();
    if (r.pos() >= n || d[r.pos()] != '"') return false;
    const std::string key = r.readString();
    r.skipSpace();
    if (r.pos() >= n || d[r.pos()] != ':') return false;
    r.setPos(r.pos() + 1);
    r.skipSpace();
    if (!onField(key)) return false;
    r.skipSpace();
    const size_t p = r.pos();
    if (p < n && d[p] == ',') { r.setPos(p + 1); continue; }
    if (p < n && d[p] == '}') { r.setPos(p + 1); return true; }
    return false;
  }
}

// Count the enclosing top-level object. A scalar at depth 256 is still valid.
inline bool skipJsonValue(lf::JsonReader& r, int depth = 1) {
  r.skipSpace();
  const char* d = r.text().data();
  const size_t n = r.text().size();
  const size_t p = r.pos();
  if (p >= n) return false;
  if (d[p] == '-' || (unsigned)(d[p] - '0') <= 9u) return skipNum(r);
  if ((d[p] == '[' || d[p] == '{') && depth >= 256) return false;
  if (d[p] == '[') return parseJsonArray(r, [&] { return skipJsonValue(r, depth + 1); });
  if (d[p] == '{') return parseJsonObject(r, [&](const std::string&) { return skipJsonValue(r, depth + 1); });
  (void)r.readValue();
  return true;
}

inline bool fitsFloat(double v) {
  return std::isfinite(v) && std::fabs(v) <= (double)std::numeric_limits<float>::max();
}

inline float checkedFloat(double v, const std::string& what) {
  if (!fitsFloat(v)) refuse(what + ": value is non-finite or out of float range");
  return (float)v;
}

inline bool parseFloatVec(lf::JsonReader& r, std::vector<float>& out) {
  const char* d = r.text().data();
  const size_t n = r.text().size();
  return parseJsonArray(r, [&] {
    const size_t p = r.pos();
    if (p >= n || (d[p] != '-' && (unsigned)(d[p] - '0') > 9u)) return false;
    const double v = r.readNumber();
    if (!fitsFloat(v)) return false;
    out.push_back((float)v);
    return true;
  });
}

inline bool parseMappedStrings(lf::JsonReader& r, std::vector<std::string>& out,
                               const std::map<std::string, std::string>& named) {
  out.clear();
  std::string lastRaw, lastMapped;
  bool cached = false;
  return parseJsonArray(r, [&] {
    if (r.pos() >= r.text().size() || r.text()[r.pos()] != '"') return false;
    const std::string s = r.readString();
    if (!cached || s != lastRaw) {
      lastRaw = s;
      const auto it = named.find(s);
      lastMapped = it != named.end() ? it->second : s;
      cached = true;
    }
    out.push_back(lastMapped);
    return true;
  });
}

inline bool tryParseAf3Confidences(const std::string& text, const std::map<std::string, std::string>& named,
                                   std::vector<float>& atomPlddt, std::vector<std::string>& atomChain,
                                   std::vector<std::string>& tokenChain, std::vector<float>& pae) {
  try {
    lf::JsonReader r(text);
    r.skipSpace();
    unsigned seen = 0;
    const size_t n = text.size();
    bool ok = parseJsonObject(r, [&](const std::string& key) {
      if (key == "atom_plddts") { if (seen & 1u) return false; seen |= 1u; atomPlddt.clear(); return parseFloatVec(r, atomPlddt); }
      if (key == "atom_chain_ids") { if (seen & 2u) return false; seen |= 2u; return parseMappedStrings(r, atomChain, named); }
      if (key == "token_chain_ids") { if (seen & 4u) return false; seen |= 4u; return parseMappedStrings(r, tokenChain, named); }
      if (key == "pae") {
        if (seen & 8u) return false;
        seen |= 8u; pae.clear();
        // token_chain_ids may follow pae. First require a square matrix, then
        // compare its size with the token count once the entire object is read.
        size_t rows = 0, width = 0;
        const bool parsed = parseJsonArray(r, [&] {
          const size_t start = pae.size();
          if (!parseFloatVec(r, pae)) return false;
          if (++rows == 1) {
            width = pae.size();
            if (width && width <= 16384 && width * width <= n) pae.reserve(width * width);
          }
          return pae.size() - start == width;
        });
        return parsed && rows == width;
      }
      return skipJsonValue(r);
    });
    r.skipSpace();
    return ok && (seen & 8u) != 0u && r.pos() == n;
  } catch (...) { return false; }
}

inline bool tryParseAf2RawConfidences(const std::string& text, std::vector<float>& plddt, std::vector<float>& pae,
                                      double& ptm, double& iptm) {
  try {
    lf::JsonReader r(text);
    r.skipSpace();
    unsigned seen = 0;
    iptm = 0.0;
    const char* d = text.data();
    const size_t n = text.size();
    bool ok = parseJsonObject(r, [&](const std::string& key) {
      if (key == "plddt") { if (seen & 1u) return false; seen |= 1u; plddt.clear(); return parseFloatVec(r, plddt); }
      if (key == "pae") {
        if (seen & 2u) return false;
        seen |= 2u; pae.clear();
        if (plddt.size() <= 16384 && plddt.size() * plddt.size() <= n) pae.reserve(plddt.size() * plddt.size());
        return parseFloatVec(r, pae);
      }
      if (key == "ptm") {
        const size_t p = r.pos();
        if ((seen & 4u) || p >= n || (d[p] != '-' && (unsigned)(d[p] - '0') > 9u)) return false;
        seen |= 4u; ptm = r.readNumber(); return true;
      }
      if (key == "iptm") {
        const size_t p = r.pos();
        if (seen & 8u) return false;
        seen |= 8u;
        if (p + 4 <= n && std::memcmp(d + p, "null", 4) == 0) { r.setPos(p + 4); iptm = 0.0; return true; }
        if (p < n && (d[p] == '-' || (unsigned)(d[p] - '0') <= 9u)) { iptm = r.readNumber(); return true; }
        return false;
      }
      return skipJsonValue(r);
    });
    r.skipSpace();
    return ok && (seen & 7u) == 7u && r.pos() == n;
  } catch (...) { return false; }
}

template <class T> inline T sum64(const T* a) {
  T r[8];
  for (int k = 0; k < 8; ++k) r[k] = a[k];
  for (int i = 8; i < 64; i += 8) for (int k = 0; k < 8; ++k) r[k] += a[i + k];
  return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
}

}  // namespace detail

/** One atom of the refold as AF3 wrote it. */
struct RefoldAtom { std::string chain, resName, atomName; int resId; double x, y, z, b; };

/** The refold's `_atom_site`, as atomworks' minimal reader takes it: label chain, label (else auth) number. */
inline std::vector<RefoldAtom> readRefold(const std::string& path) {
  const cif::Block block = cif::parseBlock(readText(path));
  const auto site = block.find("atom_site");
  if (site == block.end()) refuse(path + " has no _atom_site");
  auto column = [&](const char* k) -> const std::vector<std::string>& {
    const auto it = site->second.find(k);
    if (it == site->second.end()) refuse(path + " has no _atom_site." + k);
    return it->second;
  };
  const auto& chain = column("label_asym_id");
  const auto& comp = column("label_comp_id");
  const auto& atom = column("label_atom_id");
  const auto& seq = column("label_seq_id");
  const auto& auth = column("auth_seq_id");
  const auto& x = column("Cartn_x");
  const auto& y = column("Cartn_y");
  const auto& z = column("Cartn_z");
  const auto& b = column("B_iso_or_equiv");
  const size_t nrows = chain.size();
  for (const auto* col : {&comp, &atom, &seq, &auth, &x, &y, &z, &b}) {
    if (col->size() != nrows) refuse(path + ": ragged _atom_site columns");
  }
  std::vector<RefoldAtom> out;
  for (size_t r = 0; r < chain.size(); ++r) {
    const std::string& n = seq[r] == "." || seq[r] == "?" ? auth[r] : seq[r];
    out.push_back({chain[r], comp[r], atom[r], (int)strtol(n.c_str(), nullptr, 10), strtod(x[r].c_str(), nullptr),
                   strtod(y[r].c_str(), nullptr), strtod(z[r].c_str(), nullptr), strtod(b[r].c_str(), nullptr)});
  }
  return out;
}

/**
 * An oracle's confidences in the AF3 shape upstream's `extract_confidence_metrics` reads: per chain
 * (in the fold's order, named as the job names them) and per chain pair, and the scalars.
 */
struct Summary {
  std::vector<std::string> chains;
  std::vector<double> chainPlddt, chainPae, chainPtm;
  std::vector<std::vector<double>> pairPae, pairPaeMin, pairIptm;
  std::vector<std::pair<std::string, double>> scalars;   // overall_plddt, overall_pae, ptm, iptm, ranking_score, ...
};

/**
 * `_augment_summary_confidences`: AF3's summary, its per-chain pLDDT and PAE recomputed from the full
 * confidences as upstream's worker does. `named` reads our AF3's chain names back as the job's.
 */
inline Summary af3Summary(const std::string& summaryPath, const std::string& confidencesPath,
                          const std::map<std::string, std::string>& named) {
  const lf::Json summary = lf::parseJson(readText(summaryPath));
  auto numbers = [](const lf::Json* j) {
    std::vector<double> v;
    if (j && j->isArray()) for (const auto& e : j->a) v.push_back(e.isNumber() ? e.n : NAN);
    return v;
  };
  std::vector<float> plddt32, pae32;
  std::vector<std::string> atomChain, tokenChain;
  if (const std::string confText = readText(confidencesPath);
      !detail::tryParseAf3Confidences(confText, named, plddt32, atomChain, tokenChain, pae32)) {
    const lf::Json full = lf::parseJson(confText);
    auto strings = [&](const lf::Json* j) {
      std::vector<std::string> v;
      if (j && j->isArray()) {
        for (const auto& e : j->a) {
          if (!e.isString()) refuse(confidencesPath + ": non-string entry in chain id list");
          v.push_back(named.count(e.s) ? named.at(e.s) : e.s);
        }
      }
      return v;
    };
    plddt32.clear();
    if (const lf::Json* plddtJ = full.get("atom_plddts"); plddtJ && plddtJ->isArray()) {
      plddt32.reserve(plddtJ->a.size());
      for (const auto& e : plddtJ->a) {
        if (!e.isNumber()) plddt32.push_back(NAN);
        else plddt32.push_back(detail::checkedFloat(e.n, confidencesPath + ": atom_plddts"));
      }
    }
    atomChain = strings(full.get("atom_chain_ids"));
    tokenChain = strings(full.get("token_chain_ids"));
    const lf::Json* paeJ = full.get("pae");
    if (!paeJ || !paeJ->isArray()) refuse(confidencesPath + " has no pae");
    if (paeJ->a.size() != tokenChain.size()) refuse(confidencesPath + ": the pae is not tokens x tokens");
    pae32.clear();
    for (const auto& row : paeJ->a) {
      if (!row.isArray() || row.a.size() != tokenChain.size())
        refuse(confidencesPath + ": the pae is not tokens x tokens");
      for (const auto& v : row.a) {
        if (!v.isNumber()) refuse(confidencesPath + ": non-numeric entry in pae");
        pae32.push_back(detail::checkedFloat(v.n, confidencesPath + ": pae"));
      }
    }
  }
  if (atomChain.size() != plddt32.size())
    refuse(confidencesPath + ": atom_chain_ids and atom_plddts lengths differ");
  const size_t nt = tokenChain.size();
  if ((nt == 0 && !pae32.empty()) || (nt > 0 && (pae32.size() % nt != 0 || pae32.size() / nt != nt)))
    refuse(confidencesPath + ": the pae is not tokens x tokens");
  Summary s;
  std::unordered_map<std::string, size_t> chainOf;
  for (const auto& c : tokenChain) if (chainOf.emplace(c, s.chains.size()).second) s.chains.push_back(c);
  const size_t nc = s.chains.size();
  s.pairPae.assign(nc, std::vector<double>(nc));
  std::vector<std::vector<float>> ownPlddt(nc);
  for (size_t k = 0; k < atomChain.size(); ++k) {
    const auto it = chainOf.find(atomChain[k]);
    if (it != chainOf.end()) ownPlddt[it->second].push_back(plddt32[k]);
  }
  std::vector<std::vector<size_t>> chainTokens(nc);
  for (size_t i = 0; i < nt; ++i) chainTokens[chainOf[tokenChain[i]]].push_back(i);
  std::vector<float> block;
  for (size_t a = 0; a < nc; ++a) {
    s.chainPlddt.push_back(ownPlddt[a].empty() ? 0.0 : round4((double)mean32(ownPlddt[a]) / 100.0));
    const auto& ti = chainTokens[a];
    for (size_t b = 0; b < nc; ++b) {
      const auto& tj = chainTokens[b];
      block.clear();   // pae[np.ix_(ti, tj)], row-major
      if (!tj.empty() && tj.back() - tj.front() + 1 == tj.size()) {
        const size_t j0 = tj.front(), lenB = tj.size();
        block.resize(ti.size() * lenB);
        for (size_t r = 0; r < ti.size(); ++r)
          std::memcpy(block.data() + r * lenB, pae32.data() + ti[r] * nt + j0, lenB * sizeof(float));
      } else {
        block.reserve(ti.size() * tj.size());
        for (const size_t i : ti) for (const size_t j : tj) block.push_back(pae32[i * nt + j]);
      }
      s.pairPae[a][b] = round4((double)mean32(block));
    }
    s.chainPae.push_back(s.pairPae[a][a]);
  }
  s.scalars.push_back({"overall_plddt", round4((double)mean32(plddt32) / 100.0)});
  s.scalars.push_back({"overall_pae", round4((double)mean32(pae32))});
  for (const char* key : {"ptm", "iptm", "ranking_score", "fraction_disordered", "has_clash"}) {
    const lf::Json* v = summary.get(key);
    if (lf::Json::absent(v)) continue;
    if (v->kind != lf::Json::Bool && !v->isNumber())
      refuse(summaryPath + ": non-numeric summary field " + key);
    s.scalars.push_back({key, v->kind == lf::Json::Bool ? (v->b ? 1.0 : 0.0) : v->n});
  }
  auto matrix = [&](const char* key) {
    std::vector<std::vector<double>> out;
    const lf::Json* v = summary.get(key);
    if (lf::Json::absent(v)) return out;
    for (const auto& row : v->a) { std::vector<double> r; for (const auto& e : row.a) r.push_back(e.isNumber() ? e.n : NAN); out.push_back(r); }
    return out;
  };
  s.pairPaeMin = matrix("chain_pair_pae_min");
  s.pairIptm = matrix("chain_pair_iptm");
  s.chainPtm = numbers(summary.get("chain_ptm"));
  return s;
}

/**
 * `extract_confidence_metrics`: a summary translated into the flat keys the pass criteria read, the
 * chains named by their instance (`toIid`), `coi` the chain of interest's or "".
 */
inline Values extractConfidenceMetrics(const Summary& s, const std::map<std::string, std::string>& toIid,
                                       const std::string& coi) {
  const size_t nc = s.chains.size();
  std::vector<std::string> inOrder;
  for (const auto& c : s.chains) {
    const auto it = toIid.find(c);
    inOrder.push_back(it == toIid.end() ? std::string() : it->second);
  }
  Values m;
  auto scalar = [&](const char* key) -> std::optional<double> {
    for (const auto& [k, v] : s.scalars) if (k == key) return v;
    return std::nullopt;
  };
  for (const auto& [src, dst, scale] : std::vector<std::tuple<const char*, const char*, double>>{
           {"overall_plddt", "overall_plddt", 100.0}, {"overall_pae", "overall_pae", 1.0}, {"ptm", "overall_ptm", 100.0},
           {"iptm", "overall_iptm", 100.0}, {"ranking_score", "ranking_score", 1.0},
           {"fraction_disordered", "fraction_disordered", 1.0}, {"has_clash", "has_clash", 1.0}}) {
    if (const auto v = scalar(src)) m.push_back({dst, *v * scale});
  }
  auto requireSquare = [&](const std::vector<std::vector<double>>& mat, const char* what) {
    if (mat.size() < nc) refuse(std::string("extractConfidenceMetrics: ") + what + " has fewer rows than chains");
    for (size_t r = 0; r < nc; ++r) {
      if (mat[r].size() < nc) refuse(std::string("extractConfidenceMetrics: ") + what + " row has fewer columns than chains");
    }
  };
  for (const auto& [mat, prefix, scale] : std::vector<std::tuple<const std::vector<std::vector<double>>*, const char*, double>>{
           {&s.pairPaeMin, "min_ipae", 1.0}, {&s.pairIptm, "iptm", 100.0}}) {
    if (mat->empty()) continue;
    requireSquare(*mat, prefix);
    for (size_t i = 0; i < nc; ++i) for (size_t j = i + 1; j < nc; ++j) {
      if (inOrder[i].empty() || inOrder[j].empty()) continue;
      std::vector<double> vals;
      for (const double v : {(*mat)[i][j], (*mat)[j][i]}) if (!std::isnan(v)) vals.push_back(v);
      if (vals.empty()) continue;
      double mean = 0;
      for (const double v : vals) mean += v;
      m.push_back({std::string(prefix) + "_" + inOrder[i] + "_" + inOrder[j], mean / vals.size() * scale});
    }
  }
  const auto at = std::find(inOrder.begin(), inOrder.end(), coi);
  if (coi.empty() || at == inOrder.end()) return m;
  const size_t c = (size_t)(at - inOrder.begin());
  if (s.chainPlddt.size() < nc || s.chainPae.size() < nc)
    refuse("extractConfidenceMetrics: chainPlddt/chainPae shorter than chains");
  m.push_back({"plddt_coi", s.chainPlddt[c] * 100.0});
  if (c < s.chainPtm.size() && !std::isnan(s.chainPtm[c])) m.push_back({"ptm_coi", s.chainPtm[c] * 100.0});
  m.push_back({"pae_coi", s.chainPae[c]});
  // `_coi_interface_vals`: forward and reverse averaged, either where the other is absent.
  auto interface = [&](const std::vector<std::vector<double>>& mat, const char* what) {
    requireSquare(mat, what);
    std::vector<double> out;
    for (size_t j = 0; j < nc; ++j) {
      if (j == c) continue;
      const double f = mat[c][j], r = mat[j][c];
      if (!std::isnan(f) && !std::isnan(r)) out.push_back((f + r) / 2.0);
      else if (!std::isnan(f)) out.push_back(f);
      else if (!std::isnan(r)) out.push_back(r);
    }
    return out;
  };
  const std::vector<std::tuple<const std::vector<std::vector<double>>*, const char*, bool, double>> reductions = {
      {&s.pairPae, "ipae_coi", false, 1.0}, {&s.pairPaeMin, "min_ipae_coi", true, 1.0}, {&s.pairIptm, "iptm_coi", false, 100.0}};
  for (const auto& [mat, name, minimum, scale] : reductions) {
    if (mat->empty()) continue;
    const std::vector<double> vals = interface(*mat, name);
    if (vals.empty()) continue;
    double r = 0;
    if (minimum) r = *std::min_element(vals.begin(), vals.end());
    else { for (const double v : vals) r += v; r /= vals.size(); }
    m.push_back({name, r * scale});
  }
  return m;
}

// ------------------------------------------------------------------------------------------------
// AlphaFold 2 (af2_oracle.py, af2/af2_runtime.py).

/** `nearest_bucket`: the residue count AF2's features are padded to. */
inline size_t af2Bucket(size_t residues) {
  for (const size_t b : {64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072}) if (residues <= b) return b;
  refuse("Sequence has " + std::to_string(residues) + " residues, exceeding the largest AF2 bucket (3072)");
}

/**
 * `AF2Oracle._build_manifest` + `build_raw_features_from_payload`: the job our AF2 folds for one
 * design under one spec - protein chains only, each its single sequence, in the order AF2's
 * multimer assembly takes them (`add_assembly_features`: chains grouped by sequence, the groups in
 * order of first appearance) - and a template of the spec's residues at their coordinates-with-
 * insertion (`_build_af2_template_dict`), the rest of the chain at the design's. `cwi` is per atom
 * of the design with terminal oxygens removed, or empty.
 */
inline Prepared prepareAf2(const Array& full, const Spec& spec, const std::string& name, const std::vector<double>& cwi) {
  if (full.n < 0) refuse("prepareAf2: negative atom count");
  for (const auto& [i, j] : full.bonds) {
    if (i < 0 || i >= full.n || j < 0 || j >= full.n) refuse("prepareAf2: bond endpoint out of range");
  }
  Prepared p;
  p.design = subset(full, withoutTerminalOxygens(full));
  const Array& d = p.design;
  if (!cwi.empty() && cwi.size() < (size_t)d.n * 3) refuse("prepareAf2: cwi shorter than 3*n");
  for (int i = 0; i < d.n; ++i) {
    if (d.resName[i] == "UNL") refuse("Input structure for '" + name + "' contains unsupported residue 'UNL'.");
  }
  std::set<std::string> other;
  for (int i = 0; i < d.n; ++i) if (!d.isProtein[i]) other.insert(d.resName[i]);
  if (!other.empty()) {
    std::string list;
    for (const std::string& r : other) list += (list.empty() ? "'" : " '") + r + "'";
    refuse("AF2Oracle only supports proteins; '" + name + "' contains non-protein residues: [" + list + "].");
  }
  const auto [coi, unambiguous] = chainOfInterestOf(d);
  const std::vector<uint8_t> templ = spec.templateQuery.empty() ? std::vector<uint8_t>(d.n, 0)
                                                                : mask(d, spec.templateQuery, unambiguous ? coi : "");
  std::map<std::string, std::set<std::string>> iids;
  for (int i = 0; i < d.n; ++i) iids[d.chainId[i]].insert(d.chainIid[i]);
  for (const auto& [chain, set] : iids) {
    if (set.size() > 1) refuse("chain " + chain + " has several instances, whose renaming for AF2 is not ported");
    p.foldToIid[chain] = *set.begin();
  }
  p.foldChain = d.chainId;
  std::vector<std::string> order;
  std::map<std::string, std::vector<int>> chainAtoms;
  for (int i = 0; i < d.n; ++i) {
    if (!finiteAt(d, i)) continue;   // what is handed over: the atoms with coordinates
    if (!chainAtoms.count(d.chainId[i])) order.push_back(d.chainId[i]);
    chainAtoms[d.chainId[i]].push_back(i);
  }
  if (order.empty()) refuse("AF2 input '" + name + "' has no atoms with finite coordinates.");
  const bool multimer = spec.model.find("multimer") != std::string::npos;
  if (!multimer && order.size() != 1) {
    refuse("AF2 model '" + spec.model + "' requires a monomer input, got " + std::to_string(order.size()) + " chains.");
  }
  if (multimer && order.size() < 2) {
    refuse("AF2 model '" + spec.model + "' requires a multimer input, got " + std::to_string(order.size()) + " chain.");
  }
  std::map<std::string, std::string> sequence;
  for (const std::string& chain : order) {
    for (const auto& [s, e] : residueSpans(d, chainAtoms[chain])) {
      const std::string& r = d.resName[chainAtoms[chain][s]];
      int k = 0;
      while (k < 20 && r != metrics::STANDARD_AA[k]) ++k;
      // `parse_protein_chains` would leave the residue out of the sequence, and the refold would no
      // longer line up with the design
      if (k == 20) refuse("a non-standard residue (" + r + "), which AF2's reader leaves out of the sequence");
      sequence[chain] += "ARNDCQEGHILKMFPSTWYV"[k];
    }
  }
  // `add_assembly_features`: identical sequences one entity, the entities in order of first appearance.
  std::vector<std::string> entities;
  for (const std::string& chain : order) {
    if (std::find(entities.begin(), entities.end(), sequence[chain]) == entities.end()) entities.push_back(sequence[chain]);
  }
  for (const std::string& e : entities) for (const std::string& chain : order) if (sequence[chain] == e) p.foldOrder.push_back(chain);
  std::string seqs;
  for (const std::string& chain : p.foldOrder) {
    const std::vector<int>& atoms = chainAtoms[chain];
    const auto spans = residueSpans(d, atoms);
    p.foldLengths.push_back((int)spans.size());
    std::vector<int> query;
    for (size_t r = 0; r < spans.size(); ++r) {
      bool any = false;
      for (int k = spans[r].first; k < spans[r].second; ++k) any = any || templ[atoms[k]];
      if (any) query.push_back((int)r);
    }
    std::string templates = "[]";
    if (!query.empty()) {
      std::vector<double> coord(d.coord.begin(), d.coord.end());
      for (const int i : atoms) {
        if (!templ[i] || cwi.empty()) continue;
        const double* c = &cwi[(size_t)i * 3];
        if (std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2])) std::copy(c, c + 3, coord.begin() + (size_t)i * 3);
      }
      std::string idx;
      for (size_t k = 0; k < query.size(); ++k) idx += (k ? ", " : "") + std::to_string(query[k]);
      templates = "[{\"mmcif\": " + jsonString(templateCif(d, atoms, chain, spans, coord)) + ", \"queryIndices\": [" + idx +
                  "], \"templateIndices\": [" + idx + "]}]";
    }
    seqs += (seqs.empty() ? "" : ", ") + std::string("{\"protein\": {\"id\": ") + jsonString(chain) + ", \"sequence\": " +
            jsonString(sequence[chain]) + ", \"modifications\": [], \"unpairedMsa\": \"\", \"pairedMsa\": \"\", \"templates\": " +
            templates + "}}";
  }
  p.job = "{\"dialect\": \"alphafold3\", \"version\": 4, \"name\": " + jsonString(name) + ", \"sequences\": [" + seqs +
          "], \"modelSeeds\": [0]}";
  return p;
}

/** numpy's `np.round(x, 4)`: scaled, rounded half to even, scaled back - in the array's own precision. */
inline double npRound4(double v) { return std::nearbyint(v * 10000.0) / 10000.0; }
inline double npRound4f(float v) { return (double)(std::nearbyintf(v * 10000.0f) / 10000.0f); }

namespace detail {

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

inline bool finiteLogits64Scalar(const float* x) noexcept {
  uint32_t nonFin = 0;
  for (int k = 0; k < 64; ++k) { uint32_t u; std::memcpy(&u, x + k, 4); nonFin |= (uint32_t)((u & 0x7f800000u) == 0x7f800000u); }
  return !nonFin;
}

inline double tmTermScalar(const float* x, const double* tmPerBin) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  float top = x[0];
  for (int k = 1; k < 64; ++k) top = std::max(top, x[k]);
  float e[64];
  for (int k = 0; k < 64; ++k) e[k] = std::exp(x[k] - top);
  const float sum = detail::sum64(e);
  double t[64];
  for (int k = 0; k < 64; ++k) t[k] = (double)(e[k] / sum) * tmPerBin[k];
  return detail::sum64(t);
}

inline bool isRoundNearest() noexcept {
#if LF_ORACLE_X86_AVX2 && defined(__SSE2__) && !defined(__CUDACC__)
  return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST;
#else
  return std::fegetround() == FE_TONEAREST;
#endif
}

#if LF_ORACLE_X86_AVX2
alignas(64) inline constexpr double kTmExp2Tab16[16] = {
  0x1.0000000000000p+0, 0x1.0b5586cf9890fp+0, 0x1.172b83c7d517bp+0, 0x1.2387a6e756238p+0,
  0x1.306fe0a31b715p+0, 0x1.3dea64c123422p+0, 0x1.4bfdad5362a27p+0, 0x1.5ab07dd485429p+0,
  0x1.6a09e667f3bcdp+0, 0x1.7a11473eb0187p+0, 0x1.8ace5422aa0dbp+0, 0x1.9c49182a3f090p+0,
  0x1.ae89f995ad3adp+0, 0x1.c199bdd85529cp+0, 0x1.d5818dcfba487p+0, 0x1.ea4afa2a490dap+0,
};
inline constexpr double kTmInvLn2_16 = 0x1.71547652b82fep+4;
inline constexpr double kTmLn2_16Hi  = 0x1.62e42fee00000p-5;
inline constexpr double kTmLn2_16Lo  = 0x1.a39ef00000000p-37;

inline int tmSimdLevel() noexcept {
  static const int lvl = []() noexcept -> int {
#if LF_ORACLE_X86_AVX512
    if (lf::detail::hasAvx512F()) return 2;
#endif
    if (lf::detail::hasAvx2()) return 1;
    return 0;
  }();
  return lvl;
}

inline int tmZivSimdLevel() noexcept {
#if LF_ORACLE_ZIV_EXPF
  static const int lvl = []() noexcept -> int {
#if LF_ORACLE_X86_AVX512
    if (lf::detail::hasAvx512F() && __builtin_cpu_supports("fma") != 0) return 2;
#endif
    if (lf::detail::hasAvx2() && __builtin_cpu_supports("fma") != 0) return 1;
    return 0;
  }();
  return lvl;
#else
  return 0;
#endif
}

// --- Pure AVX2 (no FMA required) helpers ---
__attribute__((target("avx2"), always_inline))
inline bool finiteLogits64Avx2Inline(const float* x) noexcept {
  const __m256i expMask = _mm256_set1_epi32(0x7f800000);
  __m256i acc = _mm256_setzero_si256();
  for (int g = 0; g < 8; ++g) {
    const __m256i v = _mm256_castps_si256(_mm256_loadu_ps(x + g * 8));
    acc = _mm256_or_si256(acc, _mm256_cmpeq_epi32(_mm256_and_si256(v, expMask), expMask));
  }
  return _mm256_testz_si256(acc, acc) != 0;
}

__attribute__((target("avx2"), always_inline))
inline float reduce8TreePsAvx2(__m256 vR) noexcept {
  const __m128 lo = _mm256_castps256_ps128(vR);
  const __m128 hi = _mm256_extractf128_ps(vR, 1);
  const __m128 p4 = _mm_add_ps(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0)),
                               _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1)));
  const __m128 p2 = _mm_add_ps(_mm_shuffle_ps(p4, p4, _MM_SHUFFLE(2, 0, 2, 0)),
                               _mm_shuffle_ps(p4, p4, _MM_SHUFFLE(3, 1, 3, 1)));
  return _mm_cvtss_f32(_mm_add_ss(p2, _mm_shuffle_ps(p2, p2, 1)));
}

__attribute__((target("avx2"), always_inline))
inline double reduce8TreePdAvx2(__m256d lo4, __m256d hi4) noexcept {
  const __m128d lo01 = _mm256_castpd256_pd128(lo4);
  const __m128d lo23 = _mm256_extractf128_pd(lo4, 1);
  const __m128d hi45 = _mm256_castpd256_pd128(hi4);
  const __m128d hi67 = _mm256_extractf128_pd(hi4, 1);
  const __m128d p01_23 = _mm_add_pd(_mm_unpacklo_pd(lo01, lo23), _mm_unpackhi_pd(lo01, lo23));
  const __m128d p45_67 = _mm_add_pd(_mm_unpacklo_pd(hi45, hi67), _mm_unpackhi_pd(hi45, hi67));
  const __m128d s03_47 = _mm_add_pd(_mm_unpacklo_pd(p01_23, p45_67), _mm_unpackhi_pd(p01_23, p45_67));
  return _mm_cvtsd_f64(_mm_add_sd(s03_47, _mm_unpackhi_pd(s03_47, s03_47)));
}

__attribute__((target("avx2"), always_inline))
inline bool finiteAndMax64Avx2(const float* x, float& outTop) noexcept {
  const __m256i expMask = _mm256_set1_epi32(0x7f800000);
  __m256 vmax = _mm256_loadu_ps(x);
  __m256i nf = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vmax), expMask), expMask);
  for (int g = 1; g < 8; ++g) {
    const __m256 v = _mm256_loadu_ps(x + g * 8);
    nf = _mm256_or_si256(nf, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), expMask), expMask));
    vmax = _mm256_max_ps(vmax, v);
  }
  if (__builtin_expect(_mm256_testz_si256(nf, nf) == 0, 0)) return false;
  const __m128 v4 = _mm_max_ps(_mm256_extractf128_ps(vmax, 1), _mm256_castps256_ps128(vmax));
  const __m128 v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
  outTop = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps(v2, v2, 1), v2));
  return true;
}

__attribute__((target("avx2"), always_inline))
inline double finishTermBufAvx2(const float* eb, __m256 vR, const double* tmPerBin) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const __m256 vSum = _mm256_set1_ps(reduce8TreePsAvx2(vR));
  __m256d accLo = _mm256_setzero_pd(), accHi = _mm256_setzero_pd();
  for (int g = 0; g < 8; ++g) {
    const __m256 pg = _mm256_div_ps(_mm256_load_ps(eb + g * 8), vSum);
    const __m256d tLo = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(pg)), _mm256_loadu_pd(tmPerBin + g * 8));
    const __m256d tHi = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(pg, 1)), _mm256_loadu_pd(tmPerBin + g * 8 + 4));
    if (g == 0) { accLo = tLo; accHi = tHi; }
    else { accLo = _mm256_add_pd(accLo, tLo); accHi = _mm256_add_pd(accHi, tHi); }
  }
  return reduce8TreePdAvx2(accLo, accHi);
}

__attribute__((target("avx2"), always_inline))
inline double termAvx2NoZivInline(const float* x, const double* tmPerBin) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  float top = 0.0f;
  if (__builtin_expect(!finiteAndMax64Avx2(x, top), 0)) return tmTermScalar(x, tmPerBin);
  const __m256 vTop = _mm256_set1_ps(top);
  alignas(32) float d[64], eb[64];
  for (int g = 0; g < 8; ++g) _mm256_store_ps(d + g * 8, _mm256_sub_ps(_mm256_loadu_ps(x + g * 8), vTop));
  for (int k = 0; k < 64; ++k) eb[k] = std::exp(d[k]);
  __m256 vR = _mm256_load_ps(eb);
  for (int g = 1; g < 8; ++g) vR = _mm256_add_ps(vR, _mm256_load_ps(eb + g * 8));
  return finishTermBufAvx2(eb, vR, tmPerBin);
}

__attribute__((target("avx2")))
inline bool finiteLogits64Avx2(const float* x) noexcept { return finiteLogits64Avx2Inline(x); }

__attribute__((target("avx2")))
inline double termAvx2NoZiv(const float* x, const double* tmPerBin) noexcept { return termAvx2NoZivInline(x, tmPerBin); }

__attribute__((target("avx2")))
inline void collectNonFinite64Avx2(const float* base, size_t count, std::vector<size_t>& special) {
  for (size_t c = 0; c < count; ++c) {
    if (!finiteLogits64Avx2Inline(base + c * 64)) special.push_back(c);
  }
}

__attribute__((target("avx2")))
inline void evalTmRowContigAvx2NoZiv(const float* x, size_t count, const double* tmPerBin, double norm, double* out) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  for (size_t c = 0; c < count; ++c) out[c] = termAvx2NoZivInline(x + c * 64, tmPerBin) * norm;
}

__attribute__((target("avx2")))
inline void evalTmRowIdxAvx2NoZiv(const float* rowLogits, const int* idx, const int* asym, int ar,
                                  size_t m, const double* tmPerBin, double normed, double* weighted) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  for (size_t c = 0; c < m; ++c) {
    const float* x = rowLogits + (size_t)idx[c] * 64;
    if (asym && ar == asym[c]) {
      weighted[c] = finiteLogits64Avx2Inline(x) ? 0.0 : (tmTermScalar(x, tmPerBin) * 0.0) * 0.0;
    } else {
      weighted[c] = termAvx2NoZivInline(x, tmPerBin) * normed;
    }
  }
}

#if LF_ORACLE_ZIV_EXPF
// --- AVX2 + FMA + Ziv expf helpers ---
__attribute__((target("avx2,fma"), always_inline))
inline __m128 exp4Avx2ZivReg(__m128 xf) noexcept {
  const __m128 vMinX = _mm_set1_ps(-87.0f);
  const __m128 vMaxX = _mm_set1_ps(0.0f);
  const __m128 valid = _mm_and_ps(_mm_cmp_ps(xf, vMinX, _CMP_GE_OQ),
                                  _mm_cmp_ps(xf, vMaxX, _CMP_LE_OQ));
  const int inRangeM = _mm_movemask_ps(valid);
  const __m256d xd = _mm256_cvtps_pd(_mm_and_ps(valid, xf));
  const __m256d n = _mm256_round_pd(_mm256_mul_pd(xd, _mm256_set1_pd(kTmInvLn2_16)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d r = _mm256_fnmadd_pd(n, _mm256_set1_pd(kTmLn2_16Lo),
                                     _mm256_fnmadd_pd(n, _mm256_set1_pd(kTmLn2_16Hi), xd));
  __m256d p = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 720.0), r, _mm256_set1_pd(1.0 / 120.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
  const __m256d vOne = _mm256_set1_pd(1.0);
  p = _mm256_fmadd_pd(p, r, vOne);
  p = _mm256_fmadd_pd(p, r, vOne);
  const __m128i ni32 = _mm256_cvtpd_epi32(n);
  const __m128i j32 = _mm_and_si128(ni32, _mm_set1_epi32(15));
  const __m256i kShift = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm_srai_epi32(ni32, 4)), 52);
  const __m256d tab = _mm256_set_pd(kTmExp2Tab16[_mm_extract_epi32(j32, 3)],
                                    kTmExp2Tab16[_mm_extract_epi32(j32, 2)],
                                    kTmExp2Tab16[_mm_extract_epi32(j32, 1)],
                                    kTmExp2Tab16[_mm_cvtsi128_si32(j32)]);
  const __m256d tp = _mm256_mul_pd(tab, p);
  const __m256i yBits = _mm256_add_epi64(_mm256_castpd_si256(tp), kShift);
  const __m128 yf = _mm256_cvtpd_ps(_mm256_castsi256_pd(yBits));
  const __m256i dMid = _mm256_and_si256(_mm256_sub_epi64(yBits, _mm256_set1_epi64x(0x0FE00000LL)),
                                        _mm256_set1_epi64x(0x1FFFFFFFLL));
  const __m256i safeV = _mm256_cmpgt_epi64(dMid, _mm256_set1_epi64x(0x003FFFFFLL));
  const int safeM = _mm256_movemask_pd(_mm256_castsi256_pd(safeV));
  const int okM = inRangeM & safeM;
  if (__builtin_expect(okM == 0xF, 1)) return yf;
  alignas(16) float xb[4], yb[4];
  _mm_store_ps(xb, xf);
  _mm_store_ps(yb, yf);
  unsigned bad = (unsigned)(~okM) & 0xFu;
  while (bad) {
    const int b = __builtin_ctz(bad);
    bad &= bad - 1u;
    yb[b] = std::exp(xb[b]);
  }
  return _mm_load_ps(yb);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 exp8Avx2ZivReg(__m256 xf) noexcept {
  const __m128 lo = exp4Avx2ZivReg(_mm256_castps256_ps128(xf));
  const __m128 hi = exp4Avx2ZivReg(_mm256_extractf128_ps(xf, 1));
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

__attribute__((target("avx2,fma"), always_inline))
inline double termAvx2ZivInline(const float* x, const double* tmPerBin) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  float top = 0.0f;
  if (__builtin_expect(!finiteAndMax64Avx2(x, top), 0)) return tmTermScalar(x, tmPerBin);
  const __m256 vTop = _mm256_set1_ps(top);
  alignas(32) float eb[64];
  __m256 vR = _mm256_setzero_ps();
  for (int g = 0; g < 8; ++g) {
    const __m256 eg = exp8Avx2ZivReg(_mm256_sub_ps(_mm256_loadu_ps(x + g * 8), vTop));
    _mm256_store_ps(eb + g * 8, eg);
    vR = (g == 0) ? eg : _mm256_add_ps(vR, eg);
  }
  return finishTermBufAvx2(eb, vR, tmPerBin);
}

__attribute__((target("avx2,fma")))
inline double termAvx2Ziv(const float* x, const double* tmPerBin) noexcept { return termAvx2ZivInline(x, tmPerBin); }

__attribute__((target("avx2,fma")))
inline void evalTmRowContigAvx2Ziv(const float* x, size_t count, const double* tmPerBin, double norm, double* out) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  for (size_t c = 0; c < count; ++c) out[c] = termAvx2ZivInline(x + c * 64, tmPerBin) * norm;
}

__attribute__((target("avx2,fma")))
inline void evalTmRowIdxAvx2Ziv(const float* rowLogits, const int* idx, const int* asym, int ar,
                                size_t m, const double* tmPerBin, double normed, double* weighted) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  for (size_t c = 0; c < m; ++c) {
    const float* x = rowLogits + (size_t)idx[c] * 64;
    if (asym && ar == asym[c]) {
      weighted[c] = finiteLogits64Avx2Inline(x) ? 0.0 : (tmTermScalar(x, tmPerBin) * 0.0) * 0.0;
    } else {
      weighted[c] = termAvx2ZivInline(x, tmPerBin) * normed;
    }
  }
}
#endif  // LF_ORACLE_ZIV_EXPF

#if LF_ORACLE_X86_AVX512
// --- Pure AVX-512F (no FMA required) helpers ---
__attribute__((target("avx512f"), always_inline))
inline bool finiteLogits64Avx512Inline(const float* x) noexcept {
  const __m512i expMask = _mm512_set1_epi32(0x7f800000);
  const __mmask16 nf =
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + 0)), expMask), expMask) |
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + 16)), expMask), expMask) |
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + 32)), expMask), expMask) |
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + 48)), expMask), expMask);
  return nf == 0;
}

__attribute__((target("avx512f"), always_inline))
inline bool finiteAndMax64Avx512(const float* x, float& outTop) noexcept {
  const __m512 z0 = _mm512_loadu_ps(x + 0),  z1 = _mm512_loadu_ps(x + 16);
  const __m512 z2 = _mm512_loadu_ps(x + 32), z3 = _mm512_loadu_ps(x + 48);
  const __m512i expMask = _mm512_set1_epi32(0x7f800000);
  const __mmask16 nf =
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(z0), expMask), expMask) |
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(z1), expMask), expMask) |
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(z2), expMask), expMask) |
      _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(z3), expMask), expMask);
  if (__builtin_expect(nf != 0, 0)) return false;
  const __m512 vmax = _mm512_max_ps(_mm512_max_ps(z0, z1), _mm512_max_ps(z2, z3));
  const __m256 vHi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vmax), 1));
  const __m256 v8 = _mm256_max_ps(vHi8, _mm512_castps512_ps256(vmax));
  const __m128 v4 = _mm_max_ps(_mm256_extractf128_ps(v8, 1), _mm256_castps256_ps128(v8));
  const __m128 v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
  outTop = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps(v2, v2, 1), v2));
  return true;
}

__attribute__((target("avx512f"), always_inline))
inline double finishTermBufAvx512(const float* eb, __m256 vR, const double* tmPerBin) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const __m512 vSum512 = _mm512_set1_ps(reduce8TreePsAvx2(vR));
  __m512d vT = _mm512_setzero_pd();
  for (int g = 0; g < 4; ++g) {
    const __m512 p16 = _mm512_div_ps(_mm512_load_ps(eb + g * 16), vSum512);
    const __m256 pLo = _mm512_castps512_ps256(p16);
    const __m256 pHi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p16), 1));
    const __m512d tLo = _mm512_mul_pd(_mm512_cvtps_pd(pLo), _mm512_loadu_pd(tmPerBin + g * 16));
    vT = (g == 0) ? tLo : _mm512_add_pd(vT, tLo);
    const __m512d tHi = _mm512_mul_pd(_mm512_cvtps_pd(pHi), _mm512_loadu_pd(tmPerBin + g * 16 + 8));
    vT = _mm512_add_pd(vT, tHi);
  }
  return reduce8TreePdAvx2(_mm512_castpd512_pd256(vT), _mm512_extractf64x4_pd(vT, 1));
}

__attribute__((target("avx512f"), always_inline))
inline double termAvx512NoZivInline(const float* x, const double* tmPerBin) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  float top = 0.0f;
  if (__builtin_expect(!finiteAndMax64Avx512(x, top), 0)) return tmTermScalar(x, tmPerBin);
  const __m512 vTop = _mm512_set1_ps(top);
  alignas(64) float d[64], eb[64];
  for (int g = 0; g < 4; ++g) _mm512_store_ps(d + g * 16, _mm512_sub_ps(_mm512_loadu_ps(x + g * 16), vTop));
  for (int k = 0; k < 64; ++k) eb[k] = std::exp(d[k]);
  __m256 vR = _mm256_load_ps(eb);
  for (int g = 1; g < 8; ++g) vR = _mm256_add_ps(vR, _mm256_load_ps(eb + g * 8));
  return finishTermBufAvx512(eb, vR, tmPerBin);
}

__attribute__((target("avx512f")))
inline bool finiteLogits64Avx512(const float* x) noexcept { return finiteLogits64Avx512Inline(x); }

__attribute__((target("avx512f")))
inline double termAvx512NoZiv(const float* x, const double* tmPerBin) noexcept { return termAvx512NoZivInline(x, tmPerBin); }

__attribute__((target("avx512f")))
inline void collectNonFinite64Avx512(const float* base, size_t count, std::vector<size_t>& special) {
  for (size_t c = 0; c < count; ++c) {
    if (!finiteLogits64Avx512Inline(base + c * 64)) special.push_back(c);
  }
}

__attribute__((target("avx512f")))
inline void evalTmRowContigAvx512NoZiv(const float* x, size_t count, const double* tmPerBin, double norm, double* out) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  for (size_t c = 0; c < count; ++c) out[c] = termAvx512NoZivInline(x + c * 64, tmPerBin) * norm;
}

__attribute__((target("avx512f")))
inline void evalTmRowIdxAvx512NoZiv(const float* rowLogits, const int* idx, const int* asym, int ar,
                                    size_t m, const double* tmPerBin, double normed, double* weighted) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  for (size_t c = 0; c < m; ++c) {
    const float* x = rowLogits + (size_t)idx[c] * 64;
    if (asym && ar == asym[c]) {
      weighted[c] = finiteLogits64Avx512Inline(x) ? 0.0 : (tmTermScalar(x, tmPerBin) * 0.0) * 0.0;
    } else {
      weighted[c] = termAvx512NoZivInline(x, tmPerBin) * normed;
    }
  }
}

#if LF_ORACLE_ZIV_EXPF
// --- AVX-512F + FMA + Ziv expf helpers ---
__attribute__((target("avx512f,fma"), always_inline))
inline __m256 exp8Avx512ZivReg(__m256 xf, __m512d tLo, __m512d tHi) noexcept {
  const __m256 vMinX = _mm256_set1_ps(-87.0f);
  const __m256 vMaxX = _mm256_set1_ps(0.0f);
  const __m256 valid = _mm256_and_ps(_mm256_cmp_ps(xf, vMinX, _CMP_GE_OQ),
                                     _mm256_cmp_ps(xf, vMaxX, _CMP_LE_OQ));
  const int inRangeM = _mm256_movemask_ps(valid);
  const __m512d xd = _mm512_cvtps_pd(_mm256_and_ps(valid, xf));
  const __m512d n = _mm512_roundscale_pd(_mm512_mul_pd(xd, _mm512_set1_pd(kTmInvLn2_16)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512d r = _mm512_fnmadd_pd(n, _mm512_set1_pd(kTmLn2_16Lo),
                                     _mm512_fnmadd_pd(n, _mm512_set1_pd(kTmLn2_16Hi), xd));
  __m512d p = _mm512_fmadd_pd(_mm512_set1_pd(1.0 / 720.0), r, _mm512_set1_pd(1.0 / 120.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
  const __m512d vOne = _mm512_set1_pd(1.0);
  p = _mm512_fmadd_pd(p, r, vOne);
  p = _mm512_fmadd_pd(p, r, vOne);
  const __m512i ni = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(n));
  const __m512i j = _mm512_and_si512(ni, _mm512_set1_epi64(15));
  const __m512i kShift = _mm512_slli_epi64(_mm512_srai_epi64(ni, 4), 52);
  const __m512d tab = _mm512_permutex2var_pd(tLo, j, tHi);
  const __m512d tp = _mm512_mul_pd(tab, p);
  const __m512i yBits = _mm512_add_epi64(_mm512_castpd_si512(tp), kShift);
  const __m256 yf = _mm512_cvtpd_ps(_mm512_castsi512_pd(yBits));
  const __m512i dMid = _mm512_and_si512(_mm512_sub_epi64(yBits, _mm512_set1_epi64(0x0FE00000LL)),
                                        _mm512_set1_epi64(0x1FFFFFFFLL));
  const int safeM = (int)_mm512_cmpge_epu64_mask(dMid, _mm512_set1_epi64(0x00400000LL));
  const int okM = inRangeM & safeM;
  if (__builtin_expect(okM == 0xFF, 1)) return yf;
  alignas(32) float xb[8], yb[8];
  _mm256_store_ps(xb, xf);
  _mm256_store_ps(yb, yf);
  unsigned bad = (unsigned)(~okM) & 0xFFu;
  while (bad) {
    const int b = __builtin_ctz(bad);
    bad &= bad - 1u;
    yb[b] = std::exp(xb[b]);
  }
  return _mm256_load_ps(yb);
}

__attribute__((target("avx512f,fma"), always_inline))
inline double termAvx512ZivInline(const float* x, const double* tmPerBin, __m512d tLo, __m512d tHi) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  float top = 0.0f;
  if (__builtin_expect(!finiteAndMax64Avx512(x, top), 0)) return tmTermScalar(x, tmPerBin);
  const __m256 vTop = _mm256_set1_ps(top);
  alignas(64) float eb[64];
  __m256 vR = _mm256_setzero_ps();
  for (int g = 0; g < 8; ++g) {
    const __m256 eg = exp8Avx512ZivReg(_mm256_sub_ps(_mm256_loadu_ps(x + g * 8), vTop), tLo, tHi);
    _mm256_store_ps(eb + g * 8, eg);
    vR = (g == 0) ? eg : _mm256_add_ps(vR, eg);
  }
  return finishTermBufAvx512(eb, vR, tmPerBin);
}

__attribute__((target("avx512f,fma")))
inline double termAvx512Ziv(const float* x, const double* tmPerBin) noexcept {
  const __m512d tLo = _mm512_load_pd(kTmExp2Tab16);
  const __m512d tHi = _mm512_load_pd(kTmExp2Tab16 + 8);
  return termAvx512ZivInline(x, tmPerBin, tLo, tHi);
}

__attribute__((target("avx512f,fma")))
inline void evalTmRowContigAvx512Ziv(const float* x, size_t count, const double* tmPerBin, double norm, double* out) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const __m512d tLo = _mm512_load_pd(kTmExp2Tab16);
  const __m512d tHi = _mm512_load_pd(kTmExp2Tab16 + 8);
  for (size_t c = 0; c < count; ++c) out[c] = termAvx512ZivInline(x + c * 64, tmPerBin, tLo, tHi) * norm;
}

__attribute__((target("avx512f,fma")))
inline void evalTmRowIdxAvx512Ziv(const float* rowLogits, const int* idx, const int* asym, int ar,
                                  size_t m, const double* tmPerBin, double normed, double* weighted) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
  const __m512d tLo = _mm512_load_pd(kTmExp2Tab16);
  const __m512d tHi = _mm512_load_pd(kTmExp2Tab16 + 8);
  for (size_t c = 0; c < m; ++c) {
    const float* x = rowLogits + (size_t)idx[c] * 64;
    if (asym && ar == asym[c]) {
      weighted[c] = finiteLogits64Avx512Inline(x) ? 0.0 : (tmTermScalar(x, tmPerBin) * 0.0) * 0.0;
    } else {
      weighted[c] = termAvx512ZivInline(x, tmPerBin, tLo, tHi) * normed;
    }
  }
}
#endif  // LF_ORACLE_ZIV_EXPF
#endif  // LF_ORACLE_X86_AVX512
#endif  // LF_ORACLE_X86_AVX2

struct alignas(64) TmBins {
  alignas(64) double tmPerBin[64];

  explicit TmBins(size_t m) {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
    const int clipped = std::max((int)m, 19);
    const double d0 = 1.24 * std::pow((double)(clipped - 15), 1.0 / 3) - 1.8;
    for (int k = 0; k < 64; ++k) {
      const float c = k < 63 ? 0.25f + 0.5f * (float)k : 31.75f;   // `_calculate_bin_centers` of linspace(0, 31, 63)
      tmPerBin[k] = 1.0 / (1 + (double)(c * c) / (d0 * d0));
    }
  }

  double termScalar(const float* x) const noexcept { return tmTermScalar(x, tmPerBin); }

  double term(const float* x) const noexcept {
#if LF_ORACLE_X86_AVX2
    const int zivLvl = isRoundNearest() ? tmZivSimdLevel() : 0;
#if LF_ORACLE_ZIV_EXPF
#if LF_ORACLE_X86_AVX512
    if (zivLvl == 2) return termAvx512Ziv(x, tmPerBin);
#endif
    if (zivLvl == 1) return termAvx2Ziv(x, tmPerBin);
#else
    (void)zivLvl;
#endif
    const int simdLvl = tmSimdLevel();
#if LF_ORACLE_X86_AVX512
    if (simdLvl == 2) return termAvx512NoZiv(x, tmPerBin);
#endif
    if (simdLvl == 1) return termAvx2NoZiv(x, tmPerBin);
#endif
    return tmTermScalar(x, tmPerBin);
  }
};

inline bool finiteLogits64(const float* x) noexcept {
#if LF_ORACLE_X86_AVX2
  const int simdLvl = tmSimdLevel();
#if LF_ORACLE_X86_AVX512
  if (simdLvl == 2) return finiteLogits64Avx512(x);
#endif
  if (simdLvl == 1) return finiteLogits64Avx2(x);
#endif
  return finiteLogits64Scalar(x);
}

inline void collectNonFinite64(const float* base, size_t count, std::vector<size_t>& special, int simdLvl) {
#if LF_ORACLE_X86_AVX2
#if LF_ORACLE_X86_AVX512
  if (simdLvl == 2) { collectNonFinite64Avx512(base, count, special); return; }
#endif
  if (simdLvl == 1) { collectNonFinite64Avx2(base, count, special); return; }
#else
  (void)simdLvl;
#endif
  for (size_t c = 0; c < count; ++c) {
    if (!finiteLogits64Scalar(base + c * 64)) special.push_back(c);
  }
}

inline void evalTmRowContig(const float* x, size_t count, const TmBins& bins, double norm, double* out,
                            int zivLvl, int simdLvl) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
#if LF_ORACLE_X86_AVX2
#if LF_ORACLE_ZIV_EXPF
#if LF_ORACLE_X86_AVX512
  if (zivLvl == 2) { evalTmRowContigAvx512Ziv(x, count, bins.tmPerBin, norm, out); return; }
#endif
  if (zivLvl == 1) { evalTmRowContigAvx2Ziv(x, count, bins.tmPerBin, norm, out); return; }
#else
  (void)zivLvl;
#endif
#if LF_ORACLE_X86_AVX512
  if (simdLvl == 2) { evalTmRowContigAvx512NoZiv(x, count, bins.tmPerBin, norm, out); return; }
#endif
  if (simdLvl == 1) { evalTmRowContigAvx2NoZiv(x, count, bins.tmPerBin, norm, out); return; }
#else
  (void)zivLvl;
  (void)simdLvl;
#endif
  for (size_t c = 0; c < count; ++c) out[c] = bins.termScalar(x + c * 64) * norm;
}

inline void evalTmRowIndexed(const float* rowLogits, const int* idx, const int* asym, int ar,
                             size_t m, const TmBins& bins, double normed, double* weighted,
                             int zivLvl, int simdLvl) noexcept {
#if defined(__clang__) && !defined(__CUDACC__)
#pragma clang fp contract(off)
#endif
#if LF_ORACLE_X86_AVX2
#if LF_ORACLE_ZIV_EXPF
#if LF_ORACLE_X86_AVX512
  if (zivLvl == 2) { evalTmRowIdxAvx512Ziv(rowLogits, idx, asym, ar, m, bins.tmPerBin, normed, weighted); return; }
#endif
  if (zivLvl == 1) { evalTmRowIdxAvx2Ziv(rowLogits, idx, asym, ar, m, bins.tmPerBin, normed, weighted); return; }
#else
  (void)zivLvl;
#endif
#if LF_ORACLE_X86_AVX512
  if (simdLvl == 2) { evalTmRowIdxAvx512NoZiv(rowLogits, idx, asym, ar, m, bins.tmPerBin, normed, weighted); return; }
#endif
  if (simdLvl == 1) { evalTmRowIdxAvx2NoZiv(rowLogits, idx, asym, ar, m, bins.tmPerBin, normed, weighted); return; }
#else
  (void)zivLvl;
  (void)simdLvl;
#endif
  for (size_t c = 0; c < m; ++c) {
    const float* x = rowLogits + (size_t)idx[c] * 64;
    if (asym && ar == asym[c]) {
      weighted[c] = finiteLogits64Scalar(x) ? 0.0 : (bins.termScalar(x) * 0.0) * 0.0;
    } else {
      weighted[c] = bins.termScalar(x) * normed;
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#endif

}  // namespace detail

/**
 * DeepMind's `confidence.predicted_tm_score` over the residues `idx` of an `n x n x 64` PAE logit
 * array, as numpy computes it: the softmax in float32, the TM terms and their weighting in float64,
 * the alignment with the best score. `interface` weighs only the pairs across `asym`.
 */
inline double predictedTmScore(const std::vector<float>& logits, size_t n, const std::vector<int>& idx,
                               const std::vector<int>* asym) {
  const size_t m = idx.size();
  const detail::TmBins bins(m);
  if (m == 0) return 0.0;
  constexpr size_t kMaxN2 = std::numeric_limits<size_t>::max() / 64;
  if (n == 0 || n > kMaxN2 || n > kMaxN2 / n || logits.size() < n * n * 64)
    refuse("predictedTmScore: logits buffer smaller than n x n x 64");
  if (asym && asym->size() != m) refuse("predictedTmScore: asym size differs from idx size");
  for (size_t k = 0; k < m; ++k) {
    if (idx[k] < 0 || (size_t)idx[k] >= n) refuse("predictedTmScore: residue index out of range");
  }
  std::unordered_map<int, size_t> freq;
  if (asym) for (size_t c = 0; c < m; ++c) ++freq[(*asym)[c]];
  bool contigIdx = true;
  for (size_t c = 1; c < m; ++c) {
    if (idx[c] != idx[c - 1] + 1) { contigIdx = false; break; }
  }
#if LF_ORACLE_X86_AVX2
  const int zivLvl = detail::isRoundNearest() ? detail::tmZivSimdLevel() : 0;
  const int simdLvl = detail::tmSimdLevel();
#else
  const int zivLvl = 0, simdLvl = 0;
#endif
  std::vector<double> weighted(m);
  double best = -1.0, ans = 0.0;
  for (size_t r = 0; r < m; ++r) {
    const int ar = asym ? (*asym)[r] : 0;
    const double normed = 1.0 / (1e-8 + (double)(asym ? m - freq[ar] : m));
    const float* rowLogits = &logits[(size_t)idx[r] * n * 64];
    if (!asym && contigIdx) {
      detail::evalTmRowContig(rowLogits + (size_t)idx[0] * 64, m, bins, normed, weighted.data(), zivLvl, simdLvl);
    } else {
      detail::evalTmRowIndexed(rowLogits, idx.data(), asym ? asym->data() : nullptr, ar, m,
                               bins, normed, weighted.data(), zivLvl, simdLvl);
    }
    const double score = pairwiseSum(weighted.data(), m);
    if (r == 0) ans = score;
    if (score > best) { best = score; ans = score; }
  }
  return ans;
}

namespace detail {
// Read the unpadded logits in residue order. The two chains of each interface
// contribute columns in ascending chain order, including the masked zeros.
// Moving those zeros changes the grouping of the pairwise reduction.
inline void readChainTm(const std::string& path, size_t n, const std::vector<int>& lengths,
                        const std::vector<size_t>& off, Summary& s) {
  const size_t nc = lengths.size();
  auto file = openInput(path, n * n * 64 * sizeof(float));
  std::vector<float> row(n * 64);
  std::vector<double> weighted(n), norm(nc);
  std::vector<size_t> special;
  std::vector<TmBins> bins;
  bins.reserve(nc);
  s.pairIptm.assign(nc, std::vector<double>(nc));
  for (size_t b = 0; b < nc; ++b) norm[b] = 1.0 / (1e-8 + (double)lengths[b]);
#if LF_ORACLE_X86_AVX2
  const int zivLvl = isRoundNearest() ? tmZivSimdLevel() : 0;
  const int simdLvl = tmSimdLevel();
#else
  const int zivLvl = 0, simdLvl = 0;
#endif
  for (size_t a = 0; a < nc; ++a) {
    const size_t lenA = (size_t)lengths[a];
    bins.clear();
    for (size_t b = 0; b < nc; ++b) bins.emplace_back((a == b ? 0 : lenA) + (size_t)lengths[b]);
    for (size_t i = 0; i < lenA; ++i) {
      if (std::fread(row.data(), sizeof(float), row.size(), file.get()) != row.size()) refuse("cannot read " + path);
      const float* self = row.data() + off[a] * 64;
      special.clear();
      if (nc > 1) collectNonFinite64(self, lenA, special, simdLvl);
      for (size_t b = 0; b < nc; ++b) {
        const size_t lenB = (size_t)lengths[b], m = a == b ? lenA : lenA + lenB;
        if (a != b) {
          double* masked = weighted.data() + (a < b ? 0 : lenB);
          std::fill_n(masked, lenA, 0.0);
          // A masked softmax with nonfinite inputs may still carry a NaN.
          for (size_t c : special) masked[c] = (bins[b].termScalar(self + c * 64) * 0.0) * 0.0;
        }
        double* active = weighted.data() + (a < b ? lenA : 0);
        const float* x = row.data() + off[b] * 64;
        evalTmRowContig(x, lenB, bins[b], norm[b], active, zivLvl, simdLvl);
        const double score = pairwiseSum(weighted.data(), m);
        double& best = s.pairIptm[std::min(a, b)][std::max(a, b)];
        // The first row wins ties and is retained if every row is NaN.
        if ((i == 0 && a <= b) || score > best || (std::isnan(best) && score > -1.0)) best = score;
      }
    }
  }
  for (size_t a = 0; a < nc; ++a) {
    s.chainPtm.push_back(npRound4(s.pairIptm[a][a]));
    for (size_t b = a; b < nc; ++b) {
      const double value = npRound4f((float)s.pairIptm[a][b]);
      s.pairIptm[a][b] = s.pairIptm[b][a] = value;
    }
  }
}
}  // namespace detail

/**
 * `_chain_summary`: our AF2's raw confidences (`--raw-confidences`: per-residue pLDDT, the PAE, pTM
 * and ipTM, and the PAE head's logits) summarised as upstream's AF2 worker summarises the model's,
 * written beside them as its `<stem>_summary_confidences.json`. `chains` and `lengths` are the
 * fold's order.
 */
inline Summary af2Summary(const std::string& base, const std::vector<std::string>& chains, const std::vector<int>& lengths,
                          const std::string& model) {
  std::vector<float> plddt, pae;
  double ptm = 0.0, iptm = 0.0;
  if (const std::string rawText = readText(base + "_model_raw_confidences.json");
      !detail::tryParseAf2RawConfidences(rawText, plddt, pae, ptm, iptm)) {
    const lf::Json raw = lf::parseJson(rawText);
    if (!raw.isObject()) refuse(base + "_model_raw_confidences.json must be a JSON object");
    const lf::Json* plddtJ = raw.get("plddt");
    const lf::Json* paeJ = raw.get("pae");
    const lf::Json* ptmJ = raw.get("ptm");
    if (!plddtJ || plddtJ->kind != lf::Json::Array || !paeJ || paeJ->kind != lf::Json::Array || !ptmJ || ptmJ->kind != lf::Json::Number)
      refuse(base + "_model_raw_confidences.json: missing or invalid plddt/pae/ptm fields");
    plddt.clear(); pae.clear();
    plddt.reserve(plddtJ->a.size()); pae.reserve(paeJ->a.size());
    for (const auto& v : plddtJ->a) {
      if (!v.isNumber()) refuse(base + "_model_raw_confidences.json: non-numeric entry in plddt");
      plddt.push_back(detail::checkedFloat(v.n, base + "_model_raw_confidences.json: plddt"));
    }
    for (const auto& v : paeJ->a) {
      if (!v.isNumber()) refuse(base + "_model_raw_confidences.json: non-numeric entry in pae");
      pae.push_back(detail::checkedFloat(v.n, base + "_model_raw_confidences.json: pae"));
    }
    ptm = ptmJ->n;
    const lf::Json* iptmJ = raw.get("iptm");
    if (!lf::Json::absent(iptmJ) && !iptmJ->isNumber())
      refuse(base + "_model_raw_confidences.json: non-numeric iptm");
    iptm = lf::Json::absent(iptmJ) ? 0.0 : iptmJ->n;   // `prediction_result.get("iptm", 0.0)`
  }
  const size_t n = plddt.size();
  if (n == 0) refuse(base + "_model_raw_confidences.json: empty plddt");
  const size_t bucket = af2Bucket(n);  // cap n at 3072 before forming n*n*64 or allocating logits
  if (pae.size() % n != 0 || pae.size() / n != n)
    refuse(base + "_model_raw_confidences.json: the pae is not residues x residues");
  if (chains.size() != lengths.size()) refuse("AF2 summary: chains and lengths size mismatch");
  size_t total = 0;
  std::vector<size_t> chainOff(lengths.size());
  for (size_t c = 0; c < lengths.size(); ++c) {
    if (lengths[c] <= 0) refuse("AF2 summary: non-positive chain length");
    chainOff[c] = total;
    total += (size_t)lengths[c];
  }
  if (total != n) refuse("AF2 folded " + std::to_string(n) + " residues of the job's " + std::to_string(total));
  Summary s;
  s.chains = chains;
  const size_t nc = chains.size();
  detail::readChainTm(base + "_model_pae_logits.f32", n, lengths, chainOff, s);
  s.pairPae.assign(nc, std::vector<double>(nc));
  s.pairPaeMin.assign(nc, std::vector<double>(nc));
  std::vector<float> block;
  for (size_t a = 0; a < nc; ++a) {
    const size_t offA = chainOff[a], lenA = (size_t)lengths[a];
    s.chainPlddt.push_back(npRound4((double)(pairwiseSum32(plddt.data() + offA, lenA) / (float)lenA) / 100.0));
    for (size_t b = 0; b < nc; ++b) {
      const size_t offB = chainOff[b], lenB = (size_t)lengths[b];
      block.resize(lenA * lenB);
      for (size_t r = 0; r < lenA; ++r)
        std::memcpy(block.data() + r * lenB, pae.data() + (offA + r) * n + offB, lenB * sizeof(float));
      s.pairPae[a][b] = npRound4((double)mean32(block));
      s.pairPaeMin[a][b] = block.empty() ? 0.0 : npRound4((double)*std::min_element(block.begin(), block.end()));
    }
    s.chainPae.push_back(s.pairPae[a][a]);
  }
  const double overallPlddt = (double)mean32(plddt) / 100.0;
  const double ranking = nc > 1 ? 0.8 * iptm + 0.2 * ptm : overallPlddt;
  s.scalars = {{"overall_plddt", round4(overallPlddt)}, {"overall_pae", round4((double)meanCorner32(pae, n, bucket))},
               {"ptm", round4(ptm)}, {"iptm", round4(iptm)}, {"ranking_score", round4(ranking)}};
  // as upstream's raw summary artifact holds it
  auto list = [](const std::vector<double>& v) {
    std::string o = "[";
    for (size_t k = 0; k < v.size(); ++k) o += (k ? ", " : "") + jsNumber(v[k]);
    return o + "]";
  };
  auto matrix = [&](const std::vector<std::vector<double>>& m) {
    std::string o = "[";
    for (size_t k = 0; k < m.size(); ++k) o += (k ? ", " : "") + list(m[k]);
    return o + "]";
  };
  std::string j = "{";
  for (const auto& [k, v] : s.scalars) j += jsonString(k) + ": " + jsNumber(v) + ", ";
  std::string ids;
  for (size_t k = 0; k < nc; ++k) ids += (k ? ", " : "") + jsonString(chains[k]);
  j += "\"chain_ids\": [" + ids + "], \"chain_plddt\": " + list(s.chainPlddt) + ", \"chain_ptm\": " + list(s.chainPtm) +
       ", \"chain_pae\": " + list(s.chainPae) + ", \"chain_pair_pae\": " + matrix(s.pairPae) + ", \"chain_pair_pae_min\": " +
       matrix(s.pairPaeMin) + ", \"chain_pair_iptm\": " + matrix(s.pairIptm) + ", \"af2_model_name\": " + jsonString(model) + "}";
  const std::string outPath = base + "_summary_confidences.json";
  std::ofstream out(outPath);
  out << j << "\n";
  out.flush();
  out.close();
  if (!out) refuse("cannot write " + outPath);
  return s;
}

/** Our AF2's PDB as atoms; its chains, named by position, are the fold's `order` in turn. */
inline std::vector<RefoldAtom> readAf2Pdb(const std::string& path, const std::vector<std::string>& order) {
  std::ifstream f(path);
  if (!f) refuse("cannot read " + path);
  std::vector<RefoldAtom> atoms;
  std::vector<char> seen;
  std::string line;
  auto trim = [](std::string t) {
    const size_t first = t.find_first_not_of(' ');
    if (first == std::string::npos) return std::string();
    t.erase(0, first);
    t.erase(t.find_last_not_of(' ') + 1);
    return t;
  };
  auto parseIntField = [&](const std::string& raw, const char* field) -> int {
    const std::string s = trim(raw);
    if (s.empty() || std::isspace((unsigned char)s[0]))
      refuse(path + ": invalid " + field + " field in ATOM record");
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (errno == ERANGE || end != s.c_str() + s.size() ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
      refuse(path + ": invalid " + field + " field in ATOM record");
    }
    return (int)v;
  };
  auto parseDoubleField = [&](const std::string& raw, const char* field) -> double {
    const std::string s = trim(raw);
    if (s.empty() || std::isspace((unsigned char)s[0]))
      refuse(path + ": invalid " + field + " field in ATOM record");
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno == ERANGE || end != s.c_str() + s.size() || !std::isfinite(v)) {
      refuse(path + ": invalid " + field + " field in ATOM record");
    }
    return v;
  };
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.compare(0, 6, "ENDMDL") == 0) break;
    if (line.compare(0, 4, "ATOM") != 0) continue;
    if (line.size() < 54) refuse(path + ": truncated ATOM record");
    const char chain = line[21];
    if (std::find(seen.begin(), seen.end(), chain) == seen.end()) seen.push_back(chain);
    const size_t k = (size_t)(std::find(seen.begin(), seen.end(), chain) - seen.begin());
    if (k >= order.size()) refuse(path + " has more chains than the job");
    const int resId = parseIntField(line.substr(22, 4), "resId");
    const double x = parseDoubleField(line.substr(30, 8), "x");
    const double y = parseDoubleField(line.substr(38, 8), "y");
    const double z = parseDoubleField(line.substr(46, 8), "z");
    double bfac = 0.0;
    if (line.size() >= 66) {
      bfac = parseDoubleField(line.substr(60, 6), "bfac");
    } else if (line.size() > 60) {
      const std::string partialBfac = trim(line.substr(60));
      if (!partialBfac.empty()) bfac = parseDoubleField(partialBfac, "bfac");
    }
    atoms.push_back({order[k], trim(line.substr(17, 3)), trim(line.substr(12, 4)), resId, x, y, z, bfac});
  }
  if (f.bad()) refuse("cannot read " + path);
  if (seen.size() != order.size()) refuse(path + " has " + std::to_string(seen.size()) + " chains, the job " + std::to_string(order.size()));
  return atoms;
}

/**
 * `_finalize_af3_result`'s coordinate transfer: the refold's atoms onto the design's, residue by
 * residue and name by name, after AF3's added OXTs and filled-in side chains are trimmed away. A
 * residue the design has no coordinates for stays NaN. Throws where upstream's transfer fails.
 */
inline std::vector<double> transfer(const Prepared& p, const std::vector<RefoldAtom>& refold, std::vector<double>& plddt) {
  const Array& d = p.design;
  if (d.n < 0) refuse("transfer: negative atom count");
  const size_t n = (size_t)d.n;
  if (d.coord.size() < n * 3) refuse("transfer: design coord shorter than 3*n");
  if (p.foldChain.size() < n) refuse("transfer: foldChain shorter than n");
  if (d.chainId.size() < n || d.resId.size() < n || d.insCode.size() < n ||
      d.resName.size() < n || d.atomName.size() < n)
    refuse("transfer: design atom columns shorter than n");
  // Residues of the design all of whose atoms are NaN are not handed over and stay NaN.
  std::vector<uint8_t> missing(d.n, 0);
  {
    std::vector<int> all(d.n);
    for (int i = 0; i < d.n; ++i) all[i] = i;
    for (const auto& [s, e] : residueSpans(d, all)) {
      bool every = true;
      for (int k = s; k < e; ++k) every = every && !finiteAt(d, all[k]);
      if (every) for (int k = s; k < e; ++k) missing[all[k]] = 1;
    }
  }
  std::vector<double> coord(d.coord.begin(), d.coord.end());
  plddt.assign(d.n, 0.0);
  std::vector<std::string> chains;
  for (int i = 0; i < d.n; ++i) if (!missing[i] && std::find(chains.begin(), chains.end(), p.foldChain[i]) == chains.end()) chains.push_back(p.foldChain[i]);
  for (const std::string& chain : chains) {
    std::vector<int> inp;
    for (int i = 0; i < d.n; ++i) if (!missing[i] && p.foldChain[i] == chain) inp.push_back(i);
    std::vector<int> out;
    for (size_t k = 0; k < refold.size(); ++k) if (refold[k].chain == chain) out.push_back((int)k);
    // Residues of each: the design's by its own grouping, AF3's by chain, number and name.
    const auto inSpans = residueSpans(d, inp);
    std::vector<std::pair<int, int>> outSpans;
    for (size_t k = 0; k < out.size(); ++k) {
      const RefoldAtom& a = refold[out[k]];
      if (k && a.resId == refold[out[k - 1]].resId && a.resName == refold[out[k - 1]].resName) outSpans.back().second = (int)k + 1;
      else outSpans.push_back({(int)k, (int)k + 1});
    }
    if (inSpans.size() != outSpans.size()) {
      refuse("Chain '" + chain + "': " + std::to_string(inSpans.size()) + " residues in input vs " +
             std::to_string(outSpans.size()) + " in AF3 output");
    }
    for (size_t r = 0; r < inSpans.size(); ++r) {
      const std::string& resName = d.resName[inp[inSpans[r].first]];
      if (refold[out[outSpans[r].first]].resName != resName) refuse("Chain '" + chain + "': residue sequence mismatch");
      std::set<std::string> inNames;
      bool inOxt = false;
      for (int k = inSpans[r].first; k < inSpans[r].second; ++k) {
        inNames.insert(d.atomName[inp[k]]);
        inOxt = inOxt || d.atomName[inp[k]] == "OXT";
      }
      // An OXT AF3 added where the design has none goes; then, for a standard polymer residue,
      // the atoms AF3 filled in that the design never had.
      std::vector<int> kept;
      for (int k = outSpans[r].first; k < outSpans[r].second; ++k) {
        if (refold[out[k]].atomName == "OXT" && !inOxt) continue;
        kept.push_back(out[k]);
      }
      const int nIn = inSpans[r].second - inSpans[r].first;
      if ((int)kept.size() > nIn && isStandardPolymerResidue(resName)) {
        std::vector<int> trimmed;
        for (const int k : kept) if (inNames.count(refold[k].atomName)) trimmed.push_back(k);
        if ((int)(kept.size() - trimmed.size()) == (int)kept.size() - nIn) kept = trimmed;
      }
      if ((int)kept.size() != nIn) {
        refuse("Chain '" + chain + "', residue " + std::to_string(r) + " (" + resName + "): " + std::to_string(nIn) +
               " atoms in input vs " + std::to_string(kept.size()) + " in AF3");
      }
      std::map<std::string, int> byName;
      for (const int k : kept) {
        if (byName.count(refold[k].atomName)) refuse("Chain '" + chain + "', residue " + std::to_string(r) + ": duplicate atom name '" + refold[k].atomName + "' in AF3 output");
        byName[refold[k].atomName] = k;
      }
      for (int k = inSpans[r].first; k < inSpans[r].second; ++k) {
        const int i = inp[k];
        const auto it = byName.find(d.atomName[i]);
        if (it == byName.end()) refuse("Chain '" + chain + "', residue " + std::to_string(r) + ": atom name '" + d.atomName[i] + "' not in AF3 output");
        const RefoldAtom& a = refold[it->second];
        coord[(size_t)i * 3] = a.x;
        coord[(size_t)i * 3 + 1] = a.y;
        coord[(size_t)i * 3 + 2] = a.z;
        plddt[i] = a.b;
      }
    }
  }
  return coord;
}

/**
 * `align_atom_array_to_input_frame`: the refold moved so its anchor atoms - the absolute
 * coordinate group, else the largest internal one - sit at their coordinates-with-insertion.
 * Without staged coordinates-with-insertion, or under three anchors, it stays where AF3 put it.
 */
inline void alignToInputFrame(const Array& d, const std::vector<double>& cwi, std::vector<double>& coord) {
  if (d.n < 0) refuse("alignToInputFrame: negative atom count");
  if (coord.size() < (size_t)d.n * 3) refuse("alignToInputFrame: coord shorter than 3*n");
  if (!cwi.empty() && cwi.size() < (size_t)d.n * 3) refuse("alignToInputFrame: cwi shorter than 3*n");
  if (d.coordGroup.size() < (size_t)d.n) refuse("alignToInputFrame: coordGroup shorter than n");
  if (cwi.empty()) return;
  auto valid = [&](int i) {
    return std::isfinite(cwi[(size_t)i * 3]) && std::isfinite(cwi[(size_t)i * 3 + 1]) && std::isfinite(cwi[(size_t)i * 3 + 2]);
  };
  std::vector<int> anchor;
  for (int i = 0; i < d.n; ++i) if (d.coordGroup[i] == 0 && valid(i)) anchor.push_back(i);
  if (anchor.empty()) {
    std::map<int, int> sizes;
    for (int i = 0; i < d.n; ++i) if (metrics::internalGroup(d.coordGroup[i]) && valid(i)) ++sizes[d.coordGroup[i]];
    if (sizes.empty()) return;
    int best = sizes.begin()->first;
    for (const auto& [g, n] : sizes) if (n > sizes[best]) best = g;
    for (int i = 0; i < d.n; ++i) if (d.coordGroup[i] == best && valid(i)) anchor.push_back(i);
  }
  if (anchor.size() < 3) return;
  const metrics::FitMap fit = metrics::fitOnto(cwi, coord, anchor, anchor);
  for (int i = 0; i < d.n; ++i) {
    const auto v = fit(coord[(size_t)i * 3], coord[(size_t)i * 3 + 1], coord[(size_t)i * 3 + 2]);
    for (int c = 0; c < 3; ++c) coord[(size_t)i * 3 + c] = v[c];
  }
}

/** A refolded design as written (upstream's `{example_id}_{oracle_name}_refolded.cif`): the design's atoms, pLDDT as B. */
inline std::string refoldCif(const Array& d, const std::vector<double>& coord, const std::vector<double>& plddt) {
  if (d.n < 0) refuse("refoldCif: negative atom count");
  const size_t n = (size_t)d.n;
  if (d.atomName.size() < n || d.isPolymer.size() < n || d.element.size() < n ||
      d.resName.size() < n || d.chainId.size() < n || d.resId.size() < n)
    refuse("refoldCif: design atom columns shorter than n");
  std::string s = "data_refold\n#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
                  "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
                  "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n"
                  "_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  const size_t header = s.size();
  for (int i = 0; i < d.n && (size_t)i < coord.size() / 3; ++i) {
    const size_t j = (size_t)i * 3;
    if (!std::isfinite(coord[j]) || !std::isfinite(coord[j + 1]) || !std::isfinite(coord[j + 2])) continue;
    const std::string name = d.atomName[i].find('\'') != std::string::npos ? "\"" + d.atomName[i] + "\"" : d.atomName[i];
    char b[32];
    const double score = (size_t)i < plddt.size() && std::isfinite(plddt[i]) ? plddt[i] : 0.0;
    snprintf(b, sizeof b, "%.2f", score);
    s += std::string(d.isPolymer[i] ? "ATOM" : "HETATM") + " " + std::to_string(i + 1) + " " + d.element[i] + " " + name +
         " . " + d.resName[i] + " " + d.chainId[i] + " " + (d.isPolymer[i] ? std::to_string(d.resId[i]) : ".") + " ? " +
         fixed3(coord[j]) + " " + fixed3(coord[j + 1]) + " " + fixed3(coord[j + 2]) +
         " 1.00 " + b + " " + std::to_string(d.resId[i]) + " " + d.chainId[i] + " 1\n";
  }
  if (s.size() == header) return "data_refold\n#\n";
  return s + "#\n";
}

/** A `StructureComparisonMetric` over the whole structure: symmetry resolved, then aligned and scored. */
inline Values comparison(const Array& d, const std::vector<double>& gtCoord, const std::vector<double>& predCoord,
                         const std::vector<uint8_t>& align, const std::vector<uint8_t>& subset) {
  std::vector<int> all(d.n);
  for (int i = 0; i < d.n; ++i) all[i] = i;
  const symmetry::View view = metrics::sliceView(d, all);
  std::vector<double> gt = symmetry::permuteGtSubunits(predCoord, gtCoord, view, align, subset, true);
  const std::vector<int> classes = metrics::classesOf(subset);
  gt = symmetry::permuteGtAtoms(predCoord, gt, view, classes.empty() ? nullptr : &classes, &align);
  const metrics::Comparison r = metrics::structureComparison(gt, predCoord, align, align, subset, subset);
  if (!r.ok) return {};
  return {{"rmsd", r.rmsd}};
}

/**
 * `LigandCentroidDistanceMetric` (aggregation `max`): the refold superposed on the design over the
 * protein backbone, then each ligand molecule's centroid in the one against the other. A molecule is
 * ligand chains joined by any bond, a coordination bond included (`exclude_bond_types=None`); two
 * molecules of the same residue names are ambiguous, and the answer is NaN, as it is with no ligand.
 */
inline Values ligandCentroidDistance(const Array& d, const std::vector<double>& gt, const std::vector<double>& pred) {
  if (d.n < 0) refuse("ligandCentroidDistance: negative atom count");
  if (gt.size() < (size_t)d.n * 3 || pred.size() < (size_t)d.n * 3)
    refuse("ligandCentroidDistance: coordinate vector shorter than 3*n");
  for (const auto& [i, j] : d.bonds) {
    if (i < 0 || i >= d.n || j < 0 || j >= d.n) refuse("ligandCentroidDistance: bond endpoint out of range");
  }
  const std::vector<uint8_t> backbone = mask(d, "is_protein_backbone", ""), ligand = mask(d, "is_ligand", "");
  std::vector<int> align;
  for (int i = 0; i < d.n; ++i) {
    if (backbone[i] && symmetry::finiteAt(gt, i) && symmetry::finiteAt(pred, i)) align.push_back(i);
  }
  if (align.empty()) return {};
  const metrics::FitMap fit = metrics::fitOnto(gt, pred, align, align);
  // Molecules: union by chain, then by bond.
  std::vector<int> parent(d.n);
  for (int i = 0; i < d.n; ++i) parent[i] = i;
  std::function<int(int)> root = [&](int i) { return parent[i] == i ? i : parent[i] = root(parent[i]); };
  std::map<std::string, int> firstOfChain;
  for (int i = 0; i < d.n; ++i) {
    if (!ligand[i]) continue;
    const auto [it, fresh] = firstOfChain.insert({d.chainIid[i], i});
    if (!fresh) parent[root(i)] = root(it->second);
  }
  for (const auto& [i, j] : d.bonds) if (ligand[i] && ligand[j]) parent[root(i)] = root(j);
  std::map<int, std::vector<int>> molecules;
  for (int i = 0; i < d.n; ++i) if (ligand[i]) molecules[root(i)].push_back(i);
  if (molecules.empty()) return {{"ligand_centroid_distance", NAN}};
  std::set<std::set<std::string>> fingerprints;
  double worst = -INFINITY;
  for (const auto& [m, atoms] : molecules) {
    std::set<std::string> names;
    for (const int i : atoms) names.insert(d.resName[i]);
    if (!fingerprints.insert(names).second) return {{"ligand_centroid_distance", NAN}};
    double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    for (const int i : atoms) {
      const auto v = fit(pred[(size_t)i * 3], pred[(size_t)i * 3 + 1], pred[(size_t)i * 3 + 2]);
      for (int c = 0; c < 3; ++c) { a[c] += gt[(size_t)i * 3 + c]; b[c] += v[c]; }
    }
    double sq = 0;
    for (int c = 0; c < 3; ++c) sq += (a[c] - b[c]) * (a[c] - b[c]) / ((double)atoms.size() * atoms.size());
    worst = std::isnan(sq) || std::isnan(worst) ? NAN : std::max(worst, std::sqrt(sq));   // np.max keeps a NaN
  }
  return {{"ligand_centroid_distance", worst}};
}

/** One oracle's refold of one design (or of its transform's output): what the metrics read. */
struct Refold {
  const Spec* spec;
  Array design;                       // what was handed over: the design, or the chain of interest alone
  std::vector<double> cwi;            // its coordinates-with-insertion, where it has them
  Values confidences;                 // the oracle's own keys, unprefixed
  std::string chainOfInterest;
  std::vector<double> coord, plddt;   // per atom of `design`
  /** Its address by origin, `refold.{oracle_key}` or `refold.{oracle_key}.{save_id}`. */
  std::string label() const { return spec->saveId.empty() ? spec->key : spec->key + "." + spec->saveId; }
  /** Its kind, the alias `refold.untransformed` or `refold.{save_id}` where only it claims it. */
  std::string kind() const { return spec->saveId.empty() ? "untransformed" : spec->saveId; }
};

/**
 * `all_refolding_metrics.yaml` over one refold: what it was handed is the ground truth, the refold
 * the prediction; `tags` are the job's plus the refold addresses (`is_refold:...`,
 * `exists_refold:...`) and `oracle:<name>` run_oracle_and_refolding_metrics injects, and `refolds`
 * every refold of the design by those addresses, for a metric that compares two of them.
 */
inline Values refoldingMetrics(const Refold& r, const std::vector<std::string>& tags,
                               const std::map<std::string, const Refold*>& refolds) {
  const Array& d = r.design;
  const std::vector<double>& cwi = r.cwi;
  if (d.n < 0) refuse("refoldingMetrics: negative atom count");
  if (d.coord.size() < (size_t)d.n * 3) refuse("refoldingMetrics: design coord shorter than 3*n");
  if (!cwi.empty() && cwi.size() < (size_t)d.n * 3) refuse("refoldingMetrics: cwi shorter than 3*n");
  const auto [coi, unambiguous] = chainOfInterestOf(d);
  const std::string c = unambiguous ? coi : "";
  const std::vector<double> gt(d.coord.begin(), d.coord.end());
  Array refold = d;
  if (r.coord.size() > refold.coord.size())
    refuse("refoldingMetrics: refold coord exceeds design coord size");
  for (size_t k = 0; k < r.coord.size(); ++k) {
    const double v = r.coord[k];
    if (std::isnan(v)) refold.coord[k] = std::numeric_limits<float>::quiet_NaN();
    else refold.coord[k] = detail::checkedFloat(v, "refoldingMetrics: refold coord");
  }
  const std::vector<double> pred(refold.coord.begin(), refold.coord.end());
  const std::vector<std::string> refoldingAny = {
      "unconditional_refolding", "ppi_refolding", "antibody", "dna_refolding", "motif_scaffold_refolding",
      "internal_coordinate_motif_scaffold_refolding", "sm_binder_refolding", "ame_refolding", "ame_no_ligand_refolding",
      "ame_original_benchmark_refolding", "disco_refolding"};
  struct Entry { const char* name; Gate gate; std::function<Values()> fn; };
  auto masked = [&](const char* align, const char* sub) {
    return [&, align, sub] { return comparison(d, gt, pred, mask(d, align, c), mask(d, sub, c)); };
  };
  const std::vector<Entry> entries = {
      {"refolded_backbone_rmsd", {refoldingAny, {"is_refold:untransformed"}, {}}, masked("is_protein_backbone", "is_protein_backbone")},
      {"refolded_target_aligned_binder_rmsd", {{"ppi_refolding", "dna_refolding", "antibody"}, {"is_refold:untransformed"}, {}},
       masked("~is_chain_of_interest & (sa_mask('C_CRD') | is_dna)", "is_chain_of_interest & is_protein")},
      {"refolded_target_backbone_aligned_binder_rmsd", {{"ppi_refolding"}, {"is_refold:untransformed"}, {}},
       masked("~is_chain_of_interest & sa_mask('C_CRD') & is_protein_backbone", "is_chain_of_interest & is_protein")},
      {"refolded_motif_allatom_rmsd",
       {{"motif_scaffold_refolding", "internal_coordinate_motif_scaffold_refolding", "ame_refolding",
         "ame_no_ligand_refolding", "ame_original_benchmark_refolding"}, {"is_refold:untransformed"}, {}},
       [&] {
         if (cwi.empty()) refuse("refolded_motif_allatom_rmsd reads the design's coordinates-with-insertion, which this design has none of");
         const auto sel = mask(d, "sa_mask('SA_CRDSRC') & is_protein", c);
         return metrics::motifRmsd(refold, cwi, [&](int i) { return sel[i] != 0; });
       }},
      {"refolded_motif_ca_rmsd", {{"motif_scaffold_refolding", "internal_coordinate_motif_scaffold_refolding"}, {"is_refold:untransformed"}, {}},
       [&] {
         if (cwi.empty()) refuse("refolded_motif_ca_rmsd reads the design's coordinates-with-insertion, which this design has none of");
         const auto sel = mask(d, "sa_mask('SA_CRDSRC') & is_protein & (atom_name == 'CA')", c);
         return metrics::motifRmsd(refold, cwi, [&](int i) { return sel[i] != 0; });
       }},
      {"refolded_backbone_aligned_ligand_rmsd", {{"sm_binder_refolding"}, {"is_refold:untransformed"}, {}},
       masked("is_protein_backbone", "is_ligand")},
      {"max_ligand_centroid_distance", {{"disco_refolding"}, {"is_refold:untransformed"}, {}},
       [&] { return ligandCentroidDistance(d, gt, pred); }},
      // Two refolds against each other: the apo one as the ground truth, the untransformed one as
      // the prediction, each selected over its own atoms. Where the apo refold is the whole design
      // the two have one atom set and symmetry is resolved; otherwise the selections are matched
      // in order, and a count that differs is no metric.
      {"refolded_apo_holo_rmsd", {{}, {"is_refold:apo", "exists_refold:untransformed"}, {}},
       [&]() -> Values {
         const auto apoIt = refolds.find("apo");
         const auto holoIt = refolds.find("untransformed");
         if (apoIt == refolds.end() || !apoIt->second || holoIt == refolds.end() || !holoIt->second)
           refuse("refolded_apo_holo_rmsd requires non-null 'apo' and 'untransformed' refolds");
         const Refold& apo = *apoIt->second;
         const Refold& holo = *holoIt->second;
         const char* q = "is_protein_backbone & ~sa_mask('C_CRD')";
         const std::vector<uint8_t> ga = mask(apo.design, q, ""), pa = mask(holo.design, q, "");
         if (apo.design.n == holo.design.n) return comparison(holo.design, apo.coord, holo.coord, ga, ga);
         const metrics::Comparison c = metrics::structureComparison(apo.coord, holo.coord, ga, pa, ga, pa);
         if (!c.ok) return {};
         return {{"rmsd", c.rmsd}};
       }},
  };
  Values out;
  for (const Entry& e : entries) {
    if (!metrics::applies(e.gate, tags)) continue;
    for (const auto& [k, v] : e.fn()) out.push_back({std::string(e.name) + "." + k, v});
  }
  return out;
}

/** `all_pass_criteria.yaml` over the merged design, oracle and refolding metrics: `<name>.pass` / `.all_metrics_present`. */
inline Values passCriteria(const std::map<std::string, double>& m, const std::vector<std::string>& tags) {
  struct Bound { std::string key; double min = NAN, max = NAN, maxExclusive = NAN; };
  struct Criterion { const char* name; Gate gate; std::vector<Bound> bounds; };
  const std::vector<Criterion> criteria = {
      {"unconditional", {{"unconditional_refolding"}, {}, {}}, {{"refolded_backbone_rmsd.rmsd", NAN, 1.5}}},
      {"ppi", {{"ppi_refolding"}, {}, {}},
       {{"oracle_ppi.ptm_coi", 80.0}, {"oracle_ppi.min_ipae_coi", NAN, 1.5}, {"refolded_target_backbone_aligned_binder_rmsd.rmsd", NAN, 2.5}}},
      {"antibody", {{"antibody"}, {}, {}}, {{"oracle_ppi.min_ipae_coi", NAN, 2.0}, {"refolded_target_aligned_binder_rmsd.rmsd", NAN, 2.0}}},
      {"dna", {{"dna_refolding"}, {}, {}}, {{"oracle_dna.min_ipae_coi", NAN, 1.5}, {"refolded_target_aligned_binder_rmsd.rmsd", NAN, 8.0}}},
      {"motif_scaffold", {{"motif_scaffold_refolding"}, {}, {}},
       {{"refolded_backbone_rmsd.rmsd", NAN, 2.0}, {"refolded_motif_allatom_rmsd.rmsd", NAN, 2.0}, {"refolded_motif_ca_rmsd.rmsd", NAN, 1.0}}},
      {"internal_coords", {{"internal_coordinate_motif_scaffold_refolding"}, {}, {}},
       {{"refolded_backbone_rmsd.rmsd", NAN, 2.0}, {"refolded_motif_allatom_rmsd.rmsd", NAN, 2.0}, {"refolded_motif_ca_rmsd.rmsd", NAN, 1.0}}},
      {"sm_binder", {{"sm_binder_refolding"}, {}, {}},
       {{"oracle.min_ipae_coi", NAN, 1.5}, {"oracle.iptm_coi", 80.0}, {"refolded_backbone_rmsd.rmsd", NAN, 1.5},
        {"refolded_backbone_aligned_ligand_rmsd.rmsd", NAN, 5.0}}},
      {"ame", {{"ame_refolding"}, {}, {"no_ligand"}},
       {{"oracle.min_ipae_coi", NAN, NAN, 1.5}, {"refolded_backbone_rmsd.rmsd", NAN, 2.0}, {"refolded_motif_allatom_rmsd.rmsd", NAN, 1.5},
        {"clash_metrics.frac_atoms_clashing_inter_residue_polymer_ligand_1p5A", NAN, 0}}},
      {"ame_no_ligand", {{"ame_refolding"}, {"no_ligand"}, {}}, {{"refolded_backbone_rmsd.rmsd", NAN, 2.0}, {"refolded_motif_allatom_rmsd.rmsd", NAN, 1.5}}},
      {"disco", {{"disco_refolding"}, {}, {}},
       {{"refolded_backbone_rmsd.rmsd", NAN, 2.0}, {"max_ligand_centroid_distance.ligand_centroid_distance", NAN, 2.0}}},
  };
  if (std::find(tags.begin(), tags.end(), "developability") != tags.end()) {
    refuse("the developability pass criterion reads Rosetta's SAP score, which is not ported");
  }
  Values out;
  for (const Criterion& c : criteria) {
    if (!metrics::applies(c.gate, tags)) continue;
    bool passed = true, present = true;
    for (const Bound& b : c.bounds) {
      const auto it = m.find(b.key);
      if (it == m.end()) { present = false; passed = false; continue; }
      const double v = it->second;
      if (!std::isnan(b.min) && !(v >= b.min)) passed = false;
      if (!std::isnan(b.max) && !(v <= b.max)) passed = false;
      if (!std::isnan(b.maxExclusive) && !(v < b.maxExclusive)) passed = false;
    }
    out.push_back({std::string(c.name) + ".pass", passed ? 1.0 : 0.0});
    out.push_back({std::string(c.name) + ".all_metrics_present", present ? 1.0 : 0.0});
  }
  return out;
}

/** Where the oracle's files go, and the folding binary. */
struct Run {
  std::string oracle;    // "af3" (refolding_oracles/af3.yaml) or "af2" (af2.yaml)
  std::string binary;    // ./cf-af3 or ./cf-af2
  std::string dir;       // the design's oracle directory
  std::string name;      // the design's example id
  uint32_t seed = 0;
  std::map<std::string, std::string> components;   // the inputs' own component definitions
  bool keepRaw = false;  // keep AF2's PAE logits (residues^2 x 64 floats), which a checker reads again
};

/** The stem upstream files a refold under (`output_stem`): `{example_id}[_{save_id}]_{oracle_name}`. */
inline std::string stem(const Run& run, const Spec& spec) {
  return run.name + (spec.saveId.empty() ? "" : "_" + spec.saveId) + "_" + spec.name;
}

/** What a design's refolding scored: the metrics, the oracles' labels (`<key>.af2_model_name`), the chain of interest. */
struct Scores {
  Values values;
  std::vector<std::pair<std::string, std::string>> labels;
  std::string chainOfInterest;
};

inline void writeFileChecked(const std::string& path, const std::string& content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) refuse("cannot open '" + path + "' for writing: " + std::strerror(errno));
  out.write(content.data(), (std::streamsize)content.size());
  out.flush();
  out.close();
  if (!out) refuse("cannot write '" + path + "': " + std::strerror(errno));
}

/**
 * Refold one design with every oracle its tags admit and score it: the oracles' confidences
 * (`<key>.<metric>`), the refolding RMSDs and the pass criteria, merged as
 * `run_oracle_refolding_and_pass_criteria` returns them. `prior` is the design's own metrics.
 */
inline Scores refoldDesign(const Array& full, const std::vector<double>& fullCwi, const Run& run,
                           const std::vector<std::string>& tags, const Values& prior) {
  const bool af2 = run.oracle == "af2";
  if (!af2 && run.oracle != "af3") refuse("no refolding oracle '" + run.oracle + "' (af3 or af2)");
  std::vector<const Spec*> active;
  for (const Spec& s : af2 ? af2Specs() : af3Specs()) if (metrics::applies(s.gate, tags)) active.push_back(&s);
  Scores scores;
  Values& out = scores.values;
  if (active.empty()) return scores;
  if (mkdir(run.dir.c_str(), 0755) != 0) {
    const int err = errno;
    struct stat st{};
    if (err != EEXIST || stat(run.dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
      refuse("cannot create oracle directory '" + run.dir + "': " + std::strerror(err));
  }
  // The design as the oracle is handed it (`remove_terminal_oxygen_atoms`), its coordinates-with-insertion beside it.
  const std::vector<int> keep = withoutTerminalOxygens(full);
  const Array design = subset(full, keep);
  std::vector<double> cwi;
  if (!fullCwi.empty()) for (const int i : keep) for (int c = 0; c < 3; ++c) cwi.push_back(fullCwi[(size_t)i * 3 + c]);
  const auto [coi, unambiguous] = chainOfInterestOf(design);
  scores.chainOfInterest = unambiguous ? coi : "";
  std::vector<Refold> refolds;
  for (const Spec* spec : active) {
    // `ApoOnlyTransform`: the chain of interest alone, which the transform names (even when ambiguous).
    Array input = design;
    std::vector<double> inputCwi = cwi;
    std::string chainOfInterest = scores.chainOfInterest;
    if (spec->saveId == "apo") {
      if (coi.empty()) refuse("Could not determine a chain of interest for the input structure (no protein chains).");
      std::vector<int> kept;
      for (int i = 0; i < design.n; ++i) if (design.chainIid[i] == coi) kept.push_back(i);
      input = subset(design, kept);
      inputCwi.clear();
      if (!cwi.empty()) for (const int i : kept) for (int c = 0; c < 3; ++c) inputCwi.push_back(cwi[(size_t)i * 3 + c]);
      chainOfInterest = coi;
    } else if (!spec->saveId.empty()) {
      refuse("no pre-oracle transform with save_id '" + spec->saveId + "'");
    }
    const Prepared p = af2 ? prepareAf2(input, *spec, stem(run, *spec), inputCwi)
                           : prepare(input, *spec, stem(run, *spec), run.seed, run.components);
    const std::string base = run.dir + "/" + stem(run, *spec);
    writeFileChecked(base + "_job.json", p.job + "\n");
    if (spec->saveId.empty()) {
      const auto [c, u] = chainOfInterestOf(p.design);
      chainOfInterest = u ? c : "";
    }
    Refold r{spec, p.design, inputCwi, {}, chainOfInterest, {}, {}};
    std::vector<RefoldAtom> atoms;
    if (af2) {
      // `load_model_runners` + `predict_and_write`: three recycles, the multimer's early stop
      // (its config's 0.5 A), no BERT masking (`pct_seq_mask` 0), seed 0 (the payload's default),
      // and a chain without a template padded as DeepMind's pipeline pads it (`_pad_templates`).
      const bool multimer = spec->model.find("multimer") != std::string::npos;
      const std::vector<std::string> argv = {
          run.binary,
          "--job=" + base + "_job.json",
          "--model=" + spec->model,
          "--out=" + base + "_model.pdb",
          "--recycles=3",
          std::string("--tolerance=") + (multimer ? "0.5" : "0"),
          "--msa-mask=0",
          "--template-pad=zero",
          "--seed=0",
          "--raw-confidences",
      };
      if (runProcess(argv, base + "_af2.log") != 0)
        refuse("AF2 failed on " + stem(run, *spec) + " - see " + base + "_af2.log");
      r.confidences = extractConfidenceMetrics(af2Summary(base, p.foldOrder, p.foldLengths, spec->model), p.foldToIid,
                                               r.chainOfInterest);
      if (!run.keepRaw) std::remove((base + "_model_pae_logits.f32").c_str());   // read, and no artifact
      atoms = readAf2Pdb(base + "_model.pdb", p.foldOrder);
      scores.labels.push_back({r.label() + ".af2_model_name", spec->model});
    } else {
      const std::vector<std::string> argv = {
          run.binary,
          "--job=" + base + "_job.json",
          "--out=" + base + "_model.cif",
          "--recycles=5",
          "--steps=200",
          "--seed=" + std::to_string(run.seed),
      };
      if (runProcess(argv, base + "_af3.log") != 0)
        refuse("AF3 failed on " + stem(run, *spec) + " - see " + base + "_af3.log");
      // Our AF3 names its chains by position; the job's ids, in the order the job lists them, are what they are.
      std::map<std::string, std::string> named;
      for (size_t k = 0; k < p.foldOrder.size(); ++k) named[positionalChain((int)k)] = p.foldOrder[k];
      r.confidences = extractConfidenceMetrics(
          af3Summary(base + "_model_summary_confidences.json", base + "_model_confidences.json", named), p.foldToIid,
          r.chainOfInterest);
      atoms = readRefold(base + "_model.cif");
      for (RefoldAtom& a : atoms) {
        const auto it = named.find(a.chain);
        if (it == named.end()) refuse("AF3's output names a chain " + a.chain + " the job does not have");
        a.chain = it->second;
      }
    }
    r.coord = transfer(p, atoms, r.plddt);
    alignToInputFrame(p.design, inputCwi, r.coord);
    // As the refolded mmCIF stores it, which is what upstream's refolding metrics read back.
    for (double& v : r.coord) if (std::isfinite(v)) v = strtod(fixed3(v).c_str(), nullptr);
    writeFileChecked(base + "_refolded.cif", refoldCif(p.design, r.coord, r.plddt));
    for (const auto& [k, v] : r.confidences) out.push_back({r.label() + "." + k, v});
    refolds.push_back(std::move(r));
  }
  // Every refold by origin, and by kind where exactly one refold is of that kind.
  std::map<std::string, const Refold*> byAddress;
  std::map<std::string, int> ofKind;
  for (const Refold& r : refolds) { byAddress[r.label()] = &r; ++ofKind[r.kind()]; }
  for (const Refold& r : refolds) if (ofKind[r.kind()] == 1 && !byAddress.count(r.kind())) byAddress[r.kind()] = &r;
  std::map<std::string, double> merged;
  for (const auto& [k, v] : prior) merged[k] = v;
  for (const auto& [k, v] : out) merged[k] = v;
  for (const Refold& r : refolds) {
    std::vector<std::string> t = tags;
    for (const auto& [address, other] : byAddress) t.push_back("exists_refold:" + address);
    for (const auto& [address, other] : byAddress) if (other == &r) t.push_back("is_refold:" + address);
    t.push_back("oracle:" + r.spec->name);
    // A transformed refold's metrics carry its save_id after the metric's name.
    for (const auto& [metric, v] : refoldingMetrics(r, t, byAddress)) {
      std::string k = metric;
      if (!r.spec->saveId.empty()) { const size_t dot = k.find('.'); k = k.substr(0, dot) + "." + r.spec->saveId + k.substr(dot); }
      auto it = std::find_if(out.begin(), out.end(), [&](const auto& o) { return o.first == k; });
      if (it != out.end()) it->second = v; else out.push_back({k, v});
      merged[k] = v;
    }
  }
  for (const auto& kv : passCriteria(merged, tags)) out.push_back(kv);
  return scores;
}

/** The scores as `<design>.refold.json` holds them: NaN as the string "NaN", as the metrics' file does. */
inline std::string toJson(const Scores& scores) {
  const Values& v = scores.values;
  std::string s = "{\"metrics\":{";
  for (size_t k = 0; k < v.size(); ++k) {
    s += (k ? "," : "") + jsonString(v[k].first) + ":" + (std::isnan(v[k].second) ? std::string("\"NaN\"") : jsNumber(v[k].second));
  }
  size_t written = v.size();
  for (const auto& [k, label] : scores.labels) s += (written++ ? "," : "") + jsonString(k) + ":" + jsonString(label);
  const std::string& coi = scores.chainOfInterest;
  return s + "},\"chainOfInterest\":" + (coi.empty() ? std::string("null") : jsonString(coi)) + "}";
}

}  // namespace oracle
}  // namespace rfd4p
