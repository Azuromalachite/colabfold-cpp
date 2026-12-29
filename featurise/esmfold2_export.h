// ef2/export_input.mjs, natively: ESMFold2's input for the CUDA port - the page's own features
// (shared/esmfold2/featurise.js featuriseForEsmfold2 over AF3's featuriser with ESMFold2's conventions, its
// language-model input, representative-atoms.js, contacts.js' bin counts), the alignment block as biohub's esm builds
// it, and pdb.template - the page's PDB records with each atom's index where its coordinates go.
//
//   ef2-featurise <out dir> (--job=<AF3 job.json> | --sequence=<A:B> [--kinds= --ligands= --smiles= --modify=])
//                      [--a3m=<one a protein chain>] [--weights=<dir>] [--max-msa=16384]
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "af3_export.h"
#include "checkpoint.h"
#include "weights_dir.h"
#include "jsmath.h"
#include "pdb.h"

namespace lf {

struct Esmfold2Export { Entries entries; std::string pdb, components; std::vector<std::string> said;
                        std::vector<std::string> chainIds; };   // (chain_ids.txt: af3_export.h's)

// Structural topology includes implicit polymer links. Only known single C-N
// or O3'-P links between adjacent standard residues are implicit; public JSON bonds are
// added covalent restraints. JSON endpoints always use sequence positions.
inline std::vector<DeclaredBond> esmfold2DeclaredBonds(const Expanded& request, const Json& raw) {
  const Json& job = raw.isArray() ? raw.a.at(0) : raw;
  const Json* topology = job.get("_bondsAreTopology");
  if (topology && topology->kind != Json::Bool) throw std::runtime_error("_bondsAreTopology must be boolean");
  const bool isTopology = topology && topology->b;
  const Json *pairs = job.get("bondedAtomPairs"), *orders = job.get("bondedAtomOrders"), *types = job.get("bondedAtomTypes");
  if (!Json::absent(pairs) && !pairs->isArray()) throw std::runtime_error("bondedAtomPairs must be a list");
  const size_t pairCount = Json::absent(pairs) ? 0 : pairs->a.size();
  if (!Json::absent(types) && (!types->isArray() || types->a.size() != pairCount))
    throw std::runtime_error("bondedAtomTypes must match bondedAtomPairs");
  if (!Json::absent(orders) && (!orders->isArray() || orders->a.size() != pairCount))
    throw std::runtime_error("bondedAtomOrders must match bondedAtomPairs");
  // (a metalc pair is not among the expanded bonds - Expanded::coordinationBonds, which ESMFold2 leaves out as
  // colabfold-jax's restraint pairs do - so the metadata is read over the others, in order)
  std::vector<size_t> covalent;
  for (size_t i = 0; i < pairCount; ++i)
    if (Json::absent(types) || jsString(&types->a[i]) != "metalc") covalent.push_back(i);
  const size_t count = covalent.size();
  if (count > request.bonds.size()) throw std::runtime_error("Topology bond metadata exceeds the expanded bond graph");
  // jobFromJson already validates typed-bond metadata.
  auto letter = [&](const BondEnd& e) {
    return e.asym >= 0 && e.asym < (int)request.chains.size() && e.residue >= 1 &&
           e.residue <= (int)request.chains[e.asym].size() ? request.chains[e.asym][e.residue - 1] : '\0';
  };
  auto modified = [&](const BondEnd& e) {
    for (const auto& m : request.modifications) if (m.chain == e.asym && m.position == e.residue) return true;
    return false;
  };
  std::vector<DeclaredBond> retained;
  for (size_t i = 0; i < request.bonds.size(); ++i) {
    const auto& bond = request.bonds[i];
    if (i < count) {
      const std::string kind = Json::absent(types) ? "covale" : jsString(&types->a[covalent[i]]);
      std::string order = Json::absent(orders) ? std::string() : jsString(&orders->a[covalent[i]]);
      for (auto& c : order) c = (char)std::tolower((unsigned char)c);
      const bool single = order == "sing" && kind == "covale";
      const auto &a = bond.from, &b = bond.to;
      if (isTopology && single && a.asym == b.asym && letter(a) && letter(b) && a.hasAtom && b.hasAtom &&
          implicitBackboneLink(request.chainKinds[a.asym], letter(a), letter(b), modified(a), modified(b),
                               a.residue, a.atom, b.residue, b.atom)) continue;
    }
    retained.push_back(bond);
  }
  return retained;
}

// The selected checkpoint (checkpoint.h) determines the width; neither the directory name nor a raw cache is needed.
inline int esmfold2BlobBins(const std::string& dir) {
  const std::string base = checkpointName(dir);
  if (base == "esmfold2" || base == "esmfold2_1" || base == "esmfold2_fast" || base == "esmfold2_1_fast") return 64;
  if (base == "esmfold2_lm300m" || base == "esmfold2_lm600m") return 128;
  throw std::runtime_error(dir + ": no known ESMFold2 distogram width for " + base +
                           " (esmfold2, esmfold2_fast, esmfold2_1, esmfold2_1_fast, esmfold2_lm600m, esmfold2_lm300m)");
}

// The experimental tier (Synthyra/ESMFold2-600 and -300: msa_encoder.enabled false, disable_msa_features true) reads
// no alignment at all, where the released ESMFold2-Fast reads its profile and ESMFold2 also encodes it. Named by the
// selected checkpoint; a float32 export (or no --weights) cannot say which it is, and the port refuses there instead
// (meta/msaFeatures 0 and no MSA encoder against an alignment of more than its query).
inline std::string esmfold2NoAlignmentCheckpoint(const std::string& weightsDir) {
  if (weightsDir.empty() || isFloat32Export(weightsDir)) return "";
  const std::string base = checkpointName(weightsDir);
  return base == "esmfold2_lm300m" || base == "esmfold2_lm600m" ? base : "";
}

inline Esmfold2Export exportEsmfold2(const Args& args) {
  Esmfold2Export out;
  std::string sequence = upper(trimWs(args.option("sequence")));
  if (args.positional.empty() || (sequence.empty() && args.option("job").empty()))
    throw std::runtime_error("usage: ef2-featurise <out dir> --sequence=<SEQ>[:<SEQ>...] [--kinds=protein,dna,...] [--ligands=GOL,ATP]"
                             " [--smiles=OCC(O)CO|...] [--modify=SEP@3[@chain]] | --job=<AF3 job.json>");
  std::string kinds = args.option("kinds");
  ComponentSource components(args);
  Expanded request;
  std::vector<DeclaredBond> declaredBonds;
  bool haveJob = false;
  double jobSeed = -1;       // the job's modelSeeds[0], recorded as job.seed (af3's): the port folds with it unless --seed
  std::vector<OptText> jobUnpaired, jobPaired;
  std::optional<Json> jobDoc;
  if (!args.option("job").empty()) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    {
      const std::string text = readFile(args.option("job"));
      try { jobDoc = parseJson(text); }
      catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
    }
    Job job = jobFromJson(*jobDoc);
    if (job.hasSeed) jobSeed = job.seed;
    for (auto& note : job.notes) out.said.push_back("job: " + note);
    if (job.hasAlignments && args.option("a3m").empty()) {
      jobUnpaired = job.unpaired;
      jobPaired = job.paired;
    }
    request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    checkConstraints(request.constraints, "esmfold2", "ESMFold2");
    for (auto& t : request.templates)
      if (t.second.kind == "upload") throw std::runtime_error("ESMFold2 takes no template; this job has one");
    // (a chain asked to be cyclic folded linear, exit 0: this model reads none, and the rule one line above is to
    //  refuse, not drop. An empty list asks for nothing and folds, as it does on AlphaFold 3 and Chai-1)
    const Json& jobBody = jobDoc->isArray() ? jobDoc->a.at(0) : *jobDoc;
    if (const Json* cyclic = jobBody.get("cyclicChains");
        !Json::absent(cyclic) && (!cyclic->isArray() || !cyclic->a.empty()))
      throw std::runtime_error("ESMFold2 takes no cyclic chain; cyclicChains is supported only by Chai-1 (--model=chai1)");
    declaredBonds = esmfold2DeclaredBonds(request, *jobDoc);
    haveJob = true;
    sequence = request.sequence;
    kinds.clear();
    for (size_t i = 0; i < request.chainKinds.size(); ++i) kinds += (i ? "," : "") + request.chainKinds[i];
    if (!job.userCcd.empty()) components.addUserCcd(job.userCcd);
  }
  // an alignment handed to a model that reads none is refused, not dropped: the job's own or --a3m's
  if (!jobUnpaired.empty() || !args.option("a3m").empty())
    if (const std::string base = esmfold2NoAlignmentCheckpoint(args.option("weights")); !base.empty())
      throw std::runtime_error(base + " folds from the sequence alone (it reads no alignment)");
  FeaturiseOptions o;
  std::map<int, std::map<std::string, std::string>> smilesRenames;
  auto canonicalSmilesLigand = [&](const std::string& smiles, const std::string& code) {
    std::map<std::string, std::string> rename;
    o.ligands.push_back(chem::canonicallyNamed(chem::smilesComponent(smiles, code), &rename));
    smilesRenames[(int)o.ligands.size() - 1] = std::move(rename);
  };
  if (haveJob) {
    for (auto& l : request.ligands) {
      if (l.kind == LigandRef::Code) o.ligands.push_back(components.get(l.code));
      else if (l.kind == LigandRef::Chain) {
        std::vector<Component> parts;
        for (auto& c : l.codes) parts.push_back(components.get(c));
        o.ligands.push_back(ligandChain(parts));
      } else canonicalSmilesLigand(l.smiles, l.code.empty() ? "LIG" : l.code);   // (esm names a SMILES ligand by canonical rank)
    }
    for (auto& m : request.modifications) o.modifications.push_back({m.chain, (int)m.position, components.get(m.code)});
  }
  for (auto& code : splitNonEmpty(args.option("ligands"), ',')) o.ligands.push_back(components.get(code));
  // (each piece trimmed, the way job.h takes a job's: the conformer seed is hashOf the piece as written)
  std::vector<std::string> ligandSmiles = splitNonEmpty(args.option("smiles"), '|');
  for (auto& piece : ligandSmiles) piece = trimWs(piece);
  appendChainIds(out.chainIds, splitNonEmpty(args.option("ligands"), ',').size() + ligandSmiles.size());
  {
    std::vector<std::string> seen;
    for (auto& s : ligandSmiles) {
      size_t at = std::find(seen.begin(), seen.end(), s) - seen.begin();
      if (at == seen.size()) seen.push_back(s);
      canonicalSmilesLigand(s, ligandName(at));   // (esm names a SMILES ligand by canonical rank)
    }
  }
  // (--modify on the wrong parent residue: TPO on a serine folded, exit 0. A job's is refused in modificationProblem,
  //  whose words these are, and its userCCD codes go with it as entityProblem sends them)
  if (!kinds.empty()) o.chainKinds = splitOn(kinds, ',');
  std::vector<std::string> modifyUserCodes;
  for (const auto& entry : components.user) modifyUserCodes.push_back(entry.first);
  // (two --modify entries on one residue: the later replaced the earlier in silence. A job's are refused in entityProblem)
  const size_t modifyFrom = o.modifications.size();
  for (auto& spec : splitNonEmpty(args.option("modify"), ',')) {
    const ChainModification m = modifySpec(spec, sequence);
    for (size_t k = modifyFrom; k < o.modifications.size(); ++k)
      if (o.modifications[k].chain == m.chain && o.modifications[k].position == (int)m.position)
        throw std::runtime_error("--modify=" + spec + ": two modifications on residue " + jsNumber(m.position)
                                 + " of chain " + std::to_string(m.chain));
    const Component component = components.get(m.code);   // (first: an unknown code keeps ccd.h's own message)
    const std::string kind = (size_t)m.chain < o.chainKinds.size() ? o.chainKinds[m.chain] : "protein";
    if (const auto problem = modificationProblem({m.code, m.position}, splitNonEmpty(sequence, ':')[m.chain], modifyUserCodes, kind))
      throw std::runtime_error("--modify=" + spec + ": " + *problem);
    o.modifications.push_back({m.chain, (int)m.position, component});
  }
  if (haveJob) {
    const int polymerCount = (int)splitNonEmpty(sequence, ':').size();
    remapSmilesBondAtoms(request.bonds, polymerCount, smilesRenames);
    remapSmilesBondAtoms(request.coordinationBonds, polymerCount, smilesRenames);
    remapSmilesBondAtoms(declaredBonds, polymerCount, smilesRenames);
    o.bonds = declaredBonds;
    o.coordinationBonds = request.coordinationBonds;   // (resolved, refused like a bond, read by no feature)
  }
  // featuriseForEsmfold2: AF3's featuriser with no terminal atoms, symmetric bonds and an atomised residue bonded in
  o.terminalAtoms = 1;
  o.symmetriseBonds = true;
  o.declaredPolymerBonds = 1;        // (esm's compute_token_bonds adds every declared bond, polymer-polymer too)
  o.keepLigandLeavingAtoms = true;   // (featuriseForEsmfold2: an unbonded glycan keeps its O1)
  o.declaredBondLeavingAtoms = true; // (...and a ligand chain named by a declared bond drops EVERY CCD leaving atom:
  o.bondedLigandLeavingAll = true;   //  esm prepare_input tokenize_ligand_ccd, has_covalent_bond - CAC keeps AS C1 C2)
  o.modifiedTerminalLast = true;     // (a modified residue's leaving atoms kept only as the chain's last)
  o.atomizedBackboneBonds = 3;       // (esm links protein UNK, including plain X, to consecutive neighbours)
  o.esmfold2Conformers = true;      // (every standard residue on biohub's ccd.pkl Computed conformer, raw)
  o.hasUnpairedFrom = false;
  const auto numbering = jobDoc ? readResidueNumbering(*jobDoc, args) : ResidueNumbering{};
  jobDoc.reset();
  o.modelResidueNumbers = numbering.model;
  Batch b = featuriseProtein(sequence, o);
  const int T = b.tokens, dense = b.dense, CLASSES = 33, UNKNOWN = 22;
  const int MOL_PROTEIN = 0, MOL_DNA = 1, MOL_RNA = 2, MOL_NONPOLYMER = 3;
  std::vector<int> molType(T, 0);
  std::vector<char> ligandToken(T, 0), atomised(T, 0);
  for (auto& s : b.ligandSpans) for (int t = s.from; t < s.from + s.count; ++t) ligandToken[t] = 1;
  for (int t = 0; t < T; ++t) {
    if (ligandToken[t]) { molType[t] = MOL_NONPOLYMER; continue; }
    const std::string& kind = b.chainKinds[(int)b.chainOfResidue[b.residueOfToken[t]]];
    molType[t] = kind == "dna" ? MOL_DNA : kind == "rna" ? MOL_RNA : MOL_PROTEIN;
  }
  for (auto& s : b.modifiedSpans) if (!s.oneToken) for (int t = s.from; t < s.from + s.count; ++t) atomised[t] = 1;
  int live = 0;
  for (float m : b.refMask) live += m != 0;
  int atoms = (live + 31) / 32 * 32;
  std::vector<float> refPos((size_t)atoms * 3, 0), refCharge(atoms, 0), mask(atoms, 0);
  std::vector<int> refElement(atoms, 0), refNames((size_t)atoms * 4, 0), refSpaceUid(atoms, 0), atomToToken(atoms, 0), denseSlot(atoms, -1);
  {
    int at = 0;
    for (int t = 0; t < T; ++t)
      for (int slot = 0; slot < dense; ++slot) {
        int from = t * dense + slot;
        if (b.refMask[from] == 0) continue;
        // (an unknown nucleotide's backbone at the origin: esm has no idealised positions for it - featurise.js)
        const bool unknownNucleotide = b.aatype[t] == 30 && !atomised[t] && molType[t] != MOL_PROTEIN && molType[t] != MOL_NONPOLYMER;
        for (int x = 0; x < 3; ++x) refPos[at * 3 + x] = unknownNucleotide ? 0.f : b.refPos[from * 3 + x];
        refCharge[at] = b.refCharge[from]; refElement[at] = b.refElement[from];
        for (int i = 0; i < 4; ++i) refNames[at * 4 + i] = b.refAtomNameChars[from * 4 + i];
        refSpaceUid[at] = b.refSpaceUid[from]; atomToToken[at] = t; denseSlot[at] = from; mask[at] = 1;
        ++at;
      }
  }
  // AF3_TO_ESMFOLD2_AATYPE and AATYPE_TO_ESM_ID
  auto esmfold2Aatype = [&](int af3) {
    if (af3 >= 0 && af3 <= 19) return af3 + 2;
    if (af3 >= 22 && af3 <= 25) return af3 + 1;
    if (af3 >= 26 && af3 <= 29) return af3 + 2;
    return UNKNOWN;
  };
  static const int ESM_ID[22] = {0, 0, 5, 10, 17, 13, 23, 16, 9, 6, 21, 12, 4, 15, 20, 18, 14, 8, 11, 22, 19, 7};   // aatype 2..21
  std::vector<float> aatype((size_t)T * CLASSES, 0);
  std::vector<int> residueType(T), inputIds(T);
  for (int t = 0; t < T; ++t) {
    // (AF3's unknown nucleotide, 30: ESMFold2's RNA unknown 27 or DNA unknown 32, by the chain's kind - featurise.js)
    int code = molType[t] == MOL_NONPOLYMER || atomised[t] ? UNKNOWN
             : b.aatype[t] == 30 && molType[t] == MOL_RNA ? 27 : b.aatype[t] == 30 && molType[t] == MOL_DNA ? 32
             : esmfold2Aatype(b.aatype[t]);
    residueType[t] = code;
    aatype[(size_t)t * CLASSES + code] = 1;
    // Upstream biohub/esm (prepare_input.py:_compute_esm_input_id), Synthyra/FastPLMs
    // (esmfold2_prepare_input.py), and colabfold-jax all omit UNK from PROTEIN_3TO1 and map
    // UNK ('X') to token 24 (ESM-C's 'X' / DNA_RNA_LIGAND_INPUT_ID), not 3 (<unk>).
    int id = code >= 2 && code <= 21 ? ESM_ID[code] : 24;
    inputIds[t] = molType[t] == MOL_PROTEIN && !atomised[t] ? id : 24;
  }
  auto zeroBase = [](const std::vector<int>& v) { std::vector<int> o(v.size()); for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] - 1; return o; };
  std::vector<int> residueIndex = zeroBase(numberedResidues(b, numbering.model)), tokenIndex = zeroBase(b.tokenIndex), asymId = zeroBase(b.asymId),
                   entityId = zeroBase(b.entityId), symId = zeroBase(b.symId);
  Entries& E = out.entries;
  E.i("residue_index", residueIndex); E.i("token_index", tokenIndex); E.i("asym_id", asymId);
  E.i("entity_id", entityId); E.i("sym_id", symId); E.i("mol_type", molType);
  E.i("res_type", residueType); E.i("input_ids", inputIds);
  // the contact rule (contacts.js): per pair, how many distogram bins lie under its threshold
  {
    int bins = 128;
    std::string bundle = args.option("weights");   // (--fold-bundle=, its old name: weights_dir.h)
    // The native port also validates meta/contactBinsFor against the loaded distogram width.
    if (!bundle.empty() && !isFloat32Export(bundle)) bins = esmfold2BlobBins(bundle);
    if (bins != 128 && bins != 64) throw std::runtime_error("a " + std::to_string(bins) + "-bin distogram: only 128 (2-52) and 64 (AF3's) are known");
    auto klass = [&](int t) {
      if (molType[t] == MOL_NONPOLYMER) return 1;
      if (molType[t] != MOL_PROTEIN) return 0;
      int at = residueType[t] - 2;
      return at >= 0 && at < 20 ? 2 + at : 22;
    };
    static const int LIGAND_PROTEIN[20] = {5, 8, 7, 7, 6, 7, 7, 5, 8, 6, 7, 7, 8, 8, 6, 6, 6, 7, 8, 6};
    auto angstroms = [&](int a, int c) -> double {
      auto kindOf = [](int k) { return k == 0 ? std::string("nucleic") : k == 1 ? std::string("ligand") : std::string("protein"); };
      std::string ka = kindOf(a), kb = kindOf(c);
      if (ka == "ligand" && kb == "protein" && c >= 2 && c < 22) return LIGAND_PROTEIN[c - 2];
      if (kb == "ligand" && ka == "protein" && a >= 2 && a < 22) return LIGAND_PROTEIN[a - 2];
      std::string key = ka < kb ? ka + "-" + kb : kb + "-" + ka;
      static const std::map<std::string, double> BY = {{"protein-protein", 8}, {"nucleic-protein", 10}, {"ligand-protein", 7},
                                                       {"nucleic-nucleic", 9}, {"ligand-nucleic", 7}, {"ligand-ligand", 5}};
      auto it = BY.find(key);
      return it == BY.end() ? 8 : it->second;
    };
    auto under = [&](double threshold) {
      int count = 0;
      if (bins == 128) {
        double width = (52.0 - 2.0) / 128;
        for (int bin = 0; bin < 128; ++bin) if (2 + (bin + 0.5) * width < threshold) ++count;
      } else {
        std::vector<double> breaks;
        for (int k = 0; k < 63; ++k) breaks.push_back(2.3125 + (k * (21.6875 - 2.3125)) / 62);
        double spacing = breaks[62] - breaks[61];
        auto top = [&](int bin) { return bin < 63 ? breaks[bin] : breaks[62] + spacing; };
        while (count <= 63 && top(count) <= threshold + 1e-3) ++count;
      }
      return count;
    };
    std::vector<int> classes(T);
    for (int t = 0; t < T; ++t) classes[t] = klass(t);
    int table[23][23];
    for (int a = 0; a < 23; ++a)
      for (int c = 0; c < 23; ++c) table[a][c] = under(angstroms(a, c));
    std::vector<int> counts((size_t)T * T);
    for (int i = 0; i < T; ++i) {
      const int* rowTable = table[classes[i]];
      int* dst = counts.data() + (size_t)i * T;
      for (int j = 0; j < T; ++j) dst[j] = rowTable[classes[j]];
    }
    E.i("contact_bins", std::move(counts));
    E.m("meta/contactBinsFor", bins);
  }
  // esm compute_representative_atoms: a missing base atom falls back to C1', then the first valid atom.
  {
    auto named = [&](int atom, const std::string& want) {
      for (int i = 0; i < 4; ++i) {
        int wanted = i < (int)want.size() ? (unsigned char)want[i] - 32 : 0;
        if (refNames[atom * 4 + i] != wanted) return false;
      }
      return true;
    };
    std::vector<int> preferred(T, -1), alternate(T, -1), first(T, -1), rep(T);
    for (int atom = 0; atom < atoms; ++atom) {
      if (mask[atom] == 0) continue;
      int t = atomToToken[atom];
      if (first[t] < 0) first[t] = atom;
      if (molType[t] == MOL_PROTEIN) {
        if (named(atom, "CB")) preferred[t] = atom;
        if (named(atom, "CA")) alternate[t] = atom;
      } else if (molType[t] == MOL_DNA || molType[t] == MOL_RNA) {
        if (named(atom, "C1'")) alternate[t] = atom;
        const int rt = residueType[t];
        if (rt == 27 || rt == 32) continue;  // N and DN use C1' directly
        const bool purine = rt == 23 || rt == 24 || rt == 28 || rt == 29;
        if (named(atom, purine ? "C4" : "C2")) preferred[t] = atom;
      }
    }
    for (int t = 0; t < T; ++t) {
      const int pick = preferred[t] >= 0 ? preferred[t] : alternate[t];
      rep[t] = pick >= 0 ? pick : std::max(0, first[t]);
    }
    E.i("distogram_atom_idx", rep);
  }
  // the alignment, as biohub's esm builds it
  {
    const int GAP = 1, UNK = 22;
    static const std::string LETTERS = "ARNDCQEGHILKMFPSTWYV";
    // Single-byte dispatch LUT: 0 = skip (NUL or isspace), 1 = insertion ('.' or 'a'..'z'), >=2 = residue code (1..22 encoded as +2 -> 3..24)
    static const std::array<uint8_t, 256> AA_CODE = [] {
      std::array<uint8_t, 256> t;
      t.fill((uint8_t)UNK);
      t[(unsigned char)'-'] = (uint8_t)GAP;
      for (size_t i = 0; i < LETTERS.size(); ++i) t[(unsigned char)LETTERS[i]] = (uint8_t)(i + 2);
      return t;
    }();
    static const std::array<uint8_t, 256> A3M_DISPATCH = [] {
      std::array<uint8_t, 256> t;
      t.fill((uint8_t)(UNK + 2));
      t[0] = 0;
      for (int c = 1; c < 256; ++c) {
        if (std::isspace(c)) t[c] = 0;
        else if (c == '.' || (c >= 'a' && c <= 'z')) t[c] = 1;
        else t[c] = (uint8_t)(AA_CODE[(unsigned char)std::toupper(c)] + 2);
      }
      return t;
    }();
    struct Msa {
      std::vector<uint8_t> codes;
      std::vector<int> dels;
      std::vector<size_t> offsets;   // row r spans [offsets[r], offsets[r + 1])
      size_t numRows() const { return offsets.empty() ? 0 : offsets.size() - 1; }
      size_t rowSize(size_t r) const { return offsets[r + 1] - offsets[r]; }
    };
    auto parse = [&](const std::string& text) {
      Msa m;
      const char* const data = text.data();
      const size_t n = text.size();
      m.codes.reserve(n);
      m.dels.reserve(n);
      bool started = false;
      int ins = 0;
      for (size_t pos = 0; pos <= n;) {
        const void* nl = pos < n ? std::memchr(data + pos, '\n', n - pos) : nullptr;
        const size_t end = nl ? (size_t)((const char*)nl - data) : n;
        const size_t nextPos = nl ? end + 1 : n + 1;
        if (pos < end && data[pos] == '>') {
          if (started) m.offsets.push_back(m.codes.size());
          else m.offsets.push_back(0);
          started = true;
          ins = 0;
        } else if (started) {
          for (size_t i = pos; i < end; ++i) {
            const uint8_t cls = A3M_DISPATCH[(unsigned char)data[i]];
            if (cls == 0) continue;
            if (cls == 1) { ++ins; continue; }
            m.codes.push_back((uint8_t)(cls - 2));
            m.dels.push_back(ins);
            ins = 0;
          }
        }
        pos = nextPos;
      }
      if (started) m.offsets.push_back(m.codes.size());
      return m;
    };
    // A ligand-only job has no alignment chains; splitting "" invents an empty protein MSA.
    // (splitNonEmpty, as featuriseProtein splits it: an empty piece - A::B, :A - is no chain, and counted as one here it
    // handed each later chain the alignment of the one before)
    std::vector<std::string> chainSeqs = sequence.empty() ? std::vector<std::string>{} : splitNonEmpty(sequence, ':');
    std::vector<std::string> chainKinds = kinds.empty() ? std::vector<std::string>(chainSeqs.size(), "protein") : splitOn(kinds, ',');
    std::vector<std::string> a3ms = splitOn(args.option("a3m"), ',');
    std::vector<std::pair<int, int>> firstToken;      // asym -> its first token, in token order
    for (int t = 0; t < T; ++t)
      if (std::find_if(firstToken.begin(), firstToken.end(), [&](auto& p) { return p.first == asymId[t]; }) == firstToken.end())
        firstToken.push_back({asymId[t], t});
    std::vector<Msa> uniqueMsas;
    std::vector<size_t> validatedLen;
    std::map<int, size_t> chainMsaIdx;
    {
      // Scoped to the parse loop so ownedA3mTexts is released before allocating rows/dels.
      struct ParseCacheEntry {
        uint64_t hash = 0;
        uint8_t kind = 0;  // 1 = --a3m file text, 2 = job (paired, unpaired)
        std::string_view pView;
        std::string_view uView;
        size_t msaIdx = 0;
      };
      std::deque<std::string> ownedA3mTexts;
      std::vector<ParseCacheEntry> parseCache;
      auto hashViewFast = [](std::string_view sv) noexcept -> uint64_t {
        const size_t n = sv.size();
        if (n <= 192) return detail::hashBytes(sv.data(), n);
        const uint64_t h0 = detail::hashBytes(sv.data(), 64);
        const uint64_t h1 = detail::hashBytes(sv.data() + (n >> 1) - 32, 64);
        const uint64_t h2 = detail::hashBytes(sv.data() + n - 64, 64);
        return detail::mix64(h0 ^ detail::mix64(h1 ^ detail::mix64(h2 ^ (uint64_t)n)));
      };
#ifndef LF_ESMFOLD2_MSA_DEDUP
#define LF_ESMFOLD2_MSA_DEDUP 1
#endif
      auto findCache = [&](uint8_t kind, std::string_view pv, std::string_view uv, uint64_t& outHash) -> size_t {
        outHash = detail::mix64(hashViewFast(pv) ^
                                detail::mix64(hashViewFast(uv) ^
                                              ((uint64_t)kind * 0x9e3779b97f4a7c15ULL)));
#if LF_ESMFOLD2_MSA_DEDUP
        auto viewEqual = [](std::string_view a, std::string_view b) noexcept -> bool {
          return a.size() == b.size() &&
                 (a.data() == b.data() || a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
        };
        for (const auto& e : parseCache) {
          if (e.hash == outHash && e.kind == kind &&
              viewEqual(e.pView, pv) && viewEqual(e.uView, uv)) return e.msaIdx;
        }
#endif
        return SIZE_MAX;
      };
      size_t proteinAt = 0;
      for (size_t c = 0; c < chainSeqs.size(); ++c) {
        const bool hasJobPaired = c < jobPaired.size() && jobPaired[c].present && !jobPaired[c].text.empty();
        const bool hasJobUnpaired = c < jobUnpaired.size() && jobUnpaired[c].present && !jobUnpaired[c].text.empty();
        if (c < chainKinds.size() && chainKinds[c] != "protein") {
          if (hasJobPaired || hasJobUnpaired)
            throw std::runtime_error("ESMFold2 has no encoder for supplied " + upper(chainKinds[c]) + " MSA");
          continue;
        }
        std::string path = proteinAt < a3ms.size() ? a3ms[proteinAt] : "";
        ++proteinAt;
        size_t twin = c;
        for (size_t i = 0; i < c; ++i)
          if ((i >= chainKinds.size() || chainKinds[i] == "protein") && chainSeqs[i] == chainSeqs[c]) { twin = i; break; }
        const int twinAsym = twin < c && twin < firstToken.size() ? firstToken[twin].first : -1;
        size_t msaIdx = SIZE_MAX;
        if (!path.empty()) {
          std::string fileText = readFile(path);
          uint64_t h = 0;
          msaIdx = findCache(1, {}, fileText, h);
          if (msaIdx == SIZE_MAX) {
            Msa parsed = parse(fileText);
            ownedA3mTexts.push_back(std::move(fileText));
            msaIdx = uniqueMsas.size();
            uniqueMsas.push_back(std::move(parsed));
            validatedLen.push_back(SIZE_MAX);
            parseCache.push_back({h, 1, {}, ownedA3mTexts.back(), msaIdx});
          }
        } else if (hasJobPaired || hasJobUnpaired) {
          const std::string_view pv = hasJobPaired ? std::string_view(jobPaired[c].text) : std::string_view{};
          const std::string_view uv = hasJobUnpaired ? std::string_view(jobUnpaired[c].text) : std::string_view{};
          uint64_t h = 0;
          msaIdx = findCache(2, pv, uv, h);
          if (msaIdx == SIZE_MAX) {
            Msa m;
            if (hasJobPaired) m = parse(jobPaired[c].text);
            if (hasJobUnpaired) {
              Msa u = parse(jobUnpaired[c].text);
              if (m.numRows() == 0) m = std::move(u);
              else if (u.numRows() > 0) {
                const bool sameFirst = u.rowSize(0) == m.rowSize(0) &&
                    (m.rowSize(0) == 0 || std::memcmp(u.codes.data(), m.codes.data(), m.rowSize(0)) == 0);
                const size_t startRow = sameFirst ? 1 : 0;
                const size_t baseOff = m.codes.size();
                const size_t srcStart = u.offsets[startRow];
                m.codes.insert(m.codes.end(), u.codes.begin() + (std::ptrdiff_t)srcStart, u.codes.end());
                m.dels.insert(m.dels.end(), u.dels.begin() + (std::ptrdiff_t)srcStart, u.dels.end());
                for (size_t r = startRow + 1; r < u.offsets.size(); ++r)
                  m.offsets.push_back(baseOff + (u.offsets[r] - srcStart));
              }
            }
            msaIdx = uniqueMsas.size();
            uniqueMsas.push_back(std::move(m));
            validatedLen.push_back(SIZE_MAX);
            parseCache.push_back({h, 2, pv, uv, msaIdx});
          }
        } else if (!args.option("a3m").empty() && proteinAt > a3ms.size() && twinAsym >= 0 && chainMsaIdx.count(twinAsym)) {
          msaIdx = chainMsaIdx[twinAsym];   // (esm gives every copy its entry's, zero-copy)
        } else {
          Msa m;
          m.offsets = {0, chainSeqs[c].size()};
          m.codes.reserve(chainSeqs[c].size());
          for (char ch : chainSeqs[c]) m.codes.push_back(AA_CODE[(unsigned char)ch]);
          m.dels.assign(chainSeqs[c].size(), 0);
          msaIdx = uniqueMsas.size();
          uniqueMsas.push_back(std::move(m));
          validatedLen.push_back(SIZE_MAX);
        }
        const Msa& m = uniqueMsas[msaIdx];
        std::vector<uint8_t> query;
        query.reserve(chainSeqs[c].size());
        for (char ch : chainSeqs[c]) query.push_back(AA_CODE[(unsigned char)ch]);
        if (m.numRows() == 0 || m.rowSize(0) != query.size() ||
            (!query.empty() && std::memcmp(m.codes.data(), query.data(), query.size()) != 0))
          throw std::runtime_error("ESMFold2 MSA query is not its sequence (expected an ungapped query)");
        if (validatedLen[msaIdx] != query.size()) {
          for (size_t r = 0; r < m.numRows(); ++r)
            if (m.rowSize(r) != query.size()) throw std::runtime_error("ESMFold2 MSA row has wrong aligned length");
          validatedLen[msaIdx] = query.size();
        }
        if (c < firstToken.size()) chainMsaIdx[firstToken[c].first] = msaIdx;
      }
    }
    size_t deepest = 1;
    for (auto& [k, idx] : chainMsaIdx) deepest = std::max(deepest, uniqueMsas[idx].numRows());
    // (16384 rows, or --max-msa where the page overrides it: ef2/export_input.mjs)
    int maxMsa = 16384;
    if (!args.option("max-msa").empty()) {
      double asked = jsNumberOf(args.option("max-msa"));
      if (!std::isfinite(asked) || !(asked >= 1) || asked > INT32_MAX || asked != std::floor(asked))
        throw std::runtime_error("ESMFold2 Max MSA " + args.option("max-msa") + ": want a whole number of rows");
      maxMsa = (int)asked;
    }
    int depth = (int)std::min<size_t>((size_t)maxMsa, deepest);
    std::map<int, int> firstOfAsym;
    for (const auto& p : firstToken) firstOfAsym[p.first] = p.second;
    struct TokenMsa { size_t msaIdx = SIZE_MAX; int col = -1; int width = 0; int nRows = 0; };
    std::vector<TokenMsa> tokMsa(T);
    std::vector<uint8_t> msaUsed(uniqueMsas.size(), 0);
    for (int t = 0; t < T; ++t) {
      auto it = chainMsaIdx.find(asymId[t]);
      if (it == chainMsaIdx.end()) continue;
      const size_t idx = it->second;
      const Msa& m = uniqueMsas[idx];
      const int width = (int)m.rowSize(0);
      const int firstOf = firstOfAsym[asymId[t]];
      // (by sequence position, not residue_index, which a modelResidueNumbering may space out)
      const int col = std::min(b.residueOfToken[t] - b.residueOfToken[firstOf], width - 1);
      const int nRows = std::min(depth, (int)m.numRows());
      tokMsa[t] = {idx, col, width, nRows};
      if (col >= 0 && col < width) msaUsed[idx] = 1;
    }
    // Precompute bit-exact deletionMean increment for integer deletions 0..255
    std::array<double, 256> delTerm;
    for (int k = 0; k < 256; ++k) delTerm[k] = (M_PI / 2) * jsmath::atan((double)k / 3) / depth;

    // Compute profCounts and deletionMean ONCE per unique Msa in L1-resident column tiles (64 cols = 8.4 KB),
    // strictly preserving ascending r = 0 .. nRows - 1 FP accumulation order per column (0-ULP bit-exact).
    std::vector<std::vector<uint32_t>> uProf(uniqueMsas.size());
    std::vector<std::vector<float>> uDelMean(uniqueMsas.size());
    for (size_t u = 0; u < uniqueMsas.size(); ++u) {
      if (!msaUsed[u]) continue;
      const Msa& m = uniqueMsas[u];
      const int W = (int)m.rowSize(0);
      const int nRows = std::min(depth, (int)m.numRows());
      uProf[u].assign((size_t)W * 33, 0u);
      uDelMean[u].assign((size_t)W, 0.0f);
      if (nRows < depth) {
        const uint32_t gapPad = (uint32_t)(depth - nRows);
        for (int col = 0; col < W; ++col) uProf[u][(size_t)col * 33 + GAP] = gapPad;
      }
      uint32_t* pc = uProf[u].data();
      float* dm = uDelMean[u].data();
      const uint8_t* codes = m.codes.data();
      const int* mdels = m.dels.data();
      constexpr int TILE = 64;
      const size_t nTiles = ((size_t)W + TILE - 1) / TILE;
      auto runTiles = [&](size_t tLo, size_t tHi, size_t) {
        for (size_t ti = tLo; ti < tHi; ++ti) {
          const int c0 = (int)(ti * TILE);
          const int c1 = std::min(W, c0 + TILE);
          for (int r = 0; r < nRows; ++r) {
            const size_t rowBase = (size_t)r * (size_t)W;
            const uint8_t* rCodes = codes + rowBase;
            const int* rDels = mdels + rowBase;
            for (int col = c0; col < c1; ++col) {
              ++pc[(size_t)col * 33 + rCodes[col]];
              const int d = rDels[col];
              if (d != 0) {
                const double term = (d > 0 && d < 256) ? delTerm[d] : (M_PI / 2) * jsmath::atan((double)(float)d / 3) / depth;
                dm[col] = (float)((double)dm[col] + term);
              }
            }
          }
        }
      };
      if (nTiles >= 2 && (size_t)nRows * (size_t)W >= (size_t)256 * 1024)
        detail::parallelFor(nTiles, 1, runTiles);
      else
        runTiles(0, nTiles, 0);
    }

    std::vector<float> stepVal((size_t)depth + 1, 0.0f);
    for (int k = 1; k <= depth; ++k) stepVal[k] = (float)((double)stepVal[k - 1] + 1.0 / depth);
    std::vector<float> profile((size_t)T * 33, 0.0f);
    std::vector<float> deletionMean(T, 0.0f);
    struct ScatterSpan { int tStart, len; const Msa* msa; int colStart, width, nRows; };
    std::vector<ScatterSpan> spans;
    std::vector<int> nonProtTokens;
    std::vector<int> oobTokens;
    for (int t = 0; t < T; ++t) {
      const TokenMsa& tm = tokMsa[t];
      float* pDst = profile.data() + (size_t)t * 33;
      if (tm.msaIdx == SIZE_MAX) {
        nonProtTokens.push_back(t);
        uint32_t resCnt = 1u;
        if (depth > 1 && residueType[t] == GAP) {
          resCnt += (uint32_t)(depth - 1);
        } else if (depth > 1) {
          pDst[GAP] = stepVal[(size_t)(depth - 1)];
        }
        pDst[residueType[t]] = stepVal[resCnt];
        continue;
      }
      if (tm.col >= 0 && tm.col < tm.width) {
        const uint32_t* pc = uProf[tm.msaIdx].data() + (size_t)tm.col * 33;
        for (int k = 0; k < 33; ++k) pDst[k] = stepVal[pc[k]];
        deletionMean[t] = uDelMean[tm.msaIdx][(size_t)tm.col];
        const Msa* mp = &uniqueMsas[tm.msaIdx];
        if (!spans.empty() && spans.back().tStart + spans.back().len == t &&
            spans.back().msa == mp && spans.back().colStart + spans.back().len == tm.col &&
            spans.back().nRows == tm.nRows) {
          ++spans.back().len;
        } else {
          spans.push_back({t, 1, mp, tm.col, tm.width, tm.nRows});
        }
      } else {
        oobTokens.push_back(t);
        if (tm.nRows > 0) {
          pDst[0] = stepVal[(size_t)tm.nRows];
          deletionMean[t] = NAN;
        }
        if (tm.nRows < depth) pDst[GAP] = stepVal[(size_t)(depth - tm.nRows)];
      }
    }

    const size_t totalCells = (size_t)depth * (size_t)T;
    std::vector<int> rows;
    std::vector<float> dels;
    if (totalCells >= (size_t)262144) {
      detail::parallelFor(2, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) rows.assign(totalCells, GAP);
          else dels.assign(totalCells, 0.0f);
        }
      });
    } else {
      rows.assign(totalCells, GAP);
      dels.assign(totalCells, 0.0f);
    }
    if (depth > 0) {
      for (int t : nonProtTokens) rows[t] = residueType[t];
    }
    auto scatterRows = [&](size_t rLo, size_t rHi, size_t) {
      for (size_t ru = rLo; ru < rHi; ++ru) {
        const int r = (int)ru;
        int* rowDst = rows.data() + ru * (size_t)T;
        float* delDst = dels.data() + ru * (size_t)T;
        for (const auto& sp : spans) {
          if (r >= sp.nRows) continue;
          const size_t srcOff = ru * (size_t)sp.width + (size_t)sp.colStart;
          const uint8_t* srcC = sp.msa->codes.data() + srcOff;
          const int* srcD = sp.msa->dels.data() + srcOff;
          int* dstC = rowDst + sp.tStart;
          float* dstD = delDst + sp.tStart;
          const int len = sp.len;
          for (int k = 0; k < len; ++k) {
            dstC[k] = (int)srcC[k];
            dstD[k] = (float)srcD[k];
          }
        }
        for (int t : oobTokens) {
          if (r < tokMsa[t].nRows) {
            rowDst[t] = 0;
            delDst[t] = NAN;
          }
        }
      }
    };
    if (totalCells >= (size_t)512 * 1024 && depth >= 64)
      detail::parallelFor((size_t)depth, 64, scatterRows);
    else
      scatterRows(0, (size_t)depth, 0);
    E.i("msa/rows", std::move(rows)); E.t("msa/deletion", std::move(dels));
    E.m("meta/msa_depth", depth);
    E.t("profile", std::move(profile)); E.t("deletion_mean", std::move(deletionMean));
  }
  E.t("aatype", std::move(aatype));
  E.t("token_bonds", b.hasBonds ? std::move(b.bondMatrix) : std::vector<float>((size_t)T * T, 0.0f));
  E.t("ref_pos", std::move(refPos)); E.t("ref_charge", std::move(refCharge)); E.t("atom_mask", std::move(mask));
  E.i("ref_element", std::move(refElement)); E.i("ref_atom_name_chars", std::move(refNames));
  E.i("ref_space_uid", std::move(refSpaceUid)); E.i("atom_to_token", std::move(atomToToken));
  // languageModelInput: one row a protein residue, each chain [BOS, residues, EOS] in chain order
  {
    struct Row { int id, chain; };
    std::vector<Row> rows;
    std::map<std::pair<int, int>, int> rowOfKey;
    std::vector<int> tokenToRow(T, -1);
    for (int t = 0; t < T; ++t) {
      if (molType[t] != MOL_PROTEIN) continue;
      auto key = std::make_pair(asymId[t], b.residueIndex[t]);
      auto it = rowOfKey.find(key);
      int row;
      if (it == rowOfKey.end()) { row = (int)rows.size(); rowOfKey[key] = row; rows.push_back({inputIds[t], asymId[t]}); }
      else row = it->second;
      tokenToRow[t] = row;
    }
    std::vector<int> ids, sequenceId;
    if (!rows.empty()) {
      std::set<int> chains;
      for (auto& r : rows) chains.insert(r.chain);
      std::vector<int> positionOfRow(rows.size(), 0);
      int index = 0;
      for (int chain : chains) {
        ids.push_back(0); sequenceId.push_back(index);
        const int first = (int)ids.size();
        std::vector<int> retained;
        for (size_t r = 0; r < rows.size(); ++r) if (rows[r].chain == chain) retained.push_back((int)r);
        const auto* context = appendEsmContext(ids, request, chain, retained.size(), false);
        for (size_t i = 0; i < retained.size(); ++i) {
          const int r = retained[i];
          positionOfRow[r] = first + (context ? context->indices[i] : (int)i);
          if (context) ids[positionOfRow[r]] = rows[r].id;
          else ids.push_back(rows[r].id);
        }
        ids.push_back(2);
        sequenceId.resize(ids.size(), index);
        ++index;
      }
      for (int t = 0; t < T; ++t) if (tokenToRow[t] >= 0) tokenToRow[t] = positionOfRow[tokenToRow[t]];
    }
    E.i("lm/ids", ids); E.i("lm/sequence_id", sequenceId); E.i("lm/token_to_row", tokenToRow);
    if (jobSeed >= 0) E.m("job.seed", jobSeed);
    E.m("meta/tokens", T); E.m("meta/atoms", atoms); E.m("meta/lm_rows", (double)ids.size()); E.m("meta/classes", CLASSES);
    out.said.push_back(std::to_string(T) + " tokens, " + std::to_string(atoms) + " atoms (" + std::to_string(live) + " live), "
                       + std::to_string(ids.size()) + " tower rows -> " + args.positional);
  }
  // pdb.template: each atom's index as its coordinates (x = index / 1000, y = index % 1000)
  {
    std::vector<float> positions((size_t)T * dense * 3, 0.0f);
    for (int atom = 0; atom < atoms; ++atom) {
      int slot = denseSlot[atom];
      if (slot < 0) continue;
      positions[(size_t)slot * 3] = (float)(atom / 1000);
      positions[(size_t)slot * 3 + 1] = (float)(atom % 1000);
    }
    applyOutputResidueNumbering(b, request, numbering.output);
    out.pdb = pdbText(b, positions, haveJob ? &request.bonds : nullptr, &out.chainIds);   // (export_input.mjs passes the job's bonds)
  }
  for (auto& sp : b.ligandSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  for (auto& sp : b.modifiedSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  return out;
}

}  // namespace lf
