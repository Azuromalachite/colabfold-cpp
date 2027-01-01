// ef2/export_input.mjs, natively: ESMFold2's input for the CUDA port - the page's own features
// (shared/esmfold2/featurise.js featuriseForEsmfold2 over AF3's featuriser with ESMFold2's conventions, its
// language-model input, representative-atoms.js, contacts.js' bin counts), the alignment block as biohub's esm builds
// it, and pdb.template - the page's PDB records with each atom's index where its coordinates go.
//
//   ef2-featurise <out dir> (--job=<AF3 job.json> | --sequence=<A:B> [--kinds= --ligands= --smiles= --modify=])
//                      [--a3m=<one a protein chain>] [--weights=<dir>] [--max-msa=16384]
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cyclic.h"
#include "af3_export.h"
#include "checkpoint.h"
#include "weights_dir.h"
#include "jsmath.h"
#include "pdb.h"

namespace lf {

struct Esmfold2Export { Entries entries; std::string pdb, components; std::vector<std::string> said;
                        std::vector<std::string> chainIds; };   // (chain_ids.txt: af3_export.h's)

namespace ef2_detail {
inline int checkedModPosition(double position) {
  if (!std::isfinite(position) || std::floor(position) != position ||
      position < 1.0 || position > (double)INT32_MAX)
    throw std::runtime_error("ESMFold2 modification position must be an integer in [1, 2147483647]");
  return (int)position;
}
}  // namespace ef2_detail

// Structural topology includes implicit polymer links. Only known single C-N
// or O3'-P links between adjacent standard residues are implicit; public JSON bonds are
// added covalent restraints. JSON endpoints always use sequence positions.
inline std::vector<DeclaredBond> esmfold2DeclaredBonds(const Expanded& request, const Json& raw) {
  if (raw.isArray() && raw.a.empty()) throw std::runtime_error("ESMFold2 job JSON array is empty");
  const Json& job = raw.isArray() ? raw.a[0] : raw;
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
  covalent.reserve(pairCount);
  for (size_t i = 0; i < pairCount; ++i)
    if (Json::absent(types) || jsString(&types->a[i]) != "metalc") covalent.push_back(i);
  const size_t count = covalent.size();
  if (count > request.bonds.size()) throw std::runtime_error("Topology bond metadata exceeds the expanded bond graph");
  // jobFromJson already validates typed-bond metadata.
  std::unordered_set<uint64_t> modSet;
  if (isTopology && !request.modifications.empty()) {
    modSet.reserve(request.modifications.size() * 2 + 1);
    for (const auto& m : request.modifications) {
      const int pos = ef2_detail::checkedModPosition(m.position);
      modSet.insert(((uint64_t)(uint32_t)m.chain << 32) | (uint32_t)pos);
    }
  }
  auto letter = [&](const BondEnd& e) {
    return e.asym >= 0 && (size_t)e.asym < request.chains.size() && e.residue >= 1 &&
           (size_t)e.residue <= request.chains[(size_t)e.asym].size() ? request.chains[(size_t)e.asym][(size_t)(e.residue - 1)] : '\0';
  };
  auto modified = [&](const BondEnd& e) {
    return !modSet.empty() && modSet.count(((uint64_t)(uint32_t)e.asym << 32) | (uint32_t)e.residue) != 0;
  };
  std::vector<DeclaredBond> retained;
  retained.reserve(request.bonds.size());
  for (size_t i = 0; i < request.bonds.size(); ++i) {
    const auto& bond = request.bonds[i];
    if (i < count) {
      const std::string kind = Json::absent(types) ? "covale" : jsString(&types->a[covalent[i]]);
      std::string order = Json::absent(orders) ? std::string() : jsString(&orders->a[covalent[i]]);
      for (auto& c : order) c = (char)std::tolower((unsigned char)c);
      const bool single = order == "sing" && kind == "covale";
      const auto &a = bond.from, &b = bond.to;
      if (isTopology && single && a.asym == b.asym && letter(a) && letter(b) && a.hasAtom && b.hasAtom) {
        if (a.asym < 0 || (size_t)a.asym >= request.chainKinds.size())
          throw std::runtime_error("Topology bond chain index " + std::to_string(a.asym) +
                                   " exceeds request.chainKinds");
        if (implicitBackboneLink(request.chainKinds[(size_t)a.asym], letter(a), letter(b), modified(a), modified(b),
                                 a.residue, a.atom, b.residue, b.atom)) continue;
      }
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

namespace ef2_detail {

using ContactTable23 = std::array<std::array<int, 23>, 23>;

inline ContactTable23 buildContactTable(int bins) {
  static const int LIGAND_PROTEIN[20] = {5, 8, 7, 7, 6, 7, 7, 5, 8, 6, 7, 7, 8, 8, 6, 6, 6, 7, 8, 6};
  auto angstroms = [&](int a, int c) -> double {
    auto kindOf = [](int k) { return k == 0 ? 0 : k == 1 ? 1 : 2; };  // 0=nucleic, 1=ligand, 2=protein
    const int ka = kindOf(a), kb = kindOf(c);
    if (ka == 1 && kb == 2 && c >= 2 && c < 22) return LIGAND_PROTEIN[c - 2];
    if (kb == 1 && ka == 2 && a >= 2 && a < 22) return LIGAND_PROTEIN[a - 2];
    const int lo = std::min(ka, kb), hi = std::max(ka, kb);
    if (lo == 2 && hi == 2) return 8.0;   // protein-protein
    if (lo == 0 && hi == 2) return 10.0;  // nucleic-protein
    if (lo == 1 && hi == 2) return 7.0;   // ligand-protein
    if (lo == 0 && hi == 0) return 9.0;   // nucleic-nucleic
    if (lo == 0 && hi == 1) return 7.0;   // ligand-nucleic
    return 5.0;                           // ligand-ligand
  };
  std::array<double, 63> breaks{};
  double spacing = 0.0;
  if (bins != 128) {
    for (int k = 0; k < 63; ++k) breaks[k] = 2.3125 + (k * (21.6875 - 2.3125)) / 62;
    spacing = breaks[62] - breaks[61];
  }
  auto under = [&](double threshold) {
    int count = 0;
    if (bins == 128) {
      const double width = (52.0 - 2.0) / 128;
      for (int bin = 0; bin < 128; ++bin) if (2 + (bin + 0.5) * width < threshold) ++count;
    } else {
      auto top = [&](int bin) { return bin < 63 ? breaks[bin] : breaks[62] + spacing; };
      while (count <= 63 && top(count) <= threshold + 1e-3) ++count;
    }
    return count;
  };
  ContactTable23 table{};
  for (int a = 0; a < 23; ++a)
    for (int c = 0; c < 23; ++c) table[a][c] = under(angstroms(a, c));
  return table;
}

inline const ContactTable23& contactTableFor(int bins) {
  static const ContactTable23 t128 = buildContactTable(128);
  static const ContactTable23 t64 = buildContactTable(64);
  return bins == 128 ? t128 : t64;
}

#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline void widenU8ToI32Avx2(const uint8_t* __restrict__ src, int* __restrict__ dst, int len, bool stream) noexcept {
  int k = 0;
  if (stream && len >= 64) {
    while (k < len && ((reinterpret_cast<uintptr_t>(dst + k) & 31u) != 0u)) {
      dst[k] = (int)src[k];
      ++k;
    }
    for (; len - k >= 16; k += 16) {
      const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_cvtepu8_epi32(bytes));
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k + 8), _mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
    }
    for (; k < len; ++k) dst[k] = (int)src[k];
    return;
  }
  for (; len - k >= 16; k += 16) {
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_cvtepu8_epi32(bytes));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k + 8), _mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)));
  }
  for (; k < len; ++k) dst[k] = (int)src[k];
}

__attribute__((target("avx2")))
inline void sfenceAvx2() noexcept { _mm_sfence(); }

// Fast AVX2 32-byte A3M uppercase/gap run translator: advances i and outAt over contiguous runs of {'A'..'Z', '-'}.
__attribute__((target("avx2")))
inline void parseCleanRunAvx2(const char* __restrict__ data, size_t& i, size_t end,
                              uint8_t* __restrict__ outBase, size_t& outAt) noexcept {
  const __m256i vDash   = _mm256_set1_epi8('-');
  const __m256i vSubA   = _mm256_set1_epi8((char)('A' + 128));
  const __m256i vLim26  = _mm256_set1_epi8((char)(-128 + 26));
  const __m256i vMaskLo = _mm256_set1_epi8(0x0F);
  const __m256i vMask70 = _mm256_set1_epi8(0x70);
  const __m256i v40     = _mm256_set1_epi8(0x40);
  const __m256i lut40   = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(22, 2, 22, 6, 5, 8, 15, 9, 10, 11, 22, 13, 12, 14, 4, 22));
  const __m256i lut50   = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(16, 7, 3, 17, 18, 22, 21, 19, 22, 20, 22, 22, 22, 1, 22, 22));
  while (i + 32 <= end) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    const __m256i isDash  = _mm256_cmpeq_epi8(v, vDash);
    const __m256i isUpper = _mm256_cmpgt_epi8(vLim26, _mm256_sub_epi8(v, vSubA));
    if (_mm256_movemask_epi8(_mm256_or_si256(isDash, isUpper)) != -1) break;
    const __m256i lo   = _mm256_and_si256(v, vMaskLo);
    const __m256i is40 = _mm256_cmpeq_epi8(_mm256_and_si256(v, vMask70), v40);
    const __m256i c40  = _mm256_shuffle_epi8(lut40, lo);
    const __m256i c50  = _mm256_shuffle_epi8(lut50, lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(outBase + outAt), _mm256_blendv_epi8(c50, c40, is40));
    outAt += 32;
    i += 32;
  }
}
#endif

inline void widenU8ToI32(const uint8_t* __restrict__ src, int* __restrict__ dst, int len, bool avx2, bool stream) noexcept {
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
  if (avx2) { widenU8ToI32Avx2(src, dst, len, stream); return; }
#else
  (void)avx2; (void)stream;
#endif
  for (int k = 0; k < len; ++k) dst[k] = (int)src[k];
}

}  // namespace ef2_detail

LF_PART_FN(2) Esmfold2Export exportEsmfold2(const Args& args)
#if LF_PART_HAS(2)
{
  Esmfold2Export out;
  std::string sequence = upper(trimWs(args.option("sequence")));
  if (args.positional.empty() || (sequence.empty() && args.option("job").empty()))
    throw std::runtime_error("usage: ef2-featurise <out dir> --sequence=<SEQ>[:<SEQ>...] [--kinds=protein,dna,...] [--ligands=GOL,ATP]"
                             " [--smiles=OCC(O)CO|...] [--modify=SEP@3[@chain]] | --job=<AF3 job.json>");
  std::string kinds = args.option("kinds");
  ComponentSource components(args);
  Expanded request;
  bool haveJob = false;
  double jobSeed = -1;       // the job's modelSeeds[0], recorded as job.seed (af3's): the port folds with it unless --seed
  std::vector<OptText> jobUnpaired, jobPaired;
  std::optional<Json> jobDoc;
  if (!args.option("job").empty()) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    const std::string jobPath = args.option("job");
    {
      detail::MappedReadFile mapped;
      if (mapped.open(jobPath)) {
        try { jobDoc = parseJobJson(mapped.view()); }
        catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
      } else {
        const std::string text = readFile(jobPath);
        try { jobDoc = parseJobJson(text); }
        catch (const std::exception& e) { throw Refusal(std::string("that is not JSON: ") + e.what()); }
      }
    }
    const std::filesystem::path jp(jobPath);
    const std::string jobDir = jp.has_parent_path() ? jp.parent_path().string() : ".";
    Job job = jobFromJson(*jobDoc, nullptr, 4, jobDir);
    if (job.hasSeed) jobSeed = job.seed;
    for (auto& note : job.notes) out.said.push_back("job: " + note);
    if (job.hasAlignments && args.option("a3m").empty()) {
      jobUnpaired = std::move(job.unpaired);
      jobPaired = std::move(job.paired);
    }
    request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    checkConstraints(request.constraints, "esmfold2", "ESMFold2");
    for (auto& t : request.templates)
      if (t.second.kind == "upload") throw std::runtime_error("ESMFold2 takes no template; this job has one");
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
    for (auto& m : request.modifications)
      o.modifications.push_back({m.chain, ef2_detail::checkedModPosition(m.position), components.get(m.code)});
  }
  const std::vector<std::string> cliLigands = splitNonEmpty(args.option("ligands"), ',');
  for (auto& code : cliLigands) o.ligands.push_back(components.get(code));
  // (each piece trimmed, the way job.h takes a job's: the conformer seed is hashOf the piece as written)
  std::vector<std::string> ligandSmiles = splitNonEmpty(args.option("smiles"), '|');
  for (auto& piece : ligandSmiles) piece = trimWs(piece);
  appendChainIds(out.chainIds, cliLigands.size() + ligandSmiles.size());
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
  const std::vector<std::string> chainSeqs = sequence.empty() ? std::vector<std::string>{} : splitNonEmpty(sequence, ':');
  const std::vector<std::string> modifySpecs = splitNonEmpty(args.option("modify"), ',');
  if (!modifySpecs.empty()) {
    std::vector<std::string> modifyUserCodes;
    modifyUserCodes.reserve(components.user.size());
    for (const auto& entry : components.user) modifyUserCodes.push_back(entry.first);
    // (two --modify entries on one residue: the later replaced the earlier in silence. A job's are refused in entityProblem)
    const size_t modifyFrom = o.modifications.size();
    for (auto& spec : modifySpecs) {
      const ChainModification m = modifySpec(spec, sequence);
      const int pos = ef2_detail::checkedModPosition(m.position);
      for (size_t k = modifyFrom; k < o.modifications.size(); ++k)
        if (o.modifications[k].chain == m.chain && o.modifications[k].position == pos)
          throw std::runtime_error("--modify=" + spec + ": two modifications on residue " + jsNumber(m.position)
                                   + " of chain " + std::to_string(m.chain));
      const Component component = components.get(m.code);   // (first: an unknown code keeps ccd.h's own message)
      const std::string kind = (size_t)m.chain < o.chainKinds.size() ? o.chainKinds[m.chain] : "protein";
      if (const auto problem = modificationProblem({m.code, m.position}, chainSeqs[m.chain], modifyUserCodes, kind))
        throw std::runtime_error("--modify=" + spec + ": " + *problem);
      o.modifications.push_back({m.chain, pos, component});
    }
  }
  if (haveJob) {
    resolveBondAtoms(request, (int)chainSeqs.size(), o, smilesRenames);
    o.bonds = esmfold2DeclaredBonds(request, *jobDoc);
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
  o.needChiralKeys = false;          // ESMFold2 never reads Batch::chiralKeys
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

  // AF3_TO_ESMFOLD2_AATYPE and AATYPE_TO_ESM_ID (computed ahead of atom compaction so distogram_atom_idx fuses in one pass)
  auto esmfold2Aatype = [&](int af3) {
    if (af3 >= 0 && af3 <= 19) return af3 + 2;
    if (af3 >= 22 && af3 <= 25) return af3 + 1;
    if (af3 >= 26 && af3 <= 29) return af3 + 2;
    return UNKNOWN;
  };
  static const int ESM_ID[22] = {0, 0, 5, 10, 17, 13, 23, 16, 9, 6, 21, 12, 4, 15, 20, 18, 14, 8, 11, 22, 19, 7};   // aatype 2..21
  RawWords aatypeRaw = RawWords::zeroed((size_t)T * (size_t)CLASSES);
  float* aatypePtr = aatypeRaw.asFloat();
  std::vector<int> residueType(T), inputIds(T);
  for (int t = 0; t < T; ++t) {
    // (AF3's unknown nucleotide, 30: ESMFold2's RNA unknown 27 or DNA unknown 32, by the chain's kind - featurise.js)
    const int code = molType[t] == MOL_NONPOLYMER || atomised[t] ? UNKNOWN
                   : b.aatype[t] == 30 && molType[t] == MOL_RNA ? 27 : b.aatype[t] == 30 && molType[t] == MOL_DNA ? 32
                   : esmfold2Aatype(b.aatype[t]);
    residueType[t] = code;
    aatypePtr[(size_t)t * CLASSES + code] = 1.0f;
    // Upstream biohub/esm (prepare_input.py:_compute_esm_input_id), Synthyra/FastPLMs
    // (esmfold2_prepare_input.py), and colabfold-jax all omit UNK from PROTEIN_3TO1 and map
    // UNK ('X') to token 24 (ESM-C's 'X' / DNA_RNA_LIGAND_INPUT_ID), not 3 (<unk>).
    const int id = code >= 2 && code <= 21 ? ESM_ID[code] : 24;
    inputIds[t] = molType[t] == MOL_PROTEIN && !atomised[t] ? id : 24;
  }

  int live = 0;
  for (float m : b.refMask) live += m != 0;
  const int atoms = (live + 31) / 32 * 32;
  RawWords refPosRaw((size_t)atoms * 3), refChargeRaw((size_t)atoms), maskRaw((size_t)atoms);
  RawWords refElementRaw((size_t)atoms), refNamesRaw((size_t)atoms * 4);
  RawWords refSpaceUidRaw((size_t)atoms), atomToTokenRaw((size_t)atoms);
  std::vector<int> denseSlot((size_t)live);
  std::vector<int> rep(T);
  {
    static constexpr int kNameCB[4]  = {'C' - 32, 'B' - 32, 0, 0};
    static constexpr int kNameCA[4]  = {'C' - 32, 'A' - 32, 0, 0};
    static constexpr int kNameC1p[4] = {'C' - 32, '1' - 32, '\'' - 32, 0};
    static constexpr int kNameC4[4]  = {'C' - 32, '4' - 32, 0, 0};
    static constexpr int kNameC2[4]  = {'C' - 32, '2' - 32, 0, 0};
    float* rpDst = refPosRaw.asFloat();
    float* rcDst = refChargeRaw.asFloat();
    float* mkDst = maskRaw.asFloat();
    int* reDst = refElementRaw.asInt();
    int* rnDst = refNamesRaw.asInt();
    int* rsDst = refSpaceUidRaw.asInt();
    int* atDst = atomToTokenRaw.asInt();
    const float* bMask = b.refMask.data();
    const float* bPos = b.refPos.data();
    const float* bChg = b.refCharge.data();
    const int* bElem = b.refElement.data();
    const int* bNames = b.refAtomNameChars.data();
    const int* bUid = b.refSpaceUid.data();

    int at = 0;
    for (int t = 0; t < T; ++t) {
      const int mt = molType[t];
      const int rt = residueType[t];
      // (an unknown nucleotide's backbone at the origin: esm has no idealised positions for it - featurise.js)
      const bool unknownNucleotide = b.aatype[t] == 30 && !atomised[t] && mt != MOL_PROTEIN && mt != MOL_NONPOLYMER;
      int pref = -1, alt = -1, fst = -1;
      for (int slot = 0; slot < dense; ++slot) {
        const int from = t * dense + slot;
        if (bMask[from] == 0) continue;
        if (unknownNucleotide) {
          rpDst[at * 3] = 0.f; rpDst[at * 3 + 1] = 0.f; rpDst[at * 3 + 2] = 0.f;
        } else {
          std::memcpy(rpDst + (size_t)at * 3, bPos + (size_t)from * 3, 3 * sizeof(float));
        }
        rcDst[at] = bChg[from];
        reDst[at] = bElem[from];
        const int* rn = bNames + (size_t)from * 4;
        std::memcpy(rnDst + (size_t)at * 4, rn, 4 * sizeof(int));
        rsDst[at] = bUid[from];
        atDst[at] = t;
        denseSlot[(size_t)at] = from;
        mkDst[at] = 1.0f;

        if (fst < 0) fst = at;
        if (mt == MOL_PROTEIN) {
          if (std::memcmp(rn, kNameCB, 16) == 0) pref = at;
          else if (std::memcmp(rn, kNameCA, 16) == 0) alt = at;
        } else if (mt == MOL_DNA || mt == MOL_RNA) {
          if (std::memcmp(rn, kNameC1p, 16) == 0) alt = at;
          else if (rt != 27 && rt != 32) {
            const bool purine = rt == 23 || rt == 24 || rt == 28 || rt == 29;
            if (std::memcmp(rn, purine ? kNameC4 : kNameC2, 16) == 0) pref = at;
          }
        }
        ++at;
      }
      const int pick = pref >= 0 ? pref : alt;
      rep[t] = pick >= 0 ? pick : std::max(0, fst);
    }
    if (atoms > live) {
      const size_t pad = (size_t)(atoms - live);
      std::memset(rpDst + (size_t)live * 3, 0, pad * 3 * sizeof(float));
      std::memset(rcDst + live, 0, pad * sizeof(float));
      std::memset(mkDst + live, 0, pad * sizeof(float));
      std::memset(reDst + live, 0, pad * sizeof(int));
      std::memset(rnDst + (size_t)live * 4, 0, pad * 4 * sizeof(int));
      std::memset(rsDst + live, 0, pad * sizeof(int));
      std::memset(atDst + live, 0, pad * sizeof(int));
    }
  }

  std::vector<int> residueIndex = numberedResidues(b, numbering.model);
  for (int& v : residueIndex) --v;
  for (int& v : b.tokenIndex) --v;
  for (int& v : b.entityId) --v;
  for (int& v : b.symId) --v;
  std::vector<int> asymId(b.asymId.size());
  for (size_t i = 0; i < b.asymId.size(); ++i) asymId[i] = b.asymId[i] - 1;

  // a cyclic chain: its trunk's, diffusion's and confidence head's relative encodings are AF3's, and wrap (cyclic.h)
  auto period = cyclicPeriods(asymId, residueIndex, request.polymerCyclic);
  Entries& E = out.entries;
  E.i("residue_index", std::move(residueIndex)); E.i("token_index", std::move(b.tokenIndex)); E.i("asym_id", asymId);
  E.i("entity_id", std::move(b.entityId)); E.i("sym_id", std::move(b.symId)); E.i("mol_type", molType);
  E.i("res_type", residueType); E.i("input_ids", inputIds);
  if (!period.empty()) E.i("cyclic_period", std::move(period));

  // the contact rule (contacts.js): per pair, how many distogram bins lie under its threshold
  {
    int bins = 128;
    std::string bundle = args.option("weights");   // (--fold-bundle=, its old name: weights_dir.h)
    // The native port also validates meta/contactBinsFor against the loaded distogram width.
    if (!bundle.empty() && !isFloat32Export(bundle)) bins = esmfold2BlobBins(bundle);
    if (bins != 128 && bins != 64) throw std::runtime_error("a " + std::to_string(bins) + "-bin distogram: only 128 (2-52) and 64 (AF3's) are known");
    const auto& table = ef2_detail::contactTableFor(bins);
    RawWords counts((size_t)T * (size_t)T);
    if (T > 0) {
      std::vector<uint8_t> classes((size_t)T);
      for (int t = 0; t < T; ++t) {
        if (molType[t] == MOL_NONPOLYMER) classes[(size_t)t] = 1;
        else if (molType[t] != MOL_PROTEIN) classes[(size_t)t] = 0;
        else {
          const int at = residueType[t] - 2;
          classes[(size_t)t] = (uint8_t)(at >= 0 && at < 20 ? 2 + at : 22);
        }
      }
      int* countsPtr = counts.asInt();
      const uint8_t* clsPtr = classes.data();
      int firstRowOfClass[23];
      for (int k = 0; k < 23; ++k) firstRowOfClass[k] = -1;
      for (int i = 0; i < T; ++i) {
        const int ci = clsPtr[i];
        int* dst = countsPtr + (size_t)i * (size_t)T;
        const int prev = firstRowOfClass[ci];
        if (prev >= 0) {
          std::memcpy(dst, countsPtr + (size_t)prev * (size_t)T, (size_t)T * sizeof(int));
        } else {
          const int* rowTable = table[(size_t)ci].data();
          for (int j = 0; j < T; ++j) dst[j] = rowTable[clsPtr[j]];
          firstRowOfClass[ci] = i;
        }
      }
    }
    E.iRaw("contact_bins", std::move(counts));
    E.m("meta/contactBinsFor", bins);
  }
  E.i("distogram_atom_idx", std::move(rep));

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
    struct DelCell { uint32_t col; int32_t count; };
    struct Msa {
      detail::RawByteBuf codes;
      std::vector<size_t> offsets;        // row r codes span [offsets[r], offsets[r + 1])
      std::vector<DelCell> sparseDels;    // non-zero deletions only, ordered by (row, ascending col)
      std::vector<size_t> rowDelStart;  // row r sparseDels span [rowDelStart[r], rowDelStart[r + 1])
      size_t numRows() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }
      size_t rowSize(size_t r) const noexcept { return offsets[r + 1] - offsets[r]; }
    };
    const bool hasAvx2 = detail::hasAvx2();
    auto parseSlice = [&](std::string_view text) {
      Msa m;
      const char* const data = text.data();
      const size_t n = text.size();
      m.codes.reserve(n);
      uint8_t* const outBase = m.codes.data();
      size_t outAt = 0;
      size_t rowCodeStart = 0;
      bool started = false;
      size_t ins = 0;
      for (size_t pos = 0; pos <= n;) {
        const void* nl = pos < n ? std::memchr(data + pos, '\n', n - pos) : nullptr;
        size_t end = nl ? (size_t)((const char*)nl - data) : n;
        const size_t nextPos = nl ? end + 1 : n + 1;
        if (pos < end && data[pos] == '>') {
          if (started) {
            m.offsets.push_back(outAt);
            m.rowDelStart.push_back(m.sparseDels.size());
          } else {
            m.offsets.push_back(0);
            m.rowDelStart.push_back(0);
          }
          started = true;
          ins = 0;
          rowCodeStart = outAt;
        } else if (started) {
          if (end > pos && data[end - 1] == '\r') --end;
          size_t i = pos;
          while (i < end) {
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
            if (hasAvx2 && ins == 0 && i + 32 <= end)
              ef2_detail::parseCleanRunAvx2(data, i, end, outBase, outAt);
#endif
            while (ins == 0 && i + 8 <= end) {
              const uint8_t c0 = A3M_DISPATCH[(unsigned char)data[i]];
              const uint8_t c1 = A3M_DISPATCH[(unsigned char)data[i + 1]];
              const uint8_t c2 = A3M_DISPATCH[(unsigned char)data[i + 2]];
              const uint8_t c3 = A3M_DISPATCH[(unsigned char)data[i + 3]];
              const uint8_t c4 = A3M_DISPATCH[(unsigned char)data[i + 4]];
              const uint8_t c5 = A3M_DISPATCH[(unsigned char)data[i + 5]];
              const uint8_t c6 = A3M_DISPATCH[(unsigned char)data[i + 6]];
              const uint8_t c7 = A3M_DISPATCH[(unsigned char)data[i + 7]];
              if ((c0 >= 2) & (c1 >= 2) & (c2 >= 2) & (c3 >= 2) &
                  (c4 >= 2) & (c5 >= 2) & (c6 >= 2) & (c7 >= 2)) {
                outBase[outAt]     = (uint8_t)(c0 - 2);
                outBase[outAt + 1] = (uint8_t)(c1 - 2);
                outBase[outAt + 2] = (uint8_t)(c2 - 2);
                outBase[outAt + 3] = (uint8_t)(c3 - 2);
                outBase[outAt + 4] = (uint8_t)(c4 - 2);
                outBase[outAt + 5] = (uint8_t)(c5 - 2);
                outBase[outAt + 6] = (uint8_t)(c6 - 2);
                outBase[outAt + 7] = (uint8_t)(c7 - 2);
                outAt += 8;
                i += 8;
              } else {
                break;
              }
            }
            bool sawSpecial = false;
            for (; i < end; ++i) {
              const uint8_t cls = A3M_DISPATCH[(unsigned char)data[i]];
              if (cls == 0) { sawSpecial = true; continue; }
              if (cls == 1) { ++ins; sawSpecial = true; continue; }
              if (ins != 0) {
                if (ins > INT32_MAX || outAt - rowCodeStart > INT32_MAX)
                  throw std::runtime_error("ESMFold2 MSA insertion or column exceeds int32 range");
                m.sparseDels.push_back({(uint32_t)(outAt - rowCodeStart), (int32_t)ins});
                ins = 0;
              }
              outBase[outAt++] = (uint8_t)(cls - 2);
              if (sawSpecial && i + 8 < end) { ++i; break; }
            }
          }
        }
        pos = nextPos;
      }
      if (started) {
        m.offsets.push_back(outAt);
        m.rowDelStart.push_back(m.sparseDels.size());
      }
      m.codes.sz = outAt;
      return m;
    };
    auto parse = [&](std::string_view text) {
      const char* const data = text.data();
      const size_t n = text.size();
      if (n < (size_t)262144) return parseSlice(text);
      size_t firstHdr = SIZE_MAX;
      if (data[0] == '>') {
        firstHdr = 0;
      } else {
        for (size_t p = 0; p < n;) {
          const void* nl = std::memchr(data + p, '\n', n - p);
          if (!nl) break;
          const size_t after = (size_t)((const char*)nl - data) + 1;
          if (after < n && data[after] == '>') { firstHdr = after; break; }
          p = after;
        }
      }
      if (firstHdr == SIZE_MAX) return Msa{};
      constexpr size_t MAX_CHUNKS = 8;
      std::vector<size_t> bounds;
      bounds.reserve(MAX_CHUNKS + 1);
      bounds.push_back(firstHdr);
      for (size_t c = 1; c < MAX_CHUNKS; ++c) {
        size_t probe = std::max(bounds.back() + 1, firstHdr + (n - firstHdr) * c / MAX_CHUNKS);
        size_t found = SIZE_MAX;
        while (probe < n) {
          const void* nl = std::memchr(data + probe, '\n', n - probe);
          if (!nl) break;
          const size_t after = (size_t)((const char*)nl - data) + 1;
          if (after < n && data[after] == '>') { found = after; break; }
          probe = after;
        }
        if (found == SIZE_MAX) break;
        bounds.push_back(found);
      }
      bounds.push_back(n);
      const size_t nChunks = bounds.size() - 1;
      if (nChunks <= 1) return parseSlice(text.substr(firstHdr));
      std::vector<Msa> parts(nChunks);
      detail::parallelFor(nChunks, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k)
          parts[k] = parseSlice(text.substr(bounds[k], bounds[k + 1] - bounds[k]));
      });
      size_t totalCodes = 0, totalRows = 0, totalDels = 0;
      for (const auto& pt : parts) {
        totalCodes += pt.codes.size();
        totalRows += pt.numRows();
        totalDels += pt.sparseDels.size();
      }
      if (totalRows == 0) return Msa{};
      Msa out;
      out.codes.reserve(totalCodes);
      out.offsets.resize(totalRows + 1);
      out.rowDelStart.resize(totalRows + 1);
      out.sparseDels.resize(totalDels);
      out.offsets[0] = 0;
      out.rowDelStart[0] = 0;
      size_t codeBase = 0, rowBase = 0;
      size_t delBase = 0;
      for (const auto& pt : parts) {
        const size_t nr = pt.numRows();
        if (nr == 0) continue;
        const size_t nc = pt.codes.size();
        if (nc > 0) std::memcpy(out.codes.data() + codeBase, pt.codes.data(), nc);
        for (size_t r = 1; r <= nr; ++r) {
          out.offsets[rowBase + r] = codeBase + pt.offsets[r];
          out.rowDelStart[rowBase + r] = delBase + pt.rowDelStart[r];
        }
        const size_t nd = pt.sparseDels.size();
        if (nd > 0) std::memcpy(out.sparseDels.data() + delBase, pt.sparseDels.data(), nd * sizeof(DelCell));
        codeBase += nc;
        rowBase += nr;
        delBase += nd;
      }
      out.codes.sz = totalCodes;
      return out;
    };

    // A ligand-only job has no alignment chains; splitting "" invents an empty protein MSA.
    std::vector<std::string> chainKinds = kinds.empty() ? std::vector<std::string>(chainSeqs.size(), "protein") : splitOn(kinds, ',');
    std::vector<std::string> a3ms = splitOn(args.option("a3m"), ',');
    std::vector<std::pair<int, int>> firstToken;      // asym -> its first token, in token order
    std::unordered_map<int, int> firstOfAsym;
    firstOfAsym.reserve(chainSeqs.size() * 2 + 8);
    {
      int prevAsym = INT32_MIN;
      for (int t = 0; t < T; ++t) {
        const int a = asymId[t];
        if (a == prevAsym) continue;
        prevAsym = a;
        if (firstOfAsym.emplace(a, t).second) firstToken.push_back({a, t});
      }
    }
    std::vector<Msa> uniqueMsas;
    std::vector<size_t> validatedLen;
    std::map<int, size_t> chainMsaIdx;
    {
      // Scoped to the parse loop so mappedA3ms / ownedA3mTexts are released before allocating rows/dels.
      struct ParseCacheEntry {
        uint64_t hash = 0;
        uint8_t kind = 0;  // 1 = --a3m file text, 2 = job (paired, unpaired)
        std::string_view pView;
        std::string_view uView;
        size_t msaIdx = 0;
      };
      std::deque<detail::MappedReadFile> mappedA3ms;
      std::deque<std::string> ownedA3mTexts;
      std::unordered_map<std::string, size_t> pathCache;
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
      std::vector<uint8_t> query;
      size_t proteinAt = 0;
      for (size_t c = 0; c < chainSeqs.size(); ++c) {
        const bool hasJobPaired = c < jobPaired.size() && jobPaired[c].present && !jobPaired[c].text.empty();
        const bool hasJobUnpaired = c < jobUnpaired.size() && jobUnpaired[c].present && !jobUnpaired[c].text.empty();
        if (c < chainKinds.size() && chainKinds[c] != "protein") {
          if (hasJobPaired || hasJobUnpaired)
            throw std::runtime_error("ESMFold2 has no encoder for supplied " + upper(chainKinds[c]) + " MSA");
          continue;
        }
        static const std::string kEmptyPath;
        const std::string& path = proteinAt < a3ms.size() ? a3ms[proteinAt] : kEmptyPath;
        ++proteinAt;
        size_t twin = c;
        for (size_t i = 0; i < c; ++i)
          if ((i >= chainKinds.size() || chainKinds[i] == "protein") && chainSeqs[i] == chainSeqs[c]) { twin = i; break; }
        const int twinAsym = twin < c && twin < firstToken.size() ? firstToken[twin].first : -1;
        size_t msaIdx = SIZE_MAX;
        if (!path.empty()) {
#if LF_ESMFOLD2_MSA_DEDUP
          auto pit = pathCache.find(path);
          if (pit != pathCache.end()) msaIdx = pit->second;
#endif
          if (msaIdx == SIZE_MAX) {
            std::string_view fileView;
            mappedA3ms.emplace_back();
            if (mappedA3ms.back().open(path)) {
              fileView = mappedA3ms.back().view();
            } else {
              mappedA3ms.pop_back();
              ownedA3mTexts.push_back(readFile(path));
              fileView = ownedA3mTexts.back();
            }
            uint64_t h = 0;
            msaIdx = findCache(1, {}, fileView, h);
            if (msaIdx == SIZE_MAX) {
              Msa parsed = parse(fileView);
              msaIdx = uniqueMsas.size();
              uniqueMsas.push_back(std::move(parsed));
              validatedLen.push_back(SIZE_MAX);
              parseCache.push_back({h, 1, {}, fileView, msaIdx});
            }
#if LF_ESMFOLD2_MSA_DEDUP
            pathCache.emplace(path, msaIdx);
#endif
          }
        } else if (hasJobPaired || hasJobUnpaired) {
          const std::string_view pv = hasJobPaired ? std::string_view(jobPaired[c].text) : std::string_view{};
          const std::string_view uv = hasJobUnpaired ? std::string_view(jobUnpaired[c].text) : std::string_view{};
          uint64_t h = 0;
          msaIdx = findCache(2, pv, uv, h);
          if (msaIdx == SIZE_MAX) {
            Msa m;
            if (hasJobPaired) m = parse(pv);
            if (hasJobUnpaired) {
              Msa u = parse(uv);
              if (m.numRows() == 0) m = std::move(u);
              else if (u.numRows() > 0) {
                const bool sameFirst = u.rowSize(0) == m.rowSize(0) &&
                    (m.rowSize(0) == 0 || std::memcmp(u.codes.data(), m.codes.data(), m.rowSize(0)) == 0);
                const size_t startRow = sameFirst ? 1 : 0;
                if (startRow < u.numRows()) {
                  const size_t baseOff = m.codes.size();
                  const size_t srcStart = u.offsets[startRow];
                  const size_t addCodes = u.codes.size() - srcStart;
                  m.codes.ensureExtra(addCodes);
                  if (addCodes > 0) std::memcpy(m.codes.data() + baseOff, u.codes.data() + srcStart, addCodes);
                  m.codes.sz = baseOff + addCodes;
                  for (size_t r = startRow + 1; r < u.offsets.size(); ++r)
                    m.offsets.push_back(baseOff + (u.offsets[r] - srcStart));

                  const size_t delBase = m.sparseDels.size();
                  const size_t uDelStart = u.rowDelStart[startRow];
                  m.sparseDels.insert(m.sparseDels.end(),
                                      u.sparseDels.begin() + (std::ptrdiff_t)uDelStart,
                                      u.sparseDels.end());
                  for (size_t r = startRow + 1; r < u.rowDelStart.size(); ++r)
                    m.rowDelStart.push_back(delBase + (u.rowDelStart[r] - uDelStart));
                }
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
          const size_t qLen = chainSeqs[c].size();
          m.offsets = {0, qLen};
          m.rowDelStart = {0, 0};
          m.codes.reserve(qLen);
          for (size_t k = 0; k < qLen; ++k) m.codes.ptr[k] = AA_CODE[(unsigned char)chainSeqs[c][k]];
          m.codes.sz = qLen;
          msaIdx = uniqueMsas.size();
          uniqueMsas.push_back(std::move(m));
          validatedLen.push_back(SIZE_MAX);
        }
        const Msa& m = uniqueMsas[msaIdx];
        if (chainSeqs[c].size() > INT32_MAX) throw std::runtime_error("ESMFold2 MSA width exceeds int32 range");
        query.resize(chainSeqs[c].size());
        for (size_t k = 0; k < chainSeqs[c].size(); ++k) query[k] = AA_CODE[(unsigned char)chainSeqs[c][k]];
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
    if (args.has("max-msa"))
      throw std::runtime_error("ESMFold2 Max MSA : want a whole number of rows");
    const std::string rawMaxMsa = args.option("max-msa", "16384");
    const double asked = jsFlagNumberOf(rawMaxMsa);
    if (!std::isfinite(asked) || !(asked >= 1) || asked > INT32_MAX || asked != std::floor(asked))
      throw std::runtime_error("ESMFold2 Max MSA " + rawMaxMsa + ": want a whole number of rows");
    const int maxMsa = (int)asked;
    const int depth = (int)std::min<size_t>((size_t)maxMsa, deepest);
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
      const int nRows = (int)std::min<size_t>(depth, m.numRows());
      tokMsa[t] = {idx, col, width, nRows};
      if (col >= 0 && col < width) msaUsed[idx] = 1;
    }
    // Precompute bit-exact deletionMean increment for integer deletions 0..255
    std::array<double, 256> delTerm;
    for (int k = 0; k < 256; ++k) delTerm[k] = (M_PI / 2) * jsmath::atan((double)k / 3) / depth;

    // Compute profCounts in L1-resident 64-col tiles over 1-byte codes, and accumulate deletionMean
    // directly over sparseDels in ascending row order r = 0 .. nRows - 1 (0-ULP bit-exact).
    std::vector<std::vector<uint32_t>> uProf(uniqueMsas.size());
    std::vector<std::vector<float>> uDelMean(uniqueMsas.size());
    for (size_t u = 0; u < uniqueMsas.size(); ++u) {
      if (!msaUsed[u]) continue;
      const Msa& m = uniqueMsas[u];
      const int W = (int)m.rowSize(0);
      const int nRows = (int)std::min<size_t>(depth, m.numRows());
      uProf[u].assign((size_t)W * 33, 0u);
      uDelMean[u].assign((size_t)W, 0.0f);
      if (nRows < depth) {
        const uint32_t gapPad = (uint32_t)(depth - nRows);
        for (int col = 0; col < W; ++col) uProf[u][(size_t)col * 33 + GAP] = gapPad;
      }
      uint32_t* pc = uProf[u].data();
      float* dm = uDelMean[u].data();
      const uint8_t* codes = m.codes.data();
      constexpr int TILE = 16;
      const size_t nTiles = ((size_t)W + TILE - 1) / TILE;
      auto runTiles = [&](size_t tLo, size_t tHi, size_t) {
        for (size_t ti = tLo; ti < tHi; ++ti) {
          const int c0 = (int)(ti * TILE);
          const int c1 = c0 + std::min(W - c0, TILE);
          int r = 0;
          for (; nRows - r >= 4; r += 4) {
            const uint8_t* r0 = codes + (size_t)r * (size_t)W;
            const uint8_t* r1 = r0 + (size_t)W;
            const uint8_t* r2 = r1 + (size_t)W;
            const uint8_t* r3 = r2 + (size_t)W;
            for (int col = c0; col < c1; ++col) {
              uint32_t* dst = pc + (size_t)col * 33;
              ++dst[r0[col]];
              ++dst[r1[col]];
              ++dst[r2[col]];
              ++dst[r3[col]];
            }
          }
          for (; r < nRows; ++r) {
            const uint8_t* rCodes = codes + (size_t)r * (size_t)W;
            for (int col = c0; col < c1; ++col) {
              ++pc[(size_t)col * 33 + rCodes[col]];
            }
          }
        }
      };
      if (nTiles >= 2 && (size_t)nRows * (size_t)W >= (size_t)131072)
        detail::parallelFor(nTiles, 1, runTiles);
      else
        runTiles(0, nTiles, 0);

      const size_t nnz = m.rowDelStart[(size_t)nRows];
      const DelCell* sp = m.sparseDels.data();
      for (size_t di = 0; di < nnz; ++di) {
        const uint32_t col = sp[di].col;
        const int d = sp[di].count;
        const double term = (d > 0 && d < 256) ? delTerm[d] : (M_PI / 2) * jsmath::atan((double)(float)d / 3) / depth;
        dm[col] = (float)((double)dm[col] + term);
      }
    }

    std::vector<float> stepVal((size_t)depth + 1, 0.0f);
    for (size_t k = 1; k < stepVal.size(); ++k) stepVal[k] = (float)((double)stepVal[k - 1] + 1.0 / depth);
    RawWords profileRaw = RawWords::zeroed((size_t)T * 33);
    RawWords delMeanRaw = RawWords::zeroed((size_t)T);
    float* profilePtr = profileRaw.asFloat();
    float* delMeanPtr = delMeanRaw.asFloat();
    struct ScatterSpan { int tStart, len; const Msa* msa; int colStart, width, nRows; };
    std::vector<ScatterSpan> spans;
    std::vector<int> nonProtTokens;
    std::vector<int> oobTokens;
    for (int t = 0; t < T; ++t) {
      const TokenMsa& tm = tokMsa[t];
      float* pDst = profilePtr + (size_t)t * 33;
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
        delMeanPtr[t] = uDelMean[tm.msaIdx][(size_t)tm.col];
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
          delMeanPtr[t] = NAN;
        }
        if (tm.nRows < depth) pDst[GAP] = stepVal[(size_t)(depth - tm.nRows)];
      }
    }

    const size_t totalCells = (size_t)depth * (size_t)T;
    RawWords rowsRaw(totalCells);
    RawWords delsRaw = RawWords::zeroed(totalCells);
    if (totalCells > 0) {
      int coveredBySpans = 0;
      int minSpanRows = depth;
      int nextExpectedT = 0;
      bool contiguousFull = nonProtTokens.empty() && oobTokens.empty();
      for (const auto& sp : spans) {
        if (sp.tStart != nextExpectedT) contiguousFull = false;
        nextExpectedT = sp.tStart + sp.len;
        coveredBySpans += sp.len;
        minSpanRows = std::min(minSpanRows, sp.nRows);
      }
      if (nextExpectedT != T || coveredBySpans != T) contiguousFull = false;

      int* const rowsPtr = rowsRaw.asInt();
      float* const delsPtr = delsRaw.asFloat();
      const bool useAvx2 = hasAvx2;
      const bool useStream = useAvx2 && totalCells >= (size_t)524288;
      auto scatterRows = [&](size_t rLo, size_t rHi, size_t) {
        for (size_t ru = rLo; ru < rHi; ++ru) {
          const int r = (int)ru;
          int* rowDst = rowsPtr + ru * (size_t)T;
          float* delDst = delsPtr + ru * (size_t)T;
          if (!contiguousFull || r >= minSpanRows) {
            std::fill_n(rowDst, (size_t)T, GAP);
            if (r == 0) {
              for (int t : nonProtTokens) rowDst[t] = residueType[t];
            }
          }
          for (const auto& sp : spans) {
            if (r >= sp.nRows) continue;
            const size_t srcOff = ru * (size_t)sp.width + (size_t)sp.colStart;
            const uint8_t* srcC = sp.msa->codes.data() + srcOff;
            int* dstC = rowDst + sp.tStart;
            ef2_detail::widenU8ToI32(srcC, dstC, sp.len, useAvx2, useStream);

            const size_t d0 = sp.msa->rowDelStart[ru];
            const size_t d1 = sp.msa->rowDelStart[ru + 1];
            if (d0 < d1) {
              float* dstD = delDst + sp.tStart;
              const DelCell* dc = sp.msa->sparseDels.data();
              if (sp.colStart == 0 && sp.len == sp.width) {
                for (size_t di = d0; di < d1; ++di)
                  dstD[dc[di].col] = (float)dc[di].count;
              } else {
                const uint32_t cLo = (uint32_t)sp.colStart;
                const uint32_t cHi = cLo + (uint32_t)sp.len;
                size_t di = d0;
                if (d1 - d0 > 16) {
                  di = (size_t)(std::lower_bound(dc + d0, dc + d1, cLo,
                                    [](const DelCell& e, uint32_t v) { return e.col < v; }) - dc);
                }
                for (; di < d1; ++di) {
                  const uint32_t col = dc[di].col;
                  if (col >= cHi) break;
                  if (col >= cLo) dstD[col - cLo] = (float)dc[di].count;
                }
              }
            }
          }
          for (int t : oobTokens) {
            if (r < tokMsa[t].nRows) {
              rowDst[t] = 0;
              delDst[t] = NAN;
            }
          }
        }
#if LF_ENTRIES_X86_AVX2 && !defined(__CUDACC__)
        if (useStream) ef2_detail::sfenceAvx2();
#endif
      };
      if (totalCells >= (size_t)131072 && depth >= 32)
        detail::parallelFor((size_t)depth, 32, scatterRows);
      else
        scatterRows(0, (size_t)depth, 0);
    }
    E.iRaw("msa/rows", std::move(rowsRaw)); E.tRaw("msa/deletion", std::move(delsRaw));
    E.m("meta/msa_depth", depth);
    E.tRaw("profile", std::move(profileRaw)); E.tRaw("deletion_mean", std::move(delMeanRaw));
  }

  E.tRaw("aatype", std::move(aatypeRaw));
  if (b.hasBonds) E.t("token_bonds", std::move(b.bondMatrix));
  else E.tRaw("token_bonds", RawWords::zeroed((size_t)T * (size_t)T));
  E.tRaw("ref_pos", std::move(refPosRaw)); E.tRaw("ref_charge", std::move(refChargeRaw)); E.tRaw("atom_mask", std::move(maskRaw));
  E.iRaw("ref_element", std::move(refElementRaw)); E.iRaw("ref_atom_name_chars", std::move(refNamesRaw));
  E.iRaw("ref_space_uid", std::move(refSpaceUidRaw)); E.iRaw("atom_to_token", std::move(atomToTokenRaw));

  // languageModelInput: one row a protein residue, each chain [BOS, residues, EOS] in chain order
  {
    struct Row { int id, chain, resIdx; };
    std::vector<Row> rows;
    rows.reserve((size_t)T);
    std::unordered_map<uint64_t, int> rowOfKey;
    auto packLmKey = [](int c, int r) noexcept -> uint64_t {
      return ((uint64_t)(uint32_t)c << 32) | (uint32_t)r;
    };
    bool usedMap = false, hasLast = false;
    int maxChain = INT32_MIN, maxRes = INT32_MIN;
    int lastA = 0, lastR = 0, lastRow = -1;
    std::vector<int> tokenToRow(T, -1);
    for (int t = 0; t < T; ++t) {
      if (molType[t] != MOL_PROTEIN) continue;
      const int a = asymId[t], rIdx = b.residueIndex[t];
      if (hasLast && a == lastA && rIdx == lastR) {
        tokenToRow[t] = lastRow;
        continue;
      }
      int row = -1;
      if (!usedMap && (a > maxChain || (a == maxChain && rIdx > maxRes))) {
        row = (int)rows.size();
        rows.push_back({inputIds[t], a, rIdx});
        maxChain = a;
        maxRes = rIdx;
      } else {
        if (!usedMap) {
          rowOfKey.reserve((size_t)T * 2 + 1);
          for (size_t k = 0; k < rows.size(); ++k)
            rowOfKey.emplace(packLmKey(rows[k].chain, rows[k].resIdx), (int)k);
          usedMap = true;
        }
        auto [it, fresh] = rowOfKey.try_emplace(packLmKey(a, rIdx), (int)rows.size());
        row = it->second;
        if (fresh) rows.push_back({inputIds[t], a, rIdx});
      }
      hasLast = true;
      lastA = a;
      lastR = rIdx;
      lastRow = row;
      tokenToRow[t] = row;
    }
    std::vector<int> ids, sequenceId;
    if (!rows.empty()) {
      std::map<int, std::vector<int>> byChain;
      int lastChain = INT32_MIN;
      std::vector<int>* curVec = nullptr;
      for (size_t r = 0; r < rows.size(); ++r) {
        const int ch = rows[r].chain;
        if (!curVec || ch != lastChain) {
          curVec = &byChain[ch];
          lastChain = ch;
        }
        curVec->push_back((int)r);
      }
      ids.reserve(rows.size() + byChain.size() * 2 + 16);
      sequenceId.reserve(rows.size() + byChain.size() * 2 + 16);
      std::vector<int> positionOfRow(rows.size(), 0);
      int index = 0;
      for (const auto& [chain, retained] : byChain) {
        ids.push_back(0); sequenceId.push_back(index);
        const int first = (int)ids.size();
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
    const size_t lmRows = ids.size();
    E.i("lm/ids", std::move(ids)); E.i("lm/sequence_id", std::move(sequenceId)); E.i("lm/token_to_row", std::move(tokenToRow));
    if (jobSeed >= 0) E.m("job.seed", jobSeed);
    E.m("meta/tokens", T); E.m("meta/atoms", atoms); E.m("meta/lm_rows", (double)lmRows); E.m("meta/classes", CLASSES);
    out.said.push_back(std::to_string(T) + " tokens, " + std::to_string(atoms) + " atoms (" + std::to_string(live) + " live), "
                       + std::to_string(lmRows) + " tower rows -> " + args.positional);
  }
  // pdb.template: each atom's index as its coordinates (x = index / 1000, y = index % 1000)
  {
    std::fill(b.refPos.begin(), b.refPos.end(), 0.0f);
    for (int atom = 0; atom < live; ++atom) {
      const int slot = denseSlot[(size_t)atom];
      b.refPos[(size_t)slot * 3] = (float)(atom / 1000);
      b.refPos[(size_t)slot * 3 + 1] = (float)(atom % 1000);
    }
    applyOutputResidueNumbering(b, request, numbering.output);
    out.pdb = pdbText(b, b.refPos, haveJob ? &request.bonds : nullptr, &out.chainIds);   // (export_input.mjs passes the job's bonds)
  }
  for (auto& sp : b.ligandSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  for (auto& sp : b.modifiedSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  return out;
}
#else
;
#endif

}  // namespace lf
