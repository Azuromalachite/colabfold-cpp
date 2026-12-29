// What the AF3 exporter adds beside the batch, per family: each token's contact class
// (shared/af3/featurise/contact-classes.js), chai-1's ESM2 inputs (esm2-input.js), rf3's stereocentres
// (template-features.js chiralCentres) and OpenDDE's structural tokens (structural-tokens.js structuralLayout /
// structuralBatch, cpu/af3/structure/structural-expander.js structuralPairFeatures).
#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "simd_detect.h"

#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_AF3_EXTRAS_X86_AVX2
#define LF_AF3_EXTRAS_X86_AVX2 0
#elif !defined(LF_AF3_EXTRAS_X86_AVX2)
#define LF_AF3_EXTRAS_X86_AVX2 1
#endif
#if LF_AF3_EXTRAS_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif

#include "../structure.h"
#include "entries.h"
#include "featurise.h"

namespace lf {

namespace extras_detail {
#if LF_AF3_EXTRAS_X86_AVX2 && !defined(__CUDACC__)
inline bool extrasHasAvx2() noexcept { return lf::detail::hasAvx2(); }

__attribute__((target("avx2")))
inline void streamCopyIntsAvx2(int* dst, const int* src, size_t cnt) noexcept {
  size_t k = 0;
  while (k < cnt && ((reinterpret_cast<uintptr_t>(dst + k) & 31u) != 0u)) { dst[k] = src[k]; ++k; }
  for (; k + 8 <= cnt; k += 8)
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k)));
  for (; k < cnt; ++k) dst[k] = src[k];
}

__attribute__((target("avx2")))
inline void streamFenceAvx2() noexcept { _mm_sfence(); }
#endif
}  // namespace extras_detail

// af3ContactClasses: CLASS_NUCLEIC 0, CLASS_LIGAND 1, CLASS_AMINO 2 + restype, CLASS_PROTEIN 22
inline std::vector<int> af3ContactClasses(const Batch& b) {
  std::vector<int> classes(b.tokens, 22);
  for (int t = 0; t < b.tokens; ++t) {
    int restype = b.aatype[t];
    if (restype >= 22 || b.isDna[t] || b.isRna[t]) classes[t] = 0;   // (a modified base may be typed UNK)
    else if (restype < 20) classes[t] = 2 + restype;
  }
  for (auto& s : b.ligandSpans)
    for (int at = 0; at < s.count; ++at) if (s.from + at < b.tokens) classes[s.from + at] = 1;
  return classes;
}

// The letter chai-lab gives ESM2 for a non-standard residue code (chai_lab 0.6.1 data/parsing/structure/sequence.py:55-72
// _get_protein_only_residue_token, reached from all_atom_entity_data.py:84-87 `sequence` and embeddings/esm.py:141-156):
// gemmi's tabulated one-letter code, upper-cased, when it is one of the twenty - and X for every code gemmi does not
// tabulate (HY3, ...), however the CCD names its parent. Every such code in the CCD (48,965 entries, ~/common/components.cif)
// run through that function under gemmi 0.6.5 (chai-lab's pin, gemmi~=0.6.3); the twenty standard codes are not listed
inline const std::map<std::string, char>& chaiEsmLetters() {
  static const std::map<std::string, char> m = {
    {"0AF", 'W'}, {"0TD", 'D'}, {"1MA", 'A'}, {"1MG", 'G'}, {"2MA", 'A'}, {"2MG", 'G'}, {"4OC", 'C'}, {"5CM", 'C'},
    {"6MZ", 'A'}, {"7MG", 'G'}, {"8OG", 'G'}, {"A", 'A'}, {"ABA", 'A'}, {"AGM", 'R'}, {"AIB", 'A'}, {"ALC", 'A'},
    {"ALY", 'K'}, {"B3E", 'E'}, {"BFD", 'D'}, {"BMT", 'T'}, {"C", 'C'}, {"CAF", 'C'}, {"CAS", 'C'}, {"CBR", 'C'},
    {"CCC", 'C'}, {"CGU", 'E'}, {"CIR", 'R'}, {"CME", 'C'}, {"CR2", 'G'}, {"CR8", 'H'}, {"CRF", 'T'}, {"CRO", 'T'},
    {"CRQ", 'Q'}, {"CSD", 'C'}, {"CSH", 'S'}, {"CSO", 'C'}, {"CSS", 'C'}, {"CSX", 'C'}, {"CXM", 'M'}, {"DA", 'A'},
    {"DAB", 'A'}, {"DAL", 'A'}, {"DAR", 'R'}, {"DAS", 'D'}, {"DC", 'C'}, {"DCY", 'C'}, {"DG", 'G'}, {"DGL", 'E'},
    {"DGN", 'Q'}, {"DHA", 'S'}, {"DHI", 'H'}, {"DI", 'I'}, {"DIL", 'I'}, {"DLE", 'L'}, {"DLY", 'K'}, {"DN", 'N'},
    {"DOC", 'C'}, {"DPN", 'F'}, {"DPR", 'P'}, {"DSG", 'N'}, {"DSN", 'S'}, {"DT", 'T'}, {"DTH", 'T'}, {"DTR", 'W'},
    {"DTY", 'Y'}, {"DVA", 'V'}, {"FGA", 'E'}, {"FME", 'M'}, {"FVA", 'V'}, {"G", 'G'}, {"GDP", 'G'}, {"GHP", 'G'},
    {"GL3", 'G'}, {"GYS", 'S'}, {"HIC", 'H'}, {"HYP", 'P'}, {"I", 'I'}, {"IAS", 'D'}, {"KCX", 'K'}, {"KPI", 'K'},
    {"LLP", 'K'}, {"M2G", 'G'}, {"M3L", 'K'}, {"MA6", 'A'}, {"MAA", 'A'}, {"MDO", 'A'}, {"MEA", 'F'}, {"MED", 'M'},
    {"MEN", 'N'}, {"MEQ", 'Q'}, {"MHO", 'M'}, {"MHS", 'H'}, {"MIA", 'A'}, {"MK8", 'L'}, {"MLE", 'L'}, {"MLY", 'K'},
    {"MLZ", 'K'}, {"MSE", 'M'}, {"MVA", 'V'}, {"N", 'N'}, {"NEP", 'H'}, {"NLE", 'L'}, {"NRQ", 'M'}, {"OAS", 'S'},
    {"OCS", 'C'}, {"OMC", 'C'}, {"OMG", 'G'}, {"OMY", 'Y'}, {"ORN", 'A'}, {"PCA", 'E'}, {"PHD", 'D'}, {"PHI", 'F'},
    {"PHL", 'F'}, {"PTR", 'Y'}, {"SAC", 'S'}, {"SAR", 'G'}, {"SCH", 'C'}, {"SCY", 'C'}, {"SEP", 'S'}, {"SMC", 'C'},
    {"SME", 'M'}, {"SNC", 'C'}, {"SNN", 'N'}, {"TOX", 'W'}, {"TPO", 'T'}, {"TPQ", 'Y'}, {"TRQ", 'W'}, {"TRY", 'W'},
    {"TYS", 'Y'}, {"YCM", 'C'}};
  return m;
}

// ESM2 and ESM-C share this part of the vocabulary.
inline int esmId(char letter) {
  static const std::string letters = "LAGVSERTIDPKQNFYMHWCX";
  const size_t i = letters.find(letter);
  if (i == std::string::npos) throw std::runtime_error("Invalid ESM letter");
  return 4 + (int)i;
}

// Append a full chain in place of the cropped one, leaving the retained
// token IDs to the ordinary featuriser (including its treatment of PTMs).
inline const ProteinContext* appendEsmContext(std::vector<int>& ids, const Expanded& request,
                                               int chain, size_t retained, bool chai) {
  auto it = request.proteinContexts.find(chain);
  if (it == request.proteinContexts.end()) return nullptr;
  const auto& context = it->second;
  if (context.indices.size() != retained) throw std::runtime_error("proteinContext does not match protein rows");
  for (const auto& code : context.residues) {
    if (aminoAcids().count(code)) ids.push_back(esmId(aminoAcids().at(code)));
    else if (chai && chaiEsmLetters().count(code)) ids.push_back(esmId(chaiEsmLetters().at(code)));
    else ids.push_back(24);
  }
  return &context;
}

// esm2Inputs: each protein chain's [BOS, residues, EOS] in ESM2's vocabulary, and each token's row (-1: none)
inline void addEsm2Inputs(Entries& e, const Batch& b, const FeaturiseOptions& o, const Expanded& request) {
  static const std::string LETTERS = "ARNDCQEGHILKMFPSTWYV";
  std::map<int, char> letterOf;
  for (int t = 0; t < b.tokens; ++t) {
    int r = b.residueOfToken[t];
    if (r < 0 || letterOf.count(r)) continue;
    letterOf[r] = b.aatype[t] >= 0 && b.aatype[t] < 20 ? LETTERS[b.aatype[t]] : 'X';
  }
  std::vector<int> ids, chainLengths, tokenRow(b.tokens, -1);
  std::map<int, int> rowOfResidue;
  int row = 0;
  for (int chain = 0; chain < (int)b.chainKinds.size(); ++chain) {
    if (b.chainKinds[chain] != "protein") continue;
    std::vector<int> residues;
    for (int r = 0; r < (int)b.chainOfResidue.size(); ++r) if ((int)b.chainOfResidue[r] == chain) residues.push_back(r);
    if (residues.empty()) continue;
    ids.push_back(0);
    const int first = (int)ids.size();
    const auto* context = appendEsmContext(ids, request, chain, residues.size(), true);
    for (size_t i = 0; i < residues.size(); ++i) {
      int r = residues[i];
      // (a modified residue's restype is unknown, but ESM2 reads the letter chai-lab's gemmi table gives its code: S for SEP,
      // X for a cap and for every code gemmi does not tabulate)
      for (auto& m : o.modifications)
        if (m.chain == chain && m.position == r - residues[0] + 1) {
          auto it = chaiEsmLetters().find(m.component.code);
          letterOf[r] = it == chaiEsmLetters().end() ? 'X' : it->second;
        }
      auto l = letterOf.find(r);
      const int id = esmId(l == letterOf.end() ? 'X' : l->second);
      const int offset = context ? context->indices[i] : (int)i;
      if (context) ids[first + offset] = id;
      else ids.push_back(id);
      rowOfResidue[r] = row + offset;  // ESM2 strips BOS and EOS before gathering.
    }
    chainLengths.push_back((int)ids.size() - first);
    row += chainLengths.back();
    ids.push_back(2);
  }
  for (int t = 0; t < b.tokens; ++t) {
    auto it = rowOfResidue.find(b.residueOfToken[t]);
    if (b.residueOfToken[t] >= 0 && it != rowOfResidue.end()) tokenRow[t] = it->second;
  }
  e.i("esm.ids", std::move(ids)); e.i("esm.chainLengths", std::move(chainLengths)); e.i("esm.tokenRow", std::move(tokenRow));
}

// chiralCentres: rf3's chiral features from the featuriser's keys (every CCD stereocentre), three impropers a side
inline void addChiralCentres(Entries& e, const Batch& b) {
  const double CHIRAL_ANGLE = 0.61547970867038737;    // Math.asin(1 / Math.sqrt(3)), as V8 computes it
  std::vector<int> centers;
  std::vector<float> angles;
  // the featuriser's keys (featurise.h chiralKeys: every CCD stereocentre, as RoseTTAFold3's featuriser builds them),
  // each sign the conformer's - the signed volume of its three neighbours about the centre (template-features.js)
  {
    for (size_t at = 0; at + 3 < b.chiralKeys.size(); at += 4) {
      const int c = b.chiralKeys[at], i = b.chiralKeys[at + 1], j = b.chiralKeys[at + 2], k = b.chiralKeys[at + 3];
      auto p = [&](int n, int d) { return (double)b.refPos[n * 3 + d] - (double)b.refPos[c * 3 + d]; };
      double volume = p(i, 0) * (p(j, 1) * p(k, 2) - p(j, 2) * p(k, 1)) - p(i, 1) * (p(j, 0) * p(k, 2) - p(j, 2) * p(k, 0))
                    + p(i, 2) * (p(j, 0) * p(k, 1) - p(j, 1) * p(k, 0));
      centers.insert(centers.end(), {c, i, j, k});
      angles.push_back((float)((volume > 0) - (volume < 0)) * (float)CHIRAL_ANGLE);
    }
  }
  const double chiralCount = (double)angles.size();
  e.i("chiral.centers", std::move(centers));
  e.t("chiral.angles", std::move(angles));
  e.m("chiral.count", chiralCount);
}

// ---------------------------------------------------------------- OpenDDE's structural tokens
struct StructuralLayout {
  int tokens = 0;
  std::vector<int> parent, role, twin, prevParent, nextParent, pseudoBetaSlot, residueAtomGather, residueRepToken;
  std::vector<std::vector<int>> sources;
};

inline std::string atomNameAt(const Batch& b, int token, int slot) {
  std::string name;
  for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[(token * b.dense + slot) * 4 + c]; if (v > 0) name += (char)(v + 32); }
  return name;
}

namespace structural_detail {

constexpr uint64_t packAtomLit(const char* s) {
  uint64_t v = 0, len = 0;
  for (; s[len] != '\0'; ++len) v |= (uint64_t)(uint8_t)s[len] << (len * 8);
  return v | (len << 32);
}

inline uint64_t packAtomNameAt(const int* chars) {
  uint64_t v = 0, len = 0;
  for (int c = 0; c < 4; ++c) {
    const int x = chars[c];
    if (x > 0) {
      v |= (uint64_t)(uint8_t)(char)(x + 32) << (len * 8);
      ++len;
    }
  }
  return v | (len << 32);
}

constexpr bool isProteinBackbone(uint64_t k) {
  switch (k) {
    case packAtomLit("N"):
    case packAtomLit("CA"):
    case packAtomLit("C"):
    case packAtomLit("O"):
    case packAtomLit("OXT"):
      return true;
    default:
      return false;
  }
}

constexpr bool isNucleicBackbone(uint64_t k) {
  switch (k) {
    case packAtomLit("P"):
    case packAtomLit("OP1"):
    case packAtomLit("OP2"):
    case packAtomLit("OP3"):
    case packAtomLit("O1P"):
    case packAtomLit("O2P"):
    case packAtomLit("O3P"):
    case packAtomLit("O5'"):
    case packAtomLit("C5'"):
    case packAtomLit("C4'"):
    case packAtomLit("O4'"):
    case packAtomLit("C3'"):
    case packAtomLit("O3'"):
    case packAtomLit("C2'"):
    case packAtomLit("O2'"):
    case packAtomLit("C1'"):
    case packAtomLit("O5*"):
    case packAtomLit("C5*"):
    case packAtomLit("C4*"):
    case packAtomLit("O4*"):
    case packAtomLit("C3*"):
    case packAtomLit("O3*"):
    case packAtomLit("C2*"):
    case packAtomLit("O2*"):
    case packAtomLit("C1*"):
    case packAtomLit("O5T"):
    case packAtomLit("O3T"):
      return true;
    default:
      return false;
  }
}

}  // namespace structural_detail

inline StructuralLayout structuralLayout(const Batch& b) {
  using namespace structural_detail;
  static constexpr uint64_t PBB[] = {packAtomLit("CA"), packAtomLit("N"), packAtomLit("C")};
  static constexpr uint64_t PSC[] = {packAtomLit("CB")};
  static constexpr uint64_t NBB[] = {packAtomLit("C4'"), packAtomLit("C4*"), packAtomLit("C1'"), packAtomLit("C1*")};
  static constexpr uint64_t PUR[] = {packAtomLit("N9"), packAtomLit("C4"), packAtomLit("C8"), packAtomLit("N7"), packAtomLit("C5")};
  static constexpr uint64_t PYR[] = {packAtomLit("N1"), packAtomLit("C2"), packAtomLit("C6"), packAtomLit("C5"), packAtomLit("C4")};
  static constexpr uint64_t OTH[] = {packAtomLit("C1'"), packAtomLit("C1*"), packAtomLit("N9"), packAtomLit("N1")};

  StructuralLayout L;
  const int dense = b.dense, residueTokens = b.tokens;
  const size_t est = (size_t)std::max(residueTokens, 0) * 2u;
  L.parent.reserve(est);
  L.role.reserve(est);
  L.sources.reserve(est);
  L.pseudoBetaSlot.reserve(est);

  std::vector<int> live, backbone, child;
  std::vector<uint64_t> names;
  live.reserve((size_t)std::max(dense, 0));
  names.reserve((size_t)std::max(dense, 0));
  backbone.reserve((size_t)std::max(dense, 0));
  child.reserve((size_t)std::max(dense, 0));

  const float* const refMask = b.refMask.data();
  const int* const refChars = b.refAtomNameChars.data();

  auto emitGroup = [&](int token, int role, const std::vector<int>& idxs, const uint64_t* pref, size_t nPref) {
    L.parent.push_back(token);
    L.role.push_back(role);
    std::vector<int> src;
    src.reserve(idxs.size());
    for (int i : idxs) src.push_back(live[(size_t)i]);
    L.sources.push_back(std::move(src));
    int chosen = 0;
    for (size_t p = 0; p < nPref; ++p) {
      const uint64_t wanted = pref[p];
      for (size_t at = 0; at < idxs.size(); ++at) {
        if (names[(size_t)idxs[at]] == wanted) { chosen = (int)at; p = nPref; break; }
      }
    }
    L.pseudoBetaSlot.push_back(chosen);
  };

  for (int token = 0; token < residueTokens; ++token) {
    live.clear();
    const size_t rowOff = (size_t)token * (size_t)dense;
    for (int s = 0; s < dense; ++s) if (refMask[rowOff + (size_t)s] != 0.f) live.push_back(s);
    if (live.empty()) continue;

    // (structural-tokens.js kindOfToken: a polymer residue's chain's kind; a token of no residue a ligand's, or a free
    // standard residue's by its CCD kind - stock OpenDDE splits a free DA, A and ALA; anything else refused)
    enum Kind { K_OTHER = 0, K_PROTEIN = 1, K_DNA = 2, K_RNA = 3 };
    Kind kind = K_OTHER;
    const int r = b.residueOfToken[(size_t)token];
    if (r >= 0) {
      const int chain = r < (int)b.chainOfResidue.size() ? (int)b.chainOfResidue[(size_t)r] : -1;
      if (chain < 0 || chain >= (int)b.chainKinds.size())
        throw std::runtime_error("structural tokens: no chain kind for token " + std::to_string(token) + "'s residue " + std::to_string(r));
      const std::string& ks = b.chainKinds[(size_t)chain];
      if (ks == "protein") kind = K_PROTEIN;
      else if (ks == "dna") kind = K_DNA;
      else if (ks == "rna") kind = K_RNA;
    } else {
      if (token >= (int)b.isLigand.size()) throw std::runtime_error("structural tokens: token " + std::to_string(token) + " has no residue and no isLigand");
      if (b.isLigand[(size_t)token]) kind = K_OTHER;
      else if (b.isDna[(size_t)token]) kind = K_DNA;
      else if (b.isRna[(size_t)token]) kind = K_RNA;
      else kind = K_PROTEIN;
    }

    const int restype = b.aatype[(size_t)token];
    const bool polymer = (kind == K_PROTEIN) ? (restype <= 20)
                                             : (kind == K_DNA || kind == K_RNA) ? (restype >= 22 && restype <= 30) : false;
    if (polymer && live.size() > 1) {
      names.clear();
      backbone.clear();
      child.clear();
      const bool isProt = (kind == K_PROTEIN);
      for (size_t i = 0; i < live.size(); ++i) {
        const uint64_t k = packAtomNameAt(refChars + (rowOff + (size_t)live[i]) * 4u);
        names.push_back(k);
        const bool isBb = isProt ? isProteinBackbone(k) : isNucleicBackbone(k);
        (isBb ? backbone : child).push_back((int)i);
      }
      const int bbRole = isProt ? 1 : (kind == K_DNA ? 3 : 5);
      const int chRole = isProt ? 2 : (kind == K_DNA ? 4 : 6);
      const uint64_t* bbPref = isProt ? PBB : NBB;
      const size_t bbPrefN = isProt ? (sizeof(PBB) / sizeof(PBB[0])) : (sizeof(NBB) / sizeof(NBB[0]));
      if (backbone.empty() || child.empty()) {
        // Every live atom belongs to the single emitted group, so reuse `backbone` / `child` directly.
        const auto& all = child.empty() ? backbone : child;
        emitGroup(token, bbRole, all, bbPref, bbPrefN);
      } else {
        const bool purine = restype == 22 || restype == 23 || restype == 26 || restype == 27;
        const bool pyrimidine = restype == 24 || restype == 25 || restype == 28 || restype == 29;
        const uint64_t* chPref = isProt ? PSC : purine ? PUR : pyrimidine ? PYR : OTH;
        const size_t chPrefN = isProt ? (sizeof(PSC) / sizeof(PSC[0]))
                                      : purine ? (sizeof(PUR) / sizeof(PUR[0]))
                                      : pyrimidine ? (sizeof(PYR) / sizeof(PYR[0]))
                                                   : (sizeof(OTH) / sizeof(OTH[0]));
        emitGroup(token, bbRole, backbone, bbPref, bbPrefN);
        emitGroup(token, chRole, child, chPref, chPrefN);
      }
    } else {
      for (int s : live) {
        L.parent.push_back(token);
        L.role.push_back(0);
        L.sources.push_back({s});
        L.pseudoBetaSlot.push_back(0);
      }
    }
  }

  const int n = L.tokens = (int)L.parent.size();
  L.twin.assign((size_t)n, -1);
  for (int i = 0; i < n;) {
    int j = i + 1;
    while (j < n && L.parent[(size_t)j] == L.parent[(size_t)i]) ++j;
    if (j - i == 2) { L.twin[(size_t)i] = i + 1; L.twin[(size_t)(i + 1)] = i; }
    i = j;
  }
  L.prevParent.assign((size_t)n, -1);
  L.nextParent.assign((size_t)n, -1);
  const int* const asym = b.asymId.data();
  for (int i = 0; i < n; ++i) {
    const int token = L.parent[(size_t)i];
    const int aid = asym[(size_t)token];
    if (token - 1 >= 0 && asym[(size_t)(token - 1)] == aid) L.prevParent[(size_t)i] = token - 1;
    if (token + 1 < residueTokens && asym[(size_t)(token + 1)] == aid) L.nextParent[(size_t)i] = token + 1;
  }
  L.residueAtomGather.assign((size_t)residueTokens * (size_t)dense, -1);
  for (int i = 0; i < n; ++i) {
    const size_t base = (size_t)L.parent[(size_t)i] * (size_t)dense;
    const auto& src = L.sources[(size_t)i];
    for (size_t at = 0; at < src.size(); ++at)
      L.residueAtomGather[base + (size_t)src[at]] = i * dense + (int)at;
  }
  L.residueRepToken.assign((size_t)residueTokens, 0);
  for (int i = n - 1; i >= 0; --i) L.residueRepToken[(size_t)L.parent[(size_t)i]] = i;
  return L;
}

// structuralBatch's fields the exporter keeps (its `keep` list, in that order) as sbatch.*, then the layout and the
// expander's pair features
inline void addStructural(Entries& e, const Batch& b) {
  StructuralLayout L = structuralLayout(b);
  int dense = b.dense, n = L.tokens, size = n * dense;
  Batch s;
  s.tokens = n; s.dense = dense;
  s.refPos.assign(size * 3, 0); s.refMask.assign(size, 0); s.refElement.assign(size, 0); s.refCharge.assign(size, 0);
  s.refAtomNameChars.assign(size * 4, 0); s.refSpaceUid.assign(size, 0);
  for (int t = 0; t < n; ++t) {
    int from = L.parent[t];
    for (size_t at = 0; at < L.sources[t].size(); ++at) {
      int source = from * dense + L.sources[t][at], target = t * dense + (int)at;
      for (int k = 0; k < 3; ++k) s.refPos[target * 3 + k] = b.refPos[source * 3 + k];
      s.refMask[target] = b.refMask[source]; s.refElement[target] = b.refElement[source]; s.refCharge[target] = b.refCharge[source];
      for (int c = 0; c < 4; ++c) s.refAtomNameChars[target * 4 + c] = b.refAtomNameChars[source * 4 + c];
      s.refSpaceUid[target] = b.refSpaceUid[source];
    }
  }
  auto take = [&](const std::vector<int>& src) { std::vector<int> o(n); for (int i = 0; i < n; ++i) o[i] = src[L.parent[i]]; return o; };
  s.residueIndex = take(b.residueIndex);
  s.tokenIndex.resize(n);
  for (int i = 0; i < n; ++i) s.tokenIndex[i] = i + 1;
  s.asymId = take(b.asymId); s.entityId = take(b.entityId); s.symId = take(b.symId); s.aatype = take(b.aatype);
  s.residueOfToken = take(b.residueOfToken);
  s.seqMask.resize(n);
  for (int i = 0; i < n; ++i) s.seqMask[i] = b.seqMask[L.parent[i]];
  // the residue batch's atom windows: OpenDDE cuts them once, zero-padded, on the residues' atom order (OXT last)
  std::vector<int> realAtoms;
  for (int slot : L.residueAtomGather) if (slot >= 0) realAtoms.push_back(slot);
  atomGathers(s, realAtoms, L.pseudoBetaSlot, true, false);
  std::vector<std::vector<int>> childrenOf((size_t)b.tokens);
  for (int j = 0; j < n; ++j) childrenOf[(size_t)L.parent[j]].push_back(j);
  const size_t nn = (size_t)n * (size_t)n;
  RawWords bondMatrixRaw = RawWords::zeroed(nn);
  {
    std::vector<std::vector<int>> bondedJ;
    const bool hasBm = b.hasBonds && !b.bondMatrix.empty();
    if (hasBm) {
      const int bt = b.tokens;
      bondedJ.resize((size_t)bt);
      auto scanBondRows = [&](size_t lo, size_t hi, size_t) {
        for (size_t pi = lo; pi < hi; ++pi) {
          const float* row = b.bondMatrix.data() + pi * (size_t)bt;
          auto& dst = bondedJ[pi];
          for (int pj = 0; pj < bt; ++pj) {
            if (row[pj] != 0.0f) {
              for (int cj : childrenOf[(size_t)pj]) dst.push_back(cj);
            }
          }
        }
      };
      if ((size_t)bt * (size_t)bt >= (size_t)262144 && bt >= 64)
        detail::parallelFor((size_t)bt, 32, scanBondRows);
      else
        scanBondRows(0, (size_t)bt, 0);
      if (nn > 0) {
        float* bm = bondMatrixRaw.asFloat();
        auto scatterBm = [&](size_t lo, size_t hi, size_t) {
          for (size_t iu = lo; iu < hi; ++iu) {
            const auto& js = bondedJ[(size_t)L.parent[iu]];
            if (js.empty()) continue;
            float* dst = bm + iu * (size_t)n;
            for (int j : js) dst[j] = 1.0f;
          }
        };
        if (nn >= (size_t)262144 && n >= 64) detail::parallelFor((size_t)n, 64, scatterBm);
        else scatterBm(0, (size_t)n, 0);
        bm[0] = 0.0f;
      }
    }
  }
  const std::string p = "sbatch.";
  e.m(p + "tokens", n); e.m(p + "dense", dense); e.m(p + "subsets", s.subsets); e.m(p + "atomCount", s.atomCount);
  e.m(p + "shape.tokens", n); e.m(p + "shape.dense", dense); e.m(p + "shape.subsets", s.subsets);
  e.m(p + "shape.queries", QUERIES); e.m(p + "shape.keys", s.keys);
  e.i(p + "aatype", std::move(s.aatype)); e.i(p + "residueIndex", s.residueIndex); e.i(p + "tokenIndex", s.tokenIndex);
  e.i(p + "asymId", s.asymId); e.i(p + "entityId", s.entityId); e.i(p + "symId", s.symId); e.t(p + "seqMask", std::move(s.seqMask));
  e.t(p + "refPos", std::move(s.refPos)); e.t(p + "refMask", s.refMask); e.i(p + "refElement", std::move(s.refElement)); e.t(p + "refCharge", std::move(s.refCharge));
  e.i(p + "refAtomNameChars", std::move(s.refAtomNameChars)); e.i(p + "refSpaceUid", std::move(s.refSpaceUid)); e.t(p + "predDenseAtomMask", std::move(s.refMask));
  e.tRaw(p + "bondMatrix", std::move(bondMatrixRaw)); e.i(p + "residueOfToken", std::move(s.residueOfToken));
  addGather(e, p + "tokenAtomsToQueries", std::move(s.tokenAtomsToQueries));
  addGather(e, p + "queriesToTokenAtoms", std::move(s.queriesToTokenAtoms));
  addGather(e, p + "queriesToKeys", std::move(s.queriesToKeys));
  addGather(e, p + "tokensToQueries", std::move(s.tokensToQueries));
  addGather(e, p + "tokensToKeys", std::move(s.tokensToKeys));
  addGather(e, p + "tokenAtomsToPseudoBeta", std::move(s.tokenAtomsToPseudoBeta));
  e.i(p + "features.residueIndex", std::move(s.residueIndex)); e.i(p + "features.tokenIndex", std::move(s.tokenIndex));
  e.i(p + "features.asymId", std::move(s.asymId)); e.i(p + "features.entityId", std::move(s.entityId)); e.i(p + "features.symId", std::move(s.symId));
  // each structural token its chain's period (colabfold-jax struct/cyclic_period): the denoiser's relative encoding wraps too
  if (!b.cyclicPeriod.empty()) e.i(p + "features.cyclicPeriod", take(b.cyclicPeriod));
  e.i("structural.parent", L.parent); e.i("structural.role", L.role);
  e.i("structural.residueAtomGather", std::move(L.residueAtomGather)); e.i("structural.residueRepToken", std::move(L.residueRepToken));
  // structuralPairFeatures(layout, batch.asymId)
  // Sparse binary matrices use OS-zeroed RawWords::zeroed(nn) (mmap/calloc) to skip 4x N*N memset passes.
  RawWords sameParent = RawWords::zeroed(nn), twin = RawWords::zeroed(nn),
           prevBackbone = RawWords::zeroed(nn), nextBackbone = RawWords::zeroed(nn),
           rolePair(nn);
  std::vector<uint8_t> roleCat((size_t)n, 3);
  std::vector<int> parentAsym((size_t)n);
  for (int i = 0; i < n; ++i) {
    const int r = L.role[i];
    roleCat[(size_t)i] = (r == 1 || r == 3 || r == 5) ? 0 : (r == 2) ? 1 : (r == 4 || r == 6) ? 2 : 3;
    parentAsym[(size_t)i] = b.asymId[L.parent[i]];
  }
  static constexpr int ROLE_PAIR_LUT[4][4] = {
      {0, 1, 4, 7},
      {2, 3, 7, 7},
      {5, 7, 6, 7},
      {7, 7, 7, 7},
  };
  static constexpr uint8_t TWIN_ROLE_LUT[4][4] = {
      {0, 1, 1, 0},
      {1, 0, 0, 0},
      {1, 0, 0, 0},
      {0, 0, 0, 0},
  };
  // Precompute the 4 L1-resident rolePair template rows (one per roleCat[i]) and scatter the O(1)
  // nonzero entries of sameParent/twin/prevBackbone/nextBackbone directly into zero-init RawWords.
  std::vector<int> roleRows((size_t)4 * (size_t)n);
  for (int c = 0; c < 4; ++c) {
    int* dst = roleRows.data() + (size_t)c * (size_t)n;
    const int* lut = ROLE_PAIR_LUT[c];
    for (int j = 0; j < n; ++j) dst[j] = lut[roleCat[(size_t)j]];
  }
  const int* par = L.parent.data();
  const int* prevP = L.prevParent.data();
  const int* nextP = L.nextParent.data();
  const int* pAsym = parentAsym.data();
  const uint8_t* rCat = roleCat.data();
#if LF_AF3_EXTRAS_X86_AVX2 && !defined(__CUDACC__)
  const bool useStream = nn >= (size_t)262144 && rolePair.aligned32() && extras_detail::extrasHasAvx2();
#endif
  auto fillStructRows = [&](size_t lo, size_t hi, size_t) {
    int* sp = sameParent.asInt();
    int* tw = twin.asInt();
    int* pv = prevBackbone.asInt();
    int* nx = nextBackbone.asInt();
    int* rp = rolePair.asInt();
    for (size_t iu = lo; iu < hi; ++iu) {
      const int i = (int)iu;
      const size_t base = iu * (size_t)n;
      const int pi = par[i], ai = pAsym[i], pvi = prevP[i], nxi = nextP[i];
      const uint8_t ci = rCat[i];
      const int* rSrc = roleRows.data() + (size_t)ci * (size_t)n;
#if LF_AF3_EXTRAS_X86_AVX2 && !defined(__CUDACC__)
      if (useStream) extras_detail::streamCopyIntsAvx2(rp + base, rSrc, (size_t)n);
      else
#endif
        std::memcpy(rp + base, rSrc, (size_t)n * sizeof(int));
      const uint8_t* twLut = TWIN_ROLE_LUT[ci];
      for (int j : childrenOf[(size_t)pi]) {
        sp[base + (size_t)j] = 1;
        if (twLut[rCat[(size_t)j]]) tw[base + (size_t)j] = 1;
      }
      if (ci == 0) {
        if (pvi >= 0) {
          for (int j : childrenOf[(size_t)pvi])
            if (rCat[(size_t)j] == 0 && pAsym[j] == ai) pv[base + (size_t)j] = 1;
        }
        if (nxi >= 0) {
          for (int j : childrenOf[(size_t)nxi])
            if (rCat[(size_t)j] == 0 && pAsym[j] == ai) nx[base + (size_t)j] = 1;
        }
      }
    }
#if LF_AF3_EXTRAS_X86_AVX2 && !defined(__CUDACC__)
    if (useStream) extras_detail::streamFenceAvx2();
#endif
  };
  if (nn > 0) {
    if (nn >= (size_t)262144 && n >= 64) detail::parallelFor((size_t)n, 64, fillStructRows);
    else fillStructRows(0, (size_t)n, 0);
  }
  e.iRaw("structural.sameParent", std::move(sameParent)); e.iRaw("structural.twin", std::move(twin));
  e.iRaw("structural.prevBackbone", std::move(prevBackbone)); e.iRaw("structural.nextBackbone", std::move(nextBackbone));
  e.iRaw("structural.rolePairType", std::move(rolePair));
}

}  // namespace lf
