#pragma once
/**
 * A design's metrics and its pre-oracle verdict, as shared/rfd4p/metrics.js computes them - which
 * tools/check-rfd4p-metrics.py holds to upstream's own metric manager, and gate.py holds this to,
 * value for value, on the same dumped samples. Read that file for what each metric is and why;
 * this is its port over the native writer's records (`buildRecords`) and the input tables the
 * featuriser writes beside them (`g/m*`, `outputTables`).
 *
 * The arithmetic is float32 where upstream's is (a distance is `np.linalg.norm` of a float32
 * difference), and P-SEA's angles go through V8's acos and atan2 (`lf::jsmath`), as the page's do.
 */
#ifndef RFD4P_GENERATE_STUB_INCLUDED
#include "generate.cuh"
#endif
#include "metrics_tags.h"
#include "superpose.h"
#include "symmetry.h"
#include "../../featurise/jsmath.h"
#include "../../featurise/simd_detect.h"
#include <array>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <unordered_map>

#define RFD4P_METRICS_CELL_SIMD 1
#if !defined(__CUDACC__) && LF_SIMD_X86_AVX2_CAPABLE
#  define RFD4P_METRICS_X86_AVX2 1
#else
#  define RFD4P_METRICS_X86_AVX2 0
#endif
#if !defined(__CUDACC__) && LF_SIMD_X86_AVX512_CAPABLE
#  define RFD4P_METRICS_X86_AVX512 1
#else
#  define RFD4P_METRICS_X86_AVX512 0
#endif
#if RFD4P_METRICS_X86_AVX2 || RFD4P_METRICS_X86_AVX512
#  include <immintrin.h>
#endif

namespace rfd4p {
namespace metrics {

/** The input tables `--metrics=` reads, per token (and per token x 37 slot for the atom ones). */
struct Inputs {
  std::vector<int> tok;        // isPolymer, isProtein, C_SEC
  std::vector<int> chainIid;   // 4 words a token
  std::vector<int> compType;   // 8 words a token
  std::vector<int> seq;        // 2 words a token
  std::vector<float> seqProb;  // 28 a token
  std::vector<int> hot;        // a token x 37
  std::vector<int> resName;    // 2 words a token, the input's residue name
  const int* condIndex = nullptr;   // a token x 37
  int nTokens = 0;
  // For the motif RMSDs: per token its pn_unit (4 words) and molecule and entity (2); every input
  // atom (`IN_ATOM_WORDS` each, export_input.mjs has the layout); the input's bonds as (atom,
  // atom, type); and the conditioning a token x 37: C_CRD, C_INTCRD and the coordinate group.
  std::vector<int> pnUnit, tokMol, inAtom, inBonds;
  const float* condCoord = nullptr;
  const float* condIntCrd = nullptr;
  const int* coordGroup = nullptr;
};
constexpr int IN_ATOM_WORDS = 24;

static const char* MASKED = "<M>";
static const char* STANDARD_AA[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                     "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
enum { SSE_NONE = 0, SSE_HELIX = 1, SSE_SHEET = 2, SSE_LOOP = 3 };

inline bool isStandardAa(const std::string& r) {
  for (const char* s : STANDARD_AA) if (r == s) return true;
  return false;
}
/** biotite's `link_type` for the residues a design is made of; "" where the table has none. */
inline std::string standardLink(const std::string& r) {
  if (r == "GLY") return "PEPTIDE LINKING";
  if (isStandardAa(r) || r == "UNK") return "L-PEPTIDE LINKING";
  if (r == "A" || r == "C" || r == "G" || r == "U" || r == "N") return "RNA LINKING";
  if (r == "DA" || r == "DC" || r == "DG" || r == "DT" || r == "DN") return "DNA LINKING";
  return "";
}
inline bool peptideLink(const std::string& t) {
  return t == "PEPTIDE LINKING" || t == "L-PEPTIDE LINKING" || t == "D-PEPTIDE LINKING";
}
inline bool nucleicLink(const std::string& t) { return t == "RNA LINKING" || t == "DNA LINKING"; }
inline bool aminoAcidType(const std::string& t) {
  static const std::set<std::string> types = {
      "D-BETA-PEPTIDE, C-GAMMA LINKING", "D-GAMMA-PEPTIDE, C-DELTA LINKING", "D-PEPTIDE LINKING",
      "D-PEPTIDE NH3 AMINO TERMINUS", "L-BETA-PEPTIDE, C-GAMMA LINKING",
      "L-GAMMA-PEPTIDE, C-DELTA LINKING", "L-PEPTIDE COOH CARBOXY TERMINUS", "L-PEPTIDE LINKING",
      "L-PEPTIDE NH3 AMINO TERMINUS", "PEPTIDE LINKING"};
  return types.count(t) > 0;
}

/** The array the metrics read: one entry per written atom. */
struct Array {
  int n = 0;
  std::vector<float> coord;
  std::vector<std::string> resName, atomName, element, chainId, insCode, chainIid, compType, cSeq;
  std::vector<int> resId, tokenId, cSec;
  std::vector<uint8_t> isPolymer, isProtein, atomize, crd, internal, hot, uii, hasInput;
  std::vector<std::array<float, 28>> seqProb;
  std::vector<std::pair<int, int>> bonds;
  std::vector<int> bondType;   // beside `bonds`
  // The motif RMSDs' (metrics.js has each): charge, live coordinate group, `SA_CRDSRC`, the
  // pn_unit / molecule / entity, whether grafted (and from which input atom), and the C_CRD and
  // C_INTCRD values (NaN where none).
  std::vector<int> charge, coordGroup, molIid, molEntity, condAt;
  std::vector<uint8_t> crdsrc, grafted;
  std::vector<std::string> pnUnit;
  std::vector<std::array<double, 3>> crdValue, intCrd;
};

inline float dist32(const std::vector<float>& c, int i, int j) {
  const float dx = c[i * 3] - c[j * 3], dy = c[i * 3 + 1] - c[j * 3 + 1], dz = c[i * 3 + 2] - c[j * 3 + 2];
  const float s = (dx * dx + dy * dy) + dz * dz;
  return (float)std::sqrt((double)s);
}

inline std::vector<int> segmentStarts(const Array& a, bool withInsCode) {
  std::vector<int> out;
  for (int i = 0; i < a.n; ++i) {
    if (i == 0 || a.chainId[i] != a.chainId[i - 1] || a.resId[i] != a.resId[i - 1] ||
        (withInsCode && a.insCode[i] != a.insCode[i - 1])) {
      out.push_back(i);
    }
  }
  return out;
}
// atomworks' residue starts (chain, residue, insertion code - the transformation is "1"
// throughout), and biotite's, which are the same here.
inline std::vector<int> residueStarts(const Array& a) { return segmentStarts(a, true); }
inline std::vector<int> tokenStarts(const Array& a) {
  std::vector<int> out;
  for (int i = 0; i < a.n; ++i) if (i == 0 || a.tokenId[i] != a.tokenId[i - 1]) out.push_back(i);
  return out;
}

inline std::string linkType(const Array& a, int i) {
  const std::string s = standardLink(a.resName[i]);
  return s.empty() ? a.compType[i] : s;
}

/** The array's bonds: the input's between surviving atoms, plus biotite's residue bonds and links. */
inline void designBonds(Array& a, const std::vector<AtomRecord>& rec, const Inputs& in) {
  struct EdgeTable {
    std::vector<uint64_t> keys;
    std::vector<size_t> vals;
    size_t mask = 0;
    size_t count = 0;
    void init(size_t expected) {
      size_t cap = 64;
      while (cap < expected * 2 + 16) cap <<= 1;
      keys.assign(cap, UINT64_MAX);
      vals.assign(cap, 0);
      mask = cap - 1;
      count = 0;
    }
    void grow() {
      std::vector<uint64_t> ok = std::move(keys);
      std::vector<size_t> ov = std::move(vals);
      const size_t cap = ok.empty() ? 64 : ok.size() * 2;
      keys.assign(cap, UINT64_MAX);
      vals.assign(cap, 0);
      mask = cap - 1;
      count = 0;
      for (size_t i = 0; i < ok.size(); ++i) {
        if (ok[i] == UINT64_MAX) continue;
        size_t s = (size_t)symmetry::detail::mix64(ok[i]) & mask;
        while (keys[s] != UINT64_MAX) s = (s + 1) & mask;
        keys[s] = ok[i];
        vals[s] = ov[i];
        ++count;
      }
    }
    size_t* findOrInsert(uint64_t key, size_t newVal, bool& inserted) {
      if ((count + 1) * 2 >= keys.size()) grow();
      size_t s = (size_t)symmetry::detail::mix64(key) & mask;
      while (keys[s] != UINT64_MAX) {
        if (keys[s] == key) { inserted = false; return &vals[s]; }
        s = (s + 1) & mask;
      }
      keys[s] = key;
      vals[s] = newVal;
      ++count;
      inserted = true;
      return &vals[s];
    }
  };
  EdgeTable seen;
  seen.init(std::max<size_t>((size_t)a.n * 2, in.inBonds.size() / 3 + 16));
  a.bonds.reserve(std::max<size_t>((size_t)a.n * 2, in.inBonds.size() / 3));
  a.bondType.reserve(a.bonds.capacity());

  // A bond both lists carry takes the second list's type (biotite's `BondList.merge`).
  auto add = [&](int i, int j, int type) {
    if (i == j) return;
    const int u = i < j ? i : j;
    const int v = i < j ? j : i;
    const uint64_t key = ((uint64_t)(uint32_t)u << 32) | (uint32_t)v;
    bool inserted = false;
    size_t* slot = seen.findOrInsert(key, a.bonds.size(), inserted);
    if (!inserted) { a.bondType[*slot] = type; return; }
    a.bonds.push_back({u, v});
    a.bondType.push_back(type);
  };

  int maxInAt = -1;
  for (int i = 0; i < a.n; ++i) if (rec[i].inAt > maxInAt) maxInAt = rec[i].inAt;
  if (maxInAt >= 0 && !in.inBonds.empty()) {
    const size_t nInAtoms = in.inAtom.size() / IN_ATOM_WORDS;
    if (maxInAt <= std::max(a.n * 8, 65536)) {
      std::vector<int> outOf((size_t)maxInAt + 1, -1);
      for (int i = 0; i < a.n; ++i) if (rec[i].inAt >= 0) outOf[rec[i].inAt] = i;
      for (size_t k = 0; k + 2 < in.inBonds.size(); k += 3) {
        const int ia = in.inBonds[k], ib = in.inBonds[k + 1];
        if (ia < 0 || ib < 0 || (size_t)ia >= nInAtoms || (size_t)ib >= nInAtoms) continue;
        const int sp = in.inAtom[(size_t)ia * IN_ATOM_WORDS];
        const int sq = in.inAtom[(size_t)ib * IN_ATOM_WORDS];
        if (sp < 0 || sq < 0 || sp > maxInAt || sq > maxInAt) continue;
        const int pi = outOf[sp], qi = outOf[sq];
        if (pi >= 0 && qi >= 0) add(pi, qi, in.inBonds[k + 2]);
      }
    } else {
      std::unordered_map<int, int> outOf;
      outOf.reserve((size_t)a.n * 2 + 1);
      for (int i = 0; i < a.n; ++i) if (rec[i].inAt >= 0) outOf[rec[i].inAt] = i;
      for (size_t k = 0; k + 2 < in.inBonds.size(); k += 3) {
        const int ia = in.inBonds[k], ib = in.inBonds[k + 1];
        if (ia < 0 || ib < 0 || (size_t)ia >= nInAtoms || (size_t)ib >= nInAtoms) continue;
        const int sp = in.inAtom[(size_t)ia * IN_ATOM_WORDS];
        const int sq = in.inAtom[(size_t)ib * IN_ATOM_WORDS];
        if (sp < 0 || sq < 0) continue;
        const auto p = outOf.find(sp), q = outOf.find(sq);
        if (p != outOf.end() && q != outOf.end()) add(p->second, q->second, in.inBonds[k + 2]);
      }
    }
  }
  bool inserted = false;
  for (int i = 0; i < a.n; ++i) if (rec[i].inAt < 0 && !a.atomize[i]) { inserted = true; break; }
  if (!inserted) return;
  std::vector<int> sub;
  sub.reserve(a.n);
  for (int i = 0; i < a.n; ++i) if (!a.atomize[i]) sub.push_back(i);
  std::vector<int> st;
  st.reserve(sub.size() / 4 + 2);
  for (size_t k = 0; k < sub.size(); ++k) {
    const int i = sub[k];
    if (k == 0 || a.chainId[i] != a.chainId[sub[k - 1]] || a.resId[i] != a.resId[sub[k - 1]] ||
        a.insCode[i] != a.insCode[sub[k - 1]]) {
      st.push_back((int)k);
    }
  }
  st.push_back((int)sub.size());

  auto packAtom4 = [](const std::string& s, uint32_t& out) -> bool {
    if (s.size() > 4) return false;
    uint32_t k = 0;
    for (size_t i = 0; i < s.size(); ++i) k |= (uint32_t)(unsigned char)s[i] << (i * 8);
    out = k;
    return true;
  };
  struct StdBondSpec {
    std::string p, q;
    uint32_t p4 = 0, q4 = 0;
    bool pPacked = false, qPacked = false;
    int type = 1;
  };
  static const std::unordered_map<std::string, std::vector<StdBondSpec>> parsedStdBonds = [&] {
    std::unordered_map<std::string, std::vector<StdBondSpec>> tbl;
    tbl.reserve(tables::STD_RESIDUE_BONDS.size() * 2 + 1);
    for (const auto& [resName, bondMap] : tables::STD_RESIDUE_BONDS) {
      std::vector<StdBondSpec> specs;
      specs.reserve(bondMap.size());
      for (const auto& [pair, type] : bondMap) {
        const size_t colon = pair.find(':');
        StdBondSpec ps;
        ps.p = pair.substr(0, colon);
        ps.q = pair.substr(colon + 1);
        ps.pPacked = packAtom4(ps.p, ps.p4);
        ps.qPacked = packAtom4(ps.q, ps.q4);
        ps.type = type;
        specs.push_back(std::move(ps));
      }
      tbl.emplace(resName, std::move(specs));
    }
    return tbl;
  }();

  std::vector<uint32_t> resKey4;
  std::vector<uint8_t> resPacked;
  for (size_t r = 0; r + 1 < st.size(); ++r) {
    const auto it = parsedStdBonds.find(a.resName[sub[st[r]]]);
    if (it == parsedStdBonds.end()) continue;
    const int rStart = st[r], rEnd = st[r + 1];
    const size_t rLen = (size_t)(rEnd - rStart);
    resKey4.resize(rLen);
    resPacked.resize(rLen);
    for (size_t k = 0; k < rLen; ++k) {
      uint32_t key = 0;
      const bool pk = packAtom4(a.atomName[sub[rStart + (int)k]], key);
      resPacked[k] = pk ? 1 : 0;
      resKey4[k] = key;
    }
    for (const auto& spec : it->second) {
      if (spec.pPacked && spec.qPacked) {
        for (size_t x = 0; x < rLen; ++x) {
          if (!resPacked[x] || resKey4[x] != spec.p4) continue;
          for (size_t y = 0; y < rLen; ++y) {
            if (resPacked[y] && resKey4[y] == spec.q4) add(sub[rStart + (int)x], sub[rStart + (int)y], spec.type);
          }
        }
      } else {
        for (int x = rStart; x < rEnd; ++x) {
          if (a.atomName[sub[x]] != spec.p) continue;
          for (int y = rStart; y < rEnd; ++y) if (a.atomName[sub[y]] == spec.q) add(sub[x], sub[y], spec.type);
        }
      }
    }
  }
  for (size_t r = 0; r + 2 < st.size(); ++r) {
    const int cur = sub[st[r]], nxt = sub[st[r + 1]];
    if (a.chainId[nxt] != a.chainId[cur] || (int64_t)a.resId[nxt] - (int64_t)a.resId[cur] > 1) continue;
    const std::string lc = linkType(a, cur), ln = linkType(a, nxt);
    const char *c = nullptr, *nn = nullptr;
    if (peptideLink(lc) && peptideLink(ln)) { c = "C"; nn = "N"; }
    else if (nucleicLink(lc) && nucleicLink(ln)) { c = "O3'"; nn = "P"; }
    else continue;
    int i = -1, j = -1;
    for (int x = st[r]; x < st[r + 1] && i < 0; ++x) if (a.atomName[sub[x]] == c) i = sub[x];
    for (int x = st[r + 1]; x < st[r + 2] && j < 0; ++x) if (a.atomName[sub[x]] == nn) j = sub[x];
    if (i >= 0 && j >= 0) add(i, j, 1);
  }
}

inline Array designArray(const std::vector<AtomRecord>& rec, const Inputs& in) {
  Array a;
  a.n = (int)rec.size();
  const size_t n = (size_t)a.n;
  a.coord.resize(n * 3);
  a.resName.reserve(n); a.atomName.reserve(n); a.element.reserve(n);
  a.chainId.reserve(n); a.insCode.reserve(n); a.chainIid.reserve(n);
  a.compType.reserve(n); a.cSeq.reserve(n); a.resId.reserve(n);
  a.tokenId.reserve(n); a.cSec.reserve(n); a.isPolymer.reserve(n);
  a.isProtein.reserve(n); a.atomize.reserve(n); a.crd.reserve(n);
  a.internal.reserve(n); a.hot.reserve(n); a.uii.reserve(n);
  a.hasInput.reserve(n); a.seqProb.reserve(n); a.charge.reserve(n);
  a.coordGroup.reserve(n); a.molIid.reserve(n); a.molEntity.reserve(n);
  a.condAt.reserve(n); a.crdsrc.reserve(n); a.grafted.reserve(n);
  a.pnUnit.reserve(n); a.crdValue.reserve(n); a.intCrd.reserve(n);

  // Cache unpacked per-token strings across consecutive atoms of the same token/resTok.
  int prevTok = -1, prevResTok = -1;
  std::string cachedChainIid, cachedCompType, cachedPnUnit, cachedCSeq;
  std::array<float, 28> cachedSeqProb{};

  for (int i = 0; i < a.n; ++i) {
    const AtomRecord& r = rec[i];
    const int t = r.resTok;
    if (r.token < 0 || (size_t)r.token >= in.chainIid.size() / 4 ||
        (size_t)r.token >= in.compType.size() / 8 || (size_t)r.token >= in.tok.size() / 3 ||
        (!in.pnUnit.empty() && (size_t)r.token >= in.pnUnit.size() / 4) ||
        (!in.tokMol.empty() && (size_t)r.token >= in.tokMol.size() / 2)) {
      throw std::out_of_range("rfd4p::metrics::designArray: atom token index out of range");
    }
    if (t < 0 || (size_t)t >= in.seq.size() / 2 || (size_t)t >= in.seqProb.size() / 28 ||
        (size_t)t >= in.tok.size() / 3) {
      throw std::out_of_range("rfd4p::metrics::designArray: atom resTok index out of range");
    }
    if (r.condAt >= 0 && (size_t)r.condAt >= in.hot.size()) {
      throw std::out_of_range("rfd4p::metrics::designArray: atom condAt index out of range");
    }
    if (r.token != prevTok) {
      prevTok = r.token;
      cachedChainIid = unpackString(&in.chainIid[(size_t)r.token * 4], 4);
      cachedCompType = unpackString(&in.compType[(size_t)r.token * 8], 8);
      cachedPnUnit = in.pnUnit.empty() ? cachedChainIid : unpackString(&in.pnUnit[(size_t)r.token * 4], 4);
    }
    if (t != prevResTok) {
      prevResTok = t;
      cachedCSeq = unpackString(&in.seq[(size_t)t * 2], 2);
      for (int k = 0; k < 28; ++k) cachedSeqProb[k] = in.seqProb[(size_t)t * 28 + k];
    }
    a.coord[(size_t)i * 3] = r.x;
    a.coord[(size_t)i * 3 + 1] = r.y;
    a.coord[(size_t)i * 3 + 2] = r.z;
    a.resName.push_back(r.resName.empty() ? std::string("UNK") : r.resName);
    a.atomName.push_back(r.atomName);
    std::string el = r.element.empty() ? inferElement(r.atomName) : r.element;
    for (char& ch : el) ch = (char)toupper((unsigned char)ch);
    a.element.push_back(std::move(el));
    a.chainId.push_back(r.chain.empty() ? std::string("A") : r.chain);
    a.insCode.push_back(r.insCode);
    a.resId.push_back(r.resId);
    a.tokenId.push_back(r.token);
    a.chainIid.push_back(cachedChainIid);
    a.isPolymer.push_back((uint8_t)in.tok[(size_t)r.token * 3]);
    a.isProtein.push_back((uint8_t)in.tok[(size_t)r.token * 3 + 1]);
    a.compType.push_back(cachedCompType);
    a.atomize.push_back(r.atomized);
    a.crd.push_back(r.crd);
    a.internal.push_back(r.internal);
    a.hot.push_back(r.condAt >= 0 ? (uint8_t)in.hot[r.condAt] : 0);
    a.cSeq.push_back(cachedCSeq);
    a.cSec.push_back(in.tok[(size_t)t * 3 + 2]);
    a.seqProb.push_back(cachedSeqProb);
    a.uii.push_back(r.unindexedInsertion);
    a.hasInput.push_back(r.inAt >= 0);
    a.charge.push_back(r.charge);
    a.coordGroup.push_back(r.group);
    a.grafted.push_back(r.grafted);
    a.condAt.push_back(r.condAt);
    // `SA_CRDSRC` (metrics.js): a grafted motif atom's region, else its own residue's component
    // where it is coordinate-conditioned.
    const bool hasRegion = r.grafted && r.srcComp != "." ? true : ((r.crd || r.internal) && r.ownSrc != ".");
    a.crdsrc.push_back(hasRegion);
    a.pnUnit.push_back(cachedPnUnit);
    a.molIid.push_back(in.tokMol.empty() ? 0 : in.tokMol[(size_t)r.token * 2]);
    a.molEntity.push_back(in.tokMol.empty() ? 0 : in.tokMol[(size_t)r.token * 2 + 1]);
    auto value = [&](const float* ptr, int at) {
      if (!ptr || at < 0) return std::array<double, 3>{NAN, NAN, NAN};
      if (in.nTokens <= 0 || (size_t)at >= (size_t)in.nTokens * 37) {
        throw std::out_of_range("rfd4p::metrics::designArray: atom crdAt/intAt index out of range");
      }
      return std::array<double, 3>{(double)ptr[(size_t)at * 3], (double)ptr[(size_t)at * 3 + 1], (double)ptr[(size_t)at * 3 + 2]};
    };
    a.crdValue.push_back(value(in.condCoord, r.crdAt));
    a.intCrd.push_back(value(in.condIntCrd, r.intAt));
  }
  designBonds(a, rec, in);
  return a;
}

using Values = std::vector<std::pair<std::string, double>>;

inline Values aminoAcidComposition(const Array& a) {
  int unknown = 0;
  std::vector<std::string> standard;
  for (const int s : residueStarts(a)) {
    if (a.resName[s] == "UNK" && !(a.cSeq[s] != MASKED && a.cSeq[s] == "UNK")) ++unknown;
    if (isStandardAa(a.resName[s])) standard.push_back(a.resName[s]);
  }
  auto frac = [&](const char* r) {
    if (standard.empty()) return (double)NAN;
    int c = 0;
    for (const auto& x : standard) c += x == r;
    return (double)c / standard.size();
  };
  return {{"n_generated_unknown_residues", (double)unknown}, {"n_standard_residues", (double)standard.size()},
          {"ala_fraction", frac("ALA")}, {"val_fraction", frac("VAL")}, {"gly_fraction", frac("GLY")}};
}

inline Values sequenceAdherence(const Array& a) {
  int total = 0, bad = 0;
  for (const int s : residueStarts(a)) {
    if (a.cSeq[s] == MASKED) continue;
    ++total;
    bad += a.cSeq[s] != a.resName[s];
  }
  if (total == 0) return {{"sequence_adherence", NAN}, {"n_violations", 0.0}};
  return {{"sequence_adherence", 1.0 - (double)bad / total}, {"n_violations", (double)bad}};
}

inline Values sequenceProbabilityAdherence(const Array& a) {
  int nZero = 0, nOne = 0, zeroBad = 0, oneBad = 0;
  for (const int s : residueStarts(a)) {
    for (int k = 0; k < 28; ++k) {
      const float v = a.seqProb[s][k];
      if (std::isnan(v)) continue;
      const bool is = a.resName[s] == tables::STANDARD_POLYMER_RESIDUES[k];
      if (v == 0) { ++nZero; zeroBad += is; }
      if (v == 1) { ++nOne; oneBad += !is; }
    }
  }
  return {{"zero_adherence", nZero ? 1.0 - (double)zeroBad / nZero : NAN},
          {"one_adherence", nOne ? 1.0 - (double)oneBad / nOne : NAN},
          {"n_zero_conditions", (double)nZero}, {"n_zero_violations", (double)zeroBad},
          {"n_one_conditions", (double)nOne}, {"n_one_violations", (double)oneBad}};
}

/** Over the PROPOSED mapping for mismatches, and the grafted tokens for the unmapped count. */
inline Values unindexedInsertionMapping(const Array& a, const Inputs& in, const Insertion& proposed) {
  std::vector<int> tokens;
  if (in.condIndex) {
    for (int tk = 0; tk < in.nTokens; ++tk) if (tokenIsUnindexed(in.condIndex, tk)) tokens.push_back(tk);
  }
  if (tokens.empty()) return {{"n_unmapped_tokens", 0.0}, {"n_sequence_mismatches", 0.0}};
  std::set<int> mapped;
  for (int i = 0; i < a.n; ++i) if (a.uii[i]) mapped.insert(a.tokenId[i]);
  std::map<int, std::string> generated;
  for (const int s : tokenStarts(a)) generated[a.tokenId[s]] = a.resName[s];
  std::map<int, int> target;
  const size_t nProp = std::min(proposed.source.size(), proposed.target.size());
  for (size_t k = 0; k < nProp; ++k) {
    if (proposed.target[k] >= 0) target[proposed.source[k]] = proposed.target[k];
  }
  int mismatches = 0;
  for (const int u : tokens) {
    if (u < 0 || (size_t)u >= in.seq.size() / 2 || (size_t)u >= in.resName.size() / 2) {
      throw std::out_of_range("rfd4p::metrics::unindexedInsertionMapping: token index out of range");
    }
    if (unpackString(&in.seq[(size_t)u * 2], 2) == MASKED) continue;
    const auto t = target.find(u);
    const auto g = t == target.end() ? generated.end() : generated.find(t->second);
    if (g == generated.end() || g->second != unpackString(&in.resName[(size_t)u * 2], 2)) ++mismatches;
  }
  return {{"n_unmapped_tokens", (double)tokens.size() - (double)mapped.size()},
          {"n_sequence_mismatches", (double)mismatches}};
}

namespace cell_simd {

enum class Tier : int {
  Scalar = 0,
  Avx2 = 1,
  Avx512F = 2,
};

// Runtime tier cap for testing/benchmarking; hardware CPUID checks remain strictly enforced.
inline std::atomic<int>& tierCapRef() noexcept {
  static std::atomic<int> cap{(int)Tier::Avx512F};
  return cap;
}

inline void setTierCap(Tier cap) noexcept {
  int v = (int)cap;
  if (v < (int)Tier::Scalar) v = (int)Tier::Scalar;
  if (v > (int)Tier::Avx512F) v = (int)Tier::Avx512F;
  tierCapRef().store(v, std::memory_order_relaxed);
}

inline Tier detectedHardwareTier() noexcept {
#if RFD4P_METRICS_X86_AVX512
  if (lf::detail::hasAvx512F()) return Tier::Avx512F;
#endif
#if RFD4P_METRICS_X86_AVX2
  if (lf::detail::hasAvx2()) return Tier::Avx2;
#endif
  return Tier::Scalar;
}

inline Tier activeTier() noexcept {
  static const Tier hw = detectedHardwareTier();
  const int cap = tierCapRef().load(std::memory_order_relaxed);
  return (Tier)((int)hw < cap ? (int)hw : cap);
}

inline const char* tierName(Tier t) noexcept {
  switch (t) {
    case Tier::Avx512F: return "AVX-512F";
    case Tier::Avx2: return "AVX2";
    default: return "scalar";
  }
}

inline const char* activeTierName() noexcept {
  return tierName(activeTier());
}

inline void clashScreenSlabScalar(float ux, float uy, float uz, int uOrig, uint8_t uCrd,
                                  const float* px, const float* py, const float* pz,
                                  const int* origIdx, const uint8_t* sCrd,
                                  int sb, int se, float thresh2Screen,
                                  std::vector<std::pair<int, int>>& candPairs) {
  for (int j = sb; j < se; ++j) {
    const float dx = ux - px[j];
    const float dy = uy - py[j];
    const float dz = uz - pz[j];
    const float s = (dx * dx + dy * dy) + dz * dz;
    if (s <= thresh2Screen && !(uCrd & sCrd[j])) {
      candPairs.emplace_back(uOrig, origIdx[j]);
    }
  }
}

inline void clashScreenDenseScalar(int nx, int ny, int nz,
                                   const int* cellOff, const uint8_t* cellHasFree,
                                   const float* px, const float* py, const float* pz,
                                   const int* origIdx, const uint8_t* sCrd,
                                   float thresh2Screen,
                                   std::vector<std::pair<int, int>>& candPairs) {
  for (int x = 0; x < nx; ++x) {
    for (int y = 0; y < ny; ++y) {
      const int rowBase = (x * ny + y) * nz;
      if (cellOff[rowBase] == cellOff[rowBase + nz]) continue;
      for (int z = 0; z < nz; ++z) {
        const int c = rowBase + z;
        const int beg = cellOff[c], end = cellOff[c + 1];
        if (beg == end) continue;
        const int zLo = z > 0 ? z - 1 : 0;
        const int zHi = z + 1 < nz ? z + 1 : nz - 1;
        const int z1End = (z + 1 < nz) ? cellOff[c + 2] : end;
        const uint8_t z1HasFree = (uint8_t)(cellHasFree[c] | (z + 1 < nz ? cellHasFree[c + 1] : 0));

        int sBeg[4], sEnd[4];
        uint8_t sFree[4];
        int nSlabs = 0;
        auto addSlab = [&](int rx, int ry) {
          const int r = (rx * ny + ry) * nz;
          const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
          if (sb < se) {
            uint8_t hf = 0;
            for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
            sBeg[nSlabs] = sb;
            sEnd[nSlabs] = se;
            sFree[nSlabs] = hf;
            ++nSlabs;
          }
        };
        if (y + 1 < ny) addSlab(x, y + 1);
        if (x + 1 < nx) {
          if (y > 0) addSlab(x + 1, y - 1);
          addSlab(x + 1, y);
          if (y + 1 < ny) addSlab(x + 1, y + 1);
        }

        for (int p = beg; p < end; ++p) {
          const float ux = px[p], uy = py[p], uz = pz[p];
          const int uOrig = origIdx[p];
          const uint8_t uCrd = sCrd[p];
          if (p + 1 < z1End && (!uCrd || z1HasFree)) {
            clashScreenSlabScalar(ux, uy, uz, uOrig, uCrd, px, py, pz, origIdx, sCrd,
                                  p + 1, z1End, thresh2Screen, candPairs);
          }
          for (int k = 0; k < nSlabs; ++k) {
            if (!uCrd || sFree[k]) {
              clashScreenSlabScalar(ux, uy, uz, uOrig, uCrd, px, py, pz, origIdx, sCrd,
                                    sBeg[k], sEnd[k], thresh2Screen, candPairs);
            }
          }
        }
      }
    }
  }
}

#if RFD4P_METRICS_X86_AVX2
__attribute__((target("avx2"), always_inline)) inline void clashScreenSlabAvx2Impl(
    __m256 vux, __m256 vuy, __m256 vuz, __m256 vThresh2, int uOrig, uint8_t uCrd,
    const float* px, const float* py, const float* pz,
    const int* origIdx, const uint8_t* sCrd,
    int sb, int se, std::vector<std::pair<int, int>>& candPairs) {
  for (int j = sb; j < se; j += 8) {
    const int rem = se - j;
    const uint32_t valid = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);
    const __m256 dx = _mm256_sub_ps(vux, _mm256_loadu_ps(px + j));
    const __m256 dy = _mm256_sub_ps(vuy, _mm256_loadu_ps(py + j));
    const __m256 dz = _mm256_sub_ps(vuz, _mm256_loadu_ps(pz + j));
    const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                   _mm256_mul_ps(dz, dz));
    uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s, vThresh2, _CMP_LE_OQ)) & valid;
    while (m) {
      const int bit = __builtin_ctz(m);
      m &= m - 1u;
      const int q = j + bit;
      if (!(uCrd & sCrd[q])) candPairs.emplace_back(uOrig, origIdx[q]);
    }
  }
}

__attribute__((target("avx2"), noinline)) inline void clashScreenCellPairAvx2(
    const float* px, const float* py, const float* pz,
    const int* origIdx, const uint8_t* sCrd,
    int uBeg, int uEnd, int vBeg, int vEnd, bool sameCell, float thresh2Screen,
    std::vector<std::pair<int, int>>& candPairs) {
  const __m256 vThresh2 = _mm256_set1_ps(thresh2Screen);
  for (int p = uBeg; p < uEnd; ++p) {
    const int sb = sameCell ? (p + 1) : vBeg;
    if (sb >= vEnd) continue;
    clashScreenSlabAvx2Impl(_mm256_set1_ps(px[p]), _mm256_set1_ps(py[p]), _mm256_set1_ps(pz[p]),
                            vThresh2, origIdx[p], sCrd[p], px, py, pz, origIdx, sCrd, sb, vEnd, candPairs);
  }
}

__attribute__((target("avx2"), noinline)) inline void clashScreenDenseAvx2(
    int nx, int ny, int nz,
    const int* cellOff, const uint8_t* cellHasFree,
    const float* px, const float* py, const float* pz,
    const int* origIdx, const uint8_t* sCrd,
    float thresh2Screen,
    std::vector<std::pair<int, int>>& candPairs) {
  const __m256 vThresh2 = _mm256_set1_ps(thresh2Screen);
  for (int x = 0; x < nx; ++x) {
    for (int y = 0; y < ny; ++y) {
      const int rowBase = (x * ny + y) * nz;
      if (cellOff[rowBase] == cellOff[rowBase + nz]) continue;
      for (int z = 0; z < nz; ++z) {
        const int c = rowBase + z;
        const int beg = cellOff[c], end = cellOff[c + 1];
        if (beg == end) continue;
        const int zLo = z > 0 ? z - 1 : 0;
        const int zHi = z + 1 < nz ? z + 1 : nz - 1;
        const int z1End = (z + 1 < nz) ? cellOff[c + 2] : end;
        const uint8_t z1HasFree = (uint8_t)(cellHasFree[c] | (z + 1 < nz ? cellHasFree[c + 1] : 0));

        int sBeg[4], sEnd[4];
        uint8_t sFree[4];
        int nSlabs = 0;
        if (y + 1 < ny) {
          const int r = (x * ny + (y + 1)) * nz;
          const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
          if (sb < se) {
            uint8_t hf = 0;
            for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
            sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
          }
        }
        if (x + 1 < nx) {
          if (y > 0) {
            const int r = ((x + 1) * ny + (y - 1)) * nz;
            const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
            if (sb < se) {
              uint8_t hf = 0;
              for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
              sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
            }
          }
          {
            const int r = ((x + 1) * ny + y) * nz;
            const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
            if (sb < se) {
              uint8_t hf = 0;
              for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
              sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
            }
          }
          if (y + 1 < ny) {
            const int r = ((x + 1) * ny + (y + 1)) * nz;
            const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
            if (sb < se) {
              uint8_t hf = 0;
              for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
              sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
            }
          }
        }

        for (int p = beg; p < end; ++p) {
          const __m256 vux = _mm256_set1_ps(px[p]);
          const __m256 vuy = _mm256_set1_ps(py[p]);
          const __m256 vuz = _mm256_set1_ps(pz[p]);
          const int uOrig = origIdx[p];
          const uint8_t uCrd = sCrd[p];
          if (p + 1 < z1End && (!uCrd || z1HasFree)) {
            clashScreenSlabAvx2Impl(vux, vuy, vuz, vThresh2, uOrig, uCrd, px, py, pz, origIdx, sCrd,
                                    p + 1, z1End, candPairs);
          }
          for (int k = 0; k < nSlabs; ++k) {
            if (!uCrd || sFree[k]) {
              clashScreenSlabAvx2Impl(vux, vuy, vuz, vThresh2, uOrig, uCrd, px, py, pz, origIdx, sCrd,
                                      sBeg[k], sEnd[k], candPairs);
            }
          }
        }
      }
    }
  }
}
#endif

#if RFD4P_METRICS_X86_AVX512
__attribute__((target("avx512f"), always_inline)) inline void clashScreenSlabAvx512Impl(
    float ux, float uy, float uz, float thresh2Screen,
    __m512 vux, __m512 vuy, __m512 vuz, __m512 vThresh2, int uOrig, uint8_t uCrd,
    const float* px, const float* py, const float* pz,
    const int* origIdx, const uint8_t* sCrd,
    int sb, int se, std::vector<std::pair<int, int>>& candPairs) {
  int j = sb;
  for (; j + 8 < se; j += 16) {
    const int rem = se - j;
    const uint32_t valid = rem >= 16 ? 0xFFFFu : ((1u << rem) - 1u);
    const __m512 dx = _mm512_sub_ps(vux, _mm512_loadu_ps(px + j));
    const __m512 dy = _mm512_sub_ps(vuy, _mm512_loadu_ps(py + j));
    const __m512 dz = _mm512_sub_ps(vuz, _mm512_loadu_ps(pz + j));
    const __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)),
                                   _mm512_mul_ps(dz, dz));
    uint32_t m = (uint32_t)_mm512_cmp_ps_mask(s, vThresh2, _CMP_LE_OQ) & valid;
    while (m) {
      const int bit = __builtin_ctz(m);
      m &= m - 1u;
      const int q = j + bit;
      if (!(uCrd & sCrd[q])) candPairs.emplace_back(uOrig, origIdx[q]);
    }
  }
  if (j < se) {
    const int rem = se - j;
    const uint32_t valid = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);
    const __m256 dx = _mm256_sub_ps(_mm256_set1_ps(ux), _mm256_loadu_ps(px + j));
    const __m256 dy = _mm256_sub_ps(_mm256_set1_ps(uy), _mm256_loadu_ps(py + j));
    const __m256 dz = _mm256_sub_ps(_mm256_set1_ps(uz), _mm256_loadu_ps(pz + j));
    const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                   _mm256_mul_ps(dz, dz));
    uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s, _mm256_set1_ps(thresh2Screen), _CMP_LE_OQ)) & valid;
    while (m) {
      const int bit = __builtin_ctz(m);
      m &= m - 1u;
      const int q = j + bit;
      if (!(uCrd & sCrd[q])) candPairs.emplace_back(uOrig, origIdx[q]);
    }
  }
}

__attribute__((target("avx512f"), noinline)) inline void clashScreenCellPairAvx512(
    const float* px, const float* py, const float* pz,
    const int* origIdx, const uint8_t* sCrd,
    int uBeg, int uEnd, int vBeg, int vEnd, bool sameCell, float thresh2Screen,
    std::vector<std::pair<int, int>>& candPairs) {
  const __m512 vThresh2 = _mm512_set1_ps(thresh2Screen);
  for (int p = uBeg; p < uEnd; ++p) {
    const int sb = sameCell ? (p + 1) : vBeg;
    if (sb >= vEnd) continue;
    clashScreenSlabAvx512Impl(px[p], py[p], pz[p], thresh2Screen,
                              _mm512_set1_ps(px[p]), _mm512_set1_ps(py[p]), _mm512_set1_ps(pz[p]),
                              vThresh2, origIdx[p], sCrd[p], px, py, pz, origIdx, sCrd, sb, vEnd, candPairs);
  }
}

__attribute__((target("avx512f"), noinline)) inline void clashScreenDenseAvx512(
    int nx, int ny, int nz,
    const int* cellOff, const uint8_t* cellHasFree,
    const float* px, const float* py, const float* pz,
    const int* origIdx, const uint8_t* sCrd,
    float thresh2Screen,
    std::vector<std::pair<int, int>>& candPairs) {
  const __m512 vThresh2 = _mm512_set1_ps(thresh2Screen);
  for (int x = 0; x < nx; ++x) {
    for (int y = 0; y < ny; ++y) {
      const int rowBase = (x * ny + y) * nz;
      if (cellOff[rowBase] == cellOff[rowBase + nz]) continue;
      for (int z = 0; z < nz; ++z) {
        const int c = rowBase + z;
        const int beg = cellOff[c], end = cellOff[c + 1];
        if (beg == end) continue;
        const int zLo = z > 0 ? z - 1 : 0;
        const int zHi = z + 1 < nz ? z + 1 : nz - 1;
        const int z1End = (z + 1 < nz) ? cellOff[c + 2] : end;
        const uint8_t z1HasFree = (uint8_t)(cellHasFree[c] | (z + 1 < nz ? cellHasFree[c + 1] : 0));

        int sBeg[4], sEnd[4];
        uint8_t sFree[4];
        int nSlabs = 0;
        if (y + 1 < ny) {
          const int r = (x * ny + (y + 1)) * nz;
          const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
          if (sb < se) {
            uint8_t hf = 0;
            for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
            sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
          }
        }
        if (x + 1 < nx) {
          if (y > 0) {
            const int r = ((x + 1) * ny + (y - 1)) * nz;
            const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
            if (sb < se) {
              uint8_t hf = 0;
              for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
              sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
            }
          }
          {
            const int r = ((x + 1) * ny + y) * nz;
            const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
            if (sb < se) {
              uint8_t hf = 0;
              for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
              sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
            }
          }
          if (y + 1 < ny) {
            const int r = ((x + 1) * ny + (y + 1)) * nz;
            const int sb = cellOff[r + zLo], se = cellOff[r + zHi + 1];
            if (sb < se) {
              uint8_t hf = 0;
              for (int zz = zLo; zz <= zHi; ++zz) hf |= cellHasFree[r + zz];
              sBeg[nSlabs] = sb; sEnd[nSlabs] = se; sFree[nSlabs] = hf; ++nSlabs;
            }
          }
        }

        for (int p = beg; p < end; ++p) {
          const float ux = px[p], uy = py[p], uz = pz[p];
          const __m512 vux = _mm512_set1_ps(ux);
          const __m512 vuy = _mm512_set1_ps(uy);
          const __m512 vuz = _mm512_set1_ps(uz);
          const int uOrig = origIdx[p];
          const uint8_t uCrd = sCrd[p];
          if (p + 1 < z1End && (!uCrd || z1HasFree)) {
            clashScreenSlabAvx512Impl(ux, uy, uz, thresh2Screen, vux, vuy, vuz, vThresh2, uOrig, uCrd,
                                      px, py, pz, origIdx, sCrd, p + 1, z1End, candPairs);
          }
          for (int k = 0; k < nSlabs; ++k) {
            if (!uCrd || sFree[k]) {
              clashScreenSlabAvx512Impl(ux, uy, uz, thresh2Screen, vux, vuy, vuz, vThresh2, uOrig, uCrd,
                                        px, py, pz, origIdx, sCrd, sBeg[k], sEnd[k], candPairs);
            }
          }
        }
      }
    }
  }
}
#endif

inline void clashScreenCellPair(Tier tier,
                                const float* px, const float* py, const float* pz,
                                const int* origIdx, const uint8_t* sCrd,
                                int uBeg, int uEnd, int vBeg, int vEnd, bool sameCell,
                                float thresh2Screen,
                                std::vector<std::pair<int, int>>& candPairs) {
#if RFD4P_METRICS_X86_AVX512
  if (tier == Tier::Avx512F) {
    clashScreenCellPairAvx512(px, py, pz, origIdx, sCrd, uBeg, uEnd, vBeg, vEnd, sameCell, thresh2Screen, candPairs);
    return;
  }
#endif
#if RFD4P_METRICS_X86_AVX2
  if (tier == Tier::Avx2) {
    clashScreenCellPairAvx2(px, py, pz, origIdx, sCrd, uBeg, uEnd, vBeg, vEnd, sameCell, thresh2Screen, candPairs);
    return;
  }
#endif
  (void)tier;
  for (int p = uBeg; p < uEnd; ++p) {
    const int sb = sameCell ? (p + 1) : vBeg;
    if (sb >= vEnd) continue;
    clashScreenSlabScalar(px[p], py[p], pz[p], origIdx[p], sCrd[p], px, py, pz, origIdx, sCrd,
                          sb, vEnd, thresh2Screen, candPairs);
  }
}

inline void clashScreenDense(Tier tier, int nx, int ny, int nz,
                             const int* cellOff, const uint8_t* cellHasFree,
                             const float* px, const float* py, const float* pz,
                             const int* origIdx, const uint8_t* sCrd,
                             float thresh2Screen,
                             std::vector<std::pair<int, int>>& candPairs) {
#if RFD4P_METRICS_X86_AVX512
  if (tier == Tier::Avx512F) {
    clashScreenDenseAvx512(nx, ny, nz, cellOff, cellHasFree, px, py, pz, origIdx, sCrd, thresh2Screen, candPairs);
    return;
  }
#endif
#if RFD4P_METRICS_X86_AVX2
  if (tier == Tier::Avx2) {
    clashScreenDenseAvx2(nx, ny, nz, cellOff, cellHasFree, px, py, pz, origIdx, sCrd, thresh2Screen, candPairs);
    return;
  }
#endif
  (void)tier;
  clashScreenDenseScalar(nx, ny, nz, cellOff, cellHasFree, px, py, pz, origIdx, sCrd, thresh2Screen, candPairs);
}

// ---- SpatialGrid3D SIMD slab screeners (hotspotObedience & maskRegionsWithContacts) ----

inline bool limitSlabScalar(float qx, float qy, float qz,
                            const float* px, const float* py, const float* pz,
                            const uint32_t* items, uint32_t sb, uint32_t se,
                            float defIn2, float screen2,
                            std::vector<uint32_t>& boundHits) {
  for (uint32_t j = sb; j < se; ++j) {
    const float dx = qx - px[j], dy = qy - py[j], dz = qz - pz[j];
    const float s = (dx * dx + dy * dy) + dz * dz;
    if (s < defIn2) return true;
    if (s <= screen2) boundHits.push_back(items[j]);
  }
  return false;
}

inline int bandSlabScalar(float qx, float qy, float qz,
                          const float* px, const float* py, const float* pz,
                          const uint32_t* items, uint32_t sb, uint32_t se,
                          float minScr2, float maxScr2, float minDef2, float maxDef2, bool hasDefIn,
                          std::vector<uint32_t>& boundHits) {
  int defCount = 0;
  for (uint32_t j = sb; j < se; ++j) {
    const float dx = px[j] - qx, dy = py[j] - qy, dz = pz[j] - qz;
    const float s = (dx * dx + dy * dy) + dz * dz;
    if (s <= maxScr2 && s >= minScr2) {
      if (hasDefIn && s < maxDef2 && s > minDef2) {
        ++defCount;
      } else {
        boundHits.push_back(items[j]);
      }
    }
  }
  return defCount;
}

#if RFD4P_METRICS_X86_AVX2
__attribute__((target("avx2"), always_inline)) inline bool limitSlabAvx2Impl(
    __m256 vqx, __m256 vqy, __m256 vqz, __m256 vDef, __m256 vScr,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    std::vector<uint32_t>& boundHits) {
  for (uint32_t j = sb; j < se; j += 8) {
    const uint32_t rem = se - j;
    const uint32_t valid = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);
    const __m256 dx = _mm256_sub_ps(vqx, _mm256_loadu_ps(px + j));
    const __m256 dy = _mm256_sub_ps(vqy, _mm256_loadu_ps(py + j));
    const __m256 dz = _mm256_sub_ps(vqz, _mm256_loadu_ps(pz + j));
    const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                   _mm256_mul_ps(dz, dz));
    const uint32_t defM = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s, vDef, _CMP_LT_OQ)) & valid;
    if (defM) return true;
    uint32_t scrM = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s, vScr, _CMP_LE_OQ)) & valid;
    while (scrM) {
      const int bit = __builtin_ctz(scrM);
      scrM &= scrM - 1u;
      boundHits.push_back(items[j + (uint32_t)bit]);
    }
  }
  return false;
}

__attribute__((target("avx2"), noinline)) inline bool limitDenseAvx2(
    float qx, float qy, float qz,
    int xLo, int xHi, int yLo, int yHi, int zLo, int zHi, int ny, int nz,
    const uint32_t* denseOff, const float* px, const float* py, const float* pz,
    const uint32_t* items, float defIn2, float screen2,
    std::vector<uint32_t>& boundHits) {
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  const __m256 vDef = _mm256_set1_ps(defIn2), vScr = _mm256_set1_ps(screen2);
  for (int x = xLo; x <= xHi; ++x) {
    for (int y = yLo; y <= yHi; ++y) {
      const int r = (x * ny + y) * nz;
      const uint32_t sb = denseOff[r + zLo], se = denseOff[r + zHi + 1];
      if (sb < se && limitSlabAvx2Impl(vqx, vqy, vqz, vDef, vScr, px, py, pz, items, sb, se, boundHits)) {
        return true;
      }
    }
  }
  return false;
}

__attribute__((target("avx2"), noinline)) inline bool limitSlabAvx2(
    float qx, float qy, float qz,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    float defIn2, float screen2, std::vector<uint32_t>& boundHits) {
  return limitSlabAvx2Impl(_mm256_set1_ps(qx), _mm256_set1_ps(qy), _mm256_set1_ps(qz),
                           _mm256_set1_ps(defIn2), _mm256_set1_ps(screen2),
                           px, py, pz, items, sb, se, boundHits);
}

__attribute__((target("avx2"), always_inline)) inline int bandSlabAvx2Impl(
    __m256 vqx, __m256 vqy, __m256 vqz,
    __m256 vMinScr, __m256 vMaxScr, __m256 vMinDef, __m256 vMaxDef, bool hasDefIn,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    std::vector<uint32_t>& boundHits) {
  int defCount = 0;
  for (uint32_t j = sb; j < se; j += 8) {
    const uint32_t rem = se - j;
    const uint32_t valid = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);
    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(px + j), vqx);
    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(py + j), vqy);
    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(pz + j), vqz);
    const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                   _mm256_mul_ps(dz, dz));
    const __m256 cScr = _mm256_and_ps(_mm256_cmp_ps(s, vMaxScr, _CMP_LE_OQ),
                                      _mm256_cmp_ps(s, vMinScr, _CMP_GE_OQ));
    const uint32_t scrM = (uint32_t)_mm256_movemask_ps(cScr) & valid;
    if (!scrM) continue;
    uint32_t defM = 0;
    if (hasDefIn) {
      const __m256 cDef = _mm256_and_ps(_mm256_cmp_ps(s, vMaxDef, _CMP_LT_OQ),
                                        _mm256_cmp_ps(s, vMinDef, _CMP_GT_OQ));
      defM = (uint32_t)_mm256_movemask_ps(cDef) & scrM;
      defCount += (int)lf::detail::POPCNT8_LUT[defM];
    }
    uint32_t bndM = scrM & ~defM;
    while (bndM) {
      const int bit = __builtin_ctz(bndM);
      bndM &= bndM - 1u;
      boundHits.push_back(items[j + (uint32_t)bit]);
    }
  }
  return defCount;
}

__attribute__((target("avx2"), noinline)) inline int bandDenseAvx2(
    float qx, float qy, float qz,
    int xLo, int xHi, int yLo, int yHi, int zLo, int zHi, int ny, int nz,
    const uint32_t* denseOff, const float* px, const float* py, const float* pz,
    const uint32_t* items,
    float minScr2, float maxScr2, float minDef2, float maxDef2, bool hasDefIn,
    std::vector<uint32_t>& boundHits) {
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  const __m256 vMinScr = _mm256_set1_ps(minScr2), vMaxScr = _mm256_set1_ps(maxScr2);
  const __m256 vMinDef = _mm256_set1_ps(minDef2), vMaxDef = _mm256_set1_ps(maxDef2);
  int defCount = 0;
  for (int x = xLo; x <= xHi; ++x) {
    for (int y = yLo; y <= yHi; ++y) {
      const int r = (x * ny + y) * nz;
      const uint32_t sb = denseOff[r + zLo], se = denseOff[r + zHi + 1];
      if (sb < se) {
        defCount += bandSlabAvx2Impl(vqx, vqy, vqz, vMinScr, vMaxScr, vMinDef, vMaxDef, hasDefIn,
                                     px, py, pz, items, sb, se, boundHits);
      }
    }
  }
  return defCount;
}

__attribute__((target("avx2"), noinline)) inline int bandSlabAvx2(
    float qx, float qy, float qz,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    float minScr2, float maxScr2, float minDef2, float maxDef2, bool hasDefIn,
    std::vector<uint32_t>& boundHits) {
  return bandSlabAvx2Impl(_mm256_set1_ps(qx), _mm256_set1_ps(qy), _mm256_set1_ps(qz),
                          _mm256_set1_ps(minScr2), _mm256_set1_ps(maxScr2),
                          _mm256_set1_ps(minDef2), _mm256_set1_ps(maxDef2), hasDefIn,
                          px, py, pz, items, sb, se, boundHits);
}
#endif

#if RFD4P_METRICS_X86_AVX512
__attribute__((target("avx512f"), always_inline)) inline bool limitSlabAvx512Impl(
    float qx, float qy, float qz, float defIn2, float screen2,
    __m512 vqx, __m512 vqy, __m512 vqz, __m512 vDef, __m512 vScr,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    std::vector<uint32_t>& boundHits) {
  uint32_t j = sb;
  for (; j + 8 < se; j += 16) {
    const uint32_t rem = se - j;
    const uint32_t valid = rem >= 16 ? 0xFFFFu : ((1u << rem) - 1u);
    const __m512 dx = _mm512_sub_ps(vqx, _mm512_loadu_ps(px + j));
    const __m512 dy = _mm512_sub_ps(vqy, _mm512_loadu_ps(py + j));
    const __m512 dz = _mm512_sub_ps(vqz, _mm512_loadu_ps(pz + j));
    const __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)),
                                   _mm512_mul_ps(dz, dz));
    const uint32_t defM = (uint32_t)_mm512_cmp_ps_mask(s, vDef, _CMP_LT_OQ) & valid;
    if (defM) return true;
    uint32_t scrM = (uint32_t)_mm512_cmp_ps_mask(s, vScr, _CMP_LE_OQ) & valid;
    while (scrM) {
      const int bit = __builtin_ctz(scrM);
      scrM &= scrM - 1u;
      boundHits.push_back(items[j + (uint32_t)bit]);
    }
  }
  if (j < se) {
    const uint32_t rem = se - j;
    const uint32_t valid = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);
    const __m256 dx = _mm256_sub_ps(_mm256_set1_ps(qx), _mm256_loadu_ps(px + j));
    const __m256 dy = _mm256_sub_ps(_mm256_set1_ps(qy), _mm256_loadu_ps(py + j));
    const __m256 dz = _mm256_sub_ps(_mm256_set1_ps(qz), _mm256_loadu_ps(pz + j));
    const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                   _mm256_mul_ps(dz, dz));
    const uint32_t defM = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s, _mm256_set1_ps(defIn2), _CMP_LT_OQ)) & valid;
    if (defM) return true;
    uint32_t scrM = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(s, _mm256_set1_ps(screen2), _CMP_LE_OQ)) & valid;
    while (scrM) {
      const int bit = __builtin_ctz(scrM);
      scrM &= scrM - 1u;
      boundHits.push_back(items[j + (uint32_t)bit]);
    }
  }
  return false;
}

__attribute__((target("avx512f"), noinline)) inline bool limitDenseAvx512(
    float qx, float qy, float qz,
    int xLo, int xHi, int yLo, int yHi, int zLo, int zHi, int ny, int nz,
    const uint32_t* denseOff, const float* px, const float* py, const float* pz,
    const uint32_t* items, float defIn2, float screen2,
    std::vector<uint32_t>& boundHits) {
  const __m512 vqx = _mm512_set1_ps(qx), vqy = _mm512_set1_ps(qy), vqz = _mm512_set1_ps(qz);
  const __m512 vDef = _mm512_set1_ps(defIn2), vScr = _mm512_set1_ps(screen2);
  for (int x = xLo; x <= xHi; ++x) {
    for (int y = yLo; y <= yHi; ++y) {
      const int r = (x * ny + y) * nz;
      const uint32_t sb = denseOff[r + zLo], se = denseOff[r + zHi + 1];
      if (sb < se && limitSlabAvx512Impl(qx, qy, qz, defIn2, screen2, vqx, vqy, vqz, vDef, vScr,
                                         px, py, pz, items, sb, se, boundHits)) {
        return true;
      }
    }
  }
  return false;
}

__attribute__((target("avx512f"), noinline)) inline bool limitSlabAvx512(
    float qx, float qy, float qz,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    float defIn2, float screen2, std::vector<uint32_t>& boundHits) {
  return limitSlabAvx512Impl(qx, qy, qz, defIn2, screen2,
                             _mm512_set1_ps(qx), _mm512_set1_ps(qy), _mm512_set1_ps(qz),
                             _mm512_set1_ps(defIn2), _mm512_set1_ps(screen2),
                             px, py, pz, items, sb, se, boundHits);
}

__attribute__((target("avx512f"), always_inline)) inline int bandSlabAvx512Impl(
    float qx, float qy, float qz, float minScr2, float maxScr2, float minDef2, float maxDef2,
    __m512 vqx, __m512 vqy, __m512 vqz,
    __m512 vMinScr, __m512 vMaxScr, __m512 vMinDef, __m512 vMaxDef, bool hasDefIn,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    std::vector<uint32_t>& boundHits) {
  int defCount = 0;
  uint32_t j = sb;
  for (; j + 8 < se; j += 16) {
    const uint32_t rem = se - j;
    const uint32_t valid = rem >= 16 ? 0xFFFFu : ((1u << rem) - 1u);
    const __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(px + j), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(py + j), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(pz + j), vqz);
    const __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy)),
                                   _mm512_mul_ps(dz, dz));
    const uint32_t scrM = (uint32_t)(_mm512_cmp_ps_mask(s, vMaxScr, _CMP_LE_OQ) &
                                     _mm512_cmp_ps_mask(s, vMinScr, _CMP_GE_OQ)) & valid;
    if (!scrM) continue;
    uint32_t defM = 0;
    if (hasDefIn) {
      defM = (uint32_t)(_mm512_cmp_ps_mask(s, vMaxDef, _CMP_LT_OQ) &
                        _mm512_cmp_ps_mask(s, vMinDef, _CMP_GT_OQ)) & scrM;
      defCount += (int)lf::detail::POPCNT8_LUT[defM & 0xFFu] +
                  (int)lf::detail::POPCNT8_LUT[defM >> 8];
    }
    uint32_t bndM = scrM & ~defM;
    while (bndM) {
      const int bit = __builtin_ctz(bndM);
      bndM &= bndM - 1u;
      boundHits.push_back(items[j + (uint32_t)bit]);
    }
  }
  if (j < se) {
    const uint32_t rem = se - j;
    const uint32_t valid = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);
    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(px + j), _mm256_set1_ps(qx));
    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(py + j), _mm256_set1_ps(qy));
    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(pz + j), _mm256_set1_ps(qz));
    const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                   _mm256_mul_ps(dz, dz));
    const __m256 cScr = _mm256_and_ps(_mm256_cmp_ps(s, _mm256_set1_ps(maxScr2), _CMP_LE_OQ),
                                      _mm256_cmp_ps(s, _mm256_set1_ps(minScr2), _CMP_GE_OQ));
    const uint32_t scrM = (uint32_t)_mm256_movemask_ps(cScr) & valid;
    if (scrM) {
      uint32_t defM = 0;
      if (hasDefIn) {
        const __m256 cDef = _mm256_and_ps(_mm256_cmp_ps(s, _mm256_set1_ps(maxDef2), _CMP_LT_OQ),
                                          _mm256_cmp_ps(s, _mm256_set1_ps(minDef2), _CMP_GT_OQ));
        defM = (uint32_t)_mm256_movemask_ps(cDef) & scrM;
        defCount += (int)lf::detail::POPCNT8_LUT[defM];
      }
      uint32_t bndM = scrM & ~defM;
      while (bndM) {
        const int bit = __builtin_ctz(bndM);
        bndM &= bndM - 1u;
        boundHits.push_back(items[j + (uint32_t)bit]);
      }
    }
  }
  return defCount;
}

__attribute__((target("avx512f"), noinline)) inline int bandDenseAvx512(
    float qx, float qy, float qz,
    int xLo, int xHi, int yLo, int yHi, int zLo, int zHi, int ny, int nz,
    const uint32_t* denseOff, const float* px, const float* py, const float* pz,
    const uint32_t* items,
    float minScr2, float maxScr2, float minDef2, float maxDef2, bool hasDefIn,
    std::vector<uint32_t>& boundHits) {
  const __m512 vqx = _mm512_set1_ps(qx), vqy = _mm512_set1_ps(qy), vqz = _mm512_set1_ps(qz);
  const __m512 vMinScr = _mm512_set1_ps(minScr2), vMaxScr = _mm512_set1_ps(maxScr2);
  const __m512 vMinDef = _mm512_set1_ps(minDef2), vMaxDef = _mm512_set1_ps(maxDef2);
  int defCount = 0;
  for (int x = xLo; x <= xHi; ++x) {
    for (int y = yLo; y <= yHi; ++y) {
      const int r = (x * ny + y) * nz;
      const uint32_t sb = denseOff[r + zLo], se = denseOff[r + zHi + 1];
      if (sb < se) {
        defCount += bandSlabAvx512Impl(qx, qy, qz, minScr2, maxScr2, minDef2, maxDef2,
                                       vqx, vqy, vqz, vMinScr, vMaxScr, vMinDef, vMaxDef, hasDefIn,
                                       px, py, pz, items, sb, se, boundHits);
      }
    }
  }
  return defCount;
}

__attribute__((target("avx512f"), noinline)) inline int bandSlabAvx512(
    float qx, float qy, float qz,
    const float* px, const float* py, const float* pz,
    const uint32_t* items, uint32_t sb, uint32_t se,
    float minScr2, float maxScr2, float minDef2, float maxDef2, bool hasDefIn,
    std::vector<uint32_t>& boundHits) {
  return bandSlabAvx512Impl(qx, qy, qz, minScr2, maxScr2, minDef2, maxDef2,
                            _mm512_set1_ps(qx), _mm512_set1_ps(qy), _mm512_set1_ps(qz),
                            _mm512_set1_ps(minScr2), _mm512_set1_ps(maxScr2),
                            _mm512_set1_ps(minDef2), _mm512_set1_ps(maxDef2), hasDefIn,
                            px, py, pz, items, sb, se, boundHits);
}
#endif

}  // namespace cell_simd

inline Values clashMetrics(const Array& a, double threshold = 1.5) {
  const int n = a.n;
  const char* names[] = {"intra_residue_polymer", "intra_residue_ligand", "inter_residue_polymer_polymer",
                         "inter_residue_polymer_ligand", "inter_residue_ligand_ligand"};
  if (n <= 0 || !(threshold > 0.0)) {
    const double frac = n <= 0 ? (double)NAN : 0.0;
    Values out = {{"frac_atoms_clashing_1p5A", frac}};
    for (int c = 0; c < 5; ++c) out.push_back({std::string("frac_atoms_clashing_") + names[c] + "_1p5A", frac});
    return out;
  }
  const size_t un = (size_t)n;
  if (a.coord.size() / 3 < un || a.chainIid.size() < un || a.crd.size() < un ||
      a.isPolymer.size() < un || a.resId.size() < un) {
    throw std::out_of_range("rfd4p::metrics::clashMetrics: array column shorter than a.n");
  }

  // Flat open-addressed hash set of directed bond keys (i < j), matching std::set(a.bonds) for checkPair(i < j).
  size_t directedBonds = 0;
  for (const auto& b : a.bonds) {
    if (b.first >= 0 && b.second >= 0 && b.first < b.second) ++directedBonds;
  }
  size_t bCap = 64;
  while (bCap < directedBonds * 2 + 16) bCap <<= 1;
  const size_t bMask = bCap - 1;
  std::vector<uint64_t> bondedKeys;
  if (directedBonds > 0) {
    bondedKeys.assign(bCap, UINT64_MAX);
    for (const auto& b : a.bonds) {
      if (b.first < 0 || b.second < 0 || b.first >= b.second) continue;
      const uint64_t key = ((uint64_t)(uint32_t)b.first << 32) | (uint32_t)b.second;
      size_t s = (size_t)symmetry::detail::mix64(key) & bMask;
      while (bondedKeys[s] != UINT64_MAX && bondedKeys[s] != key) s = (s + 1) & bMask;
      bondedKeys[s] = key;
    }
  }
  auto isBonded = [&](int i, int j) -> bool {
    if (directedBonds == 0) return false;
    const uint64_t key = ((uint64_t)(uint32_t)i << 32) | (uint32_t)j;
    size_t s = (size_t)symmetry::detail::mix64(key) & bMask;
    while (bondedKeys[s] != UINT64_MAX) {
      if (bondedKeys[s] == key) return true;
      s = (s + 1) & bMask;
    }
    return false;
  };

  // Compact integer chainIid IDs so sameRes avoids string compares in the inner loop.
  std::vector<int> chainNum(n);
  {
    std::unordered_map<std::string_view, int> chMap;
    chMap.reserve(32);
    for (int i = 0; i < n; ++i) {
      if (i > 0 && a.chainIid[i] == a.chainIid[i - 1]) {
        chainNum[i] = chainNum[i - 1];
      } else {
        auto [it, ins] = chMap.emplace(std::string_view(a.chainIid[i]), (int)chMap.size());
        chainNum[i] = it->second;
      }
    }
  }

  const cell_simd::Tier simdTier = cell_simd::activeTier();
  // Wider cell width on SIMD tiers reduces dense grid size by ~8x and fills 8/16-wide Z-slabs
  // while strictly preserving |floor(x_i * invCell) - floor(x_j * invCell)| <= 1 for all d < threshold.
  const double cellMult = (simdTier != cell_simd::Tier::Scalar) ? 2.0 : 1.0002;
  const double cellW = (std::isfinite(threshold) && threshold < 1e100) ? (threshold * cellMult) : threshold;
  const double invCell = (cellW > 0.0 && std::isfinite(cellW)) ? (1.0 / cellW) : 0.0;

  const float* coord = a.coord.data();
  std::vector<int64_t> cxyz((size_t)n * 3);
  std::vector<uint8_t> finiteMask(n, 0);
  bool fitsPacked = true;
  bool anyOutOfGrid = !(invCell > 0.0 && std::isfinite(invCell));
  int nFinite = 0;
  int64_t minX = INT64_MAX, maxX = INT64_MIN;
  int64_t minY = INT64_MAX, maxY = INT64_MIN;
  int64_t minZ = INT64_MAX, maxZ = INT64_MIN;
  constexpr int64_t PACK_LIM = (1LL << 20) - 2;
  constexpr int64_t PACK_BIAS = 1LL << 20;
  // Strictly below INT64_MAX - 1 so +-1 neighbor offsets in HALF_SHELL cannot overflow int64_t.
  constexpr double CELL_LIM = 4.5e18;
  for (int i = 0; i < n; ++i) {
    const float x = coord[(size_t)i * 3], y = coord[(size_t)i * 3 + 1], z = coord[(size_t)i * 3 + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    finiteMask[i] = 1;
    ++nFinite;
    if (anyOutOfGrid) continue;
    const double fx = std::floor((double)x * invCell);
    const double fy = std::floor((double)y * invCell);
    const double fz = std::floor((double)z * invCell);
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) ||
        std::fabs(fx) > CELL_LIM || std::fabs(fy) > CELL_LIM || std::fabs(fz) > CELL_LIM) {
      anyOutOfGrid = true;
      continue;
    }
    const int64_t cx = (int64_t)fx;
    const int64_t cy = (int64_t)fy;
    const int64_t cz = (int64_t)fz;
    cxyz[(size_t)i * 3 + 0] = cx;
    cxyz[(size_t)i * 3 + 1] = cy;
    cxyz[(size_t)i * 3 + 2] = cz;
    if (cx < minX) minX = cx;
    if (cx > maxX) maxX = cx;
    if (cy < minY) minY = cy;
    if (cy > maxY) maxY = cy;
    if (cz < minZ) minZ = cz;
    if (cz > maxZ) maxZ = cz;
    if (cx < -PACK_LIM || cx > PACK_LIM || cy < -PACK_LIM || cy > PACK_LIM || cz < -PACK_LIM || cz > PACK_LIM) {
      fitsPacked = false;
    }
  }

  // Single-pass 6-bit clash mask (bit 5 = overall, bits 0..4 = categories) using 13 forward half-shell offsets.
  std::vector<uint8_t> clashMask(n, 0);
  const double thresh2Safe = threshold * threshold * 1.0001 + 1e-5;
  const bool canFloatScreen = std::isfinite(thresh2Safe) && thresh2Safe < 1.0e30;
  const float thresh2Screen = canFloatScreen ? (float)(thresh2Safe * 1.002 + 1e-4) : FLT_MAX;
  auto checkPair = [&](int u, int v) {
    const int i = u < v ? u : v;
    const int j = u < v ? v : u;
    if (a.crd[i] && a.crd[j]) return;
    const float dx = coord[(size_t)i * 3] - coord[(size_t)j * 3];
    const float dy = coord[(size_t)i * 3 + 1] - coord[(size_t)j * 3 + 1];
    const float dz = coord[(size_t)i * 3 + 2] - coord[(size_t)j * 3 + 2];
    const float s = (dx * dx + dy * dy) + dz * dz;
    if ((double)s > thresh2Safe) return;
    const float d = (float)std::sqrt((double)s);
    if (!((double)d < threshold)) return;
    if (isBonded(i, j)) return;
    uint8_t bit = 1u << 5;
    const bool pi = a.isPolymer[i], pj = a.isPolymer[j];
    int cat;
    if (chainNum[i] == chainNum[j] && a.resId[i] == a.resId[j]) {
      cat = pi && pj ? 0 : (!pi && !pj ? 1 : -1);
    } else {
      cat = pi && pj ? 2 : (pi != pj ? 3 : 4);
    }
    if (cat >= 0) bit |= (uint8_t)(1u << cat);
    clashMask[i] |= bit;
    clashMask[j] |= bit;
  };

  static constexpr int8_t HALF_SHELL[13][3] = {
      {1, -1, -1}, {1, -1, 0}, {1, -1, 1},
      {1,  0, -1}, {1,  0, 0}, {1,  0, 1},
      {1,  1, -1}, {1,  1, 0}, {1,  1, 1},
      {0,  1, -1}, {0,  1, 0}, {0,  1, 1},
      {0,  0,  1}
  };

  bool useDense = false;
  int nx = 0, ny = 0, nz = 0;
  uint64_t denseCells = 0;
  if (!anyOutOfGrid && nFinite >= 2) {
    const uint64_t spanX = (uint64_t)maxX - (uint64_t)minX;
    const uint64_t spanY = (uint64_t)maxY - (uint64_t)minY;
    const uint64_t spanZ = (uint64_t)maxZ - (uint64_t)minZ;
    const uint64_t maxDense = std::max<uint64_t>(65536ULL, (uint64_t)nFinite * 16ULL);
    if (spanX < 65536ULL && spanY < 65536ULL && spanZ < 65536ULL) {
      nx = (int)(spanX + 1ULL);
      ny = (int)(spanY + 1ULL);
      nz = (int)(spanZ + 1ULL);
      denseCells = (uint64_t)nx * (uint64_t)ny * (uint64_t)nz;
      useDense = denseCells <= maxDense;
    }
  }

  if (anyOutOfGrid) {
    for (int i = 0; i < n; ++i) {
      if (!finiteMask[i]) continue;
      for (int j = i + 1; j < n; ++j) {
        if (!finiteMask[j]) continue;
        checkPair(i, j);
      }
    }
  } else if (nFinite < 2) {
    // No finite atom pairs possible.
  } else if (useDense && canFloatScreen) {
    const size_t nCells = (size_t)denseCells;
    // Size nCells + 2 enables in-place counting sort without a second cursor array.
    std::vector<int> cellOff(nCells + 2, 0);
    std::vector<uint8_t> cellHasFree(nCells, 0);
    std::vector<int> atomCell((size_t)nFinite);
    std::vector<int> finiteIdx((size_t)nFinite);
    int fi = 0;
    for (int i = 0; i < n; ++i) {
      if (!finiteMask[i]) continue;
      const int cx = (int)(cxyz[(size_t)i * 3 + 0] - minX);
      const int cy = (int)(cxyz[(size_t)i * 3 + 1] - minY);
      const int cz = (int)(cxyz[(size_t)i * 3 + 2] - minZ);
      const int c = (cx * ny + cy) * nz + cz;
      atomCell[(size_t)fi] = c;
      finiteIdx[(size_t)fi] = i;
      ++cellOff[(size_t)c + 2];
      if (!a.crd[i]) cellHasFree[(size_t)c] = 1;
      ++fi;
    }
    for (size_t c = 0; c < nCells; ++c) cellOff[c + 2] += cellOff[c + 1];

    // Single contiguous SoA buffer (x, y, z each with +16 zeroed tail padding for ASan-safe SIMD loads).
    const size_t stride = (size_t)nFinite + 16;
    std::vector<float> soa(stride * 3, 0.0f);
    float* px = soa.data();
    float* py = px + stride;
    float* pz = py + stride;
    std::vector<int> origIdx((size_t)nFinite);
    std::vector<uint8_t> sCrd((size_t)nFinite);
    for (int k = 0; k < nFinite; ++k) {
      const int i = finiteIdx[(size_t)k];
      const int dst = cellOff[(size_t)atomCell[(size_t)k] + 1]++;
      px[(size_t)dst] = coord[(size_t)i * 3 + 0];
      py[(size_t)dst] = coord[(size_t)i * 3 + 1];
      pz[(size_t)dst] = coord[(size_t)i * 3 + 2];
      origIdx[(size_t)dst] = i;
      sCrd[(size_t)dst] = a.crd[i] ? 1u : 0u;
    }

    std::vector<std::pair<int, int>> candPairs;
    candPairs.reserve((size_t)nFinite);
    cell_simd::clashScreenDense(simdTier, nx, ny, nz, cellOff.data(), cellHasFree.data(),
                                px, py, pz, origIdx.data(), sCrd.data(),
                                thresh2Screen, candPairs);
    for (const auto& uv : candPairs) checkPair(uv.first, uv.second);
  } else if (fitsPacked) {
    size_t gCap = 64;
    while (gCap < (size_t)n * 2 + 16) gCap <<= 1;
    const size_t gMask = gCap - 1;
    std::vector<uint64_t> cellKeys(gCap, UINT64_MAX);
    std::vector<int> cellCount(gCap, 0);
    std::vector<int> cellOff(gCap, 0);
    std::vector<int> occupied;
    occupied.reserve((size_t)nFinite);
    std::vector<int> atomSlot((size_t)nFinite);
    std::vector<int> finiteIdx((size_t)nFinite);
    auto packKey = [](int64_t x, int64_t y, int64_t z) -> uint64_t {
      return ((uint64_t)(x + PACK_BIAS)) | ((uint64_t)(y + PACK_BIAS) << 21) | ((uint64_t)(z + PACK_BIAS) << 42);
    };
    auto hashKey = [](uint64_t k) -> size_t {
      k ^= k >> 33;
      k *= 0xff51afd7ed558ccdULL;
      return (size_t)(k ^ (k >> 33));
    };
    int fi = 0;
    for (int i = 0; i < n; ++i) {
      if (!finiteMask[i]) continue;
      const uint64_t key = packKey(cxyz[(size_t)i * 3], cxyz[(size_t)i * 3 + 1], cxyz[(size_t)i * 3 + 2]);
      size_t s = hashKey(key) & gMask;
      while (cellKeys[s] != UINT64_MAX && cellKeys[s] != key) s = (s + 1) & gMask;
      if (cellKeys[s] == UINT64_MAX) {
        cellKeys[s] = key;
        occupied.push_back((int)s);
      }
      ++cellCount[s];
      atomSlot[(size_t)fi] = (int)s;
      finiteIdx[(size_t)fi] = i;
      ++fi;
    }
    int running = 0;
    for (const int slot : occupied) {
      cellOff[(size_t)slot] = running;
      running += cellCount[(size_t)slot];
      cellCount[(size_t)slot] = 0;
    }
    std::vector<float> px((size_t)nFinite + 16, 0.0f);
    std::vector<float> py((size_t)nFinite + 16, 0.0f);
    std::vector<float> pz((size_t)nFinite + 16, 0.0f);
    std::vector<int> origIdx((size_t)nFinite);
    std::vector<uint8_t> sCrd((size_t)nFinite);
    for (int k = 0; k < nFinite; ++k) {
      const int s = atomSlot[(size_t)k];
      const int i = finiteIdx[(size_t)k];
      const int dst = cellOff[(size_t)s] + cellCount[(size_t)s]++;
      px[(size_t)dst] = coord[(size_t)i * 3 + 0];
      py[(size_t)dst] = coord[(size_t)i * 3 + 1];
      pz[(size_t)dst] = coord[(size_t)i * 3 + 2];
      origIdx[(size_t)dst] = i;
      sCrd[(size_t)dst] = a.crd[i] ? 1u : 0u;
    }
    // Precompute signed packed-key deltas for the 13 forward half-shell offsets!
    // Since all coords satisfy |c| <= PACK_LIM = (1<<20)-2, adding {-1,0,+1} never borrows across 21-bit lanes!
    uint64_t deltaKeys[13];
    for (int d = 0; d < 13; ++d) {
      deltaKeys[d] = (uint64_t)(int64_t)HALF_SHELL[d][0] +
                     ((uint64_t)(int64_t)HALF_SHELL[d][1] << 21) +
                     ((uint64_t)(int64_t)HALF_SHELL[d][2] << 42);
    }
    std::vector<std::pair<int, int>> candPairs;
    for (const int slot : occupied) {
      const uint64_t baseKey = cellKeys[(size_t)slot];
      const int uBeg = cellOff[(size_t)slot], uEnd = uBeg + cellCount[(size_t)slot];
      if (canFloatScreen) {
        if (uEnd - uBeg >= 2) {
          cell_simd::clashScreenCellPair(simdTier, px.data(), py.data(), pz.data(), origIdx.data(), sCrd.data(),
                                         uBeg, uEnd, uBeg, uEnd, true, thresh2Screen, candPairs);
        }
        for (int d = 0; d < 13; ++d) {
          const uint64_t nk = baseKey + deltaKeys[d];
          size_t ns = hashKey(nk) & gMask;
          while (cellKeys[ns] != UINT64_MAX && cellKeys[ns] != nk) ns = (ns + 1) & gMask;
          if (cellKeys[ns] == UINT64_MAX) continue;
          const int vBeg = cellOff[ns], vEnd = vBeg + cellCount[ns];
          cell_simd::clashScreenCellPair(simdTier, px.data(), py.data(), pz.data(), origIdx.data(), sCrd.data(),
                                         uBeg, uEnd, vBeg, vEnd, false, thresh2Screen, candPairs);
        }
      } else {
        for (int p = uBeg; p < uEnd; ++p)
          for (int q = p + 1; q < uEnd; ++q) checkPair(origIdx[(size_t)p], origIdx[(size_t)q]);
        for (int d = 0; d < 13; ++d) {
          const uint64_t nk = baseKey + deltaKeys[d];
          size_t ns = hashKey(nk) & gMask;
          while (cellKeys[ns] != UINT64_MAX && cellKeys[ns] != nk) ns = (ns + 1) & gMask;
          if (cellKeys[ns] == UINT64_MAX) continue;
          const int vBeg = cellOff[ns], vEnd = vBeg + cellCount[ns];
          for (int p = uBeg; p < uEnd; ++p)
            for (int q = vBeg; q < vEnd; ++q) checkPair(origIdx[(size_t)p], origIdx[(size_t)q]);
        }
      }
    }
    for (const auto& uv : candPairs) checkPair(uv.first, uv.second);
  } else {
    size_t gCap = 64;
    while (gCap < (size_t)n * 2 + 16) gCap <<= 1;
    const size_t gMask = gCap - 1;
    std::vector<int> nextAtom(n, -1);
    struct CellSlot { int64_t x, y, z; int head; };
    std::vector<CellSlot> grid(gCap, {0, 0, 0, -1});
    std::vector<int> occupied;
    occupied.reserve((size_t)n);
    auto cellHash = [](int64_t x, int64_t y, int64_t z) -> uint64_t {
      uint64_t h = symmetry::detail::mix64((uint64_t)x * 0x9e3779b97f4a7c15ULL);
      h = symmetry::detail::mix64(h ^ ((uint64_t)y * 0xbf58476d1ce4e5b9ULL));
      return symmetry::detail::mix64(h ^ ((uint64_t)z * 0x94d049bb133111ebULL));
    };
    for (int i = 0; i < n; ++i) {
      if (!finiteMask[i]) continue;
      const int64_t cx = cxyz[(size_t)i * 3], cy = cxyz[(size_t)i * 3 + 1], cz = cxyz[(size_t)i * 3 + 2];
      size_t s = (size_t)cellHash(cx, cy, cz) & gMask;
      while (grid[s].head != -1 && (grid[s].x != cx || grid[s].y != cy || grid[s].z != cz)) s = (s + 1) & gMask;
      if (grid[s].head == -1) {
        grid[s] = {cx, cy, cz, i};
        occupied.push_back((int)s);
      } else {
        nextAtom[i] = grid[s].head;
        grid[s].head = i;
      }
    }
    for (const int slot : occupied) {
      const CellSlot& cell = grid[slot];
      for (int u = cell.head; u != -1; u = nextAtom[u]) {
        for (int v = nextAtom[u]; v != -1; v = nextAtom[v]) checkPair(u, v);
      }
      for (int d = 0; d < 13; ++d) {
        const int64_t nx0 = cell.x + HALF_SHELL[d][0];
        const int64_t ny0 = cell.y + HALF_SHELL[d][1];
        const int64_t nz0 = cell.z + HALF_SHELL[d][2];
        size_t ns = (size_t)cellHash(nx0, ny0, nz0) & gMask;
        while (grid[ns].head != -1 && (grid[ns].x != nx0 || grid[ns].y != ny0 || grid[ns].z != nz0)) ns = (ns + 1) & gMask;
        const int nHead = grid[ns].head;
        if (nHead == -1) continue;
        for (int u = cell.head; u != -1; u = nextAtom[u]) {
          for (int v = nHead; v != -1; v = nextAtom[v]) checkPair(u, v);
        }
      }
    }
  }

  int counts[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 0; i < n; ++i) {
    const uint8_t m = clashMask[i];
    if (!m) continue;
    for (int c = 0; c < 6; ++c) counts[c] += (m >> c) & 1u;
  }
  Values out = {{"frac_atoms_clashing_1p5A", (double)counts[5] / n}};
  for (int c = 0; c < 5; ++c) out.push_back({std::string("frac_atoms_clashing_") + names[c] + "_1p5A", (double)counts[c] / n});
  return out;
}

inline Values bondLengthMetrics(const Array& a) {
  if (a.n < 0)
    throw std::out_of_range("rfd4p::metrics::bondLengthMetrics: negative atom count");
  if (a.bonds.empty()) return {};
  const size_t n = (size_t)a.n;
  if (a.element.size() < n || a.chainIid.size() < n || a.resId.size() < n ||
      a.isPolymer.size() < n || a.coord.size() / 3 < n) {
    throw std::out_of_range("rfd4p::metrics::bondLengthMetrics: array column shorter than a.n");
  }
  for (const auto& [i, j] : a.bonds) {
    if (i < 0 || i >= a.n || j < 0 || j >= a.n)
      throw std::out_of_range("rfd4p::metrics::bondLengthMetrics: bond atom index out of range");
  }
  auto chno = [](const std::string& e) { return e == "C" || e == "H" || e == "N" || e == "O"; };
  auto chnops = [&](const std::string& e) { return chno(e) || e == "P" || e == "S"; };
  std::vector<bool> longBond;
  int bad = 0;
  for (const auto& [i, j] : a.bonds) {
    const std::string &e1 = a.element[i], &e2 = a.element[j];
    const double limit = chno(e1) && chno(e2) ? 1.7 : (chnops(e1) && chnops(e2) ? 2.4 : 3.6);
    const bool l = dist32(a.coord, i, j) > limit;
    longBond.push_back(l);
    bad += l;
  }
  Values out = {{"bond_length.frac_unreasonable", (double)bad / a.bonds.size()}};
  auto cat = [&](const char* name, auto test) {
    int total = 0, b = 0;
    for (size_t k = 0; k < a.bonds.size(); ++k) {
      if (!test(a.bonds[k].first, a.bonds[k].second)) continue;
      ++total;
      b += longBond[k];
    }
    out.push_back({std::string("bond_length.frac_unreasonable.") + name, total ? (double)b / total : NAN});
  };
  cat("within_residue", [&](int i, int j) { return a.chainIid[i] == a.chainIid[j] && a.resId[i] == a.resId[j]; });
  cat("between_residue.within_chain", [&](int i, int j) { return a.chainIid[i] == a.chainIid[j] && a.resId[i] != a.resId[j]; });
  cat("between_chain.polymer_polymer", [&](int i, int j) { return a.chainIid[i] != a.chainIid[j] && a.isPolymer[i] && a.isPolymer[j]; });
  cat("between_chain.nonpolymer_to_polymer", [&](int i, int j) { return a.chainIid[i] != a.chainIid[j] && a.isPolymer[i] != a.isPolymer[j]; });
  return out;
}

// ---- P-SEA, float32 as biotite computes it ---------------------------------------------------
using V3 = std::array<float, 3>;
inline V3 sub3(const V3& p, const V3& q) { return {q[0] - p[0], q[1] - p[1], q[2] - p[2]}; }
inline float dot3(const V3& a, const V3& b) { return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]; }
inline V3 unit3(const V3& v) {
  const float l = (float)std::sqrt((double)dot3(v, v));
  if (!(l > 0.0f) || !std::isfinite(l)) return {NAN, NAN, NAN};
  return {v[0] / l, v[1] / l, v[2] / l};
}
inline V3 cross3(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline bool bad3(const V3& v) { return std::isnan(v[0]) || std::isnan(v[1]) || std::isnan(v[2]); }
inline float distance(const V3& p, const V3& q) { const V3 d = sub3(p, q); return (float)std::sqrt((double)dot3(d, d)); }
inline float angleAt(const V3& a, const V3& b, const V3& c) {
  return (float)lf::jsmath::acos((double)dot3(unit3(sub3(b, a)), unit3(sub3(b, c))));
}
inline float dihedral(const V3& a, const V3& b, const V3& c, const V3& d) {
  const V3 v1 = unit3(sub3(a, b)), v2 = unit3(sub3(b, c)), v3 = unit3(sub3(c, d));
  const V3 n1 = cross3(v1, v2), n2 = cross3(v2, v3);
  return (float)lf::jsmath::atan2((double)dot3(cross3(n1, n2), v2), (double)dot3(n1, n2));
}

inline std::vector<bool> maskConsecutive(const std::vector<bool>& m, int number) {
  std::vector<bool> out(m.size(), false);
  for (size_t s = 0; s + number <= m.size(); ++s) {
    bool all = true;
    for (int k = 0; k < number; ++k) all = all && m[s + k];
    if (all) for (int k = 0; k < number; ++k) out[s + k] = true;
  }
  return out;
}
inline std::vector<bool> extendRegion(const std::vector<bool>& base, const std::vector<bool>& ext) {
  const size_t n = base.size();
  std::vector<bool> change(n), left(n, false), out(n);
  for (size_t i = 0; i < n; ++i) change[i] = base[i] != (i == 0 ? false : (bool)base[i - 1]);
  for (size_t i = 0; i + 1 < n; ++i) left[i] = change[i + 1] && base[i + 1];
  for (size_t i = 0; i < n; ++i) out[i] = base[i] || ((left[i] || (change[i] && !base[i])) && i < ext.size() && ext[i]);
  return out;
}
struct SpatialGrid3D {
  struct Slot {
    int64_t cx = 0, cy = 0, cz = 0;
    uint32_t off = 0, count = 0;
    bool used = false;
  };
  double invCell = 0.0;
  std::vector<Slot> table;
  std::vector<uint32_t> items;
  std::vector<uint32_t> denseOff;
  std::vector<float> px, py, pz;  // SoA coords parallel to items, +16 zeroed tail padding for SIMD
  int64_t minX = 0, minY = 0, minZ = 0;
  int64_t maxX = 0, maxY = 0, maxZ = 0;
  int nx = 0, ny = 0, nz = 0;
  size_t mask = 0;
  bool useDense = false;
  bool built = false;

  static uint64_t hashKey(int64_t x, int64_t y, int64_t z) noexcept {
    uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ULL;
    h ^= (uint64_t)z * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
  }

  static constexpr double kCellLim = 4.5e18;

  void clear() {
    table.clear();
    items.clear();
    denseOff.clear();
    px.clear();
    py.clear();
    pz.clear();
    invCell = 0.0;
    minX = minY = minZ = maxX = maxY = maxZ = 0;
    nx = ny = nz = 0;
    mask = 0;
    useDense = false;
    built = false;
  }

  template <class GetCoord>
  bool build(size_t count, double cellSize, GetCoord&& getCoord) {
    clear();
    if (count == 0 || !(cellSize > 0.0) || !std::isfinite(cellSize)) return false;
    invCell = 1.0 / cellSize;
    if (!std::isfinite(invCell)) { clear(); return false; }
    std::vector<std::array<int64_t, 3>> cells(count);
    std::vector<std::array<float, 3>> pts(count);
    int64_t loX = INT64_MAX, hiX = INT64_MIN;
    int64_t loY = INT64_MAX, hiY = INT64_MIN;
    int64_t loZ = INT64_MAX, hiZ = INT64_MIN;
    for (size_t i = 0; i < count; ++i) {
      double p[3];
      getCoord(i, p);
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
          std::fabs(p[0]) > 1e8 || std::fabs(p[1]) > 1e8 || std::fabs(p[2]) > 1e8) {
        clear();
        return false;
      }
      const double fx = std::floor(p[0] * invCell);
      const double fy = std::floor(p[1] * invCell);
      const double fz = std::floor(p[2] * invCell);
      if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) ||
          std::fabs(fx) > kCellLim || std::fabs(fy) > kCellLim || std::fabs(fz) > kCellLim) {
        clear();
        return false;
      }
      const int64_t cx = (int64_t)fx, cy = (int64_t)fy, cz = (int64_t)fz;
      cells[i] = {cx, cy, cz};
      pts[i] = {(float)p[0], (float)p[1], (float)p[2]};
      if (cx < loX) loX = cx;
      if (cx > hiX) hiX = cx;
      if (cy < loY) loY = cy;
      if (cy > hiY) hiY = cy;
      if (cz < loZ) loZ = cz;
      if (cz > hiZ) hiZ = cz;
    }

    minX = loX; maxX = hiX;
    minY = loY; maxY = hiY;
    minZ = loZ; maxZ = hiZ;

    const uint64_t spanX = (uint64_t)hiX - (uint64_t)loX;
    const uint64_t spanY = (uint64_t)hiY - (uint64_t)loY;
    const uint64_t spanZ = (uint64_t)hiZ - (uint64_t)loZ;
    const uint64_t maxDense = std::max<uint64_t>(65536ULL, (uint64_t)count * 16ULL);
    if (spanX < 65536ULL && spanY < 65536ULL && spanZ < 65536ULL) {
      const int dnx = (int)(spanX + 1ULL);
      const int dny = (int)(spanY + 1ULL);
      const int dnz = (int)(spanZ + 1ULL);
      const uint64_t nCells = (uint64_t)dnx * (uint64_t)dny * (uint64_t)dnz;
      if (nCells <= maxDense) {
        useDense = true;
        nx = dnx; ny = dny; nz = dnz;
        denseOff.assign((size_t)nCells + 2, 0u);
        std::vector<uint32_t> cellOf(count);
        for (size_t i = 0; i < count; ++i) {
          const int c = ((int)(cells[i][0] - loX) * ny + (int)(cells[i][1] - loY)) * nz +
                        (int)(cells[i][2] - loZ);
          cellOf[i] = (uint32_t)c;
          ++denseOff[(size_t)c + 2];
        }
        for (size_t c = 0; c < (size_t)nCells; ++c) denseOff[c + 2] += denseOff[c + 1];
        items.resize(count);
        px.assign(count + 16, 0.0f);
        py.assign(count + 16, 0.0f);
        pz.assign(count + 16, 0.0f);
        for (size_t i = 0; i < count; ++i) {
          const uint32_t dst = denseOff[(size_t)cellOf[i] + 1]++;
          items[dst] = (uint32_t)i;
          px[dst] = pts[i][0];
          py[dst] = pts[i][1];
          pz[dst] = pts[i][2];
        }
        built = true;
        return true;
      }
    }

    size_t cap = 64;
    while (cap < count * 2) cap <<= 1;
    mask = cap - 1;
    table.assign(cap, Slot{});
    std::vector<size_t> slotOf(count);
    for (size_t i = 0; i < count; ++i) {
      size_t idx = (size_t)hashKey(cells[i][0], cells[i][1], cells[i][2]) & mask;
      while (table[idx].used &&
             (table[idx].cx != cells[i][0] || table[idx].cy != cells[i][1] || table[idx].cz != cells[i][2])) {
        idx = (idx + 1) & mask;
      }
      if (!table[idx].used) {
        table[idx].used = true;
        table[idx].cx = cells[i][0];
        table[idx].cy = cells[i][1];
        table[idx].cz = cells[i][2];
      }
      ++table[idx].count;
      slotOf[i] = idx;
    }
    uint32_t running = 0;
    for (Slot& s : table) {
      if (s.used) {
        s.off = running;
        running += s.count;
        s.count = 0;
      }
    }
    items.resize(count);
    px.assign(count + 16, 0.0f);
    py.assign(count + 16, 0.0f);
    pz.assign(count + 16, 0.0f);
    for (size_t i = 0; i < count; ++i) {
      Slot& s = table[slotOf[i]];
      const uint32_t dst = s.off + s.count++;
      items[dst] = (uint32_t)i;
      px[dst] = pts[i][0];
      py[dst] = pts[i][1];
      pz[dst] = pts[i][2];
    }
    built = true;
    return true;
  }

  bool queryCell(double x, double y, double z, int64_t& bx, int64_t& by, int64_t& bz) const noexcept {
    if (!built || !std::isfinite(invCell) ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        std::fabs(x) > 1e8 || std::fabs(y) > 1e8 || std::fabs(z) > 1e8) {
      return false;
    }
    const double fx = std::floor(x * invCell);
    const double fy = std::floor(y * invCell);
    const double fz = std::floor(z * invCell);
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) ||
        std::fabs(fx) > kCellLim || std::fabs(fy) > kCellLim || std::fabs(fz) > kCellLim) {
      return false;
    }
    bx = (int64_t)fx;
    by = (int64_t)fy;
    bz = (int64_t)fz;
    return true;
  }

  template <class Fn>
  bool forEachNeighbor(double x, double y, double z, Fn&& fn) const {
    int64_t bx = 0, by = 0, bz = 0;
    if (!queryCell(x, y, z, bx, by, bz)) return false;
    if (useDense) {
      if (bx < minX - 1 || bx > maxX + 1 || by < minY - 1 || by > maxY + 1 || bz < minZ - 1 || bz > maxZ + 1) {
        return true;
      }
      const int xLo = (int)std::max<int64_t>(0, bx - minX - 1);
      const int xHi = (int)std::min<int64_t>((int64_t)nx - 1, bx - minX + 1);
      const int yLo = (int)std::max<int64_t>(0, by - minY - 1);
      const int yHi = (int)std::min<int64_t>((int64_t)ny - 1, by - minY + 1);
      const int zLo = (int)std::max<int64_t>(0, bz - minZ - 1);
      const int zHi = (int)std::min<int64_t>((int64_t)nz - 1, bz - minZ + 1);
      for (int cx = xLo; cx <= xHi; ++cx) {
        for (int cy = yLo; cy <= yHi; ++cy) {
          const int r = (cx * ny + cy) * nz;
          const uint32_t beg = denseOff[r + zLo], end = denseOff[r + zHi + 1];
          for (uint32_t p = beg; p < end; ++p) {
            if (!fn(items[p])) return true;
          }
        }
      }
      return true;
    }
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int64_t cx = bx + dx, cy = by + dy, cz = bz + dz;
          size_t idx = (size_t)hashKey(cx, cy, cz) & mask;
          while (table[idx].used) {
            if (table[idx].cx == cx && table[idx].cy == cy && table[idx].cz == cz) {
              const uint32_t beg = table[idx].off, end = beg + table[idx].count;
              for (uint32_t p = beg; p < end; ++p) {
                if (!fn(items[p])) return true;
              }
              break;
            }
            idx = (idx + 1) & mask;
          }
        }
      }
    }
    return true;
  }

  // Returns false if query is out of grid domain (caller must fall back to linear scan).
  // Otherwise sets outHit (exact via SIMD definite-accept + scalar boundary verification).
  template <class ExactFn>
  bool anyWithinLimit(cell_simd::Tier tier, float qx, float qy, float qz,
                      float defIn2, float screen2, std::vector<uint32_t>& boundHits,
                      bool& outHit, ExactFn&& exactCheck) const {
    int64_t bx = 0, by = 0, bz = 0;
    if (!queryCell((double)qx, (double)qy, (double)qz, bx, by, bz)) return false;
    boundHits.clear();
    outHit = false;
    if (useDense) {
      if (bx < minX - 1 || bx > maxX + 1 || by < minY - 1 || by > maxY + 1 || bz < minZ - 1 || bz > maxZ + 1) {
        return true;
      }
      const int xLo = (int)std::max<int64_t>(0, bx - minX - 1);
      const int xHi = (int)std::min<int64_t>((int64_t)nx - 1, bx - minX + 1);
      const int yLo = (int)std::max<int64_t>(0, by - minY - 1);
      const int yHi = (int)std::min<int64_t>((int64_t)ny - 1, by - minY + 1);
      const int zLo = (int)std::max<int64_t>(0, bz - minZ - 1);
      const int zHi = (int)std::min<int64_t>((int64_t)nz - 1, bz - minZ + 1);
      bool defHit = false;
#if RFD4P_METRICS_X86_AVX512
      if (tier == cell_simd::Tier::Avx512F) {
        defHit = cell_simd::limitDenseAvx512(qx, qy, qz, xLo, xHi, yLo, yHi, zLo, zHi, ny, nz,
                                             denseOff.data(), px.data(), py.data(), pz.data(),
                                             items.data(), defIn2, screen2, boundHits);
      } else
#endif
#if RFD4P_METRICS_X86_AVX2
      if (tier == cell_simd::Tier::Avx2) {
        defHit = cell_simd::limitDenseAvx2(qx, qy, qz, xLo, xHi, yLo, yHi, zLo, zHi, ny, nz,
                                           denseOff.data(), px.data(), py.data(), pz.data(),
                                           items.data(), defIn2, screen2, boundHits);
      } else
#endif
      {
        (void)tier;
        for (int cx = xLo; cx <= xHi && !defHit; ++cx) {
          for (int cy = yLo; cy <= yHi && !defHit; ++cy) {
            const int r = (cx * ny + cy) * nz;
            const uint32_t sb = denseOff[r + zLo], se = denseOff[r + zHi + 1];
            if (sb < se && cell_simd::limitSlabScalar(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                      items.data(), sb, se, defIn2, screen2, boundHits)) {
              defHit = true;
            }
          }
        }
      }
      if (defHit) { outHit = true; return true; }
    } else {
      for (int64_t dx = -1; dx <= 1; ++dx) {
        for (int64_t dy = -1; dy <= 1; ++dy) {
          for (int64_t dz = -1; dz <= 1; ++dz) {
            const int64_t cx = bx + dx, cy = by + dy, cz = bz + dz;
            size_t idx = (size_t)hashKey(cx, cy, cz) & mask;
            while (table[idx].used) {
              if (table[idx].cx == cx && table[idx].cy == cy && table[idx].cz == cz) {
                const uint32_t sb = table[idx].off, se = sb + table[idx].count;
                bool defHit = false;
#if RFD4P_METRICS_X86_AVX512
                if (tier == cell_simd::Tier::Avx512F) {
                  defHit = cell_simd::limitSlabAvx512(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                      items.data(), sb, se, defIn2, screen2, boundHits);
                } else
#endif
#if RFD4P_METRICS_X86_AVX2
                if (tier == cell_simd::Tier::Avx2) {
                  defHit = cell_simd::limitSlabAvx2(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                    items.data(), sb, se, defIn2, screen2, boundHits);
                } else
#endif
                {
                  defHit = cell_simd::limitSlabScalar(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                      items.data(), sb, se, defIn2, screen2, boundHits);
                }
                if (defHit) { outHit = true; return true; }
                break;
              }
              idx = (idx + 1) & mask;
            }
          }
        }
      }
    }
    for (uint32_t idx : boundHits) {
      if (exactCheck(idx)) { outHit = true; return true; }
    }
    return true;
  }

  // Returns false if query is out of grid domain (caller must fall back to linear scan).
  // Otherwise sets outCount (exact via SIMD definite-inside + scalar boundary verification).
  template <class ExactFn>
  bool countInBand(cell_simd::Tier tier, float qx, float qy, float qz,
                   float minScr2, float maxScr2, float minDef2, float maxDef2, bool hasDefIn,
                   std::vector<uint32_t>& boundHits, int& outCount, ExactFn&& exactCheck) const {
    int64_t bx = 0, by = 0, bz = 0;
    if (!queryCell((double)qx, (double)qy, (double)qz, bx, by, bz)) return false;
    boundHits.clear();
    outCount = 0;
    if (useDense) {
      if (bx < minX - 1 || bx > maxX + 1 || by < minY - 1 || by > maxY + 1 || bz < minZ - 1 || bz > maxZ + 1) {
        return true;
      }
      const int xLo = (int)std::max<int64_t>(0, bx - minX - 1);
      const int xHi = (int)std::min<int64_t>((int64_t)nx - 1, bx - minX + 1);
      const int yLo = (int)std::max<int64_t>(0, by - minY - 1);
      const int yHi = (int)std::min<int64_t>((int64_t)ny - 1, by - minY + 1);
      const int zLo = (int)std::max<int64_t>(0, bz - minZ - 1);
      const int zHi = (int)std::min<int64_t>((int64_t)nz - 1, bz - minZ + 1);
#if RFD4P_METRICS_X86_AVX512
      if (tier == cell_simd::Tier::Avx512F) {
        outCount = cell_simd::bandDenseAvx512(qx, qy, qz, xLo, xHi, yLo, yHi, zLo, zHi, ny, nz,
                                              denseOff.data(), px.data(), py.data(), pz.data(),
                                              items.data(), minScr2, maxScr2, minDef2, maxDef2, hasDefIn, boundHits);
      } else
#endif
#if RFD4P_METRICS_X86_AVX2
      if (tier == cell_simd::Tier::Avx2) {
        outCount = cell_simd::bandDenseAvx2(qx, qy, qz, xLo, xHi, yLo, yHi, zLo, zHi, ny, nz,
                                            denseOff.data(), px.data(), py.data(), pz.data(),
                                            items.data(), minScr2, maxScr2, minDef2, maxDef2, hasDefIn, boundHits);
      } else
#endif
      {
        (void)tier;
        for (int cx = xLo; cx <= xHi; ++cx) {
          for (int cy = yLo; cy <= yHi; ++cy) {
            const int r = (cx * ny + cy) * nz;
            const uint32_t sb = denseOff[r + zLo], se = denseOff[r + zHi + 1];
            if (sb < se) {
              outCount += cell_simd::bandSlabScalar(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                    items.data(), sb, se, minScr2, maxScr2,
                                                    minDef2, maxDef2, hasDefIn, boundHits);
            }
          }
        }
      }
    } else {
      for (int64_t dx = -1; dx <= 1; ++dx) {
        for (int64_t dy = -1; dy <= 1; ++dy) {
          for (int64_t dz = -1; dz <= 1; ++dz) {
            const int64_t cx = bx + dx, cy = by + dy, cz = bz + dz;
            size_t idx = (size_t)hashKey(cx, cy, cz) & mask;
            while (table[idx].used) {
              if (table[idx].cx == cx && table[idx].cy == cy && table[idx].cz == cz) {
                const uint32_t sb = table[idx].off, se = sb + table[idx].count;
#if RFD4P_METRICS_X86_AVX512
                if (tier == cell_simd::Tier::Avx512F) {
                  outCount += cell_simd::bandSlabAvx512(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                        items.data(), sb, se, minScr2, maxScr2,
                                                        minDef2, maxDef2, hasDefIn, boundHits);
                } else
#endif
#if RFD4P_METRICS_X86_AVX2
                if (tier == cell_simd::Tier::Avx2) {
                  outCount += cell_simd::bandSlabAvx2(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                      items.data(), sb, se, minScr2, maxScr2,
                                                      minDef2, maxDef2, hasDefIn, boundHits);
                } else
#endif
                {
                  outCount += cell_simd::bandSlabScalar(qx, qy, qz, px.data(), py.data(), pz.data(),
                                                        items.data(), sb, se, minScr2, maxScr2,
                                                        minDef2, maxDef2, hasDefIn, boundHits);
                }
                break;
              }
              idx = (idx + 1) & mask;
            }
          }
        }
      }
    }
    for (uint32_t idx : boundHits) {
      if (exactCheck(idx)) ++outCount;
    }
    return true;
  }
};

inline std::vector<bool> maskRegionsWithContacts(const std::vector<V3>& coord, const std::vector<bool>& cand,
                                                 int minContacts, double minD, double maxD) {
  const size_t n = std::min(coord.size(), cand.size());
  std::vector<V3> ok;
  ok.reserve(coord.size());
  for (const V3& c : coord) if (!bad3(c)) ok.push_back(c);
  if (ok.empty() || n == 0) return std::vector<bool>(cand.size(), false);
  std::vector<int> contacts(n, 0);
  const float maxHi = (float)(maxD * 1.0001 + 1e-4);
  SpatialGrid3D grid;
  const bool useGrid = maxD > 0.0 && std::isfinite(maxD) && ok.size() >= 32 &&
                       grid.build(ok.size(), (double)maxHi * 1.0002 + 1e-4, [&](size_t idx, double out[3]) {
                         out[0] = (double)ok[idx][0];
                         out[1] = (double)ok[idx][1];
                         out[2] = (double)ok[idx][2];
                       });
  const cell_simd::Tier simdTier = cell_simd::activeTier();
  const bool canScreen = useGrid && maxD < 1.0e15;
  const float maxScr2 = canScreen ? (float)(maxD * maxD * 1.002 + 1e-4) : FLT_MAX;
  const bool minFinitePos = canScreen && minD > 0.0 && std::isfinite(minD) && minD <= maxD;
  const float minScr2 = minFinitePos ? (float)std::max(0.0, minD * minD * 0.998 - 1e-4) : -1.0f;
  const double maxDefD = canScreen ? (maxD * maxD * 0.998 - 1e-4) : -1.0;
  const float maxDef2 = (maxDefD > 0.0) ? (float)maxDefD : -1.0f;
  const float minDef2 = !canScreen ? FLT_MAX
                        : (std::isnan(minD) || minD >= maxD) ? FLT_MAX
                        : (minD < 0.0) ? -1.0f
                        : (minD == 0.0) ? 1e-4f
                        : (float)(minD * minD * 1.002 + 1e-4);
  const bool hasDefIn = canScreen && !std::isnan(minD) && minD < maxD && maxDef2 > minDef2;
  std::vector<uint32_t> boundHits;
  boundHits.reserve(64);
  for (size_t i = 0; i < n; ++i) {
    if (!cand[i]) continue;
    const V3 ci = coord[i];
    if (bad3(ci)) continue;
    int cnt = 0;
    auto checkPtBool = [&](const V3& q) -> bool {
      const float dx = q[0] - ci[0];
      if (maxD > 0.0 && std::fabs(dx) > maxHi) return false;
      const float dy = q[1] - ci[1];
      if (maxD > 0.0 && std::fabs(dy) > maxHi) return false;
      const float dz = q[2] - ci[2];
      if (maxD > 0.0 && std::fabs(dz) > maxHi) return false;
      const float d = (float)std::sqrt((double)((dx * dx + dy * dy) + dz * dz));
      return d <= maxD && d > minD;
    };
    if (canScreen && grid.countInBand(simdTier, ci[0], ci[1], ci[2],
                                      minScr2, maxScr2, minDef2, maxDef2, hasDefIn,
                                      boundHits, cnt, [&](uint32_t j) { return checkPtBool(ok[j]); })) {
      contacts[i] = cnt;
    } else if (!useGrid || !grid.forEachNeighbor((double)ci[0], (double)ci[1], (double)ci[2], [&](uint32_t j) {
                 if (checkPtBool(ok[j])) ++cnt;
                 return true;
               })) {
      for (const V3& q : ok) if (checkPtBool(q)) ++cnt;
      contacts[i] = cnt;
    } else {
      contacts[i] = cnt;
    }
  }
  std::vector<bool> out(cand.size(), false);
  std::vector<size_t> edges;
  for (size_t i = 0; i < n; ++i) if (cand[i] != (i == 0 ? false : (bool)cand[i - 1])) edges.push_back(i);
  edges.push_back(n);
  for (size_t r = 0; r + 1 < edges.size(); ++r) {
    if (!cand[edges[r]]) continue;
    int total = 0;
    for (size_t i = edges[r]; i < edges[r + 1]; ++i) total += contacts[i];
    if (total >= minContacts) for (size_t i = edges[r]; i < edges[r + 1]; ++i) out[i] = true;
  }
  return out;
}

/** biotite's `annotate_sse`: 'a', 'b', 'c', or 0 for a residue with no CA. */
inline std::vector<char> annotateSse(const Array& a) {
  const std::vector<int> st = residueStarts(a);
  const int nRes = (int)st.size();
  const V3 nan3 = {NAN, NAN, NAN};
  std::vector<V3> ca(st.size(), nan3);
  int curRes = 0;
  for (int i = 0; i < a.n; ++i) {
    while (curRes + 1 < nRes && st[curRes + 1] <= i) ++curRes;
    if (a.atomName[i] != "CA") continue;
    const std::string& rn = a.resName[i];
    bool aa = false;
    if (isStandardAa(rn) || rn == "UNK") {
      aa = true;
    } else if (rn == "A" || rn == "C" || rn == "G" || rn == "U" || rn == "N" ||
               rn == "DA" || rn == "DC" || rn == "DG" || rn == "DT" || rn == "DN") {
      aa = false;
    } else {
      aa = aminoAcidType(a.compType[i]);
    }
    if (!aa) continue;
    ca[curRes] = {a.coord[(size_t)i * 3], a.coord[(size_t)i * 3 + 1], a.coord[(size_t)i * 3 + 2]};
  }
  if (ca.size() <= 5) {
    std::vector<char> out;
    out.reserve(ca.size());
    for (const V3& c : ca) out.push_back(bad3(c) ? 0 : 'c');
    return out;
  }
  std::vector<int> breaks;
  int brRes = 0;
  for (int i = 1; i < a.n; ++i) {
    while (brRes + 1 < nRes && st[brRes + 1] <= i) ++brRes;
    const int64_t d = (int64_t)a.resId[i] - (int64_t)a.resId[i - 1];
    if (d != 0 && d != 1) breaks.push_back(brRes);
  }
  std::vector<V3> c;
  std::vector<bool> real;
  size_t b = 0;
  for (size_t r = 0; r < ca.size(); ++r) {
    while (b < breaks.size() && breaks[b] == (int)r) { c.push_back(nan3); real.push_back(false); ++b; }
    c.push_back(ca[r]);
    real.push_back(true);
  }
  const int L = (int)c.size();
  std::vector<double> d2(L, NAN), d3(L, NAN), d4(L, NAN), ri(L, NAN), ai(L, NAN);
  for (int i = 1; i < L - 1; ++i) d2[i] = distance(c[i - 1], c[i + 1]);
  for (int i = 1; i < L - 2; ++i) d3[i] = distance(c[i - 1], c[i + 2]);
  for (int i = 1; i < L - 3; ++i) d4[i] = distance(c[i - 1], c[i + 3]);
  for (int i = 1; i < L - 1; ++i) ri[i] = angleAt(c[i - 1], c[i], c[i + 1]);
  for (int i = 1; i < L - 2; ++i) ai[i] = dihedral(c[i - 1], c[i], c[i + 1], c[i + 2]);
  const double deg = M_PI / 180;
  auto in = [](double v, double lo, double hi) { return v >= lo && v <= hi; };
  std::vector<bool> relaxedHelix(L), strictHelix(L), relaxedStrand(L), strictStrand(L);
  for (int i = 0; i < L; ++i) {
    const bool d3h = in(d3[i], 5.3 - 0.5, 5.3 + 0.5), rh = in(ri[i], (89 - 12) * deg, (89 + 12) * deg);
    relaxedHelix[i] = d3h || rh;
    strictHelix[i] = (d3h && in(d4[i], 6.4 - 0.6, 6.4 + 0.6)) || (rh && in(ai[i], (50 - 20) * deg, (50 + 20) * deg));
    relaxedStrand[i] = in(d3[i], 9.9 - 0.9, 9.9 + 0.9);
    strictStrand[i] = (in(d2[i], 6.7 - 0.6, 6.7 + 0.6) && relaxedStrand[i] && in(d4[i], 12.4 - 1.1, 12.4 + 1.1)) ||
                      (in(ri[i], (124 - 14) * deg, (124 + 14) * deg) &&
                       (in(ai[i], -180 * deg, -125 * deg) || in(ai[i], 145 * deg, 180 * deg)));
  }
  const std::vector<bool> helix = extendRegion(maskConsecutive(strictHelix, 5), relaxedHelix);
  const std::vector<bool> shortStrand = maskRegionsWithContacts(c, maskConsecutive(strictStrand, 3), 5, 4.2, 5.2);
  std::vector<bool> strandBase = maskConsecutive(strictStrand, 4);
  for (int i = 0; i < L; ++i) strandBase[i] = strandBase[i] || shortStrand[i];
  const std::vector<bool> strand = extendRegion(strandBase, relaxedStrand);
  std::vector<char> out;
  for (int i = 0; i < L; ++i) {
    if (!real[i]) continue;
    out.push_back(bad3(c[i]) ? 0 : strand[i] ? 'b' : helix[i] ? 'a' : 'c');
  }
  return out;
}

struct Secondary {
  std::vector<int> sse;
  std::vector<bool> valid;
};
inline Secondary secondaryStructure(const Array& a) {
  if (a.n <= 0) return {};
  const std::vector<int> st = residueStarts(a);
  std::vector<int> sse(st.size(), SSE_NONE);
  std::vector<bool> valid(st.size(), false);
  const std::vector<char> codes = annotateSse(a);
  if (codes.size() == st.size()) {
    for (size_t r = 0; r < st.size(); ++r) {
      sse[r] = codes[r] == 'a' ? SSE_HELIX : codes[r] == 'b' ? SSE_SHEET : codes[r] == 'c' ? SSE_LOOP : SSE_NONE;
      valid[r] = codes[r] != 0;
    }
  }
  Secondary s{std::vector<int>(a.n), std::vector<bool>(a.n)};
  for (size_t r = 0; r < st.size(); ++r) {
    const int end = r + 1 < st.size() ? st[r + 1] : a.n;
    for (int i = st[r]; i < end; ++i) { s.sse[i] = sse[r]; s.valid[i] = valid[r]; }
  }
  return s;
}

inline std::string chainOfInterest(const Array& a) {
  struct ChainStats {
    int total = 0;
    bool allProtein = true;
    int seqHit = 0;
    int crdHit = 0;
    int intHit = 0;
  };
  std::map<std::string_view, ChainStats> stats;
  for (int i = 0; i < a.n; ++i) {
    ChainStats& s = stats[a.chainIid[i]];
    ++s.total;
    if (!a.isProtein[i]) s.allProtein = false;
    if (a.cSeq[i] != MASKED) ++s.seqHit;
    if (a.crd[i]) ++s.crdHit;
    if (a.internal[i]) ++s.intHit;
  }
  if (stats.size() < 2) return stats.empty() ? std::string() : std::string(stats.begin()->first);
  std::vector<std::pair<std::string_view, const ChainStats*>> protein;
  protein.reserve(stats.size());
  for (const auto& kv : stats) {
    if (kv.second.allProtein) protein.push_back({kv.first, &kv.second});
  }
  if (protein.size() == 1) return std::string(protein[0].first);
  if (protein.empty()) return std::string(stats.begin()->first);
  std::vector<double> seq;
  seq.reserve(protein.size());
  for (const auto& p : protein) seq.push_back((double)p.second->seqHit / p.second->total);
  const double m = *std::min_element(seq.begin(), seq.end());
  std::vector<size_t> least;
  for (size_t k = 0; k < protein.size(); ++k) if (seq[k] == m) least.push_back(k);
  if (least.size() == 1) return std::string(protein[least[0]].first);
  std::vector<double> crd;
  crd.reserve(least.size());
  for (size_t k : least) {
    const ChainStats& s = *protein[k].second;
    crd.push_back((double)s.crdHit / s.total + (double)s.intHit / s.total);
  }
  const double mc = *std::min_element(crd.begin(), crd.end());
  for (size_t i = 0; i < least.size(); ++i) if (crd[i] == mc) return std::string(protein[least[i]].first);
  return std::string(protein[least[0]].first);
}

inline Values sseFractions(const std::vector<int>& v, const std::string& suffix) {
  if (v.empty()) {
    return {{"helix_fraction" + suffix, NAN}, {"sheet_fraction" + suffix, NAN},
            {"loop_fraction" + suffix, NAN}, {"num_ss_elements" + suffix, NAN}};
  }
  auto frac = [&](int c) { int k = 0; for (int x : v) k += x == c; return (double)k / v.size(); };
  int elements = 0;
  for (size_t i = 0; i < v.size(); ++i) if (i == 0 || v[i] != v[i - 1]) ++elements;
  return {{"helix_fraction" + suffix, frac(SSE_HELIX)}, {"sheet_fraction" + suffix, frac(SSE_SHEET)},
          {"loop_fraction" + suffix, frac(SSE_LOOP)}, {"num_ss_elements" + suffix, (double)elements}};
}

inline Values sseDistribution(const Array& a, const Secondary& ss) {
  const std::string coi = chainOfInterest(a);
  std::vector<int> all, own;
  for (const int s : tokenStarts(a)) {
    if (!ss.valid[s]) continue;
    all.push_back(ss.sse[s]);
    if (a.chainIid[s] == coi) own.push_back(ss.sse[s]);
  }
  Values out = sseFractions(all, "");
  for (const auto& kv : sseFractions(own, "_coi")) out.push_back(kv);
  return out;
}

/** No C_SEC column and none conditioned are the same answer, so the column's presence is not read. */
inline Values sseAccuracy(const Array& a, const Secondary& ss) {
  int conditioned = 0;
  std::vector<int> at;
  for (int i = 0; i < a.n; ++i) {
    if (a.cSec[i] == SSE_NONE) continue;
    ++conditioned;
    if (ss.valid[i]) at.push_back(i);
  }
  if (conditioned == 0) return {};
  if (at.empty()) {
    return {{"overall_accuracy", NAN}, {"helix_recall", NAN}, {"sheet_recall", NAN},
            {"loop_recall", NAN}, {"n_conditioned_atoms", (double)conditioned}};
  }
  auto recall = [&](int cls) {
    int of = 0, hit = 0;
    for (int i : at) if (a.cSec[i] == cls) { ++of; hit += ss.sse[i] == cls; }
    return of ? (double)hit / of : NAN;
  };
  int right = 0;
  for (int i : at) right += a.cSec[i] == ss.sse[i];
  return {{"overall_accuracy", (double)right / at.size()}, {"helix_recall", recall(SSE_HELIX)},
          {"sheet_recall", recall(SSE_SHEET)}, {"loop_recall", recall(SSE_LOOP)},
          {"n_conditioned_atoms", (double)at.size()}};
}

inline Values hotspotObedience(const Array& a, double limit = 4.5) {
  if (a.n < 0)
    throw std::out_of_range("rfd4p::metrics::hotspotObedience: negative atom count");
  if (a.n == 0) return {{"hotspot_obedience", NAN}};
  const size_t n = (size_t)a.n;
  if (a.hot.size() < n || a.chainIid.size() < n || a.crd.size() < n || a.coord.size() / 3 < n) {
    throw std::out_of_range("rfd4p::metrics::hotspotObedience: array column shorter than a.n");
  }
  std::unordered_map<std::string_view, std::vector<int>> hotByChain;
  size_t hotCount = 0;
  for (int i = 0; i < a.n; ++i) {
    if (a.hot[i]) {
      hotByChain[a.chainIid[i]].push_back(i);
      ++hotCount;
    }
  }
  if (hotCount == 0) return {{"hotspot_obedience", NAN}};
  std::vector<int> allBinder;
  allBinder.reserve((size_t)a.n);
  for (int j = 0; j < a.n; ++j) if (!a.crd[j]) allBinder.push_back(j);
  int obeyed = 0;
  std::vector<int> binder;
  binder.reserve(allBinder.size());
  const cell_simd::Tier simdTier = cell_simd::activeTier();
  const bool canScreen = limit > 0.0 && std::isfinite(limit) && limit < 1.0e15;
  const float limit2Screen = canScreen ? (float)(limit * limit * 1.002 + 1e-4) : FLT_MAX;
  const double limit2DefD = canScreen ? (limit * limit * 0.998 - 1e-4) : -1.0;
  const float limit2DefIn = (limit2DefD > 0.0) ? (float)limit2DefD : -1.0f;
  std::vector<uint32_t> boundHits;
  boundHits.reserve(32);
  for (const auto& [ch, hotAtoms] : hotByChain) {
    binder.clear();
    for (int j : allBinder) if (a.chainIid[j] != ch) binder.push_back(j);
    if (binder.empty()) continue;
    SpatialGrid3D grid;
    const bool useGrid = limit > 0.0 && std::isfinite(limit) && binder.size() >= 32 &&
                         grid.build(binder.size(), limit * 1.0002 + 1e-4, [&](size_t idx, double out[3]) {
                           const int j = binder[idx];
                           out[0] = (double)(float)a.coord[(size_t)j * 3];
                           out[1] = (double)(float)a.coord[(size_t)j * 3 + 1];
                           out[2] = (double)(float)a.coord[(size_t)j * 3 + 2];
                         });
    for (int i : hotAtoms) {
      bool hit = false;
      const float hx = a.coord[(size_t)i * 3];
      const float hy = a.coord[(size_t)i * 3 + 1];
      const float hz = a.coord[(size_t)i * 3 + 2];
      const bool okGrid = useGrid && std::isfinite(hx) && std::isfinite(hy) && std::isfinite(hz);
      bool handled = false;
      if (okGrid && canScreen) {
        handled = grid.anyWithinLimit(simdTier, hx, hy, hz, limit2DefIn, limit2Screen, boundHits, hit,
                                      [&](uint32_t idx) { return dist32(a.coord, i, binder[idx]) < limit; });
      } else if (okGrid) {
        handled = grid.forEachNeighbor((double)hx, (double)hy, (double)hz, [&](uint32_t idx) {
          if (dist32(a.coord, i, binder[idx]) < limit) {
            hit = true;
            return false;
          }
          return true;
        });
      }
      if (!handled) {
        for (int j : binder) {
          if (dist32(a.coord, i, j) < limit) { hit = true; break; }
        }
      }
      if (hit) ++obeyed;
    }
  }
  return {{"hotspot_obedience", (double)obeyed / hotCount}};
}

/** Protein residue identity against the indexed input's own residue names. */
inline Values sequenceSimilarityToInput(const Array& a, const Inputs& in) {
  std::vector<std::string> generated, given;
  for (const int s : residueStarts(a)) if (a.isProtein[s]) generated.push_back(a.resName[s]);
  for (int tk = 0; tk < in.nTokens; ++tk) {
    if (tokenIsUnindexed(in.condIndex, tk)) continue;
    if ((size_t)tk >= in.tok.size() / 3 || (size_t)tk >= in.resName.size() / 2) {
      throw std::out_of_range("rfd4p::metrics::sequenceSimilarityToInput: token index out of range");
    }
    if (!in.tok[(size_t)tk * 3 + 1]) continue;
    given.push_back(unpackString(&in.resName[(size_t)tk * 2], 2));
  }
  if (generated.empty() || given.empty() || generated.size() != given.size()) {
    return {{"sequence_identity_to_input", NAN}};
  }
  int same = 0;
  for (size_t k = 0; k < given.size(); ++k) same += generated[k] == given[k];
  return {{"sequence_identity_to_input", (double)same / generated.size()}};
}

// ---- The motif RMSDs (metrics.js has every note) ----------------------------------------------

inline bool internalGroup(int g) { return g != -1 && g != 0; }
inline bool finite3d(const std::array<double, 3>& v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

/** `fitOnto`: biotite's `superimpose(fixed, mobile)` over two index lists, as a map. */
struct FitMap {
  superpose::Fit f;
  std::array<double, 3> operator()(double x, double y, double z) const {
    const double a = x - f.mobileCenter[0], b = y - f.mobileCenter[1], c = z - f.mobileCenter[2];
    const double* R = f.R;
    return {a * R[0] + b * R[1] + c * R[2] + f.fixedCenter[0], a * R[3] + b * R[4] + c * R[5] + f.fixedCenter[1],
            a * R[6] + b * R[7] + c * R[8] + f.fixedCenter[2]};
  }
};
inline FitMap fitOnto(const std::vector<double>& fixed, const std::vector<double>& mobile,
                      const std::vector<int>& fixedIdx, const std::vector<int>& mobileIdx) {
  if (fixedIdx.size() != mobileIdx.size())
    throw std::out_of_range("rfd4p::metrics::fitOnto: fixedIdx and mobileIdx sizes differ");
  const size_t fixedAtoms = fixed.size() / 3;
  const size_t mobileAtoms = mobile.size() / 3;
  std::vector<double> f, m;
  f.reserve(fixedIdx.size() * 3);
  m.reserve(mobileIdx.size() * 3);
  for (const int i : fixedIdx) {
    if (i < 0 || (size_t)i >= fixedAtoms)
      throw std::out_of_range("rfd4p::metrics::fitOnto: fixed atom index out of range");
    for (int c = 0; c < 3; ++c) f.push_back(fixed[(size_t)i * 3 + c]);
  }
  for (const int i : mobileIdx) {
    if (i < 0 || (size_t)i >= mobileAtoms)
      throw std::out_of_range("rfd4p::metrics::fitOnto: mobile atom index out of range");
    for (int c = 0; c < 3; ++c) m.push_back(mobile[(size_t)i * 3 + c]);
  }
  return FitMap{superpose::superimpose(f, m)};
}

inline void stageGroup(const Array& a, std::vector<double>& cwi, const std::vector<int>& atoms) {
  if (a.n < 0)
    throw std::out_of_range("rfd4p::metrics::stageGroup: negative atom count");
  const size_t coordAtoms = a.coord.size() / 3;
  const size_t cwiAtoms = cwi.size() / 3;
  for (const int i : atoms) {
    if (i < 0 || i >= a.n || (size_t)i >= coordAtoms || (size_t)i >= a.intCrd.size() || (size_t)i >= cwiAtoms)
      throw std::out_of_range("rfd4p::metrics::stageGroup: atom index or array column out of range");
  }
  std::vector<double> f, m;
  f.reserve(atoms.size() * 3);
  m.reserve(atoms.size() * 3);
  for (const int i : atoms) {
    for (int c = 0; c < 3; ++c) {
      f.push_back(a.coord[(size_t)i * 3 + c]);
      m.push_back(a.intCrd[i][c]);
    }
  }
  const FitMap fit{superpose::superimpose(f, m)};
  for (const int i : atoms) {
    const auto v = fit(a.intCrd[i][0], a.intCrd[i][1], a.intCrd[i][2]);
    for (int c = 0; c < 3; ++c) cwi[(size_t)i * 3 + c] = v[c];
  }
}

template <class Pred>
inline std::vector<std::vector<int>> groupsBy(const Array& a, Pred keep) {
  std::map<int, std::vector<int>> groups;
  for (int i = 0; i < a.n; ++i) if (keep(i)) groups[a.coordGroup[i]].push_back(i);
  std::vector<std::vector<int>> out;
  for (auto& [g, v] : groups) { (void)g; out.push_back(v); }
  return out;
}

/** `coordsWithInsertion`: `SA_CWI`, or nothing where upstream stages none. */
inline bool coordsWithInsertion(const Array& a, const Inputs& in, const Insertion& proposed,
                                std::vector<double>& cwi) {
  const int n = a.n;
  // The input's unindexed atoms, and how many of them carry a coordinate (flag bits 1 and 16).
  int unindexedAtoms = 0, expected = 0;
  for (size_t i = 0; i < in.inAtom.size() / IN_ATOM_WORDS; ++i) {
    const int flags = in.inAtom[i * IN_ATOM_WORDS + 1];
    if (flags & 1) continue;
    ++unindexedAtoms;
    if (flags & 16) ++expected;
  }
  auto ownCrd = [&](int i) { return !a.grafted[i] && a.crd[i]; };
  auto ownInternal = [&](int i) { return !a.grafted[i] && a.internal[i]; };
  bool indexed = false;
  for (int i = 0; i < n; ++i) indexed = indexed || ownCrd(i) || ownInternal(i);
  if (!indexed && unindexedAtoms == 0) return false;
  cwi.assign((size_t)n * 3, NAN);
  if (indexed) {
    for (int i = 0; i < n * 3; ++i) cwi[i] = a.coord[i];
    for (int i = 0; i < n; ++i) if (ownCrd(i)) for (int c = 0; c < 3; ++c) cwi[(size_t)i * 3 + c] = a.crdValue[i][c];
    for (const auto& atoms : groupsBy(a, ownInternal)) {
      for (const int i : atoms) {
        if (!finite3d(a.intCrd[i])) {
          throw std::runtime_error("NaN values detected in input or generated coords for coord group " +
                                   std::to_string(a.coordGroup[atoms[0]]) + ".");
        }
      }
      stageGroup(a, cwi, atoms);
    }
  }
  if (unindexedAtoms == 0) return true;
  bool anyUii = false, anyProposed = false;
  for (int i = 0; i < n; ++i) anyUii = anyUii || a.uii[i];
  for (const int t : proposed.target) anyProposed = anyProposed || t >= 0;
  if (anyProposed && !anyUii) return true;
  auto motif = [&](int i) {
    const int ca = a.condAt[i];
    const bool hasIntGroup = in.coordGroup && ca >= 0 &&
                             in.nTokens > 0 && (size_t)ca < (size_t)in.nTokens * 37 &&
                             internalGroup(in.coordGroup[ca]);
    return a.grafted[i] && (finite3d(a.crdValue[i]) || hasIntGroup);
  };
  int placed = 0;
  for (int i = 0; i < n; ++i) {
    if (!motif(i)) continue;
    ++placed;
    if (finite3d(a.crdValue[i])) for (int c = 0; c < 3; ++c) cwi[(size_t)i * 3 + c] = a.crdValue[i][c];
  }
  for (const auto& atoms : groupsBy(a, [&](int i) { return a.crdsrc[i] && internalGroup(a.coordGroup[i]); })) {
    bool complete = true;
    for (const int i : atoms) complete = complete && finite3d(a.intCrd[i]);
    if (!complete) continue;
    stageGroup(a, cwi, atoms);
  }
  if (expected > 0 && placed != expected) {
    for (int i = 0; i < n; ++i) if (motif(i)) for (int c = 0; c < 3; ++c) cwi[(size_t)i * 3 + c] = NAN;
  }
  return true;
}

/** `sliceView`. */
inline symmetry::View sliceView(const Array& a, const std::vector<int>& atoms) {
  if (a.n < 0)
    throw std::out_of_range("rfd4p::metrics::sliceView: negative atom count");
  if (atoms.size() > (size_t)std::numeric_limits<int>::max())
    throw std::out_of_range("rfd4p::metrics::sliceView: atom selection exceeds INT_MAX");
  if (a.bondType.size() < a.bonds.size())
    throw std::out_of_range("rfd4p::metrics::sliceView: bondType shorter than bonds");
  const size_t n = (size_t)a.n;
  if (!atoms.empty() &&
      (a.element.size() < n || a.charge.size() < n || a.isPolymer.size() < n || a.chainId.size() < n ||
       a.chainIid.size() < n || a.resId.size() < n || a.insCode.size() < n || a.resName.size() < n ||
       a.atomName.size() < n || a.pnUnit.size() < n || a.molIid.size() < n || a.molEntity.size() < n)) {
    throw std::out_of_range("rfd4p::metrics::sliceView: array column shorter than a.n");
  }
  symmetry::View v;
  v.n = (int)atoms.size();
  std::vector<int> local(n, -1);
  for (size_t k = 0; k < atoms.size(); ++k) {
    const int g = atoms[k];
    if (g < 0 || g >= a.n)
      throw std::out_of_range("rfd4p::metrics::sliceView: atom index out of range");
    local[(size_t)g] = (int)k;
  }
  v.element.reserve(v.n); v.charge.reserve(v.n); v.isPolymer.reserve(v.n);
  v.chainId.reserve(v.n); v.chainIid.reserve(v.n); v.resId.reserve(v.n);
  v.insCode.reserve(v.n); v.resName.reserve(v.n); v.atomName.reserve(v.n);
  v.pnUnit.reserve(v.n); v.molIid.reserve(v.n); v.molEntity.reserve(v.n);
  for (const int g : atoms) {
    v.element.push_back(a.element[g]);
    v.charge.push_back(a.charge[g]);
    v.isPolymer.push_back(a.isPolymer[g]);
    v.chainId.push_back(a.chainId[g]);
    v.chainIid.push_back(a.chainIid[g]);
    v.resId.push_back(a.resId[g]);
    v.insCode.push_back(a.insCode[g]);
    v.resName.push_back(a.resName[g]);
    v.atomName.push_back(a.atomName[g]);
    v.pnUnit.push_back(a.pnUnit[g]);
    v.molIid.push_back(a.molIid[g]);
    v.molEntity.push_back(a.molEntity[g]);
  }
  v.bonds.reserve(a.bonds.size());
  for (size_t k = 0; k < a.bonds.size(); ++k) {
    const int b0 = a.bonds[k].first, b1 = a.bonds[k].second;
    if (b0 >= 0 && b0 < a.n && b1 >= 0 && b1 < a.n) {
      const int p = local[b0], q = local[b1];
      if (p >= 0 && q >= 0) v.bonds.push_back({p, q, a.bondType[k]});
    }
  }
  return v;
}

struct Comparison { bool ok = false; double rmsd = NAN; int n = 0; };

/** `structureComparison`. */
inline Comparison structureComparison(const std::vector<double>& gt, const std::vector<double>& pred,
                                      const std::vector<uint8_t>& gtAlign, const std::vector<uint8_t>& predAlign,
                                      const std::vector<uint8_t>& gtSubset, const std::vector<uint8_t>& predSubset) {
  auto pick = [](const std::vector<double>& c, const std::vector<uint8_t>& mask) {
    std::vector<int> out;
    const size_t lim = std::min(mask.size(), c.size() / 3);
    for (size_t i = 0; i < lim; ++i) if (mask[i] && symmetry::finiteAt(c, (int)i)) out.push_back((int)i);
    return out;
  };
  Comparison r;
  const std::vector<int> ga = pick(gt, gtAlign), pa = pick(pred, predAlign);
  if (ga.size() != pa.size() || ga.empty()) return r;
  const FitMap fit = fitOnto(gt, pred, ga, pa);
  std::vector<double> moved(pred.size());
  for (size_t i = 0; i < pred.size() / 3; ++i) {
    const auto v = fit(pred[i * 3], pred[i * 3 + 1], pred[i * 3 + 2]);
    for (int c = 0; c < 3; ++c) moved[i * 3 + c] = v[c];
  }
  const std::vector<int> gs = pick(gt, gtSubset), ps = pick(moved, predSubset);
  if (gs.size() != ps.size()) return r;
  r.ok = true;
  if (gs.empty()) return r;
  double sq = 0;
  for (size_t k = 0; k < gs.size(); ++k) {
    for (int c = 0; c < 3; ++c) {
      const double d = gt[(size_t)gs[k] * 3 + c] - moved[(size_t)ps[k] * 3 + c];
      sq += d * d;
    }
  }
  r.rmsd = std::sqrt(sq / gs.size());
  r.n = (int)gs.size();
  return r;
}

inline std::vector<int> classesOf(const std::vector<uint8_t>& subset) {
  bool all = true;
  for (const uint8_t m : subset) all = all && m;
  if (all) return {};
  std::vector<int> c(subset.size());
  for (size_t i = 0; i < subset.size(); ++i) c[i] = subset[i] ? 0 : -1;
  return c;
}

/** `motifRmsd`. */
template <class Sel>
inline Values motifRmsd(const Array& a, const std::vector<double>& cwi, Sel selected) {
  if (a.n < 0)
    throw std::out_of_range("rfd4p::metrics::motifRmsd: negative atom count");
  if (a.n == 0) return {};
  const size_t n = (size_t)a.n;
  if (a.coordGroup.size() < n)
    throw std::out_of_range("rfd4p::metrics::motifRmsd: coordGroup shorter than a.n");
  struct GroupBucket {
    std::vector<int> atoms;
    std::vector<uint8_t> mask;
    bool anySelected = false;
  };
  std::map<int, GroupBucket> groups;
  for (int i = 0; i < a.n; ++i) {
    GroupBucket& gb = groups[a.coordGroup[i]];
    gb.atoms.push_back(i);
    const uint8_t m = selected(i) ? 1 : 0;
    gb.mask.push_back(m);
    if (m) gb.anySelected = true;
  }
  std::vector<const GroupBucket*> active;
  active.reserve(groups.size());
  for (const auto& kv : groups) {
    if (kv.second.anySelected) active.push_back(&kv.second);
  }
  if (active.empty()) return {};
  if (a.bondType.size() < a.bonds.size() || a.coord.size() / 3 < n || cwi.size() / 3 < n ||
      a.element.size() < n || a.charge.size() < n || a.isPolymer.size() < n || a.chainId.size() < n ||
      a.chainIid.size() < n || a.resId.size() < n || a.insCode.size() < n || a.resName.size() < n ||
      a.atomName.size() < n || a.pnUnit.size() < n || a.molIid.size() < n || a.molEntity.size() < n) {
    throw std::out_of_range("rfd4p::metrics::motifRmsd: array column or cwi shorter than a.n");
  }

  std::vector<int> atomGroup((size_t)a.n, -1), atomLocal((size_t)a.n, -1);
  for (size_t gi = 0; gi < active.size(); ++gi) {
    const auto& atoms = active[gi]->atoms;
    for (size_t k = 0; k < atoms.size(); ++k) {
      atomGroup[atoms[k]] = (int)gi;
      atomLocal[atoms[k]] = (int)k;
    }
  }
  std::vector<std::vector<symmetry::Bond>> groupBonds(active.size());
  for (size_t k = 0; k < a.bonds.size(); ++k) {
    const int b0 = a.bonds[k].first, b1 = a.bonds[k].second;
    if (b0 >= 0 && b0 < a.n && b1 >= 0 && b1 < a.n) {
      const int g0 = atomGroup[b0];
      if (g0 >= 0 && g0 == atomGroup[b1]) {
        groupBonds[(size_t)g0].push_back({atomLocal[b0], atomLocal[b1], a.bondType[k]});
      }
    }
  }

  int total = 0;
  double weighted = 0;
  for (size_t gi = 0; gi < active.size(); ++gi) {
    const auto& atoms = active[gi]->atoms;
    const auto& mask = active[gi]->mask;
    symmetry::View view;
    view.n = (int)atoms.size();
    view.element.reserve(view.n); view.charge.reserve(view.n); view.isPolymer.reserve(view.n);
    view.chainId.reserve(view.n); view.chainIid.reserve(view.n); view.resId.reserve(view.n);
    view.insCode.reserve(view.n); view.resName.reserve(view.n); view.atomName.reserve(view.n);
    view.pnUnit.reserve(view.n); view.molIid.reserve(view.n); view.molEntity.reserve(view.n);
    std::vector<double> pred(atoms.size() * 3), gt(atoms.size() * 3);
    for (size_t k = 0; k < atoms.size(); ++k) {
      const int g = atoms[k];
      view.element.push_back(a.element[g]);
      view.charge.push_back(a.charge[g]);
      view.isPolymer.push_back(a.isPolymer[g]);
      view.chainId.push_back(a.chainId[g]);
      view.chainIid.push_back(a.chainIid[g]);
      view.resId.push_back(a.resId[g]);
      view.insCode.push_back(a.insCode[g]);
      view.resName.push_back(a.resName[g]);
      view.atomName.push_back(a.atomName[g]);
      view.pnUnit.push_back(a.pnUnit[g]);
      view.molIid.push_back(a.molIid[g]);
      view.molEntity.push_back(a.molEntity[g]);
      for (int c = 0; c < 3; ++c) {
        pred[k * 3 + c] = a.coord[(size_t)g * 3 + c];
        gt[k * 3 + c] = cwi[(size_t)g * 3 + c];
      }
    }
    view.bonds = std::move(groupBonds[gi]);
    gt = symmetry::permuteGtSubunits(pred, gt, view, mask, mask, true);
    const std::vector<int> classes = classesOf(mask);
    gt = symmetry::permuteGtAtoms(pred, gt, view, classes.empty() ? nullptr : &classes, &mask);
    const Comparison r = structureComparison(gt, pred, mask, mask, mask, mask);
    if (!r.ok || r.n == 0) continue;
    total += r.n;
    weighted += r.rmsd * r.rmsd * r.n;
  }
  if (total == 0) return {};
  return {{"rmsd", std::sqrt(weighted / total)}};
}

/** `inputView`: the input's indexed atoms, multi-residue polymers' terminal OXT/OP3 dropped. */
inline symmetry::View inputView(const Inputs& in, std::vector<double>& coord, std::vector<uint8_t>& isProtein) {
  const int total = (int)(in.inAtom.size() / IN_ATOM_WORDS);
  auto row = [&](int i) { return &in.inAtom[(size_t)i * IN_ATOM_WORDS]; };
  auto text = [&](int i, int at, int words) { return unpackString(row(i) + at, words); };
  std::vector<int> kept;
  for (int i = 0; i < total; ++i) if (row(i)[1] & 1) kept.push_back(i);
  // Words: 0 slot, 1 flags, 2 chain type, 3 charge, 4 residue id, 5-7 coordinates, 8 atom name,
  // 9-10 residue name, 11 element, 12 chain, 13 insertion code, 14-17 chain instance,
  // 18-21 pn_unit, 22 molecule, 23 entity.
  auto samePacked = [](const int* a, const int* b, int words) -> bool {
    for (int k = 0; k < words * 4; ++k) {
      const char ca = (char)(((uint32_t)a[k / 4] >> (8 * (k % 4))) & 0xffu);
      const char cb = (char)(((uint32_t)b[k / 4] >> (8 * (k % 4))) & 0xffu);
      if (ca != cb) return false;
      if (!ca) return true;
    }
    return true;
  };
  std::unordered_map<std::string, int> residues;
  residues.reserve(32);
  for (size_t k = 0; k < kept.size(); ++k) {
    const int i = kept[k];
    const int* ri = row(i);
    if (k == 0 || ri[4] != row(kept[k - 1])[4] ||
        !samePacked(ri + 12, row(kept[k - 1]) + 12, 1) ||
        !samePacked(ri + 13, row(kept[k - 1]) + 13, 1)) {
      ++residues[text(i, 14, 4)];
    }
  }
  auto protein = [](int t) { return t == 5 || t == 6 || t == 0; };
  auto nucleic = [](int t) { return t == 3 || t == 7 || t == 4; };
  std::vector<int> atoms;
  atoms.reserve(kept.size());
  for (const int i : kept) {
    const int* ri = row(i);
    const int type = ri[2];
    const uint32_t w8 = (uint32_t)ri[8];
    const bool isOxt = ((w8 & 0x00ffffffu) == (uint32_t)('O' | ('X' << 8) | ('T' << 16))) && ((w8 >> 24) == 0);
    const bool isOp3 = ((w8 & 0x00ffffffu) == (uint32_t)('O' | ('P' << 8) | ('3' << 16))) && ((w8 >> 24) == 0);
    const bool terminal = (isOxt && protein(type)) || (isOp3 && nucleic(type));
    if (terminal && residues[text(i, 14, 4)] > 1 && !(ri[1] & 2)) continue;
    atoms.push_back(i);
  }
  symmetry::View v;
  v.n = (int)atoms.size();
  std::vector<int> local(total, -1);
  coord.assign(atoms.size() * 3, NAN);
  isProtein.assign(atoms.size(), 0);
  v.element.reserve(v.n); v.charge.reserve(v.n); v.isPolymer.reserve(v.n);
  v.chainId.reserve(v.n); v.chainIid.reserve(v.n); v.resId.reserve(v.n);
  v.insCode.reserve(v.n); v.resName.reserve(v.n); v.atomName.reserve(v.n);
  v.pnUnit.reserve(v.n); v.molIid.reserve(v.n); v.molEntity.reserve(v.n);
  for (size_t k = 0; k < atoms.size(); ++k) {
    const int i = atoms[k];
    const int* r = row(i);
    local[i] = (int)k;
    for (int c = 0; c < 3; ++c) {
      float f;
      memcpy(&f, &r[5 + c], 4);
      coord[k * 3 + c] = f;
    }
    isProtein[k] = (r[1] & 4) != 0;
    v.element.push_back(text(i, 11, 1));
    v.charge.push_back(r[3]);
    v.isPolymer.push_back((r[1] & 8) != 0);
    v.chainId.push_back(text(i, 12, 1));
    v.chainIid.push_back(text(i, 14, 4));
    v.resId.push_back(r[4]);
    v.insCode.push_back(text(i, 13, 1));
    v.resName.push_back(text(i, 9, 2));
    v.atomName.push_back(text(i, 8, 1));
    v.pnUnit.push_back(text(i, 18, 4));
    v.molIid.push_back(r[22]);
    v.molEntity.push_back(r[23]);
  }
  v.bonds.reserve(in.inBonds.size() / 3);
  for (size_t k = 0; k + 2 < in.inBonds.size(); k += 3) {
    const int b0 = in.inBonds[k], b1 = in.inBonds[k + 1];
    if (b0 >= 0 && b0 < total && b1 >= 0 && b1 < total) {
      const int p = local[b0], q = local[b1];
      if (p >= 0 && q >= 0) v.bonds.push_back({p, q, in.inBonds[k + 2]});
    }
  }
  return v;
}

/** `ca_rmsd_to_input`. */
inline Values caRmsdToInput(const Array& a, const Inputs& in) {
  std::vector<double> gt;
  std::vector<uint8_t> gtProtein;
  const symmetry::View gtView = inputView(in, gt, gtProtein);
  std::vector<uint8_t> gtCa(gtView.n), predCa(a.n);
  for (int i = 0; i < gtView.n; ++i) gtCa[i] = gtProtein[i] && gtView.atomName[i] == "CA";
  for (int i = 0; i < a.n; ++i) predCa[i] = a.isProtein[i] && a.atomName[i] == "CA";
  const std::vector<double> pred(a.coord.begin(), a.coord.end());
  if (gtView.n == a.n) {
    gt = symmetry::permuteGtSubunits(pred, gt, gtView, gtCa, gtCa, true);
    const std::vector<int> classes = classesOf(gtCa);
    gt = symmetry::permuteGtAtoms(pred, gt, gtView, classes.empty() ? nullptr : &classes, &gtCa);
  }
  const Comparison r = structureComparison(gt, pred, gtCa, predCa, gtCa, predCa);
  if (!r.ok) return {};
  return {{"rmsd", r.rmsd}};
}

struct Gate { std::vector<std::string> any, all, no; };
inline bool applies(const Gate& g, const std::vector<std::string>& tags) {
  auto has = [&](const std::string& t) { return std::find(tags.begin(), tags.end(), t) != tags.end(); };
  bool ok = true;
  for (const auto& t : g.all) ok = ok && has(t);
  if (!g.any.empty()) {
    bool one = false;
    for (const auto& t : g.any) one = one || has(t);
    ok = ok && one;
  }
  for (const auto& t : g.no) ok = ok && !has(t);
  return ok;
}

struct Result {
  Values metrics;
  struct Filter { std::string name; bool pass, present; };
  std::vector<Filter> filters;
  bool pass = true;
};

/** `designMetrics`: every metric the tags admit, keyed `<metric>.<value>`, and the verdict. */
inline Result designMetrics(const std::vector<AtomRecord>& rec, const Inputs& in, const Insertion& proposed,
                            const std::vector<std::string>& tags) {
  const Array a = designArray(rec, in);
  Result out;
  std::unique_ptr<Secondary> ss;
  auto sse = [&]() -> const Secondary& { if (!ss) ss.reset(new Secondary(secondaryStructure(a))); return *ss; };
  std::vector<double> cwi;
  bool staged = false;
  auto motifReference = [&]() -> const std::vector<double>& {
    if (!staged) {
      if (!coordsWithInsertion(a, in, proposed, cwi)) {
        throw std::runtime_error(
            "a motif RMSD needs the design's coordinate-conditioned atoms, and this job has none: upstream "
            "raises here too ('coords-with-insertion' is never staged), so its '3d_coordinate_conditioning' / "
            "'internal_coordinate_conditioning' / 'unindexed' tag does not apply");
      }
      staged = true;
    }
    return cwi;
  };
  struct Entry { const char* name; Gate gate; std::function<Values()> fn; };
  const std::vector<Entry> entries = {
      {"amino_acid_composition", {}, [&] { return aminoAcidComposition(a); }},
      {"bond_length_metrics", {{"design"}, {}, {"small_molecule_only", "structure_prediction"}}, [&] { return bondLengthMetrics(a); }},
      {"clash_metrics", {{"design", "structure_prediction"}, {}, {"small_molecule_only"}}, [&] { return clashMetrics(a); }},
      {"hotspot_obedience", {{"hotspot_conditioning"}, {}, {}}, [&] { return hotspotObedience(a); }},
      {"sequence_adherence", {{"design"}, {}, {}}, [&] { return sequenceAdherence(a); }},
      {"sequence_probability_adherence", {{"design"}, {}, {}}, [&] { return sequenceProbabilityAdherence(a); }},
      {"sse_distribution", {{"design"}, {}, {"small_molecule_only", "structure_prediction"}}, [&] { return sseDistribution(a, sse()); }},
      {"sse_accuracy", {{"design"}, {}, {"small_molecule_only", "structure_prediction"}}, [&] { return sseAccuracy(a, sse()); }},
      {"unindexed_insertion_mapping", {{}, {"unindexed"}, {}}, [&] { return unindexedInsertionMapping(a, in, proposed); }},
      {"sequence_similarity_to_input", {{"partial_diffusion"}, {}, {}}, [&] { return sequenceSimilarityToInput(a, in); }},
      {"design_motif_allatom_rmsd", {{"3d_coordinate_conditioning", "unindexed", "internal_coordinate_conditioning"}, {}, {}},
       [&] { return motifRmsd(a, motifReference(), [&](int i) { return a.crdsrc[i] != 0; }); }},
      {"design_unindexed_motif_allatom_rmsd", {{}, {"unindexed"}, {}},
       [&] { return motifRmsd(a, motifReference(), [&](int i) { return a.crdsrc[i] && a.uii[i]; }); }},
      {"ca_rmsd_to_input", {{"partial_diffusion"}, {}, {}}, [&] { return caRmsdToInput(a, in); }},
  };
  for (const Entry& e : entries) {
    if (!applies(e.gate, tags)) continue;
    for (const auto& [k, v] : e.fn()) out.metrics.push_back({std::string(e.name) + "." + k, v});
  }
  struct FilterSpec { const char* name; Gate gate; std::vector<std::pair<std::string, double>> max; };
  const std::vector<FilterSpec> filters = {
      {"unknown_residue_filter", {}, {{"amino_acid_composition.n_generated_unknown_residues", 0}}},
      {"sequence_adherence_filter", {{"design"}, {}, {}}, {{"sequence_adherence.n_violations", 0}}},
      {"unindexed_insertion_mapping_filter", {{}, {"unindexed"}, {}},
       {{"unindexed_insertion_mapping.n_unmapped_tokens", 0}, {"unindexed_insertion_mapping.n_sequence_mismatches", 0}}},
      {"insertion_rmsd_filter", {{}, {"unindexed", "insertion_rmsd_filter"}, {}}, {{"unindexed_metrics.insertion_rmsd", 1.0}}},
      {"motif_rmsd_filter", {{}, {"motif_rmsd_filter"}, {}}, {{"motif_rmsd.rmsd", 1.0}}},
      {"ligand_clash_filter", {{}, {"ligand_clash_filter"}, {"no_ligand"}},
       {{"clash_metrics.frac_atoms_clashing_inter_residue_polymer_ligand_1p5A", 0}}},
  };
  for (const FilterSpec& f : filters) {
    if (!applies(f.gate, tags)) continue;
    bool ok = true, present = true;
    for (const auto& bound : f.max) {
      const auto it = std::find_if(out.metrics.begin(), out.metrics.end(),
                                   [&](const auto& kv) { return kv.first == bound.first; });
      if (it == out.metrics.end()) { present = false; ok = false; continue; }
      if (!(it->second <= bound.second)) ok = false;
    }
    out.filters.push_back({f.name, ok, present});
    out.pass = out.pass && ok;
  }
  return out;
}

/** The result as design-metrics.mjs writes it: NaN as the string "NaN". */
inline std::string toJson(const Result& r) {
  auto num = [](double v) { return std::isnan(v) ? std::string("\"NaN\"") : jsNumber(v); };
  std::string s = "{\"metrics\":{";
  for (size_t k = 0; k < r.metrics.size(); ++k) {
    s += (k ? "," : "") + std::string("\"") + r.metrics[k].first + "\":" + num(r.metrics[k].second);
  }
  s += "},\"preOracle\":{\"pass\":" + std::string(r.pass ? "true" : "false") + ",\"filters\":{";
  for (size_t k = 0; k < r.filters.size(); ++k) {
    s += (k ? "," : "") + std::string("\"") + r.filters[k].name + "\":{\"pass\":" +
         (r.filters[k].pass ? "true" : "false") + ",\"allMetricsPresent\":" +
         (r.filters[k].present ? "true" : "false") + "}";
  }
  return s + "}}}";
}

}  // namespace metrics
}  // namespace rfd4p
