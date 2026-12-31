// The restoration's two seams (inchi_restore.h's RestoreHooks), without the InChI library: LocalFold's
// shared/chem/inchi-fixmobh.js (NormalizeAndCompare's FixMobileHRestoredStructure with FillOutCMP2MHINCHI,
// RunBnsTestOnce and EvaluateChargeChanges) and inchi-protons.js (AddProtonAndIsoHBalanceToMobHStruct,
// AddRemProtonsInRestrStruct, AddRemoveProtonsRestr, MakeProtonComponent, the stereo marks), line for line, held to the
// JavaScript byte for byte. InChI 1.07.3 (IUPAC/InChI Trust, MIT); the library is an oracle of the JavaScript, never a
// dependency. Both re-InChIfy restored components through inchi_norm.h. nativeRestoreHooks() is what restoreParsed
// takes to run them; a fix-up case the corpora never reach throws "... is not ported", as the JavaScript does.
#pragma once
#include <algorithm>
#include <climits>
#include <memory>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "inchi_restore.h"
#include "inchi_norm.h"

namespace lf::chem::inchi {
namespace fixmobh_detail {

using norm_detail::NormInpAtom;
using norm_detail::NormCompView;

constexpr int FORBIDDEN_TEMP = 2;   // BNS_EDGE_FORBIDDEN_TEMP, NormalizeAndCompare's forbidden_edge_mask
constexpr int TGRF_MINUS_FIRST = 1;
constexpr int MAX_DIFF_FIXH = 256;
constexpr int MAX_DIFF_MOBH = 256;
constexpr int VT_ATOM_ = 0x1;
constexpr int VT_TGROUP_ = 0x4;
constexpr int VT_C_GROUP_ = 0x10;
constexpr int VT_SUPER_TGROUP_ = 0x20;
constexpr int VT_C_NEGATIVE_ = 0x100;
inline bool IS_C_GR(int t) { return (t & (VT_SUPER_TGROUP_ | VT_C_GROUP_)) == VT_C_GROUP_; }
inline bool ANY_VERT_TYPE(int t) { return (t & (VT_ATOM_ | VT_TGROUP_ | VT_C_GROUP_)) && !(t & VT_SUPER_TGROUP_); }
constexpr int TCG_PLUS = 16;
constexpr int TCG_MINUS = 17;

[[noreturn]] inline void notPorted(const std::string& what) {
  throw std::runtime_error("inchi-fixmobh: " + what + " is not ported");
}

// ---------------------------------------------------------------- RunBnsTestOnce and EvaluateChargeChanges
constexpr int VF_USED_IN = 1;
constexpr int VF_USED_OUT = 2;
constexpr int VF_USED_ALL = 3;
struct VF { int type = 0, v = NO_VERTEX, eIn = NO_VERTEX, eOut = NO_VERTEX, deltaIn = 0, deltaOut = 0, bUsed = 0; };

inline int deltaChargeFromVF(Network& net, std::vector<ValAt>& pVA, int numAtoms, VF& vf) {
  const int ieIn1 = (!(vf.bUsed & VF_USED_IN) && vf.eIn >= 0 && vf.deltaIn) ? vf.eIn + 1 : NO_VERTEX;
  const int ieOut1 = (!(vf.bUsed & VF_USED_OUT) && vf.eOut >= 0 && vf.deltaOut) ? vf.eOut + 1 : NO_VERTEX;
  if (!(vf.type & VT_C_GROUP_) || (vf.type & VT_SUPER_TGROUP_) || (ieIn1 == NO_VERTEX && ieOut1 == NO_VERTEX)) return 0;
  int v = NO_VERTEX;
  for (int i = 0; i < numAtoms; i += 1) {
    const int e = (vf.type & VT_C_NEGATIVE_) ? pVA[i].nCMinusGroupEdge : pVA[i].nCPlusGroupEdge;
    if (e == ieIn1 || e == ieOut1) { v = i; break; }
  }
  if (v == NO_VERTEX) return 0;
  int initCharge = pVA[v].cInitCharge;
  int plusFlow = 0, minusFlow = 0;
  const int eCPlus = pVA[v].nCPlusGroupEdge - 1;
  const int eCMinus = pVA[v].nCMinusGroupEdge - 1;
  if (eCPlus >= 0) plusFlow = net.edges[eCPlus].cap - net.edges[eCPlus].flow;
  if (eCMinus >= 0) minusFlow = -net.edges[eCMinus].flow;
  initCharge += plusFlow + minusFlow;
  int deltaCharge = 0;
  if (!(vf.bUsed & VF_USED_OUT) && (vf.eOut == eCPlus || vf.eOut == eCMinus)) {
    deltaCharge -= vf.deltaOut;
    vf.bUsed |= VF_USED_OUT;
  }
  if (!(vf.bUsed & VF_USED_IN) && (vf.eIn == eCPlus || vf.eIn == eCMinus)) {
    deltaCharge -= vf.deltaIn;
    vf.bUsed |= VF_USED_IN;
  }
  if (!initCharge && deltaCharge) return 1;
  if (initCharge && initCharge + deltaCharge == 0) return -1;
  return 0;
}

inline int evaluateChargeChanges(Network& net, std::vector<ValAt>& pVA, int numAtoms, const std::vector<int>& path,
                                 int start, int end, int delta0) {
  VF vf[4];
  int v1 = start;
  int v2 = NO_VERTEX;
  int delta = delta0;
  int iPrev = 0;
  int numDeltaCharge = 0;
  if (ANY_VERT_TYPE(net.vertices[v1].type)) {
    vf[2].type = net.vertices[v1].type;
    vf[2].v = v1;
    iPrev = 2;
  }
  const int n = (int)path.size();
  for (int i = 0; i < n; i += 1, delta = -delta, v1 = v2) {
    const int ie = path[i];
    const BnsEdge& edge = net.edges[ie];
    if (iPrev) {
      vf[2].eOut = ie;
      vf[2].deltaOut = delta;
    }
    v2 = edge.n12 ^ v1;
    const int t2 = net.vertices[v2].type;
    if ((ANY_VERT_TYPE(t2) || i == n - 1) && (vf[0].type & VT_C_GROUP_) && vf[0].bUsed != VF_USED_ALL) {
      numDeltaCharge += deltaChargeFromVF(net, pVA, numAtoms, vf[0]);
    }
    if (ANY_VERT_TYPE(t2)) {
      vf[0] = vf[1]; vf[1] = vf[2]; vf[2] = vf[3];
      vf[2].v = v2;
      vf[2].type = t2;
      vf[2].eIn = ie;
      vf[2].deltaIn = delta;
      iPrev = 2;
    } else if (i == n - 1) {
      vf[0] = vf[1]; vf[1] = vf[2]; vf[2] = vf[3];
      iPrev = 1;
    } else {
      iPrev = 0;
    }
    if (iPrev && (vf[1].type & VT_ATOM_)) {
      const int v = vf[1].v;
      int initCharge = pVA[v].cInitCharge;
      int plusFlow = 0, minusFlow = 0;
      const int eCPlus = pVA[v].nCPlusGroupEdge - 1;
      const int eCMinus = pVA[v].nCMinusGroupEdge - 1;
      if (eCPlus >= 0) plusFlow = net.edges[eCPlus].cap - net.edges[eCPlus].flow;
      if (eCMinus >= 0) minusFlow = -net.edges[eCMinus].flow;
      initCharge += plusFlow + minusFlow;
      int deltaCharge = 0;
      if (vf[0].type & VT_TGROUP_) { /* nDeltaH, not read here */ } else if ((vf[0].type & VT_C_GROUP_) && !(vf[0].bUsed & VF_USED_OUT)) {
        if (vf[0].eOut == eCPlus || vf[0].eOut == eCMinus) {
          deltaCharge -= vf[0].deltaOut;
          vf[0].bUsed |= VF_USED_OUT;
        }
      }
      if (vf[2].type & VT_TGROUP_) { /* nDeltaH */ } else if ((vf[2].type & VT_C_GROUP_) && !(vf[2].bUsed & VF_USED_IN)) {
        if (vf[2].eIn == eCPlus || vf[2].eIn == eCMinus) {
          deltaCharge -= vf[2].deltaIn;
          vf[2].bUsed |= VF_USED_IN;
        }
      }
      if (!initCharge && deltaCharge) numDeltaCharge += 1;
      else if (initCharge && initCharge + deltaCharge == 0) numDeltaCharge -= 1;
      vf[1].bUsed = VF_USED_ALL;
    }
  }
  for (int j = 0; j < 3; j += 1) numDeltaCharge += deltaChargeFromVF(net, pVA, numAtoms, vf[j]);
  if (v2 != end) throw std::runtime_error("inchi-fixmobh: BNS_PROGRAM_ERR in EvaluateChargeChanges");
  return numDeltaCharge;
}

struct TestOnce { int ret = 0, first = NO_VERTEX, last = NO_VERTEX, deltaCharge = 0; };

inline TestOnce runBnsTestOnce(Network& net, std::vector<ValAt>& pVA, int numAtoms) {
  net.hasAltPath = true;
  net.altPath.clear();
  net.altStart = NO_VERTEX;
  net.altEnd = NO_VERTEX;
  net.altDelta = 0;
  const int delta = balancedNetworkSearch(net, false);
  std::vector<int> path = net.altPath;
  net.hasAltPath = false;
  net.altPath.clear();
  if (delta > 0) {
    const int deltaCharge = evaluateChargeChanges(net, pVA, numAtoms, path, net.altStart, net.altEnd, net.altDelta);
    return TestOnce{delta, net.altStart, net.altEnd, deltaCharge};
  }
  return TestOnce{delta, NO_VERTEX, NO_VERTEX, 0};
}

inline int chargeFlowerUpperEdge(Network& net, int nChargeEdge) {
  if (nChargeEdge < 0) return NO_VERTEX;
  const BnsEdge& pe = net.edges[nChargeEdge];
  int vc = pe.n1;
  if (!IS_C_GR(net.vertices[vc].type)) vc ^= pe.n12;
  const int v0 = vc ^ pe.n12;
  const BnsVertex& pv0 = net.vertices[v0];
  if (pv0.type & VT_ATOM_) return NO_VERTEX;
  int pe1[3] = {0, 0, 0};
  int v1[3] = {0, 0, 0};
  int i = 0, j = 0;
  for (; i < (int)pv0.edges.size() && j < 3; i += 1) {
    pe1[j] = pv0.edges[i];
    v1[j] = net.edges[pe1[j]].n12 ^ v0;
    const int t = net.vertices[v1[j]].type;
    if (vc != v1[j] && !(t & VT_ATOM_) && !IS_C_GR(t)) j += 1;
  }
  if (j != 2 || i != (int)pv0.edges.size()) return NO_VERTEX;
  int i0, i1;
  auto deg = [&](int k) { return (int)net.vertices[v1[k]].edges.size(); };
  if (deg(1) == 2 && deg(0) == 3) { i0 = 1; i1 = 0; } else if (deg(0) == 2 && deg(1) == 3) { i0 = 0; i1 = 1; } else return NO_VERTEX;
  const int vt = v1[i1];
  int k = 0;
  for (int e : net.vertices[vt].edges) {
    const int v = net.edges[e].n12 ^ vt;
    if (v == v0) k += 1;
    if (v == v1[i0]) k += 2;
    if (net.vertices[v].type & VT_ATOM_) k += 4;
  }
  if (k != 7) return NO_VERTEX;
  return pe1[i0];
}

// GetPlusMinusVertex, including its `neighbor12 ^ eMinusSuper` (an edge index, not a vertex)
inline int plusMinusVertex(Built& built, int numAtoms, int checkPlus, int checkMinus) {
  Network& net = built.net;
  auto& pTCG = built.pTCG;
  int vPM1 = NO_VERTEX, vPM2 = NO_VERTEX;
  int k = built.nGroup[TCG_PLUS];
  if (k >= 0) {
    const int ePlus = pTCG[k].forwardEdge;
    const int vPlus = pTCG[k].vertex;
    if (ePlus > 0 && vPlus >= numAtoms && !(net.edges[ePlus].forbidden && checkPlus)) vPM1 = net.edges[ePlus].n12 ^ vPlus;
  }
  k = built.nGroup[TCG_MINUS];
  if (k >= 0) {
    const int eMinus = pTCG[k].forwardEdge;
    if (eMinus > 0 && pTCG[k].vertex >= numAtoms && !(net.edges[eMinus].forbidden && checkMinus)) vPM2 = net.edges[eMinus].n12 ^ eMinus;
  }
  if ((checkPlus && vPM1 == NO_VERTEX) || (checkMinus && vPM2 == NO_VERTEX)) return NO_VERTEX;
  return vPM1 != NO_VERTEX ? vPM1 : vPM2;
}

// ---------------------------------------------------------------- FillOutCMP2MHINCHI
struct TiGroup { int num0 = 0, num1 = 0; std::vector<int> endpoints; };
struct Cmp2mh {
  int nNumTgInChI = 0, nNumTgRevrs = 0, bHasDifference = 0;
  int TgN[2] = {0, 0}, TgO[2] = {0, 0}, TgNH[2] = {0, 0}, TgNH2[2] = {0, 0}, TgNMinus[2] = {0, 0}, TgNHMinus[2] = {0, 0};
  int TgOH[2] = {0, 0}, TgOMinus[2] = {0, 0}, TgDBNH[2] = {0, 0}, TgDBNMinus[2] = {0, 0}, TgDBN[2] = {0, 0}, TgDBO[2] = {0, 0};
  int nNumTgDiffH = 0, nNumTgDiffMinus = 0, nNumTgHInChI = 0, nNumTgMInChI = 0, nNumTgHRevrs = 0, nNumTgMRevrs = 0;
  int nNumDiffMobH = 0, nNumEndpInChI = 0, nNumEndpRevrs = 0, len_c2at = 0;
  int nChargeMobHInChI = 0, nChargeMobHRevrs = 0;
};
constexpr int INCHI_ = 0, REVRS_ = 1;

inline Cmp2mh fillOutCmp2mh(const std::vector<TiGroup>& ti, const std::vector<int>& fixedH, const std::vector<RestoreAtom>& at2,
                            const std::vector<ValAt>& pVA, const NormCompView& rev, int chargeInChI) {
  Cmp2mh c;
  c.nNumTgInChI = (int)ti.size();
  c.nNumTgRevrs = (int)rev.tgroups.size();
  c.bHasDifference |= c.nNumTgInChI != c.nNumTgRevrs ? 1 : 0;
  auto count = [&](int side, const std::vector<int>& endpoints) {
    for (int iat : endpoints) {
      if (iat < 0 || (size_t)iat >= pVA.size() || (size_t)iat >= at2.size()) {
        throw std::out_of_range("inchi-fixmobh: mobile-H endpoint atom index out of range");
      }
      const int isN = pVA[iat].cNumValenceElectrons == 5 && pVA[iat].cPeriodicRowNumber == 1 ? 1 : 0;
      const int isO = pVA[iat].cNumValenceElectrons == 6 ? 1 : 0;
      if (isN + isO != 1) throw std::runtime_error("inchi-fixmobh: RI_ERR_SYNTAX (a mobile-H endpoint that is neither N nor O)");
      c.TgN[side] += isN;
      c.TgO[side] += isO;
      const RestoreAtom& a = at2[iat];
      if (a.chemBondsValence == a.valence) {
        if (isN) {
          c.TgNH[side] += a.charge == 0 && a.numH == 1 ? 1 : 0;
          c.TgNH2[side] += a.charge == 0 && a.numH == 2 ? 1 : 0;
          c.TgNMinus[side] += a.charge == -1 && a.numH == 0 ? 1 : 0;
          c.TgNHMinus[side] += a.charge == -1 && a.numH == 1 ? 1 : 0;
        } else {
          c.TgOH[side] += a.charge == 0 && a.numH == 1 ? 1 : 0;
          c.TgOMinus[side] += a.charge == -1 && a.numH == 0 ? 1 : 0;
        }
      } else if (a.chemBondsValence == a.valence + 1) {
        if (isN) {
          c.TgDBNH[side] += a.charge == 0 && a.numH == 1 ? 1 : 0;
          c.TgDBNMinus[side] += a.charge == -1 && a.numH == 0 ? 1 : 0;
          c.TgDBN[side] += a.charge == 0 && a.numH == 0 ? 1 : 0;
        } else {
          c.TgDBO[side] += a.charge == 0 && a.numH == 0 ? 1 : 0;
        }
      }
    }
  };
  for (const auto& g : ti) count(INCHI_, g.endpoints);
  for (const auto& g : rev.tgroups) count(REVRS_, g.endpoints);
  // One_ti: MakeOneInChIOutOfStrFromINChI adds num[1] to num[0] once more
  auto revNum0 = [](const norm_detail::NormTGroupView& g) { return g.numH + g.numMinus; };
  size_t i = 0;
  for (; i < ti.size() && i < rev.tgroups.size(); i += 1) {
    const int hI = ti[i].num0 - ti[i].num1;
    const int mI = ti[i].num1;
    const int hR = revNum0(rev.tgroups[i]) - rev.tgroups[i].numMinus;
    const int mR = rev.tgroups[i].numMinus;
    c.bHasDifference |= hI != hR ? 1 : 0;
    c.bHasDifference |= mI != mR ? 1 : 0;
    if (ti[i].endpoints.size() == rev.tgroups[i].endpoints.size()) {
      if (hI != hR) c.nNumTgDiffH += 1;
      if (mI != mR) c.nNumTgDiffMinus += 1;
    }
    c.bHasDifference |= ti[i].endpoints.size() != rev.tgroups[i].endpoints.size() ? 1 : 0;
    c.nNumTgHInChI += hI; c.nNumTgMInChI += mI; c.nNumTgHRevrs += hR; c.nNumTgMRevrs += mR;
  }
  for (size_t k = i; k < ti.size(); k += 1) {
    c.nNumTgHInChI += ti[k].num0 - ti[k].num1;
    c.nNumTgMInChI += ti[k].num1;
    c.bHasDifference |= 1;
  }
  for (size_t k = i; k < rev.tgroups.size(); k += 1) {
    const auto& g = rev.tgroups[k];
    c.nNumTgHRevrs += revNum0(g) - g.numMinus;
    c.nNumTgMRevrs += g.numMinus;
    c.bHasDifference |= 1;
  }
  if (rev.atoms.size() < at2.size()) {
    throw std::out_of_range("inchi-fixmobh: rev.atoms shorter than at2");
  }
  int j = 0;
  for (size_t a = 0; a < at2.size(); a += 1) {
    const int endptInChI = at2[a].endpoint;
    const int endptRevrs = rev.atoms[a].endpoint;
    const int mobHInChI = a < fixedH.size() ? fixedH[a] : INT32_MIN;   // JS undefined: never equal
    const int mobHRevrs = rev.atoms[a].numH;
    if ((!endptInChI != !endptRevrs) || mobHInChI != mobHRevrs) {
      if (j >= MAX_DIFF_FIXH) throw std::runtime_error("inchi-fixmobh: RI_ERR_PROGR (MAX_DIFF_FIXH)");
      c.bHasDifference |= (!endptInChI != !endptRevrs) ? 1 : 0;
      c.nNumDiffMobH += (mobHInChI != mobHRevrs && !endptRevrs && !endptInChI) ? 1 : 0;
      c.bHasDifference |= mobHInChI != mobHRevrs ? 1 : 0;
      j += 1;
    }
    c.nNumEndpInChI += endptInChI != 0 ? 1 : 0;
    c.nNumEndpRevrs += endptRevrs != 0 ? 1 : 0;
  }
  c.nChargeMobHInChI = chargeInChI;
  c.nChargeMobHRevrs = rev.charge;
  c.bHasDifference |= c.nChargeMobHInChI != c.nChargeMobHRevrs ? 1 : 0;
  c.len_c2at = j;
  return c;
}

inline norm_detail::Atoms inpAtomsFromRestore(const std::vector<RestoreAtom>& out) {
  using NN = norm_detail::N;
  const size_t n = out.size();
  norm_detail::Atoms atoms;
  atoms.reserve(n);
  for (size_t i = 0; i < n; i += 1) {
    const auto& s = out[i];
    norm_detail::InpAtom& a = atoms.emplace_back();
    a.elname = NN::elementSymbolOf(s.z);
    a.el_number = s.z ? s.z : NN::getPeriodicTableNumber(a.elname);
    if (s.valence < 0 || s.valence > norm_detail::MAXVAL ||
        (size_t)s.valence > s.neighbor.size() || (size_t)s.valence > s.bondType.size()) {
      throw std::runtime_error("inchi-norm: too many bonds");
    }
    a.valence = s.valence;
    for (int j = 0; j < s.valence; j += 1) {
      const int nb = s.neighbor[j];
      if (nb < 0 || (size_t)nb >= n || (size_t)nb == i) {
        throw std::runtime_error("inchi-norm: bad bond");
      }
      a.neighbor[j] = nb;
      a.bond_type[j] = s.bondType[j];
    }
    a.chem_bonds_valence = s.chemBondsValence;
    a.num_H = s.numH;
    a.charge = s.charge;
    a.radical = s.radical;
    a.orig_at_number = (int)i + 1;
  }
  return atoms;
}

inline bool isSingleComponent(const norm_detail::Atoms& at, int n) {
  if (n <= 1) return n == 1;
  auto bfs = [&](auto* seen, auto* stk) -> bool {
    int top = 0, visited = 1;
    seen[0] = 1;
    stk[top++] = 0;
    while (top > 0) {
      const int u = stk[--top];
      const int val = at[u].valence;
      for (int j = 0; j < val; ++j) {
        const int v = at[u].neighbor[j];
        if (!seen[v]) {
          seen[v] = 1;
          ++visited;
          stk[top++] = v;
        }
      }
    }
    return visited == n;
  };
  if (n <= 128) {
    uint8_t seen[128]{};
    int stk[128];
    return bfs(seen, stk);
  }
  std::vector<uint8_t> seen(n, 0);
  std::vector<int> stk(n);
  return bfs(seen.data(), stk.data());
}

}  // namespace fixmobh_detail

// ---------------------------------------------------------------- stereoMarks (inchi-protons.js)
struct StereoMarksFlags { std::vector<int> sbParity, pParity; };

inline StereoMarksFlags stereoMarks(const ParsedComponent& comp) {
  const int n = (int)comp.atoms.size();
  StereoMarksFlags m;
  m.sbParity.assign(n, 0);
  m.pParity.assign(n, 0);
  auto allene = [&](int i) { const auto& s = comp.atoms[i]; return s == "C" || s == "Si" || s == "Ge"; };
  auto fixedH = [&](int i) { return i >= 0 && i < (int)comp.fixedH.size() ? comp.fixedH[i] : INT32_MIN; };
  auto plus = [](int x, int h) -> int64_t {
    return (h == INT32_MIN || h == INT32_MIN + 1) ? (int64_t)INT32_MIN : (int64_t)x + (int64_t)h;
  };   // JS NaN
  bool needGraph = false;
  for (const auto& c : comp.stereoCentres) {
    if (c.atom < 0 || c.atom >= n) throw std::out_of_range("inchi-fixmobh: stereoCentre atom index out of range");
    if (fixedH(c.atom) == 0 && allene(c.atom)) { needGraph = true; break; }
  }
  if (!comp.stereoCentres.empty()) {
    if (!needGraph) {
      for (const auto& c : comp.stereoCentres) {
        if (c.atom < 0 || c.atom >= n) throw std::out_of_range("inchi-fixmobh: stereoCentre atom index out of range");
        m.pParity[c.atom] = 1;
      }
    } else {
      std::vector<int> valence(n, 0);
      std::vector<std::vector<int>> neighbor(n);
      for (const auto& [a, b] : comp.bonds) {
        if (a < 0 || a >= n || b < 0 || b >= n) throw std::out_of_range("inchi-fixmobh: bond atom index out of range");
        valence[a] += 1; valence[b] += 1;
        neighbor[a].push_back(b); neighbor[b].push_back(a);
      }
      for (const auto& c : comp.stereoCentres) {
        const int v = c.atom;
        if (v < 0 || v >= n) throw std::out_of_range("inchi-fixmobh: stereoCentre atom index out of range");
        if (valence[v] == 2 && fixedH(v) == 0 && allene(v)) {
          auto& nb = neighbor[v];
          const int jv = nb[0] < nb[1] ? nb[0] : nb[1];
          const int jn = nb[0] < nb[1] ? nb[1] : nb[0];
          if (plus(valence[jv], fixedH(jv)) == 3 && allene(jv) && plus(valence[jn], fixedH(jn)) == 3 && allene(jn)) {
            m.sbParity[jv] = 1;
            m.sbParity[jn] = 1;
            continue;
          }
        }
        m.pParity[v] = 1;
      }
    }
  }
  for (const auto& sb : comp.stereoBonds) {
    if (sb.a < 0 || sb.a >= n || sb.b < 0 || sb.b >= n) {
      throw std::out_of_range("inchi-fixmobh: stereoBond atom index out of range");
    }
    m.sbParity[sb.a] = 1;
    m.sbParity[sb.b] = 1;
  }
  return m;
}

namespace fixmobh_detail {

// Exact equivalence check: when preprocessStructure(inp) performs zero fixOddThings edits,
// zero salt disconnections, zero metal disconnections, and has 1 connected component,
// inchiReInchify(at2) runs normalizeComponentAtoms with the exact same atoms and flags
// as inchiReInchifyComponent(at2), so ReInchified{rev.removedProtons, rev.flags, tgroups.size()}
// is provably identical.
struct ReInchifyCacheEntry {
  std::vector<RestoreAtom> atoms;
  norm_detail::ReInchified info;
};

inline bool sameRestoreAtoms(const std::vector<RestoreAtom>& a, const std::vector<RestoreAtom>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const auto& x = a[i];
    const auto& y = b[i];
    if (x.z != y.z || x.valence != y.valence || x.chemBondsValence != y.chemBondsValence
        || x.numH != y.numH || x.charge != y.charge || x.radical != y.radical)
      return false;
    for (int j = 0; j < x.valence; ++j) {
      if (x.neighbor[j] != y.neighbor[j] || x.bondType[j] != y.bondType[j]) return false;
    }
  }
  return true;
}

inline FixedComponent fixMobileHRestoredImpl(const ParsedComponent& comp, std::vector<RestoreAtom>& at, Built& built,
                                             const std::vector<int>* sbParityIn,
                                             std::vector<ReInchifyCacheEntry>* cacheOut) {
  using NN = norm_detail::N;
  Network& net = built.net;
  auto& pVA = built.pVA;
  auto& pTCG = built.pTCG;
  const int numAtoms = (int)at.size();
  const int FM = FORBIDDEN_TEMP;
  int byRevrs = 0;
  std::vector<TiGroup> ti;
  ti.reserve(comp.groups.size());
  for (const auto& g : comp.groups) ti.push_back(TiGroup{g.hydrogens + g.minus, g.minus, g.endpoints});
  std::vector<RestoreAtom> at2;
  bool lastReusable = false;
  Cmp2mh pc2i;
  auto makeOne = [&]() {
    at2 = at;
    copyBnsToAtom(built, at2);
    norm_detail::Atoms inp = inpAtomsFromRestore(at2);
    const int n = (int)inp.size();
    for (auto& a : inp) a.component = 1;
    const int odd = NN::fixOddThings(n, inp, 1, 1);
    // Single-pass reuse proof directly on post-fixOddThings `inp` (STD_TAUT_FLAGS & 0x00040000 is truthy,
    // matching bFixBug=1), avoiding a second inpAtomsFrom + fixOddThings + 3-vector markDisconnectedComponents.
    lastReusable = cacheOut && n >= 1 && odd == 0 &&
                   NN::disconnectSaltsCount(inp, n) == 0 &&
                   NN::bMayDisconnectMetals(inp, n) == 0 &&
                   isSingleComponent(inp, n);
    int doneFlags = 0;
    const int iso = NN::bNumHeterAtomHasIsotopicH(inp, n);
    if (iso & 1) doneFlags |= norm_detail::TG_FLAG_FOUND_ISOTOPIC_H_DONE;
    if (iso & 2) doneFlags |= norm_detail::TG_FLAG_FOUND_ISOTOPIC_ATOM_DONE;
    NN::NormRun run = NN::normalizeComponentAtomsMove(std::move(inp), norm_detail::STD_TAUT_FLAGS, doneFlags);
    NormCompView rev = NN::componentView(run);
    rev.removedProtons = run.tgi.tni.nNumRemovedProtons;
    rev.flags = run.tgi.tni.bNormalizationFlags;
    pc2i = fillOutCmp2mh(ti, comp.fixedH, at2, pVA, rev, comp.charge);
    return rev;
  };
  NormCompView rev = makeOne();
  auto done = [&]() {
    if (cacheOut && lastReusable) {
      if (cacheOut->size() >= 32) cacheOut->clear();
      cacheOut->push_back(ReInchifyCacheEntry{
          at2, norm_detail::ReInchified{rev.removedProtons, rev.flags, (int)rev.tgroups.size()}});
    }
    return FixedComponent{std::move(at2), byRevrs};
  };

  auto setMask = [&](const std::vector<int>& list) { for (int e : list) net.edges[e].forbidden |= FM; };
  auto removeMask = [&](const std::vector<int>& list) { for (int e : list) net.edges[e].forbidden &= ~FM; };
  auto someTautRevrs = [&]() { return pc2i.nNumTgInChI == 1 && (pc2i.nNumEndpRevrs < pc2i.nNumEndpInChI || pc2i.nNumTgRevrs > 1); };

  // case 01, first form
  if (someTautRevrs() && pc2i.TgDBNMinus[REVRS_] + pc2i.TgNHMinus[REVRS_] == 0 && pc2i.TgOMinus[INCHI_]
      && !(pTCG[0].restoreFlags & TGRF_MINUS_FIRST)) notPorted("FixMobileHRestoredStructure case 01 (TGRF_MINUS_FIRST)");

  // case 01: restored -N= takes an H, -N< loses its (+)
  if (someTautRevrs() && pc2i.TgDBNMinus[REVRS_] + pc2i.TgNHMinus[REVRS_] == 0 && pc2i.TgOMinus[INCHI_] == 0) {
    std::vector<int> lazySbParity;
    const std::vector<int>& sbParity = sbParityIn ? *sbParityIn : (lazySbParity = stereoMarks(comp).sbParity);
    std::vector<int> sbN, dbN, curEdges;
    int cur = 0;
    for (int iat = 0; iat < numAtoms; iat += 1) {
      const RestoreAtom& a = at2[iat];
      if (!(pVA[iat].cNumValenceElectrons == 5 && pVA[iat].cPeriodicRowNumber == 1 && !a.endpoint && !a.charge && !a.radical)) continue;
      int e;
      if ((int)dbN.size() < MAX_DIFF_MOBH && !a.numH && a.valence == 2 && a.chemBondsValence == 3 && !sbParity[iat]
          && (e = pVA[iat].nCMinusGroupEdge - 1) >= 0 && !net.edges[e].forbidden && net.edges[e].cap && !net.edges[e].flow) {
        dbN.push_back(iat);
      } else if ((int)dbN.size() < MAX_DIFF_MOBH && a.numH == 1 && a.valence == 1 && a.chemBondsValence == 2 && !sbParity[iat]
                 && (e = pVA[iat].nCMinusGroupEdge - 1) >= 0 && !net.edges[e].forbidden && net.edges[e].cap && !net.edges[e].flow) {
        dbN.push_back(iat);
      } else if ((int)sbN.size() < MAX_DIFF_MOBH && !a.numH && a.valence == 3 && a.chemBondsValence == 3
                 && (e = pVA[iat].nCPlusGroupEdge - 1) >= 0 && !net.edges[e].forbidden && net.edges[e].cap && net.edges[e].flow) {
        sbN.push_back(iat);
        if (std::find(curEdges.begin(), curEdges.end(), e) == curEdges.end()) curEdges.push_back(e);
      }
    }
    if (!dbN.empty() && !sbN.empty()) {
      std::vector<int> allChargeEdges;
      for (int i = 0; i < numAtoms; i += 1) {
        int e = pVA[i].nCMinusGroupEdge - 1;
        if (e >= 0 && !net.edges[e].forbidden) allChargeEdges.push_back(e);
        e = pVA[i].nCPlusGroupEdge - 1;
        if (e >= 0 && !net.edges[e].forbidden) {
          allChargeEdges.push_back(e);
          int k;
          if (pVA[i].cNumValenceElectrons == 5 && !pVA[i].cMetal && NO_VERTEX != (k = chargeFlowerUpperEdge(net, e))) {
            if (!net.edges[k].forbidden && net.edges[k].flow) allChargeEdges.push_back(k);
          }
        }
      }
      setMask(allChargeEdges);
      removeMask(curEdges);
      for (size_t i = 0; i < dbN.size() && !cur; i += 1) {
        const int iat = dbN[i];
        const auto& vEdges = net.vertices[iat].edges;
        if (vEdges.empty()) continue;
        const int k1 = vEdges[0];
        int e = NO_VERTEX;
        if (net.edges[k1].flow) e = k1;
        else if (vEdges.size() > 1 && net.edges[vEdges[1]].flow) e = vEdges[1];
        if (e == NO_VERTEX) continue;
        const int ieMinus = pVA[iat].nCMinusGroupEdge - 1;
        BnsEdge& peMinus = net.edges[ieMinus];
        BnsEdge& pe = net.edges[e];
        if (!pe.flow) continue;
        const int v1 = pe.n1;
        const int v2 = pe.n12 ^ v1;
        pe.forbidden |= FM;
        peMinus.forbidden &= ~FM;
        pe.flow -= 1;
        net.vertices[v1].flow -= 1;
        net.vertices[v2].flow -= 1;
        const TestOnce t = runBnsTestOnce(net, pVA, numAtoms);
        if (t.ret == 1 && ((t.last == v1 && t.first == v2) || (t.last == v2 && t.first == v1)) && t.deltaCharge == 2) {
          const int r = runBnsRestoreOnce(net);
          if (r > 0) {
            cur += 1;
            BnsEdge& pm = net.edges[ieMinus];
            const int m1 = pm.n1;
            const int m2 = pm.n12 ^ m1;
            pm.cap -= 1;
            pm.flow -= 1;
            net.vertices[m1].cap -= 1;
            net.vertices[m1].flow -= 1;
            net.vertices[m2].cap -= 1;
            net.vertices[m2].flow -= 1;
            at[iat].numH += 1;
            byRevrs -= 1;
          }
        } else {
          BnsEdge& pe2 = net.edges[e];
          BnsEdge& pm = net.edges[ieMinus];
          pe2.forbidden &= ~FM;
          pm.forbidden |= FM;
          pe2.flow += 1;
          net.vertices[v1].flow += 1;
          net.vertices[v2].flow += 1;
        }
      }
      removeMask(allChargeEdges);
      if (cur) {
        rev = makeOne();
        if (!pc2i.bHasDifference) return done();
      }
    }
  }

  // cases 03 and 04
  if (someTautRevrs() && pc2i.nNumTgMInChI == 0 && pc2i.TgN[INCHI_] && pc2i.TgO[INCHI_]) {
    int cur = 0;
    int bAction = 0;
    for (int itg = 0; itg < built.numTGroups && !cur; itg += 1) {
      const BnsVertex& pTg = net.vertices[pTCG[itg].vertex];
      for (size_t i = 0; i < pTg.edges.size() && !cur; i += 1) {
        const int eTg = pTg.edges[i];
        const BnsEdge& peTg = net.edges[eTg];
        const int vEndp = peTg.n1;
        int eTg2 = -1;
        if (pVA[vEndp].cNumValenceElectrons == 6 && peTg.cap) {
          for (int j1 = 0; j1 < at2[vEndp].valence && eTg2 < 0; j1 += 1) {
            const BnsEdge& peCent1 = net.edges[net.vertices[vEndp].edges[j1]];
            const int vCent = peCent1.n12 ^ vEndp;
            if (at2[vCent].endpoint || !peCent1.cap || peCent1.flow + (peTg.cap == peTg.flow ? 1 : 0) != 1) continue;
            for (int j2 = 0; j2 < at2[vCent].valence; j2 += 1) {
              const BnsEdge& peCent2 = net.edges[net.vertices[vCent].edges[j2]];
              const int vEndp2 = peCent2.n12 ^ vCent;
              int jj;
              if (!peCent2.cap || peCent2.flow + peCent1.flow != 1 || at2[vEndp2].endpoint != itg + 1
                  || pVA[vEndp2].cNumValenceElectrons != 5 || 0 > (jj = pVA[vEndp2].nTautGroupEdge - 1)
                  || net.edges[jj].forbidden || peCent2.flow + (net.edges[jj].cap == net.edges[jj].flow ? 1 : 0) != 1) continue;
              eTg2 = jj;
              break;
            }
          }
        }
        if (eTg2 >= 0) notPorted("FixMobileHRestoredStructure case 03 (-OH-C=N- to O=C-NH-)");
      }
    }
    if (0 == pc2i.TgNH[INCHI_] + pc2i.TgNH2[INCHI_] && pc2i.TgOH[INCHI_] && !cur) {
      notPorted("FixMobileHRestoredStructure case 03 (an attachment moved to N)");
    } else if (pc2i.TgNH[INCHI_] + pc2i.TgNH2[INCHI_] && pc2i.TgO[INCHI_] && !cur) {
      // case 04: an endpoint -NHn becomes -N(-)-
      for (int itg = 0; itg < built.numTGroups && !cur; itg += 1) {
        const BnsVertex& pTg = net.vertices[pTCG[itg].vertex];
        for (size_t i = 0; i < pTg.edges.size() && !cur; i += 1) {
          const BnsEdge& peTg = net.edges[pTg.edges[i]];
          const int vEndp2 = peTg.n1;
          if (pVA[vEndp2].cNumValenceElectrons == 5 && pVA[vEndp2].cPeriodicRowNumber == 1
              && at2[vEndp2].valence == at2[vEndp2].chemBondsValence && peTg.flow && peTg.flow == peTg.cap) {
            cur += 1;
            TCGroup& g = pTCG[itg];
            g.tgNumH -= 1;
            g.tgNumMinus += 1;
            g.restoreFlags = g.restoreFlags | TGRF_MINUS_FIRST;
            g.setMinus = vEndp2 + 1;
            ti[itg].num1 += 1;
            byRevrs += 1;
            bAction |= 8;
          }
        }
      }
    }
    if (cur) {
      rev = makeOne();
      if (rev.tgroups.size() == 1 && rev.tgroups[0].numMinus) {
        // this method did not work: roll back the NH -> N(-) replacement
        TCGroup& g = pTCG[0];
        if (bAction & (8 | 2)) {
          g.tgNumH += 1;
          g.tgNumMinus -= 1;
          g.restoreFlags = g.restoreFlags & ~TGRF_MINUS_FIRST;
          g.setMinus = 0;
          ti[0].num1 -= 1;
          byRevrs -= 1;
        } else {
          throw std::runtime_error("inchi-fixmobh: RI_ERR_PROGR (case 03/04 roll-back)");
        }
        rev = makeOne();
      }
      if (!pc2i.bHasDifference) return done();
    }
  }

  // case 05
  if (someTautRevrs() && pc2i.nNumTgMInChI == 0 && (pc2i.TgN[INCHI_] || pc2i.TgO[INCHI_])
      && NO_VERTEX != plusMinusVertex(built, numAtoms, 1, 1)) notPorted("FixMobileHRestoredStructure case 05");
  if (pc2i.nNumDiffMobH && pc2i.nChargeMobHRevrs > pc2i.nChargeMobHInChI) {
    notPorted("FixMobileHRestoredStructure's (+) removal on fixed-H differences");
  }
  if (pc2i.len_c2at && pc2i.nChargeMobHRevrs > pc2i.nChargeMobHInChI) {
    notPorted("FixMobileHRestoredStructure's charge move on fixed-H differences");
  }
  return done();
}

}  // namespace fixmobh_detail

// ---------------------------------------------------------------- FixMobileHRestoredStructure (inchi-fixmobh.js)
inline FixedComponent fixMobileHRestored(const ParsedComponent& comp, std::vector<RestoreAtom>& at, Built& built,
                                         const std::vector<int>& sbParity) {
  return fixmobh_detail::fixMobileHRestoredImpl(comp, at, built, &sbParity, nullptr);
}

// ---------------------------------------------------------------- the /p layer (inchi-protons.js)
namespace protons_detail {
using namespace norm_detail;

inline InpAtom inpAtomOf(const RestoreAtom& a, int sbParity, int pParity) {
  if (a.valence < 0 || a.valence > MAXVAL ||
      (size_t)a.valence > a.neighbor.size() || (size_t)a.valence > a.bondType.size()) {
    throw std::out_of_range("inchi-fixmobh: RestoreAtom valence out of range");
  }
  InpAtom x;
  x.el_number = a.z;
  x.valence = a.valence;
  for (int j = 0; j < a.valence; j += 1) {
    x.neighbor[j] = a.neighbor[j];
    x.bond_type[j] = a.bondType[j];
  }
  x.chem_bonds_valence = a.chemBondsValence;
  x.num_H = a.numH;
  x.charge = a.charge;
  x.radical = a.radical;
  x.endpoint = a.endpoint;
  x.sb_parity[0] = sbParity;
  x.p_parity = pParity;
  return x;
}

inline int hasChargedNeighbor(const Atoms& at, int iat, int numAtoms) {
  if (iat < 0 || iat >= numAtoms || (size_t)numAtoms > at.size()) {
    throw std::out_of_range("inchi-fixmobh: atom index out of range");
  }
  if (at[iat].valence < 0 || at[iat].valence > MAXVAL) {
    throw std::out_of_range("inchi-fixmobh: atom valence out of range");
  }
  for (int i = 0; i < at[iat].valence; i += 1) {
    const int nb = at[iat].neighbor[i];
    if (nb < 0 || nb >= numAtoms) {
      throw std::out_of_range("inchi-fixmobh: neighbor atom index out of range");
    }
    if (at[nb].charge) return 1;
  }
  return 0;
}

inline int hasChargedNeighbor(const Atoms& at, int iat) {
  return hasChargedNeighbor(at, iat, (int)at.size());
}

}  // namespace protons_detail

// AddRemoveProtonsRestr; numProt is left with what could not be placed; the library's
// `mask && AaTypMask[...]` (a logical, not a bitwise, and) is kept
inline int addRemoveProtonsRestr(norm_detail::Atoms& at, int numAtoms, int& numProt, int nNumProtAddedByRestr,
                                 int bNormalizationFlags, int numTg) {
  if (numAtoms < 0 || (size_t)numAtoms > at.size()) {
    throw std::out_of_range("inchi-fixmobh: numAtoms out of range");
  }
  using namespace norm_detail;
  using protons_detail::hasChargedNeighbor;
  using NN = norm_detail::N;
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].valence < 0 || at[i].valence > MAXVAL) {
      throw std::out_of_range("inchi-fixmobh: atom valence out of range");
    }
    for (int j = 0; j < at[i].valence; j += 1) {
      const int nb = at[i].neighbor[j];
      if (nb < 0 || nb >= numAtoms) {
        throw std::out_of_range("inchi-fixmobh: neighbor atom index out of range");
      }
    }
  }
  std::vector<int> totals(ATTOT_ARRAY_LEN, 0);
  int mask = 0;
  int numSuccess = 0;
  int type;
  NN::markAtType(at, numAtoms, &totals);
  int maxJAa = 0;
  while (AaTypMask[2 * maxJAa]) maxJAa += 1;
  int maxJAr = 0;
  while (ArTypMask[2 * maxJAr]) maxJAr += 1;

  if (numProt < 0 && (int64_t)totals[ATTOT_TOT_CHARGE] - (int64_t)nNumProtAddedByRestr <= 0) {
    for (int i = 0; i < numAtoms && numProt; i += 1) {
      if (at[i].sb_parity[0] || at[i].p_parity || at[i].charge || !at[i].num_H || at[i].radical
          || hasChargedNeighbor(at, i, numAtoms)) continue;
      at[i].charge -= 1; at[i].num_H -= 1;
      type = NN::getAtomChargeType(at, i, nullptr, &mask, 0);
      at[i].charge += 1; at[i].num_H += 1;
      if (type) {
        int ok = 0;
        for (int j = 0; j < maxJAa; j += 1) {
          if ((ok = ((type & AaTypMask[2 * j]) && (mask && AaTypMask[2 * j + 1])) ? 1 : 0)) break;
        }
        if (ok) {
          NN::getAtomChargeType(at, i, &totals, &mask, 1);
          at[i].charge -= 1; at[i].num_H -= 1;
          NN::getAtomChargeType(at, i, &totals, &mask, 0);
          numProt += 1;
          numSuccess += 1;
        }
      }
    }
  }

  if (numProt < 0 && numTg && (int64_t)totals[ATTOT_TOT_CHARGE] - (int64_t)nNumProtAddedByRestr <= 0) {
    for (int i = 0; i < numAtoms; i += 1) {
      if (!at[i].endpoint || at[i].sb_parity[0] || at[i].p_parity || at[i].radical || at[i].charge
          || hasChargedNeighbor(at, i, numAtoms)) continue;
      if (at[i].valence != 1 || at[i].bond_type[0] != BOND_TYPE_DOUBLE || at[i].num_H
          || NN::getEndpointValence(at[i].el_number) != 2) continue;
      const int centp = at[i].neighbor[0];
      if (at[centp].sb_parity[0] || at[centp].p_parity || !NN::isCenterpointElem(at[centp].el_number)) continue;
      for (int k = 0; k < at[centp].valence; k += 1) {
        if (at[centp].bond_type[k] != BOND_TYPE_SINGLE) continue;
        const int endp2 = at[centp].neighbor[k];
        if (at[endp2].endpoint != at[i].endpoint || !at[endp2].num_H || at[endp2].charge
            || at[endp2].sb_parity[0] || at[endp2].p_parity
            || at[endp2].valence != at[endp2].chem_bonds_valence
            || (int64_t)at[endp2].chem_bonds_valence + (int64_t)at[endp2].num_H != 3
            || NN::getEndpointValence(at[endp2].el_number) != 3) continue;
        int i0 = 0;
        while (i0 < at[centp].valence && i != at[centp].neighbor[i0]) i0 += 1;
        int k0 = 0;
        while (k0 < at[endp2].valence && centp != at[endp2].neighbor[k0]) k0 += 1;
        if (i0 == at[centp].valence || k0 == at[endp2].valence) throw std::runtime_error("inchi-protons: RI_ERR_PROGR");
        NN::getAtomChargeType(at, i, &totals, &mask, 1);
        NN::getAtomChargeType(at, endp2, &totals, &mask, 1);
        at[i].bond_type[0] -= 1;
        at[centp].bond_type[i0] -= 1;
        at[i].chem_bonds_valence -= 1;
        at[i].charge -= 1;
        at[endp2].bond_type[k0] += 1;
        at[centp].bond_type[k] += 1;
        at[endp2].chem_bonds_valence += 1;
        at[endp2].num_H -= 1;
        numProt += 1;
        numSuccess += 1;
        NN::getAtomChargeType(at, i, &totals, &mask, 0);
        NN::getAtomChargeType(at, endp2, &totals, &mask, 0);
      }
    }
  }

  if (numProt > 0) {
    for (int i = 0; i < numAtoms && numProt && (int64_t)totals[ATTOT_TOT_CHARGE] - (int64_t)nNumProtAddedByRestr >= 0; i += 1) {
      if (at[i].sb_parity[0] || at[i].p_parity || at[i].num_H || at[i].charge != -1 || at[i].radical
          || hasChargedNeighbor(at, i, numAtoms)) continue;
      at[i].charge += 1; at[i].num_H += 1;
      type = NN::getAtomChargeType(at, i, nullptr, &mask, 0);
      at[i].charge -= 1; at[i].num_H -= 1;
      if (type) {
        int ok = 0;
        for (int j = 0; j < maxJAr; j += 1) {
          if ((ok = ((type & ArTypMask[2 * j]) && (mask && ArTypMask[2 * j + 1])) ? 1 : 0)) break;
        }
        if (ok) {
          NN::getAtomChargeType(at, i, &totals, &mask, 1);
          at[i].charge += 1; at[i].num_H += 1;
          NN::getAtomChargeType(at, i, &totals, &mask, 0);
          numProt -= 1;
          numSuccess += 1;
        }
      }
    }
    for (int i = 0; i < numAtoms && numProt; i += 1) {
      if (at[i].sb_parity[0] || at[i].p_parity || at[i].charge || at[i].radical
          || hasChargedNeighbor(at, i, numAtoms)) continue;
      at[i].num_H += 1; at[i].charge += 1;
      type = NN::getAtomChargeType(at, i, nullptr, &mask, 0);
      const bool ok = (PR_SIMPLE_TYP & type) && (PR_SIMPLE_MSK & mask);
      at[i].num_H -= 1; at[i].charge -= 1;
      if (ok) {
        NN::getAtomChargeType(at, i, &totals, &mask, 1);
        at[i].num_H += 1; at[i].charge += 1;
        NN::getAtomChargeType(at, i, &totals, &mask, 0);
        numProt -= 1;
        numSuccess += 1;
      }
    }
  }

  if (numProt < 0 && (bNormalizationFlags & FLAG_PROTON_AC_HARD_ADDED) && numTg == 1
      && (int64_t)totals[ATTOT_TOT_CHARGE] - (int64_t)nNumProtAddedByRestr <= 0) {
    int acceptors = 0, donors = 0;
    for (int i = 0; i < numAtoms; i += 1) {
      if (!at[i].endpoint || at[i].radical || at[i].sb_parity[0] || at[i].p_parity
          || hasChargedNeighbor(at, i, numAtoms)) continue;
      type = NN::getAtomChargeType(at, i, nullptr, &mask, 0);
      if ((type & AA_HARD_TYP_CO) && (mask & AA_HARD_MSK_CO)) acceptors += 1;
      else if (type == ATT_ATOM_N && mask == ATBIT_NP_H && !at[i].charge
               && at[i].valence == at[i].chem_bonds_valence) donors += 1;
    }
    const int numMax = std::min(acceptors, donors);
    for (int i = 0, done = 0; i < numAtoms && done < numMax && numProt < 0; i += 1) {
      if (!at[i].endpoint || at[i].radical || at[i].sb_parity[0] || at[i].p_parity
          || hasChargedNeighbor(at, i, numAtoms)) continue;
      type = NN::getAtomChargeType(at, i, nullptr, &mask, 0);
      if (type == ATT_ATOM_N && mask == ATBIT_NP_H && !at[i].charge
          && at[i].valence == at[i].chem_bonds_valence) {
        NN::getAtomChargeType(at, i, &totals, &mask, 1);
        at[i].num_H -= 1; at[i].charge -= 1;
        NN::getAtomChargeType(at, i, &totals, &mask, 0);
        numProt += 1;
        done += 1;
        numSuccess += 1;
      }
    }
  }
  return numSuccess;
}

inline int restoreProtonsWithCache(const Parsed& parsed, std::vector<std::vector<RestoreAtom>>& restored,
                                   std::vector<int>& byRevrs,
                                   std::vector<fixmobh_detail::ReInchifyCacheEntry>* cache) {
  const auto& comps = parsed.components;
  if (restored.size() < comps.size() || byRevrs.size() < comps.size()) {
    throw std::invalid_argument("inchi-fixmobh: restored or byRevrs shorter than parsed.components");
  }
  int64_t numProt = parsed.protons;
  std::vector<norm_detail::ReInchified> info;
  info.reserve(comps.size());
  for (size_t k = 0; k < comps.size(); k += 1) {
    bool hit = false;
    norm_detail::ReInchified r;
    if (cache) {
      for (const auto& entry : *cache) {
        if (fixmobh_detail::sameRestoreAtoms(entry.atoms, restored[k])) {
          r = entry.info;
          hit = true;
          break;
        }
      }
    }
    if (!hit) {
      norm_detail::N::NormStructure s = norm_detail::N::normalizeStructureMove(
          fixmobh_detail::inpAtomsFromRestore(restored[k]));
      if (s.comps.size() != 1) {
        throw std::runtime_error("inchi-norm: a restored component that re-InChIfies as several is not ported");
      }
      const auto& t = s.comps[0].tgi;
      r = norm_detail::ReInchified{t.tni.nNumRemovedProtons, t.tni.bNormalizationFlags, t.num_t_groups};
    }
    info.push_back(r);
    numProt -= (int64_t)r.removedProtons;
  }
  if (cache) cache->clear();
  if (!numProt) return 0;
  if (numProt < INT32_MIN || numProt > INT32_MAX) {
    throw std::overflow_error("inchi-fixmobh: proton count overflows int32");
  }
  int box = (int)numProt;
  for (size_t k = 0; k < comps.size() && box; k += 1) {
    auto& out = restored[k];
    const int n = (int)out.size();
    if (!n) continue;
    const bool hasStereo = !comps[k].stereoCentres.empty() || !comps[k].stereoBonds.empty();
    StereoMarksFlags marks;
    if (hasStereo) marks = stereoMarks(comps[k]);
    norm_detail::Atoms at;
    at.reserve(n);
    for (int i = 0; i < n; i += 1) {
      at.push_back(protons_detail::inpAtomOf(out[i],
                                             hasStereo && i < (int)marks.sbParity.size() ? marks.sbParity[i] : 0,
                                             hasStereo && i < (int)marks.pParity.size() ? marks.pParity[i] : 0));
    }
    if (byRevrs[k] == INT32_MIN) {
      throw std::overflow_error("inchi-fixmobh: byRevrs negation overflows int32");
    }
    addRemoveProtonsRestr(at, n, box, -byRevrs[k], info[k].flags, info[k].numTGroups);
    for (int i = 0; i < n; i += 1) {
      auto& a = out[i];
      a.numH = at[i].num_H;
      a.charge = at[i].charge;
      a.chemBondsValence = at[i].chem_bonds_valence;
      for (int j = 0; j < a.valence; j += 1) a.bondType[j] = at[i].bond_type[j];
    }
  }
  if (box > 0 && comps.empty()) return box;
  return 0;
}

// The /p layer on a restored structure (AddProtonAndIsoHBalanceToMobHStruct, AddRemProtonsInRestrStruct,
// MakeProtonComponent), run for every InChI. `restored` changes in place; returns the bare protons to add.
inline int restoreProtons(const Parsed& parsed, std::vector<std::vector<RestoreAtom>>& restored, std::vector<int>& byRevrs) {
  return restoreProtonsWithCache(parsed, restored, byRevrs, nullptr);
}

// The real implementations of restoreParsed's two seams.
inline RestoreHooks nativeRestoreHooks() {
  auto cache = std::make_shared<std::vector<fixmobh_detail::ReInchifyCacheEntry>>();
  RestoreHooks h;
  h.fixMobileHRestored = [cache](const ParsedComponent& comp, std::vector<RestoreAtom>& at, Built& built) {
    return fixmobh_detail::fixMobileHRestoredImpl(comp, at, built, nullptr, cache.get());
  };
  h.restoreProtons = [cache](const Parsed& parsed, std::vector<std::vector<RestoreAtom>>& restored, std::vector<int>& byRevrs) {
    return restoreProtonsWithCache(parsed, restored, byRevrs, cache.get());
  };
  return h;
}

}  // namespace lf::chem::inchi
