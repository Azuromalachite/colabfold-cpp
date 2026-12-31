// The InChI library's canonical numbering without the InChI library: LocalFold's shared/chem/inchi-canon.js, line for
// line - the constitutional passes of GetBaseCanonRanking (ichican2.c, ichimap2.c, ichisort.c: NoH, NoTautH, Base and
// McKay's search as CanonGraph writes it), the stereo half (ichister.c 0D perception, ichicans.c, ichimap1/2/4.c,
// Canon_INChI3's non-isotopic stereo, CopyLinearCTStereoToINChIStereo) and the component order of a standard InChI
// (CompINChITaut2 / CompINChI2, ichimake.c). InChI 1.07.3 as RDKit 2026.03.6 bundles it (IUPAC/InChI Trust, MIT).
// The InChI library and RDKit are oracles of the JavaScript, never dependencies; this file is held to the JavaScript
// byte for byte over the same inputs.
//
// Conventions of the port, so that it reads against the JavaScript: a JS Uint16Array / Int16Array / Int8Array /
// Uint8Array is a std::vector of that element type (a store truncates as the typed array's does), a plain JS array
// of numbers is a std::vector<int>, a JS number is an int, an object is a struct, a comparator callback is a lambda,
// and `throw new Error(m)` is `throw std::runtime_error(m)` with the same words.
// Included by inchi_order.h.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <set>
#include <utility>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "tables.h"

namespace lf::chem::inchi {

// ------------------------------------------------------------------ the interface (canonicalNumbering's comp)

struct CompAtom {
  int z = 0;
  std::vector<int> neighbors;
  int numH = 0, endpoint = 0;
  std::optional<std::vector<int>> bondTypes;     // stereo only
  std::optional<int> chemBondsValence, hTotal, inpEndpoint, origIndex;
  int charge = 0, radical = 0, cPoint = 0;
};
struct CompTGroup {
  int numH = 0, numMinus = 0;
  std::optional<std::vector<int>> endpoints;
};
struct CompRemovedH { int neighbor = 0, origIndex = 0; };
struct Stereo0D {
  char type = 't';              // 't' or 'b'
  int central = 0;
  std::vector<int> neighbor;    // 4
  std::string parity;           // "odd" | "even" | "unknown" | "undefined"
};
struct Comp {
  std::vector<CompAtom> atoms;
  std::vector<CompTGroup> tgroups;
  bool considerTaut = false;
  std::vector<CompRemovedH> removedH;
  std::optional<std::vector<Stereo0D>> stereo0D;
};

struct StereoCentre { int atom = 0, rank = 0; std::string parity; };
struct StereoBond { int a = 0, b = 0, rankA = 0, rankB = 0; std::string parity; };
struct Numbering {
  std::vector<int> rank, symmRank, tgroupRank;
  bool hasStereo = false;       // the stereo fields are present (comp.stereo0D was given)
  std::vector<StereoCentre> stereoCentres;
  std::vector<StereoBond> stereoBonds;
  bool inverted = false, absolute = false;
  std::optional<int> compInv2Abs;   // set only when stereo elements were perceived
};

namespace detail {

using U16 = std::vector<uint16_t>;
using I16 = std::vector<int16_t>;
using I8 = std::vector<int8_t>;
using U8 = std::vector<uint8_t>;
using Ints = std::vector<int>;

inline const std::string& elname(int z) {          // ELEMENT_SYMBOLS[z - 1] ?? "?", as the library's elname ("Cl")
  static const std::vector<std::string> table = [] {
    const auto& s = lf::elementSymbols();
    std::vector<std::string> t(s.size() + 1);
    t[0] = "?";
    for (size_t k = 0; k < s.size(); ++k) {
      std::string sym = s[k];
      for (size_t i = 1; i < sym.size(); ++i) sym[i] = (char)std::tolower((unsigned char)sym[i]);
      t[k + 1] = std::move(sym);
    }
    return t;
  }();
  return (z >= 1 && z < (int)table.size()) ? table[z] : table[0];
}

// ichican2.c / mode.h constants
constexpr int INFINITY_ = 0x7fff;   // INCHI_CANON_INFINITY (JS: INFINITY)
constexpr int EMPTY_CT = 0;
constexpr int EMPTY_H_NUMBER = INFINITY_ - 1;
constexpr int BASE_H_NUMBER = (INFINITY_ - 1) >> 1;
constexpr int NORMALLY_ALLOWED_MAX_SET_SIZE = 2048;
constexpr int MAX_LAYERS = 100;
constexpr int MARK = 0x8000;   // rank_mark_bit
constexpr int MASK = 0x7fff;   // rank_mask_bit
constexpr int MAXVAL = 20;
constexpr int T_NUM_NO_ISOTOPIC = 2;

constexpr int AT_INV_HILL_ORDER = 0;
constexpr int AT_INV_NUM_CONNECTIONS = 1;
constexpr int AT_INV_NUM_TG_ENDPOINTS = 3;
constexpr int AT_INV_BREAK1 = 7;
constexpr int AT_INV_TAUT_ISO = 7;
constexpr int AT_INV_LENGTH = 10;

// extr_ct.h, mode.h, ichister.h, inpdef.h
constexpr int AB_PARITY_NONE = 0;
constexpr int AB_PARITY_ODD = 1;
constexpr int AB_PARITY_EVEN = 2;
constexpr int AB_PARITY_UNKN = 3;
constexpr int AB_PARITY_UNDF = 4;
constexpr int AB_PARITY_IISO = 5;
constexpr int AB_PARITY_CALC = 6;
constexpr int AB_PARITY_0D = 8;
constexpr int AB_INV_PARITY_BITS = AB_PARITY_ODD ^ AB_PARITY_EVEN;
constexpr int BITS_PARITY = 0x07;
constexpr int MASK_CUMULENE_LEN = 0x38;
constexpr int KNOWN_PARITIES_EQL = 0x40;
constexpr int MULT_STEREOBOND = 0x08;
constexpr int MAX_CUMULENE_LEN = 2;
constexpr int MIN_DOT_PROD = 50;
constexpr int MAX_NUM_STEREO_BONDS = 3;
constexpr int MAX_NUM_STEREO_BOND_NEIGH = 3;
constexpr int MIN_NUM_STEREO_BOND_NEIGH = 2;
constexpr int MAX_NUM_STEREO_ATOM_NEIGH = 4;
constexpr int NUM_H_ISOTOPES = 3;
constexpr int MAX_ATOMS = 32766;
constexpr int BOND_SINGLE = 1;
constexpr int BOND_DOUBLE = 2;
constexpr int BOND_TRIPLE = 3;
constexpr int BOND_ALTERN = 4;
constexpr int BOND_TAUTOM = 8;
constexpr int BOND_ALT12NS = 9;
constexpr int BOND_MARK_ALL = 0xf0;
constexpr int STEREO_DBLE_EITHER = 3;
constexpr int FlagSC_0D = 1;
constexpr int FlagSB_0D = 2;
constexpr int PES_BIT_PHOSPHINE_STEREO = 2;
constexpr int PES_BIT_ARSINE_STEREO = 4;
constexpr int CMODE_NO_ALT_SBONDS = 0x000100;
constexpr int MIN_SB_RING_SIZE = 8;

constexpr int CT_ERR_FIRST = -30000;
constexpr int CT_OVERFLOW = CT_ERR_FIRST - 0;
constexpr int CT_OUT_OF_RAM = CT_ERR_FIRST - 2;
constexpr int CT_MAPCOUNT_ERR = CT_ERR_FIRST - 7;
constexpr int CT_TIMEOUT_ERR = CT_ERR_FIRST - 8;
constexpr int CT_ISO_H_ERR = CT_ERR_FIRST - 9;
constexpr int CT_STEREOCOUNT_ERR = CT_ERR_FIRST - 10;
constexpr int CT_STEREOBOND_ERROR = CT_ERR_FIRST - 12;
constexpr int CT_CALC_STEREO_ERR = CT_ERR_FIRST - 15;
constexpr int CT_CANON_ERR = CT_ERR_FIRST - 16;
constexpr int CT_STEREO_CANON_ERR = CT_ERR_FIRST - 17;
constexpr int CT_ERR_MIN = CT_ERR_FIRST - 19;
constexpr int CT_ERR_MAX = CT_ERR_FIRST;
inline bool returnedError(int v) { return CT_ERR_MIN <= v && v <= CT_ERR_MAX; }

inline int PARITY_VAL(int x) { return x & BITS_PARITY; }
inline bool ATOM_PARITY_KNOWN(int x) { return 1 <= x && x <= 4; }
inline bool ATOM_PARITY_WELL_DEF(int x) { return 1 <= x && x <= 2; }
inline bool ATOM_PARITY_NOT_UNKN(int x) { return ATOM_PARITY_KNOWN(x) && x != AB_PARITY_UNKN; }
inline bool PARITY_KNOWN(int x) { return 1 <= PARITY_VAL(x) && PARITY_VAL(x) <= 4; }
inline bool PARITY_WELL_DEF(int x) { return 1 <= PARITY_VAL(x) && PARITY_VAL(x) <= 2; }
inline bool PARITY_CALCULATE(int x) { return AB_PARITY_CALC == PARITY_VAL(x); }
inline int ALL_BUT_PARITY(int x) { return x & ~BITS_PARITY; }
inline int BOND_CHAIN_LEN(int x) { return (x & MASK_CUMULENE_LEN) / MULT_STEREOBOND; }
inline int IS_ALLENE_CHAIN(int x) { return ((x & MASK_CUMULENE_LEN) / MULT_STEREOBOND) % 2; }
inline int MAKE_BITS_CUMULENE_LEN(int x) { return x * MULT_STEREOBOND; }
inline int sChar(int x) { return ((x & 0xff) ^ 0x80) - 0x80; }   // (S_CHAR) cast

// --------------------------------------------------------- the stereo half's records (JS object literals)

// inp_ATOM, the fields the perception reads (inpAtomsFromComp)
struct InpAtom {
  std::string elname;
  int el_number = 0;
  Ints neighbor;
  int valence = 0;
  Ints bond_type, bond_stereo;
  int chem_bonds_valence = 0, num_H = 0;
  std::array<int, 3> num_iso_H{};
  int charge = 0, radical = 0, endpoint = 0, c_point = 0, cFlags = 0, orig_at_number = 0;
  int p_parity = 0;
  std::array<int, 4> p_orig_at_num{};
  std::array<int, 3> sb_parity{}, sb_ord{}, sn_ord{}, sn_orig_at_num{};
  int bUsed0DParity = 0, nRingSystem = 0, nNumAtInRingSystem = 0;
};
struct RemovedH { int neighbor = 0, orig_at_number = 0, iso_atw_diff = 0; };
// the JS array `at` with its `at.removedH` property
struct InpAtoms : std::vector<InpAtom> { std::vector<RemovedH> removedH; };

// sp_ATOM (newSpAtom)
struct SpAtom {
  Ints neighbor;
  int valence = 0, num_H = 0;
  std::array<int, 3> num_iso_H{};
  int endpoint = 0, nRingSystem = 0, el_number = 0, orig_at_number = 0;
  int parity = 0, parity2 = 0, stereo_atom_parity = 0, stereo_atom_parity2 = 0, final_parity = 0, final_parity2 = 0;
  int bHasStereoOrEquToStereo = 0, bHasStereoOrEquToStereo2 = 0, bAmbiguousStereo = 0;
  std::array<int, 3> z_dir{};
  std::array<int, 3> stereo_bond_neighbor{}, stereo_bond_neighbor2{};
  std::array<int, 3> stereo_bond_ord{}, stereo_bond_ord2{};
  std::array<int, 3> stereo_bond_z_prod{}, stereo_bond_z_prod2{};
  std::array<int, 3> stereo_bond_parity{}, stereo_bond_parity2{};
};
using SpAtoms = std::vector<SpAtom>;

struct CarbEntry { int at_num = 0, parity = 0; };                  // AT_STEREO_CARB
struct DbleEntry { int at_num1 = 0, at_num2 = 0, parity = 0; };    // AT_STEREO_DBLE

// CANON_STAT's stereo fields (pCS). The two LinearCT arrays are POINTERS, as in the JS, which swaps them.
struct CanonStat {
  std::vector<CarbEntry>* LinearCTStereoCarb = nullptr;
  std::vector<DbleEntry>* LinearCTStereoDble = nullptr;
  int nLenLinearCTStereoCarb = 0, nLenLinearCTStereoDble = 0;
  int nMaxLenLinearCTStereoCarb = 0, nMaxLenLinearCTStereoDble = 0;
  I8 bRankUsedForStereo, bAtomUsedForStereo;
  U16 nPrevAtomNumber, nSymmRank;
  int bFirstCT = 1, bKeepSymmRank = 0, bStereoIsBetter = 0;
};

// CUR_TREE (ichimap1.c); JS passes null for "no tree", here a null pointer
struct CurTree { U16 tree; bool hasTree = false; int max_len = 0, cur_len = 0, incr_len = 0; };

// the rank stack of map_stereo_bonds4 / map_stereo_atoms4: JS `stk` is an array of Uint16Array, read past its end as
// undefined and grown by assignment. Here an array of pointers, null where JS has undefined; `alloc` is
// `stk[i] = new Uint16Array(n)` and keeps the storage alive for the stack's lifetime.
struct RankStack {
  std::vector<U16*> p;
  std::deque<U16> own;
  U16*& operator[](size_t i) {
    if (i >= p.size()) p.resize(i + 1, nullptr);
    return p[i];
  }
  U16* alloc(size_t i, size_t n) {
    own.emplace_back(n, 0);
    U16* ptr = &own.back();
    (*this)[i] = ptr;
    return ptr;
  }
};

// lvOf(s, o) = {r: s[o], a: s[o + 1]}
struct Lv { U16* r = nullptr; U16* a = nullptr; };
inline Lv lvOf(RankStack& s, int o) { return Lv{s[o], s[o + 1]}; }

// the EQ_NEIGH record (newEN)
struct EN { int num_to = 0; std::array<int, 4> to_at{}; int from_at = 0, rank = 0, canon_rank = 0; };

// NumberOfTies' out-record
struct Ties { int bAddStack = 0, bMapped1 = 0, nNewRank = 0; };
// map_an_atom2's out-record
struct MapOut { int bAddStack = 0, nNewNumMappedRanks = 0; };
// NextSBAtCanonRanks2 / NextSCAtCanonRank2's state
struct SbState { int canon_rank1 = 0, canon_rank2 = 0, canon_rank1_min = 0, canon_rank2_min = 0, bFirstTime = 1; };
// NextStereoParity2Test's in/out record
struct ParityTest { int stereo_bond_parity = 0, sb_parity_calc = 0; };
// a one-number out-parameter ({v: ...} in the JS)
struct IntRef { int v = 0; };
// {nLength: ...}
struct LengthRef { int nLength = 1; };

struct NonStereoWork;

// the arguments map_stereo_bonds4 / map_stereo_atoms4 pass down unchanged (mapCtx); the arrays are borrowed
struct MapCtx {
  SpAtoms* at = nullptr;
  int numAtoms = 0, numAtTg = 0, numMax = 0;
  U16* nCanonRankFrom = nullptr;
  U16* nAtomNumberCanonFrom = nullptr;
  U16* nCanonRankTo = nullptr;
  U16* nSymmRank = nullptr;
  U16* nTempRank = nullptr;
  U16* nSymmStereo = nullptr;
  std::vector<U16>* neighList = nullptr;
  CanonStat* pCS = nullptr;
  CurTree* curTree = nullptr;
  NonStereoWork* nsWork = nullptr;
  int vABParityUnknown = 0;
};

}  // namespace detail
}  // namespace lf::chem::inchi
namespace lf::chem::inchi::detail {

/* ------------------------------------------------------------------ sorts */

// inchi_qsort (ichisort.c) over a[base .. base+num-1]; `comp` gets element values. Not stable.
template <class Arr, class F>
inline void inchiQsort(Arr& a, int base, int num, F comp) {
  if (num < 2) return;
  int lostk[64], histk[64];
  int stkptr = 0;
  int lo = base;
  int hi = base + num - 1;
  auto swap = [&](int x, int y) {
    if (x != y) {
      auto t = a[x];
      a[x] = a[y];
      a[y] = t;
    }
  };
  auto push = [&](int l, int h) {
    lostk[stkptr] = l;
    histk[stkptr] = h;
    stkptr += 1;
  };
  for (;;) {
    // recurse:
    const int size = hi - lo + 1;
    int mid = lo + size / 2;
    if (comp(a[lo], a[mid]) > 0) swap(lo, mid);
    if (comp(a[lo], a[hi]) > 0) swap(lo, hi);
    if (comp(a[mid], a[hi]) > 0) swap(mid, hi);
    int loguy = lo;
    int higuy = hi;
    for (;;) {
      if (mid > loguy) {
        do loguy += 1; while (loguy < mid && comp(a[loguy], a[mid]) <= 0);
      }
      if (mid <= loguy) {
        do loguy += 1; while (loguy <= hi && comp(a[loguy], a[mid]) <= 0);
      }
      do higuy -= 1; while (higuy > mid && comp(a[higuy], a[mid]) > 0);
      if (higuy < loguy) break;
      swap(loguy, higuy);
      if (mid == higuy) mid = loguy;
    }
    higuy += 1;
    if (mid < higuy) {
      do higuy -= 1; while (higuy > mid && comp(a[higuy], a[mid]) == 0);
    }
    if (mid >= higuy) {
      do higuy -= 1; while (higuy > lo && comp(a[higuy], a[mid]) == 0);
    }
    bool recursed = false;
    if (higuy - lo >= hi - loguy) {
      if (lo < higuy) push(lo, higuy);
      if (loguy < hi) {
        lo = loguy;
        recursed = true;
      }
    } else {
      if (loguy < hi) push(loguy, hi);
      if (lo < higuy) {
        hi = higuy;
        recursed = true;
      }
    }
    if (recursed) continue;
    stkptr -= 1;
    if (stkptr >= 0) {
      lo = lostk[stkptr];
      hi = histk[stkptr];
      continue;
    }
    return;
  }
}

// insertions_sort (= tsort, ichicomn.h): swaps while comp(prev, cur) > 0. Stable.
template <class Arr, class F>
inline void insertionsSort(Arr& a, int base, int num, F comp) {
  for (int k = 1, pk = base; k < num; k += 1, pk += 1) {
    int i = pk + 1;
    int j = pk + 1;
    while (j > base) {
      i -= 1;
      if (!(comp(a[i], a[j]) > 0)) break;
      auto t = a[i];
      a[i] = a[j];
      a[j] = t;
      j = i;
    }
  }
}

// insertions_sort_AT_NUMBERS (ichisort.c). Stable.
template <class Arr, class F>
inline void insertionsSortAtNumbers(Arr& a, int base, int num, F comp) {
  for (int k = 1, pk = base; k < num; k += 1, pk += 1) {
    int i = pk;
    int j = pk + 1;
    auto tmp = a[j];
    while (j > base && comp(a[i], tmp) > 0) {
      a[j] = a[i];
      j = i;
      i -= 1;
    }
    a[j] = tmp;
  }
}

// insertions_sort_NeighList_AT_NUMBERS3: a neighbour list (list[0] = count) by rank.
inline void sortNeighListByRank3(U16& list, U16* nRankp) {
  const uint16_t* nRank = nRankp->data();
  uint16_t* lp = list.data();
  const int num = lp[0];
  for (int k = 1; k < num; k += 1) {
    int j = k + 1;
    const uint16_t tmp = lp[j];
    const uint16_t rj = nRank[tmp];
    while (j > 1 && nRank[lp[j - 1]] > rj) {
      lp[j] = lp[j - 1];
      j -= 1;
    }
    lp[j] = tmp;
  }
}

// insertions_sort_NeighList_AT_NUMBERS: the same, by swaps (SortNeighLists2).
inline void sortNeighListByRank(U16& list, U16* nRankp) {
  const uint16_t* nRank = nRankp->data();
  uint16_t* lp = list.data();
  const int num = lp[0];
  for (int k = 1; k < num; k += 1) {
    int j = k + 1;
    const uint16_t tmp = lp[j];
    const uint16_t rj = nRank[tmp];
    while (j > 1 && nRank[lp[j - 1]] > rj) {
      lp[j] = lp[j - 1];
      j -= 1;
    }
    lp[j] = tmp;
  }
}

// insertions_sort_NeighList_AT_NUMBERS2 (ichican2.c): move neighbours ranked below max_rj to the front, sorted.
inline void sortNeighListBelow(U16& list, U16* nRankp, int maxRj) {
  const uint16_t* nRank = nRankp->data();
  uint16_t* lp = list.data();
  const int num = lp[0];
  for (int k = 1; k < num; k += 1) {
    int j = k + 1;
    const uint16_t tmp = lp[j];
    const int rj = MASK & nRank[tmp];
    if (rj < maxRj) {
      while (j > 1 && rj < (MASK & nRank[lp[j - 1]])) {
        lp[j] = lp[j - 1];
        j -= 1;
      }
      lp[j] = tmp;
    }
  }
}

/* ------------------------------------------------------------ comparisons */

// CompareNeighListLex (ichisort.c).
inline int compareNeighListLex(U16& pp1, U16& pp2, U16* nRankp) {
  const uint16_t* nRank = nRankp->data();
  const uint16_t* p1 = pp1.data();
  const uint16_t* p2 = pp2.data();
  const int len1 = p1[0];
  const int len2 = p2[0];
  int len = len1 < len2 ? len1 : len2;
  for (int p = 1; p <= len; p += 1) {
    const int diff = (int)nRank[p1[p]] - (int)nRank[p2[p]];
    if (diff) return diff;
  }
  return len1 - len2;
}

// CompareNeighListLexUpToMaxRank (ichisort.c).
inline int compareNeighListLexUpToMaxRank(U16& pp1, U16& pp2, U16* nRankp, int maxRank) {
  const uint16_t* nRank = nRankp->data();
  const uint16_t* p1 = pp1.data();
  const uint16_t* p2 = pp2.data();
  int len1 = p1[0];
  int len2 = p2[0];
  while (len1 > 0 && nRank[p1[len1]] > maxRank) len1 -= 1;
  while (len2 > 0 && nRank[p2[len2]] > maxRank) len2 -= 1;
  const int len = len1 < len2 ? len1 : len2;
  for (int p = 1; p <= len; p += 1) {
    const int diff = (int)nRank[p1[p]] - (int)nRank[p2[p]];
    if (diff) return diff;
  }
  return len1 - len2;
}

// CompNeighListRanks (ichisort.c).
inline int compNeighListRanks(int a1, int a2, U16* nRank, std::vector<U16>& neighList) {
  const int ret = (*nRank)[a1] - (*nRank)[a2];
  if (ret) return ret;
  return compareNeighListLex(neighList[a1], neighList[a2], nRank);
}

struct Invariant { std::array<uint16_t, AT_INV_LENGTH> val{}; int isoSortKey = 0, isoAuxKey = 0; };
inline Invariant newInvariant() { return Invariant(); }

// CompAtomInvariants2Only (ichisort.c), including its inverted second loop.
inline int compAtomInvariants2Only(std::vector<Invariant>& inv, int a1, int a2) {
  const Invariant& p1 = inv[a1];
  const Invariant& p2 = inv[a2];
  int i;
  for (i = 0; i < AT_INV_BREAK1; i += 1) {
    if (p1.val[i] == p2.val[i]) continue;
    return p1.val[i] - p2.val[i];
  }
  if (p1.isoSortKey != p2.isoSortKey) return p1.isoSortKey > p2.isoSortKey ? 1 : -1;
  for (; i < AT_INV_LENGTH; i += 1) {
    // sic: the library continues on a difference and returns on equality
    if (p1.val[i] != p2.val[i]) continue;
    return p1.val[i] - p2.val[i];
  }
  if (p1.isoAuxKey != p2.isoAuxKey) return p1.isoAuxKey > p2.isoAuxKey ? 1 : -1;
  return 0;
}

/* ------------------------------------------------------------- refinement */

// SetInitialRanks2 (ichican2.c).
inline int setInitialRanks2(int numAtoms, std::vector<Invariant>& inv, U16* nNewRankp, U16* nAtomNumberp) {
  uint16_t* nNewRank = nNewRankp->data();
  uint16_t* nAtomNumber = nAtomNumberp->data();
  for (int i = 0; i < numAtoms; i += 1) nAtomNumber[i] = (uint16_t)i;
  std::sort(nAtomNumber, nAtomNumber + numAtoms, [&](uint16_t a, uint16_t b) {
    const int c = compAtomInvariants2Only(inv, a, b);
    return c ? c < 0 : a < b;
  });
  int nNumDiffRanks = 1;
  if (numAtoms > 0) {
    int nCurrentRank = numAtoms;
    nNewRank[nAtomNumber[numAtoms - 1]] = (uint16_t)nCurrentRank;
    for (int i = numAtoms - 1; i > 0; i -= 1) {
      if (compAtomInvariants2Only(inv, nAtomNumber[i - 1], nAtomNumber[i])) {
        nNumDiffRanks += 1;
        nCurrentRank = i;
      }
      nNewRank[nAtomNumber[i - 1]] = (uint16_t)nCurrentRank;
    }
  }
  return nNumDiffRanks;
}

// SortNeighLists2 (ichimap2.c), FIX_STEREOCOUNT_ERR not defined.
inline void sortNeighLists2(int numAtoms, U16* nRank, std::vector<U16>& neighList, U16* nAtomNumber) {
  const uint16_t* rankPtr = nRank->data();
  const uint16_t* atPtr = nAtomNumber->data();
  int nPrevRank = 0;
  for (int k = 0; k < numAtoms; k += 1) {
    const int i = atPtr[k];
    const int ri = rankPtr[i];
    if (ri != k + 1 || ri == nPrevRank) {
      uint16_t* lp = neighList[i].data();
      const int deg = lp[0];
      if (deg == 2) {
        const uint16_t a = lp[1], b = lp[2];
        if (rankPtr[a] > rankPtr[b]) { lp[1] = b; lp[2] = a; }
      } else if (deg > 2) {
        sortNeighListByRank(neighList[i], nRank);
      }
    }
    nPrevRank = ri;
  }
}

// SortNeighLists3 (ichimap2.c).
inline void sortNeighLists3(int numAtoms, U16* nRank, std::vector<U16>& neighList, U16* nAtomNumber) {
  const uint16_t* rankPtr = nRank->data();
  const uint16_t* atPtr = nAtomNumber->data();
  int nPrevRank = 0;
  for (int k = 0; k < numAtoms; k += 1) {
    const int i = atPtr[k];
    const int ri = rankPtr[i];
    if (ri != k + 1 || ri == nPrevRank) {
      uint16_t* lp = neighList[i].data();
      const int deg = lp[0];
      if (deg == 2) {
        const uint16_t a = lp[1], b = lp[2];
        if (rankPtr[a] > rankPtr[b]) { lp[1] = b; lp[2] = a; }
      } else if (deg > 2) {
        sortNeighListByRank3(neighList[i], nRank);
      }
    }
    nPrevRank = ri;
  }
}

// Exact lexicographical uint64_t key for sorted neighbor lists of length <= 4 with positive 16-bit ranks.
// Absent trailing slots are 0 (< any valid rank >= 1), preserving compareNeighListLex{,UpToMaxRank} order exactly.
inline bool tryPackNeighKey4(const U16& list, const uint16_t* nRank, uint64_t& outKey) noexcept {
  const uint16_t* lp = list.data();
  const int len = lp[0];
  if (len > 4) return false;
  uint64_t k = 0;
  for (int p = 0; p < len; ++p) {
    const uint16_t r = nRank[lp[1 + p]];
    if (r == 0) return false;
    k |= (uint64_t)r << (48 - p * 16);
  }
  outKey = k;
  return true;
}

inline bool tryPackNeighKey4MaxRank(const U16& list, const uint16_t* nRank, int maxRank, uint64_t& outKey) noexcept {
  const uint16_t* lp = list.data();
  int len = lp[0];
  while (len > 0 && nRank[lp[len]] > maxRank) len -= 1;
  if (len > 4) return false;
  uint64_t k = 0;
  for (int p = 0; p < len; ++p) {
    const uint16_t r = nRank[lp[1 + p]];
    if (r == 0) return false;
    k |= (uint64_t)r << (48 - p * 16);
  }
  outKey = k;
  return true;
}

struct NeighKeyItem {
  uint64_t key;
  uint16_t atom;
  uint32_t pos;
};

// Stable sort & rank assignment for a packed degree<=4 tie group in setNewRanksFromNeighLists3/4.
// Uses a WL frontier fast-partition when most atoms share maxKey, keeping interior atoms in-order.
inline void refinePackedNeighGroup(NeighKeyItem* items, int grp, int i, int r2, bool sorted, bool allEqual,
                                   uint64_t maxKey, int nMax, uint16_t* nAtomNumber, uint16_t* nNewRank,
                                   int& nNumDiffRanks, int& nNumNewRanks) {
  if (allEqual) {
    const uint16_t rVal = (uint16_t)r2;
    for (int t = 0; t < grp; ++t) nNewRank[items[t].atom] = rVal;
    nNumDiffRanks += 1;
    return;
  }
  if (!sorted) {
    const int nSmall = grp - nMax;
    if (nSmall > 0 && nSmall * 4 <= grp) {
      NeighKeyItem smallStack[64];
      std::vector<NeighKeyItem> smallHeap;
      NeighKeyItem* small = smallStack;
      if (nSmall > 64) { smallHeap.resize((size_t)nSmall); small = smallHeap.data(); }
      int si = 0, outMax = i + nSmall;
      for (int t = 0; t < grp; ++t) {
        if (items[t].key < maxKey) small[si++] = items[t];
        else nAtomNumber[outMax++] = items[t].atom;
      }
      if (nSmall <= 24) {
        for (int a = 1; a < nSmall; ++a) {
          const NeighKeyItem tmp = small[a];
          int b = a;
          while (b > 0 && small[b - 1].key > tmp.key) { small[b] = small[b - 1]; --b; }
          small[b] = tmp;
        }
      } else {
        std::sort(small, small + nSmall, [](const NeighKeyItem& x, const NeighKeyItem& y) {
          return x.key != y.key ? x.key < y.key : x.pos < y.pos;
        });
      }
      for (int t = 0; t < nSmall; ++t) nAtomNumber[i + t] = small[t].atom;
      const uint16_t maxRankVal = (uint16_t)r2;
      for (int t = nSmall; t < grp; ++t) nNewRank[nAtomNumber[i + t]] = maxRankVal;
      nNumDiffRanks += 1;
      int curR = i + nSmall;
      nNumNewRanks += 1;
      nNumDiffRanks += 1;
      nNewRank[small[nSmall - 1].atom] = (uint16_t)curR;
      for (int t = nSmall - 2; t >= 0; --t) {
        if (small[t].key != small[t + 1].key) {
          curR = i + t + 1;
          nNumDiffRanks += 1;
          nNumNewRanks += 1;
        }
        nNewRank[small[t].atom] = (uint16_t)curR;
      }
      return;
    }
    if (grp <= 24) {
      for (int a = 1; a < grp; ++a) {
        const NeighKeyItem tmp = items[a];
        int b = a;
        while (b > 0 && items[b - 1].key > tmp.key) { items[b] = items[b - 1]; --b; }
        items[b] = tmp;
      }
    } else {
      std::sort(items, items + grp, [](const NeighKeyItem& x, const NeighKeyItem& y) {
        return x.key != y.key ? x.key < y.key : x.pos < y.pos;
      });
    }
    for (int t = 0; t < grp; ++t) nAtomNumber[i + t] = items[t].atom;
  }
  int t = grp - 1;
  nNewRank[items[t].atom] = (uint16_t)r2;
  nNumDiffRanks += 1;
  while (t > 0) {
    if (items[t - 1].key != items[t].key) {
      r2 = i + t;
      nNumDiffRanks += 1;
      nNumNewRanks += 1;
    }
    t -= 1;
    nNewRank[items[t].atom] = (uint16_t)r2;
  }
}

// SetNewRanksFromNeighLists (ichimap2.c), with tsort and CompNeighListRanksOrd as DifferentiateRanks2 calls it.
inline int setNewRanksFromNeighLists(int numAtoms, std::vector<U16>& neighList, U16* nRank, U16* nNewRankp,
                                     U16* nAtomNumberp) {
  const uint16_t* rankPtr = nRank->data();
  uint16_t* nNewRank = nNewRankp->data();
  uint16_t* nAtomNumber = nAtomNumberp->data();
  if (numAtoms > 32) {
    struct FullKeyItem { uint64_t neigh; uint16_t self, atom; };
    FullKeyItem stackBuf[256];
    std::vector<FullKeyItem> heapBuf;
    FullKeyItem* items = stackBuf;
    if (numAtoms > 256) {
      heapBuf.resize((size_t)numAtoms);
      items = heapBuf.data();
    }
    bool packOk = true;
    for (int t = 0; t < numAtoms; ++t) {
      const uint16_t a = nAtomNumber[t];
      uint64_t nk = 0;
      if (!tryPackNeighKey4(neighList[a], rankPtr, nk)) { packOk = false; break; }
      items[t] = {nk, rankPtr[a], a};
    }
    if (packOk) {
      std::sort(items, items + numAtoms, [](const FullKeyItem& x, const FullKeyItem& y) {
        if (x.self != y.self) return x.self < y.self;
        if (x.neigh != y.neigh) return x.neigh < y.neigh;
        return x.atom < y.atom;
      });
      for (int t = 0; t < numAtoms; ++t) nAtomNumber[t] = items[t].atom;
      int nNumDiffRanks = 1;
      int nCurrentRank = numAtoms;
      nNewRank[items[numAtoms - 1].atom] = (uint16_t)nCurrentRank;
      for (int i = numAtoms - 1; i > 0; i -= 1) {
        if (items[i - 1].self != items[i].self || items[i - 1].neigh != items[i].neigh) {
          nNumDiffRanks += 1;
          nCurrentRank = i;
        }
        nNewRank[items[i - 1].atom] = (uint16_t)nCurrentRank;
      }
      return nNumDiffRanks;
    }
  }
  if (numAtoms <= 32) {
    insertionsSort(*nAtomNumberp, 0, numAtoms, [&](int a, int b) {
      const int c = compNeighListRanks(a, b, nRank, neighList);
      return c ? c : a - b;
    });
  } else {
    std::sort(nAtomNumber, nAtomNumber + numAtoms, [&](uint16_t a, uint16_t b) {
      const int c = compNeighListRanks(a, b, nRank, neighList);
      return c ? c < 0 : a < b;
    });
  }
  int nNumDiffRanks = 1;
  if (numAtoms > 0) {
    int nCurrentRank = numAtoms;
    nNewRank[nAtomNumber[numAtoms - 1]] = (uint16_t)nCurrentRank;
    for (int i = numAtoms - 1; i > 0; i -= 1) {
      if (compNeighListRanks(nAtomNumber[i - 1], nAtomNumber[i], nRank, neighList)) {
        nNumDiffRanks += 1;
        nCurrentRank = i;
      }
      nNewRank[nAtomNumber[i - 1]] = (uint16_t)nCurrentRank;
    }
  }
  return nNumDiffRanks;
}

// SetNewRanksFromNeighLists3 (ichimap2.c).
inline int setNewRanksFromNeighLists3(int numAtoms, std::vector<U16>& neighList, U16* nRankp, U16* nNewRankp,
                                      U16* nAtomNumberp) {
  const uint16_t* nRank = nRankp->data();
  uint16_t* nNewRank = nNewRankp->data();
  uint16_t* nAtomNumber = nAtomNumberp->data();
  int nNumDiffRanks = 0;
  int nNumNewRanks = 0;
  if (numAtoms > 0) std::memset(nNewRank, 0, (size_t)numAtoms * sizeof(uint16_t));
  NeighKeyItem stackBuf[512];
  std::vector<NeighKeyItem> heapBuf;
  auto comp = [&](int a, int b) { return compareNeighListLex(neighList[a], neighList[b], nRankp); };
  for (int i = 0, r1 = 1; i < numAtoms; r1 += 1) {
    int j = nAtomNumber[i];
    int r2 = nRank[j];
    if (r1 == r2) {
      nNewRank[j] = (uint16_t)r2;
      nNumDiffRanks += 1;
      i += 1;
      continue;
    }
    r1 = r2;
    const int grp = r2 - i;
    NeighKeyItem* items = stackBuf;
    if (grp > 512) {
      if ((int)heapBuf.size() < grp) heapBuf.resize((size_t)grp);
      items = heapBuf.data();
    }
    bool packOk = true, sorted = true, allEqual = true;
    uint64_t prevKey = 0, maxKey = 0;
    int nMax = 0;
    for (int t = 0; t < grp; ++t) {
      const uint16_t a = nAtomNumber[i + t];
      uint64_t k = 0;
      if (!tryPackNeighKey4(neighList[a], nRank, k)) { packOk = false; break; }
      if (t == 0) {
        maxKey = k;
        nMax = 1;
      } else {
        if (k < prevKey) sorted = false;
        if (k != prevKey) allEqual = false;
        if (k > maxKey) { maxKey = k; nMax = 1; }
        else if (k == maxKey) ++nMax;
      }
      prevKey = k;
      items[t] = {k, a, (uint32_t)t};
    }
    if (packOk) {
      refinePackedNeighGroup(items, grp, i, r2, sorted, allEqual, maxKey, nMax,
                             nAtomNumber, nNewRank, nNumDiffRanks, nNumNewRanks);
      i = r1;
      continue;
    }
    insertionsSortAtNumbers(*nAtomNumberp, i, grp, comp);
    j = r2 - 1;
    nNewRank[nAtomNumber[j]] = (uint16_t)r2;
    nNumDiffRanks += 1;
    while (j > i) {
      if (compareNeighListLex(neighList[nAtomNumber[j - 1]], neighList[nAtomNumber[j]], nRankp)) {
        r2 = j;
        nNumDiffRanks += 1;
        nNumNewRanks += 1;
      }
      j -= 1;
      nNewRank[nAtomNumber[j]] = (uint16_t)r2;
    }
    i = r1;
  }
  return nNumNewRanks ? -nNumDiffRanks : nNumDiffRanks;
}

// SetNewRanksFromNeighLists4 (ichimap2.c): neighbours ranked above maxRank are ignored.
inline int setNewRanksFromNeighLists4(int numAtoms, std::vector<U16>& neighList, U16* nRankp, U16* nNewRankp,
                                      U16* nAtomNumberp, int maxRank) {
  const uint16_t* nRank = nRankp->data();
  uint16_t* nNewRank = nNewRankp->data();
  uint16_t* nAtomNumber = nAtomNumberp->data();
  int nNumDiffRanks = 0;
  int nNumNewRanks = 0;
  if (numAtoms > 0) std::memset(nNewRank, 0, (size_t)numAtoms * sizeof(uint16_t));
  NeighKeyItem stackBuf[512];
  std::vector<NeighKeyItem> heapBuf;
  auto comp = [&](int a, int b) {
    return compareNeighListLexUpToMaxRank(neighList[a], neighList[b], nRankp, maxRank);
  };
  for (int i = 0, r1 = 1; i < numAtoms; r1 += 1) {
    int j = nAtomNumber[i];
    int r2 = nRank[j];
    if (r1 == r2) {
      nNewRank[j] = (uint16_t)r2;
      nNumDiffRanks += 1;
      i += 1;
      continue;
    }
    r1 = r2;
    const int grp = r2 - i;
    NeighKeyItem* items = stackBuf;
    if (grp > 512) {
      if ((int)heapBuf.size() < grp) heapBuf.resize((size_t)grp);
      items = heapBuf.data();
    }
    bool packOk = true, sorted = true, allEqual = true;
    uint64_t prevKey = 0, maxKey = 0;
    int nMax = 0;
    for (int t = 0; t < grp; ++t) {
      const uint16_t a = nAtomNumber[i + t];
      uint64_t k = 0;
      if (!tryPackNeighKey4MaxRank(neighList[a], nRank, maxRank, k)) { packOk = false; break; }
      if (t == 0) {
        maxKey = k;
        nMax = 1;
      } else {
        if (k < prevKey) sorted = false;
        if (k != prevKey) allEqual = false;
        if (k > maxKey) { maxKey = k; nMax = 1; }
        else if (k == maxKey) ++nMax;
      }
      prevKey = k;
      items[t] = {k, a, (uint32_t)t};
    }
    if (packOk) {
      refinePackedNeighGroup(items, grp, i, r2, sorted, allEqual, maxKey, nMax,
                             nAtomNumber, nNewRank, nNumDiffRanks, nNumNewRanks);
      i = r1;
      continue;
    }
    insertionsSortAtNumbers(*nAtomNumberp, i, grp, comp);
    j = r2 - 1;
    nNewRank[nAtomNumber[j]] = (uint16_t)r2;
    nNumDiffRanks += 1;
    while (j > i) {
      if (compareNeighListLexUpToMaxRank(neighList[nAtomNumber[j - 1]], neighList[nAtomNumber[j]], nRankp,
                                         maxRank)) {
        r2 = j;
        nNumDiffRanks += 1;
        nNumNewRanks += 1;
      }
      j -= 1;
      nNewRank[nAtomNumber[j]] = (uint16_t)r2;
    }
    i = r1;
  }
  return nNumNewRanks ? -nNumDiffRanks : nNumDiffRanks;
}

inline bool sameRanks(U16* a, U16* b, int n) {
  return n <= 0 || std::memcmp(a->data(), b->data(), (size_t)n * sizeof(uint16_t)) == 0;
}

// DifferentiateRanks2 (ichimap2.c), bUseAltSort = 0. The library swaps its two rank pointers each round; the loop
// ends when both hold the same ranks, so both arrays are the answer on return.
inline int differentiateRanks2(int numAtoms, std::vector<U16>& neighList, int nNumCurrRanks, U16* currRank,
                               U16* prevRank, U16* nAtomNumber) {
  U16* pnCurr = currRank;
  U16* pnPrev = prevRank;
  const uint16_t* currPtr = pnCurr->data();
  std::sort(nAtomNumber->begin(), nAtomNumber->begin() + numAtoms, [currPtr](uint16_t a, uint16_t b) {
    const uint16_t ra = currPtr[a];
    const uint16_t rb = currPtr[b];
    return ra != rb ? ra < rb : a < b;
  });
  do {
    U16* t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists2(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber);
  } while (!sameRanks(pnPrev, pnCurr, numAtoms));
  return nNumCurrRanks;
}

// DifferentiateRanks3 (ichimap2.c).
inline int differentiateRanks3(int numAtoms, std::vector<U16>& neighList, int nNumCurrRanks, U16* currRank,
                               U16* prevRank, U16* nAtomNumber) {
  U16* pnCurr = currRank;
  U16* pnPrev = prevRank;
  do {
    U16* t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists3(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists3(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber);
  } while (nNumCurrRanks < 0);
  if (pnCurr != currRank) std::copy(pnCurr->begin(), pnCurr->begin() + numAtoms, currRank->begin());
  return nNumCurrRanks;
}

// DifferentiateRanks4 (ichimap2.c): ignore neighbours ranked above maxRank (the t-groups).
inline int differentiateRanks4(int numAtoms, std::vector<U16>& neighList, int nNumCurrRanks, U16* currRank,
                               U16* prevRank, U16* nAtomNumber, int maxRank) {
  U16* pnCurr = currRank;
  U16* pnPrev = prevRank;
  do {
    U16* t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists3(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists4(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber, maxRank);
  } while (nNumCurrRanks < 0);
  if (pnCurr != currRank) std::copy(pnCurr->begin(), pnCurr->begin() + numAtoms, currRank->begin());
  return nNumCurrRanks;
}

struct EquInfo { int nNumDiffRanks = 0; bool bChanged = false; };

// SortedEquInfoToRanks (ichimap2.c).
inline EquInfo sortedEquInfoToRanks(U16* nSymmRankp, U16* nRankp, U16* nAtomNumberp, int numAtoms) {
  U16& nSymmRank = *nSymmRankp;
  U16& nRank = *nRankp;
  U16& nAtomNumber = *nAtomNumberp;
  int nNumChanges = 0;
  int nNumDiffRanks = 1;
  const int iInit = numAtoms - 1;
  if (iInit >= 0) {
    int j = nAtomNumber[iInit];
    int rOld = nSymmRank[j];
    int rNew = numAtoms;
    nRank[j] = numAtoms;
    for (int i = iInit; i > 0; i -= 1) {
      j = nAtomNumber[i - 1];
      if (nSymmRank[j] != rOld) {
        nNumDiffRanks += 1;
        rNew = i;
        nNumChanges += rOld != ((rNew + 1) & 0xffff) ? 1 : 0;
        rOld = nSymmRank[j];
      }
      nRank[j] = rNew;
    }
  }
  return EquInfo{nNumDiffRanks, nNumChanges != 0};
}

// SortedRanksToEquInfo (ichimap2.c).
inline void sortedRanksToEquInfo(U16* nSymmRankp, U16* nRankp, U16* nAtomNumberp, int numAtoms) {
  U16& nSymmRank = *nSymmRankp;
  U16& nRank = *nRankp;
  U16& nAtomNumber = *nAtomNumberp;
  int j = nAtomNumber[0];
  int rOld = nRank[j];
  int rNew = 1;
  nSymmRank[j] = 1;
  for (int i = 1; i < numAtoms; i += 1) {
    j = nAtomNumber[i];
    if (nRank[j] != rOld) {
      rNew = i + 1;
      rOld = nRank[j];
    }
    nSymmRank[j] = rNew;
  }
}

// FixCanonEquivalenceInfo (ichicano.c). Returns bChanged (bit 1: symm ranks, bit 2: current ranks).
inline int fixCanonEquivalenceInfo(int numAtTg, U16* nSymmRank, U16* nCurrRank, U16* nTempRank, U16* nAtomNumber) {
  const uint16_t* symmPtr = nSymmRank->data();
  std::sort(nAtomNumber->begin(), nAtomNumber->begin() + numAtTg, [symmPtr](uint16_t a, uint16_t b) {
    const uint16_t ra = symmPtr[a];
    const uint16_t rb = symmPtr[b];
    return ra != rb ? ra < rb : a < b;
  });
  const bool bChangeSymmRank = sortedEquInfoToRanks(nSymmRank, nTempRank, nAtomNumber, numAtTg).bChanged;
  const bool bChangeCurrRank = !sameRanks(nCurrRank, nTempRank, numAtTg);
  if (bChangeCurrRank) std::copy(nTempRank->begin(), nTempRank->begin() + numAtTg, nCurrRank->begin());
  if (bChangeSymmRank) sortedRanksToEquInfo(nSymmRank, nTempRank, nAtomNumber, numAtTg);
  return (bChangeSymmRank ? 1 : 0) | (bChangeCurrRank ? 2 : 0);
}

/* ------------------------------------------------------- partitions, sets */

// pBCN->pRankStack seen as Partition pi[]: pi[k] = {Rank, AtNumber}. pi[0] borrows the caller's arrays (the JS
// aliases them), the rest are allocated on first use.
struct Partition {
  U16* Rank = nullptr;
  U16* AtNumber = nullptr;
  U16 ownRank, ownAtNumber;
  Partition() = default;
  Partition(U16* r, U16* a) : Rank(r), AtNumber(a) {}
  explicit Partition(int n) : ownRank(n, 0), ownAtNumber(n, 0) {
    Rank = &ownRank;
    AtNumber = &ownAtNumber;
  }
};
struct Pi {
  std::vector<std::unique_ptr<Partition>> v;
  Partition& operator[](int k) { return *v[k]; }
};
inline Partition& partitionAt(Pi& pi, int k, int nMax) {
  if ((int)pi.v.size() <= k) pi.v.resize(k + 1);
  if (!pi.v[k]) pi.v[k] = std::make_unique<Partition>(nMax);
  return *pi.v[k];
}

inline bool partitionIsDiscrete(Partition& p, int n) {
  for (int i = 0, r = 1; i < n; i += 1, r += 1) {
    if (r != (MASK & (*p.Rank)[(*p.AtNumber)[i]])) return false;
  }
  return true;
}

inline void partitionCopy(Partition& to, Partition& from, int n) {
  for (int i = 0; i < n; i += 1) {
    (*to.AtNumber)[i] = (*from.AtNumber)[i];
    (*to.Rank)[i] = (*from.Rank)[i] & MASK;
  }
}

struct Cell { int first = 0, next = 0, prev = 0; };

// PartitionGetFirstCell (ichican2.c): the first non-trivial cell after W[k-2], among the first n positions.
inline int partitionGetFirstCell(Partition& p, std::vector<Cell>& W, int k, int n) {
  Cell& cell = W[k - 1];
  int i = k > 1 ? W[k - 2].first + 1 : 0;
  if (i < n) {
    for (int r = i + 1; i < n && r == (MASK & (*p.Rank)[(*p.AtNumber)[i]]); i += 1, r += 1);
  }
  if (i < n) {
    cell.first = i;
    const int r = MASK & (*p.Rank)[(*p.AtNumber)[i]];
    for (i += 1; i < n && r == (MASK & (*p.Rank)[(*p.AtNumber)[i]]); i += 1);
    cell.next = i;
    return cell.next - cell.first;
  }
  cell.first = INFINITY_;
  cell.next = 0;
  return 0;
}

inline void cellMakeEmpty(std::vector<Cell>& W, int k) {
  W[k - 1].first = INFINITY_;
  W[k - 1].next = 0;
  W[k - 1].prev = -1;
}

// CellGetMinNode (ichican2.c), USE_AUX_RANKING and USE_AUX_RANKING_ALL = 1. Returns atom+1 or INFINITY.
inline int cellGetMinNode(Partition& p, Cell& cell, int v, U16* nAuxRank) {
  U16& Rank = *p.Rank;
  U16& AtNumber = *p.AtNumber;
  if (cell.first > cell.next) return INFINITY_;
  int uMinAtNumb = INFINITY_;
  if (nAuxRank) {
    int i;
    for (i = cell.first; i < cell.next; i += 1) {
      if (!(Rank[AtNumber[i]] & MARK)) break;
    }
    if (i == cell.next) return INFINITY_;
    int uMinAuxRank = INFINITY_;
    int nMinAtNumb = INFINITY_;
    int nInpAtNumb;
    int uInpAuxRank;
    if (v) {
      nInpAtNumb = v - 1;
      uInpAuxRank = (*nAuxRank)[nInpAtNumb];
    } else {
      nInpAtNumb = -1;
      uInpAuxRank = 0;
    }
    for (; i < cell.next; i += 1) {
      const int nCurAtNumb = AtNumber[i];
      if (!(Rank[nCurAtNumb] & MARK)) {
        const int uCurAuxRank = (*nAuxRank)[nCurAtNumb];
        if ((uCurAuxRank == uInpAuxRank && nCurAtNumb > nInpAtNumb) || uCurAuxRank > uInpAuxRank) {
          if (uCurAuxRank == uMinAuxRank && nCurAtNumb < nMinAtNumb) {
            nMinAtNumb = nCurAtNumb;
          } else if (uCurAuxRank < uMinAuxRank) {
            uMinAuxRank = uCurAuxRank;
            nMinAtNumb = nCurAtNumb;
          }
        }
      }
    }
    uMinAtNumb = nMinAtNumb == INFINITY_ ? INFINITY_ : nMinAtNumb;
  } else {
    for (int i = cell.first; i < cell.next; i += 1) {
      const int uCurAtNumb = AtNumber[i];
      if (uCurAtNumb >= v && !(Rank[uCurAtNumb] & MARK) && uCurAtNumb < uMinAtNumb) {
        uMinAtNumb = uCurAtNumb;
      }
    }
  }
  if (uMinAtNumb != INFINITY_) uMinAtNumb += 1;
  return uMinAtNumb;
}

inline int cellGetNumberOfNodes(Partition& p, Cell& cell) {
  int num = 0;
  for (int i = cell.first; i < cell.next; i += 1) {
    if (!(MARK & (*p.Rank)[(*p.AtNumber)[i]])) num += 1;
  }
  return num;
}

// A NodeSet (bit sets 1..L) as lazily allocated byte arrays; set l is sets.bits[l-1].
struct NodeSets {
  int n = 0;
  std::deque<U8> bits;
};
inline NodeSets newNodeSets(int n) {
  NodeSets s;
  s.n = n;
  return s;
}
inline U8& nodeSet(NodeSets& sets, int l) {
  if ((int)sets.bits.size() < l) sets.bits.resize(l);
  U8& b = sets.bits[l - 1];
  if ((int)b.size() < sets.n) b.assign(sets.n, 0);
  return b;
}

// CellIntersectWithSet: mark every vertex of the cell that is not in set l.
inline void cellIntersectWithSet(Partition& p, Cell& cell, NodeSets& sets, int l) {
  if (cell.first >= cell.next) return;
  U8& bits = nodeSet(sets, l);
  for (int i = cell.first; i < cell.next; i += 1) {
    const int j = (*p.AtNumber)[i];
    if (!bits[j]) (*p.Rank)[j] |= MARK;
  }
}

inline void partitionGetMcrAndFixSet(Partition& p, NodeSets& mcrSets, NodeSets& fixSets, int n, int l) {
  U8& mcr = nodeSet(mcrSets, l);
  U8& fix = nodeSet(fixSets, l);
  std::fill(mcr.begin(), mcr.end(), 0);
  std::fill(fix.begin(), fix.end(), 0);
  U16& Rank = *p.Rank;
  U16& AtNumber = *p.AtNumber;
  for (int i = 0, r = 1; i < n; i += 1, r += 1) {
    int j1 = AtNumber[i];
    const int r1 = MASK & Rank[j1];
    if (r == r1) {
      fix[j1] = 1;
      mcr[j1] = 1;
    } else {
      for (r = r1; i + 1 < n && r == (MASK & Rank[AtNumber[i + 1]]); i += 1) {
        const int j2 = AtNumber[i + 1];
        if (j1 > j2) j1 = j2;
      }
      mcr[j1] = 1;
    }
  }
}

inline bool partitionSatisfiesLemma225(Partition& p, int n) {
  int nPartitionSize = 0;
  int nNumNonTrivialCells = 0;
  int num = 0;
  for (int i = 0, r = 1; i < n; i += 1, r += 1) {
    if ((MASK & (*p.Rank)[(*p.AtNumber)[i]]) == r) {
      nPartitionSize += 1;
      if (num) {
        nNumNonTrivialCells += 1;
        num = 0;
      }
    } else {
      num += 1;
    }
  }
  return n <= nPartitionSize + 4 || n == nPartitionSize + nNumNonTrivialCells ||
         n == nPartitionSize + nNumNonTrivialCells + 1;
}

inline void partitionGetTransposition(Partition& from, Partition& to, int n, U16& gamma) {
  for (int i = 0; i < n; i += 1) gamma[(*from.AtNumber)[i]] = (*to.AtNumber)[i];
}

// nGetMcr2 (ichican2.c), with its path compression.
inline int getMcr(U16& eq, int n) {
  int n1 = eq[n];
  if (n == n1) return n;
  int n2;
  while (n1 != (n2 = eq[n1])) n1 = n2;
  const int mcr = n1;
  n1 = n;
  while (mcr != (n2 = eq[n1])) {
    eq[n1] = mcr;
    n1 = n2;
  }
  return mcr;
}

inline int join2Mcrs(U16& eq, int n1, int n2) {
  n1 = getMcr(eq, n1);
  n2 = getMcr(eq, n2);
  if (n1 < n2) {
    eq[n2] = n1;
    return 1;
  }
  if (n2 < n1) {
    eq[n1] = n2;
    return 1;
  }
  return 0;
}

inline int getMcr(U16* eq, int n) { return getMcr(*eq, n); }
inline int join2Mcrs(U16* eq, int n1, int n2) { return join2Mcrs(*eq, n1, n2); }

inline int mcrNode(U16& eq, int v) { return 1 + getMcr(eq, v - 1); }

// UnorderedPartitionJoin: p2 := p2 v p1; returns the number of changes.
inline int unorderedPartitionJoin(U16& p1, U16& p2, int n) {
  int nNumChanges = 0;
  for (int i = 0; i < n; i += 1) {
    const int j = p1[i];
    if (j == i || p2[i] == p2[j]) continue;
    nNumChanges += join2Mcrs(p2, i, j);
  }
  return nNumChanges;
}

inline void transpositionGetMcrAndFixSetAndUnorderedPartition(U16& gamma, NodeSets& mcrSets, NodeSets& fixSets,
                                                               int n, int l, U16& p) {
  U8& mcrBits = nodeSet(mcrSets, l);
  U8& fixBits = nodeSet(fixSets, l);
  std::fill(mcrBits.begin(), mcrBits.end(), 0);
  std::fill(fixBits.begin(), fixBits.end(), 0);
  for (int i = 0; i < n; i += 1) p[i] = INFINITY_;
  for (int i = 0; i < n; i += 1) {
    int next = gamma[i];
    int j = next;
    if (j == i) {
      fixBits[i] = 1;
      mcrBits[i] = 1;
      p[i] = next;
    } else if (!(MARK & next)) {
      gamma[i] |= MARK;
      int mcr = std::min(j, i);
      while (!(MARK & (next = gamma[j]))) {
        gamma[j] |= MARK;
        j = next;
        if (mcr > j) mcr = j;
      }
      mcrBits[mcr] = 1;
      p[mcr] = mcr;
      for (int k = mcr; mcr != (j = MASK & gamma[k]); k = j) p[j] = mcr;
    }
  }
  for (int i = 0; i < n; i += 1) gamma[i] &= MASK;
}

/* ----------------------------------------------------- connection tables */

// the ConTable fields (pCD): NumH and nAuxRank are borrowed, null when absent
struct CanonData {
  I16* NumH = nullptr;
  int maxlenNumH = 0;
  U16* nAuxRank = nullptr;
  int nMaxLenLinearCT = 0, nLenLinearCT = 0, nLenCTAtOnly = 0;
};

struct CTable {
  U16 Ctbl, nextCtblPos, nextAtRank;
  bool hasNumH = false;      // JS: NumH !== null
  I16 NumH;
  int lenNumH = 0, maxlenNumH = 0, lenCt = 0, nLenCTAtOnly = 0, maxlenCt = 0, maxVert = 0, lenPos = 0;
};

// CTableCreate (ichican2.c), the non-isotopic fields.
inline CTable ctCreate(int n, int nTg, CanonData& pCD) {
  const int maxlenCt = pCD.nMaxLenLinearCT + 1;
  const int maxlenNumH = pCD.NumH ? pCD.maxlenNumH + 1 : 0;
  // the library sizes the level arrays n+1; one level per refinement can reach n_tg+1
  CTable ct;
  ct.Ctbl = U16(maxlenCt, 0);
  ct.nextCtblPos = U16(nTg + 2, 0);
  ct.nextAtRank = U16(nTg + 2, 0);
  ct.hasNumH = maxlenNumH != 0;
  if (ct.hasNumH) ct.NumH = I16(maxlenNumH, 0);
  ct.lenNumH = 0;
  ct.maxlenNumH = maxlenNumH;
  ct.lenCt = 0;
  ct.nLenCTAtOnly = pCD.nLenCTAtOnly;
  ct.maxlenCt = maxlenCt;
  ct.maxVert = n;
  ct.lenPos = 0;
  return ct;
}

inline void ctPartClear(CTable& ct, int k) {
  const int start = k > 1 ? ct.nextCtblPos[k - 1] : 0;
  if (ct.lenCt - start > 0) std::fill(ct.Ctbl.begin() + start, ct.Ctbl.begin() + ct.lenCt, 0);
  ct.lenCt = start;
  ct.lenPos = k;
}

// CtPartFill (ichican2.c): the part of the CT that partition p fixes, at level k.
inline void ctPartFill(std::vector<U16>& G, CanonData& pCD, Partition& p, CTable& ct, int k, int n, int nTg,
                       int nMax) {
  const uint16_t* rankPtr = p.Rank->data();
  const uint16_t* atPtr = p.AtNumber->data();
  uint16_t* ctPtr = ct.Ctbl.data();
  k -= 1;
  int startCtbl;
  int startAtOrd;
  if (k) {
    startCtbl = ct.nextCtblPos[k - 1];
    startAtOrd = ct.nextAtRank[k - 1] - 1;
  } else {
    startCtbl = 0;
    startAtOrd = 0;
  }
  if (startAtOrd < 0) return;
  if (!(startAtOrd < nMax)) return;
  int r = MASK & rankPtr[atPtr[startAtOrd]];
  int i;
  int m;
  for (i = startAtOrd; i < nTg && r == (MASK & rankPtr[m = atPtr[i]]); i += 1, r = (r + 1) & 0xffff) {
    ctPtr[startCtbl++] = (uint16_t)r;
    U16& list = G[m];
    sortNeighListBelow(list, p.Rank, r);
    const uint16_t* lp = list.data();
    const int nn = lp[0];
    int rj;
    for (int j = 1; j <= nn && (rj = MASK & rankPtr[lp[j]]) < r; j += 1) ctPtr[startCtbl++] = (uint16_t)rj;
  }
  if (pCD.NumH && ct.hasNumH) {
    int nn = std::min(n, i);
    int j;
    for (j = startAtOrd; j < nn; j += 1) ct.NumH[j] = (*pCD.NumH)[atPtr[j]];
    for (; j < i; j += 1) {
      int dataPos = n + T_NUM_NO_ISOTOPIC * (atPtr[j] - n);
      for (m = 0; m < T_NUM_NO_ISOTOPIC; m += 1) ct.NumH[nn++] = (*pCD.NumH)[dataPos++];
    }
    ct.lenNumH = nn;
  } else {
    ct.lenNumH = 0;
  }
  ct.lenCt = startCtbl;
  ct.nextCtblPos[k] = startCtbl;
  ct.nextAtRank[k] = r;
  ct.lenPos = k + 1;
}

// CtPartINCHI_CANON_INFINITY: terminate the CT after level k-1.
inline void ctPartInfinity(CTable& ct, int k) {
  k -= 1;
  const int startCtbl = k ? ct.nextCtblPos[k - 1] : 0;
  if (!startCtbl || ct.Ctbl[startCtbl - 1] != EMPTY_CT) ct.Ctbl[startCtbl] = EMPTY_CT;
}

struct KLeast { int k = 0, i = 0; };
using KLeasts = std::vector<KLeast>;

// CtPartCompare (ichican2.c) with cmp = NULL and no fixed-H or isotopic layers. Returns 0 or +/-(layer+1)
// (INCHI_CANON_MIN: positive = Ct1 better).
inline int ctPartCompare(CTable& ct1, CTable& ct2, KLeasts* kLeast, int k, int bOnlyCommon, int bSplitTautCompare) {
  int nLayer = 0;
  k -= 1;
  int i = -1;
  int diff = 0;
  int startCt1, startCt2, startAt1, startAt2;
  if (k) {
    startCt1 = ct1.nextCtblPos[k - 1];
    startCt2 = ct2.nextCtblPos[k - 1];
    startAt1 = ct1.nextAtRank[k - 1] - 1;
    startAt2 = ct2.nextAtRank[k - 1] - 1;
  } else {
    startCt1 = startCt2 = 0;
    startAt1 = startAt2 = 0;
  }
  int endCt1 = ct1.nextCtblPos[k];
  int endCt2 = ct2.nextCtblPos[k];
  int endAt1 = ct1.nextAtRank[k] - 1;
  int endAt2 = ct2.nextAtRank[k] - 1;
  const int maxVert = std::min(ct1.maxVert, ct2.maxVert);
  int lenNumH = 0;
  int midCt;
  int midAt;
  int midNumH = 0;
  {
    if ((diff = -(startCt1 - startCt2))) {
      if (bOnlyCommon && startCt1 >= ct1.nLenCTAtOnly && startCt2 >= ct2.nLenCTAtOnly &&
          ct1.Ctbl[startCt1] == EMPTY_CT && ct2.Ctbl[startCt2] == EMPTY_CT) {
        return 0;
      }
      if (bOnlyCommon) {
        startCt1 = std::min(startCt1, startCt2);
        startAt1 = startAt2 = std::min(startAt1, startAt2);
        if (ct1.lenCt == ct2.lenCt) {
          endCt1 = endCt2 = std::max(endCt1, endCt2);
          endAt1 = endAt2 = std::max(endAt1, endAt2);
        }
      } else if (startCt1 > startCt2 && ct1.maxVert > ct2.maxVert && startAt2 == ct2.maxVert) {
        return 0;
      } else {
        goto done;
      }
    }
    lenNumH = ct1.lenNumH;
    if ((diff = -(endCt1 - endCt2))) {
      if (bOnlyCommon) {
        endCt1 = std::min(endCt1, endCt2);
        endAt1 = endAt2 = std::min(endAt1, endAt2);
        lenNumH = std::min(ct1.lenNumH, ct2.lenNumH);
      } else if (endCt1 > endCt2 && ct1.maxlenCt > ct2.maxlenCt) {
        if (endAt2 == ct2.maxVert + 1) {
          endAt2 -= 1;
          lenNumH = endAt1 = endAt2;
          endCt2 -= 1;
          endCt1 = endCt2;
          diff = 0;
        } else if (endAt2 == ct2.maxVert) {
          lenNumH = endAt1 = endAt2;
          endCt1 = endCt2;
          diff = 0;
        } else {
          goto done;
        }
      } else {
        goto done;
      }
    }
    if (bSplitTautCompare) {
      midCt = std::min(ct1.nLenCTAtOnly, ct2.nLenCTAtOnly);
      if (midCt > endCt1) midCt = endCt1;
      midAt = std::min(maxVert, endAt1);
    } else {
      midCt = endCt1;
      midAt = endAt1;
    }
    (void)midAt;
    // layer 0: connection table without t-groups
    for (i = startCt1; i < midCt && ct1.Ctbl[i] == ct2.Ctbl[i]; i += 1);
    if (i < midCt) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      goto done;
    }
    // layer 1: H on non-endpoints
    nLayer += 1;
    if ((diff = -(startAt1 - startAt2))) goto done;
    if ((diff = -(endAt1 - endAt2))) goto done;
    if (ct1.hasNumH && ct2.hasNumH) {
      if (endAt1 < maxVert) midNumH = lenNumH = endAt1;
      else if (bSplitTautCompare) midNumH = maxVert;
      else midNumH = lenNumH;
      for (i = startAt1; i < midNumH && ct1.NumH[i] == ct2.NumH[i]; i += 1);
      if (i < midNumH) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        goto done;
      }
    }
    // layer 2: t-group part of the CT and t-group (H, -)
    nLayer += 1;
    for (i = midCt; i < endCt1 && ct1.Ctbl[i] == ct2.Ctbl[i]; i += 1);
    if (i < endCt1) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      goto done;
    }
    if (ct1.hasNumH && ct2.hasNumH) {
      for (i = midNumH; i < lenNumH && ct1.NumH[i] == ct2.NumH[i]; i += 1);
      if (i < lenNumH) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        i += endCt1 - midCt;
        goto done;
      }
    }
    // layers 3 (fixed H) and 4 (isotopic): absent here
    nLayer += 1;
    nLayer += 1;
  }
done:
  diff = -diff;
  if (diff) {
    diff = diff > 0 ? nLayer + 1 : -(nLayer + 1);
    if (kLeast) {
      if (!(*kLeast)[nLayer].k) {
        (*kLeast)[nLayer].k = diff > 0 ? k + 1 : -(k + 1);
        (*kLeast)[nLayer].i = i;
      }
      if (nLayer) diff = 0;
    }
  }
  return diff;
}

// CtFullCompare (ichican2.c), non-isotopic layers.
inline int ctFullCompare(CTable& ct1, CTable& ct2, int bOnlyCommon, int bSplitTautCompare) {
  int nLayer = 0;
  int diff = 0;
  int i;
  const int k1 = ct1.lenPos - 1;
  const int k2 = ct2.lenPos - 1;
  const int startCt1 = 0;
  const int startAt1 = 0;
  int endCt1 = ct1.nextCtblPos[k1];
  int endCt2 = ct2.nextCtblPos[k2];
  const int endAt1 = ct1.nextAtRank[k1] - 1;
  const int maxVert = std::min(ct1.maxVert, ct2.maxVert);
  int lenNumH1, lenNumH2;
  int midNumH = 0;
  int midCt;
  {
    if (bOnlyCommon) {
      endCt1 = std::min(endCt1, endCt2);
      endCt1 = endCt2 = std::min(endCt1, ct1.lenCt);
      if (ct1.Ctbl[endCt1] == EMPTY_CT || ct2.Ctbl[endCt1] == EMPTY_CT) {
        endCt1 = endCt2 = endCt1 - 1;
      }
      lenNumH1 = lenNumH2 = std::min(ct1.lenNumH, ct2.lenNumH);
    } else {
      if (ct1.Ctbl[endCt1 - 1] == EMPTY_CT) endCt1 -= 1;
      if (ct2.Ctbl[endCt2 - 1] == EMPTY_CT) endCt2 -= 1;
      lenNumH1 = ct1.lenNumH;
      lenNumH2 = ct2.lenNumH;
    }
    if ((diff = -(endCt1 - endCt2))) goto done;
    if (bSplitTautCompare) {
      midCt = std::min(ct1.nLenCTAtOnly, ct2.nLenCTAtOnly);
      if (midCt > endCt1) midCt = endCt1;
    } else {
      midCt = endCt1;
    }
    for (i = startCt1; i < midCt && ct1.Ctbl[i] == ct2.Ctbl[i]; i += 1);
    if (i < midCt) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      goto done;
    }
    nLayer += 1;
    if (ct1.hasNumH && ct2.hasNumH) {
      if ((diff = -(lenNumH1 - lenNumH2))) goto done;
      if (endAt1 < maxVert) midNumH = lenNumH1 = endAt1;
      else if (bSplitTautCompare) midNumH = maxVert;
      else midNumH = lenNumH1;
      for (i = startAt1; i < midNumH && ct1.NumH[i] == ct2.NumH[i]; i += 1);
      if (i < midNumH) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        goto done;
      }
    }
    nLayer += 1;
    for (i = midCt; i < endCt1 && ct1.Ctbl[i] == ct2.Ctbl[i]; i += 1);
    if (i < endCt1) {
      diff = ct1.Ctbl[i] - ct2.Ctbl[i];
      goto done;
    }
    if (ct1.hasNumH && ct2.hasNumH) {
      for (i = midNumH; i < lenNumH1 && ct1.NumH[i] == ct2.NumH[i]; i += 1);
      if (i < lenNumH1) {
        diff = ct1.NumH[i] - ct2.NumH[i];
        goto done;
      }
    }
    nLayer += 1;
    nLayer += 1;
  }
done:
  diff = -diff;
  if (diff) diff = diff > 0 ? nLayer + 1 : -(nLayer + 1);
  return diff;
}

inline KLeasts newKLeast() { return KLeasts(MAX_LAYERS); }

inline void clearKLeast(KLeasts& kl) {
  for (auto& e : kl) {
    e.k = 0;
    e.i = 0;
  }
}

inline int ctFullCompareLayers(KLeasts& kl) {
  for (int iLayer = 0; iLayer < MAX_LAYERS; iLayer += 1) {
    if (kl[iLayer].k) return kl[iLayer].k > 0 ? iLayer + 1 : -(iLayer + 1);
  }
  return 0;
}

struct FirstDiff { int ret = 0, L = 0, I = 0, k = 0; };

// CtCompareLayersGetFirstDiff: returns {ret, L, I, k}.
inline FirstDiff ctCompareLayersGetFirstDiff(KLeasts& kl, int nOneAdditionalLayer) {
  for (int iLayer = 0; iLayer < MAX_LAYERS; iLayer += 1) {
    if (kl[iLayer].k) return FirstDiff{1, iLayer, kl[iLayer].i, kl[iLayer].k};
  }
  if (nOneAdditionalLayer) return FirstDiff{0, nOneAdditionalLayer, -1, 0};
  return FirstDiff{0, INFINITY_, -1, 0};
}

inline int ctPartCompareLayers(KLeasts& kl, int lRhoFixPrev, int nOneAdditionalLayer) {
  const FirstDiff d = ctCompareLayersGetFirstDiff(kl, nOneAdditionalLayer);
  if (d.ret > 0 && d.L <= lRhoFixPrev) return d.k > 0 ? d.L + 1 : -(d.L + 1);
  return 0;
}

inline void updateCompareLayers(KLeasts& kl, int hzz) {
  for (auto& e : kl) {
    if (std::abs(e.k) >= hzz) {
      e.k = 0;
      e.i = 0;
    }
  }
}

// CtPartCopy (ichican2.c): copy level k of ct2 into ct1.
inline void ctPartCopy(CTable& ct1, CTable& ct2, int k) {
  k -= 1;
  int startCt1, startCt2, startAt1, startAt2;
  if (k) {
    startCt1 = ct1.nextCtblPos[k - 1];
    startCt2 = ct2.nextCtblPos[k - 1];
    startAt1 = ct1.nextAtRank[k - 1] - 1;
    startAt2 = ct2.nextAtRank[k - 1] - 1;
  } else {
    startCt1 = startCt2 = 0;
    startAt1 = startAt2 = 0;
  }
  const int endCt2 = ct2.nextCtblPos[k];
  const int endAt2 = ct2.nextAtRank[k] - 1;
  const int len2 = endCt2 - startCt2;
  for (int i = 0; i < len2; i += 1) ct1.Ctbl[startCt1 + i] = ct2.Ctbl[startCt2 + i];
  int len2H = 0;
  if (ct1.hasNumH && ct2.hasNumH) {
    len2H = endAt2 - startAt2;
    if (endAt2 > ct2.maxVert) len2H = ct2.lenNumH - startAt2;
    for (int i = 0; i < len2H; i += 1) ct1.NumH[startAt1 + i] = ct2.NumH[startAt2 + i];
  }
  ct1.lenCt = startCt1 + len2;
  ct1.nextCtblPos[k] = startCt1 + len2;
  ct1.nextAtRank[k] = ct2.nextAtRank[k];
  if (len2H) ct1.lenNumH = startAt1 + len2H;
  ct1.lenPos = k + 1;
}

inline void ctFullCopy(CTable& ct1, CTable& ct2) {
  for (int k = 0; k < ct2.lenPos; k += 1) ctPartCopy(ct1, ct2, k + 1);
}

// GetOneAdditionalLayer (ichican2.c), non-isotopic.
inline int getOneAdditionalLayer(CanonData& pCD, CTable* fix) {
  if (!fix) return 0;
  int nLastLayer = -1;
  int nNumLast = 0;
  if (pCD.NumH && !fix->hasNumH) {
    nLastLayer = 1;
    nNumLast += 1;
  }
  if (pCD.nLenCTAtOnly < pCD.nLenLinearCT && fix->nLenCTAtOnly == fix->lenCt) {
    nLastLayer = 2;
    nNumLast += 1;
  }
  return nNumLast == 1 ? nLastLayer : 0;
}

/* --------------------------------------------------------------- the search */

inline bool qzfixOk(int x) { return x <= 0; }

// PartitionColorVertex: pi[k] := equitable refinement of pi[k-1] with vertex v individualised.
inline int partitionColorVertex(std::vector<U16>& G, Pi& pi, int kPrev, int v, int n, int nTg, int nMax,
                                int bDigraph) {
  Partition& p0 = pi[kPrev];
  Partition& p1 = partitionAt(pi, kPrev + 1, nMax);
  Partition& p2 = partitionAt(pi, kPrev + 2, nMax);
  Partition& p0b = pi[kPrev];   // the vector may have grown
  (void)p0;
  partitionCopy(p1, p0b, nTg);
  U16& Rank = *p1.Rank;
  U16& AtNumber = *p1.AtNumber;
  const int sv = v - 1;
  if (sv >= nTg) throw std::runtime_error("inchi-canon: vertex out of range");
  const int rv = Rank[sv];
  int s = nMax + 1;
  int j;
  for (j = rv - 1; j >= 0 && rv == Rank[s = AtNumber[j]] && s != sv; j -= 1);
  if (s != sv) throw std::runtime_error("inchi-canon: vertex not found in its cell");
  int r = rv - 1;
  int i;
  for (i = j--; j >= 0 && rv == (r = Rank[s = AtNumber[j]]); i = j, j -= 1) AtNumber[i] = s;
  r = i > 0 ? r + 1 : 1;
  AtNumber[i] = sv;
  Rank[sv] = r;
  if (bDigraph) return differentiateRanks4(nTg, G, 1, p1.Rank, p2.Rank, p1.AtNumber, n);
  return differentiateRanks3(nTg, G, 1, p1.Rank, p2.Rank, p1.AtNumber);
}

// CanonGraph (ichican2.c), label for label. pi[0] must be equitable. `fix` is pzb_rho_fix (the previous pass's CT,
// which this pass must reproduce in its shared layers). Returns the best CT; writes nSymmRank, nCanonRank,
// nAtomNumberCanon.
inline CTable canonGraph(int n, int nTg, int nMax, int bDigraph, std::vector<U16>& G, Pi& pi, U16* nSymmRankp,
                         U16* nCanonRankp, U16* nAtomNumberCanonp, CanonData& pCD, CTable* fix) {
  const int nNumLayers = pCD.NumH ? 1 : 0;
  const int dig = bDigraph || nNumLayers;
  const int bSplitTautCompare = bDigraph || nNumLayers;
  const int lab = 1;
  const int Lmax = NORMALLY_ALLOWED_MAX_SET_SIZE;
  const int nOneAdditionalLayer = getOneAdditionalLayer(pCD, fix);
  U16* nAux = pCD.nAuxRank;

  U16 theta(nTg, 0);
  U16 thetaFromGamma(nTg, 0);
  std::vector<Cell> W(nTg);
  U16 v(nTg + 1, 0);
  I8 e(nTg + 1, 0);
  CTable Lambda = ctCreate(n, nTg, pCD);
  CTable zfZeta = ctCreate(n, nTg, pCD);
  CTable pzbRho = ctCreate(n, nTg, pCD);
  NodeSets Omega = newNodeSets(nTg);
  NodeSets Phi = newNodeSets(nTg);
  NodeSets curNodes = newNodeSets(nTg);
  U16 gamma(nTg, 0);
  Partition zeta(nTg);
  Partition rho(nTg);
  KLeasts kLeastRho = newKLeast();
  KLeasts kLeastRhoFix = newKLeast();

  int k = 1;
  int index = 0;
  int l = 0;
  int hzRho = 0, hRho = 0, hZeta = 0, hzZeta = 0, tEqZeta = 0;
  int qzbRho = 0, qzbRhoFix = 0, hzbRhoFix = 1;
  int bRhoIsDiscrete = 1;
  int pzbRhoFixReached = 0;
  int lRhoFixPrev = 0;
  int iRhoFixPrev = -1;
  int r = 0;
  int bZetaEqRho = lab;
  int bZetaIsomorph = 0;
  int tvc = 0, tvh = 0;
  int tLemma = 2;

  for (int q = 0; q < nTg; q += 1) theta[q] = q;

  auto setFirstDiffFix = [&]() {
    const FirstDiff d = ctCompareLayersGetFirstDiff(kLeastRhoFix, nOneAdditionalLayer);
    lRhoFixPrev = d.L;
    iRhoFixPrev = d.I;
  };

  enum Label { L2, L6, L7, L8, L9, L10, L11, L12, L13, L14, L15, L16, L17, EXIT };
  Label label;
  if (partitionIsDiscrete(pi[k - 1], nTg)) {
    partitionCopy(rho, pi[k - 1], nTg);
    ctPartFill(G, pCD, pi[k - 1], pzbRho, 1, n, nTg, nMax);
    ctPartInfinity(pzbRho, 2);
    label = EXIT;
  } else {
    if (!dig && partitionSatisfiesLemma225(pi[0], n)) tLemma = 1;
    ctPartClear(Lambda, 1);
    // L2 (first pass): reach the first leaf and save it in zeta and rho
    while (k) {
      partitionGetFirstCell(pi[k - 1], W, k, n);
      v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], 0, nAux);
      e[k - 1] = 0;
      if (dig || !partitionSatisfiesLemma225(pi[k - 1], n)) tLemma = k + 1;
      partitionColorVertex(G, pi, k - 1, v[k - 1], n, nTg, nMax, bDigraph);
      k += 1;
      ctPartFill(G, pCD, pi[k - 1], Lambda, k - 1, n, nTg, nMax);
      if (fix && qzfixOk(qzbRhoFix)) {
        qzbRhoFix = ctPartCompare(Lambda, *fix, &kLeastRhoFix, k - 1, 1, bSplitTautCompare);
        if (qzfixOk(qzbRhoFix)) hzbRhoFix = k;
      }
      if (lab && qzfixOk(qzbRhoFix)) ctPartCopy(pzbRho, Lambda, k - 1);
      ctPartCopy(zfZeta, Lambda, k - 1);
      if (partitionIsDiscrete(pi[k - 1], n)) break;
    }
    hZeta = tEqZeta = hzZeta = k;
    ctPartInfinity(zfZeta, k);
    partitionCopy(zeta, pi[k - 1], nTg);
    if (fix) {
      if (qzbRhoFix == 0) {
        qzbRhoFix = ctFullCompare(Lambda, *fix, 1, bSplitTautCompare);
        if (qzbRhoFix > 0) hzbRhoFix = 1;
      }
      if (hzbRhoFix > 1) partitionCopy(rho, pi[hzbRhoFix - 1], nTg);
      hzRho = hRho = hzbRhoFix;
      bRhoIsDiscrete = hzbRhoFix == k ? 1 : 0;
      if (bRhoIsDiscrete) {
        ctPartInfinity(pzbRho, k);
        pzbRhoFixReached = !qzbRhoFix ? 1 : 0;
        setFirstDiffFix();
      }
    } else {
      partitionCopy(rho, pi[k - 1], nTg);
      hzRho = hRho = k;
      ctPartInfinity(pzbRho, k);
    }
    qzbRho = 0;
    r = k;
    v[k - 1] = INFINITY_;
    cellMakeEmpty(W, k);
    k -= 1;
    label = L13;
  }

  for (;;) {
    switch (label) {
      case L2: {
        partitionColorVertex(G, pi, k - 1, v[k - 1], n, nTg, nMax, bDigraph);
        k += 1;
        ctPartFill(G, pCD, pi[k - 1], Lambda, k - 1, n, nTg, nMax);
        e[k - 1] = 0;
        v[k - 1] = INFINITY_;
        cellMakeEmpty(W, k);
        if (hzZeta == k - 1 && ctPartCompare(Lambda, zfZeta, nullptr, k - 1, 0, bSplitTautCompare) == 0) {
          hzZeta = k;
        }
        if (fix && !qzbRhoFix) {
          qzbRhoFix = ctPartCompare(Lambda, *fix, &kLeastRhoFix, k - 1, 1, bSplitTautCompare);
          if (!qzbRhoFix && bRhoIsDiscrete) {
            qzbRhoFix = ctPartCompareLayers(kLeastRhoFix, lRhoFixPrev, nOneAdditionalLayer);
            if (qzbRhoFix) {
              const int lDiff = std::abs(qzbRhoFix) - 1;
              // sic: (L_rho_fix_diff == (L_rho_fix_prev && ...)) as the library writes it
              if (lDiff < lRhoFixPrev ||
                  lDiff == ((lRhoFixPrev && kLeastRhoFix[lDiff].i < iRhoFixPrev) ? 1 : 0)) {
                qzbRhoFix = lDiff + 1;
              }
            }
          }
        }
        if (fix && qzfixOk(qzbRhoFix)) hzbRhoFix = k;
        if (lab && qzfixOk(qzbRhoFix)) {
          if (hzRho == k - 1 && !qzbRho && bRhoIsDiscrete) {
            qzbRho = ctPartCompare(Lambda, pzbRho, &kLeastRho, k - 1, 0, bSplitTautCompare);
            if (!qzbRho && bRhoIsDiscrete) {
              qzbRho = ctPartCompareLayers(kLeastRho, lRhoFixPrev, 0);
              if (qzbRho) {
                const int lDiff = std::abs(qzbRho) - 1;
                if (lDiff < lRhoFixPrev || lDiff == ((lRhoFixPrev && kLeastRho[lDiff].i < iRhoFixPrev) ? 1 : 0)) {
                  qzbRho = -(lDiff + 1);
                }
              }
            }
            if (!qzbRho) hzRho = k;
          }
          if (qzbRho > 0 || (!qzbRho && !bRhoIsDiscrete)) {
            if (!nNumLayers) ctPartCopy(pzbRho, Lambda, k - 1);
          }
        }
        // L3:
        if (hzZeta == k || hzRho == k || (lab && qzbRho >= 0 && qzfixOk(qzbRhoFix))) {
          // L4:
          if (partitionIsDiscrete(pi[k - 1], n)) {
            label = L7;
            break;
          }
          partitionGetFirstCell(pi[k - 1], W, k, n);
          v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], 0, nAux);
          if (!(!dig && partitionSatisfiesLemma225(pi[k - 1], n))) tLemma = k + 1;
          e[k - 1] = 0;
          label = L2;
          break;
        }
        label = L6;
        break;
      }
      case L6: {
        const int k2 = k;
        k = std::min(tLemma - 1, std::max(tEqZeta - 1, hzRho));
        if (k2 == tLemma) {
          label = L13;
          break;
        }
        if (dig) {
          label = L13;
          break;
        }
        l = std::min(l + 1, Lmax);
        partitionGetMcrAndFixSet(pi[tLemma - 1], Omega, Phi, nTg, l);
        label = L12;
        break;
      }
      case L7: {
        if (hZeta == 0) throw std::runtime_error("inchi-canon: CT_CANON_ERR");
        if (k != hzZeta) {
          label = L8;
          break;
        }
        if (ctFullCompare(Lambda, zfZeta, 0, bSplitTautCompare) == 0) {
          partitionGetTransposition(zeta, pi[k - 1], nTg, gamma);
          bZetaIsomorph = 1;
          label = L10;
          break;
        }
        if (!nNumLayers) throw std::runtime_error("inchi-canon: CanonGraph -2");
        label = L8;
        break;
      }
      case L8: {
        if (!lab || (qzbRho < 0 && (!fix || qzbRhoFix > 0))) {
          label = L6;
          break;
        }
        if (fix && qzbRhoFix == 0) {
          // CtFullCompareLayers, overridden by CtFullCompare when they disagree (the library's own "debug" path)
          qzbRhoFix = ctFullCompareLayers(kLeastRhoFix);
          const int alt = ctFullCompare(Lambda, *fix, 1, bSplitTautCompare);
          if (qzbRhoFix != alt) qzbRhoFix = alt;
          if (!pzbRhoFixReached) pzbRhoFixReached = !qzbRhoFix ? 1 : 0;
          if (qzbRhoFix > 0) {
            qzbRhoFix = 0;
            label = L6;
            break;
          }
          qzbRhoFix = 0;
        }
        if (qzbRho < 0) {
          label = L6;
          break;
        }
        if (qzbRho > 0 || !bRhoIsDiscrete) {
          label = L9;
          break;
        }
        if (k < r) {
          label = L9;
          break;
        }
        qzbRho = ctFullCompareLayers(kLeastRho);
        {
          const int alt = ctFullCompare(Lambda, pzbRho, 0, bSplitTautCompare);
          if (qzbRho != alt) qzbRho = alt;
        }
        if (qzbRho > 0) {
          label = L9;
          break;
        }
        if (qzbRho < 0) {
          qzbRho = 0;
          label = L6;
          break;
        }
        if (r != k) r = k;
        partitionGetTransposition(pi[k - 1], rho, nTg, gamma);
        bZetaIsomorph = 0;
        label = L10;
        break;
      }
      case L9: {
        partitionCopy(rho, pi[k - 1], nTg);
        if (nNumLayers) ctFullCopy(pzbRho, Lambda);
        bZetaEqRho = 0;
        qzbRho = 0;
        setFirstDiffFix();
        clearKLeast(kLeastRho);
        hRho = hzRho = k;
        ctPartInfinity(pzbRho, k);
        bRhoIsDiscrete = 1;
        label = L6;
        break;
      }
      case L10: {
        (void)bZetaEqRho;
        (void)bZetaIsomorph;
        l = std::min(l + 1, Lmax);
        transpositionGetMcrAndFixSetAndUnorderedPartition(gamma, Omega, Phi, nTg, l, thetaFromGamma);
        if (!unorderedPartitionJoin(thetaFromGamma, theta, nTg)) {
          label = L11;
          break;
        }
        if (tvc == mcrNode(theta, tvc)) {
          label = L11;
          break;
        }
        k = hZeta;
        label = L13;
        break;
      }
      case L11: {
        k = lab ? hRho : hZeta;
        label = L12;
        break;
      }
      case L12: {
        if (e[k - 1] == 1 && v[k - 1] != INFINITY_) cellIntersectWithSet(pi[k - 1], W[k - 1], Omega, l);
        label = L13;
        break;
      }
      case L13: {
        if (k == 0) {
          label = EXIT;
          break;
        }
        if (lab && k < hRho) hRho = k;
        if (k > hZeta) {
          if (v[k - 1] == INFINITY_) {
            k -= 1;
            label = L13;
            break;
          }
          label = L17;
          break;
        }
        if (k == hZeta) {
          label = L14;
          break;
        }
        hZeta = k;
        tvc = tvh = cellGetMinNode(pi[k - 1], W[k - 1], 0, nAux);
        label = L14;
        break;
      }
      case L14: {
        if (mcrNode(theta, v[k - 1]) == mcrNode(theta, tvh)) index += 1;
        v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], v[k - 1], nAux);
        if (v[k - 1] == INFINITY_) {
          label = L16;
          break;
        }
        if (v[k - 1] != mcrNode(theta, v[k - 1])) {
          label = L14;
          break;
        }
        label = L15;
        break;
      }
      case L15: {
        tLemma = std::min(tLemma, k + 1);
        hzZeta = std::min(hzZeta, k);
        if (lab) {
          if (hzRho >= k) qzbRho = 0;
          if (hzRho > k) hzRho = k;
          updateCompareLayers(kLeastRho, hzRho);
        }
        if (fix) {
          if (hzbRhoFix >= k) qzbRhoFix = 0;
          if (hzbRhoFix > k) hzbRhoFix = k;
          updateCompareLayers(kLeastRhoFix, hzbRhoFix);
        }
        label = L2;
        break;
      }
      case L16: {
        if (tEqZeta == k + 1 && index == cellGetNumberOfNodes(pi[k - 1], W[k - 1])) tEqZeta = k;
        index = 0;
        k -= 1;
        label = L13;
        break;
      }
      case L17: {
        if (e[k - 1] == 0 && v[k - 1] != INFINITY_) {
          U8& cur = nodeSet(curNodes, 1);
          std::fill(cur.begin(), cur.end(), 0);
          for (int q = 0; q < k - 1; q += 1) cur[v[q] - 1] = 1;
          for (int q = 1; q <= l; q += 1) {
            U8& phi = nodeSet(Phi, q);
            bool all = true;
            for (int b = 0; b < nTg; b += 1) {
              if (cur[b] && !phi[b]) {
                all = false;
                break;
              }
            }
            if (all) cellIntersectWithSet(pi[k - 1], W[k - 1], Omega, q);
          }
        }
        e[k - 1] = 1;
        v[k - 1] = cellGetMinNode(pi[k - 1], W[k - 1], v[k - 1], nAux);
        if (v[k - 1] != INFINITY_) {
          label = L15;
          break;
        }
        k -= 1;
        label = L13;
        break;
      }
      case EXIT: {
        if (!bRhoIsDiscrete) throw std::runtime_error("inchi-canon: CT_CANON_ERR (rho not discrete)");
        if (fix && ctFullCompare(*fix, pzbRho, 1, bSplitTautCompare)) {
          throw std::runtime_error("inchi-canon: CT_CANON_ERR (fixed CT not reproduced)");
        }
        U16& nSymmRank = *nSymmRankp;
        std::fill(nSymmRank.begin(), nSymmRank.begin() + nTg, 0);
        for (int q = 0; q < nTg; q += 1) {
          const int at = (*rho.AtNumber)[q];
          const int k2 = mcrNode(theta, at + 1) - 1;
          if (!nSymmRank[k2] || nSymmRank[k2] > (*rho.Rank)[at]) nSymmRank[k2] = (*rho.Rank)[at];
        }
        for (int q = 0; q < nTg; q += 1) {
          const int at = (*rho.AtNumber)[q];
          const int k2 = mcrNode(theta, at + 1) - 1;
          nSymmRank[at] = nSymmRank[k2];
        }
        std::copy(rho.Rank->begin(), rho.Rank->begin() + nTg, nCanonRankp->begin());
        std::copy(rho.AtNumber->begin(), rho.AtNumber->begin() + nTg, nAtomNumberCanonp->begin());
        return pzbRho;
      }
    }
  }
}

/* ------------------------------------------------------------ invariants */

// Two-byte element code matching `s.size() > 1 ? s.substr(0, 2) : s + " "` on `elname(z)`.
inline uint16_t elCode(int z) {
  static const std::vector<uint16_t> table = [] {
    const auto& s = lf::elementSymbols();
    std::vector<uint16_t> t(s.size() + 1);
    auto pack = [](const std::string& sym) -> uint16_t {
      const uint8_t c0 = sym.empty() ? (uint8_t)' ' : (uint8_t)sym[0];
      const uint8_t c1 = sym.size() > 1 ? (uint8_t)sym[1] : (uint8_t)' ';
      return (uint16_t)((c0 << 8) | c1);
    };
    t[0] = pack("?");
    for (size_t k = 0; k < s.size(); ++k) t[k + 1] = pack(elname((int)(k + 1)));
    return t;
  }();
  return (z >= 1 && z < (int)table.size()) ? table[z] : table[0];
}

// FillOutAtomInvariant2 for the hydrogen-less skeleton (bTautGroupsOnly = 0, no t-groups).
inline std::vector<Invariant> skeletonInvariants(const Comp& comp, int numAtoms) {
  constexpr uint16_t kCodeC = ((uint16_t)'C' << 8) | (uint16_t)' ';
  constexpr uint16_t kCodeH = ((uint16_t)'H' << 8) | (uint16_t)' ';
  constexpr uint16_t kCodeD = ((uint16_t)'D' << 8) | (uint16_t)' ';
  constexpr uint16_t kCodeT = ((uint16_t)'T' << 8) | (uint16_t)' ';

  uint16_t codesStack[256];
  std::vector<uint16_t> codesHeap;
  const size_t totalAtoms = comp.atoms.size();
  uint16_t* codes = codesStack;
  if (totalAtoms > 256) {
    codesHeap.resize(totalAtoms);
    codes = codesHeap.data();
  }
  int nNumCarbon = 0;
  int nNumH = 0;
  uint16_t others[128];
  int nOthers = 0;
  for (size_t i = 0; i < totalAtoms; ++i) {
    const uint16_t c = elCode(comp.atoms[i].z);
    codes[i] = c;
    if (c == kCodeC) {
      nNumCarbon += 1;
    } else if (c == kCodeH || c == kCodeD || c == kCodeT) {
      nNumH += 1;
    } else {
      bool found = false;
      for (int j = 0; j < nOthers; ++j) {
        if (others[j] == c) { found = true; break; }
      }
      if (!found && nOthers < 128) others[nOthers++] = c;
    }
  }
  // qsort with memcmp of two bytes: big-endian uint16_t order is identical to unsigned two-byte memcmp
  std::sort(others, others + nOthers);
  char flat[264];
  int listLen = 0;
  auto pushCode = [&](uint16_t c) {
    flat[2 * listLen] = (char)(c >> 8);
    flat[2 * listLen + 1] = (char)(c & 0xff);
    listLen += 1;
  };
  if (nNumCarbon) pushCode(kCodeC);
  for (int j = 0; j < nOthers; ++j) pushCode(others[j]);
  if (nNumH) pushCode(kCodeH);
  const int flatLen = 2 * listLen;

  std::vector<Invariant> inv(numAtoms);
  for (int i = 0; i < numAtoms; i += 1) {
    const uint16_t c = codes[i];
    const char b0 = (char)(c >> 8);
    const char b1 = (char)(c & 0xff);
    // strstr over the concatenated two-byte codes: the first match may straddle two codes
    int pos = -1;
    for (int p = 0; p + 1 < flatLen; ++p) {
      if (flat[p] == b0 && flat[p + 1] == b1) { pos = p; break; }
    }
    inv[i].val[AT_INV_HILL_ORDER] = (uint16_t)(pos >= 0 ? (pos / 2) + 1 : listLen);
    inv[i].val[AT_INV_NUM_CONNECTIONS] = (uint16_t)comp.atoms[i].neighbors.size();
  }
  return inv;
}

/* ------------------------------------------------------------- the passes */

// what finishNumbering hands the stereo half (the JS `c`)
struct ConstNumbering {
  int numAtoms = 0, numAtTg = 0;
  const std::vector<CompTGroup>* tgroups = nullptr;
  std::vector<Ints>* tgEndpoints = nullptr;
  std::vector<U16>* neighList = nullptr;
  U16* nCanonRank = nullptr;
  U16* nAtomNumberCanon = nullptr;
  U16* nSymmRank = nullptr;
};

inline void stereoNumbering(const Comp& comp, ConstNumbering& c, Numbering& result);   // the STEREO section

// The constitutional result, then (with comp.stereo0D) the stereo half.
inline Numbering finishNumbering(const Comp& comp, ConstNumbering& c) {
  const int numAtoms = c.numAtoms;
  const int numAtTg = c.numAtTg;
  Numbering result;
  result.rank.assign(c.nCanonRank->begin(), c.nCanonRank->begin() + numAtoms);
  result.symmRank.assign(c.nSymmRank->begin(), c.nSymmRank->begin() + numAtoms);
  for (int g = 0; g < numAtTg - numAtoms; g += 1) result.tgroupRank.push_back((*c.nCanonRank)[numAtoms + g] - numAtoms);
  if (comp.stereo0D) stereoNumbering(comp, c, result);
  return result;
}

}  // namespace lf::chem::inchi::detail

namespace lf::chem::inchi {

// The InChI library's canonical numbering of one connected component (see canonicalNumbering in
// shared/chem/inchi-canon.js for the meaning of every field of `comp` and of the result).
inline Numbering canonicalNumbering(const Comp& comp) {
  using namespace detail;
  if (comp.atoms.size() > (size_t)MAX_ATOMS ||
      comp.tgroups.size() > (size_t)MAX_ATOMS - comp.atoms.size()) {
    throw std::runtime_error("inchi-canon: component exceeds MAX_ATOMS");
  }
  const int numAtoms = (int)comp.atoms.size();
  const std::vector<CompTGroup>& tgroups = comp.tgroups;
  // GetBaseCanonRanking takes the tautomeric (Base) pass when there are t-groups OR when normalisation moved
  // protons (FLAG_NORM_CONSIDER_TAUT)
  const bool bReqTaut = tgroups.size() > 0 || comp.considerTaut;
  const int numAtTg = numAtoms + (int)tgroups.size();
  const int numMax = numAtTg;
  if (numAtoms == 0) return Numbering();

  std::vector<int> seenNeighbor(numAtoms, -1);
  for (int i = 0; i < numAtoms; i += 1) {
    const int g = comp.atoms[i].endpoint;
    if (g < 0 || g > (int)tgroups.size())
      throw std::runtime_error("inchi-canon: atom " + std::to_string(i) + " has endpoint " + std::to_string(g));
    for (int j : comp.atoms[i].neighbors) {
      if (j < 0 || j >= numAtoms || j == i)
        throw std::runtime_error("inchi-canon: atom " + std::to_string(i) + " has invalid neighbor " +
                                 std::to_string(j));
      if (seenNeighbor[j] == i)
        throw std::runtime_error("inchi-canon: atom " + std::to_string(i) + " has duplicate neighbor " +
                                 std::to_string(j));
      seenNeighbor[j] = i;
    }
  }
  for (int i = 0; i < numAtoms; i += 1) {
    for (int j : comp.atoms[i].neighbors) {
      const auto& back = comp.atoms[j].neighbors;
      if (std::find(back.begin(), back.end(), i) == back.end())
        throw std::runtime_error("inchi-canon: asymmetric neighbor edge between " + std::to_string(i) +
                                 " and " + std::to_string(j));
    }
  }
  // nEndpointAtomNumber: each t-group's endpoints by atom index (CountTautomerGroups)
  std::vector<Ints> tgEndpoints(tgroups.size());
  for (int i = 0; i < numAtoms; i += 1) {
    const int g = comp.atoms[i].endpoint;
    if (g) tgEndpoints[g - 1].push_back(i);
  }
  for (size_t g = 0; g < tgroups.size(); ++g) {
    const auto& t = tgroups[g];
    if (t.endpoints) {
      for (int ep : *t.endpoints) {
        if (ep < 0 || ep >= numAtoms)
          throw std::runtime_error("inchi-canon: t-group " + std::to_string(g + 1) +
                                   " has out-of-range endpoint " + std::to_string(ep));
      }
      if (t.endpoints->size() != tgEndpoints[g].size()) {
        throw std::runtime_error("inchi-canon: t-group " + std::to_string(g + 1) + " lists " +
                                 std::to_string(t.endpoints->size()) + " endpoints, atoms say " +
                                 std::to_string(tgEndpoints[g].size()));
      }
    }
  }

  // CreateNeighList: <count><neighbours...>[<t-group vertex>]
  auto makeNeighList = [&](bool withTGroups) {
    std::vector<U16> out;
    out.reserve(numAtoms + (withTGroups ? tgEndpoints.size() : 0));
    for (int i = 0; i < numAtoms; i += 1) {
      const auto& nb = comp.atoms[i].neighbors;
      const int ep = withTGroups ? comp.atoms[i].endpoint : 0;
      U16 list(1 + nb.size() + (ep ? 1 : 0), 0);
      int len = 1;
      for (int j : nb) list[len++] = j;
      if (ep) list[len++] = numAtoms + ep - 1;
      list[0] = len - 1;
      out.push_back(std::move(list));
    }
    if (withTGroups) {
      for (const auto& eps : tgEndpoints) {
        U16 list(1 + eps.size(), 0);
        list[0] = eps.size();
        for (size_t j = 0; j < eps.size(); ++j) list[1 + j] = eps[j];
        out.push_back(std::move(list));
      }
    }
    return out;
  };
  std::vector<U16> neighTaut;
  if (bReqTaut) neighTaut = makeNeighList(true);
  std::vector<U16> neighNon = makeNeighList(false);

  // GetCanonLengths
  int nNumBonds = 0;
  for (const auto& a : comp.atoms) nNumBonds += (int)a.neighbors.size();
  nNumBonds = nNumBonds / 2;
  const int nLenCTAtOnly = nNumBonds + numAtoms;
  int nLenCT = nLenCTAtOnly;
  if (bReqTaut) {
    for (const auto& eps : tgEndpoints) nLenCT += (int)eps.size();
    nLenCT += (int)tgroups.size();
  }
  nLenCT = std::max(1, nLenCT);

  U16 nSymmRankNoH(numMax, 0), nCanonRankNoH(numMax, 0), nAtomNumberCanonNoH(numMax, 0);
  U16 nRank(numMax, 0), nAtomNumber(numMax, 0), nTempRank(numMax, 0), nRankAux(numMax, 0), nAtomNumberAux(numMax, 0);

  // NoH: the hydrogen-less skeleton
  std::vector<Invariant> inv = skeletonInvariants(comp, numAtoms);
  int nNumCurrRanks = setInitialRanks2(numAtoms, inv, &nRank, &nAtomNumber);
  nNumCurrRanks = differentiateRanks2(numAtoms, neighNon, nNumCurrRanks, &nRank, &nTempRank, &nAtomNumber);
  Pi pi;
  pi.v.push_back(std::make_unique<Partition>(&nRank, &nAtomNumber));

  CanonData pCDOther;
  pCDOther.NumH = nullptr;
  pCDOther.maxlenNumH = 0;
  pCDOther.nAuxRank = nullptr;
  pCDOther.nMaxLenLinearCT = nLenCTAtOnly + 1;
  pCDOther.nLenLinearCT = nLenCTAtOnly;
  pCDOther.nLenCTAtOnly = nLenCTAtOnly;
  CTable ctNoH = canonGraph(numAtoms, numAtoms, numMax, 0, neighNon, pi, &nSymmRankNoH, &nCanonRankNoH,
                            &nAtomNumberCanonNoH, pCDOther, nullptr);
  const int bChanged = fixCanonEquivalenceInfo(numAtoms, &nSymmRankNoH, &nRank, &nTempRank, &nAtomNumber);
  if (bChanged & 3) {
    ctNoH = canonGraph(numAtoms, numAtoms, numMax, 0, neighNon, pi, &nSymmRankNoH, &nCanonRankNoH,
                       &nAtomNumberCanonNoH, pCDOther, nullptr);
  }

  // NoTautH: plus the H on atoms that are not endpoints
  U16 nSymmRankNoTautH(numMax, 0), nCanonRankNoTautH(numMax, 0), nAtomNumberCanonNoTautH(numMax, 0);
  I16 numHNoTautH(numAtoms + 1, 0);
  for (int i = 0; i < numAtoms; i += 1) {
    const auto& a = comp.atoms[i];
    numHNoTautH[i] = !a.endpoint && a.numH ? a.numH + BASE_H_NUMBER : EMPTY_H_NUMBER;
  }
  pCDOther.NumH = &numHNoTautH;
  pCDOther.maxlenNumH = numAtoms + 1;
  pCDOther.nAuxRank = nullptr;
  std::fill(nTempRank.begin(), nTempRank.end(), 0);
  for (int i = 0; i < numAtoms; i += 1) {
    if (nTempRank[nSymmRankNoH[i] - 1] < i) nTempRank[nSymmRankNoH[i] - 1] = i;
  }
  bool needNoTautH = false;
  for (int i = 0; i < numAtoms; i += 1) {
    if (numHNoTautH[i] != numHNoTautH[nTempRank[nSymmRankNoH[i] - 1]]) {
      needNoTautH = true;
      break;
    }
  }
  CTable ctNoTautH;
  if (needNoTautH) {
    std::vector<Invariant> aux(numMax);
    for (int i = 0; i < numAtoms; i += 1) {
      aux[i].val[0] = nSymmRankNoH[i];
      aux[i].val[1] = numHNoTautH[i] & 0xffff;
    }
    nNumCurrRanks = setInitialRanks2(numAtoms, aux, &nRankAux, &nAtomNumberAux);
    differentiateRanks2(numAtoms, neighNon, nNumCurrRanks, &nRankAux, &nTempRank, &nAtomNumberAux);
    pCDOther.nAuxRank = &nRankAux;
    ctNoTautH = canonGraph(numAtoms, numAtoms, numMax, 1, neighNon, pi, &nSymmRankNoTautH, &nCanonRankNoTautH,
                           &nAtomNumberCanonNoTautH, pCDOther, &ctNoH);
  } else {
    ctNoTautH = ctCreate(numAtoms, numAtoms, pCDOther);
    ctFullCopy(ctNoTautH, ctNoH);
    for (int i = 0; i < numAtoms; i += 1) ctNoTautH.NumH[nCanonRankNoH[i] - 1] = numHNoTautH[i];
    ctNoTautH.lenNumH = numAtoms;
    std::copy(nSymmRankNoH.begin(), nSymmRankNoH.begin() + numAtoms, nSymmRankNoTautH.begin());
    std::copy(nCanonRankNoH.begin(), nCanonRankNoH.begin() + numAtoms, nCanonRankNoTautH.begin());
    std::copy(nAtomNumberCanonNoH.begin(), nAtomNumberCanonNoH.begin() + numAtoms, nAtomNumberCanonNoTautH.begin());
  }

  if (!bReqTaut) {
    ConstNumbering c;
    c.numAtoms = numAtoms;
    c.numAtTg = numAtoms;
    c.tgroups = &tgroups;
    c.tgEndpoints = &tgEndpoints;
    c.neighList = &neighNon;
    c.nCanonRank = &nCanonRankNoTautH;
    c.nAtomNumberCanon = &nAtomNumberCanonNoTautH;
    c.nSymmRank = &nSymmRankNoTautH;
    return finishNumbering(comp, c);
  }

  // Base: the t-groups as vertices after every atom, their (H, -) as a layer
  U16 nSymmRankBase(numMax, 0), nCanonRankBase(numMax, 0), nAtomNumberCanonBase(numMax, 0);
  const int maxlenNumH = numAtoms + T_NUM_NO_ISOTOPIC * (numAtTg - numAtoms) + 1;
  I16 numH(maxlenNumH, 0);
  for (int i = 0; i < numAtoms; i += 1) {
    const auto& a = comp.atoms[i];
    numH[i] = !a.endpoint && a.numH ? a.numH + BASE_H_NUMBER : EMPTY_H_NUMBER;
  }
  int kk = numAtoms;
  for (const auto& t : tgroups) {
    const int nums[2] = {t.numH, t.numMinus};
    for (int j = 0; j < T_NUM_NO_ISOTOPIC; j += 1) numH[kk++] = nums[j] ? nums[j] + BASE_H_NUMBER : EMPTY_H_NUMBER;
  }
  CanonData pCDBase;
  pCDBase.NumH = &numH;
  pCDBase.maxlenNumH = maxlenNumH;
  pCDBase.nAuxRank = nullptr;
  pCDBase.nMaxLenLinearCT = nLenCT + 1;
  pCDBase.nLenLinearCT = nLenCT;
  pCDBase.nLenCTAtOnly = nLenCTAtOnly;
  // FillOutAtomInvariant2(bTautGroupsOnly = 1): zero for atoms, then the NoH ranks
  std::vector<Invariant> tinv(numMax);
  for (size_t g = 0; g < tgroups.size(); ++g) {
    const auto& t = tgroups[g];
    Invariant& x = tinv[numAtoms + g];
    x.val[AT_INV_HILL_ORDER] = numAtTg;
    x.val[AT_INV_NUM_CONNECTIONS] = MAXVAL + 1;
    x.val[AT_INV_NUM_TG_ENDPOINTS] = tgEndpoints[g].size();
    // sic: both counts go to AT_INV_TAUT_ISO + j, not AT_INV_TG_NUMBERS + j
    x.val[AT_INV_TAUT_ISO + 0] = t.numH;
    x.val[AT_INV_TAUT_ISO + 1] = t.numMinus;
  }
  for (int i = 0; i < numAtoms; i += 1) tinv[i].val[0] = (*pi[0].Rank)[i];
  nNumCurrRanks = setInitialRanks2(numAtTg, tinv, &nRank, &nAtomNumber);
  differentiateRanks4(numAtTg, neighTaut, nNumCurrRanks, &nRank, &nTempRank, &nAtomNumber, numAtoms);
  std::vector<Invariant> aux(numMax);
  for (int i = 0; i < numAtoms; i += 1) {
    aux[i].val[0] = nSymmRankNoTautH[i];
    aux[i].val[1] = numH[i] & 0xffff;
  }
  for (int j = numAtoms; j < numAtTg; j += 1) aux[j].val[0] = nRank[j];
  nNumCurrRanks = setInitialRanks2(numAtTg, aux, &nRankAux, &nAtomNumberAux);
  differentiateRanks4(numAtTg, neighTaut, nNumCurrRanks, &nRankAux, &nTempRank, &nAtomNumberAux, numAtoms);
  pCDBase.nAuxRank = &nRankAux;
  canonGraph(numAtoms, numAtTg, numMax, 1, neighTaut, pi, &nSymmRankBase, &nCanonRankBase, &nAtomNumberCanonBase,
             pCDBase, &ctNoTautH);

  ConstNumbering c;
  c.numAtoms = numAtoms;
  c.numAtTg = numAtTg;
  c.tgroups = &tgroups;
  c.tgEndpoints = &tgEndpoints;
  c.neighList = &neighTaut;
  c.nCanonRank = &nCanonRankBase;
  c.nAtomNumberCanon = &nAtomNumberCanonBase;
  c.nSymmRank = &nSymmRankBase;
  return detail::finishNumbering(comp, c);
}

}  // namespace lf::chem::inchi
namespace lf::chem::inchi::detail {

// ------------------------------------------------------------------ inchi-canon.js 1983-2908 (ichicans.c)

/** insertions_sort (ichisort.c) returning the number of transpositions; a[] holds the keys. */
template <class Arr, class F>
inline int insertionsSortCount(Arr& a, int base, int num, F comp) {
  int numTrans = 0;
  for (int k = 1, pk = base; k < num; k += 1, pk += 1) {
    int i = pk + 1;
    int j = pk + 1;
    while (j > base) {
      i -= 1;
      if (!(comp(a[i], a[j]) > 0)) break;
      auto t = a[i];
      a[i] = a[j];
      a[j] = t;
      numTrans += 1;
      j = i;
    }
  }
  return numTrans;
}
inline constexpr auto compAtRank = [](int a, int b) { return a - b; };   // comp_AT_RANK / comp_AT_NUMB
/** insertions_sort with CompNeighborsAT_NUMBER (CT_NEIGH_INCREASE): sort neighbour ordinals by the neighbours' ranks. */
inline int sortNeighOrdinals(Ints& ordinals, int num, Ints& neighbors, U16* nRank) {
  U16& r = *nRank;
  return insertionsSortCount(ordinals, 0, num, [&](int x, int y) { return (int)r[neighbors[x]] - (int)r[neighbors[y]]; });
}

/* ---------------------------------------------------- ichicans.c */

inline int findAtomsWithParity(SpAtoms& at, U8* visited, int fromAtom, int curAtom) {
  if ((*visited)[curAtom]) return 0;
  if (at[curAtom].parity) return 1;
  (*visited)[curAtom] = 1;
  for (int i = 0; i < at[curAtom].valence; i += 1) {
    const int next = at[curAtom].neighbor[i];
    if (next != fromAtom && findAtomsWithParity(at, visited, curAtom, next)) return 1;
  }
  return 0;
}

inline int removeHalfStereoBond(SpAtoms& at, int jn, int k1) {
  if (k1 < MAX_NUM_STEREO_BOND_NEIGH && at[jn].stereo_bond_neighbor[k1]) {
    int k2;
    for (k2 = k1; k2 < MAX_NUM_STEREO_BOND_NEIGH - 1; k2 += 1) {
      at[jn].stereo_bond_neighbor[k2] = at[jn].stereo_bond_neighbor[k2 + 1];
      at[jn].stereo_bond_ord[k2] = at[jn].stereo_bond_ord[k2 + 1];
      at[jn].stereo_bond_z_prod[k2] = at[jn].stereo_bond_z_prod[k2 + 1];
      at[jn].stereo_bond_parity[k2] = at[jn].stereo_bond_parity[k2 + 1];
    }
    at[jn].stereo_bond_neighbor[k2] = 0;
    at[jn].stereo_bond_ord[k2] = 0;
    at[jn].stereo_bond_z_prod[k2] = 0;
    at[jn].stereo_bond_parity[k2] = 0;
    if (!at[jn].stereo_bond_neighbor[0]) {
      at[jn].parity = 0;
      at[jn].stereo_atom_parity = 0;
      at[jn].final_parity = 0;
    }
    return 1;
  }
  return 0;
}

inline int setHalfStereoBondIllDefParity(SpAtoms& at, int jn, int k1, int newParity) {
  if (k1 < MAX_NUM_STEREO_BOND_NEIGH && at[jn].stereo_bond_neighbor[k1]) {
    const int parity = at[jn].stereo_bond_parity[k1] ^ PARITY_VAL(at[jn].stereo_bond_parity[k1]);
    at[jn].stereo_bond_parity[k1] = parity | PARITY_VAL(newParity);
    at[jn].parity = PARITY_VAL(newParity);
    return 1;
  }
  return 0;
}

inline int setOneStereoBondIllDefParity(SpAtoms& at, int jc, int k, int newParity) {
  int ret = 0;
  const int jn = at[jc].stereo_bond_neighbor[k] - 1;
  for (int k1 = 0, kn; k1 < MAX_NUM_STEREO_BOND_NEIGH && (kn = at[jn].stereo_bond_neighbor[k1]); k1 += 1) {
    if (kn - 1 == jc) {
      ret = setHalfStereoBondIllDefParity(at, jn, k1, newParity);
      break;
    }
  }
  if (ret) ret = setHalfStereoBondIllDefParity(at, jc, k, newParity);
  return ret;
}

inline int removeOneStereoBond(SpAtoms& at, int jc, int k) {
  int ret = 0;
  const int jn = at[jc].stereo_bond_neighbor[k] - 1;
  for (int k1 = 0, kn; k1 < MAX_NUM_STEREO_BOND_NEIGH && (kn = at[jn].stereo_bond_neighbor[k1]); k1 += 1) {
    if (kn - 1 == jc) {
      ret = removeHalfStereoBond(at, jn, k1);
      break;
    }
  }
  if (ret) ret = removeHalfStereoBond(at, jc, k);
  return ret;
}

inline int removeOneStereoCenter(SpAtoms& at, int jc) {
  if (at[jc].parity) {
    at[jc].parity = 0;
    at[jc].stereo_atom_parity = 0;
    at[jc].final_parity = 0;
    return 1;
  }
  return 0;
}

/** UnmarkNonStereo (FIX_OLEAN_SPIRO_CHIRALITY_DETECTION_BUG defined). */
inline int unmarkNonStereo(SpAtoms& at, int numAtoms, U16* nRankP, U16* nAtomNumberP, int bIsotopic) {
  U16& nRank = *nRankP;
  U16& nAtomNumber = *nAtomNumberP;
  int numRemovedParities = 0;
  int numNoParityAtoms = 0;
  int numInSameRingSystem = 1;
  int numWithEqNeighInSameRingSystem = 0;
  U8 visited(numAtoms);
  Ints nNeighborNumber = {0, 0, 0, 0};
  int numRemovedParities0;
  do {
    numRemovedParities0 = numRemovedParities;
    int i1 = 0;
    int nPrevAtomRank = 0;
    int j = 0;
    for (int i = 0; i <= numAtoms; i += 1) {
      if (i == numAtoms || nPrevAtomRank != nRank[j = nAtomNumber[i]]) {
        const int i2 = i;
        if (i2 - i1 > numNoParityAtoms) {
          int jc = nAtomNumber[i1];
          numNoParityAtoms = 0;
          const int val = at[jc].valence;
          const int numImplicitH = at[jc].endpoint ? 0 : at[jc].num_H;
          if (val + numImplicitH > MAX_NUM_STEREO_ATOM_NEIGH) {
            // C: `continue` skips the bookkeeping at the bottom of this branch
            continue;
          }
          for (int k = 0; k < val; k += 1) nNeighborNumber[k] = k;
          for (int ic = i1; ic < i2; ic += 1) {
            jc = nAtomNumber[ic];
            sortNeighOrdinals(nNeighborNumber, val, at[jc].neighbor, &nRank);
            int numNeighborsWithParity = -1;
            for (int k = 0, k1 = 0, nPrevNeighRank = 0; k <= val; k += 1) {
              if (k == val || nPrevNeighRank != nRank[at[jc].neighbor[nNeighborNumber[k]]]) {
                const int k2 = k;
                if (k2 - k1 > 1) {
                  numInSameRingSystem = 0;
                  int nRingSystem = 0;
                  for (int kn = k1; kn < k2; kn += 1) {
                    const int cur = at[at[jc].neighbor[nNeighborNumber[kn]]].nRingSystem;
                    if (!nRingSystem) nRingSystem = cur;
                    else numInSameRingSystem += nRingSystem == cur ? 1 : 0;
                  }
                  numNeighborsWithParity = 0;
                  for (int kn = k1; kn < k2; kn += 1) {
                    std::fill(visited.begin(), visited.end(), 0);
                    visited[jc] = 1;
                    numNeighborsWithParity += findAtomsWithParity(at, &visited, jc, at[jc].neighbor[nNeighborNumber[kn]]);
                  }
                }
                if (!numNeighborsWithParity && !numInSameRingSystem) break;
                if (k + 1 < val) {
                  k1 = k;
                  nPrevNeighRank = nRank[at[jc].neighbor[nNeighborNumber[k]]];
                } else {
                  break;
                }
              }
            }
            if (numImplicitH > 1) {
              if ((bIsotopic && (at[jc].num_iso_H[0] > 1 || at[jc].num_iso_H[1] > 1 || at[jc].num_iso_H[2] > 1)) ||
                  numImplicitH > NUM_H_ISOTOPES || !bIsotopic) {
                numNeighborsWithParity = 0;
              }
            }
            numNoParityAtoms += !numNeighborsWithParity ? 1 : 0;
            numWithEqNeighInSameRingSystem += numInSameRingSystem != 0 ? 1 : 0;
          }
          if (numNoParityAtoms == i2 - i1 && numWithEqNeighInSameRingSystem != i2 - i1) {
            for (int ic = i1; ic < i2; ic += 1) {
              jc = nAtomNumber[ic];
              at[jc].parity = 0;
              at[jc].stereo_atom_parity = 0;
              at[jc].final_parity = 0;
              at[jc].bHasStereoOrEquToStereo = 0;
              for (int k = 0, jn; k < MAX_NUM_STEREO_BOND_NEIGH && (jn = at[jc].stereo_bond_neighbor[k]); k += 1) {
                jn -= 1;
                for (int k1 = 0, kn; k1 < MAX_NUM_STEREO_BOND_NEIGH && (kn = at[jn].stereo_bond_neighbor[k1]); k1 += 1) {
                  if (kn - 1 == jc) {
                    removeHalfStereoBond(at, jn, k1);
                    break;
                  }
                }
                at[jc].stereo_bond_neighbor[k] = 0;
                at[jc].stereo_bond_ord[k] = 0;
                at[jc].stereo_bond_z_prod[k] = 0;
                at[jc].stereo_bond_parity[k] = 0;
              }
            }
            numRemovedParities += numNoParityAtoms;
          }
        }
        if (i < numAtoms) {
          nPrevAtomRank = nRank[j];
          i1 = i;
        }
        numNoParityAtoms = 0;
      }
      numNoParityAtoms += i < numAtoms && !at[j].parity ? 1 : 0;
    }
  } while (numRemovedParities != numRemovedParities0);
  return numRemovedParities;
}

/** HalfStereoBondParity (ichimap2.c). */
inline int halfStereoBondParity(SpAtoms& at, int atNo1, int iSbNeigh, U16* nRankP) {
  U16& nRank = *nRankP;
  int at1Parity;
  if (at[atNo1].valence > MAX_NUM_STEREO_BOND_NEIGH || (at1Parity = at[atNo1].parity) <= 0) return 0;
  if (!PARITY_WELL_DEF(at1Parity)) {
    if (PARITY_KNOWN(at1Parity)) return at1Parity;
    return -at1Parity;
  }
  if (iSbNeigh < 0 || iSbNeigh >= MAX_NUM_STEREO_BOND_NEIGH) return CT_STEREOBOND_ERROR;
  for (int i = 0; i <= iSbNeigh; i += 1) if (!at[atNo1].stereo_bond_neighbor[i]) return CT_STEREOBOND_ERROR;
  const int atNo2 = at[atNo1].neighbor[at[atNo1].stereo_bond_ord[iSbNeigh]];
  Ints r = {0, 0, 0};
  int j = 0;
  int iNeigh = -1;
  for (int i = 0; i < at[atNo1].valence; i += 1) {
    const int k = at[atNo1].neighbor[i];
    if (k == atNo2) iNeigh = i;
    else r[j++] = nRank[k];
  }
  if (iNeigh < 0 || iNeigh != at[atNo1].stereo_bond_ord[iSbNeigh]) return CT_STEREOBOND_ERROR;
  if ((j > 0 && !r[0]) || (j > 1 && !r[1])) return 0;
  if ((j == 2 && r[0] == r[1]) || iNeigh < 0) return AB_PARITY_CALC;
  return 2 - (at[atNo1].parity + iNeigh + (r[1] < r[0] ? 1 : 0)) % 2;
}

inline int ctAddDble(CanonStat& pCS, int rank, int rNeigh, int parity) {
  if (pCS.nLenLinearCTStereoDble >= pCS.nMaxLenLinearCTStereoDble) return CT_OVERFLOW;
  DbleEntry& e = (*pCS.LinearCTStereoDble)[pCS.nLenLinearCTStereoDble];
  e.at_num1 = rank;
  e.at_num2 = rNeigh;
  e.parity = parity;
  pCS.nLenLinearCTStereoDble += 1;
  return 0;
}

/** FillSingleStereoDescriptors (ichicans.c), into pCS's current LinearCTStereoCarb/Dble. */
inline int fillSingleStereoDescriptors(SpAtoms& at, int i, int numTrans, U16* nRankP, CanonStat& pCS, int bAllene) {
  U16& nRank = *nRankP;
  if (!pCS.LinearCTStereoDble && !pCS.LinearCTStereoCarb) return 0;
  if (at[i].parity || at[i].stereo_bond_neighbor[0]) {
    const int rank = nRank[i];
    int numAllene = 0;
    if (ATOM_PARITY_WELL_DEF(at[i].parity) && numTrans < 0) {
      const int numNeigh = at[i].valence;
      Ints ord;
      for (int k = 0; k < numNeigh; k += 1) ord.push_back(k);
      numTrans = sortNeighOrdinals(ord, numNeigh, at[i].neighbor, &nRank);
    }
    if (pCS.LinearCTStereoDble && at[i].stereo_bond_neighbor[0]) {
      Ints nStereoNeighNumber;
      Ints nStereoNeigh;
      int numStereo;
      for (numStereo = 0; numStereo < MAX_NUM_STEREO_BONDS && at[i].stereo_bond_neighbor[numStereo]; numStereo += 1) {
        nStereoNeighNumber.push_back(numStereo);
        nStereoNeigh.push_back(at[i].stereo_bond_neighbor[numStereo] - 1);
        numAllene += IS_ALLENE_CHAIN(at[i].stereo_bond_parity[numStereo]);
      }
      if ((bAllene > 0 && !numAllene) || (bAllene == 0 && numAllene)) return 0;
      sortNeighOrdinals(nStereoNeighNumber, numStereo, nStereoNeigh, &nRank);
      for (int k = 0; k < numStereo; k += 1) {
        const int stereoNeighOrd = nStereoNeighNumber[k];
        const int stereoNeigh = nStereoNeigh[stereoNeighOrd];
        const int rNeigh = nRank[stereoNeigh];
        if (rNeigh < rank) {
          const int stereoBondParity = PARITY_VAL(at[i].stereo_bond_parity[stereoNeighOrd]);
          if (stereoBondParity == AB_PARITY_NONE) continue;
          int parity;
          if (ATOM_PARITY_KNOWN(stereoBondParity)) {
            parity = stereoBondParity;
          } else if (ATOM_PARITY_WELL_DEF(at[i].parity) && ATOM_PARITY_WELL_DEF(at[stereoNeigh].parity) &&
                     MIN_DOT_PROD <= std::abs(at[i].stereo_bond_z_prod[stereoNeighOrd])) {
            int stereoNeighOrd2 = -1;
            for (int j = 0, nn; j < MAX_NUM_STEREO_BONDS && (nn = at[stereoNeigh].stereo_bond_neighbor[j]); j += 1) {
              if (i + 1 == nn) {
                stereoNeighOrd2 = j;
                break;
              }
            }
            if (stereoNeighOrd2 >= 0) {
              const int h1 = halfStereoBondParity(at, i, stereoNeighOrd, &nRank);
              const int h2 = halfStereoBondParity(at, stereoNeigh, stereoNeighOrd2, &nRank);
              if (ATOM_PARITY_WELL_DEF(h1) && ATOM_PARITY_WELL_DEF(h2)) {
                parity = 2 - (h1 + h2 + (at[i].stereo_bond_z_prod[stereoNeighOrd] < 0 ? 1 : 0)) % 2;
              } else {
                return CT_STEREOBOND_ERROR;
              }
            } else {
              return CT_STEREOBOND_ERROR;
            }
          } else {
            if (AB_PARITY_NONE == (parity = std::max(at[i].parity, at[stereoNeigh].parity))) continue;
            if (ATOM_PARITY_WELL_DEF(parity)) parity = AB_PARITY_UNDF;
          }
          const int ret = ctAddDble(pCS, rank, rNeigh, parity);
          if (ret) return ret;
        }
      }
    }
    if (bAllene > 0) return 0;
    if (pCS.LinearCTStereoCarb && !at[i].stereo_bond_neighbor[0]) {
      if (pCS.nLenLinearCTStereoCarb >= pCS.nMaxLenLinearCTStereoCarb) return CT_OVERFLOW;
      CarbEntry& e = (*pCS.LinearCTStereoCarb)[pCS.nLenLinearCTStereoCarb];
      e.at_num = rank;
      e.parity = ATOM_PARITY_WELL_DEF(at[i].parity) ? 2 - (at[i].parity + numTrans) % 2 : at[i].parity;
      pCS.nLenLinearCTStereoCarb += 1;
    }
  }
  return 0;
}

inline int fillAllStereoDescriptors(SpAtoms& at, int numAtoms, U16* nCanonRank, U16* nAtomNumberCanon, CanonStat& pCS) {
  int ret = 0;
  pCS.nLenLinearCTStereoCarb = 0;
  pCS.nLenLinearCTStereoDble = 0;
  for (int i = 0; !ret && i < numAtoms; i += 1) ret = fillSingleStereoDescriptors(at, (*nAtomNumberCanon)[i], -1, nCanonRank, pCS, 0);
  for (int i = 0; !ret && i < numAtoms; i += 1) ret = fillSingleStereoDescriptors(at, (*nAtomNumberCanon)[i], -1, nCanonRank, pCS, 1);
  return ret;
}

/** SetKnownStereoBondParities (ichicans.c). */
inline int setKnownStereoBondParities(SpAtoms& at, int numAtoms, U16* nCanonRankP, U16* nRankP, U16* nAtomNumberP) {
  U16& nCanonRank = *nCanonRankP;
  U16& nRank = *nRankP;
  U16& nAtomNumber = *nAtomNumberP;
  int numSet = 0;
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (!at[i1].parity || !at[i1].stereo_bond_neighbor[0]) continue;
    if (!PARITY_WELL_DEF(at[i1].parity)) continue;
    const int nAtomRank1 = nRank[i1];
    const int iMax1 = nAtomRank1 - 1;
    const int numNeigh1 = at[i1].valence;
    for (int n1 = 0, i2; n1 < MAX_NUM_STEREO_BONDS && (i2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
      i2 -= 1;
      int n2;
      int m = 0;
      for (n2 = 0; n2 < MAX_NUM_STEREO_BONDS && (m = at[i2].stereo_bond_neighbor[n2]) && m - 1 != i1; n2 += 1);
      if (m - 1 != i1 || at[i1].stereo_bond_parity[n1] != at[i2].stereo_bond_parity[n2]) return CT_STEREOCOUNT_ERR;
      if (i1 < i2) continue;
      if (PARITY_KNOWN(at[i1].stereo_bond_parity[n1]) || !PARITY_VAL(at[i1].stereo_bond_parity[n1])) continue;
      if (!PARITY_WELL_DEF(at[i1].parity) || !PARITY_WELL_DEF(at[i2].parity)) continue;
      if (PARITY_VAL(at[i1].stereo_bond_parity[n1]) != AB_PARITY_CALC) continue;
      const int cumuleneLen = BOND_CHAIN_LEN(at[i1].stereo_bond_parity[n1]);
      const int nAtomRank2 = nRank[i2];
      const int nAtom1NeighRank = nRank[at[i1].neighbor[at[i1].stereo_bond_ord[n1]]];
      const int numNeigh2 = at[i2].valence;
      // JS arrays [0, 0, 0] grow on a store past their end; sized here to hold any store
      Ints nNeighRank1(std::max(3, numNeigh1), 0);
      Ints nNeighRank2(std::max(3, numNeigh2), 0);
      Ints nNeighCanonRank1(std::max(3, numNeigh1), 0);
      Ints nNeighCanonRank2(std::max(3, numNeigh2), 0);
      int k = at[i1].stereo_bond_ord[n1];
      int transI1 = 0;
      int j = 0;
      for (int i = 0; i < numNeigh1; i += 1) if (i != k) nNeighRank1[j++] = nRank[at[i1].neighbor[i]];
      if (j == 2) {
        if (nNeighRank1[0] == nNeighRank1[1]) continue;
        transI1 = insertionsSortCount(nNeighRank1, 0, j, compAtRank);
      }
      k = at[i2].stereo_bond_ord[n2];
      int transI2 = 0;
      j = 0;
      for (int i = 0; i < numNeigh2; i += 1) if (i != k) nNeighRank2[j++] = nRank[at[i2].neighbor[i]];
      if (j == 2) {
        if (nNeighRank2[0] == nNeighRank2[1]) continue;
        transI2 = insertionsSortCount(nNeighRank2, 0, j, compAtRank);
      }
      int prevTrans = -1;
      int transK1 = -2;
      int transK2 = 0;
      int transK = -4;
      int k1;
      for (int j1 = 0; j1 <= iMax1 && (k1 = nAtomNumber[iMax1 - j1], nAtomRank1 == nRank[k1]); j1 += 1) {
        if (at[k1].valence != numNeigh1) return CT_STEREOCOUNT_ERR;
        for (int m1 = 0; m1 < numNeigh1; m1 += 1) {
          int k2;
          if (nAtom1NeighRank != nRank[k2 = at[k1].neighbor[m1]]) continue;
          int m2 = -1;
          int prev = k1;
          if (cumuleneLen) {
            int len;
            int next;
            for (len = 0, next = at[k1].neighbor[m1]; len < cumuleneLen; len += 1) {
              if (at[next].valence == 2 && !at[next].num_H) {
                const int jj = at[next].neighbor[0] == prev ? 1 : 0;
                prev = next;
                next = at[next].neighbor[jj];
              } else {
                break;
              }
            }
            if (len != cumuleneLen || nAtomRank2 != nRank[next]) continue;
            k2 = next;
          }
          if (at[k2].valence != numNeigh2) return CT_STEREOCOUNT_ERR;
          j = 0;
          for (int n = 0; n < numNeigh1; n += 1) {
            if (n != m1) {
              const int ii = at[k1].neighbor[n];
              for (int mm = 0; mm < numNeigh1 - 1; mm += 1) {
                if (nRank[ii] == nNeighRank1[mm]) {
                  nNeighCanonRank1[mm] = nCanonRank[ii];
                  j += 1;
                  break;
                }
              }
            }
          }
          if (j != numNeigh1 - 1) return CT_STEREOCOUNT_ERR;
          transK1 = j == 2 ? insertionsSortCount(nNeighCanonRank1, 0, j, compAtRank) : 0;
          j = 0;
          for (int n = 0; n < numNeigh2; n += 1) {
            const int ii = at[k2].neighbor[n];
            if (ii == prev) {
              m2 = n;
            } else {
              for (int mm = 0; mm < numNeigh2 - 1; mm += 1) {
                if (nRank[ii] == nNeighRank2[mm]) {
                  nNeighCanonRank2[mm] = nCanonRank[ii];
                  j += 1;
                  break;
                }
              }
            }
          }
          if (j != numNeigh2 - 1 || m2 < 0) return CT_STEREOCOUNT_ERR;
          transK2 = j == 2 ? insertionsSortCount(nNeighCanonRank2, 0, j, compAtRank) : 0;
          transK = (transK1 + transK2) % 2;
          if (prevTrans < 0) prevTrans = transK;
          else if (prevTrans != transK) break;
        }
        if (prevTrans >= 0 && prevTrans != transK) break;
      }
      if (prevTrans == transK) {
        int parity = (at[i1].parity + at[i2].parity + prevTrans + transI1 + transI2 + numNeigh1 + numNeigh2 +
                      at[i1].stereo_bond_ord[n1] + at[i2].stereo_bond_ord[n2]) % 2;
        const int zProd = at[i1].stereo_bond_z_prod[n1];
        if (MIN_DOT_PROD > std::abs(zProd)) parity = AB_PARITY_UNDF;
        else parity = zProd > 0 ? 2 - parity : 1 + parity;
        at[i1].stereo_bond_parity[n1] = ALL_BUT_PARITY(at[i1].stereo_bond_parity[n1]) | parity;
        at[i2].stereo_bond_parity[n2] = ALL_BUT_PARITY(at[i2].stereo_bond_parity[n2]) | parity;
        numSet += 1;
      }
    }
  }
  return numSet;
}

/** MarkKnownEqualStereoBondParities (ichicans.c). */
inline int markKnownEqualStereoBondParities(SpAtoms& at, int numAtoms, U16* nRankP, U16* nAtomNumberP) {
  U16& nRank = *nRankP;
  U16& nAtomNumber = *nAtomNumberP;
  int numSet = 0;
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (!at[i1].parity || !at[i1].stereo_bond_neighbor[0]) continue;
    const int nAtomRank1 = nRank[i1];
    const int iMax1 = nAtomRank1 - 1;
    const int numNeigh1 = at[i1].valence;
    for (int n1 = 0, i2; n1 < MAX_NUM_STEREO_BONDS && (i2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
      i2 -= 1;
      const int nAtomRank2 = nRank[i2];
      if (nAtomRank2 < nAtomRank1 || (nAtomRank2 == nAtomRank1 && i1 < i2)) continue;
      int bDifferentParities = -1;
      if (at[i1].stereo_bond_parity[n1] & KNOWN_PARITIES_EQL) continue;
      int n2;
      int m = 0;
      for (n2 = 0; n2 < MAX_NUM_STEREO_BONDS && (m = at[i2].stereo_bond_neighbor[n2]) && m - 1 != i1; n2 += 1);
      if (m - 1 != i1 || at[i1].stereo_bond_parity[n1] != at[i2].stereo_bond_parity[n2]) return CT_STEREOCOUNT_ERR;
      const int stereoBondParity = PARITY_VAL(at[i1].stereo_bond_parity[n1]);
      const int cumuleneLen = BOND_CHAIN_LEN(at[i1].stereo_bond_parity[n1]);
      const int nAtom1NeighRank = nRank[at[i1].neighbor[at[i1].stereo_bond_ord[n1]]];
      const int nAtom2NeighRank = nRank[at[i2].neighbor[at[i2].stereo_bond_ord[n2]]];
      const int numNeigh2 = at[i2].valence;
      int k1;
      for (int j1 = 0; j1 <= iMax1 && (k1 = nAtomNumber[iMax1 - j1], nAtomRank1 == nRank[k1]); j1 += 1) {
        if (at[k1].valence != numNeigh1) return CT_STEREOCOUNT_ERR;
        if (!at[k1].bHasStereoOrEquToStereo) at[k1].bHasStereoOrEquToStereo = 1;
        for (int m1 = 0; m1 < numNeigh1; m1 += 1) {
          int k2;
          if (nAtom1NeighRank != nRank[k2 = at[k1].neighbor[m1]]) continue;
          int m2 = -1;
          int prev = k1;
          if (cumuleneLen) {
            int len;
            int next;
            for (len = 0, next = at[k1].neighbor[m1]; len < cumuleneLen; len += 1) {
              if (at[next].valence == 2 && !at[next].num_H) {
                const int jj = at[next].neighbor[0] == prev ? 1 : 0;
                prev = next;
                next = at[next].neighbor[jj];
              } else {
                break;
              }
            }
            if (len != cumuleneLen || nAtomRank2 != nRank[next]) continue;
            if (nAtom2NeighRank != nRank[prev]) return CT_STEREOCOUNT_ERR;
            k2 = next;
          }
          if (at[k2].valence != numNeigh2) return CT_STEREOCOUNT_ERR;
          for (int n = 0; n < numNeigh2; n += 1) {
            if (prev == at[k2].neighbor[n]) {
              m2 = n;
              break;
            }
          }
          if (m2 < 0) return CT_STEREOCOUNT_ERR;
          if (!at[k2].bHasStereoOrEquToStereo) at[k2].bHasStereoOrEquToStereo = 1;
          int s1;
          m = 0;
          for (s1 = 0; s1 < MAX_NUM_STEREO_BONDS && (m = at[k1].stereo_bond_neighbor[s1]) && m - 1 != k2; s1 += 1);
          if (m - 1 != k2) {
            bDifferentParities = 1;
            at[k1].bHasStereoOrEquToStereo = at[k2].bHasStereoOrEquToStereo = 2;
            continue;
          }
          int s2;
          m = 0;
          for (s2 = 0; s2 < MAX_NUM_STEREO_BONDS && (m = at[k2].stereo_bond_neighbor[s2]) && m - 1 != k1; s2 += 1);
          if (m - 1 != k1) return CT_STEREOCOUNT_ERR;
          if (at[k1].stereo_bond_parity[s1] != at[k2].stereo_bond_parity[s2]) {
            bDifferentParities = 1;
            continue;
          }
          const int stereoBondParity2 = PARITY_VAL(at[k1].stereo_bond_parity[s1]);
          if (stereoBondParity2 != stereoBondParity) {
            bDifferentParities = 1;
            continue;
          }
          if (stereoBondParity2 == stereoBondParity && bDifferentParities < 0) bDifferentParities = 0;
        }
      }
      if (bDifferentParities == 0 && PARITY_KNOWN(stereoBondParity)) {
        for (int j1 = 0; j1 <= iMax1 && (k1 = nAtomNumber[iMax1 - j1], nAtomRank1 == nRank[k1]); j1 += 1) {
          for (int s1 = 0, k2; s1 < MAX_NUM_STEREO_BONDS && (k2 = at[k1].stereo_bond_neighbor[s1]); s1 += 1) {
            k2 -= 1;
            if (nRank[k2] == nAtomRank2) {
              int s2;
              m = 0;
              for (s2 = 0; s2 < MAX_NUM_STEREO_BONDS && (m = at[k2].stereo_bond_neighbor[s2]) && m - 1 != k1; s2 += 1);
              if (m - 1 != k1) return CT_STEREOCOUNT_ERR;
              const bool b1 = !(at[k1].stereo_bond_parity[s1] & KNOWN_PARITIES_EQL);
              const bool b2 = !(at[k2].stereo_bond_parity[s2] & KNOWN_PARITIES_EQL);
              if (b1 && b2) {
                at[k1].stereo_bond_parity[s1] |= KNOWN_PARITIES_EQL;
                at[k2].stereo_bond_parity[s2] |= KNOWN_PARITIES_EQL;
                numSet += 1;
              } else if (b1 || b2) {
                return CT_STEREOCOUNT_ERR;
              }
            }
          }
        }
      }
    }
  }
  return numSet;
}

// the {cr, n} and {n} records of GetNextNeighborAndRank / GetAndCheckNextNeighbors
struct NeighCr { int cr = 0, n = 0; };
struct NodeRef { int n = 0; };

/** GetNextNeighborAndRank: the neighbour of cur (not prev) with the least canonical rank above *cr. */
inline int getNextNeighborAndRank(SpAtoms& at, int cur, int prev, NeighCr& st, U16* nCanonRankP) {
  U16& nCanonRank = *nCanonRankP;
  int cr1 = MAX_ATOMS + 1;
  int j1 = MAX_ATOMS + 1;
  for (int i = 0; i < at[cur].valence; i += 1) {
    const int j = at[cur].neighbor[i];
    const int crj = nCanonRank[j];
    if (j != prev && cr1 > crj && crj > st.cr) {
      cr1 = crj;
      j1 = j;
    }
  }
  if (cr1 <= MAX_ATOMS) {
    st.cr = cr1;
    st.n = j1;
    return 1;
  }
  return 0;
}

inline int getAndCheckNextNeighbors(SpAtoms& at, int cur1, int prev1, int cur2, int prev2, NodeRef& p1, NodeRef& p2,
                                    U16* nVisited1, U16* nVisited2, U16* nRankP, U16* nCanonRankP) {
  U16& nRank = *nRankP;
  U16& nCanonRank = *nCanonRankP;
  NeighCr s1{p1.n > MAX_ATOMS ? 0 : (int)nCanonRank[p1.n], p1.n};
  NeighCr s2{p2.n > MAX_ATOMS ? 0 : (int)nCanonRank[p2.n], p2.n};
  const int ok1 = getNextNeighborAndRank(at, cur1, prev1, s1, nCanonRankP);
  p1.n = s1.n;
  if (!ok1) return 0;
  const int ok2 = getNextNeighborAndRank(at, cur2, prev2, s2, nCanonRankP);
  p2.n = s2.n;
  if (!ok2 || nRank[p1.n] != nRank[p2.n] || (*nVisited1)[p1.n] != (*nVisited2)[p2.n]) return 0;
  int i1;
  int i2;
  int k1 = 0;
  int k2 = 0;
  for (i1 = 0; i1 < MAX_NUM_STEREO_BONDS && at[cur1].stereo_bond_neighbor[i1] &&
       !(k1 = at[cur1].neighbor[at[cur1].stereo_bond_ord[i1]] == p1.n ? 1 : 0); i1 += 1);
  for (i2 = 0; i2 < MAX_NUM_STEREO_BONDS && at[cur2].stereo_bond_neighbor[i2] &&
       !(k2 = at[cur2].neighbor[at[cur2].stereo_bond_ord[i2]] == p2.n ? 1 : 0); i2 += 1);
  if (k1 != k2) return 0;
  if (k1 && (at[cur1].stereo_bond_parity[i1] != at[cur2].stereo_bond_parity[i2] ||
             !PARITY_WELL_DEF(at[cur1].stereo_bond_parity[i1]))) return 0;
  return 1;
}

inline int pathsHaveIdenticalKnownParities(SpAtoms& at, int prev1, int cur1, int prev2, int cur2, U16* nVisited1,
                                           U16* nVisited2, U16* nRank, U16* nCanonRank, int nLength) {
  nLength += 1;
  (*nVisited1)[cur1] = nLength;
  (*nVisited2)[cur2] = nLength;
  if (at[cur1].stereo_atom_parity != at[cur2].stereo_atom_parity ||
      (at[cur1].stereo_atom_parity && !PARITY_WELL_DEF(at[cur1].stereo_atom_parity))) return 0;
  if (at[cur1].valence != at[cur2].valence) return 0;
  if (at[cur1].valence == 1) return nLength;
  NodeRef p1{MAX_ATOMS + 1};
  NodeRef p2{MAX_ATOMS + 1};
  for (int k = 1; k < at[cur1].valence; k += 1) {
    if (!getAndCheckNextNeighbors(at, cur1, prev1, cur2, prev2, p1, p2, nVisited1, nVisited2, nRank, nCanonRank)) return 0;
    if (!(*nVisited1)[p1.n]) {
      if (!(nLength = pathsHaveIdenticalKnownParities(at, cur1, p1.n, cur2, p2.n, nVisited1, nVisited2, nRank, nCanonRank, nLength))) return 0;
    }
  }
  p1.n = MAX_ATOMS + 1;
  p2.n = MAX_ATOMS + 1;
  for (int k = 1; k < at[cur1].valence; k += 1) {
    if (!getAndCheckNextNeighbors(at, cur1, prev1, cur2, prev2, p1, p2, nVisited1, nVisited2, nRank, nCanonRank)) return 0;
  }
  return nLength;
}

/** memmove of the entries after n one place down (values, not references). */
template <class T>
inline void ctRemoveAt(std::vector<T>& arr, int n, int len) {
  for (int q = n; q < len - 1; q += 1) arr[q] = arr[q + 1];
}

inline int removeKnownNonStereoBondParities(SpAtoms& at, int numAtoms, U16* nCanonRankP, U16* nRankP, CanonStat& pCS) {
  U16& nCanonRank = *nCanonRankP;
  U16& nRank = *nRankP;
  int ret = 0;
  std::unique_ptr<U16> nVisited;
  for (int i1 = 0; i1 < numAtoms; i1 += 1) {
    if (at[i1].valence != 3 || !at[i1].stereo_bond_neighbor[0]) continue;
    for (int n1 = 0, s2; n1 < MAX_NUM_STEREO_BONDS && (s2 = at[i1].stereo_bond_neighbor[n1]); n1 += 1) {
      if (!PARITY_CALCULATE(at[i1].stereo_bond_parity[n1]) && PARITY_WELL_DEF(at[i1].stereo_bond_parity[n1])) continue;
      const int opposite = s2 - 1;
      const int m = at[i1].stereo_bond_ord[n1];
      Ints neigh;
      for (int j = 0; j < at[i1].valence; j += 1) if (j != m) neigh.push_back(at[i1].neighbor[j]);
      if (neigh.size() > 2) return CT_STEREOBOND_ERROR;
      if (neigh.size() != 2 || nRank[neigh[0]] != nRank[neigh[1]]) continue;
      if (at[i1].nRingSystem == at[neigh[0]].nRingSystem) continue;
      if (!nVisited) nVisited = std::make_unique<U16>(numAtoms, 0);
      std::fill(nVisited->begin(), nVisited->end(), 0);
      (*nVisited)[i1] = 1;
      if (pathsHaveIdenticalKnownParities(at, i1, neigh[0], i1, neigh[1], nVisited.get(), nVisited.get(), nRankP,
                                          nCanonRankP, 1)) {
        if (!removeOneStereoBond(at, i1, n1)) return CT_STEREOBOND_ERROR;
        n1 -= 1;
        const int r1 = std::max((int)nCanonRank[i1], (int)nCanonRank[opposite]);
        const int r2 = std::min((int)nCanonRank[i1], (int)nCanonRank[opposite]);
        bool found = false;
        for (int n = 0, mm = pCS.nLenLinearCTStereoDble - 1; n <= mm; n += 1) {
          const DbleEntry& e = (*pCS.LinearCTStereoDble)[n];
          if (e.at_num1 == r1 && e.at_num2 == r2) {
            ctRemoveAt(*pCS.LinearCTStereoDble, n, pCS.nLenLinearCTStereoDble);
            pCS.nLenLinearCTStereoDble -= 1;
            found = true;
            break;
          }
        }
        if (!found) return CT_STEREOCOUNT_ERR;
        ret += 1;
      }
    }
  }
  return ret;
}

inline int setKnownStereoCenterParities(SpAtoms& at, int numAtoms, U16* nCanonRankP, U16* nRankP, U16* nAtomNumberP) {
  U16& nCanonRank = *nCanonRankP;
  U16& nRank = *nRankP;
  U16& nAtomNumber = *nAtomNumberP;
  int numSet = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
    if (at[i].stereo_atom_parity != AB_PARITY_CALC || !PARITY_WELL_DEF(at[i].parity)) continue;
    const int numNeigh = at[i].valence;
    Ints nNeighRank;
    for (int j = 0; j < numNeigh; j += 1) nNeighRank.push_back(nRank[at[i].neighbor[j]]);
    const int nAtomRank = nRank[i];
    int transI;
    if (numNeigh == 1) {
      at[i].stereo_atom_parity = at[i].parity;
      transI = 0;
    } else {
      transI = insertionsSortCount(nNeighRank, 0, numNeigh, compAtRank);
      int j;
      for (j = 1; j < numNeigh; j += 1) if (nNeighRank[j - 1] == nNeighRank[j]) break;
      if (j < numNeigh) continue;
    }
    int prevTrans = -1;
    int transK = 0;
    int k;
    for (int iMax = nAtomRank - 1, j1 = 0; j1 <= iMax && (k = nAtomNumber[iMax - j1], nAtomRank == nRank[k]); j1 += 1) {
      if (at[k].valence != numNeigh) return CT_STEREOCOUNT_ERR;
      Ints nNeighCanonRank(std::max(4, numNeigh), 0);   // JS [0, 0, 0, 0]
      int j = 0;
      for (int m = 0; m < numNeigh; m += 1) {
        for (int n = 0; n < numNeigh; n += 1) {
          if (nRank[at[k].neighbor[n]] == nNeighRank[m]) {
            nNeighCanonRank[m] = nCanonRank[at[k].neighbor[n]];
            j += 1;
            break;
          }
        }
      }
      if (j != numNeigh) return CT_STEREOCOUNT_ERR;
      transK = insertionsSortCount(nNeighCanonRank, 0, numNeigh, compAtRank) % 2;
      if (prevTrans < 0) prevTrans = transK;
      else if (transK != prevTrans) break;
    }
    if (transK == prevTrans) {
      at[i].stereo_atom_parity = 2 - (at[i].parity + transI + prevTrans) % 2;
      numSet += 1;
    }
  }
  return numSet;
}

inline int removeKnownNonStereoCenterParities(SpAtoms& at, int numAtoms, U16* nCanonRankP, U16* nRankP, CanonStat& pCS) {
  U16& nCanonRank = *nCanonRankP;
  U16& nRank = *nRankP;
  int ret = 0;
  std::unique_ptr<U16> nVisited;
  for (int i = 0; i < numAtoms; i += 1) {
    if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
    if (!PARITY_CALCULATE(at[i].stereo_atom_parity) && PARITY_WELL_DEF(at[i].stereo_atom_parity)) continue;
    const int numNeigh = at[i].valence;
    Ints nNeighRank;
    Ints nNeighOrd;
    for (int j = 0; j < numNeigh; j += 1) {
      nNeighRank.push_back(nRank[at[i].neighbor[j]]);
      nNeighOrd.push_back(j);
    }
    if (numNeigh == 1) continue;
    insertionsSortCount(nNeighOrd, 0, numNeigh, [&](int a, int b) { int d = nNeighRank[a] - nNeighRank[b]; return d ? d : a - b; });
    for (int j = 1, k = 1; k && j < numNeigh; j += 1) {
      if (at[i].nRingSystem != at[at[i].neighbor[nNeighOrd[j]]].nRingSystem &&
          nNeighRank[nNeighOrd[j - 1]] == nNeighRank[nNeighOrd[j]]) {
        k = j;
        do {
          if (!nVisited) nVisited = std::make_unique<U16>(numAtoms, 0);
          std::fill(nVisited->begin(), nVisited->end(), 0);
          (*nVisited)[i] = 1;
          if (pathsHaveIdenticalKnownParities(at, i, at[i].neighbor[nNeighOrd[j - 1]], i, at[i].neighbor[nNeighOrd[k]],
                                              nVisited.get(), nVisited.get(), nRankP, nCanonRankP, 1)) {
            at[i].parity = 0;
            at[i].stereo_atom_parity = 0;
            at[i].final_parity = 0;
            for (int n = 0, m = pCS.nLenLinearCTStereoCarb - 1; n <= m; n += 1) {
              if ((*pCS.LinearCTStereoCarb)[n].at_num == nCanonRank[i]) {
                ctRemoveAt(*pCS.LinearCTStereoCarb, n, pCS.nLenLinearCTStereoCarb);
                pCS.nLenLinearCTStereoCarb -= 1;
                k = 0;
                break;
              }
            }
            if (k) return CT_STEREOCOUNT_ERR;
            ret += 1;
            break;
          }
        } while (++k < numNeigh && nNeighRank[nNeighOrd[j - 1]] == nNeighRank[nNeighOrd[k]]);
      }
    }
  }
  return ret;
}

inline int markKnownEqualStereoCenterParities(SpAtoms& at, int numAtoms, U16* nRankP, U16* nAtomNumberP) {
  U16& nRank = *nRankP;
  U16& nAtomNumber = *nAtomNumberP;
  int numCenters = 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
    if (at[i].bHasStereoOrEquToStereo) continue;
    if (at[i].stereo_atom_parity & KNOWN_PARITIES_EQL) continue;
    const int parity = PARITY_VAL(at[i].stereo_atom_parity);
    if (parity == AB_PARITY_NONE) continue;
    const int nAtomRank = nRank[i];
    int bDifferentParities = -1;
    int k;
    for (int iMax = nAtomRank - 1, j1 = 0; j1 <= iMax && (k = nAtomNumber[iMax - j1], nAtomRank == nRank[k]); j1 += 1) {
      const int parityK = PARITY_VAL(at[k].stereo_atom_parity);
      if (parityK != parity) bDifferentParities = 1;
      else if (parityK == parity && bDifferentParities < 0) bDifferentParities = 0;
      if (!parityK) at[k].bHasStereoOrEquToStereo = 2;
      else if (!at[k].bHasStereoOrEquToStereo) at[k].bHasStereoOrEquToStereo = 1;
    }
    if (bDifferentParities == 0 && PARITY_KNOWN(parity)) {
      for (int iMax = nAtomRank - 1, j1 = 0; j1 <= iMax && (k = nAtomNumber[iMax - j1], nAtomRank == nRank[k]); j1 += 1) {
        at[k].stereo_atom_parity |= KNOWN_PARITIES_EQL;
        numCenters += 1;
      }
    }
  }
  return numCenters;
}

/** InvertStereo (ichicans.c), FIX_STEREOCOUNT_ERR defined. */
inline int invertStereo(SpAtoms& at, int numAtTg, U16* nCanonRankP, U16* nAtomNumberCanonP, CanonStat& pCS,
                        int bInvertLinearCTStereo) {
  U16& nCanonRank = *nCanonRankP;
  U16& nAtomNumberCanon = *nAtomNumberCanonP;
  std::vector<CarbEntry>* carbP = pCS.LinearCTStereoCarb;
  std::vector<DbleEntry>* dbleP = pCS.LinearCTStereoDble;
  int numChanges = 0;
  for (int i = 0; i < numAtTg; i += 1) nAtomNumberCanon[nCanonRank[i] - 1] = i;
  for (int i = 0; i < pCS.nLenLinearCTStereoCarb; i += 1) {
    std::vector<CarbEntry>& carb = *carbP;
    const int parity = carb[i].parity;
    if (ATOM_PARITY_WELL_DEF(parity)) {
      const int j = nAtomNumberCanon[carb[i].at_num - 1];
      if (PARITY_WELL_DEF(at[j].parity)) at[j].parity ^= AB_INV_PARITY_BITS;
      else return CT_STEREOCOUNT_ERR;
      if (bInvertLinearCTStereo) carb[i].parity = AB_PARITY_EVEN;   // deliberately worse
      numChanges += 1;
      if (PARITY_WELL_DEF(at[j].stereo_atom_parity)) at[j].stereo_atom_parity ^= AB_INV_PARITY_BITS;
      if (PARITY_WELL_DEF(at[j].final_parity)) at[j].final_parity ^= AB_INV_PARITY_BITS;
    }
  }
  for (int i = 0; i < pCS.nLenLinearCTStereoDble; i += 1) {
    std::vector<DbleEntry>& dble = *dbleP;
    const int parity = dble[i].parity;
    if (ATOM_PARITY_WELL_DEF(parity)) {
      const int j1 = nAtomNumberCanon[dble[i].at_num1 - 1];
      const int cumuleneLen = BOND_CHAIN_LEN(at[j1].stereo_bond_parity[0]);
      if (cumuleneLen % 2) {
        const int j2 = nAtomNumberCanon[dble[i].at_num2 - 1];
        if (at[j1].stereo_bond_neighbor[1] || at[j2].stereo_bond_neighbor[1]) return CT_STEREOCOUNT_ERR;
        if (cumuleneLen != BOND_CHAIN_LEN(at[j2].stereo_bond_parity[0]) || j1 + 1 != at[j2].stereo_bond_neighbor[0] ||
            j2 + 1 != at[j1].stereo_bond_neighbor[0]) return CT_STEREOCOUNT_ERR;
        if (PARITY_WELL_DEF(at[j1].parity) && PARITY_WELL_DEF(at[j2].parity)) {
          at[std::min(j1, j2)].parity ^= AB_INV_PARITY_BITS;
        } else {
          return CT_STEREOCOUNT_ERR;
        }
        if (bInvertLinearCTStereo) dble[i].parity ^= AB_INV_PARITY_BITS;
        numChanges += 1;
        if (PARITY_WELL_DEF(at[j1].stereo_bond_parity[0])) at[j1].stereo_bond_parity[0] ^= AB_INV_PARITY_BITS;
        if (PARITY_WELL_DEF(at[j2].stereo_bond_parity[0])) at[j2].stereo_bond_parity[0] ^= AB_INV_PARITY_BITS;
      }
    }
  }
  return numChanges;
}

/** FillOutStereoParities (ichicans.c). */
inline int fillOutStereoParities(SpAtoms& at, int numAtoms, U16* nCanonRank, U16* nAtomNumberCanon, U16* nRank,
                                 U16* nAtomNumber, CanonStat& pCS, int bIsotopic) {
  int ret = unmarkNonStereo(at, numAtoms, nRank, nAtomNumber, bIsotopic);
  if (ret < 0) return ret;
  ret = fillAllStereoDescriptors(at, numAtoms, nCanonRank, nAtomNumberCanon, pCS);
  if (!ret) ret = pCS.nLenLinearCTStereoCarb + pCS.nLenLinearCTStereoDble;
  if (ret < 0) return ret;
  int ret2 = setKnownStereoCenterParities(at, numAtoms, nCanonRank, nRank, nAtomNumber);
  if (ret2 >= 0) ret2 = markKnownEqualStereoCenterParities(at, numAtoms, nRank, nAtomNumber);
  if (ret2 >= 0) {
    ret2 = setKnownStereoBondParities(at, numAtoms, nCanonRank, nRank, nAtomNumber);
    if (ret2 >= 0) ret2 = markKnownEqualStereoBondParities(at, numAtoms, nRank, nAtomNumber);
  }
  if (ret2 >= 0) {
    do {
      ret2 = removeKnownNonStereoCenterParities(at, numAtoms, nCanonRank, nRank, pCS);
      if (ret2 >= 0) {
        const int ret3 = removeKnownNonStereoBondParities(at, numAtoms, nCanonRank, nRank, pCS);
        ret2 = ret3 >= 0 ? ret2 + ret3 : ret3;
      }
    } while (ret2 > 0);
  }
  if (returnedError(ret2)) ret = ret2;
  return ret;
}

inline int getStereoNeighborPos(SpAtoms& at, int iAt1, int iAt2) {
  for (int k1 = 0, s; k1 < MAX_NUM_STEREO_BONDS && (s = at[iAt1].stereo_bond_neighbor[k1]); k1 += 1) {
    if (s == iAt2 + 1) return k1;
  }
  return -1;
}

/** GetStereoBondParity (ichicans.c). */
inline int getStereoBondParity(SpAtoms& at, int i, int n, U16* nRank) {
  int k1;
  int k2;
  int s;
  if (!at[i].stereo_bond_neighbor[0]) return -1;
  for (k1 = 0; k1 < MAX_NUM_STEREO_BONDS && (s = at[i].stereo_bond_neighbor[k1]); k1 += 1) if (s - 1 == n) break;
  if (!(k1 < MAX_NUM_STEREO_BONDS && at[i].stereo_bond_neighbor[k1])) return -1;
  if (PARITY_KNOWN(at[i].stereo_bond_parity[k1])) return PARITY_VAL(at[i].stereo_bond_parity[k1]);
  for (k2 = 0; k2 < MAX_NUM_STEREO_BONDS && (s = at[n].stereo_bond_neighbor[k2]); k2 += 1) if (s - 1 == i) break;
  if (!(k2 < MAX_NUM_STEREO_BONDS && at[n].stereo_bond_neighbor[k2])) return -1;
  int parity;
  if (ATOM_PARITY_WELL_DEF(at[i].parity) && ATOM_PARITY_WELL_DEF(at[n].parity) &&
      MIN_DOT_PROD <= std::abs(at[i].stereo_bond_z_prod[k1])) {
    const int h1 = halfStereoBondParity(at, i, k1, nRank);
    const int h2 = halfStereoBondParity(at, n, k2, nRank);
    if (!h1 || !h2) return 0;
    if (ATOM_PARITY_WELL_DEF(h1) && ATOM_PARITY_WELL_DEF(h2)) {
      parity = 2 - (h1 + h2 + (at[i].stereo_bond_z_prod[k1] < 0 ? 1 : 0)) % 2;
    } else {
      return CT_STEREOBOND_ERROR;
    }
  } else if (AB_PARITY_NONE != (parity = std::max(at[i].parity, at[n].parity))) {
    parity = AB_PARITY_UNDF;
  }
  return parity;
}

/** GetPermutationParity (ichicans.c). */
inline int getPermutationParity(SpAtom& a, int nAvoidNeighbor, U16* nCanonRankP) {
  U16& nCanonRank = *nCanonRankP;
  if (a.valence > MAX_NUM_STEREO_ATOM_NEIGH) return -1;
  Ints nNeighRank;
  for (int j = 0; j < a.valence; j += 1) if (a.neighbor[j] != nAvoidNeighbor) nNeighRank.push_back(nCanonRank[a.neighbor[j]]);
  if (nNeighRank.size()) {
    const int p = insertionsSortCount(nNeighRank, 0, (int)nNeighRank.size(), compAtRank);
    return nNeighRank[0] ? 2 - p % 2 : 0;
  }
  return 2;
}

/** GetStereoCenterParity (ichicans.c). */
inline int getStereoCenterParity(SpAtoms& at, int i, U16* nRankP) {
  U16& nRank = *nRankP;
  if (!at[i].parity) return 0;
  if (at[i].stereo_bond_neighbor[0]) return -1;
  if (ATOM_PARITY_WELL_DEF(at[i].parity)) {
    const int numNeigh = at[i].valence;
    Ints ord;
    for (int k = 0; k < numNeigh; k += 1) {
      if (!nRank[at[i].neighbor[k]]) return 0;
      ord.push_back(k);
    }
    const int numTrans = sortNeighOrdinals(ord, numNeigh, at[i].neighbor, &nRank);
    return 2 - (at[i].parity + numTrans) % 2;
  }
  return at[i].parity;
}

}  // namespace lf::chem::inchi::detail
namespace lf::chem::inchi::detail {

/* ---------------------------------------------------- ichimap2.c */

constexpr int MAP_MODE_STD = 0;
constexpr int MAP_MODE_C2v = 1;
constexpr int MAP_MODE_C2 = 2;
constexpr int MAP_MODE_S4 = 3;
constexpr int CT_REMOVE_STEREO_ERR = CT_ERR_FIRST - 14;
constexpr int MAX_OTHER_NEIGH = 2;
constexpr int NEIGH_MODE_RING = 1;
constexpr int NEIGH_MODE_CHAIN = 2;
constexpr int CHECKING_STEREOCENTER = 1;
constexpr int CHECKING_STEREOBOND = 2;
constexpr int COMP_STEREO_SUCCESS = 1;
constexpr int NOT_WELL_DEF_UNKN = 2;
constexpr int NOT_WELL_DEF_UNDF = 4;
constexpr int PARITY_IMPOSSIBLE = 999;
inline bool PARITY_ILL_DEF(int x) { return 3 <= PARITY_VAL(x) && PARITY_VAL(x) <= 4; }

// at[i] where the JavaScript would read past the array (undefined.field throws there)
inline SpAtom& atChecked(SpAtoms& at, int i) {
  if (i < 0 || i >= (int)at.size()) throw std::runtime_error("inchi-canon: atom index out of range");
  return at[i];
}

/**
 * DifferentiateRanks2 with bUseAltSort = 1 (tsort with CompRank, then
 * SetNewRanksFromNeighLists with CompNeighListRanksOrd), as the stereo
 * mapping calls it.
 */
inline int differentiateRanks2Alt(int numAtoms, std::vector<U16>& neighList, int nNumCurrRanks, U16* currRank,
                                  U16* prevRank, U16* nAtomNumber) {
  U16* pnCurr = currRank;
  U16* pnPrev = prevRank;
  const uint16_t* currPtr = pnCurr->data();
  if (numAtoms <= 64) {
    insertionsSort(*nAtomNumber, 0, numAtoms, [&](int a, int b) { return (int)currPtr[a] - (int)currPtr[b]; });
  } else {
    uint16_t* atp = nAtomNumber->data();
    std::stable_sort(atp, atp + numAtoms, [currPtr](uint16_t a, uint16_t b) { return currPtr[a] < currPtr[b]; });
  }
  do {
    U16* t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists2(numAtoms, pnPrev, neighList, nAtomNumber);
    nNumCurrRanks = setNewRanksFromNeighLists(numAtoms, neighList, pnPrev, pnCurr, nAtomNumber);
  } while (!sameRanks(pnPrev, pnCurr, numAtoms));
  return nNumCurrRanks;
}

/** DifferentiateRanksBasic, bUseAltSort = 1 (tsort, CompRank / CompNeighListRanks). */
inline int differentiateRanksBasic(int numAtoms, std::vector<U16>& neighList, int nNumCurrRanks, U16* currRank,
                                   U16* prevRank, U16* nAtomNumber) {
  U16* pnCurr = currRank;
  U16* pnPrev = prevRank;
  const uint16_t* currPtr = pnCurr->data();
  if (numAtoms <= 64) {
    insertionsSort(*nAtomNumber, 0, numAtoms, [&](int a, int b) { return (int)currPtr[a] - (int)currPtr[b]; });
  } else {
    uint16_t* atp = nAtomNumber->data();
    std::stable_sort(atp, atp + numAtoms, [currPtr](uint16_t a, uint16_t b) { return currPtr[a] < currPtr[b]; });
  }
  int nNumPrevRanks;
  do {
    nNumPrevRanks = nNumCurrRanks;
    U16* t = pnCurr;
    pnCurr = pnPrev;
    pnPrev = t;
    sortNeighLists2(numAtoms, pnPrev, neighList, nAtomNumber);
    // SetNewRanksFromNeighLists with tsort and CompNeighListRanks (no index tie-break)
    U16* nRank = pnPrev;
    uint16_t* nNewRank = pnCurr->data();
    uint16_t* atn = nAtomNumber->data();
    if (numAtoms <= 64) {
      insertionsSort(*nAtomNumber, 0, numAtoms, [&](int a, int b) { return compNeighListRanks(a, b, nRank, neighList); });
    } else {
      std::stable_sort(atn, atn + numAtoms, [&](uint16_t a, uint16_t b) {
        return compNeighListRanks(a, b, nRank, neighList) < 0;
      });
    }
    nNumCurrRanks = 1;
    if (numAtoms > 0) {
      int nCurrentRank = numAtoms;
      nNewRank[atn[numAtoms - 1]] = nCurrentRank;
      for (int i = numAtoms - 1; i > 0; i -= 1) {
        if (compNeighListRanks(atn[i - 1], atn[i], nRank, neighList)) {
          nNumCurrRanks += 1;
          nCurrentRank = i;
        }
        nNewRank[atn[i - 1]] = nCurrentRank;
      }
    }
  } while (nNumPrevRanks != nNumCurrRanks || !sameRanks(pnPrev, pnCurr, numAtoms));
  if (pnCurr != currRank) std::copy(pnCurr->begin(), pnCurr->begin() + numAtoms, currRank->begin());
  return nNumCurrRanks;
}

/** NumberOfTies (ichimap2.c). */
inline int numberOfTies(RankStack& stk1, int o1, RankStack& stk2, int o2, int length, int atNo1, int atNo2, Ties& out) {
  U16& nRank1 = *stk1[o1];
  U16& nAtomNumber1 = *stk1[o1 + 1];
  U16& nRank2 = *stk2[o2];
  U16& nAtomNumber2 = *stk2[o2 + 1];
  out.bAddStack = 0;
  out.bMapped1 = 0;
  out.nNewRank = 0;
  const int r = nRank1[atNo1];
  if (r != nRank2[atNo2]) return CT_MAPCOUNT_ERR;
  const int iMax = r - 1;
  int i1;
  int i2;
  for (i1 = 1; i1 <= iMax && r == nRank1[nAtomNumber1[iMax - i1]]; i1 += 1);
  for (i2 = 1; i2 <= iMax && r == nRank2[nAtomNumber2[iMax - i2]]; i2 += 1);
  if (i2 != i1) return CT_MAPCOUNT_ERR;
  if (i1 > 1) {
    out.nNewRank = r - i1 + 1;
    for (int i = 0; i < 4; i += 1) {
      if (i < 2) {
        U16* a = stk1[o1 + 2 + i];
        out.bMapped1 += a && (*a)[0] ? 1 : 0;
        if (!a) a = stk1.alloc(o1 + 2 + i, length);
      } else {
        U16* a = stk2[o2 + i];
        if (!a) a = stk2.alloc(o2 + i, length);
        // .set(src): src's whole length
        U16& src = i == 2 ? *stk2[o2] : *stk2[o2 + 1];
        std::copy(src.begin(), src.end(), a->begin());
      }
    }
    out.bAddStack = 2;
  }
  return i1;
}

/** parity_of_mapped_half_bond (ichimap2.c). pEN: {num_to, to_at[4], from_at, rank, canon_rank} or null. */
inline void clearEN(EN& e);
inline int parityOfMappedHalfBond(int fromAt, int toAt, int fromNeigh, int toNeigh, SpAtoms& at, EN* pEN,
                                  U16* nCanonRankFrom, U16* nRankFrom, U16* nRankTo) {
  Ints rTo = {0, 0, 0};
  Ints atNoTo = {0, 0, 0};
  Ints rCanonFrom = {0, 0, 0};
  Ints atNoFrom = {0, 0, 0};
  if (pEN) clearEN(*pEN);
  if ((*nRankFrom)[fromAt] != (*nRankTo)[toAt] || (*nRankFrom)[fromNeigh] != (*nRankTo)[toNeigh] ||
      at[toAt].valence != at[fromAt].valence) return 0;
  const int parity = PARITY_VAL(at[toAt].parity);
  const int numNeigh = at[toAt].valence;
  if (numNeigh > MAX_NUM_STEREO_BOND_NEIGH || numNeigh < MIN_NUM_STEREO_BOND_NEIGH) {
    if (numNeigh == 1 && at[toAt].stereo_bond_neighbor[0]) {
      if (PARITY_WELL_DEF(parity)) return 2 - parity % 2;
      return parity ? parity : AB_PARITY_UNDF;
    }
    return 0;
  }
  if (ATOM_PARITY_KNOWN(parity)) {
    if (!ATOM_PARITY_WELL_DEF(parity)) return parity;
  } else {
    return 0;
  }
  int toSbNeighOrd = -1;
  for (int i = 0, k; i < MAX_NUM_STEREO_BONDS && (k = at[toAt].stereo_bond_neighbor[i]); i += 1) {
    if (k == toNeigh + 1) {
      toSbNeighOrd = i;
      break;
    }
  }
  if (toSbNeighOrd < 0) return 0;
  toSbNeighOrd = at[toAt].stereo_bond_ord[toSbNeighOrd];
  const int rSbNeigh = (*nRankTo)[at[toAt].neighbor[toSbNeighOrd]];
  int j = 0;
  for (int i = 0; i < numNeigh; i += 1) {
    if (i != toSbNeighOrd) {
      rTo[j] = (*nRankTo)[atNoTo[j] = at[toAt].neighbor[i]];
      if (rSbNeigh == rTo[j]) return 0;
      j += 1;
    }
  }
  if (j + 1 != numNeigh) return 0;
  if (j == 1) return 2 - (parity + 1 + toSbNeighOrd) % 2;
  if (j != 2) return 0;
  if (rTo[0] == rTo[1]) {
    j = 0;
    int fromSbNeighOrd = -1;
    for (int i = 0; i < numNeigh; i += 1) {
      const int k = at[fromAt].neighbor[i];
      const int r = (*nRankFrom)[k];
      if (r == rSbNeigh) {
        fromSbNeighOrd = i;
      } else if (r == rTo[0]) {
        rCanonFrom[j] = (*nCanonRankFrom)[k];
        atNoFrom[j] = k;
        j += 1;
      } else {
        return 0;
      }
    }
    if (fromSbNeighOrd < 0 || j != 2) return 0;
    if (pEN) {
      pEN->to_at[0] = atNoTo[0];
      pEN->to_at[1] = atNoTo[1];
      pEN->num_to = 2;
      pEN->rank = rTo[0];
      const int i = rCanonFrom[1] < rCanonFrom[0] ? 1 : 0;
      pEN->from_at = atNoFrom[i];
      pEN->canon_rank = rCanonFrom[i];
    }
    return -rTo[0];
  }
  int fromSbNeighOrd = -1;
  for (int i = 0; i < numNeigh; i += 1) {
    const int k = at[fromAt].neighbor[i];
    const int r = (*nRankFrom)[k];
    if (r == rSbNeigh) fromSbNeighOrd = i;
    else if (r == rTo[0]) rCanonFrom[0] = (*nCanonRankFrom)[k];
    else if (r == rTo[1]) rCanonFrom[1] = (*nCanonRankFrom)[k];
    else return 0;
  }
  if (!rCanonFrom[0] || !rCanonFrom[1] || fromSbNeighOrd < 0) return 0;
  return 2 - (parity + toSbNeighOrd + (rCanonFrom[1] < rCanonFrom[0] ? 1 : 0)) % 2;
}

inline EN newEN() { return EN{}; }
inline void clearEN(EN& e) {
  e.num_to = 0;
  e.to_at[0] = e.to_at[1] = e.to_at[2] = e.to_at[3] = 0;
  e.from_at = 0;
  e.rank = 0;
  e.canon_rank = 0;
}

/** parity_of_mapped_atom2 (ichimap2.c). */
inline int parityOfMappedAtom2(int fromAt, int toAt, SpAtoms& at, EN* pEN, U16* nCanonRankFrom, U16* nRankFrom,
                               U16* nRankTo) {
  const int numNeigh = at[toAt].valence;
  if (pEN) clearEN(*pEN);
  if ((*nRankFrom)[fromAt] != (*nRankTo)[toAt]) return 0;
  if (numNeigh > MAX_NUM_STEREO_ATOM_NEIGH || numNeigh < 2) {
    if (numNeigh == 1) return at[toAt].parity ? at[toAt].parity : AB_PARITY_UNDF;
    return 0;
  }
  Ints nNeighNumberTo;
  Ints nNeighNumberFrom;
  Ints nNeighRankTo;
  Ints nNeighRankFrom;
  Ints nNeighRankFromCanon;
  Ints nNeighRankToCanon = {0, 0, 0, 0};
  for (int i = 0; i < numNeigh; i += 1) {
    nNeighNumberTo.push_back(i);
    nNeighNumberFrom.push_back(i);
    nNeighRankTo.push_back((*nRankTo)[at[toAt].neighbor[i]]);
    const int j = at[fromAt].neighbor[i];
    nNeighRankFrom.push_back((*nRankFrom)[j]);
    nNeighRankFromCanon.push_back((*nCanonRankFrom)[j]);
  }
  // CompNeighborsRanksCountEql (CT_NEIGH_INCREASE) counts equal comparisons
  int numEql = 0;
  insertionsSortCount(nNeighNumberFrom, 0, numNeigh, [&](int a, int b) {
    const int r = nNeighRankFrom[a] - nNeighRankFrom[b];
    if (!r) numEql += 1;
    return r;
  });
  if (numEql) {
    int rCanonFromMin = MAX_ATOMS + 1;
    int neighCanonFromMin = 0;
    int r = 0;
    int neigh1 = nNeighNumberFrom[0];
    int r1 = nNeighRankFrom[neigh1];
    for (int i = 1; i < numNeigh; i += 1) {
      const int neigh2 = nNeighNumberFrom[i];
      const int r2 = nNeighRankFrom[neigh2];
      if (r2 == r1) {
        if (r != r2) {
          r = r2;
          int rc;
          if ((rc = nNeighRankFromCanon[neigh1]) < rCanonFromMin) {
            rCanonFromMin = rc;
            neighCanonFromMin = neigh1;
          }
        }
        int rc;
        if ((rc = nNeighRankFromCanon[neigh2]) < rCanonFromMin) {
          rCanonFromMin = rc;
          neighCanonFromMin = neigh2;
        }
      }
      r1 = r2;
      neigh1 = neigh2;
    }
    if (r) {
      r1 = nNeighRankFrom[neighCanonFromMin];
      int j = 0;
      if (pEN) {
        for (int i = 0; i < numNeigh; i += 1) if (r1 == nNeighRankTo[i]) pEN->to_at[j++] = at[toAt].neighbor[i];
        insertionsSortCount(pEN->to_at, 0, j, [](int a, int b) { return b - a; });  // CompRanksInvOrd
        pEN->num_to = j;
        pEN->from_at = at[fromAt].neighbor[neighCanonFromMin];
        pEN->rank = r1;
        pEN->canon_rank = rCanonFromMin;
      } else {
        for (int i = 0; i < numNeigh; i += 1) if (r1 == nNeighRankTo[i]) j += 1;
      }
      if (j <= 1 || !r1 || rCanonFromMin > MAX_ATOMS) return 0;
      return -r;
    }
    return 0;
  }
  if (!ATOM_PARITY_WELL_DEF(at[toAt].parity)) return at[toAt].parity;
  int numTransTo = insertionsSortCount(nNeighNumberTo, 0, numNeigh,
                                       [&](int a, int b) { return nNeighRankTo[a] - nNeighRankTo[b]; });
  for (int i = 0; i < numNeigh; i += 1) {
    const int j = nNeighNumberTo[i];
    const int k = nNeighNumberFrom[i];
    if (nNeighRankTo[j] != nNeighRankFrom[k]) return 0;
    nNeighRankToCanon[j] = nNeighRankFromCanon[k];
  }
  numTransTo += insertionsSortCount(nNeighNumberTo, 0, numNeigh,
                                    [&](int a, int b) { return nNeighRankToCanon[a] - nNeighRankToCanon[b]; });
  return 2 - (numTransTo + at[toAt].parity) % 2;
}

/** ClearPreviousMappings: zero the first rank of every array on the stack from offset off. */
inline int clearPreviousMappings(RankStack& stk, int off) {
  int i;
  for (i = 0; stk[off + i]; i += 1) (*stk[off + i])[0] = 0;
  return i;
}

/** map_an_atom2 (ichimap2.c). Returns the mapping rank; out.nNewNumMappedRanks, out.bAddStack. */
inline int mapAnAtom2(int numAtoms, int numMax, int atNo1, int atNo2, U16* nTempRank, int nNumMappedRanks, MapOut& out,
                      std::vector<U16>& neighList, RankStack& stk1, int o1, RankStack& stk2, int o2) {
  Ties ties;
  const int nNumTies = numberOfTies(stk1, o1, stk2, o2, numMax, atNo1, atNo2, ties);
  out.bAddStack = ties.bAddStack;
  if (returnedError(nNumTies)) return nNumTies;
  int bAtFromHasAlreadyBeenMapped = ties.bMapped1;
  const int nNewRank = ties.nNewRank;
  U16* nRank1 = stk1[o1];
  U16* nAtomNumber1 = stk1[o1 + 1];
  U16* nRank2 = stk2[o2];
  U16* nAtomNumber2 = stk2[o2 + 1];
  U16* nNewRank1 = nullptr;
  if (nNumTies > 1) {
    nNewRank1 = stk1[o1 + 2];
    U16* nNewAtomNumber1 = stk1[o1 + 3];
    U16* nNewRank2 = stk2[o2 + 2];
    U16* nNewAtomNumber2 = stk2[o2 + 3];
    std::copy(nRank2->begin(), nRank2->end(), nNewRank2->begin());
    std::copy(nAtomNumber2->begin(), nAtomNumber2->end(), nNewAtomNumber2->begin());
    (*nNewRank2)[atNo2] = nNewRank;
    const int nNewNumRanks2 =
        differentiateRanks2Alt(numAtoms, neighList, nNumMappedRanks, nNewRank2, nTempRank, nNewAtomNumber2);
    int nNewNumRanks1;
    if (bAtFromHasAlreadyBeenMapped == 2 && nNewRank == (*nNewRank1)[atNo1]) {
      for (int i = 0; i < numAtoms; i += 1) {
        if ((*nNewRank1)[(*nNewAtomNumber1)[i]] != (*nNewRank2)[(*nNewAtomNumber2)[i]]) {
          bAtFromHasAlreadyBeenMapped = 0;
          break;
        }
      }
    } else {
      bAtFromHasAlreadyBeenMapped = 0;
    }
    if (bAtFromHasAlreadyBeenMapped != 2) {
      for (int i = 0; stk1[o1 + 2 + i]; i += 1) (*stk1[o1 + 2 + i])[0] = 0;
      std::copy(nRank1->begin(), nRank1->end(), nNewRank1->begin());
      std::copy(nAtomNumber1->begin(), nAtomNumber1->end(), nNewAtomNumber1->begin());
      (*nNewRank1)[atNo1] = nNewRank;
      nNewNumRanks1 =
          differentiateRanks2Alt(numAtoms, neighList, nNumMappedRanks, nNewRank1, nTempRank, nNewAtomNumber1);
    } else {
      nNewNumRanks1 = nNewNumRanks2;
    }
    if (nNewNumRanks1 != nNewNumRanks2) return CT_MAPCOUNT_ERR;
    out.nNewNumMappedRanks = nNewNumRanks2;
    for (int i = 0; i < numAtoms; i += 1) {
      if ((*nNewRank1)[(*nNewAtomNumber1)[i]] != (*nNewRank2)[(*nNewAtomNumber2)[i]]) return CT_MAPCOUNT_ERR;
    }
  } else {
    out.nNewNumMappedRanks = nNumMappedRanks;
  }
  return nNewRank1 ? (*nNewRank1)[atNo1] : (*nRank1)[atNo1];
}

inline int mightChangeOtherAtomParity(SpAtoms& at, int numAtoms, int atNo, U16* nRank2, U16* nRank1) {
  for (int i = 0; i < numAtoms; i += 1) {
    if ((*nRank2)[i] != (*nRank1)[i]) {
      if (i != atNo && at[i].bHasStereoOrEquToStereo && !(at[i].stereo_atom_parity & KNOWN_PARITIES_EQL) &&
          !at[i].stereo_bond_neighbor[0]) return 1;
      for (int j = 0; j < at[i].valence; j += 1) {
        const int nb = at[i].neighbor[j];
        if (nb != atNo && at[nb].bHasStereoOrEquToStereo && !(at[nb].stereo_atom_parity & KNOWN_PARITIES_EQL) &&
            !at[nb].stereo_bond_neighbor[0]) return 1;
      }
    }
  }
  return 0;
}

/** insertions_sort_NeighListBySymmAndCanonRank: descending by symm rank, then canonical rank. */
inline void sortNeighListBySymmAndCanonRank(U16& list, U16* nSymmRank, U16* nCanonRank) {
  const uint16_t* sr = nSymmRank->data();
  const uint16_t* cr = nCanonRank->data();
  uint16_t* lp = list.data();
  const int num = lp[0];
  for (int k = 1; k < num; k += 1) {
    int j = k + 1;
    const uint16_t tmp = lp[j];
    const uint16_t srt = sr[tmp];
    const uint16_t crt = cr[tmp];
    while (j > 1) {
      const uint16_t prev = lp[j - 1];
      const int diff = (int)sr[prev] - (int)srt;
      if (!(diff < 0 || (!diff && cr[prev] < crt))) break;
      lp[j] = prev;
      j -= 1;
    }
    lp[j] = tmp;
  }
}
inline void sortNeighListsBySymmAndCanonRank(int numAtoms, std::vector<U16>& nl, U16* nSymmRank, U16* nCanonRank) {
  for (int i = 0; i < numAtoms; i += 1) sortNeighListBySymmAndCanonRank(nl[i], nSymmRank, nCanonRank);
}

inline void fillNeighListFromAt(std::vector<U16>& out, SpAtoms& at, int numAtoms) {
  if ((int)out.size() != numAtoms) out.resize(numAtoms);
  for (int i = 0; i < numAtoms; i += 1) {
    const int val = at[i].valence;
    U16& list = out[i];
    if ((int)list.size() != 1 + val) list.resize(1 + val);
    uint16_t* lp = list.data();
    lp[0] = (uint16_t)val;
    for (int j = 0; j < val; j += 1) lp[1 + j] = (uint16_t)at[i].neighbor[j];
  }
}

/** CreateNeighList(num_atoms, num_atoms, sp_ATOM at, 0, NULL). */
inline std::vector<U16> neighListFromAt(SpAtoms& at, int numAtoms) {
  std::vector<U16> out;
  fillNeighListFromAt(out, at, numAtoms);
  return out;
}

inline int getMinNewRank(U16* nAtomRank, U16* nAtomNumb, int nRank1) {
  int nRank2 = 0;
  int i;
  for (i = nRank1 - 1; i >= 0 && nRank1 == (nRank2 = (*nAtomRank)[(*nAtomNumb)[i]]); i -= 1);
  return i >= 0 ? nRank2 + 1 : 1;
}

/** BreakNeighborsTie (ichimap2.c), BREAK_ONE_MORE_SC_TIE = 1, BREAK_ALSO_NEIGH_TIE = 0. */
inline int breakNeighborsTie(SpAtoms& at, int numAtoms, int numAtTg, int ib, int ia, Ints& neighNum, int in1, int in2,
                             int mode, RankStack& stk1, int o1, RankStack& stk2, int o2, U16* nTempRank,
                             std::vector<U16>& neighList, U16* nSymmRank, U16* nCanonRank, std::vector<U16>& nl1,
                             std::vector<U16>& nl2) {
  const int n1 = neighNum[in1];
  const int n2 = neighNum[in2];
  Ints otherNeigh = {0, 0};
  if ((mode == MAP_MODE_S4 && in1) || (mode != MAP_MODE_STD && at[ia].valence != MAX_NUM_STEREO_ATOM_NEIGH) ||
      (mode != MAP_MODE_STD && (*nSymmRank)[n1] != (*nSymmRank)[n2])) return 0;
  U16* r1p = stk1[o1];
  U16* a1p = stk1[o1 + 1];
  U16* r2p = stk2[o2];
  U16* a2p = stk2[o2 + 1];
  U16& r1a = *r1p;
  U16& a1a = *a1p;
  U16& r2a = *r2p;
  U16& a2a = *a2p;
  std::copy(nSymmRank->begin(), nSymmRank->begin() + numAtTg, r1a.begin());
  if (numAtTg <= 16) {
    insertionsSort(a1a, 0, numAtTg, [&](int a, int b) {
      const int d = (int)r1a[a] - (int)r1a[b];
      return d ? d : a - b;
    });
  } else {
    const uint16_t* r1pRaw = r1a.data();
    uint16_t* a1pRaw = a1a.data();
    std::sort(a1pRaw, a1pRaw + numAtTg, [r1pRaw](uint16_t a, uint16_t b) {
      const uint16_t ra = r1pRaw[a], rb = r1pRaw[b];
      return ra != rb ? ra < rb : a < b;
    });
  }
  int nNumDiffRanks = sortedEquInfoToRanks(r1p, r1p, a1p, numAtTg).nNumDiffRanks;
  int numOtherNeigh = 0;
  if (at[ia].valence <= MAX_NUM_STEREO_ATOM_NEIGH && mode) {
    for (int i = 0; i < at[ia].valence; i += 1) {
      if (i != in1 && i != in2) otherNeigh[numOtherNeigh++] = neighNum[i];
    }
  }
  if ((mode != MAP_MODE_STD && (*nSymmRank)[otherNeigh[0]] != (*nSymmRank)[otherNeigh[1]]) ||
      (mode == MAP_MODE_S4 && (*nSymmRank)[n1] != (*nSymmRank)[otherNeigh[1]])) return 0;
  if (r1a[ia] != (*nSymmRank)[ia]) {
    r1a[ia] = (*nSymmRank)[ia];
    nNumDiffRanks = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1p, nTempRank, a1p);
  }
  if (ib < numAtoms) {
    const int nRank1 = r1a[ib];
    const int nRank2 = getMinNewRank(r1p, a1p, nRank1);
    if (nRank2 != nRank1) {
      r1a[ib] = nRank2;
      nNumDiffRanks = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1p, nTempRank, a1p);
    }
  }
  if (r1a[n1] != r1a[n2]) return 0;
  int nRank1 = r1a[n1];
  int nRank2 = getMinNewRank(r1p, a1p, nRank1);
  std::copy(r1a.begin(), r1a.begin() + numAtTg, r2a.begin());
  std::copy(a1a.begin(), a1a.begin() + numAtTg, a2a.begin());
  r1a[n1] = nRank2;
  int nNumDiffRanks1 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1p, nTempRank, a1p);
  r2a[n2] = nRank2;
  int nNumDiffRanks2 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r2p, nTempRank, a2p);
  if (nNumDiffRanks1 != nNumDiffRanks2) return -1;
  auto mapPair = [&](int nn1, int nn2) {
    const int nRank10 = r1a[nn1];
    const int nRank20 = r2a[nn2];
    const int m1 = getMinNewRank(r1p, a1p, nRank10);
    const int m2 = getMinNewRank(r2p, a2p, nRank20);
    if (nRank10 == nRank20 && m1 == m2) {
      if (nRank10 != m1) {
        r1a[nn1] = m1;
        nNumDiffRanks1 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1p, nTempRank, a1p);
        r2a[nn2] = m2;
        nNumDiffRanks2 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r2p, nTempRank, a2p);
        if (nNumDiffRanks1 != nNumDiffRanks2) return -1;
      }
      return 1;
    }
    return 0;
  };
  if (mode == MAP_MODE_C2v || mode == MAP_MODE_C2) {
    for (int i = 0; i <= 2; i += 1) {
      int nn1;
      int nn2;
      if (i == 0) {
        nn1 = n2;
        nn2 = n1;
      } else if (mode == MAP_MODE_C2v) {
        nn1 = otherNeigh[i - 1];
        nn2 = otherNeigh[i - 1];
      } else {
        nn1 = otherNeigh[i - 1];
        nn2 = otherNeigh[2 - i];
      }
      const int r = mapPair(nn1, nn2);
      if (r <= 0) return r;
    }
  }
  if (mode == MAP_MODE_S4) {
    for (int i = 0; i <= 2; i += 1) {
      int nn1;
      int nn2;
      if (i == 0) {
        nn1 = n2;
        nn2 = otherNeigh[1 - in2 % 2];
      } else if (i == 1) {
        nn1 = otherNeigh[1 - in2 % 2];
        nn2 = otherNeigh[in2 % 2];
      } else {
        nn1 = otherNeigh[in2 % 2];
        nn2 = n1;
      }
      const int r = mapPair(nn1, nn2);
      if (r <= 0) return r;
    }
  }
  if (ib >= numAtoms && at[ia].valence == MAX_NUM_STEREO_ATOM_NEIGH) {
    nRank1 = r1a[n2];
    int numEq = 0;
    for (int i = 0; i < at[ia].valence; i += 1) numEq += nRank1 == r1a[at[ia].neighbor[i]] ? 1 : 0;
    if (numEq == MAX_NUM_STEREO_ATOM_NEIGH - 1) {
      int i;
      for (i = nRank1 - 1; i >= 0 && nRank1 == (nRank2 = r1a[a1a[i]]); i -= 1);
      nRank2 = i >= 0 ? nRank2 + 1 : 1;
      nNumDiffRanks = nNumDiffRanks1;
      r1a[n2] = nRank2;
      nNumDiffRanks1 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r1p, nTempRank, a1p);
      r2a[n1] = nRank2;
      nNumDiffRanks2 = differentiateRanksBasic(numAtTg, neighList, nNumDiffRanks, r2p, nTempRank, a2p);
    }
  }
  if (nNumDiffRanks1 != nNumDiffRanks2) return -1;
  for (int i = 0; i < numAtTg; i += 1) if (r1a[a1a[i]] != r2a[a2a[i]]) return -1;
  sortNeighListsBySymmAndCanonRank(numAtoms, nl1, r1p, nCanonRank);
  sortNeighListsBySymmAndCanonRank(numAtoms, nl2, r2p, nCanonRank);
  return nNumDiffRanks1 + 1;
}

/** CheckNextSymmNeighborsAndBonds (ichimap2.c), PROPAGATE_ILL_DEF_STEREO = 1. */
inline int checkNextSymmNeighborsAndBonds(SpAtoms& at, int cur1, int cur2, int n1, int n2, Ints& nAvoid,
                                          U16* nVisited1, U16* nVisited2, U16* nVisitOrd1, U16* nVisitOrd2,
                                          U16* nRank1, U16* nRank2) {
  if ((*nRank1)[n1] != (*nRank2)[n2]) return -1;
  switch ((!(*nVisited1)[n1] ? 1 : 0) + (!(*nVisited2)[n2] ? 1 : 0)) {
    case 0:
      if ((*nVisited1)[n1] != n2 + 1 || (*nVisited2)[n2] != n1 + 1) return -1;
      break;
    case 1:
      return -1;
    default:
      break;
  }
  if ((*nVisitOrd1)[n1] != (*nVisitOrd2)[n2]) return -1;
  int i1;
  int i2;
  int k1 = 0;
  int k2 = 0;
  int s1 = 0;
  int s2 = 0;
  for (i1 = 0; i1 < MAX_NUM_STEREO_BONDS && (s1 = at[cur1].stereo_bond_neighbor[i1]) &&
               !(k1 = at[cur1].neighbor[at[cur1].stereo_bond_ord[i1]] == n1 ? 1 : 0); i1 += 1);
  for (i2 = 0; i2 < MAX_NUM_STEREO_BONDS && (s2 = at[cur2].stereo_bond_neighbor[i2]) &&
               !(k2 = at[cur2].neighbor[at[cur2].stereo_bond_ord[i2]] == n2 ? 1 : 0); i2 += 1);
  if (k1 != k2) return 0;
  if (k1) {
    s1 -= 1;
    s2 -= 1;
    const bool b1 = (cur1 != nAvoid[0] || s1 != nAvoid[1]) && (cur1 != nAvoid[1] || s1 != nAvoid[0]);
    const bool b2 = (cur2 != nAvoid[0] || s2 != nAvoid[1]) && (cur2 != nAvoid[1] || s2 != nAvoid[0]);
    if (b1 != b2) return 0;
    if (!b1 && !b2) return 1;
    if (at[cur1].stereo_bond_parity[i1] != at[cur2].stereo_bond_parity[i2]) {
      if (PARITY_KNOWN(at[cur1].stereo_bond_parity[i1]) && PARITY_KNOWN(at[cur2].stereo_bond_parity[i2])) return 0;
    }
  }
  return 1;
}

/** CreateCheckSymmPaths (ichimap2.c); st = {nLength, bParitiesInverted}. */
inline int createCheckSymmPaths(SpAtoms& at, int prev1, int cur1, int prev2, int cur2, Ints& nAvoid, U16* nVisited1,
                                U16* nVisited2, U16* nVisitOrd1, U16* nVisitOrd2, std::vector<U16>& nl1,
                                std::vector<U16>& nl2, U16* nRank1, U16* nRank2, U16* nCanonRank, LengthRef& st,
                                IntRef& pInv, int mode) {
  (*nVisited1)[cur1] = cur2 + 1;
  (*nVisited2)[cur2] = cur1 + 1;
  st.nLength += 1;
  (*nVisitOrd1)[cur1] = st.nLength;
  (*nVisitOrd2)[cur2] = st.nLength;
  if (PARITY_WELL_DEF(at[cur1].stereo_atom_parity) && PARITY_WELL_DEF(at[cur2].stereo_atom_parity)) {
    if (pInv.v < 0) pInv.v = (at[cur1].stereo_atom_parity + at[cur2].stereo_atom_parity) % 2;
    else if (pInv.v != (at[cur1].stereo_atom_parity + at[cur2].stereo_atom_parity) % 2) return 0;
  } else if (PARITY_KNOWN(at[cur1].stereo_atom_parity) && PARITY_KNOWN(at[cur2].stereo_atom_parity) &&
             at[cur1].stereo_atom_parity != at[cur2].stereo_atom_parity) {
    return 0;
  }
  if (cur1 != cur2 && !at[cur1].stereo_bond_neighbor[0] && !at[cur2].stereo_bond_neighbor[0] &&
      PARITY_KNOWN(at[cur1].parity) != PARITY_KNOWN(at[cur2].parity)) return 0;
  if (at[cur1].valence != at[cur2].valence) return CT_REMOVE_STEREO_ERR;
  if (at[cur1].valence == 1) return 1;
  if (nl1[cur1][0] != nl2[cur2][0] || nl1[cur1][0] != at[cur1].valence) return CT_REMOVE_STEREO_ERR;
  IntRef zero{0};
  for (int k = 1, k1 = 1, k2 = 1; k < at[cur1].valence; k += 1, k1 += 1, k2 += 1) {
    int n1;
    int n2;
    if ((n1 = nl1[cur1][k1]) == prev1) n1 = nl1[cur1][++k1];
    if ((n2 = nl2[cur2][k2]) == prev2) n2 = nl2[cur2][++k2];
    int ret = checkNextSymmNeighborsAndBonds(at, cur1, cur2, n1, n2, nAvoid, nVisited1, nVisited2, nVisitOrd1,
                                             nVisitOrd2, nRank1, nRank2);
    if (ret <= 0) return ret;
    if (!(*nVisited1)[n1]) {
      IntRef& inv = at[cur1].nRingSystem == at[n1].nRingSystem ? pInv : zero;
      ret = createCheckSymmPaths(at, cur1, n1, cur2, n2, nAvoid, nVisited1, nVisited2, nVisitOrd1, nVisitOrd2, nl1,
                                 nl2, nRank1, nRank2, nCanonRank, st, inv, mode);
      if (ret <= 0) return ret;
    }
  }
  return 1;
}

/** CalculatedPathsParitiesAreIdentical (ichimap2.c). */
inline int calculatedPathsParitiesAreIdentical(SpAtoms& at, int numAtoms, U16* nSymmRankP, U16* nCanonRankP,
                                               U16* nAtomNumberCanonP, U16* nAtomNumberCanon1P,
                                               U16* nAtomNumberCanon2P, U16* nVisited1P, U16* nVisited2P,
                                               int prevSbNeigh, int cur, int next1, int next2, int nNeighMode,
                                               int bParitiesInverted, int mode, CanonStat& pCS, int vABParityUnknown) {
  U16& nSymmRank = *nSymmRankP;
  U16& nCanonRank = *nCanonRankP;
  U16& nAtomNumberCanon = *nAtomNumberCanonP;
  U16& nAtomNumberCanon1 = *nAtomNumberCanon1P;
  U16& nAtomNumberCanon2 = *nAtomNumberCanon2P;
  U16& nVisited1 = *nVisited1P;
  U16& nVisited2 = *nVisited2P;
  std::vector<CarbEntry>& LCTCarb = *pCS.LinearCTStereoCarb;
  std::vector<DbleEntry>& LCTDble = *pCS.LinearCTStereoDble;
  int nNumEqStereogenic = 0;
  int notWellDefParities = 0;
  const int bCurRotated = 0;
  int nNumDiff = 0;
  int nNumInv = 0;
  const int nCheckingMode = prevSbNeigh < numAtoms ? CHECKING_STEREOBOND : CHECKING_STEREOCENTER;
  Ints otherNeigh = {0, 0, 0, 0};
  if ((nNeighMode != NEIGH_MODE_RING && bParitiesInverted != 0) || std::abs(bParitiesInverted) != 1)
    bParitiesInverted = 0;
  if (bParitiesInverted) {
    int i11 = 0;
    int i22 = 0;
    for (int i = 0; i < numAtoms; i += 1) {
      i11 += !nVisited1[i] ? 1 : 0;
      i22 += !nVisited2[i] ? 1 : 0;
      nAtomNumberCanon1[i] = MAX_ATOMS + 1;
      nAtomNumberCanon2[i] = MAX_ATOMS + 1;
    }
    if (i11 || i22) {
      if (bParitiesInverted == 1) return 0;
      bParitiesInverted = 0;
    }
  } else {
    for (int i = 0; i < numAtoms; i += 1) {
      nAtomNumberCanon1[i] = MAX_ATOMS + 1;
      nAtomNumberCanon2[i] = MAX_ATOMS + 1;
    }
  }
  if ((bParitiesInverted > 0 && !(mode == MAP_MODE_C2v || mode == MAP_MODE_S4)) ||
      (bParitiesInverted == 0 && !(mode == MAP_MODE_C2 || mode == MAP_MODE_STD))) return 0;
  for (int i = 0; i < numAtoms; i += 1) {
    if (nVisited1[i]) {
      nVisited1[i] = nCanonRank[nVisited1[i] - 1];
      nAtomNumberCanon1[nVisited1[i] - 1] = i;
    }
    if (nVisited2[i]) {
      nVisited2[i] = nCanonRank[nVisited2[i] - 1];
      nAtomNumberCanon2[nVisited2[i] - 1] = i;
    }
  }
  if (nCheckingMode == CHECKING_STEREOBOND) {
    if (nVisited1[prevSbNeigh] || nVisited2[prevSbNeigh]) {
      if (nVisited1[prevSbNeigh] != nVisited2[prevSbNeigh] || nCanonRank[prevSbNeigh] != nVisited2[prevSbNeigh])
        return 0;
      if (at[prevSbNeigh].valence + at[prevSbNeigh].num_H > 3) return 0;
      int i;
      int k = 0;
      for (i = 0; i < MAX_NUM_STEREO_BONDS && at[prevSbNeigh].stereo_bond_neighbor[i] &&
                  !(k = at[prevSbNeigh].stereo_bond_neighbor[i] - 1 == cur ? 1 : 0); i += 1);
      if (!k) return -1;
      k = at[prevSbNeigh].stereo_bond_ord[i];
      int numOtherNeigh = 0;
      for (i = 0; i < at[prevSbNeigh].valence && numOtherNeigh <= MAX_OTHER_NEIGH; i += 1) {
        if (i != k) otherNeigh[numOtherNeigh++] = at[prevSbNeigh].neighbor[i];
      }
      if (numOtherNeigh + at[prevSbNeigh].num_H > MAX_OTHER_NEIGH) return CT_STEREOCOUNT_ERR;
      for (i = 0; i < numOtherNeigh; i += 1) {
        k = otherNeigh[i];
        if (nVisited1[k] && nVisited1[k] != nCanonRank[k]) return 0;
        if (nVisited2[k] && nVisited2[k] != nCanonRank[k]) return 0;
      }
    }
  }
  if (nCheckingMode == CHECKING_STEREOCENTER) {
    int numOtherNeigh = 0;
    for (int i = 0; i < at[cur].valence && numOtherNeigh <= MAX_OTHER_NEIGH; i += 1) {
      const int nb = at[cur].neighbor[i];
      if (nb != next1 && nb != next2) otherNeigh[numOtherNeigh++] = nb;
    }
    if (numOtherNeigh + at[cur].num_H > MAX_OTHER_NEIGH) return CT_STEREOCOUNT_ERR;
    if (bParitiesInverted && at[cur].valence == MAX_NUM_STEREO_ATOM_NEIGH) {
      const int canonParity = getPermutationParity(at[cur], MAX_ATOMS + 1, nCanonRankP);
      const int p1 = getPermutationParity(at[cur], MAX_ATOMS + 1, nVisited1P);
      const int p2 = getPermutationParity(at[cur], MAX_ATOMS + 1, nVisited2P);
      if (p1 != p2) return 0;
      if (bParitiesInverted == 1 && p1 == canonParity) return 0;
      if (bParitiesInverted == -1) bParitiesInverted = p1 == canonParity ? 0 : 1;
    }
    if (!bParitiesInverted && !bCurRotated) {
      for (int i = 0; i < numOtherNeigh; i += 1) {
        const int k = otherNeigh[i];
        if (nVisited1[k] && nVisited1[k] != nCanonRank[k]) return 0;
        if (nVisited2[k] && nVisited2[k] != nCanonRank[k]) return 0;
      }
    }
  }
  // other stereo centres
  for (int i = 0; i < pCS.nLenLinearCTStereoCarb; i += 1) {
    const int r1 = LCTCarb[i].at_num;
    const int i01 = nAtomNumberCanon[r1 - 1];
    const int i11 = nAtomNumberCanon1[r1 - 1];
    const int i12 = nAtomNumberCanon2[r1 - 1];
    const bool s1 = i11 < numAtoms;
    const bool s2 = i12 < numAtoms;
    // C reads at[i11]/at[i12] here even when they are MAX_ATOMS+1 (out of bounds); the
    // value only matters when bParitiesInverted, in which case every atom was visited
    const bool bCurParityInv1 = bParitiesInverted && at[cur].nRingSystem == (s1 ? at[i11].nRingSystem : -1) &&
                                at[cur].nRingSystem == (s2 ? at[i12].nRingSystem : -1);
    if (!s1 && !s2) continue;
    if (nCheckingMode == CHECKING_STEREOCENTER) {
      const int c = (cur == i11 ? 1 : 0) + (cur == i12 ? 1 : 0);
      if (c == 2) continue;
      if (c == 1) return -1;
      if (cur == i01) return -1;
    }
    if (nNeighMode == NEIGH_MODE_RING) {
      if (i11 != i12 && !bCurParityInv1) return -1;
      if (!atChecked(at, i11).parity || !atChecked(at, i12).parity) return 0;
    }
    if (nNeighMode == NEIGH_MODE_CHAIN) {
      if ((s1 ? 1 : 0) + (s2 ? 1 : 0) != 1) return -1;
      if ((s1 && !at[i11].parity) || (s2 && !at[i12].parity)) return 0;
    }
    int parity = LCTCarb[i].parity;
    if (nNeighMode == ((NEIGH_MODE_RING && i11 != i01 && i12 != i01) ? 1 : 0) || nNeighMode == NEIGH_MODE_CHAIN) {
      int parity1 = s1 ? getStereoCenterParity(at, i11, nVisited1P) : PARITY_IMPOSSIBLE;
      int parity2 = s2 ? getStereoCenterParity(at, i12, nVisited2P) : PARITY_IMPOSSIBLE;
      if (!ATOM_PARITY_KNOWN(parity1) && !ATOM_PARITY_KNOWN(parity2)) return -1;
      if (s1 && s2) {
        if (bCurParityInv1) {
          const int p1o = getStereoCenterParity(at, i11, nCanonRankP);
          const int p2o = getStereoCenterParity(at, i12, nCanonRankP);
          if (i11 == i12 ||
              ((parity1 == p1o || parity2 == p2o || parity1 != parity2) && ATOM_PARITY_WELL_DEF(parity1)) ||
              ((parity1 != parity2 && !ATOM_PARITY_WELL_DEF(parity1)) || !ATOM_PARITY_WELL_DEF(parity2)))
            nNumDiff += 1;
        } else if (i11 != i12 || parity1 != parity2) {
          return -1;
        }
      }
      const int parity12 = s1 ? parity1 : parity2;
      if (ATOM_PARITY_WELL_DEF(parity) && parity == parity12) {
        if (nCheckingMode == CHECKING_STEREOCENTER && nNeighMode == NEIGH_MODE_RING) {
          if (nSymmRank[cur] == nSymmRank[i01]) nNumEqStereogenic += 1;
        }
      } else if (ATOM_PARITY_WELL_DEF(parity) && ATOM_PARITY_WELL_DEF(parity12)) {
        if (!bCurParityInv1) nNumInv += 1;
      } else {
        parity1 = parity == vABParityUnknown ? NOT_WELL_DEF_UNKN : parity == AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        parity2 =
            parity12 == vABParityUnknown ? NOT_WELL_DEF_UNKN : parity12 == AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        if (parity1 | parity2) notWellDefParities |= parity1 | parity2;
        else return -1;
      }
    } else if (i11 == i01 && i12 == i01) {
      if (!s1 || !s2) return -1;
      parity = getPermutationParity(at[i01], MAX_ATOMS + 1, nCanonRankP);
      const int p1 = getPermutationParity(at[i01], MAX_ATOMS + 1, nVisited1P);
      const int p2 = getPermutationParity(at[i01], MAX_ATOMS + 1, nVisited2P);
      if (parity != p1 || parity != p2) return 0;
    } else {
      return -1;
    }
  }
  if (bCurRotated || nNumDiff || nNumInv) return 0;
  // other stereo bonds
  for (int i = 0; i < pCS.nLenLinearCTStereoDble; i += 1) {
    const int r1 = LCTDble[i].at_num1;
    const int r2 = LCTDble[i].at_num2;
    const int i01 = nAtomNumberCanon[r1 - 1];
    const int i02 = nAtomNumberCanon[r2 - 1];
    const int i11 = nAtomNumberCanon1[r1 - 1];
    const int i12 = nAtomNumberCanon1[r2 - 1];
    const int i21 = nAtomNumberCanon2[r1 - 1];
    const int i22 = nAtomNumberCanon2[r2 - 1];
    const bool s1 = i11 < numAtoms && i12 < numAtoms;
    const bool s2 = i21 < numAtoms && i22 < numAtoms;
    if (!s1 && !s2) continue;
    if (nCheckingMode == CHECKING_STEREOBOND) {
      const int c = (((i11 == cur && i12 == prevSbNeigh) || (i12 == cur && i11 == prevSbNeigh)) ? 1 : 0) +
                    (((i21 == cur && i22 == prevSbNeigh) || (i22 == cur && i21 == prevSbNeigh)) ? 1 : 0);
      if (c == 2) continue;
      if (c == 1) return -1;
      if ((i01 == cur && i02 == prevSbNeigh) || (i02 == cur && i01 == prevSbNeigh)) return -1;
    }
    if (nNeighMode == NEIGH_MODE_RING) {
      if ((i11 != i21 || i12 != i22) && (i11 != i22 || i12 != i21)) return -1;
      atChecked(at, i11);
      if (getStereoNeighborPos(at, i11, i12) < 0) return 0;
    }
    if (nNeighMode == NEIGH_MODE_CHAIN) {
      if ((s1 ? 1 : 0) + (s2 ? 1 : 0) != 1) return -1;
      if ((s1 && getStereoNeighborPos(at, i11, i12) < 0) || (s2 && getStereoNeighborPos(at, i21, i22) < 0)) return 0;
    }
    int parity = LCTDble[i].parity;
    if ((nNeighMode == NEIGH_MODE_RING && (i11 != i01 || i12 != i02) && (i11 != i02 || i12 != i01)) ||
        nNeighMode == NEIGH_MODE_CHAIN) {
      int parity1 = s1 ? getStereoBondParity(at, i11, i12, nVisited1P) : PARITY_IMPOSSIBLE;
      int parity2 = s2 ? getStereoBondParity(at, i21, i22, nVisited2P) : PARITY_IMPOSSIBLE;
      if (!ATOM_PARITY_KNOWN(parity1) && !ATOM_PARITY_KNOWN(parity2)) return -1;
      if (s1 && s2 && (((i11 != i21 || i12 != i22) && (i11 != i22 || i12 != i21)) || parity1 != parity2)) return -1;
      const int parity12 = s1 ? parity1 : parity2;
      if (ATOM_PARITY_WELL_DEF(parity) && parity == parity12) {
        if (nCheckingMode == CHECKING_STEREOBOND && nNeighMode == NEIGH_MODE_RING) {
          if ((nSymmRank[cur] == nSymmRank[i01] && nSymmRank[prevSbNeigh] == nSymmRank[i02]) ||
              (nSymmRank[cur] == nSymmRank[i02] && nSymmRank[prevSbNeigh] == nSymmRank[i01]))
            nNumEqStereogenic += 1;
        }
      } else if (ATOM_PARITY_WELL_DEF(parity) && ATOM_PARITY_WELL_DEF(parity12)) {
        return 0;
      } else {
        parity1 = parity == vABParityUnknown ? NOT_WELL_DEF_UNKN : parity == AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        parity2 =
            parity12 == vABParityUnknown ? NOT_WELL_DEF_UNKN : parity12 == AB_PARITY_UNDF ? NOT_WELL_DEF_UNDF : 0;
        if (parity1 | parity2) notWellDefParities |= parity1 | parity2;
        else return -1;
      }
    } else {
      if (!s1 || !s2) return -1;
      int n1 = MAX_ATOMS + 1;
      int n2 = MAX_ATOMS + 1;
      for (int j = 0; j < MAX_NUM_STEREO_BOND_NEIGH && at[i01].stereo_bond_neighbor[j]; j += 1) {
        if (at[i01].stereo_bond_neighbor[j] == i02 + 1) {
          n1 = at[i01].neighbor[at[i01].stereo_bond_ord[j]];
          break;
        }
      }
      for (int j = 0; j < MAX_NUM_STEREO_BOND_NEIGH && at[i02].stereo_bond_neighbor[j]; j += 1) {
        if (at[i02].stereo_bond_neighbor[j] == i01 + 1) {
          n2 = at[i02].neighbor[at[i02].stereo_bond_ord[j]];
          break;
        }
      }
      if (n1 > MAX_ATOMS || n2 > MAX_ATOMS) return CT_REMOVE_STEREO_ERR;
      parity = getPermutationParity(at[i01], n1, nCanonRankP) + getPermutationParity(at[i02], n2, nCanonRankP);
      const int p1 = getPermutationParity(at[i01], n1, nVisited1P) + getPermutationParity(at[i02], n2, nVisited1P);
      const int p2 = getPermutationParity(at[i01], n1, nVisited2P) + getPermutationParity(at[i02], n2, nVisited2P);
      if (parity % 2 != p1 % 2 || p1 % 2 != p2 % 2) return 0;
    }
  }
  if (nNumEqStereogenic > 0) return 0;
  notWellDefParities |= COMP_STEREO_SUCCESS;
  return notWellDefParities;
}

inline int findDbleEntry(CanonStat& pCS, int nAtomRank1, int nAtomRank2) {
  for (int n = 0; n < pCS.nLenLinearCTStereoDble; n += 1) {
    const DbleEntry& e = (*pCS.LinearCTStereoDble)[n];
    if (e.at_num1 == nAtomRank1 && e.at_num2 == nAtomRank2) return n;
  }
  return -1;
}
inline int findCarbEntry(CanonStat& pCS, int nAtomRank1) {
  for (int n = 0; n < pCS.nLenLinearCTStereoCarb; n += 1)
    if ((*pCS.LinearCTStereoCarb)[n].at_num == nAtomRank1) return n;
  return -1;
}

// the work arrays of AllocateForNonStereoRemoval (RemoveCalculatedNonStereo's `w`)
struct NonStereoWork {
  U16 nAtomNumberCanon1, nAtomNumberCanon2;
  std::vector<U16> nl, nl1, nl2;
  U16 nVisited1, nVisited2;
  bool ringNlReady = false;
};

inline void ensureNonStereoRingNl(NonStereoWork& w, SpAtoms& at, int numAtoms, U16* nSymmRank, U16* nCanonRank) {
  if (!w.ringNlReady) {
    fillNeighListFromAt(w.nl1, at, numAtoms);
    fillNeighListFromAt(w.nl2, at, numAtoms);
    sortNeighListsBySymmAndCanonRank(numAtoms, w.nl1, nSymmRank, nCanonRank);
    sortNeighListsBySymmAndCanonRank(numAtoms, w.nl2, nSymmRank, nCanonRank);
    w.ringNlReady = true;
  }
}

/** RemoveCalculatedNonStereoBondParities (ichimap2.c). w = the work arrays of AllocateForNonStereoRemoval. */
inline int removeCalculatedNonStereoBondParities(SpAtoms& at, int numAtoms, int numAtTg, RankStack& stk1, int o1,
                                                 RankStack& stk2, int o2, U16* nTempRank,
                                                 std::vector<U16>& neighList, U16* nCanonRank, U16* nSymmRank,
                                                 U16* nAtomNumberCanon, NonStereoWork& w, CanonStat& pCS,
                                                 int vABParityUnknown) {
  int ret = 0;
  int retFailed = 0;
  int nNeighMode = NEIGH_MODE_CHAIN;
  int nNumEqRingNeigh = 0;
  Ints neigh = {0, 0, 0};
  for (;;) {
    for (int i1 = 0; i1 < numAtoms && !returnedError(retFailed); i1 += 1) {
      if (at[i1].valence != 3 || !at[i1].stereo_bond_neighbor[0]) continue;
      for (int n1 = 0, s2; n1 < MAX_NUM_STEREO_BONDS && !returnedError(retFailed) &&
                           (s2 = at[i1].stereo_bond_neighbor[n1]);
           n1 += 1) {
        if (!PARITY_CALCULATE(at[i1].stereo_bond_parity[n1]) && PARITY_WELL_DEF(at[i1].stereo_bond_parity[n1]))
          continue;
        const int opposite = s2 - 1;
        s2 = at[i1].neighbor[at[i1].stereo_bond_ord[n1]];
        int n = 0;
        for (int j = 1; j <= at[i1].valence; j += 1) if (w.nl[i1][j] != s2) neigh[n++] = w.nl[i1][j];
        if (n != 2) return CT_STEREOBOND_ERROR;
        if ((*nSymmRank)[neigh[0]] != (*nSymmRank)[neigh[1]]) continue;
        const bool bRingNeigh = at[neigh[0]].nRingSystem == at[neigh[1]].nRingSystem;
        std::vector<U16>* nl01;
        std::vector<U16>* nl02;
        U16* nSymmRank1;
        U16* nSymmRank2;
        if (nNeighMode == NEIGH_MODE_CHAIN) {
          if (bRingNeigh) {
            nNumEqRingNeigh += 1;
            continue;
          }
          nl01 = &w.nl;
          nl02 = &w.nl;
          nSymmRank1 = nSymmRank;
          nSymmRank2 = nSymmRank;
        } else {
          if (!bRingNeigh) continue;
          ensureNonStereoRingNl(w, at, numAtoms, nSymmRank, nCanonRank);
          const int bSymmNeigh = breakNeighborsTie(at, numAtoms, numAtTg, opposite, i1, neigh, 0, 1, 0, stk1, o1,
                                                   stk2, o2, nTempRank, neighList, nSymmRank, nCanonRank, w.nl1, w.nl2);
          if (bSymmNeigh <= 0) {
            if (retFailed > bSymmNeigh) retFailed = bSymmNeigh;
            continue;
          }
          nl01 = &w.nl1;
          nl02 = &w.nl2;
          nSymmRank1 = stk1[o1];
          nSymmRank2 = stk2[o2];
        }
        std::fill(w.nVisited1.begin(), w.nVisited1.end(), 0);
        std::fill(w.nVisited2.begin(), w.nVisited2.end(), 0);
        std::fill(w.nAtomNumberCanon1.begin(), w.nAtomNumberCanon1.end(), 0);
        std::fill(w.nAtomNumberCanon2.begin(), w.nAtomNumberCanon2.end(), 0);
        LengthRef st{1};
        w.nVisited1[i1] = i1 + 1;
        w.nVisited2[i1] = i1 + 1;
        w.nAtomNumberCanon1[i1] = 1;
        w.nAtomNumberCanon2[i1] = 1;
        Ints nAvoid = {i1, opposite};
        IntRef pInv{(nNeighMode == NEIGH_MODE_RING && IS_ALLENE_CHAIN(at[i1].stereo_bond_parity[n1]) &&
                     PARITY_CALCULATE(at[i1].stereo_bond_parity[n1]) &&
                     at[i1].nRingSystem == at[opposite].nRingSystem &&
                     at[opposite].valence == MAX_NUM_STEREO_BONDS)
                        ? -1
                        : 0};
        const int ret1 = createCheckSymmPaths(at, i1, neigh[0], i1, neigh[1], nAvoid, &w.nVisited1, &w.nVisited2,
                                              &w.nAtomNumberCanon1, &w.nAtomNumberCanon2, *nl01, *nl02, nSymmRank1,
                                              nSymmRank2, nCanonRank, st, pInv, 0);
        const int ret2 = calculatedPathsParitiesAreIdentical(
            at, numAtoms, nSymmRank, nCanonRank, nAtomNumberCanon, &w.nAtomNumberCanon1, &w.nAtomNumberCanon2,
            &w.nVisited1, &w.nVisited2, opposite, i1, neigh[0], neigh[1], nNeighMode, pInv.v, 0, pCS,
            vABParityUnknown);
        if (ret1 > 0) {
          if (ret2 > 0) {
            const int nAtomRank1 = std::max((*nCanonRank)[i1], (*nCanonRank)[opposite]);
            const int nAtomRank2 = std::min((*nCanonRank)[i1], (*nCanonRank)[opposite]);
            if (ret2 & (NOT_WELL_DEF_UNKN | NOT_WELL_DEF_UNDF)) {
              const int newParity = (ret2 & NOT_WELL_DEF_UNKN) ? vABParityUnknown : AB_PARITY_UNDF;
              if ((PARITY_ILL_DEF(at[i1].stereo_bond_parity[n1]) &&
                   PARITY_VAL(at[i1].stereo_bond_parity[n1]) > newParity) ||
                  PARITY_CALCULATE(at[i1].stereo_bond_parity[n1])) {
                setOneStereoBondIllDefParity(at, i1, n1, newParity);
                const int e = findDbleEntry(pCS, nAtomRank1, nAtomRank2);
                if (e < 0) return CT_STEREOCOUNT_ERR;
                (*pCS.LinearCTStereoDble)[e].parity = newParity;
                ret += 1;
              }
            } else {
              if (!removeOneStereoBond(at, i1, n1)) return CT_STEREOBOND_ERROR;
              n1 -= 1;
              const int e = findDbleEntry(pCS, nAtomRank1, nAtomRank2);
              if (e < 0) return CT_STEREOCOUNT_ERR;
              ctRemoveAt(*pCS.LinearCTStereoDble, e, pCS.nLenLinearCTStereoDble);
              pCS.nLenLinearCTStereoDble -= 1;
              ret += 1;
            }
          } else {
            if (!retFailed) retFailed = ret1 < 0 ? ret1 : ret2 < 0 ? ret2 : 0;
            if (!returnedError(retFailed)) {
              if (returnedError(ret1)) retFailed = ret1;
              else if (returnedError(ret2)) retFailed = ret2;
            }
          }
        }
      }
    }
    if (nNeighMode == NEIGH_MODE_CHAIN && nNumEqRingNeigh && !returnedError(retFailed)) {
      nNeighMode = NEIGH_MODE_RING;
      continue;
    }
    break;
  }
  return returnedError(retFailed) ? retFailed : retFailed ? -(retFailed + 1) : ret;
}

/** RemoveCalculatedNonStereoCenterParities (ichimap2.c), CHECK_C2v_S4_SYMM = 0. */
inline int removeCalculatedNonStereoCenterParities(SpAtoms& at, int numAtoms, int numAtTg, RankStack& stk1, int o1,
                                                   RankStack& stk2, int o2, U16* nTempRank,
                                                   std::vector<U16>& neighList, U16* nCanonRank, U16* nSymmRank,
                                                   U16* nAtomNumberCanon, NonStereoWork& w, CanonStat& pCS,
                                                   int vABParityUnknown) {
  int ret = 0;
  int retFailed = 0;
  int nNeighMode = NEIGH_MODE_CHAIN;
  int nNumEqRingNeigh = 0;
  Ints neigh = {0, 0, 0, 0};
  for (;;) {
    for (int i = 0; i < numAtoms && !returnedError(retFailed); i += 1) {
      if (!at[i].parity || at[i].stereo_bond_neighbor[0]) continue;
      if (at[i].valence > MAX_NUM_STEREO_ATOM_NEIGH) continue;
      if (!PARITY_CALCULATE(at[i].stereo_atom_parity) && !PARITY_ILL_DEF(at[i].stereo_atom_parity)) continue;
      for (int j = 0; j < at[i].valence; j += 1) neigh[j] = w.nl[i][j + 1];
      const int maxMode = MAP_MODE_STD;
      for (int j = 0; j < at[i].valence && at[i].parity && !returnedError(retFailed); j += 1) {
        for (int k = j + 1; k < at[i].valence && at[i].parity && !returnedError(retFailed); k += 1) {
          for (int mode = 0; mode <= maxMode && at[i].parity && !returnedError(retFailed); mode += 1) {
            if ((*nSymmRank)[neigh[j]] != (*nSymmRank)[neigh[k]]) continue;
            const bool bRingNeigh = at[neigh[j]].nRingSystem == at[neigh[k]].nRingSystem;
            std::vector<U16>* nl01;
            std::vector<U16>* nl02;
            U16* nSymmRank1;
            U16* nSymmRank2;
            if (nNeighMode == NEIGH_MODE_CHAIN) {
              if (bRingNeigh) {
                nNumEqRingNeigh += 1;
                continue;
              }
              nl01 = &w.nl;
              nl02 = &w.nl;
              nSymmRank1 = nSymmRank;
              nSymmRank2 = nSymmRank;
            } else {
              if (!bRingNeigh) continue;
              ensureNonStereoRingNl(w, at, numAtoms, nSymmRank, nCanonRank);
              const int bSymmNeigh =
                  breakNeighborsTie(at, numAtoms, numAtTg, MAX_ATOMS + 1, i, neigh, j, k, mode, stk1, o1, stk2, o2,
                                    nTempRank, neighList, nSymmRank, nCanonRank, w.nl1, w.nl2);
              if (bSymmNeigh <= 0) {
                if (retFailed > bSymmNeigh) retFailed = bSymmNeigh;
                continue;
              }
              nl01 = &w.nl1;
              nl02 = &w.nl2;
              nSymmRank1 = stk1[o1];
              nSymmRank2 = stk2[o2];
            }
            std::fill(w.nVisited1.begin(), w.nVisited1.end(), 0);
            std::fill(w.nVisited2.begin(), w.nVisited2.end(), 0);
            std::fill(w.nAtomNumberCanon1.begin(), w.nAtomNumberCanon1.end(), 0);
            std::fill(w.nAtomNumberCanon2.begin(), w.nAtomNumberCanon2.end(), 0);
            LengthRef st{1};
            w.nVisited1[i] = i + 1;
            w.nVisited2[i] = i + 1;
            w.nAtomNumberCanon1[i] = 1;
            w.nAtomNumberCanon2[i] = 1;
            Ints nAvoid = {i, MAX_ATOMS + 1};
            IntRef pInv{mode == MAP_MODE_C2v || mode == MAP_MODE_S4 ? -1 : 0};
            const int ret1 = createCheckSymmPaths(at, i, neigh[j], i, neigh[k], nAvoid, &w.nVisited1, &w.nVisited2,
                                                  &w.nAtomNumberCanon1, &w.nAtomNumberCanon2, *nl01, *nl02,
                                                  nSymmRank1, nSymmRank2, nCanonRank, st, pInv, mode);
            const int ret2 = calculatedPathsParitiesAreIdentical(
                at, numAtoms, nSymmRank, nCanonRank, nAtomNumberCanon, &w.nAtomNumberCanon1, &w.nAtomNumberCanon2,
                &w.nVisited1, &w.nVisited2, MAX_ATOMS, i, neigh[j], neigh[k], nNeighMode, pInv.v, mode, pCS,
                vABParityUnknown);
            if (ret1 > 0) {
              if (ret2 > 0) {
                if (ret2 & (NOT_WELL_DEF_UNKN | NOT_WELL_DEF_UNDF)) {
                  const int newParity = (ret2 & NOT_WELL_DEF_UNKN) ? vABParityUnknown : AB_PARITY_UNDF;
                  if ((PARITY_ILL_DEF(at[i].stereo_atom_parity) && PARITY_VAL(at[i].stereo_atom_parity) > newParity) ||
                      PARITY_CALCULATE(at[i].stereo_atom_parity)) {
                    at[i].stereo_atom_parity =
                        (at[i].stereo_atom_parity ^ PARITY_VAL(at[i].stereo_atom_parity)) | PARITY_VAL(newParity);
                    at[i].parity = PARITY_VAL(newParity);
                    const int e = findCarbEntry(pCS, (*nCanonRank)[i]);
                    if (e < 0) return CT_STEREOCOUNT_ERR;
                    (*pCS.LinearCTStereoCarb)[e].parity = PARITY_VAL(newParity);
                    ret += 1;
                  }
                } else {
                  if (at[i].stereo_atom_parity & KNOWN_PARITIES_EQL) {
                    const int eqRank = pCS.nSymmRank[i];
                    for (int jj = 0; jj < numAtoms; jj += 1) {
                      if (pCS.nSymmRank[jj] == eqRank) at[jj].stereo_atom_parity &= ~KNOWN_PARITIES_EQL;
                    }
                  }
                  removeOneStereoCenter(at, i);
                  const int e = findCarbEntry(pCS, (*nCanonRank)[i]);
                  if (e < 0) return CT_STEREOCOUNT_ERR;
                  ctRemoveAt(*pCS.LinearCTStereoCarb, e, pCS.nLenLinearCTStereoCarb);
                  pCS.nLenLinearCTStereoCarb -= 1;
                  ret += 1;
                }
              } else {
                if (!retFailed) {
                  if (ret1 < 0) retFailed = ret1;
                  else if (ret2 < 0) retFailed = ret2;
                }
                if (!returnedError(retFailed)) {
                  if (returnedError(ret1)) retFailed = ret1;
                  else if (returnedError(ret2)) retFailed = ret2;
                }
              }
            }
          }
        }
      }
    }
    if (nNeighMode == NEIGH_MODE_CHAIN && nNumEqRingNeigh && !returnedError(retFailed)) {
      nNeighMode = NEIGH_MODE_RING;
      continue;
    }
    break;
  }
  return returnedError(retFailed) ? retFailed : retFailed ? -(ret + 1) : ret;
}

/** RemoveCalculatedNonStereo (ichimap2.c). */
inline int removeCalculatedNonStereo(SpAtoms& at, int numAtoms, int numAtTg, RankStack& stk1, int o1, RankStack& stk2,
                                     int o2, U16* nTempRank, std::vector<U16>& neighList, U16* nSymmRank,
                                     U16* nCanonRank, U16* nAtomNumberCanon, CanonStat& pCS, int vABParityUnknown,
                                     NonStereoWork* work = nullptr) {
  NonStereoWork localW;
  NonStereoWork& w = work ? *work : localW;
  if ((int)w.nAtomNumberCanon1.size() != numAtoms) w.nAtomNumberCanon1.resize(numAtoms);
  if ((int)w.nAtomNumberCanon2.size() != numAtoms) w.nAtomNumberCanon2.resize(numAtoms);
  if ((int)w.nVisited1.size() != numAtoms) w.nVisited1.resize(numAtoms);
  if ((int)w.nVisited2.size() != numAtoms) w.nVisited2.resize(numAtoms);
  fillNeighListFromAt(w.nl, at, numAtoms);
  sortNeighListsBySymmAndCanonRank(numAtoms, w.nl, nSymmRank, nCanonRank);
  w.ringNlReady = false;
  int nTotRemoved = 0;
  int ret = 0;
  int ret1 = 0;
  int ret2 = 0;
  int nNumRemoved;
  do {
    nNumRemoved = 0;
    ret = removeCalculatedNonStereoBondParities(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList,
                                                nCanonRank, nSymmRank, nAtomNumberCanon, w, pCS, vABParityUnknown);
    if (returnedError(ret)) return ret;
    if (ret < 0) {
      if (ret < ret1) ret1 = ret;
      ret = -(ret + 1);
    }
    nNumRemoved += ret;
    ret = removeCalculatedNonStereoCenterParities(at, numAtoms, numAtTg, stk1, o1, stk2, o2, nTempRank, neighList,
                                                  nCanonRank, nSymmRank, nAtomNumberCanon, w, pCS, vABParityUnknown);
    if (returnedError(ret)) return ret;
    if (ret < 0) {
      if (ret < ret2) ret2 = ret;
      ret = -(ret + 1);
    }
    nNumRemoved += ret;
    nTotRemoved += nNumRemoved;
  } while (nNumRemoved);
  if (!returnedError(ret1) && !returnedError(ret2)) {
    ret = std::min(ret1, ret2);
    ret = ret >= 0 ? nTotRemoved : -(1 + nTotRemoved);
  }
  return ret;
}

}  // namespace lf::chem::inchi::detail
namespace lf::chem::inchi::detail {

/* ---------------------------------------------------- ichimap1.c */

constexpr int STEREO_AT_MARK = 8;
constexpr int BEST_PARITY = 1;   // CT_SMALLEST
constexpr int WORSE_PARITY = 2;

// later in this chunk (mutual recursion)
inline int mapStereoAtoms4(const MapCtx& X, RankStack& s1, int o1, RankStack& s2, int o2, int nNumMappedRanksInput,
                           int nNumMappedAtoms);

/** All_SC_Same (ichimap1.c). r1/r2 = the "from"/"to" rank stack levels {r: ranks, a: atom numbers}. */
inline int allSCSame(int canonRank1, Lv lv1, Lv lv2, U16* nAtomNumberCanonFrom, SpAtoms& at) {
  const int n1 = (*nAtomNumberCanonFrom)[canonRank1 - 1];
  const int r1 = (*lv1.r)[n1];
  const int iMax1 = r1;
  int bFound = 0;
  int stereoAtomParity = -1;
  int s1;
  for (int i1 = 1; i1 <= iMax1 && r1 == (*lv2.r)[s1 = (*lv2.a)[iMax1 - i1]]; i1 += 1) {
    if (at[s1].stereo_bond_neighbor[0]) {
      bFound = 0;
      break;
    } else if (i1 == 1) {
      stereoAtomParity = PARITY_VAL(at[s1].stereo_atom_parity);
      if (!ATOM_PARITY_KNOWN(stereoAtomParity)) {
        bFound = 0;
        break;
      }
    } else if (stereoAtomParity != PARITY_VAL(at[s1].stereo_atom_parity)) {
      bFound = 0;
      break;
    }
    bFound += 1;
  }
  return bFound;
}

/** Next_SC_At_CanonRank2; st = {canon_rank1, canon_rank1_min, bFirstTime}. */
inline int nextSCAtCanonRank2(SbState& st, I8* bAtomUsedForStereo, Lv lv1, Lv lv2, U16* nAtomNumberCanonFrom,
                              int numAtoms) {
  int inp = st.canon_rank1;
  if (inp < st.canon_rank1_min) inp = st.canon_rank1_min;
  else if (inp < 1) inp = 1;
  else inp += 1;
  int cr1 = inp;
  int bFound = 0;
  while (cr1 <= numAtoms) {
    const int n1 = (*nAtomNumberCanonFrom)[cr1 - 1];
    const int r1 = (*lv1.r)[n1];
    const int iMax1 = r1;
    int s1;
    for (int i1 = 1; i1 <= iMax1 && r1 == (*lv2.r)[s1 = (*lv2.a)[iMax1 - i1]]; i1 += 1) {
      if ((*bAtomUsedForStereo)[s1] == STEREO_AT_MARK) {
        bFound = 1;
        break;
      }
    }
    if (bFound) {
      if (st.bFirstTime) {
        st.canon_rank1_min = cr1;
        st.bFirstTime = 0;
      }
      break;
    }
    cr1 += 1;
  }
  if (bFound) {
    st.canon_rank1 = cr1;
    return 1;
  }
  return 0;
}

// d1/d2 may be null, as in the JS
inline int compareLinCtStereoDble(const std::vector<DbleEntry>* d1, int len1, const std::vector<DbleEntry>* d2,
                                  int len2) {
  int ret = 0;
  if (d1 && d2) {
    const int num = std::min(len1, len2);
    for (int i = 0; i < num; i += 1) {
      if ((ret = (*d1)[i].at_num1 - (*d2)[i].at_num1)) break;
      if ((ret = (*d1)[i].at_num2 - (*d2)[i].at_num2)) break;
      if ((ret = (*d1)[i].parity - (*d2)[i].parity)) break;
    }
    if (!ret) ret = len1 - len2;
  } else if (d1 && len1 > 0) {
    ret = 1;
  } else if (d2 && len2 > 0) {
    ret = -1;
  }
  return ret;
}

inline int compareLinCtStereoCarb(const std::vector<CarbEntry>* c1, int len1, const std::vector<CarbEntry>* c2,
                                  int len2) {
  int ret = 0;
  if (c1 && c2) {
    const int num = std::min(len1, len2);
    for (int i = 0; i < num; i += 1) {
      if ((ret = (*c1)[i].at_num - (*c2)[i].at_num)) break;
      if ((ret = (*c1)[i].parity - (*c2)[i].parity)) break;
    }
    if (!ret) ret = len1 - len2;
  } else if (c1 && len1 > 0) {
    ret = 1;
  } else if (c2 && len2 > 0) {
    ret = -1;
  }
  return ret;
}

inline int compareLinCtStereo(const std::vector<DbleEntry>* d1, int ld1, const std::vector<CarbEntry>* c1, int lc1,
                              const std::vector<DbleEntry>* d2, int ld2, const std::vector<CarbEntry>* c2, int lc2) {
  int ret = compareLinCtStereoDble(d1, ld1, d2, ld2);
  if (!ret) ret = compareLinCtStereoCarb(c1, lc1, c2, lc2);
  return ret;
}

inline int compareLinCtStereoAtomToValues(const CarbEntry& e, int atRankCanon1, int parity) {
  if (e.at_num > atRankCanon1) return 1;
  if (e.at_num != atRankCanon1) return -1;
  if (e.parity > parity) return 1;
  if (e.parity != parity) return -1;
  return 0;
}

inline int compareLinCtStereoDoubleToValues(const DbleEntry& e, int r1, int r2, int bondParity) {
  if (e.at_num1 > r1) return 1;
  if (e.at_num1 != r1) return -1;
  if (e.at_num2 > r2) return 1;
  if (e.at_num2 != r2) return -1;
  if (e.parity > bondParity) return 1;
  if (e.parity != bondParity) return -1;
  return 0;
}

/** bUniqueAtNbrFromMappingRank: the atom with this mapping rank if it is not tied. */
inline int uniqueAtNbrFromMappingRank(Lv lv, int nAtRank) {
  const int r = nAtRank - 1;
  const int i = (*lv.a)[r];
  if (nAtRank == (*lv.r)[i] && (!r || nAtRank != (*lv.r)[(*lv.a)[r - 1]])) return i;
  return -1;
}

/** All_SB_Same (ichimap1.c). */
inline int allSBSame(int canonRank1, int canonRank2, Lv lv1, Lv lv2, U16* nAtomNumberCanonFrom, SpAtoms& at) {
  int n1 = (*nAtomNumberCanonFrom)[canonRank1 - 1];
  const int n2 = (*nAtomNumberCanonFrom)[canonRank2 - 1];
  const int r1 = (*lv1.r)[n1];
  const int r2 = (*lv1.r)[n2];
  const int iMax1 = r1;
  int s1 = 0;
  int s2 = 0;
  int k1 = 0;
  int bNotFound = 1;
  for (int i1 = 1; i1 <= iMax1 && r1 == (*lv2.r)[s1 = (*lv2.a)[iMax1 - i1]]; i1 += 1) {
    bNotFound = 1;
    for (k1 = 0, s2 = 0; k1 < MAX_NUM_STEREO_BONDS && (s2 = at[s1].stereo_bond_neighbor[k1]) &&
         (bNotFound = r2 != (*lv2.r)[--s2] ? 1 : 0); k1 += 1);
    if (!bNotFound) break;
  }
  if (bNotFound) return -1;
  int k2;
  int m = 0;
  for (k2 = 0; k2 < MAX_NUM_STEREO_BONDS && (m = at[s2].stereo_bond_neighbor[k2]) && m - 1 != s1; k2 += 1);
  if (m - 1 != s1) return -1;
  const int stereoBondParity = at[s1].stereo_bond_parity[k1];
  if (!PARITY_KNOWN(stereoBondParity)) return 0;
  const int cumuleneLen = BOND_CHAIN_LEN(stereoBondParity);
  const int rNeigh1 = (*lv2.r)[at[s1].neighbor[at[s1].stereo_bond_ord[k1]]];
  const int rNeigh2 = (*lv2.r)[at[s2].neighbor[at[s2].stereo_bond_ord[k2]]];
  int numEqual = 0;
  int i1;
  for (int ss1 = 1; ss1 <= iMax1 && r1 == (*lv2.r)[i1 = (*lv2.a)[iMax1 - ss1]]; ss1 += 1) {
    for (int k = 0; k < at[i1].valence; k += 1) {
      n1 = at[i1].neighbor[k];
      if (rNeigh1 != (*lv2.r)[n1]) continue;
      int i2;
      if (cumuleneLen) {
        int prev = i1;
        int len;
        int next = n1;
        for (len = 0; len < cumuleneLen; len += 1) {
          if (at[next].valence == 2 && !at[next].num_H) {
            const int j = at[next].neighbor[0] == prev ? 1 : 0;
            prev = next;
            next = at[next].neighbor[j];
          } else {
            break;
          }
        }
        if (len != cumuleneLen || r2 != (*lv2.r)[next] || rNeigh2 != (*lv2.r)[prev]) continue;
        i2 = next;
      } else {
        i2 = n1;
      }
      int kk1;
      for (kk1 = 0; kk1 < MAX_NUM_STEREO_BONDS && (m = at[i1].stereo_bond_neighbor[kk1]) && m - 1 != i2; kk1 += 1);
      if (m - 1 != i2) return 0;
      int kk2;
      for (kk2 = 0; kk2 < MAX_NUM_STEREO_BONDS && (m = at[i2].stereo_bond_neighbor[kk2]) && m - 1 != i1; kk2 += 1);
      if (m - 1 != i1) return 0;
      if (at[i1].stereo_bond_parity[kk1] != at[i2].stereo_bond_parity[kk2]) return -1;
      if (stereoBondParity != at[i1].stereo_bond_parity[kk1]) return 0;
      numEqual += 1;
    }
  }
  return numEqual;
}

/** Next_SB_At_CanonRanks2; st = {canon_rank1, canon_rank2, canon_rank1_min, canon_rank2_min, bFirstTime}. */
inline int nextSBAtCanonRanks2(SbState& st, I8* bAtomUsedForStereo, Lv lv1, Lv lv2, U16* nCanonRankFrom,
                               U16* nAtomNumberCanonFrom, SpAtoms& at, int numAtoms, int bAllene) {
  int inp1 = st.canon_rank1;
  int inp2 = st.canon_rank2;
  if (inp1 < st.canon_rank1_min || (inp1 == st.canon_rank1_min && inp2 < st.canon_rank2_min)) {
    inp1 = st.canon_rank1_min;
    inp2 = st.canon_rank2_min;
  } else if (inp1 < 2) {
    inp1 = 2;
    inp2 = 0;
  }
  int cr1 = inp1;
  int cr2 = numAtoms;
  while (cr1 <= numAtoms) {
    cr2 = cr1;
    const int n1 = (*nAtomNumberCanonFrom)[cr1 - 1];
    const int r1 = (*lv1.r)[n1];
    const int iMax1 = r1;
    int s1;
    for (int i1 = 1; i1 <= iMax1 && r1 == (*lv2.r)[s1 = (*lv2.a)[iMax1 - i1]]; i1 += 1) {
      if ((*bAtomUsedForStereo)[s1] && (*bAtomUsedForStereo)[s1] < STEREO_AT_MARK) {
        for (int k = 0, s2; k < MAX_NUM_STEREO_BONDS && (s2 = at[s1].stereo_bond_neighbor[k]); k += 1) {
          if ((*bAtomUsedForStereo)[--s2]) {
            const int cumuleneLen = BOND_CHAIN_LEN(at[s1].stereo_bond_parity[k]);
            if ((cumuleneLen % 2 && !bAllene) || (!(cumuleneLen % 2) && bAllene)) continue;
            const int r2 = (*lv2.r)[s2];
            const int iMax2 = r2;
            int n2;
            for (int i2 = 1; i2 <= iMax2 && r2 == (*lv1.r)[n2 = (*lv1.a)[iMax2 - i2]]; i2 += 1) {
              int m;
              if (cumuleneLen) {
                for (m = 0; m < at[n1].valence; m += 1) {
                  int prev = n1;
                  int len;
                  int next = at[n1].neighbor[m];
                  for (len = 0; len < cumuleneLen; len += 1) {
                    if (at[next].valence == 2 && !at[next].num_H) {
                      const int j = at[next].neighbor[0] == prev ? 1 : 0;
                      prev = next;
                      next = at[next].neighbor[j];
                    } else {
                      break;
                    }
                  }
                  if (len == cumuleneLen && n2 == next) break;
                }
              } else {
                for (m = 0; m < at[n1].valence && n2 != at[n1].neighbor[m]; m += 1);
              }
              if (m < at[n1].valence && (*nCanonRankFrom)[n2] < cr2 && (*nCanonRankFrom)[n2] > inp2) {
                cr2 = (*nCanonRankFrom)[n2];
              }
            }
          }
        }
      }
    }
    if (cr2 >= cr1) {
      cr1 += 1;
      inp2 = 0;
    } else {
      if (st.bFirstTime) {
        st.canon_rank1_min = cr1;
        st.canon_rank2_min = cr2;
        st.bFirstTime = 0;
      }
      break;
    }
  }
  if (cr1 > cr2 && cr1 <= numAtoms) {
    st.canon_rank1 = cr1;
    st.canon_rank2 = cr2;
    return 1;
  }
  return 0;
}

/** NextStereoParity2Test (ichimap1.c); p = {stereo_bond_parity, sb_parity_calc}. */
inline int nextStereoParity2Test(ParityTest& p, int nNumBest, int nNumWorse, int nNumUnkn, int nNumUndf,
                                 int nNumCalc, int vABParityUnknown) {
  for (;;) {
    switch (p.stereo_bond_parity) {
      case BEST_PARITY:
        switch (p.sb_parity_calc) {
          case 0:
            p.stereo_bond_parity = WORSE_PARITY;
            if (!nNumWorse) continue;
            break;
          case BEST_PARITY:
            p.sb_parity_calc = WORSE_PARITY;
            if (!nNumBest) continue;
            break;
          case WORSE_PARITY:
            p.stereo_bond_parity = WORSE_PARITY;
            if (!nNumCalc) continue;
            break;
          default:
            break;
        }
        break;
      case WORSE_PARITY:
        switch (p.sb_parity_calc) {
          case 0:
            p.stereo_bond_parity = vABParityUnknown;
            if (!nNumUnkn) continue;
            break;
          case BEST_PARITY:
            return CT_STEREOCOUNT_ERR;
          case WORSE_PARITY:
            p.sb_parity_calc = 0;
            if (!nNumWorse) continue;
            break;
          default:
            break;
        }
        break;
      case AB_PARITY_UNKN:
        if (p.sb_parity_calc) return CT_STEREOCOUNT_ERR;
        p.stereo_bond_parity = AB_PARITY_UNDF;
        if (!nNumUndf) return 1;
        break;
      case AB_PARITY_UNDF:
        if (p.sb_parity_calc) return CT_STEREOCOUNT_ERR;
        return 1;
      default:
        break;
    }
    return 0;
  }
}

inline void setUseAtomForStereo(I8* bAtomUsedForStereo, SpAtoms& at, int numAtoms) {
  std::fill(bAtomUsedForStereo->begin(), bAtomUsedForStereo->begin() + numAtoms, (int8_t)0);
  for (int i = 0; i < numAtoms; i += 1) {
    if (at[i].parity) {
      int k;
      for (k = 0; k < MAX_NUM_STEREO_BONDS && at[i].stereo_bond_neighbor[k]; k += 1);
      (*bAtomUsedForStereo)[i] = (int8_t)(k ? k : STEREO_AT_MARK);
    }
  }
}

/* CUR_TREE (ichimap1.c): segments <rank><atom>...<atom><length>. `ct.tree` null in the JS is !hasTree. */
inline int curTreeAlloc(CurTree& ct, int numAtoms) {
  if (ct.hasTree && ct.max_len > 0 && !(ct.max_len % numAtoms)) {
    ct.cur_len = 0;
    ct.incr_len = numAtoms;
    std::fill(ct.tree.begin(), ct.tree.end(), (uint16_t)0);
    return 0;
  }
  ct.tree.assign(numAtoms, 0);
  ct.hasTree = true;
  ct.incr_len = ct.max_len = numAtoms;
  ct.cur_len = 0;
  return 0;
}
inline int curTreeReAlloc(CurTree& ct) {
  if (ct.hasTree && ct.max_len > 0 && ct.incr_len > 0) {
    U16 t(ct.max_len + ct.incr_len);
    std::copy(ct.tree.begin(), ct.tree.begin() + ct.cur_len, t.begin());
    ct.tree = t;
    ct.max_len += ct.incr_len;
    return 0;
  }
  return -1;
}
inline int curTreeAddRank(CurTree* ct, int rank) {
  if (!ct) return -1;
  if (ct->cur_len + 2 > ct->max_len && curTreeReAlloc(*ct)) return -1;
  ct->tree[ct->cur_len++] = (uint16_t)rank;
  ct->tree[ct->cur_len++] = 1;
  return 0;
}
inline int curTreeIsLastRank(CurTree* ct, int rank) {
  if (ct && ct->cur_len > 0) {
    int rankPos = ct->cur_len - 1;
    rankPos -= ct->tree[rankPos];
    if (rankPos >= 0) return rank == ct->tree[rankPos] ? 1 : 0;
  }
  return 0;
}
inline int curTreeRemoveLastRank(CurTree* ct) {
  if (ct && ct->cur_len > 0) {
    ct->cur_len -= ct->tree[ct->cur_len - 1] + 1;
    if (ct->cur_len >= 0) return 0;
  }
  return -1;
}
inline int curTreeRemoveLastRankIfNoAtoms(CurTree* ct) {
  if (ct && ct->hasTree && ct->cur_len >= 2) {
    if (ct->tree[ct->cur_len - 1] == 1) return curTreeRemoveLastRank(ct);
    return 1;
  }
  return -1;
}
inline int curTreeAddAtom(CurTree* ct, int atNo) {
  if (!ct) return -1;
  if (ct->cur_len + 1 > ct->max_len && curTreeReAlloc(*ct)) return -1;
  if (ct->cur_len > 0) {
    const int newLen = (ct->tree[--ct->cur_len] + 1) & 0xffff;
    ct->tree[ct->cur_len++] = (uint16_t)atNo;
    ct->tree[ct->cur_len++] = (uint16_t)newLen;
    return 0;
  }
  return -1;
}
inline void curTreeKeepLastAtomsOnly(CurTree* ct, int tpos, int shift) {
  int curLengthPos;
  if (ct && ct->hasTree && (curLengthPos = ct->cur_len - shift) > tpos) {
    const int segLen = ct->tree[curLengthPos];
    if (segLen > 2) {
      ct->cur_len -= segLen - 2;
      // tree.copyWithin(target, start, end)
      const int target = curLengthPos - segLen + 1;
      const int start = curLengthPos - 1;
      const int end = std::min((int)ct->tree.size(), curLengthPos - 1 + shift + 1);
      if (end > start) {
        U16 tmp(ct->tree.begin() + start, ct->tree.begin() + end);
        for (int q = 0; q < (int)tmp.size() && target + q < (int)ct->tree.size(); q += 1) ct->tree[target + q] = tmp[q];
      }
      ct->tree[ct->cur_len - shift] = 2;
      shift += 3;
    } else {
      shift += segLen + 1;
    }
    curTreeKeepLastAtomsOnly(ct, tpos, shift);
  }
}
inline int curTreeRemoveIfLastAtom(CurTree* ct, int atNo) {
  if (ct && ct->hasTree && ct->cur_len > 2) {
    const int len = ct->tree[ct->cur_len - 1];
    if (len >= 2 && ct->tree[ct->cur_len - 2] == atNo) {
      ct->tree[--ct->cur_len - 1] = (uint16_t)(len - 1);
      return 0;
    }
    return 1;
  }
  return -1;
}
inline int curTreeGetPos(CurTree* ct) { return ct ? ct->cur_len : -1; }
inline int curTreeSetPos(CurTree* ct, int len) {
  if (ct) {
    ct->cur_len = len;
    return 0;
  }
  return -1;
}
inline int curTreeIsLastAtomEqu(CurTree* ct, int atNo, U16* nSymmStereo) {
  if (ct && ct->hasTree && nSymmStereo && ct->cur_len > 1) {
    const int nEq = (*nSymmStereo)[atNo];
    const int end = ct->cur_len - 1;
    for (int len = ct->tree[end] - 1; len > 0; len -= 1) {
      if ((*nSymmStereo)[ct->tree[end - len]] == nEq) return 1;
    }
    return 0;
  }
  return -1;
}

/* ---------------------------------------------------- ichimap4.c */

constexpr int SB_DEPTH = 6;
inline void copyDble(DbleEntry& to, const DbleEntry& from) {
  to.at_num1 = from.at_num1;
  to.at_num2 = from.at_num2;
  to.parity = from.parity;
}
inline void copyCarb(CarbEntry& to, const CarbEntry& from) {
  to.at_num = from.at_num;
  to.parity = from.parity;
}

/** BreakAllTies (ichisort.c). */
inline int breakAllTies(int numAtoms, int numMax, RankStack& stk, int o, std::vector<U16>& neighList, U16* nTempRank) {
  U16* nPrevRank = stk[o];
  U16* nPrevAtomNumber = stk[o + 1];
  if (!stk[o + 2]) stk.alloc(o + 2, numMax);
  if (!stk[o + 3]) stk.alloc(o + 3, numMax);
  U16* nNewRank = stk[o + 2];
  U16* nNewAtomNumber = stk[o + 3];
  int nNumRanks = 1;
  int nRet = 0;
  std::copy(nPrevAtomNumber->begin(), nPrevAtomNumber->begin() + numAtoms, nNewAtomNumber->begin());
  std::copy(nPrevRank->begin(), nPrevRank->begin() + numAtoms, nNewRank->begin());
  for (int i = 1; i < numAtoms; i += 1) {
    if ((*nNewRank)[(*nNewAtomNumber)[i - 1]] == (*nNewRank)[(*nNewAtomNumber)[i]]) {
      (*nNewRank)[(*nNewAtomNumber)[i - 1]] = (uint16_t)i;
      nNumRanks = differentiateRanks2Alt(numAtoms, neighList, nNumRanks, nNewRank, nTempRank, nNewAtomNumber);
      nRet += 1;
    }
  }
  return nRet;
}

/** The arguments map_stereo_bonds4 / map_stereo_atoms4 pass down unchanged. */
inline MapCtx mapCtx(SpAtoms& at, int numAtoms, int numAtTg, int numMax, U16* nCanonRankFrom,
                     U16* nAtomNumberCanonFrom, U16* nCanonRankTo, U16* nSymmRank, U16* nTempRank, U16* nSymmStereo,
                     std::vector<U16>& neighList, CanonStat& pCS, CurTree* curTree, int vABParityUnknown) {
  MapCtx X;
  X.at = &at;
  X.numAtoms = numAtoms;
  X.numAtTg = numAtTg;
  X.numMax = numMax;
  X.nCanonRankFrom = nCanonRankFrom;
  X.nAtomNumberCanonFrom = nAtomNumberCanonFrom;
  X.nCanonRankTo = nCanonRankTo;
  X.nSymmRank = nSymmRank;
  X.nTempRank = nTempRank;
  X.nSymmStereo = nSymmStereo;
  X.neighList = &neighList;
  X.pCS = &pCS;
  X.curTree = curTree;
  X.vABParityUnknown = vABParityUnknown;
  return X;
}

/** map_stereo_bonds4 (ichimap4.c). */
inline int mapStereoBonds4(const MapCtx& X, int bAllene, RankStack& s1, int o1, RankStack& s2, int o2,
                           int nNumMappedRanksInput, int nNumMappedBonds) {
  SpAtoms& at = *X.at;
  const int numAtoms = X.numAtoms, numAtTg = X.numAtTg, numMax = X.numMax;
  U16* nCanonRankFrom = X.nCanonRankFrom;
  U16* nAtomNumberCanonFrom = X.nAtomNumberCanonFrom;
  U16* nSymmStereo = X.nSymmStereo;
  std::vector<U16>& neighList = *X.neighList;
  CanonStat& pCS = *X.pCS;
  CurTree* ct = X.curTree;
  int nTotSuccess = 0;
  DbleEntry prevBond;
  int tpos1 = curTreeGetPos(ct);
  for (;;) {   // total_restart:
    if (!nNumMappedBonds) {
      std::fill(pCS.bRankUsedForStereo.begin(), pCS.bRankUsedForStereo.begin() + numAtoms, (int8_t)0);
      setUseAtomForStereo(&pCS.bAtomUsedForStereo, at, numAtoms);
      if (pCS.bFirstCT && nSymmStereo && !pCS.bKeepSymmRank) {
        for (int i = 0; i < numAtTg; i += 1) (*nSymmStereo)[i] = (uint16_t)i;
      }
      if (pCS.bFirstCT) curTreeSetPos(ct, tpos1 = 0);
    }
    if (nNumMappedBonds < pCS.nLenLinearCTStereoDble) {
      std::vector<DbleEntry>& LCT = *pCS.LinearCTStereoDble;
      copyDble(prevBond, LCT[nNumMappedBonds]);
      DbleEntry prevBond2;
      SbState st;
      if (nNumMappedBonds) {
        st.canon_rank1 = LCT[nNumMappedBonds - 1].at_num1;
        st.canon_rank2 = LCT[nNumMappedBonds - 1].at_num2;
      }
      Ints nStackPtr(SB_DEPTH + 1, 0);
      Ints nNumMappedRanks(SB_DEPTH + 1, 0);
      int nNumChoices = 0;
      int nNumUnkn = 0;
      int nNumUndf = 0;
      int nNumBest = 0;
      int nNumWorse = 0;
      int nNumCalc = 0;
      int pass = 0;
      int prevStereoBondParity = 0;
      int stereoBondParity = 0;
      int sbParityCalc = 0;
      int atFrom1 = 0;
      int atFrom2 = 0;
      int atRank1 = 0;
      int iMax = 0;
      enum { NEXT_CANON_RANKS, BYPASS, REPEAT_ALL } label = BYPASS;
      bool restart = false;
      for (;;) {
        if (label == NEXT_CANON_RANKS) {
          if ((!pCS.bStereoIsBetter && st.canon_rank1 > LCT[nNumMappedBonds].at_num1) ||
              (st.canon_rank1 == LCT[nNumMappedBonds].at_num1 && st.canon_rank2 >= LCT[nNumMappedBonds].at_num2)) {
            if (!nTotSuccess) copyDble(LCT[nNumMappedBonds], prevBond);
            curTreeSetPos(ct, tpos1);
            return nTotSuccess;
          }
          label = BYPASS;
        }
        if (label == BYPASS) {
          curTreeSetPos(ct, tpos1);
          int ret1 = nextSBAtCanonRanks2(st, &pCS.bAtomUsedForStereo, lvOf(s1, o1), lvOf(s2, o2), nCanonRankFrom,
                                         nAtomNumberCanonFrom, at, numAtoms, bAllene);
          if (!ret1) {
            if (!bAllene && st.bFirstTime) {
              SbState sa;
              sa.bFirstTime = st.bFirstTime;
              ret1 = nextSBAtCanonRanks2(sa, &pCS.bAtomUsedForStereo, lvOf(s1, o1), lvOf(s2, o2), nCanonRankFrom,
                                         nAtomNumberCanonFrom, at, numAtoms, 1);
              st.bFirstTime = sa.bFirstTime;
              if (ret1) {
                st.canon_rank1 = sa.canon_rank1;
                st.canon_rank2 = sa.canon_rank2;
                st.canon_rank1_min = sa.canon_rank1_min;
                st.canon_rank2_min = sa.canon_rank2_min;
                bAllene = 1;
              }
            }
          }
          if (!ret1 || (!pCS.bStereoIsBetter && (st.canon_rank1 > LCT[nNumMappedBonds].at_num1 ||
              (st.canon_rank1 == LCT[nNumMappedBonds].at_num1 && st.canon_rank2 > LCT[nNumMappedBonds].at_num2)))) {
            if (!nTotSuccess) copyDble(LCT[nNumMappedBonds], prevBond);
            return nTotSuccess;
          }
          nNumChoices = nNumUnkn = nNumUndf = nNumBest = nNumWorse = nNumCalc = 0;
          pass = 0;
          prevStereoBondParity = 0;
          atFrom1 = (*nAtomNumberCanonFrom)[st.canon_rank1 - 1];
          atFrom2 = (*nAtomNumberCanonFrom)[st.canon_rank2 - 1];
          atRank1 = (*s1[o1])[atFrom1];
          const int atRank2 = (*s1[o1])[atFrom2];
          iMax = atRank1 - 1;
          if (atRank1 != (*s2[o2])[(*s2[o2 + 1])[atRank1 - 1]] || atRank2 != (*s2[o2])[(*s2[o2 + 1])[atRank2 - 1]]) {
            return CT_STEREOCOUNT_ERR;
          }
          int atTo1;
          for (int j1 = 0; j1 <= iMax && atRank1 == (*s2[o2])[atTo1 = (*s2[o2 + 1])[iMax - j1]]; j1 += 1) {
            if (!at[atTo1].stereo_bond_neighbor[0]) continue;
            for (int j2 = 0, atTo2; j2 < MAX_NUM_STEREO_BONDS && (atTo2 = at[atTo1].stereo_bond_neighbor[j2]); j2 += 1) {
              atTo2 -= 1;
              if ((*s1[o1])[atFrom2] != (*s2[o2])[atTo2]) continue;
              stereoBondParity = PARITY_VAL(at[atTo1].stereo_bond_parity[j2]);
              int i = 0;
              switch (stereoBondParity) {
                case AB_PARITY_UNDF: nNumUndf += 1; break;
                case AB_PARITY_UNKN: nNumUnkn += 1; break;
                case BEST_PARITY: nNumBest += 1; break;
                case WORSE_PARITY: nNumWorse += 1; break;
                case AB_PARITY_CALC: nNumCalc += 1; break;
                case AB_PARITY_NONE: i += 1; break;
                default: break;
              }
              nNumChoices += !i ? 1 : 0;
            }
          }
          if (nNumChoices != nNumCalc + nNumUndf + nNumUnkn + nNumBest + nNumWorse) return CT_STEREOCOUNT_ERR;
          if (!nNumChoices) {
            label = NEXT_CANON_RANKS;
            continue;
          }
          sbParityCalc = nNumCalc > 0 ? BEST_PARITY : 0;
          label = REPEAT_ALL;
        }
        // repeat_all:
        if (!nNumMappedBonds) pCS.bStereoIsBetter = 0;
        if (!pass++) {
          if (sbParityCalc) stereoBondParity = BEST_PARITY;
          else stereoBondParity = nNumBest ? BEST_PARITY : nNumWorse ? WORSE_PARITY : nNumUnkn ? AB_PARITY_UNKN
                                : nNumUndf ? AB_PARITY_UNDF : AB_PARITY_NONE;
        } else {
          prevStereoBondParity = stereoBondParity;
          ParityTest p;
          p.stereo_bond_parity = stereoBondParity;
          p.sb_parity_calc = sbParityCalc;
          const int r = nextStereoParity2Test(p, nNumBest, nNumWorse, nNumUnkn, nNumUndf, nNumCalc, X.vABParityUnknown);
          stereoBondParity = p.stereo_bond_parity;
          sbParityCalc = p.sb_parity_calc;
          if (r == 1) {
            label = NEXT_CANON_RANKS;
            continue;
          }
          if (r != 0) return r;
        }
        if (stereoBondParity == AB_PARITY_NONE) return CT_STEREOCOUNT_ERR;
        if (!pCS.bStereoIsBetter) {
          const int c = compareLinCtStereoDoubleToValues(nTotSuccess ? LCT[nNumMappedBonds] : prevBond,
                                                         st.canon_rank1, st.canon_rank2, stereoBondParity);
          if (c < 0) {
            if (!nTotSuccess) copyDble(LCT[nNumMappedBonds], prevBond);
            curTreeSetPos(ct, tpos1);
            return nTotSuccess;
          }
        }
        int bAllParitiesIdentical = 0;
        int lastMappedTo1 = -1;
        int bStereoIsBetterWasSetHere = 0;
        const int atRankCanon1 = st.canon_rank1;
        const int atRankCanon2 = st.canon_rank2;
        if (!nNumMappedBonds && prevStereoBondParity != stereoBondParity) pCS.bStereoIsBetter = 0;
        if (prevStereoBondParity != stereoBondParity) curTreeSetPos(ct, tpos1);
        int atTo1;
        for (int j1 = 0; j1 <= iMax && atRank1 == (*s2[o2])[atTo1 = (*s2[o2 + 1])[iMax - j1]]; j1 += 1) {  // loopJ1
          int nNumAtTo1Success = 0;
          if (!at[atTo1].stereo_bond_neighbor[0]) continue;
          if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1 &&
              curTreeIsLastAtomEqu(ct, atTo1, nSymmStereo) == 1) continue;
          int bAllParitiesIdentical2 = 0;
          int atRankCanonN1 = 0;
          for (int j2 = 0, atTo2; j2 < MAX_NUM_STEREO_BONDS && (atTo2 = at[atTo1].stereo_bond_neighbor[j2]); j2 += 1) {
            EN EN1[2];
            EN EN2[2];
            atTo2 -= 1;
            if ((*s1[o1])[atFrom2] != (*s2[o2])[atTo2]) continue;
            if (PARITY_KNOWN(at[atTo1].stereo_bond_parity[j2])) {
              if (stereoBondParity == sbParityCalc) continue;
              if (stereoBondParity != PARITY_VAL(at[atTo1].stereo_bond_parity[j2])) continue;
            } else if (PARITY_CALCULATE(at[atTo1].stereo_bond_parity[j2])) {
              if (stereoBondParity != sbParityCalc) continue;
            } else {
              return CT_STEREOCOUNT_ERR;
            }
            int istk = 0;
            nStackPtr[0] = 0;
            nNumMappedRanks[0] = nNumMappedRanksInput;
            MapOut mo;
            bAllParitiesIdentical = ((at[atTo1].stereo_bond_parity[j2] & KNOWN_PARITIES_EQL) &&
                                     PARITY_KNOWN(at[atTo1].stereo_bond_parity[j2])) ? 1 : 0;
            if (!bAllParitiesIdentical && !nNumCalc &&
                ((!nNumUndf ? 1 : 0) + (!nNumUnkn ? 1 : 0) + (!nNumBest ? 1 : 0) + (!nNumWorse ? 1 : 0)) == 3) {
              bAllParitiesIdentical = allSBSame(atRankCanon1, atRankCanon2, lvOf(s1, o1), lvOf(s2, o2),
                                                nAtomNumberCanonFrom, at);
              if (bAllParitiesIdentical < 0) return CT_STEREOCOUNT_ERR;
            }
            if (!bAllParitiesIdentical) {
              if (lastMappedTo1 != atTo1) {
                const int ret1 = mapAnAtom2(numAtTg, numMax, atFrom1, atTo1, X.nTempRank, nNumMappedRanks[istk], mo,
                                            neighList, s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk]);
                if (returnedError(ret1)) return ret1;
                nNumMappedRanks[istk + 1] = mo.nNewNumMappedRanks;
                nStackPtr[istk + 1] = nStackPtr[istk] + mo.bAddStack;
                lastMappedTo1 = atTo1;
                if (mo.bAddStack) {
                  if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon1) == 0) curTreeAddRank(ct, atRankCanon1);
                  curTreeAddAtom(ct, atTo1);
                }
              }
              istk += 1;
              if ((*s1[o1 + nStackPtr[istk]])[atFrom2] != (*s2[o2 + nStackPtr[istk]])[atTo2]) {
                if (sbParityCalc != stereoBondParity) {
                  nNumChoices -= 1;
                  nNumUndf -= stereoBondParity == AB_PARITY_UNDF ? 1 : 0;
                  nNumUnkn -= stereoBondParity == AB_PARITY_UNKN ? 1 : 0;
                  nNumBest -= stereoBondParity == BEST_PARITY ? 1 : 0;
                  nNumWorse -= stereoBondParity == WORSE_PARITY ? 1 : 0;
                } else if (sbParityCalc == BEST_PARITY) {
                  nNumChoices -= 1;
                  nNumCalc -= 1;
                }
                continue;
              }
              if (nStackPtr[istk] > nStackPtr[istk - 1]) {
                bAllParitiesIdentical2 = allSBSame(atRankCanon1, atRankCanon2, lvOf(s1, o1 + nStackPtr[istk]),
                                                   lvOf(s2, o2 + nStackPtr[istk]), nAtomNumberCanonFrom, at);
                if (bAllParitiesIdentical2 < 0) return CT_STEREOBOND_ERROR;
              } else {
                bAllParitiesIdentical2 = 0;
              }
              if (bAllParitiesIdentical2) {
                clearPreviousMappings(s1, o1 + nStackPtr[istk] + 2);
              } else {
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) == 1 &&
                    curTreeIsLastAtomEqu(ct, atTo2, nSymmStereo) == 1) continue;
                const int ret2 = mapAnAtom2(numAtTg, numMax, atFrom2, atTo2, X.nTempRank, nNumMappedRanks[istk], mo,
                                            neighList, s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk]);
                if (returnedError(ret2)) return ret2;
                nNumMappedRanks[istk + 1] = mo.nNewNumMappedRanks;
                nStackPtr[istk + 1] = nStackPtr[istk] + mo.bAddStack;
                istk += 1;
                if (mo.bAddStack) {
                  if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon2) == 0) curTreeAddRank(ct, atRankCanon2);
                  curTreeAddAtom(ct, atTo2);
                }
              }
            } else {
              clearPreviousMappings(s1, o1 + 2);
            }
            if (stereoBondParity != sbParityCalc) {
              // known bond parity: do not map the neighbours
              const int bondParity = stereoBondParity;
              const int c = compareLinCtStereoDoubleToValues(LCT[nNumMappedBonds], atRankCanon1, atRankCanon2, bondParity);
              if (c < 0 && !pCS.bStereoIsBetter) {
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) == 1) {
                  curTreeRemoveIfLastAtom(ct, atTo2);
                  curTreeRemoveLastRankIfNoAtoms(ct);
                }
                continue;
              }
              if (c > 0 && !pCS.bStereoIsBetter) {
                pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
                copyDble(prevBond2, LCT[nNumMappedBonds]);
              }
              LCT[nNumMappedBonds].at_num1 = atRankCanon1;
              LCT[nNumMappedBonds].at_num2 = atRankCanon2;
              LCT[nNumMappedBonds].parity = bondParity;
              pCS.bRankUsedForStereo[atFrom1] += 1;
              pCS.bRankUsedForStereo[atFrom2] += 1;
              if (!bAllParitiesIdentical) {
                pCS.bAtomUsedForStereo[atTo1] -= 1;
                pCS.bAtomUsedForStereo[atTo2] -= 1;
              }
              const int ret2 = mapStereoBonds4(X, bAllene, s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk],
                                               nNumMappedRanks[istk], nNumMappedBonds + 1);
              if (!bAllParitiesIdentical) {
                pCS.bAtomUsedForStereo[atTo1] += 1;
                pCS.bAtomUsedForStereo[atTo2] += 1;
              }
              pCS.bRankUsedForStereo[atFrom1] -= 1;
              pCS.bRankUsedForStereo[atFrom2] -= 1;
              if (ret2 == 4) {
                if (nNumMappedBonds) return ret2;
                pCS.bFirstCT = 1;
                restart = true;
                goto loopJ1_end;   // break loopJ1
              }
              if (returnedError(ret2)) return ret2;
              if (ret2 > 0) {
                nTotSuccess |= 1;
                nNumAtTo1Success += 1;
                if (bStereoIsBetterWasSetHere || (ret2 & 2)) {
                  curTreeKeepLastAtomsOnly(ct, tpos1, 1);
                  nTotSuccess |= 2;
                }
              } else {
                if (bStereoIsBetterWasSetHere) {
                  pCS.bStereoIsBetter = 0;
                  copyDble(LCT[nNumMappedBonds], prevBond2);
                }
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) == 1) {
                  curTreeRemoveIfLastAtom(ct, atTo2);
                  curTreeRemoveLastRankIfNoAtoms(ct);
                }
              }
              bStereoIsBetterWasSetHere = 0;
              if (bAllParitiesIdentical || bAllParitiesIdentical2) break;
              continue;
            }
            {
              // parity to be calculated: may need to map the stereo bond neighbours
              int parity1 = parityOfMappedHalfBond(atFrom1, atTo1, atFrom2, atTo2, at, &EN1[0], nCanonRankFrom,
                                                   s1[o1 + nStackPtr[istk]], s2[o2 + nStackPtr[istk]]);
              if (!parity1) return CT_STEREOCOUNT_ERR;
              const int num1 = parity1 > 0 ? 1 : 2;
              atRankCanonN1 = 0;
              int atToN1 = 0;
              for (int i = 0; i < num1; i += 1) {
                int atNoN1NumSuccess = 0;
                int istk2 = istk;
                if (num1 == 2) {
                  atRankCanonN1 = (*nCanonRankFrom)[EN1[0].from_at];
                  const int atFromN1 = EN1[0].from_at;
                  atToN1 = EN1[0].to_at[i];
                  if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN1) == 1 &&
                      curTreeIsLastAtomEqu(ct, atToN1, nSymmStereo) == 1) continue;
                  const int r1 = mapAnAtom2(numAtTg, numMax, atFromN1, atToN1, X.nTempRank, nNumMappedRanks[istk2], mo,
                                            neighList, s1, o1 + nStackPtr[istk2], s2, o2 + nStackPtr[istk2]);
                  if (returnedError(r1)) return r1;
                  nNumMappedRanks[istk2 + 1] = mo.nNewNumMappedRanks;
                  nStackPtr[istk2 + 1] = nStackPtr[istk2] + mo.bAddStack;
                  istk2 += 1;
                  if (istk2 >= SB_DEPTH) return CT_OVERFLOW;
                  if (mo.bAddStack) {
                    if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanonN1) == 0) curTreeAddRank(ct, atRankCanonN1);
                    curTreeAddAtom(ct, atToN1);
                  }
                  parity1 = parityOfMappedHalfBond(atFrom1, atTo1, atFrom2, atTo2, at, &EN1[1], nCanonRankFrom,
                                                   s1[o1 + nStackPtr[istk2]], s2[o2 + nStackPtr[istk2]]);
                  if (parity1 <= 0) return CT_STEREOCOUNT_ERR;
                } else {
                  nNumMappedRanks[istk2 + 1] = nNumMappedRanks[istk2];
                  nStackPtr[istk2 + 1] = nStackPtr[istk2];
                  istk2 += 1;
                }
                int parity2 = parityOfMappedHalfBond(atFrom2, atTo2, atFrom1, atTo1, at, &EN2[0], nCanonRankFrom,
                                                     s1[o1 + nStackPtr[istk2]], s2[o2 + nStackPtr[istk2]]);
                if (!parity2) return CT_STEREOCOUNT_ERR;
                const int num2 = parity2 > 0 ? 1 : 2;
                int atRankCanonN2 = 0;
                for (int j = 0; j < num2; j += 1) {
                  int atToN2 = 0;
                  int istk3 = istk2;
                  if (num2 == 2) {
                    atRankCanonN2 = (*nCanonRankFrom)[EN2[0].from_at];
                    const int atFromN2 = EN2[0].from_at;
                    atToN2 = EN2[0].to_at[j];
                    if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) == 1 &&
                        curTreeIsLastAtomEqu(ct, atToN2, nSymmStereo) == 1) continue;
                    const int r1 = mapAnAtom2(numAtTg, numMax, atFromN2, atToN2, X.nTempRank, nNumMappedRanks[istk3],
                                              mo, neighList, s1, o1 + nStackPtr[istk3], s2, o2 + nStackPtr[istk3]);
                    if (returnedError(r1)) return r1;
                    nNumMappedRanks[istk3 + 1] = mo.nNewNumMappedRanks;
                    nStackPtr[istk3 + 1] = nStackPtr[istk3] + mo.bAddStack;
                    istk3 += 1;
                    if (mo.bAddStack) {
                      if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanonN2) == 0) curTreeAddRank(ct, atRankCanonN2);
                      curTreeAddAtom(ct, atToN2);
                    }
                    parity2 = parityOfMappedHalfBond(atFrom2, atTo2, atFrom1, atTo1, at, &EN2[1], nCanonRankFrom,
                                                     s1[o1 + nStackPtr[istk3]], s2[o2 + nStackPtr[istk3]]);
                    if (parity2 <= 0) return CT_STEREOCOUNT_ERR;
                  } else {
                    nNumMappedRanks[istk3 + 1] = nNumMappedRanks[istk3];
                    nStackPtr[istk3 + 1] = nStackPtr[istk3];
                    istk3 += 1;
                  }
                  if (parity1 <= 0 || parity2 <= 0) return CT_STEREOCOUNT_ERR;
                  int bondParity;
                  if (ATOM_PARITY_WELL_DEF(parity1) && ATOM_PARITY_WELL_DEF(parity2)) bondParity = 2 - (parity1 + parity2) % 2;
                  else bondParity = std::max(parity1, parity2);
                  if (ATOM_PARITY_WELL_DEF(bondParity) && at[atTo1].stereo_bond_z_prod[j2] < 0) {
                    bondParity = 2 - (bondParity + 1) % 2;
                  }
                  const int c = compareLinCtStereoDoubleToValues(LCT[nNumMappedBonds], atRankCanon1, atRankCanon2,
                                                                 bondParity);
                  if (sbParityCalc != bondParity || (c < 0 && !pCS.bStereoIsBetter)) {
                    if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) == 1) {
                      curTreeRemoveIfLastAtom(ct, atToN2);
                      curTreeRemoveLastRankIfNoAtoms(ct);
                    }
                    continue;
                  }
                  if (c > 0 && !pCS.bStereoIsBetter) {
                    pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
                    copyDble(prevBond2, LCT[nNumMappedBonds]);
                  }
                  LCT[nNumMappedBonds].at_num1 = atRankCanon1;
                  LCT[nNumMappedBonds].at_num2 = atRankCanon2;
                  LCT[nNumMappedBonds].parity = bondParity;
                  pCS.bRankUsedForStereo[atFrom1] += 1;
                  pCS.bRankUsedForStereo[atFrom2] += 1;
                  pCS.bAtomUsedForStereo[atTo1] -= 1;
                  pCS.bAtomUsedForStereo[atTo2] -= 1;
                  const int ret2 = mapStereoBonds4(X, bAllene, s1, o1 + nStackPtr[istk3], s2, o2 + nStackPtr[istk3],
                                                   nNumMappedRanks[istk3], nNumMappedBonds + 1);
                  pCS.bRankUsedForStereo[atFrom1] -= 1;
                  pCS.bRankUsedForStereo[atFrom2] -= 1;
                  pCS.bAtomUsedForStereo[atTo1] += 1;
                  pCS.bAtomUsedForStereo[atTo2] += 1;
                  if (ret2 == 4) {
                    if (nNumMappedBonds) return ret2;
                    pCS.bFirstCT = 1;
                    restart = true;
                    goto loopJ1_end;   // break loopJ1
                  }
                  if (returnedError(ret2)) return ret2;
                  if (ret2 > 0) {
                    nTotSuccess |= 1;
                    nNumAtTo1Success += 1;
                    if (bStereoIsBetterWasSetHere || (ret2 & 2)) {
                      curTreeKeepLastAtomsOnly(ct, tpos1, 1);
                      nTotSuccess |= 2;
                    }
                    atNoN1NumSuccess += 1;
                  } else {
                    if (bStereoIsBetterWasSetHere) {
                      pCS.bStereoIsBetter = 0;
                      copyDble(LCT[nNumMappedBonds], prevBond2);
                    }
                    if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) == 1) {
                      curTreeRemoveIfLastAtom(ct, atToN2);
                      curTreeRemoveLastRankIfNoAtoms(ct);
                    }
                  }
                  bStereoIsBetterWasSetHere = 0;
                }
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN2) == 1) curTreeRemoveLastRank(ct);
                if (!atNoN1NumSuccess && tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN1) == 1) {
                  curTreeRemoveIfLastAtom(ct, atToN1);
                }
              }
              if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanonN1) == 1) curTreeRemoveLastRank(ct);
            }
          }
          if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon2) == 1) curTreeRemoveLastRank(ct);
          if (!nNumAtTo1Success) {
            if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1) {
              curTreeRemoveIfLastAtom(ct, atTo1);
              curTreeRemoveLastRankIfNoAtoms(ct);
            }
          }
          if (bAllParitiesIdentical) break;
        }
      loopJ1_end:
        if (restart) break;
        if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1) {
          curTreeRemoveLastRank(ct);
        } else if (tpos1 != curTreeGetPos(ct)) {
          return CT_STEREOCOUNT_ERR;
        }
        if (!nTotSuccess || stereoBondParity == sbParityCalc) {
          label = REPEAT_ALL;
          continue;
        }
        break;
      }
      if (restart) continue;   // goto total_restart
    } else {
      if (!nNumMappedBonds) pCS.bStereoIsBetter = 0;
      if (nNumMappedBonds < pCS.nLenLinearCTStereoDble) copyDble(prevBond, (*pCS.LinearCTStereoDble)[nNumMappedBonds]);
      const int ret = mapStereoAtoms4(X, s1, o1, s2, o2, nNumMappedRanksInput, 0);
      if (ret == 4) {
        if (nNumMappedBonds) return ret;
        pCS.bFirstCT = 1;
        continue;   // goto total_restart
      }
      if (returnedError(ret)) return ret;
      if (ret > 0) {
        nTotSuccess |= 1;
        if (ret & 2) {
          curTreeKeepLastAtomsOnly(ct, tpos1, 1);
          nTotSuccess |= 2;
        }
      }
    }
    break;
  }
  if (!nTotSuccess && pCS.nLenLinearCTStereoDble && nNumMappedBonds < pCS.nLenLinearCTStereoDble) {
    copyDble((*pCS.LinearCTStereoDble)[nNumMappedBonds], prevBond);
  }
  return nTotSuccess;
}

/** map_stereo_atoms4 (ichimap4.c). */
inline int mapStereoAtoms4(const MapCtx& X, RankStack& s1, int o1, RankStack& s2, int o2, int nNumMappedRanksInput,
                           int nNumMappedAtoms) {
  SpAtoms& at = *X.at;
  const int numAtoms = X.numAtoms, numAtTg = X.numAtTg, numMax = X.numMax;
  U16* nCanonRankFrom = X.nCanonRankFrom;
  U16* nAtomNumberCanonFrom = X.nAtomNumberCanonFrom;
  U16* nSymmStereo = X.nSymmStereo;
  std::vector<U16>& neighList = *X.neighList;
  CanonStat& pCS = *X.pCS;
  CurTree* ct = X.curTree;
  int nTotSuccess = 0;
  CarbEntry prevAtom;
  const int tpos1 = curTreeGetPos(ct);
  if (nNumMappedAtoms < pCS.nLenLinearCTStereoCarb) {
    std::vector<CarbEntry>& LCT = *pCS.LinearCTStereoCarb;
    EN ENa[6];   // JS: EN
    Ints nStackPtr(7, 0);      // JS: 6 entries, written one past by the level loop
    Ints nMappedRanks(7, 0);
    Ints jj(6, 0);
    Ints cr(6, 0);
    Ints atTo(6, 0);
    CarbEntry prevAtom2;
    copyCarb(prevAtom, LCT[nNumMappedAtoms]);
    SbState st;
    st.canon_rank1 = nNumMappedAtoms ? LCT[nNumMappedAtoms - 1].at_num : 0;
    int nNumChoices = 0;
    int nNumUnkn = 0;
    int nNumUndf = 0;
    int nNumBest = 0;
    int nNumWorse = 0;
    int nNumCalc = 0;
    int pass = 0;
    int stereoCenterParity = 0;
    int sbParityCalc = 0;
    int atFrom1 = 0;
    int atRank1 = 0;
    int iMax = 0;
    enum { NEXT_CANON_RANK, BYPASS, REPEAT_ALL } label = BYPASS;
    for (;;) {
      if (label == NEXT_CANON_RANK) {
        if (!pCS.bStereoIsBetter && st.canon_rank1 >= LCT[nNumMappedAtoms].at_num) {
          if (!nTotSuccess) copyCarb(LCT[nNumMappedAtoms], prevAtom);
          curTreeSetPos(ct, tpos1);
          return nTotSuccess;
        }
        label = BYPASS;
      }
      if (label == BYPASS) {
        curTreeSetPos(ct, tpos1);
        if (!nextSCAtCanonRank2(st, &pCS.bAtomUsedForStereo, lvOf(s1, o1), lvOf(s2, o2), nAtomNumberCanonFrom, numAtoms) ||
            (!pCS.bStereoIsBetter && st.canon_rank1 > LCT[nNumMappedAtoms].at_num)) {
          if (!nTotSuccess) copyCarb(LCT[nNumMappedAtoms], prevAtom);
          return nTotSuccess;
        }
        nNumChoices = nNumUnkn = nNumUndf = nNumBest = nNumWorse = nNumCalc = 0;
        pass = 0;
        atFrom1 = (*nAtomNumberCanonFrom)[st.canon_rank1 - 1];
        atRank1 = (*s1[o1])[atFrom1];
        iMax = atRank1 - 1;
        if (atRank1 != (*s2[o2])[(*s2[o2 + 1])[atRank1 - 1]]) return CT_STEREOCOUNT_ERR;
        int atTo1;
        for (int j1 = 0; j1 <= iMax && atRank1 == (*s2[o2])[atTo1 = (*s2[o2 + 1])[iMax - j1]]; j1 += 1) {
          if (!at[atTo1].stereo_bond_neighbor[0] && pCS.bAtomUsedForStereo[atTo1] == STEREO_AT_MARK) {
            int noChoice = 0;
            stereoCenterParity = PARITY_VAL(at[atTo1].stereo_atom_parity);
            switch (stereoCenterParity) {
              case AB_PARITY_UNDF: nNumUndf += 1; break;
              case AB_PARITY_UNKN: nNumUnkn += 1; break;
              case BEST_PARITY: nNumBest += 1; break;
              case WORSE_PARITY: nNumWorse += 1; break;
              case AB_PARITY_CALC: nNumCalc += 1; break;
              case AB_PARITY_NONE: noChoice += 1; break;
              default: break;
            }
            nNumChoices += !noChoice ? 1 : 0;
          }
        }
        if (nNumChoices != nNumCalc + nNumUndf + nNumUnkn + nNumBest + nNumWorse) return CT_STEREOCOUNT_ERR;
        if (!nNumChoices) {
          label = NEXT_CANON_RANK;
          continue;
        }
        sbParityCalc = nNumCalc > 0 ? BEST_PARITY : 0;
        label = REPEAT_ALL;
      }
      // repeat_all:
      if (!pass++) {
        if (sbParityCalc) stereoCenterParity = BEST_PARITY;
        else stereoCenterParity = nNumBest ? BEST_PARITY : nNumWorse ? WORSE_PARITY : nNumUnkn ? AB_PARITY_UNKN
                                : nNumUndf ? AB_PARITY_UNDF : AB_PARITY_NONE;
      } else {
        ParityTest p;
        p.stereo_bond_parity = stereoCenterParity;
        p.sb_parity_calc = sbParityCalc;
        const int r = nextStereoParity2Test(p, nNumBest, nNumWorse, nNumUnkn, nNumUndf, nNumCalc, X.vABParityUnknown);
        stereoCenterParity = p.stereo_bond_parity;
        sbParityCalc = p.sb_parity_calc;
        if (r == 1) {
          label = NEXT_CANON_RANK;
          continue;
        }
        if (r != 0) return r;
      }
      if (stereoCenterParity == AB_PARITY_NONE) return CT_STEREOCOUNT_ERR;
      const int atRankCanon1 = st.canon_rank1;
      if (!pCS.bStereoIsBetter) {
        const int c = compareLinCtStereoAtomToValues(nTotSuccess ? LCT[nNumMappedAtoms] : prevAtom, atRankCanon1,
                                                     stereoCenterParity);
        if (c < 0) {
          if (!nTotSuccess) copyCarb(LCT[nNumMappedAtoms], prevAtom);
          curTreeSetPos(ct, tpos1);
          return nTotSuccess;
        }
      }
      int bStereoIsBetterWasSetHere = 0;
      curTreeSetPos(ct, tpos1);
      int atTo1;
      for (int j1 = 0; j1 <= iMax && atRank1 == (*s2[o2])[atTo1 = (*s2[o2 + 1])[iMax - j1]]; j1 += 1) {
        int nNumAtTo1Success = 0;
        if (!at[atTo1].stereo_atom_parity || at[atTo1].stereo_bond_neighbor[0] ||
            pCS.bAtomUsedForStereo[atTo1] != STEREO_AT_MARK) continue;
        if (PARITY_KNOWN(at[atTo1].stereo_atom_parity)) {
          if (stereoCenterParity == sbParityCalc) continue;
          if (stereoCenterParity != PARITY_VAL(at[atTo1].stereo_atom_parity)) continue;
        } else if (PARITY_CALCULATE(at[atTo1].stereo_atom_parity)) {
          if (stereoCenterParity != sbParityCalc) continue;
        } else {
          return CT_STEREOCOUNT_ERR;
        }
        int bAllParitiesIdentical = ((at[atTo1].stereo_atom_parity & KNOWN_PARITIES_EQL) &&
                                     PARITY_KNOWN(at[atTo1].stereo_atom_parity)) ? 1 : 0;
        if (!bAllParitiesIdentical && !nNumCalc &&
            ((!nNumUndf ? 1 : 0) + (!nNumUnkn ? 1 : 0) + (!nNumBest ? 1 : 0) + (!nNumWorse ? 1 : 0)) == 3) {
          bAllParitiesIdentical = allSCSame(atRankCanon1, lvOf(s1, o1), lvOf(s2, o2), nAtomNumberCanonFrom, at);
          if (bAllParitiesIdentical < 0) return CT_STEREOCOUNT_ERR;
        }
        if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1 &&
            curTreeIsLastAtomEqu(ct, atTo1, nSymmStereo) == 1) continue;
        int istk = 0;
        nStackPtr[istk] = 0;
        nMappedRanks[istk] = nNumMappedRanksInput;
        MapOut mo;
        if (!bAllParitiesIdentical) {
          const int ret1 = mapAnAtom2(numAtTg, numMax, atFrom1, atTo1, X.nTempRank, nMappedRanks[istk], mo, neighList,
                                      s1, o1 + nStackPtr[istk], s2, o2 + nStackPtr[istk]);
          if (returnedError(ret1)) return ret1;
          nMappedRanks[istk + 1] = mo.nNewNumMappedRanks;
          nStackPtr[istk + 1] = nStackPtr[istk] + mo.bAddStack;
          istk += 1;
        } else {
          clearPreviousMappings(s1, o1 + 2);
        }
        int parity1;
        if (stereoCenterParity == sbParityCalc) {
          parity1 = parityOfMappedAtom2(atFrom1, atTo1, at, &ENa[istk], nCanonRankFrom, s1[o1 + nStackPtr[istk]],
                                        s2[o2 + nStackPtr[istk]]);
          if (!parity1) return CT_STEREOCOUNT_ERR;
          if (!ENa[istk].num_to && parity1 != sbParityCalc) continue;
        } else {
          parity1 = stereoCenterParity;
          ENa[istk].num_to = 0;
        }
        const int bAddStack0 = mo.bAddStack;
        auto runOne = [&](int sLv, int /*oLv*/, int mrLv) {
          // the shared tail: accept parity1 at this mapping and recurse
          pCS.bRankUsedForStereo[atFrom1] = 3;
          return mapStereoAtoms4(X, s1, o1 + sLv, s2, o2 + sLv, mrLv, nNumMappedAtoms + 1);
        };
        if ((stereoCenterParity == sbParityCalc && !ENa[istk].num_to) || stereoCenterParity != sbParityCalc) {
          const int c = compareLinCtStereoAtomToValues(LCT[nNumMappedAtoms], atRankCanon1, parity1);
          if (c < 0 && !pCS.bStereoIsBetter) continue;
          if (bAddStack0) {
            if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon1) == 0) curTreeAddRank(ct, atRankCanon1);
            curTreeAddAtom(ct, atTo1);
          }
          if (c > 0 && !pCS.bStereoIsBetter) {
            pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
            copyCarb(prevAtom2, LCT[nNumMappedAtoms]);
          }
          LCT[nNumMappedAtoms].parity = parity1;
          LCT[nNumMappedAtoms].at_num = atRankCanon1;
          if (!bAllParitiesIdentical) pCS.bAtomUsedForStereo[atTo1] -= STEREO_AT_MARK;
          const int ret = runOne(nStackPtr[istk], 0, nMappedRanks[istk]);
          pCS.bRankUsedForStereo[atFrom1] = 0;
          if (!bAllParitiesIdentical) pCS.bAtomUsedForStereo[atTo1] += STEREO_AT_MARK;
          if (ret == 4) return ret;
          if (returnedError(ret)) return ret;
          if (ret > 0) {
            nTotSuccess |= 1;
            nNumAtTo1Success += 1;
            if (bStereoIsBetterWasSetHere || (ret & 2)) {
              curTreeKeepLastAtomsOnly(ct, tpos1, 1);
              nTotSuccess |= 2;
            }
          } else {
            if (bStereoIsBetterWasSetHere) {
              pCS.bStereoIsBetter = 0;
              copyCarb(LCT[nNumMappedAtoms], prevAtom2);
            }
            if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1) {
              curTreeRemoveIfLastAtom(ct, atTo1);
              curTreeRemoveLastRankIfNoAtoms(ct);
            }
          }
          bStereoIsBetterWasSetHere = 0;
          if (bAllParitiesIdentical) break;
          continue;
        }
        // need to map the neighbours to define the parity
        if (stereoCenterParity != sbParityCalc) return CT_STEREOCOUNT_ERR;
        if (!parity1) return CT_STEREOCOUNT_ERR;
        if (bAddStack0) {
          if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, atRankCanon1) == 0) curTreeAddRank(ct, atRankCanon1);
          curTreeAddAtom(ct, atTo1);
        }
        {
          int lvl = 0;
          const int base = istk;   // nSP = &nStackPtr[istk], nMR = &nMappedRanks[istk], pEN = &EN[istk]
          auto nSP = [&](int l) { return nStackPtr[base + l]; };
          auto pEN = [&](int l) -> EN& { return ENa[base + l]; };
          int bLastLvlFailed = 0;
          enum { NEXT_LVL, NEXT_J, BACKUP, DONE } lab = NEXT_LVL;
          for (;;) {
            if (lab == NEXT_LVL) {
              if (pEN(lvl).num_to) {
                jj[lvl] = 0;
                lab = NEXT_J;
              } else {
                cr[lvl] = 0;
                lab = DONE;
              }
              continue;
            }
            if (lab == NEXT_J) {
              cr[lvl] = (*nCanonRankFrom)[pEN(lvl).from_at];
              atTo[lvl] = pEN(lvl).to_at[jj[lvl]];
              if (jj[lvl] && tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, cr[lvl]) == 1 &&
                  curTreeIsLastAtomEqu(ct, atTo[lvl], nSymmStereo) == 1) {
                lvl += 1;
                bLastLvlFailed = 0;
                lab = BACKUP;
                continue;
              }
              const int ret2 = mapAnAtom2(numAtTg, numMax, pEN(lvl).from_at, pEN(lvl).to_at[jj[lvl]], X.nTempRank,
                                          nMappedRanks[base + lvl], mo, neighList, s1, o1 + nSP(lvl), s2, o2 + nSP(lvl));
              if (returnedError(ret2)) return ret2;
              nMappedRanks[base + lvl + 1] = mo.nNewNumMappedRanks;
              if (mo.bAddStack) {
                if (tpos1 == curTreeGetPos(ct) || curTreeIsLastRank(ct, cr[lvl]) == 0) curTreeAddRank(ct, cr[lvl]);
                curTreeAddAtom(ct, atTo[lvl]);
              }
              nStackPtr[base + lvl + 1] = nSP(lvl) + mo.bAddStack;
              lvl += 1;
              parity1 = parityOfMappedAtom2(atFrom1, atTo1, at, &pEN(lvl), nCanonRankFrom, s1[o1 + nSP(lvl)],
                                            s2[o2 + nSP(lvl)]);
              if (!parity1) return CT_STEREOCOUNT_ERR;
              if (parity1 < 0) {
                lab = NEXT_LVL;
                continue;
              }
              const int c = compareLinCtStereoAtomToValues(LCT[nNumMappedAtoms], atRankCanon1, parity1);
              if (sbParityCalc != parity1 || (c < 0 && !pCS.bStereoIsBetter)) {
                bLastLvlFailed = 1;
              } else {
                if (c > 0 && !pCS.bStereoIsBetter) {
                  pCS.bStereoIsBetter = bStereoIsBetterWasSetHere = 1;
                  copyCarb(prevAtom2, LCT[nNumMappedAtoms]);
                }
                LCT[nNumMappedAtoms].parity = parity1;
                LCT[nNumMappedAtoms].at_num = atRankCanon1;
                pCS.bAtomUsedForStereo[atTo1] -= STEREO_AT_MARK;
                const int ret = runOne(nSP(lvl), 0, nMappedRanks[base + lvl]);
                pCS.bRankUsedForStereo[atFrom1] = 0;
                pCS.bAtomUsedForStereo[atTo1] += STEREO_AT_MARK;
                if (ret == 4) return ret;
                if (returnedError(ret)) return ret;
                if (ret > 0) {
                  nTotSuccess |= 1;
                  nNumAtTo1Success += 1;
                  if (bStereoIsBetterWasSetHere || (ret & 2)) {
                    curTreeKeepLastAtomsOnly(ct, tpos1, 1);
                    nTotSuccess |= 2;
                  }
                } else {
                  if (bStereoIsBetterWasSetHere) {
                    pCS.bStereoIsBetter = 0;
                    copyCarb(LCT[nNumMappedAtoms], prevAtom2);
                  }
                  bLastLvlFailed = 1;
                }
                bStereoIsBetterWasSetHere = 0;
                if (!nSymmStereo &&
                    !mightChangeOtherAtomParity(at, numAtoms, atTo1, s2[o2 + nSP(lvl)], s2[o2 + nStackPtr[istk]])) {
                  lab = DONE;
                  continue;
                }
              }
              lab = BACKUP;
              continue;
            }
            if (lab == BACKUP) {
              bool jumped = false;
              while (lvl-- > 0) {
                jj[lvl] += 1;
                if (jj[lvl] < pEN(lvl).num_to) {
                  if (bLastLvlFailed) {
                    if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, cr[lvl]) == 1) {
                      curTreeRemoveIfLastAtom(ct, atTo[lvl]);
                      curTreeRemoveLastRankIfNoAtoms(ct);
                    }
                    bLastLvlFailed = 0;
                  }
                  jumped = true;
                  break;
                }
                if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, cr[lvl]) == 1) curTreeRemoveLastRank(ct);
              }
              lab = jumped ? NEXT_J : DONE;
              continue;
            }
            break;   // done
          }
        }
        if (!nNumAtTo1Success) {
          if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1) {
            curTreeRemoveIfLastAtom(ct, atTo1);
            curTreeRemoveLastRankIfNoAtoms(ct);
          }
        }
      }
      if (tpos1 < curTreeGetPos(ct) && curTreeIsLastRank(ct, atRankCanon1) == 1) {
        curTreeRemoveLastRank(ct);
      } else if (tpos1 != curTreeGetPos(ct)) {
        return CT_STEREOCOUNT_ERR;
      }
      if (!nTotSuccess || stereoCenterParity == sbParityCalc) {
        label = REPEAT_ALL;
        continue;
      }
      break;
    }
  } else {
    // all stereogenic atoms and bonds have been mapped
    if (pCS.bStereoIsBetter || pCS.bFirstCT) {
      int ret = breakAllTies(numAtTg, numMax, s1, o1, neighList, X.nTempRank);
      if (returnedError(ret)) return ret;
      ret = breakAllTies(numAtTg, numMax, s2, o2, neighList, X.nTempRank);
      if (returnedError(ret)) return ret;
      U16* r1 = s1[o1 + 2];
      U16* a1 = s1[o1 + 3];
      U16* r2 = s2[o2 + 2];
      U16* a2 = s2[o2 + 3];
      std::fill(pCS.nPrevAtomNumber.begin(), pCS.nPrevAtomNumber.begin() + numAtTg, (uint16_t)0);
      for (int i1 = 0; i1 < numAtTg; i1 += 1) {
        const int n1 = (*a1)[i1];
        const int rc = (*nCanonRankFrom)[n1];
        const int n2 = (*a2)[i1];
        (*X.nCanonRankTo)[n2] = (uint16_t)rc;
        pCS.nPrevAtomNumber[rc - 1] = (uint16_t)n2;
        (*nSymmStereo)[i1] = (uint16_t)i1;
        if ((*r1)[n1] != (*r2)[n2] || (*X.nSymmRank)[n1] != (*X.nSymmRank)[n2]) return CT_STEREO_CANON_ERR;
      }
      pCS.bStereoIsBetter = 0;
      nTotSuccess = 1;
      pCS.bFirstCT = 0;
      int i1 = removeCalculatedNonStereo(at, numAtoms, numAtTg, s1, o1 + 2, s2, o2 + 2, X.nTempRank, neighList,
                                         X.nSymmRank, X.nCanonRankTo, &pCS.nPrevAtomNumber, pCS, X.vABParityUnknown,
                                         X.nsWork);
      if (returnedError(i1)) return i1;
      if (i1 < 0) i1 = -(1 + i1);
      if (i1 > 0) return 4;
    } else if (nSymmStereo) {
      int numChanges = 0;
      const Lv lv1 = lvOf(s1, o1);
      const Lv lv2 = lvOf(s2, o2);
      for (int r = 1; r <= numAtTg; r += 1) {
        const int n1 = uniqueAtNbrFromMappingRank(lv1, r);
        if (n1 >= 0) {
          const int n2 = uniqueAtNbrFromMappingRank(lv2, r);
          if (n2 >= 0) {
            const int crr = (*nCanonRankFrom)[n1] - 1;
            numChanges += join2Mcrs(nSymmStereo, pCS.nPrevAtomNumber[crr], n2);
          } else {
            return CT_MAPCOUNT_ERR;
          }
        }
      }
      if (numChanges) for (int r = numAtTg - 1; r; r -= 1) getMcr(nSymmStereo, r);
      nTotSuccess = 1;
    } else {
      nTotSuccess = 1;
    }
  }
  if (!nTotSuccess && nNumMappedAtoms < pCS.nLenLinearCTStereoCarb) {
    copyCarb((*pCS.LinearCTStereoCarb)[nNumMappedAtoms], prevAtom);
    curTreeSetPos(ct, tpos1);
  }
  return nTotSuccess;
}

}  // namespace lf::chem::inchi::detail
// ------------------------------------------------- ichister.c: the 0D perception (inchi-canon.js chunk E)
namespace lf::chem::inchi::detail {

constexpr int EL_N = 7;
constexpr int EL_O = 8;
constexpr int EL_S = 16;
constexpr int EL_SE = 34;
constexpr int EL_TE = 52;
inline int getEndpointValence(int z) {
  if (z == EL_O || z == EL_S || z == EL_SE || z == EL_TE) return 2;
  if (z == EL_N) return 3;
  return 0;
}

// Ring systems (MarkRingSystemsInp): 2-edge-connected components; only equality and size are read.
inline void markRingSystems(InpAtoms& at) {
  const int n = (int)at.size();
  std::vector<int> dfs(n, 0), low(n, 0), par(n, -1);
  std::vector<uint8_t> bridgeChild(n, 0);
  int counter = 0;
  struct Frame { int u, parent, next; };
  std::vector<Frame> stack;
  stack.reserve(n);
  for (int s = 0; s < n; s += 1) {
    if (dfs[s]) continue;
    stack.clear();
    stack.push_back({s, -1, 0});
    dfs[s] = low[s] = ++counter;
    while (!stack.empty()) {
      Frame& top = stack.back();
      const int u = top.u;
      const int parent = top.parent;
      if (top.next < at[u].valence) {
        const int v = at[u].neighbor[top.next++];
        if (!dfs[v]) {
          dfs[v] = low[v] = ++counter;
          par[v] = u;
          stack.push_back({v, u, 0});
        } else if (v != parent) {
          low[u] = std::min(low[u], dfs[v]);
        }
      } else {
        stack.pop_back();
        if (parent >= 0) {
          low[parent] = std::min(low[parent], low[u]);
          if (low[u] > dfs[parent]) bridgeChild[u] = 1;
        }
      }
    }
  }
  std::vector<int> sys(n, 0), queue;
  queue.reserve(n);
  int numSys = 0;
  for (int s = 0; s < n; s += 1) {
    if (sys[s]) continue;
    numSys += 1;
    queue.clear();
    queue.push_back(s);
    sys[s] = numSys;
    while (!queue.empty()) {
      const int u = queue.back();
      queue.pop_back();
      for (int j = 0; j < at[u].valence; j += 1) {
        const int v = at[u].neighbor[j];
        if (!sys[v] && !(par[v] == u && bridgeChild[v]) && !(par[u] == v && bridgeChild[u])) {
          sys[v] = numSys;
          queue.push_back(v);
        }
      }
    }
  }
  std::vector<int> size(numSys + 1, 0);
  for (int i = 0; i < n; i += 1) size[sys[i]] += 1;
  for (int i = 0; i < n; i += 1) {
    at[i].nRingSystem = sys[i];
    at[i].nNumAtInRingSystem = size[sys[i]];
  }
}

// is_bond_in_Nmax_memb_ring with GetMinRingSize (ichiring.c), FIFO queue.
inline int isBondInNmaxMembRing(InpAtoms& at, int atNo, int neighOrd, int nMaxRingSize) {
  if (nMaxRingSize < 3) return 0;
  const int n = (int)at.size();
  uint16_t levelStack[256];
  int8_t srcStack[256];
  int qStack[256];
  U16 levelHeap;
  std::vector<int> qHeap;
  I8 srcHeap;
  uint16_t* nAtomLevel = levelStack;
  int8_t* cSource = srcStack;
  int* q = qStack;
  if (n <= 256) {
    std::memset(levelStack, 0, (size_t)n * sizeof(uint16_t));
    std::memset(srcStack, 0, (size_t)n);
  } else {
    levelHeap.assign(n, 0);
    srcHeap.assign(n, 0);
    qHeap.resize(n);
    nAtomLevel = levelHeap.data();
    cSource = srcHeap.data();
    q = qHeap.data();
  }
  int head = 0;
  int tail = 0;
  nAtomLevel[atNo] = 1;
  cSource[atNo] = -1;
  for (int i = 0; i < at[atNo].valence; i += 1) {
    const int nb = at[atNo].neighbor[i];
    nAtomLevel[nb] = 2;
    cSource[nb] = (int8_t)(1 + (i == neighOrd ? 1 : 0));
    q[tail++] = nb;
  }
  int nMinRingSize = MAX_ATOMS + 1;
  for (;;) {
    const int qLen = tail - head;
    if (!qLen) break;
    for (int i = 0; i < qLen; i += 1) {
      const int a = q[head++];
      const int nCurLevel = nAtomLevel[a] + 1;
      if (2 * nCurLevel > nMaxRingSize + 4) {
        if (nMinRingSize < MAX_ATOMS + 1) return nMinRingSize >= nMaxRingSize ? 0 : nMinRingSize;
        return 0;
      }
      for (int j = 0; j < at[a].valence; j += 1) {
        const int next = at[a].neighbor[j];
        if (!nAtomLevel[next]) {
          q[tail++] = next;
          nAtomLevel[next] = nCurLevel;
          cSource[next] = cSource[a];
        } else if (nAtomLevel[next] + 1 >= nCurLevel && cSource[next] != cSource[a]) {
          if (cSource[next] == -1) return -1;
          const int nRingSize = nAtomLevel[next] + nCurLevel - 2;
          if (nRingSize < nMinRingSize) nMinRingSize = nRingSize;
        }
      }
    }
  }
  if (nMinRingSize < MAX_ATOMS + 1) return nMinRingSize >= nMaxRingSize ? 0 : nMinRingSize;
  return 0;
}

inline int isAtomIn3MembRing(InpAtoms& at, int atNo) {
  if (at[atNo].nNumAtInRingSystem < 3) return 0;
  for (int i = 0; i < at[atNo].valence; i += 1) {
    const int nb = at[atNo].neighbor[i];
    if (at[atNo].nRingSystem != at[nb].nRingSystem) continue;
    for (int j = 0; j < at[nb].valence; j += 1) {
      const int nn = at[nb].neighbor[j];
      if (nn == atNo) continue;
      for (int k = 0; k < at[atNo].valence; k += 1) if (at[atNo].neighbor[k] == nn) return 1;
    }
  }
  return 0;
}

inline int bInpAtomHasRequirdNeigh(InpAtoms& at, int cur, int requirdNeighType, int numDbleBonds, int bStereoAtZz) {
  if (at[cur].endpoint) return 0;
  if ((1 & requirdNeighType) && at[cur].num_H) return 0;
  if (2 & requirdNeighType) {
    for (int i = 0; i < at[cur].valence; i += 1) {
      const int ni = at[cur].neighbor[i];
      if (at[ni].valence != 1 || !getEndpointValence(at[ni].el_number)) continue;
      for (int j = i + 1; j < at[cur].valence; j += 1) {
        const int nj = at[cur].neighbor[j];
        if (at[nj].valence != 1 || at[ni].el_number != at[nj].el_number || !getEndpointValence(at[nj].el_number)) continue;
        if (at[ni].num_H != at[nj].num_H && at[ni].elname != "C") return 0;
      }
    }
  }
  if (!bStereoAtZz) {
    for (int i = 0; i < at[cur].valence; i += 1) {
      const std::string& e = at[at[cur].neighbor[i]].elname;
      if (e == "Zz" || e == "Zy") return 0;
    }
  }
  int num1s = 0;
  int numMult = 0;
  int numOther = 0;
  for (int i = 0; i < at[cur].valence; i += 1) {
    switch (at[cur].bond_type[i] & ~BOND_MARK_ALL) {
      case BOND_SINGLE: num1s += 1; break;
      case BOND_DOUBLE: case BOND_ALTERN: case BOND_TAUTOM: case BOND_ALT12NS: numMult += 1; break;
      default: numOther += 1; break;
    }
  }
  if (numOther) return 0;
  if ((numDbleBonds && numDbleBonds > numMult) || (!numDbleBonds && at[cur].valence != num1s)) return 0;
  return 1;
}

// bCanInpAtomBeAStereoCenter's table (NEW_STEREOCENTER_CHECK)
static const char* const SC_ELEM[] = {"C", "Si", "Ge", "Sn", "As", "B", "S", "S", "S", "S", "Se", "Se", "Se", "Se",
  "N", "N", "N", "P", "P", "P", "As"};
static const int SC_CHARGE[] = {0, 0, 0, 0, 1, -1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0};
static const int SC_NUMBONDSANDH[] = {4, 4, 4, 4, 4, 4, 3, 4, 3, 4, 3, 4, 3, 4, 4, 4, 3, 4, 4, 3, 3};
static const int SC_CHEMVALENCEH[] = {4, 4, 4, 4, 4, 4, 4, 6, 3, 5, 4, 6, 3, 5, 5, 4, 3, 4, 5, 3, 3};
static const int SC_HAS3MEMBRING[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0};
static const int SC_REQUIRDNEIGH[] = {0, 0, 0, 0, 3, 0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 3, 3, 2, 2};
constexpr int SC_LENGTH = 21;
constexpr int PHOSPHINE_STEREO = 19;
constexpr int ARSINE_STEREO = 20;

inline int bCanInpAtomBeAStereoCenter(InpAtoms& at, int cur, int bPointedEdgeStereo, int bStereoAtZz) {
  const InpAtom& a = at[cur];
  int ret = 0;
  int i;
  for (i = 0; i < SC_LENGTH; i += 1) {
    if (a.elname == SC_ELEM[i] && a.charge == SC_CHARGE[i] && (!a.radical || a.radical == 1) &&
      a.valence + a.num_H == SC_NUMBONDSANDH[i] && a.chem_bonds_valence + a.num_H == SC_CHEMVALENCEH[i] &&
      (SC_HAS3MEMBRING[i] ? isAtomIn3MembRing(at, cur) : 1) &&
      bInpAtomHasRequirdNeigh(at, cur, SC_REQUIRDNEIGH[i], SC_CHEMVALENCEH[i] - SC_NUMBONDSANDH[i], bStereoAtZz)) {
      ret = SC_NUMBONDSANDH[i];
      break;
    }
  }
  if (i == PHOSPHINE_STEREO && !(bPointedEdgeStereo & PES_BIT_PHOSPHINE_STEREO)) ret = 0;
  if (i == ARSINE_STEREO && !(bPointedEdgeStereo & PES_BIT_ARSINE_STEREO)) ret = 0;
  return ret;
}

inline bool elIn(const std::string& e, std::initializer_list<const char*> list, int q, std::initializer_list<int> qs) {
  auto li = list.begin();
  auto qi = qs.begin();
  for (; li != list.end(); ++li, ++qi) if (e == *li && q == *qi) return true;
  return false;
}
inline bool radOk(int r) { return !r || r == 1; }
inline bool bAtomHasValence3(const InpAtom& a) { return elIn(a.elname, {"N"}, a.charge, {0}) && radOk(a.radical); }
inline bool bCanAtomHaveAStereoBond(const InpAtom& a) {
  return elIn(a.elname, {"C", "Si", "Ge", "N", "N"}, a.charge, {0, 0, 0, 0, 1}) && radOk(a.radical);
}
inline bool bCanAtomBeMiddleAllene(const InpAtom& a) {
  return elIn(a.elname, {"C", "Si", "Ge"}, a.charge, {0, 0, 0}) && radOk(a.radical);
}
inline bool bCanAtomBeTerminalAllene(const InpAtom& a) { return bCanAtomBeMiddleAllene(a); }

inline int bIsSuitableHeteroInpAtom(const InpAtom& a) {
  int val;
  if (a.charge == 0 && radOk(a.radical) && (val = getEndpointValence(a.el_number)) > 0) {
    const int numH = a.num_H;
    if (val == a.chem_bonds_valence + numH) {
      if (val == 2) {
        if (!numH && a.valence == 1) return 0;
      } else if (val == 3) {
        if ((a.valence == 1 && numH == 1) || (a.valence == 2 && numH == 0)) return 1;
      }
    }
  }
  return -1;
}

inline int bIsOxide(InpAtoms& at, int cur) {
  InpAtom& a = at[cur];
  for (int i = 0; i < a.valence; i += 1) {
    const int bt = (a.bond_type[i] &= ~BOND_MARK_ALL);
    const InpAtom& an = at[a.neighbor[i]];
    if (bt == BOND_DOUBLE) {
      if (an.valence == 1 && !an.charge && !an.num_H && !an.radical && getEndpointValence(an.el_number) == 2) return 1;
    } else if (bt == BOND_TAUTOM || bt == BOND_ALT12NS) {
      if (an.valence == 1 && getEndpointValence(an.el_number) == 2) return 1;
    }
  }
  return 0;
}

// get_allowed_stereo_bond_type with ALLOW_TAUT_ATTACHMENTS 1, EXCL_ALL_AROM 0, ADD_6MEMB_AROM 1.
inline int getAllowedStereoBondType(int bondType) {
  const int bt = bondType & ~BOND_MARK_ALL;
  if (bt == BOND_ALTERN) return BOND_ALTERN;
  if (bt == BOND_DOUBLE || bt == BOND_SINGLE) return bt;
  if (bt == BOND_TAUTOM) return BOND_TAUTOM;
  return 0;
}

// GetStereocenter0DParity (ichister.c).
inline int getStereocenter0DParity(InpAtoms& at, int cur, int j1, Ints& nSbNeighOrigAtNumb, int nFlag) {
  int parity = AB_PARITY_NONE;
  if (at[cur].p_parity && (j1 == MAX_NUM_STEREO_ATOM_NEIGH - 1 || j1 == MAX_NUM_STEREO_ATOM_NEIGH)) {
    Ints inp;
    for (int i = 0; i < MAX_NUM_STEREO_ATOM_NEIGH; i += 1) {
      inp.push_back(at[cur].p_orig_at_num[i] == at[cur].orig_at_number ? 0 : at[cur].p_orig_at_num[i]);
    }
    Ints nb(nSbNeighOrigAtNumb.begin(), nSbNeighOrigAtNumb.begin() + j1);
    const int numTransInp = insertionsSortCount(inp, 0, MAX_NUM_STEREO_ATOM_NEIGH, compAtRank);
    const int numTransNeigh = insertionsSortCount(nb, 0, j1, compAtRank);
    bool same = true;
    for (int i = 0; i < j1; i += 1) if (inp[MAX_NUM_STEREO_ATOM_NEIGH - j1 + i] != nb[i]) same = false;
    if (same) {
      if (ATOM_PARITY_WELL_DEF(at[cur].p_parity)) parity = 2 - (numTransInp + numTransNeigh + at[cur].p_parity) % 2;
      else parity = at[cur].p_parity;
      at[cur].bUsed0DParity |= nFlag;
    }
  }
  return parity;
}

// set_stereo_atom_parity with every coordinate zero and no removed explicit hydrogens: the geometry is always too
// short, so the 0D parity decides.
inline int setStereoAtomParity0D(SpAtoms& out, InpAtoms& at, int cur, int bPointedEdgeStereo, int vABParityUnknown,
                                 int bStereoAtZz) {
  out[cur].parity = out[cur].parity2 = out[cur].stereo_atom_parity = out[cur].stereo_atom_parity2 = AB_PARITY_NONE;
  int parity = AB_PARITY_NONE;
  InpAtom& a = at[cur];
  do {   // exit:
    const int nMustHaveNumNeigh = bCanInpAtomBeAStereoCenter(at, cur, bPointedEdgeStereo, bStereoAtZz);
    if (!nMustHaveNumNeigh || a.num_H > NUM_H_ISOTOPES) break;
    int totNumIsoH = 0;
    bool exitNow = false;
    for (int j = 0; j < NUM_H_ISOTOPES; j += 1) {
      if (a.num_iso_H[j] > 1) { exitNow = true; break; }
      totNumIsoH += a.num_iso_H[j];
    }
    if (exitNow) break;
    if (a.cFlags & 1) totNumIsoH = 0;   // AT_FLAG_ISO_H_POINT
    if (a.num_H - totNumIsoH > 1) break;
    // removed explicit H first, then the neighbours (j1 explicit attachments)
    Ints nSbNeighOrigAtNumb;
    for (const RemovedH& h : at.removedH) if (h.neighbor == cur) nSbNeighOrigAtNumb.push_back(h.orig_at_number);
    const int numExplicitH = (int)nSbNeighOrigAtNumb.size();
    for (int j = 0; j < a.valence; j += 1) nSbNeighOrigAtNumb.push_back(at[a.neighbor[j]].orig_at_number);
    const int j1 = std::min((int)nSbNeighOrigAtNumb.size(), MAX_NUM_STEREO_ATOM_NEIGH);
    if (MAX_NUM_STEREO_ATOM_NEIGH != a.valence + numExplicitH && MAX_NUM_STEREO_ATOM_NEIGH - 1 != a.valence + numExplicitH) {
      if (nMustHaveNumNeigh == a.valence + a.num_H && a.num_H > 1) {
        parity = parity == vABParityUnknown ? -vABParityUnknown : -AB_PARITY_UNDF;
      } else {
        parity = AB_PARITY_NONE;
      }
      break;
    }
    // the first bond has zero length: use the 0D parity
    if (j1 > 0) {
      parity = getStereocenter0DParity(at, cur, j1, nSbNeighOrigAtNumb, FlagSC_0D);
      if (parity == AB_PARITY_NONE) parity = AB_PARITY_UNDF;
    }
  } while (false);
  if (!(a.num_H > 1 || parity <= 0)) out[cur].parity = parity;
  if (parity == -AB_PARITY_UNDF || parity == -vABParityUnknown) parity = -parity;
  if (parity < 0) parity = AB_PARITY_NONE;
  out[cur].parity2 = parity;
  parity = PARITY_VAL(out[cur].parity);
  out[cur].stereo_atom_parity = ATOM_PARITY_WELL_DEF(parity) ? AB_PARITY_CALC : parity;
  parity = PARITY_VAL(out[cur].parity2);
  out[cur].stereo_atom_parity2 = ATOM_PARITY_WELL_DEF(parity) ? AB_PARITY_CALC : parity;
  return out[cur].parity2;
}

// GetHalfStereobond0DParity (ichister.c).
inline int getHalfStereobond0DParity(InpAtoms& at, int cur, Ints& nSbNeighOrigAtNumb, int nNumExplictAttachments,
                                     int bondParity, int nFlag) {
  int lastParity = 0;
  InpAtom& a = at[cur];
  for (int m = 0; m < MAX_NUM_STEREO_BONDS && a.sb_parity[m]; m += 1) {
    int icur2nxt = -1;
    int icur2neigh = -1;
    int curParity = 0;
    int nxt;
    int nNextSbAtOrigNumb;
    if (a.sb_ord[m] >= 0 && a.sb_ord[m] < a.valence && (nxt = a.neighbor[a.sb_ord[m]]) >= 0 &&
      at[nxt].valence <= MAX_NUM_STEREO_BONDS && (nNextSbAtOrigNumb = at[nxt].orig_at_number)) {
      for (int i = 0; i < nNumExplictAttachments; i += 1) {
        if (a.sn_orig_at_num[m] == nSbNeighOrigAtNumb[i]) icur2neigh = i;
        else if (nNextSbAtOrigNumb == nSbNeighOrigAtNumb[i]) icur2nxt = i;
      }
      if (icur2neigh >= 0 && icur2nxt >= 0) {
        if (ATOM_PARITY_WELL_DEF(a.sb_parity[m])) {
          const int curOrderParity = (icur2nxt + icur2neigh + (icur2nxt > icur2neigh ? 1 : 0) - 1) % 2;
          curParity = 2 - (curOrderParity + a.sb_parity[m]) % 2;
        } else {
          curParity = a.sb_parity[m];
        }
      }
    } else {
      continue;
    }
    if (!lastParity) {
      lastParity = curParity;
    } else if (lastParity != curParity && curParity) {
      if (ATOM_PARITY_WELL_DEF(lastParity)) {
        if (ATOM_PARITY_WELL_DEF(curParity)) {
          lastParity = 0;
          break;
        }
      } else if (ATOM_PARITY_WELL_DEF(curParity)) {
        lastParity = curParity;
      } else {
        lastParity = std::min(curParity, lastParity);
      }
    }
  }
  if (lastParity) {
    bondParity = lastParity;
    a.bUsed0DParity |= nFlag;
  }
  return bondParity;
}

// half_stereo_bond_parity with zero coordinates and no removed explicit H.
inline int halfStereoBondParity0D(InpAtoms& at, int cur, std::array<int, 3>* zDir) {
  InpAtom& a = at[cur];
  int bondParity = AB_PARITY_UNDF;
  if (zDir && !(*zDir)[0] && !(*zDir)[1] && !(*zDir)[2]) (*zDir)[2] = 100;
  const int numH = a.num_H;
  if (numH > NUM_H_ISOTOPES) return 0;
  if (MAX_NUM_STEREO_BOND_NEIGH < a.valence + numH || MIN_NUM_STEREO_BOND_NEIGH > a.valence + numH) return 0;
  if (!bCanAtomHaveAStereoBond(a)) return 0;
  int numNH = numH;
  if (!(a.cFlags & 1)) {
    for (int j = 0; j < NUM_H_ISOTOPES; j += 1) {
      if (a.num_iso_H[j] > 1) return AB_PARITY_IISO;
      numNH -= a.num_iso_H[j];
    }
  }
  if (numNH > 1) return AB_PARITY_IISO;
  if (numNH < 0) return CT_ISO_H_ERR;
  std::vector<RemovedH> removed;
  for (const RemovedH& h : at.removedH) if (h.neighbor == cur) removed.push_back(h);
  const int numEH = (int)removed.size();
  do {   // exit:
    if (!at.removedH.empty()) {
      if (numEH > 1) return CT_ISO_H_ERR;   // two non-isotopic explicit H
      if (numH - numEH > 1) {
        bondParity = -AB_PARITY_UNDF;
        break;
      }
    }
    if (a.valence + numEH < MIN_NUM_STEREO_BOND_NEIGH) return numH == 1 ? AB_PARITY_UNDF : -AB_PARITY_UNDF;
    const bool bValence3 = bAtomHasValence3(a);
    const int numIsoH0 = numEH;   // explicit non-isotopic H
    if (a.valence + numEH == MIN_NUM_STEREO_BOND_NEIGH && !bValence3 &&
      !((numNH == 1 && !numIsoH0) || (numH == 1 && !numEH))) break;
    const int nNumExplictAttachments = a.valence + numEH;
    Ints nSbNeighOrigAtNumb;
    for (const RemovedH& h : removed) nSbNeighOrigAtNumb.push_back(h.orig_at_number);
    for (int j = 0; j < a.valence; j += 1) nSbNeighOrigAtNumb.push_back(at[a.neighbor[j]].orig_at_number);
    if (nNumExplictAttachments == 2) nSbNeighOrigAtNumb.push_back(0);
    // every bond has zero length
    if (a.sb_parity[0]) {
      bondParity = getHalfStereobond0DParity(at, cur, nSbNeighOrigAtNumb, nNumExplictAttachments, bondParity, FlagSB_0D);
    }
  } while (false);
  if (numH > 1 && bondParity > 0 && !(bondParity & AB_PARITY_0D)) bondParity = -bondParity;
  return bondParity;
}

// FixSb0DParities' p = {p1, p2}
struct P12 { int p1 = 0, p2 = 0; };

// FixSb0DParities (ichister.c).
inline int fixSb0DParities(InpAtoms& at, int chainLength, int at1, int iNext1, std::array<int, 3>& zDir1, int at2, int iNext2,
                           std::array<int, 3>& zDir2, P12& p) {
  int parity1 = AB_PARITY_NONE;
  int parity2 = AB_PARITY_NONE;
  int j1 = -1;
  int j2 = -1;
  const int paritySign = p.p1 < 0 || p.p2 < 0 ? -1 : 1;
  int abs1 = std::abs(p.p1);
  int abs2 = std::abs(p.p2);
  for (int k = 0; k < MAX_NUM_STEREO_BONDS && at[at1].sb_parity[k]; k += 1) {
    if (at[at1].sb_ord[k] == iNext1) {
      parity1 = at[at1].sb_parity[k];
      j1 = k;
    }
  }
  for (int k = 0; k < MAX_NUM_STEREO_BONDS && at[at2].sb_parity[k]; k += 1) {
    if (at[at2].sb_ord[k] == iNext2) {
      parity2 = at[at2].sb_parity[k];
      j2 = k;
    }
  }
  auto mix = [](int absP, int par) {
    return ATOM_PARITY_WELL_DEF(par) ? absP : ATOM_PARITY_WELL_DEF(absP) ? par : std::min(absP, par);
  };
  switch ((j1 >= 0 ? 1 : 0) + 2 * (j2 >= 0 ? 1 : 0)) {
    case 0:
      p.p1 = p.p2 = paritySign * AB_PARITY_UNDF;
      return 0;
    case 1:
    case 2:
      p.p1 = p.p2 = AB_PARITY_NONE;
      return -1;
    default: {
      const int sw = (!(ATOM_PARITY_WELL_DEF(abs1) && ATOM_PARITY_WELL_DEF(parity1)) ? 1 : 0) +
        2 * (!(ATOM_PARITY_WELL_DEF(abs2) && ATOM_PARITY_WELL_DEF(parity2)) ? 1 : 0);
      if (sw == 1) {
        p.p1 = paritySign * mix(abs1, parity1);
        p.p2 = paritySign * abs2;
        return -1;
      }
      if (sw == 2) {
        p.p1 = paritySign * abs1;
        p.p2 = paritySign * mix(abs2, parity2);
        return -1;
      }
      if (sw == 3) {
        abs1 = mix(abs1, parity1);
        abs2 = mix(abs2, parity2);
        p.p1 = p.p2 = paritySign * std::min(abs1, abs2);
        return -1;
      }
    }
  }
  p.p1 = paritySign * abs1;
  p.p2 = paritySign * abs2;
  if (chainLength % 2) {
    const bool w1 = (at[at1].bUsed0DParity & FlagSB_0D) != 0;
    const bool w2 = (at[at2].bUsed0DParity & FlagSB_0D) != 0;
    // with zero coordinates |r12| is below MIN_BOND_LEN whenever only one z_dir is wrong
    if (w1 || w2) {
      zDir1[0] = 100;
      zDir1[1] = zDir1[2] = 0;
      zDir2[0] = zDir2[1] = 0;
      zDir2[2] = 100;
    }
  }
  return 0;
}

inline int dotProdChar3(const std::array<int, 3>& a, const std::array<int, 3>& b) {
  int prod = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / 100;   // Math.trunc of an integer quotient
  if (prod > 100) prod = 100;
  else if (prod < -100) prod = -100;
  return prod;
}

// triple_prod_char with zero coordinates (0D allene). The one place this chunk does real arithmetic (doubles, as JS).
inline int tripleProdChar0D(InpAtoms& at, int at1, int at2, const std::array<int, 3>& zDir1, const std::array<int, 3>& zDir2) {
  const double p0[3] = {(double)zDir1[0], (double)zDir1[1], (double)zDir1[2]};
  const double p2[3] = {(double)zDir2[0], (double)zDir2[1], (double)zDir2[2]};
  double p1[3] = {0, 0, 0};
  if (at[at1].bUsed0DParity || at[at2].bUsed0DParity) {
    p1[0] = 0;
    p1[1] = 1;
    p1[2] = 0;
  } else {
    return 0;
  }
  auto norm = [](const double* v, double* o) {
    const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l < 1e-6) return false;
    o[0] = v[0] / l;
    o[1] = v[1] / l;
    o[2] = v[2] / l;
    return true;
  };
  double a[3], b[3], c[3];
  const bool okA = norm(p0, a);
  const bool okB = norm(p1, b);
  const bool okC = norm(p2, c);
  if (!okA || !okB || !okC) return 0;
  const double ab[3] = {a[1] * b[2] - a[2] * b[1], -(a[0] * b[2] - a[2] * b[0]), a[0] * b[1] - a[1] * b[0]};
  const double len = 100 * (ab[0] * c[0] + ab[1] * c[1] + ab[2] * c[2]);
  return len >= 0 ? (int)std::floor(len + 0.5) : -(int)std::floor(0.5 - len);
}

inline int halfStereoBondAction(int nParity, int bUnknown, int bIsotopic, int vABParityUnknown) {
  const int NEG = 0x10;
  const int UNK = 0x20;
  if (nParity == AB_PARITY_NONE) return AB_PARITY_NONE;
  if (nParity == vABParityUnknown) nParity = AB_PARITY_ODD | UNK;
  if (nParity == -vABParityUnknown) nParity = AB_PARITY_ODD | UNK | NEG;
  if (nParity < 0) nParity = (nParity == -AB_PARITY_EVEN ? AB_PARITY_ODD : -nParity) | NEG;
  else if (nParity == AB_PARITY_EVEN) nParity = AB_PARITY_ODD;
  if (bUnknown) nParity |= UNK;
  if (bIsotopic) {
    switch (nParity) {
      case AB_PARITY_ODD: case AB_PARITY_ODD | NEG: return AB_PARITY_CALC;
      case AB_PARITY_ODD | UNK: case AB_PARITY_UNDF | UNK: case AB_PARITY_ODD | UNK | NEG: case AB_PARITY_UNDF | UNK | NEG:
        return vABParityUnknown;
      case AB_PARITY_IISO: case AB_PARITY_IISO | UNK: return AB_PARITY_NONE;
      case AB_PARITY_UNDF: case AB_PARITY_UNDF | NEG: return AB_PARITY_UNDF;
      default: return -1;
    }
  }
  switch (nParity) {
    case AB_PARITY_ODD: return AB_PARITY_CALC;
    case AB_PARITY_ODD | UNK: case AB_PARITY_UNDF | UNK: return vABParityUnknown;
    case AB_PARITY_UNDF: return AB_PARITY_UNDF;
    case AB_PARITY_ODD | UNK | NEG: case AB_PARITY_ODD | NEG: case AB_PARITY_IISO: case AB_PARITY_IISO | UNK:
    case AB_PARITY_UNDF | NEG: case AB_PARITY_UNDF | UNK | NEG:
      return AB_PARITY_NONE;
    default: return -1;
  }
}

// the sp_ATOM stereo-bond fields with suffix sfx ("" or "2"), as the JS reads them by name
struct SbFields { std::array<int, 3>* neighbor; std::array<int, 3>* ord; std::array<int, 3>* z_prod; std::array<int, 3>* parity; };
inline SbFields sbFields(SpAtom& o, const std::string& sfx) {
  if (sfx == "2") return {&o.stereo_bond_neighbor2, &o.stereo_bond_ord2, &o.stereo_bond_z_prod2, &o.stereo_bond_parity2};
  return {&o.stereo_bond_neighbor, &o.stereo_bond_ord, &o.stereo_bond_z_prod, &o.stereo_bond_parity};
}

inline int saveAStereoBond(int zProd, int resultAction, int at1, int ord1, SpAtom& o1, const std::string& sfx, int at2,
                           int ord2, SpAtom& o2) {
  const SbFields f1 = sbFields(o1, sfx);
  const SbFields f2 = sbFields(o2, sfx);
  auto& nb1 = *f1.neighbor;
  auto& nb2 = *f2.neighbor;
  int i1;
  int i2;
  for (i1 = 0; i1 < MAX_NUM_STEREO_BONDS && nb1[i1]; i1 += 1);
  for (i2 = 0; i2 < MAX_NUM_STEREO_BONDS && nb2[i2]; i2 += 1);
  if (i1 == MAX_NUM_STEREO_BONDS || i2 == MAX_NUM_STEREO_BONDS) return 0;
  (*f1.parity)[i1] = (*f2.parity)[i2] = resultAction;
  nb1[i1] = at2 + 1;
  (*f1.ord)[i1] = ord1;
  nb2[i2] = at1 + 1;
  (*f2.ord)[i2] = ord2;
  (*f1.z_prod)[i1] = (*f2.z_prod)[i2] = sChar(zProd);
  return 1;
}

// set_stereo_bonds_parity (ichister.c), zero coordinates.
inline int setStereoBondsParity(SpAtoms& out, InpAtoms& at, int at1, int nMode, int minSbRingSize, int vABParityUnknown) {
  InpAtom& a1 = at[at1];
  if (MAX_NUM_STEREO_BOND_NEIGH < a1.valence + a1.num_H || MIN_NUM_STEREO_BOND_NEIGH > a1.valence + a1.num_H) return 0;
  if (!bCanAtomHaveAStereoBond(a1)) return 0;
  if (a1.c_point) return 0;
  if (!a1.num_H && a1.valence == 2 && getAllowedStereoBondType(a1.bond_type[0]) == BOND_DOUBLE &&
    getAllowedStereoBondType(a1.bond_type[1]) == BOND_DOUBLE) return 0;
  int num2s1 = 0;
  int numAlt1 = 0;
  int chainLength = 0;
  int numChains = 0;
  int numWrongBonds1 = 0;
  int num2sHetero[2] = {0, 0};
  int typeN = 0;
  if (a1.num_H == 0 && a1.charge == 0 && a1.radical == 0 && getEndpointValence(a1.el_number) == 3) {
    if (a1.valence == 2 && a1.chem_bonds_valence == 3) typeN = 1;
    else if (a1.valence == 3 && a1.chem_bonds_valence == 5) typeN = 2;
  }
  int allAt2[MAX_NUM_STEREO_BOND_NEIGH + 1];
  int allPos1[MAX_NUM_STEREO_BOND_NEIGH + 1];
  int allPos2[MAX_NUM_STEREO_BOND_NEIGH + 1];
  int allUnkn[MAX_NUM_STEREO_BOND_NEIGH + 1];
  int numStereoBonds = 0;
  for (int iNext1 = 0; iNext1 < a1.valence; iNext1 += 1) {
    int nUnknown = a1.bond_stereo[iNext1] == STEREO_DBLE_EITHER ? 1 : 0;
    int bondType = getAllowedStereoBondType(a1.bond_type[iNext1]);
    int at2 = -1;
    int nextAt2 = 0;
    if (bondType == BOND_ALTERN || bondType == BOND_DOUBLE) {
      at2 = a1.neighbor[iNext1];
      nextAt2 = at1;
    }
    int curChainLength = 0;
    if (bondType == BOND_ALTERN) {
      numAlt1 += 1;
      if (a1.nRingSystem != at[at2].nRingSystem) continue;
      if ((nMode & CMODE_NO_ALT_SBONDS) || !bCanAtomHaveAStereoBond(at[at2])) continue;
    } else if (bondType == BOND_DOUBLE) {
      num2s1 += 1;
      if (bCanAtomBeTerminalAllene(a1)) {
        bool bAllene;
        while ((bAllene = !at[at2].num_H && at[at2].valence == 2 &&
          getAllowedStereoBondType(at[at2].bond_type[0]) == BOND_DOUBLE &&
          getAllowedStereoBondType(at[at2].bond_type[1]) == BOND_DOUBLE) && bCanAtomBeMiddleAllene(at[at2])) {
          const int k = at[at2].neighbor[0] == nextAt2 ? 1 : 0;
          nextAt2 = at2;
          nUnknown += at[at2].bond_stereo[k] == STEREO_DBLE_EITHER ? 1 : 0;
          at2 = at[at2].neighbor[k];
          curChainLength += 1;
        }
        if (curChainLength) {
          numChains += 1;
          if (bAllene || !bCanAtomBeTerminalAllene(at[at2])) continue;
          chainLength = curChainLength;
        }
      }
      int n2sh;
      if (!curChainLength && (n2sh = bIsSuitableHeteroInpAtom(at[at2])) >= 0) num2sHetero[n2sh] += 1;
      if (!curChainLength && !bCanAtomHaveAStereoBond(at[at2])) continue;
    } else if (bondType == BOND_SINGLE || bondType == BOND_TAUTOM) {
      continue;
    } else {
      numWrongBonds1 += 1;
      continue;
    }
    bool bFound = at2 >= 0 && at1 > at2;
    int iNext2 = -1;
    if (bFound) {
      InpAtom& a2 = at[at2];
      if (MAX_NUM_STEREO_BOND_NEIGH < a2.valence + a2.num_H || MIN_NUM_STEREO_BOND_NEIGH > a2.valence + a2.num_H) continue;
      int num2s2 = 0;
      int numAlt2 = 0;
      int num2sHeteroNext[2] = {0, 0};
      int typeNNext = 0;
      if (a2.num_H == 0 && a2.charge == 0 && a2.radical == 0 && getEndpointValence(a2.el_number) == 3) {
        if (a2.valence == 2 && a2.chem_bonds_valence == 3) typeNNext = 1;
        else if (a2.valence == 3 && a2.chem_bonds_valence == 5) typeNNext = 2;
      }
      int numWrongBonds2 = 0;
      for (int j = 0; j < a2.valence; j += 1) {
        bondType = getAllowedStereoBondType(a2.bond_type[j]);
        if (!bondType) {
          numWrongBonds2 += 1;
          continue;
        }
        if (bondType == BOND_DOUBLE) {
          num2s2 += 1;
          const int n2sh = bIsSuitableHeteroInpAtom(at[a2.neighbor[j]]);
          if (n2sh >= 0) num2sHeteroNext[n2sh] += 1;
        } else {
          numAlt2 += bondType == BOND_ALTERN ? 1 : 0;
        }
        if (a2.neighbor[j] == nextAt2) iNext2 = j;
      }
      if (numWrongBonds2 > 1 || (numWrongBonds2 && a2.valence <= 2) ||
        (numAlt2 > 0 ? 1 : 0) + (num2s2 > 0 ? 1 : 0) != 1 || iNext2 < 0) {
        bFound = false;
      } else if (a2.c_point) {
        bFound = false;
      } else if (num2s2 > 2) {
        bFound = false;
      } else if ((typeN | typeNNext) == 3 && ((typeN == 2 && !bIsOxide(at, at1)) || (typeNNext == 2 && !bIsOxide(at, at2)))) {
        bFound = false;
      } else if (num2s2 == 2) {
        if (!(!chainLength && (num2sHeteroNext[0] | num2sHeteroNext[1]) == 1 && a2.valence + a2.num_H == 3 &&
          a2.chem_bonds_valence + a2.num_H == 5 && getEndpointValence(a2.el_number) == 3 && (!typeN || bIsOxide(at, at2)))) {
          bFound = false;
        }
      }
      if (chainLength && numAlt2) return 0;
    }
    if (bFound) {
      allPos1[numStereoBonds] = iNext1;
      allPos2[numStereoBonds] = iNext2;
      allAt2[numStereoBonds] = at2;
      allUnkn[numStereoBonds] = nUnknown;
      numStereoBonds += 1;
    }
  }
  if (numChains > 1) return 0;
  if (numWrongBonds1 > 1 || (numWrongBonds1 && a1.valence <= 2)) return 0;
  if (chainLength && (numStereoBonds != 1 || numAlt1 || chainLength > MAX_CUMULENE_LEN)) return 0;
  if ((numAlt1 > 0 ? 1 : 0) + (num2s1 > 0 ? 1 : 0) != 1 || !numStereoBonds) return 0;
  if (num2s1 > 1) {
    if (!(num2s1 == 2 && typeN == 2 && (num2sHetero[0] | num2sHetero[1]) == 1 && a1.valence + a1.num_H == 3 &&
      a1.chem_bonds_valence + a1.num_H == 5 && getEndpointValence(a1.el_number) == 3)) return 0;
  }
  int numStoredIsotopic = 0;
  int stop = 0;
  for (int k = 0; k < numStereoBonds; k += 1) {
    std::array<int, 3> zDir1 = {0, 0, 0};
    std::array<int, 3> zDir2 = {0, 0, 0};
    const int chainLenBits = MAKE_BITS_CUMULENE_LEN(chainLength);
    const int at2 = allAt2[k];
    const int iNext1 = allPos1[k];
    if (a1.nRingSystem == at[at2].nRingSystem) {
      const int j = isBondInNmaxMembRing(at, at1, iNext1, minSbRingSize);
      if (j > 0) continue;
      if (j < 0) return CT_STEREOBOND_ERROR;
    }
    const int iNext2 = allPos2[k];
    const int nUnknown = allUnkn[k];
    int curParity = halfStereoBondParity0D(at, at1, &zDir1);
    int nextParity = halfStereoBondParity0D(at, at2, &zDir2);
    if (returnedError(curParity) || returnedError(nextParity)) return CT_CALC_STEREO_ERR;
    if ((at[at1].bUsed0DParity & FlagSB_0D) || (at[at2].bUsed0DParity & FlagSB_0D)) {
      P12 p;
      p.p1 = curParity;
      p.p2 = nextParity;
      fixSb0DParities(at, chainLength, at1, iNext1, zDir1, at2, iNext2, zDir2, p);
      curParity = p.p1;
      nextParity = p.p2;
    }
    if (curParity == AB_PARITY_NONE || std::abs(curParity) == AB_PARITY_IISO) continue;
    if (nextParity == AB_PARITY_NONE || std::abs(nextParity) == AB_PARITY_IISO) continue;
    int curAction = halfStereoBondAction(curParity, nUnknown, 0, vABParityUnknown);
    int nextAction = halfStereoBondAction(nextParity, nUnknown, 0, vABParityUnknown);
    int resultAction = std::min(curAction, nextAction);
    if (resultAction == -1) stop = 1;
    const int absCur = std::abs(curParity);
    const int absNext = std::abs(nextParity);
    const bool curDef = ATOM_PARITY_WELL_DEF(absCur);
    const bool nextDef = ATOM_PARITY_WELL_DEF(absNext);
    int dotProdZ;
    if (curDef && nextDef) {
      dotProdZ = chainLenBits && BOND_CHAIN_LEN(chainLenBits) % 2 ? tripleProdChar0D(at, at1, at2, zDir1, zDir2)
                                                                   : dotProdChar3(zDir1, zDir2);
      if (std::abs(dotProdZ) < MIN_DOT_PROD) resultAction = std::min(resultAction, AB_PARITY_UNDF);
    } else {
      dotProdZ = 0;
    }
    SpAtom& o1 = out[at1];
    SpAtom& o2 = out[at2];
    if (resultAction != AB_PARITY_NONE && resultAction != -1) {
      if (curParity > 0 && nextParity > 0) {
        if (saveAStereoBond(dotProdZ, resultAction | chainLenBits, at1, iNext1, o1, "", at2, iNext2, o2)) {
          if (!o1.parity || (curDef && !ATOM_PARITY_WELL_DEF(std::abs(o1.parity)))) {
            o1.parity = curParity;
            o1.z_dir = zDir1;
          }
          if (!o2.parity || (nextDef && !ATOM_PARITY_WELL_DEF(std::abs(o2.parity)))) {
            o2.parity = nextParity;
            o2.z_dir = zDir2;
          }
        }
      }
    }
    curAction = halfStereoBondAction(curParity, nUnknown, 1, vABParityUnknown);
    nextAction = halfStereoBondAction(nextParity, nUnknown, 1, vABParityUnknown);
    resultAction = std::min(curAction, nextAction);
    if (resultAction != AB_PARITY_NONE && resultAction != -1) {
      if (absCur > 0 && absNext > 0) {
        if (saveAStereoBond(dotProdZ, resultAction | chainLenBits, at1, iNext1, o1, "2", at2, iNext2, o2)) {
          if (!o1.parity2 || (curDef && !ATOM_PARITY_WELL_DEF(std::abs(o1.parity2)))) {
            o1.parity2 = absCur;
            if (!o1.parity) o1.z_dir = zDir1;
          }
          if (!o2.parity2 || (nextDef && !ATOM_PARITY_WELL_DEF(std::abs(o2.parity2)))) {
            o2.parity2 = absNext;
            if (!o2.parity) o2.z_dir = zDir2;
          }
          numStoredIsotopic += 1;
        }
      }
    } else if (resultAction == -1) {
      stop = 1;
    }
  }
  if (stop) return CT_CALC_STEREO_ERR;
  return numStoredIsotopic;
}

// set_stereo_parity's main loop.
inline void setStereoParity(SpAtoms& out, InpAtoms& at, int nMode, int bPointedEdgeStereo, int vABParityUnknown,
                            int bStereoAtZz, int minSbRingSize) {
  for (SpAtom& o : out) {
    o.parity = o.parity2 = 0;
    std::fill(o.stereo_bond_neighbor.begin(), o.stereo_bond_neighbor.end(), 0);
    std::fill(o.stereo_bond_neighbor2.begin(), o.stereo_bond_neighbor2.end(), 0);
    std::fill(o.stereo_bond_ord.begin(), o.stereo_bond_ord.end(), 0);
    std::fill(o.stereo_bond_ord2.begin(), o.stereo_bond_ord2.end(), 0);
    std::fill(o.stereo_bond_z_prod.begin(), o.stereo_bond_z_prod.end(), 0);
    std::fill(o.stereo_bond_z_prod2.begin(), o.stereo_bond_z_prod2.end(), 0);
    std::fill(o.stereo_bond_parity.begin(), o.stereo_bond_parity.end(), 0);
    std::fill(o.stereo_bond_parity2.begin(), o.stereo_bond_parity2.end(), 0);
  }
  for (int i = 0; i < (int)at.size(); i += 1) {
    const int isStereo = setStereoAtomParity0D(out, at, i, bPointedEdgeStereo, vABParityUnknown, bStereoAtZz);
    if (!isStereo) {
      const int r = setStereoBondsParity(out, at, i, nMode, minSbRingSize, vABParityUnknown);
      if (returnedError(r)) throw std::runtime_error("inchi-canon: stereo bond perception error " + std::to_string(r));
    }
  }
}

}  // namespace lf::chem::inchi::detail
namespace lf::chem::inchi::detail {

/* ------------------------------------------- input, Canon_INChI3, output */

static const char* const PARITY_CHAR[] = {"", "-", "+", "u", "?"};
constexpr int VAB_PARITY_UNKNOWN = AB_PARITY_UNDF;   // standard InChI: unknown is written as undefined
constexpr int STD_PES = 15;   // bPointedEdgeStereo in a standard InChI: point-edge, phosphine, arsine, sp3 fix

// The inp_ATOM fields the perception reads, from the comp.
inline InpAtoms inpAtomsFromComp(const Comp& comp) {
  InpAtoms at;
  at.reserve(comp.atoms.size());
  for (size_t i = 0; i < comp.atoms.size(); ++i) {
    const CompAtom& a = comp.atoms[i];
    if (!a.bondTypes || a.bondTypes->size() != a.neighbors.size()) {
      throw std::runtime_error("inchi-canon: stereo needs atoms[" + std::to_string(i) +
                               "].bondTypes, one library bond type per neighbour");
    }
    const Ints& bondType = *a.bondTypes;
    int cbv;
    if (!a.chemBondsValence) {
      cbv = 0;
      for (int t : bondType) cbv += t;
    } else {
      cbv = *a.chemBondsValence;
    }
    InpAtom& x = at.emplace_back();
    x.elname = elname(a.z);
    x.el_number = a.z;
    x.neighbor = a.neighbors;
    x.valence = (int)a.neighbors.size();
    x.bond_type = bondType;
    x.bond_stereo.assign(a.neighbors.size(), 0);
    x.chem_bonds_valence = cbv;
    x.num_H = a.hTotal ? *a.hTotal : a.numH;
    x.charge = a.charge;
    x.radical = a.radical;
    x.endpoint = a.inpEndpoint ? *a.inpEndpoint : a.endpoint;   // perception runs before charge-only t-groups are dropped
    x.c_point = a.cPoint;
    x.cFlags = 0;
    x.orig_at_number = (a.origIndex ? *a.origIndex : (int)i) + 1;
  }
  markRingSystems(at);
  // removed explicit terminal H (at_removed_H): only their neighbour and number are read
  at.removedH.reserve(comp.removedH.size());
  for (const auto& h : comp.removedH) at.removedH.push_back(RemovedH{h.neighbor, h.origIndex + 1, 0});
  return at;
}

// PARITY_OF[s]: odd, even, unknown, undefined; 0 for anything else (JS: undefined)
inline int parityOf(const std::string& s) {
  if (s == "odd") return AB_PARITY_ODD;
  if (s == "even") return AB_PARITY_EVEN;
  if (s == "unknown") return 3;
  if (s == "undefined") return 4;
  return 0;
}

inline int indexOf(const Ints& v, int x) {
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i] == x) return (int)i;
  return -1;
}

// Extract0DParities (readinch.c) for tetrahedral and double-bond stereo0D, as RDKit passes them.
inline void ingestStereo0D(InpAtoms& at, const std::vector<Stereo0D>& stereo0D) {
  const int n = (int)at.size();
  auto& rem = at.removedH;
  auto origOf = [&](int k) { return k < n ? at[k].orig_at_number : rem[k - n].orig_at_number; };
  auto isNeighbor = [&](int a, int k) {
    return k < n ? indexOf(at[a].neighbor, k) >= 0 : rem[k - n].neighbor == a;
  };
  const int total = n + (int)rem.size();
  for (const auto& s : stereo0D) {
    const int inParity = parityOf(s.parity);
    if (!inParity) continue;
    const Ints& nb = s.neighbor;
    if (nb.size() < 4) continue;
    if (s.type == 't') {
      const int a2 = s.central;
      if (a2 < 0 || a2 >= n) continue;
      int j;
      int kPrev = -1;
      for (j = 0; j < 4; j += 1) {
        const int k = nb[j];
        if (k < 0 || k >= total || kPrev == k) break;
        if (k != a2 && !isNeighbor(a2, k)) break;
        kPrev = k;
      }
      if (j != 4) continue;
      int p;
      if (inParity == AB_PARITY_ODD) p = AB_PARITY_ODD;
      else if (inParity == AB_PARITY_EVEN) p = AB_PARITY_EVEN;
      else if (inParity == 4) p = AB_PARITY_UNDF;
      else p = VAB_PARITY_UNKNOWN;
      at[a2].p_parity = p;
      for (int q = 0; q < 4; q += 1) at[a2].p_orig_at_num[q] = origOf(nb[q]);
    } else if (s.type == 'b') {
      int j;
      int kPrev = -1;
      for (j = 0; j < 4; j += 1) {
        const int k = nb[j];
        if (k < 0 || k >= total || kPrev == k) break;
        kPrev = k;
      }
      if (j != 4) continue;
      const int i1n = nb[0], i1 = nb[1], i2 = nb[2], i2n = nb[3];
      if (i1 >= n || i2 >= n) continue;
      // sn_ord is -1 for a removed explicit H; only sn_orig_at_num is read
      const int q1 = i1n < n ? indexOf(at[i1].neighbor, i1n) : (isNeighbor(i1, i1n) ? -1 : -2);
      const int q2 = i2n < n ? indexOf(at[i2].neighbor, i2n) : (isNeighbor(i2, i2n) ? -1 : -2);
      const int p1 = indexOf(at[i1].neighbor, i2);
      const int p2 = indexOf(at[i2].neighbor, i1);
      if (q1 < -1 || q2 < -1 || (q1 == -1 && i1n < n) || (q2 == -1 && i2n < n)) continue;
      if (p1 < 0 || p2 < 0) {
        throw std::runtime_error("inchi-canon: 0D stereo across a cumulene is not implemented");
      }
      int j1;
      int j2;
      for (j1 = 0; j1 < MAX_NUM_STEREO_BONDS && at[i1].sb_parity[j1]; j1 += 1);
      for (j2 = 0; j2 < MAX_NUM_STEREO_BONDS && at[i2].sb_parity[j2]; j2 += 1);
      if (j1 >= MAX_NUM_STEREO_BONDS || j2 >= MAX_NUM_STEREO_BONDS) continue;
      if (inParity == AB_PARITY_ODD) {
        at[i1].sb_parity[j1] = AB_PARITY_ODD;
        at[i2].sb_parity[j2] = AB_PARITY_EVEN;
      } else if (inParity == AB_PARITY_EVEN) {
        at[i1].sb_parity[j1] = AB_PARITY_ODD;
        at[i2].sb_parity[j2] = AB_PARITY_ODD;
      } else if (inParity == 4) {
        at[i1].sb_parity[j1] = at[i2].sb_parity[j2] = AB_PARITY_UNDF;
      } else {
        at[i1].sb_parity[j1] = at[i2].sb_parity[j2] = VAB_PARITY_UNKNOWN;
      }
      at[i1].sb_ord[j1] = p1;
      at[i1].sn_ord[j1] = q1;
      at[i1].sn_orig_at_num[j1] = origOf(i1n);
      at[i2].sb_ord[j2] = p2;
      at[i2].sn_ord[j2] = q2;
      at[i2].sn_orig_at_num[j2] = origOf(i2n);
    }
  }
  // FixUnkn0DStereoBonds
  for (auto& a : at) {
    for (int m = 0; m < MAX_NUM_STEREO_BONDS && a.sb_parity[m]; m += 1) {
      if (a.sb_parity[m] == AB_PARITY_UNKN) a.bond_stereo[a.sb_ord[m]] = STEREO_DBLE_EITHER;
    }
  }
}

inline SpAtom newSpAtom(const InpAtom& a, int endpoint) {
  SpAtom s;
  s.neighbor = a.neighbor;
  s.valence = a.valence;
  s.num_H = a.num_H;
  s.endpoint = endpoint;
  s.nRingSystem = a.nRingSystem;
  s.el_number = a.el_number;
  s.orig_at_number = a.orig_at_number;
  return s;
}

struct CtStereo { std::vector<CarbEntry> carb; std::vector<DbleEntry> dble; };
inline CtStereo newCtStereo(int numAtoms) {
  CtStereo s;
  s.carb.resize(numAtoms + 1);
  s.dble.resize(3 * numAtoms + 1);
  return s;
}

// Perception, then Canon_INChI3's non-isotopic stereo canonicalization (VI-A and VI-B), then the INChI_Stereo
// content: the stereo-tie-broken rank and the /t, /b, /m, /s content.
inline void stereoNumbering(const Comp& comp, ConstNumbering& c, Numbering& result) {
  const int numAtoms = c.numAtoms;
  const int numAtTg = c.numAtTg;
  InpAtoms inp = inpAtomsFromComp(comp);
  ingestStereo0D(inp, *comp.stereo0D);
  SpAtoms at;
  for (size_t i = 0; i < inp.size(); ++i) at.push_back(newSpAtom(inp[i], comp.atoms[i].endpoint));
  setStereoParity(at, inp, 0, STD_PES, VAB_PARITY_UNKNOWN, 0, MIN_SB_RING_SIZE);
  // noStereo
  result.hasStereo = true;
  result.stereoCentres.clear();
  result.stereoBonds.clear();
  result.inverted = false;
  result.absolute = false;
  bool anyStereo = false;
  for (const auto& a : at)
    if (a.parity || a.stereo_bond_neighbor[0]) anyStereo = true;
  if (numAtoms <= 1 || !anyStereo) return;

  const int vAB = VAB_PARITY_UNKNOWN;
  const int numMax = numAtTg;
  U16 nAtomNumber(c.nAtomNumberCanon->begin(), c.nAtomNumberCanon->begin() + numMax);
  U16 nRank(c.nCanonRank->begin(), c.nCanonRank->begin() + numMax);
  U16 nSymmRank(c.nSymmRank->begin(), c.nSymmRank->begin() + numMax);
  U16 nTempRank(numMax, 0);
  int nNumCurrRanks;
  {
    fixCanonEquivalenceInfo(numAtTg, &nSymmRank, &nRank, &nTempRank, &nAtomNumber);
    int k = 0;
    for (int i = 0; i < numAtTg; i += 1)
      if (i == 0 || nRank[nAtomNumber[i]] != nRank[nAtomNumber[i - 1]]) k += 1;
    nNumCurrRanks = k;
  }
  CtStereo nonInv = newCtStereo(numAtoms);
  CtStereo inv = newCtStereo(numAtoms);
  CanonStat pCS;
  pCS.LinearCTStereoCarb = &nonInv.carb;
  pCS.LinearCTStereoDble = &nonInv.dble;
  pCS.nLenLinearCTStereoCarb = 0;
  pCS.nLenLinearCTStereoDble = 0;
  pCS.nMaxLenLinearCTStereoCarb = (int)nonInv.carb.size();
  pCS.nMaxLenLinearCTStereoDble = (int)nonInv.dble.size();
  pCS.bRankUsedForStereo = I8(numAtoms, 0);
  pCS.bAtomUsedForStereo = I8(numAtoms, 0);
  pCS.nPrevAtomNumber = U16(c.nAtomNumberCanon->begin(), c.nAtomNumberCanon->begin() + numMax);
  pCS.nSymmRank = U16(c.nSymmRank->begin(), c.nSymmRank->begin() + numMax);
  pCS.bFirstCT = 1;
  pCS.bKeepSymmRank = 0;
  pCS.bStereoIsBetter = 0;
  U16* nCanonRankFrom = c.nCanonRank;
  U16* nAtomNumberCanonFrom = c.nAtomNumberCanon;
  int ret = fillOutStereoParities(at, numAtoms, nCanonRankFrom, nAtomNumberCanonFrom, &nRank, &nAtomNumber, pCS, 0);
  if (returnedError(ret) || ret < 0) throw std::runtime_error("inchi-canon: FillOutStereoParities " + std::to_string(ret));
  U16 nCanonRankStereo(numMax, 0);
  U16 nSymmStereo(numMax + 1, 0);
  CurTree curTree;
  curTreeAlloc(curTree, numAtTg);
  RankStack stk1, stk2;
  stk1[0] = &nRank;
  stk1[1] = &nAtomNumber;
  stk2[0] = &nRank;
  stk2[1] = &nAtomNumber;
  auto zeroStacks = [&]() {
    for (int n = 2; stk1[n]; n += 1) (*stk1[n])[0] = 0;
    for (int n = 2; stk2[n]; n += 1) (*stk2[n])[0] = 0;
  };
  zeroStacks();
  pCS.bKeepSymmRank = 0;
  pCS.bFirstCT = 1;
  NonStereoWork nsWork;
  MapCtx X = mapCtx(at, numAtoms, numAtTg, numMax, nCanonRankFrom, nAtomNumberCanonFrom, &nCanonRankStereo,
                    &nSymmRank, &nTempRank, &nSymmStereo, *c.neighList, pCS, &curTree, vAB);
  X.nsWork = &nsWork;
  ret = mapStereoBonds4(X, 0, stk1, 0, stk2, 0, nNumCurrRanks, 0);
  if (returnedError(ret) || !ret) throw std::runtime_error("inchi-canon: map_stereo_bonds4 " + std::to_string(ret));
  const int lenDble = pCS.nLenLinearCTStereoDble;
  const int lenCarb = pCS.nLenLinearCTStereoCarb;

  // VI-B: inverted stereo
  for (int i = 0; i < lenDble; i += 1) copyDble(inv.dble[i], nonInv.dble[i]);
  for (int i = 0; i < lenCarb; i += 1) copyCarb(inv.carb[i], nonInv.carb[i]);
  pCS.LinearCTStereoDble = &inv.dble;
  pCS.LinearCTStereoCarb = &inv.carb;
  U16 nCanonRankStereoInv = nCanonRankStereo;
  int lenDbleInv = lenDble;
  int lenCarbInv = lenCarb;
  ret = invertStereo(at, numAtTg, &nCanonRankStereo, &nTempRank, pCS, 1);
  if (returnedError(ret)) throw std::runtime_error("inchi-canon: InvertStereo " + std::to_string(ret));
  int bCmpStereo = 0;
  if (ret > 0) {
    zeroStacks();
    pCS.bKeepSymmRank = 0;
    pCS.bFirstCT = 1;
    curTreeSetPos(&curTree, 0);
    MapCtx Xi = X;
    Xi.nCanonRankTo = &nCanonRankStereoInv;
    ret = mapStereoBonds4(Xi, 0, stk1, 0, stk2, 0, nNumCurrRanks, 0);
    if (returnedError(ret) || !ret)
      throw std::runtime_error("inchi-canon: map_stereo_bonds4 (inverted) " + std::to_string(ret));
    lenDbleInv = pCS.nLenLinearCTStereoDble;
    lenCarbInv = pCS.nLenLinearCTStereoCarb;
    pCS.LinearCTStereoDble = &nonInv.dble;
    pCS.LinearCTStereoCarb = &nonInv.carb;
    pCS.nLenLinearCTStereoDble = lenDble;
    pCS.nLenLinearCTStereoCarb = lenCarb;
    if (lenDbleInv != lenDble || lenCarbInv != lenCarb) throw std::runtime_error("inchi-canon: CT_CALC_STEREO_ERR");
    ret = invertStereo(at, numAtTg, &nCanonRankStereo, &nTempRank, pCS, 0);
    if (returnedError(ret)) throw std::runtime_error("inchi-canon: InvertStereo back " + std::to_string(ret));
    bCmpStereo = 2 + compareLinCtStereo(&inv.dble, lenDbleInv, &inv.carb, lenCarbInv, &nonInv.dble, lenDble,
                                        &nonInv.carb, lenCarb);
  } else {
    pCS.LinearCTStereoDble = &nonInv.dble;
    pCS.LinearCTStereoCarb = &nonInv.carb;
    pCS.nLenLinearCTStereoDble = lenDble;
    pCS.nLenLinearCTStereoCarb = lenCarb;
  }
  (void)bCmpStereo;

  // CopyLinearCTStereoToINChIStereo
  auto ordOf = [&](U16& rankArr) {
    Ints ord(numAtTg, 0);
    for (int i = 0; i < numAtTg; i += 1) ord[rankArr[i] - 1] = i;
    return ord;
  };
  Ints pCanonOrd = ordOf(nCanonRankStereo);
  Ints pCanonOrdInv = ordOf(nCanonRankStereoInv);
  struct { Ints nNumber, t_parity, nNumberInv, t_parityInv; std::vector<DbleEntry> bonds; } S;
  for (int i = 0; i < lenCarb; i += 1) {
    S.nNumber.push_back(nonInv.carb[i].at_num);
    S.t_parity.push_back(nonInv.carb[i].parity);
    S.nNumberInv.push_back(inv.carb[i].at_num);
    S.t_parityInv.push_back(inv.carb[i].parity);
  }
  int nCenters = lenCarb;
  int nCentersInv = lenCarb;
  auto copy2 = [&](DbleEntry& e, Ints& ord, U16& rankArr, bool isInv) {
    int j = ord[e.at_num1 - 1];
    int cumuleneLen = BOND_CHAIN_LEN(at[j].stereo_bond_parity[0]);
    int nextJ = 0;
    if (cumuleneLen % 2 && !at[j].stereo_bond_neighbor[1]) {
      nextJ = at[j].neighbor[at[j].stereo_bond_ord[0]];
      for (cumuleneLen = (cumuleneLen - 1) / 2; cumuleneLen && at[nextJ].valence == 2; cumuleneLen -= 1) {
        const int nn = j == at[nextJ].neighbor[0] ? 1 : 0;
        j = nextJ;
        nextJ = at[nextJ].neighbor[nn];
      }
    } else {
      cumuleneLen = -1;
    }
    if (!cumuleneLen) {
      Ints& num = isInv ? S.nNumberInv : S.nNumber;
      Ints& par = isInv ? S.t_parityInv : S.t_parity;
      const int atNum = rankArr[nextJ];
      const int count = isInv ? nCentersInv : nCenters;
      int q;
      for (q = 0; q < count && S.nNumber[q] < atNum; q += 1);   // sic: positions by nNumber even for Inv
      num.insert(num.begin() + q, atNum);
      par.insert(par.begin() + q, e.parity);
      if (isInv) nCentersInv += 1;
      else nCenters += 1;
      return 1;
    }
    if (!isInv) S.bonds.push_back(DbleEntry{e.at_num1, e.at_num2, e.parity});
    return 0;
  };
  for (int i = 0; i < lenDble; i += 1) {
    const int bA = copy2(nonInv.dble[i], pCanonOrd, nCanonRankStereo, false);
    const int bAI = copy2(inv.dble[i], pCanonOrdInv, nCanonRankStereoInv, true);
    std::vector<DbleEntry> one1{nonInv.dble[i]}, one2{inv.dble[i]};
    if (bA != bAI || (!bA && compareLinCtStereoDble(&one1, 1, &one2, 1))) {
      throw std::runtime_error("inchi-canon: double bond stereo differs between absolute and inverted");
    }
  }
  if (nCentersInv != nCenters)
    throw std::runtime_error("inchi-canon: different number of stereo centres in Abs and Inv");
  int diff = 0;
  for (int i = 0; i < nCenters; i += 1) {
    if (S.nNumberInv[i] != S.nNumber[i]) {
      diff = S.nNumberInv[i] > S.nNumber[i] ? 2 : -2;
      break;
    }
    if (S.t_parityInv[i] != S.t_parity[i]) {
      diff = S.t_parityInv[i] > S.t_parity[i] ? 1 : -1;
      break;
    }
  }
  const int nCompInv2Abs = diff > 0 ? 1 : diff < 0 ? -1 : 0;
  Ints* nNumber = &S.nNumber;
  Ints* tParity = &S.t_parity;
  U16* finalRank = &nCanonRankStereo;
  if (nCompInv2Abs == -1) {
    nNumber = &S.nNumberInv;
    tParity = &S.t_parityInv;
    finalRank = &nCanonRankStereoInv;
  }
  // UnmarkAllUndefinedUnknownStereo (standard: REQ_MODE_SC_IGN_ALL_UU | REQ_MODE_SB_IGN_ALL_UU)
  if (!nCompInv2Abs && nCenters > 0) {
    bool all = true;
    for (int i = 0; i < nCenters; i += 1)
      if (ATOM_PARITY_WELL_DEF((*tParity)[i])) all = false;
    if (all) nCenters = 0;
  }
  std::vector<DbleEntry> bonds = S.bonds;
  if (!bonds.empty()) {
    bool all = true;
    for (const auto& b : bonds)
      if (ATOM_PARITY_WELL_DEF(b.parity)) all = false;
    if (all) bonds.clear();
  }
  Ints ordFinal = ordOf(*finalRank);
  result.rank.assign(finalRank->begin(), finalRank->begin() + numAtoms);
  result.tgroupRank.clear();
  for (int g = 0; g < numAtTg - numAtoms; g += 1) result.tgroupRank.push_back((*finalRank)[numAtoms + g] - numAtoms);
  for (int i = 0; i < nCenters; i += 1) {
    const int r = (*nNumber)[i];
    result.stereoCentres.push_back(StereoCentre{ordFinal[r - 1], r, PARITY_CHAR[(*tParity)[i]]});
  }
  for (const auto& b : bonds) {
    result.stereoBonds.push_back(StereoBond{ordFinal[b.at_num1 - 1], ordFinal[b.at_num2 - 1], b.at_num1, b.at_num2,
                                            PARITY_CHAR[b.parity]});
  }
  result.inverted = nCenters > 0 && nCompInv2Abs == -1;
  result.absolute = nCenters > 0 && nCompInv2Abs != 0;
  result.compInv2Abs = nCompInv2Abs;
}

}  // namespace lf::chem::inchi::detail

/* ===================================================================== */
/*                       ORDER OF THE COMPONENTS                          */
/* ===================================================================== */

namespace lf::chem::inchi {

// a component as parseInchi returns it (and inchiLayers builds it): what orderComponents reads
struct OrderGroup { std::vector<int> endpoints; int hydrogens = 0, minus = 0; };
struct OrderCentre { int atom = 0; std::string parity; };
struct OrderBond { int a = 0, b = 0; std::string parity; };
struct OrderComponent {
  std::vector<std::string> atoms;                 // element symbols, canonical order
  std::vector<std::pair<int, int>> bonds;
  std::vector<int> fixedH;
  std::vector<OrderGroup> groups;
  int charge = 0;
  std::vector<OrderCentre> stereoCentres;
  std::vector<OrderBond> stereoBonds;
  std::optional<int> compInv2Abs;
  bool inverted = false;
};

namespace detail {

// STEREO_PARITY: "-" 1, "+" 2, "u" 3, "?" 4
inline int stereoParity(const std::string& p) {
  if (p == "-") return 1;
  if (p == "+") return 2;
  if (p == "u") return 3;
  if (p == "?") return 4;
  throw std::runtime_error("inchi-canon: unknown stereo parity " + p);
}

using HillTerm = std::pair<std::string, int>;

// GetElementAndCount (ichimake.c) over a parsed formula: [symbol, count] pairs, "C" read as "A".
inline std::vector<HillTerm> hillTerms(const std::vector<std::string>& atoms, int numH) {
  std::vector<std::string> keys;   // insertion order, as a JS Map
  std::vector<int> counts;
  for (const auto& a : atoms) {
    auto it = std::find(keys.begin(), keys.end(), a);
    if (it == keys.end()) {
      keys.push_back(a);
      counts.push_back(1);
    } else {
      counts[it - keys.begin()] += 1;
    }
  }
  auto countOf = [&](const std::string& e) {
    auto it = std::find(keys.begin(), keys.end(), e);
    return it == keys.end() ? 0 : counts[it - keys.begin()];
  };
  std::vector<HillTerm> terms;
  const int64_t totalH64 = (int64_t)numH + (int64_t)countOf("H");
  if (totalH64 < 0 || totalH64 > std::numeric_limits<int>::max())
    throw std::runtime_error("inchi-canon: hydrogen count overflow");
  const int totalH = (int)totalH64;
  const bool hasC = std::find(keys.begin(), keys.end(), "C") != keys.end();
  if (hasC) {
    terms.push_back({"C", countOf("C")});
    if (totalH) terms.push_back({"H", totalH});
  }
  std::vector<std::string> others;
  for (const auto& e : keys)
    if (e != "C" && e != "H") others.push_back(e);
  std::sort(others.begin(), others.end());
  bool hDone = hasC || !totalH;
  for (const auto& e : others) {
    if (!hDone && std::string("H") < e) {
      terms.push_back({"H", totalH});
      hDone = true;
    }
    terms.push_back({e, countOf(e)});
  }
  if (!hDone) terms.push_back({"H", totalH});
  for (auto& t : terms)
    if (t.first == "C") t.first = "A";
  return terms;
}

inline int cmpInt(int a, int b) noexcept { return a < b ? -1 : (a > b ? 1 : 0); }
inline int cmpI64(int64_t a, int64_t b) noexcept { return a < b ? -1 : (a > b ? 1 : 0); }
inline int cmpSize(size_t a, size_t b) noexcept { return a < b ? -1 : (a > b ? 1 : 0); }

struct HillCompare { int ret = 0; int64_t numH1 = 0, numH2 = 0; };

// CompareHillFormulasNoH (ichimake.c): returns [ret, numH1, numH2].
inline HillCompare compareHillFormulasNoH(const std::vector<HillTerm>& t1, const std::vector<HillTerm>& t2) {
  int64_t numH1 = 0;
  int64_t numH2 = 0;
  size_t i1 = 0;
  size_t i2 = 0;
  const HillTerm END{"Zzz", 99999};
  for (;;) {
    bool end1 = !(i1 < t1.size());
    HillTerm e1 = end1 ? END : t1[i1++];
    if (!end1 && e1.first == "H") {
      numH1 += (int64_t)e1.second;
      end1 = !(i1 < t1.size());
      e1 = end1 ? END : t1[i1++];
    }
    bool end2 = !(i2 < t2.size());
    HillTerm e2 = end2 ? END : t2[i2++];
    if (!end2 && e2.first == "H") {
      numH2 += (int64_t)e2.second;
      end2 = !(i2 < t2.size());
      e2 = end2 ? END : t2[i2++];
    }
    if (e1.first != e2.first) return HillCompare{e1.first < e2.first ? -1 : 1, numH1, numH2};
    if (const int c = cmpInt(e2.second, e1.second)) return HillCompare{c, numH1, numH2};
    if (end1 || end2) return HillCompare{0, numH1, numH2};
  }
}

struct SortStereo { Ints nNumber, t_parity, nBondAtom1, nBondAtom2, b_parity; int nCompInv2Abs = 0; };
struct SortKey {
  int n = 0;
  Ints z, ct, numHPerAtom, taut;
  std::vector<HillTerm> hill;
  SortStereo stereo;
  int charge = 0;
};

// The INChI fields CompINChI2 reads, from a component as parseInchi would return it.
inline SortKey inchiSortKey(const OrderComponent& c) {
  if (c.atoms.size() >= (size_t)std::numeric_limits<int>::max())
    throw std::runtime_error("inchi-canon: component atom count overflow");
  const int n = (int)c.atoms.size();
  if (c.fixedH.size() < c.atoms.size())
    throw std::runtime_error("inchi-canon: fixedH shorter than atoms");
  SortKey k;
  k.n = n;
  const auto& syms = lf::elementSymbols();
  for (const auto& sym : c.atoms) {
    std::string up = sym;
    for (auto& ch : up) ch = (char)std::toupper((unsigned char)ch);
    auto it = std::find(syms.begin(), syms.end(), up);
    k.z.push_back(it == syms.end() ? 0 : (int)(it - syms.begin()) + 1);
  }
  std::vector<Ints> nb(n);
  for (const auto& bd : c.bonds) {
    if (bd.first < 0 || bd.first >= n || bd.second < 0 || bd.second >= n || bd.first == bd.second)
      throw std::runtime_error("inchi-canon: bond endpoint out of range");
    nb[bd.first].push_back(bd.second);
    nb[bd.second].push_back(bd.first);
  }
  for (int r = 0; r < n; r += 1) {
    k.ct.push_back(r + 1);
    Ints below;
    for (int x : nb[r])
      if (x < r) below.push_back(x);
    std::sort(below.begin(), below.end());
    for (int x : below) k.ct.push_back(x + 1);
  }
  if (!c.groups.empty()) {
    if (c.groups.size() > (size_t)std::numeric_limits<int>::max())
      throw std::runtime_error("inchi-canon: tautomer group count overflow");
    k.taut.push_back((int)c.groups.size());
    for (const auto& g : c.groups) {
      if (g.endpoints.size() > (size_t)(std::numeric_limits<int>::max() - 2))
        throw std::runtime_error("inchi-canon: tautomer group endpoint count overflow");
      k.taut.push_back((int)g.endpoints.size() + 2);
      k.taut.push_back(g.hydrogens);
      k.taut.push_back(g.minus);
      Ints eps = g.endpoints;
      std::sort(eps.begin(), eps.end());
      for (int e : eps) {
        if (e < 0 || e == std::numeric_limits<int>::max())
          throw std::runtime_error("inchi-canon: tautomer endpoint index out of range");
        k.taut.push_back(e + 1);
      }
    }
  }
  int64_t numH = 0;
  for (int h : c.fixedH) {
    if (h < 0 || numH > (int64_t)std::numeric_limits<int>::max() - (int64_t)h)
      throw std::runtime_error("inchi-canon: hydrogen count overflow");
    numH += (int64_t)h;
  }
  for (const auto& g : c.groups) {
    if (g.hydrogens < 0 || numH > (int64_t)std::numeric_limits<int>::max() - (int64_t)g.hydrogens)
      throw std::runtime_error("inchi-canon: hydrogen count overflow");
    numH += (int64_t)g.hydrogens;
  }
  k.numHPerAtom = c.fixedH;
  k.hill = hillTerms(c.atoms, (int)numH);
  for (const auto& t : c.stereoCentres) {
    if (t.atom < 0 || t.atom == std::numeric_limits<int>::max())
      throw std::runtime_error("inchi-canon: stereo centre atom index out of range");
    k.stereo.nNumber.push_back(t.atom + 1);
    k.stereo.t_parity.push_back(stereoParity(t.parity));
  }
  for (const auto& b : c.stereoBonds) {
    if (b.a < 0 || b.b < 0 || b.a == std::numeric_limits<int>::max() || b.b == std::numeric_limits<int>::max())
      throw std::runtime_error("inchi-canon: stereo bond atom index out of range");
    k.stereo.nBondAtom1.push_back(std::max(b.a, b.b) + 1);
    k.stereo.nBondAtom2.push_back(std::min(b.a, b.b) + 1);
    k.stereo.b_parity.push_back(stereoParity(b.parity));
  }
  k.stereo.nCompInv2Abs = c.compInv2Abs ? *c.compInv2Abs : (c.inverted ? -1 : 0);
  k.charge = c.charge;
  return k;
}

// CompareInchiStereo (ichimake.c), no relative/racemic flags.
inline int compareInchiStereo(const SortStereo& s1, const SortStereo& s2) {
  size_t num = std::min(s2.b_parity.size(), s1.b_parity.size());
  int ret;
  for (size_t i = 0; i < num; i += 1) {
    if ((ret = cmpInt(s2.nBondAtom1[i], s1.nBondAtom1[i]))) return ret;
    if ((ret = cmpInt(s2.nBondAtom2[i], s1.nBondAtom2[i]))) return ret;
    if ((ret = cmpInt(s2.b_parity[i], s1.b_parity[i]))) return ret;
  }
  ret = cmpSize(s2.b_parity.size(), s1.b_parity.size());
  if (ret) return ret;
  num = std::min(s2.nNumber.size(), s1.nNumber.size());
  for (size_t i = 0; i < num; i += 1) {
    if ((ret = cmpInt(s2.nNumber[i], s1.nNumber[i]))) return ret;
    if ((ret = cmpInt(s2.t_parity[i], s1.t_parity[i]))) return ret;
  }
  if ((ret = cmpSize(s2.nNumber.size(), s1.nNumber.size()))) return ret;
  return (s2.nCompInv2Abs < 0 ? 1 : 0) - (s1.nCompInv2Abs < 0 ? 1 : 0);
}

// CompINChI2 (ichimake.c) for a standard InChI: one (mobile-H) INChI per component, no isotopes.
inline int compINChI2(const SortKey& i1, const SortKey& i2) {
  const HillCompare h = compareHillFormulasNoH(i1.hill, i2.hill);
  int ret = h.ret;
  if (ret) return ret;
  if ((ret = cmpInt(i2.n, i1.n))) return ret;
  for (int i = 0; i < i1.n; i += 1)
    if ((ret = cmpInt(i2.z[i], i1.z[i]))) return ret;
  if ((ret = cmpSize(i2.ct.size(), i1.ct.size()))) return ret;
  for (size_t i = 0; i < i2.ct.size(); i += 1)
    if ((ret = cmpInt(i2.ct[i], i1.ct[i]))) return ret;
  if ((ret = cmpI64(h.numH2, h.numH1))) return ret;
  for (int i = 0; i < i1.n; i += 1) {
    const int h1 = i1.numHPerAtom[i];
    const int h2 = i2.numHPerAtom[i];
    if (h2 != h1) return !h2 ? 1 : !h1 ? -1 : cmpInt(h2, h1);
  }
  // CompareTautNonIsoPartOfINChI
  if ((ret = cmpSize(i2.taut.size(), i1.taut.size()))) return ret;
  for (size_t i = 0; i < i1.taut.size(); i += 1)
    if ((ret = cmpInt(i2.taut[i], i1.taut[i]))) return ret;
  if ((ret = compareInchiStereo(i1.stereo, i2.stereo))) return ret;
  // isotopic parts: none
  if (i2.charge && i1.charge) return cmpInt(i1.charge, i2.charge);
  return (i1.charge ? 1 : 0) - (i2.charge ? 1 : 0);
}

}  // namespace detail

// The order in which a standard InChI writes its components (CompINChITaut2: CompINChI2 for the mobile-H layers,
// then for the fixed-H ones - the same INChI in a standard InChI - then the input component order). `components`
// must be in the library's input component order. Returns the indices of `components` in InChI order. Isotopic
// layers and deleted (bare proton) components are not handled.
inline std::vector<int> orderComponents(const std::vector<OrderComponent>& components) {
  if (components.size() <= 1) return components.empty() ? std::vector<int>{} : std::vector<int>{0};
  using namespace detail;
  std::vector<SortKey> keys;
  keys.reserve(components.size());
  for (const auto& c : components) keys.push_back(inchiSortKey(c));
  std::vector<int> idx;
  for (size_t i = 0; i < components.size(); ++i) idx.push_back((int)i);
  // a total order (ties broken by index), so std::stable_sort gives the JS sort's answer
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    int r = compINChI2(keys[a], keys[b]);
    if (!r) r = compINChI2(keys[a], keys[b]);
    if (!r) r = a - b;
    return r < 0;
  });
  return idx;
}

}  // namespace lf::chem::inchi
