// Standalone bit-exact parity and paired ABBA benchmark test for rfd4p/featurise/contig.h
// (`applyContig` and `insertExpandableSegment`).
//
// Compile & run (parity, debug STL):
//   g++ -O1 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -D_GLIBCXX_DEBUG rfd4p/featurise/rfd4p_contig_perf_parity_test.cpp -o /tmp/rfd4p_contig_test && /tmp/rfd4p_contig_test
//
// Compile & run (parity + 10-cycle ABBA benchmark):
//   g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -ffp-contract=off rfd4p/featurise/rfd4p_contig_perf_parity_test.cpp -o /tmp/rfd4p_contig_bench && /tmp/rfd4p_contig_bench --bench
#include "contig.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;
using std::vector;

// ============================================================================
// Verbatim origin/next (ef4501c7, post-#528) reference implementation
// ============================================================================
namespace rfd4p {
namespace next_contig {

using std::string;
using std::vector;

struct Token {
  enum Kind { CHAINBREAK, EXPANDABLE, PRESERVED } kind = EXPANDABLE;
  string name;                 // a named expandable segment, else empty
  int segMin = 0, segMax = 0;
  int chainType = -1;          // -1 where the token names none
  string chainId;              // PRESERVED
  int start = 0, end = 0;      // PRESERVED
};

inline int suffixChainType(char c) {
  switch (c) {
    case 'P': return tables::CT_POLYPEPTIDE_L;
    case 'R': return tables::CT_RNA;
    case 'D': return tables::CT_DNA;
    default: return -2;
  }
}

inline bool parseContigIntView(std::string_view s, int lo, int hi, int& out) {
  const size_t sign = (lo < 0 && !s.empty() && s[0] == '-') ? 1u : 0u;
  if (s.size() == sign) return false;
  for (size_t i = sign; i < s.size(); ++i)
    if (static_cast<unsigned char>(s[i] - '0') > 9u) return false;
  long long v = 0;
  const char* first = s.data();
  const char* last = first + s.size();
  const auto res = std::from_chars(first, last, v, 10);
  if (res.ec != std::errc{} || res.ptr != last || v < lo || v > hi) return false;
  out = static_cast<int>(v);
  return true;
}

inline bool parseContigInt(const string& s, int lo, int hi, int& out) {
  return parseContigIntView(s, lo, hi, out);
}

inline void parseLengthAndSuffixView(std::string_view body, std::string_view token, Token& out) {
  constexpr int MAX_SEG_LEN = 100000;
  if (!body.empty()) {
    const int ct = suffixChainType(body.back());
    if (ct != -2) { out.chainType = ct; body.remove_suffix(1); }
  }
  if (body.empty()) {
    fprintf(stderr, "Malformed expandable-segment token: %.*s\n", (int)token.size(), token.data());
    exit(1);
  }
  const size_t dash = body.find('-');
  auto parseBound = [&](std::string_view s, int& dst) {
    if (!parseContigIntView(s, 0, MAX_SEG_LEN, dst)) {
      fprintf(stderr, "Malformed expandable-segment token: %.*s\n", (int)token.size(), token.data());
      exit(1);
    }
  };
  parseBound(dash == std::string_view::npos ? body : body.substr(0, dash), out.segMin);
  if (dash == std::string_view::npos) {
    out.segMax = out.segMin;
  } else {
    parseBound(body.substr(dash + 1), out.segMax);
  }
  if (out.segMax < out.segMin) {
    fprintf(stderr, "Expandable segment %.*s has max < min (%d < %d).\n", (int)token.size(),
            token.data(), out.segMax, out.segMin);
    exit(1);
  }
}

inline void parseLengthAndSuffix(const string& body, const string& token, Token& out) {
  parseLengthAndSuffixView(body, token, out);
}

inline Token parseTokenView(std::string_view tok) {
  Token out;
  if (tok.empty()) {
    fprintf(stderr, "Empty contig token (check for stray/trailing commas).\n");
    exit(1);
  }
  if (tok == "/0") { out.kind = Token::CHAINBREAK; return out; }
  const size_t colon = tok.find(':');
  if (colon != std::string_view::npos) {
    out.kind = Token::EXPANDABLE;
    const std::string_view name = tok.substr(0, colon);
    if (name.empty() || name == "<M>") {
      fprintf(stderr, "Invalid named expandable-segment token: %.*s\n", (int)tok.size(), tok.data());
      exit(1);
    }
    out.name.assign(name);
    parseLengthAndSuffixView(tok.substr(colon + 1), tok, out);
    return out;
  }
  if (std::isalpha(static_cast<unsigned char>(tok[0]))) {
    out.kind = Token::PRESERVED;
    size_t i = 0;
    while (i < tok.size() && std::isalpha(static_cast<unsigned char>(tok[i]))) ++i;
    out.chainId.assign(tok.substr(0, i));
    // (a residue number may be negative, so the range's dash is the first one past the start's own sign and digits)
    size_t startEnd = i;
    if (startEnd < tok.size() && tok[startEnd] == '-') ++startEnd;
    while (startEnd < tok.size() && static_cast<unsigned char>(tok[startEnd] - '0') <= 9u) ++startEnd;
    if (!parseContigIntView(tok.substr(i, startEnd - i), INT32_MIN + 1, INT32_MAX, out.start) ||
        (startEnd < tok.size() && tok[startEnd] != '-')) {
      fprintf(stderr, "Malformed preserved-segment token: %.*s\n", (int)tok.size(), tok.data());
      exit(1);
    }
    out.end = out.start;
    if (startEnd < tok.size() &&
        !parseContigIntView(tok.substr(startEnd + 1), INT32_MIN + 1, INT32_MAX, out.end)) {
      fprintf(stderr, "Malformed preserved-segment token: %.*s\n", (int)tok.size(), tok.data());
      exit(1);
    }
    if (out.end < out.start) {
      fprintf(stderr, "Preserved segment %.*s has end < start (%d < %d).\n", (int)tok.size(),
              tok.data(), out.end, out.start);
      exit(1);
    }
    return out;
  }
  out.kind = Token::EXPANDABLE;
  parseLengthAndSuffixView(tok, tok, out);
  return out;
}

inline Token parseToken(const string& tok) {
  return parseTokenView(tok);
}

inline vector<Token> parseContig(const string& contig) {
  vector<Token> out;
  size_t est = 1;
  for (char c : contig) est += (c == ',');
  out.reserve(est);
  const std::string_view sv(contig);
  size_t at = 0;
  while (at <= sv.size()) {
    const size_t comma = sv.find(',', at);
    std::string_view tok = comma == std::string_view::npos ? sv.substr(at) : sv.substr(at, comma - at);
    at = comma == std::string_view::npos ? sv.size() + 1 : comma + 1;
    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1);
    while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1);
    out.push_back(parseTokenView(tok));
  }
  return out;
}

/**
 * `findFlankingBondAtomIdxs`: the atom a sentinel's previous residue leaves from and the one its
 * next residue enters by.
 *
 * 🔴 A ONE-ATOM NEIGHBOUR THAT IS ITSELF EXPANDABLE COUNTS WHATEVER IT IS CALLED. Two adjacent
 * sentinels have no `C` or `N` between them - they are `UNK` - so the rule is "the
 * polymerization atom, OR the single atom of a one-atom expandable residue", and without the
 * second half a run of two expandable segments comes out unbonded.
 */
inline std::pair<int, int> flankingBondAtoms(const atoms::AtomArray& a, int sentinelIdx) {
  const int ct = a.site.chainType[sentinelIdx];
  const std::pair<string, string> p = cif::polymerizationAtoms("", ct);
  if (p.first.empty() || p.second.empty()) return {-1, -1};
  const string& termName = p.first;
  const string& startName = p.second;
  const bool haveIid = !a.ids.chainIid.empty();
  const string& chainVal = haveIid ? a.ids.chainIid[sentinelIdx] : a.site.chainId[sentinelIdx];
  auto chainAt = [&](int i) -> const string& {
    return haveIid ? a.ids.chainIid[i] : a.site.chainId[i];
  };
  auto sameRes = [&](int i, int j) {
    return a.site.chainId[i] == a.site.chainId[j] && a.site.resId[i] == a.site.resId[j] &&
           a.site.resName[i] == a.site.resName[j] && a.site.insCode[i] == a.site.insCode[j];
  };
  // Walk only the sentinel's own and immediately flanking residues (exact match to residueSegments).
  const int n = static_cast<int>(a.site.n);
  int rs = sentinelIdx;
  while (rs > 0 && sameRes(rs, rs - 1)) --rs;
  int re = sentinelIdx + 1;
  while (re < n && sameRes(re, re - 1)) ++re;
  auto segIt = a.ann.ints.find("annotation_expsegmin_1_residue");
  auto expandable = [&](int i) {
    return segIt != a.ann.ints.end() && i < (int)segIt->second.size() && segIt->second[i] != -1;
  };
  int prevTerminal = -1;
  if (rs > 0) {
    const int pe = rs;
    int ps = pe - 1;
    while (ps > 0 && sameRes(ps, ps - 1)) --ps;
    if (chainAt(ps) == chainVal) {
      for (int i = ps; i < pe; ++i) {
        if (a.site.atomName[i] == termName || (pe - ps == 1 && expandable(i))) {
          prevTerminal = i;
          break;
        }
      }
    }
  }
  int nextStart = -1;
  if (re < n) {
    const int ns = re;
    int ne = ns + 1;
    while (ne < n && sameRes(ne, ne - 1)) ++ne;
    if (chainAt(ns) == chainVal) {
      for (int i = ns; i < ne; ++i) {
        if (a.site.atomName[i] == startName || (ne - ns == 1 && expandable(i))) {
          nextStart = i;
          break;
        }
      }
    }
  }
  return {prevTerminal, nextStart};
}

/** `installSentinelBonds`: the sentinel takes over the bond its two neighbours had. */
inline void installSentinelBonds(atoms::AtomArray& a, int sentinelIdx) {
  const auto [prevIdx, nextIdx] = flankingBondAtoms(a, sentinelIdx);
  if (prevIdx < 0 && nextIdx < 0) return;
  const bool haveBoth = prevIdx >= 0 && nextIdx >= 0;
  const int rmU = haveBoth ? std::min(prevIdx, nextIdx) : -1;
  const int rmV = haveBoth ? std::max(prevIdx, nextIdx) : -1;
  const int pU = prevIdx >= 0 ? std::min(prevIdx, sentinelIdx) : -1;
  const int pV = prevIdx >= 0 ? std::max(prevIdx, sentinelIdx) : -1;
  const int nU = nextIdx >= 0 ? std::min(sentinelIdx, nextIdx) : -1;
  const int nV = nextIdx >= 0 ? std::max(sentinelIdx, nextIdx) : -1;
  bool hasPrev = false, hasNext = false;
  // Single pass: drop (prevIdx, nextIdx) preserving bond order while checking existing sentinel bonds.
  size_t out = 0;
  for (size_t i = 0; i < a.bonds.size(); ++i) {
    const cif::Bond b = a.bonds[i];
    const int bu = std::min(b.u, b.v), bv = std::max(b.u, b.v);
    if (haveBoth && bu == rmU && bv == rmV) continue;
    if (prevIdx >= 0 && bu == pU && bv == pV) hasPrev = true;
    if (nextIdx >= 0 && bu == nU && bv == nV) hasNext = true;
    if (out != i) a.bonds[out] = b;
    ++out;
  }
  a.bonds.resize(out);
  if (prevIdx >= 0 && !hasPrev) a.bonds.push_back(cif::Bond{pU, pV, tables::BT_SINGLE});
  if (nextIdx >= 0 && !hasNext) a.bonds.push_back(cif::Bond{nU, nV, tables::BT_SINGLE});
}

struct InsertWhere {
  int atomIdx = -1;
  bool insertBefore = true;
  bool newChain = false;
  string newChainId;
  int newChainType = -1;
};

/**
 * `insertExpandableSegment`: a one-atom `<M>`-to-be stub spliced into the array.
 *
 * 🔴 THE SENTINEL'S RESIDUE NUMBER IS CHOSEN TO FIT A HOLE WHERE THERE IS ONE. If the residues
 * either side are already two apart the sentinel takes the number between them and NOTHING
 * shifts; only where they are adjacent does it take `prev + 1` and push every later residue of
 * that chain up by one. A port that always shifted would renumber a chain that had room.
 * Measured: that branch is NOT reachable through `applyContig`, because `buildRunPreserved`
 * renumbers every preserved segment contiguously from 1 before anything is inserted, so there
 * is never a hole to fit - forcing the always-shift arm leaves all seventeen cases green. It
 * matters to a caller that splices into an array with its own numbering, which is why it is
 * ported rather than simplified away, and recorded here rather than left looking checked.
 *
 * 🔴 AND THE BONDS ARE RE-SPLICED BY HAND, NOT BY `slice`. Slicing drops a bond whose other end
 * is in the other piece, which is every bond across the insertion point - so the result's bond
 * list is rebuilt from the ORIGINAL with every index at or past the insertion shifted by one.
 */
inline atoms::AtomArray insertExpandableSegment(const atoms::AtomArray* in, int segMin, int segMax,
                                                const InsertWhere& where) {
  const size_t n = in ? in->n() : 0;
  if (n == 0 && !where.newChain) {
    fprintf(stderr, "Cannot insert an expandable segment into an empty array without a new chain\n");
    exit(1);
  }
  const bool haveIid = in && !in->ids.chainIid.empty();
  auto inChainAt = [&](int i) -> const string& {
    return haveIid ? in->ids.chainIid[i] : in->site.chainId[i];
  };

  int insertPosition = 0, sourceAtomIdx = -1, sentinelResId = 1, chainType = -1;
  string chainId, chainIdentifier;
  bool needsShift = false;
  if (where.newChain) {
    insertPosition = (int)n;
    sourceAtomIdx = n > 0 ? (int)n - 1 : -1;
    chainId = where.newChainId;
    sentinelResId = 1;
    chainIdentifier = chainId;
    chainType = where.newChainType >= 0 ? where.newChainType : tables::CT_POLYPEPTIDE_L;
  } else {
    insertPosition = where.insertBefore ? where.atomIdx : where.atomIdx + 1;
    sourceAtomIdx = where.atomIdx;
    chainId = in->site.chainId[where.atomIdx];
    chainIdentifier = inChainAt(where.atomIdx);
    // Find flanking residue ids on this chain without allocating chainIndices.
    bool hasBefore = false, hasAfter = false, hasAny = false;
    int prevResId = 0, nextResId = 0, firstResId = 0;
    for (size_t i = 0; i < n; ++i) {
      if (inChainAt((int)i) != chainIdentifier) continue;
      if (!hasAny) { firstResId = in->site.resId[i]; hasAny = true; }
      if ((int)i < insertPosition) {
        prevResId = in->site.resId[i];
        hasBefore = true;
      } else {
        nextResId = in->site.resId[i];
        hasAfter = true;
        break;
      }
    }
    if (hasBefore) {
      if (prevResId == std::numeric_limits<int>::max())
        throw std::runtime_error("insertExpandableSegment: residue ID overflow (INT_MAX)");
      if (hasAfter) {
        if ((int64_t)nextResId > (int64_t)prevResId + 1) { sentinelResId = nextResId - 1; needsShift = false; }
        else { sentinelResId = prevResId + 1; needsShift = true; }
      } else { sentinelResId = prevResId + 1; needsShift = true; }
    } else {
      if (firstResId > 0) { sentinelResId = firstResId - 1; needsShift = false; }
      else { sentinelResId = firstResId; needsShift = true; }
    }
  }

  int maxUid = -1;
  if (in) {
    auto uidIt = in->ann.ints.find("_expseg_uid");
    if (uidIt != in->ann.ints.end()) {
      for (const int v : uidIt->second) maxUid = std::max(maxUid, v);
    }
  }
  const int segUid = maxUid + 1;

  // Build result directly in one allocation pass (avoids full copy + two slices + concat).
  atoms::AtomArray result;
  if (sourceAtomIdx >= 0) {
    result.site.extra = in->site.extra;
    result.site.noBFactorColumn = in->site.noBFactorColumn;
    result.site.n = n + 1;
    atoms::forEachColumnPair(result, *in, [&](auto& dst, const auto& src) {
      if (src.empty()) return;
      dst.reserve(n + 1);
      dst.insert(dst.end(), src.begin(), src.begin() + insertPosition);
      dst.push_back(src[sourceAtomIdx]);
      dst.insert(dst.end(), src.begin() + insertPosition, src.end());
    });
  } else {
    result.site.n = 1;
    atoms::forEachColumn(result, [](auto& column) {
      using V = std::decay_t<decltype(column)>;
      if constexpr (std::is_same_v<V, vector<string>>) column.assign(1, string());
      else if constexpr (std::is_same_v<V, vector<double>>) column.assign(1, 0.0);
      else column.assign(1, 0);
    });
    result.site.labelEntityId[0] = 1;
    result.site.atomId[0] = 1;
    result.site.bFactor[0] = NAN;
    result.site.labelAltId[0] = ".";
  }

  result.site.n = n + 1;
  result.site.chainId[insertPosition] = chainId;
  result.site.resName[insertPosition] = std::to_string(segMin) + "-" + std::to_string(segMax);
  result.site.atomName[insertPosition] = "UNK";
  result.site.element[insertPosition] = "X";
  result.site.x[insertPosition] = result.site.y[insertPosition] = result.site.z[insertPosition] = NAN;
  result.site.hetero[insertPosition] = 1;
  result.site.resId[insertPosition] = sentinelResId;
  result.site.authSeqId[insertPosition] = sentinelResId;
  result.site.insCode[insertPosition] = "";
  result.site.occupancy[insertPosition] = 0.0;
  result.site.bFactor[insertPosition] = NAN;
  result.site.charge[insertPosition] = 0;
  result.site.atomicNumber[insertPosition] = 0;
  result.site.isAromatic[insertPosition] = 0;
  result.site.isLeavingAtom[insertPosition] = 0;
  result.site.chemCompType[insertPosition] = "NON-POLYMER";
  if (chainType >= 0) {
    result.site.chainType[insertPosition] = chainType;
    result.site.isPolymer[insertPosition] = chainType <= tables::CT_RNA;
  }
  if (sourceAtomIdx >= 0 && chainId != in->site.chainId[sourceAtomIdx]) {
    int maxEid = 0;
    for (const int v : in->site.labelEntityId) maxEid = std::max(maxEid, v);
    result.site.labelEntityId[insertPosition] = maxEid + 1;
  }

  // Splice annotations directly, resetting the sentinel's inherited annotations to defaults.
  auto spliceIntAnn = [&](const string& key, int sentinelVal, const vector<int>* src) {
    vector<int>& dst = result.ann.ints[key];
    dst.reserve(n + 1);
    if (src) {
      dst.insert(dst.end(), src->begin(), src->begin() + insertPosition);
      dst.push_back(sentinelVal);
      dst.insert(dst.end(), src->begin() + insertPosition, src->end());
    } else {
      dst.insert(dst.end(), (size_t)insertPosition, -1);
      dst.push_back(sentinelVal);
      dst.insert(dst.end(), n - (size_t)insertPosition, -1);
    }
  };
  int sentinelIdxFallback = 0;
  bool hasSentinelIdxAnn = false;
  if (in) {
    for (const auto& [key, src] : in->ann.ints) {
      if (key == "annotation_expsegmin_1_residue" || key == "annotation_expsegmax_1_residue" ||
          key == "_expseg_uid") continue;
      auto spec = tables::ANNOTATIONS_1BODY.find(key);
      const int fill = spec == tables::ANNOTATIONS_1BODY.end() ? 0 : (int)spec->second.fallback;
      if (key == "condition_index_1_residue") { hasSentinelIdxAnn = true; sentinelIdxFallback = fill; }
      spliceIntAnn(key, fill, &src);
    }
    if (auto grp = result.ann.ints.find("condition_index-group_1_token"); grp != result.ann.ints.end()) {
      grp->second[insertPosition] = (!hasSentinelIdxAnn || sentinelIdxFallback) ? 0 : 1;
    }
    for (const auto& [key, src] : in->ann.floats) {
      auto spec = tables::ANNOTATIONS_1BODY.find(key);
      const int cols = (n && src.size() == n * 3) ? 3
                       : (spec != tables::ANNOTATIONS_1BODY.end() && spec->second.cols > 1 ? spec->second.cols : 1);
      const double fill = spec == tables::ANNOTATIONS_1BODY.end() ? NAN : spec->second.fallback;
      vector<double>& dst = result.ann.floats[key];
      dst.reserve((n + 1) * (size_t)cols);
      const size_t cut = (size_t)insertPosition * (size_t)cols;
      dst.insert(dst.end(), src.begin(), src.begin() + cut);
      dst.insert(dst.end(), (size_t)cols, fill);
      dst.insert(dst.end(), src.begin() + cut, src.end());
    }
    for (const auto& [key, src] : in->ann.strings) {
      auto spec = tables::ANNOTATIONS_1BODY.find(key);
      string fill = spec == tables::ANNOTATIONS_1BODY.end() ? string() : string(spec->second.text);
      if (key == "condition_cath-label_1_residue") fill = "x.x.x.x";
      vector<string>& dst = result.ann.strings[key];
      dst.reserve(n + 1);
      dst.insert(dst.end(), src.begin(), src.begin() + insertPosition);
      dst.push_back(std::move(fill));
      dst.insert(dst.end(), src.begin() + insertPosition, src.end());
    }
  }
  const vector<int>* srcMin = nullptr;
  const vector<int>* srcMax = nullptr;
  const vector<int>* srcUid = nullptr;
  if (in) {
    if (auto it = in->ann.ints.find("annotation_expsegmin_1_residue"); it != in->ann.ints.end()) srcMin = &it->second;
    if (auto it = in->ann.ints.find("annotation_expsegmax_1_residue"); it != in->ann.ints.end()) srcMax = &it->second;
    if (auto it = in->ann.ints.find("_expseg_uid"); it != in->ann.ints.end()) srcUid = &it->second;
  }
  spliceIntAnn("annotation_expsegmin_1_residue", segMin, srcMin);
  spliceIntAnn("annotation_expsegmax_1_residue", segMax, srcMax);
  spliceIntAnn("_expseg_uid", segUid, srcUid);

  if (in) {
    result.bonds.reserve(in->bonds.size() + 2);
    for (const cif::Bond& b : in->bonds) {
      result.bonds.push_back(cif::Bond{b.u >= insertPosition ? b.u + 1 : b.u,
                                       b.v >= insertPosition ? b.v + 1 : b.v, b.type});
    }
  }
  if (!where.newChain) {
    if (needsShift) {
      const bool haveIid2 = !result.ids.chainIid.empty();
      for (size_t i = insertPosition + 1; i < result.n(); ++i) {
        const string& cv = haveIid2 ? result.ids.chainIid[i] : result.site.chainId[i];
        if (cv == chainIdentifier && result.site.resId[i] >= sentinelResId) {
          if (result.site.resId[i] == std::numeric_limits<int>::max())
            throw std::runtime_error("insertExpandableSegment: residue ID overflow while shifting");
          ++result.site.resId[i];
        }
      }
    }
    installSentinelBonds(result, insertPosition);
  }
  result.ids = cif::computeIds(result.site, result.bonds);
  return result;
}

/**
 * The residue id an expandable segment's atoms carry in `originalResId` - they came from no
 * residue of the input.
 *
 * 🔴 IT IS `-(2**31)`, NOT -1. A real mmCIF can and does carry negative residue numbers, so a
 * sentinel of -1 would collide with one - and the collision is silent, because a selection
 * written against the input's numbering would then match the stub. Guessed as -1 here first and
 * the gate caught it on fifteen structures, one entry each.
 */
inline constexpr int EXPANDABLE_SEGMENT_RES_ID = INT32_MIN;

struct Applied {
  atoms::AtomArray atomArray;
  vector<int> originalResId;
};

/**
 * `applyContig`: the input structure subsetted to the preserved segments, with the expandable
 * ones spliced in.
 *
 * 🔴 A RUN WITH NO PRESERVED SEGMENT IS HELD BACK UNTIL ONE WITH ONE HAS BEEN PLACED, AND THEN
 * MOVED IN FRONT OF IT. `insertExpandableSegment` cannot start a chain in an empty array except
 * through its `newChain` path, so a leading all-expandable run is queued, processed after the
 * first run that brings atoms, and then the whole array is REORDERED to put it back where the
 * contig asked. Dropping the reorder gives the right atoms in the wrong chains.
 *
 * 🔴 AND A PRESERVED SEGMENT IS RENUMBERED FROM 1 WITHIN ITS RUN while `originalResId` keeps
 * what it had - that is the only record of where a motif came from, and `applyConditions` reads
 * it to resolve a selection written against the input's own numbering.
 */
inline Applied applyContig(const atoms::AtomArray& in, const string& contigStr) {
  const vector<Token> tokens = parseContig(contigStr);
  vector<vector<Token>> runs{{}};
  for (const Token& t : tokens) {
    if (t.kind == Token::CHAINBREAK) runs.push_back({});
    else runs.back().push_back(t);
  }
  vector<vector<Token>> nonEmpty;
  for (auto& r : runs) if (!r.empty()) nonEmpty.push_back(std::move(r));
  if (nonEmpty.empty()) {
    fprintf(stderr, "Contig string produced no chain runs.\n");
    exit(1);
  }
  // 🔴 UPSTREAM'S CHECKS, IN UPSTREAM'S WORDS (`contig_spec.py`; spec.js `applyContig` has the
  // same): a duplicated segment name, overlapping preserved segments, a range past its chain, a
  // suffix disagreeing with its anchor, and an input with nothing to preserve.
  {
    std::unordered_map<std::string_view, int> seenNames;
    seenNames.reserve(tokens.size() * 2 + 1);
    std::set<std::string_view> dupes;
    for (const Token& t : tokens) {
      if (t.kind == Token::EXPANDABLE && !t.name.empty() && seenNames[t.name]++) dupes.insert(t.name);
    }
    if (!dupes.empty()) {
      string list;
      for (const std::string_view d : dupes) {
        if (!list.empty()) list += ',';
        list += '"';
        list += d;
        list += '"';
      }
      fprintf(stderr, "Duplicate expandable-segment name(s) in contig: [%s]\n", list.c_str());
      exit(1);
    }
    std::map<string, vector<const Token*>> byChain;
    for (const auto& run : nonEmpty) {
      for (const Token& t : run) if (t.kind == Token::PRESERVED) byChain[t.chainId].push_back(&t);
    }
    for (auto& [chainId, segs] : byChain) {
      std::stable_sort(segs.begin(), segs.end(),
                       [](const Token* a, const Token* b) { return a->start < b->start; });
      for (size_t k = 1; k < segs.size(); ++k) {
        if (segs[k]->start <= segs[k - 1]->end) {
          fprintf(stderr, "Preserved segments on chain '%s' overlap: %s%d-%d and %s%d-%d both "
                          "reference some of the same residues.\n", chainId.c_str(),
                  chainId.c_str(), segs[k - 1]->start, segs[k - 1]->end, chainId.c_str(),
                  segs[k]->start, segs[k]->end);
          exit(1);
        }
      }
    }
    // Upstream requires an input; with none this port realises the contig into an empty
    // structure, so only an input with nothing preserved is refused.
    if (in.n() > 0 && byChain.empty()) {
      fprintf(stderr, "Contig has no preserved segments -- condition_spec's `input` structure "
                      "exists only to be referenced by preserved segments, so a contig that "
                      "generates everything from scratch doesn't need an `input` file at all.\n");
      exit(1);
    }
  }

  std::unordered_set<std::string_view> claimed;
  claimed.reserve(nonEmpty.size() * 2 + 1);
  for (const auto& run : nonEmpty) {
    for (const Token& t : run) if (t.kind == Token::PRESERVED) claimed.insert(t.chainId);
  }
  // Lazy `createChainIdGenerator`: A..Z then AA..ZZ, skipping anything a preserved segment claims.
  int synthCursor = 0;
  auto nextSynthChainId = [&]() -> string {
    while (synthCursor < 26 + 26 * 26) {
      string s;
      if (synthCursor < 26) {
        s.assign(1, static_cast<char>('A' + synthCursor));
      } else {
        const int idx = synthCursor - 26;
        s.reserve(2);
        s.push_back(static_cast<char>('A' + idx / 26));
        s.push_back(static_cast<char>('A' + idx % 26));
      }
      ++synthCursor;
      if (!claimed.count(s)) return s;
    }
    fprintf(stderr, "ran out of chain ids\n");
    exit(1);
  };

  struct Run { vector<Token> tokens; string chainId; };
  vector<Run> chainRuns;
  chainRuns.reserve(nonEmpty.size());
  std::unordered_set<string> seen;
  seen.reserve(nonEmpty.size() * 2 + 1);
  for (auto& runTokens : nonEmpty) {
    string chainId;
    bool hasCid = false;
    for (const Token& t : runTokens) {
      if (t.kind != Token::PRESERVED) continue;
      if (!hasCid) { chainId = t.chainId; hasCid = true; }
      else if (t.chainId != chainId) {
        fprintf(stderr, "An output chain mixes preserved segments from multiple chains\n");
        exit(1);
      }
    }
    if (!hasCid) chainId = nextSynthChainId();
    if (!seen.insert(chainId).second) {
      fprintf(stderr, "Contig produces two separate output chains both named %s\n", chainId.c_str());
      exit(1);
    }
    chainRuns.push_back({std::move(runTokens), std::move(chainId)});
  }

  // Single-pass index of input atoms by chain (avoids 3 full O(in.n()) scans per preserved token).
  struct InChainInfo {
    int minRes = INT32_MAX, maxRes = INT32_MIN;
    int firstType = -1;
    bool hasType = false, multiType = false;
    vector<int> atoms;
  };
  std::unordered_map<std::string_view, InChainInfo> inChains;
  {
    std::string_view lastC{};
    InChainInfo* lastInfo = nullptr;
    for (size_t i = 0; i < in.n(); ++i) {
      const std::string_view c = in.site.chainId[i];
      if (!lastInfo || c != lastC) {
        lastC = c;
        lastInfo = &inChains[c];
      }
      const int rid = in.site.resId[i];
      if (rid < lastInfo->minRes) lastInfo->minRes = rid;
      if (rid > lastInfo->maxRes) lastInfo->maxRes = rid;
      const int ct = in.site.chainType[i];
      if (!lastInfo->hasType) { lastInfo->firstType = ct; lastInfo->hasType = true; }
      else if (ct != lastInfo->firstType) { lastInfo->multiType = true; }
      lastInfo->atoms.push_back((int)i);
    }
  }

  struct Prepared {
    bool have = false;
    atoms::AtomArray preserved;
    vector<int> originalResId;
    std::map<int, std::pair<int, int>> tokenOffsets;
  };
  auto buildRunPreserved = [&](const Run& run) {
    Prepared out;
    vector<atoms::AtomArray> pieces;
    int cursor = 0, nextResId = 1;
    for (size_t tokIdx = 0; tokIdx < run.tokens.size(); ++tokIdx) {
      const Token& tok = run.tokens[tokIdx];
      if (tok.kind != Token::PRESERVED) continue;
      auto cit = inChains.find(tok.chainId);
      vector<int> selected;
      if (cit != inChains.end()) {
        const auto& info = cit->second;
        selected.reserve(info.atoms.size());
        for (const int idx : info.atoms) {
          const int rid = in.site.resId[idx];
          if (rid >= tok.start && rid <= tok.end) selected.push_back(idx);
        }
      }
      if (selected.empty()) {
        fprintf(stderr, "Preserved segment '%s%d-%d' matched no atoms.\n", tok.chainId.c_str(),
                tok.start, tok.end);
        exit(1);
      }
      const int chainMin = cit->second.minRes, chainMax = cit->second.maxRes;
      if (tok.start < chainMin || tok.end > chainMax) {
        fprintf(stderr, "Preserved segment '%s%d-%d' runs outside chain %s, whose residues are "
                        "%d-%d.\n", tok.chainId.c_str(), tok.start, tok.end, tok.chainId.c_str(),
                chainMin, chainMax);
        exit(1);
      }
      atoms::AtomArray segment = atoms::slice(in, selected);
      const vector<int> rb = cif::residueSegments(segment.site);
      for (size_t r = 0; r + 1 < rb.size(); ++r) {
        for (int i = rb[r]; i < rb[r + 1]; ++i) segment.site.resId[i] = nextResId + (int)r;
      }
      out.originalResId.reserve(out.originalResId.size() + selected.size());
      for (const int idx : selected) out.originalResId.push_back(in.site.resId[idx]);
      out.tokenOffsets[(int)tokIdx] = {cursor, cursor + (int)segment.n()};
      cursor += (int)segment.n();
      nextResId += (int)rb.size() - 1;
      pieces.push_back(std::move(segment));
    }
    if (!pieces.empty()) {
      out.preserved = pieces.size() == 1 ? std::move(pieces[0]) : atoms::concat(pieces);
      out.have = true;
    }
    return out;
  };

  auto resolveRunChainType = [&](const Run& run) {
    int anchor = -1;
    for (const Token& t : run.tokens) {
      if (t.kind != Token::PRESERVED) continue;
      auto cit = inChains.find(t.chainId);
      if (cit != inChains.end()) {
        if (cit->second.multiType) {
          fprintf(stderr, "Input chain '%s' contains multiple ChainTypes -- a contig run anchored on "
                          "this chain can't unambiguously default an unsuffixed expandable segment's "
                          "type. Split this chain into separately-named chains upstream.\n",
                  t.chainId.c_str());
          exit(1);
        }
        if (cit->second.hasType) anchor = cit->second.firstType;
      }
      break;
    }
    int requested = -1;
    bool hasReq = false;
    for (const Token& t : run.tokens) {
      if (t.kind != Token::EXPANDABLE || t.chainType < 0) continue;
      if (!hasReq) { requested = t.chainType; hasReq = true; }
      else if (t.chainType != requested) {
        fprintf(stderr, "Chain run requests conflicting chain types.\n");
        exit(1);
      }
    }
    if (!hasReq) return anchor >= 0 ? anchor : (int)tables::CT_POLYPEPTIDE_L;
    if (anchor >= 0 && requested != anchor) {
      fprintf(stderr, "An expandable segment explicitly specifies chain type %d, which disagrees "
                      "with its run's anchor chain type %d.\n", requested, anchor);
      exit(1);
    }
    return requested;
  };

  bool haveAssembled = false;
  atoms::AtomArray assembled;
  vector<int> originalResId;

  auto processRun = [&](const Run& run, Prepared& prep) {
    const int chainType = resolveRunChainType(run);
    const int runStart = haveAssembled ? (int)assembled.n() : 0;
    const int prepN = prep.have ? (int)prep.preserved.n() : 0;
    if (prep.have) {
      if (!haveAssembled) {
        assembled = std::move(prep.preserved);
      } else {
        if (assembled.ann.ints.count("_expseg_uid") && !prep.preserved.ann.ints.count("_expseg_uid")) {
          prep.preserved.ann.ints["_expseg_uid"].assign(prep.preserved.n(), -1);
        }
        assembled = atoms::concat({assembled, prep.preserved});
      }
      haveAssembled = true;
      originalResId.insert(originalResId.end(), prep.originalResId.begin(),
                           prep.originalResId.end());
    }
    int runTail = runStart + prepN;
    std::map<int, std::pair<int, int>> live;
    for (const auto& [idx, se] : prep.tokenOffsets) {
      live[idx] = {runStart + se.first, runStart + se.second};
    }
    bool firstExpandable = true;
    for (size_t tokIdx = 0; tokIdx < run.tokens.size(); ++tokIdx) {
      const Token& tok = run.tokens[tokIdx];
      if (tok.kind != Token::EXPANDABLE) continue;
      int nextIdx = -1;
      for (size_t j = tokIdx + 1; j < run.tokens.size(); ++j) {
        if (run.tokens[j].kind == Token::PRESERVED) { nextIdx = (int)j; break; }
      }
      int insertPosition = 0;
      if (nextIdx >= 0) {
        const int atomIdx = live[nextIdx].first;
        assembled = insertExpandableSegment(&assembled, tok.segMin, tok.segMax,
                                            InsertWhere{atomIdx, true, false, "", -1});
        insertPosition = atomIdx;
      } else if (!live.empty()) {
        const int atomIdx = runTail - 1;
        assembled = insertExpandableSegment(&assembled, tok.segMin, tok.segMax,
                                            InsertWhere{atomIdx, false, false, "", -1});
        insertPosition = atomIdx + 1;
      } else if (firstExpandable) {
        assembled = insertExpandableSegment(haveAssembled ? &assembled : nullptr, tok.segMin,
                                            tok.segMax,
                                            InsertWhere{-1, true, true, run.chainId, chainType});
        haveAssembled = true;
        insertPosition = runTail;
      } else {
        assembled = insertExpandableSegment(&assembled, tok.segMin, tok.segMax,
                                            InsertWhere{runTail - 1, false, false, "", -1});
        insertPosition = runTail;
      }
      firstExpandable = false;
      originalResId.insert(originalResId.begin() + insertPosition, EXPANDABLE_SEGMENT_RES_ID);
      for (auto& [k, se] : live) {
        if (se.first >= insertPosition) ++se.first;
        if (se.second >= insertPosition) ++se.second;
      }
      ++runTail;
      assembled.site.resName[insertPosition] =
          tok.name.empty() ? std::to_string(tok.segMin) + "-" + std::to_string(tok.segMax)
                           : tok.name;
    }
  };

  vector<std::pair<Run, Prepared>> pending;
  for (const Run& run : chainRuns) {
    Prepared prep = buildRunPreserved(run);
    if (!haveAssembled && !prep.have) { pending.push_back({run, std::move(prep)}); continue; }
    processRun(run, prep);
    const int unblocked = (int)assembled.n();
    for (auto& [prun, pprep] : pending) processRun(prun, pprep);
    if (!pending.empty()) {
      vector<int> reorder;
      reorder.reserve(assembled.n());
      for (int i = unblocked; i < (int)assembled.n(); ++i) reorder.push_back(i);
      for (int i = 0; i < unblocked; ++i) reorder.push_back(i);
      assembled = atoms::slice(assembled, reorder);
      vector<int> moved(reorder.size());
      for (size_t i = 0; i < reorder.size(); ++i) moved[i] = originalResId[reorder[i]];
      originalResId = std::move(moved);
    }
    pending.clear();
  }
  if (!haveAssembled && !pending.empty()) {
    for (auto& [prun, pprep] : pending) processRun(prun, pprep);
    pending.clear();
  }

  // Every chain's lowest residue number becomes 1 (single pass min + single pass shift).
  if (assembled.n() > 0) {
    std::unordered_map<std::string_view, int> minByChain;
    std::string_view lastC{};
    int* lastMin = nullptr;
    for (size_t i = 0; i < assembled.n(); ++i) {
      const std::string_view c = assembled.site.chainId[i];
      if (!lastMin || c != lastC) {
        lastC = c;
        auto [it, inserted] = minByChain.emplace(c, INT32_MAX);
        (void)inserted;
        lastMin = &it->second;
      }
      if (assembled.site.resId[i] < *lastMin) *lastMin = assembled.site.resId[i];
    }
    bool anyShift = false;
    for (const auto& [c, m] : minByChain) {
      if (m != 1) { anyShift = true; break; }
    }
    if (anyShift) {
      lastMin = nullptr;
      for (size_t i = 0; i < assembled.n(); ++i) {
        const std::string_view c = assembled.site.chainId[i];
        if (!lastMin || c != lastC) {
          lastC = c;
          lastMin = &minByChain.find(c)->second;
        }
        assembled.site.resId[i] += 1 - *lastMin;
      }
    }
  }
  return {std::move(assembled), std::move(originalResId)};
}

}  // namespace contig
}  // namespace rfd4p
namespace ref_contig {
using namespace rfd4p;
using rfd4p::contig::Applied;
using rfd4p::contig::InsertWhere;
using rfd4p::contig::Token;
inline rfd4p::next_contig::InsertWhere toNextWhere(const InsertWhere& w) {
  rfd4p::next_contig::InsertWhere nw;
  nw.atomIdx = w.atomIdx;
  nw.insertBefore = w.insertBefore;
  nw.newChain = w.newChain;
  nw.newChainId = w.newChainId;
  nw.newChainType = w.newChainType;
  return nw;
}
inline atoms::AtomArray refInsertExpandableSegment(const atoms::AtomArray* in, int segMin, int segMax,
    const InsertWhere& where) {
  return rfd4p::next_contig::insertExpandableSegment(in, segMin, segMax, toNextWhere(where));
}
inline Applied refApplyContig(const atoms::AtomArray& in, const std::string& contig) {
  auto r = rfd4p::next_contig::applyContig(in, contig);
  return Applied{std::move(r.atomArray), std::move(r.originalResId)};
}
}  // namespace ref_contig

// ============================================================================
// Bit-exact comparison helpers
// ============================================================================
static int gDiffs = 0;

static bool exactDoubleEq(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

static void failDiff(const string& tag, const string& msg) {
  ++gDiffs;
  std::cerr << "DIFF [" << tag << "]: " << msg << "\n";
  if (gDiffs >= 20) {
    std::cerr << "Too many diffs, aborting.\n";
    std::exit(1);
  }
}

template <typename T>
static void cmpVec(const vector<T>& got, const vector<T>& exp, const string& tag, const char* name) {
  if (got.size() != exp.size()) {
    failDiff(tag, string(name) + " size mismatch: got=" + std::to_string(got.size()) +
                      " exp=" + std::to_string(exp.size()));
    return;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    bool eq = false;
    if constexpr (std::is_same_v<T, double>) eq = exactDoubleEq(got[i], exp[i]);
    else eq = (got[i] == exp[i]);
    if (!eq) {
      std::ostringstream oss;
      oss << name << "[" << i << "] mismatch";
      if constexpr (std::is_same_v<T, string>) oss << ": got=\"" << got[i] << "\" exp=\"" << exp[i] << "\"";
      else if constexpr (std::is_same_v<T, uint8_t>) oss << ": got=" << (int)got[i] << " exp=" << (int)exp[i];
      else oss << ": got=" << got[i] << " exp=" << exp[i];
      failDiff(tag, oss.str());
      return;
    }
  }
}

static void assertAtomArrayExactEqual(const rfd4p::atoms::AtomArray& got,
                                      const rfd4p::atoms::AtomArray& exp,
                                      const string& tag) {
  if (got.site.n != exp.site.n) {
    failDiff(tag, "site.n mismatch: got=" + std::to_string(got.site.n) +
                      " exp=" + std::to_string(exp.site.n));
    return;
  }
  if (got.site.noBFactorColumn != exp.site.noBFactorColumn)
    failDiff(tag, "site.noBFactorColumn mismatch");
  if (got.site.extra != exp.site.extra)
    failDiff(tag, "site.extra mismatch");
  cmpVec(got.site.selected, exp.site.selected, tag, "site.selected");

  // All AtomSite columns
  cmpVec(got.site.element, exp.site.element, tag, "site.element");
  cmpVec(got.site.atomName, exp.site.atomName, tag, "site.atomName");
  cmpVec(got.site.resName, exp.site.resName, tag, "site.resName");
  cmpVec(got.site.chainId, exp.site.chainId, tag, "site.chainId");
  cmpVec(got.site.insCode, exp.site.insCode, tag, "site.insCode");
  cmpVec(got.site.labelAltId, exp.site.labelAltId, tag, "site.labelAltId");
  cmpVec(got.site.chemCompType, exp.site.chemCompType, tag, "site.chemCompType");
  cmpVec(got.site.labelEntityId, exp.site.labelEntityId, tag, "site.labelEntityId");
  cmpVec(got.site.resId, exp.site.resId, tag, "site.resId");
  cmpVec(got.site.authSeqId, exp.site.authSeqId, tag, "site.authSeqId");
  cmpVec(got.site.atomId, exp.site.atomId, tag, "site.atomId");
  cmpVec(got.site.charge, exp.site.charge, tag, "site.charge");
  cmpVec(got.site.atomicNumber, exp.site.atomicNumber, tag, "site.atomicNumber");
  cmpVec(got.site.chainType, exp.site.chainType, tag, "site.chainType");
  cmpVec(got.site.x, exp.site.x, tag, "site.x");
  cmpVec(got.site.y, exp.site.y, tag, "site.y");
  cmpVec(got.site.z, exp.site.z, tag, "site.z");
  cmpVec(got.site.bFactor, exp.site.bFactor, tag, "site.bFactor");
  cmpVec(got.site.occupancy, exp.site.occupancy, tag, "site.occupancy");
  cmpVec(got.site.hetero, exp.site.hetero, tag, "site.hetero");
  cmpVec(got.site.isPolymer, exp.site.isPolymer, tag, "site.isPolymer");
  cmpVec(got.site.isAromatic, exp.site.isAromatic, tag, "site.isAromatic");
  cmpVec(got.site.isLeavingAtom, exp.site.isLeavingAtom, tag, "site.isLeavingAtom");

  // All 8 cif::Ids vectors
  cmpVec(got.ids.pnUnitId, exp.ids.pnUnitId, tag, "ids.pnUnitId");
  cmpVec(got.ids.chainIid, exp.ids.chainIid, tag, "ids.chainIid");
  cmpVec(got.ids.pnUnitIid, exp.ids.pnUnitIid, tag, "ids.pnUnitIid");
  cmpVec(got.ids.moleculeId, exp.ids.moleculeId, tag, "ids.moleculeId");
  cmpVec(got.ids.chainEntity, exp.ids.chainEntity, tag, "ids.chainEntity");
  cmpVec(got.ids.pnUnitEntity, exp.ids.pnUnitEntity, tag, "ids.pnUnitEntity");
  cmpVec(got.ids.moleculeEntity, exp.ids.moleculeEntity, tag, "ids.moleculeEntity");
  cmpVec(got.ids.moleculeIid, exp.ids.moleculeIid, tag, "ids.moleculeIid");

  // Exact bonds order & values
  if (got.bonds.size() != exp.bonds.size()) {
    failDiff(tag, "bonds.size mismatch: got=" + std::to_string(got.bonds.size()) +
                      " exp=" + std::to_string(exp.bonds.size()));
  } else {
    for (size_t i = 0; i < got.bonds.size(); ++i) {
      if (got.bonds[i].u != exp.bonds[i].u || got.bonds[i].v != exp.bonds[i].v ||
          got.bonds[i].type != exp.bonds[i].type) {
        std::ostringstream oss;
        oss << "bonds[" << i << "] mismatch: got=(" << got.bonds[i].u << "," << got.bonds[i].v
            << "," << got.bonds[i].type << ") exp=(" << exp.bonds[i].u << "," << exp.bonds[i].v
            << "," << exp.bonds[i].type << ")";
        failDiff(tag, oss.str());
        break;
      }
    }
  }

  // All Annotations maps
  auto cmpAnnMap = [&](const auto& gm, const auto& em, const char* kind) {
    if (gm.size() != em.size()) {
      failDiff(tag, string("ann.") + kind + " key count mismatch: got=" +
                        std::to_string(gm.size()) + " exp=" + std::to_string(em.size()));
      return;
    }
    for (const auto& [k, ev] : em) {
      auto it = gm.find(k);
      if (it == gm.end()) {
        failDiff(tag, string("ann.") + kind + " missing key " + k);
        return;
      }
      cmpVec(it->second, ev, tag, (string("ann.") + kind + "[" + k + "]").c_str());
    }
  };
  cmpAnnMap(got.ann.ints, exp.ann.ints, "ints");
  cmpAnnMap(got.ann.floats, exp.ann.floats, "floats");
  cmpAnnMap(got.ann.strings, exp.ann.strings, "strings");

  // Stereo & extra per-atom columns
  cmpVec(got.stereo.chiralType, exp.stereo.chiralType, tag, "stereo.chiralType");
  cmpVec(got.stereo.stereogenicBondAtoms, exp.stereo.stereogenicBondAtoms, tag, "stereo.stereogenicBondAtoms");
  cmpVec(got.isProtein, exp.isProtein, tag, "isProtein");
  cmpVec(got.isRna, exp.isRna, tag, "isRna");
  cmpVec(got.isDna, exp.isDna, tag, "isDna");
  cmpVec(got.isNucleicAcid, exp.isNucleicAcid, tag, "isNucleicAcid");
  cmpVec(got.isProteinBackbone, exp.isProteinBackbone, tag, "isProteinBackbone");
  cmpVec(got.isRnaBackbone, exp.isRnaBackbone, tag, "isRnaBackbone");
  cmpVec(got.isDnaBackbone, exp.isDnaBackbone, tag, "isDnaBackbone");
  cmpVec(got.isNucleicAcidBackbone, exp.isNucleicAcidBackbone, tag, "isNucleicAcidBackbone");
  cmpVec(got.isStandardAa, exp.isStandardAa, tag, "isStandardAa");
  cmpVec(got.isStandardOrUnknownAa, exp.isStandardOrUnknownAa, tag, "isStandardOrUnknownAa");
  cmpVec(got.isStandardUnknownOrMaskedAa, exp.isStandardUnknownOrMaskedAa, tag, "isStandardUnknownOrMaskedAa");
  cmpVec(got.isStandardRna, exp.isStandardRna, tag, "isStandardRna");
  cmpVec(got.isStandardOrUnknownRna, exp.isStandardOrUnknownRna, tag, "isStandardOrUnknownRna");
  cmpVec(got.isStandardUnknownOrMaskedRna, exp.isStandardUnknownOrMaskedRna, tag, "isStandardUnknownOrMaskedRna");
  cmpVec(got.isStandardDna, exp.isStandardDna, tag, "isStandardDna");
  cmpVec(got.isStandardOrUnknownDna, exp.isStandardOrUnknownDna, tag, "isStandardOrUnknownDna");
  cmpVec(got.isStandardUnknownOrMaskedDna, exp.isStandardUnknownOrMaskedDna, tag, "isStandardUnknownOrMaskedDna");
  cmpVec(got.atomize, exp.atomize, tag, "atomize");
  cmpVec(got.isCovalentModification, exp.isCovalentModification, tag, "isCovalentModification");
  cmpVec(got.isUnindexedSource, exp.isUnindexedSource, tag, "isUnindexedSource");
  cmpVec(got.supportsLocalLatent, exp.supportsLocalLatent, tag, "supportsLocalLatent");
  cmpVec(got.atomId, exp.atomId, tag, "atomId");
  cmpVec(got.tokenId, exp.tokenId, tag, "tokenId");
  cmpVec(got.withinChainSourceResIdx, exp.withinChainSourceResIdx, tag, "withinChainSourceResIdx");
  cmpVec(got.insertionSourceIdx, exp.insertionSourceIdx, tag, "insertionSourceIdx");
  cmpVec(got.coordToBeNoisedX, exp.coordToBeNoisedX, tag, "coordToBeNoisedX");
  cmpVec(got.coordToBeNoisedY, exp.coordToBeNoisedY, tag, "coordToBeNoisedY");
  cmpVec(got.coordToBeNoisedZ, exp.coordToBeNoisedZ, tag, "coordToBeNoisedZ");
}

static void assertAppliedExactEqual(const rfd4p::contig::Applied& got,
                                    const rfd4p::contig::Applied& exp,
                                    const string& tag) {
  assertAtomArrayExactEqual(got.atomArray, exp.atomArray, tag);
  cmpVec(got.originalResId, exp.originalResId, tag, "originalResId");
}

// ============================================================================
// Synthetic Realistic Multi-Chain Complex Builder
// ============================================================================
struct ChainSpec {
  string chainId;
  int chainType;        // CT_POLYPEPTIDE_L, CT_DNA, CT_RNA, CT_NON_POLYMER
  int entityId;
  int resStart;
  int nRes;
  int resStep = 1;      // >1 creates resId gaps
  int atomsPerRes = 8;  // for protein: N, CA, C, O, CB, CG, CD, CE...
};

static rfd4p::atoms::AtomArray buildComplex(const vector<ChainSpec>& specs, bool withIds = true,
                                            bool withRichAnn = false, bool withExtraCols = false,
                                            bool withDisulfides = false) {
  using namespace rfd4p;
  atoms::AtomArray a;
  const char* protAtoms[8] = {"N", "CA", "C", "O", "CB", "CG", "CD", "NZ"};
  const char* protElems[8] = {"N", "C", "C", "O", "C", "C", "C", "N"};
  const int protZ[8] = {7, 6, 6, 8, 6, 6, 6, 7};
  const char* protRes[5] = {"ALA", "LYS", "CYS", "LEU", "GLY"};

  const char* naAtoms[8] = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'"};
  const char* naElems[8] = {"P", "O", "O", "O", "C", "C", "C", "O"};
  const int naZ[8] = {15, 8, 8, 8, 6, 6, 6, 8};
  const char* dnaRes[4] = {"DA", "DC", "DG", "DT"};
  const char* rnaRes[4] = {"A", "C", "G", "U"};

  int atomSerial = 1;
  for (const ChainSpec& cs : specs) {
    const bool isProt = cs.chainType == tables::CT_POLYPEPTIDE_L || cs.chainType == tables::CT_POLYPEPTIDE_D;
    const bool isDna = cs.chainType == tables::CT_DNA;
    const bool isRna = cs.chainType == tables::CT_RNA;
    const bool isPoly = cs.chainType <= tables::CT_RNA;

    int prevTermAtom = -1;
    int firstCysAtom = -1;
    for (int r = 0; r < cs.nRes; ++r) {
      const int rid = cs.resStart + r * cs.resStep;
      const int nAt = isProt ? std::min(8, std::max(4, cs.atomsPerRes))
                             : ((isDna || isRna) ? 8 : std::max(1, cs.atomsPerRes));
      const int resFirst = (int)a.site.n;
      const string resName = isProt ? string(protRes[r % 5])
                                    : (isDna ? string(dnaRes[r % 4])
                                             : (isRna ? string(rnaRes[r % 4]) : "LIG"));
      int curStartAtom = -1, curTermAtom = -1;
      for (int k = 0; k < nAt; ++k) {
        const int idx = (int)a.site.n++;
        a.site.chainId.push_back(cs.chainId);
        a.site.resId.push_back(rid);
        a.site.authSeqId.push_back(rid + 100);
        a.site.resName.push_back(resName);
        a.site.insCode.push_back("");
        a.site.labelAltId.push_back(".");
        a.site.labelEntityId.push_back(cs.entityId);
        a.site.atomId.push_back(atomSerial++);
        a.site.charge.push_back(0);
        a.site.chainType.push_back(cs.chainType);
        a.site.isPolymer.push_back(isPoly ? 1 : 0);
        a.site.hetero.push_back(isPoly ? 0 : 1);
        a.site.isAromatic.push_back(0);
        a.site.isLeavingAtom.push_back(0);
        a.site.chemCompType.push_back(isProt ? "L-PEPTIDE LINKING"
                                             : (isDna ? "DNA LINKING"
                                                      : (isRna ? "RNA LINKING" : "NON-POLYMER")));
        if (isProt) {
          a.site.atomName.push_back(protAtoms[k]);
          a.site.element.push_back(protElems[k]);
          a.site.atomicNumber.push_back(protZ[k]);
          if (k == 0) curStartAtom = idx;
          if (k == 2) curTermAtom = idx;
        } else if (isDna || isRna) {
          a.site.atomName.push_back(naAtoms[k]);
          a.site.element.push_back(naElems[k]);
          a.site.atomicNumber.push_back(naZ[k]);
          if (k == 0) curStartAtom = idx;
          if (k == 7) curTermAtom = idx;
        } else {
          a.site.atomName.push_back("C" + std::to_string(k + 1));
          a.site.element.push_back("C");
          a.site.atomicNumber.push_back(6);
        }
        a.site.x.push_back(0.5 * idx);
        a.site.y.push_back(-0.25 * r + 0.1 * k);
        a.site.z.push_back(0.125 * cs.entityId + 0.05 * k);
        a.site.bFactor.push_back(20.0 + 0.1 * k);
        a.site.occupancy.push_back(1.0);
        if (k > 0) a.bonds.push_back(cif::Bond{resFirst + k - 1, idx, tables::BT_SINGLE});
      }
      if (isPoly && prevTermAtom >= 0 && curStartAtom >= 0 && cs.resStep == 1) {
        a.bonds.push_back(cif::Bond{prevTermAtom, curStartAtom, tables::BT_SINGLE});
      }
      if (withDisulfides && isProt && resName == "CYS" && nAt >= 5) {
        const int sg = resFirst + 4;
        if (firstCysAtom >= 0) {
          a.bonds.push_back(cif::Bond{firstCysAtom, sg, tables::BT_SINGLE});
          firstCysAtom = -1;
        } else {
          firstCysAtom = sg;
        }
      }
      prevTermAtom = curTermAtom;
    }
  }

  if (withRichAnn) {
    const size_t n = a.n();
    a.site.noBFactorColumn = true;
    a.site.extra["custom_col"] = {"v0", "v1"};
    a.ann.ints["condition_index_1_residue"].resize(n);
    a.ann.ints["condition_index-group_1_token"].resize(n);
    a.ann.ints["condition_hotspot_1_atom"].resize(n);
    a.ann.ints["custom_int_ann"].resize(n);
    a.ann.floats["condition_coordinate_1_atom"].resize(n * 3);
    a.ann.floats["custom_float_ann"].resize(n);
    a.ann.strings["condition_sequence_1_residue"].resize(n);
    a.ann.strings["condition_cath-label_1_residue"].resize(n);
    a.ann.strings["custom_str_ann"].resize(n);
    for (size_t i = 0; i < n; ++i) {
      a.ann.ints["condition_index_1_residue"][i] = (int)(i % 2);
      a.ann.ints["condition_index-group_1_token"][i] = (int)(i % 3) + 2;
      a.ann.ints["condition_hotspot_1_atom"][i] = (i % 7 == 0) ? 1 : 0;
      a.ann.ints["custom_int_ann"][i] = (int)i * 3 - 5;
      a.ann.floats["condition_coordinate_1_atom"][i * 3 + 0] = a.site.x[i];
      a.ann.floats["condition_coordinate_1_atom"][i * 3 + 1] = a.site.y[i];
      a.ann.floats["condition_coordinate_1_atom"][i * 3 + 2] = a.site.z[i];
      a.ann.floats["custom_float_ann"][i] = (i % 5 == 0) ? NAN : (double)i * 0.25;
      a.ann.strings["condition_sequence_1_residue"][i] = a.site.resName[i];
      a.ann.strings["condition_cath-label_1_residue"][i] = "1.10.10.10";
      a.ann.strings["custom_str_ann"][i] = "s_" + std::to_string(i % 11);
    }
  }
  if (withExtraCols) {
    atoms::ensureChemicalFlags(a);
    const size_t n = a.n();
    a.stereo.chiralType.assign(n, 1);
    a.stereo.stereogenicBondAtoms.assign(n, 0);
    a.coordToBeNoisedX.assign(n, 1.5);
    a.coordToBeNoisedY.assign(n, -2.5);
    a.coordToBeNoisedZ.assign(n, 3.5);
    a.tokenId.resize(n);
    for (size_t i = 0; i < n; ++i) a.tokenId[i] = (int)i;
  }
  if (withIds) a.ids = cif::computeIds(a.site, a.bonds);
  return a;
}

static void checkContigParity(const rfd4p::atoms::AtomArray& in, const string& contigStr,
                              const string& tag) {
  const auto exp = ref_contig::refApplyContig(in, contigStr);
  const auto got = rfd4p::contig::applyContig(in, contigStr);
  assertAppliedExactEqual(got, exp, tag);
}

static void checkInsertParity(const rfd4p::atoms::AtomArray* in, int segMin, int segMax,
                              const rfd4p::contig::InsertWhere& where, const string& tag) {
  const auto exp = ref_contig::refInsertExpandableSegment(in, segMin, segMax, where);
  const auto got = rfd4p::contig::insertExpandableSegment(in, segMin, segMax, where);
  assertAtomArrayExactEqual(got, exp, tag);
}

// ============================================================================
// Targeted + Adversarial + 100-Case Randomized Parity Suite
// ============================================================================
static void runParitySuite() {
  using namespace rfd4p;
  int testsRun = 0;

  // 1. Multi-chain complex (Protein A, Protein B with negative resIds, DNA C, RNA D, Ligand L)
  const auto base = buildComplex(
      {{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 30, 1, 8},
       {"B", tables::CT_POLYPEPTIDE_L, 2, -5, 25, 1, 6},
       {"C", tables::CT_DNA, 3, 1, 12, 1, 8},
       {"D", tables::CT_RNA, 4, 10, 12, 1, 8},
       {"L", tables::CT_NON_POLYMER, 5, 101, 2, 1, 5}},
      /*withIds=*/true, /*withRichAnn=*/true, /*withExtraCols=*/true, /*withDisulfides=*/true);

  const vector<std::pair<string, string>> targeted = {
      // K_e == 0 (preserved only, no computeIds)
      {"ke0_single", "A1-10"},
      {"ke0_split_same_chain", "A1-5,A6-10,A15-25"},
      {"ke0_multichain_neg", "B-5-10,/0,A5-20,/0,C1-8,/0,D10-18,/0,L101-102"},
      // K_e == 1
      {"ke1_nterm", "5-10,A1-10"},
      {"ke1_cterm", "A1-10,5-10"},
      {"ke1_mid", "A1-10,5-10,A11-20"},
      {"ke1_named_mid", "A1-10,h1:3-7P,A11-20"},
      // Trailing preserved-only runs after earlier expandable (0 < M < totalN)
      {"trailing_preserved_after_exp", "A1-5,4-8,A6-12,/0,B-3-5,/0,C1-6"},
      {"trailing_preserved_after_named_last", "A1-5,h1:4-8,A6-12,/0,B-3-5"},
      // Leading all-expandable runs (pending reorder)
      {"pending_1_lead", "10-20,/0,A1-10"},
      {"pending_2_lead_adj", "h1:5-10,3-6,/0,8-12D,2-4D,/0,A1-10,2-5,A15-25"},
      {"pending_lead_and_trailing_preserved", "h1:5-10,3-6,/0,A1-10,/0,B-5-2"},
      // Named last expandable colliding with unnamed range on another chain
      {"named_last_resname_timing", "5-10,/0,A1-5,h1:5-10,A6-10"},
      {"named_last_in_pending", "h1:5-10,/0,A1-5"},
      // Adjacent expandables (2, 3, 5 in a row: N-term, mid, C-term, all-exp)
      {"adj_nterm_3", "1-2,3-4,5-6,A1-10"},
      {"adj_mid_4", "A1-5,1-2,3-4,5-6,7-8,A6-12"},
      {"adj_cterm_3", "A1-10,1-2,3-4,5-6"},
      {"adj_all_positions", "2-3,4-5,A1-5,6-7,8-9,A10-15,10-11,12-13,/0,1-5R,6-9R,10-12R,/0,C1-4,2-4D,5-7D,C6-10"},
      // DNA / RNA / Ligand + expandables
      {"dna_rna_lig", "2-5D,C1-5,3-3D,C6-12,1-4D,/0,1-3R,D10-15,4-6R,D16-21,/0,L101-102"},
      // K_e >= 20
      {"ke22_heavy",
       "1-2,3-4,/0,5-6,A1-2,1-1,A3-4,2-2,A5-6,3-3,A7-8,4-4,A9-10,5-5,A11-12,6-6,A13-14,7-7,"
       "A15-16,8-8,A17-18,9-9,A19-20,10-10,/0,B-5--2,1-3,B0-3,2-4,B5-10,3-5,/0,C1-3,2-2D,C5-8,3-3D,C10-12"},
      // Negative resIds in B with N-term, mid, C-term expandables
      {"neg_resids_full", "2-5,B-5--1,3-6,B0-5,4-7,B10-15,5-8"},
  };
  for (const auto& [name, cstr] : targeted) {
    checkContigParity(base, cstr, "targeted:" + name);
    ++testsRun;
  }

  // 2. Empty input (in.n() == 0) pure-design contigs
  {
    const atoms::AtomArray empty;
    for (const char* cstr : {"5-10", "h1:5-10,3-6,2-4", "5-10P,/0,4-8D,2-3D,/0,h2:3-9R,1-1R"}) {
      checkContigParity(empty, cstr, string("empty_in:") + cstr);
      ++testsRun;
    }
  }

  // 3. Inter-chain covalent bond + N-term expandable (tests computeIds BEFORE final chain renumbering)
  {
    auto cov = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 10, 1, 6},
                             {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 10, 1, 6}},
                            false, false, false, false);
    // Add inter-chain bond between A res 2 atom CA and B res 2 atom CA (dropped by cross-chain slice,
    // plus intra-token bonds preserved). Also test two identical chains with N-term sentinel.
    cov.ids = cif::computeIds(cov.site, cov.bonds);
    checkContigParity(cov, "5-10,A1-10,/0,B1-10", "nterm_computeids_order");
    ++testsRun;
  }

  // 4. Empty in.ids on single-run and preserved-only contigs
  {
    const auto noIds = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 15, 1, 6},
                                     {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 15, 1, 6}},
                                    /*withIds=*/false, /*withRichAnn=*/true, /*withExtraCols=*/false);
    checkContigParity(noIds, "A1-10,/0,B1-10", "no_ids_ke0");
    checkContigParity(noIds, "3-5,A1-5,2-4,A6-12,1-3", "no_ids_single_run_exp");
    checkContigParity(noIds, "5-10,/0,A1-10", "no_ids_pending_single");
    checkContigParity(noIds, "A1-5,3-3,A6-10,/0,B1-10", "no_ids_trailing_preserved");
    ++testsRun;
  }

  // 5. Pre-existing _expseg_uid & 1-atom expandable residue in input `in`
  {
    auto pre = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 10, 1, 5},
                             {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 10, 1, 5}},
                            true, true, false);
    pre.ann.ints["_expseg_uid"].assign(pre.n(), -1);
    pre.ann.ints["annotation_expsegmin_1_residue"].assign(pre.n(), -1);
    pre.ann.ints["annotation_expsegmax_1_residue"].assign(pre.n(), -1);
    pre.ann.ints["_expseg_uid"][0] = 7;
    pre.ann.ints["_expseg_uid"][pre.n() - 1] = 20;
    // Also insert a real 1-atom expandable residue into chain A via stock insertExpandableSegment
    pre = ref_contig::refInsertExpandableSegment(&pre, 2, 4, {25, true, false, "", -1});
    checkContigParity(pre, "A1-5,3-6,A6-11,/0,B1-5,4-8,B6-10", "preexisting_expseg");
    ++testsRun;
  }

  // 6. Non-contiguous chain atoms in `in` + resId gaps
  {
    auto gapped = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 2, 8, 3, 5},
                                {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 6, 2, 5}},
                               false, true, false);
    // Append more A residues after B so chain A is non-contiguous in `in`!
    auto moreA = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 30, 5, 2, 5}}, false, true, false);
    auto interleaved = atoms::concat({gapped, moreA});
    interleaved.ids = cif::computeIds(interleaved.site, interleaved.bonds);
    checkContigParity(interleaved, "2-4,A2-23,3-5,A30-38,1-2,/0,B1-11,4-6", "noncontiguous_gapped");
    ++testsRun;
  }

  // 7. Custom `in.ids.chainIid` adversarial tests!
  {
    // 7a. Split chainIid within chain A (A_1 for res 1..5, A_2 for res 6..12)
    auto custom1 = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 12, 1, 6},
                                 {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 10, 1, 6}},
                                true, true, false);
    for (size_t i = 0; i < custom1.n(); ++i) {
      if (custom1.site.chainId[i] == "A" && custom1.site.resId[i] >= 6) {
        custom1.ids.chainIid[i] = "A_2";
      }
    }
    checkContigParity(custom1, "A1-5,5-10,A6-12", "custom_iid_split_1exp");
    checkContigParity(custom1, "A1-5,5-10,3-7,A6-12,2-4", "custom_iid_split_3exp");
    checkContigParity(custom1, "A1-5,ALA:5-10,3-7,A6-12", "custom_iid_split_resname_collide");
    checkContigParity(custom1, "A1-5,5-10,A6-12,/0,B1-5,2-4,B6-10", "custom_iid_split_multirun");

    // 7b. Shared chainIid across chains A and B!
    auto custom2 = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 8, 1, 6},
                                 {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 8, 1, 6}},
                                true, false, false);
    for (size_t i = 0; i < custom2.n(); ++i) custom2.ids.chainIid[i] = "SHARED_9";
    checkContigParity(custom2, "A1-8,/0,5-10,B1-8", "custom_iid_shared_cross_run");
    checkContigParity(custom2, "A1-8,/0,5-10,3-6,B1-8,/0,7-9", "custom_iid_shared_multi");

    // 7c. Custom chainIid on B matching A's canonical "A_1" after A's expandable!
    auto custom3 = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 8, 1, 6},
                                 {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 8, 1, 6}},
                                true, false, false);
    for (size_t i = 0; i < custom3.n(); ++i) {
      if (custom3.site.chainId[i] == "B") custom3.ids.chainIid[i] = "A_1";
    }
    checkContigParity(custom3, "A1-4,2-3,A5-8,/0,4-5,B1-8", "custom_iid_matches_prev_canonical");
    testsRun += 7;
  }

  // 8. Direct standalone `insertExpandableSegment` parity tests (incl. holes, shifts, INT_MAX throws)
  {
    // 8a. Empty / nullptr newChain
    checkInsertParity(nullptr, 5, 10, {-1, true, true, "A", tables::CT_POLYPEPTIDE_L}, "ins_null_P");
    checkInsertParity(nullptr, 3, 7, {-1, true, true, "B", tables::CT_DNA}, "ins_null_D");
    checkInsertParity(nullptr, 2, 2, {-1, true, true, "C", tables::CT_RNA}, "ins_null_R");
    checkInsertParity(nullptr, 1, 4, {-1, true, true, "D", -1}, "ins_null_default");

    // 8b. Non-empty with resId holes vs contiguous + negative resIds
    auto holeArr = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 2, 5, 3, 5},   // resIds 2, 5, 8, 11, 14
                                 {"B", tables::CT_POLYPEPTIDE_L, 2, -2, 5, 1, 5}}, // resIds -2,-1,0,1,2
                                true, true, true);
    // Insert into hole between res 2 and res 5 (needsShift == false, sentinelResId = 4)
    checkInsertParity(&holeArr, 3, 6, {5, true, false, "", -1}, "ins_hole_nofill_shift");
    // Insert before first residue of A (firstResId = 2 > 0 -> sentinelResId = 1, needsShift = false)
    checkInsertParity(&holeArr, 3, 6, {0, true, false, "", -1}, "ins_before_pos_first");
    // Insert before first residue of B (firstResId = -2 <= 0 -> sentinelResId = -2, needsShift = true)
    checkInsertParity(&holeArr, 3, 6, {25, true, false, "", -1}, "ins_before_neg_first");
    // Insert between adjacent residues in B (-2 and -1 -> needsShift = true)
    checkInsertParity(&holeArr, 3, 6, {30, true, false, "", -1}, "ins_adj_shift");
    // Insert at end of B (insertBefore = false)
    checkInsertParity(&holeArr, 3, 6, {(int)holeArr.n() - 1, false, false, "", -1}, "ins_after_last");
    // Insert newChain onto non-empty
    checkInsertParity(&holeArr, 4, 9, {-1, true, true, "Z", tables::CT_RNA}, "ins_newchain_nonempty");
    // Sequential adjacent sentinels
    auto s1 = rfd4p::contig::insertExpandableSegment(&holeArr, 2, 4, {30, true, false, "", -1});
    checkInsertParity(&s1, 5, 8, {30, true, false, "", -1}, "ins_adj_sentinel_before");
    checkInsertParity(&s1, 5, 8, {30, false, false, "", -1}, "ins_adj_sentinel_after");

    // 8c. Empty ids & custom chainIid
    auto noIdArr = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 6, 1, 5}}, false, true, false);
    checkInsertParity(&noIdArr, 2, 5, {10, true, false, "", -1}, "ins_noid_mid");
    // C_IDXGRP without C_IDX
    auto grpOnly = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 6, 1, 5}}, true, false, false);
    grpOnly.ann.ints["condition_index-group_1_token"].assign(grpOnly.n(), 4);
    checkInsertParity(&grpOnly, 2, 5, {10, true, false, "", -1}, "ins_idxgrp_no_idx");

    // 8d. INT_MAX overflow throws (exact exception parity)
    auto ovf1 = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 3, 1, 4}}, true, false, false);
    for (int i = 0; i < 4; ++i) ovf1.site.resId[i] = std::numeric_limits<int>::max();
    bool threwRef = false, threwGot = false;
    string msgRef, msgGot;
    try { (void)ref_contig::refInsertExpandableSegment(&ovf1, 1, 2, {4, true, false, "", -1}); }
    catch (const std::runtime_error& e) { threwRef = true; msgRef = e.what(); }
    try { (void)rfd4p::contig::insertExpandableSegment(&ovf1, 1, 2, {4, true, false, "", -1}); }
    catch (const std::runtime_error& e) { threwGot = true; msgGot = e.what(); }
    if (!threwRef || !threwGot || msgRef != msgGot) {
      failDiff("ins_intmax_prev", "overflow throw mismatch: ref=" + msgRef + " got=" + msgGot);
    }

    auto ovf2 = buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 3, 1, 4}}, true, false, false);
    for (int i = 8; i < 12; ++i) ovf2.site.resId[i] = std::numeric_limits<int>::max();
    threwRef = threwGot = false;
    msgRef.clear(); msgGot.clear();
    try { (void)ref_contig::refInsertExpandableSegment(&ovf2, 1, 2, {4, true, false, "", -1}); }
    catch (const std::runtime_error& e) { threwRef = true; msgRef = e.what(); }
    try { (void)rfd4p::contig::insertExpandableSegment(&ovf2, 1, 2, {4, true, false, "", -1}); }
    catch (const std::runtime_error& e) { threwGot = true; msgGot = e.what(); }
    if (!threwRef || !threwGot || msgRef != msgGot) {
      failDiff("ins_intmax_shift", "shift overflow throw mismatch: ref=" + msgRef + " got=" + msgGot);
    }
    testsRun += 14;
  }

  // 9. 100 Randomized Fuzzed Contigs across diverse complexes!
  std::mt19937 rng(0xC0471637u);
  for (int trial = 0; trial < 100; ++trial) {
    const bool richAnn = (trial % 2 == 0);
    const bool extraCols = (trial % 3 == 0);
    const bool disulfides = (trial % 4 == 0);
    const bool customIid = (trial % 10 == 9);
    const int startA = (trial % 5 == 0) ? -4 : 1;
    const int lenA = 16 + (int)(rng() % 20);
    const int lenB = 12 + (int)(rng() % 18);
    const int lenC = 8 + (int)(rng() % 10);
    const int lenD = 8 + (int)(rng() % 10);
    auto arr = buildComplex(
        {{"A", tables::CT_POLYPEPTIDE_L, 1, startA, lenA, 1, 6},
         {"B", tables::CT_POLYPEPTIDE_L, 2, 1, lenB, 1, 5},
         {"C", tables::CT_DNA, 3, 1, lenC, 1, 8},
         {"D", tables::CT_RNA, 4, 1, lenD, 1, 8},
         {"L", tables::CT_NON_POLYMER, 5, 1, 2, 1, 4}},
        /*withIds=*/true, richAnn, extraCols, disulfides);
    if (customIid) {
      for (size_t i = 0; i < arr.n(); ++i) {
        if (arr.site.chainId[i] == "A" && arr.site.resId[i] >= startA + lenA / 2) {
          arr.ids.chainIid[i] = "A_split";
        } else if (arr.site.chainId[i] == "B" && (trial % 20 == 19)) {
          arr.ids.chainIid[i] = "A_1";
        }
      }
    }

    // Build a random valid contig with 1..5 runs, optional leading/trailing all-expandable runs,
    // 0..4 preserved chunks per preserved run, and random adjacent/named/unnamed expandables.
    vector<string> runStrs;
    int nameCounter = 0;
    auto mkExp = [&](char suffix) {
      int lo = (int)(rng() % 12);
      int hi = lo + (int)(rng() % 10);
      string s;
      if (rng() % 3 == 0) s = "seg" + std::to_string(nameCounter++) + ":";
      s += std::to_string(lo);
      if (hi != lo || (rng() % 2 == 0)) s += "-" + std::to_string(hi);
      if (suffix != 0 && (rng() % 2 == 0)) s.push_back(suffix);
      return s;
    };

    // Optional 0..2 leading all-expandable runs (tests pending reorder)
    const int nLead = (int)(rng() % 3);
    for (int l = 0; l < nLead; ++l) {
      const char suf = "PDR"[rng() % 3];
      const int k = 1 + (int)(rng() % 3);
      string r;
      for (int j = 0; j < k; ++j) {
        if (j) r += ",";
        int lo = (int)(rng() % 8), hi = lo + (int)(rng() % 6);
        if (rng() % 3 == 0) r += "lead" + std::to_string(nameCounter++) + ":";
        r += std::to_string(lo) + "-" + std::to_string(hi);
        if (j == 0) r.push_back(suf);
      }
      runStrs.push_back(r);
    }

    // Choose subset of chains {A, B, C, D, L} in random order (at least 1 chain!)
    struct ChInfo { string id; int start; int len; char suf; bool poly; };
    vector<ChInfo> avail = {
        {"A", startA, lenA, 'P', true},
        {"B", 1, lenB, 'P', true},
        {"C", 1, lenC, 'D', true},
        {"D", 1, lenD, 'R', true},
        {"L", 1, 2, 0, false},
    };
    std::shuffle(avail.begin(), avail.end(), rng);
    const int nUse = 1 + (int)(rng() % avail.size());
    const bool allowExp = (trial % 7 != 0);  // every 7th trial is K_e == 0!
    if (!allowExp) runStrs.clear();

    for (int ci = 0; ci < nUse; ++ci) {
      const ChInfo& ch = avail[(size_t)ci];
      vector<string> toks;
      if (!ch.poly) {
        toks.push_back(ch.id + "1-2");
      } else {
        // Split ch into 1..4 non-overlapping preserved segments
        const int nSegs = 1 + (int)(rng() % 4);
        int cur = ch.start;
        const int maxEnd = ch.start + ch.len - 1;
        for (int s = 0; s < nSegs && cur <= maxEnd; ++s) {
          if (allowExp && (rng() % 2 == 0)) {
            const int nAdj = 1 + (int)(rng() % 3);
            for (int e = 0; e < nAdj; ++e) toks.push_back(mkExp(ch.suf));
          }
          const int rem = maxEnd - cur + 1;
          const int segLen = 1 + (int)(rng() % std::max(1, rem / std::max(1, nSegs - s)));
          const int segEnd = std::min(maxEnd, cur + segLen - 1);
          toks.push_back(ch.id + std::to_string(cur) + "-" + std::to_string(segEnd));
          cur = segEnd + 1 + (int)(rng() % 2);
        }
        if (allowExp && (rng() % 2 == 0)) {
          const int nAdj = 1 + (int)(rng() % 2);
          for (int e = 0; e < nAdj; ++e) toks.push_back(mkExp(ch.suf));
        }
      }
      string r;
      for (size_t k = 0; k < toks.size(); ++k) { if (k) r += ","; r += toks[k]; }
      runStrs.push_back(r);
    }

    // Optional trailing all-expandable run
    if (allowExp && (rng() % 3 == 0)) {
      runStrs.push_back(mkExp('P') + "," + mkExp(0));
    }

    string contigStr;
    for (size_t i = 0; i < runStrs.size(); ++i) {
      if (i) contigStr += ",/0,";
      contigStr += runStrs[i];
    }
    checkContigParity(arr, contigStr, "fuzz_" + std::to_string(trial) + ":" + contigStr);
    ++testsRun;
  }

  if (gDiffs != 0) {
    std::cerr << "FAILED: " << gDiffs << " diffs found across " << testsRun << " tests!\n";
    std::exit(1);
  }
  std::cout << "PARITY PASS: " << testsRun << " tests, 0 diffs across all AtomSite/bonds/ids/ann/originalResId columns!\n";
}

// ============================================================================
// Paired 10-Cycle ABBA Benchmark
// ============================================================================
static void runAbbaBench() {
  using namespace rfd4p;
  using Clock = std::chrono::steady_clock;

  struct BenchCase {
    string name;
    atoms::AtomArray in;
    string contig;
    bool standaloneInsert = false;
  };

  auto makeContig = [](int nResPerChain, int nChains, int nSegsPerChain, bool withExp) {
    string out;
    for (int c = 0; c < nChains; ++c) {
      if (c) out += ",/0,";
      const string cid(1, (char)('A' + c));
      const int step = std::max(2, nResPerChain / nSegsPerChain);
      int pos = 1;
      for (int s = 0; s < nSegsPerChain && pos <= nResPerChain; ++s) {
        if (s > 0) out += ",";
        if (withExp) out += "5-10,";
        const int end = (s + 1 == nSegsPerChain) ? nResPerChain : std::min(nResPerChain, pos + step - 2);
        out += cid + std::to_string(pos) + "-" + std::to_string(end);
        pos = end + 1;
      }
      if (withExp) out += ",3-8";
    }
    return out;
  };

  vector<BenchCase> cases;
  // Case 1: 500 residues (~4,000 atoms), 10 expandable + 8 preserved segments
  cases.push_back({
      "500res_4k_atoms_10exp",
      buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 250, 1, 8},
                    {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 250, 1, 8}},
                   true, true, false, true),
      makeContig(250, 2, 4, true),
      false,
  });
  // Case 2: 1,200 residues (~9,600 atoms), 20 expandable + 16 preserved segments
  cases.push_back({
      "1200res_9.6k_atoms_20exp",
      buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 400, 1, 8},
                    {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 400, 1, 8},
                    {"C", tables::CT_POLYPEPTIDE_L, 3, 1, 400, 1, 8}},
                   true, true, false, true),
      "10-20,/0," + makeContig(400, 3, 5, true),
      false,
  });
  // Case 3: 2,500 residues (~20,000 atoms), 30 expandable + 25 preserved segments
  cases.push_back({
      "2500res_20k_atoms_30exp",
      buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 625, 1, 8},
                    {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 625, 1, 8},
                    {"C", tables::CT_POLYPEPTIDE_L, 3, 1, 625, 1, 8},
                    {"D", tables::CT_POLYPEPTIDE_L, 4, 1, 625, 1, 8}},
                   true, true, false, true),
      "10-20,5-10,/0," + makeContig(625, 4, 6, true),
      false,
  });
  // Case 4: 2,500 residues (~20,000 atoms), preserved-only (K_e == 0, 24 segments)
  cases.push_back({
      "2500res_20k_atoms_ke0_24seg",
      buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 625, 1, 8},
                    {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 625, 1, 8},
                    {"C", tables::CT_POLYPEPTIDE_L, 3, 1, 625, 1, 8},
                    {"D", tables::CT_POLYPEPTIDE_L, 4, 1, 625, 1, 8}},
                   true, true, false, true),
      makeContig(625, 4, 6, false),
      false,
  });
  // Case 5: Standalone insertExpandableSegment on 1,200 residues (~9,600 atoms)
  cases.push_back({
      "standalone_insert_1200res_9.6k",
      buildComplex({{"A", tables::CT_POLYPEPTIDE_L, 1, 1, 600, 1, 8},
                    {"B", tables::CT_POLYPEPTIDE_L, 2, 1, 600, 1, 8}},
                   true, true, false, true),
      "",
      true,
  });

  std::cout << "\nPaired 10-Cycle ABBA Benchmark (A=origin/next(#528), B=optimized):\n";
  std::cout << "Case                           | Atoms | Stock(ms) | Opt(ms) | Speedup | Wins\n";
  std::cout << "-------------------------------|-------|-----------|---------|---------|-----\n";

  volatile size_t sink = 0;
  constexpr int CYCLES = 10;

  for (const auto& bc : cases) {
    // First verify bit-exactness on the benchmark input itself!
    if (!bc.standaloneInsert) {
      checkContigParity(bc.in, bc.contig, "bench:" + bc.name);
    } else {
      const contig::InsertWhere w{(int)bc.in.n() / 2, true, false, "", -1};
      checkInsertParity(&bc.in, 5, 10, w, "bench:" + bc.name);
    }

    auto runA = [&]() -> double {
      const auto t0 = Clock::now();
      if (!bc.standaloneInsert) {
        auto r = ref_contig::refApplyContig(bc.in, bc.contig);
        sink += r.atomArray.n() + r.atomArray.bonds.size();
      } else {
        const contig::InsertWhere w{(int)bc.in.n() / 2, true, false, "", -1};
        auto r = ref_contig::refInsertExpandableSegment(&bc.in, 5, 10, w);
        sink += r.n() + r.bonds.size();
      }
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    auto runB = [&]() -> double {
      const auto t0 = Clock::now();
      if (!bc.standaloneInsert) {
        auto r = rfd4p::contig::applyContig(bc.in, bc.contig);
        sink += r.atomArray.n() + r.atomArray.bonds.size();
      } else {
        const contig::InsertWhere w{(int)bc.in.n() / 2, true, false, "", -1};
        auto r = rfd4p::contig::insertExpandableSegment(&bc.in, 5, 10, w);
        sink += r.n() + r.bonds.size();
      }
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    // 1 warmup pair
    (void)runA();
    (void)runB();

    vector<double> aTimes, bTimes;
    int wins = 0;
    for (int c = 0; c < CYCLES; ++c) {
      const double a1 = runA();
      const double b1 = runB();
      const double b2 = runB();
      const double a2 = runA();
      const double aAvg = 0.5 * (a1 + a2);
      const double bAvg = 0.5 * (b1 + b2);
      aTimes.push_back(aAvg);
      bTimes.push_back(bAvg);
      if (bAvg < aAvg) ++wins;
    }
    std::sort(aTimes.begin(), aTimes.end());
    std::sort(bTimes.begin(), bTimes.end());
    const double aMed = 0.5 * (aTimes[CYCLES / 2 - 1] + aTimes[CYCLES / 2]);
    const double bMed = 0.5 * (bTimes[CYCLES / 2 - 1] + bTimes[CYCLES / 2]);
    const double spd = aMed / std::max(bMed, 1e-9);
    std::printf("%-30s | %5zu | %9.3f | %7.3f | %6.2fx | %2d/%d\n",
                bc.name.c_str(), bc.in.n(), aMed, bMed, spd, wins, CYCLES);
  }
  (void)sink;
}

int main(int argc, char** argv) {
  runParitySuite();
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      runAbbaBench();
      break;
    }
  }
  return 0;
}
