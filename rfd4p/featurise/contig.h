// `applyContig`: a contig against a real input structure.
//
// 🔴 A CONTIG HAS THREE KINDS OF TOKEN AND THE SPEC PATH ONLY EVER SAW ONE. `name:min-maxP` is a
// named expandable segment and is all a pure design job contains; `A16-35` PRESERVES residues of
// an input structure, and `/0` breaks the chain. The preserved kind is what needs the mmCIF
// reader, which is why it was refused by name until the reader existed.
//
// 🔴 AND THE TWO INSERTION RULES ARE NOT SYMMETRIC. An expandable token with a preserved token
// after it is inserted BEFORE that token's first atom; one with nothing after it is appended
// after the run's last atom; and one in a run with no preserved tokens at all starts a NEW
// chain. Reading it as "insert where the token sits" gets the first two the same and the third
// wrong.
#pragma once
#include "atoms.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rfd4p {
namespace contig {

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
