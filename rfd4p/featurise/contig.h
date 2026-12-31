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
  if (sentinelIdx < 0 || (size_t)sentinelIdx >= a.n())
    throw std::out_of_range("flankingBondAtoms: sentinelIdx out of range");
  const int ct = a.site.chainType[sentinelIdx];
  const std::pair<string, string> p = cif::polymerizationAtoms("", ct);
  if (p.first.empty() || p.second.empty()) return {-1, -1};
  const string& termName = p.first;
  const string& startName = p.second;
  const bool haveIid = a.ids.chainIid.size() == a.n();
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
  if (segMin < 0 || segMax < segMin) {
    throw std::runtime_error("insertExpandableSegment: invalid segment length range");
  }
  const size_t n = in ? in->n() : 0;
  if (n >= (size_t)std::numeric_limits<int>::max()) {
    throw std::runtime_error("insertExpandableSegment: atom count overflow");
  }
  if (n == 0 && !where.newChain) {
    fprintf(stderr, "Cannot insert an expandable segment into an empty array without a new chain\n");
    exit(1);
  }
  if (!where.newChain && (where.atomIdx < 0 || (size_t)where.atomIdx >= n)) {
    throw std::runtime_error("insertExpandableSegment: atomIdx out of range");
  }
  if (in) {
    if (!in->ids.chainIid.empty() && in->ids.chainIid.size() != n) {
      throw std::runtime_error("insertExpandableSegment: ids.chainIid size mismatch");
    }
    const auto& s = in->site;
    const bool siteOk =
        s.element.size() == n && s.atomName.size() == n && s.resName.size() == n &&
        s.chainId.size() == n && s.insCode.size() == n && s.labelAltId.size() == n &&
        s.chemCompType.size() == n && s.labelEntityId.size() == n && s.resId.size() == n &&
        s.authSeqId.size() == n && s.atomId.size() == n && s.charge.size() == n &&
        s.atomicNumber.size() == n && s.chainType.size() == n && s.x.size() == n &&
        s.y.size() == n && s.z.size() == n && s.bFactor.size() == n && s.occupancy.size() == n &&
        s.hetero.size() == n && s.isPolymer.size() == n && s.isAromatic.size() == n &&
        s.isLeavingAtom.size() == n;
    if (!siteOk) {
      throw std::runtime_error("insertExpandableSegment: site column size mismatch");
    }
    for (const auto& [key, src] : in->ann.ints) {
      if (src.size() != n) {
        throw std::runtime_error("insertExpandableSegment: int annotation '" + key + "' size mismatch");
      }
    }
    for (const auto& [key, src] : in->ann.strings) {
      if (src.size() != n) {
        throw std::runtime_error("insertExpandableSegment: string annotation '" + key + "' size mismatch");
      }
    }
    for (const auto& [key, src] : in->ann.floats) {
      auto spec = tables::ANNOTATIONS_1BODY.find(key);
      const int cols = (n && src.size() == n * 3) ? 3
                       : (spec != tables::ANNOTATIONS_1BODY.end() && spec->second.cols > 1 ? spec->second.cols : 1);
      if (cols <= 0 || (n > 0 && (size_t)cols > SIZE_MAX / n) || src.size() != n * (size_t)cols) {
        throw std::runtime_error("insertExpandableSegment: float annotation '" + key + "' size mismatch");
      }
    }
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
      if (src.size() != n) {
        throw std::runtime_error("insertExpandableSegment: column size mismatch");
      }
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

namespace detail {

inline int sentinelIntDefault(const string& key, bool hasCondIndex) {
  if (key == "condition_index-group_1_token") {
    if (!hasCondIndex) return 0;
    auto spec = tables::ANNOTATIONS_1BODY.find("condition_index_1_residue");
    const int idxDefault = spec == tables::ANNOTATIONS_1BODY.end() ? 0 : (int)spec->second.fallback;
    return idxDefault ? 0 : 1;
  }
  auto spec = tables::ANNOTATIONS_1BODY.find(key);
  return spec == tables::ANNOTATIONS_1BODY.end() ? 0 : (int)spec->second.fallback;
}

inline double sentinelFloatDefault(const string& key) {
  auto spec = tables::ANNOTATIONS_1BODY.find(key);
  return spec == tables::ANNOTATIONS_1BODY.end() ? NAN : spec->second.fallback;
}

inline string sentinelStringDefault(const string& key) {
  if (key == "condition_cath-label_1_residue") return "x.x.x.x";
  auto spec = tables::ANNOTATIONS_1BODY.find(key);
  return spec == tables::ANNOTATIONS_1BODY.end() ? string() : string(spec->second.text);
}

inline void writeSentinelSiteOverrides(cif::AtomSite& site, size_t pos, const string& chainId,
                                       const string& resName, int sentinelResId, int chainType,
                                       uint8_t isPolymer, int labelEntityId) {
  site.chainId[pos] = chainId;
  site.resName[pos] = resName;
  site.atomName[pos] = "UNK";
  site.element[pos] = "X";
  site.x[pos] = site.y[pos] = site.z[pos] = NAN;
  site.hetero[pos] = 1;
  site.resId[pos] = sentinelResId;
  site.authSeqId[pos] = sentinelResId;
  site.insCode[pos] = "";
  site.occupancy[pos] = 0.0;
  site.bFactor[pos] = NAN;
  site.charge[pos] = 0;
  site.atomicNumber[pos] = 0;
  site.isAromatic[pos] = 0;
  site.isLeavingAtom[pos] = 0;
  site.chemCompType[pos] = "NON-POLYMER";
  site.chainType[pos] = chainType;
  site.isPolymer[pos] = isPolymer;
  site.labelEntityId[pos] = labelEntityId;
}

inline uint64_t bondPairKey(int u, int v) {
  const uint32_t a = (uint32_t)std::min(u, v);
  const uint32_t b = (uint32_t)std::max(u, v);
  return ((uint64_t)a << 32) | (uint64_t)b;
}

}  // namespace detail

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
  for (auto& r : runs) if (!r.empty()) nonEmpty.push_back(r);
  if (nonEmpty.empty()) {
    fprintf(stderr, "Contig string produced no chain runs.\n");
    exit(1);
  }
  // 🔴 UPSTREAM'S CHECKS, IN UPSTREAM'S WORDS (`contig_spec.py`; spec.js `applyContig` has the
  // same): a duplicated segment name, overlapping preserved segments, a range past its chain, a
  // suffix disagreeing with its anchor, and an input with nothing to preserve.
  {
    std::map<string, int> seenNames;
    std::set<string> dupes;
    for (const Token& t : tokens) {
      if (t.kind == Token::EXPANDABLE && !t.name.empty() && seenNames[t.name]++) dupes.insert(t.name);
    }
    if (!dupes.empty()) {
      string list;
      for (const string& d : dupes) list += (list.empty() ? "" : ",") + ("\"" + d + "\"");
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

  std::set<string> claimed;
  for (const auto& run : nonEmpty) {
    for (const Token& t : run) if (t.kind == Token::PRESERVED) claimed.insert(t.chainId);
  }
  // `createChainIdGenerator`: A..Z then AA..ZZ, skipping anything a preserved segment claims.
  vector<string> synth;
  for (char c = 'A'; c <= 'Z'; ++c) {
    const string s(1, c);
    if (!claimed.count(s)) synth.push_back(s);
  }
  for (char c = 'A'; c <= 'Z' && synth.size() < 702; ++c) {
    for (char d = 'A'; d <= 'Z'; ++d) {
      const string s = string(1, c) + d;
      if (!claimed.count(s)) synth.push_back(s);
    }
  }
  size_t synthAt = 0;

  struct Run { vector<Token> tokens; string chainId; };
  vector<Run> chainRuns;
  std::set<string> seen;
  for (const auto& runTokens : nonEmpty) {
    string chainId;
    std::set<string> cids;
    for (const Token& t : runTokens) if (t.kind == Token::PRESERVED) cids.insert(t.chainId);
    if (!cids.empty()) {
      if (cids.size() > 1) {
        fprintf(stderr, "An output chain mixes preserved segments from multiple chains\n");
        exit(1);
      }
      chainId = *cids.begin();
    } else {
      if (synthAt >= synth.size()) { fprintf(stderr, "ran out of chain ids\n"); exit(1); }
      chainId = synth[synthAt++];
    }
    if (seen.count(chainId)) {
      fprintf(stderr, "Contig produces two separate output chains both named %s\n", chainId.c_str());
      exit(1);
    }
    seen.insert(chainId);
    chainRuns.push_back({runTokens, chainId});
  }

  // Single O(N) pre-index of `in` by chainId.
  struct ChainIdx {
    vector<int> atomIndices;
    bool sortedResIds = true;
    int minResId = INT32_MAX;
    int maxResId = INT32_MIN;
    int firstChainType = -1;
    bool multiChainType = false;
  };
  const size_t inN = in.n();
  std::unordered_map<std::string_view, ChainIdx> chainIndex;
  const bool inHasIid = !in.ids.chainIid.empty() && in.ids.chainIid.size() == inN;
  bool uniformDefaultIid = true;
  if (inN > 0) {
    std::string_view prevCid;
    ChainIdx* cur = nullptr;
    for (size_t i = 0; i < inN; ++i) {
      const std::string_view cid = in.site.chainId[i];
      if (!cur || cid != prevCid) {
        prevCid = cid;
        cur = &chainIndex[cid];
      }
      cur->atomIndices.push_back((int)i);
      const int rid = in.site.resId[i];
      if (rid < cur->maxResId) cur->sortedResIds = false;
      if (rid < cur->minResId) cur->minResId = rid;
      if (rid > cur->maxResId) cur->maxResId = rid;
      const int ct = in.site.chainType[i];
      if (cur->firstChainType == -1) cur->firstChainType = ct;
      else if (ct != cur->firstChainType) cur->multiChainType = true;
      if (uniformDefaultIid && inHasIid) {
        const string& iid = in.ids.chainIid[i];
        if (iid.size() != cid.size() + 2 ||
            iid.compare(0, cid.size(), cid.data(), cid.size()) != 0 ||
            iid[cid.size()] != '_' || iid[cid.size() + 1] != '1') {
          uniformDefaultIid = false;
        }
      }
    }
  }

  struct PreservedPiece {
    vector<int> selected;
    vector<int> baseResIds;
    int firstAtomUid = 0;
    int firstResLen = 0;
    int lastResStart = 0;
    int firstResId = 0;
    int lastResId = 0;
    int tokIdx = -1;
  };
  struct Chunk {
    bool isSentinel = false;
    bool iidCanonical = false;
    string chainId;
    int resIdShift = 0;
    int pieceIdx = -1;
    vector<int> customResIds;
    int atomUid = -1;
    int resId = 1;
    int segMin = 0, segMax = 0, segUid = 0;
    int chainType = tables::CT_POLYPEPTIDE_L;
    uint8_t isPolymer = 1;
    int labelEntityId = 1;
    int rootOrigAtomIdx = -1;
    string defaultResName;
    string finalResName;
  };
  struct BondEvent {
    bool isPiece = false;
    int pieceIdx = -1;
    int uidU = -1, uidV = -1;
    int type = tables::BT_SINGLE;
    bool alive = true;
  };
  struct PreparedRun {
    bool have = false;
    vector<int> pieceIds;
  };

  vector<PreservedPiece> allPieces;
  vector<int> atomPiece(inN, -1);
  vector<int> atomUidOfIn(inN, -1);
  int nextAtomUid = 0;

  const vector<int>* inExpMin = nullptr;
  if (auto it = in.ann.ints.find("annotation_expsegmin_1_residue");
      it != in.ann.ints.end() && it->second.size() == inN) {
    inExpMin = &it->second;
  }
  const vector<int>* inExpUid = nullptr;
  if (auto it = in.ann.ints.find("_expseg_uid");
      it != in.ann.ints.end() && it->second.size() == inN) {
    inExpUid = &it->second;
  }

  auto buildRunPreserved = [&](const Run& run) {
    PreparedRun out;
    int nextResId = 1;
    for (size_t tokIdx = 0; tokIdx < run.tokens.size(); ++tokIdx) {
      const Token& tok = run.tokens[tokIdx];
      if (tok.kind != Token::PRESERVED) continue;
      auto cit = chainIndex.find(tok.chainId);
      PreservedPiece piece;
      piece.tokIdx = (int)tokIdx;
      if (cit != chainIndex.end()) {
        const vector<int>& cAtoms = cit->second.atomIndices;
        if (cit->second.sortedResIds) {
          // Search just this chain's subsequence. Keep ties and the original atom order.
          const auto& ids = in.site.resId;
          const auto lo = std::lower_bound(cAtoms.begin(), cAtoms.end(), tok.start,
              [&](int idx, int rid) { return ids[(size_t)idx] < rid; });
          const auto hi = std::upper_bound(lo, cAtoms.end(), tok.end,
              [&](int rid, int idx) { return rid < ids[(size_t)idx]; });
          piece.selected.assign(lo, hi);
        } else {
          for (const int idx : cAtoms) {
            const int rid = in.site.resId[(size_t)idx];
            if (rid >= tok.start && rid <= tok.end) piece.selected.push_back(idx);
          }
        }
      }
      if (piece.selected.empty()) {
        fprintf(stderr, "Preserved segment '%s%d-%d' matched no atoms.\n", tok.chainId.c_str(),
                tok.start, tok.end);
        exit(1);
      }
      const int chainMin = cit->second.minResId;
      const int chainMax = cit->second.maxResId;
      if (tok.start < chainMin || tok.end > chainMax) {
        fprintf(stderr, "Preserved segment '%s%d-%d' runs outside chain %s, whose residues are "
                        "%d-%d.\n", tok.chainId.c_str(), tok.start, tok.end, tok.chainId.c_str(),
                chainMin, chainMax);
        exit(1);
      }
      const size_t m = piece.selected.size();
      piece.baseResIds.resize(m);
      int r = 0;
      int lastStart = 0;
      int firstEnd = -1;
      for (size_t k = 0; k < m; ++k) {
        if (k > 0) {
          const int prev = piece.selected[k - 1], cur = piece.selected[k];
          if (in.site.chainId[(size_t)cur] != in.site.chainId[(size_t)prev] ||
              in.site.resId[(size_t)cur] != in.site.resId[(size_t)prev] ||
              in.site.resName[(size_t)cur] != in.site.resName[(size_t)prev] ||
              in.site.insCode[(size_t)cur] != in.site.insCode[(size_t)prev]) {
            if (firstEnd < 0) firstEnd = (int)k;
            ++r;
            lastStart = (int)k;
          }
        }
        piece.baseResIds[k] = nextResId + r;
      }
      if (firstEnd < 0) firstEnd = (int)m;
      piece.firstResLen = firstEnd;
      piece.lastResStart = lastStart;
      piece.firstResId = piece.baseResIds.front();
      piece.lastResId = piece.baseResIds.back();
      nextResId += r + 1;

      const int pieceId = (int)allPieces.size();
      piece.firstAtomUid = nextAtomUid;
      nextAtomUid += (int)m;
      for (size_t k = 0; k < m; ++k) {
        const int orig = piece.selected[k];
        atomPiece[(size_t)orig] = pieceId;
        atomUidOfIn[(size_t)orig] = piece.firstAtomUid + (int)k;
      }
      allPieces.push_back(std::move(piece));
      out.pieceIds.push_back(pieceId);
      out.have = true;
    }
    return out;
  };

  auto resolveRunChainType = [&](const Run& run) {
    int anchor = -1;
    for (const Token& t : run.tokens) {
      if (t.kind != Token::PRESERVED) continue;
      auto cit = chainIndex.find(t.chainId);
      if (cit != chainIndex.end()) {
        if (cit->second.multiChainType) {
          fprintf(stderr, "Input chain '%s' contains multiple ChainTypes -- a contig run anchored on "
                          "this chain can't unambiguously default an unsuffixed expandable segment's "
                          "type. Split this chain into separately-named chains upstream.\n",
                  t.chainId.c_str());
          exit(1);
        }
        if (cit->second.firstChainType >= 0) anchor = cit->second.firstChainType;
      }
      break;
    }
    std::set<int> requested;
    for (const Token& t : run.tokens) {
      if (t.kind == Token::EXPANDABLE && t.chainType >= 0) requested.insert(t.chainType);
    }
    if (requested.size() > 1) {
      fprintf(stderr, "Chain run requests conflicting chain types.\n");
      exit(1);
    }
    if (requested.empty()) return anchor >= 0 ? anchor : (int)tables::CT_POLYPEPTIDE_L;
    const int chainType = *requested.begin();
    if (anchor >= 0 && chainType != anchor) {
      fprintf(stderr, "An expandable segment explicitly specifies chain type %d, which disagrees "
                      "with its run's anchor chain type %d.\n", chainType, anchor);
      exit(1);
    }
    return chainType;
  };

  bool haveAssembled = false;
  bool anyExpandable = false;
  size_t curTotalAtoms = 0;
  size_t atomsAfterLastExp = 0;
  int lastExpAtomUid = -1;
  string lastExpDefaultResName;
  int curMaxEntityId = 0;
  int curMaxUid = -1;
  vector<Chunk> chunks;
  vector<BondEvent> bondEvents;
  std::unordered_map<uint64_t, vector<int>> sentinelBondEvents;

  auto chunkAtomCount = [&](const Chunk& c) -> int {
    return c.isSentinel ? 1 : (int)allPieces[(size_t)c.pieceIdx].selected.size();
  };
  auto chunkResIdAt = [&](const Chunk& c, int localIdx) -> int {
    if (c.isSentinel) return c.resId + c.resIdShift;
    if (!c.customResIds.empty()) return c.customResIds[(size_t)localIdx];
    return allPieces[(size_t)c.pieceIdx].baseResIds[(size_t)localIdx] + c.resIdShift;
  };
  auto chunkFirstResId = [&](const Chunk& c) -> int {
    return chunkResIdAt(c, 0);
  };
  auto chunkLastResId = [&](const Chunk& c) -> int {
    return chunkResIdAt(c, chunkAtomCount(c) - 1);
  };
  auto chunkChainAt = [&](const Chunk& c, int localIdx) -> string {
    if (c.iidCanonical) return c.chainId + "_1";
    return in.ids.chainIid[(size_t)allPieces[(size_t)c.pieceIdx].selected[(size_t)localIdx]];
  };
  auto chunkResNameAt = [&](const Chunk& c, int localIdx, int activeSentinelChunk) -> const string& {
    if (c.isSentinel) {
      return (&c == &chunks[(size_t)activeSentinelChunk]) ? c.defaultResName : c.finalResName;
    }
    return in.site.resName[(size_t)allPieces[(size_t)c.pieceIdx].selected[(size_t)localIdx]];
  };
  auto chunkInsCodeAt = [&](const Chunk& c, int localIdx) -> const string& {
    static const string EMPTY_INS;
    if (c.isSentinel) return EMPTY_INS;
    return in.site.insCode[(size_t)allPieces[(size_t)c.pieceIdx].selected[(size_t)localIdx]];
  };
  auto chunkAtomNameAt = [&](const Chunk& c, int localIdx) -> const string& {
    static const string UNK_ATOM = "UNK";
    if (c.isSentinel) return UNK_ATOM;
    return in.site.atomName[(size_t)allPieces[(size_t)c.pieceIdx].selected[(size_t)localIdx]];
  };
  auto chunkAtomUidAt = [&](const Chunk& c, int localIdx) -> int {
    if (c.isSentinel) return c.atomUid;
    return allPieces[(size_t)c.pieceIdx].firstAtomUid + localIdx;
  };
  auto chunkExpandableAt = [&](const Chunk& c, int localIdx) -> bool {
    if (c.isSentinel) return c.segMin != -1;
    const int orig = allPieces[(size_t)c.pieceIdx].selected[(size_t)localIdx];
    return inExpMin != nullptr && (*inExpMin)[(size_t)orig] != -1;
  };

  auto stepPrev = [&](int& ci, int& li) -> bool {
    if (li > 0) { --li; return true; }
    if (ci > 0) { --ci; li = chunkAtomCount(chunks[(size_t)ci]) - 1; return true; }
    return false;
  };
  auto stepNext = [&](int& ci, int& li) -> bool {
    if (li + 1 < chunkAtomCount(chunks[(size_t)ci])) { ++li; return true; }
    if (ci + 1 < (int)chunks.size()) { ++ci; li = 0; return true; }
    return false;
  };

  auto symbolicInstallSentinelBonds = [&](size_t sentChunkIdx, const string& sentinelChainId,
                                          const string& sentinelChainIdentifier,
                                          int sentinelChainType, int sentinelUid) {
    const std::pair<string, string> p = cif::polymerizationAtoms("", sentinelChainType);
    if (p.first.empty() || p.second.empty()) return;
    const string& termName = p.first;
    const string& startName = p.second;

    int prevUid = -1, nextUid = -1;
    if (uniformDefaultIid) {
      if (sentChunkIdx > 0) {
        const Chunk& prevC = chunks[sentChunkIdx - 1];
        if (prevC.chainId == sentinelChainId) {
          if (prevC.isSentinel) {
            if (prevC.segMin != -1) prevUid = prevC.atomUid;
          } else {
            const PreservedPiece& pp = allPieces[(size_t)prevC.pieceIdx];
            const int ps = pp.lastResStart, pe = (int)pp.selected.size();
            for (int k = ps; k < pe; ++k) {
              const int orig = pp.selected[(size_t)k];
              if (in.site.atomName[(size_t)orig] == termName ||
                  (pe - ps == 1 && inExpMin && (*inExpMin)[(size_t)orig] != -1)) {
                prevUid = pp.firstAtomUid + k;
                break;
              }
            }
          }
        }
      }
      if (sentChunkIdx + 1 < chunks.size()) {
        const Chunk& nextC = chunks[sentChunkIdx + 1];
        if (nextC.chainId == sentinelChainId) {
          if (nextC.isSentinel) {
            if (nextC.segMin != -1) nextUid = nextC.atomUid;
          } else {
            const PreservedPiece& np = allPieces[(size_t)nextC.pieceIdx];
            const int ns = 0, ne = np.firstResLen;
            for (int k = ns; k < ne; ++k) {
              const int orig = np.selected[(size_t)k];
              if (in.site.atomName[(size_t)orig] == startName ||
                  (ne - ns == 1 && inExpMin && (*inExpMin)[(size_t)orig] != -1)) {
                nextUid = np.firstAtomUid + k;
                break;
              }
            }
          }
        }
      }
    } else {
      // Exact residue-boundary walk handling arbitrary custom `in.ids.chainIid` (including
      // resId/resName collisions across chunk boundaries).
      const int activeIdx = (int)sentChunkIdx;
      auto sameResPos = [&](int ci1, int li1, int ci2, int li2) {
        const Chunk& c1 = chunks[(size_t)ci1];
        const Chunk& c2 = chunks[(size_t)ci2];
        return c1.chainId == c2.chainId &&
               chunkResIdAt(c1, li1) == chunkResIdAt(c2, li2) &&
               chunkResNameAt(c1, li1, activeIdx) == chunkResNameAt(c2, li2, activeIdx) &&
               chunkInsCodeAt(c1, li1) == chunkInsCodeAt(c2, li2);
      };
      int rsCi = activeIdx, rsLi = 0;
      {
        int pci = rsCi, pli = rsLi;
        while (stepPrev(pci, pli) && sameResPos(pci, pli, rsCi, rsLi)) {
          rsCi = pci; rsLi = pli;
        }
      }
      int reCi = activeIdx, reLi = 0;
      {
        int nci = reCi, nli = reLi;
        while (stepNext(nci, nli) && sameResPos(reCi, reLi, nci, nli)) {
          reCi = nci; reLi = nli;
        }
      }
      // Previous residue ends at stepPrev(rsCi, rsLi).
      {
        int peCi = rsCi, peLi = rsLi;
        if (stepPrev(peCi, peLi)) {
          int psCi = peCi, psLi = peLi;
          int resLen = 1;
          int pci = psCi, pli = psLi;
          while (stepPrev(pci, pli) && sameResPos(pci, pli, psCi, psLi)) {
            psCi = pci; psLi = pli; ++resLen;
          }
          if (chunkChainAt(chunks[(size_t)psCi], psLi) == sentinelChainIdentifier) {
            int ci = psCi, li = psLi;
            for (int step = 0; step < resLen; ++step) {
              const Chunk& c = chunks[(size_t)ci];
              if (chunkAtomNameAt(c, li) == termName || (resLen == 1 && chunkExpandableAt(c, li))) {
                prevUid = chunkAtomUidAt(c, li);
                break;
              }
              if (step + 1 < resLen) stepNext(ci, li);
            }
          }
        }
      }
      // Next residue starts at stepNext(reCi, reLi).
      {
        int nsCi = reCi, nsLi = reLi;
        if (stepNext(nsCi, nsLi)) {
          int neCi = nsCi, neLi = nsLi;
          int resLen = 1;
          int nci = neCi, nli = neLi;
          while (stepNext(nci, nli) && sameResPos(neCi, neLi, nci, nli)) {
            neCi = nci; neLi = nli; ++resLen;
          }
          if (chunkChainAt(chunks[(size_t)nsCi], nsLi) == sentinelChainIdentifier) {
            int ci = nsCi, li = nsLi;
            for (int step = 0; step < resLen; ++step) {
              const Chunk& c = chunks[(size_t)ci];
              if (chunkAtomNameAt(c, li) == startName || (resLen == 1 && chunkExpandableAt(c, li))) {
                nextUid = chunkAtomUidAt(c, li);
                break;
              }
              if (step + 1 < resLen) stepNext(ci, li);
            }
          }
        }
      }
    }

    if (prevUid < 0 && nextUid < 0) return;
    if (prevUid >= 0 && nextUid >= 0) {
      auto it = sentinelBondEvents.find(detail::bondPairKey(prevUid, nextUid));
      if (it != sentinelBondEvents.end()) {
        for (const int evIdx : it->second) bondEvents[(size_t)evIdx].alive = false;
        it->second.clear();
      }
    }
    auto hasAliveBond = [&](int x, int y) {
      auto it = sentinelBondEvents.find(detail::bondPairKey(x, y));
      if (it == sentinelBondEvents.end()) return false;
      for (const int evIdx : it->second) {
        if (bondEvents[(size_t)evIdx].alive) return true;
      }
      return false;
    };
    auto addSentinelBond = [&](int x, int y) {
      if (hasAliveBond(x, y)) return;
      const int evIdx = (int)bondEvents.size();
      bondEvents.push_back(BondEvent{false, -1, x, y, tables::BT_SINGLE, true});
      sentinelBondEvents[detail::bondPairKey(x, y)].push_back(evIdx);
    };
    if (prevUid >= 0) addSentinelBond(prevUid, sentinelUid);
    if (nextUid >= 0) addSentinelBond(sentinelUid, nextUid);
  };

  auto processRun = [&](const Run& run, const PreparedRun& prep) {
    const int runChainType = resolveRunChainType(run);
    std::map<int, size_t> liveChunk;
    if (prep.have) {
      haveAssembled = true;
      for (const int pieceId : prep.pieceIds) {
        const PreservedPiece& piece = allPieces[(size_t)pieceId];
        for (const int orig : piece.selected) {
          if (in.site.labelEntityId[(size_t)orig] > curMaxEntityId) {
            curMaxEntityId = in.site.labelEntityId[(size_t)orig];
          }
          if (inExpUid && (*inExpUid)[(size_t)orig] > curMaxUid) {
            curMaxUid = (*inExpUid)[(size_t)orig];
          }
        }
        Chunk c;
        c.isSentinel = false;
        c.iidCanonical = !inHasIid || uniformDefaultIid;
        c.chainId = run.chainId;
        c.pieceIdx = pieceId;
        liveChunk[piece.tokIdx] = chunks.size();
        chunks.push_back(std::move(c));
        curTotalAtoms += piece.selected.size();
        bondEvents.push_back(BondEvent{true, pieceId, -1, -1, 0, true});
      }
    }

    bool firstExpandable = true;
    for (size_t tokIdx = 0; tokIdx < run.tokens.size(); ++tokIdx) {
      const Token& tok = run.tokens[tokIdx];
      if (tok.kind != Token::EXPANDABLE) continue;
      int nextIdx = -1;
      for (size_t j = tokIdx + 1; j < run.tokens.size(); ++j) {
        if (run.tokens[j].kind == Token::PRESERVED) { nextIdx = (int)j; break; }
      }
      bool isNewChain = false;
      bool insertBefore = true;
      size_t insertChunkPos = chunks.size();
      if (nextIdx >= 0) {
        insertChunkPos = liveChunk[nextIdx];
        insertBefore = true;
      } else if (!liveChunk.empty()) {
        insertChunkPos = chunks.size();
        insertBefore = false;
      } else if (firstExpandable) {
        isNewChain = true;
        insertChunkPos = chunks.size();
        haveAssembled = true;
      } else {
        insertChunkPos = chunks.size();
        insertBefore = false;
      }

      const int segUid = ++curMaxUid;
      const int sentUid = nextAtomUid++;
      const string defaultResName = std::to_string(tok.segMin) + "-" + std::to_string(tok.segMax);
      const string finalResName = tok.name.empty() ? defaultResName : tok.name;

      Chunk sent;
      sent.isSentinel = true;
      sent.iidCanonical = true;
      sent.atomUid = sentUid;
      sent.segMin = tok.segMin;
      sent.segMax = tok.segMax;
      sent.segUid = segUid;
      sent.defaultResName = defaultResName;
      sent.finalResName = finalResName;

      bool needsShift = false;
      string chainIdentifier;

      if (isNewChain) {
        sent.chainId = run.chainId;
        sent.resId = 1;
        sent.chainType = runChainType >= 0 ? runChainType : tables::CT_POLYPEPTIDE_L;
        sent.isPolymer = sent.chainType <= tables::CT_RNA ? 1 : 0;
        if (!chunks.empty()) {
          const Chunk& srcC = chunks.back();
          if (srcC.isSentinel) {
            sent.rootOrigAtomIdx = srcC.rootOrigAtomIdx;
          } else {
            sent.rootOrigAtomIdx = allPieces[(size_t)srcC.pieceIdx].selected.back();
          }
          if (sent.chainId != srcC.chainId) {
            sent.labelEntityId = curMaxEntityId + 1;
          } else {
            sent.labelEntityId = srcC.isSentinel
                                     ? srcC.labelEntityId
                                     : in.site.labelEntityId[(size_t)sent.rootOrigAtomIdx];
          }
        } else {
          sent.rootOrigAtomIdx = -1;
          sent.labelEntityId = 1;
        }
        if (sent.labelEntityId > curMaxEntityId) curMaxEntityId = sent.labelEntityId;
        chunks.push_back(std::move(sent));
        ++curTotalAtoms;
      } else {
        const size_t srcChunkIdx = insertBefore ? insertChunkPos : insertChunkPos - 1;
        const Chunk& srcC = chunks[srcChunkIdx];
        const int srcLocalIdx = insertBefore ? 0 : chunkAtomCount(srcC) - 1;
        sent.chainId = srcC.chainId;
        if (srcC.isSentinel) {
          sent.rootOrigAtomIdx = srcC.rootOrigAtomIdx;
          sent.chainType = srcC.chainType;
          sent.isPolymer = srcC.isPolymer;
          sent.labelEntityId = srcC.labelEntityId;
        } else {
          const int orig = allPieces[(size_t)srcC.pieceIdx].selected[(size_t)srcLocalIdx];
          sent.rootOrigAtomIdx = orig;
          sent.chainType = in.site.chainType[(size_t)orig];
          sent.isPolymer = in.site.isPolymer[(size_t)orig];
          sent.labelEntityId = in.site.labelEntityId[(size_t)orig];
        }
        chainIdentifier = uniformDefaultIid ? sent.chainId : chunkChainAt(srcC, srcLocalIdx);

        bool hasBefore = false, hasAfter = false;
        int prevResId = 0, nextResId = 0, firstResId = 0;
        if (uniformDefaultIid) {
          for (size_t ci = insertChunkPos; ci > 0; --ci) {
            if (chunks[ci - 1].chainId == sent.chainId) {
              hasBefore = true;
              prevResId = chunkLastResId(chunks[ci - 1]);
              break;
            }
          }
          for (size_t ci = insertChunkPos; ci < chunks.size(); ++ci) {
            if (chunks[ci].chainId == sent.chainId) {
              hasAfter = true;
              nextResId = chunkFirstResId(chunks[ci]);
              break;
            }
          }
          if (!hasBefore) firstResId = nextResId;
        } else {
          for (size_t ci = insertChunkPos; ci > 0 && !hasBefore; --ci) {
            const Chunk& c = chunks[ci - 1];
            if (c.iidCanonical) {
              if (c.chainId + "_1" == chainIdentifier) {
                hasBefore = true;
                prevResId = chunkLastResId(c);
              }
            } else {
              const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
              for (int k = (int)pp.selected.size() - 1; k >= 0; --k) {
                if (in.ids.chainIid[(size_t)pp.selected[(size_t)k]] == chainIdentifier) {
                  hasBefore = true;
                  prevResId = chunkResIdAt(c, k);
                  break;
                }
              }
            }
          }
          for (size_t ci = insertChunkPos; ci < chunks.size() && !hasAfter; ++ci) {
            const Chunk& c = chunks[ci];
            if (c.iidCanonical) {
              if (c.chainId + "_1" == chainIdentifier) {
                hasAfter = true;
                nextResId = chunkFirstResId(c);
              }
            } else {
              const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
              for (int k = 0; k < (int)pp.selected.size(); ++k) {
                if (in.ids.chainIid[(size_t)pp.selected[(size_t)k]] == chainIdentifier) {
                  hasAfter = true;
                  nextResId = chunkResIdAt(c, k);
                  break;
                }
              }
            }
          }
          if (!hasBefore) firstResId = nextResId;
        }

        if (hasBefore) {
          if (prevResId == std::numeric_limits<int>::max())
            throw std::runtime_error("insertExpandableSegment: residue ID overflow (INT_MAX)");
          if (hasAfter) {
            if ((int64_t)nextResId > (int64_t)prevResId + 1) {
              sent.resId = nextResId - 1;
              needsShift = false;
            } else {
              sent.resId = prevResId + 1;
              needsShift = true;
            }
          } else {
            sent.resId = prevResId + 1;
            needsShift = true;
          }
        } else {
          if (firstResId > 0) {
            sent.resId = firstResId - 1;
            needsShift = false;
          } else {
            sent.resId = firstResId;
            needsShift = true;
          }
        }

        const int sentinelResIdVal = sent.resId;
        const int sentinelChainTypeVal = sent.chainType;
        const string sentinelChainIdVal = sent.chainId;
        chunks.insert(chunks.begin() + (ptrdiff_t)insertChunkPos, std::move(sent));
        for (auto& [k, cIdx] : liveChunk) {
          if (cIdx >= insertChunkPos) ++cIdx;
        }
        ++curTotalAtoms;

        if (needsShift) {
          auto shiftCanonicalChunk = [&](Chunk& c) {
            if (c.isSentinel) {
              const int r = c.resId + c.resIdShift;
              if (r >= sentinelResIdVal) {
                if (r == std::numeric_limits<int>::max())
                  throw std::runtime_error("insertExpandableSegment: residue ID overflow while shifting");
                ++c.resIdShift;
              }
            } else if (c.customResIds.empty()) {
              const int lo = allPieces[(size_t)c.pieceIdx].firstResId + c.resIdShift;
              const int hi = allPieces[(size_t)c.pieceIdx].lastResId + c.resIdShift;
              if (hi < sentinelResIdVal) return;
              if (lo >= sentinelResIdVal) {
                if (hi == std::numeric_limits<int>::max())
                  throw std::runtime_error("insertExpandableSegment: residue ID overflow while shifting");
                ++c.resIdShift;
              } else {
                const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
                c.customResIds.resize(pp.baseResIds.size());
                for (size_t k = 0; k < pp.baseResIds.size(); ++k) {
                  int r = pp.baseResIds[k] + c.resIdShift;
                  if (r >= sentinelResIdVal) {
                    if (r == std::numeric_limits<int>::max())
                      throw std::runtime_error("insertExpandableSegment: residue ID overflow while shifting");
                    ++r;
                  }
                  c.customResIds[k] = r;
                }
                c.resIdShift = 0;
              }
            } else {
              for (int& r : c.customResIds) {
                if (r >= sentinelResIdVal) {
                  if (r == std::numeric_limits<int>::max())
                    throw std::runtime_error("insertExpandableSegment: residue ID overflow while shifting");
                  ++r;
                }
              }
            }
          };

          for (size_t ci = insertChunkPos + 1; ci < chunks.size(); ++ci) {
            Chunk& c = chunks[ci];
            if (uniformDefaultIid) {
              if (c.chainId != sentinelChainIdVal) continue;
              shiftCanonicalChunk(c);
            } else if (c.iidCanonical) {
              if (c.chainId + "_1" != chainIdentifier) continue;
              shiftCanonicalChunk(c);
            } else {
              const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
              if (c.customResIds.empty()) {
                c.customResIds.resize(pp.baseResIds.size());
                for (size_t k = 0; k < pp.baseResIds.size(); ++k) {
                  c.customResIds[k] = pp.baseResIds[k] + c.resIdShift;
                }
                c.resIdShift = 0;
              }
              for (size_t k = 0; k < pp.selected.size(); ++k) {
                if (in.ids.chainIid[(size_t)pp.selected[k]] == chainIdentifier &&
                    c.customResIds[k] >= sentinelResIdVal) {
                  if (c.customResIds[k] == std::numeric_limits<int>::max())
                    throw std::runtime_error("insertExpandableSegment: residue ID overflow while shifting");
                  ++c.customResIds[k];
                }
              }
            }
          }
        }

        symbolicInstallSentinelBonds(insertChunkPos, sentinelChainIdVal, chainIdentifier,
                                     sentinelChainTypeVal, sentUid);
      }

      if (!uniformDefaultIid) {
        for (Chunk& c : chunks) c.iidCanonical = true;
      }
      anyExpandable = true;
      atomsAfterLastExp = curTotalAtoms;
      lastExpAtomUid = sentUid;
      lastExpDefaultResName = defaultResName;
      firstExpandable = false;
    }
  };

  vector<std::pair<Run, PreparedRun>> pending;
  for (const Run& run : chainRuns) {
    PreparedRun prep = buildRunPreserved(run);
    if (!haveAssembled && !prep.have) { pending.push_back({run, std::move(prep)}); continue; }
    processRun(run, prep);
    const size_t unblockedChunks = chunks.size();
    for (auto& [prun, pprep] : pending) processRun(prun, pprep);
    if (!pending.empty()) {
      std::rotate(chunks.begin(), chunks.begin() + (ptrdiff_t)unblockedChunks, chunks.end());
    }
    pending.clear();
  }
  if (!haveAssembled && !pending.empty()) {
    for (auto& [prun, pprep] : pending) processRun(prun, pprep);
    pending.clear();
  }

  // Single pre-sized materialization of `assembled` and `originalResId`.
  const size_t totalN = curTotalAtoms;
  atoms::AtomArray assembled;
  vector<int> originalResId(totalN);
  vector<int> uidToFinalPos((size_t)nextAtomUid, -1);

  if (inN == 0) {
    assembled.site.n = totalN;
    atoms::forEachColumn(assembled, [totalN](auto& column) {
      using V = std::decay_t<decltype(column)>;
      if constexpr (std::is_same_v<V, vector<string>>) column.assign(totalN, string());
      else if constexpr (std::is_same_v<V, vector<double>>) column.assign(totalN, 0.0);
      else column.assign(totalN, 0);
    });
    assembled.site.atomId.assign(totalN, 1);
    assembled.site.labelAltId.assign(totalN, ".");
    vector<int>& segMinCol = assembled.ann.ints["annotation_expsegmin_1_residue"];
    vector<int>& segMaxCol = assembled.ann.ints["annotation_expsegmax_1_residue"];
    vector<int>& segUidCol = assembled.ann.ints["_expseg_uid"];
    segMinCol.resize(totalN);
    segMaxCol.resize(totalN);
    segUidCol.resize(totalN);
    for (size_t pos = 0; pos < totalN; ++pos) {
      const Chunk& c = chunks[pos];
      uidToFinalPos[(size_t)c.atomUid] = (int)pos;
      detail::writeSentinelSiteOverrides(assembled.site, pos, c.chainId, c.finalResName,
                                         c.resId + c.resIdShift, c.chainType, c.isPolymer,
                                         c.labelEntityId);
      segMinCol[pos] = c.segMin;
      segMaxCol[pos] = c.segMax;
      segUidCol[pos] = c.segUid;
      originalResId[pos] = EXPANDABLE_SEGMENT_RES_ID;
    }
  } else {
    assembled.site.n = totalN;
    assembled.site.noBFactorColumn = in.site.noBFactorColumn;
    assembled.site.extra = in.site.extra;

    vector<int> gatherIdx(totalN);
    {
      size_t pos = 0;
      for (const Chunk& c : chunks) {
        if (c.isSentinel) {
          uidToFinalPos[(size_t)c.atomUid] = (int)pos;
          gatherIdx[pos] = c.rootOrigAtomIdx;
          originalResId[pos] = EXPANDABLE_SEGMENT_RES_ID;
          ++pos;
        } else {
          const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
          for (size_t k = 0; k < pp.selected.size(); ++k) {
            const int orig = pp.selected[k];
            uidToFinalPos[(size_t)(pp.firstAtomUid + (int)k)] = (int)pos;
            gatherIdx[pos] = orig;
            originalResId[pos] = in.site.resId[(size_t)orig];
            ++pos;
          }
        }
      }
    }

    const bool skipIdsGather = anyExpandable && atomsAfterLastExp == totalN;
    auto isIdsCol = [&](const void* ptr) -> bool {
      return ptr == &assembled.ids.pnUnitId || ptr == &assembled.ids.chainIid ||
             ptr == &assembled.ids.pnUnitIid || ptr == &assembled.ids.moleculeId ||
             ptr == &assembled.ids.chainEntity || ptr == &assembled.ids.pnUnitEntity ||
             ptr == &assembled.ids.moleculeEntity || ptr == &assembled.ids.moleculeIid;
    };
    // Detect contiguous source spans in `gatherIdx` once so each column copies contiguous runs
    // directly (enabling memcpy for POD columns and avoiding default-init on strings).
    struct GatherSpan {
      int srcStart;
      int len;
    };
    vector<GatherSpan> gatherSpans;
    if (totalN > 0) {
      int runStart = gatherIdx[0];
      int runLen = 1;
      for (size_t pos = 1; pos < totalN; ++pos) {
        if (gatherIdx[pos] == runStart + runLen) {
          ++runLen;
        } else {
          gatherSpans.push_back({runStart, runLen});
          runStart = gatherIdx[pos];
          runLen = 1;
        }
      }
      gatherSpans.push_back({runStart, runLen});
    }
    atoms::forEachColumnPair(assembled, in, [&](auto& dst, const auto& src) {
      if (src.size() != inN) return;
      if (static_cast<const void*>(&dst) == &assembled.site.resId) return;
      if (skipIdsGather && isIdsCol(&dst)) return;
      dst.reserve(totalN);
      for (const GatherSpan& sp : gatherSpans) {
        dst.insert(dst.end(), src.begin() + sp.srcStart, src.begin() + sp.srcStart + sp.len);
      }
    });

    // Apply preserved resIds and sentinel site overrides in one pass over chunks.
    assembled.site.resId.resize(totalN);
    {
      size_t pos = 0;
      for (const Chunk& c : chunks) {
        if (c.isSentinel) {
          detail::writeSentinelSiteOverrides(assembled.site, pos, c.chainId, c.finalResName,
                                             c.resId + c.resIdShift, c.chainType, c.isPolymer,
                                             c.labelEntityId);
          ++pos;
        } else {
          const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
          if (c.customResIds.empty()) {
            const int sh = c.resIdShift;
            for (size_t k = 0; k < pp.baseResIds.size(); ++k) {
              assembled.site.resId[pos + k] = pp.baseResIds[k] + sh;
            }
          } else {
            for (size_t k = 0; k < c.customResIds.size(); ++k) {
              assembled.site.resId[pos + k] = c.customResIds[k];
            }
          }
          pos += pp.selected.size();
        }
      }
    }

    // Materialize annotations.
    const bool hasCondIndex = in.ann.ints.count("condition_index_1_residue") != 0;
    for (const auto& [key, v] : in.ann.ints) {
      if (v.size() != inN) {
        if (!anyExpandable) assembled.ann.ints[key];
        continue;
      }
      vector<int>& dst = assembled.ann.ints[key];
      dst.resize(totalN);
      const bool isMin = key == "annotation_expsegmin_1_residue";
      const bool isMax = key == "annotation_expsegmax_1_residue";
      const bool isUid = key == "_expseg_uid";
      const int defVal = (isMin || isMax || isUid) ? 0 : detail::sentinelIntDefault(key, hasCondIndex);
      size_t pos = 0;
      for (const Chunk& c : chunks) {
        if (c.isSentinel) {
          dst[pos++] = isMin ? c.segMin : (isMax ? c.segMax : (isUid ? c.segUid : defVal));
        } else {
          const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
          for (size_t k = 0; k < pp.selected.size(); ++k) {
            dst[pos++] = v[(size_t)pp.selected[k]];
          }
        }
      }
    }
    if (anyExpandable) {
      auto ensureExpInt = [&](const char* key, int kind) {
        if (in.ann.ints.count(key) && in.ann.ints.at(key).size() == inN) return;
        vector<int>& dst = assembled.ann.ints[key];
        dst.assign(totalN, -1);
        size_t pos = 0;
        for (const Chunk& c : chunks) {
          if (c.isSentinel) {
            dst[pos++] = kind == 0 ? c.segMin : (kind == 1 ? c.segMax : c.segUid);
          } else {
            pos += allPieces[(size_t)c.pieceIdx].selected.size();
          }
        }
      };
      ensureExpInt("annotation_expsegmin_1_residue", 0);
      ensureExpInt("annotation_expsegmax_1_residue", 1);
      ensureExpInt("_expseg_uid", 2);
    }
    for (const auto& [key, v] : in.ann.floats) {
      const double defVal = detail::sentinelFloatDefault(key);
      if (v.size() == inN) {
        vector<double>& dst = assembled.ann.floats[key];
        dst.resize(totalN);
        size_t pos = 0;
        for (const Chunk& c : chunks) {
          if (c.isSentinel) {
            dst[pos++] = defVal;
          } else {
            const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
            for (size_t k = 0; k < pp.selected.size(); ++k) {
              dst[pos++] = v[(size_t)pp.selected[k]];
            }
          }
        }
      } else if (v.size() == inN * 3) {
        vector<double>& dst = assembled.ann.floats[key];
        dst.resize(totalN * 3);
        size_t pos = 0;
        for (const Chunk& c : chunks) {
          if (c.isSentinel) {
            dst[pos * 3] = defVal;
            dst[pos * 3 + 1] = defVal;
            dst[pos * 3 + 2] = defVal;
            ++pos;
          } else {
            const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
            for (size_t k = 0; k < pp.selected.size(); ++k) {
              const size_t srcBase = (size_t)pp.selected[k] * 3;
              dst[pos * 3] = v[srcBase];
              dst[pos * 3 + 1] = v[srcBase + 1];
              dst[pos * 3 + 2] = v[srcBase + 2];
              ++pos;
            }
          }
        }
      } else if (!anyExpandable) {
        assembled.ann.floats[key];
      }
    }
    for (const auto& [key, v] : in.ann.strings) {
      if (v.size() != inN) {
        if (!anyExpandable) assembled.ann.strings[key];
        continue;
      }
      vector<string>& dst = assembled.ann.strings[key];
      dst.resize(totalN);
      const string defVal = detail::sentinelStringDefault(key);
      size_t pos = 0;
      for (const Chunk& c : chunks) {
        if (c.isSentinel) {
          dst[pos++] = defVal;
        } else {
          const PreservedPiece& pp = allPieces[(size_t)c.pieceIdx];
          for (size_t k = 0; k < pp.selected.size(); ++k) {
            dst[pos++] = v[(size_t)pp.selected[k]];
          }
        }
      }
    }
  }

  // Single O(E) bucketing pass over `in.bonds`, then emit in exact `bondEvents` order.
  vector<vector<cif::Bond>> pieceBonds(allPieces.size());
  size_t totalSurvivingBonds = 0;
  for (const cif::Bond& b : in.bonds) {
    if (b.u < 0 || (size_t)b.u >= inN || b.v < 0 || (size_t)b.v >= inN) continue;
    const int pu = atomPiece[(size_t)b.u];
    if (pu >= 0 && pu == atomPiece[(size_t)b.v]) {
      pieceBonds[(size_t)pu].push_back(
          cif::Bond{atomUidOfIn[(size_t)b.u], atomUidOfIn[(size_t)b.v], b.type});
      ++totalSurvivingBonds;
    }
  }
  assembled.bonds.reserve(totalSurvivingBonds + bondEvents.size());
  for (const BondEvent& ev : bondEvents) {
    if (ev.isPiece) {
      for (const cif::Bond& b : pieceBonds[(size_t)ev.pieceIdx]) {
        const int nu = uidToFinalPos[(size_t)b.u];
        const int nv = uidToFinalPos[(size_t)b.v];
        assembled.bonds.push_back(cif::Bond{std::min(nu, nv), std::max(nu, nv), b.type});
      }
    } else if (ev.alive) {
      const int nu = uidToFinalPos[(size_t)ev.uidU];
      const int nv = uidToFinalPos[(size_t)ev.uidV];
      assembled.bonds.push_back(cif::Bond{std::min(nu, nv), std::max(nu, nv), ev.type});
    }
  }

  // At most one `cif::computeIds` call, matching stock's exact state at the last expandable segment
  // (before final chain renumbering and while the last sentinel still carries its `min-max` resName).
  if (anyExpandable) {
    const int lastExpFinalPos = uidToFinalPos[(size_t)lastExpAtomUid];
    string savedLastResName;
    savedLastResName.swap(assembled.site.resName[(size_t)lastExpFinalPos]);
    assembled.site.resName[(size_t)lastExpFinalPos] = lastExpDefaultResName;

    const bool fullIdsPresent =
        assembled.ids.pnUnitId.size() == totalN &&
        assembled.ids.chainIid.size() == totalN &&
        assembled.ids.pnUnitIid.size() == totalN &&
        assembled.ids.moleculeId.size() == totalN &&
        assembled.ids.chainEntity.size() == totalN &&
        assembled.ids.pnUnitEntity.size() == totalN &&
        assembled.ids.moleculeEntity.size() == totalN &&
        assembled.ids.moleculeIid.size() == totalN;
    if (atomsAfterLastExp == totalN || !fullIdsPresent) {
      assembled.ids = cif::computeIds(assembled.site, assembled.bonds);
    } else {
      const size_t m = atomsAfterLastExp;
      cif::AtomSite subSite;
      subSite.n = m;
      subSite.chainId.assign(assembled.site.chainId.begin(), assembled.site.chainId.begin() + (ptrdiff_t)m);
      subSite.isPolymer.assign(assembled.site.isPolymer.begin(), assembled.site.isPolymer.begin() + (ptrdiff_t)m);
      subSite.resId.assign(assembled.site.resId.begin(), assembled.site.resId.begin() + (ptrdiff_t)m);
      subSite.resName.assign(assembled.site.resName.begin(), assembled.site.resName.begin() + (ptrdiff_t)m);
      subSite.atomName.assign(assembled.site.atomName.begin(), assembled.site.atomName.begin() + (ptrdiff_t)m);
      vector<cif::Bond> subBonds;
      subBonds.reserve(assembled.bonds.size());
      for (const cif::Bond& b : assembled.bonds) {
        if (b.u < (int)m && b.v < (int)m) subBonds.push_back(b);
      }
      cif::Ids subIds = cif::computeIds(subSite, subBonds);
      auto spliceIds = [m](auto& dst, auto& prefix) {
        if (dst.empty()) {
          dst = std::move(prefix);
        } else {
          for (size_t i = 0; i < m; ++i) dst[i] = std::move(prefix[i]);
        }
      };
      spliceIds(assembled.ids.pnUnitId, subIds.pnUnitId);
      spliceIds(assembled.ids.chainIid, subIds.chainIid);
      spliceIds(assembled.ids.pnUnitIid, subIds.pnUnitIid);
      spliceIds(assembled.ids.moleculeId, subIds.moleculeId);
      spliceIds(assembled.ids.chainEntity, subIds.chainEntity);
      spliceIds(assembled.ids.pnUnitEntity, subIds.pnUnitEntity);
      spliceIds(assembled.ids.moleculeEntity, subIds.moleculeEntity);
      spliceIds(assembled.ids.moleculeIid, subIds.moleculeIid);
    }

    assembled.site.resName[(size_t)lastExpFinalPos].swap(savedLastResName);
  }

  // Every chain's lowest residue number becomes 1 (single-pass min + conditional shift).
  if (totalN > 0) {
    std::unordered_map<std::string_view, int> chainMinRes;
    std::string_view prevCid;
    int* curMin = nullptr;
    for (size_t i = 0; i < totalN; ++i) {
      const std::string_view cid = assembled.site.chainId[i];
      if (!curMin || cid != prevCid) {
        prevCid = cid;
        auto [it, ins] = chainMinRes.try_emplace(cid, INT32_MAX);
        curMin = &it->second;
      }
      if (assembled.site.resId[i] < *curMin) *curMin = assembled.site.resId[i];
    }
    bool anyShift = false;
    for (const auto& [cid, mn] : chainMinRes) {
      if (mn != 1) { anyShift = true; break; }
    }
    if (anyShift) {
      prevCid = {};
      bool haveCur = false;
      int curOffset = 0;
      for (size_t i = 0; i < totalN; ++i) {
        const std::string_view cid = assembled.site.chainId[i];
        if (!haveCur || cid != prevCid) {
          prevCid = cid;
          haveCur = true;
          curOffset = 1 - chainMinRes[cid];
        }
        if (curOffset != 0) assembled.site.resId[i] += curOffset;
      }
    }
  }
  return {std::move(assembled), std::move(originalResId)};
}

}  // namespace contig
}  // namespace rfd4p
