// Explicit RNA structure templates for nucleo1. Each slot supplies one shared
// coordinate frame. Export C1' coordinates and a mask in token order so the
// backend can evaluate the masked distance features without host pair arrays.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cfenv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "ccd.h"
#include "entries.h"
#include "featurise.h"
#include "json.h"
#include "jsnum.h"
#include "templates.h"

namespace lf {

inline constexpr int MAX_RNA_TEMPLATE_SLOTS = 4;
struct RnaPositions {
  std::map<std::string, std::array<double, 3>> c1;            // "chain:residue" (RNA ATOM C1'/C1*, first model only)
  std::set<std::string> exact;                                // the residues whose C1' is a C1' and not a C1*
  std::vector<std::string> chainOrder;                        // RNA chains that yielded >= 1 C1'/C1*, in first-seen file order
};

struct RnaTemplateSpec { std::string text, label; Json options; };

// A job ID wins over an index, even for numeric IDs. A..Z are positional only without job IDs.
inline int rnaChainKey(const std::string& key, const std::vector<std::string>& chainIds) {
  bool named = false;
  for (size_t i = 0; i < chainIds.size(); ++i) {
    if (chainIds[i].empty()) continue;
    if (chainIds[i] == key) return (int)i;
    named = true;
  }
  auto parseIdx = [](const std::string& s) -> int {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) return -1;
    errno = 0;
    char* stop = nullptr;
    const long long v = std::strtoll(s.c_str(), &stop, 10);
    if (*stop || errno == ERANGE || v > INT_MAX) return INT_MAX;
    return (int)v;
  };
  if (int v = parseIdx(key); v >= 0) return v;
  if (key.rfind("chain_", 0) == 0) {
    if (int v = parseIdx(key.substr(6)); v >= 0) return v;
  }
  if (!named && key.size() == 1 && key[0] >= 'A' && key[0] <= 'Z') return key[0] - 'A';
  return -1;
}

inline bool isRnaTemplateResidueView(std::string_view rawResName) noexcept {
  const std::string_view r = cif_detail::trimView(rawResName);
  const size_t len = r.size();
  if (len == 0 || (len == 1 && (r[0] == '.' || r[0] == '?'))) return false;
  if (len < 2 || len > 3) return true;
  auto up = [](unsigned char c) noexcept -> uint32_t {
    return (c >= 'a' && c <= 'z') ? (uint32_t)(c - 32u) : (uint32_t)c;
  };
  const uint32_t code = ((uint32_t)len << 24) | (up((unsigned char)r[0]) << 16) |
                        (up((unsigned char)r[1]) << 8) | (len == 3 ? up((unsigned char)r[2]) : 0u);
  constexpr auto p2 = [](char a, char b) constexpr noexcept -> uint32_t {
    return (2u << 24) | ((uint32_t)(uint8_t)a << 16) | ((uint32_t)(uint8_t)b << 8);
  };
  constexpr auto p3 = [](char a, char b, char c) constexpr noexcept -> uint32_t {
    return (3u << 24) | ((uint32_t)(uint8_t)a << 16) | ((uint32_t)(uint8_t)b << 8) | (uint32_t)(uint8_t)c;
  };
  switch (code) {
    // 20 standard amino acids + non-canonical/unknown protein residues
    case p3('A','L','A'): case p3('A','R','G'): case p3('A','S','N'): case p3('A','S','P'):
    case p3('C','Y','S'): case p3('G','L','N'): case p3('G','L','U'): case p3('G','L','Y'):
    case p3('H','I','S'): case p3('I','L','E'): case p3('L','E','U'): case p3('L','Y','S'):
    case p3('M','E','T'): case p3('P','H','E'): case p3('P','R','O'): case p3('S','E','R'):
    case p3('T','H','R'): case p3('T','R','P'): case p3('T','Y','R'): case p3('V','A','L'):
    case p3('U','N','K'): case p3('M','S','E'): case p3('S','E','C'): case p3('P','Y','L'):
    // standard DNA residues
    case p2('D','A'): case p2('D','C'): case p2('D','G'): case p2('D','T'):
    case p2('D','N'): case p2('D','I'): case p2('D','U'):
      return false;
    default:
      return true;
  }
}

inline bool isRnaTemplateResidue(const std::string& rawResName) {
  return isRnaTemplateResidueView(rawResName);
}

inline RnaPositions rnaTemplatePositions(const std::string& text) {
  RnaPositions out;
  std::map<std::string, int> bestRank;
  auto record = [&](const std::string& chain, long long residue, bool isExactC1,
                    const std::array<double, 3>& pos, bool hasInsCode) {
    for (double v : pos)
      if (std::abs(v) > std::numeric_limits<float>::max()) throw std::runtime_error("RNA template coordinate outside float range");
    if (std::find(out.chainOrder.begin(), out.chainOrder.end(), chain) == out.chainOrder.end()) out.chainOrder.push_back(chain);
    const std::string key = chain + ":" + std::to_string(residue);
    const int rank = (hasInsCode ? 0 : 2) + (isExactC1 ? 1 : 0);
    auto it = bestRank.find(key);
    if (it == bestRank.end() || rank > it->second) {
      bestRank[key] = rank;
      out.c1[key] = pos;
      if (isExactC1) out.exact.insert(key);
      else out.exact.erase(key);
    }
  };
  auto parseStrictResSeqView = [](std::string_view s, long long& outVal) noexcept -> bool {
    if (s.empty()) return false;
    size_t i = (s[0] == '+' || s[0] == '-') ? 1u : 0u;
    if (i >= s.size()) return false;
    bool neg = (s[0] == '-');
    // Reject any non-digit character; accumulate with overflow guard against INT_MIN..INT_MAX.
    for (size_t j = i; j < s.size(); ++j)
      if ((unsigned char)(s[j] - '0') >= 10u) return false;
    while (i < s.size() && s[i] == '0') ++i;
    if (i == s.size()) { outVal = 0; return true; }
    if (s.size() - i > 10) return false;
    long long v = 0;
    for (size_t j = i; j < s.size(); ++j) v = v * 10 + (s[j] - '0');
    if (neg) v = -v;
    if (v < INT_MIN || v > INT_MAX) return false;
    outVal = v;
    return true;
  };
  struct C1Candidate {
    std::string chain;
    std::string altKey;
    std::string altLoc;
    long long residue;
    std::array<double, 3> pos;
    bool isExactC1;
    bool hasInsCode;
  };
  if (looksLikeCif(text)) {
    cif_detail::checkTemplateCif(text);
    const std::string_view block = cif_detail::firstAtomSiteBlock(text);
    const size_t n = block.size();
    size_t pos = 0;
    bool haveFirst = false;
    std::string firstModel;
    std::vector<std::string_view> row;
    row.reserve(32);
    std::vector<C1Candidate> c1List;
    std::vector<AltAtom> alts;
    while (pos <= n) {
      std::string_view raw = cif_detail::nextRawLine(block, pos);
      if (!raw.empty() && raw[0] == ';') { cif_detail::skipTextField(block, pos); continue; }
      std::vector<std::string_view> columns;
      if (!cif_detail::loopColumns(block, raw, pos, columns)) continue;
      if (columns.empty() || !cif_detail::ciStartsWith(columns[0], "_atom_site.")) continue;
      auto findCol = [&](std::string_view suffix) -> int {
        for (size_t k = 0; k < columns.size(); ++k) {
          std::string_view c = columns[k];
          size_t at = cif_detail::ciFind(c, "_atom_site.");
          if (at != std::string_view::npos && cif_detail::ciEq(c.substr(at + 11), suffix)) return (int)k;
        }
        return -1;
      };
      const int cModel = findCol("pdbx_PDB_model_num");
      const int cIns = findCol("pdbx_PDB_ins_code");
      const int cAlt = findCol("label_alt_id");
      const int cGroup = findCol("group_PDB");
      const int cAuthAtom = findCol("auth_atom_id");
      const int cLabelAtom = findCol("label_atom_id");
      const int cAuthComp = findCol("auth_comp_id");
      const int cLabelComp = findCol("label_comp_id");
      const int cAuthAsym = findCol("auth_asym_id");
      const int cLabelAsym = findCol("label_asym_id");
      const int cLabelSeq = findCol("label_seq_id");
      const int cAuthSeq = findCol("auth_seq_id");
      const int cX = findCol("Cartn_x");
      const int cY = findCol("Cartn_y");
      const int cZ = findCol("Cartn_z");
      const int cOcc = findCol("occupancy");
      const size_t ncols = columns.size();
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      const bool useAvx2 = templatesHasAvx2();
#else
      const bool useAvx2 = false;
#endif
      std::string_view rowBuf[64];
      std::vector<std::string> pending;
      size_t head = 0;

      auto emitRow = [&](auto&& getField) {
        auto pick = [&](int col, std::string_view fb) -> std::string_view {
          return col < 0 ? fb : getField(col);
        };
        auto pickPresent = [&](int col, std::string_view fb) -> std::string_view {
          if (col < 0) return fb;
          std::string_view v = getField(col);
          return v.empty() || v == "." || v == "?" ? fb : v;
        };
        std::string_view model = pick(cModel, "1");
        if (model == "." || model == "?") model = "1";
        if (!haveFirst) { firstModel.assign(model); haveFirst = true; }
        if (model != firstModel) return;
        // Validate numeric fields on every first-model row so malformed non-RNA rows preserve parseCifAtoms exceptions.
        const double x = cif_detail::parseCifOptionalDouble(pick(cX, "?"), "Cartn_x");
        const double y = cif_detail::parseCifOptionalDouble(pick(cY, "?"), "Cartn_y");
        const double z = cif_detail::parseCifOptionalDouble(pick(cZ, "?"), "Cartn_z");
        const double occRaw = cif_detail::parseCifOptionalDouble(pick(cOcc, "1"), "occupancy");
        if (!cif_detail::ciEq(pick(cGroup, "ATOM"), "ATOM")) return;
        const std::string_view comp = pickPresent(cAuthComp, pickPresent(cLabelComp, ""));
        if (!isRnaTemplateResidueView(comp)) return;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return;
        const std::string_view auth = pickPresent(cAuthSeq, pickPresent(cLabelSeq, ""));
        long long authSeq = 0;
        if (!parseStrictResSeqView(cif_detail::trimView(auth), authSeq)) return;
        std::string_view altLoc = cif_detail::trimView(pick(cAlt, ""));
        if (altLoc == "." || altLoc == "?") altLoc = {};
        const std::string_view name = pickPresent(cAuthAtom, pickPresent(cLabelAtom, ""));
        const bool isExactC1 = (name == "C1'");
        const bool isC1 = isExactC1 || (name == "C1*");
        if (altLoc.empty() && !isC1) return;
        std::string_view iCode = cif_detail::trimView(pick(cIns, ""));
        if (iCode == "." || iCode == "?") iCode = {};
        const std::string_view ch = pickPresent(cAuthAsym, pickPresent(cLabelAsym, "A"));
        std::string altKey;
        if (!altLoc.empty()) {
          const std::string_view lch = pickPresent(cLabelAsym, ch);
          const std::string_view label = pick(cLabelSeq, ".");
          if (label.empty() || label == "." || label == "?") {
            char numBuf[32];
            const int len = std::snprintf(numBuf, sizeof(numBuf), "%lld", authSeq);
            const std::string_view canon(numBuf, len > 0 ? (size_t)len : 0u);
            altKey.reserve(ch.size() + 2 + canon.size() + 1 + iCode.size());
            altKey.append(ch); altKey.push_back(':');
            altKey.push_back('A'); altKey.append(canon); altKey.push_back('\0'); altKey.append(iCode);
          } else {
            altKey.reserve(ch.size() + 2 + lch.size() + 1 + label.size());
            altKey.append(ch); altKey.push_back(':');
            altKey.push_back('L'); altKey.append(lch); altKey.push_back('\0'); altKey.append(label);
          }
          const double occ = (std::isnan(occRaw) || occRaw == 0.0) ? 0.0 : occRaw;
          alts.push_back({altKey, std::string(altLoc), occ});
        }
        if (isC1) {
          c1List.push_back({std::string(ch), std::move(altKey), std::string(altLoc), authSeq,
                            {x, y, z}, isExactC1, !iCode.empty()});
        }
      };

      while (pos <= n) {
        const size_t start = pos;
        std::string_view rawLine = cif_detail::nextRawLine(block, pos);
        bool stopAfterFlush = false;
        if (!rawLine.empty() && rawLine[0] == ';') {
          auto stripCr = [](std::string_view sv) -> std::string_view {
            return !sv.empty() && sv.back() == '\r' ? sv.substr(0, sv.size() - 1) : sv;
          };
          std::string textVal(stripCr(rawLine.substr(1)));
          std::string_view afterClose;
          size_t afterClosePos = pos;
          while (pos <= n) {
            const size_t closeStart = pos;
            std::string_view next = cif_detail::nextRawLine(block, pos);
            if (!next.empty() && next[0] == ';') {
              afterClose = cif_detail::trimView(next.substr(1));
              afterClosePos = closeStart + 1;
              break;
            }
            textVal.push_back('\n');
            std::string_view part = stripCr(next);
            textVal.append(part.data(), part.size());
          }
          pending.emplace_back(cif_detail::trimView(textVal));
          if (!afterClose.empty() && afterClose[0] != '#') {
            if (cif_detail::isLoopTerminator(afterClose)) {
              if (cif_detail::ciStartsWith(afterClose, "loop_") &&
                  (afterClose.size() == 5 || cif_detail::isAsciiWs((unsigned char)afterClose[5])))
                pos = afterClosePos;
              stopAfterFlush = true;
            } else {
              cif_detail::splitFields(afterClose, row);
              for (std::string_view f : row) pending.emplace_back(f);
            }
          }
        } else {
          std::string_view line = cif_detail::trimView(rawLine);
          if (line.empty() || line[0] == '#') continue;
          if (cif_detail::isLoopTerminator(line)) {
            if (cif_detail::ciStartsWith(line, "loop_") &&
                (line.size() == 5 || cif_detail::isAsciiWs((unsigned char)line[5])))
              pos = start;
            break;
          }
          size_t rc = 0;
          const std::string_view* fields = cif_detail::splitFieldsRow(line, rowBuf, 64, row, rc, useAvx2);
          if (pending.empty() && rc == ncols) {
            emitRow([&](int col) -> std::string_view { return fields[col]; });
            continue;
          }
          for (size_t k = 0; k < rc; ++k) pending.emplace_back(fields[k]);
        }
        while (pending.size() - head >= ncols) {
          const std::string* cur = pending.data() + head;
          head += ncols;
          emitRow([&](int col) -> std::string_view { return std::string_view(cur[col]); });
        }
        if (head == pending.size()) { pending.clear(); head = 0; }
        else if (head >= 256) { pending.erase(pending.begin(), pending.begin() + (std::ptrdiff_t)head); head = 0; }
        if (stopAfterFlush) break;
      }
    }
    const auto keep = alts.empty() ? std::map<std::string, std::string>{} : chosenAltLocs(alts);
    for (const auto& a : c1List) {
      if (!a.altLoc.empty()) {
        auto k = keep.find(a.altKey);
        if (k == keep.end() || k->second != a.altLoc) continue;
      }
      record(a.chain, a.residue, a.isExactC1, a.pos, a.hasInsCode);
    }
    return out;
  }
  // PDB ATOM records by fixed column (accept atoms before any MODEL or inside the first MODEL,
  // stop recording coordinates once the first ENDMDL or a second MODEL is reached)
  const bool roundNearest = (std::fegetround() == FE_TONEAREST);
  auto parsePdbNum = [&](const char* col, size_t colLen, std::string_view trimmed) {
    return roundNearest ? cif_detail::parsePdbFixedField(col, colLen)
                        : jsNumberOf(std::string(trimmed));
  };
  std::vector<C1Candidate> atoms;
  std::vector<AltAtom> alts;
  const char* cur = text.data();
  const char* const end = cur + text.size();
  bool seenModel = false;
  while (cur < end) {
    const void* nl = std::memchr(cur, '\n', (size_t)(end - cur));
    const char* lineEnd = nl ? (const char*)nl : end;
    size_t len = (size_t)(lineEnd - cur);
    if (len > 0 && cur[len - 1] == '\r') --len;
    const char* const p = cur;
    cur = nl ? lineEnd + 1 : end;

    if (len >= 5 && p[0] == 'M' && std::memcmp(p, "MODEL", 5) == 0 &&
        (len == 5 || std::isspace((unsigned char)p[5]))) {
      if (seenModel) break;
      seenModel = true;
      continue;
    }
    if (len >= 6 && p[0] == 'E' && std::memcmp(p, "ENDMDL", 6) == 0 &&
        (len == 6 || std::isspace((unsigned char)p[6]))) {
      break;
    }
    if (len < 54 || p[0] != 'A' || std::memcmp(p, "ATOM  ", 6) != 0) continue;

    const std::string_view altView = cif_detail::trimView(std::string_view(p + 16, 1));
    const std::string_view nameView = cif_detail::trimView(std::string_view(p + 12, 4));
    const bool isExactC1 = (nameView == "C1'");
    const bool isC1 = isExactC1 || (nameView == "C1*");
    if (altView.empty() && !isC1) continue;
    if (!isRnaTemplateResidueView(std::string_view(p + 17, 3))) continue;

    const std::string_view xs = cif_detail::trimView(std::string_view(p + 30, 8));
    const std::string_view ys = cif_detail::trimView(std::string_view(p + 38, 8));
    const std::string_view zs = cif_detail::trimView(std::string_view(p + 46, 8));
    if (xs.empty() || ys.empty() || zs.empty()) continue;
    const double x = parsePdbNum(p + 30, 8, xs);
    const double y = parsePdbNum(p + 38, 8, ys);
    const double z = parsePdbNum(p + 46, 8, zs);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    long long residue = 0;
    if (!parseStrictResSeqView(cif_detail::trimView(std::string_view(p + 22, 4)), residue)) continue;

    const std::string_view insCode = cif_detail::trimView(std::string_view(p + 26, 1));
    std::string altKey;
    if (!altView.empty()) {
      double occupancy = 1.0;
      if (len > 54) {
        const size_t occLen = std::min<size_t>(6, len - 54);
        const std::string_view occs = cif_detail::trimView(std::string_view(p + 54, occLen));
        if (!occs.empty()) occupancy = parsePdbNum(p + 54, occLen, occs);
      }
      if (!std::isfinite(occupancy)) occupancy = 1.0;
      char numBuf[32];
      const int nlen = std::snprintf(numBuf, sizeof(numBuf), "%lld", residue);
      const std::string_view resCanon(numBuf, nlen > 0 ? (size_t)nlen : 0u);
      altKey.reserve(2 + resCanon.size() + 1 + insCode.size());
      altKey.push_back(p[21]); altKey.push_back(':'); altKey.append(resCanon);
      altKey.push_back('\0'); altKey.append(insCode);
      alts.push_back({altKey, std::string(altView), occupancy});
    }
    if (isC1) {
      atoms.push_back({std::string(1, p[21]), std::move(altKey), std::string(altView), residue,
                       {x, y, z}, isExactC1, !insCode.empty()});
    }
  }
  const auto keep = alts.empty() ? std::map<std::string, std::string>{} : chosenAltLocs(alts);
  for (const auto& a : atoms) {
    if (!a.altLoc.empty()) {
      auto k = keep.find(a.altKey);
      if (k == keep.end() || k->second != a.altLoc) continue;
    }
    record(a.chain, a.residue, a.isExactC1, a.pos, a.hasInsCode);
  }
  return out;
}

// Validate all mappings before a search. The final token layout can include
// atomised residues, so map by polymer index and residue, not token offset.
struct RnaTemplateSlot {
  std::string label;
  std::vector<std::string> warnings;
  std::map<std::pair<int, int>, std::array<double, 3>> coords;
};

inline int rnaInteger(const Json& v, const std::string& what) {
  if (!v.isNumber() || !std::isfinite(v.n) || v.n != std::floor(v.n) || v.n < INT_MIN || v.n > INT_MAX)
    throw std::runtime_error("RNA template " + what + " must be an integer");
  return (int)v.n;
}

LF_PART_FN(7) RnaTemplateSlot mapRnaTemplate(const RnaTemplateSpec& spec, const std::vector<std::string>& sequences,
                                      const std::vector<std::string>& kinds, const std::vector<std::string>& ids)
#if LF_PART_HAS(7)
{
  if (sequences.size() != kinds.size())
    throw std::runtime_error("RNA template: sequences and kinds size mismatch");
  const Json& o = spec.options;
  const RnaPositions file = rnaTemplatePositions(spec.text);
  if (file.chainOrder.empty()) throw std::runtime_error("RNA template: no RNA chains with C1' atoms found in template");
  std::vector<int> rna;
  for (int i = 0; i < (int)kinds.size(); ++i) if (kinds[i] == "rna") rna.push_back(i);
  if (rna.empty()) throw std::runtime_error("RNA template: query has no RNA chains");
  auto check = [&](int i) {
    if (i < 0 || i >= (int)kinds.size() || kinds[i] != "rna")
      throw std::runtime_error("RNA template targets non-RNA chain or unknown chain " + std::to_string(i));
    return i;
  };
  std::map<int, std::string> chains;
  auto add = [&](int i, const std::string& id) {
    if (std::find(file.chainOrder.begin(), file.chainOrder.end(), id) == file.chainOrder.end())
      throw std::runtime_error("RNA template has no RNA chain " + id);
    if (!chains.emplace(check(i), id).second) throw std::runtime_error("RNA template maps a query chain twice");
  };
  const Json *chain = o.get("chain"), *query = o.get("queryChain"), *mapping = o.get("chainMap");
  if (mapping) {
    if (chain || query || !mapping->isObject() || mapping->o.empty())
      throw std::runtime_error("RNA template chainMap must be a nonempty object instead of chain/queryChain");
    for (const auto& [name, id] : mapping->o) {
      if (!id.isString()) throw std::runtime_error("RNA template chainMap values must be file chain IDs");
      const int i = rnaChainKey(name, ids);
      if (i < 0) throw std::runtime_error("RNA template chainMap: unknown query chain " + name);
      add(i, id.s);
    }
  } else if (chain || query) {
    if (chain && !chain->isString()) throw std::runtime_error("RNA template chain must be a file chain ID");
    add(query ? rnaInteger(*query, "queryChain") : rna.front(), chain ? chain->s : file.chainOrder.front());
  } else {
    // Match IDs first. Fall back to RNA-only file order only when no IDs match.
    for (int i : rna) {
      std::string id = i < (int)ids.size() && !ids[i].empty() ? ids[i] : i < 26 ? std::string(1, (char)('A' + i)) : "";
      if (!id.empty() && std::find(file.chainOrder.begin(), file.chainOrder.end(), id) != file.chainOrder.end()) add(i, id);
    }
    if (chains.empty())
      for (size_t k = 0; k < std::min(rna.size(), file.chainOrder.size()); ++k) add(rna[k], file.chainOrder[k]);
  }

  // Ranges, offsets and residue maps may be shared by all mapped chains
  // or keyed by query chain. Reject unknown/duplicate keys and mixed forms.
  auto perChain = [&](const std::string& key, bool nested = false) {
    std::map<int, const Json*> values;
    const Json* v = o.get(key);
    if (!v) return values;
    bool keyed = v->isObject() && !nested;
    if (nested) for (const auto& [name, sub] : v->o) keyed = keyed || sub.isObject();
    if (keyed) {
      if (v->o.empty()) throw std::runtime_error("RNA template " + key + " must not be an empty object");
      for (const auto& [name, sub] : v->o) {
        int i = rnaChainKey(name, ids);
        if (!chains.count(i) || !values.emplace(i, &sub).second)
          throw std::runtime_error("RNA template " + key + ": unknown or duplicate query chain " + name);
      }
    } else {
      for (const auto& [i, id] : chains) values.emplace(i, v);
    }
    return values;
  };
  auto ranges = perChain("ranges"), offsets = perChain("residueOffset"), maps = perChain("residueMap", true);
  RnaTemplateSlot slot;
  slot.label = spec.label;
  for (const auto& [i, id] : chains) {
    const int length = (int)sequences[i].size();
    const Json *range = ranges[i], *map = maps[i], *offset = offsets[i];
    if (map && offset) throw std::runtime_error("RNA template cannot combine residueMap and residueOffset for one chain");
    std::vector<bool> use(length + 1, !range);
    size_t clipped = 0, missing = 0;
    if (range) {
      if (!range->isArray()) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
      for (const auto& r : range->a) {
        if (!r.isArray() || r.a.size() != 2) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
        int lo = rnaInteger(r.a[0], "range start"), hi = rnaInteger(r.a[1], "range end");
        if (lo < 1 || hi < lo) throw std::runtime_error("RNA template ranges must be ordered and one-based");
        if (hi > length) ++clipped;
        if (lo <= length) std::fill(use.begin() + lo, use.begin() + std::min(hi, length) + 1, true);
      }
    }
    const long long delta = offset ? rnaInteger(*offset, "residueOffset") : 0;
    std::map<int, int> residues;
    if (map) {
      if (!map->isObject()) throw std::runtime_error("RNA template residueMap must map query to file residue numbers");
      for (const auto& [key, dest] : map->o) {
        double n = jsNumberOf(key);
        if (!std::isfinite(n) || n < 1 || n > length || n != std::floor(n) || key != std::to_string((int)n))
          throw std::runtime_error("RNA template residueMap: invalid query residue " + key);
        residues.emplace((int)n, rnaInteger(dest, "residueMap"));
      }
    }
    const size_t before = slot.coords.size();
    for (int j = 1; j <= length; ++j) {
      if (!use[j] || (map && !residues.count(j))) continue;
      const long long number = map ? residues.at(j) : j - delta;
      auto at = file.c1.find(id + ":" + std::to_string(number));
      if (at != file.c1.end()) slot.coords[{i, j}] = at->second;
      else if (map) ++missing;
    }
    if (slot.coords.size() == before) {
      if (map) throw std::runtime_error("RNA template residueMap matched 0 tokens");
      if (mapping || chain || query)
        throw std::runtime_error("RNA template mapped 0 tokens for chain " + id + "; check numbering and ranges");
    }
    const std::string who = "query chain " + std::to_string(i) + " (file chain " + id + "): ";
    if (clipped) slot.warnings.push_back(who + "clipped " + std::to_string(clipped) + (clipped == 1 ? " range" : " ranges") +
                                         " at query length " + std::to_string(length));
    if (missing) slot.warnings.push_back(who + "skipped " + std::to_string(missing) +
                                         (missing == 1 ? " residueMap entry" : " residueMap entries") + " without a matching C1' atom");
  }
  if (slot.coords.empty()) throw std::runtime_error("RNA template structure mapped 0 tokens; check chain, residue numbering and ranges");
  return slot;
}
#else
;
#endif

// --template= under nucleo1: <file>[:<chain>][@<query chain>][#<lo>-<hi>[+<lo>-<hi>]], comma-separated slots
inline std::vector<RnaTemplateSpec> rnaTemplateSpecs(const std::string& arg) {
  auto text = [](const std::string& s) { Json v; v.kind = Json::String; v.s = s; return v; };
  auto number = [](double n) { Json v; v.kind = Json::Number; v.n = n; return v; };
  std::vector<RnaTemplateSpec> out;
  if (!arg.empty() && arg.back() == ',') throw std::runtime_error("empty RNA template slot");
  std::istringstream slots(arg);
  for (std::string slot; std::getline(slots, slot, ',');) {
    if (slot.empty()) throw std::runtime_error("empty RNA template slot");
    if (out.size() == MAX_RNA_TEMPLATE_SLOTS) throw std::runtime_error("Nucleo supports at most 4 RNA template slots");
    RnaTemplateSpec spec;
    spec.label = slot;
    spec.options.kind = Json::Object;
    if (size_t hash = slot.rfind('#'); hash != std::string::npos && slot.find_first_of("/\\", hash) == std::string::npos) {
      if (hash + 1 == slot.size() || slot.back() == '+') throw std::runtime_error("empty RNA template range");
      Json ranges; ranges.kind = Json::Array;
      std::istringstream list(slot.substr(hash + 1));
      for (std::string r; std::getline(list, r, '+');) {
        errno = 0;
        char* stop = nullptr;
        const long long lo = std::strtoll(r.c_str(), &stop, 10);
        const long long hi = *stop == '-' ? std::strtoll(stop + 1, &stop, 10) : lo;
        if (r.empty() || *stop || errno == ERANGE || lo < 1 || hi < lo || hi > INT_MAX)
          throw std::runtime_error("--template=" + slot + ": a range is <first>-<last>, residues from 1");
        Json one; one.kind = Json::Array; one.a = {number((double)lo), number((double)hi)};
        ranges.a.push_back(one);
      }
      spec.options.o.push_back({"ranges", ranges});
      slot = slot.substr(0, hash);
    }
    if (size_t at = slot.rfind('@'); at != std::string::npos && slot.find_first_of("/\\", at) == std::string::npos) {
      errno = 0;
      char* stop = nullptr;
      const long long query = std::strtoll(slot.c_str() + at + 1, &stop, 10);
      if (at + 1 == slot.size() || *stop || errno == ERANGE || query < 0 || query > INT_MAX)
        throw std::runtime_error("--template=" + slot + ": @<query chain> counts the polymer chains from 0");
      spec.options.o.push_back({"queryChain", number((double)query)});
      slot = slot.substr(0, at);
    }
    if (size_t colon = slot.rfind(':');
        colon != std::string::npos && slot.find_first_of("/\\", colon) == std::string::npos &&
        !(colon == 1 && std::isalpha((unsigned char)slot[0]))) {
      spec.options.o.push_back({"chain", text(slot.substr(colon + 1))});
      slot = slot.substr(0, colon);
    }
    if (slot.empty()) throw std::runtime_error("empty RNA template path");
    spec.text = readFile(slot);
    out.push_back(std::move(spec));
  }
  return out;
}

inline std::vector<RnaTemplateSpec> rnaTemplatesFromJob(const Json& job, const std::string& family, const std::string& jobDir) {
  std::vector<RnaTemplateSpec> out;
  const Json* block = job.get("nucleo");
  if (!block) return out;
  if (family != "nucleo1") throw std::runtime_error("the job's nucleo block requires --model=nucleo1");
  if (!block->isObject()) throw std::runtime_error("nucleo must be an object");
  for (const auto& [key, value] : block->o)
    if (key != "templates") throw std::runtime_error("unsupported nucleo field: " + key);
  static const std::set<std::string> known = {"path", "text", "chain", "queryChain", "chainMap", "residueOffset", "residueMap", "ranges"};
  if (const Json* templates = block->get("templates"); templates) {
    if (!templates->isArray()) throw std::runtime_error("nucleo.templates must be a list");
    if (templates->a.size() > MAX_RNA_TEMPLATE_SLOTS) throw std::runtime_error("Nucleo supports at most 4 RNA template slots");
    for (size_t k = 0; k < templates->a.size(); ++k) {
      const Json& one = templates->a[k];
      const Json* path = one.get("path"), *text = one.get("text");
      if (!one.isObject() || (path != nullptr) == (text != nullptr) || !(path ? path : text)->isString())
        throw std::runtime_error("nucleo.templates[" + std::to_string(k) + "]: a template names its structure by \"path\" or carries it as \"text\"");
      for (const auto& [key, value] : one.o)
        if (!known.count(key)) throw std::runtime_error("RNA template: unsupported field " + key);
      if ((path ? path : text)->s.empty()) throw std::runtime_error("RNA template path or text is empty");
      std::string resolvedPath;
      if (path) {
        const std::filesystem::path p(path->s);
        resolvedPath = (!jobDir.empty() && p.is_relative()) ? (std::filesystem::path(jobDir) / p).string() : path->s;
      }
      out.push_back({path ? readFile(resolvedPath) : text->s, path ? path->s : "the job's template " + std::to_string(k), one});
    }
  }
  return out;
}

inline void nucleoTemplates(Entries& E, std::vector<std::string>& said, const Batch& b, const std::vector<RnaTemplateSlot>& slots) {
  if (slots.empty()) return;
  if (b.tokens < 0)
    throw std::runtime_error("RNA template: negative batch token count");
  const size_t T = (size_t)b.tokens;
  if (b.asymId.size() < T || b.residueIndex.size() < T)
    throw std::runtime_error("RNA template: batch asymId/residueIndex shorter than token count");
  E.m("batch.rnaTemplates", (double)slots.size());
  for (size_t k = 0; k < slots.size(); ++k) {
    const auto& slot = slots[k];
    for (const auto& w : slot.warnings) said.push_back("warning: RNA template " + std::to_string(k) + ", " + w);
    int covered = 0;
    std::vector<float> coords(T * 3, 0.f), mask(T, 0.f);
    for (int t = 0; t < b.tokens; ++t) {
      const int64_t chainIdx = (int64_t)b.asymId[(size_t)t] - 1;
      if (chainIdx < 0 || chainIdx > INT_MAX) continue;
      auto at = slot.coords.find({(int)chainIdx, b.residueIndex[(size_t)t]});
      if (at == slot.coords.end()) continue;
      for (int d = 0; d < 3; ++d) {
        const double v = at->second[d];
        if (!std::isfinite(v) || std::fabs(v) > (double)std::numeric_limits<float>::max())
          throw std::runtime_error("RNA template coordinate is non-finite or out of float range");
        coords[(size_t)t * 3 + d] = (float)v;
      }
      mask[(size_t)t] = 1.f;
      ++covered;
    }
    if (!covered) throw std::runtime_error("RNA template has no mapped tokens after featurisation");
    const std::string p = "batch.rnaTemplate." + std::to_string(k);
    E.t(p + ".coords", std::move(coords));
    E.t(p + ".mask", std::move(mask));
    said.push_back("rna template " + std::to_string(k) + ": " + slot.label + ", " + std::to_string(covered) + " tokens");
  }
}

}  // namespace lf
