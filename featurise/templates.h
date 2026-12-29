// Templates, as the page builds them: web/template-source.js buildTemplate (a PDB or mmCIF chain, aligned to the
// query by a BLOSUM62 local alignment, or mapped by the job's own indices), shared/af3/featurise/
// template-input.js (the dense-24 and atom37 slots, merging), template-features.js (AF3's template geometry -
// pseudo-beta distogram, backbone frames, unit vectors - chai's distogram, rf3's CA histogram, boltz2's 109
// columns) and template-fused-features.js (protenix's 108, and the sparse rows every fused embedder reads).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <limits>
#include <sys/stat.h>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "simd_detect.h"
#if !LF_SIMD_X86_AVX2_CAPABLE
#undef LF_TEMPLATES_X86_AVX2
#define LF_TEMPLATES_X86_AVX2 0
#elif !defined(LF_TEMPLATES_X86_AVX2)
#define LF_TEMPLATES_X86_AVX2 1
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if LF_TEMPLATES_X86_AVX2 && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && !defined(LF_TEMPLATES_X86_AVX512)
#define LF_TEMPLATES_X86_AVX512 1
#elif !LF_TEMPLATES_X86_AVX2 || defined(__CUDACC__)
#undef LF_TEMPLATES_X86_AVX512
#define LF_TEMPLATES_X86_AVX512 0
#endif
#ifndef LF_TEMPLATES_ARM_NEON
#  if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
      (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
      (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#    define LF_TEMPLATES_ARM_NEON 1
#  else
#    define LF_TEMPLATES_ARM_NEON 0
#  endif
#endif
#if LF_TEMPLATES_ARM_NEON
#include <arm_neon.h>
#endif

#include "ccd.h"
#include "featurise.h"
#include "jsmath.h"
#include "jsnum.h"
#include "tables.h"

namespace lf {

#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
inline bool templatesHasAvx2() noexcept { return detail::hasAvx2(); }
#endif

constexpr int GAP_AATYPE = 21, NUM_DENSE = 24;

inline const std::vector<std::string>& atom37Names() {
  static const std::vector<std::string> a = {"N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
    "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH", "CZ",
    "CZ2", "CZ3", "NZ", "OXT"};
  return a;
}
inline constexpr uint32_t packRes3(char a, char b, char c) {
  return ((uint32_t)(unsigned char)a << 16) | ((uint32_t)(unsigned char)b << 8) | (uint32_t)(unsigned char)c;
}
inline char oneLetterView(std::string_view three) {
  if (three.size() != 3) return 0;
  switch (packRes3(three[0], three[1], three[2])) {
    case packRes3('A','L','A'): return 'A'; case packRes3('A','R','G'): return 'R';
    case packRes3('A','S','N'): return 'N'; case packRes3('A','S','P'): return 'D';
    case packRes3('C','Y','S'): return 'C'; case packRes3('G','L','N'): return 'Q';
    case packRes3('G','L','U'): return 'E'; case packRes3('G','L','Y'): return 'G';
    case packRes3('H','I','S'): return 'H'; case packRes3('I','L','E'): return 'I';
    case packRes3('L','E','U'): return 'L'; case packRes3('L','Y','S'): return 'K';
    case packRes3('M','E','T'): return 'M'; case packRes3('P','H','E'): return 'F';
    case packRes3('P','R','O'): return 'P'; case packRes3('S','E','R'): return 'S';
    case packRes3('T','H','R'): return 'T'; case packRes3('T','R','P'): return 'W';
    case packRes3('T','Y','R'): return 'Y'; case packRes3('V','A','L'): return 'V';
    default: return 0;
  }
}
inline int stdAaCode20(std::string_view three) noexcept {
  if (three.size() != 3) return -1;
  switch (packRes3(three[0], three[1], three[2])) {
    case packRes3('A','L','A'): return 0;  case packRes3('A','R','G'): return 1;
    case packRes3('A','S','N'): return 2;  case packRes3('A','S','P'): return 3;
    case packRes3('C','Y','S'): return 4;  case packRes3('G','L','N'): return 5;
    case packRes3('G','L','U'): return 6;  case packRes3('G','L','Y'): return 7;
    case packRes3('H','I','S'): return 8;  case packRes3('I','L','E'): return 9;
    case packRes3('L','E','U'): return 10; case packRes3('L','Y','S'): return 11;
    case packRes3('M','E','T'): return 12; case packRes3('P','H','E'): return 13;
    case packRes3('P','R','O'): return 14; case packRes3('S','E','R'): return 15;
    case packRes3('T','H','R'): return 16; case packRes3('T','R','P'): return 17;
    case packRes3('T','Y','R'): return 18; case packRes3('V','A','L'): return 19;
    default: return -1;
  }
}
inline char oneLetter(const std::string& three) {
  return oneLetterView(three);
}

// ---------------------------------------------------------------- the structure's residues
struct TemplateResidue {
  std::string number;
  std::string resName;                  // the raw name (template-input.js: a model's template policy reads it)
  bool hasLabel = false; int labelSeq = 0;
  char code = 'X';
  std::vector<std::pair<std::string, std::array<double, 3>>> atoms;   // a Map: the first atom of a name kept
  double confidence = 0;
  int atomCount = 0;
  const std::array<double, 3>* atom(std::string_view name) const {
    for (const auto& [n, p] : atoms) if (n == name) return &p;
    return nullptr;
  }
};
struct TemplateStructure {
  bool hasChain = false; std::string chain; std::vector<TemplateResidue> residues; std::string sequence;
  int counted = 0;                      // an mmCIF that lists no sequence: how many residues its chain has (else 0)
  bool hasFullSequence = false;         // policy.boltzOffsets: the chain's full sequence (SEQRES, _entity_poly_seq)
  std::vector<std::string> fullSequence;
};

// a template's policy (template-input.js, dialect.js templatePolicyFor): how a modified residue reads - 0 its parent
// (AF3), 1 an UNK holding its N ("unk_n"), 2 the hit dropped ("drop_hit"), 3 an UNK holding N/CA/C/CB ("unk_restype")
// - and each residue's first altloc where altlocFirst
// - and boltzOffsets: Boltz-2's own alignment of the template to its query (boltzTemplateMap)
struct TemplatePolicy { int modified = 0; bool altlocFirst = false; bool arginines = true; bool seqres = false; bool boltzOffsets = false; };
inline bool isStandardAmino(const std::string& name) {
  return oneLetterView(name) != 0;
}
inline bool keepsHetero(const std::string& name) { return name == "MSE" || modifiedParents().count(name) > 0; }
inline char residueCode(const std::string& name) {
  char one = oneLetterView(name);
  if (one) return one;
  if (name == "MSE") return 'M';
  auto it = modifiedParents().find(name);
  if (it != modifiedParents().end()) { char p = oneLetterView(it->second); if (p) return p; }
  return 'X';
}
// AF3's fix_mse_residues and fix_arginines (template-input.js finishResidue)
inline void finishResidue(TemplateResidue& r, bool arginines = true) {
  if (r.resName == "MSE" && r.atom("SE") && !r.atom("SD")) {
    std::array<double, 3> se = *r.atom("SE");
    r.atoms.erase(std::find_if(r.atoms.begin(), r.atoms.end(), [](auto& e) { return e.first == "SE"; }));
    r.atoms.push_back({"SD", se});
  }
  if (arginines && r.resName == "ARG") {   // (not AlphaFold 2's layout: template-input.js)
    auto find = [&](const char* n) { return std::find_if(r.atoms.begin(), r.atoms.end(), [&](auto& e) { return e.first == n; }); };
    auto cd = find("CD"), nh1 = find("NH1"), nh2 = find("NH2");
    if (cd != r.atoms.end() && nh1 != r.atoms.end() && nh2 != r.atoms.end()) {
      auto d = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]); };
      if (d(nh1->second, cd->second) > d(nh2->second, cd->second)) std::swap(nh1->second, nh2->second);
    }
  }
}

// chosenAltLocs: each residue's alternate location of highest mean occupancy (ties to the first in name order), or
// its first (boltz's, atomworks')
struct AltAtom { std::string key, altLoc; double occupancy; };
inline std::map<std::string, std::string> chosenAltLocs(const std::vector<AltAtom>& atoms, bool first = false) {
  if (atoms.empty()) return {};
  if (first) {
    std::map<std::string, std::string> chosen;
    for (const auto& a : atoms) if (!a.altLoc.empty()) chosen.emplace(a.key, a.altLoc);
    return chosen;
  }
  std::unordered_map<std::string, std::vector<std::pair<std::string, std::array<double, 2>>>> totals;
  for (const auto& a : atoms) {
    if (a.altLoc.empty()) continue;
    auto& per = totals[a.key];
    auto p = std::find_if(per.begin(), per.end(), [&](const auto& e) { return e.first == a.altLoc; });
    if (p == per.end()) per.push_back({a.altLoc, {a.occupancy, 1}});
    else { p->second[0] = p->second[0] + a.occupancy; p->second[1] += 1; }
  }
  std::map<std::string, std::string> chosen;
  for (auto& [key, per] : totals) {
    std::stable_sort(per.begin(), per.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::string best;
    double bestOccupancy = -INFINITY;
    for (const auto& [alt, sc] : per) if (sc[0] / sc[1] > bestOccupancy) { best = alt; bestOccupancy = sc[0] / sc[1]; }
    chosen[key] = std::move(best);
  }
  return chosen;
}

namespace cif_detail {
inline bool isAsciiWs(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
inline unsigned char toLowerAscii(unsigned char c) { return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c; }
inline unsigned char toUpperAscii(unsigned char c) { return (c >= 'a' && c <= 'z') ? (unsigned char)(c - 32) : c; }
inline size_t ciFind(std::string_view hay, std::string_view needle) {
  if (needle.empty()) return 0;
  if (hay.size() < needle.size()) return std::string_view::npos;
  const unsigned char first = toLowerAscii((unsigned char)needle[0]);
  for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
    if (toLowerAscii((unsigned char)hay[i]) == first && ciStartsWith(hay.substr(i), needle)) return i;
  }
  return std::string_view::npos;
}
inline bool ciContains(std::string_view hay, std::string_view needle) {
  return ciFind(hay, needle) != std::string_view::npos;
}
// The data_ block containing the first _atom_site loop (or all of text when there is no data_ header).
inline std::string_view firstAtomSiteBlock(std::string_view text) {
  const size_t n = text.size();
  size_t pos = 0;
  size_t blockStart = 0;
  bool foundAtomSite = false;
  const char* const d = text.data();
  while (pos <= n) {
    const size_t lineStart = pos;
    if (foundAtomSite && pos < n) {
      // Once inside the first _atom_site block, only ';' multiline fields or 'data_' lines matter.
      const char c0 = d[pos];
      if ((unsigned char)c0 > 32 && c0 != ';' && c0 != 'd' && c0 != 'D') {
        const void* nl = std::memchr(d + pos, '\n', n - pos);
        pos = nl ? (size_t)((const char*)nl - d) + 1 : n + 1;
        continue;
      }
    }
    std::string_view raw = nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') { skipTextField(text, pos); continue; }
    std::string_view line = trimView(raw);
    if (ciStartsWith(line, "data_")) {
      if (foundAtomSite) return text.substr(blockStart, lineStart - blockStart);
      blockStart = lineStart;
      continue;
    }
    std::vector<std::string_view> columns;
    if (!foundAtomSite && loopColumns(text, raw, pos, columns) && !columns.empty())
      foundAtomSite = ciStartsWith(columns.front(), "_atom_site.");
  }
  return foundAtomSite ? text.substr(blockStart) : text;
}
// True iff block contains an actual _entity_poly_seq.* or _pdbx_poly_seq_scheme.* CIF tag line
// (ignoring comments, quoted values, and column-1 ';' semicolon text fields).
inline bool hasPolySeqTag(std::string_view block) {
  const size_t n = block.size();
  const char* const d = block.data();
  size_t pos = 0;
  while (pos <= n) {
    if (pos < n) {
      const char c0 = d[pos];
      if ((unsigned char)c0 > 32 && c0 != ';' && c0 != '_' && c0 != 'l' && c0 != 'L') {
        const void* nl = std::memchr(d + pos, '\n', n - pos);
        pos = nl ? (size_t)((const char*)nl - d) + 1 : n + 1;
        continue;
      }
    }
    std::string_view raw = nextRawLine(block, pos);
    if (!raw.empty() && raw[0] == ';') { skipTextField(block, pos); continue; }
    std::string_view line = trimView(raw);
    if (ciStartsWith(line, "loop_") && line.size() > 5 && isAsciiWs((unsigned char)line[5]))   // `loop_ _entity_poly_seq.num` (#172)
      line = trimView(line.substr(5));
    if (ciStartsWith(line, "_entity_poly_seq.") ||
        ciStartsWith(line, "_pdbx_poly_seq_scheme."))
      return true;
  }
  return false;
}
inline bool isLoopTerminator(std::string_view line) {
  if (line.empty()) return true;
  const char c = line[0];
  if (c == '#' || c == '_') return true;
  if (c == 'l' || c == 'L') return ciStartsWith(line, "loop_");
  if (c == 'd' || c == 'D') return ciStartsWith(line, "data_");
  if (c == 's' || c == 'S') return ciStartsWith(line, "stop_") || ciStartsWith(line, "save_");
  if (c == 'g' || c == 'G') return ciStartsWith(line, "global_");
  return false;
}
// Tokenize one mmCIF row: a quoted value ends at the matching quote followed by whitespace or EOL
// so quoted names with embedded primes (e.g. 'C1'') stay intact; unquoted tokens keep their primes.
inline constexpr uint8_t kWsQuote[256] = {
  0,0,0,0,0,0,0,0, 0,1,1,1,1,1,0,0,
  0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
  1,0,2,3,0,0,0,2, 0,0,0,0,0,0,0,0,
};
inline void splitFields(std::string_view line, std::vector<std::string_view>& out) {
  out.clear();
  const char* const p = line.data();
  size_t i = 0;
  const size_t n = line.size();
  while (i < n) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls == 1) { ++i; continue; }
    if (cls == 3) break;
    if (cls == 2) {
      const char q = p[i];
      size_t close = line.find(q, i + 1);
      while (close != std::string_view::npos && close + 1 < n && kWsQuote[(unsigned char)p[close + 1]] != 1)
        close = line.find(q, close + 1);
      if (close != std::string_view::npos) {
        out.emplace_back(p + i + 1, close - i - 1);
        i = close + 1;
        continue;
      }
    }
    size_t j = i + 1;
    while (j < n && kWsQuote[(unsigned char)p[j]] != 1) ++j;
    out.emplace_back(p + i, j - i);
    i = j;
  }
}
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
// Fast quote-free mmCIF row tokenizer using 32-byte AVX2 whitespace/quote bitmasks into a stack array.
// Returns false if any quote (' or ") or '#' appears or token count exceeds maxDst (caller falls back to splitFields).
__attribute__((target("avx2")))
inline bool splitFieldsFastAvx2(std::string_view line, std::string_view* dst, size_t maxDst, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  bool inTok = false;
  size_t tokStart = 0;
  const __m256i vSpace = _mm256_set1_epi8(' ');
  const __m256i vLo = _mm256_set1_epi8(8);
  const __m256i vHi = _mm256_set1_epi8(14);
  const __m256i vSq = _mm256_set1_epi8('\'');
  const __m256i vDq = _mm256_set1_epi8('"');
  const __m256i vHash = _mm256_set1_epi8('#');
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i q = _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v, vSq), _mm256_cmpeq_epi8(v, vDq)),
                                      _mm256_cmpeq_epi8(v, vHash));
    if (!_mm256_testz_si256(q, q)) return false;
    const __m256i isCtrlWs = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isWs = _mm256_or_si256(_mm256_cmpeq_epi8(v, vSpace), isCtrlWs);
    const uint32_t wsMask = (uint32_t)_mm256_movemask_epi8(isWs);
    const uint32_t nonWs = ~wsMask;
    const uint32_t prevNonWs = (nonWs << 1) | (inTok ? 1u : 0u);
    uint32_t starts = nonWs & ~prevNonWs;
    uint32_t ends = wsMask & prevNonWs;
    if (inTok) {
      if (ends) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(ends);
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + tokStart, (i + (size_t)eBit) - tokStart);
        ends &= ends - 1u;
        inTok = false;
      } else {
        continue;
      }
    }
    while (starts) {
      const uint32_t sBit = (uint32_t)__builtin_ctz(starts);
      starts &= starts - 1u;
      if (ends) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(ends);
        ends &= ends - 1u;
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        tokStart = i + (size_t)sBit;
        inTok = true;
        break;
      }
    }
  }
  for (; i < n; ++i) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls >= 2) return false;
    if (cls == 1) {
      if (inTok) {
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + tokStart, i - tokStart);
        inTok = false;
      }
    } else if (!inTok) {
      tokStart = i;
      inTok = true;
    }
  }
  if (inTok) {
    if (count >= maxDst) return false;
    dst[count++] = std::string_view(p + tokStart, n - tokStart);
  }
  outCount = count;
  return true;
}
#endif
inline bool splitFieldsFastScalar(std::string_view line, std::string_view* dst, size_t maxDst, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  while (i < n) {
    uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls == 1) { ++i; continue; }
    if (cls >= 2) return false;
    const size_t s = i++;
    while (i < n) {
      cls = kWsQuote[(unsigned char)p[i]];
      if (cls != 0) break;
      ++i;
    }
    if (cls >= 2) return false;
    if (count >= maxDst) return false;
    dst[count++] = std::string_view(p + s, i - s);
  }
  outCount = count;
  return true;
}
inline uint32_t popcnt32(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_popcount(x);
#else
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline bool splitFieldsFastAvx512(std::string_view line, std::string_view* dst, size_t maxDst, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  bool inTok = false;
  size_t tokStart = 0;
  const __m512i vSpace = _mm512_set1_epi8(' ');
  const __m512i v9 = _mm512_set1_epi8(9);
  const __m512i v4 = _mm512_set1_epi8(4);
  const __m512i vSq = _mm512_set1_epi8('\'');
  const __m512i vDq = _mm512_set1_epi8('"');
  const __m512i vHash = _mm512_set1_epi8('#');
  for (; i + 64 <= n; i += 64) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __mmask64 qMask = _mm512_cmpeq_epi8_mask(v, vSq) |
                            _mm512_cmpeq_epi8_mask(v, vDq) |
                            _mm512_cmpeq_epi8_mask(v, vHash);
    if (qMask != 0) return false;
    const uint64_t wsMask = (uint64_t)(_mm512_cmpeq_epi8_mask(v, vSpace) |
                                       _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v9), v4));
    const uint64_t nonWs = ~wsMask;
    const uint64_t prevNonWs = (nonWs << 1) | (inTok ? 1ULL : 0ULL);
    uint64_t starts = nonWs & ~prevNonWs;
    uint64_t ends = wsMask & prevNonWs;
    if (inTok) {
      if (ends) {
        const uint32_t eBit = (uint32_t)__builtin_ctzll(ends);
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + tokStart, (i + (size_t)eBit) - tokStart);
        ends &= ends - 1ULL;
        inTok = false;
      } else {
        continue;
      }
    }
    while (starts) {
      const uint32_t sBit = (uint32_t)__builtin_ctzll(starts);
      starts &= starts - 1ULL;
      if (ends) {
        const uint32_t eBit = (uint32_t)__builtin_ctzll(ends);
        ends &= ends - 1ULL;
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        tokStart = i + (size_t)sBit;
        inTok = true;
        break;
      }
    }
  }
  for (; i < n; ++i) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls >= 2) return false;
    if (cls == 1) {
      if (inTok) {
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + tokStart, i - tokStart);
        inTok = false;
      }
    } else if (!inTok) {
      tokStart = i;
      inTok = true;
    }
  }
  if (inTok) {
    if (count >= maxDst) return false;
    dst[count++] = std::string_view(p + tokStart, n - tokStart);
  }
  outCount = count;
  return true;
}

__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline bool extractAtomRowKeysAvx512(std::string_view line, int colA, int colB,
                                     std::string_view& outA, std::string_view& outB, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  bool inTok = false;
  bool capA = false, capB = false;
  size_t startA = 0, startB = 0;
  outA = {};
  outB = {};
  const __m512i vSpace = _mm512_set1_epi8(' ');
  const __m512i v9 = _mm512_set1_epi8(9);
  const __m512i v4 = _mm512_set1_epi8(4);
  const __m512i vSq = _mm512_set1_epi8('\'');
  const __m512i vDq = _mm512_set1_epi8('"');
  const __m512i vHash = _mm512_set1_epi8('#');
  for (; i + 64 <= n; i += 64) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __mmask64 qMask = _mm512_cmpeq_epi8_mask(v, vSq) |
                            _mm512_cmpeq_epi8_mask(v, vDq) |
                            _mm512_cmpeq_epi8_mask(v, vHash);
    if (qMask != 0) return false;
    const uint64_t wsMask = (uint64_t)(_mm512_cmpeq_epi8_mask(v, vSpace) |
                                       _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v9), v4));
    const uint64_t nonWs = ~wsMask;
    const uint64_t prevNonWs = (nonWs << 1) | (inTok ? 1ULL : 0ULL);
    const uint64_t starts = nonWs & ~prevNonWs;
    const uint64_t ends = wsMask & prevNonWs;
    if ((capA || capB) && ends) {
      const size_t ePos = i + (size_t)__builtin_ctzll(ends);
      if (capA) { outA = std::string_view(p + startA, ePos - startA); capA = false; }
      if (capB) { outB = std::string_view(p + startB, ePos - startB); capB = false; }
    }
    const size_t base = count;
    const uint32_t nStarts = (uint32_t)__builtin_popcountll(starts);
    count += (size_t)nStarts;
    if (colA >= 0 && (size_t)colA >= base && (size_t)colA < count) {
      uint64_t m = starts;
      for (uint32_t k = (uint32_t)((size_t)colA - base); k > 0; --k) m &= m - 1ULL;
      const uint32_t sBit = (uint32_t)__builtin_ctzll(m);
      const uint64_t afterEnds = ends & (~0ULL << sBit);
      if (afterEnds) {
        const uint32_t eBit = (uint32_t)__builtin_ctzll(afterEnds);
        outA = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        startA = i + (size_t)sBit;
        capA = true;
      }
    }
    if (colB >= 0 && (size_t)colB >= base && (size_t)colB < count) {
      uint64_t m = starts;
      for (uint32_t k = (uint32_t)((size_t)colB - base); k > 0; --k) m &= m - 1ULL;
      const uint32_t sBit = (uint32_t)__builtin_ctzll(m);
      const uint64_t afterEnds = ends & (~0ULL << sBit);
      if (afterEnds) {
        const uint32_t eBit = (uint32_t)__builtin_ctzll(afterEnds);
        outB = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        startB = i + (size_t)sBit;
        capB = true;
      }
    }
    inTok = (nonWs >> 63) != 0ULL;
  }
  for (; i < n; ++i) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls >= 2) return false;
    if (cls == 1) {
      if (inTok) {
        if (capA) { outA = std::string_view(p + startA, i - startA); capA = false; }
        if (capB) { outB = std::string_view(p + startB, i - startB); capB = false; }
        inTok = false;
      }
    } else if (!inTok) {
      if (colA >= 0 && count == (size_t)colA) { startA = i; capA = true; }
      if (colB >= 0 && count == (size_t)colB) { startB = i; capB = true; }
      ++count;
      inTok = true;
    }
  }
  if (inTok) {
    if (capA) outA = std::string_view(p + startA, n - startA);
    if (capB) outB = std::string_view(p + startB, n - startB);
  }
  outCount = count;
  return true;
}
#endif
#if LF_TEMPLATES_ARM_NEON
inline uint32_t neonMovemask16(uint8x16_t v) noexcept {
  static constexpr uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t masked = vandq_u8(v, vld1q_u8(kBits));
  return (uint32_t)vaddv_u8(vget_low_u8(masked)) | ((uint32_t)vaddv_u8(vget_high_u8(masked)) << 8);
}

inline bool splitFieldsFastNeon(std::string_view line, std::string_view* dst, size_t maxDst, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  bool inTok = false;
  size_t tokStart = 0;
  const uint8x16_t vSpace = vdupq_n_u8(' ');
  const uint8x16_t v9 = vdupq_n_u8(9);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t vSq = vdupq_n_u8('\'');
  const uint8x16_t vDq = vdupq_n_u8('"');
  const uint8x16_t vHash = vdupq_n_u8('#');
  for (; i + 16 <= n; i += 16) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
    const uint8x16_t q = vorrq_u8(vorrq_u8(vceqq_u8(v, vSq), vceqq_u8(v, vDq)), vceqq_u8(v, vHash));
    if (vmaxvq_u32(vreinterpretq_u32_u8(q)) != 0) return false;
    const uint8x16_t isWs = vorrq_u8(vceqq_u8(v, vSpace), vcleq_u8(vsubq_u8(v, v9), v4));
    const uint32_t wsMask = neonMovemask16(isWs);
    const uint32_t nonWs = (~wsMask) & 0xFFFFu;
    const uint32_t prevNonWs = ((nonWs << 1) & 0xFFFFu) | (inTok ? 1u : 0u);
    uint32_t starts = nonWs & ~prevNonWs;
    uint32_t ends = wsMask & prevNonWs;
    if (inTok) {
      if (ends) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(ends);
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + tokStart, (i + (size_t)eBit) - tokStart);
        ends &= ends - 1u;
        inTok = false;
      } else {
        continue;
      }
    }
    while (starts) {
      const uint32_t sBit = (uint32_t)__builtin_ctz(starts);
      starts &= starts - 1u;
      if (ends) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(ends);
        ends &= ends - 1u;
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        tokStart = i + (size_t)sBit;
        inTok = true;
        break;
      }
    }
  }
  for (; i < n; ++i) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls >= 2) return false;
    if (cls == 1) {
      if (inTok) {
        if (count >= maxDst) return false;
        dst[count++] = std::string_view(p + tokStart, i - tokStart);
        inTok = false;
      }
    } else if (!inTok) {
      tokStart = i;
      inTok = true;
    }
  }
  if (inTok) {
    if (count >= maxDst) return false;
    dst[count++] = std::string_view(p + tokStart, n - tokStart);
  }
  outCount = count;
  return true;
}

inline bool extractAtomRowKeysNeon(std::string_view line, int colA, int colB,
                                   std::string_view& outA, std::string_view& outB, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  bool inTok = false;
  bool capA = false, capB = false;
  size_t startA = 0, startB = 0;
  outA = {};
  outB = {};
  const uint8x16_t vSpace = vdupq_n_u8(' ');
  const uint8x16_t v9 = vdupq_n_u8(9);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t vSq = vdupq_n_u8('\'');
  const uint8x16_t vDq = vdupq_n_u8('"');
  const uint8x16_t vHash = vdupq_n_u8('#');
  for (; i + 16 <= n; i += 16) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
    const uint8x16_t q = vorrq_u8(vorrq_u8(vceqq_u8(v, vSq), vceqq_u8(v, vDq)), vceqq_u8(v, vHash));
    if (vmaxvq_u32(vreinterpretq_u32_u8(q)) != 0) return false;
    const uint8x16_t isWs = vorrq_u8(vceqq_u8(v, vSpace), vcleq_u8(vsubq_u8(v, v9), v4));
    const uint32_t wsMask = neonMovemask16(isWs);
    const uint32_t nonWs = (~wsMask) & 0xFFFFu;
    const uint32_t prevNonWs = ((nonWs << 1) & 0xFFFFu) | (inTok ? 1u : 0u);
    const uint32_t starts = nonWs & ~prevNonWs;
    const uint32_t ends = wsMask & prevNonWs;
    if ((capA || capB) && ends) {
      const size_t ePos = i + (size_t)__builtin_ctz(ends);
      if (capA) { outA = std::string_view(p + startA, ePos - startA); capA = false; }
      if (capB) { outB = std::string_view(p + startB, ePos - startB); capB = false; }
    }
    const size_t base = count;
    const uint32_t nStarts = popcnt32(starts);
    count += (size_t)nStarts;
    if (colA >= 0 && (size_t)colA >= base && (size_t)colA < count) {
      uint32_t m = starts;
      for (uint32_t k = (uint32_t)((size_t)colA - base); k > 0; --k) m &= m - 1u;
      const uint32_t sBit = (uint32_t)__builtin_ctz(m);
      const uint32_t afterEnds = ends & (~0u << sBit);
      if (afterEnds) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(afterEnds);
        outA = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        startA = i + (size_t)sBit;
        capA = true;
      }
    }
    if (colB >= 0 && (size_t)colB >= base && (size_t)colB < count) {
      uint32_t m = starts;
      for (uint32_t k = (uint32_t)((size_t)colB - base); k > 0; --k) m &= m - 1u;
      const uint32_t sBit = (uint32_t)__builtin_ctz(m);
      const uint32_t afterEnds = ends & (~0u << sBit);
      if (afterEnds) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(afterEnds);
        outB = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        startB = i + (size_t)sBit;
        capB = true;
      }
    }
    inTok = (nonWs >> 15) != 0u;
  }
  for (; i < n; ++i) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls >= 2) return false;
    if (cls == 1) {
      if (inTok) {
        if (capA) { outA = std::string_view(p + startA, i - startA); capA = false; }
        if (capB) { outB = std::string_view(p + startB, i - startB); capB = false; }
        inTok = false;
      }
    } else if (!inTok) {
      if (colA >= 0 && count == (size_t)colA) { startA = i; capA = true; }
      if (colB >= 0 && count == (size_t)colB) { startB = i; capB = true; }
      ++count;
      inTok = true;
    }
  }
  if (inTok) {
    if (capA) outA = std::string_view(p + startA, n - startA);
    if (capB) outB = std::string_view(p + startB, n - startB);
  }
  outCount = count;
  return true;
}
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
// Fast quote-free AVX2 extractor for _atom_site index pass: counts tokens via popcount and extracts only
// colA and colB without storing all 20+ columns. Returns false on any quote or '#' (caller falls back to splitFields).
__attribute__((target("avx2")))
inline bool extractAtomRowKeysAvx2(std::string_view line, int colA, int colB,
                                   std::string_view& outA, std::string_view& outB, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  bool inTok = false;
  bool capA = false, capB = false;
  size_t startA = 0, startB = 0;
  outA = {};
  outB = {};
  const __m256i vSpace = _mm256_set1_epi8(' ');
  const __m256i vLo = _mm256_set1_epi8(8);
  const __m256i vHi = _mm256_set1_epi8(14);
  const __m256i vSq = _mm256_set1_epi8('\'');
  const __m256i vDq = _mm256_set1_epi8('"');
  const __m256i vHash = _mm256_set1_epi8('#');
  for (; i + 32 <= n; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i q = _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v, vSq), _mm256_cmpeq_epi8(v, vDq)),
                                      _mm256_cmpeq_epi8(v, vHash));
    if (!_mm256_testz_si256(q, q)) return false;
    const __m256i isCtrlWs = _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v));
    const __m256i isWs = _mm256_or_si256(_mm256_cmpeq_epi8(v, vSpace), isCtrlWs);
    const uint32_t wsMask = (uint32_t)_mm256_movemask_epi8(isWs);
    const uint32_t nonWs = ~wsMask;
    const uint32_t prevNonWs = (nonWs << 1) | (inTok ? 1u : 0u);
    const uint32_t starts = nonWs & ~prevNonWs;
    const uint32_t ends = wsMask & prevNonWs;
    if ((capA || capB) && ends) {
      const size_t ePos = i + (size_t)__builtin_ctz(ends);
      if (capA) { outA = std::string_view(p + startA, ePos - startA); capA = false; }
      if (capB) { outB = std::string_view(p + startB, ePos - startB); capB = false; }
    }
    const size_t base = count;
    const uint32_t nStarts = popcnt32(starts);
    count += (size_t)nStarts;
    if (colA >= 0 && (size_t)colA >= base && (size_t)colA < count) {
      uint32_t m = starts;
      for (uint32_t k = (uint32_t)((size_t)colA - base); k > 0; --k) m &= m - 1u;
      const uint32_t sBit = (uint32_t)__builtin_ctz(m);
      const uint32_t afterEnds = ends & (~0u << sBit);
      if (afterEnds) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(afterEnds);
        outA = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        startA = i + (size_t)sBit;
        capA = true;
      }
    }
    if (colB >= 0 && (size_t)colB >= base && (size_t)colB < count) {
      uint32_t m = starts;
      for (uint32_t k = (uint32_t)((size_t)colB - base); k > 0; --k) m &= m - 1u;
      const uint32_t sBit = (uint32_t)__builtin_ctz(m);
      const uint32_t afterEnds = ends & (~0u << sBit);
      if (afterEnds) {
        const uint32_t eBit = (uint32_t)__builtin_ctz(afterEnds);
        outB = std::string_view(p + i + (size_t)sBit, (size_t)(eBit - sBit));
      } else {
        startB = i + (size_t)sBit;
        capB = true;
      }
    }
    inTok = (nonWs >> 31) != 0u;
  }
  for (; i < n; ++i) {
    const uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls >= 2) return false;
    if (cls == 1) {
      if (inTok) {
        if (capA) { outA = std::string_view(p + startA, i - startA); capA = false; }
        if (capB) { outB = std::string_view(p + startB, i - startB); capB = false; }
        inTok = false;
      }
    } else if (!inTok) {
      if (colA >= 0 && count == (size_t)colA) { startA = i; capA = true; }
      if (colB >= 0 && count == (size_t)colB) { startB = i; capB = true; }
      ++count;
      inTok = true;
    }
  }
  if (inTok) {
    if (capA) outA = std::string_view(p + startA, n - startA);
    if (capB) outB = std::string_view(p + startB, n - startB);
  }
  outCount = count;
  return true;
}
#endif
inline bool extractAtomRowKeysScalar(std::string_view line, int colA, int colB,
                                     std::string_view& outA, std::string_view& outB, size_t& outCount) {
  const char* const p = line.data();
  const size_t n = line.size();
  size_t count = 0;
  size_t i = 0;
  outA = {};
  outB = {};
  while (i < n) {
    uint8_t cls = kWsQuote[(unsigned char)p[i]];
    if (cls == 1) { ++i; continue; }
    if (cls >= 2) return false;
    const size_t s = i++;
    while (i < n) {
      cls = kWsQuote[(unsigned char)p[i]];
      if (cls != 0) break;
      ++i;
    }
    if (cls >= 2) return false;
    if (colA >= 0 && count == (size_t)colA) outA = std::string_view(p + s, i - s);
    if (colB >= 0 && count == (size_t)colB) outB = std::string_view(p + s, i - s);
    ++count;
  }
  outCount = count;
  return true;
}
inline const std::string_view* splitFieldsRow(std::string_view line, std::string_view* stackBuf, size_t stackCap,
                                              std::vector<std::string_view>& fallback, size_t& outCount,
                                              bool useAvx2, bool useAvx512 = false) {
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  if (useAvx512 && line.size() >= 64) {
    if (splitFieldsFastAvx512(line, stackBuf, stackCap, outCount)) return stackBuf;
  } else
#else
  (void)useAvx512;
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  if (useAvx2 && line.size() >= 32) {
    if (splitFieldsFastAvx2(line, stackBuf, stackCap, outCount)) return stackBuf;
  } else
#elif LF_TEMPLATES_ARM_NEON
  (void)useAvx2;
  if (line.size() >= 16) {
    if (splitFieldsFastNeon(line, stackBuf, stackCap, outCount)) return stackBuf;
  } else
#else
  (void)useAvx2;
#endif
  {
    if (splitFieldsFastScalar(line, stackBuf, stackCap, outCount)) return stackBuf;
  }
  splitFields(line, fallback);
  outCount = fallback.size();
  return fallback.data();
}
// Exact IEEE-754 double fast path (Clinger 1990 Theorem 1: <=15 sig digits and 10^frac <= 10^15 are exact in binary64,
// so a single division is 0-ULP correctly rounded). Returns true iff fast path handled the entire trimmed string.
inline bool tryParseFixedDouble(std::string_view sv, double& out) {
  static constexpr double kPow10[16] = {
      1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
  const size_t n = sv.size();
  if (n == 0 || n > 24) return false;
  size_t i = 0;
  bool neg = false;
  if (sv[i] == '-') { neg = true; ++i; }
  else if (sv[i] == '+') { ++i; }
  uint64_t mant = 0;
  int sig = 0, frac = 0;
  bool seenDot = false, anyDigit = false;
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)sv[i];
    const unsigned d = (unsigned)(c - '0');
    if (d < 10u) {
      anyDigit = true;
      if (sig > 0 || d != 0u) {
        if (++sig > 15) return false;
        mant = mant * 10u + d;
      }
      if (seenDot) {
        if (++frac > 15) return false;
      }
    } else if (c == '.' && !seenDot) {
      seenDot = true;
    } else {
      return false;
    }
  }
  if (!anyDigit) return false;
  double v = frac == 0 ? (double)mant : (double)mant / kPow10[frac];
  out = neg ? -v : v;
  return true;
}
// Fast zero-alloc decimal float matching jsParseFloat semantics exactly on fallback.
inline double parseFloat(std::string_view sv) {
  if (sv.empty() || sv == "?" || sv == ".") return NAN;
  double fast = 0.0;
  if (tryParseFixedDouble(sv, fast)) return fast;
  if (sv.size() < 64) {
    bool simple = true, anyDigit = false;
    size_t i = (sv[0] == '+' || sv[0] == '-') ? 1 : 0;
    for (; i < sv.size(); ++i) {
      unsigned char c = (unsigned char)sv[i];
      if (c >= '0' && c <= '9') { anyDigit = true; continue; }
      if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') continue;
      simple = false;
      break;
    }
    if (simple && anyDigit) {
      char buf[64];
      std::memcpy(buf, sv.data(), sv.size());
      buf[sv.size()] = '\0';
      char* end = nullptr;
      double v = std::strtod(buf, &end);
      if (end == buf + sv.size()) return v;
    }
  }
  return jsParseFloat(std::string(sv));
}
// An optional mmCIF float: empty, "." and "?" are missing (NaN), and so is a written nan or inf, which holds no position. The
// dictionary's own form is read whole: digits, a standard uncertainty in brackets, an exponent - 1.23(4)e2. Anything else throws.
inline double parseCifOptionalDouble(std::string_view sv, const char* what) {
  sv = trimView(sv);
  if (sv.empty() || sv == "?" || sv == ".") return std::numeric_limits<double>::quiet_NaN();
  double fast = 0.0;
  if (tryParseFixedDouble(sv, fast)) return fast;
  const size_t n = sv.size();
  std::string num;
  num.reserve(n);
  size_t i = 0;
  auto digits = [&] { size_t k = 0; for (; i < n && sv[i] >= '0' && sv[i] <= '9'; ++i, ++k) num += sv[i]; return k; };
  if (sv[0] == '+' || sv[0] == '-') num += sv[i++];
  const size_t body = i;
  size_t seen = digits();
  if (i < n && sv[i] == '.') { num += sv[i++]; seen += digits(); }
  bool ok = seen > 0;
  if (ok && i < n && sv[i] == '(') {
    size_t k = i + 1;
    while (k < n && sv[k] >= '0' && sv[k] <= '9') ++k;
    ok = k > i + 1 && k < n && sv[k] == ')';
    i = k + 1;
  }
  if (ok && i < n && (sv[i] == 'e' || sv[i] == 'E')) {
    num += sv[i++];
    if (i < n && (sv[i] == '+' || sv[i] == '-')) num += sv[i++];
    ok = digits() > 0;
  }
  if (ok && i == n) {
    const double v = std::strtod(num.c_str(), nullptr);
    return std::isfinite(v) ? v : std::numeric_limits<double>::quiet_NaN();
  }
  std::string word(sv.substr(body));
  for (char& c : word) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
  if (word == "nan" || word == "inf" || word == "infinity") return std::numeric_limits<double>::quiet_NaN();
  throw std::runtime_error(std::string("mmCIF has invalid ") + what + ": \"" + std::string(sv) + "\"");
}
// Fast zero-alloc jsNumberOf matching JS Number(text) semantics (blank -> 0, exact fallback for hex/exp/etc.).
inline double parseNumberView(std::string_view sv) {
  sv = trimView(sv);
  if (sv.empty()) return 0.0;
  double fast = 0.0;
  if (tryParseFixedDouble(sv, fast)) return fast;
  return jsNumberOf(std::string(sv));
}
// Fast inline parser for <=8-char right-aligned PDB fixed-width numeric columns (bit-exact with parseNumberView).
inline double parsePdbFixedField(const char* p, size_t n) {
  static constexpr double kPdbPow10[9] = {1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8};
  size_t i = 0;
  while (i < n && p[i] == ' ') ++i;
  if (i == n) return 0.0;
  bool neg = false;
  if (p[i] == '-') { neg = true; ++i; }
  else if (p[i] == '+') { ++i; }
  uint32_t mant = 0;
  int frac = 0;
  bool seenDot = false, anyDigit = false;
  for (; i < n; ++i) {
    const unsigned char c = (unsigned char)p[i];
    const unsigned d = (unsigned)(c - '0');
    if (d < 10u) {
      anyDigit = true;
      mant = mant * 10u + d;
      if (seenDot) ++frac;
    } else if (c == '.' && !seenDot) {
      seenDot = true;
    } else if (c == ' ') {
      while (i < n && p[i] == ' ') ++i;
      if (i == n && anyDigit && frac <= 8) {
        const double v = frac == 0 ? (double)mant : (double)mant / kPdbPow10[frac];
        return neg ? -v : v;
      }
      return parseNumberView(std::string_view(p, n));
    } else {
      return parseNumberView(std::string_view(p, n));
    }
  }
  if (!anyDigit || frac > 8) return parseNumberView(std::string_view(p, n));
  const double v = frac == 0 ? (double)mant : (double)mant / kPdbPow10[frac];
  return neg ? -v : v;
}
// Fast zero-alloc integer parser matching jsParseInt semantics exactly (exact <= 15 digits).
inline double parseInt(std::string_view sv) {
  size_t i = 0;
  while (i < sv.size() && std::isspace((unsigned char)sv[i])) ++i;
  if (i == sv.size() || sv[i] == '?' || sv[i] == '.') return NAN;
  bool neg = false;
  if (sv[i] == '+' || sv[i] == '-') { neg = sv[i] == '-'; ++i; }
  size_t start = i;
  int64_t val = 0;
  while (i < sv.size() && (unsigned char)(sv[i] - '0') < 10) {
    if (i - start >= 15) return jsParseInt(std::string(sv));
    val = val * 10 + (sv[i] - '0');
    ++i;
  }
  if (i == start) return NAN;
  return neg ? -(double)val : (double)val;
}

#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
// Fast SIMD plain-data span scanner for checkTemplateCif: counts plain whitespace-separated tokens across
// 64-byte chunks containing none of {'#', '\'', '"', ';', '_'} (which covers all comments, quotes, semicolon
// text fields, tags, and control keywords loop_/stop_/global_/data_/save_). On any special byte or tail <64B,
// rewinds to the start of any mid-chunk token so the scalar parser handles it identically.
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline size_t checkTemplateCifFastAvx512(const char* p, size_t n, size_t& i, size_t width, size_t& used) noexcept {
  const __m512i vSpace = _mm512_set1_epi8(' ');
  const __m512i v9 = _mm512_set1_epi8(9);
  const __m512i v4 = _mm512_set1_epi8(4);
  const __m512i vHash = _mm512_set1_epi8('#');
  const __m512i vSq = _mm512_set1_epi8('\'');
  const __m512i vDq = _mm512_set1_epi8('"');
  const __m512i vSemi = _mm512_set1_epi8(';');
  const __m512i vUnder = _mm512_set1_epi8('_');
  size_t curUsed = used;
  bool inTok = false;
  size_t tokStart = i;
  size_t usedBeforeTok = curUsed;
  size_t simdNext = n;
  while (i + 64 <= n) {
    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
    const __mmask64 sp = _mm512_cmpeq_epi8_mask(v, vHash) |
                         _mm512_cmpeq_epi8_mask(v, vSq) |
                         _mm512_cmpeq_epi8_mask(v, vDq) |
                         _mm512_cmpeq_epi8_mask(v, vSemi) |
                         _mm512_cmpeq_epi8_mask(v, vUnder);
    if (sp != 0) {
      simdNext = i + 64;
      if (inTok) { i = tokStart; curUsed = usedBeforeTok; }
      used = width ? (curUsed % width) : 0;
      return simdNext;
    }
    const uint64_t wsMask = (uint64_t)(_mm512_cmpeq_epi8_mask(v, vSpace) |
                                       _mm512_cmple_epu8_mask(_mm512_sub_epi8(v, v9), v4));
    const uint64_t nonWs = ~wsMask;
    const uint64_t prevNonWs = (nonWs << 1) | (inTok ? 1ULL : 0ULL);
    const uint64_t starts = nonWs & ~prevNonWs;
    const size_t nStarts = (size_t)__builtin_popcountll(starts);
    const bool endInTok = (nonWs >> 63) != 0ULL;
    if (endInTok && starts != 0) {
      tokStart = i + (size_t)(63u - (uint32_t)__builtin_clzll(starts));
      usedBeforeTok = curUsed + (nStarts - 1);
    }
    curUsed += nStarts;
    inTok = endInTok;
    i += 64;
  }
  if (inTok) { i = tokStart; curUsed = usedBeforeTok; }
  used = width ? (curUsed % width) : 0;
  return simdNext;
}
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline size_t checkTemplateCifFastAvx2(const char* p, size_t n, size_t& i, size_t width, size_t& used) noexcept {
  const __m256i vSpace = _mm256_set1_epi8(' ');
  const __m256i vLo = _mm256_set1_epi8(8);
  const __m256i vHi = _mm256_set1_epi8(14);
  const __m256i vHash = _mm256_set1_epi8('#');
  const __m256i vSq = _mm256_set1_epi8('\'');
  const __m256i vDq = _mm256_set1_epi8('"');
  const __m256i vSemi = _mm256_set1_epi8(';');
  const __m256i vUnder = _mm256_set1_epi8('_');
  size_t curUsed = used;
  bool inTok = false;
  size_t tokStart = i;
  size_t usedBeforeTok = curUsed;
  size_t simdNext = n;
  while (i + 32 <= n) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
    const __m256i sp = _mm256_or_si256(
        _mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v, vHash), _mm256_cmpeq_epi8(v, vSq)),
                        _mm256_or_si256(_mm256_cmpeq_epi8(v, vDq), _mm256_cmpeq_epi8(v, vSemi))),
        _mm256_cmpeq_epi8(v, vUnder));
    if (!_mm256_testz_si256(sp, sp)) {
      simdNext = i + 32;
      if (inTok) { i = tokStart; curUsed = usedBeforeTok; }
      used = width ? (curUsed % width) : 0;
      return simdNext;
    }
    const __m256i isWs = _mm256_or_si256(
        _mm256_cmpeq_epi8(v, vSpace),
        _mm256_and_si256(_mm256_cmpgt_epi8(v, vLo), _mm256_cmpgt_epi8(vHi, v)));
    const uint32_t wsMask = (uint32_t)_mm256_movemask_epi8(isWs);
    const uint32_t nonWs = ~wsMask;
    const uint32_t prevNonWs = (nonWs << 1) | (inTok ? 1u : 0u);
    const uint32_t starts = nonWs & ~prevNonWs;
    const size_t nStarts = (size_t)popcnt32(starts);
    const bool endInTok = (nonWs >> 31) != 0u;
    if (endInTok && starts != 0) {
      tokStart = i + (size_t)(31u - (uint32_t)__builtin_clz(starts));
      usedBeforeTok = curUsed + (nStarts - 1);
    }
    curUsed += nStarts;
    inTok = endInTok;
    i += 32;
  }
  if (inTok) { i = tokStart; curUsed = usedBeforeTok; }
  used = width ? (curUsed % width) : 0;
  return simdNext;
}
#endif
#if LF_TEMPLATES_ARM_NEON
inline size_t checkTemplateCifFastNeon(const char* p, size_t n, size_t& i, size_t width, size_t& used) noexcept {
  const uint8x16_t vSpace = vdupq_n_u8(' ');
  const uint8x16_t v9 = vdupq_n_u8(9);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t vHash = vdupq_n_u8('#');
  const uint8x16_t vSq = vdupq_n_u8('\'');
  const uint8x16_t vDq = vdupq_n_u8('"');
  const uint8x16_t vSemi = vdupq_n_u8(';');
  const uint8x16_t vUnder = vdupq_n_u8('_');
  size_t curUsed = used;
  bool inTok = false;
  size_t tokStart = i;
  size_t usedBeforeTok = curUsed;
  size_t simdNext = n;
  while (i + 16 <= n) {
    const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(p + i));
    const uint8x16_t sp = vorrq_u8(
        vorrq_u8(vorrq_u8(vceqq_u8(v, vHash), vceqq_u8(v, vSq)),
                 vorrq_u8(vceqq_u8(v, vDq), vceqq_u8(v, vSemi))),
        vceqq_u8(v, vUnder));
    if (vmaxvq_u32(vreinterpretq_u32_u8(sp)) != 0) {
      simdNext = i + 16;
      if (inTok) { i = tokStart; curUsed = usedBeforeTok; }
      used = width ? (curUsed % width) : 0;
      return simdNext;
    }
    const uint8x16_t isWs = vorrq_u8(vceqq_u8(v, vSpace), vcleq_u8(vsubq_u8(v, v9), v4));
    const uint32_t wsMask = neonMovemask16(isWs);
    const uint32_t nonWs = (~wsMask) & 0xFFFFu;
    const uint32_t prevNonWs = ((nonWs << 1) & 0xFFFFu) | (inTok ? 1u : 0u);
    const uint32_t starts = nonWs & ~prevNonWs;
    const size_t nStarts = (size_t)popcnt32(starts);
    const bool endInTok = (nonWs >> 15) != 0u;
    if (endInTok && starts != 0) {
      tokStart = i + (size_t)(31u - (uint32_t)__builtin_clz(starts));
      usedBeforeTok = curUsed + (nStarts - 1);
    }
    curUsed += nStarts;
    inTok = endInTok;
    i += 16;
  }
  if (inTok) { i = tokStart; curUsed = usedBeforeTok; }
  used = width ? (curUsed % width) : 0;
  return simdNext;
}
#endif

// Check the original token stream before the permissive template readers discard
// short rows or stop at the first model. A row can span lines and a line can
// contain multiple rows. EOF at a row boundary needs no final newline or '#'.
inline void checkTemplateCif(std::string_view text) {
  const char* const p = text.data();
  const size_t n = text.size();
  auto eol = [](char c) { return c == '\n' || c == '\r'; };
  auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  size_t width = 0, used = 0;
  bool headers = false;
  auto endLoop = [&] {
    if (used)
      throw std::runtime_error("Incomplete template mmCIF loop row: " + std::to_string(used) +
                               " of " + std::to_string(width) + " values");
    width = 0;
    headers = false;
  };
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = detail::hasAvx512BwVlPopcnt();
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#endif
#if (LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)) || LF_TEMPLATES_ARM_NEON
  size_t simdNext = 0;
#endif
  for (size_t i = 0; i < n;) {
    const char c = p[i];
    if (space(c)) { ++i; continue; }
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
    if (useAvx512 && !headers && i >= simdNext && i + 64 <= n && (i == 0 || space(p[i - 1]))) {
      simdNext = checkTemplateCifFastAvx512(p, n, i, width, used);
      if (i >= n) break;
      if (space(p[i])) { ++i; continue; }
    } else
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (useAvx2 && !headers && i >= simdNext && i + 32 <= n && (i == 0 || space(p[i - 1]))) {
      simdNext = checkTemplateCifFastAvx2(p, n, i, width, used);
      if (i >= n) break;
      if (space(p[i])) { ++i; continue; }
    }
#elif LF_TEMPLATES_ARM_NEON
    if (!headers && i >= simdNext && i + 16 <= n && (i == 0 || space(p[i - 1]))) {
      simdNext = checkTemplateCifFastNeon(p, n, i, width, used);
      if (i >= n) break;
      if (space(p[i])) { ++i; continue; }
    }
#endif
    const char ch = p[i];
    if (ch == '#') {
      while (i < n && !eol(p[i])) ++i;
      continue;
    }
    if (ch == ';' && (i == 0 || eol(p[i - 1]))) {
      ++i;
      while (i < n && !(p[i] == ';' && eol(p[i - 1]))) ++i;
      if (i == n) throw std::runtime_error("Unterminated template mmCIF semicolon field");
      ++i;  // More tokens can follow the closing delimiter on its line.
    } else if (ch == '\'' || ch == '"') {
      ++i;
      while (i < n && !eol(p[i]) && !(p[i] == ch && (i + 1 == n || space(p[i + 1])))) ++i;
      if (i == n || eol(p[i])) throw std::runtime_error("Unterminated template mmCIF quote");
      ++i;
    } else {
      const size_t start = i++;
      while (i < n && !space(p[i])) ++i;
      if (ch == '_') {
        if (headers) ++width;
        else endLoop();
        continue;
      }
      // Avoid case folding ordinary coordinates, IDs and atom names.
      if (i - start >= 5 && (p[start + 4] == '_' || i - start == 7)) {
        const auto token = text.substr(start, i - start);
        const bool loop = ciEq(token, "loop_");
        if (loop || ciEq(token, "stop_") || ciEq(token, "global_") ||
            ciStartsWith(token, "data_") || ciStartsWith(token, "save_")) {
          endLoop();
          headers = loop;
          continue;
        }
      }
    }
    headers = false;
    if (width && ++used == width) used = 0;
  }
  endLoop();
}
}  // namespace cif_detail

// chainResidues over shared/heads/superpose-pdb.js coordinateAtoms: a PDB's ATOM/HETATM records by fixed column
inline TemplateStructure chainResidues(const std::string& text, const std::string* chain, const TemplatePolicy& policy = {}) {
  struct A {
    std::array<double, 3> p;
    std::string_view name, resName, residue, alt;
    double b, occ;
    bool hasChain, hetero;
    char chain;
  };
  const bool wantedGiven = chain != nullptr;
  const bool wantedNamesOne = !wantedGiven || chain->size() == 1;   // a chain id of two letters matches no PDB column
  bool hasWanted = wantedGiven;
  char wanted = (wantedGiven && !chain->empty()) ? (*chain)[0] : 0;
  bool lockedChain = wantedGiven;
  bool haveFirstAny = false;
  bool firstAnyHasChain = false;
  char firstAnyChain = 0;
  std::vector<A> atoms;
  atoms.reserve(std::min<size_t>(text.size() / 160 + 64, 131072));
  std::vector<AltAtom> alts;
  const char* const base = text.data();
  const size_t totalLen = text.size();
  size_t start = 0;
  auto sliceView = [](const char* p, size_t len, size_t a, size_t b) -> std::string_view {
    if (a >= len) return {};
    return std::string_view(p + a, (b < len ? b : len) - a);
  };
  auto trimSlice = [&](const char* p, size_t len, size_t a, size_t b) -> std::string_view {
    if (a >= len) return {};
    const char* s = p + a;
    const char* e = p + (b < len ? b : len);
    while (s < e && *s == ' ') ++s;
    while (e > s && *(e - 1) == ' ') --e;
    if (s < e && ((unsigned char)*s < 32u || (unsigned char)*(e - 1) < 32u))
      return cif_detail::trimView(std::string_view(s, (size_t)(e - s)));
    return std::string_view(s, (size_t)(e - s));
  };
  bool sawAnyAtom = false;
  while (start <= totalLen) {
    const void* nlPtr = start < totalLen ? std::memchr(base + start, '\n', totalLen - start) : nullptr;
    const size_t end = nlPtr ? (size_t)((const char*)nlPtr - base) : totalLen;
    const char* const lp = base + start;
    const size_t lineLen = end - start;
    start = end + 1;
    if (lineLen < 6) { if (end == totalLen) break; continue; }
    if (std::memcmp(lp, "ENDMDL", 6) == 0 && sawAnyAtom) break;
    const bool isAtom = (std::memcmp(lp, "ATOM  ", 6) == 0);
    const bool isHet = !isAtom && (std::memcmp(lp, "HETATM", 6) == 0);
    if (!isAtom && !isHet) { if (end == totalLen) break; continue; }
    auto blankField = [&](size_t a, size_t b) {
      for (size_t i = a; i < b && i < lineLen; ++i) if ((unsigned char)lp[i] > ' ') return false;
      return true;
    };
    const bool lineHasChain = lineLen > 21;
    const char lineChain = lineHasChain ? lp[21] : 0;
    if (lockedChain) {
      if (!wantedNamesOne || hasWanted != lineHasChain || (hasWanted && lineChain != wanted)) {
        if (!sawAnyAtom && !blankField(30, 38) && !blankField(38, 46) && !blankField(46, 54)) sawAnyAtom = true;
        if (end == totalLen) break;
        continue;
      }
    }
    // (a blank coordinate column is no position: read as Number("") it was 0, and the atom sat at the origin. Skipped, as
    // an mmCIF's "?" is in residuesFromCif and a blank is in nucleo_templates.h - a record cut short before them too)
    if (blankField(30, 38) || blankField(38, 46) || blankField(46, 54)) { if (end == totalLen) break; continue; }
    const double x = lineLen >= 38 ? cif_detail::parsePdbFixedField(lp + 30, 8)
                                   : cif_detail::parseNumberView(sliceView(lp, lineLen, 30, 38));
    const double y = lineLen >= 46 ? cif_detail::parsePdbFixedField(lp + 38, 8)
                                   : cif_detail::parseNumberView(sliceView(lp, lineLen, 38, 46));
    const double z = lineLen >= 54 ? cif_detail::parsePdbFixedField(lp + 46, 8)
                                   : cif_detail::parseNumberView(sliceView(lp, lineLen, 46, 54));
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) { if (end == totalLen) break; continue; }
    sawAnyAtom = true;
    if (!lockedChain) {
      if (!haveFirstAny) { haveFirstAny = true; firstAnyHasChain = lineHasChain; firstAnyChain = lineChain; }
      if (!isHet) {
        hasWanted = lineHasChain;
        wanted = lineChain;
        lockedChain = true;
      }
    }
    A a;
    a.p = {x, y, z};
    a.name = trimSlice(lp, lineLen, 12, 16);
    a.hasChain = lineHasChain;
    a.chain = lineChain;
    a.resName = trimSlice(lp, lineLen, 17, 20);
    a.residue = trimSlice(lp, lineLen, 22, 27);
    if (blankField(60, 66)) {
      a.b = 0;
    } else {
      const double b = lineLen >= 66 ? cif_detail::parsePdbFixedField(lp + 60, 6)
                                     : cif_detail::parseNumberView(sliceView(lp, lineLen, 60, 66));
      a.b = std::isfinite(b) ? b : 0;
    }
    a.hetero = isHet;
    if (lineLen > 16 && lp[16] != ' ') {
      a.alt = cif_detail::trimView(std::string_view(lp + 16, 1));
    } else {
      a.alt = std::string_view();
    }
    if (!a.alt.empty()) {
      if (blankField(54, 60)) {
        a.occ = 1;
      } else {
        const double occ = lineLen >= 60 ? cif_detail::parsePdbFixedField(lp + 54, 6)
                                         : cif_detail::parseNumberView(sliceView(lp, lineLen, 54, 60));
        a.occ = std::isfinite(occ) ? occ : 1;
      }
    } else {
      a.occ = 1;
    }
    atoms.push_back(a);
    if (end == totalLen) break;
  }
  if (!lockedChain && haveFirstAny) {
    hasWanted = firstAnyHasChain;
    wanted = firstAnyChain;
  }
  TemplateStructure s;
  s.residues.reserve(atoms.size() / 7 + 16);
  // (a record too short for the column has no chain - undefined - which matches an undefined wanted chain)
  auto inChain = [&](const A& a) { return wantedNamesOne && hasWanted == a.hasChain && (!hasWanted || a.chain == wanted); };
  for (const auto& a : atoms)
    if (!a.alt.empty() && inChain(a)) alts.push_back({std::string(a.residue), std::string(a.alt), a.occ});
  const auto keep = chosenAltLocs(alts, policy.altlocFirst);
  std::unordered_map<std::string_view, size_t> resIdx;
  resIdx.reserve(atoms.size() / 6 + 16);
  std::string_view lastRes;
  size_t lastPos = 0;
  std::string tmpName, tmpResName;
  for (const auto& a : atoms) {
    if (!inChain(a)) continue;
    if (!a.alt.empty()) {
      tmpResName.assign(a.residue);
      auto k = keep.find(tmpResName);
      if (k == keep.end() || k->second != a.alt) continue;
    }
    if (a.hetero) {
      tmpResName.assign(a.resName);
      if (!keepsHetero(tmpResName)) continue;
    }
    size_t pos;
    if (!s.residues.empty() && a.residue == lastRes) {
      pos = lastPos;
    } else {
      auto [it, inserted] = resIdx.emplace(a.residue, s.residues.size());
      if (inserted) {
        TemplateResidue nr;
        nr.number.assign(a.residue);
        nr.resName.assign(a.resName);
        nr.code = residueCode(nr.resName);
        s.residues.push_back(std::move(nr));
      }
      pos = it->second;
      lastRes = a.residue;
      lastPos = pos;
    }
    TemplateResidue& r = s.residues[pos];
    bool dup = false;
    for (const auto& e : r.atoms) if (e.first == a.name) { dup = true; break; }
    if (!dup) {
      tmpName.assign(a.name);
      r.atoms.push_back({std::move(tmpName), a.p});
      r.atomCount += 1;
      r.confidence += (a.b - r.confidence) / r.atomCount;
    }
  }
  for (auto& r : s.residues) finishResidue(r, policy.arginines);
  s.hasChain = hasWanted;
  s.chain = hasWanted ? std::string(1, wanted) : "";
  if (chain) s.chain = *chain;
  s.sequence.reserve(s.residues.size());
  for (const auto& r : s.residues) s.sequence += r.code;
  return s;
}

// cpu/design/mpnn/pdb.js parseCIFAtoms: the first _atom_site loop's first model
struct CifAtom {
  bool hetero;
  std::string name, altLoc, resName, chain, labelChain, entity, number, key;
  double labelSeq, x, y, z, occupancy;
  double authSeq;  // Integer residue id, independent of the insertion code.
};
inline std::vector<CifAtom> parseCifAtoms(const std::string& text, bool rnaTemplate = false) {
  std::vector<CifAtom> atoms;
  // RNA templates can interleave models. Keep all rows of their first model.
  bool haveFirst = false;
  std::string firstModel;
  const size_t n = text.size();
  size_t pos = 0;
  std::vector<std::string_view> row;
  row.reserve(32);
  while (pos <= n) {
    std::string_view raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') { cif_detail::skipTextField(text, pos); continue; }
    std::vector<std::string_view> columns;
    if (!cif_detail::loopColumns(text, raw, pos, columns)) continue;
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
    const int cEntity = findCol("label_entity_id");
    const int cLabelSeq = findCol("label_seq_id");
    const int cAuthSeq = findCol("auth_seq_id");
    const int cX = findCol("Cartn_x");
    const int cY = findCol("Cartn_y");
    const int cZ = findCol("Cartn_z");
    const int cOcc = findCol("occupancy");
    const size_t ncols = columns.size();
    atoms.reserve(std::min<size_t>(n / 80 + 16, 262144));
    std::vector<std::string> pending;
    size_t head = 0;
    while (pos <= n) {
      const size_t start = pos;
      std::string_view rawLine = cif_detail::nextRawLine(text, pos);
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
          std::string_view next = cif_detail::nextRawLine(text, pos);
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
            if (rnaTemplate && cif_detail::ciStartsWith(afterClose, "loop_") &&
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
          if (rnaTemplate && cif_detail::ciStartsWith(line, "loop_") &&
              (line.size() == 5 || cif_detail::isAsciiWs((unsigned char)line[5])))
            pos = start;
          break;
        }
        cif_detail::splitFields(line, row);
        for (std::string_view f : row) pending.emplace_back(f);
      }
      bool stopLoop = false;
      while (pending.size() - head >= ncols) {
        const std::string* cur = pending.data() + head;
        head += ncols;
        auto pick = [&](int col, std::string_view fb) -> std::string_view {
          return col < 0 ? fb : std::string_view(cur[col]);
        };
        auto pickPresent = [&](int col, std::string_view fb) -> std::string_view {
          if (col < 0) return fb;
          std::string_view v(cur[col]);
          return v.empty() || v == "." || v == "?" ? fb : v;
        };
        std::string_view model = pick(cModel, "1");
        if (rnaTemplate && (model == "." || model == "?")) model = "1";
        if (!haveFirst) { firstModel.assign(model); haveFirst = true; }
        if (model != firstModel) {
          if (rnaTemplate) continue;
          stopLoop = true;
          break;
        }
        CifAtom a;
        std::string_view iCode = pick(cIns, "");
        if (iCode == "." || iCode == "?") iCode = "";
        std::string_view altLoc = pick(cAlt, "");
        const auto group = pick(cGroup, "ATOM");
        a.hetero = rnaTemplate ? !cif_detail::ciEq(group, "ATOM") : group == "HETATM";
        a.name.assign(pick(cAuthAtom, pick(cLabelAtom, "")));
        if (altLoc != "." && altLoc != "?") a.altLoc.assign(altLoc);
        std::string_view comp = pickPresent(cAuthComp, pickPresent(cLabelComp, ""));
        a.resName.assign(comp);
        for (char& ch : a.resName) ch = (char)cif_detail::toUpperAscii((unsigned char)ch);
        std::string_view ch = pickPresent(cAuthAsym, pickPresent(cLabelAsym, "A"));
        std::string_view lch = pickPresent(cLabelAsym, ch);
        a.chain.assign(ch);
        a.labelChain.assign(lch);
        a.entity.assign(pick(cEntity, ""));
        std::string_view label = pick(cLabelSeq, ".");
        std::string_view auth = pickPresent(cAuthSeq, pickPresent(cLabelSeq, ""));
        a.number.reserve(auth.size() + iCode.size());
        a.number.assign(auth);
        a.number.append(iCode);
        a.authSeq = cif_detail::parseInt(auth);
        a.labelSeq = cif_detail::parseInt(label);
        // A label position is local to its label chain. Without it, keep the full author id
        // and the insertion code separate: ("101A", "") and ("101", "A") can coexist.
        if (label.empty() || label == "." || label == "?") {
          a.key.reserve(1 + auth.size() + 1 + iCode.size());
          a.key.push_back('A'); a.key.append(auth); a.key.push_back('\0'); a.key.append(iCode);
        } else {
          a.key.reserve(1 + lch.size() + 1 + label.size());
          a.key.push_back('L'); a.key.append(lch); a.key.push_back('\0'); a.key.append(label);
        }
        a.x = cif_detail::parseCifOptionalDouble(pick(cX, "?"), "Cartn_x");
        a.y = cif_detail::parseCifOptionalDouble(pick(cY, "?"), "Cartn_y");
        a.z = cif_detail::parseCifOptionalDouble(pick(cZ, "?"), "Cartn_z");
        double occ = cif_detail::parseCifOptionalDouble(pick(cOcc, "1"), "occupancy");
        a.occupancy = std::isnan(occ) || occ == 0 ? 0 : occ;
        atoms.push_back(std::move(a));
      }
      if (stopLoop) break;
      if (head == pending.size()) { pending.clear(); head = 0; }
      else if (head >= 256) { pending.erase(pending.begin(), pending.begin() + (std::ptrdiff_t)head); head = 0; }
      if (stopAfterFlush) break;
    }
    if (!rnaTemplate) return atoms;
  }
  return atoms;
}

namespace cif_detail {
inline void parsePolySeqLoopBody(
    std::string_view text, size_t& pos, size_t limit, bool stopAtEnd,
    int ce, int cn, int cm, size_t ncols,
    std::string_view* rowBuf, std::vector<std::string_view>& rowFallback, bool useAvx2,
    std::map<std::string, std::vector<std::pair<int, std::string>>>& out, bool useAvx512 = false) {
  struct EntitySeen {
    int maxNum = 0;
    size_t loopStartIdx = 0;
    bool usingSet = false;
    std::unordered_set<int> set;
    std::vector<std::pair<int, std::string>>* outVec = nullptr;
  };
  std::unordered_map<std::string_view, EntitySeen> seen;
  std::string_view lastEnt;
  EntitySeen* lastState = nullptr;
  std::string tmpKey;
  const size_t n = text.size();
  while (stopAtEnd ? (pos < limit) : (pos <= n)) {
    const size_t saved = pos;
    std::string_view raw = nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') { skipTextField(text, pos); continue; }
    std::string_view line = trimView(raw);
    if (line.empty() || line[0] == '#') continue;
    if (isLoopTerminator(line)) {
      if (!stopAtEnd && saved < n) pos = saved;
      break;
    }
    size_t rc = 0;
    const std::string_view* row = splitFieldsRow(line, rowBuf, 64, rowFallback, rc, useAvx2, useAvx512);
    if (rc < ncols) continue;
    const double rawNum = parseInt(row[cn]);
    if (!std::isfinite(rawNum) || rawNum < 1 || rawNum > INT_MAX) continue;
    const int num = (int)rawNum;
    const std::string_view ent = row[ce];
    EntitySeen* st = nullptr;
    if (lastState && ent == lastEnt) {
      st = lastState;
    } else {
      auto [it, inserted] = seen.emplace(ent, EntitySeen{});
      st = &it->second;
      if (inserted) {
        tmpKey.assign(ent);
        st->outVec = &out[tmpKey];
        st->loopStartIdx = st->outVec->size();
      }
      lastEnt = ent;
      lastState = st;
    }
    if (num > st->maxNum) {
      st->maxNum = num;
      if (st->usingSet) st->set.insert(num);
    } else if (num == st->maxNum) {
      continue;
    } else {
      if (!st->usingSet) {
        st->usingSet = true;
        st->set.reserve(st->outVec->size() - st->loopStartIdx + 16);
        for (size_t k = st->loopStartIdx; k < st->outVec->size(); ++k)
          st->set.insert((*st->outVec)[k].first);
      }
      if (!st->set.insert(num).second) continue;
    }
    std::string mon(row[cm]);
    for (char& ch : mon) ch = (char)toUpperAscii((unsigned char)ch);
    st->outVec->emplace_back(num, std::move(mon));
  }
}
}  // namespace cif_detail

// _entity_poly_seq: an entity's whole sequence, unresolved residues included - {entity: [(num, mon_id)]}, the first
// monomer where a position is heterogeneous (AF3's template reader takes the full sequence, not only the resolved atoms)
inline std::map<std::string, std::vector<std::pair<int, std::string>>> parseCifPolySeq(std::string_view text) {
  std::map<std::string, std::vector<std::pair<int, std::string>>> out;
  const size_t n = text.size();
  const char* const d = text.data();
  size_t pos = 0;
  std::string_view rowBuf[64];
  std::vector<std::string_view> rowFallback;
  rowFallback.reserve(16);
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#else
  const bool useAvx2 = false;
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = useAvx2 && detail::hasAvx512BwVlPopcnt();
#else
  const bool useAvx512 = false;
#endif
  while (pos <= n) {
    if (pos < n) {
      const char c0 = d[pos];
      if ((unsigned char)c0 > 32 && c0 != ';' && c0 != 'l' && c0 != 'L') {
        const void* nl = std::memchr(d + pos, '\n', n - pos);
        pos = nl ? (size_t)((const char*)nl - d) + 1 : n + 1;
        continue;
      }
    }
    std::string_view raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw[0] == ';') { cif_detail::skipTextField(text, pos); continue; }
    std::vector<std::string_view> columns;
    if (!cif_detail::loopColumns(text, raw, pos, columns)) continue;
    if (columns.empty() || !cif_detail::ciStartsWith(columns[0], "_entity_poly_seq.")) continue;
    int ce = -1, cn = -1, cm = -1;
    for (size_t k = 0; k < columns.size(); ++k) {
      if (cif_detail::ciEq(columns[k], "_entity_poly_seq.entity_id")) ce = (int)k;
      if (cif_detail::ciEq(columns[k], "_entity_poly_seq.num")) cn = (int)k;
      if (cif_detail::ciEq(columns[k], "_entity_poly_seq.mon_id")) cm = (int)k;
    }
    if (ce < 0 || cn < 0 || cm < 0) continue;
    cif_detail::parsePolySeqLoopBody(text, pos, n, false, ce, cn, cm, columns.size(), rowBuf, rowFallback, useAvx2, out, useAvx512);
  }
  return out;
}

namespace cif_detail {
// Single-pass structural index for an mmCIF's first _atom_site data_ block: records block boundaries,
// _entity_poly_seq presence & loop spans, _atom_site column layout, and coalesced per-chain Model 1 byte spans.
struct PolySeqLoopSpan {
  int ce = -1, cn = -1, cm = -1;
  size_t ncols = 0;
  size_t bodyStart = 0, bodyEnd = 0;
};
struct CifDocIndex {
  bool hasAtomSite = false;
  bool hasPolySeq = false;
  bool atomMultiline = false;
  size_t blockStart = 0, blockEnd = 0;
  int cModel = -1, cIns = -1, cAlt = -1, cGroup = -1;
  int cAuthAtom = -1, cLabelAtom = -1, cAuthComp = -1, cLabelComp = -1;
  int cAuthAsym = -1, cLabelAsym = -1, cEntity = -1, cLabelSeq = -1, cAuthSeq = -1;
  int cX = -1, cY = -1, cZ = -1, cOcc = -1;
  size_t ncols = 0;
  size_t atomRowsStart = 0, atomRowsEnd = 0;
  std::vector<PolySeqLoopSpan> polySeqLoops;
  std::unordered_map<std::string, std::vector<std::pair<size_t, size_t>>> chainSpans;
};

inline CifDocIndex scanCifDocIndex(std::string_view tv) {
  CifDocIndex idx;
  const size_t n = tv.size();
  const char* const d = tv.data();
  idx.blockStart = 0;
  idx.blockEnd = n;
  size_t pos = 0;
  std::vector<std::string_view> rowFallback;
  rowFallback.reserve(32);
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = useAvx2 && detail::hasAvx512BwVlPopcnt();
#endif
  auto checkPolyTag = [&](std::string_view line) {
    if (ciStartsWith(line, "loop_") && line.size() > 5 && isAsciiWs((unsigned char)line[5]))
      line = trimView(line.substr(5));
    if (ciStartsWith(line, "_entity_poly_seq.") || ciStartsWith(line, "_pdbx_poly_seq_scheme."))
      idx.hasPolySeq = true;
  };
  while (pos <= n) {
    const size_t lineStart = pos;
    if (pos < n) {
      const char c0 = d[pos];
      if ((unsigned char)c0 > 32 && c0 != ';' && c0 != 'd' && c0 != 'D' && c0 != 'l' && c0 != 'L' && c0 != '_') {
        const void* nl = std::memchr(d + pos, '\n', n - pos);
        pos = nl ? (size_t)((const char*)nl - d) + 1 : n + 1;
        continue;
      }
    }
    std::string_view raw = nextRawLine(tv, pos);
    if (!raw.empty() && raw[0] == ';') { skipTextField(tv, pos); continue; }
    std::string_view line = trimView(raw);
    if (ciStartsWith(line, "data_")) {
      if (idx.hasAtomSite) {
        idx.blockEnd = lineStart;
        break;
      }
      idx.blockStart = lineStart;
      idx.hasPolySeq = false;
      idx.polySeqLoops.clear();
      continue;
    }
    checkPolyTag(line);
    std::vector<std::string_view> columns;
    if (!loopColumns(tv, raw, pos, columns) || columns.empty()) continue;
    for (std::string_view col : columns) checkPolyTag(col);
    if (ciStartsWith(columns[0], "_entity_poly_seq.")) {
      idx.hasPolySeq = true;
      int ce = -1, cn = -1, cm = -1;
      for (size_t k = 0; k < columns.size(); ++k) {
        if (ciEq(columns[k], "_entity_poly_seq.entity_id")) ce = (int)k;
        if (ciEq(columns[k], "_entity_poly_seq.num")) cn = (int)k;
        if (ciEq(columns[k], "_entity_poly_seq.mon_id")) cm = (int)k;
      }
      if (ce >= 0 && cn >= 0 && cm >= 0) {
        const size_t bodyStart = pos;
        size_t bodyEnd = pos;
        while (pos <= n) {
          const size_t saved = pos;
          std::string_view raw = nextRawLine(tv, pos);
          if (!raw.empty() && raw[0] == ';') {
            skipTextField(tv, pos);
            bodyEnd = pos;
            continue;
          }
          std::string_view l = trimView(raw);
          if (l.empty() || l[0] == '#') { bodyEnd = pos; continue; }
          if (isLoopTerminator(l)) { if (saved < n) pos = saved; break; }
          bodyEnd = pos;
        }
        idx.polySeqLoops.push_back({ce, cn, cm, columns.size(), bodyStart, bodyEnd});
      }
      continue;
    }
    if (!idx.hasAtomSite && ciStartsWith(columns[0], "_atom_site.")) {
      idx.hasAtomSite = true;
      auto findCol = [&](std::string_view suffix) -> int {
        for (size_t k = 0; k < columns.size(); ++k) {
          std::string_view c = columns[k];
          size_t at = ciFind(c, "_atom_site.");
          if (at != std::string_view::npos && ciEq(c.substr(at + 11), suffix)) return (int)k;
        }
        return -1;
      };
      idx.cModel = findCol("pdbx_PDB_model_num");
      idx.cIns = findCol("pdbx_PDB_ins_code");
      idx.cAlt = findCol("label_alt_id");
      idx.cGroup = findCol("group_PDB");
      idx.cAuthAtom = findCol("auth_atom_id");
      idx.cLabelAtom = findCol("label_atom_id");
      idx.cAuthComp = findCol("auth_comp_id");
      idx.cLabelComp = findCol("label_comp_id");
      idx.cAuthAsym = findCol("auth_asym_id");
      idx.cLabelAsym = findCol("label_asym_id");
      idx.cEntity = findCol("label_entity_id");
      idx.cLabelSeq = findCol("label_seq_id");
      idx.cAuthSeq = findCol("auth_seq_id");
      idx.cX = findCol("Cartn_x");
      idx.cY = findCol("Cartn_y");
      idx.cZ = findCol("Cartn_z");
      idx.cOcc = findCol("occupancy");
      idx.ncols = columns.size();
      idx.atomRowsStart = pos;
      idx.atomRowsEnd = pos;
      bool haveFirst = false;
      std::string_view firstModel;
      std::string lastChain;
      bool hasLastChain = false;
      std::vector<std::pair<size_t, size_t>>* lastVec = nullptr;
      const int cCh = idx.cAuthAsym >= 0 ? idx.cAuthAsym : idx.cLabelAsym;
      const int cMod = idx.cModel;
      bool sawSemicolon = false;
      while (pos <= n) {
        const size_t rowStart = pos;
        std::string_view raw = nextRawLine(tv, pos);
        if (!raw.empty() && raw[0] == ';') {
          sawSemicolon = true;
          idx.atomMultiline = true;
          skipTextField(tv, pos);
          continue;
        }
        size_t lead = 0;
        while (lead < raw.size() && isAsciiWs((unsigned char)raw[lead])) ++lead;
        const std::string_view l = raw.substr(lead);
        if (l.empty() || l[0] == '#') continue;
        if (isLoopTerminator(l)) { if (rowStart < n) pos = rowStart; break; }
        size_t rc = 0;
        std::string_view ch, model;
        bool fastOk = false;
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
        if (useAvx512 && l.size() >= 64) {
          fastOk = extractAtomRowKeysAvx512(l, cCh, cMod, ch, model, rc);
        } else
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
        if (useAvx2 && l.size() >= 32) {
          fastOk = extractAtomRowKeysAvx2(l, cCh, cMod, ch, model, rc);
        } else
#elif LF_TEMPLATES_ARM_NEON
        if (l.size() >= 16) {
          fastOk = extractAtomRowKeysNeon(l, cCh, cMod, ch, model, rc);
        } else
#endif
        {
          fastOk = extractAtomRowKeysScalar(l, cCh, cMod, ch, model, rc);
        }
        if (!fastOk) {
          splitFields(trimView(l), rowFallback);
          rc = rowFallback.size();
          if (rc > 0 && rc != idx.ncols) idx.atomMultiline = true;
          if (rc < idx.ncols) continue;
          auto pickPresentRow = [&](int col, std::string_view fb) -> std::string_view {
            if (col < 0) return fb;
            std::string_view v = rowFallback[(size_t)col];
            return v.empty() || v == "." || v == "?" ? fb : v;
          };
          ch = pickPresentRow(idx.cAuthAsym, pickPresentRow(idx.cLabelAsym, "A"));
          model = cMod < 0 ? std::string_view("1") : rowFallback[(size_t)cMod];
        } else {
          if (rc > 0 && rc != idx.ncols) idx.atomMultiline = true;
          if (rc == 0 || rc < idx.ncols) continue;
          if (cCh < 0) {
            ch = std::string_view("A");
          } else if (ch.empty() || ch == "." || ch == "?") {
            if (idx.cAuthAsym >= 0 && idx.cLabelAsym >= 0) {
              splitFields(trimView(l), rowFallback);
              std::string_view lv = (size_t)idx.cLabelAsym < rowFallback.size() ? rowFallback[(size_t)idx.cLabelAsym] : std::string_view();
              ch = (lv.empty() || lv == "." || lv == "?") ? std::string_view("A") : lv;
            } else {
              ch = std::string_view("A");
            }
          }
          if (cMod < 0) model = std::string_view("1");
        }
        if (!haveFirst) { firstModel = model; haveFirst = true; }
        if (model != firstModel) break;
        const size_t rowEnd = std::min(pos, n);
        idx.atomRowsEnd = rowEnd;
        if (hasLastChain && ch == lastChain) {
          lastVec->back().second = rowEnd;
        } else {
          lastChain.assign(ch);
          hasLastChain = true;
          lastVec = &idx.chainSpans[lastChain];
          if (!lastVec->empty() && lastVec->back().second == rowStart) lastVec->back().second = rowEnd;
          else lastVec->emplace_back(rowStart, rowEnd);
        }
      }
      if (sawSemicolon) pos = idx.atomRowsStart;
    }
  }
  return idx;
}

inline std::map<std::string, std::vector<std::pair<int, std::string>>> parseCifPolySeqFromIndex(
    std::string_view tv, const CifDocIndex& idx) {
  std::map<std::string, std::vector<std::pair<int, std::string>>> out;
  if (idx.polySeqLoops.empty()) return out;
  std::string_view rowBuf[64];
  std::vector<std::string_view> rowFallback;
  rowFallback.reserve(16);
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#else
  const bool useAvx2 = false;
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = useAvx2 && detail::hasAvx512BwVlPopcnt();
#else
  const bool useAvx512 = false;
#endif
  for (const auto& lp : idx.polySeqLoops) {
    size_t pos = lp.bodyStart;
    const size_t end = std::min(lp.bodyEnd, tv.size());
    parsePolySeqLoopBody(tv, pos, end, true, lp.ce, lp.cn, lp.cm, lp.ncols, rowBuf, rowFallback, useAvx2, out, useAvx512);
  }
  return out;
}
}  // namespace cif_detail

inline TemplateStructure residuesFromCifWithIndex(
    std::string_view tv, const cif_detail::CifDocIndex& idx, const std::string* chain,
    const TemplatePolicy& policy,
    const std::map<std::string, std::vector<std::pair<int, std::string>>>* preParsedPolySeq = nullptr) {
  auto isLabelledVal = [](double v) {
    return std::isfinite(v) && std::floor(v) == v && std::fabs(v) < INT_MAX;
  };
  const bool hasPolySeq = idx.hasPolySeq;
  // Predicate-pushdown single-pass _atom_site scanner: skips non-target chains before float parsing or string alloc.
  struct AtomRef {
    std::string_view name, altLoc, comp, lch, entity, auth, iCode, label;
    double x, y, z, occ;
    int labelSeq;
    bool hasLabel;
  };
  std::vector<AtomRef> atoms;
  std::vector<CifAtom> multilineAtoms;
  std::unordered_map<std::string, int> wantedRank;
  std::unordered_map<std::string_view, std::unordered_map<std::string, int>> earlyRank;
  bool haveWanted = chain != nullptr;
  std::string_view wantedSv = chain ? std::string_view(*chain) : std::string_view();
  bool anyAltLoc = false;

  auto buildKey = [](std::string& dst, std::string_view lch, std::string_view label,
                     std::string_view auth, std::string_view iCode) {
    dst.clear();
    if (label.empty() || label == "." || label == "?") {
      dst.push_back('A'); dst.append(auth); dst.push_back('\0'); dst.append(iCode);
    } else {
      dst.push_back('L'); dst.append(lch); dst.push_back('\0'); dst.append(label);
    }
  };
  std::string keyBuf, lastRankKey, tmpRes;
  int lastRankVal = 0;
  bool hasLastRank = false;
  std::string_view lastRankLch, lastRankLabel, lastRankAuth, lastRankICode;
  std::string_view rowBuf[64];
  std::vector<std::string_view> rowFallback;
  rowFallback.reserve(32);
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#else
  const bool useAvx2 = false;
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = useAvx2 && detail::hasAvx512BwVlPopcnt();
#else
  const bool useAvx512 = false;
#endif

  if (idx.hasAtomSite && idx.atomMultiline) {
    multilineAtoms = parseCifAtoms(std::string(tv.substr(idx.blockStart, idx.blockEnd - idx.blockStart)));
    atoms.reserve(multilineAtoms.size());
    for (const auto& fa : multilineAtoms) {
      const std::string_view ch(fa.chain);
      if (haveWanted && ch != wantedSv) continue;
      std::string_view lch(fa.labelChain);
      std::string_view label("."), auth(fa.number), iCode;
      if (!fa.key.empty()) {
        const size_t nul = fa.key.find('\0');
        if (nul != std::string::npos) {
          if (fa.key[0] == 'A') {
            auth = std::string_view(fa.key).substr(1, nul - 1);
            iCode = std::string_view(fa.key).substr(nul + 1);
            label = ".";
          } else if (fa.key[0] == 'L') {
            lch = std::string_view(fa.key).substr(1, nul - 1);
            label = std::string_view(fa.key).substr(nul + 1);
          }
        }
      }
      double lseq = fa.labelSeq;
      const bool lab = isLabelledVal(lseq);
      if (!hasPolySeq && lab) {
        if (haveWanted) {
          auto [it, ins] = wantedRank.emplace(fa.key, (int)wantedRank.size() + 1);
          lseq = it->second;
        } else {
          auto& r = earlyRank[ch];
          lseq = r.emplace(fa.key, (int)r.size() + 1).first->second;
        }
      }
      if (fa.hetero) {
        if (fa.resName != "MSE" && !(keepsHetero(fa.resName) && lab)) continue;
      }
      if (!std::isfinite(fa.x) || !std::isfinite(fa.y) || !std::isfinite(fa.z) ||
          !std::isfinite((float)fa.x) || !std::isfinite((float)fa.y) || !std::isfinite((float)fa.z))
        continue;
      if (!haveWanted) {
        haveWanted = true;
        wantedSv = ch;
        if (!hasPolySeq) {
          auto it = earlyRank.find(ch);
          if (it != earlyRank.end()) wantedRank = std::move(it->second);
          earlyRank.clear();
        }
      }
      if (!fa.altLoc.empty()) anyAltLoc = true;
      atoms.push_back({fa.name, fa.altLoc, fa.resName, lch, fa.entity,
                       auth, iCode, label, fa.x, fa.y, fa.z, fa.occupancy, lab ? (int)lseq : 0, lab});
    }
  } else if (idx.hasAtomSite) {
    const int cIns = idx.cIns, cAlt = idx.cAlt, cGroup = idx.cGroup;
    const int cAuthAtom = idx.cAuthAtom, cLabelAtom = idx.cLabelAtom;
    const int cAuthComp = idx.cAuthComp, cLabelComp = idx.cLabelComp;
    const int cAuthAsym = idx.cAuthAsym, cLabelAsym = idx.cLabelAsym;
    const int cEntity = idx.cEntity, cLabelSeq = idx.cLabelSeq, cAuthSeq = idx.cAuthSeq;
    const int cX = idx.cX, cY = idx.cY, cZ = idx.cZ, cOcc = idx.cOcc;
    const size_t ncols = idx.ncols;

    auto processSpan = [&](size_t spanBeg, size_t spanEnd) {
      size_t pos = spanBeg;
      while (pos < spanEnd) {
        std::string_view line = cif_detail::nextLine(tv, pos);
        if (line.empty() || line[0] == '#') continue;
        if (cif_detail::isLoopTerminator(line)) break;
        size_t rc = 0;
        const std::string_view* row = cif_detail::splitFieldsRow(line, rowBuf, 64, rowFallback, rc, useAvx2, useAvx512);
        if (rc == 0 || rc < ncols) continue;
        auto pick = [&](int col, std::string_view fb) -> std::string_view { return col < 0 ? fb : row[col]; };
        auto pickPresent = [&](int col, std::string_view fb) -> std::string_view {
          if (col < 0) return fb;
          std::string_view v = row[col];
          return v.empty() || v == "." || v == "?" ? fb : v;
        };
        const std::string_view ch = pickPresent(cAuthAsym, pickPresent(cLabelAsym, "A"));
        if (haveWanted && ch != wantedSv) continue;
        const std::string_view lch = pickPresent(cLabelAsym, ch);
        const std::string_view label = pick(cLabelSeq, ".");
        const std::string_view auth = pickPresent(cAuthSeq, pickPresent(cLabelSeq, ""));
        std::string_view iCode = pick(cIns, "");
        if (iCode == "." || iCode == "?") iCode = "";
        double lseq = cif_detail::parseInt(label);
        const bool lab = isLabelledVal(lseq);
        // (AF3 counts unresolved residues only where the file lists its sequence; otherwise a chain's i-th residue is its number i.
        // Every residue the file lists counts, before the filter below: AlphaFold 3 reads an ACE cap as the chain's residue 0, 'X')
        if (!hasPolySeq && lab) {
          if (haveWanted && hasLastRank && lch == lastRankLch && label == lastRankLabel &&
              auth == lastRankAuth && iCode == lastRankICode) {
            lseq = lastRankVal;
          } else {
            buildKey(keyBuf, lch, label, auth, iCode);
            if (haveWanted) {
              if (hasLastRank && keyBuf == lastRankKey) {
                lseq = lastRankVal;
              } else {
                auto [it, ins] = wantedRank.emplace(keyBuf, (int)wantedRank.size() + 1);
                lseq = it->second;
                lastRankKey = keyBuf;
                lastRankVal = it->second;
                hasLastRank = true;
              }
              lastRankLch = lch; lastRankLabel = label; lastRankAuth = auth; lastRankICode = iCode;
            } else {
              auto& r = earlyRank[ch];
              lseq = r.emplace(keyBuf, (int)r.size() + 1).first->second;
            }
          }
        }
        const bool hetero = pick(cGroup, "ATOM") == "HETATM";
        const std::string_view comp = pickPresent(cAuthComp, pickPresent(cLabelComp, ""));
        if (hetero) {
          tmpRes.assign(comp);
          for (char& c : tmpRes) c = (char)cif_detail::toUpperAscii((unsigned char)c);
          if (tmpRes != "MSE" && !(keepsHetero(tmpRes) && lab)) continue;
        }
        // (an atom at occupancy 0 is still an atom of the template, as AlphaFold 3 has it: its template atom mask is 1 for every
        // atom present and occupancy is only recorded beside it (structure.py to_res_arrays). Occupancy only chooses between
        // alternate locations below. colabfold-cpp#3: a template whose atoms were all 0.00 aborted the whole job.)
        // A present atom needs three coordinates that stay finite in the float template slot.
        const double x = cif_detail::parseCifOptionalDouble(pick(cX, "?"), "Cartn_x");
        const double y = cif_detail::parseCifOptionalDouble(pick(cY, "?"), "Cartn_y");
        const double z = cif_detail::parseCifOptionalDouble(pick(cZ, "?"), "Cartn_z");
        const double rawOcc = cif_detail::parseCifOptionalDouble(pick(cOcc, "1"), "occupancy");
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            !std::isfinite((float)x) || !std::isfinite((float)y) || !std::isfinite((float)z))
          continue;
        if (!haveWanted) {
          haveWanted = true;
          wantedSv = ch;
          if (!hasPolySeq) {
            auto it = earlyRank.find(ch);
            if (it != earlyRank.end()) wantedRank = std::move(it->second);
            earlyRank.clear();
          }
        }
        std::string_view altLoc = pick(cAlt, "");
        if (altLoc == "." || altLoc == "?") altLoc = {};
        if (!altLoc.empty()) anyAltLoc = true;
        const double occ = std::isnan(rawOcc) || rawOcc == 0 ? 0 : rawOcc;
        atoms.push_back({pick(cAuthAtom, pick(cLabelAtom, "")), altLoc, comp, lch, pick(cEntity, ""),
                         auth, iCode, label, x, y, z, occ, lab ? (int)lseq : 0, lab});
      }
    };

    if (haveWanted) {
      auto it = idx.chainSpans.find(*chain);
      if (it != idx.chainSpans.end()) {
        size_t totalBytes = 0;
        for (const auto& sp : it->second) totalBytes += sp.second - sp.first;
        atoms.reserve(std::min<size_t>(totalBytes / 64 + 16, 262144));
        for (const auto& sp : it->second) processSpan(sp.first, sp.second);
      }
    } else {
      // Unspecified chain: scan until first valid atom locks wantedSv, then jump directly across that chain's spans.
      size_t pos = idx.atomRowsStart;
      const size_t end = idx.atomRowsEnd;
      while (pos < end && !haveWanted) {
        const void* nl = std::memchr(tv.data() + pos, '\n', end - pos);
        const size_t lineEnd = nl ? (size_t)((const char*)nl - tv.data()) + 1 : end;
        processSpan(pos, lineEnd);
        pos = lineEnd;
      }
      if (haveWanted && pos < end) {
        auto it = idx.chainSpans.find(std::string(wantedSv));
        if (it != idx.chainSpans.end()) {
          for (const auto& sp : it->second) {
            if (sp.second <= pos) continue;
            processSpan(std::max(sp.first, pos), sp.second);
          }
        }
      }
    }
  }

  TemplateStructure s;
  const bool hasWanted = chain != nullptr || !atoms.empty();
  const std::string wanted = chain ? *chain : (haveWanted ? std::string(wantedSv) : std::string());
  if (!hasPolySeq) {
    if (haveWanted) s.counted = (int)wantedRank.size();
    else {
      auto it = earlyRank.find(wanted);
      s.counted = it != earlyRank.end() ? (int)it->second.size() : 0;
    }
  }
  std::map<std::string, std::string> keep;
  if (anyAltLoc) {
    std::vector<AltAtom> alts;
    for (const auto& a : atoms) {
      if (a.altLoc.empty()) continue;
      buildKey(keyBuf, a.lch, a.label, a.auth, a.iCode);
      alts.push_back({keyBuf, std::string(a.altLoc), a.occ});
    }
    keep = chosenAltLocs(alts, policy.altlocFirst);
  }
  std::unordered_map<std::string, size_t> index;
  index.reserve(atoms.size() / 6 + 16);
  s.residues.reserve(atoms.size() / 7 + 8);
  struct Part { std::string chain, entity; std::vector<size_t> residues; };
  std::vector<Part> parts;
  std::string lastKey;
  std::string_view lastLch, lastLabel, lastAuth, lastICode;
  size_t lastResIdx = 0;
  bool hasLastKey = false;
  for (const auto& a : atoms) {
    const bool sameAsLast = hasLastKey && a.lch == lastLch && a.label == lastLabel &&
                            a.auth == lastAuth && a.iCode == lastICode;
    if (!a.altLoc.empty()) {
      if (!sameAsLast) buildKey(keyBuf, a.lch, a.label, a.auth, a.iCode);
      auto k = keep.find(sameAsLast ? lastKey : keyBuf);
      if (k == keep.end() || k->second != a.altLoc) continue;
    }
    size_t resIdx;
    if (sameAsLast) {
      resIdx = lastResIdx;
    } else {
      if (a.altLoc.empty()) buildKey(keyBuf, a.lch, a.label, a.auth, a.iCode);
      if (hasLastKey && keyBuf == lastKey) {
        resIdx = lastResIdx;
      } else {
        auto [it, inserted] = index.emplace(keyBuf, s.residues.size());
        if (inserted) {
          TemplateResidue nr;
          nr.number.reserve(a.auth.size() + a.iCode.size());
          nr.number.assign(a.auth);
          nr.number.append(a.iCode);
          nr.hasLabel = a.hasLabel;
          nr.labelSeq = a.labelSeq;
          nr.resName.assign(a.comp);
          for (char& c : nr.resName) c = (char)cif_detail::toUpperAscii((unsigned char)c);
          nr.code = residueCode(nr.resName);
          nr.atoms.reserve(10);
          s.residues.push_back(std::move(nr));
          auto part = std::find_if(parts.begin(), parts.end(), [&](const Part& p) { return p.chain == a.lch; });
          if (part == parts.end()) { parts.push_back({std::string(a.lch), std::string(a.entity), {}}); part = parts.end() - 1; }
          part->residues.push_back(it->second);
        }
        resIdx = it->second;
        lastKey = keyBuf;
        lastResIdx = resIdx;
        hasLastKey = true;
      }
      lastLch = a.lch; lastLabel = a.label; lastAuth = a.auth; lastICode = a.iCode;
    }
    auto& r = s.residues[resIdx];
    bool dup = false;
    for (const auto& e : r.atoms) if (e.first == a.name) { dup = true; break; }
    if (!dup) r.atoms.push_back({std::string(a.name), {a.x, a.y, a.z}});
  }
  for (auto& r : s.residues) finishResidue(r, policy.arginines);
  // templateIndices address one author chain. If it spans several label chains, append
  // their sequences in encounter order so a second label 1 cannot overwrite the first.
  const bool expand = policy.seqres && std::all_of(s.residues.begin(), s.residues.end(),
                                                   [](const TemplateResidue& r) { return r.hasLabel; });
  if (!s.counted && !parts.empty() && (expand || policy.boltzOffsets || parts.size() > 1)) {
    std::map<std::string, std::vector<std::pair<int, std::string>>> localSeq;
    const auto* seqPtr = preParsedPolySeq;
    if (!seqPtr) {
      localSeq = cif_detail::parseCifPolySeqFromIndex(tv, idx);
      seqPtr = &localSeq;
    }
    std::vector<std::pair<int, std::string>> full;
    int offset = 0;
    for (const auto& part : parts) {
      int end = offset;
      auto position = [&](int num) {
        if (num > INT_MAX - offset) throw std::runtime_error("template residue index out of range");
        end = std::max(end, offset + num);
        return offset + num;
      };
      for (size_t i : part.residues) {
        auto& r = s.residues[i];
        if (r.hasLabel) r.labelSeq = position(r.labelSeq);
      }
      if (!part.entity.empty()) {
        auto it = seqPtr->find(part.entity);
        if (it != seqPtr->end())
          for (const auto& [num, mon] : it->second) full.emplace_back(position(num), mon);
      }
      offset = end;
    }
    // AF3 keeps unresolved positions with their restype and no atoms.
    if (expand && !full.empty()) {
      std::unordered_set<int> have;
      have.reserve(s.residues.size() * 2 + 8);
      for (const auto& r : s.residues) have.insert(r.labelSeq);
      for (const auto& [num, mon] : full) {
        if (have.count(num)) continue;
        TemplateResidue nr;
        nr.number = "seqres:" + std::to_string(num);
        nr.hasLabel = true; nr.labelSeq = num;
        nr.code = residueCode(mon); nr.resName = mon;
        s.residues.push_back(std::move(nr));
      }
      std::stable_sort(s.residues.begin(), s.residues.end(),
                       [](const TemplateResidue& a, const TemplateResidue& b) { return a.labelSeq < b.labelSeq; });
    }
    // Boltz-2 aligns the resolved residues to the full sequence in boltzTemplateMap.
    if (policy.boltzOffsets && !full.empty()) {
      s.hasFullSequence = true;
      s.fullSequence.reserve(full.size());
      for (const auto& mon : full) s.fullSequence.push_back(mon.second);
    }
  }
  s.hasChain = hasWanted;
  s.chain = wanted;
  s.sequence.reserve(s.residues.size());
  for (const auto& r : s.residues) s.sequence += r.code;
  return s;
}

inline TemplateStructure residuesFromCif(const std::string& text, const std::string* chain, const TemplatePolicy& policy = {});
inline TemplateStructure chainResidues(const std::string& text, const std::string* chain, const TemplatePolicy& policy);
inline std::vector<std::string> pdbSeqres(const std::string& text, const std::string& chain);
inline bool looksLikeCif(const std::string& text);

namespace template_cache_detail {

inline constexpr size_t kMaxCachedDocBytes = 32u * 1024u * 1024u;
inline constexpr size_t kMaxCacheTotalBytes = 64u * 1024u * 1024u;
inline constexpr size_t kMaxCachedDocs = 16u;
inline constexpr size_t kMaxCachedFiles = 16u;
inline constexpr size_t kMaxStructuresPerDoc = 64u;
inline constexpr size_t kMaxAlignmentsPerDoc = 64u;

inline uint64_t rotl64(uint64_t x, int r) noexcept { return (x << r) | (x >> (64 - r)); }

inline std::pair<uint64_t, uint64_t> hashContent128(const char* data, size_t n) noexcept {
  constexpr uint64_t k1 = 0x9e3779b97f4a7c15ULL;
  constexpr uint64_t k2 = 0xbf58476d1ce4e5b9ULL;
  constexpr uint64_t k3 = 0x94d049bb133111ebULL;
  constexpr uint64_t k4 = 0xc2b2ae3d27d4eb4fULL;
  uint64_t v0 = k1 ^ ((uint64_t)n * k2);
  uint64_t v1 = k2 ^ ((uint64_t)n * k3);
  uint64_t v2 = k3 ^ ((uint64_t)n * k4);
  uint64_t v3 = k4 ^ ((uint64_t)n * k1);
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    std::memcpy(&a0, data + i, 8);
    std::memcpy(&a1, data + i + 8, 8);
    std::memcpy(&a2, data + i + 16, 8);
    std::memcpy(&a3, data + i + 24, 8);
    v0 = rotl64(v0 ^ a0, 27) * k1;
    v1 = rotl64(v1 ^ a1, 31) * k2;
    v2 = rotl64(v2 ^ a2, 29) * k3;
    v3 = rotl64(v3 ^ a3, 23) * k4;
  }
  for (; i + 8 <= n; i += 8) {
    uint64_t a = 0;
    std::memcpy(&a, data + i, 8);
    v0 = rotl64(v0 ^ a, 27) * k1;
  }
  if (i < n) {
    uint64_t tail = 0;
    std::memcpy(&tail, data + i, n - i);
    v1 = rotl64(v1 ^ tail, 31) * k2;
  }
  uint64_t h1 = (v0 ^ rotl64(v2, 17)) + (v1 ^ rotl64(v3, 41));
  uint64_t h2 = (v1 ^ rotl64(v3, 19)) + (v2 ^ rotl64(v0, 37));
  h1 ^= h1 >> 30; h1 *= k2; h1 ^= h1 >> 27; h1 *= k3; h1 ^= h1 >> 31;
  h2 ^= h2 >> 30; h2 *= k3; h2 ^= h2 >> 27; h2 *= k2; h2 ^= h2 >> 31;
  return {h1, h2};
}

struct StructKey {
  bool hasChain = false;
  std::string chain;
  uint8_t flags = 0;
  bool operator==(const StructKey& o) const noexcept {
    return hasChain == o.hasChain && flags == o.flags && chain == o.chain;
  }
};
struct StructKeyHash {
  size_t operator()(const StructKey& k) const noexcept {
    size_t h = std::hash<std::string>{}(k.chain);
    h ^= (size_t)k.flags * 0x9e3779b97f4a7c15ULL + (size_t)k.hasChain * 0xbf58476d1ce4e5b9ULL;
    return h;
  }
};
inline StructKey makeStructKey(const std::string* chain, const TemplatePolicy& p, bool isCif) {
  StructKey k;
  k.hasChain = chain != nullptr;
  if (chain) k.chain = *chain;
  k.flags = (uint8_t)((p.altlocFirst ? 1u : 0u) | (p.arginines ? 2u : 0u) |
                      (p.seqres ? 4u : 0u) | (p.boltzOffsets ? 8u : 0u) | (isCif ? 16u : 0u));
  return k;
}

struct AlignKey {
  StructKey sk;
  bool boltzOffsets = false;
  std::string query;
  bool operator==(const AlignKey& o) const noexcept {
    return boltzOffsets == o.boltzOffsets && sk == o.sk && query == o.query;
  }
};
struct AlignKeyHash {
  size_t operator()(const AlignKey& k) const noexcept {
    size_t h = StructKeyHash{}(k.sk);
    h ^= std::hash<std::string>{}(k.query) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (size_t)k.boltzOffsets * 0xbf58476d1ce4e5b9ULL;
    return h;
  }
};
struct CachedAlign {
  bool dropped = false;
  std::shared_ptr<const std::vector<std::pair<int, int>>> pairs;
};

using PolySeqMap = std::map<std::string, std::vector<std::pair<int, std::string>>>;

inline size_t satAdd(size_t a, size_t b) noexcept {
  return (b > std::numeric_limits<size_t>::max() - a) ? std::numeric_limits<size_t>::max() : (a + b);
}
inline size_t satMul(size_t a, size_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  return (a > std::numeric_limits<size_t>::max() / b) ? std::numeric_limits<size_t>::max() : (a * b);
}
inline size_t stringHeapBytes(const std::string& s) noexcept {
  const size_t cap = s.capacity();
  return cap > 15u ? satAdd(cap, 1u) : 0u;
}
inline size_t estimateCifIndexBytes(const cif_detail::CifDocIndex& idx) noexcept {
  size_t b = sizeof(cif_detail::CifDocIndex);
  b = satAdd(b, satMul(idx.polySeqLoops.capacity(), sizeof(cif_detail::PolySeqLoopSpan)));
  b = satAdd(b, satMul(idx.chainSpans.bucket_count(), sizeof(void*)));
  for (const auto& [ch, spans] : idx.chainSpans) {
    b = satAdd(b, sizeof(void*) * 2u + sizeof(std::string) + sizeof(spans));
    b = satAdd(b, stringHeapBytes(ch));
    b = satAdd(b, satMul(spans.capacity(), sizeof(std::pair<size_t, size_t>)));
  }
  return b;
}
inline size_t estimatePolySeqBytes(const PolySeqMap& poly) noexcept {
  size_t b = sizeof(PolySeqMap);
  for (const auto& [ent, vec] : poly) {
    b = satAdd(b, sizeof(void*) * 4u + sizeof(std::string) + sizeof(vec));
    b = satAdd(b, stringHeapBytes(ent));
    b = satAdd(b, satMul(vec.capacity(), sizeof(std::pair<int, std::string>)));
    for (const auto& [num, mon] : vec) {
      (void)num;
      b = satAdd(b, stringHeapBytes(mon));
    }
  }
  return b;
}
inline size_t estimateStructureBytes(const StructKey& sk, const TemplateStructure& s) noexcept {
  size_t b = sizeof(void*) * 2u + sizeof(StructKey) + stringHeapBytes(sk.chain) +
             sizeof(std::shared_ptr<const TemplateStructure>) + sizeof(TemplateStructure);
  b = satAdd(b, stringHeapBytes(s.chain));
  b = satAdd(b, stringHeapBytes(s.sequence));
  b = satAdd(b, satMul(s.fullSequence.capacity(), sizeof(std::string)));
  for (const auto& fs : s.fullSequence) b = satAdd(b, stringHeapBytes(fs));
  b = satAdd(b, satMul(s.residues.capacity(), sizeof(TemplateResidue)));
  for (const auto& r : s.residues) {
    b = satAdd(b, stringHeapBytes(r.number));
    b = satAdd(b, stringHeapBytes(r.resName));
    b = satAdd(b, satMul(r.atoms.capacity(), sizeof(std::pair<std::string, std::array<double, 3>>)));
    for (const auto& [aname, coords] : r.atoms) {
      (void)coords;
      b = satAdd(b, stringHeapBytes(aname));
    }
  }
  return b;
}
inline size_t estimateAlignBytes(const AlignKey& ak, const CachedAlign& ca) noexcept {
  size_t b = sizeof(void*) * 2u + sizeof(AlignKey) + stringHeapBytes(ak.sk.chain) +
             stringHeapBytes(ak.query) + sizeof(CachedAlign);
  if (ca.pairs) {
    b = satAdd(b, sizeof(std::vector<std::pair<int, int>>));
    b = satAdd(b, satMul(ca.pairs->capacity(), sizeof(std::pair<int, int>)));
  }
  return b;
}

inline void evictFileCacheText(const std::shared_ptr<const std::string>& text);

struct CachedDoc {
  std::shared_ptr<const std::string> text;
  size_t size = 0;
  uint64_t h1 = 0, h2 = 0;
  uint64_t lastUse = 0;
  size_t accountedBytes = 0;  // guarded only by DocCacheState::mu
  bool inCache = false;       // guarded only by DocCacheState::mu

  std::mutex indexMu;
  std::mutex polySeqMu;
  std::mutex mu;

  bool isCifKnown = false;
  bool isCif = false;
  std::shared_ptr<const cif_detail::CifDocIndex> cifIndex;
  std::shared_ptr<const PolySeqMap> polySeq;
  std::unordered_map<StructKey, std::shared_ptr<const TemplateStructure>, StructKeyHash> structures;
  std::unordered_map<AlignKey, CachedAlign, AlignKeyHash> alignments;
};

struct DocCacheState {
  std::mutex mu;
  std::vector<std::shared_ptr<CachedDoc>> docs;
  size_t totalBytes = 0;
  uint64_t tick = 0;

  std::shared_ptr<CachedDoc> getOrCreate(const std::string& text,
                                         const std::shared_ptr<const std::string>& sharedOwner) {
    const size_t n = text.size();
    if (n > kMaxCachedDocBytes) return nullptr;
    const size_t initBytes = satAdd(sizeof(CachedDoc) + sizeof(std::string), n);
    if (initBytes > kMaxCacheTotalBytes) return nullptr;
    // O(1) pointer fast-path when caller passes a Tier-1 cached immutable shared_ptr<const std::string>.
    if (sharedOwner) {
      std::lock_guard<std::mutex> lk(mu);
      for (const auto& d : docs) {
        if (d->text.get() == sharedOwner.get()) {
          d->lastUse = ++tick;
          return d;
        }
      }
    }
    const auto [h1, h2] = hashContent128(text.data(), n);
    std::shared_ptr<CachedDoc> created;
    std::vector<std::shared_ptr<const std::string>> evictedTexts;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (const auto& d : docs) {
        if (d->size == n && d->h1 == h1 && d->h2 == h2 &&
            (d->text->data() == text.data() || n == 0 || std::memcmp(d->text->data(), text.data(), n) == 0)) {
          d->lastUse = ++tick;
          return d;
        }
      }
      while (!docs.empty() && (docs.size() >= kMaxCachedDocs || totalBytes > kMaxCacheTotalBytes - initBytes)) {
        size_t victim = 0;
        for (size_t i = 1; i < docs.size(); ++i)
          if (docs[i]->lastUse < docs[victim]->lastUse) victim = i;
        totalBytes = (totalBytes >= docs[victim]->accountedBytes) ? (totalBytes - docs[victim]->accountedBytes) : 0;
        docs[victim]->inCache = false;
        evictedTexts.push_back(docs[victim]->text);
        docs.erase(docs.begin() + (ptrdiff_t)victim);
      }
      created = std::make_shared<CachedDoc>();
      created->text = sharedOwner ? sharedOwner : std::make_shared<const std::string>(text);
      created->size = n;
      created->h1 = h1;
      created->h2 = h2;
      created->lastUse = ++tick;
      created->accountedBytes = initBytes;
      created->inCache = true;
      totalBytes += initBytes;
      docs.push_back(created);
    }
    for (const auto& t : evictedTexts) evictFileCacheText(t);
    return created;
  }

  // Account newly cached index, polySeq, structure, or alignment bytes and evict LRU docs to stay within kMaxCacheTotalBytes.
  void accountGrowth(const std::shared_ptr<CachedDoc>& doc, size_t deltaBytes) {
    if (!doc || deltaBytes == 0) return;
    std::vector<std::shared_ptr<const std::string>> evictedTexts;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!doc->inCache) return;
      const size_t maxAdd = std::numeric_limits<size_t>::max() - totalBytes;
      const size_t add = std::min(deltaBytes, maxAdd);
      doc->accountedBytes += add;
      totalBytes += add;
      doc->lastUse = ++tick;
      while (!docs.empty() && totalBytes > kMaxCacheTotalBytes) {
        size_t victim = docs.size();
        for (size_t i = 0; i < docs.size(); ++i) {
          if (docs[i].get() == doc.get()) continue;
          if (victim == docs.size() || docs[i]->lastUse < docs[victim]->lastUse) victim = i;
        }
        if (victim == docs.size()) victim = 0;
        totalBytes = (totalBytes >= docs[victim]->accountedBytes) ? (totalBytes - docs[victim]->accountedBytes) : 0;
        docs[victim]->inCache = false;
        evictedTexts.push_back(docs[victim]->text);
        docs.erase(docs.begin() + (ptrdiff_t)victim);
      }
    }
    for (const auto& t : evictedTexts) evictFileCacheText(t);
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu);
    for (auto& d : docs) d->inCache = false;
    docs.clear();
    totalBytes = 0;
  }
};

inline DocCacheState& docCache() {
  static DocCacheState state;
  return state;
}

inline bool ensureIsCif(const std::shared_ptr<CachedDoc>& doc) {
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->isCifKnown) return doc->isCif;
  }
  const bool cif = looksLikeCif(*doc->text);
  if (cif) cif_detail::checkTemplateCif(*doc->text);
  std::lock_guard<std::mutex> lk(doc->mu);
  doc->isCif = cif;
  doc->isCifKnown = true;
  return cif;
}

inline std::shared_ptr<const cif_detail::CifDocIndex> ensureCifIndex(const std::shared_ptr<CachedDoc>& doc) {
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->cifIndex) return doc->cifIndex;
  }
  std::lock_guard<std::mutex> ilk(doc->indexMu);
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->cifIndex) return doc->cifIndex;
  }
  auto built = std::make_shared<const cif_detail::CifDocIndex>(cif_detail::scanCifDocIndex(*doc->text));
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (!doc->cifIndex) {
      doc->cifIndex = built;
      inserted = true;
    } else {
      built = doc->cifIndex;
    }
  }
  if (inserted) docCache().accountGrowth(doc, estimateCifIndexBytes(*built));
  return built;
}

inline std::shared_ptr<const PolySeqMap> ensurePolySeq(const std::shared_ptr<CachedDoc>& doc,
                                                       const cif_detail::CifDocIndex& idx) {
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->polySeq) return doc->polySeq;
  }
  std::lock_guard<std::mutex> plk(doc->polySeqMu);
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->polySeq) return doc->polySeq;
  }
  auto built = std::make_shared<const PolySeqMap>(cif_detail::parseCifPolySeqFromIndex(*doc->text, idx));
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (!doc->polySeq) {
      doc->polySeq = built;
      inserted = true;
    } else {
      built = doc->polySeq;
    }
  }
  if (inserted) docCache().accountGrowth(doc, estimatePolySeqBytes(*built));
  return built;
}

inline std::shared_ptr<const TemplateStructure> getOrBuildStructure(
    const std::shared_ptr<CachedDoc>& doc, bool isCif, const std::string* chain, const TemplatePolicy& read) {
  const StructKey sk = makeStructKey(chain, read, isCif);
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    auto it = doc->structures.find(sk);
    if (it != doc->structures.end()) return it->second;
  }
  TemplateStructure s;
  if (isCif) {
    auto idx = ensureCifIndex(doc);
    std::shared_ptr<const PolySeqMap> poly;
    if (idx->hasPolySeq && !idx->polySeqLoops.empty() && (read.seqres || read.boltzOffsets)) {
      poly = ensurePolySeq(doc, *idx);
    }
    s = residuesFromCifWithIndex(*doc->text, *idx, chain, read, poly ? poly.get() : nullptr);
  } else {
    s = chainResidues(*doc->text, chain, read);
    if (read.boltzOffsets) {
      s.fullSequence = pdbSeqres(*doc->text, s.chain);
      s.hasFullSequence = true;
    }
  }
  auto sp = std::make_shared<const TemplateStructure>(std::move(s));
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->structures.size() < kMaxStructuresPerDoc) {
      auto [it, ins] = doc->structures.emplace(sk, sp);
      sp = it->second;
      inserted = ins;
    }
  }
  if (inserted) docCache().accountGrowth(doc, estimateStructureBytes(sk, *sp));
  return sp;
}

inline void cacheAlignment(const std::shared_ptr<CachedDoc>& doc, const AlignKey& ak, const CachedAlign& ca) {
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lk(doc->mu);
    if (doc->alignments.size() < kMaxAlignmentsPerDoc) {
      inserted = doc->alignments.emplace(ak, ca).second;
    }
  }
  if (inserted) docCache().accountGrowth(doc, estimateAlignBytes(ak, ca));
}

struct FileStatSig {
  uint64_t dev = 0, ino = 0, size = 0;
  int64_t mtimeSec = 0, mtimeNsec = 0;
  int64_t ctimeSec = 0, ctimeNsec = 0;
  bool operator==(const FileStatSig& o) const noexcept {
    return dev == o.dev && ino == o.ino && size == o.size &&
           mtimeSec == o.mtimeSec && mtimeNsec == o.mtimeNsec &&
           ctimeSec == o.ctimeSec && ctimeNsec == o.ctimeNsec;
  }
};

inline bool isStatAged(const FileStatSig& sig, std::time_t nowRaw) noexcept {
  if (nowRaw == (std::time_t)-1) return false;
  const int64_t nowSec = (int64_t)nowRaw;
  return (nowSec >= 2) && (sig.mtimeSec <= nowSec - 2) && (sig.ctimeSec <= nowSec - 2);
}

inline bool statRegularFile(const std::string& path, FileStatSig& sig) noexcept {
  const int savedErrno = errno;
#ifdef _WIN32
  struct __stat64 st;
  const int rc = _stat64(path.c_str(), &st);
  errno = savedErrno;
  if (rc != 0) return false;
  if ((st.st_mode & _S_IFMT) != _S_IFREG) return false;
  if (st.st_size < 0) return false;
  sig.dev = (uint64_t)st.st_dev;
  sig.ino = (uint64_t)st.st_ino;
  sig.size = (uint64_t)st.st_size;
  sig.mtimeSec = (int64_t)st.st_mtime;
  sig.mtimeNsec = 0;
  sig.ctimeSec = (int64_t)st.st_ctime;
  sig.ctimeNsec = 0;
  return true;
#else
  struct stat st;
  const int rc = ::stat(path.c_str(), &st);
  errno = savedErrno;
  if (rc != 0) return false;
  if (!S_ISREG(st.st_mode)) return false;
  if (st.st_size < 0) return false;
  sig.dev = (uint64_t)st.st_dev;
  sig.ino = (uint64_t)st.st_ino;
  sig.size = (uint64_t)st.st_size;
  sig.mtimeSec = (int64_t)st.st_mtime;
  sig.ctimeSec = (int64_t)st.st_ctime;
#if defined(__linux__)
  sig.mtimeNsec = (int64_t)st.st_mtim.tv_nsec;
  sig.ctimeNsec = (int64_t)st.st_ctim.tv_nsec;
#elif defined(__APPLE__)
  sig.mtimeNsec = (int64_t)st.st_mtimespec.tv_nsec;
  sig.ctimeNsec = (int64_t)st.st_ctimespec.tv_nsec;
#else
  sig.mtimeNsec = 0;
  sig.ctimeNsec = 0;
#endif
  return true;
#endif
}

inline bool fstatRegularFile(FILE* f, FileStatSig& sig, bool& isDir) noexcept {
  const int savedErrno = errno;
  isDir = false;
#ifdef _WIN32
  struct __stat64 st;
  const int rc = _fstat64(_fileno(f), &st);
  errno = savedErrno;
  if (rc != 0) return false;
  if ((st.st_mode & _S_IFMT) == _S_IFDIR) { isDir = true; return false; }
  if ((st.st_mode & _S_IFMT) != _S_IFREG) return false;
  if (st.st_size < 0) return false;
  sig.dev = (uint64_t)st.st_dev;
  sig.ino = (uint64_t)st.st_ino;
  sig.size = (uint64_t)st.st_size;
  sig.mtimeSec = (int64_t)st.st_mtime;
  sig.mtimeNsec = 0;
  sig.ctimeSec = (int64_t)st.st_ctime;
  sig.ctimeNsec = 0;
  return true;
#else
  struct stat st;
  const int rc = ::fstat(::fileno(f), &st);
  errno = savedErrno;
  if (rc != 0) return false;
  if (S_ISDIR(st.st_mode)) { isDir = true; return false; }
  if (!S_ISREG(st.st_mode)) return false;
  if (st.st_size < 0) return false;
  sig.dev = (uint64_t)st.st_dev;
  sig.ino = (uint64_t)st.st_ino;
  sig.size = (uint64_t)st.st_size;
  sig.mtimeSec = (int64_t)st.st_mtime;
  sig.ctimeSec = (int64_t)st.st_ctime;
#if defined(__linux__)
  sig.mtimeNsec = (int64_t)st.st_mtim.tv_nsec;
  sig.ctimeNsec = (int64_t)st.st_ctim.tv_nsec;
#elif defined(__APPLE__)
  sig.mtimeNsec = (int64_t)st.st_mtimespec.tv_nsec;
  sig.ctimeNsec = (int64_t)st.st_ctimespec.tv_nsec;
#else
  sig.mtimeNsec = 0;
  sig.ctimeNsec = 0;
#endif
  return true;
#endif
}

inline std::string readFileWithFstat(const std::string& path, FileStatSig& outSig,
                                     bool& outHasStableSig, bool& outAgedAtRead) {
  outHasStableSig = false;
  outAgedAtRead = false;
  const int savedErrno = errno;
  struct ErrnoGuard {
    int saved;
    ~ErrnoGuard() { errno = saved; }
  } errnoGuard{savedErrno};
  const std::time_t nowBeforeOpen = std::time(nullptr);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot read " + path);
  struct FileGuard {
    FILE* fp;
    ~FileGuard() { if (fp) std::fclose(fp); }
  } guard{f};
  FileStatSig preSig;
  bool isDir = false;
  const bool hasPre = fstatRegularFile(f, preSig, isDir);
  // Match stock std::ifstream + rdbuf() on directories (POSIX fopen succeeds, read yields EISDIR -> "").
  if (isDir) return {};
  std::string out;
  if (hasPre && preSig.size <= (uint64_t)out.max_size()) {
    const size_t sz = (size_t)preSig.size;
    out.resize(sz);
    size_t off = 0;
    bool shortRead = false;
    while (off < sz) {
      const size_t req = sz - off;
      const size_t got = std::fread(out.data() + off, 1, req, f);
      const int err = errno;
      off += got;
      if (got < req) {
        if (std::ferror(f)) {
          if (err == EINTR) { std::clearerr(f); continue; }
          throw std::runtime_error("cannot read " + path);
        }
        out.resize(off);
        shortRead = true;
        break;
      }
    }
    if (!shortRead) {
      char tail[4096];
      for (;;) {
        const size_t got = std::fread(tail, 1, sizeof tail, f);
        const int err = errno;
        if (got > 0) out.append(tail, got);
        if (got < sizeof tail) {
          if (std::ferror(f)) {
            if (err == EINTR) { std::clearerr(f); continue; }
            throw std::runtime_error("cannot read " + path);
          }
          break;
        }
      }
    }
  } else {
    char buf[65536];
    for (;;) {
      const size_t got = std::fread(buf, 1, sizeof buf, f);
      const int err = errno;
      if (got > 0) out.append(buf, got);
      if (got < sizeof buf) {
        if (std::ferror(f)) {
          if (err == EINTR) { std::clearerr(f); continue; }
          if (err == EISDIR) break;
          throw std::runtime_error("cannot read " + path);
        }
        break;
      }
    }
  }
  if (hasPre && out.size() <= kMaxCachedDocBytes) {
    FileStatSig postSig;
    bool postIsDir = false;
    if (fstatRegularFile(f, postSig, postIsDir) && !postIsDir &&
        postSig == preSig && postSig.size == out.size()) {
      outSig = postSig;
      outHasStableSig = true;
      // Only mark aged when the file was already >= 2 seconds old before this open/read began.
      outAgedAtRead = isStatAged(postSig, nowBeforeOpen);
    }
  }
  return out;
}

struct FileCacheEntry {
  std::string path;
  FileStatSig sig;
  std::shared_ptr<const std::string> text;
  uint64_t lastUse = 0;
  size_t bytes = 0;
  bool agedAtRead = false;
};

struct FileCacheState {
  std::mutex mu;
  std::vector<FileCacheEntry> entries;
  size_t totalBytes = 0;
  uint64_t tick = 0;

  void erasePath(const std::string& path) {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].path == path) {
        totalBytes = (totalBytes >= entries[i].bytes) ? (totalBytes - entries[i].bytes) : 0;
        entries.erase(entries.begin() + (ptrdiff_t)i);
        break;
      }
    }
  }

  void eraseByText(const std::shared_ptr<const std::string>& text) {
    if (!text) return;
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < entries.size(); ) {
      if (entries[i].text.get() == text.get()) {
        totalBytes = (totalBytes >= entries[i].bytes) ? (totalBytes - entries[i].bytes) : 0;
        entries.erase(entries.begin() + (ptrdiff_t)i);
      } else {
        ++i;
      }
    }
  }

  std::shared_ptr<const std::string> readCached(const std::string& path) {
    bool hasCached = false;
    bool cachedAgedAtRead = false;
    FileStatSig cachedSig;
    std::shared_ptr<const std::string> prevText;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (const auto& e : entries) {
        if (e.path == path) {
          hasCached = true;
          cachedAgedAtRead = e.agedAtRead;
          cachedSig = e.sig;
          prevText = e.text;
          break;
        }
      }
    }
    // Trust stat-only hit strictly when the entry was ALREADY >= 2s old when read AND current stat still matches & is aged.
    if (hasCached && cachedAgedAtRead) {
      FileStatSig curSig;
      if (statRegularFile(path, curSig) && curSig.size <= kMaxCachedDocBytes &&
          curSig == cachedSig && isStatAged(curSig, std::time(nullptr))) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
          if (e.path == path && e.agedAtRead && e.sig == curSig) {
            e.lastUse = ++tick;
            return e.text;
          }
        }
      }
    }
    FileStatSig fdSig;
    bool hasStableSig = false;
    bool agedAtRead = false;
    std::string fresh;
    try {
      fresh = readFileWithFstat(path, fdSig, hasStableSig, agedAtRead);
    } catch (...) {
      erasePath(path);
      throw;
    }
    const size_t freshSz = fresh.size();
    if (freshSz > kMaxCachedDocBytes) {
      erasePath(path);
      return std::make_shared<const std::string>(std::move(fresh));
    }
    // If freshly read bytes are identical to our cached shared_ptr, keep the existing shared_ptr so
    // DocCache gets an O(1) pointer hit (zero re-hashing, zero re-parsing, zero re-alignment).
    std::shared_ptr<const std::string> owner;
    if (prevText && prevText->size() == freshSz &&
        (freshSz == 0 || std::memcmp(prevText->data(), fresh.data(), freshSz) == 0)) {
      owner = prevText;
    } else {
      owner = std::make_shared<const std::string>(std::move(fresh));
    }
    const size_t entryBytes = satAdd(sizeof(FileCacheEntry) + sizeof(std::string) + stringHeapBytes(path), owner->size());
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].path == path) {
        totalBytes = (totalBytes >= entries[i].bytes) ? (totalBytes - entries[i].bytes) : 0;
        entries.erase(entries.begin() + (ptrdiff_t)i);
        break;
      }
    }
    // Require pre- and post-read descriptor fstat signatures to match so a concurrent overwrite cannot poison the cache.
    if (hasStableSig && entryBytes <= kMaxCacheTotalBytes) {
      while (!entries.empty() && (entries.size() >= kMaxCachedFiles || totalBytes > kMaxCacheTotalBytes - entryBytes)) {
        size_t victim = 0;
        for (size_t i = 1; i < entries.size(); ++i)
          if (entries[i].lastUse < entries[victim].lastUse) victim = i;
        totalBytes = (totalBytes >= entries[victim].bytes) ? (totalBytes - entries[victim].bytes) : 0;
        entries.erase(entries.begin() + (ptrdiff_t)victim);
      }
      totalBytes += entryBytes;
      entries.push_back({path, fdSig, owner, ++tick, entryBytes, agedAtRead});
    }
    return owner;
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu);
    entries.clear();
    totalBytes = 0;
  }
};

inline FileCacheState& fileCache() {
  static FileCacheState state;
  return state;
}

inline void evictFileCacheText(const std::shared_ptr<const std::string>& text) {
  fileCache().eraseByText(text);
}

}  // namespace template_cache_detail

// Stat-validated bounded LRU file reader for template files (preserves exact readFile errors & fresh-write safety).
inline std::shared_ptr<const std::string> readTemplateFileCached(const std::string& path) {
  return template_cache_detail::fileCache().readCached(path);
}

// Clear in-process bounded template file/structure/alignment caches (for deterministic benchmarks & tests).
inline void clearTemplateCaches() {
  template_cache_detail::fileCache().clear();
  template_cache_detail::docCache().clear();
}

inline TemplateStructure residuesFromCif(const std::string& text, const std::string* chain, const TemplatePolicy& policy) {
  if (auto doc = template_cache_detail::docCache().getOrCreate(text, nullptr)) {
    return *template_cache_detail::getOrBuildStructure(doc, true, chain, policy);
  }
  const std::string_view tv(text);
  const cif_detail::CifDocIndex idx = cif_detail::scanCifDocIndex(tv);
  return residuesFromCifWithIndex(tv, idx, chain, policy, nullptr);
}

// ---------------------------------------------------------------- the query map
inline const std::array<int8_t, 256>& blosum62Lut() {
  static const std::array<int8_t, 256> lut = [] {
    std::array<int8_t, 256> t;
    t.fill(-1);
    const char order[21] = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < 20; ++i) t[(unsigned char)order[i]] = (int8_t)i;
    return t;
  }();
  return lut;
}
inline constexpr int8_t BLOSUM62_TABLE[20][20] = {
  { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0},
  {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3},
  {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3},
  {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3},
  { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
  {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2},
  {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2},
  { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3},
  {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3},
  {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3},
  {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1},
  {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2},
  {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1},
  {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1},
  {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2},
  { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2},
  { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0},
  {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3},
  {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1},
  { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4}};
inline int blosum62(char a, char b) {
  const auto& lut = blosum62Lut();
  const int i = lut[(unsigned char)a], j = lut[(unsigned char)b];
  if (i < 0 || j < 0) return a == b ? 1 : -1;   // (a run of X still aligns to a run of UNK)
  return BLOSUM62_TABLE[i][j];
}

#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
// 32-wide AVX2 BLOSUM62 substitution row fill (bCode in -1..19, -1 maps to -1).
__attribute__((target("avx2")))
inline void fillSubRowBlosumAvx2(const int8_t* sRow, const int8_t* bCode, int m, int8_t* rowSub) {
  alignas(16) int8_t hiTbl[16] = {};
  for (int k = 0; k < 4; ++k) hiTbl[k] = sRow[16 + k];
  const __m256i vLo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sRow)));
  const __m256i vHi = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(hiTbl)));
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vNeg1 = _mm256_set1_epi8(-1);
  int j = 0;
  for (; j + 32 <= m; j += 32) {
    const __m256i vIdx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bCode + j));
    const __m256i vIsHi = _mm256_cmpgt_epi8(vIdx, v15);
    const __m256i vNeg = _mm256_cmpgt_epi8(vZero, vIdx);
    const __m256i vResLo = _mm256_shuffle_epi8(vLo, vIdx);
    const __m256i vResHi = _mm256_shuffle_epi8(vHi, _mm256_sub_epi8(vIdx, v16));
    const __m256i vRes = _mm256_blendv_epi8(_mm256_blendv_epi8(vResLo, vResHi, vIsHi), vNeg1, vNeg);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rowSub + j), vRes);
  }
  for (; j < m; ++j) rowSub[j] = bCode[j] >= 0 ? sRow[bCode[j]] : (int8_t)-1;
}

// 32-wide AVX2 BLASTP substitution row fill (sB8 in 0..26).
__attribute__((target("avx2")))
inline void fillSubRowBlastpAvx2(const int8_t* mRow, const uint8_t* sB8, int nB, int8_t* rowSub) {
  alignas(16) int8_t hiTbl[16] = {};
  for (int k = 0; k < 11; ++k) hiTbl[k] = mRow[16 + k];
  const __m256i vLo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mRow)));
  const __m256i vHi = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(hiTbl)));
  const __m256i v15 = _mm256_set1_epi8(15);
  const __m256i v16 = _mm256_set1_epi8(16);
  int j = 0;
  for (; j + 32 <= nB; j += 32) {
    const __m256i vIdx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sB8 + j));
    const __m256i vIsHi = _mm256_cmpgt_epi8(vIdx, v15);
    const __m256i vResLo = _mm256_shuffle_epi8(vLo, vIdx);
    const __m256i vResHi = _mm256_shuffle_epi8(vHi, _mm256_sub_epi8(vIdx, v16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rowSub + j), _mm256_blendv_epi8(vResLo, vResHi, vIsHi));
  }
  for (; j < nB; ++j) rowSub[j] = mRow[sB8[j]];
}

// Exact 16-lane AVX2 int16_t Smith-Waterman row kernel via parallel-prefix left-gap scan.
// Because OPEN (12) > EXTEND (1), L[k] = max(L[0]-k, max_{0<=t<k}(H0[t]-12-(k-1-t))) has no cyclic dependence
// on L[t], so one 4-step Hillis-Steele prefix-max computes all 16 lanes bit-exact with zero scalar fallback.
__attribute__((target("avx2")))
inline void alignPositionsRowAvx2I16(int i, int m, const int16_t* prevScore, const int16_t* prevUp,
                                     const int8_t* rowSub, int16_t* curScore, int16_t* curUp, uint8_t* tbRow,
                                     int& bestScore, int& bestI, int& bestJ) {
  const __m256i vOpen = _mm256_set1_epi16(12);
  const __m256i vEleven = _mm256_set1_epi16(11);
  const __m256i vOne = _mm256_set1_epi16(1);
  const __m256i vTwo = _mm256_set1_epi16(2);
  const __m256i vThree = _mm256_set1_epi16(3);
  const __m256i vFour = _mm256_set1_epi16(4);
  const __m256i vEight = _mm256_set1_epi16(8);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vNegInf = _mm256_set1_epi16(-32000);
  const __m256i vRamp = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m256i vBest = _mm256_set1_epi16((int16_t)bestScore);
  int16_t leftScore = 0;
  int16_t leftGap = 0;
  int j = 1;
  for (; j + 15 <= m; j += 16) {
    const __m256i vPrevS = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevScore + j));
    const __m256i vPrevU = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevUp + j));
    const __m256i vDiagPrev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevScore + j - 1));
    const __m128i vSub8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rowSub + j - 1));
    const __m256i vSub = _mm256_cvtepi8_epi16(vSub8);
    const __m256i vUpOpen = _mm256_sub_epi16(vPrevS, vOpen);
    const __m256i vUpExt = _mm256_sub_epi16(vPrevU, vOne);
    const __m256i vUp = _mm256_max_epi16(vUpOpen, vUpExt);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(curUp + j), vUp);
    const __m256i vDiag = _mm256_add_epi16(vDiagPrev, vSub);
    const __m256i vH0 = _mm256_max_epi16(vZero, _mm256_max_epi16(vDiag, vUp));
    const __m256i vUpIsOpen = _mm256_cmpeq_epi16(vUp, vUpOpen);

    // Parallel-prefix affine left gap L[0..15]
    const int16_t l0Open = (int16_t)(leftScore - 12);
    const int16_t l0Ext = (int16_t)(leftGap - 1);
    const int16_t l0 = l0Open >= l0Ext ? l0Open : l0Ext;
    const __m256i vSeed = _mm256_add_epi16(_mm256_sub_epi16(vH0, vEleven), vRamp);
    const __m256i vL0Vec = _mm256_set1_epi16(l0);
    const __m256i vCarry = _mm256_permute2x128_si256(vL0Vec, vSeed, 0x20);
    __m256i p = _mm256_alignr_epi8(vSeed, vCarry, 14);
    p = _mm256_max_epi16(p, _mm256_alignr_epi8(p, vNegInf, 14));
    p = _mm256_max_epi16(p, _mm256_alignr_epi8(p, vNegInf, 12));
    p = _mm256_max_epi16(p, _mm256_alignr_epi8(p, vNegInf, 8));
    const __m256i vLoHi = _mm256_shufflehi_epi16(p, 0xFF);
    const __m256i vP7 = _mm256_permute4x64_epi64(vLoHi, 0x55);
    p = _mm256_max_epi16(p, _mm256_permute2x128_si256(vNegInf, vP7, 0x20));
    const __m256i vL = _mm256_sub_epi16(p, vRamp);
    const __m256i vS = _mm256_max_epi16(vH0, vL);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(curScore + j), vS);

    // Exact traceback byte: bits 0..1 = dir (0/1/2/3), bit 2 = upOpen, bit 3 = leftOpen.
    const __m256i vPrevSCarry = _mm256_permute2x128_si256(_mm256_set1_epi16(leftScore), vS, 0x20);
    const __m256i vLeftPrevS = _mm256_alignr_epi8(vS, vPrevSCarry, 14);
    const __m256i vLeftOpen = _mm256_sub_epi16(vLeftPrevS, vOpen);
    const __m256i vLeftIsOpen = _mm256_cmpeq_epi16(vL, vLeftOpen);
    const __m256i vPos = _mm256_cmpgt_epi16(vS, vZero);
    const __m256i vEqD = _mm256_cmpeq_epi16(vS, vDiag);
    const __m256i vEqU = _mm256_cmpeq_epi16(vS, vUp);
    const __m256i vDirDU = _mm256_blendv_epi8(vThree, vTwo, vEqU);
    const __m256i vDir = _mm256_and_si256(vPos, _mm256_blendv_epi8(vDirDU, vOne, vEqD));
    const __m256i vCode16 = _mm256_or_si256(
        vDir,
        _mm256_or_si256(_mm256_and_si256(vUpIsOpen, vFour), _mm256_and_si256(vLeftIsOpen, vEight)));
    const __m128i lo = _mm256_castsi256_si128(vCode16);
    const __m128i hi = _mm256_extracti128_si256(vCode16, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(tbRow + j - 1), _mm_packus_epi16(lo, hi));

    leftScore = curScore[j + 15];
    leftGap = (int16_t)_mm_extract_epi16(_mm256_extracti128_si256(vL, 1), 7);

    const __m256i vGt = _mm256_cmpgt_epi16(vS, vBest);
    if (!_mm256_testz_si256(vGt, vGt)) {
      for (int k = 0; k < 16; ++k) {
        if (curScore[j + k] > bestScore) { bestScore = curScore[j + k]; bestI = i; bestJ = j + k; }
      }
      vBest = _mm256_set1_epi16((int16_t)bestScore);
    }
  }
  for (; j <= m; ++j) {
    const int uOpen = (int)prevScore[j] - 12;
    const int uExt = (int)prevUp[j] - 1;
    const int u = uOpen >= uExt ? uOpen : uExt;
    curUp[j] = (int16_t)u;
    const int lOpen = (int)leftScore - 12;
    const int lExt = (int)leftGap - 1;
    const int l = lOpen >= lExt ? lOpen : lExt;
    const int d = (int)prevScore[j - 1] + (int)rowSub[j - 1];
    int s = d > 0 ? d : 0;
    if (u > s) s = u;
    if (l > s) s = l;
    uint8_t dir = 0;
    if (s > 0) {
      if (s == d) dir = 1;
      else if (s == u) dir = 2;
      else dir = 3;
    }
    tbRow[j - 1] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
    curScore[j] = (int16_t)s;
    if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
    leftScore = (int16_t)s;
    leftGap = (int16_t)l;
  }
}

__attribute__((target("avx2")))
inline void alignPositionsRowAvx2(int i, int m, const int* prevScore, const int* prevUp,
                                  const int8_t* rowSub, int* curScore, int* curUp, uint8_t* tbRow,
                                  int& bestScore, int& bestI, int& bestJ) {
  const __m256i vOpen = _mm256_set1_epi32(12);
  const __m256i vOne = _mm256_set1_epi32(1);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vTwelve = _mm256_set1_epi32(12);
  int leftScore = 0;
  int leftGap = 0;
  int j = 1;
  alignas(32) int h0Arr[8], dArr[8], uArr[8], uoArr[8];
  for (; j + 7 <= m; j += 8) {
    const __m256i vPrevS = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevScore + j));
    const __m256i vPrevU = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevUp + j));
    const __m256i vDiagPrev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevScore + j - 1));
    const __m128i vSub8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rowSub + j - 1));
    const __m256i vSub = _mm256_cvtepi8_epi32(vSub8);
    const __m256i vUpOpen = _mm256_sub_epi32(vPrevS, vOpen);
    const __m256i vUpExt = _mm256_sub_epi32(vPrevU, vOne);
    const __m256i vUp = _mm256_max_epi32(vUpOpen, vUpExt);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(curUp + j), vUp);
    const __m256i vDiag = _mm256_add_epi32(vDiagPrev, vSub);
    const __m256i vH0 = _mm256_max_epi32(vZero, _mm256_max_epi32(vDiag, vUp));
    const __m256i vUpIsOpen = _mm256_cmpeq_epi32(vUp, vUpOpen);
    // Lazy-F fast path: when leftScore <= 12, leftGap <= 0, and every lane has h0 <= 12,
    // left stays <= 0 across all 8 cells, so s == h0 and dir != 3 everywhere.
    const __m256i vOver12 = _mm256_cmpgt_epi32(vH0, vTwelve);
    if (leftScore <= 12 && leftGap <= 0 && _mm256_testz_si256(vOver12, vOver12)) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(curScore + j), vH0);
      const __m256i vPos = _mm256_cmpgt_epi32(vH0, vZero);
      const __m256i vEqD = _mm256_cmpeq_epi32(vH0, vDiag);
      // dir = pos ? (eqD ? 1 : 2) : 0
      const __m256i vDir = _mm256_and_si256(vPos, _mm256_blendv_epi8(_mm256_set1_epi32(2), vOne, vEqD));
      const __m256i vCode32 = _mm256_or_si256(vDir, _mm256_and_si256(vUpIsOpen, _mm256_set1_epi32(4)));
      // Pack 8 int32 codes (0..7) into 8 uint8 bytes
      const __m128i lo = _mm256_castsi256_si128(vCode32);
      const __m128i hi = _mm256_extracti128_si256(vCode32, 1);
      const __m128i p16 = _mm_packs_epi32(lo, hi);
      const __m128i p8 = _mm_packus_epi16(p16, p16);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(tbRow + j - 1), p8);
      leftScore = curScore[j + 7];
      leftGap = 0;
      const __m256i vGtBest = _mm256_cmpgt_epi32(vH0, _mm256_set1_epi32(bestScore));
      if (!_mm256_testz_si256(vGtBest, vGtBest)) {
        for (int k = 0; k < 8; ++k) {
          if (curScore[j + k] > bestScore) { bestScore = curScore[j + k]; bestI = i; bestJ = j + k; }
        }
      }
      continue;
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(h0Arr), vH0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dArr), vDiag);
    _mm256_store_si256(reinterpret_cast<__m256i*>(uArr), vUp);
    _mm256_store_si256(reinterpret_cast<__m256i*>(uoArr), vUpIsOpen);
    for (int k = 0; k < 8; ++k) {
      const int lOpen = leftScore - 12;
      const int lExt = leftGap - 1;
      const int l = lOpen >= lExt ? lOpen : lExt;
      const int h0 = h0Arr[k];
      const int s = l > h0 ? l : h0;
      uint8_t dir = 0;
      if (s > 0) {
        if (s == dArr[k]) dir = 1;
        else if (s == uArr[k]) dir = 2;
        else dir = 3;
      }
      tbRow[j + k - 1] = (uint8_t)(dir | (uoArr[k] ? 4u : 0u) | (l == lOpen ? 8u : 0u));
      curScore[j + k] = s;
      if (s > bestScore) { bestScore = s; bestI = i; bestJ = j + k; }
      leftScore = s;
      leftGap = l;
    }
  }
  for (; j <= m; ++j) {
    const int uOpen = prevScore[j] - 12;
    const int uExt = prevUp[j] - 1;
    const int u = uOpen >= uExt ? uOpen : uExt;
    curUp[j] = u;
    const int lOpen = leftScore - 12;
    const int lExt = leftGap - 1;
    const int l = lOpen >= lExt ? lOpen : lExt;
    const int d = prevScore[j - 1] + (int)rowSub[j - 1];
    int s = d > 0 ? d : 0;
    if (u > s) s = u;
    if (l > s) s = l;
    uint8_t dir = 0;
    if (s > 0) {
      if (s == d) dir = 1;
      else if (s == u) dir = 2;
      else dir = 3;
    }
    tbRow[j - 1] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
    curScore[j] = s;
    if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
    leftScore = s;
    leftGap = l;
  }
}
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
// Exact 32-lane AVX-512 int16_t Smith-Waterman row kernel via 5-step Hillis-Steele prefix scan.
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline void alignPositionsRowAvx512I16(int i, int m, const int16_t* prevScore, const int16_t* prevUp,
                                       const int8_t* rowSub, int16_t* curScore, int16_t* curUp, uint8_t* tbRow,
                                       int& bestScore, int& bestI, int& bestJ) {
  alignas(64) static constexpr int16_t kRamp[32] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  alignas(64) static constexpr int16_t kIdxR1[32] = {
      0, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
      47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62};
  alignas(64) static constexpr int16_t kIdxCross8[32] = {
      0, 0, 0, 0, 0, 0, 0, 0, 39, 39, 39, 39, 39, 39, 39, 39,
      0, 0, 0, 0, 0, 0, 0, 0, 55, 55, 55, 55, 55, 55, 55, 55};
  alignas(64) static constexpr int16_t kIdxCross16[32] = {
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47};
  const __m512i vOpen = _mm512_set1_epi16(12);
  const __m512i vEleven = _mm512_set1_epi16(11);
  const __m512i vOne = _mm512_set1_epi16(1);
  const __m512i vTwo = _mm512_set1_epi16(2);
  const __m512i vThree = _mm512_set1_epi16(3);
  const __m512i vFour = _mm512_set1_epi16(4);
  const __m512i vEight = _mm512_set1_epi16(8);
  const __m512i vZero = _mm512_setzero_si512();
  const __m512i vNegInf = _mm512_set1_epi16(-32000);
  const __m512i vRamp = _mm512_load_si512(reinterpret_cast<const void*>(kRamp));
  const __m512i vIdxR1 = _mm512_load_si512(reinterpret_cast<const void*>(kIdxR1));
  const __m512i vIdxCross8 = _mm512_load_si512(reinterpret_cast<const void*>(kIdxCross8));
  const __m512i vIdxCross16 = _mm512_load_si512(reinterpret_cast<const void*>(kIdxCross16));
  __m512i vBest = _mm512_set1_epi16((int16_t)bestScore);
  int16_t leftScore = 0;
  int16_t leftGap = 0;
  int j = 1;
  for (; j + 31 <= m; j += 32) {
    const __m512i vPrevS = _mm512_loadu_si512(reinterpret_cast<const void*>(prevScore + j));
    const __m512i vPrevU = _mm512_loadu_si512(reinterpret_cast<const void*>(prevUp + j));
    const __m512i vDiagPrev = _mm512_loadu_si512(reinterpret_cast<const void*>(prevScore + j - 1));
    const __m256i vSub8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rowSub + j - 1));
    const __m512i vSub = _mm512_cvtepi8_epi16(vSub8);
    const __m512i vUpOpen = _mm512_sub_epi16(vPrevS, vOpen);
    const __m512i vUpExt = _mm512_sub_epi16(vPrevU, vOne);
    const __m512i vUp = _mm512_max_epi16(vUpOpen, vUpExt);
    _mm512_storeu_si512(reinterpret_cast<void*>(curUp + j), vUp);
    const __m512i vDiag = _mm512_add_epi16(vDiagPrev, vSub);
    const __m512i vH0 = _mm512_max_epi16(vZero, _mm512_max_epi16(vDiag, vUp));
    const __mmask32 mUpOpen = _mm512_cmpeq_epi16_mask(vUp, vUpOpen);

    const int16_t l0Open = (int16_t)(leftScore - 12);
    const int16_t l0Ext = (int16_t)(leftGap - 1);
    const int16_t l0 = l0Open >= l0Ext ? l0Open : l0Ext;
    const __m512i vSeed = _mm512_add_epi16(_mm512_sub_epi16(vH0, vEleven), vRamp);
    __m512i p = _mm512_permutex2var_epi16(_mm512_set1_epi16(l0), vIdxR1, vSeed);
    p = _mm512_max_epi16(p, _mm512_alignr_epi8(p, vNegInf, 14));
    p = _mm512_max_epi16(p, _mm512_alignr_epi8(p, vNegInf, 12));
    p = _mm512_max_epi16(p, _mm512_alignr_epi8(p, vNegInf, 8));
    p = _mm512_max_epi16(p, _mm512_permutex2var_epi16(vNegInf, vIdxCross8, p));
    p = _mm512_max_epi16(p, _mm512_permutex2var_epi16(vNegInf, vIdxCross16, p));
    const __m512i vL = _mm512_sub_epi16(p, vRamp);
    const __m512i vS = _mm512_max_epi16(vH0, vL);
    _mm512_storeu_si512(reinterpret_cast<void*>(curScore + j), vS);

    const __m512i vLeftPrevS = _mm512_permutex2var_epi16(_mm512_set1_epi16(leftScore), vIdxR1, vS);
    const __mmask32 mLeftOpen = _mm512_cmpeq_epi16_mask(vL, _mm512_sub_epi16(vLeftPrevS, vOpen));
    const __mmask32 mPos = _mm512_cmpgt_epi16_mask(vS, vZero);
    const __mmask32 mEqD = _mm512_cmpeq_epi16_mask(vS, vDiag);
    const __mmask32 mEqU = _mm512_cmpeq_epi16_mask(vS, vUp);
    const __m512i vDirDU = _mm512_mask_blend_epi16(mEqU, vThree, vTwo);
    const __m512i vDir = _mm512_maskz_mov_epi16(mPos, _mm512_mask_blend_epi16(mEqD, vDirDU, vOne));
    const __m512i vCode16 = _mm512_or_si512(
        vDir,
        _mm512_or_si512(_mm512_maskz_mov_epi16(mUpOpen, vFour), _mm512_maskz_mov_epi16(mLeftOpen, vEight)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(tbRow + j - 1), _mm512_cvtepi16_epi8(vCode16));

    leftScore = curScore[j + 31];
    leftGap = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vL, 3), 7);

    if (_mm512_cmpgt_epi16_mask(vS, vBest) != 0) {
      for (int k = 0; k < 32; ++k) {
        if (curScore[j + k] > bestScore) { bestScore = curScore[j + k]; bestI = i; bestJ = j + k; }
      }
      vBest = _mm512_set1_epi16((int16_t)bestScore);
    }
  }
  for (; j <= m; ++j) {
    const int uOpen = (int)prevScore[j] - 12;
    const int uExt = (int)prevUp[j] - 1;
    const int u = uOpen >= uExt ? uOpen : uExt;
    curUp[j] = (int16_t)u;
    const int lOpen = (int)leftScore - 12;
    const int lExt = (int)leftGap - 1;
    const int l = lOpen >= lExt ? lOpen : lExt;
    const int d = (int)prevScore[j - 1] + (int)rowSub[j - 1];
    int s = d > 0 ? d : 0;
    if (u > s) s = u;
    if (l > s) s = l;
    uint8_t dir = 0;
    if (s > 0) {
      if (s == d) dir = 1;
      else if (s == u) dir = 2;
      else dir = 3;
    }
    tbRow[j - 1] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
    curScore[j] = (int16_t)s;
    if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
    leftScore = (int16_t)s;
    leftGap = (int16_t)l;
  }
}
#endif
#if LF_TEMPLATES_ARM_NEON
inline void fillSubRowBlosumNeon(const int8_t* sRow, const int8_t* bCode, int m, int8_t* rowSub) noexcept {
  alignas(16) int8_t hiTbl[16] = {};
  for (int k = 0; k < 4; ++k) hiTbl[k] = sRow[16 + k];
  const int8x16x2_t tbl = {{vld1q_s8(sRow), vld1q_s8(hiTbl)}};
  const int8x16_t vNeg1 = vdupq_n_s8(-1);
  int j = 0;
  for (; j + 16 <= m; j += 16) {
    const int8x16_t idx = vld1q_s8(bCode + j);
    const int8x16_t looked = vqtbl2q_s8(tbl, vreinterpretq_u8_s8(idx));
    const uint8x16_t isNeg = vcltzq_s8(idx);
    vst1q_s8(rowSub + j, vbslq_s8(isNeg, vNeg1, looked));
  }
  for (; j < m; ++j) rowSub[j] = bCode[j] >= 0 ? sRow[bCode[j]] : (int8_t)-1;
}

inline void fillSubRowBlastpNeon(const int8_t* mRow, const uint8_t* sB8, int nB, int8_t* rowSub) noexcept {
  alignas(16) int8_t hiTbl[16] = {};
  for (int k = 0; k < 11; ++k) hiTbl[k] = mRow[16 + k];
  const int8x16x2_t tbl = {{vld1q_s8(mRow), vld1q_s8(hiTbl)}};
  int j = 0;
  for (; j + 16 <= nB; j += 16) {
    const uint8x16_t idx = vld1q_u8(sB8 + j);
    vst1q_s8(rowSub + j, vqtbl2q_s8(tbl, idx));
  }
  for (; j < nB; ++j) rowSub[j] = mRow[sB8[j]];
}

// Exact 8-lane ARM64 NEON int16_t Smith-Waterman row kernel via 3-step Hillis-Steele prefix scan.
inline void alignPositionsRowNeonI16(int i, int m, const int16_t* prevScore, const int16_t* prevUp,
                                     const int8_t* rowSub, int16_t* curScore, int16_t* curUp, uint8_t* tbRow,
                                     int& bestScore, int& bestI, int& bestJ) noexcept {
  static constexpr int16_t kRamp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const int16x8_t vOpen = vdupq_n_s16(12);
  const int16x8_t vEleven = vdupq_n_s16(11);
  const int16x8_t vOne = vdupq_n_s16(1);
  const int16x8_t vZero = vdupq_n_s16(0);
  const int16x8_t vNegInf = vdupq_n_s16(-32000);
  const int16x8_t vRamp = vld1q_s16(kRamp);
  const uint16x8_t vOneU = vdupq_n_u16(1);
  const uint16x8_t vTwoU = vdupq_n_u16(2);
  const uint16x8_t vThreeU = vdupq_n_u16(3);
  const uint16x8_t vFourU = vdupq_n_u16(4);
  const uint16x8_t vEightU = vdupq_n_u16(8);
  int16_t leftScore = 0;
  int16_t leftGap = 0;
  int j = 1;
  for (; j + 7 <= m; j += 8) {
    const int16x8_t vPrevS = vld1q_s16(prevScore + j);
    const int16x8_t vPrevU = vld1q_s16(prevUp + j);
    const int16x8_t vDiagPrev = vld1q_s16(prevScore + j - 1);
    const int16x8_t vSub = vmovl_s8(vld1_s8(rowSub + j - 1));
    const int16x8_t vUpOpen = vsubq_s16(vPrevS, vOpen);
    const int16x8_t vUpExt = vsubq_s16(vPrevU, vOne);
    const int16x8_t vUp = vmaxq_s16(vUpOpen, vUpExt);
    vst1q_s16(curUp + j, vUp);
    const int16x8_t vDiag = vaddq_s16(vDiagPrev, vSub);
    const int16x8_t vH0 = vmaxq_s16(vZero, vmaxq_s16(vDiag, vUp));
    const uint16x8_t vUpIsOpen = vceqq_s16(vUp, vUpOpen);

    const int16_t l0Open = (int16_t)(leftScore - 12);
    const int16_t l0Ext = (int16_t)(leftGap - 1);
    const int16_t l0 = l0Open >= l0Ext ? l0Open : l0Ext;
    const int16x8_t vSeed = vaddq_s16(vsubq_s16(vH0, vEleven), vRamp);
    int16x8_t p = vextq_s16(vdupq_n_s16(l0), vSeed, 7);
    p = vmaxq_s16(p, vextq_s16(vNegInf, p, 7));
    p = vmaxq_s16(p, vextq_s16(vNegInf, p, 6));
    p = vmaxq_s16(p, vextq_s16(vNegInf, p, 4));
    const int16x8_t vL = vsubq_s16(p, vRamp);
    const int16x8_t vS = vmaxq_s16(vH0, vL);
    vst1q_s16(curScore + j, vS);

    const int16x8_t vLeftPrevS = vextq_s16(vdupq_n_s16(leftScore), vS, 7);
    const uint16x8_t vLeftIsOpen = vceqq_s16(vL, vsubq_s16(vLeftPrevS, vOpen));
    const uint16x8_t vPos = vcgtq_s16(vS, vZero);
    const uint16x8_t vEqD = vceqq_s16(vS, vDiag);
    const uint16x8_t vEqU = vceqq_s16(vS, vUp);
    const uint16x8_t vDirDU = vbslq_u16(vEqU, vTwoU, vThreeU);
    const uint16x8_t vDir = vandq_u16(vPos, vbslq_u16(vEqD, vOneU, vDirDU));
    const uint16x8_t vCode = vorrq_u16(
        vDir,
        vorrq_u16(vandq_u16(vUpIsOpen, vFourU), vandq_u16(vLeftIsOpen, vEightU)));
    vst1_u8(tbRow + j - 1, vmovn_u16(vCode));

    leftScore = vgetq_lane_s16(vS, 7);
    leftGap = vgetq_lane_s16(vL, 7);

    if ((int)vmaxvq_s16(vS) > bestScore) {
      for (int k = 0; k < 8; ++k) {
        if (curScore[j + k] > bestScore) { bestScore = curScore[j + k]; bestI = i; bestJ = j + k; }
      }
    }
  }
  for (; j <= m; ++j) {
    const int uOpen = (int)prevScore[j] - 12;
    const int uExt = (int)prevUp[j] - 1;
    const int u = uOpen >= uExt ? uOpen : uExt;
    curUp[j] = (int16_t)u;
    const int lOpen = (int)leftScore - 12;
    const int lExt = (int)leftGap - 1;
    const int l = lOpen >= lExt ? lOpen : lExt;
    const int d = (int)prevScore[j - 1] + (int)rowSub[j - 1];
    int s = d > 0 ? d : 0;
    if (u > s) s = u;
    if (l > s) s = l;
    uint8_t dir = 0;
    if (s > 0) {
      if (s == d) dir = 1;
      else if (s == u) dir = 2;
      else dir = 3;
    }
    tbRow[j - 1] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
    curScore[j] = (int16_t)s;
    if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
    leftScore = (int16_t)s;
    leftGap = (int16_t)l;
  }
}
#endif

// Smith-Waterman as BLAST and MMseqs2 score it: BLOSUM62, a gap of k costing 11 + k; ties to the diagonal, then up
inline std::vector<std::pair<int, int>> alignPositions(const std::string& a, const std::string& b) {
  const int n = (int)a.size(), m = (int)b.size();
  if (n == 0 || m == 0) return {};
  const int OPEN = 12, EXTEND = 1;
  const auto& lut = blosum62Lut();
  std::vector<int8_t> bCode((size_t)m);
  for (int j = 0; j < m; ++j) bCode[j] = lut[(unsigned char)b[j]];
  // Rolling O(m) DP buffers + 1-byte-per-cell packed traceback (bits 0..1: dir 0/1/2/3, bit 2: upOpen, bit 3: leftOpen).
  std::vector<int8_t> rowSub((size_t)m);
  std::unique_ptr<uint8_t[]> tb(new uint8_t[(size_t)n * (size_t)m]);
  int bestScore = 0, bestI = 0, bestJ = 0;
#if (LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)) || LF_TEMPLATES_ARM_NEON
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = useAvx2 && detail::hasAvx512BwVlPopcnt();
#endif
  // Max BLOSUM62 score is 11/residue; for min(n, m) <= 2500, max score <= 27500 (+16 < 32767) fits exact int16_t.
  if (
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      useAvx2 &&
#endif
      std::min(n, m) <= 2500) {
    std::vector<int16_t> prevScore16((size_t)m + 1, 0), curScore16((size_t)m + 1, 0);
    std::vector<int16_t> prevUp16((size_t)m + 1, 0), curUp16((size_t)m + 1, 0);
    for (int i = 1; i <= n; ++i) {
      const char ac = a[i - 1];
      const int ai = lut[(unsigned char)ac];
      if (ai >= 0) {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
        fillSubRowBlosumAvx2(BLOSUM62_TABLE[ai], bCode.data(), m, rowSub.data());
#else
        fillSubRowBlosumNeon(BLOSUM62_TABLE[ai], bCode.data(), m, rowSub.data());
#endif
      } else {
        for (int j = 0; j < m; ++j) rowSub[j] = (b[j] == ac) ? (int8_t)1 : (int8_t)-1;
      }
      uint8_t* tbRow = tb.get() + (size_t)(i - 1) * (size_t)m;
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512) {
        alignPositionsRowAvx512I16(i, m, prevScore16.data(), prevUp16.data(), rowSub.data(),
                                   curScore16.data(), curUp16.data(), tbRow, bestScore, bestI, bestJ);
      } else
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      {
        alignPositionsRowAvx2I16(i, m, prevScore16.data(), prevUp16.data(), rowSub.data(),
                                 curScore16.data(), curUp16.data(), tbRow, bestScore, bestI, bestJ);
      }
#else
      {
        alignPositionsRowNeonI16(i, m, prevScore16.data(), prevUp16.data(), rowSub.data(),
                                 curScore16.data(), curUp16.data(), tbRow, bestScore, bestI, bestJ);
      }
#endif
      std::swap(prevScore16, curScore16);
      std::swap(prevUp16, curUp16);
    }
    std::vector<std::pair<int, int>> pairs;
    int i = bestI, j = bestJ;
    while (i > 0 && j > 0) {
      const uint8_t c = tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)];
      const uint8_t dir = c & 3u;
      if (dir == 0) break;
      if (dir == 1) { pairs.push_back({i - 1, j - 1}); --i; --j; }
      else if (dir == 2) { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 4u)) --i; --i; }
      else { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 8u)) --j; --j; }
    }
    std::reverse(pairs.begin(), pairs.end());
    return pairs;
  }
#endif
  std::vector<int> prevScore((size_t)m + 1, 0), curScore((size_t)m + 1, 0);
  std::vector<int> prevUp((size_t)m + 1, 0), curUp((size_t)m + 1, 0);
  for (int i = 1; i <= n; ++i) {
    const char ac = a[i - 1];
    const int ai = lut[(unsigned char)ac];
    if (ai >= 0) {
      const int8_t* sRow = BLOSUM62_TABLE[ai];
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) fillSubRowBlosumAvx2(sRow, bCode.data(), m, rowSub.data());
      else
#endif
        for (int j = 0; j < m; ++j) rowSub[j] = bCode[j] >= 0 ? sRow[bCode[j]] : (int8_t)-1;
    } else {
      for (int j = 0; j < m; ++j) rowSub[j] = (b[j] == ac) ? (int8_t)1 : (int8_t)-1;
    }
    uint8_t* tbRow = tb.get() + (size_t)(i - 1) * (size_t)m;
#if LF_TEMPLATES_X86_AVX2
    if (useAvx2) {
      alignPositionsRowAvx2(i, m, prevScore.data(), prevUp.data(), rowSub.data(),
                            curScore.data(), curUp.data(), tbRow, bestScore, bestI, bestJ);
    } else
#endif
    {
      int leftScore = 0, leftGap = 0;
      const int* pS = prevScore.data();
      const int* pU = prevUp.data();
      int* cS = curScore.data();
      int* cU = curUp.data();
      const int8_t* rSub = rowSub.data();
      for (int j = 1; j <= m; ++j) {
        const int uOpen = pS[j] - OPEN;
        const int uExt = pU[j] - EXTEND;
        const int u = uOpen >= uExt ? uOpen : uExt;
        cU[j] = u;
        const int lOpen = leftScore - OPEN;
        const int lExt = leftGap - EXTEND;
        const int l = lOpen >= lExt ? lOpen : lExt;
        const int d = pS[j - 1] + (int)rSub[j - 1];
        int s = d > 0 ? d : 0;
        if (u > s) s = u;
        if (l > s) s = l;
        uint8_t dir = 0;
        if (s > 0) {
          if (s == d) dir = 1;
          else if (s == u) dir = 2;
          else dir = 3;
        }
        tbRow[j - 1] = (uint8_t)(dir | (u == uOpen ? 4u : 0u) | (l == lOpen ? 8u : 0u));
        cS[j] = s;
        if (s > bestScore) { bestScore = s; bestI = i; bestJ = j; }
        leftScore = s;
        leftGap = l;
      }
    }
    std::swap(prevScore, curScore);
    std::swap(prevUp, curUp);
  }
  std::vector<std::pair<int, int>> pairs;
  int i = bestI, j = bestJ;
  while (i > 0 && j > 0) {
    const uint8_t c = tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)];
    const uint8_t dir = c & 3u;
    if (dir == 0) break;
    if (dir == 1) { pairs.push_back({i - 1, j - 1}); --i; --j; }
    else if (dir == 2) { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 4u)) --i; --i; }
    else { while (!(tb[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)] & 8u)) --j; --j; }
  }
  std::reverse(pairs.begin(), pairs.end());
  return pairs;
}

// Biopython 1.84's PairwiseAligner(scoring="blastp") substitution matrix - BLOSUM62 over its alphabet, the 26 letters
// and "*" - which Boltz-2's get_local_alignments scores with (align.js BLASTP_MATRIX)
inline std::vector<int> blastpCodes(const std::string& s, const char* what) {
  static const std::array<int8_t, 256> lut = [] {
    std::array<int8_t, 256> t;
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[(unsigned char)('A' + i)] = (int8_t)i;
    t[(unsigned char)'*'] = 26;
    return t;
  }();
  std::vector<int> codes(s.size());
  for (size_t k = 0; k < s.size(); ++k) {
    const int c = lut[(unsigned char)s[k]];
    if (c < 0)
      throw std::runtime_error(std::string(what) + " has \"" + s[k] + "\" at " + std::to_string(k + 1) + ", outside Boltz-2's BLASTP alphabet");
    codes[k] = c;
  }
  return codes;
}

#if LF_TEMPLATES_X86_AVX2
__attribute__((target("avx2")))
inline int boltzFullRowAvx2(int i, int nB, const int* prevRow, const int8_t* rowSub,
                            int* curRow, uint8_t* trRow, int& maximum,
                            std::vector<std::pair<int, int>>& endCells) {
  constexpr int GAP = -1000;
  constexpr uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8;
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i v989 = _mm256_set1_epi32(989);
  const __m256i vStart = _mm256_set1_epi32(START);
  const __m256i vD = _mm256_set1_epi32(D);
  int rowMax = 0;
  int j = 1;
  for (; j + 7 < nB; j += 8) {
    const __m256i vPrevDiag = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevRow + j - 1));
    const __m256i vPrevUp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevRow + j));
    const __m256i vGt = _mm256_or_si256(_mm256_cmpgt_epi32(vPrevDiag, v989), _mm256_cmpgt_epi32(vPrevUp, v989));
    if (curRow[j - 1] <= 1000 && _mm256_testz_si256(vGt, vGt)) {
      // Every score entering this 8-column block is <= 989, so H/V gaps (-1000) stay <= 0 across all 8 cells.
      const __m128i vSub8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rowSub + j - 1));
      const __m256i vSub = _mm256_cvtepi8_epi32(vSub8);
      const __m256i vRaw = _mm256_add_epi32(vPrevDiag, vSub);
      const __m256i vPos = _mm256_cmpgt_epi32(vRaw, vZero);
      const __m256i vSc = _mm256_and_si256(vRaw, vPos);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(curRow + j), vSc);
      const __m256i vTr = _mm256_blendv_epi8(vStart, vD, vPos);
      const __m128i lo = _mm256_castsi256_si128(vTr);
      const __m128i hi = _mm256_extracti128_si256(vTr, 1);
      const __m128i p8 = _mm_packus_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128());
      _mm_storel_epi64(reinterpret_cast<__m128i*>(trRow + j), p8);
      const __m256i vGeMax = _mm256_and_si256(vPos, _mm256_cmpgt_epi32(vSc, _mm256_set1_epi32(maximum - 1)));
      const __m256i vGtRow = _mm256_cmpgt_epi32(vSc, _mm256_set1_epi32(rowMax));
      if (!_mm256_testz_si256(vGeMax, vGeMax) || !_mm256_testz_si256(vGtRow, vGtRow)) {
        for (int k = 0; k < 8; ++k) {
          const int sc = curRow[j + k];
          if (sc > 0 && sc >= maximum) {
            if (sc > maximum) { maximum = sc; endCells.clear(); }
            endCells.push_back({i, j + k});
          }
          if (sc > rowMax) rowMax = sc;
        }
      }
      continue;
    }
    for (int k = 0; k < 8; ++k) {
      const int jj = j + k;
      int score = prevRow[jj - 1] + (int)rowSub[jj - 1];
      uint8_t t = D;
      int temp = curRow[jj - 1] + GAP;
      if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
      temp = prevRow[jj] + GAP;
      if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
      if (score <= 0) {
        score = 0;
        t = START;
      } else if ((t & D) && score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, jj});
      }
      trRow[jj] = t;
      if (score > maximum) maximum = score;
      curRow[jj] = score;
      if (score > rowMax) rowMax = score;
    }
  }
  for (; j < nB; ++j) {
    int score = prevRow[j - 1] + (int)rowSub[j - 1];
    uint8_t t = D;
    int temp = curRow[j - 1] + GAP;
    if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
    temp = prevRow[j] + GAP;
    if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
    if (score <= 0) {
      score = 0;
      t = START;
    } else if ((t & D) && score >= maximum) {
      if (score > maximum) { maximum = score; endCells.clear(); }
      endCells.push_back({i, j});
    }
    trRow[j] = t;
    if (score > maximum) maximum = score;
    curRow[j] = score;
    if (score > rowMax) rowMax = score;
  }
  return rowMax;
}

__attribute__((target("avx2")))
inline int boltzGapFreeRowAvx2(int i, int nB, const int* prevRow, const int8_t* rowSub,
                               int* curRow, uint8_t* trRow, int& maximum,
                               std::vector<std::pair<int, int>>& endCells) {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vStart = _mm256_set1_epi32(0x8);
  const __m256i vD = _mm256_set1_epi32(0x4);
  __m256i vRowMax = vZero;
  int j = 1;
  for (; j + 7 < nB; j += 8) {
    const __m256i vPrev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevRow + j - 1));
    const __m128i vSub8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rowSub + j - 1));
    const __m256i vSub = _mm256_cvtepi8_epi32(vSub8);
    const __m256i vRaw = _mm256_add_epi32(vPrev, vSub);
    const __m256i vPos = _mm256_cmpgt_epi32(vRaw, vZero);
    const __m256i vSc = _mm256_and_si256(vRaw, vPos);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(curRow + j), vSc);
    vRowMax = _mm256_max_epi32(vRowMax, vSc);
    const __m256i vTr = _mm256_blendv_epi8(vStart, vD, vPos);
    const __m128i lo = _mm256_castsi256_si128(vTr);
    const __m128i hi = _mm256_extracti128_si256(vTr, 1);
    const __m128i p8 = _mm_packus_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128());
    _mm_storel_epi64(reinterpret_cast<__m128i*>(trRow + j), p8);
    const __m256i vGeMax = _mm256_and_si256(vPos, _mm256_cmpgt_epi32(vSc, _mm256_set1_epi32(maximum - 1)));
    if (!_mm256_testz_si256(vGeMax, vGeMax)) {
      for (int k = 0; k < 8; ++k) {
        const int sc = curRow[j + k];
        if (sc > 0 && sc >= maximum) {
          if (sc > maximum) { maximum = sc; endCells.clear(); }
          endCells.push_back({i, j + k});
        }
      }
    }
  }
  alignas(32) int rm[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(rm), vRowMax);
  int rowMax = 0;
  for (int k = 0; k < 8; ++k) if (rm[k] > rowMax) rowMax = rm[k];
  for (; j < nB; ++j) {
    int sc = prevRow[j - 1] + (int)rowSub[j - 1];
    if (sc <= 0) { sc = 0; trRow[j] = 0x8; }
    else {
      trRow[j] = 0x4;
      if (sc >= maximum) {
        if (sc > maximum) { maximum = sc; endCells.clear(); }
        endCells.push_back({i, j});
      }
      if (sc > rowMax) rowMax = sc;
    }
    curRow[j] = sc;
  }
  return rowMax;
}

// 16-lane AVX2 int16_t gap-free row for boltzLocalStarts (exact for min(nA, nB) <= 2900 -> max score <= 31900).
__attribute__((target("avx2")))
inline int boltzGapFreeRowAvx2I16(int i, int nB, const int16_t* prevRow, const int8_t* rowSub,
                                  int16_t* curRow, uint8_t* trRow, int& maximum,
                                  std::vector<std::pair<int, int>>& endCells) {
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vStart = _mm256_set1_epi16(0x8);
  const __m256i vD = _mm256_set1_epi16(0x4);
  __m256i vRowMax = vZero;
  int j = 1;
  for (; j + 15 < nB; j += 16) {
    const __m256i vPrev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevRow + j - 1));
    const __m128i vSub16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rowSub + j - 1));
    const __m256i vSub = _mm256_cvtepi8_epi16(vSub16);
    const __m256i vRaw = _mm256_add_epi16(vPrev, vSub);
    const __m256i vPos = _mm256_cmpgt_epi16(vRaw, vZero);
    const __m256i vSc = _mm256_and_si256(vRaw, vPos);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(curRow + j), vSc);
    vRowMax = _mm256_max_epi16(vRowMax, vSc);
    const __m256i vTr = _mm256_blendv_epi8(vStart, vD, vPos);
    const __m128i lo = _mm256_castsi256_si128(vTr);
    const __m128i hi = _mm256_extracti128_si256(vTr, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(trRow + j), _mm_packus_epi16(lo, hi));
    const __m256i vGeMax = _mm256_and_si256(vPos, _mm256_cmpgt_epi16(vSc, _mm256_set1_epi16((int16_t)(maximum - 1))));
    if (!_mm256_testz_si256(vGeMax, vGeMax)) {
      for (int k = 0; k < 16; ++k) {
        const int sc = (int)curRow[j + k];
        if (sc > 0 && sc >= maximum) {
          if (sc > maximum) { maximum = sc; endCells.clear(); }
          endCells.push_back({i, j + k});
        }
      }
    }
  }
  alignas(32) int16_t rm[16];
  _mm256_store_si256(reinterpret_cast<__m256i*>(rm), vRowMax);
  int rowMax = 0;
  for (int k = 0; k < 16; ++k) if ((int)rm[k] > rowMax) rowMax = (int)rm[k];
  for (; j < nB; ++j) {
    int sc = (int)prevRow[j - 1] + (int)rowSub[j - 1];
    if (sc <= 0) { sc = 0; trRow[j] = 0x8; }
    else {
      trRow[j] = 0x4;
      if (sc >= maximum) {
        if (sc > maximum) { maximum = sc; endCells.clear(); }
        endCells.push_back({i, j});
      }
      if (sc > rowMax) rowMax = sc;
    }
    curRow[j] = (int16_t)sc;
  }
  return rowMax;
}

// 16-lane AVX2 int16_t full row for boltzLocalStarts (gap-free SIMD fast-path per 16-column block).
__attribute__((target("avx2")))
inline int boltzFullRowAvx2I16(int i, int nB, const int16_t* prevRow, const int8_t* rowSub,
                               int16_t* curRow, uint8_t* trRow, int& maximum,
                               std::vector<std::pair<int, int>>& endCells) {
  constexpr int GAP = -1000;
  constexpr uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8;
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i v989 = _mm256_set1_epi16(989);
  const __m256i vStart = _mm256_set1_epi16(START);
  const __m256i vD = _mm256_set1_epi16(D);
  int rowMax = 0;
  int j = 1;
  for (; j + 15 < nB; j += 16) {
    const __m256i vPrevDiag = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevRow + j - 1));
    const __m256i vPrevUp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prevRow + j));
    const __m256i vGt = _mm256_or_si256(_mm256_cmpgt_epi16(vPrevDiag, v989), _mm256_cmpgt_epi16(vPrevUp, v989));
    if (curRow[j - 1] <= 1000 && _mm256_testz_si256(vGt, vGt)) {
      const __m128i vSub16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rowSub + j - 1));
      const __m256i vSub = _mm256_cvtepi8_epi16(vSub16);
      const __m256i vRaw = _mm256_add_epi16(vPrevDiag, vSub);
      const __m256i vPos = _mm256_cmpgt_epi16(vRaw, vZero);
      const __m256i vSc = _mm256_and_si256(vRaw, vPos);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(curRow + j), vSc);
      const __m256i vTr = _mm256_blendv_epi8(vStart, vD, vPos);
      const __m128i lo = _mm256_castsi256_si128(vTr);
      const __m128i hi = _mm256_extracti128_si256(vTr, 1);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(trRow + j), _mm_packus_epi16(lo, hi));
      const __m256i vGeMax = _mm256_and_si256(vPos, _mm256_cmpgt_epi16(vSc, _mm256_set1_epi16((int16_t)(maximum - 1))));
      const __m256i vGtRow = _mm256_cmpgt_epi16(vSc, _mm256_set1_epi16((int16_t)rowMax));
      if (!_mm256_testz_si256(vGeMax, vGeMax) || !_mm256_testz_si256(vGtRow, vGtRow)) {
        for (int k = 0; k < 16; ++k) {
          const int sc = (int)curRow[j + k];
          if (sc > 0 && sc >= maximum) {
            if (sc > maximum) { maximum = sc; endCells.clear(); }
            endCells.push_back({i, j + k});
          }
          if (sc > rowMax) rowMax = sc;
        }
      }
      continue;
    }
    for (int k = 0; k < 16; ++k) {
      const int jj = j + k;
      int score = (int)prevRow[jj - 1] + (int)rowSub[jj - 1];
      uint8_t t = D;
      int temp = (int)curRow[jj - 1] + GAP;
      if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
      temp = (int)prevRow[jj] + GAP;
      if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
      if (score <= 0) {
        score = 0;
        t = START;
      } else if ((t & D) && score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, jj});
      }
      trRow[jj] = t;
      if (score > maximum) maximum = score;
      curRow[jj] = (int16_t)score;
      if (score > rowMax) rowMax = score;
    }
  }
  for (; j < nB; ++j) {
    int score = (int)prevRow[j - 1] + (int)rowSub[j - 1];
    uint8_t t = D;
    int temp = (int)curRow[j - 1] + GAP;
    if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
    temp = (int)prevRow[j] + GAP;
    if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
    if (score <= 0) {
      score = 0;
      t = START;
    } else if ((t & D) && score >= maximum) {
      if (score > maximum) { maximum = score; endCells.clear(); }
      endCells.push_back({i, j});
    }
    trRow[j] = t;
    if (score > maximum) maximum = score;
    curRow[j] = (int16_t)score;
    if (score > rowMax) rowMax = score;
  }
  return rowMax;
}
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline int boltzGapFreeRowAvx512I16(int i, int nB, const int16_t* prevRow, const int8_t* rowSub,
                                     int16_t* curRow, uint8_t* trRow, int& maximum,
                                     std::vector<std::pair<int, int>>& endCells) {
  const __m512i vZero = _mm512_setzero_si512();
  const __m512i vStart = _mm512_set1_epi16(0x8);
  const __m512i vD = _mm512_set1_epi16(0x4);
  __m512i vRowMax = vZero;
  int j = 1;
  for (; j + 31 < nB; j += 32) {
    const __m512i vPrev = _mm512_loadu_si512(reinterpret_cast<const void*>(prevRow + j - 1));
    const __m256i vSub32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rowSub + j - 1));
    const __m512i vSub = _mm512_cvtepi8_epi16(vSub32);
    const __m512i vRaw = _mm512_add_epi16(vPrev, vSub);
    const __mmask32 mPos = _mm512_cmpgt_epi16_mask(vRaw, vZero);
    const __m512i vSc = _mm512_maskz_mov_epi16(mPos, vRaw);
    _mm512_storeu_si512(reinterpret_cast<void*>(curRow + j), vSc);
    vRowMax = _mm512_max_epi16(vRowMax, vSc);
    const __m512i vTr = _mm512_mask_blend_epi16(mPos, vStart, vD);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(trRow + j), _mm512_cvtepi16_epi8(vTr));
    const __mmask32 mGeMax = mPos & _mm512_cmpgt_epi16_mask(vSc, _mm512_set1_epi16((int16_t)(maximum - 1)));
    if (mGeMax != 0) {
      for (int k = 0; k < 32; ++k) {
        const int sc = (int)curRow[j + k];
        if (sc > 0 && sc >= maximum) {
          if (sc > maximum) { maximum = sc; endCells.clear(); }
          endCells.push_back({i, j + k});
        }
      }
    }
  }
  alignas(64) int16_t rm[32];
  _mm512_store_si512(reinterpret_cast<void*>(rm), vRowMax);
  int rowMax = 0;
  for (int k = 0; k < 32; ++k) if ((int)rm[k] > rowMax) rowMax = (int)rm[k];
  for (; j < nB; ++j) {
    int sc = (int)prevRow[j - 1] + (int)rowSub[j - 1];
    if (sc <= 0) { sc = 0; trRow[j] = 0x8; }
    else {
      trRow[j] = 0x4;
      if (sc >= maximum) {
        if (sc > maximum) { maximum = sc; endCells.clear(); }
        endCells.push_back({i, j});
      }
      if (sc > rowMax) rowMax = sc;
    }
    curRow[j] = (int16_t)sc;
  }
  return rowMax;
}

__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline int boltzFullRowAvx512I16(int i, int nB, const int16_t* prevRow, const int8_t* rowSub,
                                  int16_t* curRow, uint8_t* trRow, int& maximum,
                                  std::vector<std::pair<int, int>>& endCells) {
  constexpr int GAP = -1000;
  constexpr uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8;
  const __m512i vZero = _mm512_setzero_si512();
  const __m512i v989 = _mm512_set1_epi16(989);
  const __m512i vStart = _mm512_set1_epi16(START);
  const __m512i vD = _mm512_set1_epi16(D);
  int rowMax = 0;
  int j = 1;
  for (; j + 31 < nB; j += 32) {
    const __m512i vPrevDiag = _mm512_loadu_si512(reinterpret_cast<const void*>(prevRow + j - 1));
    const __m512i vPrevUp = _mm512_loadu_si512(reinterpret_cast<const void*>(prevRow + j));
    const __mmask32 mGt = _mm512_cmpgt_epi16_mask(vPrevDiag, v989) | _mm512_cmpgt_epi16_mask(vPrevUp, v989);
    if (curRow[j - 1] <= 1000 && mGt == 0) {
      const __m256i vSub32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rowSub + j - 1));
      const __m512i vSub = _mm512_cvtepi8_epi16(vSub32);
      const __m512i vRaw = _mm512_add_epi16(vPrevDiag, vSub);
      const __mmask32 mPos = _mm512_cmpgt_epi16_mask(vRaw, vZero);
      const __m512i vSc = _mm512_maskz_mov_epi16(mPos, vRaw);
      _mm512_storeu_si512(reinterpret_cast<void*>(curRow + j), vSc);
      const __m512i vTr = _mm512_mask_blend_epi16(mPos, vStart, vD);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(trRow + j), _mm512_cvtepi16_epi8(vTr));
      const __mmask32 mGeMax = mPos & _mm512_cmpgt_epi16_mask(vSc, _mm512_set1_epi16((int16_t)(maximum - 1)));
      const __mmask32 mGtRow = _mm512_cmpgt_epi16_mask(vSc, _mm512_set1_epi16((int16_t)rowMax));
      if ((mGeMax | mGtRow) != 0) {
        for (int k = 0; k < 32; ++k) {
          const int sc = (int)curRow[j + k];
          if (sc > 0 && sc >= maximum) {
            if (sc > maximum) { maximum = sc; endCells.clear(); }
            endCells.push_back({i, j + k});
          }
          if (sc > rowMax) rowMax = sc;
        }
      }
      continue;
    }
    for (int k = 0; k < 32; ++k) {
      const int jj = j + k;
      int score = (int)prevRow[jj - 1] + (int)rowSub[jj - 1];
      uint8_t t = D;
      int temp = (int)curRow[jj - 1] + GAP;
      if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
      temp = (int)prevRow[jj] + GAP;
      if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
      if (score <= 0) {
        score = 0;
        t = START;
      } else if ((t & D) && score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, jj});
      }
      trRow[jj] = t;
      if (score > maximum) maximum = score;
      curRow[jj] = (int16_t)score;
      if (score > rowMax) rowMax = score;
    }
  }
  for (; j < nB; ++j) {
    int score = (int)prevRow[j - 1] + (int)rowSub[j - 1];
    uint8_t t = D;
    int temp = (int)curRow[j - 1] + GAP;
    if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
    temp = (int)prevRow[j] + GAP;
    if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
    if (score <= 0) {
      score = 0;
      t = START;
    } else if ((t & D) && score >= maximum) {
      if (score > maximum) { maximum = score; endCells.clear(); }
      endCells.push_back({i, j});
    }
    trRow[j] = t;
    if (score > maximum) maximum = score;
    curRow[j] = (int16_t)score;
    if (score > rowMax) rowMax = score;
  }
  return rowMax;
}
#endif
#if LF_TEMPLATES_ARM_NEON
inline int boltzGapFreeRowNeonI16(int i, int nB, const int16_t* prevRow, const int8_t* rowSub,
                                  int16_t* curRow, uint8_t* trRow, int& maximum,
                                  std::vector<std::pair<int, int>>& endCells) {
  const int16x8_t vZero = vdupq_n_s16(0);
  const uint16x8_t vStart = vdupq_n_u16(0x8);
  const uint16x8_t vD = vdupq_n_u16(0x4);
  int16x8_t vRowMax = vZero;
  int j = 1;
  for (; j + 7 < nB; j += 8) {
    const int16x8_t vPrev = vld1q_s16(prevRow + j - 1);
    const int16x8_t vSub = vmovl_s8(vld1_s8(rowSub + j - 1));
    const int16x8_t vRaw = vaddq_s16(vPrev, vSub);
    const uint16x8_t vPos = vcgtq_s16(vRaw, vZero);
    const int16x8_t vSc = vmaxq_s16(vRaw, vZero);
    vst1q_s16(curRow + j, vSc);
    vRowMax = vmaxq_s16(vRowMax, vSc);
    vst1_u8(trRow + j, vmovn_u16(vbslq_u16(vPos, vD, vStart)));
    const int blkMax = (int)vmaxvq_s16(vSc);
    if (blkMax > 0 && blkMax >= maximum) {
      for (int k = 0; k < 8; ++k) {
        const int sc = (int)curRow[j + k];
        if (sc > 0 && sc >= maximum) {
          if (sc > maximum) { maximum = sc; endCells.clear(); }
          endCells.push_back({i, j + k});
        }
      }
    }
  }
  int rowMax = (int)vmaxvq_s16(vRowMax);
  for (; j < nB; ++j) {
    int sc = (int)prevRow[j - 1] + (int)rowSub[j - 1];
    if (sc <= 0) { sc = 0; trRow[j] = 0x8; }
    else {
      trRow[j] = 0x4;
      if (sc >= maximum) {
        if (sc > maximum) { maximum = sc; endCells.clear(); }
        endCells.push_back({i, j});
      }
      if (sc > rowMax) rowMax = sc;
    }
    curRow[j] = (int16_t)sc;
  }
  return rowMax;
}

inline int boltzFullRowNeonI16(int i, int nB, const int16_t* prevRow, const int8_t* rowSub,
                               int16_t* curRow, uint8_t* trRow, int& maximum,
                               std::vector<std::pair<int, int>>& endCells) {
  constexpr int GAP = -1000;
  constexpr uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8;
  const int16x8_t vZero = vdupq_n_s16(0);
  const uint16x8_t vStart = vdupq_n_u16(START);
  const uint16x8_t vD = vdupq_n_u16(D);
  int rowMax = 0;
  int j = 1;
  for (; j + 7 < nB; j += 8) {
    const int16x8_t vPrevDiag = vld1q_s16(prevRow + j - 1);
    const int16x8_t vPrevUp = vld1q_s16(prevRow + j);
    if (curRow[j - 1] <= 1000 && vmaxvq_s16(vmaxq_s16(vPrevDiag, vPrevUp)) <= 989) {
      const int16x8_t vSub = vmovl_s8(vld1_s8(rowSub + j - 1));
      const int16x8_t vRaw = vaddq_s16(vPrevDiag, vSub);
      const uint16x8_t vPos = vcgtq_s16(vRaw, vZero);
      const int16x8_t vSc = vmaxq_s16(vRaw, vZero);
      vst1q_s16(curRow + j, vSc);
      vst1_u8(trRow + j, vmovn_u16(vbslq_u16(vPos, vD, vStart)));
      const int blkMax = (int)vmaxvq_s16(vSc);
      if ((blkMax > 0 && blkMax >= maximum) || blkMax > rowMax) {
        for (int k = 0; k < 8; ++k) {
          const int sc = (int)curRow[j + k];
          if (sc > 0 && sc >= maximum) {
            if (sc > maximum) { maximum = sc; endCells.clear(); }
            endCells.push_back({i, j + k});
          }
          if (sc > rowMax) rowMax = sc;
        }
      }
      continue;
    }
    for (int k = 0; k < 8; ++k) {
      const int jj = j + k;
      int score = (int)prevRow[jj - 1] + (int)rowSub[jj - 1];
      uint8_t t = D;
      int temp = (int)curRow[jj - 1] + GAP;
      if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
      temp = (int)prevRow[jj] + GAP;
      if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
      if (score <= 0) {
        score = 0;
        t = START;
      } else if ((t & D) && score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, jj});
      }
      trRow[jj] = t;
      if (score > maximum) maximum = score;
      curRow[jj] = (int16_t)score;
      if (score > rowMax) rowMax = score;
    }
  }
  for (; j < nB; ++j) {
    int score = (int)prevRow[j - 1] + (int)rowSub[j - 1];
    uint8_t t = D;
    int temp = (int)curRow[j - 1] + GAP;
    if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
    temp = (int)prevRow[j] + GAP;
    if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
    if (score <= 0) {
      score = 0;
      t = START;
    } else if ((t & D) && score >= maximum) {
      if (score > maximum) { maximum = score; endCells.clear(); }
      endCells.push_back({i, j});
    }
    trRow[j] = t;
    if (score > maximum) maximum = score;
    curRow[j] = (int16_t)score;
    if (score > rowMax) rowMax = score;
  }
  return rowMax;
}
#endif

// Where each optimal local alignment of query against template starts, in the order Boltz-2 2.2.1 reads them: its
// get_local_alignments (boltz/data/parse/schema.py) iterates Biopython's PairwiseAligner - scoring "blastp", mode
// "local", every gap -1000 - and this is that aligner's Smith-Waterman fill and path generator
// (Bio/Align/_pairwisealigner.c SMITHWATERMAN_ALIGN, PathGenerator_next_smithwaterman, Biopython 1.84) step for step:
// the same ties, end points and order. Every score is an integer, so its epsilon comparisons are exact ones here.
// align.js boltzLocalStarts is the twin.
inline std::vector<std::pair<int, int>> boltzLocalStarts(const std::string& query, const std::string& tmpl) {
  static const int8_t M[27][27] = {
    { 4,-2, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-1,-2,-1,-1,-1,-1, 1, 0, 0, 0,-3,-1,-2,-1,-4},
    {-2, 4,-3, 4, 1,-3,-1, 0,-3,-3, 0,-4,-3, 4,-1,-2, 0,-1, 0,-1,-3,-3,-4,-1,-3, 0,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    {-2, 4,-3, 6, 2,-3,-1,-1,-3,-3,-1,-4,-3, 1,-1,-1, 0,-2, 0,-1,-3,-3,-4,-1,-3, 1,-4},
    {-1, 1,-4, 2, 5,-3,-2, 0,-3,-3, 1,-3,-2, 0,-1,-1, 2, 0, 0,-1,-4,-2,-3,-1,-2, 4,-4},
    {-2,-3,-2,-3,-3, 6,-3,-1, 0, 0,-3, 0, 0,-3,-1,-4,-3,-3,-2,-2,-2,-1, 1,-1, 3,-3,-4},
    { 0,-1,-3,-1,-2,-3, 6,-2,-4,-4,-2,-4,-3, 0,-1,-2,-2,-2, 0,-2,-3,-3,-2,-1,-3,-2,-4},
    {-2, 0,-3,-1, 0,-1,-2, 8,-3,-3,-1,-3,-2, 1,-1,-2, 0, 0,-1,-2,-3,-3,-2,-1, 2, 0,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 4, 3,-3, 2, 1,-3,-1,-3,-3,-3,-2,-1,-1, 3,-3,-1,-1,-3,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 3, 3,-3, 3, 2,-3,-1,-3,-2,-2,-2,-1,-1, 2,-2,-1,-1,-3,-4},
    {-1, 0,-3,-1, 1,-3,-2,-1,-3,-3, 5,-2,-1, 0,-1,-1, 1, 2, 0,-1,-3,-2,-3,-1,-2, 1,-4},
    {-1,-4,-1,-4,-3, 0,-4,-3, 2, 3,-2, 4, 2,-3,-1,-3,-2,-2,-2,-1,-1, 1,-2,-1,-1,-3,-4},
    {-1,-3,-1,-3,-2, 0,-3,-2, 1, 2,-1, 2, 5,-2,-1,-2, 0,-1,-1,-1,-1, 1,-1,-1,-1,-1,-4},
    {-2, 4,-3, 1, 0,-3, 0, 1,-3,-3, 0,-3,-2, 6,-1,-2, 0, 0, 1, 0,-3,-3,-4,-1,-2, 0,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-1,-2,-3,-1,-1,-4,-2,-2,-3,-3,-1,-3,-2,-2,-1, 7,-1,-2,-1,-1,-3,-2,-4,-1,-3,-1,-4},
    {-1, 0,-3, 0, 2,-3,-2, 0,-3,-2, 1,-2, 0, 0,-1,-1, 5, 1, 0,-1,-3,-2,-2,-1,-1, 4,-4},
    {-1,-1,-3,-2, 0,-3,-2, 0,-3,-2, 2,-2,-1, 0,-1,-2, 1, 5,-1,-1,-3,-3,-3,-1,-2, 0,-4},
    { 1, 0,-1, 0, 0,-2, 0,-1,-2,-2, 0,-2,-1, 1,-1,-1, 0,-1, 4, 1,-1,-2,-3,-1,-2, 0,-4},
    { 0,-1,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1, 1, 5,-1, 0,-2,-1,-2,-1,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    { 0,-3,-1,-3,-2,-1,-3,-3, 3, 2,-2, 1, 1,-3,-1,-2,-2,-3,-2, 0,-1, 4,-3,-1,-1,-2,-4},
    {-3,-4,-2,-4,-3, 1,-2,-2,-3,-2,-3,-2,-1,-4,-1,-4,-2,-3,-3,-2,-2,-3,11,-1, 2,-2,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-2,-3,-2,-3,-2, 3,-3, 2,-1,-1,-2,-1,-1,-2,-1,-3,-1,-2,-2,-2,-2,-1, 2,-1, 7,-2,-4},
    {-1, 0,-3, 1, 4,-3,-2, 0,-3,-3, 1,-3,-1, 0,-1,-1, 4, 0, 0,-1,-3,-2,-2,-1,-2, 4,-4},
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1},
  };
  const int nA = (int)query.size(), nB = (int)tmpl.size();
  if (nA == 0 || nB == 0) return {};
  const std::vector<int> sA = blastpCodes(query, "the query"), sB = blastpCodes(tmpl, "the template");
  std::vector<uint8_t> sB8((size_t)nB);
  for (int j = 0; j < nB; ++j) sB8[(size_t)j] = (uint8_t)sB[(size_t)j];
  const int GAP = -1000;
  const uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8, END = 0x10, DONE = 0x3, NONE = 0x7;
  const size_t width = (size_t)nB + 1;
  std::unique_ptr<uint8_t[]> trace(new uint8_t[(size_t)(nA + 1) * width]);
  std::memset(trace.get(), START, width);
  for (int i = 1; i <= nA; ++i) trace[(size_t)i * width] = START;
  std::vector<int8_t> rowSub((size_t)nB);
  std::vector<std::pair<int, int>> endCells;
  int maximum = 0;
  int prevRowMax = 0;
#if (LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)) || LF_TEMPLATES_ARM_NEON
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
  const bool useAvx512 = useAvx2 && detail::hasAvx512BwVlPopcnt();
#endif
  if (
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      useAvx2 &&
#endif
      std::min(nA, nB) <= 2900) {
    std::vector<int16_t> prevRow16((size_t)nB + 1, 0), curRow16((size_t)nB + 1, 0);
    // (SELECT_TRACE_SMITH_WATERMAN_HVD: the interior; _D: the last row and column, which take no gap)
    auto tailCell16 = [&](int i, int j, int diagonal, int8_t sub, uint8_t* trRow) {
      int score = diagonal + (int)sub;
      uint8_t t = D;
      if (score <= 0) {
        score = 0;
      } else if (score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, j});
      }
      trRow[j] = t;
      curRow16[j] = (int16_t)score;
      return score;
    };
    for (int i = 1; i < nA; ++i) {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      fillSubRowBlastpAvx2(M[sA[i - 1]], sB8.data(), nB, rowSub.data());
#else
      fillSubRowBlastpNeon(M[sA[i - 1]], sB8.data(), nB, rowSub.data());
#endif
      uint8_t* trRow = trace.get() + (size_t)i * width;
      curRow16[0] = 0;
      int rowMax = 0;
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512) {
        rowMax = prevRowMax <= 989
            ? boltzGapFreeRowAvx512I16(i, nB, prevRow16.data(), rowSub.data(), curRow16.data(), trRow, maximum, endCells)
            : boltzFullRowAvx512I16(i, nB, prevRow16.data(), rowSub.data(), curRow16.data(), trRow, maximum, endCells);
      } else
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      {
        rowMax = prevRowMax <= 989
            ? boltzGapFreeRowAvx2I16(i, nB, prevRow16.data(), rowSub.data(), curRow16.data(), trRow, maximum, endCells)
            : boltzFullRowAvx2I16(i, nB, prevRow16.data(), rowSub.data(), curRow16.data(), trRow, maximum, endCells);
      }
#else
      {
        rowMax = prevRowMax <= 989
            ? boltzGapFreeRowNeonI16(i, nB, prevRow16.data(), rowSub.data(), curRow16.data(), trRow, maximum, endCells)
            : boltzFullRowNeonI16(i, nB, prevRow16.data(), rowSub.data(), curRow16.data(), trRow, maximum, endCells);
      }
#endif
      const int lastSc = tailCell16(i, nB, (int)prevRow16[nB - 1], rowSub[nB - 1], trRow);
      if (lastSc > rowMax) rowMax = lastSc;
      prevRowMax = rowMax;
      std::swap(prevRow16, curRow16);
    }
    {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      fillSubRowBlastpAvx2(M[sA[nA - 1]], sB8.data(), nB, rowSub.data());
#else
      fillSubRowBlastpNeon(M[sA[nA - 1]], sB8.data(), nB, rowSub.data());
#endif
      uint8_t* trRow = trace.get() + (size_t)nA * width;
      curRow16[0] = 0;
      for (int j = 1; j <= nB; ++j) tailCell16(nA, j, (int)prevRow16[j - 1], rowSub[j - 1], trRow);
    }
  } else
#endif
  {
    std::vector<int> prevRow((size_t)nB + 1, 0), curRow((size_t)nB + 1, 0);
    // (SELECT_TRACE_SMITH_WATERMAN_HVD: the interior; _D: the last row and column, which take no gap)
    auto tailCell = [&](int i, int j, int diagonal, int8_t sub, uint8_t* trRow) {
      int score = diagonal + (int)sub;
      uint8_t t = D;
      if (score <= 0) {
        score = 0;
      } else if (score >= maximum) {
        if (score > maximum) { maximum = score; endCells.clear(); }
        endCells.push_back({i, j});
      }
      trRow[j] = t;
      curRow[j] = score;
      return score;
    };
    for (int i = 1; i < nA; ++i) {
      const int8_t* mRow = M[sA[i - 1]];
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) fillSubRowBlastpAvx2(mRow, sB8.data(), nB, rowSub.data());
      else
#endif
        for (int j = 0; j < nB; ++j) rowSub[j] = mRow[sB8[j]];
      uint8_t* trRow = trace.get() + (size_t)i * width;
      curRow[0] = 0;
      int rowMax = 0;
      // When max(prevRow) <= 989 (1000 - max(M)=11), neither H nor V gaps (-1000) can exceed 0 anywhere in row i.
      if (prevRowMax <= 989) {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
        if (useAvx2) {
          rowMax = boltzGapFreeRowAvx2(i, nB, prevRow.data(), rowSub.data(), curRow.data(), trRow, maximum, endCells);
        } else
#endif
        {
          const int* pR = prevRow.data();
          int* cR = curRow.data();
          const int8_t* rS = rowSub.data();
          for (int j = 1; j < nB; ++j) {
            int sc = pR[j - 1] + (int)rS[j - 1];
            if (sc <= 0) { sc = 0; trRow[j] = START; }
            else {
              trRow[j] = D;
              if (sc >= maximum) {
                if (sc > maximum) { maximum = sc; endCells.clear(); }
                endCells.push_back({i, j});
              }
              if (sc > rowMax) rowMax = sc;
            }
            cR[j] = sc;
          }
        }
      } else {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
        if (useAvx2) {
          rowMax = boltzFullRowAvx2(i, nB, prevRow.data(), rowSub.data(), curRow.data(), trRow, maximum, endCells);
        } else
#endif
        {
          const int* pR = prevRow.data();
          int* cR = curRow.data();
          const int8_t* rS = rowSub.data();
          for (int j = 1; j < nB; ++j) {
            int score = pR[j - 1] + (int)rS[j - 1];
            uint8_t t = D;
            int temp = cR[j - 1] + GAP;
            if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
            temp = pR[j] + GAP;
            if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
            if (score <= 0) {
              score = 0;
              t = START;
            } else if ((t & D) && score >= maximum) {
              if (score > maximum) { maximum = score; endCells.clear(); }
              endCells.push_back({i, j});
            }
            trRow[j] = t;
            if (score > maximum) maximum = score;
            cR[j] = score;
            if (score > rowMax) rowMax = score;
          }
        }
      }
      const int lastSc = tailCell(i, nB, prevRow[nB - 1], rowSub[nB - 1], trRow);
      if (lastSc > rowMax) rowMax = lastSc;
      prevRowMax = rowMax;
      std::swap(prevRow, curRow);
    }
    {
      const int8_t* mRow = M[sA[nA - 1]];
      uint8_t* trRow = trace.get() + (size_t)nA * width;
      curRow[0] = 0;
      for (int j = 1; j <= nB; ++j) tailCell(nA, j, prevRow[j - 1], mRow[sB8[j - 1]], trRow);
    }
  }
  if (maximum == 0 || endCells.empty()) return {};
  for (const auto& ec : endCells) trace[(size_t)ec.first * width + (size_t)ec.second] |= END;
  const int firstEndI = endCells.front().first;
  const int firstEndJ = endCells.front().second;
  // Fast zero-alloc single-path traceback: when only one END exists and every ancestor back to START is a unique D step,
  // pruning cannot alter any cell before (firstEndI, firstEndJ) and no tie branches exist.
  if (endCells.size() == 1) {
    int a = firstEndI, b = firstEndJ;
    if ((trace[(size_t)a * width + (size_t)b] & D) == D) {
      --a; --b;
      for (;;) {
        const uint8_t t = trace[(size_t)a * width + (size_t)b];
        if (t == START) return {{a, b}};
        if (t != D) break;
        --a; --b;
      }
    }
  }
  // no zero-score extension: a point no START reaches loses its traces and cannot end a path, and nothing extends past
  // an end point
  // Every cell lexicographically before (firstEndI, firstEndJ) has path == 1 and unchanged trace.
  std::vector<uint8_t> pPrev(width, 1), pRow(width, 1);
  for (int a = firstEndI; a <= nA; ++a) {
    const int bStart = (a == firstEndI) ? firstEndJ : 1;
    uint8_t* trRow = trace.get() + (size_t)a * width;
    if (bStart > 1) std::memset(pRow.data(), 1, (size_t)bStart);
    else pRow[0] = 1;
    for (int b = bStart; b <= nB; ++b) {
      uint8_t t = trRow[b];
      if (!pPrev[b - 1]) t &= (uint8_t)~D;
      if (!pRow[b - 1]) t &= (uint8_t)~H;
      if (!pPrev[b]) t &= (uint8_t)~V;
      if (t & (START | H | V | D)) pRow[b] = (t & END) ? 0 : 1;
      else { pRow[b] = 0; t = 0; }
      trRow[b] = t;
    }
    std::swap(pPrev, pRow);
  }
  std::vector<uint8_t> path((size_t)(nA + 1) * width, 0);
  path[0] = maximum == 0 ? NONE : 0;
  // PathGenerator_next_smithwaterman, until it is done
  std::vector<std::pair<int, int>> starts;
  int iA = 0, iB = 0;
  bool firstScan = true;
  auto at = [&](int a, int b) { return (size_t)a * width + (size_t)b; };
  for (;;) {
    if (path[0] == DONE || path[0] == NONE) break;
    int a = iA, b = iB;
    uint8_t t = 0;
    uint8_t p = path[at(a, b)];
    if (p) {
      for (;;) {
        if (p == H) {
          t = trace[at(a, ++b)];
          if (t & V) { path[at(--a, b)] = V; break; }
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else if (p == V) {
          t = trace[at(++a, b)];
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else { ++a; ++b; }
        p = path[at(a, b)];
        if (!p) break;
      }
    }
    if (p) t = trace[at(a, b)];
    else {
      if (firstScan) { a = firstEndI; b = firstEndJ - 1; firstScan = false; }
      bool found = false;
      for (;;) {
        if (b < nB) ++b;
        else if (a < nA) { ++a; b = 0; }
        else break;
        t = trace[at(a, b)];
        if (t & END) { t &= D; found = true; break; }
      }
      if (!found) { path[0] = DONE; break; }
      path[at(a, b)] = 0;
    }
    for (;;) {
      if (t & H) { --b; path[at(a, b)] = H; }
      else if (t & V) { --a; path[at(a, b)] = V; }
      else if (t & D) { --a; --b; path[at(a, b)] = D; }
      else if (t & START) { iA = a; iB = b; starts.push_back({a, b}); break; }
      else throw std::runtime_error("boltzLocalStarts: a path with no start");
      t = trace[at(a, b)];
    }
  }
  return starts;
}
// Boltz-2's query-to-template map for a template it aligns itself (colabfold-jax template_policy.boltz_offset_map):
// each optimal local alignment's offset, template start less query start, applied by process_template_features
// (boltz/data/feature/featurizerv2.py) to every query residue with a template residue at that offset - inside the
// aligned block or not - a later alignment overwriting an earlier one. Empty when nothing aligns: Boltz-2 then has no
// template there. In insertion order, as align.js boltzOffsetMap's Map.
inline std::vector<std::pair<int, int>> boltzOffsetMap(const std::string& query, const std::string& tmpl) {
  std::vector<std::pair<int, int>> map;
  std::vector<int> slot(query.size(), -1);
  for (const auto& s : boltzLocalStarts(query, tmpl)) {
    int offset = s.second - s.first;
    for (int q = std::max(0, -offset); q < std::min((int)query.size(), (int)tmpl.size() - offset); ++q) {
      if (slot[q] < 0) { slot[q] = (int)map.size(); map.push_back({q, q + offset}); }
      else map[slot[q]].second = q + offset;
    }
  }
  return map;
}

// a JS Map<number, number>, in insertion order (a re-set key keeps its place)
struct IndexMap {
  std::vector<std::pair<int, int>> e;
  std::unordered_map<int, size_t> pos;
  void set(int k, int v) {
    if (pos.empty() && e.size() < 16) {
      for (auto& p : e) if (p.first == k) { p.second = v; return; }
      e.push_back({k, v});
      return;
    }
    if (pos.empty()) {
      pos.reserve(e.size() * 2 + 16);
      for (size_t i = 0; i < e.size(); ++i) pos[e[i].first] = i;
    }
    auto [it, inserted] = pos.emplace(k, e.size());
    if (!inserted) { e[it->second].second = v; return; }
    e.push_back({k, v});
  }
};

// gemmi.one_letter_code, as Boltz-2's parse_polymer spells a template chain's sequence (gemmi 0.6.5): the twenty, and
// SEC U, PYL O, ASX B, GLX Z, TRY W; every other name X - MSE and a modified residue among them
inline char gemmiOneLetter(const std::string& name) {
  char one = oneLetterView(name);
  if (one) return one;
  if (name.size() == 3) {
    switch (packRes3(name[0], name[1], name[2])) {
      case packRes3('S','E','C'): return 'U';
      case packRes3('P','Y','L'): return 'O';
      case packRes3('A','S','X'): return 'B';
      case packRes3('G','L','X'): return 'Z';
      case packRes3('T','R','Y'): return 'W';
      default: break;
    }
  }
  return 'X';
}
// gemmi's are_connected3 for a polypeptide (gemmi 0.6.5 polyheur.hpp): C to the next N within 1.5 peptide bonds, else
// CA to CA within 5 A, else not connected
inline bool gemmiConnected(const TemplateResidue& r1, const TemplateResidue& r2) {
  auto near = [](const std::array<double, 3>& a, const std::array<double, 3>& b, double limit) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz < limit * limit;
  };
  const auto* c = r1.atom("C");
  const auto* n = r2.atom("N");
  if (c && n) return near(*c, *n, 1.341 * 1.5);
  const auto* a = r1.atom("CA");
  const auto* b = r2.atom("CA");
  if (a && b) return near(*a, *b, 5.0);
  return false;
}

#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
// Exact 16-lane AVX2 int16_t row kernel for gemmiMatchString using Hillis-Steele parallel-prefix horizontal gap scan.
// Because gapx in {-3, -1} <= gape (-1), F has no cyclic dependence on F[t], so all 5 traceback bits match bit-exact.
__attribute__((target("avx2")))
inline void gemmiRowAvx2I16(int Q, int16_t ti, int16_t h1Init, int16_t fInit, int16_t gapx,
                            const int16_t* qPtr, int16_t* hPtr, int16_t* ePtr, uint8_t* zRow) {
  const __m256i vTi = _mm256_set1_epi16(ti);
  const __m256i vOne = _mm256_set1_epi16(1);
  const __m256i vNegOne = _mm256_set1_epi16(-1);
  const __m256i vTwo = _mm256_set1_epi16(2);
  const __m256i vGapoe = _mm256_set1_epi16(-2);
  const __m256i vGapx = _mm256_set1_epi16(gapx);
  const __m256i vBit08 = _mm256_set1_epi16(0x08);
  const __m256i vBit10 = _mm256_set1_epi16(0x10);
  const __m256i vNegInf = _mm256_set1_epi16(-30000);
  const __m256i vRamp = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m256i vRamp1 = _mm256_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
  int16_t h1 = h1Init;
  int16_t f = fInit;
  int j = 0;
  for (; j + 16 <= Q; j += 16) {
    const __m256i vHPrev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hPtr + j));
    const __m256i vE = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ePtr + j));
    const __m256i vQ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qPtr + j));
    const __m256i vSub = _mm256_blendv_epi8(vNegOne, vOne, _mm256_cmpeq_epi16(vQ, vTi));
    const __m256i vDiag = _mm256_add_epi16(vHPrev, vSub);
    const __m256i vElt = _mm256_cmpgt_epi16(vE, vDiag);
    const __m256i vH0 = _mm256_max_epi16(vDiag, vE);
    const __m256i vDir0 = _mm256_and_si256(vElt, vOne);

    // Parallel-prefix F[0..15]: F[k] + k = max(f + 0, max_{0<=t<k}(H0[t] + gapx + t + 1)).
    const __m256i vSeed = _mm256_add_epi16(_mm256_add_epi16(vH0, vGapx), vRamp1);
    const __m256i vFCarry = _mm256_permute2x128_si256(_mm256_set1_epi16(f), vSeed, 0x20);
    __m256i p = _mm256_alignr_epi8(vSeed, vFCarry, 14);
    p = _mm256_max_epi16(p, _mm256_alignr_epi8(p, vNegInf, 14));
    p = _mm256_max_epi16(p, _mm256_alignr_epi8(p, vNegInf, 12));
    p = _mm256_max_epi16(p, _mm256_alignr_epi8(p, vNegInf, 8));
    const __m256i vLoHi = _mm256_shufflehi_epi16(p, 0xFF);
    const __m256i vP7 = _mm256_permute4x64_epi64(vLoHi, 0x55);
    p = _mm256_max_epi16(p, _mm256_permute2x128_si256(vNegInf, vP7, 0x20));
    const __m256i vF = _mm256_sub_epi16(p, vRamp);

    // Exact direction & H/E/F updates: if (h0 <= f) { dir = 2; hNew = f; }
    const __m256i vH0GtF = _mm256_cmpgt_epi16(vH0, vF);
    const __m256i vHNew = _mm256_blendv_epi8(vF, vH0, vH0GtF);
    const __m256i vDir = _mm256_blendv_epi8(vTwo, vDir0, vH0GtF);

    // Shift [h1, hNew[0..14]] into hPtr[j..j+15]
    const __m256i vHCarry = _mm256_permute2x128_si256(_mm256_set1_epi16(h1), vHNew, 0x20);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(hPtr + j), _mm256_alignr_epi8(vHNew, vHCarry, 14));

    const __m256i vEOpen = _mm256_add_epi16(vHNew, vGapoe);
    const __m256i vEExt = _mm256_sub_epi16(vE, vOne);
    const __m256i vEExtGt = _mm256_cmpgt_epi16(vEExt, vEOpen);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ePtr + j), _mm256_max_epi16(vEExt, vEOpen));

    const __m256i vFOpen = _mm256_add_epi16(vHNew, vGapx);
    const __m256i vFExt = _mm256_sub_epi16(vF, vOne);
    const __m256i vFExtGt = _mm256_cmpgt_epi16(vFExt, vFOpen);

    const __m256i vCode16 = _mm256_or_si256(
        vDir,
        _mm256_or_si256(_mm256_and_si256(vEExtGt, vBit08), _mm256_and_si256(vFExtGt, vBit10)));
    const __m128i lo = _mm256_castsi256_si128(vCode16);
    const __m128i hi = _mm256_extracti128_si256(vCode16, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zRow + j), _mm_packus_epi16(lo, hi));

    h1 = (int16_t)_mm_extract_epi16(_mm256_extracti128_si256(vHNew, 1), 7);
    const int16_t f15Ext = (int16_t)(_mm_extract_epi16(_mm256_extracti128_si256(vF, 1), 7) - 1);
    const int16_t h15Open = (int16_t)(h1 + gapx);
    f = f15Ext > h15Open ? f15Ext : h15Open;
  }
  for (; j < Q; ++j) {
    int16_t h = hPtr[j], e = ePtr[j];
    hPtr[j] = h1;
    h = (int16_t)(h + (qPtr[j] == ti ? 1 : -1));
    uint8_t direction = 0;
    if (h < e) { direction = 1; h = e; }
    if (h <= f) { direction = 2; h = f; }
    h1 = h;
    int16_t hOpen = (int16_t)(h - 2);
    e = (int16_t)(e - 1);
    if (e > hOpen) direction |= 0x08; else e = hOpen;
    ePtr[j] = e;
    hOpen = (int16_t)(h1 + gapx);
    f = (int16_t)(f - 1);
    if (f > hOpen) direction |= 0x10; else f = hOpen;
    zRow[j] = direction;
  }
  hPtr[Q] = h1;
  ePtr[Q] = -30000;
}
#endif
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
// Exact 32-lane AVX-512 int16_t row kernel for gemmiMatchString via 5-step Hillis-Steele horizontal gap scan.
__attribute__((target("avx512f,avx512bw,avx512vl,popcnt")))
inline void gemmiRowAvx512I16(int Q, int16_t ti, int16_t h1Init, int16_t fInit, int16_t gapx,
                              const int16_t* qPtr, int16_t* hPtr, int16_t* ePtr, uint8_t* zRow) {
  alignas(64) static constexpr int16_t kRamp[32] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  alignas(64) static constexpr int16_t kRamp1[32] = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
      17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
  alignas(64) static constexpr int16_t kIdxR1[32] = {
      0, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
      47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62};
  alignas(64) static constexpr int16_t kIdxCross8[32] = {
      0, 0, 0, 0, 0, 0, 0, 0, 39, 39, 39, 39, 39, 39, 39, 39,
      0, 0, 0, 0, 0, 0, 0, 0, 55, 55, 55, 55, 55, 55, 55, 55};
  alignas(64) static constexpr int16_t kIdxCross16[32] = {
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47};
  const __m512i vTi = _mm512_set1_epi16(ti);
  const __m512i vOne = _mm512_set1_epi16(1);
  const __m512i vNegOne = _mm512_set1_epi16(-1);
  const __m512i vTwo = _mm512_set1_epi16(2);
  const __m512i vGapoe = _mm512_set1_epi16(-2);
  const __m512i vGapx = _mm512_set1_epi16(gapx);
  const __m512i vBit08 = _mm512_set1_epi16(0x08);
  const __m512i vBit10 = _mm512_set1_epi16(0x10);
  const __m512i vNegInf = _mm512_set1_epi16(-30000);
  const __m512i vRamp = _mm512_load_si512(reinterpret_cast<const void*>(kRamp));
  const __m512i vRamp1 = _mm512_load_si512(reinterpret_cast<const void*>(kRamp1));
  const __m512i vIdxR1 = _mm512_load_si512(reinterpret_cast<const void*>(kIdxR1));
  const __m512i vIdxCross8 = _mm512_load_si512(reinterpret_cast<const void*>(kIdxCross8));
  const __m512i vIdxCross16 = _mm512_load_si512(reinterpret_cast<const void*>(kIdxCross16));
  int16_t h1 = h1Init;
  int16_t f = fInit;
  int j = 0;
  for (; j + 32 <= Q; j += 32) {
    const __m512i vHPrev = _mm512_loadu_si512(reinterpret_cast<const void*>(hPtr + j));
    const __m512i vE = _mm512_loadu_si512(reinterpret_cast<const void*>(ePtr + j));
    const __m512i vQ = _mm512_loadu_si512(reinterpret_cast<const void*>(qPtr + j));
    const __m512i vSub = _mm512_mask_blend_epi16(_mm512_cmpeq_epi16_mask(vQ, vTi), vNegOne, vOne);
    const __m512i vDiag = _mm512_add_epi16(vHPrev, vSub);
    const __mmask32 mElt = _mm512_cmpgt_epi16_mask(vE, vDiag);
    const __m512i vH0 = _mm512_max_epi16(vDiag, vE);
    const __m512i vDir0 = _mm512_maskz_mov_epi16(mElt, vOne);

    const __m512i vSeed = _mm512_add_epi16(_mm512_add_epi16(vH0, vGapx), vRamp1);
    __m512i p = _mm512_permutex2var_epi16(_mm512_set1_epi16(f), vIdxR1, vSeed);
    p = _mm512_max_epi16(p, _mm512_alignr_epi8(p, vNegInf, 14));
    p = _mm512_max_epi16(p, _mm512_alignr_epi8(p, vNegInf, 12));
    p = _mm512_max_epi16(p, _mm512_alignr_epi8(p, vNegInf, 8));
    p = _mm512_max_epi16(p, _mm512_permutex2var_epi16(vNegInf, vIdxCross8, p));
    p = _mm512_max_epi16(p, _mm512_permutex2var_epi16(vNegInf, vIdxCross16, p));
    const __m512i vF = _mm512_sub_epi16(p, vRamp);

    const __mmask32 mH0GtF = _mm512_cmpgt_epi16_mask(vH0, vF);
    const __m512i vHNew = _mm512_mask_blend_epi16(mH0GtF, vF, vH0);
    const __m512i vDir = _mm512_mask_blend_epi16(mH0GtF, vTwo, vDir0);

    _mm512_storeu_si512(reinterpret_cast<void*>(hPtr + j),
                        _mm512_permutex2var_epi16(_mm512_set1_epi16(h1), vIdxR1, vHNew));

    const __m512i vEOpen = _mm512_add_epi16(vHNew, vGapoe);
    const __m512i vEExt = _mm512_sub_epi16(vE, vOne);
    const __mmask32 mEExtGt = _mm512_cmpgt_epi16_mask(vEExt, vEOpen);
    _mm512_storeu_si512(reinterpret_cast<void*>(ePtr + j), _mm512_max_epi16(vEExt, vEOpen));

    const __m512i vFOpen = _mm512_add_epi16(vHNew, vGapx);
    const __m512i vFExt = _mm512_sub_epi16(vF, vOne);
    const __mmask32 mFExtGt = _mm512_cmpgt_epi16_mask(vFExt, vFOpen);

    const __m512i vCode16 = _mm512_or_si512(
        vDir,
        _mm512_or_si512(_mm512_maskz_mov_epi16(mEExtGt, vBit08), _mm512_maskz_mov_epi16(mFExtGt, vBit10)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(zRow + j), _mm512_cvtepi16_epi8(vCode16));

    h1 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vHNew, 3), 7);
    const int16_t f31Ext = (int16_t)(_mm_extract_epi16(_mm512_extracti32x4_epi32(vF, 3), 7) - 1);
    const int16_t h31Open = (int16_t)(h1 + gapx);
    f = f31Ext > h31Open ? f31Ext : h31Open;
  }
  for (; j < Q; ++j) {
    int16_t h = hPtr[j], e = ePtr[j];
    hPtr[j] = h1;
    h = (int16_t)(h + (qPtr[j] == ti ? 1 : -1));
    uint8_t direction = 0;
    if (h < e) { direction = 1; h = e; }
    if (h <= f) { direction = 2; h = f; }
    h1 = h;
    int16_t hOpen = (int16_t)(h - 2);
    e = (int16_t)(e - 1);
    if (e > hOpen) direction |= 0x08; else e = hOpen;
    ePtr[j] = e;
    hOpen = (int16_t)(h1 + gapx);
    f = (int16_t)(f - 1);
    if (f > hOpen) direction |= 0x10; else f = hOpen;
    zRow[j] = direction;
  }
  hPtr[Q] = h1;
  ePtr[Q] = -30000;
}
#endif
#if LF_TEMPLATES_ARM_NEON
// Exact 8-lane ARM64 NEON int16_t row kernel for gemmiMatchString via 3-step Hillis-Steele horizontal gap scan.
inline void gemmiRowNeonI16(int Q, int16_t ti, int16_t h1Init, int16_t fInit, int16_t gapx,
                            const int16_t* qPtr, int16_t* hPtr, int16_t* ePtr, uint8_t* zRow) noexcept {
  static constexpr int16_t kRamp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  static constexpr int16_t kRamp1[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  const int16x8_t vTi = vdupq_n_s16(ti);
  const int16x8_t vOne = vdupq_n_s16(1);
  const int16x8_t vNegOne = vdupq_n_s16(-1);
  const int16x8_t vGapoe = vdupq_n_s16(-2);
  const int16x8_t vGapx = vdupq_n_s16(gapx);
  const int16x8_t vNegInf = vdupq_n_s16(-30000);
  const int16x8_t vRamp = vld1q_s16(kRamp);
  const int16x8_t vRamp1 = vld1q_s16(kRamp1);
  const uint16x8_t vOneU = vdupq_n_u16(1);
  const uint16x8_t vTwoU = vdupq_n_u16(2);
  const uint16x8_t vBit08 = vdupq_n_u16(0x08);
  const uint16x8_t vBit10 = vdupq_n_u16(0x10);
  int16_t h1 = h1Init;
  int16_t f = fInit;
  int j = 0;
  for (; j + 8 <= Q; j += 8) {
    const int16x8_t vHPrev = vld1q_s16(hPtr + j);
    const int16x8_t vE = vld1q_s16(ePtr + j);
    const int16x8_t vQ = vld1q_s16(qPtr + j);
    const int16x8_t vSub = vbslq_s16(vceqq_s16(vQ, vTi), vOne, vNegOne);
    const int16x8_t vDiag = vaddq_s16(vHPrev, vSub);
    const uint16x8_t vElt = vcgtq_s16(vE, vDiag);
    const int16x8_t vH0 = vmaxq_s16(vDiag, vE);
    const uint16x8_t vDir0 = vandq_u16(vElt, vOneU);

    const int16x8_t vSeed = vaddq_s16(vaddq_s16(vH0, vGapx), vRamp1);
    int16x8_t p = vextq_s16(vdupq_n_s16(f), vSeed, 7);
    p = vmaxq_s16(p, vextq_s16(vNegInf, p, 7));
    p = vmaxq_s16(p, vextq_s16(vNegInf, p, 6));
    p = vmaxq_s16(p, vextq_s16(vNegInf, p, 4));
    const int16x8_t vF = vsubq_s16(p, vRamp);

    const uint16x8_t vH0GtF = vcgtq_s16(vH0, vF);
    const int16x8_t vHNew = vbslq_s16(vH0GtF, vH0, vF);
    const uint16x8_t vDir = vbslq_u16(vH0GtF, vDir0, vTwoU);

    vst1q_s16(hPtr + j, vextq_s16(vdupq_n_s16(h1), vHNew, 7));

    const int16x8_t vEOpen = vaddq_s16(vHNew, vGapoe);
    const int16x8_t vEExt = vsubq_s16(vE, vOne);
    const uint16x8_t vEExtGt = vcgtq_s16(vEExt, vEOpen);
    vst1q_s16(ePtr + j, vmaxq_s16(vEExt, vEOpen));

    const int16x8_t vFOpen = vaddq_s16(vHNew, vGapx);
    const int16x8_t vFExt = vsubq_s16(vF, vOne);
    const uint16x8_t vFExtGt = vcgtq_s16(vFExt, vFOpen);

    const uint16x8_t vCode = vorrq_u16(
        vDir,
        vorrq_u16(vandq_u16(vEExtGt, vBit08), vandq_u16(vFExtGt, vBit10)));
    vst1_u8(zRow + j, vmovn_u16(vCode));

    h1 = vgetq_lane_s16(vHNew, 7);
    const int16_t f7Ext = (int16_t)(vgetq_lane_s16(vF, 7) - 1);
    const int16_t h7Open = (int16_t)(h1 + gapx);
    f = f7Ext > h7Open ? f7Ext : h7Open;
  }
  for (; j < Q; ++j) {
    int16_t h = hPtr[j], e = ePtr[j];
    hPtr[j] = h1;
    h = (int16_t)(h + (qPtr[j] == ti ? 1 : -1));
    uint8_t direction = 0;
    if (h < e) { direction = 1; h = e; }
    if (h <= f) { direction = 2; h = f; }
    h1 = h;
    int16_t hOpen = (int16_t)(h - 2);
    e = (int16_t)(e - 1);
    if (e > hOpen) direction |= 0x08; else e = hOpen;
    ePtr[j] = e;
    hOpen = (int16_t)(h1 + gapx);
    f = (int16_t)(f - 1);
    if (f > hOpen) direction |= 0x10; else f = hOpen;
    zRow[j] = direction;
  }
  hPtr[Q] = h1;
  ePtr[Q] = -30000;
}
#endif

// gemmi.align_sequence_to_polymer with gemmi.AlignmentScoring() (match 1, mismatch -1, gap open -1, extend -1, a gap
// between two connected residues -2 to open, between two that are not 0), as Boltz-2's parse_polymer calls it: the full
// sequence (query) aligned globally to the structure's residues (target), and its match string - '|' a residue on its own
// name, '.' on another, ' ' a gap. A literal port of gemmi 0.6.5 seqalign.hpp align_sequences and AlignmentResult's
// backtrack, ties included. template-source.js gemmiMatchString is the twin.
inline std::string gemmiMatchString(const std::vector<std::string>& full, const std::vector<TemplateResidue>& residues) {
  // Exact O(Q) fast path checked before building any tables: when full == residues, the all-diagonal alignment
  // scores +Q while every non-diagonal alignment has at least one mismatch (-1) or gap (<= -1) and scores <= Q - 2,
  // so the unique optimal match is all '|' (provided distinct residue names <= 255).
  if (full.size() == residues.size()) {
    bool allSame = true;
    uint32_t stdMask = 0;
    std::unordered_map<std::string_view, int> extra;
    for (size_t k = 0; k < full.size(); ++k) {
      if (full[k] != residues[k].resName) { allSame = false; break; }
      const int c = stdAaCode20(full[k]);
      if (c >= 0) stdMask |= (1u << c);
      else extra.emplace(full[k], 0);
    }
    if (allSame) {
      const size_t distinct = (size_t)cif_detail::popcnt32(stdMask) + extra.size();
      return distinct > 255 ? std::string() : std::string(full.size(), '|');
    }
  }
  uint32_t stdMask = 0;
  std::unordered_map<std::string_view, int> extra;
  auto encode = [&](std::string_view name) -> int16_t {
    const int c = stdAaCode20(name);
    if (c >= 0) { stdMask |= (1u << c); return (int16_t)c; }
    auto [it, inserted] = extra.emplace(name, 20 + (int)extra.size());
    return (int16_t)it->second;
  };
  std::vector<int16_t> query, target;
  target.reserve(residues.size());
  query.reserve(full.size());
  for (const auto& r : residues) target.push_back(encode(r.resName));
  for (const auto& name : full) query.push_back(encode(name));
  if ((size_t)cif_detail::popcnt32(stdMask) + extra.size() > 255) return "";
  const int Q = (int)query.size(), T = (int)target.size();
  std::vector<int> gapo;
  gapo.reserve(residues.size() + 2);
  gapo.push_back(0);
  for (size_t k = 0; k + 1 < residues.size(); ++k) gapo.push_back(gemmiConnected(residues[k], residues[k + 1]) ? -2 : 0);
  gapo.push_back(0);
  const int gape = -1, gapoe = -1 + gape;
  const int32_t gap0 = gapo[0] + gape;
  std::unique_ptr<uint8_t[]> z(new uint8_t[(size_t)Q * (size_t)T]);
#if (LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)) || LF_TEMPLATES_ARM_NEON
  if (
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      templatesHasAvx2() &&
#endif
      Q > 0 && T > 0 && (size_t)Q + (size_t)T <= 8000u) {
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
    const bool useAvx512 = detail::hasAvx512BwVlPopcnt();
#endif
    std::vector<int16_t> H16((size_t)Q + 1), E16((size_t)Q + 1);
    H16[0] = 0; E16[0] = (int16_t)(gap0 + gapoe);
    for (int j = 1; j <= Q; ++j) {
      H16[(size_t)j] = (int16_t)(gap0 + gape * (j - 1));
      E16[(size_t)j] = (int16_t)(gap0 + gapoe + gape * j);
    }
    for (int i = 0; i < T; ++i) {
      const int16_t h1Init = (int16_t)(gapoe + gape * i);
      const int16_t fInit = (int16_t)(gapoe + gapoe + gape * i);
      const int16_t gapx = (int16_t)(i + 1 < (int)gapo.size() ? gapo[(size_t)i + 1] + gape : gapoe);
#if LF_TEMPLATES_X86_AVX512 && !defined(__CUDACC__)
      if (useAvx512) {
        gemmiRowAvx512I16(Q, target[(size_t)i], h1Init, fInit, gapx,
                          query.data(), H16.data(), E16.data(), z.get() + (size_t)i * (size_t)Q);
      } else
#endif
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      {
        gemmiRowAvx2I16(Q, target[(size_t)i], h1Init, fInit, gapx,
                        query.data(), H16.data(), E16.data(), z.get() + (size_t)i * (size_t)Q);
      }
#else
      {
        gemmiRowNeonI16(Q, target[(size_t)i], h1Init, fInit, gapx,
                        query.data(), H16.data(), E16.data(), z.get() + (size_t)i * (size_t)Q);
      }
#endif
    }
  } else
#endif
  {
    std::vector<int32_t> H((size_t)Q + 1), E((size_t)Q + 1);
    H[0] = 0; E[0] = gap0 + gapoe;
    for (int j = 1; j <= Q; ++j) { H[j] = gap0 + gape * (j - 1); E[j] = gap0 + gapoe + gape * j; }
    int32_t* hPtr = H.data();
    int32_t* ePtr = E.data();
    const int16_t* qPtr = query.data();
    for (int i = 0; i < T; ++i) {
      int32_t h1 = gapoe + gape * i, f = gapoe + gapoe + gape * i;
      const int32_t gapx = i + 1 < (int)gapo.size() ? gapo[i + 1] + gape : gapoe;
      const int16_t ti = target[i];
      uint8_t* zRow = z.get() + (size_t)i * (size_t)Q;
      for (int j = 0; j < Q; ++j) {
        int32_t h = hPtr[j], e = ePtr[j];
        hPtr[j] = h1;
        h += qPtr[j] == ti ? 1 : -1;
        uint8_t direction = 0;
        if (h < e) { direction = 1; h = e; }
        if (h <= f) { direction = 2; h = f; }
        h1 = h;
        h += gapoe;
        e += gape;
        if (e > h) direction |= 0x08; else e = h;
        h = h1 + gapx;
        ePtr[j] = e;
        f += gape;
        if (f > h) direction |= 0x10; else f = h;
        zRow[j] = direction;
      }
      hPtr[Q] = h1;
      ePtr[Q] = -0x40000000;
    }
  }
  // the backtrack, as (op, length): 0 match, 1 the full sequence alone, 2 the structure alone
  std::vector<std::pair<int, int>> cigar;
  auto push = [&](int op, int length) {
    if (cigar.empty() || cigar.back().first != op) cigar.push_back({op, length});
    else cigar.back().second += length;
  };
  int i = T - 1, j = Q - 1, state = 0;
  while (i >= 0 && j >= 0) {
    const uint32_t tmp = z[(size_t)i * (size_t)Q + (size_t)j];
    if (state == 0 || (tmp & (1u << (state + 2))) == 0) state = (int)(tmp & 7);
    if (state == 0) { push(0, 1); --i; --j; }
    else if (state == 1) { push(2, 1); --i; }
    else { push(1, 1); --j; }
  }
  if (i >= 0) push(2, i + 1);
  else if (j >= 0) push(1, j + 1);
  std::reverse(cigar.begin(), cigar.end());
  std::string out;
  int p1 = 0, p2 = 0;
  for (const auto& item : cigar) {
    if (item.first == 0) {
      for (int k = 0; k < item.second; ++k, ++p1, ++p2) out += query[p1] == target[p2] ? '|' : '.';
    } else {
      (item.first == 1 ? p1 : p2) += item.second;
      out.append(item.second, ' ');
    }
  }
  return out;
}

// Boltz-2's map of a template onto its query chain. Its parse_polymer aligns the chain's full sequence (SEQRES in a PDB,
// _entity_poly_seq in an mmCIF) to the residues (gemmiMatchString) and walks the match string: position j of the
// sequence takes the next unread residue at a '|' and is unresolved otherwise, and it fails - its IndexError and
// "Alignment mismatch!" - where the walk runs past the sequence or reaches a residue of another name, which this refuses
// in its place. The template's sequence, in gemmi's one-letter codes, is then aligned to the query (boltzOffsetMap); a
// position the walk left unresolved maps to nothing. Empty (nullopt) when no local alignment scores above zero: Boltz-2
// has no template there (the hit is dropped). template-source.js boltzTemplateMap is the twin.
inline std::optional<IndexMap> boltzTemplateMap(const TemplateStructure& s, const std::string& query) {
  if (!s.hasFullSequence || s.fullSequence.empty())
    throw std::runtime_error("template chain " + s.chain + " lists no sequence (SEQRES, or _entity_poly_seq in an mmCIF), "
                             "and Boltz-2 aligns a template through it");
  const auto& full = s.fullSequence;
  const std::string match = gemmiMatchString(full, s.residues);
  std::vector<int> residueAt(full.size(), -1);
  size_t next = 0;
  for (size_t j = 0; j < match.size(); ++j) {
    if (j >= full.size() || (match[j] == '|' && s.residues[next].resName != full[j]))
      throw std::runtime_error("template chain " + s.chain + "'s residues do not align to its sequence as Boltz-2 reads "
                               "them (its parse_polymer fails on this file)");
    if (match[j] == '|') residueAt[j] = (int)next++;
  }
  std::string letters;
  for (const auto& name : full) letters += gemmiOneLetter(name);
  auto offsets = boltzOffsetMap(query, letters);
  if (offsets.empty()) return std::nullopt;
  IndexMap map;
  for (const auto& qa : offsets) if (residueAt[qa.second] >= 0) map.set(qa.first, residueAt[qa.second]);
  return map;
}

// a PDB's SEQRES records for one chain, as residue names (empty when it has none) - template-source.js pdbSeqres
inline std::vector<std::string> pdbSeqres(const std::string& text, const std::string& chain) {
  std::vector<std::string> out;
  if (chain.size() != 1) return out;
  const char want = chain[0];
  const std::string_view tv(text);
  size_t at = 0;
  while (at < tv.size()) {
    size_t nl = tv.find('\n', at);
    if (nl == std::string_view::npos) nl = tv.size();
    const std::string_view line = tv.substr(at, nl - at);
    at = nl + 1;
    if (line.size() < 12 || line.compare(0, 6, "SEQRES") != 0 || line[11] != want) continue;
    if (line.size() <= 19) continue;
    const std::string_view body = line.substr(19, std::min<size_t>(61, line.size() - 19));
    size_t i = 0;
    while (i < body.size()) {
      while (i < body.size() && cif_detail::isAsciiWs((unsigned char)body[i])) ++i;
      const size_t s = i;
      while (i < body.size() && !cif_detail::isAsciiWs((unsigned char)body[i])) ++i;
      if (i > s) out.emplace_back(body.data() + s, i - s);
    }
  }
  return out;
}

struct TemplateSlot {
  int slots = NUM_DENSE;
  std::vector<int> aatype; std::vector<float> atomPositions, atomMask;
  int covered = 0, atoms = 0;
};

namespace slot_detail {
inline uint32_t packAtom4(std::string_view s) noexcept {
  uint32_t v = 0;
  for (size_t i = 0; i < s.size(); ++i) v |= (uint32_t)(unsigned char)s[i] << (i * 8u);
  return v;
}
struct AtomSlotMap {
  static constexpr size_t CAP = 128;
  static constexpr size_t MASK = CAP - 1;
  uint32_t keys[CAP];
  int8_t slots[CAP];
  bool usable = false;
  void init(const std::vector<std::string>& names, size_t limit) {
    std::memset(keys, 0, sizeof(keys));
    std::memset(slots, -1, sizeof(slots));
    usable = true;
    const size_t n = std::min(names.size(), limit);
    for (size_t s = 0; s < n; ++s) {
      if (names[s].empty() || names[s].size() > 4 ||
          std::memchr(names[s].data(), '\0', names[s].size()) != nullptr) { usable = false; return; }
      const uint32_t k = packAtom4(names[s]);
      size_t idx = (size_t)((k * 2654435761u) >> 25) & MASK;
      while (slots[idx] >= 0) {
        if (keys[idx] == k) { usable = false; return; }
        idx = (idx + 1) & MASK;
      }
      keys[idx] = k;
      slots[idx] = (int8_t)s;
    }
  }
  int find(std::string_view name) const noexcept {
    if (name.empty() || name.size() > 4) return -1;
    for (char c : name) if (c == '\0') return -1;
    const uint32_t k = packAtom4(name);
    size_t idx = (size_t)((k * 2654435761u) >> 25) & MASK;
    for (;;) {
      const int8_t sl = slots[idx];
      if (sl < 0) return -1;
      if (keys[idx] == k) return (int)sl;
      idx = (idx + 1) & MASK;
    }
  }
};
inline const AtomSlotMap& atom37SlotMap() {
  static const AtomSlotMap m = [] {
    AtomSlotMap t;
    t.init(atom37Names(), 37);
    return t;
  }();
  return m;
}
inline const AtomSlotMap* denseSlotMapFor(char code) {
  static const std::array<AtomSlotMap, 26> maps = [] {
    std::array<AtomSlotMap, 26> arr{};
    for (int i = 0; i < 26; ++i) {
      const auto& layout = conformerFor((char)('A' + i), false);
      std::vector<std::string> names;
      names.reserve(layout.size());
      for (const auto& a : layout) names.push_back(a.name);
      arr[(size_t)i].init(names, (size_t)NUM_DENSE);
    }
    return arr;
  }();
  if (code >= 'A' && code <= 'Z' && maps[(size_t)(code - 'A')].usable)
    return &maps[(size_t)(code - 'A')];
  return nullptr;
}
}  // namespace slot_detail

// templateSlot / templateSlotAtom37: each mapped residue's atoms in the layout - dense-24 by the conformer's own atom
// order, atom37 by name - the aatype the residue's letter, the gap where nothing maps
inline TemplateSlot buildSlotPairs(const TemplateStructure& s, int tokens,
                                   const std::vector<std::pair<int, int>>& pairs, int offset,
                                   const std::function<int(int)>* tokenOf, bool atom37,
                                   const TemplatePolicy& policy = {}) {
  TemplateSlot t;
  t.slots = atom37 ? 37 : NUM_DENSE;
  t.aatype.assign(tokens, GAP_AATYPE);
  t.atomPositions.assign((size_t)tokens * t.slots * 3, 0);
  t.atomMask.assign((size_t)tokens * t.slots, 0);
  const auto& a37Map = slot_detail::atom37SlotMap();
  for (const auto& [q, ti] : pairs) {
    int token = tokenOf ? (*tokenOf)(q) : q + offset;
    if (token < 0 || token >= tokens || ti < 0 || ti >= (int)s.residues.size()) continue;
    const TemplateResidue& r = s.residues[ti];
    // (a residue outside the 20 by its raw name, as the model's template policy reads it: template-input.js)
    const bool nonStandard = !atom37 && !r.resName.empty() && !isStandardAmino(r.resName);
    if (nonStandard && policy.modified == 1 && r.resName != "MSE" && r.resName != "UNK") {
      t.aatype[token] = 20;
      if (const auto* n = r.atom("N")) {
        for (int slot = 0; slot < NUM_DENSE; ++slot) {
          size_t base = ((size_t)token * t.slots + slot) * 3;
          t.atomPositions[base] = (float)(*n)[0]; t.atomPositions[base + 1] = (float)(*n)[1]; t.atomPositions[base + 2] = (float)(*n)[2];
          t.atomMask[(size_t)token * t.slots + slot] = 1;
        }
        ++t.atoms;
      }
      ++t.covered;
      continue;
    }
    if (nonStandard && policy.modified == 3) {
      const char* names[4] = {"N", "CA", "C", "CB"};
      const int slots[4] = {0, 1, 2, 4};
      bool all = true;
      for (auto* nm : names) all = all && r.atom(nm) != nullptr;
      if (!all) continue;
      t.aatype[token] = 20;
      for (int k = 0; k < 4; ++k) {
        const auto* p = r.atom(names[k]);
        size_t base = ((size_t)token * t.slots + slots[k]) * 3;
        t.atomPositions[base] = (float)(*p)[0]; t.atomPositions[base + 1] = (float)(*p)[1]; t.atomPositions[base + 2] = (float)(*p)[2];
        t.atomMask[(size_t)token * t.slots + slots[k]] = 1;
      }
      t.atoms += 4;
      ++t.covered;
      continue;
    }
    t.aatype[token] = aatypeFor(r.code);
    const slot_detail::AtomSlotMap* fastMap = atom37 ? (a37Map.usable ? &a37Map : nullptr) : slot_detail::denseSlotMapFor(r.code);
    if (fastMap) {
      for (const auto& [name, p] : r.atoms) {
        const int slot = fastMap->find(name);
        if (slot < 0) continue;
        size_t base = ((size_t)token * t.slots + (size_t)slot) * 3;
        t.atomPositions[base] = (float)p[0]; t.atomPositions[base + 1] = (float)p[1]; t.atomPositions[base + 2] = (float)p[2];
        t.atomMask[(size_t)token * t.slots + (size_t)slot] = 1;
        ++t.atoms;
      }
    } else {
      auto place = [&](int slot, const std::string& name) {
        const auto* p = r.atom(name);
        if (!p) return;
        size_t base = ((size_t)token * t.slots + slot) * 3;
        t.atomPositions[base] = (float)(*p)[0]; t.atomPositions[base + 1] = (float)(*p)[1]; t.atomPositions[base + 2] = (float)(*p)[2];
        t.atomMask[(size_t)token * t.slots + slot] = 1;
        ++t.atoms;
      };
      if (atom37) for (int slot = 0; slot < 37; ++slot) place(slot, atom37Names()[slot]);
      else {
        const auto& layout = conformerFor(r.code, false);
        for (int slot = 0; slot < (int)layout.size() && slot < NUM_DENSE; ++slot) place(slot, layout[slot].name);
      }
    }
    ++t.covered;
  }
  return t;
}

inline TemplateSlot buildSlot(const TemplateStructure& s, int tokens, const IndexMap& map, int offset,
                              const std::function<int(int)>* tokenOf, bool atom37, const TemplatePolicy& policy = {}) {
  return buildSlotPairs(s, tokens, map.e, offset, tokenOf, atom37, policy);
}

struct BuildOptions {
  std::string text;
  std::shared_ptr<const std::string> sharedText;  // optional immutable owner (zero-copy + O(1) cache key when set)
  const std::string* textPtr = nullptr;           // optional non-owning view of caller's string (avoids copying large CIFs)
  const std::string* chain = nullptr;
  std::string query;
  int tokens = 0, offset = 0;
  const std::function<int(int)>* tokenOf = nullptr;
  const std::vector<std::pair<int, int>>* mapping = nullptr;
  const std::vector<ModifiedSpan>* atomizedCenters = nullptr;  // RF3: each atomised token is its own centre atom
  bool atom37 = false;
  TemplatePolicy policy;
};
struct Built { TemplateSlot slot; int residues = 0, of = 0; std::string chain; bool dropped = false; std::string dropReason; };

// /^\s*(data_|#|loop_|_)/m over the first 4096 characters, and an _atom_site. anywhere: an mmCIF, not a PDB
// (a line scan rather than std::regex's multiline, which older libstdc++ lacks)
inline bool looksLikeCif(const std::string& text) {
  const std::string_view head = std::string_view(text).substr(0, std::min<size_t>(4096, text.size()));
  bool start = false;
  for (size_t at = 0; at < head.size() && !start; ) {
    size_t i = at;
    while (i < head.size() && cif_detail::isAsciiWs((unsigned char)head[i])) ++i;   // (\s also crosses line ends, as in JS)
    std::string_view rem(head.data() + i, head.size() - i);
    if (!rem.empty() && (cif_detail::ciStartsWith(rem, "data_") || rem[0] == '#' || cif_detail::ciStartsWith(rem, "loop_") || rem[0] == '_'))
      start = true;
    size_t nl = head.find('\n', at);
    if (nl == std::string_view::npos) break;
    at = nl + 1;
  }
  return start && cif_detail::ciContains(text, "_atom_site.");
}

inline std::array<int, 3> backboneSlots(int code);
inline Built buildTemplate(const BuildOptions& o) {
  TemplatePolicy read = o.policy;
  if (o.atom37) read.arginines = false;
  const std::string& srcText = o.sharedText ? *o.sharedText : (o.textPtr ? *o.textPtr : o.text);
  auto doc = template_cache_detail::docCache().getOrCreate(srcText, o.sharedText);
  bool cif = false;
  std::shared_ptr<const TemplateStructure> sPtr;
  TemplateStructure sLocal;
  if (doc) {
    cif = template_cache_detail::ensureIsCif(doc);
    sPtr = template_cache_detail::getOrBuildStructure(doc, cif, o.chain, read);
  } else {
    cif = looksLikeCif(srcText);
    if (cif) cif_detail::checkTemplateCif(srcText);
    sLocal = cif ? residuesFromCif(srcText, o.chain, read) : chainResidues(srcText, o.chain, read);
    if (!cif && read.boltzOffsets) { sLocal.fullSequence = pdbSeqres(srcText, sLocal.chain); sLocal.hasFullSequence = true; }
  }
  const TemplateStructure& s = sPtr ? *sPtr : sLocal;
  if (s.residues.empty())
    throw std::runtime_error(o.chain == nullptr ? "that structure has no protein chain this can read" : "that structure has no chain " + *o.chain);
  if (o.policy.modified == 2)   // (chai1: a hit holding a residue outside its standard codes is dropped - buildTemplate)
    for (auto& r : s.residues)
      if (!r.resName.empty() && r.resName != "UNK" && !isStandardAmino(r.resName)) {
        Built b; b.dropped = true; b.dropReason = "this model reads no hit with a modified residue"; return b;
      }
  std::shared_ptr<const std::vector<std::pair<int, int>>> cachedPairs;
  IndexMap map;
  const std::vector<std::pair<int, int>>* pairsPtr = &map.e;
  if (o.policy.boltzOffsets && !o.query.empty()) {
    // (Boltz-2 aligns every template itself, a job's mapping or not - colabfold-jax template_policy "boltz_offset")
    if (doc) {
      const template_cache_detail::AlignKey ak{template_cache_detail::makeStructKey(o.chain, read, cif), true, o.query};
      bool hit = false;
      template_cache_detail::CachedAlign ca;
      {
        std::lock_guard<std::mutex> lk(doc->mu);
        auto it = doc->alignments.find(ak);
        if (it != doc->alignments.end()) { hit = true; ca = it->second; }
      }
      if (hit) {
        if (ca.dropped) { Built b; b.dropped = true; b.dropReason = "no local alignment to its query chain"; return b; }
        cachedPairs = ca.pairs;
        pairsPtr = cachedPairs.get();
      } else {
        auto aligned = boltzTemplateMap(s, o.query);
        if (!aligned) {
          template_cache_detail::cacheAlignment(doc, ak, template_cache_detail::CachedAlign{true, nullptr});
          Built b; b.dropped = true; b.dropReason = "no local alignment to its query chain"; return b;
        }
        cachedPairs = std::make_shared<const std::vector<std::pair<int, int>>>(std::move(aligned->e));
        template_cache_detail::cacheAlignment(doc, ak, template_cache_detail::CachedAlign{false, cachedPairs});
        pairsPtr = cachedPairs.get();
      }
    } else {
      auto aligned = boltzTemplateMap(s, o.query);
      if (!aligned) { Built b; b.dropped = true; b.dropReason = "no local alignment to its query chain"; return b; }
      map = std::move(*aligned);
    }
  } else if (o.mapping) {
    std::unordered_map<int, int> byLabel;
    byLabel.reserve(s.residues.size() * 2 + 8);
    // (a JS Map: a later residue of the same label overwrites)
    for (size_t at = 0; at < s.residues.size(); ++at) if (s.residues[at].hasLabel) byLabel[s.residues[at].labelSeq - 1] = (int)at;
    bool labelled = !byLabel.empty();
    for (auto& [q, ti] : *o.mapping) {
      if (!o.query.empty() && q >= (int)o.query.size())
        throw std::runtime_error("template mapping: query index " + std::to_string(q) + " is past the " + std::to_string(o.query.size()) + "-residue chain");
      if (s.counted && ti >= s.counted)
        throw std::runtime_error("template mapping: template index " + std::to_string(ti) + " is past its " + std::to_string(s.counted)
                                 + " residues (this mmCIF lists no sequence, so templateIndices count the residues present, from 0)");
      if (labelled) { auto it = byLabel.find(ti); if (it != byLabel.end()) map.set(q, it->second); continue; }
      if (ti >= (int)s.residues.size())
        throw std::runtime_error("template mapping: template index " + std::to_string(ti) + " is past its " + std::to_string(s.residues.size()) + " residues");
      map.set(q, ti);
    }
  } else if (o.query.empty() || o.query == s.sequence) {
    map.e.reserve(s.residues.size());
    for (int i = 0; i < (int)s.residues.size(); ++i) map.e.push_back({i, i});
  } else {
    if (doc) {
      const template_cache_detail::AlignKey ak{template_cache_detail::makeStructKey(o.chain, read, cif), false, o.query};
      {
        std::lock_guard<std::mutex> lk(doc->mu);
        auto it = doc->alignments.find(ak);
        if (it != doc->alignments.end()) cachedPairs = it->second.pairs;
      }
      if (!cachedPairs) {
        auto ap = alignPositions(o.query, s.sequence);
        cachedPairs = std::make_shared<const std::vector<std::pair<int, int>>>(std::move(ap));
        template_cache_detail::cacheAlignment(doc, ak, template_cache_detail::CachedAlign{false, cachedPairs});
      }
      pairsPtr = cachedPairs.get();
    } else {
      map.e = alignPositions(o.query, s.sequence);
    }
  }
  Built b;
  b.slot = buildSlotPairs(s, o.tokens, *pairsPtr, o.offset, o.tokenOf, o.atom37, o.policy);
  if (b.slot.covered == 0) throw std::runtime_error("that template covers none of the chain");
  // RF3 conditions every token on its CENTRE atom (rf3/data/ground_truth_template.py:41,63-66), and an atomised
  // residue's tokens are its atoms: each takes that atom's template coordinate, in the slot rosettafold3Rows reads
  // (backboneSlots(aatype)[1]); an atom the template lacks stays unset
  if (o.atomizedCenters) for (const auto& [q, ti] : *pairsPtr) {
    int first = o.tokenOf ? (*o.tokenOf)(q) : q + o.offset;
    if (first < 0 || first >= o.tokens || ti < 0 || ti >= (int)s.residues.size()) continue;
    for (const auto& span : *o.atomizedCenters) {
      if (span.from != first || span.oneToken) continue;
      const auto& residue = s.residues[ti];
      int restype = b.slot.aatype[first];
      int center = backboneSlots(restype)[1];
      for (int a = 0; a < span.count; ++a) {
        int token = first + a;
        b.slot.aatype[token] = restype;
        std::fill_n(b.slot.atomMask.begin() + (size_t)token * NUM_DENSE, NUM_DENSE, 0);
        std::fill_n(b.slot.atomPositions.begin() + (size_t)token * NUM_DENSE * 3, NUM_DENSE * 3, 0);
        const auto* position = residue.atom(span.atoms[a].name);
        // (the shared reader names MSE's selenium SD; an atomised MSE's token is still SE)
        if (!position && residue.resName == "MSE" && span.atoms[a].name == "SE") position = residue.atom("SD");
        if (!position) continue;
        b.slot.atomMask[(size_t)token * NUM_DENSE + center] = 1;
        for (int x = 0; x < 3; ++x) b.slot.atomPositions[((size_t)token * NUM_DENSE + center) * 3 + x] = (float)(*position)[x];
      }
    }
  }
  b.residues = b.slot.covered;
  b.of = !o.query.empty() ? (int)o.query.size() : (int)s.residues.size();
  b.chain = s.chain;
  return b;
}

// Merge dense slots. Only resolved atoms claim a token: fragments of one chain can cover complementary residues.
inline TemplateSlot mergeTemplateSlots(const std::vector<TemplateSlot>& slots, bool keepSequence = false) {
  if (slots.empty()) throw std::runtime_error("no template slots to merge");
  if (slots.size() == 1) return slots[0];
  int tokens = (int)slots[0].aatype.size();
  TemplateSlot m;
  m.aatype.assign(tokens, GAP_AATYPE);
  m.atomPositions.assign((size_t)tokens * NUM_DENSE * 3, 0);
  m.atomMask.assign((size_t)tokens * NUM_DENSE, 0);
  std::vector<char> taken(tokens, 0);
  for (auto& s : slots) {
    if ((int)s.aatype.size() != tokens)
      throw std::runtime_error("template slots disagree on token count: " + std::to_string(s.aatype.size()) + " against " + std::to_string(tokens));
    for (int t = 0; t < tokens; ++t) {
      bool any = false;
      for (int k = 0; k < NUM_DENSE; ++k) if (s.atomMask[(size_t)t * NUM_DENSE + k] > 0) { any = true; break; }
      if (!any) continue;
      if (taken[t]) throw std::runtime_error("two template slots both cover token " + std::to_string(t));
      taken[t] = 1;
      m.aatype[t] = s.aatype[t];
      for (int k = 0; k < NUM_DENSE; ++k) {
        size_t at = (size_t)t * NUM_DENSE + k;
        if (s.atomMask[at] > 0) ++m.atoms;
      }
      std::memcpy(m.atomMask.data() + (size_t)t * NUM_DENSE, s.atomMask.data() + (size_t)t * NUM_DENSE,
                  (size_t)NUM_DENSE * sizeof(float));
      std::memcpy(m.atomPositions.data() + (size_t)t * NUM_DENSE * 3,
                  s.atomPositions.data() + (size_t)t * NUM_DENSE * 3,
                  (size_t)NUM_DENSE * 3 * sizeof(float));
      ++m.covered;
    }
  }
  // AF3 keeps mapped, unresolved residues. Without geometry, use the first non-gap restype in input order.
  if (keepSequence) {
    for (const auto& s : slots)
      for (int t = 0; t < tokens; ++t)
        if (!taken[t] && m.aatype[t] == GAP_AATYPE && s.aatype[t] != GAP_AATYPE)
          m.aatype[t] = s.aatype[t];
  }
  return m;
}

// mergeAtom37Templates: the chain parts of one AF2 template slot
inline TemplateSlot mergeAtom37Templates(const std::vector<Built>& built, int tokens) {
  TemplateSlot m;
  m.slots = 37;
  m.aatype.assign(tokens, GAP_AATYPE);
  m.atomPositions.assign((size_t)tokens * 37 * 3, 0);
  m.atomMask.assign((size_t)tokens * 37, 0);
  for (auto& b : built)
    for (int t = 0; t < tokens; ++t) {
      if (b.slot.aatype[t] == GAP_AATYPE) continue;
      if (m.aatype[t] != GAP_AATYPE) throw std::runtime_error("two templates cover token " + std::to_string(t));
      m.aatype[t] = b.slot.aatype[t];
      std::copy(b.slot.atomMask.begin() + (size_t)t * 37, b.slot.atomMask.begin() + (size_t)(t + 1) * 37, m.atomMask.begin() + (size_t)t * 37);
      std::copy(b.slot.atomPositions.begin() + (size_t)t * 111, b.slot.atomPositions.begin() + (size_t)(t + 1) * 111, m.atomPositions.begin() + (size_t)t * 111);
    }
  for (auto& b : built) { m.covered += b.slot.covered; m.atoms += b.slot.atoms; }
  return m;
}

// ---------------------------------------------------------------- template-features.js
inline int pseudoBetaSlot(int code) {
  static const int T[31] = {4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 22, 23, 14, 14, 21, 22, 13, 13, 0};
  return code >= 0 && code < 31 ? T[code] : T[20];
}
inline std::array<int, 3> backboneSlots(int code) {
  if (code < 0 || code >= 31) code = 20;
  if (code < 20) return {2, 1, 0};
  if (code == 20 || code == 21 || code == 30) return {0, 0, 0};
  return {12, 8, 6};
}

inline std::vector<float> multichainMaskFor(const std::vector<int>& asymId, int tokens, const std::vector<float>* coverage, bool spanChains) {
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  std::vector<float> mask(pairs, 0.0f);
  if (tokens <= 0) return mask;
  const int* aid = asymId.data();
  const float* cov = (spanChains && coverage) ? coverage->data() : nullptr;

  // Detect contiguous asymId runs (true for all standard chain-ordered batches) to replace O(N^2) branches with memcpy/fill.
  struct ChainRun { int id, lo, hi; };
  std::vector<ChainRun> runs;
  runs.reserve(16);
  for (int i = 0; i < tokens; ) {
    const int id = aid[i];
    int j = i + 1;
    while (j < tokens && aid[j] == id) ++j;
    runs.push_back({id, i, j});
    i = j;
  }
  bool uniqueRuns = true;
  if (runs.size() > 1) {
    std::vector<int> ids(runs.size());
    for (size_t k = 0; k < runs.size(); ++k) ids[k] = runs[k].id;
    std::sort(ids.begin(), ids.end());
    for (size_t k = 1; k < ids.size(); ++k) {
      if (ids[k] == ids[k - 1]) { uniqueRuns = false; break; }
    }
  }
  std::vector<int> tokLo, tokHi;
  if (uniqueRuns) {
    tokLo.resize((size_t)tokens);
    tokHi.resize((size_t)tokens);
    for (const auto& r : runs) {
      for (int i = r.lo; i < r.hi; ++i) { tokLo[i] = r.lo; tokHi[i] = r.hi; }
    }
  }
  std::vector<float> covRow;
  bool allCov = false;
  if (cov) {
    covRow.resize((size_t)tokens);
    allCov = true;
    for (int j = 0; j < tokens; ++j) {
      const bool c = cov[j] > 0.0f;
      covRow[j] = c ? 1.0f : 0.0f;
      if (!c) allCov = false;
    }
  }
  auto fillRows = [&](size_t lo, size_t hi, size_t) {
    for (size_t iu = lo; iu < hi; ++iu) {
      float* row = mask.data() + iu * (size_t)tokens;
      if (cov && cov[iu] > 0.0f) {
        if (allCov) {
          std::fill_n(row, (size_t)tokens, 1.0f);
        } else if (uniqueRuns) {
          std::memcpy(row, covRow.data(), (size_t)tokens * sizeof(float));
          const int rLo = tokLo[iu], rHi = tokHi[iu];
          std::fill(row + rLo, row + rHi, 1.0f);
        } else {
          const int ai = aid[iu];
          for (int j = 0; j < tokens; ++j)
            if (aid[j] == ai || cov[j] > 0.0f) row[j] = 1.0f;
        }
      } else if (uniqueRuns) {
        const int rLo = tokLo[iu], rHi = tokHi[iu];
        std::fill(row + rLo, row + rHi, 1.0f);
      } else {
        const int ai = aid[iu];
        for (int j = 0; j < tokens; ++j)
          if (aid[j] == ai) row[j] = 1.0f;
      }
    }
  };
  if (pairs >= (size_t)262144 && tokens >= 64) detail::parallelFor((size_t)tokens, 64, fillRows);
  else fillRows(0, (size_t)tokens, 0);
  return mask;
}
inline std::vector<float> coverageOf(const TemplateSlot& t, int tokens) {
  std::vector<float> c(tokens, 0);
  for (int token = 0; token < tokens; ++token)
    for (int k = 0; k < t.slots; ++k) if (t.atomMask[(size_t)token * t.slots + k] > 0) { c[token] = 1; break; }
  return c;
}

// pseudoBeta (dense layout): each token's pseudo-beta atom and whether it is there
inline void pseudoBeta(const std::vector<int>& aatype, const std::vector<float>& positions, const std::vector<float>& mask, int tokens,
                       std::vector<float>& out, std::vector<float>& present) {
  out.assign((size_t)tokens * 3, 0);
  present.assign(tokens, 0);
  for (int t = 0; t < tokens; ++t) {
    int slot = pseudoBetaSlot(aatype[t]);
    size_t base = ((size_t)t * NUM_DENSE + slot) * 3;
    out[t * 3] = positions[base]; out[t * 3 + 1] = positions[base + 1]; out[t * 3 + 2] = positions[base + 2];
    present[t] = mask[(size_t)t * NUM_DENSE + slot] > 0 ? 1 : 0;
  }
}

namespace geom_detail {
// Exact O(1) AF3/Protenix/OpenDDE/OpenBind0 39-bin distogram given precomputed sqrt(d2) (for AVX2 batched sqrt).
inline int af3DistogramBinWithSqrt(double d2, double d, const double lower[39]) {
  if (!(d2 > lower[0]) || !(d2 < 1e8)) return -1;
  if (d2 > lower[38]) return 38;
  if (d2 == lower[38]) return -1;
  int b = (int)((d - 3.25) * 0.8);
  if (b < 0) b = 0;
  else if (b > 37) b = 37;
  while (b < 37 && d2 >= lower[b + 1]) ++b;
  while (b > 0 && d2 < lower[b]) --b;
  return (d2 > lower[b] && d2 < lower[b + 1]) ? b : -1;
}
// Exact O(1) AF3/Protenix/OpenDDE/OpenBind0 39-bin distogram (bit-exact with 39-iteration scan over lower[]).
inline int af3DistogramBin(double d2, const double lower[39]) {
  if (!(d2 > lower[0]) || !(d2 < 1e8)) return -1;
  if (d2 > lower[38]) return 38;
  if (d2 == lower[38]) return -1;
  return af3DistogramBinWithSqrt(d2, std::sqrt(d2), lower);
}
// Exact O(1) Chai-1 38-class distogram given precomputed sqrt(sq).
inline int chaiDistogramClassWithSqrt(double sq, double d, const float edges[38]) {
  if (std::isfinite(sq) && sq > 2575.57) return 37;
  const float distance = (float)d;
  if (!(distance > edges[1])) return 0;
  if (distance > edges[37]) return 37;
  int c = (int)((distance - 3.25f) * (37.0f / 47.5f));
  if (c < 1) c = 1;
  else if (c > 36) c = 36;
  while (c < 37 && distance > edges[c + 1]) ++c;
  while (c > 0 && !(distance > edges[c])) --c;
  return c;
}
// Exact O(1) Chai-1 38-class distogram.
inline int chaiDistogramClass(double sq, const float edges[38]) {
  if (std::isfinite(sq) && sq > 2575.57) return 37;
  return chaiDistogramClassWithSqrt(sq, std::sqrt(sq), edges);
}
// Exact O(1) Boltz-2 38-bin distogram given precomputed sqrt(d2).
inline int boltz2DistogramBinWithSqrt(double d2, double distance, const double edges[37]) {
  if (d2 > 2575.5626) return 37;
  if (!(distance > edges[0])) return 0;
  if (distance > edges[36]) return 37;
  int b = (int)((distance - 3.25) * (36.0 / 47.5)) + 1;
  if (b < 1) b = 1;
  else if (b > 36) b = 36;
  while (b < 36 && edges[b] < distance) ++b;
  while (b > 1 && !(edges[b - 1] < distance)) --b;
  return b;
}
// Exact O(1) Boltz-2 38-bin distogram (bit-exact with std::lower_bound over edges[37]).
inline int boltz2DistogramBin(double d2, const double edges[37]) {
  if (d2 > 2575.5626) return 37;
  return boltz2DistogramBinWithSqrt(d2, std::sqrt(d2), edges);
}
// Exact O(1) RoseTTAFold-3 64-bin CA distogram (bit-exact with std::lower_bound over bounds[63]).
inline int rf3DistogramBin(double squared, const double bounds[63]) {
  if (!std::isfinite(squared) || squared > 400.01) return 63;
  if (squared < 0.99) return 0;
  const double distance = std::sqrt(squared);
  if (distance <= bounds[0]) return 0;
  if (distance > bounds[62]) return 63;
  int b = distance < 4.0 ? (int)((distance - 1.0) * 10.0) + 1 : 30 + (int)((distance - 4.0) * 2.0) + 1;
  if (b < 1) b = 1;
  else if (b > 62) b = 62;
  while (b < 62 && bounds[b] < distance) ++b;
  while (b > 1 && !(bounds[b - 1] < distance)) --b;
  return b;
}
struct SoaFrames {
  std::vector<double> bx, by, bz, tx, ty, tz, rot;
  std::vector<float> betaMask, frameMask;
  std::vector<uint8_t> rotZero;
  bool allSafe = true;
  bool anyBeta = false;
  bool anyFrame = false;
};
// Compact O(N) SoA frame & pseudo-beta extraction (float-rounded doubles matching templateGeometry 0-ULP).
inline SoaFrames buildSoaFrames(const TemplateSlot& t, int tokens, bool addFrameEpsilon) {
  SoaFrames f;
  f.bx.resize((size_t)tokens); f.by.resize((size_t)tokens); f.bz.resize((size_t)tokens);
  f.tx.resize((size_t)tokens); f.ty.resize((size_t)tokens); f.tz.resize((size_t)tokens);
  f.rot.resize((size_t)tokens * 9);
  f.betaMask.resize((size_t)tokens);
  f.frameMask.resize((size_t)tokens);
  f.rotZero.assign((size_t)tokens, 0);
  // backboneFrames
  // IntelliFold 2.0.4, Protenix, Mol-1, and OpenDDE
  // TemplateFeatures.compute_template_unit_vector add epsilon=1e-6 after each
  // norm, including the two frame axes.
  const double frameEpsilon = addFrameEpsilon ? 1e-6 : 0.;
  auto safeCoord = [](double v) { return std::isfinite(v) && std::fabs(v) < 1e100; };
  for (int token = 0; token < tokens; ++token) {
    const int aa = t.aatype[token];
    const int pslot = pseudoBetaSlot(aa);
    const size_t pidx = (size_t)token * NUM_DENSE + (size_t)pslot;
    const float pkeep = t.atomMask[pidx] > 0 ? 1.0f : 0.0f;
    f.betaMask[token] = pkeep;
    if (pkeep > 0.0f) f.anyBeta = true;
    f.bx[token] = (double)(float)((double)t.atomPositions[pidx * 3 + 0] * (double)pkeep);
    f.by[token] = (double)(float)((double)t.atomPositions[pidx * 3 + 1] * (double)pkeep);
    f.bz[token] = (double)(float)((double)t.atomPositions[pidx * 3 + 2] * (double)pkeep);

    const auto bb = backboneSlots(aa);
    const int c = bb[0], b = bb[1], a = bb[2];
    auto at = [&](int slot, int axis) {
      const size_t idx = (size_t)token * NUM_DENSE + (size_t)slot;
      const float keep = t.atomMask[idx] > 0 ? 1.0f : 0.0f;
      return (double)(float)((double)t.atomPositions[idx * 3 + axis] * (double)keep);
    };
    const float fm = (t.atomMask[(size_t)token * NUM_DENSE + a] > 0 && t.atomMask[(size_t)token * NUM_DENSE + b] > 0
                      && t.atomMask[(size_t)token * NUM_DENSE + c] > 0) ? 1.0f : 0.0f;
    f.frameMask[token] = fm;
    if (fm > 0.0f) f.anyFrame = true;
    const double t0 = (double)(float)at(b, 0), t1 = (double)(float)at(b, 1), t2 = (double)(float)at(b, 2);
    f.tx[token] = t0; f.ty[token] = t1; f.tz[token] = t2;
    double e1[3] = {at(c, 0) - at(b, 0), at(c, 1) - at(b, 1), at(c, 2) - at(b, 2)};
    double v2[3] = {at(a, 0) - at(b, 0), at(a, 1) - at(b, 1), at(a, 2) - at(b, 2)};
    double n1 = jsmath::hypot(e1[0], e1[1], e1[2]) + frameEpsilon;
    if (n1 == 0 || std::isnan(n1)) n1 = 1;
    for (double& v : e1) v /= n1;
    double dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    double e2[3] = {v2[0] - dot * e1[0], v2[1] - dot * e1[1], v2[2] - dot * e1[2]};
    double n2 = jsmath::hypot(e2[0], e2[1], e2[2]) + frameEpsilon;
    if (n2 == 0 || std::isnan(n2)) n2 = 1;
    for (double& v : e2) v /= n2;
    double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    double* r = f.rot.data() + (size_t)token * 9;
    bool allPosZero = true;
    for (int x = 0; x < 3; ++x) {
      r[x * 3 + 0] = (double)(float)e1[x];
      r[x * 3 + 1] = (double)(float)e2[x];
      r[x * 3 + 2] = (double)(float)e3[x];
    }
    for (int k = 0; k < 9; ++k) {
      if (r[k] != 0.0 || std::signbit(r[k])) allPosZero = false;
      if (!safeCoord(r[k])) f.allSafe = false;
    }
    f.rotZero[token] = allPosZero ? 1 : 0;
    if (!safeCoord(t0) || !safeCoord(t1) || !safeCoord(t2) ||
        !safeCoord(f.bx[token]) || !safeCoord(f.by[token]) || !safeCoord(f.bz[token]))
      f.allSafe = false;
  }
  return f;
}

struct Rf3SlotView { const double* x; const double* y; const double* z; const float* cm; const float* asym; };

#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
__attribute__((always_inline, target("avx2")))
inline __m128i packMask4Pd(__m256d md) noexcept {
  const __m256i mi = _mm256_castpd_si256(md);
  const __m128 lo = _mm_castsi128_ps(_mm256_castsi256_si128(mi));
  const __m128 hi = _mm_castsi128_ps(_mm256_extracti128_si256(mi, 1));
  return _mm_castps_si128(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0)));
}

__attribute__((always_inline, target("avx2")))
inline void store4x3InterleavePs(__m128 fx, __m128 fy, __m128 fz, float* dst) noexcept {
  const __m128 xy01 = _mm_unpacklo_ps(fx, fy);
  const __m128 xy23 = _mm_unpackhi_ps(fx, fy);
  const __m128 z0x1 = _mm_shuffle_ps(fz, fx, _MM_SHUFFLE(1, 1, 0, 0));
  const __m128 out0 = _mm_shuffle_ps(xy01, z0x1, _MM_SHUFFLE(2, 0, 1, 0));
  const __m128 y1z1 = _mm_shuffle_ps(fy, fz, _MM_SHUFFLE(1, 1, 1, 1));
  const __m128 out1 = _mm_shuffle_ps(y1z1, xy23, _MM_SHUFFLE(1, 0, 2, 0));
  const __m128 z2x3 = _mm_shuffle_ps(fz, fx, _MM_SHUFFLE(3, 3, 2, 2));
  const __m128 y3z3 = _mm_shuffle_ps(fy, fz, _MM_SHUFFLE(3, 3, 3, 3));
  const __m128 out2 = _mm_shuffle_ps(z2x3, y3z3, _MM_SHUFFLE(2, 0, 2, 0));
  _mm_storeu_ps(dst + 0, out0);
  _mm_storeu_ps(dst + 4, out1);
  _mm_storeu_ps(dst + 8, out2);
}

template <bool StreamStores>
__attribute__((always_inline, target("avx2")))
inline void storePair8Avx2(int* idxDst, float* valDst, __m256i vi, __m256 vf) noexcept {
  if constexpr (StreamStores) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(idxDst), vi);
    _mm256_stream_ps(valDst, vf);
  } else {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(idxDst), vi);
    _mm256_storeu_ps(valDst, vf);
  }
}

__attribute__((noinline, target("avx2")))
inline __m128i af3DistogramBin4Fixup(__m256d vd2, __m256d vd, __m128i vRes, int solved, const double lower[39]) noexcept {
  alignas(32) double d2a[4], da[4];
  alignas(16) int ba[4];
  _mm256_store_pd(d2a, vd2);
  _mm256_store_pd(da, vd);
  _mm_store_si128(reinterpret_cast<__m128i*>(ba), vRes);
  for (int k = 0; k < 4; ++k) {
    if (!(solved & (1 << k))) ba[k] = af3DistogramBinWithSqrt(d2a[k], da[k], lower);
  }
  return _mm_load_si128(reinterpret_cast<const __m128i*>(ba));
}

// Exact 0-ULP 4-wide AVX2 AF3/Protenix 39-bin distogram: inlined fast path, cold fixup out-of-line.
__attribute__((always_inline, target("avx2")))
inline __m128i af3DistogramBin4Avx2(__m256d vd2, const double lower[39]) noexcept {
  const __m256d vLow0 = _mm256_set1_pd(lower[0]);
  const __m256d vLow38 = _mm256_set1_pd(lower[38]);
  const __m256d v1e8 = _mm256_set1_pd(1e8);
  const __m256d mGt38 = _mm256_and_pd(_mm256_cmp_pd(vd2, vLow38, _CMP_GT_OQ),
                                      _mm256_cmp_pd(vd2, v1e8, _CMP_LT_OQ));
  if (__builtin_expect(_mm256_movemask_pd(mGt38) == 0xF, 0)) return _mm_set1_epi32(38);
  const __m256d mLe0 = _mm256_cmp_pd(vd2, vLow0, _CMP_LE_OQ);
  if (__builtin_expect(_mm256_movemask_pd(_mm256_or_pd(mGt38, mLe0)) == 0xF, 0)) {
    return _mm_blendv_epi8(_mm_set1_epi32(-1), _mm_set1_epi32(38), packMask4Pd(mGt38));
  }
  const __m256d vd = _mm256_sqrt_pd(vd2);
  const __m128i vEst = _mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_sub_pd(vd, _mm256_set1_pd(3.25)),
                                                         _mm256_set1_pd(0.8)));
  const __m128i vb = _mm_min_epi32(_mm_max_epi32(vEst, _mm_setzero_si128()), _mm_set1_epi32(37));
  const __m256d vLo = _mm256_i32gather_pd(lower, vb, 8);
  const __m256d vHi = _mm256_i32gather_pd(lower + 1, vb, 8);
  const __m256d mIn = _mm256_and_pd(_mm256_cmp_pd(vd2, vLo, _CMP_GT_OQ),
                                    _mm256_cmp_pd(vd2, vHi, _CMP_LT_OQ));
  __m128i vRes = _mm_blendv_epi8(vb, _mm_set1_epi32(38), packMask4Pd(mGt38));
  vRes = _mm_blendv_epi8(vRes, _mm_set1_epi32(-1), packMask4Pd(mLe0));
  const int solved = _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(mIn, mGt38), mLe0));
  if (__builtin_expect(solved != 0xF, 0)) return af3DistogramBin4Fixup(vd2, vd, vRes, solved, lower);
  return vRes;
}

__attribute__((noinline, target("avx2")))
inline __m128i chaiDistogramClass4Fixup(__m256d vsq, __m256d vd, __m128i vRes, int solved, const float chaiEdges[38]) noexcept {
  alignas(32) double d2a[4], da[4];
  alignas(16) int ba[4];
  _mm256_store_pd(d2a, vsq);
  _mm256_store_pd(da, vd);
  _mm_store_si128(reinterpret_cast<__m128i*>(ba), vRes);
  for (int k = 0; k < 4; ++k) {
    if (!(solved & (1 << k))) ba[k] = chaiDistogramClassWithSqrt(d2a[k], da[k], chaiEdges);
  }
  return _mm_load_si128(reinterpret_cast<const __m128i*>(ba));
}

// Exact 0-ULP 4-wide AVX2 Chai-1 38-class distogram: inlined fast path, cold fixup out-of-line.
__attribute__((always_inline, target("avx2")))
inline __m128i chaiDistogramClass4Avx2(__m256d vsq, const float chaiEdges[38]) noexcept {
  const __m256d vMaxSq = _mm256_set1_pd(2575.57);
  const __m256d vInf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
  const __m256d mFar = _mm256_and_pd(_mm256_cmp_pd(vsq, vMaxSq, _CMP_GT_OQ),
                                     _mm256_cmp_pd(vsq, vInf, _CMP_LT_OQ));
  if (__builtin_expect(_mm256_movemask_pd(mFar) == 0xF, 0)) return _mm_set1_epi32(37);
  const __m256d vd = _mm256_sqrt_pd(vsq);
  const __m128 vDist = _mm256_cvtpd_ps(vd);
  const __m128 vE1 = _mm_set1_ps(chaiEdges[1]);
  const __m128 vE37 = _mm_set1_ps(chaiEdges[37]);
  const __m128 mLe1 = _mm_cmple_ps(vDist, vE1);
  const __m128 mGt37 = _mm_or_ps(_mm_cmpgt_ps(vDist, vE37), _mm_castsi128_ps(packMask4Pd(mFar)));
  const __m128i vEst = _mm_cvttps_epi32(_mm_mul_ps(_mm_sub_ps(vDist, _mm_set1_ps(3.25f)),
                                                   _mm_set1_ps(37.0f / 47.5f)));
  const __m128i vc = _mm_min_epi32(_mm_max_epi32(vEst, _mm_set1_epi32(1)), _mm_set1_epi32(36));
  const __m128 eLo = _mm_i32gather_ps(chaiEdges, vc, 4);
  const __m128 eHi = _mm_i32gather_ps(chaiEdges + 1, vc, 4);
  const __m128 mIn = _mm_and_ps(_mm_cmpgt_ps(vDist, eLo), _mm_cmple_ps(vDist, eHi));
  __m128i vRes = _mm_blendv_epi8(vc, _mm_set1_epi32(37), _mm_castps_si128(mGt37));
  vRes = _mm_blendv_epi8(vRes, _mm_setzero_si128(), _mm_castps_si128(mLe1));
  const int solved = _mm_movemask_ps(_mm_or_ps(_mm_or_ps(mIn, mGt37), mLe1));
  if (__builtin_expect(solved != 0xF, 0)) return chaiDistogramClass4Fixup(vsq, vd, vRes, solved, chaiEdges);
  return vRes;
}

__attribute__((noinline, target("avx2")))
inline __m128i boltz2DistogramBin4Fixup(__m256d vsq, __m256d vd, __m128i vRes, int solved, const double edges[37]) noexcept {
  alignas(32) double d2a[4], da[4];
  alignas(16) int ba[4];
  _mm256_store_pd(d2a, vsq);
  _mm256_store_pd(da, vd);
  _mm_store_si128(reinterpret_cast<__m128i*>(ba), vRes);
  for (int k = 0; k < 4; ++k) {
    if (!(solved & (1 << k))) ba[k] = boltz2DistogramBinWithSqrt(d2a[k], da[k], edges);
  }
  return _mm_load_si128(reinterpret_cast<const __m128i*>(ba));
}

// Exact 0-ULP 4-wide AVX2 Boltz-2 38-bin distogram: inlined fast path, cold fixup out-of-line.
__attribute__((always_inline, target("avx2")))
inline __m128i boltz2DistogramBin4Avx2(__m256d vsq, const double edges[37]) noexcept {
  const __m256d vMaxSq = _mm256_set1_pd(2575.5626);
  const __m256d mFar = _mm256_cmp_pd(vsq, vMaxSq, _CMP_GT_OQ);
  if (__builtin_expect(_mm256_movemask_pd(mFar) == 0xF, 0)) return _mm_set1_epi32(37);
  const __m256d vd = _mm256_sqrt_pd(vsq);
  const __m256d mLe0 = _mm256_cmp_pd(vd, _mm256_set1_pd(edges[0]), _CMP_LE_OQ);
  const __m256d mGt36 = _mm256_or_pd(mFar, _mm256_cmp_pd(vd, _mm256_set1_pd(edges[36]), _CMP_GT_OQ));
  const __m128i vEst = _mm_add_epi32(
      _mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_sub_pd(vd, _mm256_set1_pd(3.25)),
                                        _mm256_set1_pd(36.0 / 47.5))),
      _mm_set1_epi32(1));
  const __m128i vb = _mm_min_epi32(_mm_max_epi32(vEst, _mm_set1_epi32(1)), _mm_set1_epi32(36));
  const __m128i vbM1 = _mm_sub_epi32(vb, _mm_set1_epi32(1));
  const __m256d ePrev = _mm256_i32gather_pd(edges, vbM1, 8);
  const __m256d eCur = _mm256_i32gather_pd(edges, vb, 8);
  const __m256d mIn = _mm256_and_pd(_mm256_cmp_pd(ePrev, vd, _CMP_LT_OQ),
                                    _mm256_cmp_pd(vd, eCur, _CMP_LE_OQ));
  __m128i vRes = _mm_blendv_epi8(vb, _mm_set1_epi32(37), packMask4Pd(mGt36));
  vRes = _mm_blendv_epi8(vRes, _mm_setzero_si128(), packMask4Pd(mLe0));
  const int solved = _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(mIn, mGt36), mLe0));
  if (__builtin_expect(solved != 0xF, 0)) return boltz2DistogramBin4Fixup(vsq, vd, vRes, solved, edges);
  return vRes;
}

__attribute__((noinline, target("avx2")))
inline __m128i rf3DistogramBin4Fixup(__m256d vsq, __m128i vRes, int solved, const double bounds[63]) noexcept {
  alignas(32) double d2a[4];
  alignas(16) int ba[4];
  _mm256_store_pd(d2a, vsq);
  _mm_store_si128(reinterpret_cast<__m128i*>(ba), vRes);
  for (int k = 0; k < 4; ++k) {
    if (!(solved & (1 << k))) ba[k] = rf3DistogramBin(d2a[k], bounds);
  }
  return _mm_load_si128(reinterpret_cast<const __m128i*>(ba));
}

// Exact 0-ULP 4-wide AVX2 RoseTTAFold-3 64-bin distogram: inlined fast path, zero sqrt on >20 A.
__attribute__((always_inline, target("avx2")))
inline __m128i rf3DistogramBin4Avx2(__m256d vsq, const double bounds[63]) noexcept {
  const __m256d vMaxSq = _mm256_set1_pd(400.01);
  const __m256d mFar = _mm256_cmp_pd(vsq, vMaxSq, _CMP_GT_OQ);
  if (__builtin_expect(_mm256_movemask_pd(mFar) == 0xF, 1)) return _mm_set1_epi32(63);
  const __m256d vMinSq = _mm256_set1_pd(0.99);
  const __m256d mNear = _mm256_cmp_pd(vsq, vMinSq, _CMP_LT_OQ);
  if (__builtin_expect(_mm256_movemask_pd(_mm256_or_pd(mFar, mNear)) == 0xF, 0)) {
    return _mm_blendv_epi8(_mm_setzero_si128(), _mm_set1_epi32(63), packMask4Pd(mFar));
  }
  const __m256d vd = _mm256_sqrt_pd(vsq);
  const __m256d mLe0 = _mm256_cmp_pd(vd, _mm256_set1_pd(bounds[0]), _CMP_LE_OQ);
  const __m256d mGt62 = _mm256_or_pd(mFar, _mm256_cmp_pd(vd, _mm256_set1_pd(bounds[62]), _CMP_GT_OQ));
  const __m128i vEst = _mm_add_epi32(
      _mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_sub_pd(vd, _mm256_set1_pd(4.0)), _mm256_set1_pd(2.0))),
      _mm_set1_epi32(31));
  const __m128i vb = _mm_min_epi32(_mm_max_epi32(vEst, _mm_set1_epi32(30)), _mm_set1_epi32(62));
  const __m128i vbM1 = _mm_sub_epi32(vb, _mm_set1_epi32(1));
  const __m256d bPrev = _mm256_i32gather_pd(bounds, vbM1, 8);
  const __m256d bCur = _mm256_i32gather_pd(bounds, vb, 8);
  const __m256d mIn = _mm256_and_pd(_mm256_cmp_pd(bPrev, vd, _CMP_LT_OQ),
                                    _mm256_cmp_pd(vd, bCur, _CMP_LE_OQ));
  __m128i vRes = _mm_blendv_epi8(vb, _mm_set1_epi32(63), packMask4Pd(mGt62));
  vRes = _mm_blendv_epi8(vRes, _mm_setzero_si128(), packMask4Pd(mLe0));
  const int solved = _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(mIn, mGt62), mLe0));
  if (__builtin_expect(solved != 0xF, 0)) return rf3DistogramBin4Fixup(vsq, vRes, solved, bounds);
  return vRes;
}

__attribute__((noinline, target("avx2")))
inline __m256i hf3DistogramBin8Fixup(__m256 vd2, __m256i vRes, int solved, const float lowerHi[40]) noexcept {
  alignas(32) float d2a[8];
  alignas(32) int ba[8];
  _mm256_store_ps(d2a, vd2);
  _mm256_store_si256(reinterpret_cast<__m256i*>(ba), vRes);
  for (int k = 0; k < 8; ++k) {
    if (!(solved & (1 << k))) {
      const float d2 = d2a[k];
      int res = -1;
      if (d2 > lowerHi[0] && d2 < 1e8f) {
        int loB = 0, hiB = 38;
        while (loB < hiB) {
          const int mid = (loB + hiB + 1) >> 1;
          if (lowerHi[mid] < d2) loB = mid;
          else hiB = mid - 1;
        }
        if (d2 > lowerHi[loB] && d2 < lowerHi[loB + 1]) res = loB;
      }
      ba[k] = res;
    }
  }
  return _mm256_load_si256(reinterpret_cast<const __m256i*>(ba));
}

// Exact 0-ULP 8-wide AVX2 HelixFold3 39-bin float32 distogram: inlined fast path, cold fixup out-of-line.
__attribute__((always_inline, target("avx2")))
inline __m256i hf3DistogramBin8Avx2(__m256 vd2, const float lowerHi[40]) noexcept {
  const __m256 vLow0 = _mm256_set1_ps(lowerHi[0]);
  const __m256 vLow38 = _mm256_set1_ps(lowerHi[38]);
  const __m256 v1e8 = _mm256_set1_ps(1e8f);
  const __m256 mGt38 = _mm256_and_ps(_mm256_cmp_ps(vd2, vLow38, _CMP_GT_OQ),
                                     _mm256_cmp_ps(vd2, v1e8, _CMP_LT_OQ));
  if (__builtin_expect(_mm256_movemask_ps(mGt38) == 0xFF, 0)) return _mm256_set1_epi32(38);
  const __m256 mLe0 = _mm256_cmp_ps(vd2, vLow0, _CMP_LE_OQ);
  if (__builtin_expect(_mm256_movemask_ps(_mm256_or_ps(mGt38, mLe0)) == 0xFF, 0)) {
    return _mm256_blendv_epi8(_mm256_set1_epi32(-1), _mm256_set1_epi32(38), _mm256_castps_si256(mGt38));
  }
  const __m256 vd = _mm256_sqrt_ps(vd2);
  const __m256i vEst = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(vd, _mm256_set1_ps(3.25f)),
                                                         _mm256_set1_ps(0.8f)));
  const __m256i vb = _mm256_min_epi32(_mm256_max_epi32(vEst, _mm256_setzero_si256()), _mm256_set1_epi32(38));
  const __m256 vLo = _mm256_i32gather_ps(lowerHi, vb, 4);
  const __m256 vHi = _mm256_i32gather_ps(lowerHi + 1, vb, 4);
  const __m256 mIn = _mm256_and_ps(_mm256_cmp_ps(vd2, vLo, _CMP_GT_OQ),
                                   _mm256_cmp_ps(vd2, vHi, _CMP_LT_OQ));
  __m256i vRes = _mm256_blendv_epi8(vb, _mm256_set1_epi32(38), _mm256_castps_si256(mGt38));
  vRes = _mm256_blendv_epi8(vRes, _mm256_set1_epi32(-1), _mm256_castps_si256(mLe0));
  const int solved = _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(mIn, mGt38), mLe0));
  if (__builtin_expect(solved != 0xFF, 0)) return hf3DistogramBin8Fixup(vd2, vRes, solved, lowerHi);
  return vRes;
}

// Exact IEEE-754 double 4-wide AVX2 tile kernel for templateGeometry (no FMA; bit-identical with -ffp-contract=off).
__attribute__((target("avx2")))
inline void templateGeometryTileAvx2(int i, int j0, int j1, bool chai, bool addFrameEpsilon,
                                     const SoaFrames& f, const float* mcRow,
                                     const double lower[39], const float chaiEdges[38],
                                     const uint8_t* aligned,
                                     float* pbmOut, float* bbmOut, float* uvOut, int* binOut) {
  const float bmiF = f.betaMask[i], fmiF = f.frameMask[i];
  const double bmi = (double)bmiF, fmi = (double)fmiF;
  const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
  const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
  const double* r = f.rot.data() + (size_t)i * 9;
  const bool rZero = f.rotZero[i] != 0;
  const __m128 vBmiF = _mm_set1_ps(bmiF), vFmiF = _mm_set1_ps(fmiF);
  const __m128 vOneF = _mm_set1_ps(1.0f);
  const __m256d vBxi = _mm256_set1_pd(bxi), vByi = _mm256_set1_pd(byi), vBzi = _mm256_set1_pd(bzi);
  const __m256d vTxi = _mm256_set1_pd(txi), vTyi = _mm256_set1_pd(tyi), vTzi = _mm256_set1_pd(tzi);
  const __m256d vr0 = _mm256_set1_pd(r[0]), vr3 = _mm256_set1_pd(r[3]), vr6 = _mm256_set1_pd(r[6]);
  const __m256d vr1 = _mm256_set1_pd(r[1]), vr4 = _mm256_set1_pd(r[4]), vr7 = _mm256_set1_pd(r[7]);
  const __m256d vr2 = _mm256_set1_pd(r[2]), vr5 = _mm256_set1_pd(r[5]), vr8 = _mm256_set1_pd(r[8]);
  const __m256d vEps = _mm256_set1_pd(1e-6);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m256d vTiny = _mm256_set1_pd(1e-10);
  const __m128 vZeroF = _mm_setzero_ps();
  const __m128i vNeg1 = _mm_set1_epi32(-1);
  const double* bx = f.bx.data(); const double* by = f.by.data(); const double* bz = f.bz.data();
  const double* tx = f.tx.data(); const double* ty = f.ty.data(); const double* tz = f.tz.data();
  const float* betaMask = f.betaMask.data();
  const float* frameMask = f.frameMask.data();
  const bool alI = chai && aligned[i] != 0;
  int j = j0;
  for (; j + 3 < j1; j += 4) {
    const int o = j - j0;
    const __m128 vMcF = _mm_loadu_ps(mcRow + j);
    // betaMask and frameMask are strictly +0.0f or +1.0f, so float32 mul is 100% bit-exact with FP64 for any float32 mcRow.
    const __m128 vPbmF = _mm_mul_ps(_mm_mul_ps(vBmiF, _mm_loadu_ps(betaMask + j)), vMcF);
    const __m128 vBbmF = _mm_mul_ps(_mm_mul_ps(vFmiF, _mm_loadu_ps(frameMask + j)), vMcF);
    _mm_storeu_ps(pbmOut + o, vPbmF);
    _mm_storeu_ps(bbmOut + o, vBbmF);

    const int anyBbm = _mm_movemask_ps(_mm_cmpneq_ps(vBbmF, vZeroF));
    const int negBbm = _mm_movemask_ps(vBbmF);
    const __m256d vDx = _mm256_sub_pd(_mm256_loadu_pd(tx + j), vTxi);
    const __m256d vDy = _mm256_sub_pd(_mm256_loadu_pd(ty + j), vTyi);
    const __m256d vDz = _mm256_sub_pd(_mm256_loadu_pd(tz + j), vTzi);
    __m128 fx, fy, fz;
    if (anyBbm == 0 && negBbm == 0) {
      if (rZero) {
        const __m256d vSz = _mm256_and_pd(_mm256_and_pd(_mm256_and_pd(vDx, vDy), vDz), vSignMask);
        fx = fy = fz = _mm256_cvtpd_ps(vSz);
      } else {
        const __m256d vx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr0, vDx), _mm256_mul_pd(vr3, vDy)), _mm256_mul_pd(vr6, vDz));
        const __m256d vy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr1, vDx), _mm256_mul_pd(vr4, vDy)), _mm256_mul_pd(vr7, vDz));
        const __m256d vz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr2, vDx), _mm256_mul_pd(vr5, vDy)), _mm256_mul_pd(vr8, vDz));
        fx = _mm256_cvtpd_ps(_mm256_and_pd(vx, vSignMask));
        fy = _mm256_cvtpd_ps(_mm256_and_pd(vy, vSignMask));
        fz = _mm256_cvtpd_ps(_mm256_and_pd(vz, vSignMask));
      }
    } else {
      const __m256d vx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr0, vDx), _mm256_mul_pd(vr3, vDy)), _mm256_mul_pd(vr6, vDz));
      const __m256d vy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr1, vDx), _mm256_mul_pd(vr4, vDy)), _mm256_mul_pd(vr7, vDz));
      const __m256d vz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr2, vDx), _mm256_mul_pd(vr5, vDy)), _mm256_mul_pd(vr8, vDz));
      const __m256d vLen = _mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)), _mm256_mul_pd(vz, vz)));
      const __m256d vNorm = addFrameEpsilon ? _mm256_add_pd(vLen, vEps) : _mm256_max_pd(vLen, vEps);
      if (_mm_movemask_ps(_mm_cmpeq_ps(vBbmF, vOneF)) == 0xF) {
        fx = _mm256_cvtpd_ps(_mm256_div_pd(vx, vNorm));
        fy = _mm256_cvtpd_ps(_mm256_div_pd(vy, vNorm));
        fz = _mm256_cvtpd_ps(_mm256_div_pd(vz, vNorm));
      } else {
        const __m256d vBbmD = _mm256_cvtps_pd(vBbmF);
        fx = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_div_pd(vx, vNorm), vBbmD));
        fy = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_div_pd(vy, vNorm), vBbmD));
        fz = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_div_pd(vz, vNorm), vBbmD));
      }
    }
    store4x3InterleavePs(fx, fy, fz, uvOut + (size_t)o * 3);

    if (!chai) {
      const __m128 mPbmNz = _mm_cmpneq_ps(vPbmF, vZeroF);
      const int anyPbm = _mm_movemask_ps(mPbmNz);
      if (anyPbm == 0) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(binOut + o), vNeg1);
      } else {
        const __m256d bdx = _mm256_sub_pd(vBxi, _mm256_loadu_pd(bx + j));
        const __m256d bdy = _mm256_sub_pd(vByi, _mm256_loadu_pd(by + j));
        const __m256d bdz = _mm256_sub_pd(vBzi, _mm256_loadu_pd(bz + j));
        const __m256d vd2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(bdx, bdx), _mm256_mul_pd(bdy, bdy)), _mm256_mul_pd(bdz, bdz));
        __m128i vBin = af3DistogramBin4Avx2(vd2, lower);
        if (anyPbm != 0xF) vBin = _mm_blendv_epi8(vNeg1, vBin, _mm_castps_si128(mPbmNz));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(binOut + o), vBin);
      }
    } else {
      const __m128 mPosPbm = _mm_cmpgt_ps(vPbmF, vZeroF);
      const int posPbm = _mm_movemask_ps(mPosPbm);
      if (posPbm == 0xF) {
        const __m256d bdx = _mm256_sub_pd(vBxi, _mm256_loadu_pd(bx + j));
        const __m256d bdy = _mm256_sub_pd(vByi, _mm256_loadu_pd(by + j));
        const __m256d bdz = _mm256_sub_pd(vBzi, _mm256_loadu_pd(bz + j));
        const __m256d vsq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vTiny, _mm256_mul_pd(bdx, bdx)),
                                                        _mm256_mul_pd(bdy, bdy)), _mm256_mul_pd(bdz, bdz));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(binOut + o), chaiDistogramClass4Avx2(vsq, chaiEdges));
      } else {
        alignas(16) int ba[4] = {};
        if (posPbm != 0) {
          const __m256d bdx = _mm256_sub_pd(vBxi, _mm256_loadu_pd(bx + j));
          const __m256d bdy = _mm256_sub_pd(vByi, _mm256_loadu_pd(by + j));
          const __m256d bdz = _mm256_sub_pd(vBzi, _mm256_loadu_pd(bz + j));
          const __m256d vsq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vTiny, _mm256_mul_pd(bdx, bdx)),
                                                          _mm256_mul_pd(bdy, bdy)), _mm256_mul_pd(bdz, bdz));
          _mm_store_si128(reinterpret_cast<__m128i*>(ba), chaiDistogramClass4Avx2(vsq, chaiEdges));
        }
        for (int k = 0; k < 4; ++k) {
          binOut[o + k] = (posPbm & (1 << k)) ? ba[k] : (!mcRow[j + k] ? 38 : (alI && aligned[j + k] ? 37 : 0));
        }
      }
    }
  }
  for (; j < j1; ++j) {
    const int o = j - j0;
    const double chain = mcRow[j];
    const float pbm = (float)(bmi * (double)betaMask[j] * chain);
    const float backbone = (float)(fmi * (double)frameMask[j] * chain);
    pbmOut[o] = pbm;
    bbmOut[o] = backbone;
    const double dx = tx[j] - txi, dy = ty[j] - tyi, dz = tz[j] - tzi;
    const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
    const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
    const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
    if (backbone == 0.0f && !std::signbit(backbone)) {
      uvOut[(size_t)o * 3 + 0] = std::signbit(x) ? -0.0f : 0.0f;
      uvOut[(size_t)o * 3 + 1] = std::signbit(y) ? -0.0f : 0.0f;
      uvOut[(size_t)o * 3 + 2] = std::signbit(z) ? -0.0f : 0.0f;
    } else {
      const double length = std::sqrt((x * x + y * y) + z * z);
      const double norm = addFrameEpsilon ? length + 1e-6 : std::max(length, 1e-6);
      uvOut[(size_t)o * 3 + 0] = (float)((x / norm) * (double)backbone);
      uvOut[(size_t)o * 3 + 1] = (float)((y / norm) * (double)backbone);
      uvOut[(size_t)o * 3 + 2] = (float)((z / norm) * (double)backbone);
    }
    if (!chai) {
      if (pbm != 0.0f) {
        const double bdx = bxi - bx[j], bdy = byi - by[j], bdz = bzi - bz[j];
        binOut[o] = af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
      } else {
        binOut[o] = -1;
      }
    } else {
      if (pbm > 0.0f) {
        const double bdx = bxi - bx[j], bdy = byi - by[j], bdz = bzi - bz[j];
        binOut[o] = chaiDistogramClass(((1e-10 + bdx * bdx) + bdy * bdy) + bdz * bdz, chaiEdges);
      } else {
        binOut[o] = !mcRow[j] ? 38 : (alI && aligned[j] ? 37 : 0);
      }
    }
  }
}

__attribute__((target("avx2")))
inline void streamFenceAvx2() noexcept { _mm_sfence(); }

template <bool StreamStores = false>
__attribute__((target("avx2")))
inline int emitPair2Avx2(int* idxDst, float* valDst, int c0, int c1) {
  if (c0 >= 0 && c1 >= 0) {
    const __m256i vi = _mm256_setr_epi32(c0, c1, -1, -1, -1, -1, -1, -1);
    const __m256 vf = _mm256_setr_ps(1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    storePair8Avx2<StreamStores>(idxDst, valDst, vi, vf);
    return 2;
  }
  alignas(32) int ti[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  alignas(32) float tv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int m = 0;
  if (c0 >= 0) { ti[m] = c0; tv[m] = 1.0f; ++m; }
  if (c1 >= 0) { ti[m] = c1; tv[m] = 1.0f; ++m; }
  storePair8Avx2<StreamStores>(idxDst, valDst, _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)), _mm256_load_ps(tv));
  return m;
}

template <bool StreamStores, int VarLane>
__attribute__((target("avx2")))
inline int emitPair2HoistedAvx2(int* idxDst, float* valDst, int c0, int c1,
                                __m256i vBaseIdx, __m256 vVal) noexcept {
  if (c0 >= 0 && c1 >= 0) {
    const __m128i lo = _mm_insert_epi32(_mm256_castsi256_si128(vBaseIdx), VarLane == 0 ? c0 : c1, VarLane);
    storePair8Avx2<StreamStores>(idxDst, valDst, _mm256_inserti128_si256(vBaseIdx, lo, 0), vVal);
    return 2;
  }
  return emitPair2Avx2<StreamStores>(idxDst, valDst, c0, c1);
}

// Exact IEEE-754 double 4-wide AVX2 tile kernel for fused zero-intermediate sparseProtenixRows (writes all 8 slots/pair).
template <bool StreamStores = false>
__attribute__((target("avx2")))
inline int sparseProtenixTileAvx2(int i, int j0, int j1, const SoaFrames& f, const float* mcRow,
                                  const double lower[39], const int* colI, int colJi,
                                  int distogramBins, int vectorAt,
                                  int* idxOut, float* valOut) {
  constexpr int MAX_NZ = 8;
  const float bmiF = f.betaMask[i], fmiF = f.frameMask[i];
  const double bmi = (double)bmiF, fmi = (double)fmiF;
  const __m256 vPair2Val = _mm256_setr_ps(1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
  const __m256i vPair2IdxBase = _mm256_setr_epi32(0, colJi, -1, -1, -1, -1, -1, -1);
  if (bmi == 0.0 && fmi == 0.0) {
    bool allFinite = true;
    int jj = j0;
    const __m256i vExp = _mm256_set1_epi32(0x7f800000);
    for (; jj + 7 < j1; jj += 8) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mcRow + jj));
      const __m256i vInfNan = _mm256_cmpeq_epi32(_mm256_and_si256(v, vExp), vExp);
      if (!_mm256_testz_si256(vInfNan, vInfNan)) { allFinite = false; break; }
    }
    if (allFinite) {
      for (; jj < j1; ++jj) if (!std::isfinite(mcRow[jj])) { allFinite = false; break; }
    }
    if (allFinite) {
      int maxK = 1;
      for (int j = j0; j < j1; ++j) {
        const size_t dst = (size_t)(j - j0) * MAX_NZ;
        const int m = emitPair2HoistedAvx2<StreamStores, 0>(idxOut + dst, valOut + dst, colI[j], colJi, vPair2IdxBase, vPair2Val);
        if (m > maxK) maxK = m;
      }
      return maxK;
    }
  }
  const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
  const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
  const double* r = f.rot.data() + (size_t)i * 9;
  const __m128 vBmiF = _mm_set1_ps(bmiF), vFmiF = _mm_set1_ps(fmiF);
  const __m128 vOneF = _mm_set1_ps(1.0f);
  const __m128 vZeroF = _mm_setzero_ps();
  const __m128i vDistBins = _mm_set1_epi32(distogramBins);
  const __m128i vColJi = _mm_set1_epi32(colJi);
  const __m128i vIdxHi = _mm_setr_epi32(vectorAt + 0, vectorAt + 1, vectorAt + 2, vectorAt + 3);
  const __m256d vBxi = _mm256_set1_pd(bxi), vByi = _mm256_set1_pd(byi), vBzi = _mm256_set1_pd(bzi);
  const __m256d vTxi = _mm256_set1_pd(txi), vTyi = _mm256_set1_pd(tyi), vTzi = _mm256_set1_pd(tzi);
  const __m256d vr0 = _mm256_set1_pd(r[0]), vr3 = _mm256_set1_pd(r[3]), vr6 = _mm256_set1_pd(r[6]);
  const __m256d vr1 = _mm256_set1_pd(r[1]), vr4 = _mm256_set1_pd(r[4]), vr7 = _mm256_set1_pd(r[7]);
  const __m256d vr2 = _mm256_set1_pd(r[2]), vr5 = _mm256_set1_pd(r[5]), vr8 = _mm256_set1_pd(r[8]);
  const __m256d vEps = _mm256_set1_pd(1e-6);
  const double* bx = f.bx.data(); const double* by = f.by.data(); const double* bz = f.bz.data();
  const double* tx = f.tx.data(); const double* ty = f.ty.data(); const double* tz = f.tz.data();
  const float* betaMask = f.betaMask.data();
  const float* frameMask = f.frameMask.data();
  int maxK = 1;
  int j = j0;
  alignas(32) float pbmA[4], bbmA[4], uxA[4], uyA[4], uzA[4];
  alignas(16) int binA[4];
  alignas(32) int ti[8];
  alignas(32) float tv[8];
  for (; j + 3 < j1; j += 4) {
    const int o = j - j0;
    const __m128 vMcF = _mm_loadu_ps(mcRow + j);
    if (_mm_movemask_ps(_mm_cmpneq_ps(vMcF, vZeroF)) == 0) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(o + k) * MAX_NZ;
        const int m = emitPair2HoistedAvx2<StreamStores, 0>(idxOut + dst, valOut + dst, colI[j + k], colJi, vPair2IdxBase, vPair2Val);
        if (m > maxK) maxK = m;
      }
      continue;
    }
    const __m128 vPbmF = _mm_mul_ps(_mm_mul_ps(vBmiF, _mm_loadu_ps(betaMask + j)), vMcF);
    const __m128 vBbmF = _mm_mul_ps(_mm_mul_ps(vFmiF, _mm_loadu_ps(frameMask + j)), vMcF);
    const int anyPbm = _mm_movemask_ps(_mm_cmpneq_ps(vPbmF, vZeroF));
    const int anyBbm = _mm_movemask_ps(_mm_cmpneq_ps(vBbmF, vZeroF));
    if (anyPbm == 0 && anyBbm == 0) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(o + k) * MAX_NZ;
        const int m = emitPair2HoistedAvx2<StreamStores, 0>(idxOut + dst, valOut + dst, colI[j + k], colJi, vPair2IdxBase, vPair2Val);
        if (m > maxK) maxK = m;
      }
      continue;
    }
    __m128i vBin = _mm_set1_epi32(-1);
    if (anyPbm != 0) {
      const __m256d bdx = _mm256_sub_pd(vBxi, _mm256_loadu_pd(bx + j));
      const __m256d bdy = _mm256_sub_pd(vByi, _mm256_loadu_pd(by + j));
      const __m256d bdz = _mm256_sub_pd(vBzi, _mm256_loadu_pd(bz + j));
      const __m256d vd2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(bdx, bdx), _mm256_mul_pd(bdy, bdy)), _mm256_mul_pd(bdz, bdz));
      vBin = af3DistogramBin4Avx2(vd2, lower);
    }
    __m128 vUx = vZeroF, vUy = vZeroF, vUz = vZeroF;
    if (anyBbm != 0) {
      const __m256d vDx = _mm256_sub_pd(_mm256_loadu_pd(tx + j), vTxi);
      const __m256d vDy = _mm256_sub_pd(_mm256_loadu_pd(ty + j), vTyi);
      const __m256d vDz = _mm256_sub_pd(_mm256_loadu_pd(tz + j), vTzi);
      const __m256d vx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr0, vDx), _mm256_mul_pd(vr3, vDy)), _mm256_mul_pd(vr6, vDz));
      const __m256d vy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr1, vDx), _mm256_mul_pd(vr4, vDy)), _mm256_mul_pd(vr7, vDz));
      const __m256d vz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vr2, vDx), _mm256_mul_pd(vr5, vDy)), _mm256_mul_pd(vr8, vDz));
      const __m256d vLen = _mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)), _mm256_mul_pd(vz, vz)));
      const __m256d vNorm = _mm256_add_pd(vLen, vEps);
      if (_mm_movemask_ps(_mm_cmpeq_ps(vBbmF, vOneF)) == 0xF) {
        vUx = _mm256_cvtpd_ps(_mm256_div_pd(vx, vNorm));
        vUy = _mm256_cvtpd_ps(_mm256_div_pd(vy, vNorm));
        vUz = _mm256_cvtpd_ps(_mm256_div_pd(vz, vNorm));
      } else {
        const __m256d vBbmD = _mm256_cvtps_pd(vBbmF);
        vUx = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_div_pd(vx, vNorm), vBbmD));
        vUy = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_div_pd(vy, vNorm), vBbmD));
        vUz = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_div_pd(vz, vNorm), vBbmD));
      }
    }
    // Zero-STLF register-only 8-slot emit for full-8 active pairs (~99% of on-chain pairs).
    const __m128i vCi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(colI + j));
    if (anyPbm == 0xF && anyBbm == 0xF && colJi >= 0 &&
        _mm_movemask_ps(_mm_castsi128_ps(_mm_or_si128(vBin, vCi))) == 0 &&
        (_mm_movemask_ps(_mm_cmpneq_ps(vUx, vZeroF)) &
         _mm_movemask_ps(_mm_cmpneq_ps(vUy, vZeroF)) &
         _mm_movemask_ps(_mm_cmpneq_ps(vUz, vZeroF))) == 0xF) {
      maxK = 8;
      const __m128i b39_01 = _mm_unpacklo_epi32(vBin, vDistBins);
      const __m128i b39_23 = _mm_unpackhi_epi32(vBin, vDistBins);
      const __m128i cj_01 = _mm_unpacklo_epi32(vCi, vColJi);
      const __m128i cj_23 = _mm_unpackhi_epi32(vCi, vColJi);
      const __m128i idxLo0 = _mm_unpacklo_epi64(b39_01, cj_01);
      const __m128i idxLo1 = _mm_unpackhi_epi64(b39_01, cj_01);
      const __m128i idxLo2 = _mm_unpacklo_epi64(b39_23, cj_23);
      const __m128i idxLo3 = _mm_unpackhi_epi64(b39_23, cj_23);
      __m128 h0 = vUx, h1 = vUy, h2 = vUz, h3 = vBbmF;
      _MM_TRANSPOSE4_PS(h0, h1, h2, h3);
      __m128 lo0, lo1, lo2, lo3;
      if (_mm_movemask_ps(_mm_cmpeq_ps(vPbmF, vOneF)) == 0xF) {
        lo0 = lo1 = lo2 = lo3 = vOneF;
      } else {
        const __m128 p01 = _mm_unpacklo_ps(vOneF, vPbmF);
        const __m128 p23 = _mm_unpackhi_ps(vOneF, vPbmF);
        lo0 = _mm_movelh_ps(p01, vOneF);
        lo1 = _mm_movehl_ps(vOneF, p01);
        lo2 = _mm_movelh_ps(p23, vOneF);
        lo3 = _mm_movehl_ps(vOneF, p23);
      }
      const size_t d0 = (size_t)(o + 0) * MAX_NZ;
      const size_t d1 = (size_t)(o + 1) * MAX_NZ;
      const size_t d2 = (size_t)(o + 2) * MAX_NZ;
      const size_t d3 = (size_t)(o + 3) * MAX_NZ;
      storePair8Avx2<StreamStores>(idxOut + d0, valOut + d0, _mm256_set_m128i(vIdxHi, idxLo0), _mm256_set_m128(h0, lo0));
      storePair8Avx2<StreamStores>(idxOut + d1, valOut + d1, _mm256_set_m128i(vIdxHi, idxLo1), _mm256_set_m128(h1, lo1));
      storePair8Avx2<StreamStores>(idxOut + d2, valOut + d2, _mm256_set_m128i(vIdxHi, idxLo2), _mm256_set_m128(h2, lo2));
      storePair8Avx2<StreamStores>(idxOut + d3, valOut + d3, _mm256_set_m128i(vIdxHi, idxLo3), _mm256_set_m128(h3, lo3));
      continue;
    }
    _mm_store_ps(pbmA, vPbmF);
    _mm_store_ps(bbmA, vBbmF);
    _mm_store_si128(reinterpret_cast<__m128i*>(binA), vBin);
    _mm_store_ps(uxA, vUx);
    _mm_store_ps(uyA, vUy);
    _mm_store_ps(uzA, vUz);
    for (int k = 0; k < 4; ++k) {
      const size_t dst = (size_t)(o + k) * MAX_NZ;
      int* oI = StreamStores ? ti : (idxOut + dst);
      float* oV = StreamStores ? tv : (valOut + dst);
      int m = 0;
      if (anyPbm & (1 << k)) {
        if (binA[k] >= 0) { oI[m] = binA[k]; oV[m] = 1.0f; ++m; }
        oI[m] = distogramBins; oV[m] = pbmA[k]; ++m;
      }
      const int ci = colI[j + k];
      if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
      if (colJi >= 0) { oI[m] = colJi; oV[m] = 1.0f; ++m; }
      if (anyBbm & (1 << k)) {
        if (uxA[k] != 0.0f) { oI[m] = vectorAt + 0; oV[m] = uxA[k]; ++m; }
        if (uyA[k] != 0.0f) { oI[m] = vectorAt + 1; oV[m] = uyA[k]; ++m; }
        if (uzA[k] != 0.0f) { oI[m] = vectorAt + 2; oV[m] = uzA[k]; ++m; }
        oI[m] = vectorAt + 3; oV[m] = bbmA[k]; ++m;
      }
      for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
      if constexpr (StreamStores) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(idxOut + dst), _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)));
        _mm256_stream_ps(valOut + dst, _mm256_load_ps(tv));
      }
      if (m > maxK) maxK = m;
    }
  }
  for (; j < j1; ++j) {
    const size_t dst = (size_t)(j - j0) * MAX_NZ;
    const float ch = mcRow[j];
    if (ch == 0.0f) {
      const int m = emitPair2HoistedAvx2<StreamStores, 0>(idxOut + dst, valOut + dst, colI[j], colJi, vPair2IdxBase, vPair2Val);
      if (m > maxK) maxK = m;
      continue;
    }
    int* oI = StreamStores ? ti : (idxOut + dst);
    float* oV = StreamStores ? tv : (valOut + dst);
    int m = 0;
    const int ci = colI[j];
    const double chain = (double)ch;
    const float pbm = (float)(bmi * (double)betaMask[j] * chain);
    if (pbm != 0.0f) {
      const double bdx = bxi - bx[j], bdy = byi - by[j], bdz = bzi - bz[j];
      const int b = af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
      if (b >= 0) { oI[m] = b; oV[m] = 1.0f; ++m; }
      oI[m] = distogramBins; oV[m] = pbm; ++m;
    }
    if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
    if (colJi >= 0) { oI[m] = colJi; oV[m] = 1.0f; ++m; }
    const float bbm = (float)(fmi * (double)frameMask[j] * chain);
    if (bbm != 0.0f) {
      const double dx = tx[j] - txi, dy = ty[j] - tyi, dz = tz[j] - tzi;
      const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
      const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
      const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
      const double norm = std::sqrt((x * x + y * y) + z * z) + 1e-6;
      const float ux0 = (float)((x / norm) * (double)bbm);
      const float uy0 = (float)((y / norm) * (double)bbm);
      const float uz0 = (float)((z / norm) * (double)bbm);
      if (ux0 != 0.0f) { oI[m] = vectorAt + 0; oV[m] = ux0; ++m; }
      if (uy0 != 0.0f) { oI[m] = vectorAt + 1; oV[m] = uy0; ++m; }
      if (uz0 != 0.0f) { oI[m] = vectorAt + 2; oV[m] = uz0; ++m; }
      oI[m] = vectorAt + 3; oV[m] = bbm; ++m;
    }
    for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
    if constexpr (StreamStores) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(idxOut + dst), _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)));
      _mm256_stream_ps(valOut + dst, _mm256_load_ps(tv));
    }
    if (m > maxK) maxK = m;
  }
  return maxK;
}

template <bool StreamStores = false>
__attribute__((target("avx2")))
inline int emitPair3Avx2(int* idxDst, float* valDst, int b0, float v0, int c0, int c1) {
  if (c0 >= 0 && c1 >= 0) {
    const __m256i vi = _mm256_setr_epi32(b0, c0, c1, -1, -1, -1, -1, -1);
    const __m256 vf = _mm256_setr_ps(v0, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    storePair8Avx2<StreamStores>(idxDst, valDst, vi, vf);
    return 3;
  }
  alignas(32) int ti[8] = {b0, -1, -1, -1, -1, -1, -1, -1};
  alignas(32) float tv[8] = {v0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int m = 1;
  if (c0 >= 0) { ti[m] = c0; tv[m] = 1.0f; ++m; }
  if (c1 >= 0) { ti[m] = c1; tv[m] = 1.0f; ++m; }
  storePair8Avx2<StreamStores>(idxDst, valDst, _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)), _mm256_load_ps(tv));
  return m;
}

__attribute__((noinline, target("avx2")))
inline void boltz2SignFallback4Avx2(int j, double cai0, double cai1, double cai2, __m128 vAf,
                                    const double* trX, const double* trY, const double* trZ,
                                    const double* r0, const double* r1, const double* r2,
                                    const double* r3, const double* r4, const double* r5,
                                    const double* r6, const double* r7, const double* r8,
                                    __m128& vS0, __m128& vS1, __m128& vS2) noexcept {
  const __m256d vAsymD = _mm256_cvtps_pd(vAf);
  const __m256d vZeroD = _mm256_setzero_pd();
  const __m256d vOneD = _mm256_set1_pd(1.0);
  const __m256d vNegOneD = _mm256_set1_pd(-1.0);
  const __m256d p0 = _mm256_sub_pd(_mm256_set1_pd(cai0), _mm256_loadu_pd(trX + j));
  const __m256d p1 = _mm256_sub_pd(_mm256_set1_pd(cai1), _mm256_loadu_pd(trY + j));
  const __m256d p2 = _mm256_sub_pd(_mm256_set1_pd(cai2), _mm256_loadu_pd(trZ + j));
  const __m256d vv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(r0 + j), p0),
                                                  _mm256_mul_pd(_mm256_loadu_pd(r3 + j), p1)),
                                    _mm256_mul_pd(_mm256_loadu_pd(r6 + j), p2));
  const __m256d vv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(r1 + j), p0),
                                                  _mm256_mul_pd(_mm256_loadu_pd(r4 + j), p1)),
                                    _mm256_mul_pd(_mm256_loadu_pd(r7 + j), p2));
  const __m256d vv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(r2 + j), p0),
                                                  _mm256_mul_pd(_mm256_loadu_pd(r5 + j), p1)),
                                    _mm256_mul_pd(_mm256_loadu_pd(r8 + j), p2));
  const __m256d sg0 = _mm256_blendv_pd(_mm256_blendv_pd(vv0, vOneD, _mm256_cmp_pd(vv0, vZeroD, _CMP_GT_OQ)),
                                       vNegOneD, _mm256_cmp_pd(vv0, vZeroD, _CMP_LT_OQ));
  const __m256d sg1 = _mm256_blendv_pd(_mm256_blendv_pd(vv1, vOneD, _mm256_cmp_pd(vv1, vZeroD, _CMP_GT_OQ)),
                                       vNegOneD, _mm256_cmp_pd(vv1, vZeroD, _CMP_LT_OQ));
  const __m256d sg2 = _mm256_blendv_pd(_mm256_blendv_pd(vv2, vOneD, _mm256_cmp_pd(vv2, vZeroD, _CMP_GT_OQ)),
                                       vNegOneD, _mm256_cmp_pd(vv2, vZeroD, _CMP_LT_OQ));
  vS0 = _mm256_cvtpd_ps(_mm256_mul_pd(sg0, vAsymD));
  vS1 = _mm256_cvtpd_ps(_mm256_mul_pd(sg1, vAsymD));
  vS2 = _mm256_cvtpd_ps(_mm256_mul_pd(sg2, vAsymD));
}

// Exact IEEE-754 4-wide AVX2 tile kernel for sparseBoltz2Rows: Sterbenz-verified float32 orientation signs with FP64 fallback,
// vectorized distogram, and register-only 8-slot streaming emit.
template <bool StreamStores = false>
__attribute__((target("avx2")))
inline int sparseBoltz2TileAvx2(int i, int j0, int j1,
                                const double* cbX, const double* cbY, const double* cbZ,
                                const double* caX, const double* caY, const double* caZ,
                                const double* trX, const double* trY, const double* trZ,
                                const double* r0, const double* r1, const double* r2,
                                const double* r3, const double* r4, const double* r5,
                                const double* r6, const double* r7, const double* r8,
                                const float* trXf, const float* trYf, const float* trZf,
                                const float* r0f, const float* r1f, const float* r2f,
                                const float* r3f, const float* r4f, const float* r5f,
                                const float* r6f, const float* r7f, const float* r8f,
                                const float* cbMask, const float* frameMask, bool binaryFrameMask,
                                const uint8_t* zeroGeom,
                                const float* asymRow, const double edges[37],
                                int colTi, const int* colTj,
                                int* idxOut, float* valOut) {
  constexpr int BINS = 38, MAX_NZ = 8;
  const double cbi0 = cbX[i], cbi1 = cbY[i], cbi2 = cbZ[i];
  const double cai0 = caX[i], cai1 = caY[i], cai2 = caZ[i];
  const float cbmiF = cbMask[i], fmiF = frameMask[i];
  const double cbmi = (double)cbmiF, fmi = (double)fmiF;
  const bool zgI = zeroGeom[i] != 0;
  const __m256d vCbi0 = _mm256_set1_pd(cbi0), vCbi1 = _mm256_set1_pd(cbi1), vCbi2 = _mm256_set1_pd(cbi2);
  const __m128 vCai0f = _mm_set1_ps((float)cai0), vCai1f = _mm_set1_ps((float)cai1), vCai2f = _mm_set1_ps((float)cai2);
  const __m128 vCbmiF = _mm_set1_ps(cbmiF), vFmiF = _mm_set1_ps(fmiF);
  const __m256d vTiny = _mm256_set1_pd(1e-10);
  const __m128 vZeroF = _mm_setzero_ps();
  const __m128 vOneF = _mm_set1_ps(1.0f);
  const __m128 vAbsMaskF = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
  const __m128 vSignMaskF = _mm_set1_ps(-0.0f);
  const __m128 vTolScaleF = _mm_set1_ps(1e-4f);
  const __m128 vTolFloorF = _mm_set1_ps(1e-30f);
  const __m128 vMaxSumF = _mm_set1_ps(1e15f);
  const __m128i vIdxLoBase = _mm_setr_epi32(0, BINS, BINS + 1, BINS + 2);
  const __m128i vIdxHiBase = _mm_setr_epi32(BINS + 3, BINS + 4, colTi, 0);
  const __m256 vPair2Val = _mm256_setr_ps(1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
  const __m256i vPair2IdxBase = _mm256_setr_epi32(colTi, 0, -1, -1, -1, -1, -1, -1);
  int maxK = 1;
  int j = j0;
  alignas(16) int binA[4];
  alignas(32) float cbmA[4], fmA[4], s0A[4], s1A[4], s2A[4];
  alignas(32) int ti[8];
  alignas(32) float tv[8];
  for (; j + 3 < j1; j += 4) {
    const int o = j - j0;
    const __m128 vAf = _mm_loadu_ps(asymRow + j);
    const int anyAsym = _mm_movemask_ps(_mm_cmpneq_ps(vAf, vZeroF));
    if (anyAsym == 0) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(o + k) * MAX_NZ;
        const int m = emitPair2HoistedAvx2<StreamStores, 1>(idxOut + dst, valOut + dst, colTi, colTj[j + k], vPair2IdxBase, vPair2Val);
        if (m > maxK) maxK = m;
      }
      continue;
    }
    if (zgI && zeroGeom[j] && zeroGeom[j + 1] && zeroGeom[j + 2] && zeroGeom[j + 3]) {
      bool all01 = true;
      for (int k = 0; k < 4; ++k) {
        const float af = asymRow[j + k];
        if (af != 0.0f && af != 1.0f) { all01 = false; break; }
      }
      if (all01) {
        for (int k = 0; k < 4; ++k) {
          const size_t dst = (size_t)(o + k) * MAX_NZ;
          const float af = asymRow[j + k];
          const int m = (af == 0.0f)
              ? emitPair2HoistedAvx2<StreamStores, 1>(idxOut + dst, valOut + dst, colTi, colTj[j + k], vPair2IdxBase, vPair2Val)
              : emitPair3Avx2<StreamStores>(idxOut + dst, valOut + dst, 0, 1.0f, colTi, colTj[j + k]);
          if (m > maxK) maxK = m;
        }
        continue;
      }
    }
    const __m256d d0 = _mm256_sub_pd(vCbi0, _mm256_loadu_pd(cbX + j));
    const __m256d d1 = _mm256_sub_pd(vCbi1, _mm256_loadu_pd(cbY + j));
    const __m256d d2 = _mm256_sub_pd(vCbi2, _mm256_loadu_pd(cbZ + j));
    const __m256d sq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vTiny, _mm256_mul_pd(d0, d0)),
                                                   _mm256_mul_pd(d1, d1)), _mm256_mul_pd(d2, d2));
    const __m128i vBin = boltz2DistogramBin4Avx2(sq, edges);
    const __m128 vCbm = _mm_mul_ps(_mm_mul_ps(vCbmiF, _mm_loadu_ps(cbMask + j)), vAf);
    const __m128 vFm = binaryFrameMask
        ? _mm_mul_ps(_mm_mul_ps(vFmiF, _mm_loadu_ps(frameMask + j)), vAf)
        : _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(fmi), _mm256_cvtps_pd(_mm_loadu_ps(frameMask + j))), _mm256_cvtps_pd(vAf)));

    // Sterbenz-verified float32 sign path (~99.9% of pairs): r*f and ca/tr are exact float32s with |r|<=1.
    const __m128 p0f = _mm_sub_ps(vCai0f, _mm_loadu_ps(trXf + j));
    const __m128 p1f = _mm_sub_ps(vCai1f, _mm_loadu_ps(trYf + j));
    const __m128 p2f = _mm_sub_ps(vCai2f, _mm_loadu_ps(trZf + j));
    const __m128 vv0f = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(r0f + j), p0f),
                                              _mm_mul_ps(_mm_loadu_ps(r3f + j), p1f)),
                                   _mm_mul_ps(_mm_loadu_ps(r6f + j), p2f));
    const __m128 vv1f = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(r1f + j), p0f),
                                              _mm_mul_ps(_mm_loadu_ps(r4f + j), p1f)),
                                   _mm_mul_ps(_mm_loadu_ps(r7f + j), p2f));
    const __m128 vv2f = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_loadu_ps(r2f + j), p0f),
                                              _mm_mul_ps(_mm_loadu_ps(r5f + j), p1f)),
                                   _mm_mul_ps(_mm_loadu_ps(r8f + j), p2f));
    const __m128 sumAbs = _mm_add_ps(_mm_add_ps(_mm_and_ps(p0f, vAbsMaskF), _mm_and_ps(p1f, vAbsMaskF)),
                                     _mm_and_ps(p2f, vAbsMaskF));
    const __m128 tol = _mm_add_ps(_mm_mul_ps(sumAbs, vTolScaleF), vTolFloorF);
    const __m128 mSafeSign = _mm_and_ps(
        _mm_and_ps(_mm_cmpgt_ps(_mm_and_ps(vv0f, vAbsMaskF), tol), _mm_cmpgt_ps(_mm_and_ps(vv1f, vAbsMaskF), tol)),
        _mm_and_ps(_mm_cmpgt_ps(_mm_and_ps(vv2f, vAbsMaskF), tol),
                   _mm_and_ps(_mm_cmplt_ps(sumAbs, vMaxSumF), _mm_cmpeq_ps(vAf, vAf))));
    __m128 vS0, vS1, vS2;
    if (__builtin_expect(_mm_movemask_ps(mSafeSign) == 0xF, 1)) {
      vS0 = _mm_xor_ps(vAf, _mm_and_ps(vv0f, vSignMaskF));
      vS1 = _mm_xor_ps(vAf, _mm_and_ps(vv1f, vSignMaskF));
      vS2 = _mm_xor_ps(vAf, _mm_and_ps(vv2f, vSignMaskF));
    } else {
      boltz2SignFallback4Avx2(j, cai0, cai1, cai2, vAf, trX, trY, trZ, r0, r1, r2, r3, r4, r5, r6, r7, r8, vS0, vS1, vS2);
    }

    // Zero-STLF register-only 8-slot emit for full-8 active pairs (~99% of on-chain pairs).
    const __m128i vCj = _mm_loadu_si128(reinterpret_cast<const __m128i*>(colTj + j));
    if (__builtin_expect(anyAsym == 0xF && colTi >= 0 &&
        _mm_movemask_ps(_mm_castsi128_ps(vCj)) == 0 &&
        (_mm_movemask_ps(_mm_cmpneq_ps(vCbm, vZeroF)) &
         _mm_movemask_ps(_mm_cmpneq_ps(vFm, vZeroF)) &
         _mm_movemask_ps(_mm_cmpneq_ps(vS0, vZeroF)) &
         _mm_movemask_ps(_mm_cmpneq_ps(vS1, vZeroF)) &
         _mm_movemask_ps(_mm_cmpneq_ps(vS2, vZeroF))) == 0xF, 1)) {
      maxK = 8;
      __m128 vl0 = vAf, vl1 = vCbm, vl2 = vS0, vl3 = vS1;
      _MM_TRANSPOSE4_PS(vl0, vl1, vl2, vl3);
      __m128 vh0 = vS2, vh1 = vFm, vh2 = vOneF, vh3 = vOneF;
      _MM_TRANSPOSE4_PS(vh0, vh1, vh2, vh3);
      const __m128i il0 = _mm_blend_epi32(vIdxLoBase, vBin, 1);
      const __m128i il1 = _mm_blend_epi32(vIdxLoBase, _mm_shuffle_epi32(vBin, _MM_SHUFFLE(1, 1, 1, 1)), 1);
      const __m128i il2 = _mm_blend_epi32(vIdxLoBase, _mm_shuffle_epi32(vBin, _MM_SHUFFLE(2, 2, 2, 2)), 1);
      const __m128i il3 = _mm_blend_epi32(vIdxLoBase, _mm_shuffle_epi32(vBin, _MM_SHUFFLE(3, 3, 3, 3)), 1);
      const __m128i ih0 = _mm_blend_epi32(vIdxHiBase, _mm_shuffle_epi32(vCj, _MM_SHUFFLE(0, 0, 0, 0)), 8);
      const __m128i ih1 = _mm_blend_epi32(vIdxHiBase, _mm_shuffle_epi32(vCj, _MM_SHUFFLE(1, 1, 1, 1)), 8);
      const __m128i ih2 = _mm_blend_epi32(vIdxHiBase, _mm_shuffle_epi32(vCj, _MM_SHUFFLE(2, 2, 2, 2)), 8);
      const __m128i ih3 = _mm_blend_epi32(vIdxHiBase, vCj, 8);
      const size_t dst0 = (size_t)(o + 0) * MAX_NZ;
      const size_t dst1 = (size_t)(o + 1) * MAX_NZ;
      const size_t dst2 = (size_t)(o + 2) * MAX_NZ;
      const size_t dst3 = (size_t)(o + 3) * MAX_NZ;
      storePair8Avx2<StreamStores>(idxOut + dst0, valOut + dst0, _mm256_set_m128i(ih0, il0), _mm256_set_m128(vh0, vl0));
      storePair8Avx2<StreamStores>(idxOut + dst1, valOut + dst1, _mm256_set_m128i(ih1, il1), _mm256_set_m128(vh1, vl1));
      storePair8Avx2<StreamStores>(idxOut + dst2, valOut + dst2, _mm256_set_m128i(ih2, il2), _mm256_set_m128(vh2, vl2));
      storePair8Avx2<StreamStores>(idxOut + dst3, valOut + dst3, _mm256_set_m128i(ih3, il3), _mm256_set_m128(vh3, vl3));
      continue;
    }
    _mm_store_si128(reinterpret_cast<__m128i*>(binA), vBin);
    _mm_store_ps(cbmA, vCbm);
    _mm_store_ps(fmA, vFm);
    _mm_store_ps(s0A, vS0);
    _mm_store_ps(s1A, vS1);
    _mm_store_ps(s2A, vS2);
    for (int k = 0; k < 4; ++k) {
      const size_t dst = (size_t)(o + k) * MAX_NZ;
      const float af = asymRow[j + k];
      if (af == 0.0f) {
        const int m = emitPair2HoistedAvx2<StreamStores, 1>(idxOut + dst, valOut + dst, colTi, colTj[j + k], vPair2IdxBase, vPair2Val);
        if (m > maxK) maxK = m;
        continue;
      }
      int* oI = StreamStores ? ti : (idxOut + dst);
      float* oV = StreamStores ? tv : (valOut + dst);
      int m = 0;
      oI[m] = binA[k]; oV[m] = af; ++m;
      if (cbmA[k] != 0.0f) { oI[m] = BINS; oV[m] = cbmA[k]; ++m; }
      if (s0A[k] != 0.0f) { oI[m] = BINS + 1; oV[m] = s0A[k]; ++m; }
      if (s1A[k] != 0.0f) { oI[m] = BINS + 2; oV[m] = s1A[k]; ++m; }
      if (s2A[k] != 0.0f) { oI[m] = BINS + 3; oV[m] = s2A[k]; ++m; }
      if (fmA[k] != 0.0f) { oI[m] = BINS + 4; oV[m] = fmA[k]; ++m; }
      if (colTi >= 0) { oI[m] = colTi; oV[m] = 1.0f; ++m; }
      const int cj = colTj[j + k];
      if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
      if constexpr (StreamStores) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(idxOut + dst), _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)));
        _mm256_stream_ps(valOut + dst, _mm256_load_ps(tv));
      }
      if (m > maxK) maxK = m;
    }
  }
  for (; j < j1; ++j) {
    const size_t dst = (size_t)(j - j0) * MAX_NZ;
    const float af = asymRow[j];
    if (af == 0.0f) {
      const int m = emitPair2HoistedAvx2<StreamStores, 1>(idxOut + dst, valOut + dst, colTi, colTj[j], vPair2IdxBase, vPair2Val);
      if (m > maxK) maxK = m;
      continue;
    }
    if (zgI && zeroGeom[j] && af == 1.0f) {
      const int m = emitPair3Avx2<StreamStores>(idxOut + dst, valOut + dst, 0, 1.0f, colTi, colTj[j]);
      if (m > maxK) maxK = m;
      continue;
    }
    int* oI = StreamStores ? ti : (idxOut + dst);
    float* oV = StreamStores ? tv : (valOut + dst);
    int m = 0;
    const double asym = (double)af;
    const double d0 = cbi0 - cbX[j], d1 = cbi1 - cbY[j], d2 = cbi2 - cbZ[j];
    const int bin = boltz2DistogramBin(((1e-10 + d0 * d0) + d1 * d1) + d2 * d2, edges);
    oI[m] = bin; oV[m] = af; ++m;
    const float cbm = (float)(cbmi * (double)cbMask[j] * asym);
    if (cbm != 0.0f) { oI[m] = BINS; oV[m] = cbm; ++m; }
    const double p0 = cai0 - trX[j], p1 = cai1 - trY[j], p2 = cai2 - trZ[j];
    const double vs[3] = {
        (r0[j] * p0 + r3[j] * p1) + r6[j] * p2,
        (r1[j] * p0 + r4[j] * p1) + r7[j] * p2,
        (r2[j] * p0 + r5[j] * p1) + r8[j] * p2};
    for (int a = 0; a < 3; ++a) {
      const double v = vs[a];
      const double sgn = v > 0 ? 1.0 : v < 0 ? -1.0 : v;
      const float sf = (float)(sgn * asym);
      if (sf != 0.0f) { oI[m] = BINS + 1 + a; oV[m] = sf; ++m; }
    }
    const float fm = (float)(fmi * (double)frameMask[j] * asym);
    if (fm != 0.0f) { oI[m] = BINS + 4; oV[m] = fm; ++m; }
    if (colTi >= 0) { oI[m] = colTi; oV[m] = 1.0f; ++m; }
    const int cj = colTj[j];
    if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
    for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
    if constexpr (StreamStores) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(idxOut + dst), _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)));
      _mm256_stream_ps(valOut + dst, _mm256_load_ps(tv));
    }
    if (m > maxK) maxK = m;
  }
  return maxK;
}

// Exact 0-ULP 4-wide AVX2 range kernel for both single-slot and multi-slot sparseRosettafold3 rows.
__attribute__((target("avx2")))
inline int sparseRf3MeanRangeAvx2(size_t lo, size_t hi, int tokens,
                                  const Rf3SlotView* sviews, size_t nSlots, bool allSameMask,
                                  const double bounds[63], double noiseLevel,
                                  int* ip, float* vp) noexcept {
  constexpr int MAX_NZ = 3;
  const __m256d vTiny = _mm256_set1_pd(1e-10);
  const __m256d vNoise = _mm256_set1_pd(noiseLevel);
  const __m128 vZeroF = _mm_setzero_ps();
  const __m128i vNeg1 = _mm_set1_epi32(-1);
  const __m128 vC64F = _mm_castsi128_ps(_mm_set1_epi32(64));
  const __m128 vC65F = _mm_castsi128_ps(_mm_set1_epi32(65));
  const Rf3SlotView& d0 = sviews[0];
  int tk = 1;
  for (size_t iu = lo; iu < hi; ++iu) {
    const int i = (int)iu;
    int* idxRow = ip + iu * (size_t)tokens * MAX_NZ;
    float* valRow = vp + iu * (size_t)tokens * MAX_NZ;
    const size_t rowOff = iu * (size_t)tokens;
    const float ci0 = d0.cm[i];
    if (nSlots == 1 && ci0 == 0.0f) {
      std::memset(idxRow, 0xff, (size_t)tokens * MAX_NZ * sizeof(int));
      std::memset(valRow, 0, (size_t)tokens * MAX_NZ * sizeof(float));
      continue;
    }
    const __m256d vCi0 = _mm256_set1_pd((double)ci0);
    const __m256d vXi0 = _mm256_set1_pd(d0.x[i]), vYi0 = _mm256_set1_pd(d0.y[i]), vZi0 = _mm256_set1_pd(d0.z[i]);
    const float* am0Row = d0.asym + rowOff;
    int j = 0;
    for (; j + 3 < tokens; j += 4) {
      const size_t dst = (size_t)j * MAX_NZ;
      if (allSameMask) {
        const __m128 vAm0 = _mm_loadu_ps(am0Row + j);
        if (_mm_movemask_ps(_mm_cmpneq_ps(vAm0, vZeroF)) == 0) {
          _mm_storeu_si128(reinterpret_cast<__m128i*>(idxRow + dst + 0), vNeg1);
          _mm_storeu_si128(reinterpret_cast<__m128i*>(idxRow + dst + 4), vNeg1);
          _mm_storeu_si128(reinterpret_cast<__m128i*>(idxRow + dst + 8), vNeg1);
          _mm_storeu_ps(valRow + dst + 0, vZeroF);
          _mm_storeu_ps(valRow + dst + 4, vZeroF);
          _mm_storeu_ps(valRow + dst + 8, vZeroF);
          continue;
        }
      }
      if (ci0 != 0.0f) {
        const __m128 vAm0 = _mm_loadu_ps(am0Row + j);
        const __m256d vHas0 = _mm256_mul_pd(_mm256_mul_pd(vCi0, _mm256_cvtps_pd(_mm_loadu_ps(d0.cm + j))),
                                            _mm256_cvtps_pd(vAm0));
        const __m128 vHf0 = _mm256_cvtpd_ps(vHas0);
        if (_mm_movemask_ps(_mm_cmpgt_ps(vHf0, vZeroF)) == 0xF) {
          const __m256d dx = _mm256_sub_pd(vXi0, _mm256_loadu_pd(d0.x + j));
          const __m256d dy = _mm256_sub_pd(vYi0, _mm256_loadu_pd(d0.y + j));
          const __m256d dz = _mm256_sub_pd(vZi0, _mm256_loadu_pd(d0.z + j));
          const __m256d vsq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vTiny, _mm256_mul_pd(dx, dx)),
                                                          _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
          const __m128i vBin = rf3DistogramBin4Avx2(vsq, bounds);
          const __m128 vNf0 = _mm256_cvtpd_ps(_mm256_mul_pd(vNoise, vHas0));
          if (_mm_movemask_ps(_mm_cmpneq_ps(vNf0, vZeroF)) == 0xF) {
            store4x3InterleavePs(_mm_castsi128_ps(vBin), vC64F, vC65F, reinterpret_cast<float*>(idxRow + dst));
            store4x3InterleavePs(vHf0, vHf0, vNf0, valRow + dst);
            tk = 3;
            continue;
          }
        }
      }
      for (int k = 0; k < 4; ++k) {
        const int jk = j + k;
        const size_t dk = (size_t)jk * MAX_NZ;
        int chosen = -1;
        double chosenHas = 0.0;
        for (size_t s = 0; s < nSlots; ++s) {
          const auto& d = sviews[s];
          const float ci = d.cm[i];
          if (ci == 0.0f) continue;
          const float am = d.asym[rowOff + (size_t)jk];
          if (am == 0.0f) continue;
          const double has = (double)ci * (double)d.cm[jk] * (double)am;
          if (has > 0.0) {
            const float hf = (float)has;
            if (hf > 0.0f) { chosen = (int)s; chosenHas = has; break; }
            if (s + 1 == nSlots) { chosen = (int)s; chosenHas = has; }
          }
        }
        if (chosen < 0) {
          idxRow[dk + 0] = -1; idxRow[dk + 1] = -1; idxRow[dk + 2] = -1;
          valRow[dk + 0] = 0.0f; valRow[dk + 1] = 0.0f; valRow[dk + 2] = 0.0f;
          continue;
        }
        const auto& d = sviews[(size_t)chosen];
        const double dx = d.x[i] - d.x[jk], dy = d.y[i] - d.y[jk], dz = d.z[i] - d.z[jk];
        const double squared = ((1e-10 + dx * dx) + dy * dy) + dz * dz;
        const int bin = rf3DistogramBin(squared, bounds);
        const float hf = (float)chosenHas, nf = (float)(noiseLevel * chosenHas);
        int m = 0;
        if (hf != 0.0f) { idxRow[dk + m] = bin; valRow[dk + m] = hf; ++m; idxRow[dk + m] = 64; valRow[dk + m] = hf; ++m; }
        if (nf != 0.0f) { idxRow[dk + m] = 65; valRow[dk + m] = nf; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { idxRow[dk + z] = -1; valRow[dk + z] = 0.0f; }
        if (m > tk) tk = m;
      }
    }
    for (; j < tokens; ++j) {
      const size_t dst = (size_t)j * MAX_NZ;
      int chosen = -1;
      double chosenHas = 0.0;
      for (size_t s = 0; s < nSlots; ++s) {
        const auto& d = sviews[s];
        const float ci = d.cm[i];
        if (ci == 0.0f) continue;
        const float am = d.asym[rowOff + (size_t)j];
        if (am == 0.0f) continue;
        const double has = (double)ci * (double)d.cm[j] * (double)am;
        if (has > 0.0) {
          const float hf = (float)has;
          if (hf > 0.0f) { chosen = (int)s; chosenHas = has; break; }
          if (s + 1 == nSlots) { chosen = (int)s; chosenHas = has; }
        }
      }
      if (chosen < 0) {
        idxRow[dst + 0] = -1; idxRow[dst + 1] = -1; idxRow[dst + 2] = -1;
        valRow[dst + 0] = 0.0f; valRow[dst + 1] = 0.0f; valRow[dst + 2] = 0.0f;
        continue;
      }
      const auto& d = sviews[(size_t)chosen];
      const double dx = d.x[i] - d.x[j], dy = d.y[i] - d.y[j], dz = d.z[i] - d.z[j];
      const double squared = ((1e-10 + dx * dx) + dy * dy) + dz * dz;
      const int bin = rf3DistogramBin(squared, bounds);
      const float hf = (float)chosenHas, nf = (float)(noiseLevel * chosenHas);
      int m = 0;
      if (hf != 0.0f) { idxRow[dst + m] = bin; valRow[dst + m] = hf; ++m; idxRow[dst + m] = 64; valRow[dst + m] = hf; ++m; }
      if (nf != 0.0f) { idxRow[dst + m] = 65; valRow[dst + m] = nf; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { idxRow[dst + z] = -1; valRow[dst + z] = 0.0f; }
      if (m > tk) tk = m;
    }
  }
  return tk;
}
#endif
#if LF_TEMPLATES_ARM_NEON
inline void transpose4x4Neon(float32x4_t& r0, float32x4_t& r1, float32x4_t& r2, float32x4_t& r3) noexcept {
  const float32x4_t t0 = vtrn1q_f32(r0, r1);
  const float32x4_t t1 = vtrn2q_f32(r0, r1);
  const float32x4_t t2 = vtrn1q_f32(r2, r3);
  const float32x4_t t3 = vtrn2q_f32(r2, r3);
  r0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  r1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
  r2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  r3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

inline void storePair8Neon(int* idxDst, float* valDst, int32x4_t il, int32x4_t ih,
                           float32x4_t vl, float32x4_t vh) noexcept {
  vst1q_s32(idxDst + 0, il);
  vst1q_s32(idxDst + 4, ih);
  vst1q_f32(valDst + 0, vl);
  vst1q_f32(valDst + 4, vh);
}

inline int emitPair2Neon(int* idxDst, float* valDst, int c0, int c1) noexcept {
  const int32x4_t vNeg1 = vdupq_n_s32(-1);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  if (c0 >= 0 && c1 >= 0) {
    const int32_t il[4] = {c0, c1, -1, -1};
    const float vl[4] = {1.0f, 1.0f, 0.0f, 0.0f};
    storePair8Neon(idxDst, valDst, vld1q_s32(il), vNeg1, vld1q_f32(vl), vZero);
    return 2;
  }
  int ti[4] = {-1, -1, -1, -1};
  float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int m = 0;
  if (c0 >= 0) { ti[m] = c0; tv[m] = 1.0f; ++m; }
  if (c1 >= 0) { ti[m] = c1; tv[m] = 1.0f; ++m; }
  storePair8Neon(idxDst, valDst, vld1q_s32(ti), vNeg1, vld1q_f32(tv), vZero);
  return m;
}

inline int emitPair3Neon(int* idxDst, float* valDst, int b0, float v0, int c0, int c1) noexcept {
  const int32x4_t vNeg1 = vdupq_n_s32(-1);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  if (c0 >= 0 && c1 >= 0) {
    const int32_t il[4] = {b0, c0, c1, -1};
    const float vl[4] = {v0, 1.0f, 1.0f, 0.0f};
    storePair8Neon(idxDst, valDst, vld1q_s32(il), vNeg1, vld1q_f32(vl), vZero);
    return 3;
  }
  int ti[4] = {b0, -1, -1, -1};
  float tv[4] = {v0, 0.0f, 0.0f, 0.0f};
  int m = 1;
  if (c0 >= 0) { ti[m] = c0; tv[m] = 1.0f; ++m; }
  if (c1 >= 0) { ti[m] = c1; tv[m] = 1.0f; ++m; }
  storePair8Neon(idxDst, valDst, vld1q_s32(ti), vNeg1, vld1q_f32(tv), vZero);
  return m;
}

inline int32x2_t af3DistogramBin2Neon(float64x2_t vd2, const double lower[39]) noexcept {
  const uint64x2_t mGt38 = vandq_u64(vcgtq_f64(vd2, vdupq_n_f64(lower[38])),
                                     vcltq_f64(vd2, vdupq_n_f64(1e8)));
  if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(mGt38)) != 0, 0)) return vdup_n_s32(38);
  const uint64x2_t mLe0 = vcleq_f64(vd2, vdupq_n_f64(lower[0]));
  const uint64x2_t mFast = vorrq_u64(mGt38, mLe0);
  if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(mFast)) != 0, 0)) {
    const int32_t r0 = vgetq_lane_u64(mGt38, 0) ? 38 : -1;
    const int32_t r1 = vgetq_lane_u64(mGt38, 1) ? 38 : -1;
    const int32_t out[2] = {r0, r1};
    return vld1_s32(out);
  }
  const float64x2_t vd = vsqrtq_f64(vd2);
  const int64x2_t vEst = vcvtq_s64_f64(vmulq_f64(vsubq_f64(vd, vdupq_n_f64(3.25)), vdupq_n_f64(0.8)));
  int b0 = (int)std::clamp<int64_t>(vgetq_lane_s64(vEst, 0), 0, 37);
  int b1 = (int)std::clamp<int64_t>(vgetq_lane_s64(vEst, 1), 0, 37);
  const double d2_0 = vgetq_lane_f64(vd2, 0), d2_1 = vgetq_lane_f64(vd2, 1);
  int r0 = vgetq_lane_u64(mLe0, 0) ? -1 : (vgetq_lane_u64(mGt38, 0) ? 38
      : ((d2_0 > lower[b0] && d2_0 < lower[b0 + 1]) ? b0 : af3DistogramBinWithSqrt(d2_0, vgetq_lane_f64(vd, 0), lower)));
  int r1 = vgetq_lane_u64(mLe0, 1) ? -1 : (vgetq_lane_u64(mGt38, 1) ? 38
      : ((d2_1 > lower[b1] && d2_1 < lower[b1 + 1]) ? b1 : af3DistogramBinWithSqrt(d2_1, vgetq_lane_f64(vd, 1), lower)));
  const int32_t out[2] = {r0, r1};
  return vld1_s32(out);
}

inline int32x2_t chaiDistogramClass2Neon(float64x2_t vsq, const float chaiEdges[38]) noexcept {
  const uint64x2_t mFar = vandq_u64(vcgtq_f64(vsq, vdupq_n_f64(2575.57)),
                                    vcltq_f64(vsq, vdupq_n_f64(std::numeric_limits<double>::infinity())));
  if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(mFar)) != 0, 0)) return vdup_n_s32(37);
  const float64x2_t vd = vsqrtq_f64(vsq);
  const float32x2_t vDist = vcvt_f32_f64(vd);
  const float d0 = vget_lane_f32(vDist, 0), d1 = vget_lane_f32(vDist, 1);
  auto resolve = [&](int k, float dist) noexcept -> int {
    const double sq = k == 0 ? vgetq_lane_f64(vsq, 0) : vgetq_lane_f64(vsq, 1);
    const double dd = k == 0 ? vgetq_lane_f64(vd, 0) : vgetq_lane_f64(vd, 1);
    if (dist <= chaiEdges[1]) return 0;
    if (dist > chaiEdges[37]) return 37;
    if (!(dist == dist)) return chaiDistogramClassWithSqrt(sq, dd, chaiEdges);
    int c = (int)((dist - 3.25f) * (37.0f / 47.5f));
    if (c < 1) c = 1; else if (c > 36) c = 36;
    if (dist > chaiEdges[c] && dist <= chaiEdges[c + 1]) return c;
    return chaiDistogramClassWithSqrt(sq, dd, chaiEdges);
  };
  const int32_t out[2] = {resolve(0, d0), resolve(1, d1)};
  return vld1_s32(out);
}

inline int32x2_t boltz2DistogramBin2Neon(float64x2_t vsq, const double edges[37]) noexcept {
  const uint64x2_t mFar = vcgtq_f64(vsq, vdupq_n_f64(2575.5626));
  if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(mFar)) != 0, 0)) return vdup_n_s32(37);
  const float64x2_t vd = vsqrtq_f64(vsq);
  const int64x2_t vEst = vaddq_s64(vcvtq_s64_f64(vmulq_f64(vsubq_f64(vd, vdupq_n_f64(3.25)),
                                                           vdupq_n_f64(36.0 / 47.5))),
                                   vdupq_n_s64(1));
  auto resolve = [&](int k) noexcept -> int {
    const double d = k == 0 ? vgetq_lane_f64(vd, 0) : vgetq_lane_f64(vd, 1);
    if (d <= edges[0]) return 0;
    if (d > edges[36]) return 37;
    if (!(d == d)) return 0;
    const int64_t est = k == 0 ? vgetq_lane_s64(vEst, 0) : vgetq_lane_s64(vEst, 1);
    const int b = (int)std::clamp<int64_t>(est, 1, 36);
    if (edges[b - 1] < d && d <= edges[b]) return b;
    return boltz2DistogramBinWithSqrt(k == 0 ? vgetq_lane_f64(vsq, 0) : vgetq_lane_f64(vsq, 1), d, edges);
  };
  const int32_t out[2] = {resolve(0), resolve(1)};
  return vld1_s32(out);
}

inline int32x2_t rf3DistogramBin2Neon(float64x2_t vsq, const double bounds[63]) noexcept {
  const uint64x2_t mFar = vcgtq_f64(vsq, vdupq_n_f64(400.01));
  if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(mFar)) != 0, 1)) return vdup_n_s32(63);
  const uint64x2_t mNear = vcltq_f64(vsq, vdupq_n_f64(0.99));
  if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(vorrq_u64(mFar, mNear))) != 0, 0)) {
    const int32_t out[2] = {vgetq_lane_u64(mFar, 0) ? 63 : 0, vgetq_lane_u64(mFar, 1) ? 63 : 0};
    return vld1_s32(out);
  }
  const float64x2_t vd = vsqrtq_f64(vsq);
  const int64x2_t vEst = vaddq_s64(vcvtq_s64_f64(vmulq_f64(vsubq_f64(vd, vdupq_n_f64(4.0)), vdupq_n_f64(2.0))),
                                   vdupq_n_s64(31));
  auto resolve = [&](int k) noexcept -> int {
    const double sq = k == 0 ? vgetq_lane_f64(vsq, 0) : vgetq_lane_f64(vsq, 1);
    const double d = k == 0 ? vgetq_lane_f64(vd, 0) : vgetq_lane_f64(vd, 1);
    if (d <= bounds[0]) return 0;
    if (d > bounds[62]) return 63;
    if (!(d == d)) return rf3DistogramBin(sq, bounds);
    const int64_t est = k == 0 ? vgetq_lane_s64(vEst, 0) : vgetq_lane_s64(vEst, 1);
    const int b = (int)std::clamp<int64_t>(est, 30, 62);
    if (bounds[b - 1] < d && d <= bounds[b]) return b;
    return rf3DistogramBin(sq, bounds);
  };
  const int32_t out[2] = {resolve(0), resolve(1)};
  return vld1_s32(out);
}

inline int32x4_t hf3DistogramBin4Neon(float32x4_t vd2, const float lowerHi[40]) noexcept {
  const uint32x4_t mGt38 = vandq_u32(vcgtq_f32(vd2, vdupq_n_f32(lowerHi[38])),
                                     vcltq_f32(vd2, vdupq_n_f32(1e8f)));
  if (__builtin_expect(vminvq_u32(mGt38) != 0, 0)) return vdupq_n_s32(38);
  const uint32x4_t mLe0 = vcleq_f32(vd2, vdupq_n_f32(lowerHi[0]));
  if (__builtin_expect(vminvq_u32(vorrq_u32(mGt38, mLe0)) != 0, 0)) {
    return vbslq_s32(mGt38, vdupq_n_s32(38), vdupq_n_s32(-1));
  }
  const float32x4_t vd = vsqrtq_f32(vd2);
  const int32x4_t vEst = vcvtq_s32_f32(vmulq_f32(vsubq_f32(vd, vdupq_n_f32(3.25f)), vdupq_n_f32(0.8f)));
  const int32x4_t vb = vminq_s32(vmaxq_s32(vEst, vdupq_n_s32(0)), vdupq_n_s32(38));
  alignas(16) float d2a[4];
  alignas(16) int32_t ba[4];
  vst1q_f32(d2a, vd2);
  vst1q_s32(ba, vb);
  for (int k = 0; k < 4; ++k) {
    const float d2 = d2a[k];
    if (d2 <= lowerHi[0]) { ba[k] = -1; continue; }
    if (d2 > lowerHi[38] && d2 < 1e8f) { ba[k] = 38; continue; }
    const int b = ba[k];
    if (d2 > lowerHi[b] && d2 < lowerHi[b + 1]) continue;
    int res = -1;
    if (d2 > lowerHi[0] && d2 < 1e8f) {
      int loB = 0, hiB = 38;
      while (loB < hiB) {
        const int mid = (loB + hiB + 1) >> 1;
        if (lowerHi[mid] < d2) loB = mid;
        else hiB = mid - 1;
      }
      if (d2 > lowerHi[loB] && d2 < lowerHi[loB + 1]) res = loB;
    }
    ba[k] = res;
  }
  return vld1q_s32(ba);
}

// Exact IEEE-754 double ARM64 NEON tile kernel for templateGeometry (no FMA; bit-identical with -ffp-contract=off).
inline void templateGeometryTileNeon(int i, int j0, int j1, bool chai, bool addFrameEpsilon,
                                     const SoaFrames& f, const float* mcRow,
                                     const double lower[39], const float chaiEdges[38],
                                     const uint8_t* aligned,
                                     float* pbmOut, float* bbmOut, float* uvOut, int* binOut) noexcept {
  const float bmiF = f.betaMask[i], fmiF = f.frameMask[i];
  const double bmi = (double)bmiF, fmi = (double)fmiF;
  const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
  const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
  const double* r = f.rot.data() + (size_t)i * 9;
  const bool rZero = f.rotZero[i] != 0;
  const float32x4_t vBmiF = vdupq_n_f32(bmiF), vFmiF = vdupq_n_f32(fmiF);
  const float32x4_t vZeroF = vdupq_n_f32(0.0f), vOneF = vdupq_n_f32(1.0f);
  const float64x2_t vBxi = vdupq_n_f64(bxi), vByi = vdupq_n_f64(byi), vBzi = vdupq_n_f64(bzi);
  const float64x2_t vTxi = vdupq_n_f64(txi), vTyi = vdupq_n_f64(tyi), vTzi = vdupq_n_f64(tzi);
  const float64x2_t vr0 = vdupq_n_f64(r[0]), vr3 = vdupq_n_f64(r[3]), vr6 = vdupq_n_f64(r[6]);
  const float64x2_t vr1 = vdupq_n_f64(r[1]), vr4 = vdupq_n_f64(r[4]), vr7 = vdupq_n_f64(r[7]);
  const float64x2_t vr2 = vdupq_n_f64(r[2]), vr5 = vdupq_n_f64(r[5]), vr8 = vdupq_n_f64(r[8]);
  const float64x2_t vEps = vdupq_n_f64(1e-6);
  const uint64x2_t vSignMask = vdupq_n_u64(0x8000000000000000ULL);
  const float64x2_t vTiny = vdupq_n_f64(1e-10);
  const int32x4_t vNeg1 = vdupq_n_s32(-1);
  const double* bx = f.bx.data(); const double* by = f.by.data(); const double* bz = f.bz.data();
  const double* tx = f.tx.data(); const double* ty = f.ty.data(); const double* tz = f.tz.data();
  const float* betaMask = f.betaMask.data();
  const float* frameMask = f.frameMask.data();
  const bool alI = chai && aligned[i] != 0;
  int j = j0;
  for (; j + 3 < j1; j += 4) {
    const int o = j - j0;
    const float32x4_t vMcF = vld1q_f32(mcRow + j);
    const float32x4_t vPbmF = vmulq_f32(vmulq_f32(vBmiF, vld1q_f32(betaMask + j)), vMcF);
    const float32x4_t vBbmF = vmulq_f32(vmulq_f32(vFmiF, vld1q_f32(frameMask + j)), vMcF);
    vst1q_f32(pbmOut + o, vPbmF);
    vst1q_f32(bbmOut + o, vBbmF);

    const uint32x4_t mBbmNz = vmvnq_u32(vceqq_f32(vBbmF, vZeroF));
    const uint32x4_t mBbmNeg = vcltzq_s32(vreinterpretq_s32_f32(vBbmF));
    const bool allPosZeroBbm = vmaxvq_u32(vorrq_u32(mBbmNz, mBbmNeg)) == 0;

    const float64x2_t dx0 = vsubq_f64(vld1q_f64(tx + j), vTxi);
    const float64x2_t dy0 = vsubq_f64(vld1q_f64(ty + j), vTyi);
    const float64x2_t dz0 = vsubq_f64(vld1q_f64(tz + j), vTzi);
    const float64x2_t dx1 = vsubq_f64(vld1q_f64(tx + j + 2), vTxi);
    const float64x2_t dy1 = vsubq_f64(vld1q_f64(ty + j + 2), vTyi);
    const float64x2_t dz1 = vsubq_f64(vld1q_f64(tz + j + 2), vTzi);
    float32x4_t fx, fy, fz;
    if (allPosZeroBbm) {
      if (rZero) {
        const float64x2_t s0 = vreinterpretq_f64_u64(vandq_u64(vandq_u64(vandq_u64(vreinterpretq_u64_f64(dx0), vreinterpretq_u64_f64(dy0)), vreinterpretq_u64_f64(dz0)), vSignMask));
        const float64x2_t s1 = vreinterpretq_f64_u64(vandq_u64(vandq_u64(vandq_u64(vreinterpretq_u64_f64(dx1), vreinterpretq_u64_f64(dy1)), vreinterpretq_u64_f64(dz1)), vSignMask));
        fx = fy = fz = vcvt_high_f32_f64(vcvt_f32_f64(s0), s1);
      } else {
        const float64x2_t x0 = vaddq_f64(vaddq_f64(vmulq_f64(vr0, dx0), vmulq_f64(vr3, dy0)), vmulq_f64(vr6, dz0));
        const float64x2_t y0 = vaddq_f64(vaddq_f64(vmulq_f64(vr1, dx0), vmulq_f64(vr4, dy0)), vmulq_f64(vr7, dz0));
        const float64x2_t z0 = vaddq_f64(vaddq_f64(vmulq_f64(vr2, dx0), vmulq_f64(vr5, dy0)), vmulq_f64(vr8, dz0));
        const float64x2_t x1 = vaddq_f64(vaddq_f64(vmulq_f64(vr0, dx1), vmulq_f64(vr3, dy1)), vmulq_f64(vr6, dz1));
        const float64x2_t y1 = vaddq_f64(vaddq_f64(vmulq_f64(vr1, dx1), vmulq_f64(vr4, dy1)), vmulq_f64(vr7, dz1));
        const float64x2_t z1 = vaddq_f64(vaddq_f64(vmulq_f64(vr2, dx1), vmulq_f64(vr5, dy1)), vmulq_f64(vr8, dz1));
        fx = vcvt_high_f32_f64(vcvt_f32_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(x0), vSignMask))),
                               vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(x1), vSignMask)));
        fy = vcvt_high_f32_f64(vcvt_f32_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(y0), vSignMask))),
                               vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(y1), vSignMask)));
        fz = vcvt_high_f32_f64(vcvt_f32_f64(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(z0), vSignMask))),
                               vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(z1), vSignMask)));
      }
    } else {
      const float64x2_t x0 = vaddq_f64(vaddq_f64(vmulq_f64(vr0, dx0), vmulq_f64(vr3, dy0)), vmulq_f64(vr6, dz0));
      const float64x2_t y0 = vaddq_f64(vaddq_f64(vmulq_f64(vr1, dx0), vmulq_f64(vr4, dy0)), vmulq_f64(vr7, dz0));
      const float64x2_t z0 = vaddq_f64(vaddq_f64(vmulq_f64(vr2, dx0), vmulq_f64(vr5, dy0)), vmulq_f64(vr8, dz0));
      const float64x2_t x1 = vaddq_f64(vaddq_f64(vmulq_f64(vr0, dx1), vmulq_f64(vr3, dy1)), vmulq_f64(vr6, dz1));
      const float64x2_t y1 = vaddq_f64(vaddq_f64(vmulq_f64(vr1, dx1), vmulq_f64(vr4, dy1)), vmulq_f64(vr7, dz1));
      const float64x2_t z1 = vaddq_f64(vaddq_f64(vmulq_f64(vr2, dx1), vmulq_f64(vr5, dy1)), vmulq_f64(vr8, dz1));
      const float64x2_t len0 = vsqrtq_f64(vaddq_f64(vaddq_f64(vmulq_f64(x0, x0), vmulq_f64(y0, y0)), vmulq_f64(z0, z0)));
      const float64x2_t len1 = vsqrtq_f64(vaddq_f64(vaddq_f64(vmulq_f64(x1, x1), vmulq_f64(y1, y1)), vmulq_f64(z1, z1)));
      const float64x2_t norm0 = addFrameEpsilon ? vaddq_f64(len0, vEps) : vmaxq_f64(len0, vEps);
      const float64x2_t norm1 = addFrameEpsilon ? vaddq_f64(len1, vEps) : vmaxq_f64(len1, vEps);
      if (vminvq_u32(vceqq_f32(vBbmF, vOneF)) != 0) {
        fx = vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(x0, norm0)), vdivq_f64(x1, norm1));
        fy = vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(y0, norm0)), vdivq_f64(y1, norm1));
        fz = vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(z0, norm0)), vdivq_f64(z1, norm1));
      } else {
        const float64x2_t bbm0 = vcvt_f64_f32(vget_low_f32(vBbmF));
        const float64x2_t bbm1 = vcvt_high_f64_f32(vBbmF);
        fx = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vdivq_f64(x0, norm0), bbm0)), vmulq_f64(vdivq_f64(x1, norm1), bbm1));
        fy = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vdivq_f64(y0, norm0), bbm0)), vmulq_f64(vdivq_f64(y1, norm1), bbm1));
        fz = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vdivq_f64(z0, norm0), bbm0)), vmulq_f64(vdivq_f64(z1, norm1), bbm1));
      }
    }
    const float32x4x3_t uv3 = {{fx, fy, fz}};
    vst3q_f32(uvOut + (size_t)o * 3, uv3);

    if (!chai) {
      const uint32x4_t mPbmNz = vmvnq_u32(vceqq_f32(vPbmF, vZeroF));
      if (vmaxvq_u32(mPbmNz) == 0) {
        vst1q_s32(binOut + o, vNeg1);
      } else {
        const float64x2_t bdx0 = vsubq_f64(vBxi, vld1q_f64(bx + j));
        const float64x2_t bdy0 = vsubq_f64(vByi, vld1q_f64(by + j));
        const float64x2_t bdz0 = vsubq_f64(vBzi, vld1q_f64(bz + j));
        const float64x2_t bdx1 = vsubq_f64(vBxi, vld1q_f64(bx + j + 2));
        const float64x2_t bdy1 = vsubq_f64(vByi, vld1q_f64(by + j + 2));
        const float64x2_t bdz1 = vsubq_f64(vBzi, vld1q_f64(bz + j + 2));
        const float64x2_t d2_0 = vaddq_f64(vaddq_f64(vmulq_f64(bdx0, bdx0), vmulq_f64(bdy0, bdy0)), vmulq_f64(bdz0, bdz0));
        const float64x2_t d2_1 = vaddq_f64(vaddq_f64(vmulq_f64(bdx1, bdx1), vmulq_f64(bdy1, bdy1)), vmulq_f64(bdz1, bdz1));
        int32x4_t vBin = vcombine_s32(af3DistogramBin2Neon(d2_0, lower), af3DistogramBin2Neon(d2_1, lower));
        if (vminvq_u32(mPbmNz) == 0) vBin = vbslq_s32(mPbmNz, vBin, vNeg1);
        vst1q_s32(binOut + o, vBin);
      }
    } else {
      const uint32x4_t mPosPbm = vcgtq_f32(vPbmF, vZeroF);
      if (vminvq_u32(mPosPbm) != 0) {
        const float64x2_t bdx0 = vsubq_f64(vBxi, vld1q_f64(bx + j));
        const float64x2_t bdy0 = vsubq_f64(vByi, vld1q_f64(by + j));
        const float64x2_t bdz0 = vsubq_f64(vBzi, vld1q_f64(bz + j));
        const float64x2_t bdx1 = vsubq_f64(vBxi, vld1q_f64(bx + j + 2));
        const float64x2_t bdy1 = vsubq_f64(vByi, vld1q_f64(by + j + 2));
        const float64x2_t bdz1 = vsubq_f64(vBzi, vld1q_f64(bz + j + 2));
        const float64x2_t sq0 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(bdx0, bdx0)), vmulq_f64(bdy0, bdy0)), vmulq_f64(bdz0, bdz0));
        const float64x2_t sq1 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(bdx1, bdx1)), vmulq_f64(bdy1, bdy1)), vmulq_f64(bdz1, bdz1));
        vst1q_s32(binOut + o, vcombine_s32(chaiDistogramClass2Neon(sq0, chaiEdges), chaiDistogramClass2Neon(sq1, chaiEdges)));
      } else {
        alignas(16) int32_t ba[4] = {};
        alignas(16) uint32_t posA[4];
        vst1q_u32(posA, mPosPbm);
        if (vmaxvq_u32(mPosPbm) != 0) {
          const float64x2_t bdx0 = vsubq_f64(vBxi, vld1q_f64(bx + j));
          const float64x2_t bdy0 = vsubq_f64(vByi, vld1q_f64(by + j));
          const float64x2_t bdz0 = vsubq_f64(vBzi, vld1q_f64(bz + j));
          const float64x2_t bdx1 = vsubq_f64(vBxi, vld1q_f64(bx + j + 2));
          const float64x2_t bdy1 = vsubq_f64(vByi, vld1q_f64(by + j + 2));
          const float64x2_t bdz1 = vsubq_f64(vBzi, vld1q_f64(bz + j + 2));
          const float64x2_t sq0 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(bdx0, bdx0)), vmulq_f64(bdy0, bdy0)), vmulq_f64(bdz0, bdz0));
          const float64x2_t sq1 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(bdx1, bdx1)), vmulq_f64(bdy1, bdy1)), vmulq_f64(bdz1, bdz1));
          vst1q_s32(ba, vcombine_s32(chaiDistogramClass2Neon(sq0, chaiEdges), chaiDistogramClass2Neon(sq1, chaiEdges)));
        }
        for (int k = 0; k < 4; ++k) {
          binOut[o + k] = posA[k] ? ba[k] : (!mcRow[j + k] ? 38 : (alI && aligned[j + k] ? 37 : 0));
        }
      }
    }
  }
  for (; j < j1; ++j) {
    const int o = j - j0;
    const double chain = mcRow[j];
    const float pbm = (float)(bmi * (double)betaMask[j] * chain);
    const float backbone = (float)(fmi * (double)frameMask[j] * chain);
    pbmOut[o] = pbm;
    bbmOut[o] = backbone;
    const double dx = tx[j] - txi, dy = ty[j] - tyi, dz = tz[j] - tzi;
    const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
    const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
    const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
    if (backbone == 0.0f && !std::signbit(backbone)) {
      uvOut[(size_t)o * 3 + 0] = std::signbit(x) ? -0.0f : 0.0f;
      uvOut[(size_t)o * 3 + 1] = std::signbit(y) ? -0.0f : 0.0f;
      uvOut[(size_t)o * 3 + 2] = std::signbit(z) ? -0.0f : 0.0f;
    } else {
      const double length = std::sqrt((x * x + y * y) + z * z);
      const double norm = addFrameEpsilon ? length + 1e-6 : std::max(length, 1e-6);
      uvOut[(size_t)o * 3 + 0] = (float)((x / norm) * (double)backbone);
      uvOut[(size_t)o * 3 + 1] = (float)((y / norm) * (double)backbone);
      uvOut[(size_t)o * 3 + 2] = (float)((z / norm) * (double)backbone);
    }
    if (!chai) {
      if (pbm != 0.0f) {
        const double bdx = bxi - bx[j], bdy = byi - by[j], bdz = bzi - bz[j];
        binOut[o] = af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
      } else {
        binOut[o] = -1;
      }
    } else {
      if (pbm > 0.0f) {
        const double bdx = bxi - bx[j], bdy = byi - by[j], bdz = bzi - bz[j];
        binOut[o] = chaiDistogramClass(((1e-10 + bdx * bdx) + bdy * bdy) + bdz * bdz, chaiEdges);
      } else {
        binOut[o] = !mcRow[j] ? 38 : (alI && aligned[j] ? 37 : 0);
      }
    }
  }
}

// Exact IEEE-754 double ARM64 NEON tile kernel for fused zero-intermediate sparseProtenixRows.
inline int sparseProtenixTileNeon(int i, int j0, int j1, const SoaFrames& f, const float* mcRow,
                                  const double lower[39], const int* colI, int colJi,
                                  int distogramBins, int vectorAt,
                                  int* idxOut, float* valOut) noexcept {
  constexpr int MAX_NZ = 8;
  const float bmiF = f.betaMask[i], fmiF = f.frameMask[i];
  const double bmi = (double)bmiF, fmi = (double)fmiF;
  if (bmi == 0.0 && fmi == 0.0) {
    bool allFinite = true;
    int jj = j0;
    const uint32x4_t vExp = vdupq_n_u32(0x7f800000u);
    for (; jj + 3 < j1; jj += 4) {
      const uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(mcRow + jj));
      if (vmaxvq_u32(vceqq_u32(vandq_u32(v, vExp), vExp)) != 0) { allFinite = false; break; }
    }
    if (allFinite) {
      for (; jj < j1; ++jj) if (!std::isfinite(mcRow[jj])) { allFinite = false; break; }
    }
    if (allFinite) {
      int maxK = 1;
      for (int j = j0; j < j1; ++j) {
        const size_t dst = (size_t)(j - j0) * MAX_NZ;
        const int m = emitPair2Neon(idxOut + dst, valOut + dst, colI[j], colJi);
        if (m > maxK) maxK = m;
      }
      return maxK;
    }
  }
  const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
  const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
  const double* r = f.rot.data() + (size_t)i * 9;
  const float32x4_t vBmiF = vdupq_n_f32(bmiF), vFmiF = vdupq_n_f32(fmiF);
  const float32x4_t vOneF = vdupq_n_f32(1.0f), vZeroF = vdupq_n_f32(0.0f);
  const int32x4_t vDistBins = vdupq_n_s32(distogramBins);
  const int32x4_t vColJi = vdupq_n_s32(colJi);
  const int32_t idxHiArr[4] = {vectorAt + 0, vectorAt + 1, vectorAt + 2, vectorAt + 3};
  const int32x4_t vIdxHi = vld1q_s32(idxHiArr);
  const float64x2_t vBxi = vdupq_n_f64(bxi), vByi = vdupq_n_f64(byi), vBzi = vdupq_n_f64(bzi);
  const float64x2_t vTxi = vdupq_n_f64(txi), vTyi = vdupq_n_f64(tyi), vTzi = vdupq_n_f64(tzi);
  const float64x2_t vr0 = vdupq_n_f64(r[0]), vr3 = vdupq_n_f64(r[3]), vr6 = vdupq_n_f64(r[6]);
  const float64x2_t vr1 = vdupq_n_f64(r[1]), vr4 = vdupq_n_f64(r[4]), vr7 = vdupq_n_f64(r[7]);
  const float64x2_t vr2 = vdupq_n_f64(r[2]), vr5 = vdupq_n_f64(r[5]), vr8 = vdupq_n_f64(r[8]);
  const float64x2_t vEps = vdupq_n_f64(1e-6);
  const double* bx = f.bx.data(); const double* by = f.by.data(); const double* bz = f.bz.data();
  const double* tx = f.tx.data(); const double* ty = f.ty.data(); const double* tz = f.tz.data();
  const float* betaMask = f.betaMask.data();
  const float* frameMask = f.frameMask.data();
  int maxK = 1;
  int j = j0;
  alignas(16) float pbmA[4], bbmA[4], uxA[4], uyA[4], uzA[4];
  alignas(16) int32_t binA[4];
  alignas(16) uint32_t pbmNzA[4], bbmNzA[4];
  for (; j + 3 < j1; j += 4) {
    const int o = j - j0;
    const float32x4_t vMcF = vld1q_f32(mcRow + j);
    if (vmaxvq_u32(vmvnq_u32(vceqq_f32(vMcF, vZeroF))) == 0) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(o + k) * MAX_NZ;
        const int m = emitPair2Neon(idxOut + dst, valOut + dst, colI[j + k], colJi);
        if (m > maxK) maxK = m;
      }
      continue;
    }
    const float32x4_t vPbmF = vmulq_f32(vmulq_f32(vBmiF, vld1q_f32(betaMask + j)), vMcF);
    const float32x4_t vBbmF = vmulq_f32(vmulq_f32(vFmiF, vld1q_f32(frameMask + j)), vMcF);
    const uint32x4_t mPbmNz = vmvnq_u32(vceqq_f32(vPbmF, vZeroF));
    const uint32x4_t mBbmNz = vmvnq_u32(vceqq_f32(vBbmF, vZeroF));
    const bool anyPbm = vmaxvq_u32(mPbmNz) != 0;
    const bool anyBbm = vmaxvq_u32(mBbmNz) != 0;
    if (!anyPbm && !anyBbm) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(o + k) * MAX_NZ;
        const int m = emitPair2Neon(idxOut + dst, valOut + dst, colI[j + k], colJi);
        if (m > maxK) maxK = m;
      }
      continue;
    }
    int32x4_t vBin = vdupq_n_s32(-1);
    if (anyPbm) {
      const float64x2_t bdx0 = vsubq_f64(vBxi, vld1q_f64(bx + j));
      const float64x2_t bdy0 = vsubq_f64(vByi, vld1q_f64(by + j));
      const float64x2_t bdz0 = vsubq_f64(vBzi, vld1q_f64(bz + j));
      const float64x2_t bdx1 = vsubq_f64(vBxi, vld1q_f64(bx + j + 2));
      const float64x2_t bdy1 = vsubq_f64(vByi, vld1q_f64(by + j + 2));
      const float64x2_t bdz1 = vsubq_f64(vBzi, vld1q_f64(bz + j + 2));
      const float64x2_t d2_0 = vaddq_f64(vaddq_f64(vmulq_f64(bdx0, bdx0), vmulq_f64(bdy0, bdy0)), vmulq_f64(bdz0, bdz0));
      const float64x2_t d2_1 = vaddq_f64(vaddq_f64(vmulq_f64(bdx1, bdx1), vmulq_f64(bdy1, bdy1)), vmulq_f64(bdz1, bdz1));
      vBin = vcombine_s32(af3DistogramBin2Neon(d2_0, lower), af3DistogramBin2Neon(d2_1, lower));
    }
    float32x4_t vUx = vZeroF, vUy = vZeroF, vUz = vZeroF;
    if (anyBbm) {
      const float64x2_t dx0 = vsubq_f64(vld1q_f64(tx + j), vTxi);
      const float64x2_t dy0 = vsubq_f64(vld1q_f64(ty + j), vTyi);
      const float64x2_t dz0 = vsubq_f64(vld1q_f64(tz + j), vTzi);
      const float64x2_t dx1 = vsubq_f64(vld1q_f64(tx + j + 2), vTxi);
      const float64x2_t dy1 = vsubq_f64(vld1q_f64(ty + j + 2), vTyi);
      const float64x2_t dz1 = vsubq_f64(vld1q_f64(tz + j + 2), vTzi);
      const float64x2_t x0 = vaddq_f64(vaddq_f64(vmulq_f64(vr0, dx0), vmulq_f64(vr3, dy0)), vmulq_f64(vr6, dz0));
      const float64x2_t y0 = vaddq_f64(vaddq_f64(vmulq_f64(vr1, dx0), vmulq_f64(vr4, dy0)), vmulq_f64(vr7, dz0));
      const float64x2_t z0 = vaddq_f64(vaddq_f64(vmulq_f64(vr2, dx0), vmulq_f64(vr5, dy0)), vmulq_f64(vr8, dz0));
      const float64x2_t x1 = vaddq_f64(vaddq_f64(vmulq_f64(vr0, dx1), vmulq_f64(vr3, dy1)), vmulq_f64(vr6, dz1));
      const float64x2_t y1 = vaddq_f64(vaddq_f64(vmulq_f64(vr1, dx1), vmulq_f64(vr4, dy1)), vmulq_f64(vr7, dz1));
      const float64x2_t z1 = vaddq_f64(vaddq_f64(vmulq_f64(vr2, dx1), vmulq_f64(vr5, dy1)), vmulq_f64(vr8, dz1));
      const float64x2_t norm0 = vaddq_f64(vsqrtq_f64(vaddq_f64(vaddq_f64(vmulq_f64(x0, x0), vmulq_f64(y0, y0)), vmulq_f64(z0, z0))), vEps);
      const float64x2_t norm1 = vaddq_f64(vsqrtq_f64(vaddq_f64(vaddq_f64(vmulq_f64(x1, x1), vmulq_f64(y1, y1)), vmulq_f64(z1, z1))), vEps);
      if (vminvq_u32(vceqq_f32(vBbmF, vOneF)) != 0) {
        vUx = vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(x0, norm0)), vdivq_f64(x1, norm1));
        vUy = vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(y0, norm0)), vdivq_f64(y1, norm1));
        vUz = vcvt_high_f32_f64(vcvt_f32_f64(vdivq_f64(z0, norm0)), vdivq_f64(z1, norm1));
      } else {
        const float64x2_t bbm0 = vcvt_f64_f32(vget_low_f32(vBbmF));
        const float64x2_t bbm1 = vcvt_high_f64_f32(vBbmF);
        vUx = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vdivq_f64(x0, norm0), bbm0)), vmulq_f64(vdivq_f64(x1, norm1), bbm1));
        vUy = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vdivq_f64(y0, norm0), bbm0)), vmulq_f64(vdivq_f64(y1, norm1), bbm1));
        vUz = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vdivq_f64(z0, norm0), bbm0)), vmulq_f64(vdivq_f64(z1, norm1), bbm1));
      }
    }
    const int32x4_t vCi = vld1q_s32(colI + j);
    const uint32x4_t mAllActive = vandq_u32(
        vandq_u32(mPbmNz, mBbmNz),
        vandq_u32(
            vandq_u32(vmvnq_u32(vceqq_f32(vUx, vZeroF)), vmvnq_u32(vceqq_f32(vUy, vZeroF))),
            vandq_u32(vmvnq_u32(vceqq_f32(vUz, vZeroF)), vcgeq_s32(vorrq_s32(vBin, vCi), vdupq_n_s32(0)))));
    if (__builtin_expect(colJi >= 0 && vminvq_u32(mAllActive) != 0, 1)) {
      maxK = 8;
      const int32x4_t b39_01 = vzip1q_s32(vBin, vDistBins);
      const int32x4_t b39_23 = vzip2q_s32(vBin, vDistBins);
      const int32x4_t cj_01 = vzip1q_s32(vCi, vColJi);
      const int32x4_t cj_23 = vzip2q_s32(vCi, vColJi);
      const int32x4_t il0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(b39_01), vreinterpretq_s64_s32(cj_01)));
      const int32x4_t il1 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(b39_01), vreinterpretq_s64_s32(cj_01)));
      const int32x4_t il2 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(b39_23), vreinterpretq_s64_s32(cj_23)));
      const int32x4_t il3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(b39_23), vreinterpretq_s64_s32(cj_23)));
      float32x4_t h0 = vUx, h1 = vUy, h2 = vUz, h3 = vBbmF;
      transpose4x4Neon(h0, h1, h2, h3);
      float32x4_t lo0, lo1, lo2, lo3;
      if (vminvq_u32(vceqq_f32(vPbmF, vOneF)) != 0) {
        lo0 = lo1 = lo2 = lo3 = vOneF;
      } else {
        const float32x4_t p01 = vzip1q_f32(vOneF, vPbmF);
        const float32x4_t p23 = vzip2q_f32(vOneF, vPbmF);
        lo0 = vcombine_f32(vget_low_f32(p01), vget_low_f32(vOneF));
        lo1 = vcombine_f32(vget_high_f32(p01), vget_low_f32(vOneF));
        lo2 = vcombine_f32(vget_low_f32(p23), vget_low_f32(vOneF));
        lo3 = vcombine_f32(vget_high_f32(p23), vget_low_f32(vOneF));
      }
      storePair8Neon(idxOut + (size_t)(o + 0) * MAX_NZ, valOut + (size_t)(o + 0) * MAX_NZ, il0, vIdxHi, lo0, h0);
      storePair8Neon(idxOut + (size_t)(o + 1) * MAX_NZ, valOut + (size_t)(o + 1) * MAX_NZ, il1, vIdxHi, lo1, h1);
      storePair8Neon(idxOut + (size_t)(o + 2) * MAX_NZ, valOut + (size_t)(o + 2) * MAX_NZ, il2, vIdxHi, lo2, h2);
      storePair8Neon(idxOut + (size_t)(o + 3) * MAX_NZ, valOut + (size_t)(o + 3) * MAX_NZ, il3, vIdxHi, lo3, h3);
      continue;
    }
    vst1q_f32(pbmA, vPbmF);
    vst1q_f32(bbmA, vBbmF);
    vst1q_s32(binA, vBin);
    vst1q_f32(uxA, vUx);
    vst1q_f32(uyA, vUy);
    vst1q_f32(uzA, vUz);
    vst1q_u32(pbmNzA, mPbmNz);
    vst1q_u32(bbmNzA, mBbmNz);
    for (int k = 0; k < 4; ++k) {
      const size_t dst = (size_t)(o + k) * MAX_NZ;
      int* oI = idxOut + dst;
      float* oV = valOut + dst;
      int m = 0;
      if (pbmNzA[k]) {
        if (binA[k] >= 0) { oI[m] = binA[k]; oV[m] = 1.0f; ++m; }
        oI[m] = distogramBins; oV[m] = pbmA[k]; ++m;
      }
      const int ci = colI[j + k];
      if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
      if (colJi >= 0) { oI[m] = colJi; oV[m] = 1.0f; ++m; }
      if (bbmNzA[k]) {
        if (uxA[k] != 0.0f) { oI[m] = vectorAt + 0; oV[m] = uxA[k]; ++m; }
        if (uyA[k] != 0.0f) { oI[m] = vectorAt + 1; oV[m] = uyA[k]; ++m; }
        if (uzA[k] != 0.0f) { oI[m] = vectorAt + 2; oV[m] = uzA[k]; ++m; }
        oI[m] = vectorAt + 3; oV[m] = bbmA[k]; ++m;
      }
      for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
      if (m > maxK) maxK = m;
    }
  }
  for (; j < j1; ++j) {
    const size_t dst = (size_t)(j - j0) * MAX_NZ;
    const float ch = mcRow[j];
    if (ch == 0.0f) {
      const int m = emitPair2Neon(idxOut + dst, valOut + dst, colI[j], colJi);
      if (m > maxK) maxK = m;
      continue;
    }
    int* oI = idxOut + dst;
    float* oV = valOut + dst;
    int m = 0;
    const int ci = colI[j];
    const double chain = (double)ch;
    const float pbm = (float)(bmi * (double)betaMask[j] * chain);
    if (pbm != 0.0f) {
      const double bdx = bxi - bx[j], bdy = byi - by[j], bdz = bzi - bz[j];
      const int b = af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
      if (b >= 0) { oI[m] = b; oV[m] = 1.0f; ++m; }
      oI[m] = distogramBins; oV[m] = pbm; ++m;
    }
    if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
    if (colJi >= 0) { oI[m] = colJi; oV[m] = 1.0f; ++m; }
    const float bbm = (float)(fmi * (double)frameMask[j] * chain);
    if (bbm != 0.0f) {
      const double dx = tx[j] - txi, dy = ty[j] - tyi, dz = tz[j] - tzi;
      const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
      const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
      const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
      const double norm = std::sqrt((x * x + y * y) + z * z) + 1e-6;
      const float ux0 = (float)((x / norm) * (double)bbm);
      const float uy0 = (float)((y / norm) * (double)bbm);
      const float uz0 = (float)((z / norm) * (double)bbm);
      if (ux0 != 0.0f) { oI[m] = vectorAt + 0; oV[m] = ux0; ++m; }
      if (uy0 != 0.0f) { oI[m] = vectorAt + 1; oV[m] = uy0; ++m; }
      if (uz0 != 0.0f) { oI[m] = vectorAt + 2; oV[m] = uz0; ++m; }
      oI[m] = vectorAt + 3; oV[m] = bbm; ++m;
    }
    for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
    if (m > maxK) maxK = m;
  }
  return maxK;
}

__attribute__((noinline))
inline void boltz2SignFallback4Neon(int j, double cai0, double cai1, double cai2, float32x4_t vAf,
                                    const double* trX, const double* trY, const double* trZ,
                                    const double* r0, const double* r1, const double* r2,
                                    const double* r3, const double* r4, const double* r5,
                                    const double* r6, const double* r7, const double* r8,
                                    float32x4_t& vS0, float32x4_t& vS1, float32x4_t& vS2) noexcept {
  alignas(16) float afA[4], s0A[4], s1A[4], s2A[4];
  vst1q_f32(afA, vAf);
  for (int k = 0; k < 4; ++k) {
    const int jk = j + k;
    const double asym = (double)afA[k];
    const double p0 = cai0 - trX[jk], p1 = cai1 - trY[jk], p2 = cai2 - trZ[jk];
    const double v0 = (r0[jk] * p0 + r3[jk] * p1) + r6[jk] * p2;
    const double v1 = (r1[jk] * p0 + r4[jk] * p1) + r7[jk] * p2;
    const double v2 = (r2[jk] * p0 + r5[jk] * p1) + r8[jk] * p2;
    s0A[k] = (float)((v0 > 0 ? 1.0 : v0 < 0 ? -1.0 : v0) * asym);
    s1A[k] = (float)((v1 > 0 ? 1.0 : v1 < 0 ? -1.0 : v1) * asym);
    s2A[k] = (float)((v2 > 0 ? 1.0 : v2 < 0 ? -1.0 : v2) * asym);
  }
  vS0 = vld1q_f32(s0A);
  vS1 = vld1q_f32(s1A);
  vS2 = vld1q_f32(s2A);
}

// Exact IEEE-754 ARM64 NEON tile kernel for sparseBoltz2Rows: Sterbenz-verified float32 orientation signs with FP64 fallback.
inline int sparseBoltz2TileNeon(int i, int j0, int j1,
                                const double* cbX, const double* cbY, const double* cbZ,
                                const double* caX, const double* caY, const double* caZ,
                                const double* trX, const double* trY, const double* trZ,
                                const double* r0, const double* r1, const double* r2,
                                const double* r3, const double* r4, const double* r5,
                                const double* r6, const double* r7, const double* r8,
                                const float* trXf, const float* trYf, const float* trZf,
                                const float* r0f, const float* r1f, const float* r2f,
                                const float* r3f, const float* r4f, const float* r5f,
                                const float* r6f, const float* r7f, const float* r8f,
                                const float* cbMask, const float* frameMask, bool binaryFrameMask,
                                const uint8_t* zeroGeom,
                                const float* asymRow, const double edges[37],
                                int colTi, const int* colTj,
                                int* idxOut, float* valOut) noexcept {
  constexpr int BINS = 38, MAX_NZ = 8;
  const double cbi0 = cbX[i], cbi1 = cbY[i], cbi2 = cbZ[i];
  const double cai0 = caX[i], cai1 = caY[i], cai2 = caZ[i];
  const float cbmiF = cbMask[i], fmiF = frameMask[i];
  const double cbmi = (double)cbmiF, fmi = (double)fmiF;
  const bool zgI = zeroGeom[i] != 0;
  const float64x2_t vCbi0 = vdupq_n_f64(cbi0), vCbi1 = vdupq_n_f64(cbi1), vCbi2 = vdupq_n_f64(cbi2);
  const float32x4_t vCai0f = vdupq_n_f32((float)cai0), vCai1f = vdupq_n_f32((float)cai1), vCai2f = vdupq_n_f32((float)cai2);
  const float32x4_t vCbmiF = vdupq_n_f32(cbmiF), vFmiF = vdupq_n_f32(fmiF);
  const float64x2_t vTiny = vdupq_n_f64(1e-10);
  const float32x4_t vZeroF = vdupq_n_f32(0.0f), vOneF = vdupq_n_f32(1.0f);
  const uint32x4_t vSignMaskU = vdupq_n_u32(0x80000000u);
  const float32x4_t vTolScaleF = vdupq_n_f32(1e-4f), vTolFloorF = vdupq_n_f32(1e-30f), vMaxSumF = vdupq_n_f32(1e15f);
  const int32_t idxLoBaseA[4] = {0, BINS, BINS + 1, BINS + 2};
  const int32_t idxHiBaseA[4] = {BINS + 3, BINS + 4, colTi, 0};
  const int32x4_t vIdxLoBase = vld1q_s32(idxLoBaseA);
  const int32x4_t vIdxHiBase = vld1q_s32(idxHiBaseA);
  int maxK = 1;
  int j = j0;
  alignas(16) int32_t binA[4];
  alignas(16) float cbmA[4], fmA[4], s0A[4], s1A[4], s2A[4];
  for (; j + 3 < j1; j += 4) {
    const int o = j - j0;
    const float32x4_t vAf = vld1q_f32(asymRow + j);
    const uint32x4_t mAsymNz = vmvnq_u32(vceqq_f32(vAf, vZeroF));
    if (vmaxvq_u32(mAsymNz) == 0) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(o + k) * MAX_NZ;
        const int m = emitPair2Neon(idxOut + dst, valOut + dst, colTi, colTj[j + k]);
        if (m > maxK) maxK = m;
      }
      continue;
    }
    if (zgI && zeroGeom[j] && zeroGeom[j + 1] && zeroGeom[j + 2] && zeroGeom[j + 3]) {
      bool all01 = true;
      for (int k = 0; k < 4; ++k) {
        const float af = asymRow[j + k];
        if (af != 0.0f && af != 1.0f) { all01 = false; break; }
      }
      if (all01) {
        for (int k = 0; k < 4; ++k) {
          const size_t dst = (size_t)(o + k) * MAX_NZ;
          const float af = asymRow[j + k];
          const int m = (af == 0.0f)
              ? emitPair2Neon(idxOut + dst, valOut + dst, colTi, colTj[j + k])
              : emitPair3Neon(idxOut + dst, valOut + dst, 0, 1.0f, colTi, colTj[j + k]);
          if (m > maxK) maxK = m;
        }
        continue;
      }
    }
    const float64x2_t d0a = vsubq_f64(vCbi0, vld1q_f64(cbX + j));
    const float64x2_t d1a = vsubq_f64(vCbi1, vld1q_f64(cbY + j));
    const float64x2_t d2a = vsubq_f64(vCbi2, vld1q_f64(cbZ + j));
    const float64x2_t d0b = vsubq_f64(vCbi0, vld1q_f64(cbX + j + 2));
    const float64x2_t d1b = vsubq_f64(vCbi1, vld1q_f64(cbY + j + 2));
    const float64x2_t d2b = vsubq_f64(vCbi2, vld1q_f64(cbZ + j + 2));
    const float64x2_t sq0 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(d0a, d0a)), vmulq_f64(d1a, d1a)), vmulq_f64(d2a, d2a));
    const float64x2_t sq1 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(d0b, d0b)), vmulq_f64(d1b, d1b)), vmulq_f64(d2b, d2b));
    const int32x4_t vBin = vcombine_s32(boltz2DistogramBin2Neon(sq0, edges), boltz2DistogramBin2Neon(sq1, edges));
    const float32x4_t vCbm = vmulq_f32(vmulq_f32(vCbmiF, vld1q_f32(cbMask + j)), vAf);
    float32x4_t vFm;
    if (binaryFrameMask) {
      vFm = vmulq_f32(vmulq_f32(vFmiF, vld1q_f32(frameMask + j)), vAf);
    } else {
      const float32x4_t vFmJ = vld1q_f32(frameMask + j);
      const float64x2_t vFmiD = vdupq_n_f64(fmi);
      const float64x2_t fm0 = vmulq_f64(vmulq_f64(vFmiD, vcvt_f64_f32(vget_low_f32(vFmJ))), vcvt_f64_f32(vget_low_f32(vAf)));
      const float64x2_t fm1 = vmulq_f64(vmulq_f64(vFmiD, vcvt_high_f64_f32(vFmJ)), vcvt_high_f64_f32(vAf));
      vFm = vcvt_high_f32_f64(vcvt_f32_f64(fm0), fm1);
    }

    const float32x4_t p0f = vsubq_f32(vCai0f, vld1q_f32(trXf + j));
    const float32x4_t p1f = vsubq_f32(vCai1f, vld1q_f32(trYf + j));
    const float32x4_t p2f = vsubq_f32(vCai2f, vld1q_f32(trZf + j));
    const float32x4_t vv0f = vaddq_f32(vaddq_f32(vmulq_f32(vld1q_f32(r0f + j), p0f), vmulq_f32(vld1q_f32(r3f + j), p1f)), vmulq_f32(vld1q_f32(r6f + j), p2f));
    const float32x4_t vv1f = vaddq_f32(vaddq_f32(vmulq_f32(vld1q_f32(r1f + j), p0f), vmulq_f32(vld1q_f32(r4f + j), p1f)), vmulq_f32(vld1q_f32(r7f + j), p2f));
    const float32x4_t vv2f = vaddq_f32(vaddq_f32(vmulq_f32(vld1q_f32(r2f + j), p0f), vmulq_f32(vld1q_f32(r5f + j), p1f)), vmulq_f32(vld1q_f32(r8f + j), p2f));
    const float32x4_t sumAbs = vaddq_f32(vaddq_f32(vabsq_f32(p0f), vabsq_f32(p1f)), vabsq_f32(p2f));
    const float32x4_t tol = vaddq_f32(vmulq_f32(sumAbs, vTolScaleF), vTolFloorF);
    const uint32x4_t mSafeSign = vandq_u32(
        vandq_u32(vcgtq_f32(vabsq_f32(vv0f), tol), vcgtq_f32(vabsq_f32(vv1f), tol)),
        vandq_u32(vcgtq_f32(vabsq_f32(vv2f), tol),
                  vandq_u32(vcltq_f32(sumAbs, vMaxSumF), vceqq_f32(vAf, vAf))));
    float32x4_t vS0, vS1, vS2;
    if (__builtin_expect(vminvq_u32(mSafeSign) != 0, 1)) {
      vS0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vAf), vandq_u32(vreinterpretq_u32_f32(vv0f), vSignMaskU)));
      vS1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vAf), vandq_u32(vreinterpretq_u32_f32(vv1f), vSignMaskU)));
      vS2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vAf), vandq_u32(vreinterpretq_u32_f32(vv2f), vSignMaskU)));
    } else {
      boltz2SignFallback4Neon(j, cai0, cai1, cai2, vAf, trX, trY, trZ, r0, r1, r2, r3, r4, r5, r6, r7, r8, vS0, vS1, vS2);
    }

    const int32x4_t vCj = vld1q_s32(colTj + j);
    const uint32x4_t mAllActive = vandq_u32(
        vandq_u32(mAsymNz, vcgeq_s32(vCj, vdupq_n_s32(0))),
        vandq_u32(
            vandq_u32(vmvnq_u32(vceqq_f32(vCbm, vZeroF)), vmvnq_u32(vceqq_f32(vFm, vZeroF))),
            vandq_u32(vmvnq_u32(vceqq_f32(vS0, vZeroF)),
                      vandq_u32(vmvnq_u32(vceqq_f32(vS1, vZeroF)), vmvnq_u32(vceqq_f32(vS2, vZeroF))))));
    if (__builtin_expect(colTi >= 0 && vminvq_u32(mAllActive) != 0, 1)) {
      maxK = 8;
      float32x4_t vl0 = vAf, vl1 = vCbm, vl2 = vS0, vl3 = vS1;
      transpose4x4Neon(vl0, vl1, vl2, vl3);
      float32x4_t vh0 = vS2, vh1 = vFm, vh2 = vOneF, vh3 = vOneF;
      transpose4x4Neon(vh0, vh1, vh2, vh3);
      const int32x4_t il0 = vsetq_lane_s32(vgetq_lane_s32(vBin, 0), vIdxLoBase, 0);
      const int32x4_t il1 = vsetq_lane_s32(vgetq_lane_s32(vBin, 1), vIdxLoBase, 0);
      const int32x4_t il2 = vsetq_lane_s32(vgetq_lane_s32(vBin, 2), vIdxLoBase, 0);
      const int32x4_t il3 = vsetq_lane_s32(vgetq_lane_s32(vBin, 3), vIdxLoBase, 0);
      const int32x4_t ih0 = vsetq_lane_s32(vgetq_lane_s32(vCj, 0), vIdxHiBase, 3);
      const int32x4_t ih1 = vsetq_lane_s32(vgetq_lane_s32(vCj, 1), vIdxHiBase, 3);
      const int32x4_t ih2 = vsetq_lane_s32(vgetq_lane_s32(vCj, 2), vIdxHiBase, 3);
      const int32x4_t ih3 = vsetq_lane_s32(vgetq_lane_s32(vCj, 3), vIdxHiBase, 3);
      storePair8Neon(idxOut + (size_t)(o + 0) * MAX_NZ, valOut + (size_t)(o + 0) * MAX_NZ, il0, ih0, vl0, vh0);
      storePair8Neon(idxOut + (size_t)(o + 1) * MAX_NZ, valOut + (size_t)(o + 1) * MAX_NZ, il1, ih1, vl1, vh1);
      storePair8Neon(idxOut + (size_t)(o + 2) * MAX_NZ, valOut + (size_t)(o + 2) * MAX_NZ, il2, ih2, vl2, vh2);
      storePair8Neon(idxOut + (size_t)(o + 3) * MAX_NZ, valOut + (size_t)(o + 3) * MAX_NZ, il3, ih3, vl3, vh3);
      continue;
    }
    vst1q_s32(binA, vBin);
    vst1q_f32(cbmA, vCbm);
    vst1q_f32(fmA, vFm);
    vst1q_f32(s0A, vS0);
    vst1q_f32(s1A, vS1);
    vst1q_f32(s2A, vS2);
    for (int k = 0; k < 4; ++k) {
      const size_t dst = (size_t)(o + k) * MAX_NZ;
      const float af = asymRow[j + k];
      if (af == 0.0f) {
        const int m = emitPair2Neon(idxOut + dst, valOut + dst, colTi, colTj[j + k]);
        if (m > maxK) maxK = m;
        continue;
      }
      int* oI = idxOut + dst;
      float* oV = valOut + dst;
      int m = 0;
      oI[m] = binA[k]; oV[m] = af; ++m;
      if (cbmA[k] != 0.0f) { oI[m] = BINS; oV[m] = cbmA[k]; ++m; }
      if (s0A[k] != 0.0f) { oI[m] = BINS + 1; oV[m] = s0A[k]; ++m; }
      if (s1A[k] != 0.0f) { oI[m] = BINS + 2; oV[m] = s1A[k]; ++m; }
      if (s2A[k] != 0.0f) { oI[m] = BINS + 3; oV[m] = s2A[k]; ++m; }
      if (fmA[k] != 0.0f) { oI[m] = BINS + 4; oV[m] = fmA[k]; ++m; }
      if (colTi >= 0) { oI[m] = colTi; oV[m] = 1.0f; ++m; }
      const int cj = colTj[j + k];
      if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
      if (m > maxK) maxK = m;
    }
  }
  for (; j < j1; ++j) {
    const size_t dst = (size_t)(j - j0) * MAX_NZ;
    const float af = asymRow[j];
    if (af == 0.0f) {
      const int m = emitPair2Neon(idxOut + dst, valOut + dst, colTi, colTj[j]);
      if (m > maxK) maxK = m;
      continue;
    }
    if (zgI && zeroGeom[j] && af == 1.0f) {
      const int m = emitPair3Neon(idxOut + dst, valOut + dst, 0, 1.0f, colTi, colTj[j]);
      if (m > maxK) maxK = m;
      continue;
    }
    int* oI = idxOut + dst;
    float* oV = valOut + dst;
    int m = 0;
    const double asym = (double)af;
    const double d0 = cbi0 - cbX[j], d1 = cbi1 - cbY[j], d2 = cbi2 - cbZ[j];
    const int bin = boltz2DistogramBin(((1e-10 + d0 * d0) + d1 * d1) + d2 * d2, edges);
    oI[m] = bin; oV[m] = af; ++m;
    const float cbm = (float)(cbmi * (double)cbMask[j] * asym);
    if (cbm != 0.0f) { oI[m] = BINS; oV[m] = cbm; ++m; }
    const double p0 = cai0 - trX[j], p1 = cai1 - trY[j], p2 = cai2 - trZ[j];
    const double vs[3] = {
        (r0[j] * p0 + r3[j] * p1) + r6[j] * p2,
        (r1[j] * p0 + r4[j] * p1) + r7[j] * p2,
        (r2[j] * p0 + r5[j] * p1) + r8[j] * p2};
    for (int a = 0; a < 3; ++a) {
      const double v = vs[a];
      const double sgn = v > 0 ? 1.0 : v < 0 ? -1.0 : v;
      const float sf = (float)(sgn * asym);
      if (sf != 0.0f) { oI[m] = BINS + 1 + a; oV[m] = sf; ++m; }
    }
    const float fm = (float)(fmi * (double)frameMask[j] * asym);
    if (fm != 0.0f) { oI[m] = BINS + 4; oV[m] = fm; ++m; }
    if (colTi >= 0) { oI[m] = colTi; oV[m] = 1.0f; ++m; }
    const int cj = colTj[j];
    if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
    for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
    if (m > maxK) maxK = m;
  }
  return maxK;
}

// Exact 0-ULP ARM64 NEON range kernel for both single-slot and multi-slot sparseRosettafold3 rows.
inline int sparseRf3MeanRangeNeon(size_t lo, size_t hi, int tokens,
                                  const Rf3SlotView* sviews, size_t nSlots, bool allSameMask,
                                  const double bounds[63], double noiseLevel,
                                  int* ip, float* vp) noexcept {
  constexpr int MAX_NZ = 3;
  const float64x2_t vTiny = vdupq_n_f64(1e-10);
  const float64x2_t vNoise = vdupq_n_f64(noiseLevel);
  const float32x4_t vZeroF = vdupq_n_f32(0.0f);
  const int32x4_t vNeg1 = vdupq_n_s32(-1);
  const int32x4_t vC64 = vdupq_n_s32(64), vC65 = vdupq_n_s32(65);
  const Rf3SlotView& d0 = sviews[0];
  int tk = 1;
  for (size_t iu = lo; iu < hi; ++iu) {
    const int i = (int)iu;
    int* idxRow = ip + iu * (size_t)tokens * MAX_NZ;
    float* valRow = vp + iu * (size_t)tokens * MAX_NZ;
    const size_t rowOff = iu * (size_t)tokens;
    const float ci0 = d0.cm[i];
    if (nSlots == 1 && ci0 == 0.0f) {
      std::memset(idxRow, 0xff, (size_t)tokens * MAX_NZ * sizeof(int));
      std::memset(valRow, 0, (size_t)tokens * MAX_NZ * sizeof(float));
      continue;
    }
    const float64x2_t vCi0 = vdupq_n_f64((double)ci0);
    const float64x2_t vXi0 = vdupq_n_f64(d0.x[i]), vYi0 = vdupq_n_f64(d0.y[i]), vZi0 = vdupq_n_f64(d0.z[i]);
    const float* am0Row = d0.asym + rowOff;
    int j = 0;
    for (; j + 3 < tokens; j += 4) {
      const size_t dst = (size_t)j * MAX_NZ;
      if (allSameMask) {
        const float32x4_t vAm0 = vld1q_f32(am0Row + j);
        if (vmaxvq_u32(vmvnq_u32(vceqq_f32(vAm0, vZeroF))) == 0) {
          vst1q_s32(idxRow + dst + 0, vNeg1);
          vst1q_s32(idxRow + dst + 4, vNeg1);
          vst1q_s32(idxRow + dst + 8, vNeg1);
          vst1q_f32(valRow + dst + 0, vZeroF);
          vst1q_f32(valRow + dst + 4, vZeroF);
          vst1q_f32(valRow + dst + 8, vZeroF);
          continue;
        }
      }
      if (ci0 != 0.0f) {
        const float32x4_t vAm0 = vld1q_f32(am0Row + j);
        const float32x4_t vCmJ = vld1q_f32(d0.cm + j);
        const float64x2_t vHas0 = vmulq_f64(vmulq_f64(vCi0, vcvt_f64_f32(vget_low_f32(vCmJ))), vcvt_f64_f32(vget_low_f32(vAm0)));
        const float64x2_t vHas1 = vmulq_f64(vmulq_f64(vCi0, vcvt_high_f64_f32(vCmJ)), vcvt_high_f64_f32(vAm0));
        const float32x4_t vHf0 = vcvt_high_f32_f64(vcvt_f32_f64(vHas0), vHas1);
        if (vminvq_u32(vcgtq_f32(vHf0, vZeroF)) != 0) {
          const float64x2_t dx0 = vsubq_f64(vXi0, vld1q_f64(d0.x + j));
          const float64x2_t dy0 = vsubq_f64(vYi0, vld1q_f64(d0.y + j));
          const float64x2_t dz0 = vsubq_f64(vZi0, vld1q_f64(d0.z + j));
          const float64x2_t dx1 = vsubq_f64(vXi0, vld1q_f64(d0.x + j + 2));
          const float64x2_t dy1 = vsubq_f64(vYi0, vld1q_f64(d0.y + j + 2));
          const float64x2_t dz1 = vsubq_f64(vZi0, vld1q_f64(d0.z + j + 2));
          const float64x2_t sq0 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(dx0, dx0)), vmulq_f64(dy0, dy0)), vmulq_f64(dz0, dz0));
          const float64x2_t sq1 = vaddq_f64(vaddq_f64(vaddq_f64(vTiny, vmulq_f64(dx1, dx1)), vmulq_f64(dy1, dy1)), vmulq_f64(dz1, dz1));
          const int32x4_t vBin = vcombine_s32(rf3DistogramBin2Neon(sq0, bounds), rf3DistogramBin2Neon(sq1, bounds));
          const float32x4_t vNf0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(vNoise, vHas0)), vmulq_f64(vNoise, vHas1));
          if (vminvq_u32(vmvnq_u32(vceqq_f32(vNf0, vZeroF))) != 0) {
            const int32x4x3_t i3 = {{vBin, vC64, vC65}};
            const float32x4x3_t v3 = {{vHf0, vHf0, vNf0}};
            vst3q_s32(idxRow + dst, i3);
            vst3q_f32(valRow + dst, v3);
            tk = 3;
            continue;
          }
        }
      }
      for (int k = 0; k < 4; ++k) {
        const int jk = j + k;
        const size_t dk = (size_t)jk * MAX_NZ;
        int chosen = -1;
        double chosenHas = 0.0;
        for (size_t s = 0; s < nSlots; ++s) {
          const auto& d = sviews[s];
          const float ci = d.cm[i];
          if (ci == 0.0f) continue;
          const float am = d.asym[rowOff + (size_t)jk];
          if (am == 0.0f) continue;
          const double has = (double)ci * (double)d.cm[jk] * (double)am;
          if (has > 0.0) {
            const float hf = (float)has;
            if (hf > 0.0f) { chosen = (int)s; chosenHas = has; break; }
            if (s + 1 == nSlots) { chosen = (int)s; chosenHas = has; }
          }
        }
        if (chosen < 0) {
          idxRow[dk + 0] = -1; idxRow[dk + 1] = -1; idxRow[dk + 2] = -1;
          valRow[dk + 0] = 0.0f; valRow[dk + 1] = 0.0f; valRow[dk + 2] = 0.0f;
          continue;
        }
        const auto& d = sviews[(size_t)chosen];
        const double dx = d.x[i] - d.x[jk], dy = d.y[i] - d.y[jk], dz = d.z[i] - d.z[jk];
        const double squared = ((1e-10 + dx * dx) + dy * dy) + dz * dz;
        const int bin = rf3DistogramBin(squared, bounds);
        const float hf = (float)chosenHas, nf = (float)(noiseLevel * chosenHas);
        int m = 0;
        if (hf != 0.0f) { idxRow[dk + m] = bin; valRow[dk + m] = hf; ++m; idxRow[dk + m] = 64; valRow[dk + m] = hf; ++m; }
        if (nf != 0.0f) { idxRow[dk + m] = 65; valRow[dk + m] = nf; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { idxRow[dk + z] = -1; valRow[dk + z] = 0.0f; }
        if (m > tk) tk = m;
      }
    }
    for (; j < tokens; ++j) {
      const size_t dst = (size_t)j * MAX_NZ;
      int chosen = -1;
      double chosenHas = 0.0;
      for (size_t s = 0; s < nSlots; ++s) {
        const auto& d = sviews[s];
        const float ci = d.cm[i];
        if (ci == 0.0f) continue;
        const float am = d.asym[rowOff + (size_t)j];
        if (am == 0.0f) continue;
        const double has = (double)ci * (double)d.cm[j] * (double)am;
        if (has > 0.0) {
          const float hf = (float)has;
          if (hf > 0.0f) { chosen = (int)s; chosenHas = has; break; }
          if (s + 1 == nSlots) { chosen = (int)s; chosenHas = has; }
        }
      }
      if (chosen < 0) {
        idxRow[dst + 0] = -1; idxRow[dst + 1] = -1; idxRow[dst + 2] = -1;
        valRow[dst + 0] = 0.0f; valRow[dst + 1] = 0.0f; valRow[dst + 2] = 0.0f;
        continue;
      }
      const auto& d = sviews[(size_t)chosen];
      const double dx = d.x[i] - d.x[j], dy = d.y[i] - d.y[j], dz = d.z[i] - d.z[j];
      const double squared = ((1e-10 + dx * dx) + dy * dy) + dz * dz;
      const int bin = rf3DistogramBin(squared, bounds);
      const float hf = (float)chosenHas, nf = (float)(noiseLevel * chosenHas);
      int m = 0;
      if (hf != 0.0f) { idxRow[dst + m] = bin; valRow[dst + m] = hf; ++m; idxRow[dst + m] = 64; valRow[dst + m] = hf; ++m; }
      if (nf != 0.0f) { idxRow[dst + m] = 65; valRow[dst + m] = nf; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { idxRow[dst + z] = -1; valRow[dst + z] = 0.0f; }
      if (m > tk) tk = m;
    }
  }
  return tk;
}
#endif
}  // namespace geom_detail

struct Geometry { std::vector<int> bin; int bins = 39; std::vector<float> pseudoBetaMask2d, unitVector, backboneMask2d; };

// templateGeometry (dense): each pair's distogram bin (-1 for none), masks and unit vector; chai's own distogram
template <class GeomSink>
inline void templateGeometryWithSink(const TemplateSlot& t, const std::vector<float>& multichain, int tokens, bool chai,
                                     bool addFrameEpsilon, GeomSink& sink) {
  const int DGRAM_BINS = 39;
  const double DGRAM_MIN = 3.25, DGRAM_MAX = 50.75;
  const geom_detail::SoaFrames f = geom_detail::buildSoaFrames(t, tokens, addFrameEpsilon);
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  const bool usePar = pairs >= (size_t)262144 && tokens >= 64;
  sink.alloc(pairs, usePar);
  if (pairs == 0) return;

  double lower[39];
  for (int bin = 0; bin < DGRAM_BINS; ++bin) {
    double edge = DGRAM_MIN + (DGRAM_MAX - DGRAM_MIN) * ((double)bin / (DGRAM_BINS - 1));
    lower[bin] = edge * edge;
  }
  float chaiEdges[38] = {};
  std::vector<uint8_t> aligned;
  if (chai) {
    for (int e = 1; e < 38; ++e) chaiEdges[e] = (float)(3.25 + (47.5 * e) / 37);
    // chai-lab 0.6.1 TemplateHit.indices_query includes internal gaps and
    // trims the ends. LoadedTemplate gives a missing beta within that span
    // distance 100 (class 37). align_2d leaves each flank at zero.
    const auto covered = coverageOf(t, tokens);
    aligned.assign((size_t)tokens, 0);
    for (int i = 0; i < tokens; ++i) {
      const float* mcRow = multichain.data() + (size_t)i * (size_t)tokens;
      bool left = false, right = false;
      for (int j = 0; j <= i; ++j) if (covered[j] && mcRow[j]) { left = true; break; }
      if (left) {
        for (int j = tokens - 1; j >= i; --j) if (covered[j] && mcRow[j]) { right = true; break; }
      }
      aligned[i] = (left && right) ? 1 : 0;
    }
  }
  const double frameEpsilon = addFrameEpsilon ? 1e-6 : 0.;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = f.allSafe && templatesHasAvx2();
#endif
  auto computeGeomSlice = [&](int i, int j0, int j1, float* rPbm, float* rBbm, float* rUv, int* rBin) {
    const float* mcRow = multichain.data() + (size_t)i * (size_t)tokens;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (useAvx2) {
      geom_detail::templateGeometryTileAvx2(i, j0, j1, chai, addFrameEpsilon, f, mcRow, lower, chaiEdges,
                                            aligned.data(), rPbm, rBbm, rUv, rBin);
      return;
    }
#elif LF_TEMPLATES_ARM_NEON
    if (f.allSafe) {
      geom_detail::templateGeometryTileNeon(i, j0, j1, chai, addFrameEpsilon, f, mcRow, lower, chaiEdges,
                                            aligned.data(), rPbm, rBbm, rUv, rBin);
      return;
    }
#endif
    const double bmi = (double)f.betaMask[i], fmi = (double)f.frameMask[i];
    const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
    const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
    const double* r = f.rot.data() + (size_t)i * 9;
    const bool rZero = f.allSafe && f.rotZero[i] != 0;
    const bool alI = chai && aligned[i] != 0;
    for (int j = j0; j < j1; ++j) {
      const int o = j - j0;
      const double chain = mcRow[j];
      const float pbm = (float)(bmi * (double)f.betaMask[j] * chain);
      const float backbone = (float)(fmi * (double)f.frameMask[j] * chain);
      rPbm[o] = pbm;
      rBbm[o] = backbone;
      const double dx = f.tx[j] - txi, dy = f.ty[j] - tyi, dz = f.tz[j] - tzi;
      if (f.allSafe && backbone == 0.0f && !std::signbit(backbone)) {
        if (rZero) {
          const float sz = (std::signbit(dx) && std::signbit(dy) && std::signbit(dz)) ? -0.0f : 0.0f;
          rUv[(size_t)o * 3 + 0] = sz;
          rUv[(size_t)o * 3 + 1] = sz;
          rUv[(size_t)o * 3 + 2] = sz;
        } else {
          const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
          const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
          const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
          rUv[(size_t)o * 3 + 0] = std::signbit(x) ? -0.0f : 0.0f;
          rUv[(size_t)o * 3 + 1] = std::signbit(y) ? -0.0f : 0.0f;
          rUv[(size_t)o * 3 + 2] = std::signbit(z) ? -0.0f : 0.0f;
        }
      } else {
        const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
        const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
        const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
        const double length = std::sqrt((x * x + y * y) + z * z);
        const double norm = addFrameEpsilon ? length + frameEpsilon : std::max(length, 1e-6);
        rUv[(size_t)o * 3 + 0] = (float)((x / norm) * (double)backbone);
        rUv[(size_t)o * 3 + 1] = (float)((y / norm) * (double)backbone);
        rUv[(size_t)o * 3 + 2] = (float)((z / norm) * (double)backbone);
      }
      if (!chai) {
        if (pbm != 0.0f) {
          const double bdx = bxi - f.bx[j], bdy = byi - f.by[j], bdz = bzi - f.bz[j];
          rBin[o] = geom_detail::af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
        } else {
          rBin[o] = -1;
        }
      } else {
        // TemplateDistogramGenerator reserves 38 for different chains.
        if (pbm > 0.0f) {
          const double bdx = bxi - f.bx[j], bdy = byi - f.by[j], bdz = bzi - f.bz[j];
          rBin[o] = geom_detail::chaiDistogramClass(((1e-10 + bdx * bdx) + bdy * bdy) + bdz * bdz, chaiEdges);
        } else {
          rBin[o] = !mcRow[j] ? 38 : (alI && aligned[j] ? 37 : 0);
        }
      }
    }
  };
  if (usePar) {
    float* pbmBase = sink.pbmPtr();
    float* bbmBase = sink.bbmPtr();
    float* uvBase = sink.uvPtr();
    int* binBase = sink.binPtr();
    detail::parallelFor((size_t)tokens, 32, [&](size_t lo, size_t hi, size_t) {
      for (size_t iu = lo; iu < hi; ++iu) {
        const size_t off = iu * (size_t)tokens;
        computeGeomSlice((int)iu, 0, tokens, pbmBase + off, bbmBase + off, uvBase + off * 3, binBase + off);
      }
    });
  } else if (sink.directSerial()) {
    float* pbmBase = sink.pbmPtr();
    float* bbmBase = sink.bbmPtr();
    float* uvBase = sink.uvPtr();
    int* binBase = sink.binPtr();
    for (int i = 0; i < tokens; ++i) {
      const size_t off = (size_t)i * (size_t)tokens;
      computeGeomSlice(i, 0, tokens, pbmBase + off, bbmBase + off, uvBase + off * 3, binBase + off);
    }
  } else {
    constexpr int TILE = 256;
    alignas(32) float rPbm[TILE], rBbm[TILE], rUv[TILE * 3];
    alignas(32) int rBin[TILE];
    for (int i = 0; i < tokens; ++i) {
      for (int j0 = 0; j0 < tokens; j0 += TILE) {
        const int j1 = std::min(j0 + TILE, tokens);
        const int cnt = j1 - j0;
        computeGeomSlice(i, j0, j1, rPbm, rBbm, rUv, rBin);
        sink.appendTile(rPbm, rBbm, rUv, rBin, cnt);
      }
    }
  }
}

inline Geometry templateGeometry(const TemplateSlot& t, const std::vector<float>& multichain, int tokens, bool chai,
                                 bool addFrameEpsilon = false) {
  struct VecGeomSink {
    Geometry g;
    void alloc(size_t pairs, bool usePar) {
      if (usePar) {
        detail::parallelFor(4, 1, [&](size_t lo, size_t hi, size_t) {
          for (size_t k = lo; k < hi; ++k) {
            if (k == 0) g.unitVector.resize(pairs * 3);
            else if (k == 1) g.pseudoBetaMask2d.resize(pairs);
            else if (k == 2) g.backboneMask2d.resize(pairs);
            else g.bin.resize(pairs);
          }
        });
      } else {
        g.pseudoBetaMask2d.reserve(pairs);
        g.backboneMask2d.reserve(pairs);
        g.unitVector.reserve(pairs * 3);
        g.bin.reserve(pairs);
      }
    }
    bool directSerial() const { return false; }
    float* pbmPtr() { return g.pseudoBetaMask2d.data(); }
    float* bbmPtr() { return g.backboneMask2d.data(); }
    float* uvPtr() { return g.unitVector.data(); }
    int* binPtr() { return g.bin.data(); }
    void appendTile(const float* pbm, const float* bbm, const float* uv, const int* bin, int cnt) {
      g.pseudoBetaMask2d.insert(g.pseudoBetaMask2d.end(), pbm, pbm + cnt);
      g.backboneMask2d.insert(g.backboneMask2d.end(), bbm, bbm + cnt);
      g.unitVector.insert(g.unitVector.end(), uv, uv + cnt * 3);
      g.bin.insert(g.bin.end(), bin, bin + cnt);
    }
  } sink;
  templateGeometryWithSink(t, multichain, tokens, chai, addFrameEpsilon, sink);
  return std::move(sink.g);
}

// A fused embedder's feature row for one pair (dense, `width` columns) - protenix's 108, boltz2's 109, rf3's 66
struct FusedRows {
  int width = 0, tokens = 0;
  std::function<void(int i, int j, std::vector<float>& row)> fill;   // row zeroed by the caller
};

inline FusedRows rosettafold3Rows(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens) {
  std::vector<double> bounds;
  for (int at = 0; at < 30; ++at) bounds.push_back(1.0 + at * 0.1);
  for (int at = 0; at < 33; ++at) bounds.push_back(4.0 + at * 0.5);
  auto ca = std::make_shared<std::vector<float>>((size_t)tokens * 3);
  auto caMask = std::make_shared<std::vector<float>>(tokens);
  for (int token = 0; token < tokens; ++token) {
    int slot = backboneSlots(t.aatype[token])[1];
    (*caMask)[token] = t.atomMask[(size_t)token * NUM_DENSE + slot];
    for (int x = 0; x < 3; ++x) (*ca)[token * 3 + x] = t.atomPositions[((size_t)token * NUM_DENSE + slot) * 3 + x];
  }
  // RF3 inference conditions every template token at noise scale 1e-5 (rf3/inference_engines/rf3.py:251,309-311;
  // configs/inference_engine/rf3.yaml:17) and the pair feature is the JOINT scale sqrt(ns_i^2 + ns_j^2) through
  // AF3's noise-level transform (rf3/model/layers/pairformer_layers.py:730-734)
  const double noiseLevel = (std::log(std::sqrt(2.0) * 1e-5 / 16.0) + 1.2) / 1.5;
  FusedRows r;
  r.width = 66; r.tokens = tokens;
  r.fill = [=, &asymMask](int i, int j, std::vector<float>& row) {
    double has = (double)(*caMask)[i] * (*caMask)[j] * asymMask[(size_t)i * tokens + j];
    if (!(has > 0)) return;
    double squared = 1e-10;
    for (int x = 0; x < 3; ++x) { double d = (double)(*ca)[i * 3 + x] - (*ca)[j * 3 + x]; squared += d * d; }
    double distance = std::isfinite(squared) ? std::sqrt(squared) : 1e9;
    int bin = std::isnan(distance) ? 0 : (int)(std::lower_bound(bounds.begin(), bounds.end(), distance) - bounds.begin());
    row[bin] = (float)has;
    row[64] = (float)has;
    row[65] = (float)(noiseLevel * has);
  };
  return r;
}

inline FusedRows boltz2Rows(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens) {
  const int BINS = 38, RESTYPES = 33, WIDTH = BINS + 1 + 3 + 1 + RESTYPES * 2, restypeAt = BINS + 1 + 3 + 1;
  auto cb = std::make_shared<std::vector<float>>(), cbMask = std::make_shared<std::vector<float>>();
  pseudoBeta(t.aatype, t.atomPositions, t.atomMask, tokens, *cb, *cbMask);
  auto rotation = std::make_shared<std::vector<float>>((size_t)tokens * 9), translation = std::make_shared<std::vector<float>>((size_t)tokens * 3);
  auto frameMask = std::make_shared<std::vector<float>>(tokens), covered = std::make_shared<std::vector<float>>(tokens);
  auto ca = std::make_shared<std::vector<float>>((size_t)tokens * 3);
  for (int token = 0; token < tokens; ++token) {
    double any = 0;
    for (int k = 0; k < NUM_DENSE; ++k) any += t.atomMask[(size_t)token * NUM_DENSE + k];
    (*covered)[token] = any > 0 ? 1 : 0;
    auto bb = backboneSlots(t.aatype[token]);
    auto at = [&](int slot, int axis) { return (double)t.atomPositions[((size_t)token * NUM_DENSE + slot) * 3 + axis]; };
    (*frameMask)[token] = (float)((double)t.atomMask[(size_t)token * NUM_DENSE + bb[0]] * t.atomMask[(size_t)token * NUM_DENSE + bb[1]]
                                  * t.atomMask[(size_t)token * NUM_DENSE + bb[2]]);
    double v1[3], v2[3];
    for (int x = 0; x < 3; ++x) { v1[x] = at(bb[0], x) - at(bb[1], x); v2[x] = at(bb[2], x) - at(bb[1], x); }
    auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 1e-10; };   // (x ** 2 is x * x in V8)
    double e1[3];
    for (int x = 0; x < 3; ++x) e1[x] = v1[x] / norm(v1);
    double dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    double u2[3];
    for (int x = 0; x < 3; ++x) u2[x] = v2[x] - e1[x] * dot;
    double e2[3];
    for (int x = 0; x < 3; ++x) e2[x] = u2[x] / norm(u2);
    double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    for (int d = 0; d < 3; ++d) {
      (*rotation)[token * 9 + d * 3] = (float)e1[d]; (*rotation)[token * 9 + d * 3 + 1] = (float)e2[d]; (*rotation)[token * 9 + d * 3 + 2] = (float)e3[d];
    }
    for (int x = 0; x < 3; ++x) { (*translation)[token * 3 + x] = (float)at(bb[1], x); (*ca)[token * 3 + x] = (float)at(bb[1], x); }
  }
  std::vector<double> edges;
  for (int i = 0; i < 37; ++i) edges.push_back(3.25 + (50.75 - 3.25) * i / 36);
  auto aatype = std::make_shared<std::vector<int>>(t.aatype);
  FusedRows r;
  r.width = WIDTH; r.tokens = tokens;
  r.fill = [=, &asymMask](int i, int j, std::vector<float>& row) {
    size_t pair = (size_t)i * tokens + j;
    double asym = asymMask[pair];
    double squared = 1e-10;
    for (int x = 0; x < 3; ++x) { double d = (double)(*cb)[i * 3 + x] - (*cb)[j * 3 + x]; squared += d * d; }
    double distance = std::sqrt(squared);
    int bin = std::isnan(distance) ? 0 : (int)(std::lower_bound(edges.begin(), edges.end(), distance) - edges.begin());
    row[bin] = (float)asym;
    row[BINS] = (float)((double)(*cbMask)[i] * (*cbMask)[j] * asym);
    for (int k = 0; k < 3; ++k) {
      double value = 0;
      for (int d = 0; d < 3; ++d) value += (double)(*rotation)[j * 9 + d * 3 + k] * ((double)(*ca)[i * 3 + d] - (*translation)[j * 3 + d]);
      double sign = value > 0 ? 1 : value < 0 ? -1 : value;
      row[BINS + 1 + k] = (float)(sign * asym);
    }
    row[BINS + 4] = (float)((double)(*frameMask)[i] * (*frameMask)[j] * asym);
    int ti = (*covered)[i] != 0 ? (*aatype)[i] + 2 : 0, tj = (*covered)[j] != 0 ? (*aatype)[j] + 2 : 0;
    if (ti >= 0 && ti < RESTYPES) row[restypeAt + ti] = 1;
    if (tj >= 0 && tj < RESTYPES) row[restypeAt + RESTYPES + tj] = 1;
  };
  return r;
}

// protenix's 108: the nine-projection embedder's own features, concatenated
inline FusedRows protenixRows(const TemplateSlot& t, const std::vector<float>& mask, int tokens, int distogramBins, int restypes, int width) {
  if (distogramBins != 39) throw std::runtime_error("this dialect wants " + std::to_string(distogramBins) + " distogram bins and templateGeometry computes 39");
  // Protenix and Mol-1 TemplateFeatures.compute_template_unit_vector add epsilon=1e-6 after each norm, matching OpenDDE.
  auto g = std::make_shared<Geometry>(templateGeometry(t, mask, tokens, false, true));
  auto aatype = std::make_shared<std::vector<int>>(t.aatype);
  FusedRows r;
  r.width = width; r.tokens = tokens;
  int restypeI = distogramBins + 1, restypeJ = restypeI + restypes, vectorAt = restypeJ + restypes;
  r.fill = [=](int i, int j, std::vector<float>& row) {
    size_t pair = (size_t)i * tokens + j;
    if (g->bin[pair] >= 0) row[g->bin[pair]] = 1;
    row[distogramBins] = g->pseudoBetaMask2d[pair];
    // a_proj one-hots the vendor's 32-class order (protenix/data/constants.py:315 STD_RESIDUES_WITH_GAP: RNA A G C U N
    // 21-25, DNA DA DG DC DT DN 26-30, GAP 31); a TemplateSlot holds the 31-class order with GAP 21, A G C U 22-25,
    // DA..DT 26-29, N 30
    static constexpr int vendorRestype[] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      31, 21, 22, 23, 24, 26, 27, 28, 29, 25
    };
    auto mapped = [&](int code) { return code >= 0 && code < 31 ? vendorRestype[code] : -1; };
    int ci = mapped((*aatype)[j]), cj = mapped((*aatype)[i]);
    if (ci >= 0 && ci < restypes) row[restypeI + ci] = 1;
    if (cj >= 0 && cj < restypes) row[restypeJ + cj] = 1;
    for (int x = 0; x < 3; ++x) row[vectorAt + x] = g->unitVector[pair * 3 + x];
    row[vectorAt + 3] = g->backboneMask2d[pair];
  };
  return r;
}

// HelixFold3's 108 (colabfold-jax template_modules.py HelixFold3TemplateEmbedding._features; PaddleHelix
// modules_all_atom.py TemplateEmbedder): [distogram 39, frame mask 1, unit vector 3, pseudo-beta mask 1] times the
// same-chain mask, then the restype one-hot varying along j (44..75) and along i (76..107). The distogram is NOT masked
// by the pseudo-beta mask - an absent residue bins its distance to the origin - the unit vector is AF2's (residue i's
// frame, C on x and N in the xy plane, divided by sqrt(1e-6 + |v|^2), times both frame masks), and an UNK template
// residue reads its geometry through ALA's slots. Float32 throughout, as the reference computes it. `t` null: an empty
// slot (no atoms), whose rows are the restype columns of `aatype` alone.
inline FusedRows hf3Rows(const TemplateSlot* t, const std::vector<int>& aatype, const std::vector<float>& asymMask, int tokens) {
  auto cb = std::make_shared<std::vector<float>>((size_t)tokens * 3, 0.f), cbMask = std::make_shared<std::vector<float>>(tokens, 0.f);
  auto ca = std::make_shared<std::vector<float>>((size_t)tokens * 3, 0.f), rot = std::make_shared<std::vector<float>>((size_t)tokens * 9, 0.f);
  auto frameMask = std::make_shared<std::vector<float>>(tokens, 0.f);
  if (t) {
    for (int token = 0; token < tokens; ++token) {
      int geo = aatype[token] == 20 ? 0 : aatype[token];
      auto pos = [&](int slot, int axis) { return t->atomPositions[((size_t)token * NUM_DENSE + slot) * 3 + axis]; };
      auto msk = [&](int slot) { return t->atomMask[(size_t)token * NUM_DENSE + slot]; };
      int pb = pseudoBetaSlot(geo);
      for (int x = 0; x < 3; ++x) (*cb)[token * 3 + x] = pos(pb, x);
      (*cbMask)[token] = msk(pb) > 0 ? 1.f : 0.f;
      auto bb = backboneSlots(geo);                       // [C, CA, N]
      (*frameMask)[token] = msk(bb[0]) * msk(bb[1]) * msk(bb[2]);
      float v1[3], v2[3];
      for (int x = 0; x < 3; ++x) { v1[x] = pos(bb[0], x) - pos(bb[1], x); v2[x] = pos(bb[2], x) - pos(bb[1], x); (*ca)[token * 3 + x] = pos(bb[1], x); }
      float n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2] + 1e-20f);
      float e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
      float dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
      float u2[3] = {v2[0] - e1[0] * dot, v2[1] - e1[1] * dot, v2[2] - e1[2] * dot};
      float n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2] + 1e-20f);
      float e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};
      float e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
      for (int d = 0; d < 3; ++d) { (*rot)[token * 9 + d * 3] = e1[d]; (*rot)[token * 9 + d * 3 + 1] = e2[d]; (*rot)[token * 9 + d * 3 + 2] = e3[d]; }
    }
  }
  auto lower = std::make_shared<std::vector<float>>(39);
  for (int k = 0; k < 39; ++k) { float e = (float)(3.25 + (50.75 - 3.25) * k / 38.0); (*lower)[k] = e * e; }
  auto types = std::make_shared<std::vector<int>>(aatype);
  const bool real = t != nullptr;
  FusedRows r;
  r.width = 108; r.tokens = tokens;
  r.fill = [=, &asymMask](int i, int j, std::vector<float>& row) {
    if (real) {
      size_t pair = (size_t)i * tokens + j;
      float asym = asymMask[pair];
      float d2 = 0;
      for (int x = 0; x < 3; ++x) { float d = (*cb)[i * 3 + x] - (*cb)[j * 3 + x]; d2 += d * d; }
      for (int k = 0; k < 39; ++k) {
        float hi = k + 1 < 39 ? (*lower)[k + 1] : 1e8f;
        if (d2 > (*lower)[k] && d2 < hi) row[k] = asym;
      }
      float fr = (*frameMask)[i] * (*frameMask)[j];
      float diff[3], v[3];
      for (int x = 0; x < 3; ++x) diff[x] = (*ca)[j * 3 + x] - (*ca)[i * 3 + x];
      for (int k = 0; k < 3; ++k) {
        v[k] = 0;
        for (int d = 0; d < 3; ++d) v[k] += (*rot)[i * 9 + d * 3 + k] * diff[d];
      }
      float norm = std::sqrt(1e-6f + v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      row[39] = fr * asym;
      for (int k = 0; k < 3; ++k) row[40 + k] = v[k] / norm * fr * asym;
      row[43] = (*cbMask)[i] * (*cbMask)[j] * asym;
    }
    int ti = (*types)[i], tj = (*types)[j];
    if (tj >= 0 && tj < 32) row[44 + tj] = 1;
    if (ti >= 0 && ti < 32) row[76 + ti] = 1;
  };
  return r;
}

inline void compactSparseRows(std::vector<int>& idx, std::vector<float>& val, size_t rows, int maxNz, int K) {
  if (K < maxNz) {
    int* ip = idx.data();
    float* vp = val.data();
    for (size_t r = 1; r < rows; ++r) {
      const size_t dst = r * (size_t)K, src = r * (size_t)maxNz;
      for (int k = 0; k < K; ++k) {
        ip[dst + (size_t)k] = ip[src + (size_t)k];
        vp[dst + (size_t)k] = vp[src + (size_t)k];
      }
    }
    idx.resize(rows * (size_t)K);
    val.resize(rows * (size_t)K);
  }
}

struct VecSparseSink {
  std::vector<int>& idx;
  std::vector<float>& val;
  void alloc(size_t count, bool par) {
    if (par) {
      detail::parallelFor(2, 1, [&](size_t lo, size_t hi, size_t) {
        for (size_t k = lo; k < hi; ++k) {
          if (k == 0) idx.resize(count);
          else val.resize(count);
        }
      });
    } else {
      idx.resize(count);
      val.resize(count);
    }
  }
  void reserveForAppend(size_t count) {
    idx.clear(); idx.reserve(count);
    val.clear(); val.reserve(count);
  }
  void appendTile(const int* rIdx, const float* rVal, size_t n) {
    idx.insert(idx.end(), rIdx, rIdx + n);
    val.insert(val.end(), rVal, rVal + n);
  }
  bool directSerial() const { return false; }
  bool canStream32() const { return false; }
  int* idxPtr() { return idx.data(); }
  float* valPtr() { return val.data(); }
  void compact(size_t rows, int maxNz, int K) { compactSparseRows(idx, val, rows, maxNz, K); }
};

// Single-pass direct sparse emitters (bit-exact with rosettafold3Rows / boltz2Rows / protenixRows + sparseRows).
template <class SparseSink>
inline void sparseRosettafold3RowsWithSink(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens,
                                           SparseSink& sink, int& K) {
  double bounds[63];
  for (int at = 0; at < 30; ++at) bounds[at] = 1.0 + at * 0.1;
  for (int at = 0; at < 33; ++at) bounds[30 + at] = 4.0 + at * 0.5;
  std::vector<double> caX((size_t)tokens), caY((size_t)tokens), caZ((size_t)tokens);
  std::vector<float> caMask((size_t)tokens);
  bool anyCa = false;
  for (int token = 0; token < tokens; ++token) {
    const int slot = backboneSlots(t.aatype[token])[1];
    const float cm = t.atomMask[(size_t)token * NUM_DENSE + (size_t)slot];
    caMask[token] = cm;
    if (cm != 0.0f) anyCa = true;
    const size_t base = ((size_t)token * NUM_DENSE + (size_t)slot) * 3;
    caX[token] = (double)t.atomPositions[base + 0];
    caY[token] = (double)t.atomPositions[base + 1];
    caZ[token] = (double)t.atomPositions[base + 2];
  }
  const double noiseLevel = (std::log(std::sqrt(2.0) * 1e-5 / 16.0) + 1.2) / 1.5;
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  if (!anyCa) {
    K = 1;
    sink.alloc(pairs, pairs >= (size_t)262144);
    if (pairs > 0) {
      int* ip = sink.idxPtr();
      float* vp = sink.valPtr();
      auto fillEmpty = [&](size_t lo, size_t hi, size_t) {
        std::memset(ip + lo, 0xff, (hi - lo) * sizeof(int));
        std::memset(vp + lo, 0, (hi - lo) * sizeof(float));
      };
      if (pairs >= (size_t)262144) detail::parallelFor(pairs, 65536, fillEmpty);
      else fillEmpty(0, pairs, 0);
    }
    return;
  }
  constexpr int MAX_NZ = 3;
  K = 1;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#endif
#if (LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)) || LF_TEMPLATES_ARM_NEON
  const geom_detail::Rf3SlotView sview0 = {caX.data(), caY.data(), caZ.data(), caMask.data(), asymMask.data()};
#endif
  auto computeRf3Row = [&](int i, int* idxRow, float* valRow) -> int {
    const double ci = (double)caMask[i];
    if (ci == 0.0) {
      std::memset(idxRow, 0xff, (size_t)tokens * MAX_NZ * sizeof(int));
      std::memset(valRow, 0, (size_t)tokens * MAX_NZ * sizeof(float));
      return 1;
    }
    const double xi = caX[i], yi = caY[i], zi = caZ[i];
    const float* amRow = asymMask.data() + (size_t)i * (size_t)tokens;
    int maxK = 1;
    for (int j = 0; j < tokens; ++j) {
      const size_t dst = (size_t)j * MAX_NZ;
      const float am = amRow[j];
      const double has = am != 0.0f ? ci * (double)caMask[j] * (double)am : 0.0;
      if (!(has > 0.0)) {
        idxRow[dst + 0] = -1; idxRow[dst + 1] = -1; idxRow[dst + 2] = -1;
        valRow[dst + 0] = 0.0f; valRow[dst + 1] = 0.0f; valRow[dst + 2] = 0.0f;
        continue;
      }
      const double dx = xi - caX[j], dy = yi - caY[j], dz = zi - caZ[j];
      const double squared = ((1e-10 + dx * dx) + dy * dy) + dz * dz;
      const int bin = geom_detail::rf3DistogramBin(squared, bounds);
      const float hf = (float)has, nf = (float)(noiseLevel * has);
      int m = 0;
      if (hf != 0.0f) { idxRow[dst + m] = bin; valRow[dst + m] = hf; ++m; idxRow[dst + m] = 64; valRow[dst + m] = hf; ++m; }
      if (nf != 0.0f) { idxRow[dst + m] = 65; valRow[dst + m] = nf; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { idxRow[dst + z] = -1; valRow[dst + z] = 0.0f; }
      if (m > maxK) maxK = m;
    }
    return maxK;
  };
  const bool usePar = pairs >= (size_t)262144 && tokens >= 64;
  sink.alloc(pairs * MAX_NZ, usePar);
  int* ip = sink.idxPtr();
  float* vp = sink.valPtr();
  if (usePar) {
    std::atomic<int> maxK{1};
    detail::parallelFor((size_t)tokens, 32, [&](size_t lo, size_t hi, size_t) {
      int tk = 1;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) {
        tk = geom_detail::sparseRf3MeanRangeAvx2(lo, hi, tokens, &sview0, 1, true, bounds, noiseLevel, ip, vp);
      } else
#elif LF_TEMPLATES_ARM_NEON
      {
        tk = geom_detail::sparseRf3MeanRangeNeon(lo, hi, tokens, &sview0, 1, true, bounds, noiseLevel, ip, vp);
      }
      if (false)
#endif
      {
        for (size_t iu = lo; iu < hi; ++iu) {
          const size_t off = iu * (size_t)tokens * MAX_NZ;
          const int rk = computeRf3Row((int)iu, ip + off, vp + off);
          if (rk > tk) tk = rk;
        }
      }
      int prev = maxK.load(std::memory_order_relaxed);
      while (tk > prev && !maxK.compare_exchange_weak(prev, tk, std::memory_order_relaxed)) {}
    });
    K = maxK.load(std::memory_order_relaxed);
  } else {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (useAvx2) {
      K = geom_detail::sparseRf3MeanRangeAvx2(0, (size_t)tokens, tokens, &sview0, 1, true, bounds, noiseLevel, ip, vp);
    } else
#elif LF_TEMPLATES_ARM_NEON
    {
      K = geom_detail::sparseRf3MeanRangeNeon(0, (size_t)tokens, tokens, &sview0, 1, true, bounds, noiseLevel, ip, vp);
    }
    if (false)
#endif
    for (int i = 0; i < tokens; ++i) {
      const size_t off = (size_t)i * (size_t)tokens * MAX_NZ;
      const int rk = computeRf3Row(i, ip + off, vp + off);
      if (rk > K) K = rk;
    }
  }
  sink.compact(pairs, MAX_NZ, K);
}

inline void sparseRosettafold3Rows(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens,
                                   std::vector<int>& idx, std::vector<float>& val, int& K) {
  VecSparseSink sink{idx, val};
  sparseRosettafold3RowsWithSink(t, asymMask, tokens, sink, K);
}

template <class SparseSink>
inline void sparseBoltz2RowsWithSink(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens,
                                     SparseSink& sink, int& K) {
  const int BINS = 38, RESTYPES = 33, restypeAt = BINS + 1 + 3 + 1;
  std::vector<double> cbX((size_t)tokens), cbY((size_t)tokens), cbZ((size_t)tokens);
  std::vector<double> caX((size_t)tokens), caY((size_t)tokens), caZ((size_t)tokens);
  std::vector<double> trX((size_t)tokens), trY((size_t)tokens), trZ((size_t)tokens);
  std::vector<double> r0((size_t)tokens), r1((size_t)tokens), r2((size_t)tokens);
  std::vector<double> r3((size_t)tokens), r4((size_t)tokens), r5((size_t)tokens);
  std::vector<double> r6((size_t)tokens), r7((size_t)tokens), r8((size_t)tokens);
  std::vector<float> trXf((size_t)tokens), trYf((size_t)tokens), trZf((size_t)tokens);
  std::vector<float> r0f((size_t)tokens), r1f((size_t)tokens), r2f((size_t)tokens);
  std::vector<float> r3f((size_t)tokens), r4f((size_t)tokens), r5f((size_t)tokens);
  std::vector<float> r6f((size_t)tokens), r7f((size_t)tokens), r8f((size_t)tokens);
  std::vector<float> cbMask((size_t)tokens), frameMask((size_t)tokens);
  std::vector<uint8_t> zeroGeom((size_t)tokens, 0);
  std::vector<int> colTi((size_t)tokens, -1), colTj((size_t)tokens, -1);
  bool allFinite = true;
  bool binaryFrameMask = true;
  for (int token = 0; token < tokens; ++token) {
    const int aa = t.aatype[token];
    const int pslot = pseudoBetaSlot(aa);
    const size_t pbase = ((size_t)token * NUM_DENSE + (size_t)pslot) * 3;
    cbX[token] = (double)t.atomPositions[pbase + 0];
    cbY[token] = (double)t.atomPositions[pbase + 1];
    cbZ[token] = (double)t.atomPositions[pbase + 2];
    cbMask[token] = t.atomMask[(size_t)token * NUM_DENSE + (size_t)pslot] > 0 ? 1.0f : 0.0f;

    double any = 0;
    const float* am = t.atomMask.data() + (size_t)token * NUM_DENSE;
    for (int k = 0; k < NUM_DENSE; ++k) any += am[k];
    const int ti = any > 0 ? aa + 2 : 0;
    if (ti >= 0 && ti < RESTYPES) {
      colTi[token] = restypeAt + ti;
      colTj[token] = restypeAt + RESTYPES + ti;
    }

    const auto bb = backboneSlots(aa);
    auto at = [&](int slot, int axis) { return (double)t.atomPositions[((size_t)token * NUM_DENSE + (size_t)slot) * 3 + (size_t)axis]; };
    const float fmVal = (float)((double)am[bb[0]] * (double)am[bb[1]] * (double)am[bb[2]]);
    frameMask[token] = fmVal;
    if ((fmVal != 0.0f && fmVal != 1.0f) || std::signbit(fmVal)) binaryFrameMask = false;
    double v1[3], v2[3];
    for (int x = 0; x < 3; ++x) { v1[x] = at(bb[0], x) - at(bb[1], x); v2[x] = at(bb[2], x) - at(bb[1], x); }
    auto norm = [](const double* v) { return std::sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]) + 1e-10; };
    double e1[3];
    for (int x = 0; x < 3; ++x) e1[x] = v1[x] / norm(v1);
    double dot = (e1[0] * v2[0] + e1[1] * v2[1]) + e1[2] * v2[2];
    double u2[3];
    for (int x = 0; x < 3; ++x) u2[x] = v2[x] - e1[x] * dot;
    double e2[3];
    for (int x = 0; x < 3; ++x) e2[x] = u2[x] / norm(u2);
    double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    r0f[token] = (float)e1[0]; r1f[token] = (float)e2[0]; r2f[token] = (float)e3[0];
    r3f[token] = (float)e1[1]; r4f[token] = (float)e2[1]; r5f[token] = (float)e3[1];
    r6f[token] = (float)e1[2]; r7f[token] = (float)e2[2]; r8f[token] = (float)e3[2];
    r0[token] = (double)r0f[token]; r1[token] = (double)r1f[token]; r2[token] = (double)r2f[token];
    r3[token] = (double)r3f[token]; r4[token] = (double)r4f[token]; r5[token] = (double)r5f[token];
    r6[token] = (double)r6f[token]; r7[token] = (double)r7f[token]; r8[token] = (double)r8f[token];
    trXf[token] = (float)at(bb[1], 0);
    trYf[token] = (float)at(bb[1], 1);
    trZf[token] = (float)at(bb[1], 2);
    trX[token] = caX[token] = (double)trXf[token];
    trY[token] = caY[token] = (double)trYf[token];
    trZ[token] = caZ[token] = (double)trZf[token];
    if (!std::isfinite(cbX[token]) || !std::isfinite(cbY[token]) || !std::isfinite(cbZ[token]) ||
        !std::isfinite(caX[token]) || !std::isfinite(caY[token]) || !std::isfinite(caZ[token]) ||
        !std::isfinite(r0[token]) || !std::isfinite(r1[token]) || !std::isfinite(r2[token]) ||
        !std::isfinite(r3[token]) || !std::isfinite(r4[token]) || !std::isfinite(r5[token]) ||
        !std::isfinite(r6[token]) || !std::isfinite(r7[token]) || !std::isfinite(r8[token]) ||
        !std::isfinite(cbMask[token]) || !std::isfinite(frameMask[token])) {
      allFinite = false;
    } else if (cbMask[token] == 0.0f && frameMask[token] == 0.0f &&
               cbX[token] == 0.0 && cbY[token] == 0.0 && cbZ[token] == 0.0 &&
               caX[token] == 0.0 && caY[token] == 0.0 && caZ[token] == 0.0 &&
               r0[token] == 0.0 && r1[token] == 0.0 && r2[token] == 0.0 &&
               r3[token] == 0.0 && r4[token] == 0.0 && r5[token] == 0.0 &&
               r6[token] == 0.0 && r7[token] == 0.0 && r8[token] == 0.0) {
      zeroGeom[token] = 1;
    }
  }
  double edges[37];
  for (int i = 0; i < 37; ++i) edges[i] = 3.25 + (50.75 - 3.25) * i / 36;
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  constexpr int MAX_NZ = 8;
  K = 1;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = allFinite && templatesHasAvx2();
#endif
  auto computeBoltzSlice = [&](int i, int j0, int j1, int* rIdx, float* rVal, bool stream) -> int {
    const float* asymRow = asymMask.data() + (size_t)i * (size_t)tokens;
    const int ci = colTi[i];
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (useAvx2) {
      if (stream) {
        return geom_detail::sparseBoltz2TileAvx2<true>(
            i, j0, j1, cbX.data(), cbY.data(), cbZ.data(), caX.data(), caY.data(), caZ.data(),
            trX.data(), trY.data(), trZ.data(),
            r0.data(), r1.data(), r2.data(), r3.data(), r4.data(), r5.data(), r6.data(), r7.data(), r8.data(),
            trXf.data(), trYf.data(), trZf.data(),
            r0f.data(), r1f.data(), r2f.data(), r3f.data(), r4f.data(), r5f.data(), r6f.data(), r7f.data(), r8f.data(),
            cbMask.data(), frameMask.data(), binaryFrameMask, zeroGeom.data(), asymRow, edges, ci, colTj.data(), rIdx, rVal);
      }
      return geom_detail::sparseBoltz2TileAvx2<false>(
          i, j0, j1, cbX.data(), cbY.data(), cbZ.data(), caX.data(), caY.data(), caZ.data(),
          trX.data(), trY.data(), trZ.data(),
          r0.data(), r1.data(), r2.data(), r3.data(), r4.data(), r5.data(), r6.data(), r7.data(), r8.data(),
          trXf.data(), trYf.data(), trZf.data(),
          r0f.data(), r1f.data(), r2f.data(), r3f.data(), r4f.data(), r5f.data(), r6f.data(), r7f.data(), r8f.data(),
          cbMask.data(), frameMask.data(), binaryFrameMask, zeroGeom.data(), asymRow, edges, ci, colTj.data(), rIdx, rVal);
    }
#elif LF_TEMPLATES_ARM_NEON
    (void)stream;
    if (allFinite) {
      return geom_detail::sparseBoltz2TileNeon(
          i, j0, j1, cbX.data(), cbY.data(), cbZ.data(), caX.data(), caY.data(), caZ.data(),
          trX.data(), trY.data(), trZ.data(),
          r0.data(), r1.data(), r2.data(), r3.data(), r4.data(), r5.data(), r6.data(), r7.data(), r8.data(),
          trXf.data(), trYf.data(), trZf.data(),
          r0f.data(), r1f.data(), r2f.data(), r3f.data(), r4f.data(), r5f.data(), r6f.data(), r7f.data(), r8f.data(),
          cbMask.data(), frameMask.data(), binaryFrameMask, zeroGeom.data(), asymRow, edges, ci, colTj.data(), rIdx, rVal);
    }
#else
    (void)stream;
    (void)binaryFrameMask;
#endif
    const double cbi0 = cbX[i], cbi1 = cbY[i], cbi2 = cbZ[i];
    const double cbmi = (double)cbMask[i], fmi = (double)frameMask[i];
    const double cai0 = caX[i], cai1 = caY[i], cai2 = caZ[i];
    const bool zgI = allFinite && zeroGeom[i] != 0;
    int maxK = 1;
    for (int j = j0; j < j1; ++j) {
      const size_t dst = (size_t)(j - j0) * MAX_NZ;
      int m = 0;
      const float af = asymRow[j];
      const int cj = colTj[j];
      if (allFinite && af == 0.0f) {
        if (ci >= 0) { rIdx[dst + m] = ci; rVal[dst + m] = 1.0f; ++m; }
        if (cj >= 0) { rIdx[dst + m] = cj; rVal[dst + m] = 1.0f; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { rIdx[dst + z] = -1; rVal[dst + z] = 0.0f; }
        if (m > maxK) maxK = m;
        continue;
      }
      if (zgI && zeroGeom[j] && af == 1.0f) {
        rIdx[dst + m] = 0; rVal[dst + m] = 1.0f; ++m;
        if (ci >= 0) { rIdx[dst + m] = ci; rVal[dst + m] = 1.0f; ++m; }
        if (cj >= 0) { rIdx[dst + m] = cj; rVal[dst + m] = 1.0f; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { rIdx[dst + z] = -1; rVal[dst + z] = 0.0f; }
        if (m > maxK) maxK = m;
        continue;
      }
      const double asym = (double)af;
      const double d0 = cbi0 - cbX[j], d1 = cbi1 - cbY[j], d2 = cbi2 - cbZ[j];
      const int bin = geom_detail::boltz2DistogramBin(((1e-10 + d0 * d0) + d1 * d1) + d2 * d2, edges);
      if (af != 0.0f) { rIdx[dst + m] = bin; rVal[dst + m] = af; ++m; }
      const float cbm = (float)(cbmi * (double)cbMask[j] * asym);
      if (cbm != 0.0f) { rIdx[dst + m] = BINS; rVal[dst + m] = cbm; ++m; }
      const double p0 = cai0 - trX[j], p1 = cai1 - trY[j], p2 = cai2 - trZ[j];
      const double vs[3] = {
          (r0[j] * p0 + r3[j] * p1) + r6[j] * p2,
          (r1[j] * p0 + r4[j] * p1) + r7[j] * p2,
          (r2[j] * p0 + r5[j] * p1) + r8[j] * p2};
      for (int a = 0; a < 3; ++a) {
        const double value = vs[a];
        const double sign = value > 0 ? 1 : value < 0 ? -1 : value;
        const float sf = (float)(sign * asym);
        if (sf != 0.0f) { rIdx[dst + m] = BINS + 1 + a; rVal[dst + m] = sf; ++m; }
      }
      const float fm = (float)(fmi * (double)frameMask[j] * asym);
      if (fm != 0.0f) { rIdx[dst + m] = BINS + 4; rVal[dst + m] = fm; ++m; }
      if (ci >= 0) { rIdx[dst + m] = ci; rVal[dst + m] = 1.0f; ++m; }
      if (cj >= 0) { rIdx[dst + m] = cj; rVal[dst + m] = 1.0f; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { rIdx[dst + z] = -1; rVal[dst + z] = 0.0f; }
      if (m > maxK) maxK = m;
    }
    return maxK;
  };
  if (pairs >= (size_t)262144 && tokens >= 64) {
    sink.alloc(pairs * MAX_NZ, true);
    int* ip = sink.idxPtr();
    float* vp = sink.valPtr();
    const bool doStream = sink.canStream32();
    std::atomic<int> maxK{1};
    detail::parallelFor((size_t)tokens, 32, [&](size_t lo, size_t hi, size_t) {
      int tk = 1;
      for (size_t iu = lo; iu < hi; ++iu) {
        const size_t off = iu * (size_t)tokens * MAX_NZ;
        const int rk = computeBoltzSlice((int)iu, 0, tokens, ip + off, vp + off, doStream);
        if (rk > tk) tk = rk;
      }
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && doStream) geom_detail::streamFenceAvx2();
#endif
      int prev = maxK.load(std::memory_order_relaxed);
      while (tk > prev && !maxK.compare_exchange_weak(prev, tk, std::memory_order_relaxed)) {}
    });
    K = maxK.load(std::memory_order_relaxed);
  } else if (sink.directSerial()) {
    sink.alloc(pairs * MAX_NZ, false);
    int* ip = sink.idxPtr();
    float* vp = sink.valPtr();
    for (int i = 0; i < tokens; ++i) {
      const size_t off = (size_t)i * (size_t)tokens * MAX_NZ;
      const int rk = computeBoltzSlice(i, 0, tokens, ip + off, vp + off, false);
      if (rk > K) K = rk;
    }
  } else {
    constexpr int TILE = 256;
    sink.reserveForAppend(pairs * MAX_NZ);
    alignas(32) int rIdx[TILE * MAX_NZ];
    alignas(32) float rVal[TILE * MAX_NZ];
    for (int i = 0; i < tokens; ++i) {
      for (int j0 = 0; j0 < tokens; j0 += TILE) {
        const int j1 = std::min(j0 + TILE, tokens);
        const size_t tileElems = (size_t)(j1 - j0) * MAX_NZ;
        const int rk = computeBoltzSlice(i, j0, j1, rIdx, rVal, false);
        if (rk > K) K = rk;
        sink.appendTile(rIdx, rVal, tileElems);
      }
    }
  }
  sink.compact(pairs, MAX_NZ, K);
}

inline void sparseBoltz2Rows(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens,
                             std::vector<int>& idx, std::vector<float>& val, int& K) {
  VecSparseSink sink{idx, val};
  sparseBoltz2RowsWithSink(t, asymMask, tokens, sink, K);
}

template <class SparseSink>
inline void sparseProtenixRowsWithSink(const TemplateSlot& t, const std::vector<float>& mask, int tokens,
                                       int distogramBins, int restypes,
                                       SparseSink& sink, int& K) {
  if (distogramBins != 39) throw std::runtime_error("this dialect wants " + std::to_string(distogramBins) + " distogram bins and templateGeometry computes 39");
  static constexpr int vendorRestype[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    31, 21, 22, 23, 24, 26, 27, 28, 29, 25
  };
  const int restypeI = distogramBins + 1, restypeJ = restypeI + restypes, vectorAt = restypeJ + restypes;
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  std::vector<int> colI((size_t)tokens, -1), colJ((size_t)tokens, -1);
  bool anyMapped = false;
  for (int i = 0; i < tokens; ++i) {
    const int c = t.aatype[i];
    const int m = (c >= 0 && c < 31) ? vendorRestype[c] : -1;
    if (m >= 0 && m < restypes) {
      colI[i] = restypeI + m;
      colJ[i] = restypeJ + m;
      anyMapped = true;
    }
  }
  // Single-pass zero-intermediate emission: compute O(N) SoA frames once without allocating O(N^2) Geometry.
  const geom_detail::SoaFrames f = geom_detail::buildSoaFrames(t, tokens, true);
  if (f.allSafe && !f.anyBeta && !f.anyFrame) {
    bool maskFinite = true;
    for (size_t k = 0; k < pairs; ++k) if (!std::isfinite(mask[k])) { maskFinite = false; break; }
    if (maskFinite) {
      K = anyMapped ? 2 : 1;
      const bool usePar = pairs >= (size_t)262144 && tokens >= 64;
      sink.alloc(pairs * (size_t)K, usePar);
      if (pairs == 0) return;
      int* ip = sink.idxPtr();
      float* vp = sink.valPtr();
      auto fillNoGeom = [&](size_t lo, size_t hi, size_t) {
        for (size_t iu = lo; iu < hi; ++iu) {
          int* idxRow = ip + iu * (size_t)tokens * (size_t)K;
          float* valRow = vp + iu * (size_t)tokens * (size_t)K;
          std::memset(idxRow, 0xff, (size_t)tokens * (size_t)K * sizeof(int));
          std::memset(valRow, 0, (size_t)tokens * (size_t)K * sizeof(float));
          if (anyMapped) {
            const int cj = colJ[iu];
            for (int j = 0; j < tokens; ++j) {
              int m = 0;
              if (colI[j] >= 0) { idxRow[(size_t)j * (size_t)K + m] = colI[j]; valRow[(size_t)j * (size_t)K + m] = 1.0f; ++m; }
              if (cj >= 0) { idxRow[(size_t)j * (size_t)K + m] = cj; valRow[(size_t)j * (size_t)K + m] = 1.0f; ++m; }
            }
          }
        }
      };
      if (usePar) detail::parallelFor((size_t)tokens, 32, fillNoGeom);
      else fillNoGeom(0, (size_t)tokens, 0);
      return;
    }
  }

  double lower[39];
  for (int bin = 0; bin < 39; ++bin) {
    double edge = 3.25 + (50.75 - 3.25) * ((double)bin / 38.0);
    lower[bin] = edge * edge;
  }
  constexpr int MAX_NZ = 8;
  K = 1;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = f.allSafe && templatesHasAvx2();
#endif
  auto computeProtenixSlice = [&](int i, int j0, int j1, int* rIdx, float* rVal, bool stream) -> int {
    const float* mcRow = mask.data() + (size_t)i * (size_t)tokens;
    const int cj = colJ[i];
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (useAvx2) {
      if (stream) {
        return geom_detail::sparseProtenixTileAvx2<true>(
            i, j0, j1, f, mcRow, lower, colI.data(), cj, distogramBins, vectorAt, rIdx, rVal);
      }
      return geom_detail::sparseProtenixTileAvx2<false>(
          i, j0, j1, f, mcRow, lower, colI.data(), cj, distogramBins, vectorAt, rIdx, rVal);
    }
#elif LF_TEMPLATES_ARM_NEON
    (void)stream;
    if (f.allSafe) {
      return geom_detail::sparseProtenixTileNeon(
          i, j0, j1, f, mcRow, lower, colI.data(), cj, distogramBins, vectorAt, rIdx, rVal);
    }
#else
    (void)stream;
#endif
    const double bmi = (double)f.betaMask[i], fmi = (double)f.frameMask[i];
    const double bxi = f.bx[i], byi = f.by[i], bzi = f.bz[i];
    const double txi = f.tx[i], tyi = f.ty[i], tzi = f.tz[i];
    const double* r = f.rot.data() + (size_t)i * 9;
    int maxK = 1;
    for (int j = j0; j < j1; ++j) {
      const size_t dst = (size_t)(j - j0) * MAX_NZ;
      int m = 0;
      const float ch = mcRow[j];
      const int ci = colI[j];
      if (f.allSafe && (ch == 0.0f || (bmi == 0.0 && fmi == 0.0 && std::isfinite(ch)))) {
        if (ci >= 0) { rIdx[dst + m] = ci; rVal[dst + m] = 1.0f; ++m; }
        if (cj >= 0) { rIdx[dst + m] = cj; rVal[dst + m] = 1.0f; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { rIdx[dst + z] = -1; rVal[dst + z] = 0.0f; }
        if (m > maxK) maxK = m;
        continue;
      }
      const double chain = (double)ch;
      const float pbm = (float)(bmi * (double)f.betaMask[j] * chain);
      if (pbm != 0.0f) {
        const double bdx = bxi - f.bx[j], bdy = byi - f.by[j], bdz = bzi - f.bz[j];
        const int b = geom_detail::af3DistogramBin((bdx * bdx + bdy * bdy) + bdz * bdz, lower);
        if (b >= 0) { rIdx[dst + m] = b; rVal[dst + m] = 1.0f; ++m; }
        rIdx[dst + m] = distogramBins; rVal[dst + m] = pbm; ++m;
      }
      if (ci >= 0) { rIdx[dst + m] = ci; rVal[dst + m] = 1.0f; ++m; }
      if (cj >= 0) { rIdx[dst + m] = cj; rVal[dst + m] = 1.0f; ++m; }
      const float bbm = (float)(fmi * (double)f.frameMask[j] * chain);
      if (!f.allSafe || bbm != 0.0f) {
        const double dx = f.tx[j] - txi, dy = f.ty[j] - tyi, dz = f.tz[j] - tzi;
        const double x = (r[0] * dx + r[3] * dy) + r[6] * dz;
        const double y = (r[1] * dx + r[4] * dy) + r[7] * dz;
        const double z = (r[2] * dx + r[5] * dy) + r[8] * dz;
        const double norm = std::sqrt((x * x + y * y) + z * z) + 1e-6;
        const float ux0 = (float)((x / norm) * (double)bbm);
        const float uy0 = (float)((y / norm) * (double)bbm);
        const float uz0 = (float)((z / norm) * (double)bbm);
        if (ux0 != 0.0f) { rIdx[dst + m] = vectorAt + 0; rVal[dst + m] = ux0; ++m; }
        if (uy0 != 0.0f) { rIdx[dst + m] = vectorAt + 1; rVal[dst + m] = uy0; ++m; }
        if (uz0 != 0.0f) { rIdx[dst + m] = vectorAt + 2; rVal[dst + m] = uz0; ++m; }
      }
      if (bbm != 0.0f) { rIdx[dst + m] = vectorAt + 3; rVal[dst + m] = bbm; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { rIdx[dst + z] = -1; rVal[dst + z] = 0.0f; }
      if (m > maxK) maxK = m;
    }
    return maxK;
  };
  if (pairs >= (size_t)262144 && tokens >= 64) {
    sink.alloc(pairs * MAX_NZ, true);
    int* ip = sink.idxPtr();
    float* vp = sink.valPtr();
    const bool doStream = sink.canStream32();
    std::atomic<int> maxK{1};
    detail::parallelFor((size_t)tokens, 32, [&](size_t lo, size_t hi, size_t) {
      int tk = 1;
      for (size_t iu = lo; iu < hi; ++iu) {
        const size_t off = iu * (size_t)tokens * MAX_NZ;
        const int rk = computeProtenixSlice((int)iu, 0, tokens, ip + off, vp + off, doStream);
        if (rk > tk) tk = rk;
      }
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && doStream) geom_detail::streamFenceAvx2();
#endif
      int prev = maxK.load(std::memory_order_relaxed);
      while (tk > prev && !maxK.compare_exchange_weak(prev, tk, std::memory_order_relaxed)) {}
    });
    K = maxK.load(std::memory_order_relaxed);
  } else if (sink.directSerial()) {
    sink.alloc(pairs * MAX_NZ, false);
    int* ip = sink.idxPtr();
    float* vp = sink.valPtr();
    for (int i = 0; i < tokens; ++i) {
      const size_t off = (size_t)i * (size_t)tokens * MAX_NZ;
      const int rk = computeProtenixSlice(i, 0, tokens, ip + off, vp + off, false);
      if (rk > K) K = rk;
    }
  } else {
    constexpr int TILE = 256;
    sink.reserveForAppend(pairs * MAX_NZ);
    alignas(32) int rIdx[TILE * MAX_NZ];
    alignas(32) float rVal[TILE * MAX_NZ];
    for (int i = 0; i < tokens; ++i) {
      for (int j0 = 0; j0 < tokens; j0 += TILE) {
        const int j1 = std::min(j0 + TILE, tokens);
        const size_t tileElems = (size_t)(j1 - j0) * MAX_NZ;
        const int rk = computeProtenixSlice(i, j0, j1, rIdx, rVal, false);
        if (rk > K) K = rk;
        sink.appendTile(rIdx, rVal, tileElems);
      }
    }
  }
  sink.compact(pairs, MAX_NZ, K);
}

inline void sparseProtenixRows(const TemplateSlot& t, const std::vector<float>& mask, int tokens,
                               int distogramBins, int restypes,
                               std::vector<int>& idx, std::vector<float>& val, int& K) {
  VecSparseSink sink{idx, val};
  sparseProtenixRowsWithSink(t, mask, tokens, distogramBins, restypes, sink, K);
}

// Single-pass zero-intermediate RF3 multi-slot merger (bit-exact with af3_export.h's meanFeatures + sparseRows):
// eliminates the O(N^2 * 66) dense matrix (264 MB at N=1000) and per-pair std::function overhead.
template <class SparseSink>
inline void sparseRosettafold3MeanRowsWithSink(const std::vector<const TemplateSlot*>& slots,
                                               const std::vector<const std::vector<float>*>& masks,
                                               int tokens, SparseSink& sink, int& K) {
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  const size_t nSlots = slots.size();
  if (nSlots == 0 || tokens <= 0) {
    K = 1;
    sink.alloc(pairs, pairs >= (size_t)262144);
    if (pairs > 0) {
      std::memset(sink.idxPtr(), 0xff, pairs * sizeof(int));
      std::memset(sink.valPtr(), 0, pairs * sizeof(float));
    }
    return;
  }
  if (nSlots == 1) {
    sparseRosettafold3RowsWithSink(*slots[0], *masks[0], tokens, sink, K);
    return;
  }
  double bounds[63];
  for (int at = 0; at < 30; ++at) bounds[at] = 1.0 + at * 0.1;
  for (int at = 0; at < 33; ++at) bounds[30 + at] = 4.0 + at * 0.5;
  const double noiseLevel = (std::log(std::sqrt(2.0) * 1e-5 / 16.0) + 1.2) / 1.5;
  struct SlotCa {
    std::vector<double> x, y, z;
    std::vector<float> cm;
    const float* asym = nullptr;
    bool anyCa = false;
  };
  std::vector<SlotCa> sdata(nSlots);
  bool anyOverall = false;
  for (size_t s = 0; s < nSlots; ++s) {
    auto& d = sdata[s];
    const TemplateSlot& t = *slots[s];
    d.x.resize((size_t)tokens); d.y.resize((size_t)tokens); d.z.resize((size_t)tokens);
    d.cm.resize((size_t)tokens);
    d.asym = masks[s]->data();
    for (int token = 0; token < tokens; ++token) {
      const int slot = backboneSlots(t.aatype[token])[1];
      const float cm = t.atomMask[(size_t)token * NUM_DENSE + (size_t)slot];
      d.cm[token] = cm;
      if (cm != 0.0f) { d.anyCa = true; anyOverall = true; }
      const size_t base = ((size_t)token * NUM_DENSE + (size_t)slot) * 3;
      d.x[token] = (double)t.atomPositions[base + 0];
      d.y[token] = (double)t.atomPositions[base + 1];
      d.z[token] = (double)t.atomPositions[base + 2];
    }
  }
  if (!anyOverall) {
    K = 1;
    sink.alloc(pairs, pairs >= (size_t)262144);
    if (pairs > 0) {
      int* ip = sink.idxPtr();
      float* vp = sink.valPtr();
      auto fillEmpty = [&](size_t lo, size_t hi, size_t) {
        std::memset(ip + lo, 0xff, (hi - lo) * sizeof(int));
        std::memset(vp + lo, 0, (hi - lo) * sizeof(float));
      };
      if (pairs >= (size_t)262144) detail::parallelFor(pairs, 65536, fillEmpty);
      else fillEmpty(0, pairs, 0);
    }
    return;
  }
  constexpr int MAX_NZ = 3;
  sink.alloc(pairs * MAX_NZ, pairs >= (size_t)262144);
  int* ip = sink.idxPtr();
  float* vp = sink.valPtr();
  K = 1;
#if (LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)) || LF_TEMPLATES_ARM_NEON
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = templatesHasAvx2();
#endif
  std::vector<geom_detail::Rf3SlotView> sviews(nSlots);
  bool allSameMask = true;
  for (size_t s = 0; s < nSlots; ++s) {
    sviews[s] = {sdata[s].x.data(), sdata[s].y.data(), sdata[s].z.data(), sdata[s].cm.data(), sdata[s].asym};
    if (s > 0 && sdata[s].asym != sdata[0].asym) allSameMask = false;
  }
  auto fillRangeSimd = [&](size_t lo, size_t hi, std::atomic<int>& globalK) {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    const int tk = geom_detail::sparseRf3MeanRangeAvx2(lo, hi, tokens, sviews.data(), nSlots, allSameMask, bounds, noiseLevel, ip, vp);
#else
    const int tk = geom_detail::sparseRf3MeanRangeNeon(lo, hi, tokens, sviews.data(), nSlots, allSameMask, bounds, noiseLevel, ip, vp);
#endif
    int prev = globalK.load(std::memory_order_relaxed);
    while (tk > prev && !globalK.compare_exchange_weak(prev, tk, std::memory_order_relaxed)) {}
  };
#endif
  auto fillRange = [&](size_t lo, size_t hi, std::atomic<int>& globalK) {
    int tk = 1;
    for (size_t iu = lo; iu < hi; ++iu) {
      const int i = (int)iu;
      int* idxRow = ip + iu * (size_t)tokens * MAX_NZ;
      float* valRow = vp + iu * (size_t)tokens * MAX_NZ;
      const size_t rowOff = iu * (size_t)tokens;
      for (int j = 0; j < tokens; ++j) {
        const size_t dst = (size_t)j * MAX_NZ;
        int chosen = -1;
        double chosenHas = 0.0;
        for (size_t s = 0; s < nSlots; ++s) {
          const auto& d = sdata[s];
          const float ci = d.cm[i];
          if (ci == 0.0f) continue;
          const float am = d.asym[rowOff + (size_t)j];
          if (am == 0.0f) continue;
          const double has = (double)ci * (double)d.cm[j] * (double)am;
          if (has > 0.0) {
            const float hf = (float)has;
            if (hf > 0.0f) { chosen = (int)s; chosenHas = has; break; }
            if (s + 1 == nSlots) { chosen = (int)s; chosenHas = has; }
          }
        }
        if (chosen < 0) {
          idxRow[dst + 0] = -1; idxRow[dst + 1] = -1; idxRow[dst + 2] = -1;
          valRow[dst + 0] = 0.0f; valRow[dst + 1] = 0.0f; valRow[dst + 2] = 0.0f;
          continue;
        }
        const auto& d = sdata[(size_t)chosen];
        const double dx = d.x[i] - d.x[j], dy = d.y[i] - d.y[j], dz = d.z[i] - d.z[j];
        const double squared = ((1e-10 + dx * dx) + dy * dy) + dz * dz;
        const int bin = geom_detail::rf3DistogramBin(squared, bounds);
        const float hf = (float)chosenHas, nf = (float)(noiseLevel * chosenHas);
        int m = 0;
        if (hf != 0.0f) { idxRow[dst + m] = bin; valRow[dst + m] = hf; ++m; idxRow[dst + m] = 64; valRow[dst + m] = hf; ++m; }
        if (nf != 0.0f) { idxRow[dst + m] = 65; valRow[dst + m] = nf; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { idxRow[dst + z] = -1; valRow[dst + z] = 0.0f; }
        if (m > tk) tk = m;
      }
    }
    int prev = globalK.load(std::memory_order_relaxed);
    while (tk > prev && !globalK.compare_exchange_weak(prev, tk, std::memory_order_relaxed)) {}
  };
  std::atomic<int> maxK{1};
  if (pairs >= (size_t)262144) {
    detail::parallelFor((size_t)tokens, 32, [&](size_t lo, size_t hi, size_t) {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) { fillRangeSimd(lo, hi, maxK); return; }
#elif LF_TEMPLATES_ARM_NEON
      fillRangeSimd(lo, hi, maxK);
      return;
#endif
      fillRange(lo, hi, maxK);
    });
  } else {
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (useAvx2) fillRangeSimd(0, (size_t)tokens, maxK);
    else fillRange(0, (size_t)tokens, maxK);
#elif LF_TEMPLATES_ARM_NEON
    fillRangeSimd(0, (size_t)tokens, maxK);
#else
    fillRange(0, (size_t)tokens, maxK);
#endif
  }
  K = maxK.load(std::memory_order_relaxed);
  sink.compact(pairs, MAX_NZ, K);
}

inline void sparseRosettafold3MeanRows(const std::vector<const TemplateSlot*>& slots,
                                       const std::vector<const std::vector<float>*>& masks,
                                       int tokens, std::vector<int>& idx, std::vector<float>& val, int& K) {
  VecSparseSink sink{idx, val};
  sparseRosettafold3MeanRowsWithSink(slots, masks, tokens, sink, K);
}

#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
template <bool StreamStores>
__attribute__((always_inline, target("avx2")))
inline void emitHf3Half4Avx2(int jOff, __m128i vBin4, __m128i vCj4,
                             __m128 a4, __m128 r39_4, __m128 u0_4, __m128 u1_4, __m128 u2_4, __m128 r43_4,
                             __m128 vOneF, __m128i vIdxLoBase, __m128i vIdxHiBase,
                             int* idxRow, float* valRow) noexcept {
  constexpr int MAX_NZ = 8;
  __m128 vl0 = a4, vl1 = r39_4, vl2 = u0_4, vl3 = u1_4;
  _MM_TRANSPOSE4_PS(vl0, vl1, vl2, vl3);
  __m128 vh0 = u2_4, vh1 = r43_4, vh2 = vOneF, vh3 = vOneF;
  _MM_TRANSPOSE4_PS(vh0, vh1, vh2, vh3);
  const __m128i il0 = _mm_blend_epi32(vIdxLoBase, vBin4, 1);
  const __m128i il1 = _mm_blend_epi32(vIdxLoBase, _mm_shuffle_epi32(vBin4, _MM_SHUFFLE(1, 1, 1, 1)), 1);
  const __m128i il2 = _mm_blend_epi32(vIdxLoBase, _mm_shuffle_epi32(vBin4, _MM_SHUFFLE(2, 2, 2, 2)), 1);
  const __m128i il3 = _mm_blend_epi32(vIdxLoBase, _mm_shuffle_epi32(vBin4, _MM_SHUFFLE(3, 3, 3, 3)), 1);
  const __m128i ih0 = _mm_blend_epi32(vIdxHiBase, _mm_shuffle_epi32(vCj4, _MM_SHUFFLE(0, 0, 0, 0)), 4);
  const __m128i ih1 = _mm_blend_epi32(vIdxHiBase, _mm_shuffle_epi32(vCj4, _MM_SHUFFLE(1, 1, 1, 1)), 4);
  const __m128i ih2 = _mm_blend_epi32(vIdxHiBase, vCj4, 4);
  const __m128i ih3 = _mm_blend_epi32(vIdxHiBase, _mm_shuffle_epi32(vCj4, _MM_SHUFFLE(3, 3, 3, 3)), 4);
  const size_t d0k = (size_t)(jOff + 0) * MAX_NZ;
  const size_t d1k = (size_t)(jOff + 1) * MAX_NZ;
  const size_t d2k = (size_t)(jOff + 2) * MAX_NZ;
  const size_t d3k = (size_t)(jOff + 3) * MAX_NZ;
  geom_detail::storePair8Avx2<StreamStores>(idxRow + d0k, valRow + d0k, _mm256_set_m128i(ih0, il0), _mm256_set_m128(vh0, vl0));
  geom_detail::storePair8Avx2<StreamStores>(idxRow + d1k, valRow + d1k, _mm256_set_m128i(ih1, il1), _mm256_set_m128(vh1, vl1));
  geom_detail::storePair8Avx2<StreamStores>(idxRow + d2k, valRow + d2k, _mm256_set_m128i(ih2, il2), _mm256_set_m128(vh2, vl2));
  geom_detail::storePair8Avx2<StreamStores>(idxRow + d3k, valRow + d3k, _mm256_set_m128i(ih3, il3), _mm256_set_m128(vh3, vl3));
}

template <bool StreamStores = false>
#if defined(__FMA__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2")))
#endif
inline int sparseHf3RowAvx2(int i, int tokens, const float* asymRow,
                            const float* cbX, const float* cbY, const float* cbZ,
                            const float* caX, const float* caY, const float* caZ,
                            const float* frameMask, const float* cbMask, const float* ri,
                            const int* colJ, int ci, const float lowerHi[40],
                            int* idxRow, float* valRow) {
  constexpr int MAX_NZ = 8;
  const float cbi0 = cbX[i], cbi1 = cbY[i], cbi2 = cbZ[i];
  const float cai0 = caX[i], cai1 = caY[i], cai2 = caZ[i];
  const float fmi = frameMask[i], cbmi = cbMask[i];
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vEps = _mm256_set1_ps(1e-6f);
  const __m256 vCbi0 = _mm256_set1_ps(cbi0), vCbi1 = _mm256_set1_ps(cbi1), vCbi2 = _mm256_set1_ps(cbi2);
  const __m256 vCai0 = _mm256_set1_ps(cai0), vCai1 = _mm256_set1_ps(cai1), vCai2 = _mm256_set1_ps(cai2);
  const __m256 vFmi = _mm256_set1_ps(fmi), vCbmi = _mm256_set1_ps(cbmi);
  const __m256 vR0 = _mm256_set1_ps(ri[0]), vR1 = _mm256_set1_ps(ri[1]), vR2 = _mm256_set1_ps(ri[2]);
  const __m256 vR3 = _mm256_set1_ps(ri[3]), vR4 = _mm256_set1_ps(ri[4]), vR5 = _mm256_set1_ps(ri[5]);
  const __m256 vR6 = _mm256_set1_ps(ri[6]), vR7 = _mm256_set1_ps(ri[7]), vR8 = _mm256_set1_ps(ri[8]);
  const __m128 vOneF = _mm_set1_ps(1.0f);
  const __m128i vIdxLoBase = _mm_setr_epi32(0, 39, 40, 41);
  const __m128i vIdxHiBase = _mm_setr_epi32(42, 43, 0, ci);
  const __m256 vPair2Val = _mm256_setr_ps(1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
  const __m256i vPair2IdxBase = _mm256_setr_epi32(0, ci, -1, -1, -1, -1, -1, -1);
  alignas(32) int binA[8];
  alignas(32) float r39A[8], u0A[8], u1A[8], u2A[8], r43A[8];
  alignas(32) int ti[8];
  alignas(32) float tv[8];
  int tk = 1;
  int j = 0;
  for (; j + 8 <= tokens; j += 8) {
    const __m256 vAsym = _mm256_loadu_ps(asymRow + j);
    const int anyAsym = _mm256_movemask_ps(_mm256_cmp_ps(vAsym, vZero, _CMP_NEQ_UQ));
    if (anyAsym == 0) {
      for (int k = 0; k < 8; ++k) {
        const size_t dst = (size_t)(j + k) * MAX_NZ;
        const int m = geom_detail::emitPair2HoistedAvx2<StreamStores, 0>(idxRow + dst, valRow + dst, colJ[j + k], ci, vPair2IdxBase, vPair2Val);
        if (m > tk) tk = m;
      }
      continue;
    }
    using V8f = float __attribute__((vector_size(32)));
    const V8f d0 = reinterpret_cast<V8f>(_mm256_sub_ps(vCbi0, _mm256_loadu_ps(cbX + j)));
    const V8f d1 = reinterpret_cast<V8f>(_mm256_sub_ps(vCbi1, _mm256_loadu_ps(cbY + j)));
    const V8f d2c = reinterpret_cast<V8f>(_mm256_sub_ps(vCbi2, _mm256_loadu_ps(cbZ + j)));
    V8f vd2v = reinterpret_cast<V8f>(vZero);
    vd2v += d0 * d0; vd2v += d1 * d1; vd2v += d2c * d2c;
    const __m256 vd2 = reinterpret_cast<__m256>(vd2v);
    const __m256i vBin = geom_detail::hf3DistogramBin8Avx2(vd2, lowerHi);
    const __m256 vFr = _mm256_mul_ps(vFmi, _mm256_loadu_ps(frameMask + j));
    const __m256 vR39 = _mm256_mul_ps(vFr, vAsym);
    const __m256 vR43 = _mm256_mul_ps(_mm256_mul_ps(vCbmi, _mm256_loadu_ps(cbMask + j)), vAsym);
    const int maskR39 = _mm256_movemask_ps(_mm256_cmp_ps(vR39, vZero, _CMP_NEQ_OQ));
    __m256 vU0 = vZero, vU1 = vZero, vU2 = vZero;
    const bool anyFrame = _mm256_movemask_ps(_mm256_cmp_ps(vR39, vZero, _CMP_NEQ_UQ)) != 0;
    if (anyFrame) {
      const V8f dx0 = reinterpret_cast<V8f>(_mm256_sub_ps(_mm256_loadu_ps(caX + j), vCai0));
      const V8f dx1 = reinterpret_cast<V8f>(_mm256_sub_ps(_mm256_loadu_ps(caY + j), vCai1));
      const V8f dx2 = reinterpret_cast<V8f>(_mm256_sub_ps(_mm256_loadu_ps(caZ + j), vCai2));
      V8f vv0v = reinterpret_cast<V8f>(vZero);
      vv0v += reinterpret_cast<V8f>(vR0) * dx0; vv0v += reinterpret_cast<V8f>(vR3) * dx1; vv0v += reinterpret_cast<V8f>(vR6) * dx2;
      V8f vv1v = reinterpret_cast<V8f>(vZero);
      vv1v += reinterpret_cast<V8f>(vR1) * dx0; vv1v += reinterpret_cast<V8f>(vR4) * dx1; vv1v += reinterpret_cast<V8f>(vR7) * dx2;
      V8f vv2v = reinterpret_cast<V8f>(vZero);
      vv2v += reinterpret_cast<V8f>(vR2) * dx0; vv2v += reinterpret_cast<V8f>(vR5) * dx1; vv2v += reinterpret_cast<V8f>(vR8) * dx2;
      const V8f vNormSq = reinterpret_cast<V8f>(vEps) + vv0v * vv0v + vv1v * vv1v + vv2v * vv2v;
      const __m256 vNorm = _mm256_sqrt_ps(reinterpret_cast<__m256>(vNormSq));
      vU0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_div_ps(reinterpret_cast<__m256>(vv0v), vNorm), vFr), vAsym);
      vU1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_div_ps(reinterpret_cast<__m256>(vv1v), vNorm), vFr), vAsym);
      vU2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_div_ps(reinterpret_cast<__m256>(vv2v), vNorm), vFr), vAsym);
    }
    // Zero-STLF register-only 8-slot emit for full-8 active pairs (~99% of on-chain pairs).
    const __m256i vCj = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(colJ + j));
    if (__builtin_expect(ci >= 0 &&
        _mm256_movemask_ps(_mm256_cmp_ps(vAsym, vZero, _CMP_NEQ_OQ)) == 0xFF &&
        maskR39 == 0xFF &&
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(vBin, vCj))) == 0 &&
        (_mm256_movemask_ps(_mm256_cmp_ps(vR43, vZero, _CMP_NEQ_OQ)) &
         _mm256_movemask_ps(_mm256_cmp_ps(vU0, vZero, _CMP_NEQ_OQ)) &
         _mm256_movemask_ps(_mm256_cmp_ps(vU1, vZero, _CMP_NEQ_OQ)) &
         _mm256_movemask_ps(_mm256_cmp_ps(vU2, vZero, _CMP_NEQ_OQ))) == 0xFF, 1)) {
      tk = 8;
      emitHf3Half4Avx2<StreamStores>(j, _mm256_castsi256_si128(vBin), _mm256_castsi256_si128(vCj),
          _mm256_castps256_ps128(vAsym), _mm256_castps256_ps128(vR39),
          _mm256_castps256_ps128(vU0), _mm256_castps256_ps128(vU1),
          _mm256_castps256_ps128(vU2), _mm256_castps256_ps128(vR43),
          vOneF, vIdxLoBase, vIdxHiBase, idxRow, valRow);
      emitHf3Half4Avx2<StreamStores>(j + 4, _mm256_extracti128_si256(vBin, 1), _mm256_extracti128_si256(vCj, 1),
          _mm256_extractf128_ps(vAsym, 1), _mm256_extractf128_ps(vR39, 1),
          _mm256_extractf128_ps(vU0, 1), _mm256_extractf128_ps(vU1, 1),
          _mm256_extractf128_ps(vU2, 1), _mm256_extractf128_ps(vR43, 1),
          vOneF, vIdxLoBase, vIdxHiBase, idxRow, valRow);
      continue;
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(binA), vBin);
    _mm256_store_ps(r39A, vR39);
    _mm256_store_ps(r43A, vR43);
    if (anyFrame) {
      _mm256_store_ps(u0A, vU0);
      _mm256_store_ps(u1A, vU1);
      _mm256_store_ps(u2A, vU2);
    }
    for (int k = 0; k < 8; ++k) {
      const size_t dst = (size_t)(j + k) * MAX_NZ;
      const float asym = asymRow[j + k];
      const int cj = colJ[j + k];
      int* oI = StreamStores ? ti : (idxRow + dst);
      float* oV = StreamStores ? tv : (valRow + dst);
      int m = 0;
      if (asym != 0.0f) {
        if (binA[k] >= 0) { oI[m] = binA[k]; oV[m] = asym; ++m; }
        if (r39A[k] != 0.0f) {
          oI[m] = 39; oV[m] = r39A[k]; ++m;
          if (u0A[k] != 0.0f) { oI[m] = 40; oV[m] = u0A[k]; ++m; }
          if (u1A[k] != 0.0f) { oI[m] = 41; oV[m] = u1A[k]; ++m; }
          if (u2A[k] != 0.0f) { oI[m] = 42; oV[m] = u2A[k]; ++m; }
        }
        if (r43A[k] != 0.0f) { oI[m] = 43; oV[m] = r43A[k]; ++m; }
      }
      if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
      if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
      if constexpr (StreamStores) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(idxRow + dst), _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)));
        _mm256_stream_ps(valRow + dst, _mm256_load_ps(tv));
      }
      if (m > tk) tk = m;
    }
  }
  for (; j < tokens; ++j) {
    const size_t dst = (size_t)j * MAX_NZ;
    const float asym = asymRow[j];
    const int cj = colJ[j];
    if (asym == 0.0f) {
      const int m = geom_detail::emitPair2HoistedAvx2<StreamStores, 0>(idxRow + dst, valRow + dst, cj, ci, vPair2IdxBase, vPair2Val);
      if (m > tk) tk = m;
      continue;
    }
    int* oI = StreamStores ? ti : (idxRow + dst);
    float* oV = StreamStores ? tv : (valRow + dst);
    int m = 0;
    const float d0 = cbi0 - cbX[j], d1 = cbi1 - cbY[j], d2c = cbi2 - cbZ[j];
    float d2 = 0.0f;
    d2 += d0 * d0; d2 += d1 * d1; d2 += d2c * d2c;
    if (d2 > lowerHi[0] && d2 < 1e8f) {
      int loB = 0, hiB = 38;
      while (loB < hiB) {
        const int mid = (loB + hiB + 1) >> 1;
        if (lowerHi[mid] < d2) loB = mid;
        else hiB = mid - 1;
      }
      if (d2 > lowerHi[loB] && d2 < lowerHi[loB + 1]) { oI[m] = loB; oV[m] = asym; ++m; }
    }
    const float fr = fmi * frameMask[j];
    const float r39 = fr * asym;
    if (r39 != 0.0f) {
      oI[m] = 39; oV[m] = r39; ++m;
      const float dx0 = caX[j] - cai0, dx1 = caY[j] - cai1, dx2 = caZ[j] - cai2;
      float v0 = 0.0f; v0 += ri[0] * dx0; v0 += ri[3] * dx1; v0 += ri[6] * dx2;
      float v1 = 0.0f; v1 += ri[1] * dx0; v1 += ri[4] * dx1; v1 += ri[7] * dx2;
      float v2 = 0.0f; v2 += ri[2] * dx0; v2 += ri[5] * dx1; v2 += ri[8] * dx2;
      const float norm = std::sqrt(1e-6f + v0 * v0 + v1 * v1 + v2 * v2);
      const float u0 = v0 / norm * fr * asym;
      const float u1 = v1 / norm * fr * asym;
      const float u2 = v2 / norm * fr * asym;
      if (u0 != 0.0f) { oI[m] = 40; oV[m] = u0; ++m; }
      if (u1 != 0.0f) { oI[m] = 41; oV[m] = u1; ++m; }
      if (u2 != 0.0f) { oI[m] = 42; oV[m] = u2; ++m; }
    }
    const float r43 = cbmi * cbMask[j] * asym;
    if (r43 != 0.0f) { oI[m] = 43; oV[m] = r43; ++m; }
    if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
    if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
    for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
    if constexpr (StreamStores) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(idxRow + dst), _mm256_load_si256(reinterpret_cast<const __m256i*>(ti)));
      _mm256_stream_ps(valRow + dst, _mm256_load_ps(tv));
    }
    if (m > tk) tk = m;
  }
  return tk;
}
#endif
#if LF_TEMPLATES_ARM_NEON
inline int sparseHf3RowNeon(int i, int tokens, const float* asymRow,
                            const float* cbX, const float* cbY, const float* cbZ,
                            const float* caX, const float* caY, const float* caZ,
                            const float* frameMask, const float* cbMask, const float* ri,
                            const int* colJ, int ci, const float lowerHi[40],
                            int* idxRow, float* valRow) noexcept {
  constexpr int MAX_NZ = 8;
  const float cbi0 = cbX[i], cbi1 = cbY[i], cbi2 = cbZ[i];
  const float cai0 = caX[i], cai1 = caY[i], cai2 = caZ[i];
  const float fmi = frameMask[i], cbmi = cbMask[i];
  const float32x4_t vZero = vdupq_n_f32(0.0f), vOne = vdupq_n_f32(1.0f), vEps = vdupq_n_f32(1e-6f);
  const float32x4_t vCbi0 = vdupq_n_f32(cbi0), vCbi1 = vdupq_n_f32(cbi1), vCbi2 = vdupq_n_f32(cbi2);
  const float32x4_t vCai0 = vdupq_n_f32(cai0), vCai1 = vdupq_n_f32(cai1), vCai2 = vdupq_n_f32(cai2);
  const float32x4_t vFmi = vdupq_n_f32(fmi), vCbmi = vdupq_n_f32(cbmi);
  const float32x4_t vR0 = vdupq_n_f32(ri[0]), vR1 = vdupq_n_f32(ri[1]), vR2 = vdupq_n_f32(ri[2]);
  const float32x4_t vR3 = vdupq_n_f32(ri[3]), vR4 = vdupq_n_f32(ri[4]), vR5 = vdupq_n_f32(ri[5]);
  const float32x4_t vR6 = vdupq_n_f32(ri[6]), vR7 = vdupq_n_f32(ri[7]), vR8 = vdupq_n_f32(ri[8]);
  const int32_t idxLoBaseA[4] = {0, 39, 40, 41};
  const int32_t idxHiBaseA[4] = {42, 43, 0, ci};
  const int32x4_t vIdxLoBase = vld1q_s32(idxLoBaseA);
  const int32x4_t vIdxHiBase = vld1q_s32(idxHiBaseA);
  alignas(16) int32_t binA[4];
  alignas(16) float r39A[4], u0A[4], u1A[4], u2A[4], r43A[4];
  int tk = 1;
  int j = 0;
  for (; j + 4 <= tokens; j += 4) {
    const float32x4_t vAsym = vld1q_f32(asymRow + j);
    if (vmaxvq_u32(vmvnq_u32(vceqq_f32(vAsym, vZero))) == 0) {
      for (int k = 0; k < 4; ++k) {
        const size_t dst = (size_t)(j + k) * MAX_NZ;
        const int m = geom_detail::emitPair2Neon(idxRow + dst, valRow + dst, colJ[j + k], ci);
        if (m > tk) tk = m;
      }
      continue;
    }
    const float32x4_t d0 = vsubq_f32(vCbi0, vld1q_f32(cbX + j));
    const float32x4_t d1 = vsubq_f32(vCbi1, vld1q_f32(cbY + j));
    const float32x4_t d2c = vsubq_f32(vCbi2, vld1q_f32(cbZ + j));
    float32x4_t vd2 = vZero;
    vd2 += d0 * d0; vd2 += d1 * d1; vd2 += d2c * d2c;
    const int32x4_t vBin = geom_detail::hf3DistogramBin4Neon(vd2, lowerHi);
    const float32x4_t vFr = vmulq_f32(vFmi, vld1q_f32(frameMask + j));
    const float32x4_t vR39 = vmulq_f32(vFr, vAsym);
    const float32x4_t vR43 = vmulq_f32(vmulq_f32(vCbmi, vld1q_f32(cbMask + j)), vAsym);
    const uint32x4_t mR39Oq = vorrq_u32(vcgtq_f32(vR39, vZero), vcltq_f32(vR39, vZero));
    const bool anyFrame = vmaxvq_u32(vmvnq_u32(vceqq_f32(vR39, vZero))) != 0;
    float32x4_t vU0 = vZero, vU1 = vZero, vU2 = vZero;
    if (anyFrame) {
      const float32x4_t dx0 = vsubq_f32(vld1q_f32(caX + j), vCai0);
      const float32x4_t dx1 = vsubq_f32(vld1q_f32(caY + j), vCai1);
      const float32x4_t dx2 = vsubq_f32(vld1q_f32(caZ + j), vCai2);
      float32x4_t vv0 = vZero; vv0 += vR0 * dx0; vv0 += vR3 * dx1; vv0 += vR6 * dx2;
      float32x4_t vv1 = vZero; vv1 += vR1 * dx0; vv1 += vR4 * dx1; vv1 += vR7 * dx2;
      float32x4_t vv2 = vZero; vv2 += vR2 * dx0; vv2 += vR5 * dx1; vv2 += vR8 * dx2;
      const float32x4_t vNorm = vsqrtq_f32(vEps + vv0 * vv0 + vv1 * vv1 + vv2 * vv2);
      vU0 = vmulq_f32(vmulq_f32(vdivq_f32(vv0, vNorm), vFr), vAsym);
      vU1 = vmulq_f32(vmulq_f32(vdivq_f32(vv1, vNorm), vFr), vAsym);
      vU2 = vmulq_f32(vmulq_f32(vdivq_f32(vv2, vNorm), vFr), vAsym);
    }
    const int32x4_t vCj = vld1q_s32(colJ + j);
    auto nzOq = [&](float32x4_t v) noexcept { return vorrq_u32(vcgtq_f32(v, vZero), vcltq_f32(v, vZero)); };
    const uint32x4_t mAll8 = vandq_u32(
        vandq_u32(vandq_u32(nzOq(vAsym), mR39Oq), vcgeq_s32(vorrq_s32(vBin, vCj), vdupq_n_s32(0))),
        vandq_u32(vandq_u32(nzOq(vR43), nzOq(vU0)), vandq_u32(nzOq(vU1), nzOq(vU2))));
    if (__builtin_expect(ci >= 0 && vminvq_u32(mAll8) != 0, 1)) {
      tk = 8;
      float32x4_t vl0 = vAsym, vl1 = vR39, vl2 = vU0, vl3 = vU1;
      geom_detail::transpose4x4Neon(vl0, vl1, vl2, vl3);
      float32x4_t vh0 = vU2, vh1 = vR43, vh2 = vOne, vh3 = vOne;
      geom_detail::transpose4x4Neon(vh0, vh1, vh2, vh3);
      const int32x4_t il0 = vsetq_lane_s32(vgetq_lane_s32(vBin, 0), vIdxLoBase, 0);
      const int32x4_t il1 = vsetq_lane_s32(vgetq_lane_s32(vBin, 1), vIdxLoBase, 0);
      const int32x4_t il2 = vsetq_lane_s32(vgetq_lane_s32(vBin, 2), vIdxLoBase, 0);
      const int32x4_t il3 = vsetq_lane_s32(vgetq_lane_s32(vBin, 3), vIdxLoBase, 0);
      const int32x4_t ih0 = vsetq_lane_s32(vgetq_lane_s32(vCj, 0), vIdxHiBase, 2);
      const int32x4_t ih1 = vsetq_lane_s32(vgetq_lane_s32(vCj, 1), vIdxHiBase, 2);
      const int32x4_t ih2 = vsetq_lane_s32(vgetq_lane_s32(vCj, 2), vIdxHiBase, 2);
      const int32x4_t ih3 = vsetq_lane_s32(vgetq_lane_s32(vCj, 3), vIdxHiBase, 2);
      geom_detail::storePair8Neon(idxRow + (size_t)(j + 0) * MAX_NZ, valRow + (size_t)(j + 0) * MAX_NZ, il0, ih0, vl0, vh0);
      geom_detail::storePair8Neon(idxRow + (size_t)(j + 1) * MAX_NZ, valRow + (size_t)(j + 1) * MAX_NZ, il1, ih1, vl1, vh1);
      geom_detail::storePair8Neon(idxRow + (size_t)(j + 2) * MAX_NZ, valRow + (size_t)(j + 2) * MAX_NZ, il2, ih2, vl2, vh2);
      geom_detail::storePair8Neon(idxRow + (size_t)(j + 3) * MAX_NZ, valRow + (size_t)(j + 3) * MAX_NZ, il3, ih3, vl3, vh3);
      continue;
    }
    vst1q_s32(binA, vBin);
    vst1q_f32(r39A, vR39);
    vst1q_f32(r43A, vR43);
    if (anyFrame) {
      vst1q_f32(u0A, vU0);
      vst1q_f32(u1A, vU1);
      vst1q_f32(u2A, vU2);
    }
    for (int k = 0; k < 4; ++k) {
      const size_t dst = (size_t)(j + k) * MAX_NZ;
      const float asym = asymRow[j + k];
      const int cj = colJ[j + k];
      int* oI = idxRow + dst;
      float* oV = valRow + dst;
      int m = 0;
      if (asym != 0.0f) {
        if (binA[k] >= 0) { oI[m] = binA[k]; oV[m] = asym; ++m; }
        if (r39A[k] != 0.0f) {
          oI[m] = 39; oV[m] = r39A[k]; ++m;
          if (u0A[k] != 0.0f) { oI[m] = 40; oV[m] = u0A[k]; ++m; }
          if (u1A[k] != 0.0f) { oI[m] = 41; oV[m] = u1A[k]; ++m; }
          if (u2A[k] != 0.0f) { oI[m] = 42; oV[m] = u2A[k]; ++m; }
        }
        if (r43A[k] != 0.0f) { oI[m] = 43; oV[m] = r43A[k]; ++m; }
      }
      if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
      if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
      for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
      if (m > tk) tk = m;
    }
  }
  for (; j < tokens; ++j) {
    const size_t dst = (size_t)j * MAX_NZ;
    const float asym = asymRow[j];
    const int cj = colJ[j];
    if (asym == 0.0f) {
      const int m = geom_detail::emitPair2Neon(idxRow + dst, valRow + dst, cj, ci);
      if (m > tk) tk = m;
      continue;
    }
    int* oI = idxRow + dst;
    float* oV = valRow + dst;
    int m = 0;
    const float d0 = cbi0 - cbX[j], d1 = cbi1 - cbY[j], d2c = cbi2 - cbZ[j];
    float d2 = 0.0f;
    d2 += d0 * d0; d2 += d1 * d1; d2 += d2c * d2c;
    if (d2 > lowerHi[0] && d2 < 1e8f) {
      int loB = 0, hiB = 38;
      while (loB < hiB) {
        const int mid = (loB + hiB + 1) >> 1;
        if (lowerHi[mid] < d2) loB = mid;
        else hiB = mid - 1;
      }
      if (d2 > lowerHi[loB] && d2 < lowerHi[loB + 1]) { oI[m] = loB; oV[m] = asym; ++m; }
    }
    const float fr = fmi * frameMask[j];
    const float r39 = fr * asym;
    if (r39 != 0.0f) {
      oI[m] = 39; oV[m] = r39; ++m;
      const float dx0 = caX[j] - cai0, dx1 = caY[j] - cai1, dx2 = caZ[j] - cai2;
      float v0 = 0.0f; v0 += ri[0] * dx0; v0 += ri[3] * dx1; v0 += ri[6] * dx2;
      float v1 = 0.0f; v1 += ri[1] * dx0; v1 += ri[4] * dx1; v1 += ri[7] * dx2;
      float v2 = 0.0f; v2 += ri[2] * dx0; v2 += ri[5] * dx1; v2 += ri[8] * dx2;
      const float norm = std::sqrt(1e-6f + v0 * v0 + v1 * v1 + v2 * v2);
      const float u0 = v0 / norm * fr * asym;
      const float u1 = v1 / norm * fr * asym;
      const float u2 = v2 / norm * fr * asym;
      if (u0 != 0.0f) { oI[m] = 40; oV[m] = u0; ++m; }
      if (u1 != 0.0f) { oI[m] = 41; oV[m] = u1; ++m; }
      if (u2 != 0.0f) { oI[m] = 42; oV[m] = u2; ++m; }
    }
    const float r43 = cbmi * cbMask[j] * asym;
    if (r43 != 0.0f) { oI[m] = 43; oV[m] = r43; ++m; }
    if (cj >= 0) { oI[m] = cj; oV[m] = 1.0f; ++m; }
    if (ci >= 0) { oI[m] = ci; oV[m] = 1.0f; ++m; }
    for (int z = m; z < MAX_NZ; ++z) { oI[z] = -1; oV[z] = 0.0f; }
    if (m > tk) tk = m;
  }
  return tk;
}
#endif

// Single-pass zero-intermediate HelixFold3 sparse emitter (bit-exact with hf3Rows + sparseRows for both real & empty slots).
template <class SparseSink>
inline void sparseHf3RowsWithSink(const TemplateSlot* t, const std::vector<int>& aatype, const std::vector<float>& asymMask,
                                  int tokens, SparseSink& sink, int& K) {
  const size_t pairs = (size_t)tokens * (size_t)tokens;
  std::vector<int> colJ((size_t)tokens, -1), colI((size_t)tokens, -1);
  bool anyColJ = false, anyColI = false;
  for (int i = 0; i < tokens; ++i) {
    const int ty = aatype[i];
    if (ty >= 0 && ty < 32) {
      colJ[i] = 44 + ty;
      colI[i] = 76 + ty;
      anyColJ = true;
      anyColI = true;
    }
  }
  if (t == nullptr) {
    K = (anyColJ && anyColI) ? 2 : 1;
    sink.alloc(pairs * (size_t)K, pairs >= (size_t)262144);
    if (pairs == 0) return;
    int* ip = sink.idxPtr();
    float* vp = sink.valPtr();
    auto fillEmpty = [&](size_t lo, size_t hi, size_t) {
      for (size_t iu = lo; iu < hi; ++iu) {
        const int ci = colI[iu];
        int* idxRow = ip + iu * (size_t)tokens * (size_t)K;
        float* valRow = vp + iu * (size_t)tokens * (size_t)K;
        if (K == 2) {
          for (int j = 0; j < tokens; ++j) {
            const int cj = colJ[j];
            if (cj >= 0 && ci >= 0) {
              idxRow[(size_t)j * 2 + 0] = cj; valRow[(size_t)j * 2 + 0] = 1.0f;
              idxRow[(size_t)j * 2 + 1] = ci; valRow[(size_t)j * 2 + 1] = 1.0f;
            } else if (cj >= 0) {
              idxRow[(size_t)j * 2 + 0] = cj; valRow[(size_t)j * 2 + 0] = 1.0f;
              idxRow[(size_t)j * 2 + 1] = -1; valRow[(size_t)j * 2 + 1] = 0.0f;
            } else if (ci >= 0) {
              idxRow[(size_t)j * 2 + 0] = ci; valRow[(size_t)j * 2 + 0] = 1.0f;
              idxRow[(size_t)j * 2 + 1] = -1; valRow[(size_t)j * 2 + 1] = 0.0f;
            } else {
              idxRow[(size_t)j * 2 + 0] = -1; valRow[(size_t)j * 2 + 0] = 0.0f;
              idxRow[(size_t)j * 2 + 1] = -1; valRow[(size_t)j * 2 + 1] = 0.0f;
            }
          }
        } else {
          for (int j = 0; j < tokens; ++j) {
            const int c = colJ[j] >= 0 ? colJ[j] : ci;
            idxRow[j] = c;
            valRow[j] = c >= 0 ? 1.0f : 0.0f;
          }
        }
      }
    };
    if (pairs >= (size_t)262144) detail::parallelFor((size_t)tokens, 32, fillEmpty);
    else fillEmpty(0, (size_t)tokens, 0);
    return;
  }
  // SoA float coordinates for 8-wide AVX2 vectorization of HelixFold3 geometry.
  std::vector<float> cbX((size_t)tokens, 0.f), cbY((size_t)tokens, 0.f), cbZ((size_t)tokens, 0.f), cbMask((size_t)tokens, 0.f);
  std::vector<float> caX((size_t)tokens, 0.f), caY((size_t)tokens, 0.f), caZ((size_t)tokens, 0.f), rot((size_t)tokens * 9, 0.f);
  std::vector<float> frameMask((size_t)tokens, 0.f);
  bool allFinite = true;
  for (int token = 0; token < tokens; ++token) {
    const int geo = aatype[token] == 20 ? 0 : aatype[token];
    auto pos = [&](int slot, int axis) { return t->atomPositions[((size_t)token * NUM_DENSE + (size_t)slot) * 3 + (size_t)axis]; };
    auto msk = [&](int slot) { return t->atomMask[(size_t)token * NUM_DENSE + (size_t)slot]; };
    const int pb = pseudoBetaSlot(geo);
    cbX[token] = pos(pb, 0); cbY[token] = pos(pb, 1); cbZ[token] = pos(pb, 2);
    cbMask[token] = msk(pb) > 0 ? 1.f : 0.f;
    const auto bb = backboneSlots(geo);
    frameMask[token] = msk(bb[0]) * msk(bb[1]) * msk(bb[2]);
    float v1[3], v2[3];
    for (int x = 0; x < 3; ++x) {
      v1[x] = pos(bb[0], x) - pos(bb[1], x);
      v2[x] = pos(bb[2], x) - pos(bb[1], x);
    }
    caX[token] = pos(bb[1], 0); caY[token] = pos(bb[1], 1); caZ[token] = pos(bb[1], 2);
    const float n1 = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2] + 1e-20f);
    const float e1[3] = {v1[0] / n1, v1[1] / n1, v1[2] / n1};
    const float dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    const float u2[3] = {v2[0] - e1[0] * dot, v2[1] - e1[1] * dot, v2[2] - e1[2] * dot};
    const float n2 = std::sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2] + 1e-20f);
    const float e2[3] = {u2[0] / n2, u2[1] / n2, u2[2] / n2};
    const float e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    float* rDst = rot.data() + (size_t)token * 9;
    for (int d = 0; d < 3; ++d) { rDst[d * 3 + 0] = e1[d]; rDst[d * 3 + 1] = e2[d]; rDst[d * 3 + 2] = e3[d]; }
    if (!std::isfinite(cbX[token]) || !std::isfinite(cbY[token]) || !std::isfinite(cbZ[token]) ||
        !std::isfinite(caX[token]) || !std::isfinite(caY[token]) || !std::isfinite(caZ[token]) ||
        !std::isfinite(frameMask[token]) || !std::isfinite(cbMask[token]))
      allFinite = false;
    for (int k = 0; k < 9; ++k) if (!std::isfinite(rDst[k])) allFinite = false;
  }
  float lower[40];
  for (int k = 0; k < 39; ++k) {
    const float e = (float)(3.25 + (50.75 - 3.25) * k / 38.0);
    lower[k] = e * e;
  }
  lower[39] = 1e8f;
  constexpr int MAX_NZ = 8;
  const bool usePar = pairs >= (size_t)262144;
  sink.alloc(pairs * MAX_NZ, usePar);
  int* ip = sink.idxPtr();
  float* vp = sink.valPtr();
  K = 1;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = allFinite && templatesHasAvx2();
  const bool doStream = usePar && useAvx2 && sink.canStream32();
#endif
  auto fillRange = [&](size_t lo, size_t hi, size_t, std::atomic<int>& globalK) {
    int tk = 1;
    for (size_t iu = lo; iu < hi; ++iu) {
      const int i = (int)iu;
      int* idxRow = ip + iu * (size_t)tokens * MAX_NZ;
      float* valRow = vp + iu * (size_t)tokens * MAX_NZ;
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2) {
        const int rk = doStream
            ? sparseHf3RowAvx2<true>(i, tokens, asymMask.data() + iu * (size_t)tokens,
                                     cbX.data(), cbY.data(), cbZ.data(), caX.data(), caY.data(), caZ.data(),
                                     frameMask.data(), cbMask.data(), rot.data() + (size_t)i * 9,
                                     colJ.data(), colI[i], lower, idxRow, valRow)
            : sparseHf3RowAvx2<false>(i, tokens, asymMask.data() + iu * (size_t)tokens,
                                      cbX.data(), cbY.data(), cbZ.data(), caX.data(), caY.data(), caZ.data(),
                                      frameMask.data(), cbMask.data(), rot.data() + (size_t)i * 9,
                                      colJ.data(), colI[i], lower, idxRow, valRow);
        if (rk > tk) tk = rk;
        continue;
      }
#elif LF_TEMPLATES_ARM_NEON
      if (allFinite) {
        const int rk = sparseHf3RowNeon(i, tokens, asymMask.data() + iu * (size_t)tokens,
                                        cbX.data(), cbY.data(), cbZ.data(), caX.data(), caY.data(), caZ.data(),
                                        frameMask.data(), cbMask.data(), rot.data() + (size_t)i * 9,
                                        colJ.data(), colI[i], lower, idxRow, valRow);
        if (rk > tk) tk = rk;
        continue;
      }
#endif
      const float* asymRow = asymMask.data() + iu * (size_t)tokens;
      const float cbi0 = cbX[i], cbi1 = cbY[i], cbi2 = cbZ[i];
      const float cai0 = caX[i], cai1 = caY[i], cai2 = caZ[i];
      const float fmi = frameMask[i], cbmi = cbMask[i];
      const float* ri = rot.data() + (size_t)i * 9;
      const int ci = colI[i];
      for (int j = 0; j < tokens; ++j) {
        const size_t dst = (size_t)j * MAX_NZ;
        const float asym = asymRow[j];
        const int cj = colJ[j];
        int m = 0;
        if (allFinite && asym == 0.0f) {
          if (cj >= 0) { idxRow[dst + m] = cj; valRow[dst + m] = 1.0f; ++m; }
          if (ci >= 0) { idxRow[dst + m] = ci; valRow[dst + m] = 1.0f; ++m; }
          for (int z = m; z < MAX_NZ; ++z) { idxRow[dst + z] = -1; valRow[dst + z] = 0.0f; }
          if (m > tk) tk = m;
          continue;
        }
        const float d0 = cbi0 - cbX[j];
        const float d1 = cbi1 - cbY[j];
        const float d2c = cbi2 - cbZ[j];
        float d2 = 0.0f;
        d2 += d0 * d0; d2 += d1 * d1; d2 += d2c * d2c;
        if (asym != 0.0f && d2 > lower[0] && d2 < 1e8f) {
          int loB = 0, hiB = 38;
          while (loB < hiB) {
            const int mid = (loB + hiB + 1) >> 1;
            if (lower[mid] < d2) loB = mid;
            else hiB = mid - 1;
          }
          const float hiEdge = loB + 1 < 39 ? lower[loB + 1] : 1e8f;
          if (d2 > lower[loB] && d2 < hiEdge) {
            idxRow[dst + m] = loB; valRow[dst + m] = asym; ++m;
          }
        }
        const float fr = fmi * frameMask[j];
        const float r39 = fr * asym;
        if (r39 != 0.0f) { idxRow[dst + m] = 39; valRow[dst + m] = r39; ++m; }
        if (!allFinite || (fr != 0.0f && asym != 0.0f)) {
          const float dx0 = caX[j] - cai0;
          const float dx1 = caY[j] - cai1;
          const float dx2 = caZ[j] - cai2;
          float v0 = 0.0f; v0 += ri[0] * dx0; v0 += ri[3] * dx1; v0 += ri[6] * dx2;
          float v1 = 0.0f; v1 += ri[1] * dx0; v1 += ri[4] * dx1; v1 += ri[7] * dx2;
          float v2 = 0.0f; v2 += ri[2] * dx0; v2 += ri[5] * dx1; v2 += ri[8] * dx2;
          const float norm = std::sqrt(1e-6f + v0 * v0 + v1 * v1 + v2 * v2);
          const float u0 = v0 / norm * fr * asym;
          const float u1 = v1 / norm * fr * asym;
          const float u2 = v2 / norm * fr * asym;
          if (u0 != 0.0f) { idxRow[dst + m] = 40; valRow[dst + m] = u0; ++m; }
          if (u1 != 0.0f) { idxRow[dst + m] = 41; valRow[dst + m] = u1; ++m; }
          if (u2 != 0.0f) { idxRow[dst + m] = 42; valRow[dst + m] = u2; ++m; }
        }
        const float r43 = cbmi * cbMask[j] * asym;
        if (r43 != 0.0f) { idxRow[dst + m] = 43; valRow[dst + m] = r43; ++m; }
        if (cj >= 0) { idxRow[dst + m] = cj; valRow[dst + m] = 1.0f; ++m; }
        if (ci >= 0) { idxRow[dst + m] = ci; valRow[dst + m] = 1.0f; ++m; }
        for (int z = m; z < MAX_NZ; ++z) { idxRow[dst + z] = -1; valRow[dst + z] = 0.0f; }
        if (m > tk) tk = m;
      }
    }
#if LF_TEMPLATES_X86_AVX2 && !defined(__CUDACC__)
    if (doStream) geom_detail::streamFenceAvx2();
#endif
    int prev = globalK.load(std::memory_order_relaxed);
    while (tk > prev && !globalK.compare_exchange_weak(prev, tk, std::memory_order_relaxed)) {}
  };
  std::atomic<int> maxK{1};
  if (usePar) {
    detail::parallelFor((size_t)tokens, 32, [&](size_t lo, size_t hi, size_t tid) { fillRange(lo, hi, tid, maxK); });
  } else {
    fillRange(0, (size_t)tokens, 0, maxK);
  }
  K = maxK.load(std::memory_order_relaxed);
  sink.compact(pairs, MAX_NZ, K);
}

inline void sparseHf3Rows(const TemplateSlot* t, const std::vector<int>& aatype, const std::vector<float>& asymMask,
                          int tokens, std::vector<int>& idx, std::vector<float>& val, int& K) {
  VecSparseSink sink{idx, val};
  sparseHf3RowsWithSink(t, aatype, asymMask, tokens, sink, K);
}

// sparseTemplateFeatures over rows: K the most nonzeros any row has (at least 1), each row's (column, value) in column
// order, padding -1 / 0
inline void sparseRows(const std::function<void(size_t row, std::vector<float>& dense)>& rowAt, size_t rows, int width,
                       std::vector<int>& idx, std::vector<float>& val, int& K) {
  std::vector<float> dense(width);
  std::vector<int> nzCounts(rows);
  std::vector<int> allIdx;
  std::vector<float> allVal;
  allIdx.reserve(rows * 8);
  allVal.reserve(rows * 8);
  K = 1;
  for (size_t r = 0; r < rows; ++r) {
    std::fill(dense.begin(), dense.end(), 0.0f);
    rowAt(r, dense);
    int nz = 0;
    for (int c = 0; c < width; ++c) {
      if (dense[c] != 0.0f) {
        allIdx.push_back(c);
        allVal.push_back(dense[c]);
        ++nz;
      }
    }
    nzCounts[r] = nz;
    if (nz > K) K = nz;
  }
  idx.assign(rows * (size_t)K, -1);
  val.assign(rows * (size_t)K, 0.0f);
  size_t off = 0;
  for (size_t r = 0; r < rows; ++r) {
    int nz = nzCounts[r];
    if (nz) {
      std::memcpy(&idx[r * (size_t)K], &allIdx[off], (size_t)nz * sizeof(int));
      std::memcpy(&val[r * (size_t)K], &allVal[off], (size_t)nz * sizeof(float));
      off += (size_t)nz;
    }
  }
}

}  // namespace lf
