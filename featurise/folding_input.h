// Annotated CIF and file-backed JSON preparation for the native ports. The
// product is the existing native job dialect, never a Python/JAX Input object.
#pragma once
#include "feat_parts.h"
#include <array>
#include <cctype>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include "af2_export.h"
#include "input_files.h"
#include "input_stereo.h"
#include "af3_export.h"
#include "../structure.h"

#undef LF_INPUT_ARM_NEON
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#  define LF_INPUT_ARM_NEON 1
#  include <arm_neon.h>
#else
#  define LF_INPUT_ARM_NEON 0
#endif

namespace lf::input {
inline bool af2(const std::string& model) { return model == "af2_ptm" || model == "af2_multimer"; }
inline bool ef2(const std::string& model) { return model.rfind("esmfold2", 0) == 0; }
inline bool ef2ReadsNoAlignment(const std::string& model) {
  return model == "esmfold2_lm600m" || model == "esmfold2_lm300m";
}
inline bool isCifPath(const std::string& path) {
  std::string lower = path;
  for (auto& c : lower) c = (char)std::tolower((unsigned char)c);
  auto ends = [&](const std::string& s) { return lower.size() >= s.size() && lower.compare(lower.size() - s.size(), s.size(), s) == 0; };
  for (const char* ext : {".gz", ".zst", ".xz"}) if (ends(ext)) { lower.resize(lower.size() - std::strlen(ext)); break; }
  return ends(".cif") || ends(".mmcif");
}
inline std::string pathStem(const fs::path& path) {
  std::string name = path.filename().string(), lower = name;
  for (auto& c : lower) c = (char)std::tolower((unsigned char)c);
  for (const char* ext : {".gz", ".zst", ".xz"}) {
    const size_t n = std::strlen(ext);
    if (lower.size() > n && lower.compare(lower.size() - n, n, ext) == 0) {
      name.resize(name.size() - n);
      break;
    }
  }
  return fs::path(name).stem().string();
}
inline int parseSeedToken(const std::string& raw, const std::string& where) {
  if (raw.empty() || !std::all_of(raw.begin(), raw.end(), [](unsigned char c) { return c >= '0' && c <= '9'; }))
    throw std::runtime_error(where + " must be a whole number >= 0");
  long long v = 0;
  try { v = std::stoll(raw); } catch (...) { throw std::runtime_error(where + " is out of range"); }
  if (v < 0 || v > INT32_MAX) throw std::runtime_error(where + " must be a whole number >= 0");
  return (int)v;
}
inline std::string canonicalFamily(const std::string& port, const std::string& model) {
  if (port == "af2") return model.find("multimer") != std::string::npos ? "af2_multimer" : "af2_ptm";
  if (port == "bioemu2") return "bioemu2";
  if (port == "ef2") {
    if (model == "ef2-fast-600m") return "esmfold2_lm600m";
    if (model == "ef2-fast-300m") return "esmfold2_lm300m";
    if (model == "ef2-fast") return "esmfold2_fast";
    if (model == "ef2") return "esmfold2";
    if (model == "ef2.1-fast") return "esmfold2_1_fast";
    if (model == "ef2.1") return "esmfold2_1";
    return model;
  }
  if (model == "af3") return "alphafold3";
  if (model == "rf3") return "rosettafold3";
  if (model == "chai") return "chai1";
  if (model == "protenix_v2") return "protenix2";
  return model;
}
inline bool supportsRnaMsa(const std::string& model) {
  if (af2(model) || ef2(model) || model == "bioemu2") return false;
  const auto& D = familyFor(canonicalFamily("af3", model));
  if (D.msaFree || D.chaiMsaFeatures) return false;
  return !D.proteinOnlyMsa || D.familyMsa == "rosettafold3";
}

// prepare-input and finalize-output's --family, by the name the policies here are keyed on. Any other spelling matched
// none of them and was prepared as alphafold3, exit 0: --family=chai (af3-featurise's own alias) skipped chai1's
// one-edge-per-residue-pair refusal, --family=bioemu kept two seeds and a template, and --family=alphafold2 wrote no
// --a3m for af2-featurise, which then refused the job's own alignments. An af3-featurise alias is read as its family.
inline std::string knownFamily(const std::string& model) {
  if (af2(model) || model == "bioemu2") return model;
  for (const char* name : {"esmfold2", "esmfold2_fast", "esmfold2_1", "esmfold2_1_fast", "esmfold2_lm300m", "esmfold2_lm600m"})
    if (model == name) return model;
  std::string known = "af2_ptm, af2_multimer, bioemu2, esmfold2, esmfold2_fast, esmfold2_1, esmfold2_1_fast, "
                      "esmfold2_lm300m, esmfold2_lm600m";
  for (const auto& row : dialectRows()) known += ", " + row.name;
  for (const auto& [alias, name] : familyAliases()) if (alias == model) return name;
  for (const auto& row : dialectRows()) if (row.name == model) return model;
  throw std::runtime_error("unknown --family=" + model + "; known: " + known);
}

// RFD4 design annotations travel with predictions for downstream scoring. Only
// coordinate targets below become folding features; model controls remain explicit.
inline bool designAnnotation(const std::string& name) {
  return name.rfind("condition_", 0) == 0 || name.rfind("mask_", 0) == 0 || name.rfind("annotation_", 0) == 0;
}
inline bool knownCondition(std::string name) {
  if (name.rfind("mask_", 0) == 0) name.replace(0, 5, "condition_");
  if (rfd4p::tables::CONDITION_REGISTRY.count(name) || name == "condition_distance_2_atom") return true;
  const std::string prefix = "condition_sequence-probability-", suffix = "_1_residue";
  if (name.rfind(prefix, 0) != 0 || name.size() <= prefix.size() + suffix.size() ||
      name.substr(name.size() - suffix.size()) != suffix) return false;
  const auto token = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
  static const std::set<std::string> residues{"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","A","C","G","U","DA","DC","DG","DT"};
  return residues.count(token);
}

struct Prepared {
  Json job = object();
  // Original atoms/categories for publication. Predictor coordinates always
  // come from the native output, never from this reference.
  Block source;
};

inline std::pair<std::string, Json> controls(const Block& block) {
  auto it = block.find("folding_input");
  if (it == block.end()) return {"", object()};
  const auto& c = it->second;
  if (c.size() != 3 || !c.count("version") || !c.count("mode") || !c.count("json") ||
      c.at("version").size() != 1 || c.at("mode").size() != 1 || c.at("json").size() != 1)
    throw std::runtime_error("folding_input requires one row with version, mode and json");
  if (c.at("version")[0] != "1") throw std::runtime_error("Unsupported folding_input version; expected 1");
  const auto mode = c.at("mode")[0];
  if (mode != "json" && mode != "controls") throw std::runtime_error("folding_input mode must be controls or json");
  auto payload = json(c.at("json")[0]);
  if (!payload.isObject()) throw std::runtime_error("folding_input JSON must be an object");
  if (mode == "controls") keys(payload, {"chains", "constraints", "crosslinks", "name", "modelSeeds", "helicoContacts"}, "folding_input");
  return {mode, payload};
}

#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline bool validateMsaLineAvx2(const char* d, size_t a, size_t b, size_t& outWidth) noexcept {
  const __m256i kBiasUpper = _mm256_set1_epi8(63);    // c + 63 < -102 (signed) iff c in ['A'..'Z']
  const __m256i kBiasLower = _mm256_set1_epi8(31);    // c + 31 < -102 (signed) iff c in ['a'..'z']
  const __m256i kBiasDashDot = _mm256_set1_epi8(83);  // c + 83 < -126 (signed) iff c in {'-', '.'}
  const __m256i kLimit = _mm256_set1_epi8(-102);
  const __m256i kLimit2 = _mm256_set1_epi8(-126);
  const __m256i kDash = _mm256_set1_epi8('-');
  const __m256i kZero = _mm256_setzero_si256();
  size_t i = a;
  size_t width = 0;
  while (i + 32 <= b) {
    const size_t chunkEnd = std::min(b, i + 32 * 255);  // <=255 blocks prevents uint8 lane overflow
    __m256i sumAligned = kZero;
    __m256i allValid = _mm256_set1_epi8(-1);
    for (; i + 32 <= chunkEnd; i += 32) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)(d + i));
      const __m256i isUpper = _mm256_cmpgt_epi8(kLimit, _mm256_add_epi8(v, kBiasUpper));
      const __m256i isLower = _mm256_cmpgt_epi8(kLimit, _mm256_add_epi8(v, kBiasLower));
      const __m256i isDashDot = _mm256_cmpgt_epi8(kLimit2, _mm256_add_epi8(v, kBiasDashDot));
      const __m256i isDash = _mm256_cmpeq_epi8(v, kDash);
      const __m256i isAligned = _mm256_or_si256(isUpper, isDash);
      sumAligned = _mm256_sub_epi8(sumAligned, isAligned);
      allValid = _mm256_and_si256(allValid, _mm256_or_si256(_mm256_or_si256(isUpper, isLower), isDashDot));
    }
    if ((uint32_t)_mm256_movemask_epi8(allValid) != 0xFFFFFFFFu) { outWidth = i; return false; }
    const __m256i sad = _mm256_sad_epu8(sumAligned, kZero);
    const __m128i lo = _mm256_castsi256_si128(sad);
    const __m128i hi = _mm256_extracti128_si256(sad, 1);
    const __m128i s = _mm_add_epi64(lo, hi);
    width += (size_t)_mm_cvtsi128_si32(s) + (size_t)_mm_cvtsi128_si32(_mm_srli_si128(s, 8));
  }
  outWidth = width;
  return true;
}
#endif

inline void validateMsa(const std::string& text, size_t length, const std::string& where) {
  if (text.empty()) return;
  // 0 = insertion ('a'..'z' or Stockholm/Infernal '.'), 1 = aligned ('A'..'Z' or '-'), 2 = invalid.
  static constexpr auto kMsaCls = [] {
    std::array<uint8_t, 256> t{};
    for (size_t i = 0; i < 256; ++i) t[i] = 2;
    for (size_t c = 'a'; c <= 'z'; ++c) t[c] = 0;
    t[(unsigned char)'.'] = 0;
    for (size_t c = 'A'; c <= 'Z'; ++c) t[c] = 1;
    t[(unsigned char)'-'] = 1;
    return t;
  }();
  auto isWs = [](unsigned char c) noexcept -> bool {
    // Match trimWs even when a caller has selected a different LC_CTYPE.
    return c == ' ' || (unsigned)(c - '\t') < 5u || (c >= 0x80u && std::isspace(c));
  };
#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
  const bool useAvx2 = detail::hasAvx2();
#endif
  const char* const d = text.data();
  const size_t n = text.size();
  size_t pos = 0, row = 0, width = 0;
  auto check = [&] {
    if (row && width != length) throw std::runtime_error(where + " row " + std::to_string(row) +
        " has aligned length " + std::to_string(width) + "; expected " + std::to_string(length));
  };
  while (pos < n) {
    const char* nl = (const char*)std::memchr(d + pos, '\n', n - pos);
    const size_t lineEnd = nl ? (size_t)(nl - d) : n;
    size_t a = pos, b = lineEnd;
    pos = nl ? (lineEnd + 1) : n;
    while (a < b && isWs((unsigned char)d[a])) ++a;
    while (b > a && isWs((unsigned char)d[b - 1])) --b;
    if (a == b || d[a] == '#') continue;
    if (d[a] == '>') { check(); ++row; width = 0; }
    else {
      if (!row) throw std::runtime_error(where + " must be FASTA/A3M text beginning with >");
      uint8_t bad = 0;
      size_t i = a;
#if LF_JSON_X86_AVX2 && !defined(__CUDACC__)
      if (useAvx2 && (b - i) >= 32) {
        size_t wAdd = 0;
        if (!validateMsaLineAvx2(d, i, b, wAdd)) bad = 1;
        else {
          width += wAdd;
          i += ((b - i) & ~(size_t)31);
        }
      }
#endif
#if LF_JSON_SIMD && !defined(__CUDACC__)
      if (!bad && (b - i) >= 16) {
        const __m128i kBiasUpper = _mm_set1_epi8(63);    // c + 63 < -102 (signed) iff c in ['A'..'Z']
        const __m128i kBiasLower = _mm_set1_epi8(31);    // c + 31 < -102 (signed) iff c in ['a'..'z']
        const __m128i kBiasDashDot = _mm_set1_epi8(83);  // c + 83 < -126 (signed) iff c in {'-', '.'}
        const __m128i kLimit = _mm_set1_epi8(-102);
        const __m128i kLimit2 = _mm_set1_epi8(-126);
        const __m128i kDash = _mm_set1_epi8('-');
        const __m128i kZero = _mm_setzero_si128();
        while (i + 16 <= b) {
          const size_t chunkEnd = std::min(b, i + 16 * 255);  // <=255 blocks prevents uint8 lane overflow
          __m128i sumAligned = kZero;
          __m128i allValid = _mm_set1_epi8(-1);
          for (; i + 16 <= chunkEnd; i += 16) {
            const __m128i v = _mm_loadu_si128((const __m128i*)(d + i));
            const __m128i isUpper = _mm_cmplt_epi8(_mm_add_epi8(v, kBiasUpper), kLimit);
            const __m128i isLower = _mm_cmplt_epi8(_mm_add_epi8(v, kBiasLower), kLimit);
            const __m128i isDashDot = _mm_cmplt_epi8(_mm_add_epi8(v, kBiasDashDot), kLimit2);
            const __m128i isDash = _mm_cmpeq_epi8(v, kDash);
            const __m128i isAligned = _mm_or_si128(isUpper, isDash);
            sumAligned = _mm_sub_epi8(sumAligned, isAligned);
            allValid = _mm_and_si128(allValid, _mm_or_si128(_mm_or_si128(isUpper, isLower), isDashDot));
          }
          if (_mm_movemask_epi8(allValid) != 0xFFFF) { bad = 1; break; }
          const __m128i sad = _mm_sad_epu8(sumAligned, kZero);
          width += (size_t)_mm_cvtsi128_si32(sad) + (size_t)_mm_cvtsi128_si32(_mm_srli_si128(sad, 8));
        }
      }
#elif LF_INPUT_ARM_NEON
      if (!bad && (b - i) >= 16) {
        const uint8x16_t vA = vdupq_n_u8('A');
        const uint8x16_t va = vdupq_n_u8('a');
        const uint8x16_t vDash = vdupq_n_u8('-');
        const uint8x16_t v26 = vdupq_n_u8(26);
        const uint8x16_t v2 = vdupq_n_u8(2);
        const uint8x16_t vZero = vdupq_n_u8(0);
        const uint8x16_t vAll = vdupq_n_u8(0xFF);
        while (i + 16 <= b) {
          const size_t chunkEnd = std::min(b, i + 16 * 255);  // <=255 blocks prevents uint8 lane overflow
          uint8x16_t sumAligned = vZero;
          uint8x16_t allValid = vAll;
          for (; i + 16 <= chunkEnd; i += 16) {
            const uint8x16_t v = vld1q_u8((const uint8_t*)(d + i));
            const uint8x16_t isUpper = vcltq_u8(vsubq_u8(v, vA), v26);
            const uint8x16_t isLower = vcltq_u8(vsubq_u8(v, va), v26);
            const uint8x16_t isDash = vceqq_u8(v, vDash);
            const uint8x16_t isDashDot = vcltq_u8(vsubq_u8(v, vDash), v2);  // '-' (45) and '.' (46) are adjacent
            const uint8x16_t isAligned = vorrq_u8(isUpper, isDash);
            sumAligned = vsubq_u8(sumAligned, isAligned);
            allValid = vandq_u8(allValid, vorrq_u8(vorrq_u8(isUpper, isLower), isDashDot));
          }
          if (vminvq_u8(allValid) != 0xFF) { bad = 1; break; }
          width += (size_t)vaddlvq_u8(sumAligned);
        }
      }
#endif
      if (!bad) {
        for (; i < b; ++i) {
          const uint8_t cls = kMsaCls[(unsigned char)d[i]];
          bad |= (cls & 2u);
          width += (cls & 1u);
        }
      }
      if (bad) throw std::runtime_error(where + " contains an invalid alignment character");
    }
  }
  if (!row) throw std::runtime_error(where + " contains no alignment rows");
  check();
}

inline bool isIsoDateString(std::string_view date) {
  if (date.size() != 10 || date[4] != '-' || date[7] != '-') return false;
  for (size_t i = 0; i < date.size(); ++i)
    if (i != 4 && i != 7 && !std::isdigit((unsigned char)date[i])) return false;
  const int year = (date[0] - '0') * 1000 + (date[1] - '0') * 100 + (date[2] - '0') * 10 + (date[3] - '0');
  const int month = (date[5] - '0') * 10 + (date[6] - '0');
  const int day = (date[8] - '0') * 10 + (date[9] - '0');
  const int days[] = {0,31,28,31,30,31,30,31,31,30,31,30,31};
  return year > 0 && month >= 1 && month <= 12 && day >= 1 &&
      day <= days[month] + (month == 2 && year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
}

inline void templateDate(const Block& block, const std::string& cutoff) {
  if (cutoff.empty()) return;
  // CIF dates use ISO order, so the oldest revision is also the lexical minimum.
  if (!isIsoDateString(cutoff)) throw std::runtime_error("max-template-date must be YYYY-MM-DD");
  std::string released;
  for (const auto& field : {std::pair{"pdbx_audit_revision_history", "revision_date"},
                            std::pair{"database_PDB_rev", "date"}}) {
    const auto cat = block.find(field.first);
    if (cat == block.end() || !cat->second.count(field.second)) continue;
    for (const auto& date : cat->second.at(field.second))
      if (!absent(date) && (released.empty() || date < released)) released = date;
  }
  if (!isIsoDateString(released)) throw std::runtime_error("Template release date is unknown; cannot enforce max-template-date");
  if (released > cutoff) throw std::runtime_error("Template release date exceeds max-template-date");
}

// Zero-allocation streaming strict CIF validator & release-date scanner for template mmCIFs.
// Returns true iff the text is a strictly valid single-block CIF (matching rfd4p::cif::parseBlock(text, true));
// on any syntax error, duplicate field, or unusual construct, returns false so the caller falls back to cif(text)
// for byte-identical exception diagnostics.
inline bool tryValidateTemplateCifFast(std::string_view text, bool needDate,
                                       bool& outHasAtomSite, std::string& outMinDate) {
  outHasAtomSite = false;
  outMinDate.clear();
  const char* const d = text.data();
  const size_t n = text.size();
  size_t pos = 0;
  bool atLineStart = true;

  auto eqCI = [](const char* p, const char* target, size_t len) noexcept {
    for (size_t k = 0; k < len; ++k) {
      char c = p[k];
      if (c >= 'A' && c <= 'Z') c = (char)(c + ('a' - 'A'));
      if (c != target[k]) return false;
    }
    return true;
  };
  static constexpr uint8_t kLineCls[256] = {
    0,0,0,0,0,0,0,0, 0,1,2,0,0,2,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,4,3,0,0,0,4, 0,0,0,0,0,0,0,0,
  };
  static constexpr uint8_t kWordStop[256] = {
    0,0,0,0,0,0,0,0, 0,1,1,0,0,1,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
  };
  struct Tok {
    std::string_view sv{};
    uint8_t quoted = 0;
    uint8_t ctrl = 0;  // 0=val, 1=data_, 2=save_, 3=loop_, 4=stop_, 5=global_, 6=tag('_')
  };
  auto nextTok = [&](Tok& t, bool& ok) -> bool {
    ok = true;
    while (pos < n) {
      if (atLineStart && d[pos] == ';') {
        size_t end = pos + 1;
        bool closed = false;
        while (end < n) {
          if ((d[end] == '\n' || d[end] == '\r') && end + 1 < n) {
            size_t next = end + 1;
            if (d[end] == '\r' && next < n && d[next] == '\n') ++next;
            if (next < n && d[next] == ';') {
              t = {std::string_view(d + pos + 1, end - pos - 1), 1, 0};
              pos = next + 1;
              atLineStart = false;
              closed = true;
              break;
            }
          }
          ++end;
        }
        if (!closed) { ok = false; return false; }
        return true;
      }
      const char ch = d[pos];
      if (ch == '\n' || ch == '\r') { atLineStart = true; ++pos; continue; }
      if (ch == ' ' || ch == '\t') { atLineStart = false; ++pos; continue; }
      atLineStart = false;
      if (ch == '#') {
        const char* nl = (const char*)std::memchr(d + pos, '\n', n - pos);
        const char* cr = (const char*)std::memchr(d + pos, '\r', nl ? (size_t)(nl - (d + pos)) : (n - pos));
        if (cr) pos = (size_t)(cr - d);
        else if (nl) pos = (size_t)(nl - d);
        else pos = n;
        continue;
      }
      if (ch == '\'' || ch == '"') {
        size_t j = pos + 1;
        while (j < n) {
          const char* q = (const char*)std::memchr(d + j, ch, n - j);
          if (!q) { j = n; break; }
          j = (size_t)(q - d);
          const char nx = j + 1 < n ? d[j + 1] : ' ';
          if (nx == ' ' || nx == '\t' || nx == '\n' || nx == '\r') break;
          ++j;
        }
        if (j == n) { ok = false; return false; }
        t = {std::string_view(d + pos + 1, j - pos - 1), 1, 0};
        pos = j + 1;
        return true;
      }
      size_t j = pos + 1;
      while (j < n && kWordStop[(unsigned char)d[j]] == 0) ++j;
      const std::string_view sv(d + pos, j - pos);
      uint8_t ctrl = 0;
      if (sv[0] == '_') ctrl = 6;
      else if (sv.size() >= 5 && sv[4] == '_') {
        if (eqCI(sv.data(), "data_", 5)) ctrl = 1;
        else if (eqCI(sv.data(), "save_", 5)) ctrl = 2;
        else if (sv.size() == 5 && eqCI(sv.data(), "loop_", 5)) ctrl = 3;
        else if (sv.size() == 5 && eqCI(sv.data(), "stop_", 5)) ctrl = 4;
      } else if (sv.size() == 7 && sv[6] == '_' && eqCI(sv.data(), "global_", 7)) {
        ctrl = 5;
      }
      t = {sv, 0, ctrl};
      pos = j;
      return true;
    }
    return false;
  };
  auto updateDate = [&](std::string_view sv) {
    if (sv.empty() || sv == "." || sv == "?") return;
    if (outMinDate.empty() || sv < std::string_view(outMinDate)) outMinDate.assign(sv.data(), sv.size());
  };

  std::unordered_set<std::string> lowerHeaders;
  lowerHeaders.reserve(64);
  auto checkHdr = [&](std::string_view hv, bool& isDateField) -> bool {
    isDateField = false;
    const size_t dot = hv.find('.');
    if (dot == std::string_view::npos) return false;
    std::string low(hv.size(), '\0');
    for (size_t k = 0; k < hv.size(); ++k) {
      unsigned char c = (unsigned char)hv[k];
      if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
      low[k] = (char)c;
    }
    if (!lowerHeaders.insert(low).second) return false;
    const std::string_view cat(low.data() + 1, dot - 1);
    const std::string_view col(low.data() + dot + 1, low.size() - dot - 1);
    if (cat == "atom_site") outHasAtomSite = true;
    else if (needDate &&
             ((cat == "pdbx_audit_revision_history" && col == "revision_date") ||
              (cat == "database_pdb_rev" && col == "date"))) {
      isDateField = true;
    }
    return true;
  };

  size_t blocks = 0;
  Tok cur;
  bool lexOk = true;
  bool hasCur = nextTok(cur, lexOk);
  if (!lexOk) return false;
  while (hasCur) {
    if (!cur.quoted && cur.ctrl == 1) {
      ++blocks;
      if (blocks > 1) return false;
      hasCur = nextTok(cur, lexOk);
      if (!lexOk) return false;
      continue;
    }
    if (!blocks) return false;
    if (!cur.quoted && cur.ctrl == 3) {
      hasCur = nextTok(cur, lexOk);
      if (!lexOk) return false;
      size_t ncols = 0;
      uint64_t dateColMask = 0;
      bool hasWideDateCol = false;
      std::vector<size_t> wideDateCols;
      while (hasCur && !cur.quoted && cur.ctrl == 6) {
        bool isDate = false;
        if (!checkHdr(cur.sv, isDate)) return false;
        if (isDate) {
          if (ncols < 64) dateColMask |= (1ULL << ncols);
          else { hasWideDateCol = true; wideDateCols.push_back(ncols); }
        }
        ++ncols;
        hasCur = nextTok(cur, lexOk);
        if (!lexOk) return false;
      }
      if (!ncols) return false;
      const bool anyDate = (dateColMask != 0) || hasWideDateCol;
      size_t valCount = 0;
      while (hasCur && (cur.quoted || cur.ctrl == 0)) {
        for (size_t c = 0; c < ncols && hasCur && (cur.quoted || cur.ctrl == 0); ++c) {
          if (anyDate) {
            if (c < 64) {
              if ((dateColMask >> c) & 1ULL) updateDate(cur.sv);
            } else if (hasWideDateCol &&
                       std::find(wideDateCols.begin(), wideDateCols.end(), c) != wideDateCols.end()) {
              updateDate(cur.sv);
            }
          }
          ++valCount;
          if (c + 1 < ncols) {
            hasCur = nextTok(cur, lexOk);
            if (!lexOk) return false;
          } else {
            // Fast-path complete plain unquoted loop rows directly without string copies or allocations.
            while (!anyDate && ncols <= 64 && pos < n) {
              size_t p = pos;
              bool ls = atLineStart;
              while (p < n && (d[p] == ' ' || d[p] == '\t' || d[p] == '\r' || d[p] == '\n')) {
                if (d[p] == '\n' || d[p] == '\r') ls = true;
                ++p;
              }
              if (p >= n || !ls || d[p] == ';') break;
              const char* nl = (const char*)std::memchr(d + p, '\n', n - p);
              const size_t lineEnd = nl ? (size_t)(nl - d) : n;
              size_t q = p;
              size_t cnt = 0;
              bool plainOk = true;
              while (q < lineEnd) {
                const uint8_t cls = kLineCls[(unsigned char)d[q]];
                if (cls == 1) { ++q; continue; }
                if (cls == 2) {
                  if (q + 1 == lineEnd) { ++q; continue; }
                  plainOk = false;
                  break;
                }
                if (cls >= 3) { plainOk = false; break; }
                size_t e = q + 1;
                while (e < lineEnd && kWordStop[(unsigned char)d[e]] == 0) ++e;
                const size_t wlen = e - q;
                if (d[q] == '_' || (wlen >= 5 && d[q + 4] == '_') || (wlen == 7 && d[q + 6] == '_') || cnt >= ncols) {
                  plainOk = false;
                  break;
                }
                ++cnt;
                q = e;
              }
              if (!plainOk || cnt != ncols) break;
              valCount += ncols;
              pos = nl ? lineEnd + 1 : n;
              atLineStart = (nl != nullptr);
            }
            hasCur = nextTok(cur, lexOk);
            if (!lexOk) return false;
          }
        }
      }
      if (valCount == 0 || valCount % ncols != 0) return false;
      continue;
    }
    if (!cur.quoted && cur.ctrl == 6) {
      bool isDate = false;
      if (!checkHdr(cur.sv, isDate)) return false;
      Tok val;
      if (!nextTok(val, lexOk) || !lexOk || (!val.quoted && val.ctrl != 0)) return false;
      if (isDate) updateDate(val.sv);
      hasCur = nextTok(cur, lexOk);
      if (!lexOk) return false;
      continue;
    }
    return false;
  }
  return blocks == 1;
}

inline void resolveFileField(Json& body, const char* inlineKey, const char* pathKey, const fs::path& source,
                             bool sandboxPaths = false) {
  const auto* path = body.get(pathKey);
  if (Json::absent(path)) {
    if (path) erase(body, pathKey);
    return;
  }
  if (!Json::absent(body.get(inlineKey))) throw std::runtime_error(std::string("Use only one of ") + inlineKey + "/" + pathKey);
  const std::string raw = string(path, pathKey);
  if (raw.empty() || raw.find('\0') != std::string::npos)
    throw std::runtime_error(std::string(pathKey) + " must be a non-empty valid path");
  const fs::path p(raw);
  fs::path target;
  if (sandboxPaths) {
    if (p.is_absolute())
      throw std::runtime_error(std::string(pathKey) + " must be a relative path within the job directory");
    const fs::path baseDir = source.parent_path().empty() ? fs::current_path() : source.parent_path();
    const fs::path base = fs::weakly_canonical(baseDir);
    const fs::path resolved = fs::weakly_canonical(base / p);
    auto baseIt = base.begin(), resIt = resolved.begin();
    for (; baseIt != base.end(); ++baseIt, ++resIt) {
      if (resIt == resolved.end() || *resIt != *baseIt)
        throw std::runtime_error(std::string(pathKey) + " escapes the job directory");
    }
    if (resIt == resolved.end())
      throw std::runtime_error(std::string(pathKey) + " must point to a file within the job directory");
    target = resolved;
  } else {
    target = p.is_absolute() ? p : (source.parent_path().empty() ? p : source.parent_path() / p);
  }
  const auto text = read(target);
  field(body, inlineKey) = value(text);
  erase(body, pathKey);
}

inline void resolveJson(Json& job, const fs::path& source, const std::string& model, bool annotated = false,
                        const std::string& cutoff = "", bool sandboxPaths = false) {
  if (!job.isObject()) throw std::runtime_error("Give one JSON request object per native fold");
  if (!annotated && job.get("_bondsAreTopology"))
    throw std::runtime_error("_bondsAreTopology is reserved for structural prepare-input output");
  resolveFileField(job, "userCCD", "userCCDPath", source, sandboxPaths);
  if (const auto* ccd = job.get("userCCD"); !Json::absent(ccd)) validateCcdReferences(string(ccd, "userCCD"), annotated);
  if (const auto* nucleoCheck = job.get("nucleo"); !Json::absent(nucleoCheck)) {
    if (!nucleoCheck->isObject()) throw std::runtime_error("nucleo must be an object");
    auto& nucleo = field(job, "nucleo");
    if (const auto* rnaCheck = nucleo.get("templates"); !Json::absent(rnaCheck)) {
      if (!rnaCheck->isArray()) throw std::runtime_error("nucleo.templates must be a list");
      for (auto& one : field(nucleo, "templates").a) {
        if (!one.isObject()) throw std::runtime_error("nucleo.templates entries must be objects");
        resolveFileField(one, "text", "path", source, sandboxPaths);
      }
    }
  }
  auto& entries = field(job, "sequences");
  if (!entries.isArray() || entries.a.empty()) throw std::runtime_error("No sequences in the folding request");
  std::set<std::string> ids;
  for (auto& entry : entries.a) {
    if (!entry.isObject() || entry.o.size() != 1) throw std::runtime_error("Each sequence names exactly one chain kind");
    auto& [kind, body] = entry.o[0];
    if (!body.isObject()) throw std::runtime_error("Chain body must be an object");
    auto id = body.get("id");
    if (!id) throw std::runtime_error("Native folding requests require explicit chain IDs (AlphaFold 3 JSON dialect)");
    std::vector<Json> copies = id->isArray() ? id->a : std::vector<Json>{*id};
    if (copies.empty()) throw std::runtime_error("A chain has no IDs");
    for (const auto& c : copies) {
      const auto name = string(&c, "chain ID");
      if (name.empty() || !ids.insert(name).second) throw std::runtime_error("Empty or duplicate chain ID " + name);
    }
    if (kind != "protein" && kind != "rna" && kind != "dna" && kind != "ligand")
      throw std::runtime_error("Unsupported chain kind " + kind);
    if (kind == "ligand") continue;
    const auto sequence = string(body.get("sequence"), "sequence");
    for (const auto& pair : {std::pair{"unpairedMsa", "unpairedMsaPath"}, {"pairedMsa", "pairedMsaPath"}}) {
      resolveFileField(body, pair.first, pair.second, source, sandboxPaths);
      if (const auto* msa = body.get(pair.first)) {
        if (msa->isNull()) throw std::runtime_error(std::string(pair.first) +
            ": null requests a database search; the native resident API requires resolved A3M (or '' for no search)");
        const auto text = string(msa, pair.first);
        if (ef2ReadsNoAlignment(model) && !text.empty())
          throw std::runtime_error(model + " has no encoder for supplied MSA");
        if (kind == "rna" && !text.empty() && !supportsRnaMsa(model))
          throw std::runtime_error(model + " has no encoder for supplied RNA MSA");
        if (ef2(model) && kind != "protein" && !text.empty())
          throw std::runtime_error(model + " has no encoder for supplied " + kind + " MSA");
        validateMsa(text, sequence.size(), pair.first);
      }
    }
    if (auto* templates = body.get("templates")) {
      if (templates->isNull()) throw std::runtime_error("templates: null requests a database search; provide resolved templates (or [] for no search)");
      if (!templates->isArray()) throw std::runtime_error("templates must be a list");
      if (!templates->a.empty() && !annotatedPolicy(model).templates)
        throw std::runtime_error(model + " has no encoder for a coordinate template");
      if (af2(model) && templates->a.size() > AF2_MAX_TEMPLATES)
        throw std::runtime_error("AlphaFold 2 takes at most four template slots");
      for (auto& t : field(body, "templates").a) {
        keys(t, {"mmcif", "mmcifPath", "queryIndices", "templateIndices", "coordinateTarget"}, "template");
        resolveFileField(t, "mmcif", "mmcifPath", source, sandboxPaths);
        const auto text = string(t.get("mmcif"), "template mmcif");
        const auto* target = t.get("coordinateTarget");
        if (!Json::absent(target)) {
          if (!annotated) throw std::runtime_error("coordinateTarget is reserved for structural prepare-input output");
          if (target->kind != Json::Bool) throw std::runtime_error("coordinateTarget must be boolean");
        }
        const bool isTarget = !Json::absent(target) && target->b;
        const bool checkDate = !isTarget && !cutoff.empty();
        bool hasAtomSite = false;
        std::string minDate;
        if (tryValidateTemplateCifFast(text, checkDate, hasAtomSite, minDate)) {
          if (!hasAtomSite) throw std::runtime_error("Template has no atom sites");
          if (checkDate) {
            if (!isIsoDateString(cutoff)) throw std::runtime_error("max-template-date must be YYYY-MM-DD");
            if (!isIsoDateString(minDate))
              throw std::runtime_error("Template release date is unknown; cannot enforce max-template-date");
            if (minDate > cutoff) throw std::runtime_error("Template release date exceeds max-template-date");
          }
        } else {
          auto block = cif(text);
          if (!block.count("atom_site")) throw std::runtime_error("Template has no atom sites");
          if (!isTarget) templateDate(block, cutoff);
        }
        const auto *q = t.get("queryIndices"), *ti = t.get("templateIndices");
        // Match the common reader's AlphaFold < 3.0.4 empty-map compatibility.
        static const Json emptyIndices = array();
        if (ti && ti->isNull() && q && q->isArray() && q->a.empty()) ti = &emptyIndices;
        if (!q || !ti || !q->isArray() || !ti->isArray() || q->a.size() != ti->a.size())
          throw std::runtime_error("Template queryIndices and templateIndices must be two lists of one length");
        const size_t nMap = q->a.size();
        std::vector<uint8_t> seenQuery(sequence.size(), 0);
        std::vector<uint8_t> seenTargetSmall;
        std::unordered_set<int> seenTargetLarge;
        constexpr int kTargetBitsetLimit = 65536;
        if (nMap > 0) seenTargetSmall.assign(std::min<size_t>(nMap * 2 + 64, (size_t)kTargetBitsetLimit), 0);
        for (size_t i = 0; i < nMap; ++i) {
          const int qi = integer(q->a[i], "queryIndices"), tj = integer(ti->a[i], "templateIndices");
          if (qi >= (int)sequence.size() || seenQuery[(size_t)qi])
            throw std::runtime_error("Template mapping contains duplicate or out-of-range indices");
          seenQuery[(size_t)qi] = 1;
          if (tj < kTargetBitsetLimit) {
            if ((size_t)tj >= seenTargetSmall.size()) {
              size_t newSz = std::min<size_t>((size_t)kTargetBitsetLimit, std::max<size_t>((size_t)tj + 1, seenTargetSmall.size() * 2));
              seenTargetSmall.resize(newSz, 0);
            }
            if (seenTargetSmall[(size_t)tj])
              throw std::runtime_error("Template mapping contains duplicate or out-of-range indices");
            seenTargetSmall[(size_t)tj] = 1;
          } else if (!seenTargetLarge.insert(tj).second) {
            throw std::runtime_error("Template mapping contains duplicate or out-of-range indices");
          }
        }
      }
    }
  }
  validateTypedBonds(job);
  helicoContactsFromJob(job, model);
}

inline void expandCrosslinks(Json& job) {
  const auto* links = job.get("crosslinks");
  if (Json::absent(links) || (links->isArray() && links->a.empty())) return;
  std::vector<std::vector<JobTemplate>> templates;
  const auto parsed = jobFromJson(dump(job), &templates);
  const auto expanded = expandEntities(parsed.entities);
  std::vector<std::string> ids;
  for (bool ligands : {false, true}) for (const auto& entry : job.get("sequences")->a) {
    const auto& [kind, body] = entry.o[0];
    if ((kind == "ligand") != ligands) continue;
    const auto* id = body.get("id");
    if (id->isArray()) for (const auto& v : id->a) ids.push_back(v.s);
    else ids.push_back(id->s);
  }
  const auto originalChains = ids.size();
  std::string ccd = Json::absent(job.get("userCCD")) ? "" : job.get("userCCD")->s;
  std::set<std::string> addedCodes;
  for (size_t i = originalChains - expanded.chains.size(); i < expanded.ligands.size(); ++i) {
    const auto& ligand = expanded.ligands[i];
    size_t next = ids.size() + 1;
    std::string id;
    do { id = outputChainLabel((int)next++, {}); } while (std::find(ids.begin(), ids.end(), id) != ids.end());
    ids.push_back(id);
    Json body = object(), entry = object(), codes = array();
    codes.a.push_back(value(ligand.code)); field(body,"id")=value(id); field(body,"ccdCodes")=codes;
    field(entry,"ligand")=body; field(job,"sequences").a.push_back(entry);
    if (addedCodes.insert(ligand.code).second) {
      if (!ccd.empty() && ccd.back() != '\n') ccd += '\n';
      ccd += *crosslinkerComponent(ligand.code);
    }
  }
  const size_t oldBonds = Json::absent(job.get("bondedAtomPairs")) ? 0 : job.get("bondedAtomPairs")->a.size();
  const size_t oldCovalent = oldBonds >= expanded.coordinationBonds.size() ? oldBonds - expanded.coordinationBonds.size() : 0;
  for (const auto* key : {"bondedAtomPairs", "bondedAtomTypes", "bondedAtomOrders"})
    if (Json::absent(job.get(key))) {
      field(job,key)=array();
      if (std::string(key)!="bondedAtomPairs") field(job,key).a.assign(oldBonds,value(std::string(key)=="bondedAtomTypes"?"covale":"?"));
    }
  for (size_t i = oldCovalent; i < expanded.bonds.size(); ++i) {
    const auto& bond = expanded.bonds[i];
    Json pair = array();
    for (const auto& end : {bond.from,bond.to}) {
      Json atom = array(); atom.a={value(ids.at(end.asym)),number(end.residue),value(end.atom)}; pair.a.push_back(atom);
    }
    field(job,"bondedAtomPairs").a.push_back(pair);
    field(job,"bondedAtomTypes").a.push_back(value("covale"));
    field(job,"bondedAtomOrders").a.push_back(value("sing"));
  }
  field(job,"userCCD")=value(ccd); erase(job,"crosslinks");
  for (const auto& note : parsed.notes) fprintf(stderr,"job: %s\n",note.c_str());
}

inline std::string componentKind(const rfd4p::cif::AtomSite& a, size_t i) {
  using namespace rfd4p::tables;
  if (a.chainType[i] == CT_POLYPEPTIDE_L || a.chainType[i] == CT_POLYPEPTIDE_D || a.chainType[i] == CT_CYCLIC_PSEUDO_PEPTIDE)
    return "protein";
  if (a.chainType[i] == CT_DNA) return "dna";
  if (a.chainType[i] == CT_RNA) return "rna";
  if (a.isPolymer[i]) throw std::runtime_error("Native adapter cannot represent this polymer type: " + a.chemCompType[i]);
  return "ligand";
}

struct SourceResidue {
  std::string chain, kind, code;
  int label, author;
  std::string insertion;
  std::vector<int> atoms;
};

// Named heavy-atom graph, independent of coordinates, row order and hydrogens.
inline std::vector<std::array<std::string,4>> referenceGraph(const Block& block) {
  std::vector<std::array<std::string,4>> graph;
  std::set<std::string> heavy;
  if (!block.count("chem_comp_atom")) return graph;
  const auto& atoms = block.at("chem_comp_atom");
  for (size_t i = 0; i < atoms.at("atom_id").size(); ++i) {
    const auto element = upper(at(atoms, "type_symbol", i)), name = at(atoms, "atom_id", i);
    if (element == "H" || element == "D" || element == "T") continue;
    const auto charge = rfd4p::cif::safeFloat(at(atoms, "charge", i));
    if (!std::isfinite(charge) || !heavy.insert(name).second) return {};
    graph.push_back({"atom", name, element, std::to_string(charge)});
  }
  if (block.count("chem_comp_bond")) {
    const auto& bonds = block.at("chem_comp_bond");
    for (size_t i = 0; i < bonds.at("atom_id_1").size(); ++i) {
      const auto a = at(bonds, "atom_id_1", i), b = at(bonds, "atom_id_2", i);
      if (!heavy.count(a) || !heavy.count(b)) continue;
      const auto order = upper(at(bonds, "pdbx_aromatic_flag", i)) == "Y" ? "AROM" : upper(at(bonds, "value_order", i));
      graph.push_back({"bond", std::min(a,b), std::max(a,b), order});
    }
  }
  std::sort(graph.begin(), graph.end());
  return graph;
}

// RCSB coordinate files include complete component graphs but often no reference
// coordinates. Reuse a named dictionary entry only when every declared chemical
// field and the complete atom/bond inventory agree; never replace custom chemistry.
inline std::string structuralReference(const Block& entry, const std::string& code,
                                       const ComponentSource& source) {
  const auto& atoms = entry.at("chem_comp_atom");
  bool coordinates = false;
  for (const auto& [key, values] : atoms) {
    if (key.find("Cartn_") == std::string::npos) continue;
    for (const auto& v : values) {
      if (std::isfinite(rfd4p::cif::safeFloat(v))) { coordinates = true; break; }
    }
    if (coordinates) break;
  }
  if (coordinates) {
    // AtomWorks omits this field. Recover only missing metadata from an unchanged
    // named graph; preserve explicit unknowns and every authored coordinate.
    if (entry.at("chem_comp").count("one_letter_code")) return serialize(entry, code);
    Block completed = entry;
    std::string text;
    try { text = source.file.empty() ? ccdText(code, false) : ccdFileText(source.file, code); }
    catch (const std::runtime_error&) {} // A complete custom component needs no dictionary.
    if (!text.empty()) {
      const auto reference = cif(text);
      const auto graph = referenceGraph(entry);
      if (!graph.empty() && graph == referenceGraph(reference) && reference.count("chem_comp") &&
          reference.at("chem_comp").count("one_letter_code"))
        completed["chem_comp"]["one_letter_code"] = reference.at("chem_comp").at("one_letter_code");
    }
    return serialize(completed, code);
  }
  const auto text = source.file.empty() ? ccdText(code) : ccdFileText(source.file, code);
  const auto reference = cif(text);
  auto mismatch = [&]() { throw std::runtime_error(code + ": incomplete reference conflicts with the named CCD; provide a complete custom CCD"); };
  if (entry.count("chem_comp")) for (const auto* field : {"type", "mon_nstd_parent_comp_id", "one_letter_code", "pdbx_formal_charge"})
    if (entry.at("chem_comp").count(field) &&
        upper(at(entry.at("chem_comp"), field, 0)) != upper(at(reference.at("chem_comp"), field, 0))) mismatch();
  for (const auto* category : {"chem_comp_atom", "chem_comp_bond"}) {
    auto left = entry.find(category), right = reference.find(category);
    if (left == entry.end() || right == reference.end()) {
      if (left != entry.end() || right != reference.end()) mismatch();
      continue;
    }
    const bool atom = std::string(category) == "chem_comp_atom";
    auto key = [&](const Category& cat, size_t row) {
      if (atom) return at(cat, "atom_id", row);
      const auto a = at(cat, "atom_id_1", row), b = at(cat, "atom_id_2", row);
      return std::min(a,b) + "\n" + std::max(a,b);
    };
    std::map<std::string, size_t> rows;
    for (size_t i = 0; i < right->second.begin()->second.size(); ++i)
      if (!rows.emplace(key(right->second, i), i).second) mismatch();
    if (rows.size() != left->second.begin()->second.size()) mismatch();
    std::set<std::string> seen;
    for (size_t i = 0; i < left->second.begin()->second.size(); ++i) {
      if (!seen.insert(key(left->second, i)).second) mismatch();
      const auto found = rows.find(key(left->second, i));
      if (found == rows.end()) mismatch();
      for (const auto* field : {"type_symbol", "charge", "value_order", "pdbx_aromatic_flag",
                                "pdbx_leaving_atom_flag", "pdbx_stereo_config",
                                "pdbx_metal_coordination_flag", "pdbx_metal_pi_flag"}) {
        if (!left->second.count(field)) continue;
        const auto value = at(left->second, field, i);
        if (std::string(field) == "charge" && absent(value)) mismatch();
        if (std::string(field) == "pdbx_stereo_config" && absent(value)) continue;
        if (upper(value) != upper(at(right->second, field, found->second))) mismatch();
      }
    }
  }
  return text;
}

LF_PART_FN(4) std::vector<rfd4p::cif::Bond> structuralBonds(rfd4p::cif::AtomSite& atoms, const Block& source)
#if LF_PART_HAS(4)
{
  auto scIt = source.find("struct_conn");
  if (scIt != source.end()) {
    auto ctIt = scIt->second.find("conn_type_id");
    if (ctIt != scIt->second.end()) {
      bool hasDisulf = false;
      for (const auto& type : ctIt->second) {
        if (type == "disulf") { hasDisulf = true; break; }
      }
      if (hasDisulf) {
        // buildBonds(..., sanitize=false) only reads chem_comp_bond and struct_conn; avoid deep-copying atom_site.
        Block normalized;
        if (auto ccbIt = source.find("chem_comp_bond"); ccbIt != source.end())
          normalized.emplace("chem_comp_bond", ccbIt->second);
        auto& sc = normalized.emplace("struct_conn", scIt->second).first->second;
        for (auto& type : sc.at("conn_type_id"))
          if (type == "disulf") type = "covale";
        return rfd4p::cif::buildBonds(atoms, normalized);
      }
    }
  }
  return rfd4p::cif::buildBonds(atoms, source);
}
#else
;
#endif

// A structure given as a job folds without its waters, as stock AlphaFold 3's from_mmcif
// (include_water=False) and residue_names.WATER_TYPES have it. A JSON job that names a water as a
// ligand is a declaration and is not filtered here.
inline bool isWater(const std::string& code) { return code == "HOH" || code == "DOD"; }

inline void validateAtomIdentities(const rfd4p::cif::AtomSite& atoms, const ComponentSource& components,
                                   const std::string& model) {
  auto eqUpperCI = [](const std::string& upRef, const std::string& raw) -> bool {
    if (upRef.size() != raw.size()) return false;
    for (size_t k = 0; k < upRef.size(); ++k) {
      if ((char)std::toupper((unsigned char)raw[k]) != upRef[k]) return false;
    }
    return true;
  };
  using AtomElMap = std::unordered_map<std::string, std::string>;
  std::unordered_map<std::string, AtomElMap> refMap[2];
  const auto& standard = standardComponentTexts();
  const bool fixedLigRef = annotatedPolicy(model).fixedLigandReference;
  const AtomElMap* lastMap = nullptr;
  std::string lastCode;
  bool lastIsPoly = false;
  bool lastFixed = false;
  for (size_t i = 0; i < atoms.n; ++i) {
    if (rfd4p::links::isHydrogen(atoms.element[i])) continue; // Predictors consume heavy atoms.
    if (isWater(atoms.resName[i])) continue;                    // Dropped by structural().
    const auto& code = atoms.resName[i];
    const bool isPoly = atoms.isPolymer[i];
    const AtomElMap* atomEl = nullptr;
    if (lastMap && lastIsPoly == isPoly && code == lastCode) {
      atomEl = lastMap;
    } else {
      // Canonical polymers use fixed exporter tables; BioEmu also uses these for
      // canonical CCD ligands. All other entries follow ComponentSource precedence.
      const bool fixed = (isPoly || fixedLigRef) && standard.count(code);
      if (lastMap && lastFixed == fixed && code == lastCode) {
        atomEl = lastMap;
      } else {
        auto& byCode = refMap[fixed ? 1 : 0];
        auto it = byCode.find(code);
        if (it == byCode.end()) {
          const Component comp = fixed ? parseCcdComponent(standard.at(code)) : components.get(code);
          AtomElMap m;
          m.reserve(comp.graph.names.size() * 2 + 1);
          for (size_t k = 0; k < comp.graph.names.size(); ++k)
            m.emplace(comp.graph.names[k], upper(comp.graph.elements[k]));
          it = byCode.emplace(code, std::move(m)).first;
        }
        atomEl = &it->second;
        lastFixed = fixed;
      }
      lastMap = atomEl;
      lastCode = code;
      lastIsPoly = isPoly;
    }
    const auto found = atomEl->find(atoms.atomName[i]);
    // Subsets are valid. Do not equate reaction-dependent charges or accept an
    // alt_atom_id that the sequence/export path cannot map back to its source.
    if (found == atomEl->end() || !eqUpperCI(found->second, atoms.element[i]))
      throw std::runtime_error("atom_site chemistry at " + atoms.chainId[i] + ":" + std::to_string(atoms.resId[i]) +
          " " + code + ":" + atoms.atomName[i] + " (" + atoms.element[i] + ") conflicts with its component definition: " +
          (found == atomEl->end() ? "unknown atom name" : "element mismatch"));
  }
}

inline Prepared structural(const Block& block, const Json& control, const Args& args, const fs::path& path) {
  if (block.count("folding_residue_aliases"))
    throw std::runtime_error("Native folding cannot consume JAX-prepared residue aliases; use the original CIF");
  Prepared out; out.source = block;
  if (!block.count("atom_site")) throw std::runtime_error("A sequence-only CIF requires folding_input mode=json");
  const auto& atomSite = block.at("atom_site");
  auto atoms = rfd4p::cif::readAtomSite(block);
  if (!atoms.n) throw std::runtime_error("CIF contains no atoms in its first conformer");
  if (auto insIt = atomSite.find("pdbx_PDB_ins_code"); insIt != atomSite.end()) {
    const auto& insCol = insIt->second;
    for (auto row : atoms.selected)
      if (!absent(insCol.at(row)))
        throw std::runtime_error("Native folding cannot yet preserve residue insertion codes; use an explicitly renumbered input");
  }
  rfd4p::cif::deriveChemistry(atoms, block);
  bool observed = false;
  for (size_t i = 0; i < atoms.n; ++i) observed |= std::isfinite(atoms.x[i]) && std::isfinite(atoms.y[i]) && std::isfinite(atoms.z[i]);
  if (!observed) throw std::runtime_error("The fully unresolved input has no observed atom sites");
  // An atom-index annotation cannot survive an implicit model/altloc selection.
  bool indexed = false;
  for (const auto& [name, cols] : block) if (cols.count("idx0")) indexed = true;
  if (indexed && atoms.n != atomSite.begin()->second.size())
    throw std::runtime_error("Ambiguous atom indices after CIF model/alternate-location selection");
  for (const auto& [name, cols] : block)
    if (name.rfind("condition_", 0) == 0 && !knownCondition(name))
      throw std::runtime_error("Native folding has no encoder for " + name);
  for (const auto& [name, vals] : atomSite)
    if ((name.rfind("condition_", 0) == 0 || name.rfind("mask_", 0) == 0) && !knownCondition(name))
      throw std::runtime_error("Native folding has no encoder for " + name);

  ComponentSource components(args);
  components.annotated = true;
  std::string userCcd;
  std::unordered_set<std::string_view> needed, entities;
  const auto entIt = atomSite.find("label_entity_id");
  const std::vector<std::string>* entCol = entIt != atomSite.end() ? &entIt->second : nullptr;
  static const std::string kQmark = "?";
  std::string_view lastResName, lastEntId;
  for (size_t i = 0; i < atoms.n; ++i) if (!isWater(atoms.resName[i])) {
    const std::string_view rn = atoms.resName[i];
    if (needed.empty() || rn != lastResName) { needed.insert(rn); lastResName = rn; }
    const std::string_view eid = entCol ? std::string_view(entCol->at(atoms.selected[i])) : std::string_view(kQmark);
    if (entities.empty() || eid != lastEntId) { entities.insert(eid); lastEntId = eid; }
  }
  if (auto seqIt = block.find("entity_poly_seq"); seqIt != block.end()) {
    const auto& seq = seqIt->second;
    if (auto monIt = seq.find("mon_id"); monIt != seq.end()) {
      const auto& mons = monIt->second;
      const auto seqEntIt = seq.find("entity_id");
      const std::vector<std::string>* seqEntCol = seqEntIt != seq.end() ? &seqEntIt->second : nullptr;
      for (size_t i = 0; i < mons.size(); ++i) {
        const std::string_view eid = seqEntCol ? std::string_view(seqEntCol->at(i)) : std::string_view(kQmark);
        if (entities.count(eid)) needed.insert(mons[i]);
      }
    }
  }
  if (block.count("chem_comp")) {
    const auto& comp = block.at("chem_comp");
    if (comp.count("id")) {
      const auto& compIds = comp.at("id");
      bool anyNeeded = false;
      for (const auto& code : compIds) if (needed.count(code)) { anyNeeded = true; break; }
      if (anyNeeded) {
        static constexpr const char* kCompCats[3] = {"chem_comp", "chem_comp_atom", "chem_comp_bond"};
        static constexpr const char* kCompIdCols[3] = {"id", "comp_id", "comp_id"};
        const Category* catPtrs[3] = {nullptr, nullptr, nullptr};
        std::unordered_map<std::string_view, std::vector<size_t>> catRows[3];
        for (int ci = 0; ci < 3; ++ci) {
          auto it = block.find(kCompCats[ci]);
          if (it == block.end()) continue;
          auto idIt = it->second.find(kCompIdCols[ci]);
          if (idIt == it->second.end())
            throw std::runtime_error(std::string(kCompCats[ci]) + " lacks " + kCompIdCols[ci]);
          catPtrs[ci] = &it->second;
          const auto& ids = idIt->second;
          for (size_t i = 0; i < ids.size(); ++i)
            if (needed.count(ids[i])) catRows[ci][ids[i]].push_back(i);
        }
        for (const auto& code : compIds) {
          if (!needed.count(code)) continue;
          Block entry;
          for (int ci = 0; ci < 3; ++ci) {
            if (!catPtrs[ci]) continue;
            auto rowIt = catRows[ci].find(code);
            if (rowIt == catRows[ci].end()) continue;
            auto& dstCat = entry[kCompCats[ci]];
            const auto& rows = rowIt->second;
            for (const auto& [key, values] : *catPtrs[ci]) {
              auto& dstCol = dstCat[key];
              dstCol.reserve(rows.size());
              // catRows collects source indices in increasing order.
              if (!rows.empty() && rows.back() >= values.size())
                throw std::runtime_error(std::string(kCompCats[ci]) + "." + key + " has fewer rows than " + kCompIdCols[ci]);
              for (size_t row : rows) dstCol.push_back(values[row]);
            }
          }
          // A chem_comp identity row alone does not override a complete dictionary.
          if (entry.count("chem_comp_atom")) userCcd += structuralReference(entry, code, components);
        }
      }
    }
  }
  if (!userCcd.empty()) components.addUserCcd(userCcd);
  validateAtomIdentities(atoms, components, args.option("family", "alphafold3"));
  std::vector<SourceResidue> residues;
  std::vector<int> atomResidue(atoms.n, -1);  // -1: a dropped water
  int waters = 0;
  struct ResKey {
    std::string_view chain;
    int label;
    std::string_view ins;
    std::string_view code;
    bool operator==(const ResKey& o) const noexcept {
      return label == o.label && chain == o.chain && ins == o.ins && code == o.code;
    }
  };
  struct ResKeyHash {
    size_t operator()(const ResKey& k) const noexcept {
      size_t h = std::hash<std::string_view>{}(k.chain);
      auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
      mix(std::hash<int>{}(k.label));
      mix(std::hash<std::string_view>{}(k.ins));
      mix(std::hash<std::string_view>{}(k.code));
      return h;
    }
  };
  std::unordered_map<std::string, std::vector<int>> chainResidues;
  std::vector<std::string> chainOrder;
  std::unordered_set<ResKey, ResKeyHash> seen;
  const auto starts = rfd4p::cif::residueSegments(atoms);
  residues.reserve(starts.size());
  seen.reserve(starts.size() * 2 + 1);
  std::vector<uint8_t> resIsStdAA;
  resIsStdAA.reserve(starts.size());
  const auto& aaMap = aminoAcids();
  std::vector<int>* lastChainVec = nullptr;
  std::string_view lastChain;
  std::vector<std::string_view> resAtomNames;
  resAtomNames.reserve(32);
  std::unordered_set<std::string_view> resAtomNamesLarge;
  for (size_t r = 0; r + 1 < starts.size(); ++r) {
    const int first = starts[r];
    if (isWater(atoms.resName[first])) { ++waters; continue; }
    SourceResidue res{atoms.chainId[first], componentKind(atoms, first), atoms.resName[first],
        atoms.resId[first], atoms.authSeqId[first], atoms.insCode[first], {}};
    if (!seen.emplace(ResKey{atoms.chainId[first], res.label, atoms.insCode[first], atoms.resName[first]}).second)
      throw std::runtime_error("Noncontiguous or duplicate CIF residue identity");
    std::vector<int>* crPtr = (lastChainVec && res.chain == lastChain) ? lastChainVec : nullptr;
    if (!crPtr) {
      auto [cit, inserted] = chainResidues.emplace(res.chain, std::vector<int>{});
      crPtr = &cit->second;
      if (inserted) chainOrder.push_back(res.chain);
      lastChainVec = crPtr;
      lastChain = cit->first;
    }
    const int resIdx = (int)residues.size();
    crPtr->push_back(resIdx);
    resIsStdAA.push_back(res.kind == "protein" && aaMap.count(res.code) != 0 ? 1 : 0);
    const int end = starts[r + 1];
    const int count = end - first;
    res.atoms.reserve((size_t)count);
    if (count <= 32) {
      resAtomNames.clear();
      for (int i = first; i < end; ++i) {
        const std::string_view nm = atoms.atomName[i];
        for (std::string_view prev : resAtomNames)
          if (prev == nm) throw std::runtime_error("Duplicate atom name in CIF residue");
        resAtomNames.push_back(nm);
        res.atoms.push_back(i); atomResidue[i] = resIdx;
      }
    } else {
      resAtomNamesLarge.clear();
      resAtomNamesLarge.reserve((size_t)count * 2);
      for (int i = first; i < end; ++i) {
        if (!resAtomNamesLarge.emplace(atoms.atomName[i]).second)
          throw std::runtime_error("Duplicate atom name in CIF residue");
        res.atoms.push_back(i); atomResidue[i] = resIdx;
      }
    }
    residues.push_back(std::move(res));
  }
  if (waters) fprintf(stderr, "job: dropped %d water%s, as AlphaFold 3 does\n", waters, waters == 1 ? "" : "s");
  auto bonds = structuralBonds(atoms, block);
  // Keep typed authored edges; inferred polymer edges are also part of the
  // structural topology. Metal coordination is refused by resolveJson below.
  Json pairs = array(), orders = array(), types = array();
  const auto model = args.option("family", "alphafold3");
  const auto policy = annotatedPolicy(model);
  auto packResPair = [](int a, int b) -> uint64_t {
    return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
  };
  std::unordered_set<uint64_t> residuePairs;
  std::vector<int> position(residues.size());
  for (const auto& [chain, rs] : chainResidues)
    for (size_t i = 0; i < rs.size(); ++i) position[rs[i]] = (int)i + 1;
  for (const auto& b : bonds) {
    int l = atomResidue[b.u], r = atomResidue[b.v];
    if (l == r || l < 0 || r < 0) continue;  // within a residue, or to a dropped water
    if (policy.singleInterResidue && b.type != rfd4p::tables::BT_ANY && b.type != rfd4p::tables::BT_SINGLE)
      throw std::runtime_error(model + " supports only single inter-residue bonds");
    // These families retain standard proteins as one token per residue.
    if (policy.oneResiduePairEdge && resIsStdAA[l] && resIsStdAA[r] &&
        !residuePairs.insert(packResPair(std::min(l, r), std::max(l, r))).second)
      throw std::runtime_error(model + " cannot represent multiple atom links between residue pair " +
          residues[l].chain + ":" + std::to_string(residues[l].author) + " and " +
          residues[r].chain + ":" + std::to_string(residues[r].author) + ": they collapse onto one token bond");
    Json pair = array();
    pair.a.reserve(2);
    for (int atom : {b.u, b.v}) {
      Json end = array();
      end.a.reserve(3);
      end.a.push_back(value(atoms.chainId[atom]));
      end.a.push_back(number(position[atomResidue[atom]]));
      end.a.push_back(value(atoms.atomName[atom]));
      pair.a.push_back(std::move(end));
    }
    pairs.a.push_back(std::move(pair));
    orders.a.push_back(value(b.type == 1 ? "sing" : b.type == 2 ? "doub" : b.type == 3 ? "trip" : "?"));
    types.a.push_back(value(b.type == rfd4p::tables::BT_COORDINATION ? "metalc" : "covale"));
  }
  Json sequences = array(), numbering = object(), modelNumbers = object();
  Json byChain = control.get("chains") ? *control.get("chains") : object();
  if (!byChain.isObject()) throw std::runtime_error("folding_input chains must be an object");
  for (const auto& [chain, fields] : byChain.o) if (!chainResidues.count(chain))
    throw std::runtime_error("folding_input refers to absent chain " + chain);
  std::vector<double> coordinates(atoms.n * 3, NAN);
  std::vector<int> group(atoms.n, -1);
  auto annotation = [&](const char* name, size_t width, auto put) {
    auto it = block.find(name);
    if (it == block.end()) return;
    const auto& c = it->second;
    if (!c.count("idx0")) throw std::runtime_error(std::string(name) + " lacks idx0");
    std::vector<const std::vector<std::string>*> columns;
    for (size_t k = 0; k < width; ++k) {
      const auto key = width == 1 ? "val" : "val" + std::to_string(k);
      if (!c.count(key)) throw std::runtime_error(std::string(name) + " lacks " + key);
      if (c.at(key).size() != c.at("idx0").size())
        throw std::runtime_error(std::string(name) + ": " + key + " length differs from idx0");
      columns.push_back(&c.at(key));
    }
    std::vector<uint8_t> seenIdx(atoms.n, 0);
    const auto& idxCol = c.at("idx0");
    for (size_t row = 0; row < idxCol.size(); ++row) {
      int i = integer(number(jsNumberOf(idxCol[row])), "annotation idx0");
      if (i >= (int)atoms.n || seenIdx[i]) throw std::runtime_error("Ambiguous atom indices in coordinate annotation");
      seenIdx[i] = 1;
      for (size_t k = 0; k < width; ++k) put(i, k, (*columns[k])[row]);
    }
  };
  auto target = [](const std::string& s) -> double {
    if (absent(s) || s == "nan" || s == "NaN") return NAN;
    const double value = jsNumberOf(s);
    if (!std::isfinite(value)) throw std::runtime_error("Invalid coordinate target: " + s);
    return value;
  };
  annotation("condition_coordinate_1_atom", 3, [&](int i, int k, const std::string& s) { coordinates[3*i+k] = target(s); });
  const bool hasMaskCoord = atomSite.count("mask_coordinate_1_atom") != 0;
  // readAnnotations() takes Block by value; skip it unless it can alter coordinates or validate basepair loops.
  if (hasMaskCoord || block.count("condition_basepair_2_residue") != 0 ||
      block.count("annotation_src-atom-index_1_atom") != 0 ||
      block.count("condition_basepair-partners_1_atom") != 0) {
    const auto annotations = rfd4p::cif::readAnnotations(atoms, block, atoms.selected);
    if (hasMaskCoord) {
      auto it = annotations.floats.find("condition_coordinate_1_atom");
      if (it != annotations.floats.end()) coordinates = it->second;
    }
  }
  annotation("condition_CoordinateGroup_1_atom", 1, [&](int i, int, const std::string& s) { group[i] = integer(number(jsNumberOf(s)), "coordinate group", -1); });
  std::vector<double> internal(atoms.n * 3, NAN);
  // Saved targets and source coordinates can be in unrelated frames. Fall back
  // to the source only when the entire group has no saved coordinates.
  std::set<int> savedGroups;
  annotation("condition_InternalCoordinate_1_atom", 3, [&](int i, int k, const std::string& s) {
    internal[3*i+k] = target(s);
    if (std::isfinite(internal[3*i+k])) savedGroups.insert(group[i]);
  });
  std::map<std::string, std::set<int>> frames;
  for (size_t i = 0; i < atoms.n; ++i) {
    int finite = 0, missing = 0;
    for (int k = 0; k < 3; ++k) { finite += std::isfinite(coordinates[3*i+k]); missing += std::isnan(coordinates[3*i+k]); }
    if (finite != 3 && missing != 3) throw std::runtime_error("Partially defined coordinate annotation");
    if (!block.count("condition_CoordinateGroup_1_atom")) group[i] = finite == 3 ? 0 : -1;
    if ((group[i] == 0) != (finite == 3)) throw std::runtime_error("Coordinate group 0 must match absolute coordinate targets");
    if (group[i] <= 0) {
      for (int k = 0; k < 3; ++k) if (!std::isnan(internal[3*i+k])) throw std::runtime_error("Internal coordinates outside internal group");
    } else {
      const bool saved = savedGroups.count(group[i]);
      const double xyz[] = {atoms.x[i], atoms.y[i], atoms.z[i]};
      for (int k = 0; k < 3; ++k) {
        coordinates[3*i+k] = saved ? internal[3*i+k] : xyz[k];
        if (!std::isfinite(coordinates[3*i+k])) throw std::runtime_error("Incomplete internal coordinate targets");
      }
    }
    if (group[i] >= 0 && atomResidue[i] >= 0) frames[atoms.chainId[i]].insert(group[i]);
  }
  for (const auto& [chain, groups] : frames) if (groups.size() > 1)
    throw std::runtime_error("Chain " + chain + " has multiple independent coordinate frames");

  // Pre-index single inter-residue polymer backbone links once in O(|E|) instead of scanning all bonds per residue.
  std::unordered_set<uint64_t> proteinBackboneLinks, nucleicBackboneLinks;
  proteinBackboneLinks.reserve(residues.size());
  for (const auto& b : bonds) {
    if (b.type != 1) continue;
    const int ru = atomResidue[b.u], rv = atomResidue[b.v];
    if (ru < 0 || rv < 0 || ru == rv) continue;
    const auto& nu = atoms.atomName[b.u];
    const auto& nv = atoms.atomName[b.v];
    if (nu == "C" && nv == "N") proteinBackboneLinks.insert(packResPair(ru, rv));
    else if (nv == "C" && nu == "N") proteinBackboneLinks.insert(packResPair(rv, ru));
    else if (nu == "O3'" && nv == "P") nucleicBackboneLinks.insert(packResPair(ru, rv));
    else if (nv == "O3'" && nu == "P") nucleicBackboneLinks.insert(packResPair(rv, ru));
  }

  sequences.a.reserve(chainOrder.size());
  for (const auto& chain : chainOrder) {
    const auto& rs = chainResidues.at(chain);
    const auto& kind = residues[rs[0]].kind;
    Json body = object(), entry = object(), numbers = array(), models = array(), modifications = array(), codes = array();
    field(body, "id") = value(chain);
    std::string sequence;
    if (kind != "ligand") {
      numbers.a.reserve(rs.size());
      models.a.reserve(rs.size());
      sequence.reserve(rs.size());
    } else {
      codes.a.reserve(rs.size());
    }
    int modelIndex = 1;
    const auto& backboneLinks = (kind == "protein") ? proteinBackboneLinks : nucleicBackboneLinks;
    for (size_t p = 0; p < rs.size(); ++p) {
      const auto& r = residues[rs[p]];
      if (r.kind != kind) throw std::runtime_error("Mixed polymer kinds within chain " + chain);
      numbers.a.push_back(number(r.author));
      if (p) {
        const auto& prev = residues[rs[p-1]];
        const bool linked = backboneLinks.count(packResPair(rs[p-1], rs[p])) != 0;
        modelIndex += linked ? 1 : std::max(1, r.label - prev.label);
      }
      models.a.push_back(number(modelIndex));
      if (kind == "ligand") { codes.a.push_back(value(r.code)); continue; }
      char letter = 'X';
      bool modified = true;
      if (kind == "protein") {
        const auto aa = aaMap.find(r.code);
        if (aa != aaMap.end()) { letter = aa->second; modified = false; }
        else if (r.code == "UNK") modified = false;
      } else {
        std::string_view base = (kind == "dna" && r.code.size() == 2 && r.code[0] == 'D')
            ? std::string_view(r.code).substr(1) : std::string_view(r.code);
        letter = 'N';
        const std::string_view alphabet = (kind == "dna") ? "ACGTN" : "ACGUN";
        if (base.size() == 1 && alphabet.find(base[0]) != std::string_view::npos) {
          letter = base[0]; modified = false;
        }
      }
      if (modified) {
        auto component = components.get(r.code);
        // AtomWorks-written CCDs can omit one_letter_code and parent fields.
        // Reuse the native parent table while retaining the authored component.
        auto parent = component.parent;
        if (parent.empty() && kind == "protein" && modifiedParents().count(r.code))
          parent = modifiedParents().at(r.code);
        if (const char base = parentLetter(parent, kind)) letter = base;
        else if (component.oneLetter.size() == 1) letter = component.oneLetter[0];
        Json modification = object();
        field(modification, kind == "protein" ? "ptmType" : "modificationType") = value(r.code);
        field(modification, kind == "protein" ? "ptmPosition" : "basePosition") = number(p+1);
        modifications.a.push_back(std::move(modification));
      }
      sequence += letter;
    }
    if (kind == "ligand") field(body, "ccdCodes") = std::move(codes);
    else {
      field(body, "sequence") = value(std::move(sequence));
      field(body, "modifications") = std::move(modifications);
      if (kind != "dna") field(body, "unpairedMsa") = value("");
      if (kind == "protein") { field(body, "pairedMsa") = value(""); field(body, "templates") = array(); }
      field(numbering, chain) = std::move(numbers); field(modelNumbers, chain) = std::move(models);
    }
    if (frames.count(chain)) {
      if (kind != "protein") throw std::runtime_error("Coordinate templates select non-protein chain " + chain);
      Block templ;
      templ["entity_poly"] = {{"entity_id", {"1"}}, {"type", {"polypeptide(L)"}}};
      templ["struct_asym"] = {{"id", {chain}}, {"entity_id", {"1"}}};
      auto& seqCat = templ["entity_poly_seq"];
      auto& seqEnt = seqCat["entity_id"];
      auto& seqNum = seqCat["num"];
      auto& seqMon = seqCat["mon_id"];
      seqEnt.reserve(rs.size());
      seqNum.reserve(rs.size());
      seqMon.reserve(rs.size());
      auto& sites = templ["atom_site"];
      std::vector<std::pair<const std::vector<std::string>*, std::vector<std::string>*>> copyCols;
      copyCols.reserve(atomSite.size());
      // A single-valued item can share the category with looped columns.
      // Only rows actually selected for the template need to be present.
      const std::string* shortest = nullptr;
      size_t copyRows = 0;
      for (const auto& [col, vals] : atomSite) {
        if (col.rfind("condition_", 0) && col.rfind("mask_", 0) && col.rfind("annotation_", 0)) {
          copyCols.emplace_back(&vals, &sites[col]);
          if (!shortest || vals.size() < copyRows) { shortest = &col; copyRows = vals.size(); }
        }
      }
      auto* colLabelSeq = &sites["label_seq_id"];
      auto* colAuthSeq = &sites["auth_seq_id"];
      auto* colLabelEnt = &sites["label_entity_id"];
      auto authAtomIt = sites.find("auth_atom_id");
      auto* colAuthAtom = authAtomIt != sites.end() ? &authAtomIt->second : nullptr;
      auto* colOcc = &sites["occupancy"];
      auto* colBiso = &sites["B_iso_or_equiv"];
      auto* colCartnX = &sites["Cartn_x"];
      auto* colCartnY = &sites["Cartn_y"];
      auto* colCartnZ = &sites["Cartn_z"];
      auto setCol = [](std::vector<std::string>* dst, size_t row, const std::string& v) {
        if (dst->size() <= row) dst->resize(row + 1, "?");
        (*dst)[row] = v;
      };
      Json query = array();
      size_t emitted = 0;
      for (size_t p = 0; p < rs.size(); ++p) {
        const auto& r = residues[rs[p]];
        const std::string pStr = std::to_string(p + 1);
        seqEnt.push_back("1");
        seqNum.push_back(pStr);
        seqMon.push_back(r.code);
        bool selected = false;
        for (int atom : r.atoms) {
          if (!std::isfinite(coordinates[3*atom])) continue;
          const std::string& name = atoms.atomName[atom];
          if (name == "OXT") continue;
          const size_t sourceRow = atoms.selected[atom];
          if (shortest && sourceRow >= copyRows)
            throw std::runtime_error("atom_site." + *shortest + " has fewer rows than atom_site");
          for (const auto& [src, dst] : copyCols) dst->push_back((*src)[sourceRow]);
          const size_t row = emitted++;
          setCol(colLabelSeq, row, pStr);
          setCol(colAuthSeq, row, pStr);
          setCol(colLabelEnt, row, "1");
          if (colAuthAtom) setCol(colAuthAtom, row, name);  // the template reader prefers the author name
          setCol(colOcc, row, "1");
          setCol(colBiso, row, "0");
          setCol(colCartnX, row, dump(number(coordinates[3*atom+0])));
          setCol(colCartnY, row, dump(number(coordinates[3*atom+1])));
          setCol(colCartnZ, row, dump(number(coordinates[3*atom+2])));
          selected = true;
        }
        if (selected) query.a.push_back(number(p));
      }
      if (query.a.empty()) throw std::runtime_error("No encodable template atoms in chain " + chain);
      Json t = object();
      field(t, "mmcif") = value(serialize(templ, "coordinate_target"));
      field(t, "queryIndices") = query; field(t, "templateIndices") = std::move(query); field(t, "coordinateTarget") = boolean(true);
      field(body, "templates").a.push_back(std::move(t));
    }
    if (block.count("msa_paths_by_chain_id") && block.at("msa_paths_by_chain_id").count(chain))
      field(body, "unpairedMsaPath") = value(block.at("msa_paths_by_chain_id").at(chain).at(0)), erase(body, "unpairedMsa");
    if (const auto* fields = byChain.get(chain)) {
      std::set<std::string> allowed{"description"};
      if (kind == "protein" || kind == "rna") { allowed.insert("unpairedMsa"); allowed.insert("unpairedMsaPath"); }
      if (kind == "protein") { allowed.insert("pairedMsa"); allowed.insert("pairedMsaPath"); allowed.insert("templates"); allowed.insert("proteinContext"); }
      keys(*fields, allowed, "folding_input chain " + chain);
      if (const auto* context = fields->get("proteinContext"); !Json::absent(context)) {
        std::vector<std::string> retained;
        for (int r : rs) retained.push_back(residues[r].code);
        readProteinContext(*context, retained, chain,
                           userCcd.empty() ? std::vector<std::string>() : userCcdCodes(userCcd));
      }
      for (const auto& [key, v] : fields->o) {
        if ((key == "unpairedMsa" || key == "unpairedMsaPath") && block.count("msa_paths_by_chain_id") && block.at("msa_paths_by_chain_id").count(chain))
          throw std::runtime_error("MSA specified in two categories for chain " + chain);
        if (key == "templates" && v.isArray()) {
          for (const auto& elem : v.a)
            if (elem.isObject() && !Json::absent(elem.get("coordinateTarget")))
              throw std::runtime_error("coordinateTarget is reserved for structural prepare-input output");
        }
        if (key == "templates" && frames.count(chain) && v.isArray()) {
          auto& list = field(body, key); list.a.insert(list.a.end(), v.a.begin(), v.a.end());
        } else field(body, key) = v;
        if (key == "unpairedMsaPath") erase(body, "unpairedMsa");
        if (key == "pairedMsaPath") erase(body, "pairedMsa");
      }
    }
    field(entry, kind) = std::move(body); sequences.a.push_back(std::move(entry));
  }
  if (block.count("template_hits_by_chain_id"))
    throw std::runtime_error("Native resident API needs resolved external templates in folding_input; template-hit search files are not supported yet");
  auto& job = out.job;
  field(job, "name") = value(pathStem(path)); field(job, "dialect") = value("alphafold3"); field(job, "version") = number(4);
  field(job, "sequences") = std::move(sequences);
  field(job, "modelSeeds") = array(); field(job, "modelSeeds").a.push_back(number(0));
  field(job, "residueNumbering") = std::move(numbering); field(job, "modelResidueNumbering") = std::move(modelNumbers);
  field(job, "bondedAtomPairs") = std::move(pairs); field(job, "bondedAtomTypes") = std::move(types); field(job, "bondedAtomOrders") = std::move(orders);
  field(job, "_bondsAreTopology") = boolean(true);
  if (!userCcd.empty()) field(job, "userCCD") = value(std::move(userCcd));
  for (const auto* key : {"name", "modelSeeds", "constraints", "crosslinks", "helicoContacts"})
    if (const auto* v = control.get(key)) field(job, key) = *v;
  return out;
}

inline Prepared prepare(const fs::path& source, const Args& args) {
  const std::string text = read(source);
  Prepared result;
  const auto start = text.find_first_not_of(" \r\n\t");
  if (source.extension() == ".json" || (start != std::string::npos &&
      (text[start] == '{' || text[start] == '['))) result.job = json(text);
  else {
    const auto block = cif(text);
    const auto [mode, payload] = controls(block);
    if (mode == "json") {
      if (block.size() != 1) throw std::runtime_error("JSON-mode CIF must contain only folding_input");
      result.job = payload;
    } else result = structural(block, payload, args, source);
  }
  auto& job = result.job;
  if (args.given("name")) field(job, "name") = value(args.option("name"));
  const auto name = string(job.get("name"), "name");
  if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\\r\n") != std::string::npos)
    throw std::runtime_error("Job name must be a nonempty filename without path separators");
  const std::string family = args.option("family", "alphafold3");
  const bool multiSeedOk = !af2(family) && !ef2(family) && family != "bioemu2";
  if (args.given("seed") && args.given("seeds"))
    throw std::runtime_error("Pass either --seed or --seeds, not both");
  if (args.given("seeds")) {
    if (!multiSeedOk) throw std::runtime_error("Give one seed per native fold");
    Json list = array();
    const std::string raw = args.option("seeds");
    size_t pos = 0;
    while (true) {
      size_t comma = raw.find(',', pos);
      std::string part = raw.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      list.a.push_back(number(parseSeedToken(part, "seeds")));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    field(job, "modelSeeds") = list;
  } else if (args.given("seed")) {
    field(job, "modelSeeds") = array();
    field(job, "modelSeeds").a.push_back(number(parseSeedToken(args.option("seed"), "seed")));
  }
  auto* seeds = job.get("modelSeeds");
  if (!seeds || !seeds->isArray() || seeds->a.empty() || (!multiSeedOk && seeds->a.size() != 1))
    throw std::runtime_error("Give one seed per native fold");
  std::set<int> seenSeeds;
  for (const auto& s : seeds->a) {
    int v = integer(s, "model seed", 0);
    if (!seenSeeds.insert(v).second) throw std::runtime_error("Duplicate model seed: " + std::to_string(v));
  }
  const bool sandboxPaths = flagOnly(args, "sandbox-paths");
  // (--max-template-date= is a cutoff the caller meant to give and did not: resolveJson takes an empty cutoff for none,
  //  so every template passed whatever its release date, and the job was prepared with exit 0)
  if (args.given("max-template-date") && args.option("max-template-date").empty())
    throw std::runtime_error("max-template-date must be YYYY-MM-DD");
  resolveJson(job, source, family, !result.source.empty(), args.option("max-template-date"), sandboxPaths);
  expandCrosslinks(job);
  // A public prepared_input.cif can live elsewhere than its source. Resolve
  // external controls before publishing it, without duplicating the generated
  // coordinate template or named-crosslink expansion on a subsequent read.
  if (!result.source.empty()) {
    auto [mode, payload] = controls(result.source);
    if (payload.get("chains")) for (auto& [id, body] : field(payload,"chains").o) {
      resolveFileField(body,"unpairedMsa","unpairedMsaPath",source,sandboxPaths);
      resolveFileField(body,"pairedMsa","pairedMsaPath",source,sandboxPaths);
      if (auto* templates=body.get("templates"); templates && templates->isArray())
        for (auto& t:field(body,"templates").a) resolveFileField(t,"mmcif","mmcifPath",source,sandboxPaths);
    }
    if (!mode.empty()) result.source["folding_input"]["json"]={dump(payload)};
    if (auto it=result.source.find("msa_paths_by_chain_id"); it!=result.source.end())
      for (auto& [chain,paths]:it->second) for (auto& path:paths)
        if (fs::path(path).is_relative()) path=fs::absolute(source.parent_path()/path).string();
  }
  return result;
}
}  // namespace lf::input
