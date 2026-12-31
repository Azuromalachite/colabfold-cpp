// The PDB the native writer fills: shared/af3/structure/pdb.js toPdb over a batch, with each atom's dense slot
// as its x coordinate (the exporter's template.pdb), so the native writer knows which coordinates go where.
#pragma once
#include "feat_parts.h"
#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "featurise.h"

namespace lf {

inline std::string padStart(const std::string& s, size_t n) {
  if (s.size() >= n) return s;
  std::string out;
  out.reserve(n);
  out.append(n - s.size(), ' ');
  out.append(s);
  return out;
}
inline std::string padEnd(const std::string& s, size_t n) {
  if (s.size() >= n) return s;
  std::string out;
  out.reserve(n);
  out.append(s);
  out.append(n - s.size(), ' ');
  return out;
}
namespace pdb_detail {
inline constexpr char kDig2[201] =
    "0001020304050607080910111213141516171819202122232425262728293031323334353637383940414243444546474849"
    "5051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";

// Fast exact decimal integer formatter into a caller buffer (returns pointer past last digit).
inline char* writeUintDigits(char* dst, uint32_t v) noexcept {
  char tmp[12];
  char* q = tmp + sizeof tmp;
  while (v >= 100u) {
    const uint32_t rem = (v % 100u) * 2u;
    v /= 100u;
    q -= 2;
    q[0] = kDig2[rem];
    q[1] = kDig2[rem + 1];
  }
  if (v >= 10u) {
    const uint32_t rem = v * 2u;
    q -= 2;
    q[0] = kDig2[rem];
    q[1] = kDig2[rem + 1];
  } else {
    *--q = (char)('0' + v);
  }
  const size_t len = (size_t)((tmp + sizeof tmp) - q);
  std::memcpy(dst, q, len);
  return dst + len;
}

inline bool isAsciiSpace(char c) noexcept {
  return c == ' ' || (unsigned)(c - '\t') < 5u;
}
}  // namespace pdb_detail
// Number.prototype.toFixed: the double's EXACT decimal value rounded at `digits`, a tie going up (away from zero in
// magnitude, which is what "the larger n" means for the absolute value) - printf rounds a tie to even
inline void appendFixed(std::string& out, double v, int digits) {
  if (!std::isfinite(v)) { out += std::isnan(v) ? "NaN" : (v > 0 ? "Infinity" : "-Infinity"); return; }
  if (digits < 0 || digits > 100) throw std::out_of_range("toFixed digits out of range");
  const bool negative = v < 0;
  const double av = std::fabs(v);
  if (digits <= 6 && av < 1e10) {
    static constexpr uint64_t POW10[7] = {1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL};
    const double scaled = av * (double)POW10[digits];
    if (scaled < 1e10) {
      const uint64_t flooredI = (uint64_t)scaled;
      const double frac = scaled - (double)flooredI;
      // Fast path whenever `scaled` is safely away from a half-way tie (1 ULP <= 1.9e-6 << 1e-4).
      if (frac == 0.0 || std::fabs(frac - 0.5) > 1e-4) {
        const uint64_t rounded = flooredI + (frac >= 0.5 ? 1ULL : 0ULL);
        char buf[40];
        char* p = buf;
        if (negative) *p++ = '-';
        const uint64_t ip = rounded / POW10[digits];
        if (ip <= 0xFFFFFFFFULL) {
          p = pdb_detail::writeUintDigits(p, (uint32_t)ip);
        } else {
          auto [ptr, ec] = std::to_chars(p, buf + sizeof buf, ip);
          (void)ec;
          p = ptr;
        }
        if (digits > 0) {
          *p++ = '.';
          uint32_t fp = (uint32_t)(rounded % POW10[digits]);
          char* q = p + digits;
          int rem = digits;
          while (rem >= 2) {
            const uint32_t r2 = (fp % 100u) * 2u;
            fp /= 100u;
            q -= 2;
            q[0] = pdb_detail::kDig2[r2];
            q[1] = pdb_detail::kDig2[r2 + 1];
            rem -= 2;
          }
          if (rem) p[0] = (char)('0' + fp);
          p += digits;
        }
        out.append(buf, (size_t)(p - buf));
        return;
      }
    }
  }
  const int prec = std::max(80, digits + 1);
  const int need = snprintf(nullptr, 0, "%.*f", prec, av);
  std::string s((size_t)std::max(need, 0), '\0');
  snprintf(&s[0], s.size() + 1, "%.*f", prec, av);     // glibc prints the exact binary value
  size_t dot = s.find('.');
  std::string whole = dot == std::string::npos ? s : s.substr(0, dot);
  std::string frac = dot == std::string::npos ? std::string() : s.substr(dot + 1);
  if (frac.size() <= (size_t)digits) frac.append((size_t)digits + 1 - frac.size(), '0');
  bool up = frac[digits] >= '5';
  std::string kept = whole + frac.substr(0, digits);
  if (up) {
    int i = (int)kept.size() - 1;
    while (i >= 0) { if (kept[i] == '9') { kept[i] = '0'; --i; } else { ++kept[i]; break; } }
    if (i < 0) kept = "1" + kept;
  }
  if (negative) out.push_back('-');
  out.append(kept.data(), kept.size() - digits);
  if (digits > 0) { out.push_back('.'); out.append(kept.data() + kept.size() - digits, (size_t)digits); }
}
inline std::string toFixed(double v, int digits) {
  std::string out;
  appendFixed(out, v, digits);
  return out;
}

// shared/af3/structure/pdb.js linkLine: the LINK record joining two atom records (or their heads) - name 13-16,
// residue name 18-20, chain 22, residue number 23-26, the second end from column 43
inline std::string linkLine(const std::string& a, const std::string& b) {
  if (a.size() < 27 || b.size() < 27)
    throw std::invalid_argument("linkLine: PDB atom record shorter than 27 columns");
  auto appendEnd = [](std::string& out, const std::string& r) {
    out.append(r, 12, 4);
    out.push_back(' ');
    out.append(r, 17, 3);
    out.push_back(' ');
    out.append(r, 21, 6);
  };
  std::string out;
  out.reserve(57);
  out.append("LINK        ", 12);
  appendEnd(out, a);
  out.append(15, ' ');
  appendEnd(out, b);
  return out;
}

// shared/af3/structure/pdb.js pdbLinkRecords: LINK records for declared bonds over a PDB's own atom records, each end
// (chain letter, residue, atom) as the records spell it - BioEmu2's writer, which has no batch
struct LinkEnd { std::string chain; int residue; std::string atom; };
inline std::vector<std::string> pdbLinkRecords(const std::vector<std::string>& records,
                                               const std::vector<std::pair<LinkEnd, LinkEnd>>& bonds) {
  std::vector<std::string> lines;
  if (bonds.empty()) return lines;
  auto parseIntField = [](const std::string& r) -> int {
    const size_t avail = r.size() > 22 ? std::min<size_t>(5, r.size() - 22) : 0;
    const char* p = r.data() + (r.size() > 22 ? 22 : r.size());
    const char* e = p + avail;
    while (p < e && pdb_detail::isAsciiSpace(*p)) ++p;
    int val = 0;
    auto res = std::from_chars(p, e, val);
    if (res.ec == std::errc{}) return val;
    return std::stoi(r.substr(22, 5));
  };
  std::unordered_map<std::string, size_t> byAtom;
  byAtom.reserve(records.size() + 4);
  for (size_t idx = 0; idx < records.size(); ++idx) {
    const auto& r = records[idx];
    if (r.rfind("ATOM", 0) != 0 && r.rfind("HETATM", 0) != 0) continue;
    std::string key;
    key.reserve(16);
    if (r.size() > 21) key.push_back(r[21]);
    else key.append(r.substr(21, 1));
    key.push_back(':');
    char rbuf[16];
    const int resNum = parseIntField(r);
    auto [rp, rec] = std::to_chars(rbuf, rbuf + sizeof rbuf, resNum);
    (void)rec;
    key.append(rbuf, (size_t)(rp - rbuf));
    key.push_back(':');
    size_t na = 12, nz = std::min<size_t>(16, r.size());
    while (na < nz && pdb_detail::isAsciiSpace(r[na])) ++na;
    while (nz > na && pdb_detail::isAsciiSpace(r[nz - 1])) --nz;
    key.append(r.data() + na, nz - na);
    byAtom.emplace(std::move(key), idx);
  }
  lines.reserve(bonds.size());
  std::string keyA, keyC;
  auto fillKey = [](std::string& key, const LinkEnd& e) {
    key.clear();
    key.append(e.chain);
    key.push_back(':');
    char rbuf[16];
    auto [rp, rec] = std::to_chars(rbuf, rbuf + sizeof rbuf, e.residue);
    (void)rec;
    key.append(rbuf, (size_t)(rp - rbuf));
    key.push_back(':');
    key.append(e.atom);
  };
  for (auto& [from, to] : bonds) {
    fillKey(keyA, from);
    auto a = byAtom.find(keyA);
    if (a == byAtom.end()) continue;
    fillKey(keyC, to);
    auto c = byAtom.find(keyC);
    if (c != byAtom.end()) lines.push_back(linkLine(records[a->second], records[c->second]));
  }
  return lines;
}

// toPdb's options.links: a LINK record per declared bond both of whose ends name an atom the batch wrote, keyed by
// (asymId - 1, residue_index, atom name) as shared/af3/structure/pdb.js linkRecords keys them; first, before the atoms
// `ids`: the job's chain ids in asym order (chainIdsByAsym). A record holds one character of chain, so they name the
// chains only when every one is a single letter; otherwise (and for a --sequence input) the positional letters.
namespace pdb_detail {

inline char* writeFixedPadded8Fast(char* dst, double v) noexcept {
  if (!std::isfinite(v)) {
    const char* s = std::isnan(v) ? "NaN" : (v > 0 ? "Infinity" : "-Infinity");
    const size_t len = std::strlen(s);
    if (len < 8) { std::memset(dst, ' ', 8 - len); dst += 8 - len; }
    std::memcpy(dst, s, len);
    return dst + len;
  }
  const bool negative = v < 0;
  const double av = std::fabs(v);
  if (av < 1e7) {
    const double scaled = av * 1000.0;
    const uint64_t flooredI = (uint64_t)scaled;
    const double frac = scaled - (double)flooredI;
    if (frac == 0.0 || std::fabs(frac - 0.5) > 1e-4) {
      const uint64_t rounded = flooredI + (frac >= 0.5 ? 1ULL : 0ULL);
      uint32_t ip = (uint32_t)(rounded / 1000ULL);
      const uint32_t fp = (uint32_t)(rounded % 1000ULL);
      const uint32_t hi = fp / 100u;
      const uint32_t lo2 = (fp % 100u) * 2u;
      if (ip < 10000u && (!negative || ip < 1000u)) {
        char* p = dst + 4;
        while (ip >= 100u) {
          const uint32_t rem = (ip % 100u) * 2u;
          ip /= 100u;
          p -= 2;
          p[0] = kDig2[rem];
          p[1] = kDig2[rem + 1];
        }
        if (ip >= 10u) {
          const uint32_t rem = ip * 2u;
          p -= 2;
          p[0] = kDig2[rem];
          p[1] = kDig2[rem + 1];
        } else {
          *--p = (char)('0' + ip);
        }
        if (negative) *--p = '-';
        while (p > dst) *--p = ' ';
        dst[4] = '.';
        dst[5] = (char)('0' + hi);
        dst[6] = kDig2[lo2];
        dst[7] = kDig2[lo2 + 1];
        return dst + 8;
      }
      char* p = dst;
      if (negative) *p++ = '-';
      p = writeUintDigits(p, ip);
      p[0] = '.';
      p[1] = (char)('0' + hi);
      p[2] = kDig2[lo2];
      p[3] = kDig2[lo2 + 1];
      return p + 4;
    }
  }
  return nullptr;
}

inline void appendFixedPadded8(std::string& dst, double v) {
  char tmp[32];
  if (char* end = writeFixedPadded8Fast(tmp, v)) {
    dst.append(tmp, (size_t)(end - tmp));
    return;
  }
  std::string numBuf;
  appendFixed(numBuf, v, 3);
  if (numBuf.size() < 8) dst.append(8 - numBuf.size(), ' ');
  dst.append(numBuf);
}

inline char* writeUintPadded5(char* dst, uint32_t v) noexcept {
  char* p = dst + 5;
  while (v >= 100u) {
    const uint32_t rem = (v % 100u) * 2u;
    v /= 100u;
    p -= 2;
    p[0] = kDig2[rem];
    p[1] = kDig2[rem + 1];
  }
  if (v >= 10u) {
    const uint32_t rem = v * 2u;
    p -= 2;
    p[0] = kDig2[rem];
    p[1] = kDig2[rem + 1];
  } else {
    *--p = (char)('0' + v);
  }
  while (p > dst) *--p = ' ';
  return dst + 5;
}

// Fast exact formatting of integer template slot < 2^24 (where (float)slot is exact): "<spaces><slot>.000".
inline char* writeExactIntPadded8(char* dst, uint32_t v) noexcept {
  if (v < 10000u) {
    char* p = dst + 4;
    while (v >= 100u) {
      const uint32_t rem = (v % 100u) * 2u;
      v /= 100u;
      p -= 2;
      p[0] = kDig2[rem];
      p[1] = kDig2[rem + 1];
    }
    if (v >= 10u) {
      const uint32_t rem = v * 2u;
      p -= 2;
      p[0] = kDig2[rem];
      p[1] = kDig2[rem + 1];
    } else {
      *--p = (char)('0' + v);
    }
    while (p > dst) *--p = ' ';
    std::memcpy(dst + 4, ".000", 4);
    return dst + 8;
  }
  dst = writeUintDigits(dst, v);
  std::memcpy(dst, ".000", 4);
  return dst + 4;
}

LF_PART_FN(7) std::string buildPdbText(const Batch& b, const float* positions, size_t positionsCount, bool templateMode,
                                const std::vector<DeclaredBond>* links, const std::vector<std::string>* ids,
                                bool hf3TerminalOnly = false)
#if LF_PART_HAS(7)
{
  if (b.tokens < 0 || b.dense < 0)
    throw std::invalid_argument("pdbText: negative token or dense atom count");
  const size_t nTok = (size_t)b.tokens;
  const size_t uDense = (size_t)b.dense;
  if (nTok > 0 && uDense > 0 && nTok > std::numeric_limits<size_t>::max() / uDense)
    throw std::invalid_argument("pdbText: token * dense overflow");
  const size_t totalSlots = nTok * uDense;
  if (b.asymId.size() < nTok || b.residueIndex.size() < nTok || b.residueOfToken.size() < nTok)
    throw std::invalid_argument("pdbText: token metadata shorter than tokens");
  if (b.predDenseAtomMask.size() < totalSlots || b.refElement.size() < totalSlots)
    throw std::invalid_argument("pdbText: dense atom arrays shorter than tokens * dense");
  if (totalSlots > std::numeric_limits<size_t>::max() / 4 || b.displayAtomNameChars.size() < totalSlots * 4)
    throw std::invalid_argument("pdbText: displayAtomNameChars shorter than tokens * dense * 4");
  if (!templateMode) {
    if (totalSlots > std::numeric_limits<size_t>::max() / 3 || positionsCount < totalSlots * 3 ||
        (totalSlots > 0 && !positions))
      throw std::invalid_argument("pdbText: positions shorter than tokens * dense * 3");
  }
  static constexpr const char* THREE_LUT[256] = {
    nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
    nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
    nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
    nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
    nullptr,"ALA",nullptr,"CYS","ASP","GLU","PHE","GLY","HIS","ILE",nullptr,"LYS","LEU","MET","ASN",nullptr,
    "PRO","GLN","ARG","SER","THR",nullptr,"VAL","TRP",nullptr,"TYR",nullptr,nullptr,nullptr,nullptr,nullptr,nullptr
  };
  static const std::string CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  bool own = ids && !ids->empty();
  if (own) for (auto& id : *ids) own &= id.size() == 1;
  auto chainChar = [&](int asym) {
    if (own && asym >= 1 && asym <= (int)ids->size()) return (*ids)[asym - 1][0];
    const int m = (int)CHAINS.size();
    const long long off = (long long)asym - 1;
    return CHAINS[(size_t)(((off % m) + m) % m)];
  };
  const auto& symbols = elementSymbols();
  const size_t symCount = symbols.size();
  const std::string* symData = symbols.data();
  std::vector<const std::string*> componentOf(nTok, nullptr);
  for (auto& s : b.ligandSpans) {
    for (int k = 0; k < s.count; ++k) {
      const int64_t idx = (int64_t)s.from + k;
      if (idx >= 0 && idx < b.tokens) componentOf[(size_t)idx] = &s.code;
    }
  }
  for (auto& s : b.modifiedSpans) {
    if (!s.standard) {
      for (int k = 0; k < s.count; ++k) {
        const int64_t idx = (int64_t)s.from + k;
        if (idx >= 0 && idx < b.tokens) componentOf[(size_t)idx] = &s.code;
      }
    }
  }

  // Only index atom heads for (asym, residue) pairs referenced by a non-empty links list.
  const bool hasLinks = links != nullptr && !links->empty();
  std::unordered_set<uint64_t> linkTargets;
  std::unordered_map<std::string, std::string> headOf;     // (asym, residue, atom) -> its record's head, for the LINK records
  auto packLinkTarget = [](int asym0, int res) -> uint64_t {
    return ((uint64_t)(uint32_t)asym0 << 32) | (uint32_t)res;
  };
  if (hasLinks) {
    linkTargets.reserve(links->size() * 2 + 4);
    for (const auto& bond : *links) {
      if (!bond.from.hasAtom || bond.from.atom.empty() || !bond.to.hasAtom || bond.to.atom.empty()) continue;
      linkTargets.insert(packLinkTarget(bond.from.asym, bond.from.residue));
      linkTargets.insert(packLinkTarget(bond.to.asym, bond.to.residue));
    }
  }
  const bool collectLinks = hasLinks && !linkTargets.empty();

  const bool hasLigandsOrMod = !b.ligandSpans.empty() || !b.modifiedSpans.empty();
  std::vector<int> serialOfToken;
  if (hasLigandsOrMod) serialOfToken.assign((size_t)b.tokens, -1);
  std::unordered_map<int, std::vector<int>> slotSerialsOfToken;
  for (const auto& s : b.modifiedSpans) {
    if (s.oneToken && !s.standard && s.from >= 0 && s.from < b.tokens)
      slotSerialsOfToken.emplace(s.from, std::vector<int>((size_t)std::max(0, b.dense), -1));
  }
  std::string body;
  const size_t estAtoms = b.atomCount > 0 ? (size_t)b.atomCount : 0;
  body.reserve(estAtoms * 82 + 256);
  // Batch formatted atom lines through a stack buffer to amortize body.append overhead.
  char outBuf[16384];
  char* outPtr = outBuf;
  char* const outLim = outBuf + sizeof(outBuf) - 256;
  auto flushOut = [&]() {
    if (outPtr > outBuf) { body.append(outBuf, (size_t)(outPtr - outBuf)); outPtr = outBuf; }
  };
  int serial = 1;
  const int dense = b.dense;
  const int* dispChars = b.displayAtomNameChars.data();
  const float* predMask = b.predDenseAtomMask.data();
  const int* refElem = b.refElement.data();
  // When filtering HelixFold3 terminal atoms directly from Batch, track each polymer chain's first and last
  // emitted residue by exact asymId and sequence position rather than wrapped PDB chain letters or 4-digit labels.
  std::unordered_map<int, std::pair<int, int>> hf3PolymerSpan;
  if (hf3TerminalOnly) {
    for (int token = 0; token < b.tokens; ++token) {
      if (componentOf[token] != nullptr) continue;
      const size_t slotBase = (size_t)token * (size_t)dense;
      bool hasAtom = false;
      for (int atom = 0; atom < dense; ++atom) {
        if (predMask[slotBase + (size_t)atom]) { hasAtom = true; break; }
      }
      if (!hasAtom) continue;
      const int asym = b.asymId[token];
      const int pos = b.residueOfToken[token] >= 0 ? b.residueOfToken[token] : token;
      auto [it, inserted] = hf3PolymerSpan.emplace(asym, std::make_pair(pos, pos));
      if (!inserted) {
        if (pos < it->second.first) it->second.first = pos;
        if (pos > it->second.second) it->second.second = pos;
      }
    }
  }
  for (int token = 0; token < b.tokens; ++token) {
    const std::string* ligand = componentOf[token];
    const int residue = b.residueOfToken[token];
    char res3[3] = {' ', ' ', ' '};
    if (ligand) {
      const size_t n = std::min<size_t>(3, ligand->size());
      for (size_t k = 0; k < n; ++k) res3[k] = (*ligand)[k];
    } else {
      const std::string* kind = nullptr;
      if (residue >= 0) {
        if ((size_t)residue >= b.chainOfResidue.size())
          throw std::out_of_range("pdbText: residueOfToken exceeds chainOfResidue");
        const int chainIdx = (int)b.chainOfResidue[(size_t)residue];
        if (chainIdx < 0 || (size_t)chainIdx >= b.chainKinds.size())
          throw std::out_of_range("pdbText: chainOfResidue exceeds chainKinds");
        kind = &b.chainKinds[(size_t)chainIdx];
      }
      const char code = residue >= 0 && residue < (int)b.sequence.size() ? b.sequence[residue] : 0;
      if (kind && (*kind == "dna" || *kind == "rna") && code) {
        if (*kind == "dna") { res3[0] = ' '; res3[1] = 'D'; res3[2] = code; }
        else { res3[0] = ' '; res3[1] = ' '; res3[2] = code; }
      } else {
        const char* t3 = code ? THREE_LUT[(unsigned char)code] : nullptr;
        const char* src3 = t3 ? t3 : "UNK";
        res3[0] = src3[0]; res3[1] = src3[1]; res3[2] = src3[2];
      }
    }
    const int asym = b.asymId[token];
    const int resIdx = b.residueIndex[token];
    const char chChar = chainChar(asym);
    char rbuf[16];
    size_t rlen;
    if (resIdx >= 0) {
      rlen = (size_t)(writeUintDigits(rbuf, (uint32_t)resIdx) - rbuf);
    } else {
      auto [rptr, rec] = std::to_chars(rbuf, rbuf + sizeof rbuf, resIdx);
      (void)rec;
      rlen = (size_t)(rptr - rbuf);
    }
    char resColBuf[16];
    size_t resColLen = 0;
    if (rlen < 4) {
      const size_t lp = 4 - rlen;
      std::memset(resColBuf, ' ', lp);
      std::memcpy(resColBuf + lp, rbuf, rlen);
      std::memset(resColBuf + 4, ' ', 4);
      resColLen = 8;
    } else if (rlen < 8) {
      std::memcpy(resColBuf, rbuf, rlen);
      std::memset(resColBuf + rlen, ' ', 8 - rlen);
      resColLen = 8;
    } else {
      std::memcpy(resColBuf, rbuf, rlen);
      resColLen = rlen;
    }
    const int64_t asym0 = (int64_t)asym - 1;
    const bool wantLinkHere = collectLinks && asym0 >= INT_MIN && asym0 <= INT_MAX &&
                              linkTargets.count(packLinkTarget((int)asym0, resIdx)) != 0;
    const size_t slotBase = (size_t)token * (size_t)dense;
    auto slotIt = slotSerialsOfToken.empty() ? slotSerialsOfToken.end() : slotSerialsOfToken.find(token);
    int* tokenSlotSerials = slotIt != slotSerialsOfToken.end() ? slotIt->second.data() : nullptr;
    const bool filterHf3Here = hf3TerminalOnly && ligand == nullptr;
    int hf3MinPos = 0, hf3MaxPos = 0;
    bool hasHf3Span = false;
    if (filterHf3Here) {
      auto it = hf3PolymerSpan.find(asym);
      if (it != hf3PolymerSpan.end()) {
        hasHf3Span = true;
        hf3MinPos = it->second.first;
        hf3MaxPos = it->second.second;
      }
    }
    const int hf3Pos = residue >= 0 ? residue : token;
    for (int atom = 0; atom < dense; ++atom) {
      const size_t slot = slotBase + (size_t)atom;
      if (!predMask[slot]) continue;
      char rawName[4];
      size_t rawLen = 0;
      const int* dc = dispChars + slot * 4;
      for (int c = 0; c < 4; ++c) {
        const int code = dc[c];
        if (code > 0) rawName[rawLen++] = (char)(code + 32);
      }
      size_t na = 0, nz = rawLen;
      while (na < nz && isAsciiSpace(rawName[na])) ++na;
      while (nz > na && isAsciiSpace(rawName[nz - 1])) --nz;
      const char* namePtr = rawName + na;
      const size_t nameLen = nz - na;
      if (hasHf3Span && nameLen == 3) {
        if ((std::memcmp(namePtr, "OXT", 3) == 0 && hf3Pos != hf3MaxPos) ||
            (std::memcmp(namePtr, "OP3", 3) == 0 && hf3Pos != hf3MinPos)) {
          continue;
        }
      }
      if (ligand) {
        if (atom == 0) serialOfToken[token] = serial;
        if (tokenSlotSerials) tokenSlotSerials[atom] = serial;
      }

      const int element = refElem[slot];
      static const std::string DEFAULT_C = "C";
      const std::string& symbol = element >= 1 && (size_t)element <= symCount ? symData[element - 1] : DEFAULT_C;

      const bool stackFast = resColLen <= 16 && symbol.size() <= 4;
      if (stackFast) {
        if (outPtr >= outLim) flushOut();
        char* const lineStart = outPtr;
        char* p = outPtr;
        std::memcpy(p, ligand == nullptr ? "ATOM  " : "HETATM", 6);
        p += 6;
        p = writeUintPadded5(p, (uint32_t)(serial % 100000));
        *p++ = ' ';
        if (nameLen < 4) {
          *p++ = ' ';
          std::memcpy(p, namePtr, nameLen);
          p += nameLen;
          if (nameLen < 3) { std::memset(p, ' ', 3 - nameLen); p += 3 - nameLen; }
        } else {
          std::memcpy(p, namePtr, 4);
          p += 4;
        }
        *p++ = ' ';
        std::memcpy(p, res3, 3);
        p += 3;
        *p++ = ' ';
        *p++ = chChar;
        std::memcpy(p, resColBuf, resColLen);
        p += resColLen;
        if (wantLinkHere) {
          std::string key;
          key.reserve(24);
          key += std::to_string(asym0);
          key.push_back(':');
          key.append(rbuf, rlen);
          key.push_back(':');
          key.append(namePtr, nameLen);
          headOf.emplace(std::move(key), std::string(lineStart, (size_t)(p - lineStart)));
        }
        bool coordsDone = true;
        if (templateMode) {
          if (slot < (1u << 24)) {
            p = writeExactIntPadded8(p, (uint32_t)slot);
            std::memcpy(p, "   0.000   0.000", 16);
            p += 16;
          } else {
            coordsDone = false;
          }
        } else {
          char* p1 = writeFixedPadded8Fast(p, positions[slot * 3 + 0]);
          char* p2 = p1 ? writeFixedPadded8Fast(p1, positions[slot * 3 + 1]) : nullptr;
          char* p3 = p2 ? writeFixedPadded8Fast(p2, positions[slot * 3 + 2]) : nullptr;
          if (p3) p = p3;
          else coordsDone = false;
        }
        if (coordsDone) {
          std::memcpy(p, "  1.00  0.00          ", 22);
          p += 22;
          if (symbol.size() < 2) { std::memset(p, ' ', 2 - symbol.size()); p += 2 - symbol.size(); }
          std::memcpy(p, symbol.data(), symbol.size());
          p += symbol.size();
          *p++ = '\n';
          outPtr = p;
          ++serial;
          continue;
        }
        outPtr = p;
        flushOut();
      } else {
        flushOut();
        const size_t lineStart = body.size();
        body.append(ligand == nullptr ? "ATOM  " : "HETATM", 6);
        char sbuf[16];
        auto [sptr, sec] = std::to_chars(sbuf, sbuf + sizeof sbuf, serial % 100000);
        (void)sec;
        const size_t slen = (size_t)(sptr - sbuf);
        if (slen < 5) body.append(5 - slen, ' ');
        body.append(sbuf, slen);
        body.push_back(' ');
        if (nameLen < 4) {
          body.push_back(' ');
          body.append(namePtr, nameLen);
          if (nameLen < 3) body.append(3 - nameLen, ' ');
        } else {
          body.append(namePtr, 4);
        }
        body.push_back(' ');
        body.append(res3, 3);
        body.push_back(' ');
        body.push_back(chChar);
        body.append(resColBuf, resColLen);
        if (wantLinkHere) {
          std::string key;
          key.reserve(24);
          key += std::to_string(asym0);
          key.push_back(':');
          key.append(rbuf, rlen);
          key.push_back(':');
          key.append(namePtr, nameLen);
          headOf.emplace(std::move(key), body.substr(lineStart, body.size() - lineStart));
        }
      }
      if (templateMode) {
        appendFixedPadded8(body, (double)(float)slot);
        body.append("   0.000   0.000", 16);
      } else {
        appendFixedPadded8(body, positions[slot * 3 + 0]);
        appendFixedPadded8(body, positions[slot * 3 + 1]);
        appendFixedPadded8(body, positions[slot * 3 + 2]);
      }
      body.append("  1.00  0.00          ", 22);
      if (symbol.size() < 2) body.append(2 - symbol.size(), ' ');
      body.append(symbol);
      body.push_back('\n');
      ++serial;
    }
    if (token + 1 < b.tokens && b.asymId[token + 1] != asym) {
      if (outPtr >= outLim) flushOut();
      std::memcpy(outPtr, "TER\n", 4);
      outPtr += 4;
    }
  }
  flushOut();
  if (hasLigandsOrMod) {
    std::map<int, std::vector<int>> partners;
    auto bondsOf = [&](int from, const std::vector<CompBond>& bonds) {
      for (auto& bd : bonds) {
        const int64_t ta = (int64_t)from + (int64_t)bd.from;
        const int64_t tc = (int64_t)from + (int64_t)bd.to;
        if (ta < 0 || ta >= b.tokens || tc < 0 || tc >= b.tokens) continue;
        const int sa = serialOfToken[(size_t)ta], sc = serialOfToken[(size_t)tc];
        if (sa < 0 || sc < 0) continue;
        partners[sa].push_back(sc);
        partners[sc].push_back(sa);
      }
    };
    for (auto& s : b.ligandSpans) bondsOf(s.from, s.bonds);
    for (auto& s : b.modifiedSpans) {
      if (!s.oneToken) { bondsOf(s.from, s.bonds); continue; }
      if (s.standard || s.from < 0 || s.from >= b.tokens) continue;
      auto it = slotSerialsOfToken.find(s.from);
      if (it == slotSerialsOfToken.end()) continue;
      const auto& slotSerials = it->second;
      for (auto& bd : s.bonds) {
        if (bd.from < 0 || bd.from >= b.dense || bd.to < 0 || bd.to >= b.dense) continue;
        const int sa = slotSerials[(size_t)bd.from], sc = slotSerials[(size_t)bd.to];
        if (sa < 0 || sc < 0) continue;
        partners[sa].push_back(sc);
        partners[sc].push_back(sa);
      }
    }
    for (auto& [atom, bonded] : partners)
      for (size_t start = 0; start < bonded.size(); start += 4) {
        // (a serial is five digits: past 99,999 atoms it wraps - as every serial field here - so the columns stay where
        // readers look; mmCIF holds such a fold whole)
        if (outPtr >= outLim) flushOut();
        std::memcpy(outPtr, "CONECT", 6);
        outPtr += 6;
        outPtr = writeUintPadded5(outPtr, (uint32_t)(atom % 100000));
        for (size_t k = start; k < std::min(bonded.size(), start + 4); ++k)
          outPtr = writeUintPadded5(outPtr, (uint32_t)(bonded[k] % 100000));
        *outPtr++ = '\n';
      }
    flushOut();
  }
  body.append("END\n", 4);
  if (collectLinks && !headOf.empty()) {
    std::string prefix;
    for (auto& bond : *links) {
      if (!bond.from.hasAtom || bond.from.atom.empty() || !bond.to.hasAtom || bond.to.atom.empty()) continue;
      auto a = headOf.find(std::to_string(bond.from.asym) + ":" + std::to_string(bond.from.residue) + ":" + bond.from.atom);
      auto c = headOf.find(std::to_string(bond.to.asym) + ":" + std::to_string(bond.to.residue) + ":" + bond.to.atom);
      if (a != headOf.end() && c != headOf.end()) { prefix += linkLine(a->second, c->second); prefix.push_back('\n'); }
    }
    if (!prefix.empty()) {
      prefix.append(body);
      return prefix;
    }
  }
  return body;
}
#else
;
#endif

}  // namespace pdb_detail

inline std::string pdbText(const Batch& b, const std::vector<float>& positions,
                           const std::vector<DeclaredBond>* links = nullptr, const std::vector<std::string>* ids = nullptr) {
  return pdb_detail::buildPdbText(b, positions.data(), positions.size(), false, links, ids);
}

// the exporter's template.pdb: each atom's dense slot as its x coordinate
inline std::string pdbTemplateText(const Batch& b, const std::vector<DeclaredBond>* links = nullptr,
                                   const std::vector<std::string>* ids = nullptr, bool hf3TerminalOnly = false) {
  return pdb_detail::buildPdbText(b, nullptr, 0, true, links, ids, hf3TerminalOnly);
}

// helixfold3's written atoms: of a template.pdb's polymer (ATOM) records, an OXT only at its chain's last residue and an
// OP3 only at its first (colabfold-jax confidences.helixfold3_written_atoms: res_id min / max over the chain's polymer atoms)
inline std::string hf3WrittenAtoms(const std::string& pdb) {
  auto parseResidue = [](const char* line, size_t len) -> int {
    const size_t avail = std::min<size_t>(8, len - 22);
    const char* p = line + 22;
    const char* e = p + avail;
    while (p < e && pdb_detail::isAsciiSpace(*p)) ++p;
    int val = 0;
    auto res = std::from_chars(p, e, val);
    if (res.ec == std::errc{}) return val;
    return std::stoi(std::string(line + 22, avail));
  };
  auto isTer = [](const char* line, size_t len) -> bool {
    return len >= 3 && std::memcmp(line, "TER", 3) == 0 &&
           (len == 3 || line[3] == ' ' || line[3] == '\r');
  };
  std::unordered_map<uint64_t, std::pair<int, int>> range;   // (terSegment, chainChar) -> (min, max) polymer residue
  const char* data = pdb.data();
  const size_t total = pdb.size();
  size_t seg = 0;
  uint64_t lastKey = ~0ULL;
  std::pair<int, int>* lastRng = nullptr;
  for (size_t at = 0; at < total;) {
    const void* nl = std::memchr(data + at, '\n', total - at);
    const size_t e = nl ? (size_t)((const char*)nl - data) : total;
    const size_t len = e - at;
    if (isTer(data + at, len)) {
      ++seg;
      lastKey = ~0ULL;
      lastRng = nullptr;
    } else if (len >= 27 && std::memcmp(data + at, "ATOM  ", 6) == 0) {
      const uint64_t key = ((uint64_t)seg << 8) | (unsigned char)data[at + 21];
      const int r = parseResidue(data + at, len);
      if (key == lastKey && lastRng != nullptr) {
        if (r < lastRng->first) lastRng->first = r;
        if (r > lastRng->second) lastRng->second = r;
      } else {
        auto [it, inserted] = range.emplace(key, std::make_pair(r, r));
        if (!inserted) {
          if (r < it->second.first) it->second.first = r;
          if (r > it->second.second) it->second.second = r;
        }
        lastKey = key;
        lastRng = &it->second;
      }
    }
    at = e + 1;
  }
  std::string out;
  out.reserve(total);
  seg = 0;
  lastKey = ~0ULL;
  lastRng = nullptr;
  bool spanOpen = false;
  size_t spanStart = 0;
  for (size_t at = 0; at < total;) {
    const void* nl = std::memchr(data + at, '\n', total - at);
    const size_t e = nl ? (size_t)((const char*)nl - data) : total;
    const size_t len = e - at;
    bool drop = false;
    if (isTer(data + at, len)) {
      ++seg;
      lastKey = ~0ULL;
      lastRng = nullptr;
    } else if (len >= 27 && std::memcmp(data + at, "ATOM  ", 6) == 0) {
      const char* nm = data + at + 12;
      const bool isOxt = std::memcmp(nm, " OXT", 4) == 0;
      const bool isOp3 = !isOxt && std::memcmp(nm, " OP3", 4) == 0;
      if (isOxt || isOp3) {
        const uint64_t key = ((uint64_t)seg << 8) | (unsigned char)data[at + 21];
        if (key != lastKey || lastRng == nullptr) {
          lastRng = &range.at(key);
          lastKey = key;
        }
        const int r = parseResidue(data + at, len);
        drop = isOxt ? (r != lastRng->second) : (r != lastRng->first);
      }
    }
    const bool keep = !drop && (spanOpen || !out.empty() || len > 0);
    if (keep) {
      if (nl) {
        if (!spanOpen) { spanStart = at; spanOpen = true; }
      } else {
        if (spanOpen) { out.append(data + spanStart, at - spanStart); spanOpen = false; }
        out.append(data + at, len);
        out.push_back('\n');
      }
    } else if (spanOpen) {
      out.append(data + spanStart, at - spanStart);
      spanOpen = false;
    }
    at = e + 1;
  }
  if (spanOpen) out.append(data + spanStart, total - spanStart);
  while (out.size() >= 2 && out[out.size() - 1] == '\n' && out[out.size() - 2] == '\n') out.pop_back();
  return out;
}

}  // namespace lf
