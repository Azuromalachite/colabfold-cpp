// Shared atom records and mmCIF output for native folding backends.
#pragma once
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

// An input directory's text files that are read again after the fold (template.pdb, components.txt, chain_ids.txt), held open from before its
// tensors are read. The directory may be gone by then: the standalone featuriser's is under /dev/shm, which systemd-logind
// empties when the user's last session closes (RemoveIPC), and a missing template.pdb reads as an older exporter's input -
// every element written C, no bonds, three-letter ligand codes. An open file outlives its name. Linux; elsewhere the path
inline std::map<std::string, int>& heldFiles() { static std::map<std::string, int> held; return held; }
inline void holdFiles(const std::string& dir, const std::vector<std::string>& names) {      // (the input before this one's: let go)
#ifdef __linux__
  for (auto& [path, fd] : heldFiles()) close(fd);
  heldFiles().clear();
  for (const std::string& n : names) { int fd = open((dir + "/" + n).c_str(), O_RDONLY | O_CLOEXEC); if (fd >= 0) heldFiles()[dir + "/" + n] = fd; }
#endif
}
inline std::string heldPath(const std::string& path) {        // where to open it now
#ifdef __linux__
  auto it = heldFiles().find(path);
  if (it != heldFiles().end()) {
    const std::string at = "/proc/self/fd/" + std::to_string(it->second);
    if (access(at.c_str(), R_OK) == 0) return at;
  }
#endif
  return path;
}

struct ScoreAtom {
  size_t slot;                 // the atom's dense slot (its coordinates: x[3 * slot ..])
  std::string chain, res, name, element;
  std::string comp;            // the residue's whole CCD code (res is the PDB's three columns of it)
  int seq; char icode; bool het;
  int molecule = 0;           // 0 unknown, 1 protein, 2 DNA, 3 RNA, 4 non-polymer
};

namespace structure_detail {

inline char* writeUIntRev(char* p, uint64_t v) noexcept {
  do { *--p = (char)('0' + (v % 10)); v /= 10; } while (v != 0);
  return p;
}

inline void appendUInt(std::string& out, uint64_t v) {
  char buf[24];
  char* p = writeUIntRev(buf + sizeof(buf), v);
  out.append(p, (size_t)(buf + sizeof(buf) - p));
}

inline void appendInt(std::string& out, int64_t v) {
  char buf[25];
  char* end = buf + sizeof(buf);
  char* p;
  if (v < 0) {
    p = writeUIntRev(end, (uint64_t)(-(v + 1)) + 1ULL);
    *--p = '-';
  } else {
    p = writeUIntRev(end, (uint64_t)v);
  }
  out.append(p, (size_t)(end - p));
}

// Byte-exact equivalent of snprintf("%.3f", (double)v) for IEEE-754 floats (falls back near half-way ties or |v| > 1e6).
inline void appendFixed3(std::string& out, float fv) {
  const double dv = (double)fv;
  if (std::isfinite(dv) && dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 1000.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const uint64_t n = (uint64_t)(frac > 0.5 ? fl + 1.0 : fl);
      const uint64_t r = n % 1000ULL;
      char buf[32];
      char* end = buf + sizeof(buf);
      char* p = end;
      *--p = (char)('0' + (r % 10ULL));
      *--p = (char)('0' + ((r / 10ULL) % 10ULL));
      *--p = (char)('0' + (r / 100ULL));
      *--p = '.';
      p = writeUIntRev(p, n / 1000ULL);
      if (std::signbit(dv)) *--p = '-';
      out.append(p, (size_t)(end - p));
      return;
    }
  }
  char b[64];
  const int len = std::snprintf(b, sizeof b, "%.3f", dv);
  if (len > 0) out.append(b, std::min<size_t>((size_t)len, sizeof(b) - 1));
}

// Byte-exact equivalent of snprintf("%.2f", (double)v) for IEEE-754 floats.
inline void appendFixed2(std::string& out, float fv) {
  const double dv = (double)fv;
  if (std::isfinite(dv) && dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 100.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const uint64_t n = (uint64_t)(frac > 0.5 ? fl + 1.0 : fl);
      const uint64_t r = n % 100ULL;
      char buf[32];
      char* end = buf + sizeof(buf);
      char* p = end;
      *--p = (char)('0' + (r % 10ULL));
      *--p = (char)('0' + (r / 10ULL));
      *--p = '.';
      p = writeUIntRev(p, n / 100ULL);
      if (std::signbit(dv)) *--p = '-';
      out.append(p, (size_t)(end - p));
      return;
    }
  }
  char b[64];
  const int len = std::snprintf(b, sizeof b, "%.2f", dv);
  if (len > 0) out.append(b, std::min<size_t>((size_t)len, sizeof(b) - 1));
}

// A CIF data value, quoted when writing it bare would not read back as itself: an empty value, one
// holding whitespace, a quote or a control character, a lone `.`/`?` (CIF's nulls), a leading `_`
// `;` `$` `[` `]`, a `#` (a comment from there to the end of the line) or a reserved word. A bare
// empty value writes no token at all and silently drops a column from the row; a bare `'` opens a
// quoted string that swallows the rest of the file. (CIF 1.1 §14-15.)
// Every value this writer emits is whitespace-free once quoted, so a `'` inside single quotes is
// never followed by whitespace and so is never a closing delimiter - single quotes always suffice,
// and a value that holds whitespace as well as a quote is the only case needing the other mark.
inline bool cifReservedWordLike(std::string_view s) noexcept {
  auto eqCI = [](std::string_view a, const char* b, size_t n) {
    for (size_t k = 0; k < n; ++k) {
      char c = a[k];
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
      if (c != b[k]) return false;
    }
    return true;
  };
  const size_t n = s.size();
  if (n == 7 && eqCI(s, "global_", 7)) return true;
  if (n < 5 || s[4] != '_') return false;
  if (eqCI(s, "data_", 5) || eqCI(s, "save_", 5)) return true;
  return n == 5 && (eqCI(s, "loop_", 5) || eqCI(s, "stop_", 5));
}

// _struct_conn's atom ids have always been written inside double quotes, and a `"` inside them is
// not a closing delimiter unless whitespace follows it, so that spelling is kept - including the
// legal empty token `""` - except where the value holds whitespace or a control character.
inline void appendCifValue(std::string& out, std::string_view s);
inline void appendCifDoubleQuoted(std::string& out, std::string_view s) {
  for (char c : s) {
    const unsigned char uc = (unsigned char)c;
    if (uc <= (unsigned char)' ' || uc == 0x7f) { appendCifValue(out, s); return; }
  }
  out.push_back('"'); out.append(s.data(), s.size()); out.push_back('"');
}

inline void appendCifValue(std::string& out, std::string_view s) {
  if (s.empty()) { out.append("''", 2); return; }
  bool special = false, squote = false, dquote = false, space = false;
  for (char c : s) {
    const unsigned char uc = (unsigned char)c;
    if (uc <= (unsigned char)' ' || uc == 0x7f) { special = true; space = true; }
    else if (c == '\'') { special = true; squote = true; }
    else if (c == '"') { special = true; dquote = true; }
    else if (c == '#') special = true;
  }
  const char f = s.front();
  if (f == '_' || f == ';' || f == '$' || f == '[' || f == ']') special = true;
  if (s.size() == 1 && (f == '.' || f == '?')) special = true;
  if (!special && !cifReservedWordLike(s)) { out.append(s.data(), s.size()); return; }
  // A value holding whitespace and both marks cannot be written inline at all; the control
  // characters CIF 1.1 forbids outright stand in as '_', as the data_ name does above.
  // An apostrophe alone picks the double quote, which is what this writer already did for
  // label_atom_id and what the PDB itself writes for the ribose primes: "O5'", not 'O5''.
  // Both are legal CIF 1.1 and both round-trip through this repo's reader, but changing the
  // spelling would rewrite every nucleic-acid structure this writer emits for no gain.
  const char q = (squote && !dquote) ? '"' : '\'';
  out.push_back(q);
  for (char c : s) {
    const unsigned char uc = (unsigned char)c;
    out.push_back(uc < (unsigned char)' ' || uc == 0x7f ? '_' : (space && c == q ? '_' : c));
  }
  out.push_back(q);
}

inline constexpr uint32_t pack3Aa(char a, char b, char c) noexcept {
  return ((uint32_t)(uint8_t)a << 16) | ((uint32_t)(uint8_t)b << 8) | (uint32_t)(uint8_t)c;
}

inline char aaOneLetter(std::string_view r) noexcept {
  if (r.size() != 3) return 'X';
  switch (pack3Aa(r[0], r[1], r[2])) {
    case pack3Aa('A','L','A'): return 'A';
    case pack3Aa('A','R','G'): return 'R';
    case pack3Aa('A','S','N'): return 'N';
    case pack3Aa('A','S','P'): return 'D';
    case pack3Aa('C','Y','S'): return 'C';
    case pack3Aa('G','L','N'): return 'Q';
    case pack3Aa('G','L','U'): return 'E';
    case pack3Aa('G','L','Y'): return 'G';
    case pack3Aa('H','I','S'): return 'H';
    case pack3Aa('I','L','E'): return 'I';
    case pack3Aa('L','E','U'): return 'L';
    case pack3Aa('L','Y','S'): return 'K';
    case pack3Aa('M','E','T'): return 'M';
    case pack3Aa('P','H','E'): return 'F';
    case pack3Aa('P','R','O'): return 'P';
    case pack3Aa('S','E','R'): return 'S';
    case pack3Aa('T','H','R'): return 'T';
    case pack3Aa('T','R','P'): return 'W';
    case pack3Aa('T','Y','R'): return 'Y';
    case pack3Aa('V','A','L'): return 'V';
    default: return 'X';
  }
}

inline bool isDnaRes(std::string_view r) noexcept {
  return r.size() == 2 && r[0] == 'D' && (r[1] == 'A' || r[1] == 'C' || r[1] == 'G' || r[1] == 'T');
}

inline bool isNucleotideView(std::string_view r) noexcept {
  if (r.size() == 1) return r[0] == 'A' || r[0] == 'C' || r[0] == 'G' || r[0] == 'U';
  return isDnaRes(r);
}

struct FileGuard {
  FILE* f = nullptr;
  explicit FileGuard(FILE* fp) noexcept : f(fp) {}
  ~FileGuard() { if (f) std::fclose(f); }
  FileGuard(const FileGuard&) = delete;
  FileGuard& operator=(const FileGuard&) = delete;
  FILE* release() noexcept { FILE* t = f; f = nullptr; return t; }
};

struct LinkKey10 {
  char b[10];
  bool operator==(const LinkKey10& o) const noexcept { return std::memcmp(b, o.b, 10) == 0; }
};
struct LinkKey10Hash {
  size_t operator()(const LinkKey10& k) const noexcept {
    uint64_t lo = 0;
    uint16_t hi = 0;
    std::memcpy(&lo, k.b, 8);
    std::memcpy(&hi, k.b + 8, 2);
    uint64_t h = lo ^ ((uint64_t)hi * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (size_t)h;
  }
};

inline LinkKey10 makeLinkKey(const char* line, size_t start) noexcept {
  LinkKey10 k;
  std::memcpy(k.b, line + start, 4);
  std::memcpy(k.b + 4, line + start + 9, 6);
  return k;
}

inline std::string_view trimSpaces(const char* p, size_t len) noexcept {
  size_t a = 0, b = len;
  while (a < b && p[a] == ' ') ++a;
  while (b > a && p[b - 1] == ' ') --b;
  return std::string_view(p + a, b - a);
}

inline int parsePdbInt(const char* p, size_t len) {
  size_t a = 0;
  while (a < len && (p[a] == ' ' || p[a] == '\t')) ++a;
  if (a < len) {
    const char* s = p + a;
    if (*s == '+') {
      if (s + 1 < p + len && s[1] >= '0' && s[1] <= '9') ++s;
      else return std::stoi(std::string(p, len));
    }
    int val = 0;
    auto res = std::from_chars(s, p + len, val);
    if (res.ec == std::errc{}) return val;
  }
  return std::stoi(std::string(p, len));
}

inline float parsePdbFloat(const char* p, size_t len) {
  char buf[32];
  if (len < sizeof(buf)) {
    std::memcpy(buf, p, len);
    buf[len] = '\0';
    char* end = nullptr;
    errno = 0;
    float v = std::strtof(buf, &end);
    if (end != buf && errno == 0) return v;
  }
  return std::stof(std::string(p, len));
}

inline double parsePdbDouble(const char* p, size_t len) {
  char buf[32];
  if (len < sizeof(buf)) {
    std::memcpy(buf, p, len);
    buf[len] = '\0';
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(buf, &end);
    if (end != buf && errno == 0) return v;
  }
  return std::stod(std::string(p, len));
}

inline std::string_view trimPdbWs(const char* p, size_t len) noexcept {
  auto isWs = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  size_t a = 0, b = len;
  while (a < b && isWs(p[a])) ++a;
  while (b > a && isWs(p[b - 1])) --b;
  return std::string_view(p + a, b - a);
}

inline bool tryParsePdbDouble(const char* p, size_t len, double& value) {
  const std::string_view sv = trimPdbWs(p, len);
  if (sv.empty()) return false;
  char buf[64];
  std::string heap;
  const char* cstr = nullptr;
  if (sv.size() < sizeof(buf)) {
    std::memcpy(buf, sv.data(), sv.size());
    buf[sv.size()] = '\0';
    cstr = buf;
  } else {
    heap.assign(sv.data(), sv.size());
    cstr = heap.c_str();
  }
  errno = 0;
  char* end = nullptr;
  value = std::strtod(cstr, &end);
  return errno == 0 && end == cstr + sv.size() && std::isfinite(value);
}

inline bool tryParsePdbInt(const char* p, size_t len, int& value) {
  const std::string_view sv = trimPdbWs(p, len);
  if (sv.empty()) return false;
  const char* s = sv.data();
  const char* e = s + sv.size();
  const char* fcStart = (sv.size() > 1 && s[0] == '+' && s[1] >= '0' && s[1] <= '9') ? s + 1 : s;
  int iv = 0;
  auto res = std::from_chars(fcStart, e, iv);
  if (res.ec == std::errc{} && res.ptr == e) {
    value = iv;
    return true;
  }
  char buf[64];
  std::string heap;
  const char* cstr = nullptr;
  if (sv.size() < sizeof(buf)) {
    std::memcpy(buf, s, sv.size());
    buf[sv.size()] = '\0';
    cstr = buf;
  } else {
    heap.assign(s, sv.size());
    cstr = heap.c_str();
  }
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(cstr, &end, 10);
  if (errno != 0 || end != cstr + sv.size() || v < INT_MIN || v > INT_MAX) return false;
  value = (int)v;
  return true;
}

}  // namespace structure_detail

// The atoms as the PDB writes them: template.pdb's records when the exporter wrote one, else the
// batch's own (writePdb's fallback)
// A PDB's records: the slot from the x column (template.pdb), or (coords given) each record's own
// coordinates, its slot its index
inline std::vector<ScoreAtom> pdbAtoms(std::istream& in, std::vector<float>* coords, bool singleModel = false) {
  std::vector<ScoreAtom> out;
  std::vector<std::pair<char, double>> alts;           // each record's altLoc and occupancy
  bool anyAlt = false;
  std::string line;
  bool seenModel = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const char* d = line.data();
    const size_t len = line.size();
    if (singleModel && len >= 6 && std::memcmp(d, "MODEL ", 6) == 0) {
      if (seenModel) throw std::runtime_error("multiple MODEL records: split the PDB before scoring");
      seenModel = true;
    }
    if (!singleModel && !out.empty() && len >= 6 && std::memcmp(d, "ENDMDL", 6) == 0) break;
    if (len < 54) continue;
    const bool isAtom = std::memcmp(d, "ATOM  ", 6) == 0;
    const bool isHet = !isAtom && std::memcmp(d, "HETATM", 6) == 0;
    if (!isAtom && !isHet) continue;
    ScoreAtom a;
    float xyz[3] = {0.f, 0.f, 0.f};
    if (coords) {
      bool ok = true;
      for (int k = 0; k < 3; ++k) {
        double v = 0.0;
        if (!structure_detail::tryParsePdbDouble(d + 30 + 8 * k, 8, v) || !std::isfinite((float)v)) { ok = false; break; }
        xyz[k] = (float)v;
      }
      if (!ok) continue;
      a.slot = out.size();
    } else {
      double raw = 0.0;
      if (!structure_detail::tryParsePdbDouble(d + 30, 8, raw) || raw < 0.0 || raw >= 4503599627370496.0)
        throw std::runtime_error("PDB template atom has invalid slot index");
      const long long slot = std::llround(raw);
      if (slot < 0) throw std::runtime_error("PDB template atom has negative slot index");
      a.slot = (size_t)slot;
    }
    int seq = 0;
    const bool digitIcode = d[26] >= '0' && d[26] <= '9';
    if (!structure_detail::tryParsePdbInt(d + 22, digitIcode ? 5 : 4, seq)) {
      if (coords) continue;
      throw std::runtime_error("PDB template atom has invalid residue sequence number");
    }
    a.het = isHet;
    auto nm = structure_detail::trimPdbWs(d + 12, 4);
    a.name.assign(nm.data(), nm.size());
    auto rs = structure_detail::trimPdbWs(d + 17, 3);
    a.res.assign(rs.data(), rs.size());
    a.comp = a.res;
    a.chain.assign(d + 21, 1);
    a.seq = seq;      // (from residue 10,000 on, the insertion code's column holds a digit: pdb.h)
    a.icode = digitIcode ? ' ' : d[26];
    // (to the line's end, not columns 77-78: template.pdb's x holds the atom's slot, and from slot 10,000 on it is nine
    // characters in an eight-character field - every column after it one to the right, so a chlorine read " C" and was
    // written to the mmCIF as carbon; a one-letter element read blank and fell back to its name's first letter)
    if (len > 76) {
      auto el = structure_detail::trimPdbWs(d + 76, len - 76);
      a.element.assign(el.data(), el.size());
    }
    if (coords) for (int k = 0; k < 3; ++k) coords->push_back(xyz[k]);
    double occ = 1.0;
    if (len > 54) {
      const size_t occLen = std::min<size_t>(6, len - 54);
      if (!structure_detail::trimPdbWs(d + 54, occLen).empty()) {
        double parsed = 0.0;
        occ = structure_detail::tryParsePdbDouble(d + 54, occLen, parsed) ? parsed : 0.0;
      }
    }
    alts.push_back({d[16], occ});
    anyAlt |= d[16] != ' ';
    out.push_back(std::move(a));
  }
  if (!anyAlt) return out;
  // one alternate location a residue: the highest mean occupancy, ties to the first in name order (templates.h chosenAltLocs)
  size_t kept = 0;
  for (size_t i = 0, e; i < out.size(); i = e) {
    std::map<char, std::pair<double, int>> sum;
    for (e = i; e < out.size() && out[e].chain == out[i].chain && out[e].seq == out[i].seq && out[e].icode == out[i].icode; ++e)
      if (alts[e].first != ' ') { auto& s = sum[alts[e].first]; s.first += alts[e].second; ++s.second; }
    char best = ' '; double top = -INFINITY; bool hasBest = false;
    for (auto& [alt, s] : sum) {
      const double mean = s.first / s.second;
      if (!hasBest || (std::isnan(top) && !std::isnan(mean)) || mean > top) { best = alt; top = mean; hasBest = true; }
    }
    for (size_t k = i; k < e; ++k) {
      if (alts[k].first != ' ' && alts[k].first != best) continue;
      if (coords) { for (int m = 0; m < 3; ++m) (*coords)[3 * kept + m] = (*coords)[3 * k + m]; out[k].slot = kept; }
      if (kept != k) out[kept] = std::move(out[k]);
      ++kept;
    }
  }
  out.resize(kept);
  if (coords) coords->resize(3 * kept);
  return out;
}
// The fold's chain ids in asym order, as its input named them (<data dir>/chain_ids.txt, one a line, which the exporter
// writes for a job): what chainLabel returns, so the structure and confidence files carry the job's own ids as AlphaFold 3's
// do. Per thread, as a resident server's lanes each fold their own input. Empty: the positional labels.
inline std::vector<std::string>& chainNames() { static thread_local std::vector<std::string> names; return names; }
inline void loadChainNames(const std::string& dir) {
  chainNames().clear();
  std::ifstream in(heldPath(dir + "/chain_ids.txt"));
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty()) chainNames().push_back(line);
  }
}
// A chain's label from its asymId (1-based): the input's id, else A ... Z, AA, AB ... - the confidence
// files' and AF3's
inline std::string outputChainLabel(int asym, const std::vector<std::string>& names) {
  if (asym <= 0) return {};
  if ((size_t)asym <= names.size()) return names[(size_t)(asym - 1)];
  char buf[16];
  char* p = buf + sizeof(buf);
  for (int at = asym - 1; at >= 0; at = at / 26 - 1) *--p = (char)('A' + at % 26);
  return std::string(p, (size_t)(buf + sizeof(buf) - p));
}
inline std::string chainLabel(int asym) { return outputChainLabel(asym, chainNames()); }
inline const std::map<std::string, char>& aminoAcids() {
  static const std::map<std::string, char> m = {
    {"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'}, {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'},
    {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'}, {"MET", 'M'}, {"PHE", 'F'},
    {"PRO", 'P'}, {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
  return m;
}
inline bool isNucleotide(const std::string& r) {
  return structure_detail::isNucleotideView(r);
}

struct Residue { std::vector<size_t> atoms; char aa; std::string key; };

// chains in file order; a chain is a polymer if any residue is an amino acid or a nucleotide, and
// protein if any is an amino acid (a modified residue rides along with its chain, as in AF3)
struct ScoreChain { std::string id; std::vector<Residue> residues; bool protein = false, polymer = false; };
inline std::vector<ScoreChain> scoreChains(const std::vector<ScoreAtom>& atoms) {
  std::vector<ScoreChain> chains;
  int lastSeq = 0;
  char lastIcode = '\0';
  const std::string* lastRes = nullptr;
  for (size_t i = 0; i < atoms.size(); ++i) {
    const ScoreAtom& a = atoms[i];
    const bool newChain = chains.empty() || chains.back().id != a.chain;
    if (newChain) {
      chains.push_back({});
      chains.back().id = a.chain;
    }
    ScoreChain& c = chains.back();
    const bool sameRes = !newChain && lastRes != nullptr && a.seq == lastSeq && a.icode == lastIcode && *lastRes == a.res;
    if (!sameRes) {
      lastSeq = a.seq;
      lastIcode = a.icode;
      lastRes = &a.res;
      std::string key;
      key.reserve(16 + a.res.size());
      structure_detail::appendInt(key, a.seq);
      key.push_back(a.icode);
      key.append(a.res);
      const char aa = structure_detail::aaOneLetter(a.res);
      c.residues.push_back({{}, aa, std::move(key)});
      // (UNK, a protein chain's unknown residue - an X in its sequence - is protein as AlphaFold 3 has it: a chain of them
      // was written a non-polymer entity of several residues, which a reader refuses)
      if ((aa != 'X' || a.res == "UNK") && !a.het) c.protein = c.polymer = true;
      if (structure_detail::isNucleotideView(a.res) && !a.het) c.polymer = true;
      if (a.molecule == 1) c.protein = c.polymer = true;
      if (a.molecule == 2 || a.molecule == 3) c.polymer = true;
    }
    c.residues.back().atoms.push_back(i);
  }
  return chains;
}

// The structure as mmCIF (AlphaFold 3's own output format), for --out=*.cif: the PDB's records as
// an _atom_site table, the supplied per-atom pLDDT in B_iso_or_equiv (omitted
// when no confidence head supplied it). Identical chains share an entity; a polymer
// residue carries label_seq_id - its position in its chain, 1..N, as mmCIF and AF3's own writer
// number it - and its authored number as auth_seq_id; a ligand '.'. Returns the slots in record order, as writePdb does.
inline std::vector<size_t> writeCif(const std::string& path, const std::vector<float>& x, const float* bfactors,
                                    const std::vector<ScoreAtom>& atoms,
                                    const std::vector<std::pair<size_t, size_t>>& links = {}) {
  const size_t nCoords = x.size() / 3;
  for (const ScoreAtom& a : atoms)
    if (a.slot >= nCoords) throw std::runtime_error("atom slot out of coordinate bounds");
  const auto chains = scoreChains(atoms);
  bool hasPolymer = false;
  for (const auto& chain : chains) hasPolymer |= chain.polymer;
  // one ENTITY per distinct chain (its residue names in order), as mmCIF means it and AF3's own
  // writer does: copies of one sequence share it (one entity a chain also broke AF3's reader past
  // ten entities - it paired chain A with another entity's sequence)
  std::vector<int> entityOf(chains.size());
  std::vector<size_t> firstOfEntity;
  {
    std::unordered_map<std::string, int> byContent;
    byContent.reserve(chains.size());
    std::string key;
    for (size_t c = 0; c < chains.size(); ++c) {
      key.clear();
      key.reserve(chains[c].residues.size() * 4 + 2);
      key.push_back(chains[c].polymer ? 'P' : 'L');
      for (const auto& r : chains[c].residues) {
        key.push_back(' ');
        key.append(atoms[r.atoms[0]].comp);
      }
      auto [it, inserted] = byContent.emplace(key, (int)firstOfEntity.size() + 1);
      if (inserted) firstOfEntity.push_back(c);
      entityOf[c] = it->second;
    }
  }
  std::vector<size_t> order;
  order.reserve(atoms.size());
  const size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  const size_t dot = name.find_last_of('.');
  if (dot != std::string::npos) name.resize(dot);
  for (char& c : name) {
    const unsigned char uc = (unsigned char)c;
    if (uc <= ' ' || uc > '~' || c == '\'' || c == '"' || c == ';') c = '_';
  }
  if (name.empty()) name = "structure";
  FILE* fp = fopen(path.c_str(), "w");
  if (!fp) {
    const int err = errno;
    throw std::runtime_error("cannot write " + path + ": " + std::strerror(err));
  }
  structure_detail::FileGuard fguard(fp);
  std::string out;
  out.reserve(atoms.size() * 96 + 4096);
  out += "data_"; out += name; out += "\n#\n_entry.id '"; out += name; out += "'\n#\nloop_\n_entity.id\n_entity.type\n";
  for (size_t e = 0; e < firstOfEntity.size(); ++e) {
    structure_detail::appendUInt(out, e + 1);
    out += chains[firstOfEntity[e]].polymer ? " polymer\n" : " non-polymer\n";
  }
  // the polymers' types and sequences, and the chains' entities (what AF3's own reader requires)
  auto polyType = [&](const ScoreChain& c) {
    if (c.protein) return "polypeptide(L)";
    for (const auto& r : c.residues)
      if (atoms[r.atoms[0]].molecule == 2 || structure_detail::isDnaRes(atoms[r.atoms[0]].res))
        return "polydeoxyribonucleotide";
    return "polyribonucleotide";
  };
  // A loop with no rows is invalid CIF; ligand-only outputs have no polymer categories.
  if (hasPolymer) out += "#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n";
  for (size_t e = 0; e < firstOfEntity.size(); ++e)
    if (chains[firstOfEntity[e]].polymer) {
      structure_detail::appendUInt(out, e + 1);
      out.push_back(' '); out += polyType(chains[firstOfEntity[e]]); out.push_back('\n');
    }
  if (hasPolymer) out += "#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.hetero\n";
  for (size_t e = 0; e < firstOfEntity.size(); ++e) {
    const ScoreChain& chain = chains[firstOfEntity[e]];
    if (!chain.polymer) continue;
    for (size_t k = 0; k < chain.residues.size(); ++k) {
      const ScoreAtom& a = atoms[chain.residues[k].atoms[0]];
      structure_detail::appendUInt(out, e + 1); out.push_back(' ');
      structure_detail::appendUInt(out, k + 1); out.push_back(' ');
      structure_detail::appendCifValue(out, a.comp); out += " n\n";
    }
  }
  out += "#\nloop_\n_struct_asym.id\n_struct_asym.entity_id\n";
  for (size_t c = 0; c < chains.size(); ++c) {
    structure_detail::appendCifValue(out, chains[c].id); out.push_back(' ');
    structure_detail::appendInt(out, entityOf[c]); out.push_back('\n');
  }
  // each residue's label number beside its authored one (AF3's writer: structure_tables.py), which a reader needs
  // to place an atom whose auth_seq_id is not its label_seq_id
  if (hasPolymer) {
    out += "#\nloop_\n_pdbx_poly_seq_scheme.asym_id\n_pdbx_poly_seq_scheme.entity_id\n_pdbx_poly_seq_scheme.seq_id\n"
           "_pdbx_poly_seq_scheme.mon_id\n_pdbx_poly_seq_scheme.pdb_seq_num\n_pdbx_poly_seq_scheme.auth_seq_num\n"
           "_pdbx_poly_seq_scheme.pdb_strand_id\n_pdbx_poly_seq_scheme.pdb_ins_code\n_pdbx_poly_seq_scheme.hetero\n";
    for (size_t c = 0; c < chains.size(); ++c) {
      if (!chains[c].polymer) continue;
      for (size_t k = 0; k < chains[c].residues.size(); ++k) {
        const ScoreAtom& a = atoms[chains[c].residues[k].atoms[0]];
        structure_detail::appendCifValue(out, chains[c].id); out.push_back(' ');
        structure_detail::appendInt(out, entityOf[c]); out.push_back(' ');
        structure_detail::appendUInt(out, k + 1); out.push_back(' ');
        structure_detail::appendCifValue(out, a.comp); out.push_back(' ');
        structure_detail::appendInt(out, a.seq); out.push_back(' ');
        structure_detail::appendInt(out, a.seq); out.push_back(' ');
        structure_detail::appendCifValue(out, chains[c].id); out.push_back(' ');
        if (a.icode == ' ' || a.icode == '\0') out.push_back('.');
        else structure_detail::appendCifValue(out, std::string_view(&a.icode, 1));
        out += " n\n";
      }
    }
  }
  bool hasLigand = false;
  for (const auto& chain : chains) hasLigand |= !chain.polymer;
  if (hasLigand) {
    out += "#\nloop_\n_pdbx_nonpoly_scheme.asym_id\n_pdbx_nonpoly_scheme.entity_id\n_pdbx_nonpoly_scheme.mon_id\n"
           "_pdbx_nonpoly_scheme.pdb_seq_num\n_pdbx_nonpoly_scheme.auth_seq_num\n_pdbx_nonpoly_scheme.pdb_strand_id\n"
           "_pdbx_nonpoly_scheme.pdb_ins_code\n";
    for (size_t c = 0; c < chains.size(); ++c) {
      if (chains[c].polymer) continue;
      for (const auto& r : chains[c].residues) {
        const ScoreAtom& a = atoms[r.atoms[0]];
        structure_detail::appendCifValue(out, chains[c].id); out.push_back(' ');
        structure_detail::appendInt(out, entityOf[c]); out.push_back(' ');
        structure_detail::appendCifValue(out, a.comp); out.push_back(' ');
        structure_detail::appendInt(out, a.seq); out.push_back(' ');
        structure_detail::appendInt(out, a.seq); out.push_back(' ');
        structure_detail::appendCifValue(out, chains[c].id); out.push_back(' ');
        if (a.icode == ' ' || a.icode == '\0') out.push_back('.');
        else structure_detail::appendCifValue(out, std::string_view(&a.icode, 1));
        out.push_back('\n');
      }
    }
  }
  out += "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
         "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
         "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
         "_atom_site.Cartn_z\n_atom_site.occupancy\n";
  if (bfactors) out += "_atom_site.B_iso_or_equiv\n";
  out += "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  size_t serial = 1;
  std::vector<size_t> labelSeqNum(atoms.size(), 0);   // each atom's label_seq_id (0 -> "."), for _struct_conn too
  for (size_t c = 0; c < chains.size(); ++c)
    if (chains[c].polymer)
      for (size_t k = 0; k < chains[c].residues.size(); ++k)
        for (size_t i : chains[c].residues[k].atoms) labelSeqNum[i] = k + 1;
  for (size_t c = 0; c < chains.size(); ++c) {
    const int entId = entityOf[c];
    for (const auto& r : chains[c].residues) {
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        order.push_back(a.slot);
        out += a.het ? "HETATM " : "ATOM ";
        structure_detail::appendUInt(out, serial++);
        out.push_back(' ');
        if (!a.element.empty()) structure_detail::appendCifValue(out, a.element);
        else if (!a.name.empty()) structure_detail::appendCifValue(out, std::string_view(a.name.data(), 1));
        else out.push_back('?');
        out.push_back(' ');
        structure_detail::appendCifValue(out, a.name);
        out += " . ";
        structure_detail::appendCifValue(out, a.comp); out.push_back(' ');
        structure_detail::appendCifValue(out, a.chain); out.push_back(' ');
        structure_detail::appendInt(out, entId); out.push_back(' ');
        const size_t lseq = labelSeqNum[i];
        if (lseq > 0) structure_detail::appendUInt(out, lseq);
        else out.push_back('.');
        out.push_back(' ');
        if (a.icode == ' ' || a.icode == '\0') out.push_back('?');
        else structure_detail::appendCifValue(out, std::string_view(&a.icode, 1));
        out.push_back(' ');
        structure_detail::appendFixed3(out, x[a.slot * 3]); out.push_back(' ');
        structure_detail::appendFixed3(out, x[a.slot * 3 + 1]); out.push_back(' ');
        structure_detail::appendFixed3(out, x[a.slot * 3 + 2]);
        out += " 1.00";
        if (bfactors) { out.push_back(' '); structure_detail::appendFixed2(out, bfactors[a.slot]); }
        out.push_back(' ');
        structure_detail::appendInt(out, a.seq); out.push_back(' ');
        structure_detail::appendCifValue(out, a.chain); out += " 1\n";
      }
    }
  }
  if (!links.empty()) {
    out += "#\nloop_\n_struct_conn.id\n_struct_conn.conn_type_id\n";
    for (int p : {1, 2}) {
      const char ps[2] = {(char)('0' + p), '\0'};
      out += "_struct_conn.ptnr"; out += ps; out += "_label_asym_id\n_struct_conn.ptnr"; out += ps;
      out += "_label_comp_id\n_struct_conn.ptnr"; out += ps; out += "_label_seq_id\n_struct_conn.ptnr"; out += ps;
      out += "_auth_seq_id\n_struct_conn.ptnr"; out += ps; out += "_label_atom_id\n_struct_conn.ptnr"; out += ps;
      out += "_auth_asym_id\n";   // (a glycan's sugars are told apart only by the auth ids)
    }
    for (size_t k = 0; k < links.size(); ++k) {
      structure_detail::appendUInt(out, k + 1);
      out += " covale";
      for (size_t i : {links[k].first, links[k].second}) {
        const auto& a = atoms.at(i);
        const size_t lseq = labelSeqNum.at(i);
        out.push_back(' '); structure_detail::appendCifValue(out, a.chain);
        out.push_back(' '); structure_detail::appendCifValue(out, a.comp); out.push_back(' ');
        if (lseq > 0) structure_detail::appendUInt(out, lseq);
        else out.push_back('.');
        out.push_back(' '); structure_detail::appendInt(out, a.seq);
        out += " "; structure_detail::appendCifDoubleQuoted(out, a.name);
        out.push_back(' '); structure_detail::appendCifValue(out, a.chain);
      }
      out.push_back('\n');
    }
  }
  out += "#\n";
  const bool wroteAll = std::fwrite(out.data(), 1, out.size(), fp) == out.size();
  const bool bad = !wroteAll || std::ferror(fp) != 0;
  FILE* toClose = fguard.release();
  if (std::fclose(toClose) != 0 || bad) throw std::runtime_error("cannot write " + path);      // (a full disk shows at the close)
  return order;
}
inline bool cifPath(const std::string& p) { return p.size() > 4 && p.compare(p.size() - 4, 4, ".cif") == 0; }

// Preserve declared links from the featuriser's atom records, including modified residues.
inline std::vector<std::pair<size_t, size_t>> pdbLinks(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return {};
  structure_detail::FileGuard fguard(fp);
  std::string text;
  if (std::fseek(fp, 0, SEEK_END) == 0) {
    const long sz = std::ftell(fp);
    if (sz > 0) text.reserve((size_t)sz);
    std::rewind(fp);
  }
  char chunk[65536];
  for (;;) {
    const size_t got = std::fread(chunk, 1, sizeof chunk, fp);
    if (got > 0) text.append(chunk, got);
    if (got < sizeof chunk) break;
  }
  const char* d = text.data();
  const size_t n = text.size();
  // Pass 1: collect LINK records first; fast-exit when there are no LINK lines (avoids indexing all atoms).
  std::vector<std::pair<structure_detail::LinkKey10, structure_detail::LinkKey10>> keys;
  struct Match { size_t firstIndex = 0; uint8_t count = 0; };
  std::unordered_map<structure_detail::LinkKey10, Match, structure_detail::LinkKey10Hash> needed;
  structure_detail::LinkKey10Hash keyHash;
  uint64_t bloom0 = 0, bloom1 = 0;
  for (size_t pos = 0; pos < n;) {
    const void* nl = std::memchr(d + pos, '\n', n - pos);
    size_t end = nl ? (size_t)((const char*)nl - d) : n;
    size_t len = end - pos;
    if (len > 0 && d[pos + len - 1] == '\r') --len;
    if (len >= 57 && std::memcmp(d + pos, "LINK", 4) == 0) {
      auto ka = structure_detail::makeLinkKey(d + pos, 12);
      auto kb = structure_detail::makeLinkKey(d + pos, 42);
      const size_t ha = keyHash(ka), hb = keyHash(kb);
      bloom0 |= (uint64_t{1} << (ha & 63u)) | (uint64_t{1} << (hb & 63u));
      bloom1 |= (uint64_t{1} << ((ha >> 6) & 63u)) | (uint64_t{1} << ((hb >> 6) & 63u));
      keys.push_back({ka, kb});
      needed.emplace(ka, Match{});
      needed.emplace(kb, Match{});
    }
    pos = nl ? end + 1 : n;
  }
  if (keys.empty()) return {};
  // Pass 2: match only the sparse set of atom keys referenced by LINK records (bloom-filtered before hash lookup),
  // mirroring pdbAtoms() record acceptance and per-residue altLoc resolution (with zero overhead when altLoc == ' ').
  size_t index = 0;
  struct AltBufAtom { char alt; double occ; Match* match; };
  std::vector<AltBufAtom> resBuf;
  char bufChain = '\0', bufIcode = '\0';
  int bufSeq = 0;
  auto recordMatch = [&](Match* m) {
    if (m) {
      if (m->count == 0) m->firstIndex = index;
      if (m->count < 2) ++m->count;
    }
    ++index;
  };
  auto flushResBuf = [&]() {
    if (resBuf.empty()) return;
    std::map<char, std::pair<double, int>> sum;
    for (const auto& a : resBuf) {
      if (a.alt != ' ') {
        auto& s = sum[a.alt];
        s.first += a.occ;
        ++s.second;
      }
    }
    char best = ' ';
    double top = -INFINITY;
    bool hasBest = false;
    for (const auto& [alt, s] : sum) {
      const double mean = s.first / s.second;
      if (!hasBest || (std::isnan(top) && !std::isnan(mean)) || mean > top) {
        best = alt;
        top = mean;
        hasBest = true;
      }
    }
    for (const auto& a : resBuf) {
      if (a.alt != ' ' && a.alt != best) continue;
      recordMatch(a.match);
    }
    resBuf.clear();
  };
  for (size_t pos = 0; pos < n;) {
    const void* nl = std::memchr(d + pos, '\n', n - pos);
    size_t end = nl ? (size_t)((const char*)nl - d) : n;
    size_t len = end - pos;
    if (len > 0 && d[pos + len - 1] == '\r') --len;
    if ((index > 0 || !resBuf.empty()) && len >= 6 && std::memcmp(d + pos, "ENDMDL", 6) == 0) break;
    if (len >= 54 && (std::memcmp(d + pos, "ATOM  ", 6) == 0 || std::memcmp(d + pos, "HETATM", 6) == 0)) {
      const char* line = d + pos;
      double vx = 0.0, vy = 0.0, vz = 0.0;
      bool coordsOk =
          structure_detail::tryParsePdbDouble(line + 30, 8, vx) && std::isfinite((float)vx) &&
          structure_detail::tryParsePdbDouble(line + 38, 8, vy) && std::isfinite((float)vy) &&
          structure_detail::tryParsePdbDouble(line + 46, 8, vz) && std::isfinite((float)vz);
      if (!coordsOk) {
        // template.pdb writes slot >= 10000 as 9+ chars in cols 31..38, shifting y/z right; accept finite slot + y + z.
        double slotRaw = 0.0;
        if (structure_detail::tryParsePdbDouble(line + 30, 8, slotRaw) && slotRaw >= 10000.0 &&
            slotRaw < 4503599627370496.0) {
          const size_t tailLen = std::min<size_t>(len - 30, 40);
          char buf[48];
          std::memcpy(buf, line + 30, tailLen);
          buf[tailLen] = '\0';
          char* p1 = nullptr;
          char* p2 = nullptr;
          char* p3 = nullptr;
          errno = 0;
          const double t0 = std::strtod(buf, &p1);
          const double t1 = (p1 && p1 != buf && errno == 0) ? std::strtod(p1, &p2) : 0.0;
          const double t2 = (p2 && p2 != p1 && errno == 0) ? std::strtod(p2, &p3) : 0.0;
          if (errno == 0 && p3 && p3 != p2 && std::isfinite(t0) && t0 >= 10000.0 &&
              std::isfinite((float)t1) && std::isfinite((float)t2)) {
            coordsOk = true;
          }
        }
      }
      int seq = 0;
      const bool digitIcode = line[26] >= '0' && line[26] <= '9';
      if (coordsOk && structure_detail::tryParsePdbInt(line + 22, digitIcode ? 5 : 4, seq)) {
        Match* matchPtr = nullptr;
        const auto k = structure_detail::makeLinkKey(line, 12);
        const size_t hk = keyHash(k);
        if ((bloom0 & (uint64_t{1} << (hk & 63u))) && (bloom1 & (uint64_t{1} << ((hk >> 6) & 63u)))) {
          auto it = needed.find(k);
          if (it != needed.end()) matchPtr = &it->second;
        }
        const char alt = line[16];
        const char chain = line[21];
        const char icode = digitIcode ? ' ' : line[26];
        if (!resBuf.empty() && (chain != bufChain || seq != bufSeq || icode != bufIcode)) {
          flushResBuf();
        }
        if (alt == ' ' && resBuf.empty()) {
          recordMatch(matchPtr);
        } else {
          if (resBuf.empty()) {
            bufChain = chain;
            bufSeq = seq;
            bufIcode = icode;
          }
          double occ = 1.0;
          if (alt != ' ' && len > 54) {
            const size_t occLen = std::min<size_t>(6, len - 54);
            if (!structure_detail::trimPdbWs(line + 54, occLen).empty()) {
              double parsed = 0.0;
              occ = structure_detail::tryParsePdbDouble(line + 54, occLen, parsed) ? parsed : 0.0;
            }
          }
          resBuf.push_back({alt, occ, matchPtr});
        }
      }
    }
    pos = nl ? end + 1 : n;
  }
  flushResBuf();
  // never throws: this runs when a finished fold is written, and a link it cannot place (an atom not in the records,
  // or two records sharing a PDB chain letter past 62 chains) costs only that _struct_conn row, not the structure
  std::vector<std::pair<size_t, size_t>> links;
  links.reserve(keys.size());
  for (const auto& k : keys) {
    const auto a = needed.find(k.first), b = needed.find(k.second);
    if (a == needed.end() || b == needed.end() || a->second.count != 1 || b->second.count != 1) {
      fprintf(stderr, "warning: %s: LINK %.10s - %.10s names no single atom; left out of _struct_conn\n", path.c_str(),
              k.first.b, k.second.b);
      continue;
    }
    links.push_back({a->second.firstIndex, b->second.firstIndex});
  }
  return links;
}
