// `featurise dump-tables`: every data table the featurisers read, as one JSON object on stdout - the reference
// conformers, the per-family conformer sets, the modified-residue parents, the standard components, the element
// symbols, the MSA alphabet, the family aliases, the dialect matrix (dialects.inc, as its cells are written) and the
// crosslinkers, and the af3-any-model files the fetcher downloads (one revision, each file's identity commit). A downstream port that keeps its own copy of these tables (colabfold-js, the web featuriser) holds
// itself to this dump rather than to these files, so the data flows one way and neither side parses the other's source.
// Numbers are written as %.17g, which reads back to the identical double.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include "crosslinks.h"
#include "fetch.h"
#include "rf3_link_chemistry.h"
#include "tables.h"

namespace lf::dump {

namespace detail {

inline constexpr char kDig2[201] =
    "0001020304050607080910111213141516171819202122232425262728293031323334353637383940414243444546474849"
    "5051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";

inline constexpr char kHex[17] = "0123456789abcdef";

inline constexpr uint8_t kNeedsEscape[256] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // '"' = 34
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, // '\\' = 92
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

// Buffered writer amortizing stdout locks and format parsing across the JSON dump.
struct Writer {
  static constexpr size_t kCap = 32768;
  FILE* out_;
  size_t pos_ = 0;
  char buf_[kCap];

  explicit Writer(FILE* out = stdout) noexcept : out_(out) {}
  ~Writer() { flush(); }
  Writer(const Writer&) = delete;
  Writer& operator=(const Writer&) = delete;

  void flush() noexcept {
    if (pos_ > 0) {
      (void)std::fwrite(buf_, 1, pos_, out_);
      pos_ = 0;
    }
  }
  void ensure(size_t n) noexcept {
    if (kCap - pos_ < n) flush();
  }
  void push(char c) noexcept {
    if (pos_ == kCap) flush();
    buf_[pos_++] = c;
  }
  void append(const char* p, size_t n) noexcept {
    if (n <= kCap - pos_) {
      std::memcpy(buf_ + pos_, p, n);
      pos_ += n;
      return;
    }
    flush();
    if (n >= kCap) {
      (void)std::fwrite(p, 1, n, out_);
      return;
    }
    std::memcpy(buf_, p, n);
    pos_ = n;
  }
  void appendLit(std::string_view sv) noexcept { append(sv.data(), sv.size()); }
};

inline void writeUint(Writer& w, uint32_t v) noexcept {
  w.ensure(12);
  char tmp[12];
  char* q = tmp + sizeof tmp;
  while (v >= 100u) {
    const uint32_t r = (v % 100u) * 2u;
    v /= 100u;
    q -= 2;
    q[0] = kDig2[r];
    q[1] = kDig2[r + 1];
  }
  if (v >= 10u) {
    const uint32_t r = v * 2u;
    q -= 2;
    q[0] = kDig2[r];
    q[1] = kDig2[r + 1];
  } else {
    *--q = (char)('0' + v);
  }
  const size_t len = (size_t)((tmp + sizeof tmp) - q);
  std::memcpy(w.buf_ + w.pos_, q, len);
  w.pos_ += len;
}

inline void writeInt(Writer& w, int v) noexcept {
  if (v < 0) {
    w.push('-');
    writeUint(w, 0u - (uint32_t)v);
  } else {
    writeUint(w, (uint32_t)v);
  }
}

inline void writeStrView(Writer& w, std::string_view sv) noexcept {
  w.push('"');
  const char* const data = sv.data();
  const size_t n = sv.size();
  size_t spanStart = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = (unsigned char)data[i];
    if (!kNeedsEscape[c]) continue;
    if (i > spanStart) w.append(data + spanStart, i - spanStart);
    if (c == '"' || c == '\\') {
      const char esc[2] = {'\\', (char)c};
      w.append(esc, 2);
    } else if (c == '\n') {
      w.append("\\n", 2);
    } else if (c == '\r') {
      w.append("\\r", 2);
    } else if (c == '\t') {
      w.append("\\t", 2);
    } else {
      const char esc[6] = {'\\', 'u', '0', '0', kHex[c >> 4], kHex[c & 0xf]};
      w.append(esc, 6);
    }
    spanStart = i + 1;
  }
  if (n > spanStart) w.append(data + spanStart, n - spanStart);
  w.push('"');
}

inline void writeNum(Writer& w, double v) noexcept {
  if (v == 0.0) {
    if (std::signbit(v)) w.append("-0", 2);
    else w.push('0');
    return;
  }
  if (v >= -1000000.0 && v <= 1000000.0) {
    const int32_t iv = (int32_t)v;
    if ((double)iv == v) {
      writeInt(w, iv);
      return;
    }
  }
  w.ensure(64);
  const int n = std::snprintf(w.buf_ + w.pos_, Writer::kCap - w.pos_, "%.17g", v);
  if (n > 0) w.pos_ += (size_t)n;
}

inline void writeKey(Writer& w, std::string_view k, bool& first) noexcept {
  if (first) { w.append("\n  ", 3); first = false; }
  else { w.append(",\n  ", 4); }
  writeStrView(w, k);
  w.append(": ", 2);
}

inline void writeAtoms(Writer& w, const std::vector<ConformerAtom>& list) noexcept {
  w.push('[');
  for (size_t i = 0; i < list.size(); ++i) {
    const ConformerAtom& a = list[i];
    if (i) w.append(", [", 3);
    else w.push('[');
    writeInt(w, a.slot);
    w.append(", ", 2);
    writeStrView(w, a.name);
    w.append(", ", 2);
    writeInt(w, a.element);
    w.append(", ", 2);
    writeNum(w, a.charge);
    w.append(", ", 2);
    writeNum(w, a.x);
    w.append(", ", 2);
    writeNum(w, a.y);
    w.append(", ", 2);
    writeNum(w, a.z);
    w.push(']');
  }
  w.push(']');
}

inline void writeEntry(Writer& w, const ConformerEntry& e) noexcept {
  w.append("{\"aatype\": ", 11);
  writeInt(w, e.aatype);
  w.append(", \"internal\": ", 14);
  writeAtoms(w, e.internal);
  w.append(", \"terminal\": ", 14);
  writeAtoms(w, e.terminal);
  w.push('}');
}

inline void writeEntries(Writer& w, const std::vector<ConformerEntry>& table) noexcept {
  w.push('{');
  for (size_t i = 0; i < table.size(); ++i) {
    if (i) w.append(", ", 2);
    const char ch = table[i].code;
    writeStrView(w, std::string_view(&ch, 1));
    w.append(": ", 2);
    writeEntry(w, table[i]);
  }
  w.push('}');
}

inline void writeRawAtoms(Writer& w, const std::vector<RawAtom>& list) noexcept {
  w.push('[');
  for (size_t i = 0; i < list.size(); ++i) {
    const RawAtom& a = list[i];
    if (i) w.append(", [", 3);
    else w.push('[');
    writeStrView(w, a.name);
    w.append(", ", 2);
    writeNum(w, a.x);
    w.append(", ", 2);
    writeNum(w, a.y);
    w.append(", ", 2);
    writeNum(w, a.z);
    w.push(']');
  }
  w.push(']');
}

inline void writeRaw(Writer& w, const std::vector<RawConformer>& table) noexcept {
  w.push('{');
  for (size_t i = 0; i < table.size(); ++i) {
    if (i) w.append(", ", 2);
    writeStrView(w, table[i].residue);
    w.append(": ", 2);
    writeRawAtoms(w, table[i].atoms);
  }
  w.push('}');
}

template <typename Pairs> inline void writePairs(Writer& w, const Pairs& table) noexcept {
  w.push('[');
  bool first = true;
  for (const auto& [k, v] : table) {
    if (first) { w.push('['); first = false; }
    else { w.append(", [", 3); }
    writeStrView(w, k);
    w.append(", ", 2);
    writeStrView(w, v);
    w.push(']');
  }
  w.push(']');
}

}  // namespace detail

inline void str(const std::string& s) { detail::Writer w; detail::writeStrView(w, s); }
inline void num(double v) { detail::Writer w; detail::writeNum(w, v); }
inline void key(const std::string& k, bool& first) { detail::Writer w; detail::writeKey(w, k, first); }
inline void atoms(const std::vector<ConformerAtom>& list) { detail::Writer w; detail::writeAtoms(w, list); }
inline void entry(const ConformerEntry& e) { detail::Writer w; detail::writeEntry(w, e); }
inline void entries(const std::vector<ConformerEntry>& table) { detail::Writer w; detail::writeEntries(w, table); }
inline void rawAtoms(const std::vector<RawAtom>& list) { detail::Writer w; detail::writeRawAtoms(w, list); }
inline void raw(const std::vector<RawConformer>& table) { detail::Writer w; detail::writeRaw(w, table); }
template <typename Pairs> inline void pairs(const Pairs& table) { detail::Writer w; detail::writePairs(w, table); }

inline int dumpTablesMain() {
  detail::Writer w(stdout);
  bool first = true;
  w.push('{');
  detail::writeKey(w, "proteinConformers", first); detail::writeEntries(w, proteinConformers());
  detail::writeKey(w, "dnaConformers", first); detail::writeEntries(w, dnaConformers());
  detail::writeKey(w, "rnaConformers", first); detail::writeEntries(w, rnaConformers());
  detail::writeKey(w, "unkCcdConformer", first); detail::writeEntry(w, unkCcdConformer());
  detail::writeKey(w, "modifiedParents", first); detail::writePairs(w, modifiedParents());
  detail::writeKey(w, "standardComponents", first); detail::writePairs(w, standardComponentTexts());
  detail::writeKey(w, "elementSymbols", first);
  w.push('[');
  const auto& elems = elementSymbols();
  for (size_t i = 0; i < elems.size(); ++i) {
    if (i) w.append(", ", 2);
    detail::writeStrView(w, elems[i]);
  }
  w.push(']');
  detail::writeKey(w, "msaCodes", first);
  w.push('{');
  bool firstCode = true;
  for (int c = 32; c < 127; ++c) {
    const int code = af3MsaCode((char)c);
    if (code < 0) continue;
    if (!firstCode) w.append(", ", 2);
    firstCode = false;
    const char ch = (char)c;
    detail::writeStrView(w, std::string_view(&ch, 1));
    w.append(": ", 2);
    detail::writeInt(w, code);
  }
  w.push('}');
  detail::writeKey(w, "boltz2RawConformers", first); detail::writeRaw(w, boltz2RawConformers());
  detail::writeKey(w, "chai1Conformers", first); detail::writeRaw(w, chai1Conformers());
  detail::writeKey(w, "protenixConformers", first); detail::writeRaw(w, protenixConformers());
  detail::writeKey(w, "intellifold2Conformers", first); detail::writeRaw(w, intellifold2Conformers());
  detail::writeKey(w, "esmfold2Conformers", first); detail::writeRaw(w, esmfold2Conformers());
  detail::writeKey(w, "boltz2ConformerSets", first);
  w.push('{');
  const auto& bSets = boltz2ConformerSets();
  for (size_t i = 0; i < bSets.size(); ++i) {
    const RawConformerSet& s = bSets[i];
    if (i) w.append(", ", 2);
    detail::writeStrView(w, s.residue);
    w.append(": [", 3);
    for (size_t j = 0; j < s.sets.size(); ++j) {
      if (j) w.append(", ", 2);
      detail::writeRawAtoms(w, s.sets[j]);
    }
    w.push(']');
  }
  w.push('}');
  detail::writeKey(w, "chiralKeys", first);
  w.push('{');
  bool firstChiral = true;
  for (const auto& [residue, quads] : chiralKeyTable()) {
    if (!firstChiral) w.append(", ", 2);
    firstChiral = false;
    detail::writeStrView(w, residue);
    w.append(": [", 3);
    for (size_t j = 0; j < quads.size(); ++j) {
      if (j) w.append(", [", 3);
      else w.push('[');
      for (int k = 0; k < 4; ++k) {
        if (k) w.append(", ", 2);
        detail::writeStrView(w, quads[j][k]);
      }
      w.push(']');
    }
    w.push(']');
  }
  w.push('}');
  detail::writeKey(w, "familyAliases", first); detail::writePairs(w, familyAliases());
  detail::writeKey(w, "dialects", first);
  w.append("{\"families\": [", 14);
  const auto& families = dialectFamilies();
  for (size_t i = 0; i < families.size(); ++i) {
    if (i) w.append(", ", 2);
    detail::writeStrView(w, families[i]);
  }
  w.append("], \"rows\": {", 12);
  const auto& dKeys = dialectKeys();
  for (size_t i = 0; i < dKeys.size(); ++i) {
    const DialectKey& k = dKeys[i];
    if (i) w.append(", ", 2);
    detail::writeStrView(w, k.key);
    w.append(": [", 3);
    for (size_t j = 0; j < k.cells.size(); ++j) {
      if (j) w.append(", ", 2);
      detail::writeStrView(w, k.cells[j]);
    }
    w.push(']');
  }
  w.append("}}", 2);
  detail::writeKey(w, "crosslinkers", first);
  w.append("{\"table\": [", 11);
  const auto& xTab = crosslinkerTable();
  for (size_t i = 0; i < xTab.size(); ++i) {
    const CrosslinkerEntry& x = xTab[i];
    if (i) w.append(", {\"name\": ", 11);
    else w.append("{\"name\": ", 9);
    detail::writeStrView(w, x.name);
    w.append(", \"code\": ", 10);
    detail::writeStrView(w, x.code);
    w.append(", \"ends\": [", 11);
    detail::writeStrView(w, x.end1);
    w.append(", ", 2);
    detail::writeStrView(w, x.end2);
    w.append("], \"attach\": [", 14);
    detail::writeStrView(w, x.attach1);
    w.append(", ", 2);
    detail::writeStrView(w, x.attach2);
    w.append("], \"component\": ", 16);
    detail::writeStrView(w, x.component);
    w.push('}');
  }
  w.append("], \"aliases\": ", 14); detail::writePairs(w, crosslinkerAliases());
  w.append(", \"nhsAtoms\": ", 14); detail::writePairs(w, crosslinkNhsAtoms());
  w.append(", \"diazirineAtoms\": ", 20); detail::writePairs(w, crosslinkDiazirineAtoms());
  w.push('}');
  // RDKit's valences for rosettafold3's link chemistry (rdkit_valence.inc; colabfold-js rdkit-valence.js)
  detail::writeKey(w, "rdkitValence", first);
  w.push('{');
  {
    size_t count = 0;
    const RdkitValenceRow* rows = rdkitValenceRows(count);
    for (size_t i = 0; i < count; ++i) {
      if (i) w.append(", ", 2);
      detail::writeStrView(w, rows[i].element);
      w.append(": {\"defaultValence\": ", 21);
      detail::writeInt(w, rows[i].defaultValence);
      w.append(", \"masks\": [", 12);
      for (int c = 0; c < 9; ++c) {
        if (c) w.append(", ", 2);
        detail::writeUint(w, rows[i].masks[c] & 0x1fffu);
      }
      w.append("]}", 2);
    }
  }
  w.push('}');
  // af3-any-model's files: the one revision they are fetched from, and each file's identity commit (fetch.h)
  detail::writeKey(w, "blobs", first);
  w.append("{\"revision\": ", 13);
  detail::writeStrView(w, lf::fetch::AF3_ANY_MODEL_REVISION);
  w.append(", \"files\": [", 12);
  const auto& blobs = lf::fetch::blobTable();
  for (size_t i = 0; i < blobs.size(); ++i) {
    const auto& b = blobs[i];
    if (i) w.append(", {\"name\": ", 11);
    else w.append("{\"name\": ", 9);
    detail::writeStrView(w, b.name);
    w.append(", \"file\": ", 10);
    detail::writeStrView(w, b.file);
    w.append(", \"since\": ", 11);
    detail::writeStrView(w, b.since);
    w.append(", \"companion\": ", 15);
    detail::writeStrView(w, b.companion);
    w.push('}');
  }
  w.append("]}\n}\n", 5);
  w.flush();
  return 0;
}

}  // namespace lf::dump
