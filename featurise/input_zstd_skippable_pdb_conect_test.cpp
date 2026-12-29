// Regression tests for:
// 1. lf::input::detail_io::MappedReadFile::open on >= 64 KB Zstd streams starting with a skippable frame
//    (magic 0x184D2A50..0x184D2A5F, e.g. pzstd / seekable .zst) — must decompress instead of raw-mmapping.
// 2. lf::pdbText / lf::pdbTemplateText CONECT emission for oneToken modifiedSpans when atom slots are
//    masked/absent (must map through exact emitted per-slot serials and never emit CONECT 0 or shifted serials).
#include "input_files.h"
#include "pdb.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

int gChecks = 0;

void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void appendU32LE(std::string& out, uint32_t v) {
  out.push_back((char)(v & 0xffu));
  out.push_back((char)((v >> 8) & 0xffu));
  out.push_back((char)((v >> 16) & 0xffu));
  out.push_back((char)((v >> 24) & 0xffu));
}

// Construct a valid RFC 8878 Zstd frame containing raw (uncompressed) blocks.
std::string makeRawZstdFrame(const std::string& payload) {
  std::string out;
  out.reserve(payload.size() + 32);
  // Standard Zstd magic 0xFD2FB528 (LE: 28 B5 2F FD).
  out.append("\x28\xb5\x2f\xfd", 4);
  // Frame_Header_Descriptor: FCS_Flag=2 (4-byte FCS), Single_Segment_Flag=1 -> 0xA0.
  out.push_back((char)0xa0);
  appendU32LE(out, (uint32_t)payload.size());
  size_t off = 0;
  constexpr size_t kMaxRawBlock = 131072;
  do {
    const size_t n = std::min(kMaxRawBlock, payload.size() - off);
    const bool last = (off + n == payload.size());
    const uint32_t bh = (last ? 1u : 0u) | (0u << 1) | ((uint32_t)n << 3);
    out.push_back((char)(bh & 0xffu));
    out.push_back((char)((bh >> 8) & 0xffu));
    out.push_back((char)((bh >> 16) & 0xffu));
    if (n > 0) out.append(payload.data() + off, n);
    off += n;
  } while (off < payload.size());
  return out;
}

std::string makeSkippableFrame(unsigned char magicLo, const std::string& userData) {
  std::string out;
  out.reserve(8 + userData.size());
  out.push_back((char)magicLo);
  out.push_back((char)0x2a);
  out.push_back((char)0x4d);
  out.push_back((char)0x18);
  appendU32LE(out, (uint32_t)userData.size());
  out.append(userData);
  return out;
}

void testZstdSkippableMappedRead() {
  namespace fs = std::filesystem;
  fs::path dir;
  for (size_t i = 0;; ++i) {
    dir = fs::temp_directory_path() / ("lf_input_zstd_skippable_test_" + std::to_string(i));
    if (fs::create_directory(dir)) break;   // Only clean up a directory owned by this run.
  }
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{dir};

  // Large payload (> 64 KB) so MappedReadFile::open takes the >= 64 KB mmap eligibility branch on POSIX.
  std::string payload = "{\"ok\":true,\"pad\":\"";
  payload.append(70000, 'A');
  payload += "\"}";
  const std::string zstdFrame = makeRawZstdFrame(payload);

  // 1. Skippable frame at low end (0x184D2A50) + valid Zstd frame, total >= 64 KB.
  {
    const std::string blob = makeSkippableFrame(0x50, "pzstd-meta-16byt") + zstdFrame;
    check(blob.size() >= 65536, "skippable 0x50 blob >= 64 KB");
    const fs::path p = dir / "skip50_large.json.zst";
    lf::input::write(p, blob);
    auto m = lf::input::detail_io::MappedReadFile::open(p);
    check(!m.isMapped(), "skippable 0x50 >= 64 KB must not raw-mmap");
    check(m.view() == payload, "skippable 0x50 >= 64 KB decompresses to exact payload");
  }

  // 2. Skippable frame at high end (0x184D2A5F) + valid Zstd frame, total >= 64 KB.
  {
    const std::string blob = makeSkippableFrame(0x5f, "seekable-idx") + zstdFrame;
    check(blob.size() >= 65536, "skippable 0x5f blob >= 64 KB");
    const fs::path p = dir / "skip5f_large.json.zst";
    lf::input::write(p, blob);
    auto m = lf::input::detail_io::MappedReadFile::open(p);
    check(!m.isMapped(), "skippable 0x5f >= 64 KB must not raw-mmap");
    check(m.view() == payload, "skippable 0x5f >= 64 KB decompresses to exact payload");
  }

  // 3. Standard Zstd frame (0xFD2FB528), >= 64 KB.
  {
    check(zstdFrame.size() >= 65536, "standard zstd blob >= 64 KB");
    const fs::path p = dir / "std_large.json.zst";
    lf::input::write(p, zstdFrame);
    auto m = lf::input::detail_io::MappedReadFile::open(p);
    check(!m.isMapped(), "standard zstd >= 64 KB must not raw-mmap");
    check(m.view() == payload, "standard zstd >= 64 KB decompresses to exact payload");
  }

  // 4. Small (< 64 KB) skippable Zstd frame also decompresses cleanly.
  {
    const std::string smallPayload = "{\"small\":1}";
    const std::string blob = makeSkippableFrame(0x55, "meta") + makeRawZstdFrame(smallPayload);
    check(blob.size() < 65536, "small skippable blob < 64 KB");
    const fs::path p = dir / "skip55_small.json.zst";
    lf::input::write(p, blob);
    auto m = lf::input::detail_io::MappedReadFile::open(p);
    check(!m.isMapped(), "small skippable falls back to read()");
    check(m.view() == smallPayload, "small skippable decompresses to exact payload");
  }

  // 5. Plain >= 64 KB files whose leading bytes neighbor skippable magic (0x4F, 0x60) are NOT treated as Zstd.
  for (unsigned char lo : {(unsigned char)0x4f, (unsigned char)0x60}) {
    std::string plain;
    plain.push_back((char)lo);
    plain.push_back((char)0x2a);
    plain.push_back((char)0x4d);
    plain.push_back((char)0x18);
    plain.append(70000, 'Z');
    const fs::path p = dir / ("plain_" + std::to_string((int)lo) + ".bin");
    lf::input::write(p, plain);
    auto m = lf::input::detail_io::MappedReadFile::open(p);
#if !defined(_WIN32)
    check(m.isMapped(), "non-zstd neighbor >= 64 KB still uses mmap on POSIX");
#endif
    check(m.view() == plain, "non-zstd neighbor >= 64 KB returns exact bytes");
  }
}

void setAtom(lf::Batch& b, int tok, int slot, const char* name, int elem) {
  const size_t idx = (size_t)tok * (size_t)b.dense + (size_t)slot;
  b.predDenseAtomMask[idx] = 1.f;
  b.refElement[idx] = elem;
  for (int c = 0; c < 4; ++c) b.displayAtomNameChars[idx * 4 + c] = 0;
  for (int c = 0; c < 4 && name[c]; ++c) b.displayAtomNameChars[idx * 4 + c] = (int)(unsigned char)name[c] - 32;
}

struct ParsedPdb {
  std::map<std::string, int> hetSerialByName;  // trimmed atom name -> emitted serial (for resName "MOD")
  std::set<int> allSerials;
  std::map<int, std::vector<int>> conect;      // serial -> partner serials
  int conectLineCount = 0;
};

ParsedPdb parsePdb(const std::string& pdb) {
  ParsedPdb r;
  for (size_t at = 0; at < pdb.size();) {
    size_t nl = pdb.find('\n', at);
    if (nl == std::string::npos) nl = pdb.size();
    std::string line = pdb.substr(at, nl - at);
    at = nl + 1;
    if (line.size() >= 22 && (line.compare(0, 6, "ATOM  ") == 0 || line.compare(0, 6, "HETATM") == 0)) {
      const int ser = std::stoi(line.substr(6, 5));
      r.allSerials.insert(ser);
      if (line.compare(0, 6, "HETATM") == 0 && line.substr(17, 3) == "MOD") {
        std::string nm = line.substr(12, 4);
        while (!nm.empty() && nm.front() == ' ') nm.erase(nm.begin());
        while (!nm.empty() && nm.back() == ' ') nm.pop_back();
        r.hetSerialByName[nm] = ser;
      }
    } else if (line.size() >= 11 && line.compare(0, 6, "CONECT") == 0) {
      ++r.conectLineCount;
      const int a = std::stoi(line.substr(6, 5));
      for (size_t pos = 11; pos + 5 <= line.size(); pos += 5) {
        std::string field = line.substr(pos, 5);
        bool anyDigit = false;
        for (char c : field) if (c >= '0' && c <= '9') anyDigit = true;
        if (anyDigit) r.conect[a].push_back(std::stoi(field));
      }
    }
  }
  return r;
}

// Build a 3-token polymer: token 0 = ALA (2 atoms), token 1 = oneToken modified residue "MOD", token 2 = GLY (2 atoms).
lf::Batch makeOneTokenModBatch(const std::vector<bool>& modSlotPresent,
                               const std::vector<lf::CompBond>& modBonds,
                               bool standard = false) {
  lf::Batch b;
  b.tokens = 3;
  b.dense = 6;
  b.sequence = "AAG";
  b.chainKinds = {"protein"};
  b.chainOfResidue = {0, 0, 0};
  b.residueOfToken = {0, 1, 2};
  b.asymId = {1, 1, 1};
  b.residueIndex = {1, 2, 3};
  b.predDenseAtomMask.assign((size_t)(b.tokens * b.dense), 0.f);
  b.refElement.assign((size_t)(b.tokens * b.dense), 6);
  b.displayAtomNameChars.assign((size_t)(b.tokens * b.dense * 4), 0);

  // Token 0 (ALA): serials 1, 2
  setAtom(b, 0, 0, "N", 7);
  setAtom(b, 0, 1, "CA", 6);

  // Token 1 (MOD): up to 4 slots ("A0", "A1", "A2", "A3")
  const char* names[4] = {"A0", "A1", "A2", "A3"};
  for (size_t k = 0; k < modSlotPresent.size() && k < 4; ++k) {
    if (modSlotPresent[k]) setAtom(b, 1, (int)k, names[k], 6);
  }

  // Token 2 (GLY): follows MOD so any shifted CONECT would falsely point into token 2
  setAtom(b, 2, 0, "N", 7);
  setAtom(b, 2, 1, "CA", 6);

  int count = 0;
  for (float m : b.predDenseAtomMask) if (m != 0.f) ++count;
  b.atomCount = count;

  lf::ModifiedSpan ms;
  ms.from = 1;
  ms.count = 1;
  ms.code = "MOD";
  ms.residue = 1;
  ms.oneToken = true;
  ms.standard = standard;
  ms.bonds = modBonds;
  b.modifiedSpans.push_back(std::move(ms));
  return b;
}

void testPdbOneTokenConect() {
  // Case (a): slot 1 masked -> emitted HETATM serials: A0=3, A2=4, A3=5 (token 2 N=6, CA=7).
  // Bonds: (0, 1) [1 absent -> drop], (0, 2) [3<->4], (2, 3) [4<->5].
  {
    const lf::Batch b = makeOneTokenModBatch({true, false, true, true}, {{0, 1, 1, 0}, {0, 2, 1, 0}, {2, 3, 1, 0}});
    const std::vector<float> pos((size_t)(b.tokens * b.dense * 3), 1.f);
    for (int mode = 0; mode < 2; ++mode) {
      const std::string pdb = mode == 0 ? lf::pdbTemplateText(b) : lf::pdbText(b, pos);
      const ParsedPdb p = parsePdb(pdb);
      check(p.hetSerialByName.size() == 3, "case a: 3 MOD HETATMs emitted");
      const int s0 = p.hetSerialByName.at("A0");
      const int s2 = p.hetSerialByName.at("A2");
      const int s3 = p.hetSerialByName.at("A3");
      check(s0 == 3 && s2 == 4 && s3 == 5, "case a: emitted HETATM serials are 3, 4, 5");
      check(p.conect.count(0) == 0, "case a: no CONECT 0");
      check(p.conect.size() == 3, "case a: exactly 3 atoms in CONECT table");
      check(p.conect.at(s0) == std::vector<int>{s2}, "case a: A0 bonded only to A2 (4), not dropped A1 or shifted");
      check(p.conect.at(s2) == (std::vector<int>{s0, s3}), "case a: A2 bonded to A0 (3) and A3 (5)");
      check(p.conect.at(s3) == std::vector<int>{s2}, "case a: A3 bonded only to A2 (4), not next-residue serial 6");
    }
  }

  // Case (b): slot 0 masked -> emitted HETATM serials: A1=3, A2=4 (token 0 is 1, 2).
  // Bonds: (0, 1) [0 absent -> drop], (1, 2) [3<->4].
  // Old code set first = 0 when slot 0 was absent, emitting CONECT 0 1 and CONECT 1 2!
  {
    const lf::Batch b = makeOneTokenModBatch({false, true, true, false}, {{0, 1, 1, 0}, {1, 2, 1, 0}});
    const std::string pdb = lf::pdbTemplateText(b);
    const ParsedPdb p = parsePdb(pdb);
    check(p.hetSerialByName.size() == 2, "case b: 2 MOD HETATMs emitted");
    const int s1 = p.hetSerialByName.at("A1");
    const int s2 = p.hetSerialByName.at("A2");
    check(s1 == 3 && s2 == 4, "case b: emitted HETATM serials are 3, 4");
    check(p.conect.count(0) == 0, "case b: no CONECT 0 when slot 0 absent");
    check(p.conect.count(1) == 0 && p.conect.count(2) == 0, "case b: no mis-wired CONECT to residue 1 serials");
    check(p.conect.size() == 2, "case b: exactly 2 atoms in CONECT table");
    check(p.conect.at(s1) == std::vector<int>{s2}, "case b: A1 (3) bonded to A2 (4)");
    check(p.conect.at(s2) == std::vector<int>{s1}, "case b: A2 (4) bonded to A1 (3)");
  }

  // Case (c): all slots masked -> ZERO CONECT lines (no CONECT 0).
  {
    const lf::Batch b = makeOneTokenModBatch({false, false, false, false}, {{0, 1, 1, 0}, {1, 2, 1, 0}});
    const std::string pdb = lf::pdbTemplateText(b);
    const ParsedPdb p = parsePdb(pdb);
    check(p.hetSerialByName.empty(), "case c: 0 MOD HETATMs emitted");
    check(p.conectLineCount == 0 && p.conect.empty(), "case c: no CONECT when all slots masked");
  }

  // Case (d): negative / out-of-range bond endpoints and out-of-range span.from -> safely ignored.
  {
    lf::Batch b = makeOneTokenModBatch({true, true, false, false}, {{-1, 0, 1, 0}, {0, 99, 1, 0}, {0, 1, 1, 0}});
    lf::ModifiedSpan oob;
    oob.from = 99;
    oob.count = 1;
    oob.code = "OOB";
    oob.residue = 1;
    oob.oneToken = true;
    oob.bonds = {{0, 1, 1, 0}};
    b.modifiedSpans.push_back(std::move(oob));
    const std::string pdb = lf::pdbTemplateText(b);
    const ParsedPdb p = parsePdb(pdb);
    check(p.conect.size() == 2, "case d: only valid (0,1) bond emitted");
    check(p.conect.at(3) == std::vector<int>{4} && p.conect.at(4) == std::vector<int>{3},
          "case d: valid (0,1) maps to exact serials 3<->4");
  }

  // Case (e): standard=true with oneToken=true -> emitted as ATOM (not HETATM), no bogus CONECT.
  {
    const lf::Batch b = makeOneTokenModBatch({true, true, false, false}, {{0, 1, 1, 0}}, /*standard=*/true);
    const std::string pdb = lf::pdbTemplateText(b);
    const ParsedPdb p = parsePdb(pdb);
    check(p.hetSerialByName.empty(), "case e: standard modifiedSpan emits ATOM, not HETATM");
    check(p.conectLineCount == 0 && p.conect.empty(), "case e: standard modifiedSpan emits no CONECT");
  }

  // Case (f): normal unmasked oneToken modified residue -> exact parity with contiguous serials.
  {
    const lf::Batch b = makeOneTokenModBatch({true, true, true, true}, {{0, 1, 1, 0}, {1, 2, 1, 0}, {2, 3, 1, 0}});
    const std::string pdb = lf::pdbTemplateText(b);
    const ParsedPdb p = parsePdb(pdb);
    check(p.hetSerialByName.at("A0") == 3 && p.hetSerialByName.at("A1") == 4 &&
          p.hetSerialByName.at("A2") == 5 && p.hetSerialByName.at("A3") == 6,
          "case f: unmasked serials 3..6");
    check(p.conect.size() == 4, "case f: all 4 atoms in CONECT");
    check(p.conect.at(3) == std::vector<int>{4}, "case f: 3<->4");
    check(p.conect.at(4) == (std::vector<int>{3, 5}), "case f: 4<->3,5");
    check(p.conect.at(5) == (std::vector<int>{4, 6}), "case f: 5<->4,6");
    check(p.conect.at(6) == std::vector<int>{5}, "case f: 6<->5");
  }

  // Case (g): multi-token ligandSpan with one masked atom -> bondsOf parity (masked atom dropped, unmasked preserved).
  {
    lf::Batch b;
    b.tokens = 3;
    b.dense = 2;
    b.sequence = "";
    b.chainKinds = {};
    b.chainOfResidue = {};
    b.residueOfToken = {-1, -1, -1};
    b.asymId = {1, 1, 1};
    b.residueIndex = {1, 1, 1};
    b.predDenseAtomMask.assign(6, 0.f);
    b.refElement.assign(6, 6);
    b.displayAtomNameChars.assign(24, 0);
    setAtom(b, 0, 0, "C1", 6);
    // token 1 masked
    setAtom(b, 2, 0, "C3", 6);
    b.atomCount = 2;
    lf::LigandSpan ls;
    ls.from = 0;
    ls.count = 3;
    ls.code = "MOD";
    ls.bonds = {{0, 1, 1, 0}, {0, 2, 1, 0}};
    b.ligandSpans.push_back(std::move(ls));
    const std::string pdb = lf::pdbTemplateText(b);
    const ParsedPdb p = parsePdb(pdb);
    check(p.hetSerialByName.at("C1") == 1 && p.hetSerialByName.at("C3") == 2, "case g: ligand serials 1, 2");
    check(p.conect.size() == 2, "case g: ligand bond to masked atom skipped");
    check(p.conect.at(1) == std::vector<int>{2} && p.conect.at(2) == std::vector<int>{1}, "case g: C1<->C3");
  }
}

}  // namespace

int main() {
  testZstdSkippableMappedRead();
  testPdbOneTokenConect();
  std::printf("OK (%d checks)\n", gChecks);
  return 0;
}
