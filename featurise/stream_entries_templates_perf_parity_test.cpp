// Differential parity, edge-case, and fuzz tests for Move-37 zero-init RawWords
// streaming entries, AVX2 JSON unescaper, O(N) sparse addStructural, and
// single-pass template sink emitters.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "featurise/af3_export.h"

namespace {

static int gChecks = 0;

static void check(bool cond, const std::string& msg) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

static uint64_t fnv1a(const void* data, size_t n, uint64_t h = 14695981039346656037ULL) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static uint64_t hashEntries(const lf::Entries& e) {
  uint64_t h = 14695981039346656037ULL;
  const uint64_t cnt = (uint64_t)e.list.size();
  h = fnv1a(&cnt, sizeof(cnt), h);
  for (const auto& item : e.list) {
    h = fnv1a(&item.kind, 1, h);
    h = fnv1a(item.name.data(), item.name.size(), h);
    const char sep = 0;
    h = fnv1a(&sep, 1, h);
    if (item.kind == 'm') {
      h = fnv1a(item.value.data(), item.value.size(), h);
    } else {
      const uint64_t sz = (uint64_t)item.size();
      h = fnv1a(&sz, sizeof(sz), h);
      if (sz > 0) h = fnv1a(item.data(), sz * 4, h);
    }
  }
  return h;
}

static bool entriesEqualExact(const lf::Entries& a, const lf::Entries& b, std::string& diff) {
  if (a.list.size() != b.list.size()) {
    diff = "list size " + std::to_string(a.list.size()) + " vs " + std::to_string(b.list.size());
    return false;
  }
  for (size_t i = 0; i < a.list.size(); ++i) {
    const auto& ea = a.list[i];
    const auto& eb = b.list[i];
    if (ea.kind != eb.kind || ea.name != eb.name) {
      diff = "entry " + std::to_string(i) + " meta mismatch: " + ea.name + " vs " + eb.name;
      return false;
    }
    if (ea.kind == 'm') {
      if (ea.value != eb.value) {
        diff = "entry " + ea.name + " value mismatch: " + ea.value + " vs " + eb.value;
        return false;
      }
    } else {
      if (ea.size() != eb.size()) {
        diff = "entry " + ea.name + " size mismatch: " + std::to_string(ea.size()) + " vs " + std::to_string(eb.size());
        return false;
      }
      if (ea.size() > 0 && std::memcmp(ea.data(), eb.data(), ea.size() * 4) != 0) {
        diff = "entry " + ea.name + " bytes mismatch";
        return false;
      }
    }
  }
  return true;
}

static std::string readBytesFile(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  check(in.good(), "open " + p);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// 1. RawWords + Entries::write tests
static uint64_t testRawWordsAndEntriesWrite() {
  uint64_t digest = 14695981039346656037ULL;
  {
    lf::RawWords empty;
    check(empty.empty() && empty.size() == 0 && empty.data() == nullptr && !empty.aligned32(), "RawWords default empty");
    lf::RawWords z(0);
    check(z.empty() && z.size() == 0 && !z.aligned32(), "RawWords(0) empty");
    for (size_t n : {size_t(1), size_t(7), size_t(8), size_t(137), size_t(65537)}) {
      lf::RawWords rw(n);
      check(rw.size() == n && !rw.empty(), "RawWords size");
#if defined(__cpp_aligned_new) && __cpp_aligned_new >= 201606L
      check(rw.aligned32(), "RawWords 32B aligned");
#endif
      for (size_t i = 0; i < n; ++i) rw.asU32()[i] = (uint32_t)(i * 2654435761u ^ 0x5a5a5a5au);
      lf::RawWords cp(rw);
      check(cp.size() == n && std::memcmp(cp.data(), rw.data(), n * 4) == 0, "RawWords copy ctor");
      lf::RawWords cp2;
      cp2 = cp;
      check(cp2.size() == n && std::memcmp(cp2.data(), rw.data(), n * 4) == 0, "RawWords copy assign");
      // Self copy assign
      const lf::RawWords& cpRef = cp2;
      cp2 = cpRef;
      check(cp2.size() == n && std::memcmp(cp2.data(), rw.data(), n * 4) == 0, "RawWords self copy");
      lf::RawWords mv(std::move(cp));
      check(mv.size() == n && cp.empty() && std::memcmp(mv.data(), rw.data(), n * 4) == 0, "RawWords move ctor");
      lf::RawWords mv2;
      mv2 = std::move(mv);
      check(mv2.size() == n && mv.empty(), "RawWords move assign");
      // Self move assign
      lf::RawWords& mvRef = mv2;
      mv2 = std::move(mvRef);
      check(mv2.size() == n && std::memcmp(mv2.data(), rw.data(), n * 4) == 0, "RawWords self move");
      digest = fnv1a(mv2.data(), n * 4, digest);
      mv2.allocate(0);
      check(mv2.empty() && mv2.size() == 0, "RawWords allocate(0)");
    }
    bool threwOverflow = false;
    try {
      lf::RawWords bad;
      bad.allocate(std::numeric_limits<size_t>::max() / 4 + 1);
    } catch (const std::bad_alloc&) {
      threwOverflow = true;
    }
    check(threwOverflow, "RawWords overflow throws bad_alloc");
  }

  // Entries::write byte parity between vector entries and RawWords entries
  std::vector<float> vf(100003);
  std::vector<int> vi(100003);
  for (size_t i = 0; i < vf.size(); ++i) {
    vf[i] = (float)((int)(i % 997) - 498) * 0.125f;
    vi[i] = (int)(i * 17u) - 500000;
  }
  lf::Entries eVec, eRaw;
  eVec.m("meta.a", 42.5);
  eVec.flag("meta.b", true);
  eVec.empty("empty.x");
  eVec.t("vec.f", std::vector<float>(vf));
  eVec.i("vec.i", std::vector<int>(vi));
  eVec.t("copy.f", vf);
  eVec.i("copy.i", vi);

  eRaw.m("meta.a", 42.5);
  eRaw.flag("meta.b", true);
  eRaw.empty("empty.x");
  {
    lf::RawWords rf(vf.size()), ri(vi.size());
    std::memcpy(rf.data(), vf.data(), vf.size() * 4);
    std::memcpy(ri.data(), vi.data(), vi.size() * 4);
    eRaw.tRaw("vec.f", std::move(rf));
    eRaw.iRaw("vec.i", std::move(ri));
  }
  eRaw.t("copy.f", vf);
  eRaw.i("copy.i", vi);

  std::string diff;
  check(entriesEqualExact(eVec, eRaw, diff), "Entries vec vs raw: " + diff);
  const std::filesystem::path tmpBase =
      std::filesystem::temp_directory_path() / ("lf_stream_test_" + std::to_string(std::rand()));
  const std::string d1 = (tmpBase / "vec").string();
  const std::string d2 = (tmpBase / "raw").string();
  eVec.write(d1);
  eRaw.write(d2);
  const std::string idx1 = readBytesFile(d1 + "/model.idx");
  const std::string idx2 = readBytesFile(d2 + "/model.idx");
  const std::string bin1 = readBytesFile(d1 + "/model.bin");
  const std::string bin2 = readBytesFile(d2 + "/model.bin");
  check(idx1 == idx2, "Entries::write model.idx byte parity");
  check(bin1 == bin2, "Entries::write model.bin byte parity");
  digest = fnv1a(idx1.data(), idx1.size(), digest);
  digest = fnv1a(bin1.data(), bin1.size(), digest);

  // Error parity: regular file blocking create_directories
  const std::string blocker = (tmpBase / "blocker_file").string();
  { std::ofstream f(blocker); f << "x"; }
  bool threwCreate = false;
  try {
    eRaw.write(blocker);
  } catch (const std::runtime_error& ex) {
    threwCreate = std::string(ex.what()).find("cannot create ") == 0;
  }
  check(threwCreate, "Entries::write cannot create error text");

  std::error_code ec;
  std::filesystem::remove_all(tmpBase, ec);
  return digest;
}

// 2. packMsaCellsRaw differential parity (small, unaligned, large parallel + streaming)
static uint64_t testPackMsaCellsRaw() {
  std::mt19937 rng(20260401u);
  uint64_t digest = 14695981039346656037ULL;
  for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(16), size_t(31),
                   size_t(33), size_t(1025), size_t(600007)}) {
    for (int pairedMode = 0; pairedMode < 3; ++pairedMode) {
      lf::Batch b;
      b.msa.resize(n);
      b.deletionMatrix.resize(n);
      b.msaMask.resize(n);
      for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng();
        b.msa[i] = (int8_t)((r & 63u) - 1);
        b.deletionMatrix[i] = (uint8_t)((r >> 8) & 255u);
        b.msaMask[i] = (uint8_t)((r >> 16) & 3u);
      }
      if (pairedMode == 1) {
        b.msaPairedBits = true;
        b.msaPaired.resize(n);
        for (size_t i = 0; i < n; ++i) b.msaPaired[i] = (int)(rng() & 3u);
      } else if (pairedMode == 2) {
        b.msaPairedBits = true;
        b.msaPaired.resize(n > 0 ? n - 1 : 0);
        if (n != 0) {
          // A short paired buffer is invalid only when its bits are requested.
          const auto rejectsShort = [](auto pack) {
            try {
              pack();
            } catch (const std::runtime_error& e) {
              return std::string(e.what()) == "msaPaired size does not match msa";
            }
            return false;
          };
          check(rejectsShort([&] { (void)lf::packMsaCells(b); }), "packMsaCells rejects short msaPaired");
          check(rejectsShort([&] { (void)lf::packMsaCellsRaw(b); }), "packMsaCellsRaw rejects short msaPaired");
          b.msaPairedBits = false;  // Keep the same data for unpaired scalar parity below.
        }
      }
      // Scalar reference
      std::vector<int> ref(n);
      const bool withPaired = b.msaPairedBits && b.msaPaired.size() == n;
      for (size_t i = 0; i < n; ++i) {
        ref[i] = ((int)(uint8_t)b.msa[i] & 0xff)
               | ((int)b.deletionMatrix[i] << 8)
               | (b.msaMask[i] ? (1 << 16) : 0)
               | ((withPaired && b.msaPaired[i]) ? (1 << 17) : 0);
      }
      const std::vector<int> gotVec = lf::packMsaCells(b);
      const lf::RawWords gotRaw = lf::packMsaCellsRaw(b);
      check(gotVec.size() == n && gotRaw.size() == n, "packMsaCells size");
      if (n > 0) {
        check(std::memcmp(gotVec.data(), ref.data(), n * 4) == 0, "packMsaCells vec parity n=" + std::to_string(n));
        check(std::memcmp(gotRaw.data(), ref.data(), n * 4) == 0, "packMsaCellsRaw parity n=" + std::to_string(n));
        digest = fnv1a(gotRaw.data(), n * 4, digest);
      }
    }
  }
  return digest;
}

// 3. JSON string unescaper differential fuzzing (scalar ref vs JsonReader::string AVX2/scalar)
static std::string refUnescapeJsonString(const std::string& raw) {
  // Independent minimal scalar RFC 8259 unescaper matching lf::JsonReader::string exact semantics.
  if (raw.empty() || raw[0] != '"') throw std::runtime_error("not a string");
  size_t i = 1;
  const size_t n = raw.size();
  auto fail = [&](const std::string& msg) -> void {
    throw std::runtime_error(msg + " at position " + std::to_string(i));
  };
  auto hex4 = [&]() -> unsigned {
    if (i + 4 > n) fail("Bad unicode escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = raw[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
      else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
      else fail("Bad unicode escape");
    }
    return v;
  };
  auto appendUtf8 = [](std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) {
      out.push_back((char)(0xc0 | (cp >> 6)));
      out.push_back((char)(0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
      out.push_back((char)(0xe0 | (cp >> 12)));
      out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back((char)(0x80 | (cp & 0x3f)));
    } else {
      out.push_back((char)(0xf0 | (cp >> 18)));
      out.push_back((char)(0x80 | ((cp >> 12) & 0x3f)));
      out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back((char)(0x80 | (cp & 0x3f)));
    }
  };
  std::string out;
  while (i < n) {
    unsigned char c = (unsigned char)raw[i++];
    if (c == '"') return out;
    if (c < 0x20) fail("Bad control character in string literal");
    if (c != '\\') { out.push_back((char)c); continue; }
    if (i >= n) break;
    char e = raw[i++];
    switch (e) {
      case '"': case '\\': case '/': out.push_back(e); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'n': out.push_back('\n'); break;
      case 'r': out.push_back('\r'); break;
      case 't': out.push_back('\t'); break;
      case 'u': {
        uint32_t cp = (uint32_t)hex4();
        if (cp >= 0xd800 && cp < 0xdc00 && i + 1 < n && raw[i] == '\\' && raw[i + 1] == 'u') {
          size_t saved = i;
          i += 2;
          uint32_t lo = (uint32_t)hex4();
          if (lo >= 0xdc00 && lo < 0xe000) cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
          else i = saved;
        }
        appendUtf8(out, cp);
        break;
      }
      default: fail("Bad escaped character");
    }
  }
  fail("Unterminated string in JSON");
  return out;
}

static uint64_t testJsonStringUnescapeFuzz() {
  std::mt19937 rng(1234567u);
  uint64_t digest = 14695981039346656037ULL;
  const std::vector<std::string> toks = {
      "A", "CDEFGHIKLMNPQRSTVWY", "\\n", "\\r", "\\t", "\\\"", "\\\\", "\\/", "\\b", "\\f",
      "\\u0000", "\\u0041", "\\u007f", "\\u0080", "\\u07ff", "\\u0800", "\\uffff",
      "\\uD83D\\uDE00", "\\uD800\\uDC00", "\\uDBFF\\uDFFF",
      "\\uD83D", "\\uD83D\\u0041", "\\uDC00",
      std::string("\x80\xC2\xFE\xFF", 4),
      "0123456789abcdef0123456789abcdef",
      ">hit_12345_taxid=9606\\nACDEFGHIKLMNPQRSTVWY---ACDEFGHIKLMNPQRSTVWY\\n"
  };
  // 200 fuzzed valid strings spanning <64B, 64B..256B, 16KB L1 flush boundary, and 100KB A3M
  for (int tc = 0; tc < 200; ++tc) {
    std::string raw = "\"";
    int targetLen = (tc < 40) ? (tc * 3)
                  : (tc < 120) ? (60 + (tc - 40) * 5)
                  : (tc < 170) ? (16360 + (tc - 120) * 3)
                  : (tc < 195) ? (32750 + (tc - 170) * 7)
                  : 100000;
    // Ensure early backslash on most cases to trigger AVX2 path, plus late backslash cases
    if (tc % 5 == 0) raw += std::string((size_t)(tc % 73), 'X') + "\\n";
    while ((int)raw.size() < targetLen) {
      raw += toks[rng() % toks.size()];
    }
    raw.push_back('"');
    const std::string ref = refUnescapeJsonString(raw);
    const lf::Json j = lf::parseJson(raw);
    check(j.isString() && j.s == ref, "json string fuzz tc=" + std::to_string(tc));
    digest = fnv1a(j.s.data(), j.s.size(), digest);
  }
  // Exact error message & byte offset parity across short (<64B) and long (>=128B & >16KB) strings
  const std::vector<size_t> prefixes = {0, 1, 15, 31, 32, 63, 64, 65, 128, 16380, 16384, 16390};
  const std::vector<std::string> badSuffixes = {
      "abc",                    // unterminated
      "abc\\",                  // unterminated escape
      "abc\\q\"",               // unknown escape
      "abc\\x\"",               // unknown escape
      "abc\\u12\"",             // bad/unterminated \u
      "abc\\u12",               // unterminated \u at EOF
      "abc\\u123g\"",           // bad hex digit
      "abc\\uZZZZ\"",           // all non-hex
      "abc\\uD800\\u12\"",      // high surrogate + truncated low \u
      "abc\\uD800\\uZZZZ\"",    // high surrogate + non-hex low \u
      std::string("abc") + '\x01' + "\"",  // control char 0x01
      std::string("abc") + '\x1f' + "\"",  // control char 0x1f
      std::string("abc") + '\n' + "\"",    // raw newline
      std::string("abc") + '\0' + "\""     // raw NUL
  };
  for (size_t plen : prefixes) {
    for (const std::string& suf : badSuffixes) {
      for (int withEarlyEsc = 0; withEarlyEsc < 2; ++withEarlyEsc) {
        std::string raw = "\"";
        if (withEarlyEsc) raw += "\\n";
        raw.append(plen, 'A');
        raw += suf;
        std::string refErr, gotErr;
        try { (void)refUnescapeJsonString(raw); }
        catch (const std::runtime_error& e) { refErr = e.what(); }
        try { (void)lf::parseJson(raw); }
        catch (const std::runtime_error& e) { gotErr = e.what(); }
        check(!refErr.empty() && gotErr == refErr,
              "json error parity plen=" + std::to_string(plen) + " esc=" + std::to_string(withEarlyEsc) +
              " got=[" + gotErr + "] ref=[" + refErr + "]");
      }
    }
  }
  return digest;
}

static lf::Batch makeSyntheticStructuralBatch(int nProteinChain1, int nProteinChain2, int nRna, int nLigAtoms, bool hasBonds) {
  lf::FeaturiseOptions o;
  o.hasUnpairedFrom = true;
  o.unpairedFrom = 0;
  o.ccdRestype = true;
  o.ccdLigandBackboneBonds = true;
  o.typedQueryRow = true;
  o.ccdLigandRestype = true;
  // Build a multi-atom non-polymer ligand component directly
  lf::Component lig;
  lig.code = "LIG";
  for (int i = 0; i < nLigAtoms; ++i) {
    lf::CompAtom a;
    a.name = "C" + std::to_string(i + 1);
    a.element = 6;
    a.x = (float)i * 1.4f; a.y = 0.2f * (float)(i % 3); a.z = 0.0f;
    lig.atoms.push_back(a);
  }
  for (int i = 0; i + 1 < nLigAtoms; ++i) lig.bonds.push_back({i, i + 1, 1});
  if (nLigAtoms > 0) o.ligands.push_back(lig);

  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  const std::string rna = "AGCU";
  std::string seq;
  for (int i = 0; i < nProteinChain1; ++i) seq.push_back(aa[i % aa.size()]);
  if (nProteinChain2 > 0) {
    if (!seq.empty()) seq.push_back(':');
    for (int i = 0; i < nProteinChain2; ++i) seq.push_back(aa[(i * 3 + 5) % aa.size()]);
  }
  if (nRna > 0) {
    if (!seq.empty()) seq.push_back(':');
    for (int i = 0; i < nRna; ++i) seq.push_back(rna[i % rna.size()]);
  }
  if (nProteinChain1 > 0) o.chainKinds.push_back("protein");
  if (nProteinChain2 > 0) o.chainKinds.push_back("protein");
  if (nRna > 0) o.chainKinds.push_back("rna");

  lf::Batch b = lf::featuriseProtein(seq, o, nullptr);
  if (!hasBonds) {
    b.hasBonds = false;
    b.bondMatrix.clear();
  }
  return b;
}

static void addStructuralOracle(lf::Entries& E, const lf::Batch& b) {
  // Independent naive O(N^2) dense scalar oracle matching upstream 7606c4f af3_extras.h.
  const lf::StructuralLayout L = lf::structuralLayout(b);
  const int n = L.tokens;
  std::vector<int> sameParent((size_t)n * (size_t)n, 0);
  std::vector<int> twin((size_t)n * (size_t)n, 0);
  std::vector<int> prevBb((size_t)n * (size_t)n, 0);
  std::vector<int> nextBb((size_t)n * (size_t)n, 0);
  std::vector<int> rolePair((size_t)n * (size_t)n, 0);
  auto rCat = [](int r) {
    return (r == 1 || r == 3 || r == 5) ? 0 : (r == 2) ? 1 : (r == 4 || r == 6) ? 2 : 3;
  };
  static constexpr int ROLE_PAIR_LUT[4][4] = {
      {0, 1, 4, 7}, {2, 3, 7, 7}, {5, 7, 6, 7}, {7, 7, 7, 7}
  };
  static constexpr int TWIN_LUT[4][4] = {
      {0, 1, 1, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0}
  };
  for (int i = 0; i < n; ++i) {
    const int ci = rCat(L.role[i]);
    const int pi = L.parent[i], ai = b.asymId[pi];
    for (int j = 0; j < n; ++j) {
      const size_t idx = (size_t)i * (size_t)n + (size_t)j;
      const int cj = rCat(L.role[j]);
      const int pj = L.parent[j], aj = b.asymId[pj];
      if (pi == pj) {
        sameParent[idx] = 1;
        twin[idx] = TWIN_LUT[ci][cj];
      }
      if (ci == 0 && cj == 0 && ai == aj) {
        if (L.prevParent[i] >= 0 && pj == L.prevParent[i]) prevBb[idx] = 1;
        if (L.nextParent[i] >= 0 && pj == L.nextParent[i]) nextBb[idx] = 1;
      }
      rolePair[idx] = ROLE_PAIR_LUT[ci][cj];
    }
  }
  auto findEntry = [&](const std::string& name) -> const lf::Entries::E* {
    for (const auto& e : E.list) if (e.name == name) return &e;
    return nullptr;
  };
  const auto* eSame = findEntry("structural.sameParent");
  const auto* eTwin = findEntry("structural.twin");
  const auto* ePrev = findEntry("structural.prevBackbone");
  const auto* eNext = findEntry("structural.nextBackbone");
  const auto* eRole = findEntry("structural.rolePairType");
  check(eSame && eTwin && ePrev && eNext && eRole, "structural entries present");
  check(eSame->size() == sameParent.size(), "sameParent size");
  if (!sameParent.empty()) {
    check(std::memcmp(eSame->data(), sameParent.data(), sameParent.size() * 4) == 0, "sameParent exact");
    check(std::memcmp(eTwin->data(), twin.data(), twin.size() * 4) == 0, "twin exact");
    check(std::memcmp(ePrev->data(), prevBb.data(), prevBb.size() * 4) == 0, "prevBackbone exact");
    check(std::memcmp(eNext->data(), nextBb.data(), nextBb.size() * 4) == 0, "nextBackbone exact");
    check(std::memcmp(eRole->data(), rolePair.data(), rolePair.size() * 4) == 0, "rolePairType exact");
  }
  const auto* eBond = findEntry("sbatch.bondMatrix");
  check(eBond != nullptr && eBond->size() == (size_t)n * (size_t)n, "sbatch.bondMatrix size");
  std::vector<float> refBond((size_t)n * (size_t)n, 0.f);
  if (b.hasBonds && !b.bondMatrix.empty()) {
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (b.bondMatrix[(size_t)L.parent[i] * (size_t)b.tokens + (size_t)L.parent[j]] != 0.f)
          refBond[(size_t)i * (size_t)n + (size_t)j] = 1.f;
    if (!refBond.empty()) refBond[0] = 0.f;
  }
  if (!refBond.empty())
    check(std::memcmp(eBond->data(), refBond.data(), refBond.size() * 4) == 0, "sbatch.bondMatrix exact");
}

static uint64_t testAddStructuralParity() {
  uint64_t digest = 14695981039346656037ULL;
  struct Case { int p1, p2, rna, lig; bool bonds; };
  const std::vector<Case> cases = {
      {0, 0, 0, 1, false},       // single-atom ligand
      {1, 0, 0, 0, true},
      {12, 8, 6, 5, true},
      {12, 8, 6, 5, false},
      {180, 140, 20, 9, true},   // n > 512 -> parallel + AVX2 streaming path!
      {180, 140, 20, 9, false},
  };
  {
    // Empty Batch (n = 0) edge case
    lf::Batch emptyBatch;
    emptyBatch.tokens = 0;
    emptyBatch.dense = lf::NUM_DENSE;
    lf::Entries emptyE;
    lf::addStructural(emptyE, emptyBatch);
    addStructuralOracle(emptyE, emptyBatch);
  }
  for (const auto& c : cases) {
    lf::Batch b = makeSyntheticStructuralBatch(c.p1, c.p2, c.rna, c.lig, c.bonds);
    lf::Entries E;
    lf::addStructural(E, b);
    addStructuralOracle(E, b);
    digest = fnv1a(&c.p1, sizeof(c.p1), digest);
    const uint64_t eh = hashEntries(E);
    digest = fnv1a(&eh, sizeof(eh), digest);
  }
  return digest;
}

// 5. Template *WithSink + RawSparseSink + RawGeomSink + empty/coverage/multichain parity
static lf::TemplateSlot makeSynthTemplateSlot(int tokens, uint32_t seed, int mode) {
  // mode: 0 = dense normal, 1 = partial (missing beta/frames -> K < 8 compaction), 2 = empty atoms, 3 = edge NaN/Inf/-0.0f
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
  lf::TemplateSlot s;
  s.slots = lf::NUM_DENSE;
  s.aatype.assign((size_t)tokens, 0);
  s.atomMask.assign((size_t)tokens * lf::NUM_DENSE, 0.f);
  s.atomPositions.assign((size_t)tokens * lf::NUM_DENSE * 3, 0.f);
  for (int t = 0; t < tokens; ++t) {
    s.aatype[t] = (int)(rng() % 31);
    if (mode == 2) continue;
    const bool hasAtom = (mode == 1) ? ((t % 11) == 0) : ((rng() % 5) != 0);
    if (!hasAtom) continue;
    for (int a = 0; a < lf::NUM_DENSE; ++a) {
      if (mode == 1 && a > 1) continue; // Only N/CA, no C/CB -> missing frame & partial K < 8
      if (a < 5 || (rng() % 4 == 0)) {
        s.atomMask[(size_t)t * lf::NUM_DENSE + (size_t)a] = 1.f;
        const size_t base = ((size_t)t * lf::NUM_DENSE + (size_t)a) * 3;
        s.atomPositions[base + 0] = dist(rng);
        s.atomPositions[base + 1] = dist(rng);
        s.atomPositions[base + 2] = dist(rng);
      }
    }
  }
  if (mode == 3 && tokens >= 4) {
    s.atomPositions[0] = -0.0f;
    s.atomPositions[1] = std::numeric_limits<float>::quiet_NaN();
    s.atomPositions[3] = std::numeric_limits<float>::infinity();
  }
  return s;
}

// The same bits, or NaN on both sides: which NaN an operation gives depends on the order the compiler puts its operands in.
static bool sameFloats(const void* a, const void* b, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    float x, y;
    std::memcpy(&x, (const char*)a + i * 4, 4);
    std::memcpy(&y, (const char*)b + i * 4, 4);
    if (std::memcmp(&x, &y, 4) != 0 && !(x != x && y != y)) return false;
  }
  return true;
}
static uint64_t testTemplateSinksParity() {
  uint64_t digest = 14695981039346656037ULL;
  // Test empty, small, odd/prime boundaries around 32/64/128, and large parallel (513^2 = 263169 >= 262144!)
  for (int tokens : {0, 1, 3, 7, 17, 31, 63, 65, 127, 129, 513}) {
    std::vector<int> asym((size_t)tokens);
    std::vector<float> cov((size_t)tokens);
    for (int t = 0; t < tokens; ++t) {
      asym[t] = (t < tokens / 2) ? 1 : 2;
      cov[t] = ((t % 3) != 0) ? 1.0f : 0.0f;
    }
    // multichainMaskFor vs naive scalar reference
    for (bool span : {false, true}) {
      const auto gotMask = lf::multichainMaskFor(asym, tokens, &cov, span);
      std::vector<float> refMask((size_t)tokens * (size_t)tokens, 0.0f);
      for (int i = 0; i < tokens; ++i)
        for (int j = 0; j < tokens; ++j)
          if (asym[i] == asym[j] || (span && cov[i] > 0.0f && cov[j] > 0.0f))
            refMask[(size_t)i * (size_t)tokens + (size_t)j] = 1.0f;
      check(gotMask == refMask, "multichainMaskFor parity T=" + std::to_string(tokens));
    }
    const auto mask = lf::multichainMaskFor(asym, tokens, nullptr, false);

    // fillChaiCoverageMaskRaw vs scalar reference
    {
      const lf::RawWords rawCov = lf::af3_export_detail::fillChaiCoverageMaskRaw(cov, tokens);
      std::vector<float> refCov((size_t)tokens * (size_t)tokens);
      for (int i = 0; i < tokens; ++i)
        for (int j = 0; j < tokens; ++j)
          refCov[(size_t)i * (size_t)tokens + (size_t)j] = cov[i] * cov[j];
      check(rawCov.size() == refCov.size(), "chaiCov size");
      if (!refCov.empty()) {
        check(std::memcmp(rawCov.data(), refCov.data(), refCov.size() * 4) == 0, "chaiCov exact T=" + std::to_string(tokens));
        digest = fnv1a(rawCov.data(), rawCov.size() * 4, digest);
      }
    }

    // fillEmptySparseRaw vs scalar reference for nCols = 0, 1, 2, 3
    const size_t pairs = (size_t)tokens * (size_t)tokens;
    for (const std::vector<int>& cols : {std::vector<int>{}, std::vector<int>{40}, std::vector<int>{40, 72}, std::vector<int>{10, 40, 72}}) {
      lf::RawWords rIdx, rVal;
      int K = 0;
      lf::af3_export_detail::fillEmptySparseRaw(pairs, cols, rIdx, rVal, K);
      const int refK = std::max(1, (int)cols.size());
      check(K == refK && rIdx.size() == pairs * (size_t)refK && rVal.size() == pairs * (size_t)refK, "emptySparse size");
      for (size_t r = 0; r < pairs; ++r) {
        for (int c = 0; c < refK; ++c) {
          const int expI = c < (int)cols.size() ? cols[(size_t)c] : -1;
          const float expV = c < (int)cols.size() ? 1.0f : 0.0f;
          check(rIdx.asInt()[r * (size_t)refK + (size_t)c] == expI &&
                rVal.asFloat()[r * (size_t)refK + (size_t)c] == expV, "emptySparse elem");
        }
      }
      if (rIdx.size() > 0) digest = fnv1a(rIdx.data(), rIdx.size() * 4, digest);
    }

    // Test modes 0, 1, 2, 3 (only test mode 3 on tokens <= 33 to keep NaN checks quick)
    for (int mode = 0; mode < (tokens <= 33 ? 4 : 3); ++mode) {
      const lf::TemplateSlot slot = makeSynthTemplateSlot(tokens, 777u + (uint32_t)tokens * 13u + (uint32_t)mode, mode);

      // 5a. sparseProtenixRowsWithSink (RawSparseSink vs VecSparseSink)
      {
        std::vector<int> vIdx; std::vector<float> vVal; int vK = 0;
        lf::sparseProtenixRows(slot, mask, tokens, 39, 32, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink rSink; int rK = 0;
        lf::sparseProtenixRowsWithSink(slot, mask, tokens, 39, 32, rSink, rK);
        check(vK == rK && vIdx.size() == rSink.idx.size() && vVal.size() == rSink.val.size(), "protenix sink size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), rSink.idx.data(), vIdx.size() * 4) == 0, "protenix sink idx exact");
          check(sameFloats(vVal.data(), rSink.val.data(), vVal.size()), "protenix sink val exact");
          digest = fnv1a(rSink.idx.data(), rSink.idx.size() * 4, digest);
          digest = fnv1a(rSink.val.data(), rSink.val.size() * 4, digest);
        }
      }
      // 5b. sparseBoltz2RowsWithSink (RawSparseSink vs VecSparseSink)
      {
        std::vector<int> vIdx; std::vector<float> vVal; int vK = 0;
        lf::sparseBoltz2Rows(slot, mask, tokens, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink rSink; int rK = 0;
        lf::sparseBoltz2RowsWithSink(slot, mask, tokens, rSink, rK);
        check(vK == rK && vIdx.size() == rSink.idx.size() && vVal.size() == rSink.val.size(), "boltz2 sink size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), rSink.idx.data(), vIdx.size() * 4) == 0, "boltz2 sink idx exact");
          check(sameFloats(vVal.data(), rSink.val.data(), vVal.size()), "boltz2 sink val exact");
          digest = fnv1a(rSink.idx.data(), rSink.idx.size() * 4, digest);
          digest = fnv1a(rSink.val.data(), rSink.val.size() * 4, digest);
        }
      }
      // 5c. sparseRosettafold3RowsWithSink & MeanRowsWithSink
      {
        std::vector<int> vIdx; std::vector<float> vVal; int vK = 0;
        lf::sparseRosettafold3Rows(slot, mask, tokens, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink rSink; int rK = 0;
        lf::sparseRosettafold3RowsWithSink(slot, mask, tokens, rSink, rK);
        check(vK == rK && vIdx.size() == rSink.idx.size() && vVal.size() == rSink.val.size(), "rf3 sink size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), rSink.idx.data(), vIdx.size() * 4) == 0, "rf3 sink idx exact");
          check(sameFloats(vVal.data(), rSink.val.data(), vVal.size()), "rf3 sink val exact");
        }
        const lf::TemplateSlot slot2 = makeSynthTemplateSlot(tokens, 999u + (uint32_t)tokens + (uint32_t)mode, mode);
        std::vector<const lf::TemplateSlot*> ps = {&slot, &slot2};
        std::vector<const std::vector<float>*> pm = {&mask, &mask};
        vIdx.clear(); vVal.clear(); vK = 0;
        lf::sparseRosettafold3MeanRows(ps, pm, tokens, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink mSink; int mK = 0;
        lf::sparseRosettafold3MeanRowsWithSink(ps, pm, tokens, mSink, mK);
        check(vK == mK && vIdx.size() == mSink.idx.size() && vVal.size() == mSink.val.size(), "rf3 mean sink size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), mSink.idx.data(), vIdx.size() * 4) == 0, "rf3 mean sink idx exact");
          check(sameFloats(vVal.data(), mSink.val.data(), vVal.size()), "rf3 mean sink val exact");
        }
        // Empty slots vector (K=1)
        std::vector<const lf::TemplateSlot*> emptyPs;
        std::vector<const std::vector<float>*> emptyPm;
        vIdx.clear(); vVal.clear(); vK = 0;
        lf::sparseRosettafold3MeanRows(emptyPs, emptyPm, tokens, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink eMeanSink; int eMeanK = 0;
        lf::sparseRosettafold3MeanRowsWithSink(emptyPs, emptyPm, tokens, eMeanSink, eMeanK);
        check(vK == eMeanK && vIdx.size() == eMeanSink.idx.size() && vVal.size() == eMeanSink.val.size(), "rf3 empty mean size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), eMeanSink.idx.data(), vIdx.size() * 4) == 0, "rf3 empty mean idx exact");
          check(sameFloats(vVal.data(), eMeanSink.val.data(), vVal.size()), "rf3 empty mean val exact");
        }
      }
      // 5d. sparseHf3RowsWithSink (real & nullptr)
      {
        std::vector<int> vIdx; std::vector<float> vVal; int vK = 0;
        lf::sparseHf3Rows(&slot, slot.aatype, mask, tokens, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink rSink; int rK = 0;
        lf::sparseHf3RowsWithSink(&slot, slot.aatype, mask, tokens, rSink, rK);
        check(vK == rK && vIdx.size() == rSink.idx.size() && vVal.size() == rSink.val.size(), "hf3 real sink size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), rSink.idx.data(), vIdx.size() * 4) == 0, "hf3 real sink idx exact");
          check(sameFloats(vVal.data(), rSink.val.data(), vVal.size()), "hf3 real sink val exact");
        }
        vIdx.clear(); vVal.clear(); vK = 0;
        lf::sparseHf3Rows(nullptr, slot.aatype, mask, tokens, vIdx, vVal, vK);
        lf::af3_export_detail::RawSparseSink eSink; int eK = 0;
        lf::sparseHf3RowsWithSink(nullptr, slot.aatype, mask, tokens, eSink, eK);
        check(vK == eK && vIdx.size() == eSink.idx.size() && vVal.size() == eSink.val.size(), "hf3 empty sink size");
        if (!vIdx.empty()) {
          check(std::memcmp(vIdx.data(), eSink.idx.data(), vIdx.size() * 4) == 0, "hf3 empty sink idx exact");
          check(sameFloats(vVal.data(), eSink.val.data(), vVal.size()), "hf3 empty sink val exact");
        }
      }
      // 5e. templateGeometryWithSink (RawGeomSink vs templateGeometry)
      for (int cfg = 0; cfg < 3; ++cfg) {
        const bool chai = (cfg == 2);
        const bool eps = (cfg == 1);
        const lf::Geometry gRef = lf::templateGeometry(slot, mask, tokens, chai, eps);
        lf::af3_export_detail::RawGeomSink gRaw;
        lf::templateGeometryWithSink(slot, mask, tokens, chai, eps, gRaw);
        check(gRef.bin.size() == gRaw.bin.size() && gRef.unitVector.size() == gRaw.uv.size(), "geom sink size");
        if (!gRef.bin.empty()) {
          check(std::memcmp(gRef.bin.data(), gRaw.bin.data(), gRef.bin.size() * 4) == 0, "geom bin exact");
          check(std::memcmp(gRef.pseudoBetaMask2d.data(), gRaw.pbm.data(), gRef.pseudoBetaMask2d.size() * 4) == 0, "geom pbm exact");
          check(std::memcmp(gRef.backboneMask2d.data(), gRaw.bbm.data(), gRef.backboneMask2d.size() * 4) == 0, "geom bbm exact");
          check(std::memcmp(gRef.unitVector.data(), gRaw.uv.data(), gRef.unitVector.size() * 4) == 0, "geom uv exact");
          digest = fnv1a(gRaw.bin.data(), gRaw.bin.size() * 4, digest);
          digest = fnv1a(gRaw.uv.data(), gRaw.uv.size() * 4, digest);
        }
      }
    }
  }
  return digest;
}

// 6. End-to-end exportAf3 across major dialects with inline templates + MSA + ligands
static std::string makeSynthCif(const std::string& seq, float xShift) {
  static const char* AA3[20] = {
      "ALA","CYS","ASP","GLU","PHE","GLY","HIS","ILE","LYS","LEU",
      "MET","ASN","PRO","GLN","ARG","SER","THR","VAL","TRP","TYR"
  };
  static const std::string AA1 = "ACDEFGHIKLMNPQRSTVWY";
  std::string s = "data_tmpl\n"
                  "_entry.id TMPL\n"
                  "loop_\n"
                  "_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n";
  for (size_t i = 0; i < seq.size(); ++i) {
    size_t idx = AA1.find(seq[i]);
    if (idx == std::string::npos) idx = 0;
    s += "1 " + std::to_string(i + 1) + " " + AA3[idx] + "\n";
  }
  s += "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
       "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
       "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
       "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n";
  int aid = 1;
  for (size_t i = 0; i < seq.size(); ++i) {
    size_t idx = AA1.find(seq[i]);
    if (idx == std::string::npos) idx = 0;
    const char* res = AA3[idx];
    const float x = xShift + (float)i * 3.8f;
    const float y = std::sin((float)i * 0.4f) * 2.0f;
    const float z = std::cos((float)i * 0.4f) * 2.0f;
    auto addAtom = [&](const char* sym, const char* nm, float dx, float dy, float dz) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "ATOM %d %s %s %s A 1 %zu %.3f %.3f %.3f A 1\n",
                    aid++, sym, nm, res, i + 1, x + dx, y + dy, z + dz);
      s += buf;
    };
    addAtom("N", "N", -1.2f, 0.4f, 0.0f);
    addAtom("C", "CA", 0.0f, 0.0f, 0.0f);
    addAtom("C", "C", 1.3f, 0.3f, 0.0f);
    addAtom("O", "O", 1.8f, 1.3f, 0.2f);
    if (idx != 5) addAtom("C", "CB", 0.1f, -1.2f, 0.6f);
  }
  return s;
}

static std::string jsonEscape(const std::string& in) {
  std::string out = "\"";
  for (unsigned char c : in) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out.push_back((char)c);
  }
  out.push_back('"');
  return out;
}

static uint64_t testExportAf3Dialects() {
  uint64_t digest = 14695981039346656037ULL;
  const std::string seqA = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
  const std::string seqB = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
  const std::string seqRna = "AUGCUAGCUAGC";
  auto makeA3m = [](const std::string& q, int rows, uint32_t seed) {
    std::mt19937 rng(seed);
    const std::string aa = "ACDEFGHIKLMNPQRSTVWY-";
    std::string a = ">query\n" + q + "\n";
    for (int r = 1; r < rows; ++r) {
      a += ">hit_" + std::to_string(r) + "_OS=Org" + std::to_string(r % 17) + "\n";
      std::string row = q;
      for (size_t c = 0; c < row.size(); ++c) {
        if ((rng() % 7) == 0) row[c] = aa[rng() % aa.size()];
      }
      a += row + "\n";
    }
    return a;
  };
  const std::string uA = makeA3m(seqA, 48, 11u);
  const std::string pA = makeA3m(seqA, 16, 22u);
  const std::string uB = makeA3m(seqB, 48, 33u);
  const std::string pB = makeA3m(seqB, 16, 44u);
  const std::string cifA1 = makeSynthCif(seqA, 0.0f);
  const std::string cifA2 = makeSynthCif(seqA, 5.0f);
  const std::string cifB1 = makeSynthCif(seqB, 10.0f);

  std::string mapA = "[";
  for (size_t i = 0; i < seqA.size(); ++i) mapA += (i ? "," : "") + std::to_string(i);
  mapA += "]";
  std::string mapB = "[";
  for (size_t i = 0; i < seqB.size(); ++i) mapB += (i ? "," : "") + std::to_string(i);
  mapB += "]";

  std::string jobJson = "{"
      "\"name\":\"m37_parity\",\"dialect\":\"alphafold3\",\"version\":1,"
      "\"modelSeeds\":[42],"
      "\"sequences\":["
        "{\"protein\":{\"id\":\"A\",\"sequence\":" + jsonEscape(seqA) +
          ",\"unpairedMsa\":" + jsonEscape(uA) + ",\"pairedMsa\":" + jsonEscape(pA) +
          ",\"templates\":["
            "{\"mmcif\":" + jsonEscape(cifA1) + ",\"queryIndices\":" + mapA + ",\"templateIndices\":" + mapA + "},"
            "{\"mmcif\":" + jsonEscape(cifA2) + ",\"queryIndices\":" + mapA + ",\"templateIndices\":" + mapA + "}"
          "]}},"
        "{\"protein\":{\"id\":\"B\",\"sequence\":" + jsonEscape(seqB) +
          ",\"unpairedMsa\":" + jsonEscape(uB) + ",\"pairedMsa\":" + jsonEscape(pB) +
          ",\"templates\":["
            "{\"mmcif\":" + jsonEscape(cifB1) + ",\"queryIndices\":" + mapB + ",\"templateIndices\":" + mapB + "}"
          "]}},"
        "{\"rna\":{\"id\":\"C\",\"sequence\":" + jsonEscape(seqRna) + "}},"
        "{\"ligand\":{\"id\":\"D\",\"smiles\":\"CC(=O)Oc1ccccc1C(=O)O\"}}"
      "]}";
  std::string hf3JobJson = "{"
      "\"name\":\"m37_hf3\",\"dialect\":\"alphafold3\",\"version\":1,"
      "\"modelSeeds\":[42],"
      "\"sequences\":["
        "{\"protein\":{\"id\":\"A\",\"sequence\":" + jsonEscape(seqA) +
          ",\"unpairedMsa\":" + jsonEscape(uA) + ",\"pairedMsa\":" + jsonEscape(pA) +
          ",\"templates\":[{\"mmcif\":" + jsonEscape(cifA1) + ",\"queryIndices\":" + mapA + ",\"templateIndices\":" + mapA + "}]}},"
        "{\"protein\":{\"id\":\"B\",\"sequence\":" + jsonEscape(seqB) +
          ",\"unpairedMsa\":" + jsonEscape(uB) + ",\"pairedMsa\":" + jsonEscape(pB) + "}},"
        "{\"rna\":{\"id\":\"C\",\"sequence\":" + jsonEscape(seqRna) + "}}"
      "]}";

  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / ("lf_m37_job_" + std::to_string(std::rand()));
  std::filesystem::create_directories(tmpDir);
  const std::string jobPath = (tmpDir / "job.json").string();
  const std::string hf3Path = (tmpDir / "hf3.json").string();
  { std::ofstream f(jobPath, std::ios::binary); f << jobJson; }
  { std::ofstream f(hf3Path, std::ios::binary); f << hf3JobJson; }

  const std::vector<std::string> families = {
      "protenix2", "mol1", "opendde_v2", "boltz2", "openbind0",
      "rosettafold3", "chai1", "alphafold3", "openfold3"
  };
  for (const auto& fam : families) {
    lf::Args args({"--no-weights", "--family=" + fam, "--job=" + jobPath});
    lf::Af3Export res = lf::exportAf3(args);
    check(res.tokens > 0 && res.entries.words() > 0, "exportAf3 non-empty " + fam);
    const uint64_t h = hashEntries(res.entries);
    digest = fnv1a(&h, sizeof(h), digest);
    digest = fnv1a(res.pdb.data(), res.pdb.size(), digest);
    std::printf("  dialect %-12s tokens=%d words=%zu digest=%016llx\n",
                fam.c_str(), res.tokens, res.entries.words(), (unsigned long long)h);
  }
  {
    lf::Args args({"--no-weights", "--family=helixfold3", "--job=" + hf3Path});
    lf::Af3Export res = lf::exportAf3(args);
    check(res.tokens > 0 && res.entries.words() > 0, "exportAf3 non-empty helixfold3");
    const uint64_t h = hashEntries(res.entries);
    digest = fnv1a(&h, sizeof(h), digest);
    digest = fnv1a(res.pdb.data(), res.pdb.size(), digest);
    std::printf("  dialect %-12s tokens=%d words=%zu digest=%016llx\n",
                "helixfold3", res.tokens, res.entries.words(), (unsigned long long)h);
  }
  std::error_code ec;
  std::filesystem::remove_all(tmpDir, ec);
  return digest;
}

}  // namespace

int main() {
  const uint64_t d1 = testRawWordsAndEntriesWrite();
  const uint64_t d2 = testPackMsaCellsRaw();
  const uint64_t d3 = testJsonStringUnescapeFuzz();
  const uint64_t d4 = testAddStructuralParity();
  const uint64_t d5 = testTemplateSinksParity();
  const uint64_t d6 = testExportAf3Dialects();
  uint64_t total = 14695981039346656037ULL;
  for (uint64_t d : {d1, d2, d3, d4, d5, d6}) total = fnv1a(&d, sizeof(d), total);
  std::printf("stream_entries_templates_perf_parity_test: OK (%d checks) DIFFS=0\n"
              "  digests: raw=%016llx pack=%016llx json=%016llx struct=%016llx tmpl=%016llx e2e=%016llx total=%016llx\n",
              gChecks,
              (unsigned long long)d1, (unsigned long long)d2, (unsigned long long)d3,
              (unsigned long long)d4, (unsigned long long)d5, (unsigned long long)d6,
              (unsigned long long)total);
  return 0;
}
