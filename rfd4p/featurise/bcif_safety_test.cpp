// Offline ASan/UBSan regression for rfd4p::bcif::text UB, null/bounds safety, and CIF name canonicalization.
// c++ -std=c++17 -O2 -fsanitize=address,undefined rfd4p/featurise/bcif_safety_test.cpp -o /tmp/bcif_safety_test && /tmp/bcif_safety_test
#include "bcif.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace rfd4p::bcif;

static std::string mpStr(const std::string& s) {
  std::string o;
  if (s.size() < 32) o.push_back((char)(0xa0 | s.size()));
  else { o.push_back((char)0xd9); o.push_back((char)s.size()); }
  return o + s;
}
static std::string mpBin(const std::string& s) {
  std::string o;
  o.push_back((char)0xc4); o.push_back((char)s.size());
  return o + s;
}
static std::string mpInt(int v) {
  if (v >= 0 && v < 128) return std::string(1, (char)(uint8_t)v);
  std::string o(3, '\0');
  o[0] = (char)0xcd;
  o[1] = (char)((v >> 8) & 0xff);
  o[2] = (char)(v & 0xff);
  return o;
}
static std::string mpArr(const std::vector<std::string>& xs) {
  std::string o(1, (char)(0x90 | xs.size()));
  for (const auto& x : xs) o += x;
  return o;
}
static std::string mpMap(const std::vector<std::pair<std::string, std::string>>& kvs) {
  std::string o(1, (char)(0x80 | kvs.size()));
  for (const auto& [k, v] : kvs) o += mpStr(k) + v;
  return o;
}

template <class F>
static void expectThrows(F fn) {
  bool threw = false;
  try { fn(); } catch (const std::runtime_error&) { threw = true; }
  assert(threw);
}

int main() {
  // 1. text() must not invoke float-to-int UB on NaN, +/-Inf, or |x| >= 2^63.
  assert(text(42.0) == "42");
  assert(!text(NAN).empty());
  assert(!text(INFINITY).empty());
  assert(!text(-INFINITY).empty());
  assert(!text(1e20).empty());

  // 2. Missing required fields in BinaryCIF must throw rather than null-deref SIGSEGV.
  expectThrows([] {
    const std::string bad = mpMap({{"dataBlocks", mpArr({mpMap({})})}});
    (void)parseBinaryBlock(bad);
  });

  // 3. Out-of-range StringArray index must throw rather than heap OOB read.
  expectThrows([] {
    Msg data; data.k = Msg::Bin; data.s = std::string(1, (char)5); // index 5 out of 1 string
    Msg enc; enc.k = Msg::Arr;
    Msg sa; sa.k = Msg::Map;
    auto put = [&](Msg& m, const std::string& k, Msg v) { m.m.push_back({k, std::move(v)}); };
    Msg kind; kind.k = Msg::Str; kind.s = "StringArray"; put(sa, "kind", kind);
    Msg sd; sd.k = Msg::Str; sd.s = "CA"; put(sa, "stringData", sd);
    Msg off; off.k = Msg::Bin; off.s = std::string("\x00\x02", 2); put(sa, "offsets", off);
    Msg ba; ba.k = Msg::Map;
    Msg bak; bak.k = Msg::Str; bak.s = "ByteArray"; put(ba, "kind", bak);
    Msg bat; bat.k = Msg::Int; bat.i = 4; put(ba, "type", bat); // uint8
    Msg baArr; baArr.k = Msg::Arr; baArr.a.push_back(ba);
    put(sa, "offsetEncoding", baArr);
    put(sa, "dataEncoding", baArr);
    enc.a.push_back(sa);
    (void)decode(data, enc);
  });

  // 4. Case canonicalization (_ATOM_SITE / cartn_x -> atom_site / Cartn_x) and duplicate column rejection.
  auto makeCol = [](const std::string& name, uint8_t val) {
    const std::string enc = mpArr({mpMap({{"kind", mpStr("ByteArray")}, {"type", mpInt(4)}})});
    const std::string data = mpMap({{"data", mpBin(std::string(1, (char)val))}, {"encoding", enc}});
    return mpMap({{"name", mpStr(name)}, {"data", data}});
  };
  const std::string okBytes = mpMap({{"dataBlocks", mpArr({mpMap({
      {"categories", mpArr({mpMap({
          {"name", mpStr("_ATOM_SITE")},
          {"columns", mpArr({makeCol("cartn_x", 7)})}
      })})}
  })})}});
  const auto blk = parseBinaryBlock(okBytes);
  assert(blk.count("atom_site") && blk.at("atom_site").count("Cartn_x"));
  assert(blk.at("atom_site").at("Cartn_x") == std::vector<std::string>{"7"});

  const std::string dupBytes = mpMap({{"dataBlocks", mpArr({mpMap({
      {"categories", mpArr({mpMap({
          {"name", mpStr("_atom_site")},
          {"columns", mpArr({makeCol("Cartn_x", 1), makeCol("cartn_x", 2)})}
      })})}
  })})}});
  expectThrows([&] { (void)parseBinaryBlock(dupBytes); });

  // 5. IntervalQuantization precision on finite ranges (hi - lo avoids ULP loss from hi/denom - lo/denom).
  {
    auto mpF64 = [](double v) {
      std::string s(1, (char)0xcb);
      uint64_t u;
      std::memcpy(&u, &v, 8);
      for (int i = 7; i >= 0; --i) s.push_back((char)((u >> (8 * i)) & 0xff));
      return s;
    };
    uint16_t rawVals[2] = {500, 999};
    std::string bin(4, '\0');
    std::memcpy(&bin[0], rawVals, 4);
    const std::string enc = mpArr({
      mpMap({{"kind", mpStr("IntervalQuantization")}, {"min", mpF64(1000.0)}, {"max", mpF64(1000.1)}, {"numSteps", mpInt(1000)}}),
      mpMap({{"kind", mpStr("ByteArray")}, {"type", mpInt(5)}})   // uint16
    });
    const std::string col = mpMap({{"name", mpStr("Cartn_x")}, {"data", mpMap({{"data", mpBin(bin)}, {"encoding", enc}})}});
    const std::string iqBytes = mpMap({{"dataBlocks", mpArr({mpMap({
      {"categories", mpArr({mpMap({{"name", mpStr("atom_site")}, {"columns", mpArr({col})}})})}
    })})}});
    const auto iqBlk = parseBinaryBlock(iqBytes);
    const auto& vals = iqBlk.at("atom_site").at("Cartn_x");
    const double got = std::stod(vals.at(0));
    const double want = 1000.0 + (1000.1 - 1000.0) / 999.0 * 500.0;
    assert(std::fabs(got - want) <= 1e-14);
    assert(std::fabs(std::stod(vals.at(1)) - 1000.1) <= 1e-14);
  }

  // 6. readStructureFile handles gzipped file named "-" cleanly even with STDOUT_FILENO closed.
  {
    // Minimal valid gzip stream for "hello\n"
    static const unsigned char gzHello[] = {
      0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
      0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0xe7, 0x02, 0x00, 0x20, 0x30,
      0x3a, 0x36, 0x06, 0x00, 0x00, 0x00
    };
    char dirTmpl[] = "/tmp/bcif_dash_XXXXXX";
    char* dir = mkdtemp(dirTmpl);
    assert(dir != nullptr);
    const std::string dashPath = std::string(dir) + "/-";
    FILE* f = fopen(dashPath.c_str(), "wb");
    assert(f != nullptr);
    assert(fwrite(gzHello, 1, sizeof gzHello, f) == sizeof gzHello);
    fclose(f);
    const pid_t cpid = fork();
    assert(cpid >= 0);
    if (cpid == 0) {
      if (chdir(dir) != 0) _exit(2);
      close(STDOUT_FILENO);
      bool ok = false;
      try {
        const std::string out = readStructureFile("-", &ok);
        _exit(ok && out == "hello\n" ? 0 : 3);
      } catch (...) {
        _exit(4);
      }
    }
    int st = 0;
    while (waitpid(cpid, &st, 0) < 0 && errno == EINTR) {}
    unlink(dashPath.c_str());
    rmdir(dir);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  }

  // 7. StringArray must reject non-integer float offsets and indices (positive and negative).
  {
    auto floatBin = [](const std::vector<float>& xs) {
      std::string s(xs.size() * 4, '\0');
      std::memcpy(&s[0], xs.data(), s.size());
      return s;
    };
    auto decodeStringArray = [&](const std::string& offBytes, int offType,
                                 const std::string& idxBytes, int idxType) {
      Msg data; data.k = Msg::Bin; data.s = idxBytes;
      Msg enc; enc.k = Msg::Arr;
      Msg sa; sa.k = Msg::Map;
      auto put = [&](Msg& m, const std::string& k, Msg v) { m.m.push_back({k, std::move(v)}); };
      auto mkBa = [&](int t) {
        Msg ba; ba.k = Msg::Map;
        Msg k; k.k = Msg::Str; k.s = "ByteArray"; put(ba, "kind", k);
        Msg ty; ty.k = Msg::Int; ty.i = t; put(ba, "type", ty);
        Msg arr; arr.k = Msg::Arr; arr.a.push_back(ba);
        return arr;
      };
      Msg kind; kind.k = Msg::Str; kind.s = "StringArray"; put(sa, "kind", kind);
      Msg sd; sd.k = Msg::Str; sd.s = "ABCD"; put(sa, "stringData", sd);
      Msg off; off.k = Msg::Bin; off.s = offBytes; put(sa, "offsets", off);
      put(sa, "offsetEncoding", mkBa(offType));
      put(sa, "dataEncoding", mkBa(idxType));
      enc.a.push_back(sa);
      (void)decode(data, enc);
    };
    // Float32 offsets {0.9f, 3.7f} (ByteArray type 32 = float32)
    expectThrows([&] {
      decodeStringArray(floatBin({0.9f, 3.7f}), 32, std::string(1, '\x00'), 4);
    });
    // Float32 positive non-integer index {0.9f}
    expectThrows([&] {
      decodeStringArray(std::string("\x00\x04", 2), 4, floatBin({0.9f}), 32);
    });
    // Float32 negative non-integer index {-0.5f}
    expectThrows([&] {
      decodeStringArray(std::string("\x00\x04", 2), 4, floatBin({-0.5f}), 32);
    });
  }

  // MessagePack uint64 (0xcf) >= 2^63 must remain positive (not sign-wrap to negative long long).
  {
    std::string raw(9, '\0');
    raw[0] = (char)0xcf;
    for (int i = 1; i < 9; ++i) raw[i] = (char)0xff;
    Unpacker u(raw);
    const Msg m = u.value();
    if (m.k != Msg::UInt || m.u != UINT64_MAX || !(m.num() > 1.8e19)) {
      std::cerr << "FAIL: uint64(UINT64_MAX) wrapped or decoded wrong\n";
      return 1;
    }
    // FixedPoint with uint64(UINT64_MAX) factor yields positive ~5.42e-19, never -10.
    Msg data; data.k = Msg::Bin; data.s = std::string(1, '\x0a');
    Msg enc; enc.k = Msg::Arr;
    Msg fp; fp.k = Msg::Map;
    { Msg k; k.k = Msg::Str; k.s = "FixedPoint"; fp.m.push_back({"kind", k}); }
    fp.m.push_back({"factor", m});
    Msg ba; ba.k = Msg::Map;
    { Msg k; k.k = Msg::Str; k.s = "ByteArray"; ba.m.push_back({"kind", k}); }
    { Msg t; t.k = Msg::Int; t.i = 4; ba.m.push_back({"type", t}); }
    enc.a.push_back(fp);
    enc.a.push_back(ba);
    const Column col = decode(data, enc);
    if (col.num.size() != 1 || !(col.num[0] > 0.0 && col.num[0] < 1e-17)) {
      std::cerr << "FAIL: FixedPoint(UINT64_MAX) produced wrong value: " << col.num[0] << "\n";
      return 1;
    }
  }

  // Delta with non-finite origin (NaN / +/-Inf) must throw rather than emitting NaN/Inf across all rows.
  for (double badOrigin : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
    expectThrows([&] {
      Msg data; data.k = Msg::Bin; data.s = std::string(1, '\x01');
      Msg enc; enc.k = Msg::Arr;
      Msg dl; dl.k = Msg::Map;
      { Msg k; k.k = Msg::Str; k.s = "Delta"; dl.m.push_back({"kind", k}); }
      { Msg o; o.k = Msg::Float; o.f = badOrigin; dl.m.push_back({"origin", o}); }
      Msg ba; ba.k = Msg::Map;
      { Msg k; k.k = Msg::Str; k.s = "ByteArray"; ba.m.push_back({"kind", k}); }
      { Msg t; t.k = Msg::Int; t.i = 4; ba.m.push_back({"type", t}); }
      enc.a.push_back(dl);
      enc.a.push_back(ba);
      (void)decode(data, enc);
    });
  }

  // readStructureFile with nullptr ok must not dereference null when file is missing.
  {
    const std::string got = readStructureFile("/tmp/bcif_nonexistent_file_000000.cif", nullptr);
    if (!got.empty()) { std::cerr << "FAIL: nonexistent readStructureFile returned non-empty\n"; return 1; }
  }

  std::cout << "bcif safety, UB, and canonicalization tests passed\n";
  return 0;
}
