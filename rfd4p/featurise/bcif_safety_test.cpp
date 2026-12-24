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
static std::string mpInt(int v) { return std::string(1, (char)(uint8_t)v); }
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

  std::cout << "bcif safety, UB, and canonicalization tests passed\n";
  return 0;
}
