// Offline regression for rfd4p input parser safety:
//   - bcif.h: Unpacker and StringArray decode recursion limits, ByteArray/IntegerPacking float-to-int validation,
//             and cumulative RunLength output cap
//   - selection.h: O(1) res_id range representation avoiding OOM/DoS and LLONG_MAX signed overflow wraparound
//   - fresh.h: altloc spatial clash grid bounds check before float-to-int64 conversion
// c++ -std=c++20 -O2 -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise rfd4p/featurise/parser_safety_test.cpp -o /tmp/rfd4p_parser_safety_test && /tmp/rfd4p_parser_safety_test
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bcif.h"
#include "fresh.h"
#include "selection.h"

static bool throwsRuntime(const std::function<void()>& fn) {
  try {
    fn();
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

static rfd4p::bcif::Msg makeStr(const std::string& s) {
  rfd4p::bcif::Msg m;
  m.k = rfd4p::bcif::Msg::Str;
  m.s = s;
  return m;
}
static rfd4p::bcif::Msg makeBin(const std::string& s) {
  rfd4p::bcif::Msg m;
  m.k = rfd4p::bcif::Msg::Bin;
  m.s = s;
  return m;
}
static rfd4p::bcif::Msg makeBool(bool b) {
  rfd4p::bcif::Msg m;
  m.k = rfd4p::bcif::Msg::Bool;
  m.b = b;
  return m;
}
static rfd4p::bcif::Msg makeFloat(double f) {
  rfd4p::bcif::Msg m;
  m.k = rfd4p::bcif::Msg::Float;
  m.f = f;
  return m;
}
static rfd4p::bcif::Msg makeInt(long long i) {
  rfd4p::bcif::Msg m;
  m.k = rfd4p::bcif::Msg::Int;
  m.i = i;
  return m;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "all";
  int failed = 0;
  auto check = [&](bool ok, const char* msg) {
    if (!ok) {
      std::cerr << "FAIL: " << msg << "\n";
      ++failed;
    }
  };

  auto runBcifDepth = [&] {
    std::string nested(10000, (char)0x91);
    nested.push_back((char)0xc0);
    check(throwsRuntime([&] { (void)rfd4p::bcif::parseBinaryBlock(nested); }),
          "bcif::parseBinaryBlock rejects deeply nested MessagePack without stack overflow");
  };

  auto runBcifDecodeDepth = [&] {
    rfd4p::bcif::Msg data = makeBin("");
    rfd4p::bcif::Msg emptyArr;
    emptyArr.k = rfd4p::bcif::Msg::Arr;
    rfd4p::bcif::Msg enc;
    enc.k = rfd4p::bcif::Msg::Arr;
    for (int i = 0; i < 1000; ++i) {
      rfd4p::bcif::Msg sa;
      sa.k = rfd4p::bcif::Msg::Map;
      sa.m.push_back({"kind", makeStr("StringArray")});
      sa.m.push_back({"offsets", makeBin("")});
      sa.m.push_back({"stringData", makeStr("")});
      sa.m.push_back({"dataEncoding", emptyArr});
      sa.m.push_back({"offsetEncoding", std::move(enc)});
      rfd4p::bcif::Msg next;
      next.k = rfd4p::bcif::Msg::Arr;
      next.a.push_back(std::move(sa));
      enc = std::move(next);
    }
    check(throwsRuntime([&] { (void)rfd4p::bcif::decode(data, enc); }),
          "bcif::decode rejects deeply nested StringArray encodings without stack overflow");
  };

  auto runBcifEncNums = [&] {
    // ByteArray with float type (NaN, 1.5, 1e30).
    for (double badType : {(double)NAN, 1.5, 1e30}) {
      rfd4p::bcif::Msg ba;
      ba.k = rfd4p::bcif::Msg::Map;
      ba.m.push_back({"kind", makeStr("ByteArray")});
      ba.m.push_back({"type", makeFloat(badType)});
      rfd4p::bcif::Msg enc;
      enc.k = rfd4p::bcif::Msg::Arr;
      enc.a.push_back(ba);
      check(throwsRuntime([&] { (void)rfd4p::bcif::decode(makeBin(std::string(4, '\0')), enc); }),
            "bcif::decode rejects non-integer/out-of-range ByteArray type");
    }

    // IntegerPacking with byteCount = 1e30, NaN, 1.5, 4.
    for (double badBc : {1e30, (double)NAN, 1.5, 4.0}) {
      rfd4p::bcif::Msg ba;
      ba.k = rfd4p::bcif::Msg::Map;
      ba.m.push_back({"kind", makeStr("ByteArray")});
      ba.m.push_back({"type", makeInt(4)});
      rfd4p::bcif::Msg ip;
      ip.k = rfd4p::bcif::Msg::Map;
      ip.m.push_back({"kind", makeStr("IntegerPacking")});
      ip.m.push_back({"isUnsigned", makeBool(true)});
      ip.m.push_back({"byteCount", makeFloat(badBc)});
      rfd4p::bcif::Msg enc;
      enc.k = rfd4p::bcif::Msg::Arr;
      enc.a.push_back(ip);
      enc.a.push_back(ba);
      check(throwsRuntime([&] { (void)rfd4p::bcif::decode(makeBin(std::string(1, '\x05')), enc); }),
            "bcif::decode rejects invalid IntegerPacking byteCount");
    }
  };

  auto runSelRange = [&] {
    std::atomic<bool> done{false};
    std::thread wd([&] {
      for (int i = 0; i < 150; ++i) {
        if (done.load()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      std::cerr << "FAIL: selection::pathMask hung/OOM on res_id range\n";
      std::fflush(stderr);
      std::_Exit(1);
    });
    rfd4p::atoms::AtomArray a;
    a.site.n = 2;
    a.site.chainId = {"A", "A"};
    a.site.resName = {"ALA", "GLY"};
    a.site.resId = {5, 100};
    a.site.atomName = {"CA", "CA"};
    auto m1 = rfd4p::selection::query::pathMask(a, "A/*/[1-500000000]/*");
    check(rfd4p::selection::query::truthy(m1[0]) && rfd4p::selection::query::truthy(m1[1]),
          "huge ascending range matches 5 and 100 in O(1)");
    auto m2 = rfd4p::selection::query::pathMask(a, "A/*/[10-1]/*");
    check(rfd4p::selection::query::truthy(m2[0]) && !rfd4p::selection::query::truthy(m2[1]),
          "descending range matches 5 and excludes 100");
    auto m3 = rfd4p::selection::query::pathMask(a, "A/*/[9223372036854775806-9223372036854775807]/*");
    check(!rfd4p::selection::query::truthy(m3[0]) && !rfd4p::selection::query::truthy(m3[1]),
          "LLONG_MAX range terminates cleanly without signed overflow");
    check(throwsRuntime([&] { (void)rfd4p::selection::query::pathMask(a, "A/*/[99999999999999999999999-1]/*"); }),
          "overflowing res_id range bound is rejected");
    done = true;
    wd.join();
  };

  auto runValidBcif = [&] {
    rfd4p::bcif::Msg ba;
    ba.k = rfd4p::bcif::Msg::Map;
    ba.m.push_back({"kind", makeStr("ByteArray")});
    ba.m.push_back({"type", makeInt(4)});
    rfd4p::bcif::Msg ip;
    ip.k = rfd4p::bcif::Msg::Map;
    ip.m.push_back({"kind", makeStr("IntegerPacking")});
    ip.m.push_back({"isUnsigned", makeBool(true)});
    ip.m.push_back({"byteCount", makeInt(1)});
    rfd4p::bcif::Msg enc;
    enc.k = rfd4p::bcif::Msg::Arr;
    enc.a.push_back(ip);
    enc.a.push_back(ba);
    auto col = rfd4p::bcif::decode(makeBin(std::string("\xff\x01", 2)), enc);
    check(col.num.size() == 1 && col.num[0] == 256.0, "valid IntegerPacking decodes 0xff,0x01 -> 256");
  };

  auto runBcifRunLengthCap = [&] {
    // Two RunLength pairs each <= 1e8 individually (6e7 + 6e7 = 1.2e8 > 1e8 cumulative cap).
    std::string bytes(4 * 4, '\0');
    const uint32_t vals[4] = {1u, 60000000u, 2u, 60000000u};
    std::memcpy(&bytes[0], vals, sizeof vals);
    rfd4p::bcif::Msg ba;
    ba.k = rfd4p::bcif::Msg::Map;
    ba.m.push_back({"kind", makeStr("ByteArray")});
    ba.m.push_back({"type", makeInt(6)});  // uint32
    rfd4p::bcif::Msg rl;
    rl.k = rfd4p::bcif::Msg::Map;
    rl.m.push_back({"kind", makeStr("RunLength")});
    rfd4p::bcif::Msg enc;
    enc.k = rfd4p::bcif::Msg::Arr;
    enc.a.push_back(rl);
    enc.a.push_back(ba);
    check(throwsRuntime([&] { (void)rfd4p::bcif::decode(makeBin(bytes), enc); }),
          "bcif::decode rejects cumulative RunLength output exceeding cap");
  };

  if (mode == "bcif_depth") runBcifDepth();
  else if (mode == "bcif_decode_depth") runBcifDecodeDepth();
  else if (mode == "bcif_enc_nums") runBcifEncNums();
  else if (mode == "bcif_runlength") runBcifRunLengthCap();
  else if (mode == "sel_range") runSelRange();
  else if (mode == "fresh_cellof") {
    rfd4p::fresh::Row r;
    r.group = "ATOM"; r.element = "C"; r.atom = "CA"; r.alt = "A";
    r.comp = "ALA"; r.chain = "A"; r.entity = "1"; r.auth = "1";
    r.occupancy = "1"; r.b = "0"; r.charge = "0"; r.seq = 1; r.labelled = true;
    r.xyz[0] = 1e30; r.xyz[1] = 0.0; r.xyz[2] = 0.0;
    rfd4p::cif::Block b;
    rfd4p::fresh::Lookup lookup;
    auto out = rfd4p::fresh::selectAltlocsClashAware({r}, b, lookup);
    std::cerr << "FAIL: selectAltlocsClashAware accepted xyz=1e30 (rows=" << out.size() << ")\n";
    return 0;  // before patch returns 0 without refusing; after patch calls refuse() -> exit 1
  } else {
    runBcifDepth();
    runBcifDecodeDepth();
    runBcifEncNums();
    runBcifRunLengthCap();
    runSelRange();
    runValidBcif();
  }

  if (failed) return 1;
  std::cout << "PASS: rfd4p parser safety tests passed (" << mode << ")\n";
  return 0;
}
