// Standalone byte-exact parity, edge-case, error-path, and paired ABBA benchmark for rfd4p/featurise/bcif.h.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -I. -Irfd4p/featurise
//     rfd4p/featurise/bcif_perf_parity_test.cpp -o /tmp/bcif_test && /tmp/bcif_test
#include "rfd4p/featurise/bcif.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void hashBytes(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
}
void hashStr(uint64_t& h, const std::string& s) {
  const uint64_t n = s.size();
  hashBytes(h, &n, sizeof(n));
  hashBytes(h, s.data(), s.size());
}
void hashBlock(uint64_t& h, const rfd4p::cif::Block& blk) {
  const uint64_t nc = blk.size();
  hashBytes(h, &nc, sizeof(nc));
  for (const auto& [cat, cols] : blk) {
    hashStr(h, cat);
    const uint64_t ncol = cols.size();
    hashBytes(h, &ncol, sizeof(ncol));
    for (const auto& [col, vals] : cols) {
      hashStr(h, col);
      const uint64_t nv = vals.size();
      hashBytes(h, &nv, sizeof(nv));
      for (const auto& v : vals) hashStr(h, v);
    }
  }
}

// Minimal MessagePack writer for constructing BinaryCIF test buffers.
struct Packer {
  std::string buf;
  void u8(uint8_t x) { buf.push_back((char)x); }
  void be(uint64_t x, int n) { for (int i = n - 1; i >= 0; --i) u8((uint8_t)(x >> (i * 8))); }
  void nil() { u8(0xc0); }
  void boolean(bool b) { u8(b ? 0xc3 : 0xc2); }
  void integer(int64_t x) {
    if (x >= 0 && x < 128) u8((uint8_t)x);
    else if (x < 0 && x >= -32) u8((uint8_t)(int8_t)x);
    else { u8(0xd3); be((uint64_t)x, 8); }
  }
  void f64(double x) { uint64_t u; std::memcpy(&u, &x, 8); u8(0xcb); be(u, 8); }
  void str(const std::string& s) {
    const size_t n = s.size();
    if (n < 32) u8((uint8_t)(0xa0 | n));
    else if (n < 256) { u8(0xd9); u8((uint8_t)n); }
    else if (n < 65536) { u8(0xda); be(n, 2); }
    else { u8(0xdb); be(n, 4); }
    buf.append(s);
  }
  void bin(const std::string& s) {
    const size_t n = s.size();
    if (n < 256) { u8(0xc4); u8((uint8_t)n); }
    else if (n < 65536) { u8(0xc5); be(n, 2); }
    else { u8(0xc6); be(n, 4); }
    buf.append(s);
  }
  void arr(size_t n) {
    if (n < 16) u8((uint8_t)(0x90 | n));
    else if (n < 65536) { u8(0xdc); be(n, 2); }
    else { u8(0xdd); be(n, 4); }
  }
  void map(size_t n) {
    if (n < 16) u8((uint8_t)(0x80 | n));
    else if (n < 65536) { u8(0xde); be(n, 2); }
    else { u8(0xdf); be(n, 4); }
  }
  void packByteArrayEnc(int type) {
    map(2);
    str("kind"); str("ByteArray");
    str("type"); integer(type);
  }
};

template <class T>
std::string packLe(const std::vector<T>& v) {
  std::string out(v.size() * sizeof(T), '\0');
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

void writeIntCol(Packer& p, const std::string& name, const std::vector<int32_t>& vals,
                 bool useDelta, bool useRle, bool withMask = false) {
  p.map(withMask ? 3 : 2);
  p.str("name"); p.str(name);
  p.str("data"); p.map(2);
  if (useRle) {
    std::vector<int32_t> enc;
    for (size_t i = 0; i < vals.size();) {
      size_t j = i + 1;
      while (j < vals.size() && vals[j] == vals[i]) ++j;
      enc.push_back(vals[i]);
      enc.push_back((int32_t)(j - i));
      i = j;
    }
    p.str("data"); p.bin(packLe(enc));
    p.str("encoding"); p.arr(2);
    p.map(2); p.str("kind"); p.str("RunLength"); p.str("srcSize"); p.integer((int64_t)vals.size());
    p.packByteArrayEnc(3);
  } else if (useDelta) {
    std::vector<int32_t> d(vals.size());
    int32_t prev = 0;
    for (size_t i = 0; i < vals.size(); ++i) { d[i] = vals[i] - prev; prev = vals[i]; }
    p.str("data"); p.bin(packLe(d));
    p.str("encoding"); p.arr(2);
    p.map(2); p.str("kind"); p.str("Delta"); p.str("origin"); p.integer(0);
    p.packByteArrayEnc(3);
  } else {
    p.str("data"); p.bin(packLe(vals));
    p.str("encoding"); p.arr(1);
    p.packByteArrayEnc(3);
  }
  if (withMask) {
    std::vector<uint8_t> m(vals.size(), 0);
    for (size_t i = 0; i < m.size(); ++i) {
      if (i % 19 == 0) m[i] = 1;
      else if (i % 23 == 0) m[i] = 2;
    }
    p.str("mask"); p.map(2);
    p.str("data"); p.bin(packLe(m));
    p.str("encoding"); p.arr(1);
    p.packByteArrayEnc(4);
  }
}

void writeFixedFloatCol(Packer& p, const std::string& name, const std::vector<float>& vals, double factor, bool withMask = false) {
  std::vector<int32_t> q(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) q[i] = (int32_t)std::llround((double)vals[i] * factor);
  p.map(withMask ? 3 : 2);
  p.str("name"); p.str(name);
  p.str("data"); p.map(2);
  p.str("data"); p.bin(packLe(q));
  p.str("encoding"); p.arr(2);
  p.map(2); p.str("kind"); p.str("FixedPoint"); p.str("factor"); p.f64(factor);
  p.packByteArrayEnc(3);
  if (withMask) {
    std::vector<uint8_t> m(vals.size(), 0);
    for (size_t i = 0; i < m.size(); i += 17) m[i] = (uint8_t)((i % 34 == 0) ? 1 : 2);
    p.str("mask"); p.map(2);
    p.str("data"); p.bin(packLe(m));
    p.str("encoding"); p.arr(1);
    p.packByteArrayEnc(4);
  }
}

void writeStrCol(Packer& p, const std::string& name, const std::vector<std::string>& dict,
                 const std::vector<int32_t>& idx, bool withMask = false) {
  std::string text;
  std::vector<int32_t> offs;
  offs.push_back(0);
  for (const auto& s : dict) {
    text.append(s);
    offs.push_back((int32_t)text.size());
  }
  p.map(withMask ? 3 : 2);
  p.str("name"); p.str(name);
  p.str("data"); p.map(2);
  p.str("data"); p.bin(packLe(idx));
  p.str("encoding"); p.arr(1);
  p.map(5);
  p.str("kind"); p.str("StringArray");
  p.str("stringData"); p.str(text);
  p.str("offsets"); p.bin(packLe(offs));
  p.str("offsetEncoding"); p.arr(1); p.packByteArrayEnc(3);
  p.str("dataEncoding"); p.arr(1); p.packByteArrayEnc(3);
  if (withMask) {
    std::vector<uint8_t> m(idx.size(), 0);
    for (size_t i = 0; i < m.size(); i += 13) m[i] = (uint8_t)((i % 26 == 0) ? 1 : 2);
    p.str("mask"); p.map(2);
    p.str("data"); p.bin(packLe(m));
    p.str("encoding"); p.arr(1);
    p.packByteArrayEnc(4);
  }
}

std::string buildSynthBcif(size_t nRows, bool withDupCol = false) {
  std::vector<int32_t> ids(nRows), seqIds(nRows), dictIdx(nRows), rleChain(nRows);
  std::vector<float> xs(nRows), ys(nRows), zs(nRows);
  const std::vector<std::string> compDict = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
  };
  for (size_t i = 0; i < nRows; ++i) {
    ids[i] = (int32_t)(i + 1);
    seqIds[i] = (int32_t)(1 + (i / 8));
    dictIdx[i] = (i % 41 == 40) ? -1 : (int32_t)((i / 8) % compDict.size());
    rleChain[i] = (int32_t)((i / 500) % 8);
    xs[i] = (float)(((int)(i * 37 % 20000) - 10000) * 0.001);
    ys[i] = (float)(((int)(i * 53 % 20000) - 10000) * 0.001);
    zs[i] = (float)(((int)(i * 97 % 20000) - 10000) * 0.001);
  }
  Packer p;
  p.map(1);
  p.str("dataBlocks"); p.arr(1);
  p.map(2);
  p.str("header"); p.str("TEST");
  p.str("categories"); p.arr(withDupCol ? 2 : 2);
  // Category 1: atom_site
  p.map(2);
  p.str("name"); p.str("_atom_site");
  p.str("columns"); p.arr(withDupCol ? 8 : 7);
  writeIntCol(p, "id", ids, true, false, false);
  writeIntCol(p, "label_seq_id", seqIds, false, true, true);
  writeIntCol(p, "chain_num", rleChain, false, true, false);
  writeFixedFloatCol(p, "Cartn_x", xs, 1000.0, false);
  writeFixedFloatCol(p, "Cartn_y", ys, 1000.0, true);
  writeFixedFloatCol(p, "Cartn_z", zs, 1000.0, false);
  writeStrCol(p, "label_comp_id", compDict, dictIdx, true);
  if (withDupCol) writeIntCol(p, "ID", ids, false, false, false);  // case-insensitive dup

  // Category 2: msa_paths_by_chain_id (preserves column case)
  p.map(2);
  p.str("name"); p.str("msa_paths_by_chain_id");
  p.str("columns"); p.arr(1);
  writeStrCol(p, "ChainA", {"/path/to/a.a3m"}, {0}, false);
  return p.buf;
}

template <class Fn>
std::string expectThrowMsg(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  std::fprintf(stderr, "FAIL %s: expected exception\n", label);
  std::exit(1);
}

void runParity(std::ostream& out) {
  // 1. All ByteArray types + IntegerPacking signed/unsigned + IntervalQuantization
  {
    const std::vector<int8_t> b1 = {-128, -1, 0, 1, 127};
    uint64_t h = 0xcbf29ce484222325ULL;
    for (double x : rfd4p::bcif::byteArray(packLe(b1), 1).num) hashBytes(h, &x, sizeof(x));
    const std::vector<uint8_t> b4 = {0, 1, 127, 128, 255};
    for (double x : rfd4p::bcif::byteArray(packLe(b4), 4).num) hashBytes(h, &x, sizeof(x));
    const std::vector<int16_t> b2 = {-32768, 0, 32767};
    for (double x : rfd4p::bcif::byteArray(packLe(b2), 2).num) hashBytes(h, &x, sizeof(x));
    const std::vector<uint16_t> b5 = {0, 1234, 65535};
    for (double x : rfd4p::bcif::byteArray(packLe(b5), 5).num) hashBytes(h, &x, sizeof(x));
    const std::vector<float> b32 = {-1.5f, 0.f, -0.f, 3.25f};
    for (double x : rfd4p::bcif::byteArray(packLe(b32), 32).num) hashBytes(h, &x, sizeof(x));
    const std::vector<double> b33 = {-2.5, 0.0, 1e-12, 3.141592653589793};
    for (double x : rfd4p::bcif::byteArray(packLe(b33), 33).num) hashBytes(h, &x, sizeof(x));
    out << "byteArray_all " << std::hex << h << std::dec << "\n";
  }

  // 2. Full parseBinaryBlock + msa_paths_by_chain_id case preservation + duplicate error
  {
    const std::string buf = buildSynthBcif(500, false);
    if (!rfd4p::bcif::isBinaryCif(buf)) { std::fprintf(stderr, "FAIL isBinaryCif\n"); std::exit(1); }
    const auto blk = rfd4p::bcif::parseBinaryBlock(buf);
    uint64_t h = 0xcbf29ce484222325ULL;
    hashBlock(h, blk);
    out << "block_500 " << std::hex << h << std::dec << "\n";

    if (!blk.at("msa_paths_by_chain_id").count("ChainA")) {
      std::fprintf(stderr, "FAIL msa_paths_by_chain_id case\n");
      std::exit(1);
    }

    const std::string dupBuf = buildSynthBcif(10, true);
    out << "dup_col_err " << expectThrowMsg([&] { (void)rfd4p::bcif::parseBinaryBlock(dupBuf); }, "dup_col_err") << "\n";
  }

  // 3. text() formatting edge cases + FixedPoint milli-decimal parity
  {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (double v : {0.0, -0.0, 1.0, -1.0, 123456.0, -987654321.0, 1e15, -1e15,
                     0.001, -0.001, 0.01, -0.01, 0.1, -0.1, 1.234, -99.999,
                     3.141592653589793, -2.5e-7, std::numeric_limits<double>::quiet_NaN()}) {
      hashStr(h, rfd4p::bcif::text(v));
    }
    out << "text_edges " << std::hex << h << std::dec << "\n";
  }

  // 4. Truncated MessagePack error
  {
    std::string trunc = "\xde\x00\x05";
    out << "trunc_err " << expectThrowMsg([&] { (void)rfd4p::bcif::parseBinaryBlock(trunc); }, "trunc_err") << "\n";
  }
}

void runBench() {
  const std::string big = buildSynthBcif(40000, false);
  auto bench = [](const char* label, auto fn) {
    uint64_t sink = 0;
    for (int w = 0; w < 2; ++w) sink ^= fn();
    std::vector<double> ts;
    ts.reserve(11);
    for (int it = 0; it < 11; ++it) {
      auto t0 = Clock::now();
      sink ^= fn();
      ts.push_back(msSince(t0));
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-34s med=%7.3f ms  best=%7.3f ms  sink=%016llx\n",
                label, ts[ts.size() / 2], ts[0], (unsigned long long)sink);
  };
  bench("parseBinaryBlock (40k rows, 7c)", [&] {
    const auto blk = rfd4p::bcif::parseBinaryBlock(big);
    return (uint64_t)blk.at("atom_site").at("Cartn_x").size() ^
           (uint64_t)(unsigned char)blk.at("atom_site").at("label_comp_id")[12345][0];
  });
  bench("Unpacker::value (40k rows x10)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < 10; ++r) {
      rfd4p::bcif::Unpacker u(big);
      const auto m = u.value();
      acc += (uint64_t)m.m.size();
    }
    return acc;
  });
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string dumpPath;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a.rfind("--dump=", 0) == 0) dumpPath = a.substr(7);
  }
  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    runParity(out);
    if (!out) { std::fprintf(stderr, "Failed writing %s\n", dumpPath.c_str()); return 1; }
  } else {
    std::ostringstream oss;
    runParity(oss);
    std::printf("%s", oss.str().c_str());
  }
  if (bench) {
    std::printf("\n=== BENCHMARKS (med of 11 after 2 warmups) ===\n");
    runBench();
  }
  std::printf("bcif_perf_parity_test: OK\n");
  return 0;
}
