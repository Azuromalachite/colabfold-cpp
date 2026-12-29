// Standalone byte-exact parity test for featurise/dump_tables.h
// (str/num/key/atoms/entry/entries/rawAtoms/raw/pairs and dumpTablesMain).
//
// Compile & run:
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -D_USE_MATH_DEFINES -I . featurise/dump_tables_perf_parity_test.cpp -o dump_tables_perf_parity_test && ./dump_tables_perf_parity_test
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "featurise/dump_tables.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

// Independent reference implementations matching origin/faster@4014fd1.
static void refStr(FILE* f, const std::string& s) {
  std::fputc('"', f);
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') std::fprintf(f, "\\%c", c);
    else if (c == '\n') std::fprintf(f, "\\n");
    else if (c == '\r') std::fprintf(f, "\\r");
    else if (c == '\t') std::fprintf(f, "\\t");
    else if (c < 0x20) std::fprintf(f, "\\u%04x", c);
    else std::fputc(c, f);
  }
  std::fputc('"', f);
}

static void refNum(FILE* f, double v) { std::fprintf(f, "%.17g", v); }

static void refKey(FILE* f, const std::string& k, bool& first) {
  std::fprintf(f, first ? "\n  " : ",\n  ");
  first = false;
  refStr(f, k);
  std::fprintf(f, ": ");
}

static void refAtoms(FILE* f, const std::vector<lf::ConformerAtom>& list) {
  std::fputc('[', f);
  for (size_t i = 0; i < list.size(); ++i) {
    const lf::ConformerAtom& a = list[i];
    std::fprintf(f, i ? ", [%d, " : "[%d, ", a.slot);
    refStr(f, a.name);
    std::fprintf(f, ", %d, ", a.element);
    refNum(f, a.charge);
    std::fprintf(f, ", ");
    refNum(f, a.x);
    std::fprintf(f, ", ");
    refNum(f, a.y);
    std::fprintf(f, ", ");
    refNum(f, a.z);
    std::fputc(']', f);
  }
  std::fputc(']', f);
}

static void refEntry(FILE* f, const lf::ConformerEntry& e) {
  std::fprintf(f, "{\"aatype\": %d, \"internal\": ", e.aatype);
  refAtoms(f, e.internal);
  std::fprintf(f, ", \"terminal\": ");
  refAtoms(f, e.terminal);
  std::fputc('}', f);
}

static void refEntries(FILE* f, const std::vector<lf::ConformerEntry>& table) {
  std::fputc('{', f);
  for (size_t i = 0; i < table.size(); ++i) {
    if (i) std::fprintf(f, ", ");
    refStr(f, std::string(1, table[i].code));
    std::fprintf(f, ": ");
    refEntry(f, table[i]);
  }
  std::fputc('}', f);
}

static void refRawAtoms(FILE* f, const std::vector<lf::RawAtom>& list) {
  std::fputc('[', f);
  for (size_t i = 0; i < list.size(); ++i) {
    std::fprintf(f, i ? ", [" : "[");
    refStr(f, list[i].name);
    std::fprintf(f, ", ");
    refNum(f, list[i].x);
    std::fprintf(f, ", ");
    refNum(f, list[i].y);
    std::fprintf(f, ", ");
    refNum(f, list[i].z);
    std::fputc(']', f);
  }
  std::fputc(']', f);
}

static void refRaw(FILE* f, const std::vector<lf::RawConformer>& table) {
  std::fputc('{', f);
  for (size_t i = 0; i < table.size(); ++i) {
    if (i) std::fprintf(f, ", ");
    refStr(f, table[i].residue);
    std::fprintf(f, ": ");
    refRawAtoms(f, table[i].atoms);
  }
  std::fputc('}', f);
}

template <typename Pairs>
static void refPairs(FILE* f, const Pairs& table) {
  std::fputc('[', f);
  bool first = true;
  for (const auto& [k, v] : table) {
    std::fprintf(f, first ? "[" : ", [");
    first = false;
    refStr(f, k);
    std::fprintf(f, ", ");
    refStr(f, v);
    std::fputc(']', f);
  }
  std::fputc(']', f);
}

static std::string readAll(FILE* f) {
  std::fflush(f);
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::string out((size_t)sz, '\0');
  if (sz > 0) check(std::fread(&out[0], 1, (size_t)sz, f) == (size_t)sz, "fread all");
  return out;
}

template <typename RefFn, typename CandFn>
static void checkSameOutput(RefFn&& refFn, CandFn&& candFn, const char* label) {
  FILE* fa = std::tmpfile();
  FILE* fb = std::tmpfile();
  check(fa != nullptr && fb != nullptr, "tmpfile open");
  refFn(fa);
  {
    lf::dump::detail::Writer w(fb);
    candFn(w);
  }
  const std::string a = readAll(fa);
  const std::string b = readAll(fb);
  std::fclose(fa);
  std::fclose(fb);
  check(a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0), label);
}

}  // namespace

int main() {
  // 1. All 256 byte values through str escaping (plus empty and long >32 KB span).
  std::string allBytes;
  allBytes.reserve(256);
  for (int c = 0; c < 256; ++c) allBytes.push_back((char)(unsigned char)c);
  checkSameOutput([&](FILE* f) { refStr(f, allBytes); },
                  [&](lf::dump::detail::Writer& w) { lf::dump::detail::writeStrView(w, allBytes); },
                  "str all 256 bytes");
  checkSameOutput([&](FILE* f) { refStr(f, ""); },
                  [&](lf::dump::detail::Writer& w) { lf::dump::detail::writeStrView(w, ""); },
                  "str empty");
  std::string bigStr(70000, 'A');
  bigStr[10] = '"';
  bigStr[32767] = '\\';
  bigStr[32768] = '\n';
  bigStr[50000] = '\x07';
  bigStr[69999] = '\t';
  checkSameOutput([&](FILE* f) { refStr(f, bigStr); },
                  [&](lf::dump::detail::Writer& w) { lf::dump::detail::writeStrView(w, bigStr); },
                  "str >64KB spanning buffer flush");

  // 2. Numeric formatting edge cases (exact %.17g parity).
  const double nums[] = {
      0.0, -0.0, 1.0, -1.0, 42.0, -42.0, 999999.0, -999999.0, 1000000.0, -1000000.0,
      1000001.0, -1000001.0, 0.5, -0.5, 1e-4, 1e-5, 1e-10, 1e16, 1e17, 1e20,
      3.141592653589793, -2.718281828459045, DBL_MIN, DBL_MAX,
      std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
  };
  for (double v : nums) {
    checkSameOutput([&](FILE* f) { refNum(f, v); },
                    [&](lf::dump::detail::Writer& w) { lf::dump::detail::writeNum(w, v); },
                    "num edge parity");
  }

  // 3. writeInt edge cases including INT_MIN / INT_MAX.
  for (int iv : {INT_MIN, INT_MIN + 1, -1000000, -100, -10, -1, 0, 1, 9, 10, 99, 100, 999, 1000, 1000000, INT_MAX}) {
    checkSameOutput([&](FILE* f) { std::fprintf(f, "%d", iv); },
                    [&](lf::dump::detail::Writer& w) { lf::dump::detail::writeInt(w, iv); },
                    "writeInt edge parity");
  }

  // 4. key, entries, raw, pairs on real featurise tables.
  checkSameOutput(
      [](FILE* f) {
        bool first = true;
        refKey(f, "proteinConformers", first); refEntries(f, lf::proteinConformers());
        refKey(f, "dnaConformers", first); refEntries(f, lf::dnaConformers());
        refKey(f, "rnaConformers", first); refEntries(f, lf::rnaConformers());
        refKey(f, "unkCcdConformer", first); refEntry(f, lf::unkCcdConformer());
        refKey(f, "modifiedParents", first); refPairs(f, lf::modifiedParents());
        refKey(f, "standardComponents", first); refPairs(f, lf::standardComponentTexts());
        refKey(f, "boltz2RawConformers", first); refRaw(f, lf::boltz2RawConformers());
        refKey(f, "chai1Conformers", first); refRaw(f, lf::chai1Conformers());
        refKey(f, "protenixConformers", first); refRaw(f, lf::protenixConformers());
        refKey(f, "intellifold2Conformers", first); refRaw(f, lf::intellifold2Conformers());
        refKey(f, "esmfold2Conformers", first); refRaw(f, lf::esmfold2Conformers());
      },
      [](lf::dump::detail::Writer& w) {
        bool first = true;
        lf::dump::detail::writeKey(w, "proteinConformers", first); lf::dump::detail::writeEntries(w, lf::proteinConformers());
        lf::dump::detail::writeKey(w, "dnaConformers", first); lf::dump::detail::writeEntries(w, lf::dnaConformers());
        lf::dump::detail::writeKey(w, "rnaConformers", first); lf::dump::detail::writeEntries(w, lf::rnaConformers());
        lf::dump::detail::writeKey(w, "unkCcdConformer", first); lf::dump::detail::writeEntry(w, lf::unkCcdConformer());
        lf::dump::detail::writeKey(w, "modifiedParents", first); lf::dump::detail::writePairs(w, lf::modifiedParents());
        lf::dump::detail::writeKey(w, "standardComponents", first); lf::dump::detail::writePairs(w, lf::standardComponentTexts());
        lf::dump::detail::writeKey(w, "boltz2RawConformers", first); lf::dump::detail::writeRaw(w, lf::boltz2RawConformers());
        lf::dump::detail::writeKey(w, "chai1Conformers", first); lf::dump::detail::writeRaw(w, lf::chai1Conformers());
        lf::dump::detail::writeKey(w, "protenixConformers", first); lf::dump::detail::writeRaw(w, lf::protenixConformers());
        lf::dump::detail::writeKey(w, "intellifold2Conformers", first); lf::dump::detail::writeRaw(w, lf::intellifold2Conformers());
        lf::dump::detail::writeKey(w, "esmfold2Conformers", first); lf::dump::detail::writeRaw(w, lf::esmfold2Conformers());
      },
      "all table formatters exact byte parity");

  std::printf("ALL CHECKS PASSED (%d checks)\n", gChecks);
  return 0;
}
