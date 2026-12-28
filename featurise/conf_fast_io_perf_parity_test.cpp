// Focused 0-ULP / byte-exact parity and edge-case test for C1 fast confidence JSON I/O
// (dumpNumberInto centi LUT, tryParseFlatMat2D fast parser, trySkipFlatMat2D summaryOnly path,
//  and dumpFlatMat2DInto buffered writer).
#include "chem.h"
#include "folding_output.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint64_t doubleBits(double d) {
  uint64_t b = 0;
  std::memcpy(&b, &d, sizeof b);
  return b;
}

std::string refDumpNumber(double v) {
  if (!std::isfinite(v)) throw std::runtime_error("nonfinite");
  if (v >= -999999999999999.0 && v <= 999999999999999.0 && std::trunc(v) == v) {
    if (v == 0.0) return std::signbit(v) ? "-0" : "0";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%lld", (long long)(int64_t)v);
    return buf;
  }
  char buf[64];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  auto res = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::general, 17);
  if (res.ec == std::errc{}) return std::string(buf, (size_t)(res.ptr - buf));
#endif
  int len = std::snprintf(buf, sizeof buf, "%.17g", v);
  return std::string(buf, (size_t)len);
}

void testAllCentiExactAndNeighbors() {
  // Exhaustively verify all 10,001 centi values 0.00..100.00 + 1-ULP neighbors.
  for (int k = 0; k <= 10000; ++k) {
    char sbuf[32];
    std::snprintf(sbuf, sizeof sbuf, "%d.%02d", k / 100, k % 100);
    double ref = std::strtod(sbuf, nullptr);
    double divVal = (double)k / 100.0;
    require(doubleBits(ref) == doubleBits(divVal), "strtod vs k/100.0 bit-exact");

    std::string got;
    lf::input::dumpNumberInto(ref, got);
    std::string exp = refDumpNumber(ref);
    if (got != exp) {
      std::fprintf(stderr, "FAIL centi %s: got='%s' exp='%s'\n", sbuf, got.c_str(), exp.c_str());
      std::exit(1);
    }

    // 1-ULP below and above MUST NOT hit the centi table and MUST match %.17g byte-for-byte.
    if (k % 97 == 0 || k <= 15 || k >= 9990) {
      for (double nb : {std::nextafter(ref, -1.0), std::nextafter(ref, 1000.0)}) {
        std::string ng, ne = refDumpNumber(nb);
        lf::input::dumpNumberInto(nb, ng);
        if (ng != ne) {
          std::fprintf(stderr, "FAIL neighbor of %s: got='%s' exp='%s'\n", sbuf, ng.c_str(), ne.c_str());
          std::exit(1);
        }
      }
    }
  }

  // Edge values: +0, -0, negatives, >100, scientific, subnormal, extreme.
  const double edges[] = {
      0.0, -0.0, -0.01, -0.07, -1.0, -100.0, 100.01, 1000.5, 1e-12, 1e20,
      std::numeric_limits<double>::min(), std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
      3.141592653589793, 0.1234567890123456
  };
  for (double v : edges) {
    std::string got, exp = refDumpNumber(v);
    lf::input::dumpNumberInto(v, got);
    if (got != exp) {
      std::fprintf(stderr, "FAIL edge %.17g: got='%s' exp='%s'\n", v, got.c_str(), exp.c_str());
      std::exit(1);
    }
  }

  // Non-finite must throw.
  for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity()}) {
    bool threw = false;
    try {
      std::string out;
      lf::input::dumpNumberInto(bad, out);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "nonfinite dumpNumberInto throws");
  }
}

void testFlatParseAndDumpParity() {
  using namespace lf::input;
  using namespace lf::input::conf_detail;

  // Build >65KB confidence doc mixing integers, 1-dec, 2-dec, 3-dec, negatives, -0, scientific, >100, whitespace.
  const int N = 132;
  std::string raw = "{\"token_chain_ids\":[";
  for (int i = 0; i < N; ++i) raw += (i ? "," : "") + std::string(i < 66 ? "\"A\"" : "\"B\"");
  raw += "],\"atom_chain_ids\":[";
  for (int i = 0; i < N; ++i) raw += (i ? "," : "") + std::string(i < 66 ? "\"A\"" : "\"B\"");
  raw += "],\"atom_plddts\":[";
  for (int i = 0; i < N; ++i) {
    if (i) raw.push_back(',');
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", (double)((i * 73) % 10001) / 100.0);
    raw += b;
  }
  raw += "],\"contact_probs\":[";
  for (int i = 0; i < N; ++i) {
    if (i) raw.push_back(',');
    raw.push_back('[');
    for (int j = 0; j < N; ++j) {
      if (j) raw.push_back(',');
      int m = (i * 13 + j * 7) % 105;
      if (m == 101) raw += "0.005";
      else if (m == 102) raw += "1e-3";
      else if (m == 103) raw += "-0";
      else if (m == 104) raw += "1";
      else {
        char b[32];
        std::snprintf(b, sizeof b, "%.2f", (double)m / 100.0);
        raw += b;
      }
    }
    raw.push_back(']');
  }
  raw += "],\"pae\":[";
  for (int i = 0; i < N; ++i) {
    if (i) raw.push_back(',');
    raw.push_back('[');
    for (int j = 0; j < N; ++j) {
      if (j) raw.push_back(',');
      int tag = (i * 17 + j * 11) % 10;
      if (tag == 0) raw += "0";
      else if (tag == 1) raw += "-0.0";
      else if (tag == 2) raw += "100";
      else if (tag == 3) raw += "100.00";
      else if (tag == 4) raw += "100.01";
      else if (tag == 5) raw += "0.7";
      else if (tag == 6) raw += "12.345";
      else if (tag == 7) raw += "-1.25";
      else if (tag == 8) raw += "2.5e1";
      else {
        char b[32];
        std::snprintf(b, sizeof b, "%.2f", (double)((i * 31 + j * 19) % 3176) / 100.0);
        raw += b;
      }
    }
    raw.push_back(']');
  }
  raw += "]}";
  require(raw.size() >= 65536, "test payload >= 65KB");

  // Compare FastConfDoc parse vs full DOM JsonReader bit-for-bit on every element.
  lf::Json dom = json(raw);
  FastConfDoc fast;
  require(tryParseFastConfDoc(raw, fast, false), "tryParseFastConfDoc full succeeded");
  const auto* paeFlat = fast.find("pae");
  const auto* cpFlat = fast.find("contact_probs");
  require(paeFlat && paeFlat->isFlat && paeFlat->mat.rows == N && paeFlat->mat.cols == N, "pae flat shape");
  require(cpFlat && cpFlat->isFlat && cpFlat->mat.rows == N && cpFlat->mat.cols == N, "cp flat shape");

  const auto& paeDom = dom.get("pae")->a;
  const auto& cpDom = dom.get("contact_probs")->a;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      require(doubleBits(paeFlat->mat.data[(size_t)i * N + j]) == doubleBits(paeDom[i].a[j].n),
              "pae element 0-ULP bit-exact vs JsonReader");
      require(doubleBits(cpFlat->mat.data[(size_t)i * N + j]) == doubleBits(cpDom[i].a[j].n),
              "contact_probs element 0-ULP bit-exact vs JsonReader");
    }
  }

  // Serial and parallel fast dump MUST be byte-exact vs DOM dump.
  const std::string domDump = dump(dom, false);
  const std::string fastDumpSer = dumpFastConfDoc(fast, false);
  const std::string fastDumpPar = dumpFastConfDoc(fast, true);
  require(fastDumpSer == domDump, "dumpFastConfDoc(serial) byte-exact vs DOM dump");
  require(fastDumpPar == domDump, "dumpFastConfDoc(parallel) byte-exact vs DOM dump");

  // summaryOnly=true skips contact_probs while producing identical summary metrics.
  FastConfDoc fastSum;
  require(tryParseFastConfDoc(raw, fastSum, true), "tryParseFastConfDoc summaryOnly succeeded");
  require(fastSum.find("contact_probs") == nullptr, "summaryOnly skipped contact_probs");
  require(fastSum.find("pae") != nullptr && fastSum.find("pae")->isFlat, "summaryOnly kept pae flat");
  lf::Json sumFull = object(), sumOnly = object();
  aggregateFlat(sumFull, fast, true, false);
  aggregateFlat(sumOnly, fastSum, true, false);
  require(dump(sumFull, false) == dump(sumOnly, false), "summaryOnly aggregateFlat byte-exact");
}

void testStrictSyntaxAndFallbackErrors() {
  using namespace lf::input;
  using namespace lf::input::conf_detail;

  // Construct >65KB docs with invalid syntax inside pae / contact_probs to verify strict fallback & throw.
  auto makeBadDoc = [](const std::string& badElem, bool inContactProbs) {
    std::string pad(70000, ' ');
    std::string good = "[[1.00,2.00],[3.00,4.00]]";
    std::string bad = "[[1.00," + badElem + "],[3.00,4.00]]";
    return "{" + pad + "\"contact_probs\":" + (inContactProbs ? bad : good) +
           ",\"pae\":" + (inContactProbs ? good : bad) + "}";
  };
  for (const char* badTok : {"01", "00.5", "1.", "1e+", "1.2.3", "NaN", "1.00,"}) {
    for (bool inCp : {false, true}) {
      for (bool summaryOnly : {false, true}) {
        std::string s = makeBadDoc(badTok, inCp);
        FastConfDoc doc;
        require(!tryParseFastConfDoc(s, doc, summaryOnly), "invalid JSON must not succeed in fast path");
        bool threw = false;
        try { (void)json(s); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "fallback json() rejects invalid syntax");
      }
    }
  }
  // Ragged contact_probs in summaryOnly falls back to DOM entry (valid JSON, still parses cleanly).
  {
    std::string pad(70000, ' ');
    std::string s = "{" + pad + "\"contact_probs\":[[1.00,2.00],[3.00]],\"pae\":[[1.00,2.00],[3.00,4.00]]}";
    FastConfDoc doc;
    require(tryParseFastConfDoc(s, doc, true), "ragged contact_probs falls back cleanly");
    require(doc.find("contact_probs") != nullptr && !doc.find("contact_probs")->isFlat, "ragged cp stored as DOM");
    require(doc.find("pae") != nullptr && doc.find("pae")->isFlat, "valid pae still flat");
  }
  // Duplicate contact_probs key under summaryOnly must fail fast path so JsonReader throws exact error.
  {
    std::string pad(70000, ' ');
    std::string s = "{" + pad + "\"contact_probs\":[[0.5]],\"contact_probs\":[[0.5]],\"pae\":[[1.0]]}";
    FastConfDoc doc;
    require(!tryParseFastConfDoc(s, doc, true), "duplicate contact_probs key rejected in summaryOnly");
  }
  // Last numeric element within < 7 bytes of EOF (exercises p + 7 > n slow fallback cleanly).
  {
    std::string pad(70000, ' ');
    std::string s = "{" + pad + "\"pae\":[[1.25,0]]}";
    FastConfDoc doc;
    require(tryParseFastConfDoc(s, doc, false), "near-EOF element parses cleanly");
    require(doc.find("pae") && doc.find("pae")->mat.data.size() == 2 &&
            doc.find("pae")->mat.data[0] == 1.25 && doc.find("pae")->mat.data[1] == 0.0,
            "near-EOF element values exact");
  }
}

}  // namespace

int main() {
  testAllCentiExactAndNeighbors();
  testFlatParseAndDumpParity();
  testStrictSyntaxAndFallbackErrors();
  std::printf("conf_fast_io_perf_parity_test: ok\n");
  return 0;
}
