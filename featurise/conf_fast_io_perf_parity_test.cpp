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
#include <filesystem>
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
  // Non-finite numbers in contact_probs must also fail summaryOnly skip so strict JsonReader throws.
  const std::string bigNonFiniteInt = "1" + std::string(310, '0');
  for (const char* badTok : {"01", "00.5", "1.", "1e+", "1.2.3", "NaN", "1.00,",
                             "1e309", "-1e309", "1e500", "1.7976931348623159e308", bigNonFiniteInt.c_str()}) {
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
  // Valid scientific and boundary finite numbers in contact_probs must still succeed under summaryOnly.
  for (const char* okTok : {"1.2e-5", "1e-400", "0e999", "1.7976931348623157e308"}) {
    std::string s = makeBadDoc(okTok, true);
    FastConfDoc doc;
    require(tryParseFastConfDoc(s, doc, true), "valid finite sci contact_probs stays on fast skip path");
    require(doc.find("contact_probs") == nullptr, "valid finite sci contact_probs skipped");
  }
  {
    const std::string bigFiniteInt = "1" + std::string(307, '0');
    std::string s = makeBadDoc(bigFiniteInt, true);
    FastConfDoc doc;
    require(tryParseFastConfDoc(s, doc, true), "308-digit finite int falls back cleanly");
    require(doc.find("contact_probs") != nullptr && !doc.find("contact_probs")->isFlat,
            "308-digit finite int parsed via DOM fallback");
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
  // Exercise both compact loops with fewer than seven bytes left at the last number.
  {
    std::string pad(70000, ' ');
    std::string s = "{" + pad + "\"pae\":[[1.25,0]]}";
    FastConfDoc doc;
    require(tryParseFastConfDoc(s, doc, false), "near-EOF element parses cleanly");
    const auto* pae = doc.find("pae");
    require(pae && pae->isFlat && pae->mat.isCenti && pae->mat.size() == 2 &&
            pae->mat.at(0) == 1.25 && pae->mat.at(1) == 0.0,
            "near-EOF element values exact in uint16_t centi mode");
    std::string multi = "{" + pad + "\"pae\":[[1],[0]]}";
    FastConfDoc multiDoc;
    require(tryParseFastConfDoc(multi, multiDoc), "near-EOF second row parses cleanly");
    const auto* m = multiDoc.find("pae");
    require(m && m->isFlat && m->mat.isCenti && m->mat.size() == 2 && m->mat.at(1) == 0.0,
            "near-EOF second row value exact in uint16_t centi mode");
  }
  // Wider ragged rows on r >= 1 (including final row where rowBase + cols == centiCap) must reject cleanly without OOB.
  {
    std::string pad(70000, ' ');
    std::string s1 = "{" + pad + "\"pae\":[[1.00,2.00],[3.00,4.00,5.00]]}";
    FastConfDoc doc1;
    require(tryParseFastConfDoc(s1, doc1, false) == false, "single wider ragged matrix falls back cleanly");
    std::string s2 = "{" + pad + "\"pae\":[[1.00,2.00],[3.00,4.00]],\"contact_probs\":[[0.10,0.20],[0.30,0.40,0.50]]}";
    FastConfDoc doc2;
    require(tryParseFastConfDoc(s2, doc2, false), "doc with wider ragged cp falls back per-entry");
    require(doc2.find("pae")->isFlat && doc2.find("pae")->mat.isCenti, "valid pae remains flat centi");
    require(!doc2.find("contact_probs")->isFlat, "wider ragged cp fell back to DOM");
  }
}

void testCentiModeMidPromotionAndStreamingCommit() {
  using namespace lf::input;
  using namespace lf::input::conf_detail;
  namespace fs = std::filesystem;

  const fs::path tmpDir = fs::temp_directory_path() / "cf_conf_fast_io_streaming_test";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  // 1. Pure centi N=132 doc (>65 KB): verify uint16_t centi storage, aggregateFlat, dumpFastConfDoc, and streaming parity.
  const int N = 132;
  auto buildPureCenti = [&](const char* injectRow70 = nullptr) {
    std::string raw = "{\"token_chain_ids\":[";
    for (int i = 0; i < N; ++i) raw += (i ? "," : "") + std::string(i < 66 ? "\"A\"" : "\"B\"");
    raw += "],\"token_res_ids\":[";
    for (int i = 0; i < N; ++i) raw += (i ? "," : "") + std::to_string((i % 66) + 1);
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
        int v = ((i + j) % 5 == 0) ? ((i * 7 + j * 11) % 101) : 0;
        if (v == 0) raw += "0.0";
        else { char b[32]; std::snprintf(b, sizeof b, "%.2f", (double)v / 100.0); raw += b; }
      }
      raw.push_back(']');
    }
    raw += "],\"pae\":[";
    for (int i = 0; i < N; ++i) {
      if (i) raw.push_back(',');
      raw.push_back('[');
      for (int j = 0; j < N; ++j) {
        if (j) raw.push_back(',');
        if (injectRow70 && i == 70 && j == 13) {
          raw += injectRow70;
        } else {
          char b[32];
          std::snprintf(b, sizeof b, "%.2f", (double)((i * 31 + j * 19) % 3176) / 100.0);
          raw += b;
        }
      }
      raw.push_back(']');
    }
    raw += "]}";
    return raw;
  };

  {
    const std::string raw = buildPureCenti(nullptr);
    const fs::path bigPath = tmpDir / "pure_centi.json";
    write(bigPath, raw);
    auto mapped = detail_io::MappedReadFile::open(bigPath);
#if !defined(_WIN32)
    require(mapped.isMapped(), "large regular uncompressed file uses mmap");
#endif
    require(mapped.view() == raw, "mmap view matches file bytes");

    FastConfDoc fast;
    require(tryParseFastConfDoc(mapped.view(), fast, false), "pure centi tryParseFastConfDoc");
    mapped.reset();
    require(fast.find("pae")->mat.isCenti && fast.find("contact_probs")->mat.isCenti, "pure centi stays uint16_t");

    lf::Json dom = json(raw);
    const std::string domDump = dump(dom, false);
    require(dumpFastConfDoc(fast, false) == domDump, "pure centi dumpFastConfDoc(serial) byte-exact");
    require(dumpFastConfDoc(fast, true) == domDump, "pure centi dumpFastConfDoc(parallel) byte-exact");

    lf::Json sDom = object(), sFast = object();
    aggregate(sDom, dom, true, false);
    aggregateFlat(sFast, fast, true, true);
    require(dump(sDom, false) == dump(sFast, false), "pure centi aggregateFlat 0-ULP exact");

    // Streaming commit serial & parallel must match DOM dump byte-for-byte.
    for (bool par : {false, true}) {
      const fs::path outPath = tmpDir / (par ? "stream_par.json" : "stream_ser.json");
      writeFastConfDocStreaming(fast, outPath, par);
      require(read(outPath) == domDump, "writeFastConfDocStreaming byte-exact vs DOM dump");
    }

    // Non-finite rejection MUST happen before opening/truncating an existing output file.
    const fs::path sentinelPath = tmpDir / "sentinel.json";
    write(sentinelPath, "SENTINEL_UNTOUCHED");
    fast.fieldJson("atom_plddts").a[0].n = std::numeric_limits<double>::quiet_NaN();
    bool threw = false;
    try {
      writeFastConfDocStreaming(fast, sentinelPath, true);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("nonfinite") != std::string::npos;
    }
    require(threw, "streaming commit rejects non-finite before open");
    require(read(sentinelPath) == "SENTINEL_UNTOUCHED", "non-finite error leaves existing file untouched");
  }

  // Exceed one 3 MiB stripe with 17-digit output. Mark each row
  // independently so that a misplaced stripe or comma changes the bytes.
  {
    constexpr size_t R = 512, C = 384;
    std::string raw = "{\"pae\":[";
    for (size_t i = 0; i < R; ++i) {
      raw += i ? ",[" : "[";
      raw += std::to_string(i / 100) + "." + std::to_string(100 + i % 100).substr(1);
      for (size_t j = 1; j < C; ++j) raw += ",0.07";
      raw += ']';
    }
    raw += "]}";
    FastConfDoc doc;
    require(tryParseFastConfDoc(raw, doc), "multi-stripe input parses");
    const auto* entry = doc.find("pae");
    require(entry && entry->isFlat && entry->mat.isCenti, "multi-stripe input stays compact");
    const std::string serial = dumpFastConfDoc(doc, false);
    require(serial.size() > (3u << 20), "matrix spans multiple stripes");
    const auto path = tmpDir / "stripes.json";
    writeFastConfDocStreaming(doc, path, true);
    require(read(path) == serial, "stripe boundaries and row order match serial output");
  }

  // 2. Mid-matrix promotion (row 70, col 13) for every non-centi class: negative, >100, 3-decimal, -0.0, sci.
  for (const char* trigger : {"-0.25", "100.01", "12.345", "-0.0", "1e-3"}) {
    const std::string raw = buildPureCenti(trigger);
    lf::Json dom = json(raw);
    FastConfDoc fast;
    require(tryParseFastConfDoc(raw, fast, false), "mid-matrix promotion parses cleanly");
    require(!fast.find("pae")->mat.isCenti, "pae promoted to double on non-centi trigger");
    require(fast.find("contact_probs")->mat.isCenti, "contact_probs stayed centi");
    const std::string domDump = dump(dom, false);
    const fs::path outPath = tmpDir / "promoted.json";
    writeFastConfDocStreaming(fast, outPath, true);
    require(read(outPath) == domDump, "promoted matrix streaming dump byte-exact");
  }

  // 3. MappedReadFile edge cases: small file (<64 KB), gzipped >64 KB file, directory refusal.
  {
    const fs::path smallPath = tmpDir / "small.json";
    write(smallPath, "{\"a\":1}");
    auto sm = detail_io::MappedReadFile::open(smallPath);
    require(!sm.isMapped() && sm.view() == "{\"a\":1}", "small file falls back to read()");

    const fs::path dirPath = tmpDir / "subdir";
    fs::create_directories(dirPath);
    bool dirThrew = false;
    try { (void)detail_io::MappedReadFile::open(dirPath); }
    catch (const std::runtime_error& e) { dirThrew = std::string(e.what()).find("Cannot read") != std::string::npos; }
    require(dirThrew, "directory refused by MappedReadFile");
  }

  // 4. Error precedence (bad CIF throws before missing conf) + summaryOnly unlink with large mmap'd file.
  {
    const fs::path precDir = tmpDir / "prec";
    fs::create_directories(precDir);
    const std::string seqA(66, 'A'), seqB(66, 'C');
    lf::Json job = json("{\"name\":\"t\",\"sequences\":[{\"protein\":{\"id\":\"A\",\"sequence\":\"" + seqA +
                        "\"}},{\"protein\":{\"id\":\"B\",\"sequence\":\"" + seqB + "\"}}]}");
    const fs::path badCif = precDir / "bad.cif";
    write(badCif, "not_a_cif_block");
    bool threwCif = false;
    try {
      finalizeOne(job, nullptr, nullptr, badCif, "alphafold3");
    } catch (const std::runtime_error& e) {
      threwCif = std::string(e.what()).find("Expected a CIF data block") != std::string::npos;
    }
    require(threwCif, "CIF error takes precedence over missing confidences.json");

    // summaryOnly on large (>64 KB) mmap'd confidences.json removes fullPath cleanly after unmap.
    std::string cifTxt =
        "data_pred\nloop_\n_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n"
        "_atom_site.auth_seq_id\n_atom_site.label_comp_id\n_atom_site.label_atom_id\n"
        "_atom_site.type_symbol\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n";
    for (int i = 0; i < N; ++i) {
      char buf[128];
      int r = (i % 66) + 1;
      std::snprintf(buf, sizeof buf, "%d %s %d %d ALA CA C %.1f 0.0 0.0 80.00\n",
                    i + 1, i < 66 ? "A" : "B", r, r, (double)i);
      cifTxt += buf;
    }
    const fs::path sumCif = precDir / "sum.cif";
    const fs::path sumConf = precDir / "sum_confidences.json";
    const fs::path sumSumm = precDir / "sum_summary_confidences.json";
    write(sumCif, cifTxt);
    write(sumConf, buildPureCenti(nullptr));
    write(sumSumm, "{}");
    auto prep = prepareFinalizeOne(job, nullptr, nullptr, sumCif, "alphafold3", "high_quality", false, nullptr, true);
    require(!fs::exists(sumConf), "summaryOnly unmapped and removed large confidences.json");
    commitPreparedSample(prep);
    require(fs::exists(sumSumm), "summaryOnly committed summary_confidences.json");

    const fs::path sumBadCif = precDir / "sum_bad.cif";
    const fs::path sumBadConf = precDir / "sum_bad_confidences.json";
    write(sumBadCif, cifTxt);
    std::string badConf = buildPureCenti(nullptr);
    const size_t cpPos = badConf.find("\"contact_probs\":[[");
    require(cpPos != std::string::npos, "found contact_probs in fixture");
    const size_t numPos = cpPos + std::strlen("\"contact_probs\":[[");
    const size_t commaPos = badConf.find(',', numPos);
    badConf.replace(numPos, commaPos - numPos, "1e309");
    write(sumBadConf, badConf);
    bool badThrew = false;
    try {
      (void)prepareFinalizeOne(job, nullptr, nullptr, sumBadCif, "alphafold3", "high_quality", false, nullptr, true);
    } catch (const std::runtime_error& e) {
      badThrew = std::string(e.what()).find("Non-finite number") != std::string::npos;
    }
    require(badThrew, "summaryOnly prepareFinalizeOne rejects non-finite contact_probs");
    require(fs::exists(sumBadConf), "summaryOnly does not remove invalid confidences.json");
  }

  fs::remove_all(tmpDir, ec);
}

}  // namespace

int main() {
  testAllCentiExactAndNeighbors();
  testFlatParseAndDumpParity();
  testStrictSyntaxAndFallbackErrors();
  testCentiModeMidPromotionAndStreamingCommit();
  std::printf("conf_fast_io_perf_parity_test: ok\n");
  return 0;
}
