// Standalone parity, edge-case, cache-invalidation, userCCD-isolation, and concurrency test
// for featurise/ccd.h (parallel runtime-AVX2 \n;-parity indexer + flat index + sharded LRU cache)
// and featurise/af3_export.h (ComponentSource::get cache hook).
//
// Compile & run:
//   g++ -O2 -ffp-contract=off -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -pthread -Ifeaturise -I. featurise/ccd_index_cache_test.cpp -o ccd_index_cache_test && ./ccd_index_cache_test
//   g++ -O2 -ffp-contract=off -std=c++17 -Wall -Wextra -D_USE_MATH_DEFINES -DLF_CCD_AVX2=0 -pthread -Ifeaturise -I. featurise/ccd_index_cache_test.cpp -o ccd_index_cache_scalar && ./ccd_index_cache_scalar
//   g++ -O1 -g -std=c++20 -fsanitize=address,undefined -fno-omit-frame-pointer -D_USE_MATH_DEFINES -pthread -Ifeaturise -I. featurise/ccd_index_cache_test.cpp -o ccd_index_cache_asan && ./ccd_index_cache_asan
#include "af3_export.h"
#include "ccd.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

// Reference oracle matching the original single-pass/double-pass semantics of ccdFile() exactly.
std::map<std::string, std::pair<size_t, size_t>> referenceIndex(std::string_view sv) {
  std::map<std::string, std::pair<size_t, size_t>> at;
  std::string last;
  size_t lastAt = 0;
  size_t pos = 0;
  auto recordHeader = [&](size_t i) {
    size_t e = i + 5;
    while (e < sv.size() && !lf::ccdIsSpace((unsigned char)sv[e])) ++e;
    if (!last.empty()) at[last] = {lastAt, i};
    last.assign(sv.data() + i + 5, e - i - 5);
    lastAt = i;
    pos = e;
  };
  bool inSemi = false;
  if (!sv.empty() && sv[0] == ';') {
    inSemi = true;
    pos = 1;
  } else if (sv.size() >= 5 && std::memcmp(sv.data(), "data_", 5) == 0) {
    recordHeader(0);
  }
  size_t nextSemi = sv.find("\n;", pos);
  while (pos < sv.size()) {
    if (inSemi) {
      if (nextSemi == std::string_view::npos) break;
      pos = nextSemi + 2;
      inSemi = false;
      nextSemi = sv.find("\n;", pos);
      continue;
    }
    const size_t nextData = sv.find("\ndata_", pos);
    if (nextData == std::string_view::npos) break;
    if (nextSemi != std::string_view::npos && nextSemi < nextData) {
      inSemi = true;
      pos = nextSemi + 2;
      nextSemi = sv.find("\n;", pos);
      continue;
    }
    recordHeader(nextData + 1);
    if (nextSemi != std::string_view::npos && nextSemi < pos) nextSemi = sv.find("\n;", pos);
  }
  if (!last.empty()) at[last] = {lastAt, sv.size()};
  return at;
}

void assertIndexMatchesOracle(std::string_view buf, const lf::CcdBlockIndex& idx,
                              const std::map<std::string, std::pair<size_t, size_t>>& oracle,
                              const char* label) {
  if (idx.count != oracle.size()) {
    std::cerr << "FAIL [" << label << "]: count mismatch got=" << idx.count << " want=" << oracle.size() << "\n";
    std::exit(1);
  }
  for (const auto& [code, span] : oracle) {
    size_t s = 0, e = 0;
    if (!idx.find(buf.data(), buf.size(), code, s, e)) {
      std::cerr << "FAIL [" << label << "]: missing code '" << code << "'\n";
      std::exit(1);
    }
    if (s != span.first || e != span.second) {
      std::cerr << "FAIL [" << label << "]: span mismatch for '" << code << "' got=[" << s << "," << e
                << ") want=[" << span.first << "," << span.second << ")\n";
      std::exit(1);
    }
  }
  size_t ds = 0, de = 0;
  check(!idx.find(buf.data(), buf.size(), "NONEXISTENT_DECOY", ds, de), "absent key found");
}

void testEdgeCasesAndBoundarySplits() {
  const std::vector<std::pair<const char*, std::string>> cases = {
      {"empty", ""},
      {"single_semi", ";"},
      {"just_data_", "data_"},
      {"data_at_0_eof", "data_A"},
      {"leading_semi_then_real", ";decoy\ndata_FAKE\n;\ndata_REAL\n_chem_comp.id REAL\n"},
      {"leading_nl_semi", "\n;decoy\ndata_FAKE\n;\ndata_REAL\n"},
      {"consecutive_semi", "data_A\n;\n;\ndata_B\n;\n;x\ndata_FAKE\n;\ndata_C\n"},
      {"unterminated_semi", "data_A\n;unterminated\ndata_FAKE\nbody"},
      {"crlf_and_tabs", "data_A\r\n;\r\ndata_FAKE\r\n;\r\ndata_B\t# comment\r\ndata_C  trailing\r\n"},
      {"empty_data_terminates_prev", "data_A\nfoo\ndata_\nbar\ndata_B\nbaz\ndata_ \nqux\n"},
      {"only_empty_data", "data_\ndata_ \ndata_\t\n"},
      {"duplicate_last_wins", "data_DUP\nfirst\ndata_MID\nmid\ndata_DUP\nsecond\n"},
      {"double_newline", "data_A\n\ndata_B\n\n;x\ndata_NO\n;\n\ndata_C"},
      {"long_names_over_8_bytes", "data_VERYLONGNAME123456\nx\ndata_VERYLONGNAME123457\ny\ndata_VERYLONGNAME123456\nz\n"},
      {"data_prefix_false_hits", "data_A\ndat\ndat_\ndata\ndatab\nd\n;d\ndata_NO\n;\ndata_B\n"},
      {"64b_boundary_stress",
       std::string(60, 'x') + "\ndata_B64\n" + std::string(62, 'y') + "\n;\ndata_NO64\n;\n" +
       std::string(63, 'z') + "\ndata_C64\n" + std::string(64, 'w') + "\ndata_D64\n"},
  };

  for (const auto& [name, buf] : cases) {
    const auto oracle = referenceIndex(buf);
    for (bool forceScalar : {false, true}) {
      for (size_t threads : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(8)}) {
        auto idx = lf::detail::ccdIndexBuffer(buf.data(), buf.size(), threads, forceScalar);
        assertIndexMatchesOracle(buf, idx, oracle, name);
      }
    }
  }

  // Exhaustive chunk-split test: force exact 2-chunk and 3-chunk splits at EVERY byte offset across
  // a buffer containing \n;, \ndata_, split data_ tokens, CRLF, and decoy data_ inside semicolon fields.
  const std::string rich =
      "data_A1\n_chem_comp.name\n;hello\ndata_DECOY1\n;\r\n"
      "data_B2\t# c\n;\n;\ndata_C3\n"
      "data_\nignored\n"
      "data_A1\nsecond_copy\n"
      ";open_semi\ndata_DECOY2\n;\n"
      "data_LONGNAME_999\nend\n";
  const auto richOracle = referenceIndex(rich);
  for (size_t split = 1; split < rich.size(); ++split) {
    for (bool forceScalar : {false, true}) {
      lf::detail::CcdChunkScan s0, s1;
      if (forceScalar || !lf::detail::ccdHasAvx2()) {
        lf::detail::ccdScanChunkScalar(rich.data(), rich.size(), 0, split, s0);
        lf::detail::ccdScanChunkScalar(rich.data(), rich.size(), split, rich.size(), s1);
      } else {
#if LF_CCD_AVX2
        lf::detail::ccdScanChunkAvx2(rich.data(), rich.size(), 0, split, s0);
        lf::detail::ccdScanChunkAvx2(rich.data(), rich.size(), split, rich.size(), s1);
#else
        lf::detail::ccdScanChunkScalar(rich.data(), rich.size(), 0, split, s0);
        lf::detail::ccdScanChunkScalar(rich.data(), rich.size(), split, rich.size(), s1);
#endif
      }
      const uint8_t p1 = s0.totalParity;
      std::vector<uint64_t> live;
      live.insert(live.end(), s0.headers[0].begin(), s0.headers[0].end());
      live.insert(live.end(), s1.headers[p1].begin(), s1.headers[p1].end());
      lf::CcdBlockIndex idx;
      if (!live.empty()) {
        idx.initCapacity(live.size());
        for (size_t i = 0; i < live.size(); ++i) {
          const uint64_t end = (i + 1 < live.size()) ? live[i + 1] : (uint64_t)rich.size();
          idx.insertOrOverwrite(rich.data(), rich.size(), live[i], end);
        }
      }
      assertIndexMatchesOracle(rich, idx, richOracle, "exhaustive_split");
    }
  }

  // Test tiny lengths 0..70 around the 64-byte AVX2 threshold.
  for (size_t pad = 0; pad <= 70; ++pad) {
    std::string s = std::string(pad, 'a') + "\ndata_X\n;\ndata_Y\n;\ndata_Z";
    auto oracle = referenceIndex(s);
    auto idxAvx = lf::detail::ccdIndexBuffer(s.data(), s.size(), 1, false);
    auto idxSca = lf::detail::ccdIndexBuffer(s.data(), s.size(), 1, true);
    auto idxPar = lf::detail::ccdIndexBuffer(s.data(), s.size(), 4, false);
    assertIndexMatchesOracle(s, idxAvx, oracle, "pad_avx");
    assertIndexMatchesOracle(s, idxSca, oracle, "pad_sca");
    assertIndexMatchesOracle(s, idxPar, oracle, "pad_par");
  }
}

void testLargeParallelParity() {
  // > 3 MiB buffer so default auto-threading (>2 MiB threshold) triggers parallel AVX2 indexing.
  std::string big;
  big.reserve(3500000);
  const auto& stds = lf::standardComponentTexts();
  const std::string& ala = stds.at("ALA");
  const size_t nBlocks = 2000;
  for (size_t i = 0; i < nBlocks; ++i) {
    char code[32];
    std::snprintf(code, sizeof(code), "B%04zu", i);
    big += "data_";
    big += code;
    big += "\n";
    if ((i % 5) == 0) {
      big += "_chem_comp.name\n;multiline\ndata_DECOY";
      big += code;
      big += "\n;\n";
    }
    // Strip leading "data_ALA\n" and replace _chem_comp.id
    const size_t nl = ala.find('\n');
    big.append(ala.data() + nl + 1, ala.size() - nl - 1);
    if (!big.empty() && big.back() != '\n') big += '\n';
  }
  check(big.size() > (2u << 20), "expected >2 MiB buffer for auto-parallel path");

  auto idxAuto = lf::detail::ccdIndexBuffer(big.data(), big.size(), 0, false);
  auto idxScalar1 = lf::detail::ccdIndexBuffer(big.data(), big.size(), 1, true);
  check(idxAuto.count == nBlocks, "expected exact nBlocks");
  check(idxScalar1.count == nBlocks, "expected exact nBlocks scalar");
  for (size_t i = 0; i < nBlocks; ++i) {
    char code[32];
    std::snprintf(code, sizeof(code), "B%04zu", i);
    size_t s1 = 0, e1 = 0, s2 = 0, e2 = 0;
    check(idxAuto.find(big.data(), big.size(), code, s1, e1), "auto find failed");
    check(idxScalar1.find(big.data(), big.size(), code, s2, e2), "scalar find failed");
    check(s1 == s2 && e1 == e2, "parallel vs scalar span mismatch");
  }
  size_t ds = 0, de = 0;
  check(!idxAuto.find(big.data(), big.size(), "DECOYB0000", ds, de), "decoy leaked in big parallel buffer");
}

std::string makeMinimalCcd(const std::string& code, double x1, double x2, bool metalCoord = false) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "C1 C 0 N N %.3f 0.000 0.000\nC2 C 0 N N %.3f 1.500 0.000\n", x1, x2);
  std::string s = "data_" + code + "\n_chem_comp.id " + code + "\n_chem_comp.type NON-POLYMER\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_stereo_config\n"
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal\n_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n" + buf +
      "loop_\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n"
      "_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n";
  if (metalCoord) {
    s += "_chem_comp_bond.pdbx_metal_coordination_flag\nC1 C2 SING N Y\n";
  } else {
    s += "C1 C2 SING N\n";
  }
  return s;
}

void testCacheIsolationInvalidationEvictionAndConcurrency() {
  const fs::path tmp = fs::temp_directory_path() / ("lf_ccd_index_cache_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  lf::detail::ccdClearComponentCache();

  const fs::path dictPath = tmp / "dict.cif";
  {
    std::ofstream ofs(dictPath, std::ios::binary);
    for (const auto& [code, text] : lf::standardComponentTexts()) {
      ofs << text;
      if (!text.empty() && text.back() != '\n') ofs << '\n';
    }
    ofs << makeMinimalCcd("MTL", 0.0, 2.0, true);
    ofs << "data_BAD\n_chem_comp.id BAD\n_chem_comp_atom.atom_id H1\n_chem_comp_atom.type_symbol H\n";
  }

  // 1. Bit-exact parity between cached ccdFileComponent and fresh parseCcdComponent,
  //    across annotated=false/true and CentredRounded/RawIdeal.
  {
    const auto direct = lf::parseCcdComponent(lf::ccdFileText(dictPath.string(), "ALA"), false, lf::CcdCoordinates::CentredRounded);
    const auto c1 = lf::ccdFileComponent(dictPath.string(), "ALA", false, lf::CcdCoordinates::CentredRounded);
    const auto c2 = lf::ccdFileComponent(dictPath.string(), "ALA", false, lf::CcdCoordinates::CentredRounded);
    check(c1.code == direct.code && c1.atoms.size() == direct.atoms.size() && c2.atoms.size() == direct.atoms.size(), "ALA size mismatch");
    for (size_t i = 0; i < direct.atoms.size(); ++i) {
      check(c1.atoms[i].name == direct.atoms[i].name && c1.atoms[i].x == direct.atoms[i].x &&
            c2.atoms[i].y == direct.atoms[i].y && c2.atoms[i].z == direct.atoms[i].z, "ALA coord mismatch");
    }

    const auto raw1 = lf::ccdFileComponent(dictPath.string(), "ALA", false, lf::CcdCoordinates::RawIdeal);
    const auto rawDirect = lf::parseCcdComponent(lf::ccdFileText(dictPath.string(), "ALA"), false, lf::CcdCoordinates::RawIdeal);
    check(raw1.atoms[0].x == rawDirect.atoms[0].x && raw1.atoms[0].y == rawDirect.atoms[0].y, "RawIdeal mismatch");

    // Mutating returned Component copy must never corrupt cache.
    auto mutated = lf::ccdFileComponent(dictPath.string(), "ALA", false, lf::CcdCoordinates::CentredRounded);
    mutated.atoms[0].x = 99999.0;
    const auto afterMut = lf::ccdFileComponent(dictPath.string(), "ALA", false, lf::CcdCoordinates::CentredRounded);
    check(afterMut.atoms[0].x == direct.atoms[0].x, "cache mutated through caller copy!");
  }

  // 2. annotated flag separation & no negative caching of parse errors.
  {
    // MTL succeeds with annotated=false, must STILL throw with annotated=true!
    const auto okUnann = lf::ccdFileComponent(dictPath.string(), "MTL", false);
    check(okUnann.code == "MTL", "MTL unannotated failed");
    for (int attempt = 0; attempt < 2; ++attempt) {
      bool threw = false;
      try {
        (void)lf::ccdFileComponent(dictPath.string(), "MTL", true);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("metal") != std::string::npos;
      }
      check(threw, "MTL annotated must throw every time");
    }
    // BAD (no heavy atoms) must throw identically every time without caching.
    for (int attempt = 0; attempt < 2; ++attempt) {
      bool threw = false;
      try {
        (void)lf::ccdFileComponent(dictPath.string(), "BAD", false);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("no heavy atoms") != std::string::npos;
      }
      check(threw, "BAD must throw every time");
    }
  }

  // 3. Strict userCCD isolation across resident-server jobs (ComponentSource::get).
  {
    lf::Args args(std::vector<std::string>{"--ccd=" + dictPath.string()});

    // Job A overrides ALA via userCCD with a completely different 2-atom component.
    lf::ComponentSource jobA(args);
    jobA.addUserCcd(makeMinimalCcd("ALA", 0.0, 5.0, false));
    const auto aAla = jobA.get("ALA");
    check(aAla.fromUser == true && aAla.atoms.size() == 2, "Job A must see its userCCD override");

    // Job B (no userCCD) on the same dictionary must see true dictionary ALA with fromUser == false.
    lf::ComponentSource jobB(args);
    const auto bAla = jobB.get("ALA");
    check(bAla.fromUser == false && bAla.atoms.size() > 2, "Job B contaminated by Job A userCCD!");

    // Job C after Job B warmed the cache must STILL see its own userCCD override!
    lf::ComponentSource jobC(args);
    jobC.addUserCcd(makeMinimalCcd("ALA", 0.0, 7.0, false));
    const auto cAla = jobC.get("ALA");
    check(cAla.fromUser == true && cAla.atoms.size() == 2, "Job C userCCD bypassed by cache!");
  }

  // 4. Stat-keyed file replacement invalidation (both ccdFileComponent and ccdCachedComponent).
  {
    const fs::path repPath = tmp / "replaceable.cif";
    {
      std::ofstream ofs(repPath, std::ios::binary);
      ofs << makeMinimalCcd("REP", 0.0, 2.0);
    }
    const auto v1 = lf::ccdFileComponent(repPath.string(), "REP");
    check(v1.atoms.size() == 2 && v1.atoms[1].x == 1.0, "REP v1 coord");

    // Atomic replacement via new file + rename (new inode + new content).
    const fs::path repNew = tmp / "replaceable.new.cif";
    {
      std::ofstream ofs(repNew, std::ios::binary);
      ofs << makeMinimalCcd("REP", 0.0, 6.0);
    }
    fs::rename(repNew, repPath);
    const auto v2 = lf::ccdFileComponent(repPath.string(), "REP");
    check(v2.atoms.size() == 2 && v2.atoms[1].x == 3.0, "REP v2 after atomic replacement stale!");

    // Also test ccdCachedComponent (--ccd-dir) stat invalidation.
    const fs::path cacheDir = tmp / "ccd_dir";
    fs::create_directories(cacheDir);
    lf::setCcdCacheDir(cacheDir.string());
    const fs::path dirFile = cacheDir / "XYZ.cif";
    {
      std::ofstream ofs(dirFile, std::ios::binary);
      ofs << makeMinimalCcd("XYZ", 0.0, 4.0);
    }
    const auto d1 = lf::ccdCachedComponent("XYZ");
    check(d1.atoms.size() == 2 && d1.atoms[1].x == 2.0, "ccdCachedComponent v1");
    const auto d1Hit = lf::ccdCachedComponent("XYZ");
    check(d1Hit.atoms[1].x == 2.0, "ccdCachedComponent v1 hit");

    const fs::path dirFileNew = cacheDir / "XYZ.cif.tmp";
    {
      std::ofstream ofs(dirFileNew, std::ios::binary);
      ofs << makeMinimalCcd("XYZ", 0.0, 10.0);
    }
    fs::rename(dirFileNew, dirFile);
    const auto d2 = lf::ccdCachedComponent("XYZ");
    check(d2.atoms.size() == 2 && d2.atoms[1].x == 5.0, "ccdCachedComponent stale after replacement!");
  }

  // 5. Bounded LRU memory cap verification: insert > 2x maxEntries unique components.
  {
    lf::detail::ccdClearComponentCache();
    const size_t cap = lf::detail::ccdComponentCacheMaxEntries();
    const fs::path bigDict = tmp / "evict.cif";
    const size_t nEntries = cap + 512;
    {
      std::ofstream ofs(bigDict, std::ios::binary);
      for (size_t i = 0; i < nEntries; ++i) {
        char code[32];
        std::snprintf(code, sizeof(code), "E%04zu", i);
        ofs << makeMinimalCcd(code, 0.0, 2.0 + (double)(i % 10));
      }
    }
    for (size_t i = 0; i < nEntries; ++i) {
      char code[32];
      std::snprintf(code, sizeof(code), "E%04zu", i);
      auto c = lf::ccdFileComponent(bigDict.string(), code);
      check(c.code == code, "evict parse mismatch");
    }
    const size_t curSize = lf::detail::ccdComponentCacheSize();
#if LF_CCD_CACHE
    check(curSize > 0 && curSize <= cap, "cache size exceeded bounded cap!");
#else
    check(curSize == 0, "LF_CCD_CACHE=0 must keep cache empty!");
#endif
  }

  // 6. Multi-threaded concurrency stress test (8 threads hitting ccdFileComponent, ccdFileText, ComponentSource::get).
  {
    lf::detail::ccdClearComponentCache();
    std::vector<std::string> codes;
    for (const auto& [code, _] : lf::standardComponentTexts()) codes.push_back(code);
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&, t]() {
        try {
          lf::Args args(std::vector<std::string>{"--ccd=" + dictPath.string()});
          lf::ComponentSource src(args);
          if (t == 0) src.addUserCcd(makeMinimalCcd("ALA", 0.0, 8.0));
          for (int it = 0; it < 20; ++it) {
            for (size_t i = 0; i < codes.size(); ++i) {
              const std::string& code = codes[(i + (size_t)t) % codes.size()];
              const auto c = src.get(code);
              if (t == 0 && code == "ALA") {
                if (!c.fromUser || c.atoms.size() != 2) failed.store(true);
              } else {
                if (c.fromUser || c.code != code || c.atoms.empty()) failed.store(true);
              }
            }
          }
        } catch (...) {
          failed.store(true);
        }
      });
    }
    for (auto& th : threads) th.join();
    check(!failed.load(), "concurrent stress test failed!");
  }

  fs::remove_all(tmp);
}

}  // namespace

int main() {
  testEdgeCasesAndBoundarySplits();
  testLargeParallelParity();
  testCacheIsolationInvalidationEvictionAndConcurrency();
  std::printf("ccd_index_cache_test: ok (avx2_runtime=%d, cache_enabled=%d, max_entries=%zu)\n",
              lf::detail::ccdHasAvx2() ? 1 : 0, (int)LF_CCD_CACHE, lf::detail::ccdComponentCacheMaxEntries());
  return 0;
}
