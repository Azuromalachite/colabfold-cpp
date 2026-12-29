// Standalone bit-exact parity, edge-case, error-path, and paired ABBA benchmark for featurise/input_files.h.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -pthread -I. -Ifeaturise
//     featurise/input_files_perf_parity_test.cpp -o /tmp/input_files_test && /tmp/input_files_test
#include "featurise/input_files.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace {

void check(bool ok, const char* msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Hasher {
  uint64_t h = 0xcbf29ce484222325ULL;
  void bytes(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ULL; }
  }
  void str(const std::string& s) {
    const uint64_t n = s.size();
    bytes(&n, sizeof(n));
    bytes(s.data(), s.size());
  }
};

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

lf::input::Block makeSynthCif(size_t nRows, uint32_t seed) {
  static const char* kComp[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  static const char* kAtom[] = {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "O5'", "C4'", "C1'"};
  static const char* kElem[] = {"N", "C", "C", "O", "C", "C", "C", "N", "C", "O", "C", "C"};
  std::mt19937 rng(seed);
  lf::input::Block b;
  auto& chem = b["chem_comp"];
  chem["id"] = {"ALA"};
  chem["name"] = {"L-alanine"};
  chem["type"] = {"L-peptide linking"};

  auto& cat = b["atom_site"];
  const char* cols[] = {"group_PDB", "id", "type_symbol", "label_atom_id", "label_comp_id",
                        "label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z",
                        "occupancy", "B_iso_or_equiv"};
  for (const char* c : cols) cat[c].reserve(nRows);
  for (size_t r = 0; r < nRows; ++r) {
    const size_t ai = rng() % 12;
    cat["group_PDB"].push_back((r % 97 == 0) ? "HETATM" : "ATOM");
    cat["id"].push_back(std::to_string(r + 1));
    cat["type_symbol"].push_back(kElem[ai]);
    cat["label_atom_id"].push_back(kAtom[ai]);
    cat["label_comp_id"].push_back((r % 53 == 0) ? "data_x" : (r % 59 == 0) ? "global_" : kComp[rng() % 20]);
    cat["label_asym_id"].push_back(std::string(1, (char)('A' + (r / 500) % 8)));
    cat["label_seq_id"].push_back(std::to_string(1 + (r / 8) % 500));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", ((double)(int)(rng() % 20000) - 10000.0) * 0.01);
    cat["Cartn_x"].push_back(buf);
    std::snprintf(buf, sizeof(buf), "%.3f", ((double)(int)(rng() % 20000) - 10000.0) * 0.01);
    cat["Cartn_y"].push_back(buf);
    std::snprintf(buf, sizeof(buf), "%.3f", ((double)(int)(rng() % 20000) - 10000.0) * 0.01);
    cat["Cartn_z"].push_back(buf);
    cat["occupancy"].push_back((r % 41 == 0) ? "0.50" : "1.00");
    std::snprintf(buf, sizeof(buf), "%.2f", (double)(rng() % 10000) * 0.01);
    cat["B_iso_or_equiv"].push_back(buf);
  }
  return b;
}

lf::Json makeLargeNestedJson(size_t nObjs, size_t keysPerObj, size_t hugeObjKeys) {
  lf::Json root = lf::input::object();
  lf::Json arr = lf::input::array();
  arr.a.reserve(nObjs);
  for (size_t i = 0; i < nObjs; ++i) {
    lf::Json o = lf::input::object();
    o.o.reserve(keysPerObj);
    for (size_t k = 0; k < keysPerObj; ++k) {
      o.o.push_back({"field_" + std::to_string(k), lf::input::number((double)(i + k))});
    }
    arr.a.push_back(std::move(o));
  }
  root.o.push_back({"items", std::move(arr)});
  lf::Json huge = lf::input::object();
  huge.o.reserve(hugeObjKeys);
  for (size_t k = 0; k < hugeObjKeys; ++k) {
    huge.o.push_back({"k_" + std::to_string(k), lf::input::number((double)k)});
  }
  root.o.push_back({"huge", std::move(huge)});
  return root;
}

void runParity(std::ostream& out) {
  // 1. uniqueKeys: small, large (>16), nested duplicate precedence
  {
    lf::Json j = makeLargeNestedJson(12, 24, 256);
    lf::input::uniqueKeys(j);

    // Small object duplicate
    lf::Json ds = lf::input::object();
    ds.o.push_back({"a", lf::input::number(1)});
    ds.o.push_back({"b", lf::input::number(2)});
    ds.o.push_back({"a", lf::input::number(3)});
    out << "dup_small " << expectThrowMsg([&] { lf::input::uniqueKeys(ds); }, "dup_small") << "\n";

    // Large object (>16) duplicate precedence: nested child dup under key 2 must throw BEFORE key 18 dup!
    lf::Json dl = lf::input::object();
    for (int i = 0; i < 40; ++i) {
      lf::Json v = lf::input::number(i);
      if (i == 2) {
        v = lf::input::object();
        v.o.push_back({"inner", lf::input::number(1)});
        v.o.push_back({"inner", lf::input::number(2)});
      }
      dl.o.push_back({"k" + std::to_string(i), std::move(v)});
    }
    dl.o.push_back({"k18", lf::input::number(99)});
    out << "dup_large_prec " << expectThrowMsg([&] { lf::input::uniqueKeys(dl); }, "dup_large_prec") << "\n";

    // Large object (>16) with duplicate at end, no inner dup
    lf::Json dl2 = lf::input::object();
    for (int i = 0; i < 64; ++i) dl2.o.push_back({"x" + std::to_string(i), lf::input::number(i)});
    dl2.o.push_back({"x7", lf::input::number(1)});
    dl2.o.push_back({"x3", lf::input::number(2)});
    out << "dup_large_order " << expectThrowMsg([&] { lf::input::uniqueKeys(dl2); }, "dup_large_order") << "\n";
  }

  // 2. isCifReservedWord / quoteInto / serialize / roundtrip / errors
  {
    const std::vector<std::string> tests = {
        "", "A", "ATOM", "plain_value", "_leading", ";semi", "a b", "a\tb", "a#b",
        "sq'val", "dq\"val", "both'\"val", "line1\nline2", "line1\rline2", ";bad",
        "data_", "DATA_1", "Data_X", "save_", "SAVE_A", "loop_", "LOOP_", "LoOp_",
        "stop_", "STOP_", "global_", "GLOBAL_", "global_x", "loop_x", "stop_x",
        "x'y\nz", "a_b_c_d_e", "01234", "abcd_"
    };
    Hasher h;
    for (const auto& s : tests) {
      const bool rw = lf::input::isCifReservedWord(s);
      h.bytes(&rw, 1);
      h.str(lf::input::quote(s));
    }
    out << "quote_cases " << std::hex << h.h << std::dec << "\n";

    out << "quote_err1 " << expectThrowMsg([] { (void)lf::input::quote(";\nbad"); }, "quote_err1") << "\n";
    out << "quote_err2 " << expectThrowMsg([] { (void)lf::input::quote("a\n;b"); }, "quote_err2") << "\n";
    out << "quote_err3 " << expectThrowMsg([] { (void)lf::input::quote("a\r;b"); }, "quote_err3") << "\n";

    const lf::input::Block blk = makeSynthCif(120, 42);
    const std::string cifText = lf::input::serialize(blk, "parity");
    Hasher hc; hc.str(cifText);
    out << "serialize_120 " << std::hex << hc.h << std::dec << "\n";
    const auto reparsed = lf::input::cif(cifText);
    check(reparsed.at("atom_site").at("label_comp_id") == blk.at("atom_site").at("label_comp_id"),
          "reparsed atom_site.label_comp_id mismatch");
    check(reparsed.at("chem_comp").at("id") == std::vector<std::string>{"ALA"},
          "reparsed chem_comp.id mismatch");

    // Ragged category throws
    lf::input::Block rag;
    rag["cat"]["a"] = {"1", "2"};
    rag["cat"]["b"] = {"1"};
    out << "ragged_err " << expectThrowMsg([&] { (void)lf::input::serialize(rag); }, "ragged_err") << "\n";
  }

  // 3. formatNumberToBuf / dumpNumberInto / dump (centi, ints, scientific, surrogates, 2D parallel, nonfinite)
  {
    std::string outNum;
    char buf[64];
    auto emitNum = [&](double v) {
      const size_t n = lf::input::formatNumberToBuf(v, buf);
      outNum.append(buf, n);
      outNum.push_back(',');
    };
    emitNum(0.0);
    emitNum(-0.0);
    for (int k = 0; k <= 10000; k += 17) emitNum((double)k / 100.0);
    for (double v : {1.0, -1.0, 99.0, -99.0, 100.0, -100.0, 12345.0, -987654321.0,
                     999999999999999.0, -999999999999999.0, 1000000000000000.0,
                     -1e20, 1e-12, 3.141592653589793, -2.718281828459045})
      emitNum(v);
    Hasher hn; hn.str(outNum);
    out << "format_nums " << std::hex << hn.h << std::dec << "\n";

    out << "nf_nan " << expectThrowMsg([] { char b[64]; (void)lf::input::formatNumberToBuf(std::numeric_limits<double>::quiet_NaN(), b); }, "nf_nan") << "\n";
    out << "nf_inf " << expectThrowMsg([] { char b[64]; (void)lf::input::formatNumberToBuf(std::numeric_limits<double>::infinity(), b); }, "nf_inf") << "\n";

    // Strings incl. unpaired surrogate encoding and valid UTF-8 starting with 0xED
    lf::Json js = lf::input::object();
    js.o.push_back({"plain", lf::input::value("hello world 0123456789abcdef")});
    js.o.push_back({"esc", lf::input::value("a\"b\\c\nd\te\x01")});
    js.o.push_back({"surr", lf::input::value(std::string("\xed\xa0\x80", 3))});
    js.o.push_back({"utf8", lf::input::value(std::string("\xed\x9f\xbf", 3))});
    lf::Json mat = lf::input::array();
    mat.a.resize(130);
    for (size_t r = 0; r < 130; ++r) {
      mat.a[r] = lf::input::array();
      mat.a[r].a.reserve(130);
      for (size_t c = 0; c < 130; ++c) mat.a[r].a.push_back(lf::input::number((double)((r * 13 + c * 7) % 3175) / 100.0));
    }
    js.o.push_back({"pae", std::move(mat)});
    const std::string dumped = lf::input::dump(js, true);
    const std::string dumpedSeq = lf::input::dump(js, false);
    check(dumped == dumpedSeq, "parallel dump differs from sequential dump");
    Hasher hd; hd.str(dumped);
    out << "dump_full " << std::hex << hd.h << std::dec << "\n";

    // Deeply nested numeric-leading JSON arrays (depth 240) must not blow a 512 KiB stack.
    {
      lf::Json cur = lf::input::number(1.25);
      for (int d = 0; d < 240; ++d) {
        lf::Json arr = lf::input::array();
        arr.a.push_back(lf::input::number((double)d));
        arr.a.push_back(std::move(cur));
        arr.a.push_back(lf::input::number(9.5));
        cur = std::move(arr);
      }
      struct DeepArgs { const lf::Json* root; std::string out; };
      DeepArgs args{&cur, {}};
      auto runDeep = +[](void* vp) -> void* {
        auto* a = static_cast<DeepArgs*>(vp);
        a->out = lf::input::dump(*a->root, false);
        return nullptr;
      };
#if !defined(_WIN32)
      pthread_attr_t attr;
      pthread_attr_init(&attr);
      pthread_attr_setstacksize(&attr, 512u * 1024u);
      pthread_t thr;
      const int rc = pthread_create(&thr, &attr, runDeep, &args);
      pthread_attr_destroy(&attr);
      check(rc == 0, "pthread_create for depth-240 test failed");
      pthread_join(thr, nullptr);
#else
      runDeep(&args);
#endif
      const lf::Json reparsedDeep = lf::JsonReader(args.out).parse();
      const lf::Json* p = &reparsedDeep;
      for (int d = 239; d >= 0; --d) {
        check(p->isArray() && p->a.size() == 3 && p->a[0].isNumber() && p->a[0].n == (double)d &&
              p->a[2].isNumber() && p->a[2].n == 9.5, "depth-240 array element mismatch");
        p = &p->a[1];
      }
      check(p->isNumber() && p->n == 1.25, "depth-240 leaf mismatch");
    }
  }

  // 4. read / write / fileField (non-existent, directory refusal, roundtrip in local cwd subdir)
  {
    out << "read_missing " << expectThrowMsg([] { (void)lf::input::read("nonexistent_w70_sentinel_file.xyz"); }, "read_missing") << "\n";
    out << "read_dir " << expectThrowMsg([] { (void)lf::input::read("."); }, "read_dir") << "\n";
    const auto dir = std::filesystem::current_path() / ("w70_io_test_" + std::to_string((uint64_t)std::random_device{}()));
    struct RmGuard {
      std::filesystem::path p;
      ~RmGuard() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } rm{dir};
    std::filesystem::create_directories(dir);
    const auto f = dir / "sample.txt";
    const std::string payload = "hello w70\nline2\n";
    lf::input::write(f, payload);
    check(lf::input::read(f) == payload, "file read roundtrip mismatch");
    lf::Json body = lf::input::object();
    body.o.push_back({"dataPath", lf::input::value("sample.txt")});
    lf::input::fileField(body, "data", "dataPath", dir / "job.json", true);
    check(body.get("data") && body.get("data")->s == payload && !body.get("dataPath"),
          "fileField inline replacement mismatch");
    out << "io_ok 1\n";
  }
}

void runBench() {
  auto bench = [](const char* label, int iters, auto fn) {
    uint64_t hash = 0;
    for (int w = 0; w < 2; ++w) {
      uint64_t x = fn();
      if (w == 0) hash = x;
    }
    std::vector<double> ts;
    ts.reserve((size_t)iters);
    for (int it = 0; it < iters; ++it) {
      auto t0 = Clock::now();
      uint64_t x = fn();
      ts.push_back(msSince(t0));
      (void)x;
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-36s med=%7.3f ms  best=%7.3f ms  hash=%016llx\n",
                label, ts[ts.size() / 2], ts[0], (unsigned long long)hash);
  };

  // 1. uniqueKeys (500 objects x 40 keys + 1 huge 2000-key object)
  {
    const lf::Json j = makeLargeNestedJson(500, 40, 2000);
    bench("uniqueKeys (500x40 + 2000k)", 11, [&] {
      lf::input::uniqueKeys(j);
      return (uint64_t)j.o[0].second.a.size();
    });
  }

  // 2. serialize (20,000 rows x 12 cols = 240,000 cells)
  {
    const lf::input::Block b = makeSynthCif(20000, 777);
    bench("serialize (20k rows x 12 cols)", 11, [&] {
      const std::string s = lf::input::serialize(b, "bench");
      return (uint64_t)s.size() ^ (uint64_t)(unsigned char)s[s.size() / 2];
    });
  }

  // 3. quoteInto batch (200,000 mixed CIF tokens)
  {
    const lf::input::Block b = makeSynthCif(20000, 888);
    const auto& col1 = b.at("atom_site").at("Cartn_x");
    const auto& col2 = b.at("atom_site").at("label_comp_id");
    const auto& col3 = b.at("atom_site").at("label_atom_id");
    std::string out;
    out.reserve(4 * 1024 * 1024);
    bench("quoteInto (60k CIF tokens x4)", 11, [&] {
      out.clear();
      for (int rep = 0; rep < 4; ++rep) {
        for (size_t i = 0; i < col1.size(); ++i) {
          lf::input::quoteInto(col1[i], out);
          lf::input::quoteInto(col2[i], out);
          lf::input::quoteInto(col3[i], out);
        }
      }
      return (uint64_t)out.size();
    });
  }

  // 4. dump_1d_ints (50,000 integers incl. negative & 10-digit)
  {
    lf::Json arr = lf::input::array();
    arr.a.reserve(50000);
    for (int i = 0; i < 50000; ++i) arr.a.push_back(lf::input::number((double)((i % 2 ? -1 : 1) * (i * 19381 + 17))));
    bench("dump_1d_ints (50k ints)", 11, [&] {
      const std::string s = lf::input::dump(arr, false);
      return (uint64_t)s.size();
    });
  }

  // 5. dump_2d_pae (256 x 256 PAE matrix)
  {
    lf::Json mat = lf::input::array();
    mat.a.resize(256);
    for (size_t r = 0; r < 256; ++r) {
      mat.a[r] = lf::input::array();
      mat.a[r].a.reserve(256);
      for (size_t c = 0; c < 256; ++c) mat.a[r].a.push_back(lf::input::number((double)((r * 17 + c * 29) % 3175) / 100.0));
    }
    bench("dump_2d_pae (256x256, parallel)", 11, [&] {
      const std::string s = lf::input::dump(mat, true);
      return (uint64_t)s.size();
    });
  }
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
  std::printf("input_files_perf_parity_test: OK\n");
  return 0;
}
