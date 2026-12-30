// Standalone byte-exact parity, edge-case, error-path, and paired ABBA benchmark for featurise/fetch.h.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -I. featurise/fetch_perf_parity_test.cpp -o fetch_test && ./fetch_test
#include "featurise/fetch.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

std::string refPortOf(const std::string& name) {
  for (const auto& m : lf::fetch::af3Models()) if (m == name) return "af3";
  const bool monomer = name.size() == 11 && name.compare(0, 6, "model_") == 0 && name.compare(7, 4, "_ptm") == 0;
  const bool multimer = name.size() == 19 && name.compare(0, 6, "model_") == 0 && name.compare(7, 12, "_multimer_v3") == 0;
  if ((monomer || multimer) && name[6] >= '1' && name[6] <= '5') return "af2";
  if (name == "ef2-fast-600m" || name == "ef2-fast-300m" || name == "ef2" || name == "ef2-fast" || name == "ef2.1" ||
      name == "ef2.1-fast")
    return "ef2";
  if (name == "bioemu2") return "bioemu2";
  if (name == "rfd4p") return "rfd4p";
  throw std::runtime_error("no model " + name + ": " + lf::fetch::modelNames());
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
  // 1. All valid model names + invalid near-misses
  const std::vector<std::string> validModels = {
      "af3", "boltz2", "chai1", "protenix2", "protenix1", "intellifold2", "rosettafold3",
      "opendde", "opendde_v2", "openbind0", "openfold3", "mol1", "helico", "helixfold3",
      "nucleo1", "ofold",
      "model_1_ptm", "model_2_ptm", "model_3_ptm", "model_4_ptm", "model_5_ptm",
      "model_1_multimer_v3", "model_2_multimer_v3", "model_3_multimer_v3",
      "model_4_multimer_v3", "model_5_multimer_v3",
      "ef2-fast-600m", "ef2-fast-300m", "ef2-fast", "ef2", "ef2.1-fast", "ef2.1",
      "bioemu2", "rfd4p"
  };
  uint64_t h = 0xcbf29ce484222325ULL;
  for (const auto& m : validModels) {
    const std::string got = lf::fetch::portOf(m);
    const std::string ref = refPortOf(m);
    if (got != ref) { std::fprintf(stderr, "FAIL portOf(%s): %s != %s\n", m.c_str(), got.c_str(), ref.c_str()); std::exit(1); }
    hashStr(h, got);
  }
  out << "portOf_valid " << std::hex << h << std::dec << "\n";

  const std::vector<std::string> invalidModels = {
      "", "a", "af2", "AF3", "boltz", "boltz3", "model_0_ptm", "model_6_ptm",
      "model_0_multimer_v3", "model_6_multimer_v3", "model_1_ptm_x", "ef2.2", "ef2-fast-900m",
      "bioemu3", "rfd4", "unknown_model_name", "nucleo2", "ofold2"
  };
  uint64_t he = 0xcbf29ce484222325ULL;
  for (const auto& m : invalidModels) {
    const std::string gotMsg = expectThrowMsg([&] { (void)lf::fetch::portOf(m); }, "portOf_bad");
    const std::string refMsg = expectThrowMsg([&] { (void)refPortOf(m); }, "refPortOf_bad");
    if (gotMsg != refMsg) { std::fprintf(stderr, "FAIL portOf err(%s)\n", m.c_str()); std::exit(1); }
    hashStr(he, gotMsg);
  }
  out << "portOf_invalid " << std::hex << he << std::dec << "\n";

  // 2. blobTable integrity + offline cache-hit model()/blob() path (no network!)
  const auto dir = std::filesystem::current_path() / ("w87_fetch_test_" + std::to_string((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()));
  struct RmGuard {
    std::filesystem::path p;
    ~RmGuard() { std::error_code ec; std::filesystem::remove_all(p, ec); }
  } rm{dir};
  std::filesystem::create_directories(dir);
  auto seedBlob = [&](const std::string& name) {
    for (const auto& b : lf::fetch::blobTable()) {
      if (b.name != name) continue;
      const std::string dest = dir.string() + "/af3am-" + name;
      std::filesystem::create_directories(dest);
      const std::string base = b.file.substr(b.file.rfind('/') + 1);
      { std::ofstream f(dest + "/" + base, std::ios::binary); f << "x"; }
      if (!b.companion.empty()) {
        const std::string cb = b.companion.substr(b.companion.rfind('/') + 1);
        std::ofstream cf(dest + "/" + cb, std::ios::binary); cf << "y";
      }
      { std::ofstream sf(dest + "/.source", std::ios::binary); sf << lf::fetch::AF3_ANY_MODEL << b.since << "/" << b.file; }
      return;
    }
    std::fprintf(stderr, "FAIL seedBlob(%s)\n", name.c_str());
    std::exit(1);
  };
  uint64_t hb = 0xcbf29ce484222325ULL;
  for (const auto& b : lf::fetch::blobTable()) {
    seedBlob(b.name);
    const std::string got = lf::fetch::blob(dir.string(), b.name);
    hashStr(hb, got.substr(dir.string().size()));
  }
  out << "blob_cache_all " << std::hex << hb << std::dec << "\n";
  out << "blob_missing " << expectThrowMsg([&] { (void)lf::fetch::blob(dir.string(), "does_not_exist"); }, "blob_missing") << "\n";

  // model() cache-hit across all ports
  for (const char* m : {"boltz2", "chai1", "model_1_ptm", "ef2-fast-300m", "ef2.1-fast", "bioemu2", "rfd4p"}) {
    const auto w = lf::fetch::model(dir.string(), m);
    out << "model_" << m << " " << w.port << " " << w.dirs.size() << "\n";
  }
  out << "model_nucleo1 " << expectThrowMsg([&] { (void)lf::fetch::model(dir.string(), "nucleo1"); }, "model_nucleo1") << "\n";

  // 3. acceptModelTerms validation + non-mutation on failure
  lf::fetch::acceptedModelTerms().clear();
  out << "terms_bad " << expectThrowMsg([] { lf::fetch::acceptModelTerms("alphafold3,bogus"); }, "terms_bad") << "\n";
  if (!lf::fetch::acceptedModelTerms().empty()) { std::fprintf(stderr, "FAIL terms mutated on error\n"); std::exit(1); }
  lf::fetch::acceptModelTerms(" alphafold3 , alphafold3 ");
  if (lf::fetch::acceptedModelTerms().size() != 1 || !lf::fetch::acceptedModelTerms().count("alphafold3")) {
    std::fprintf(stderr, "FAIL terms valid\n");
    std::exit(1);
  }
  out << "terms_ok 1\n";
}

void runBench() {
  const std::vector<std::string> models = {
      "af3", "boltz2", "chai1", "protenix2", "protenix1", "intellifold2", "rosettafold3",
      "opendde", "opendde_v2", "openbind0", "openfold3", "mol1", "helico", "helixfold3",
      "nucleo1", "ofold", "model_3_ptm", "model_5_multimer_v3", "ef2-fast-600m", "ef2.1-fast",
      "bioemu2", "rfd4p"
  };
  const auto dir = std::filesystem::current_path() / ("w87_bench_dir_" + std::to_string((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()));
  struct RmGuard {
    std::filesystem::path p;
    ~RmGuard() { std::error_code ec; std::filesystem::remove_all(p, ec); }
  } rm{dir};
  std::filesystem::create_directories(dir);
  for (const auto& b : lf::fetch::blobTable()) {
    const std::string dest = dir.string() + "/af3am-" + b.name;
    std::filesystem::create_directories(dest);
    const std::string base = b.file.substr(b.file.rfind('/') + 1);
    { std::ofstream f(dest + "/" + base, std::ios::binary); f << "x"; }
    if (!b.companion.empty()) {
      const std::string cb = b.companion.substr(b.companion.rfind('/') + 1);
      std::ofstream cf(dest + "/" + cb, std::ios::binary); cf << "y";
    }
    { std::ofstream sf(dest + "/.source", std::ios::binary); sf << lf::fetch::AF3_ANY_MODEL << b.since << "/" << b.file; }
  }
  const std::string root = dir.string();
  std::vector<std::string> blobNames;
  for (const auto& b : lf::fetch::blobTable()) blobNames.push_back(b.name);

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

  bench("portOf (2.2M lookups)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < 100000; ++r)
      for (const auto& m : models) acc += (uint64_t)lf::fetch::portOf(m).size();
    return acc;
  });
  bench("acceptModelTerms (200k)", [&] {
    uint64_t acc = 0;
    const std::string s = " alphafold3 , alphafold3 ";
    for (int r = 0; r < 200000; ++r) {
      lf::fetch::acceptModelTerms(s);
      acc += lf::fetch::acceptedModelTerms().size();
    }
    return acc;
  });
  bench("blob cache-hit (37 blobs x 200)", [&] {
    uint64_t acc = 0;
    for (int r = 0; r < 200; ++r)
      for (const auto& name : blobNames) acc += lf::fetch::blob(root, name).size();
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
  std::printf("fetch_perf_parity_test: OK\n");
  return 0;
}
