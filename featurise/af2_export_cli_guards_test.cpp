// Offline regression test for AF2 CLI validation guards in featurise/af2_export.h:
//   1. Delimiter-only --sequence=: and empty chain segments (GS::AC, :GS, GS:, GS: :AC)
//      are rejected instead of silently dropping chains or bypassing A3M query validation.
//   2. --search combined with --paired-a3m is rejected instead of silently discarding --paired-a3m.
#include "af2_export.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

bool throwsWith(const std::function<void()>& fn, const char* substr, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string what = e.what();
    if (!substr || what.find(substr) != std::string::npos) return true;
    std::fprintf(stderr, "FAIL (%s): unexpected error \"%s\" (expected substring \"%s\")\n",
                 label, what.c_str(), substr);
    ++gFailed;
    return false;
  }
  std::fprintf(stderr, "FAIL (%s): expected exception containing \"%s\" but succeeded\n",
               label, substr ? substr : "");
  ++gFailed;
  return false;
}

void writeFile(const fs::path& p, const std::string& s) {
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + p.string());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  if (!out) throw std::runtime_error("failed writing " + p.string());
}

}  // namespace

int main() {
  // Keep any accidental search path strictly offline without invoking curl.
  lf::search::msaServer() = "http://offline test";

  const fs::path origCwd = fs::current_path();
  const fs::path tmp = fs::temp_directory_path() / ("af2_export_cli_guards_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "w_mono");
  fs::create_directories(tmp / "w_multi");
  fs::current_path(tmp);
  struct Cleanup {
    fs::path cwd;
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::current_path(cwd, ec);
      fs::remove_all(dir, ec);
    }
  } cleanup{origCwd, tmp};

  writeFile("w_mono/model.idx", "m meta/multimer 0\n");
  writeFile("w_mono/model.bin", "");
  writeFile("w_multi/model.idx", "m meta/multimer 1\n");
  writeFile("w_multi/model.bin", "");

  writeFile("mono.a3m", ">query\nGSA\n>hit1\nGTA\n");
  writeFile("a.a3m", ">q\nGS\n>h\nGT\n");
  writeFile("b.a3m", ">q\nAC\n>h\nAD\n");
  writeFile("pa.a3m", ">q\nGS\n>h\nAS\n");
  writeFile("pb.a3m", ">q\nAC\n>h\nSC\n");

  const std::string outArg = "out";
  const std::string wMono = "--weights=w_mono";
  const std::string wMulti = "--weights=w_multi";

  // 1. Delimiter-only --sequence=: / --sequence=:: and empty chain segments must be rejected.
  for (const char* badSeq : {":", "::", "GS::AC", ":GS", "GS:", "GS: :AC"}) {
    const std::string flag = std::string("--sequence=") + badSeq;
    throwsWith([&] {
      (void)lf::exportAf2(lf::Args({outArg, wMulti, "--recycles=0", flag}));
    }, "empty chain", badSeq);
  }

  // Delimiter-only --sequence=: with --a3m must also be rejected instead of bypassing A3M validation.
  throwsWith([&] {
    (void)lf::exportAf2(lf::Args({outArg, wMono, "--recycles=0", "--sequence=:", "--a3m=mono.a3m"}));
  }, "empty chain", "--sequence=: with --a3m");

  throwsWith([&] {
    (void)lf::exportAf2(lf::Args({outArg, wMulti, "--recycles=0", "--sequence=GS::AC", "--a3m=a.a3m,b.a3m"}));
  }, "empty chain", "--sequence=GS::AC with --a3m");

  // 2. --search combined with --paired-a3m must be rejected before any search runs.
  throwsWith([&] {
    (void)lf::exportAf2(lf::Args({outArg, wMono, "--recycles=0", "--sequence=GS", "--search", "--paired-a3m=pa.a3m"}));
  }, "--search and --paired-a3m", "--search + --paired-a3m monomer");

  throwsWith([&] {
    (void)lf::exportAf2(lf::Args({
        outArg, wMulti, "--recycles=0", "--sequence=GS:AC", "--search", "--paired-a3m=pa.a3m,pb.a3m"}));
  }, "--search and --paired-a3m", "--search + --paired-a3m multimer");

  // 3. Positive controls: valid --sequence, --a3m alone, and --a3m + --paired-a3m continue to work.
  try {
    const auto mono = lf::exportAf2(lf::Args({outArg, wMono, "--recycles=0", "--sequence=GSA"}));
    check(!mono.entries.list.empty(), "positive control: monomer --sequence");

    const auto multi = lf::exportAf2(lf::Args({outArg, wMulti, "--recycles=0", "--sequence=GS:AC"}));
    check(!multi.entries.list.empty(), "positive control: multimer --sequence=GS:AC");

    const auto a3mOnly = lf::exportAf2(lf::Args({outArg, wMono, "--recycles=0", "--a3m=mono.a3m"}));
    check(!a3mOnly.entries.list.empty(), "positive control: --a3m alone without --sequence");

    const auto paired = lf::exportAf2(lf::Args({
        outArg, wMulti, "--recycles=0", "--sequence=GS:AC",
        "--a3m=a.a3m,b.a3m", "--paired-a3m=pa.a3m,pb.a3m"}));
    check(!paired.entries.list.empty(), "positive control: --a3m + --paired-a3m");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (positive controls): %s\n", e.what());
    ++gFailed;
  }

  if (gFailed) {
    std::fprintf(stderr, "af2_export_cli_guards_test: %d failure(s)\n", gFailed);
    return 1;
  }
  std::printf("af2_export_cli_guards_test: ok\n");
  return 0;
}
