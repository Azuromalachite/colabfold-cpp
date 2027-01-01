// CPU-only. This test calls lf::standalone::main, so link standalone.cpp beside it:
//   c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/standalone_embeddings_flags_test.cpp featurise/standalone.cpp \
//       -ldl -o /tmp/standalone_embeddings_flags_test && /tmp/standalone_embeddings_flags_test
#include "standalone_api.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

void check(bool ok, const std::string& msg) {
  if (ok) return;
  std::cerr << "FAIL: " << msg << "\n";
  std::exit(1);
}

void writeText(const fs::path& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
}

std::string readText(const fs::path& path) {
  std::ifstream in(path);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

std::vector<std::string> seenServerArgs;
std::vector<std::string> seenJobs;
bool captureOnly = false;

int fakeServe(int argc, char** argv) {
  std::string serveDir;
  seenServerArgs.clear();
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    seenServerArgs.push_back(a);
    if (a.compare(0, 8, "--serve=") == 0) serveDir = a.substr(8);
  }
  if (serveDir.empty() || captureOnly) return 0;
  for (;;) {
    std::vector<fs::path> jobs;
    for (auto& e : fs::directory_iterator(serveDir))
      if (e.path().extension() == ".job") jobs.push_back(e.path());
    std::sort(jobs.begin(), jobs.end());
    if (jobs.empty()) {
      usleep(1000);
      continue;
    }
    const fs::path job = jobs.front();
    const std::string body = readText(job);
    fs::remove(job);
    if (body == "quit\n") return 0;
    seenJobs.push_back(body);
    const std::string stem = job.string().substr(0, job.string().size() - 4);
    writeText(stem + ".ack", "0\n");
    fs::rename(stem + ".ack", stem + ".done");
  }
}

bool hasArg(const std::vector<std::string>& args, const std::string& flag) {
  return std::find(args.begin(), args.end(), flag) != args.end();
}

bool hasArgPrefix(const std::vector<std::string>& args, const std::string& prefix) {
  for (const auto& a : args)
    if (a.compare(0, prefix.size(), prefix) == 0) return true;
  return false;
}

}  // namespace

int main() {
  const auto tmp = fs::temp_directory_path() / ("standalone_emb_flags_" + std::to_string(getpid()));
  if (!fs::create_directory(tmp)) return 1;
  const auto cwd = fs::current_path();
  struct TmpGuard {
    fs::path cwd, tmp;
    ~TmpGuard() { std::error_code ec; fs::current_path(cwd, ec); fs::remove_all(tmp, ec); }
  } guard{cwd, tmp};
  fs::current_path(tmp);

  writeText("empty.cif", "");
  fs::create_directory("rel");
  writeText("rel/pair.npy", "");
  writeText("rel/single.npy", "");
  fs::create_directory("ef2_bundle");
  writeText("ef2_bundle/esmfold2_fast.bin.zst", "");

  using Flags = std::vector<std::string>;
  auto callMain = [&](const char* port, Flags flags) {
    std::vector<char*> argv;
    for (auto& f : flags) argv.push_back(f.data());
    argv.push_back(nullptr);
    return lf::standalone::main(port, (int)argv.size() - 1, argv.data(), fakeServe);
  };

  auto runBatch = [&](const char* port, Flags flags, const std::string& lines) {
    seenJobs.clear();
    seenServerArgs.clear();
    writeText("batch", lines);
    flags.insert(flags.begin(), {"cf", "--weights=.", "--ccd=empty.cif", "--batch=batch"});
    return callMain(port, std::move(flags));
  };

  // AF3: per-line --embeddings-only, --pair-precision=fp32, and canonicalized --load-*-embedding paths.
  check(runBatch("af3", {"--model=openbind0"},
                 "emb1.pdb --sequence=AG --embeddings-only --pair-precision=fp32\n"
                 "dec1.pdb --sequence=AG --load-pair-embedding=rel/pair.npy --load-single-embedding=rel/single.npy\n") == 0,
        "af3 batch per-line embedding flags");
  check(seenJobs.size() == 2, "af3 batch should dispatch 2 jobs");
  check(seenJobs[0].find("--embeddings-only\n") != std::string::npos &&
        seenJobs[0].find("--pair-precision=fp32\n") != std::string::npos,
        "af3 job 0 should receive --embeddings-only and --pair-precision=fp32");
  const std::string absPair = (tmp / "rel/pair.npy").string();
  const std::string absSingle = (tmp / "rel/single.npy").string();
  check(seenJobs[1].find("--load-pair-embedding=" + absPair + "\n") != std::string::npos &&
        seenJobs[1].find("--load-single-embedding=" + absSingle + "\n") != std::string::npos,
        "af3 job 1 should canonicalize relative embedding paths");

  // AF3: command-level --embeddings-only --pair-precision=fp32 stripped from serverArgs, forwarded to every line.
  check(runBatch("af3", {"--model=openbind0", "--embeddings-only", "--pair-precision=fp32"},
                 "emb2.pdb --sequence=AG\n") == 0,
        "af3 batch command-level --embeddings-only");
  check(!hasArg(seenServerArgs, "--embeddings-only") && !hasArgPrefix(seenServerArgs, "--pair-precision="),
        "af3 batch must strip --embeddings-only/--pair-precision from serverArgs");
  check(seenJobs.size() == 1 &&
        seenJobs[0].find("--embeddings-only\n") != std::string::npos &&
        seenJobs[0].find("--pair-precision=fp32\n") != std::string::npos,
        "af3 batch must forward command-level --embeddings-only/--pair-precision to job");

  // Both interchain switches are bare server defaults, including for loaded pairs.
  const std::string emb = "--save-interchain-embeddings", dist = "--save-interchain-distogram";
  const std::string first = "first.pdb --sequence=AG\n";
  const std::string next = "next.pdb --sequence=AG";
  check(runBatch("af3", {"--model=openbind0", emb, dist, emb},
                 first + next + " --load-pair-embedding=rel/pair.npy --load-single-embedding=rel/single.npy\n") == 0 &&
        seenJobs.size() == 2 && seenJobs[1].find("--load-pair-embedding=" + absPair + "\n") != std::string::npos &&
        seenJobs[1].find("--load-single-embedding=" + absSingle + "\n") != std::string::npos &&
        hasArg(seenServerArgs, emb) && hasArg(seenServerArgs, dist),
        "interchain batch defaults and repeated bare switch");
  seenServerArgs.clear();
  captureOnly = true;
  check(callMain("af3", {"cf", "--model=openbind0", "--weights=.", "--serve=direct", emb, dist}) == 0 &&
        hasArg(seenServerArgs, emb) && hasArg(seenServerArgs, dist), "explicit interchain server defaults");
  captureOnly = false;

  // A malformed second row must prevent even the valid first job from starting.
  for (const auto& flag : {emb, dist}) {
    check(runBatch("af3", {"--model=openbind0"}, first + next + " " + flag + "\n") == 0 &&
          seenJobs.size() == 2 && seenJobs[0].find(flag) == std::string::npos &&
          seenJobs[1].find(flag + "\n") != std::string::npos, "bare second-row switch: " + flag);
    for (std::string suffix : {"=", "=bad"}) {
      check(runBatch("af3", {"--model=openbind0", flag + suffix}, first) != 0 &&
            seenServerArgs.empty() && seenJobs.empty(), "reject command before dispatch: " + flag + suffix);
      check(runBatch("af3", {"--model=openbind0"}, first + next + " " + flag + suffix + "\n") != 0 &&
            seenServerArgs.empty() && seenJobs.empty(), "reject line before dispatch: " + flag + suffix);
    }
  }

  // AF3: command-level --load-pair-embedding (including empty value) and empty --pair-precision= must be rejected on --batch.
  check(runBatch("af3", {"--model=openbind0", "--load-pair-embedding=rel/pair.npy"},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject command-level --load-pair-embedding");
  check(runBatch("af3", {"--model=openbind0", "--load-pair-embedding="},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject empty command-level --load-pair-embedding=");
  check(runBatch("af3", {"--model=openbind0", "--pair-precision="},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject empty command-level --pair-precision=");
  check(runBatch("af3", {"--model=openbind0", "--pair-precision=fp32", "--pair-precision="},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject repeated empty --pair-precision=");
  check(runBatch("af3", {"--model=openbind0", "--pair-precision=fp32", "--pair-precision=fp32"},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject duplicate command-level --pair-precision");
  check(runBatch("af3", {"--model=openbind0", "--pair-precision=auto"},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject unsupported --pair-precision=auto");
  check(runBatch("af3", {"--model=openbind0", "--pair-precision=bogus"},
                 "dec2.pdb --sequence=AG --embeddings-only --pair-precision=fp32\n") != 0,
        "af3 batch must reject invalid command-level --pair-precision even when line overrides");
  check(runBatch("af3", {"--model=openbind0", "--embeddings-only=bogus"},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject value-bearing --embeddings-only=");
  check(runBatch("af3", {"--model=openbind0", "--save-embeddings=bogus"},
                 "dec2.pdb --sequence=AG\n") != 0,
        "af3 batch must reject value-bearing --save-embeddings=");

  // Cross-port unsupported command-level flags on --batch must be rejected rather than silently stripped.
  writeText("model.idx", "");
  check(runBatch("ef2", {"--pair-precision=fp32"}, "ef_bad.pdb --sequence=AG\n") != 0,
        "ef2 batch must reject unsupported --pair-precision=fp32");
  check(runBatch("ef2", {"--load-single-embedding=rel/single.npy"}, "ef_bad.pdb --sequence=AG\n") != 0,
        "ef2 batch must reject unsupported --load-single-embedding");
  check(runBatch("ef2", {"--save-embeddings=bogus"}, "ef_bad.pdb --sequence=AG\n") != 0,
        "ef2 batch must reject value-bearing --save-embeddings=");
  check(runBatch("af2", {"--embeddings-only"}, "af2_bad.pdb --sequence=AG\n") != 0,
        "af2 batch must reject unsupported --embeddings-only");
  check(runBatch("af2", {"--save-embeddings"}, "af2_bad.pdb --sequence=AG\n") != 0,
        "af2 batch must reject unsupported --save-embeddings");

  // EF2: float32-style weights dir (model.idx) with per-line & command-level flags.
  check(runBatch("ef2", {"--save-embeddings"},
                 "ef1.pdb --sequence=AG\n"
                 "ef2.pdb --sequence=AG --embeddings-only\n") == 0,
        "ef2 batch command-level --save-embeddings");
  check(!hasArg(seenServerArgs, "--save-embeddings") && !hasArg(seenServerArgs, "--embeddings-only"),
        "ef2 batch must strip --save-embeddings/--embeddings-only from serverArgs");
  check(seenJobs.size() == 2, "ef2 batch should dispatch 2 jobs");
  check(seenJobs[0].find("--save-embeddings\n") != std::string::npos, "ef2 job 0 gets command --save-embeddings");
  check(seenJobs[1].find("--embeddings-only\n") != std::string::npos, "ef2 job 1 gets line --embeddings-only");

  check(runBatch("ef2", {},
                 "ef3.pdb --sequence=AG --load-pair-embedding=rel/pair.npy\n") == 0,
        "ef2 batch per-line --load-pair-embedding");
  check(seenJobs.size() == 1 && seenJobs[0].find("--load-pair-embedding=" + absPair + "\n") != std::string::npos,
        "ef2 job canonicalizes --load-pair-embedding");

  // EF2: command-level --embeddings-only stripped from serverArgs, forwarded to line.
  check(runBatch("ef2", {"--embeddings-only"}, "ef4.pdb --sequence=AG\n") == 0,
        "ef2 batch command-level --embeddings-only");
  check(!hasArg(seenServerArgs, "--embeddings-only"), "ef2 batch strips --embeddings-only from serverArgs");
  check(seenJobs.size() == 1 && seenJobs[0].find("--embeddings-only\n") != std::string::npos,
        "ef2 batch forwards --embeddings-only to job");

  // --serve= must reject per-job embedding/bypass flags before creating server directory.
  check(callMain("af3", {"cf", "--weights=.", "--model=openbind0",
                         "--serve=bad_srv", "--load-pair-embedding=rel/pair.npy"}) != 0,
        "af3 --serve with --load-pair-embedding must fail");
  check(!fs::exists("bad_srv"), "af3 failed --serve must not create serve dir");
  check(callMain("af3", {"cf", "--weights=.", "--model=openbind0",
                         "--serve=bad_srv_val1", "--embeddings-only=bogus"}) != 0,
        "af3 --serve with value-bearing --embeddings-only= must fail");
  check(!fs::exists("bad_srv_val1"), "af3 failed --serve must not create serve dir");
  check(callMain("af3", {"cf", "--weights=.", "--model=openbind0",
                         "--serve=bad_srv_val2", "--save-embeddings=bogus"}) != 0,
        "af3 --serve with value-bearing --save-embeddings= must fail");
  check(!fs::exists("bad_srv_val2"), "af3 failed --serve must not create serve dir");
  check(callMain("ef2", {"cf", "--weights=.", "--serve=bad_srv_ef2_val", "--embeddings-only=bogus"}) != 0,
        "ef2 --serve with value-bearing --embeddings-only= must fail");
  check(!fs::exists("bad_srv_ef2_val"), "ef2 failed --serve must not create serve dir");
  check(callMain("af2", {"cf", "--weights=.", "--serve=bad_srv_af2", "--embeddings-only"}) != 0,
        "af2 --serve with --embeddings-only must fail");
  check(!fs::exists("bad_srv_af2"), "af2 failed --serve must not create serve dir");
  check(callMain("af2", {"cf", "--weights=.", "--serve=bad_srv_af2_save", "--save-embeddings"}) != 0,
        "af2 --serve with --save-embeddings must fail");
  check(!fs::exists("bad_srv_af2_save"), "af2 failed --serve must not create serve dir");

  // EF2: cold single fold with --weights=<bundle> and --load-pair-embedding=<npy> works WITHOUT --esmc-weights.
  seenServerArgs.clear();
  check(callMain("ef2", {"cf", "--weights=ef2_bundle", "--ccd=empty.cif", "--sequence=AG",
                         "--load-pair-embedding=rel/pair.npy", "--out=cold.pdb"}) == 0,
        "ef2 cold bypass without --esmc-weights");
  check(!hasArgPrefix(seenServerArgs, "--esmc-weights="), "ef2 cold bypass should not require --esmc-weights");

  std::cout << "Standalone embedding flags passed\n";
  return 0;
}
