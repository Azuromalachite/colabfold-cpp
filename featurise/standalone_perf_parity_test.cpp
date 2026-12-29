// Standalone parity + benchmark suite for lf::standalone (W86).
// Verifies byte-exact parity for flag classifiers, refuseUnknownFlags,
// Run::foldFlags, af2WarmShape (streaming A3M scan incl. chunk boundaries,
// missing/dir/empty/no-newline edge cases), and ef2WarmShape (incl. non-AA bytes).
#include "standalone.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace st = lf::standalone;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

void fnvByte(uint64_t& h, uint8_t b) {
  h ^= b;
  h *= kFnvPrime;
}
void fnvStr(uint64_t& h, const std::string& s) {
  for (unsigned char ch : s) fnvByte(h, ch);
  fnvByte(h, 0xff);
}
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

void writeBin(const fs::path& p, const std::string& data) {
  FILE* f = std::fopen(p.c_str(), "wb");
  require(f != nullptr, "cannot open temp fixture for write");
  const size_t n = std::fwrite(data.data(), 1, data.size(), f);
  const int rc = std::fclose(f);
  require(n == data.size() && rc == 0, "short write on temp fixture");
}

std::string makeA3m(int seqs, int len, bool padToBoundary) {
  std::string out;
  out.reserve(static_cast<size_t>(seqs) * (static_cast<size_t>(len) + 24));
  static constexpr const char* kAA = "ACDEFGHIKLMNPQRSTVWY";
  for (int i = 0; i < seqs; ++i) {
    if (padToBoundary && i == 1) {
      // Force the second '>' header right onto the 65536-byte fread boundary.
      if (out.size() < 65535) out.append(65535 - out.size(), 'a');
      out.push_back('\n');
    }
    out += ">seq_";
    out += std::to_string(i);
    out += " taxid=9606\n";
    for (int j = 0; j < len; ++j) {
      const char ch = kAA[(i * 7 + j * 13) % 20];
      out.push_back((j % 11 == 0 && i > 0) ? static_cast<char>(ch + ('a' - 'A')) : ch);
    }
    out.push_back('\n');
  }
  return out;
}

template <class Fn>
double timeMs(Fn&& fn, int iters) {
  fn();  // warmup
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t sink = 0;
  for (int i = 0; i < iters; ++i) sink += fn();
  const auto t1 = std::chrono::steady_clock::now();
  if (sink == 0xdeadbeefULL) std::cerr << sink;
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  const fs::path tmpRoot = fs::current_path() / ("_w86_tmp_" + std::to_string(static_cast<unsigned long long>(getpid())));
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmpRoot};
  fs::create_directories(tmpRoot);

  uint64_t h = kFnvOffset;

  // 1. Flag classification parity (inputFlags, processFlags, featuriserFlags).
  const std::vector<std::string> probeFlags = {
      "a3m", "affinity", "affinity-binder", "affinity-coords", "annotated-topology", "atomize",
      "ccd", "ccd-dir", "contacts", "contacts-top", "cyclic-chains", "defaults", "esmc-weights",
      "family", "job", "kinds", "lag-ns", "ligands", "max-extra", "max-msa", "max-template-date",
      "mfold", "mfold-ensemble", "mfold-out", "mfold-weights", "mode", "model", "modify",
      "msa-mask", "msa-server", "no-span-chains", "no-weights", "pair-by", "paired-a3m",
      "physical-guidance", "physicality", "prepared", "propagate-from", "propagation-steps",
      "recycles", "search", "search-templates", "searched", "seed", "sequence", "smiles",
      "steering", "steps", "template", "template-pad", "template-search-chains", "template-slots",
      "use-dropout", "weights", "weights-dir", "wide-tokens", "accept-model-terms", "bogus", ""};

  for (const auto& name : probeFlags) {
    fnvByte(h, st::inputFlags().count(name) ? 1 : 0);
    fnvByte(h, st::processFlags().count(name) ? 1 : 0);
    fnvStr(h, st::flagName("--" + name + "=val"));
    fnvStr(h, st::flagName("--" + name));
    fnvStr(h, st::flagName(name));
  }
  const std::vector<std::string> ports = {"af3", "af2", "ef2", "bioemu2"};
  for (const auto& port : ports) {
    const auto& fsSet = st::featuriserFlags(port);
    for (const auto& name : probeFlags) {
      fnvByte(h, fsSet.count(name) ? 1 : 0);
    }
    // Check refuseUnknownFlags accepts every known flag and refuses an unknown one.
    std::vector<std::string> okList = {"out_dir"};
    for (const auto& f : fsSet) {
      okList.push_back(f == "physical-guidance" ? "--physical-guidance" : ("--" + f + "=1"));
    }
    for (const auto& f : st::processFlags()) okList.push_back("--" + f + "=x");
    st::refuseUnknownFlags(lf::Args(okList), port);
    bool refused = false;
    try {
      st::refuseUnknownFlags(lf::Args({"out_dir", "--definitely-unknown=1"}), port);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find("unknown flag --definitely-unknown:") != std::string::npos;
    }
    require(refused, "refuseUnknownFlags did not refuse unknown flag");
    fnvByte(h, refused ? 1 : 0);
  }
  // Check unknown port throws std::out_of_range as before.
  {
    bool threw = false;
    try {
      st::refuseUnknownFlags(lf::Args({"out_dir", "--bogus"}), "no_such_port");
    } catch (const std::out_of_range&) {
      threw = true;
    }
    require(threw, "unknown port did not throw out_of_range");
    fnvByte(h, threw ? 1 : 0);
  }

  // 2. Run::foldFlags parity (with and without alsoInput).
  {
    std::vector<std::string> cmd = {
        "prog", "--sequence=ACDEF", "--a3m=a.a3m", "--model=m1", "--weights-dir=/w",
        "--msa-server=https://example", "--ccd-dir=/c", "--recycles=3", "--steps=200",
        "--samples=5", "--out=/dev/null", "--seed=42", "--pair-by=species", "--max-msa=128",
        "--template=t.cif", "--physicality=high_quality", "--prepared", "--unknown=1"};
    std::vector<char*> argvPtrs;
    for (auto& s : cmd) argvPtrs.push_back(s.data());
    st::Run run(static_cast<int>(argvPtrs.size()), argvPtrs.data(), "default_model");
    for (const auto& f : run.foldFlags()) fnvStr(h, f);
    for (const auto& f : run.foldFlags({"recycles", "sequence"})) fnvStr(h, f);
  }

  // 3. af2WarmShape edge cases.
  const fs::path a3mEmpty = tmpRoot / "empty.a3m";
  const fs::path a3mNoNl = tmpRoot / "nonl.a3m";
  const fs::path a3mSplit = tmpRoot / "split.a3m";
  const fs::path a3mMulti = tmpRoot / "multi.a3m";
  const fs::path a3mLeadSeq = tmpRoot / "leadseq.a3m";
  const fs::path a3mDir = tmpRoot / "dir.a3m";
  const fs::path a3mBig = tmpRoot / "big.a3m";
  writeBin(a3mEmpty, "");
  writeBin(a3mNoNl, ">q\nMKTLLaaVVV");
  writeBin(a3mSplit, makeA3m(25, 160, true));
  writeBin(a3mMulti, ">q1\nacdefGHIK\nLMNPqrst\n\n>h2\nACDEFGHIKLMNP\n>h3\nAAAA\n");
  writeBin(a3mLeadSeq, "ZZZZZZ\n>q1\nACDE\nFGHI\n>h2\nAAAA\n");
  fs::create_directories(a3mDir);
  writeBin(a3mBig, makeA3m(12000, 180, false));  // ~2.3 MB MSA

  const std::vector<std::vector<std::string>> af2Cases = {
      {"--sequence=ACDEF:GHIK"},
      {"--sequence=ACDEF:GHIK", "--a3m=" + a3mEmpty.string()},
      {"--sequence=", "--a3m=" + a3mEmpty.string()},
      {"--sequence=::::", "--a3m=" + a3mNoNl.string()},
      {"--a3m=" + a3mNoNl.string()},
      {"--a3m=" + a3mSplit.string()},
      {"--sequence=ACDE", "--a3m=" + a3mSplit.string() + "," + a3mEmpty.string()},
      {"--a3m=" + a3mMulti.string()},
      {"--a3m=" + a3mLeadSeq.string()},
      {"--sequence=ACDEF", "--a3m=" + a3mDir.string()},
      {"--a3m=" + a3mDir.string()},
      {"--a3m=" + a3mBig.string(), "--max-msa=512", "--max-extra=1024"},
      {"--sequence=ACDEFGHIK", "--a3m=" + a3mBig.string(), "--search", "--max-msa=256", "--max-extra=512"},
  };
  for (const auto& c : af2Cases) {
    fnvStr(h, st::af2WarmShape(lf::Args(c)));
  }
  // Missing A3M file must throw.
  {
    bool threw = false;
    try {
      (void)st::af2WarmShape(lf::Args({"--a3m=" + (tmpRoot / "missing.a3m").string()}));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "af2WarmShape did not throw on missing file");
    fnvByte(h, threw ? 1 : 0);
  }

  // 4. ef2WarmShape including non-AA bytes (digits, colons, lowercase, X).
  std::string longSeq;
  longSeq.reserve(4096);
  static constexpr const char* kAA20 = "ACDEFGHIKLMNPQRSTVWY";
  for (int i = 0; i < 4000; ++i) {
    if (i > 0 && i % 200 == 0) longSeq.push_back(':');
    longSeq.push_back(kAA20[i % 20]);
  }
  const std::vector<std::string> ef2Seqs = {
      "", ":::", "A", "W", "V", "ACDEFGHIKLMNPQRSTVWY", "ACDE:FGHI:KLMN",
      "X0123456789abcdefghijklmnopqrstuvwxyz", longSeq};
  for (const auto& s : ef2Seqs) {
    fnvStr(h, st::ef2WarmShape(lf::Args({"--sequence=" + s})));
  }

  if (!bench) {
    std::printf("standalone_perf_parity_test: OK h=%016llx\n",
                static_cast<unsigned long long>(h));
    return 0;
  }

  // Paired benchmarks.
  const lf::Args bigA3mNoSeq({"--a3m=" + a3mBig.string(), "--max-msa=512", "--max-extra=1024"});
  const lf::Args bigA3mWithSeq({"--sequence=" + longSeq.substr(0, 180), "--a3m=" + a3mBig.string(),
                                "--max-msa=512", "--max-extra=1024"});
  const lf::Args ef2Long({"--sequence=" + longSeq});
  std::vector<std::string> manyFlags = {"out_dir"};
  for (int i = 0; i < 200; ++i) {
    const auto& name = probeFlags[i % (probeFlags.size() - 2)];  // skip "bogus" and ""
    if (name == "steps" || name == "bogus" || name == "model" || name == "weights-dir" ||
        name == "esmc-weights" || name == "lag-ns" || name == "mode" || name == "propagate-from" ||
        name == "propagation-steps" || name == "steering" || name == "defaults" || name == "recycles" ||
        name == "use-dropout" || name == "weights" || name == "max-extra" || name == "msa-mask" ||
        name == "template-pad" || name == "physicality" || name == "prepared" || name == "max-template-date")
      manyFlags.push_back("--a3m=x.a3m");
    else if (name == "physical-guidance")
      manyFlags.push_back(st::featuriserFlags("af3").count("physical-guidance") ? "--physical-guidance" : "--a3m=x.a3m");
    else if (name == "msa-server")
      manyFlags.push_back("--msa-server=https://example.invalid");
    else if (name == "accept-model-terms")
      manyFlags.push_back("--accept-model-terms=alphafold3");
    else if (name == "ccd-dir")
      manyFlags.push_back("--ccd-dir=" + tmpRoot.string());
    else
      manyFlags.push_back("--" + name + "=val");
  }
  const lf::Args flagArgs(manyFlags);
  std::vector<char*> runArgv;
  std::vector<std::string> runCmd = {"prog"};
  for (size_t i = 1; i < manyFlags.size(); ++i) runCmd.push_back(manyFlags[i]);
  runCmd.push_back("--out=/dev/null");
  for (auto& s : runCmd) runArgv.push_back(s.data());
  st::Run runObj(static_cast<int>(runArgv.size()), runArgv.data(), "m");
  const std::set<std::string> emptySet;

  auto run = [](const char* label, double ms) { std::printf("%-30s %8.3f ms\n", label, ms); };
  run("af2WarmShape_big_noSeq_20x", timeMs([&]() -> uint64_t {
        return st::af2WarmShape(bigA3mNoSeq).size();
      }, 20));
  run("af2WarmShape_big_seq_20x", timeMs([&]() -> uint64_t {
        return st::af2WarmShape(bigA3mWithSeq).size();
      }, 20));
  run("ef2WarmShape_4000aa_5000x", timeMs([&]() -> uint64_t {
        return st::ef2WarmShape(ef2Long).size();
      }, 5000));
  run("refuseUnknown_af3_2000x", timeMs([&]() -> uint64_t {
        st::refuseUnknownFlags(flagArgs, "af3");
        return 1;
      }, 2000));
  run("foldFlags_2000x", timeMs([&]() -> uint64_t {
        return runObj.foldFlags(emptySet).size();
      }, 2000));
  return 0;
}
