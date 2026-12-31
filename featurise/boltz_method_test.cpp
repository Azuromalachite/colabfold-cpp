// No weights, network or GPU. Link with the production standalone.o:
// c++ -std=c++17 -O1 -ffp-contract=off -pthread featurise/boltz_method_test.cpp standalone.o -ldl -o boltz_method_test
#include "standalone.h"
#include "standalone_api.h"
#include <cassert>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <optional>
#include <thread>

namespace fs = std::filesystem;
using Flags = std::vector<std::string>;

static void write(const fs::path& path, const std::string& text) {
  std::ofstream out(path); out << text; assert(out.good());
}

static std::optional<int> methodOf(const lf::Entries& entries) {
  std::optional<int> method;
  for (const auto& e : entries.list) {
    assert(e.name != "batch.methodId");
    if (e.name == "batch.method") {
      assert(!method && e.kind == 'm');
      method = std::stoi(e.value);
    }
  }
  return method;
}

static void sameFeatures(const lf::Af3Export& a, const lf::Af3Export& b) {
  std::vector<const lf::Entries::E*> left, right;
  for (const auto& e : a.entries.list) if (e.name != "batch.method") left.push_back(&e);
  for (const auto& e : b.entries.list) if (e.name != "batch.method") right.push_back(&e);
  assert(left.size() == right.size());
  for (size_t i = 0; i < left.size(); ++i) {
    const auto& x = *left[i]; const auto& y = *right[i];
    assert(x.kind == y.kind && x.name == y.name && x.value == y.value && x.size() == y.size());
    assert(!x.size() || std::memcmp(x.data(), y.data(), x.size() * 4) == 0);
  }
  assert(a.tokens == b.tokens && a.pdb == b.pdb && a.chainIds == b.chainIds);
}

static lf::Af3Export features(Flags flags = {}, const std::string& family = "boltz2") {
  const lf::Args args(flags);
  if (args.option("job").empty() && args.option("sequence").empty()) flags.push_back("--sequence=ACDE");
  flags.insert(flags.end(), {"--no-weights", "--family=" + family, "--seed=42", "--max-msa=1"});
  return lf::exportAf3(lf::Args(flags));
}

template<class F> static void refused(F fn) {
  bool threw = false;
  try { fn(); } catch (const std::runtime_error&) { threw = true; }
  assert(threw);
}

static std::vector<std::optional<int>> expected;
static size_t seen = 0;
static bool serverStartOnly = false;
static size_t backendCalls = 0;

static void checkInput(const std::string& dir, const Flags& flags) {
  assert(seen < expected.size());
  std::ifstream in(dir + "/model.idx"); assert(in.good());
  std::optional<int> method;
  for (std::string line; std::getline(in, line);) {
    if (line.compare(0, 15, "m batch.method ") == 0) {
      assert(!method); method = std::stoi(line.substr(15));
    }
    assert(line.find("batch.methodId") == std::string::npos);
  }
  assert(method == expected[seen++]);
  for (const auto& flag : flags) assert(flag.compare(0, 8, "--method") != 0);
}

static bool consume(const fs::path& job) {
  std::ifstream in(job); assert(in.good());
  std::string dir; std::getline(in, dir);
  if (dir == "quit") { fs::remove(job); return true; }
  Flags flags;
  for (std::string line; std::getline(in, line);) flags.push_back(line);
  checkInput(dir, flags);
  const fs::path base = job.parent_path() / job.stem();
  write(base.string() + ".done.part", "0\n");
  fs::remove(job);
  fs::rename(base.string() + ".done.part", base.string() + ".done");
  return false;
}

static int mockFold(int argc, char** argv) {
  ++backendCalls;
  Flags flags(argv + 2, argv + argc);
  if (std::string(argv[1]) != "-") {
    const fs::path dir = argv[1];
    for (;;) {
      const bool done = lf::standalone::inputMade();
      if (fs::exists(dir / "model.idx")) break;
      if (done || fs::exists(dir / "model.failed")) return 1;
      usleep(1000);
    }
    checkInput(argv[1], flags);
    return 0;
  }
  if (serverStartOnly) return 0;
  const fs::path server = lf::Args(flags).option("serve");
  for (;;) {
    std::vector<fs::path> jobs;
    for (const auto& e : fs::directory_iterator(server)) if (e.path().extension() == ".job") jobs.push_back(e.path());
    std::sort(jobs.begin(), jobs.end());
    for (const auto& job : jobs) if (consume(job)) return 0;
    usleep(1000);
  }
}

static int cli(Flags flags, const char* port = "af3") {
  flags.insert(flags.begin(), "cf-" + std::string(port));
  std::vector<char*> argv;
  for (auto& flag : flags) argv.push_back(flag.data());
  argv.push_back(nullptr);
  return lf::standalone::main(port, (int)flags.size(), argv.data(), mockFold);
}

static void checkHelp(bool enabled) {
  std::fflush(stdout);
  std::string path = (fs::temp_directory_path() / "method_help_XXXXXX").string();
  const int fd = mkstemp(path.data()); assert(fd >= 0);
  unlink(path.c_str());
  FILE* output = fdopen(fd, "w+"); assert(output);
  const int saved = dup(fileno(stdout)); assert(saved >= 0);
  assert(dup2(fd, fileno(stdout)) >= 0);
  assert(cli({"--help"}) == 0);
  assert(std::fflush(stdout) == 0);
  assert(dup2(saved, fileno(stdout)) >= 0); close(saved);
  std::rewind(output);
  std::string text;
  for (int c; (c = std::fgetc(output)) != EOF;) text.push_back((char)c);
  std::fclose(output);
  assert((text.find("--method=") != std::string::npos) == enabled);
  assert(text.find("{boltz-method}") == std::string::npos);
}

int main(int argc, char** argv) {
  alarm(90);  // a routing regression must fail rather than leave a client waiting indefinitely
  const fs::path dir = fs::temp_directory_path() / ("boltz_method_test_" + std::to_string(getpid()));
  fs::create_directories(dir);
  struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{dir};

  assert(argc == 1 || (argc == 2 && std::string(argv[1]) == "unsupported-backend"));
  lf::standalone::BOLTZ2_METHOD = argc == 1;
  checkHelp(lf::standalone::BOLTZ2_METHOD);
  if (!lf::standalone::BOLTZ2_METHOD) {
    assert(cli({"--model=boltz2", "--weights=" + dir.string(), "--sequence=ACDE", "--method=md"}) != 0);
    assert(cli({"--server=" + (dir / "missing").string(), "--sequence=ACDE", "--method=md"}) != 0);
    const fs::path batch = dir / "unsupported.txt";
    write(batch, (dir / "fold.pdb").string() + " --sequence=ACDE --method=md\n");
    assert(cli({"--model=boltz2", "--weights=" + dir.string(), "--batch=" + batch.string()}) != 0);
    std::puts("Unsupported backend hides and refuses method overrides on cold, batch and client paths");
    return 0;
  }

  assert(!lf::boltzMethodOption({}, "af3"));
  assert(lf::boltzMethodOption({"--method=MD"}, "boltz2") == 0);
  assert(lf::boltzMethodOption({"--method=Solution NMR"}, "boltz2") == 3);
  assert(lf::boltzMethodOption({"--method=md", "--method=md"}, "boltz2") == 0);
  for (const Flags bad : {Flags{"--method"}, Flags{"--method="}, Flags{"--method=typo"},
                           Flags{"--method=md", "--method=x-ray diffraction"}})
    refused([&] { lf::boltzMethodOption(bad, "boltz2"); });
  for (const auto* family : {"af3", "chai1", "protenix2", "ofold", "helixfold3"})
    refused([&] { features({"--method=md"}, family); });

  const auto normal = features();
  const auto md = features({"--method=MD"});
  const auto xray = features({"--method=x-ray diffraction"});
  assert(!methodOf(normal.entries) && methodOf(md.entries) == 0 && methodOf(xray.entries) == 1);
  sameFeatures(normal, md); sameFeatures(normal, xray);
  const auto again = features();
  assert(!methodOf(again.entries)); sameFeatures(normal, again);

  // Existing cyclic conditioning survives selecting MD, with no numerical feature changes.
  const fs::path job = dir / "job.json";
  write(job, R"({"name":"cyclic","modelSeeds":[42],"sequences":[{"protein":{"id":"A","sequence":"ACDE","cyclic":true}}]})");
  const auto cyclic = features({"--job=" + job.string()});
  const auto cyclicMd = features({"--job=" + job.string(), "--method=md"});
  assert(methodOf(cyclicMd.entries) == 0); sameFeatures(cyclic, cyclicMd);

  // The affinity refold must keep its stock 'other' conditioning, even after an MD first pass.
  write(job, R"({"name":"binder","modelSeeds":[42],"sequences":[{"protein":{"id":"A","sequence":"AG"}},{"ligand":{"id":"B","smiles":"CCO"}}]})");
  const auto first = features({"--job=" + job.string(), "--method=md", "--affinity=B"});
  assert(methodOf(first.entries) == 0);
  const fs::path coords = dir / "coords.bin";
  for (const auto& e : first.entries.list) if (e.name == "batch.refPos") {
    std::ofstream out(coords, std::ios::binary);
    out.write((const char*)e.data(), e.size() * 4); assert(out.good());
  }
  const Flags second = {"--job=" + job.string(), "--affinity-binder=B", "--affinity-coords=" + coords.string()};
  auto selected = second; selected.push_back("--method=md");
  const auto affinity = features(selected), affinityDefault = features(second);
  assert(methodOf(affinity.entries) == 4); sameFeatures(affinity, affinityDefault);

  // OFold has its own exporter and no familyFor row. Ordinary cold jobs and server starts must still work.
  expected = {std::nullopt}; seen = 0;
  assert(cli({"--model=ofold", "--weights=" + dir.string(), "--sequence=ACDE", "--out=" + (dir / "ofold.pdb").string()}) == 0);
  assert(seen == 1);
  serverStartOnly = true;
  assert(cli({"--model=ofold", "--weights=" + dir.string(), "--serve=" + (dir / "ofold-server").string()}) == 0);
  serverStartOnly = false;
  bool ofoldRefused = false;
  try { lf::exportOfold(lf::Args({"--no-weights", "--sequence=ACDE", "--method=md"})); }
  catch (const std::runtime_error& error) { ofoldRefused = std::string(error.what()).find("--method") != std::string::npos; }
  assert(ofoldRefused);

  // Cold CLI: the input setting is consumed before invoking the backend.
  expected = {0, 1, std::nullopt}; seen = 0;
  for (const Flags method : {Flags{"--method=md"}, Flags{"--method=x-ray diffraction"}, Flags{}}) {
    Flags args = {"--model=boltz2", "--weights=" + dir.string(), "--sequence=ACDE", "--out=" + (dir / "fold.pdb").string()};
    args.insert(args.end(), method.begin(), method.end());
    assert(cli(args) == 0);
  }
  assert(seen == expected.size());
  const size_t callsBeforeRefusals = backendCalls;
  assert(cli({"--model=af3", "--weights=" + dir.string(), "--sequence=ACDE", "--method=md"}) != 0);
  assert(cli({"--model=boltz2", "--weights=" + dir.string(), "--sequence=ACDE", "--method=typo"}) != 0);
  assert(cli({"--weights=" + dir.string(), "--sequence=ACDE", "--method=md"}, "ef2") != 0);

  assert(backendCalls == callsBeforeRefusals);  // validation must precede any backend/weight-loading call

  // A producer failure must terminate the cold reader without consuming a feature record.
  expected = {0}; seen = 0;
  const size_t callsBeforeFailure = backendCalls;
  assert(cli({"--model=boltz2", "--weights=" + dir.string(),
              "--job=" + (dir / "missing.json").string(), "--method=md"}) != 0);
  assert(backendCalls == callsBeforeFailure + 1 && seen == 0);
  // The next successful job must not inherit the previous producer's completion/failure.
  assert(cli({"--model=boltz2", "--weights=" + dir.string(), "--sequence=ACDE", "--method=md"}) == 0);
  assert(seen == expected.size());

  // Each line overrides the command's method; an absent line value inherits it.
  const fs::path batch = dir / "batch.txt";
  write(batch, (dir / "a.pdb").string() + " --sequence=ACDE --method='x-ray diffraction'\n" +
               (dir / "b.pdb").string() + " --sequence=ACDE\n" +
               (dir / "c.pdb").string() + " --sequence=ACDE --method='solution nmr'\n");
  expected = {1, 0, 3}; seen = 0;
  assert(cli({"--model=boltz2", "--weights=" + dir.string(), "--batch=" + batch.string(), "--method=md"}) == 0);
  assert(seen == expected.size());

  // Real server-client transport, using a CPU consumer instead of neural inference.
  const fs::path server = dir / "server"; fs::create_directory(server);
  write(server / "model", "boltz2\n"); write(server / "port", "af3\n");
  write(server / "pid", std::to_string(getpid()) + "\n");
  std::atomic<bool> stop{false};
  expected = {0, 1, std::nullopt, 0}; seen = 0;
  std::thread consumer([&] {
    while (!stop) {
      for (const auto& e : fs::directory_iterator(server)) if (e.path().extension() == ".job") consume(e.path());
      usleep(1000);
    }
  });
  for (const Flags method : {Flags{"--method=md"}, Flags{"--method=x-ray diffraction"}, Flags{}, Flags{"--method=md"}}) {
    Flags args = {"--server=" + server.string(), "--sequence=ACDE", "--out=" + (dir / "served.pdb").string()};
    args.insert(args.end(), method.begin(), method.end());
    assert(cli(args) == 0);
  }
  stop = true; consumer.join(); assert(seen == expected.size());
  write(server / "model", "af3\n");
  assert(cli({"--server=" + server.string(), "--sequence=ACDE", "--method=md"}) != 0);
  write(server / "model", "ofold\n");
  assert(cli({"--server=" + server.string(), "--sequence=ACDE", "--method=md"}) != 0);
  std::puts("OFold cold/start paths and actual OFold exporter/client method refusals passed");
  std::puts("Boltz-2 method parsing, features, affinity, cyclic, batch and server gates passed");
}
