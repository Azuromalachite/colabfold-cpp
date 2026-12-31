// Link with standalone.o and run once with "enabled", once with "disabled". No GPU or weights.
#include "standalone_api.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

static int calls = 0;
static int fold(int argc, char** argv) {
  ++calls;
  assert(argc > 2 && std::string(argv[1]) != "-");
  const std::filesystem::path dir = argv[1];
  for (;;) {
    const bool done = lf::standalone::inputMade();
    if (std::filesystem::exists(dir / "model.idx")) break;
    if (done || std::filesystem::exists(dir / "model.failed")) return 1;
    usleep(1000);
  }
  int caps = 0;
  for (int i = 2; i < argc; ++i) caps += std::string(argv[i]) == "--max-parallel-samples=5";
  assert(caps == 1);
  return 0;
}

static int cli(const char* port, std::vector<std::string> flags) {
  flags.insert(flags.begin(), "cf-" + std::string(port));
  std::vector<char*> argv;
  for (auto& flag : flags) argv.push_back(flag.data());
  argv.push_back(nullptr);
  return lf::standalone::main(port, (int)flags.size(), argv.data(), fold);
}

static std::string help(const char* port) {
  std::fflush(stdout);
  std::string path = (std::filesystem::temp_directory_path() / "sample_cap_help_XXXXXX").string();
  const int fd = mkstemp(path.data()); assert(fd >= 0);
  unlink(path.c_str());
  FILE* output = fdopen(fd, "w+"); assert(output);
  const int saved = dup(fileno(stdout));
  assert(dup2(fileno(output), fileno(stdout)) >= 0);
  assert(cli(port, {"--help"}) == 0);
  assert(std::fflush(stdout) == 0);
  dup2(saved, fileno(stdout)); close(saved);
  std::rewind(output);
  std::string text;
  for (int c; (c = std::fgetc(output)) != EOF;) text.push_back((char)c);
  std::fclose(output);
  return text;
}

int main(int argc, char** argv) {
  alarm(30);
  assert(argc == 2);
  const bool enabled = std::string(argv[1]) == "enabled";
  lf::standalone::AF3_SAMPLE_CAP = enabled;
  const auto af3Help = help("af3");
  assert((af3Help.find("--max-parallel-samples") != std::string::npos) == enabled);
  assert(af3Help.find("{sample-cap}") == std::string::npos);
  assert(help("ef2").find("--max-parallel-samples") == std::string::npos);
  const auto dir = std::filesystem::temp_directory_path() / ("sample_cap_" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  const std::vector<std::string> flags = {"--weights=" + dir.string(), "--sequence=ACDE", "--max-parallel-samples=5"};
  assert((cli("af3", flags) == 0) == enabled);
  assert(calls == (enabled ? 1 : 0));
  if (enabled) {
    const std::vector<std::string> failed = {"--weights=" + dir.string(),
        "--job=" + (dir / "missing.json").string(), "--max-parallel-samples=5"};
    assert(cli("af3", failed) != 0);
    assert(calls == 2);
    assert(cli("af3", flags) == 0);  // completion state resets for a healthy subsequent producer
    assert(calls == 3);
  }
  assert(cli("ef2", flags) != 0);
  std::filesystem::remove_all(dir);
  std::puts("Sample-cap backend capability and cold forwarding passed");
}
