// Standalone regression test for recycleDepths overflow/range checks and
// non-string/non-number recycleSchedule refusal in spec JSON.
// Compile & run:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer \
//       -DRFD4P_FEATURISE_NO_MAIN -I. -Ifeaturise -Irfd4p/featurise -Irfd4p/src \
//       rfd4p/featurise/recycle_depths_test.cpp -ldl -o /tmp/recycle_depths_test && /tmp/recycle_depths_test
#ifndef RFD4P_FEATURISE_NO_MAIN
#define RFD4P_FEATURISE_NO_MAIN
#endif
#include "rfd4p/featurise/featurise.cpp"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static void expectRefuse(const char* spec, const char* expectedMsg) {
  int fds[2];
  assert(pipe(fds) == 0);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    close(fds[1]);
    (void)rfd4p::featurise::recycleDepths(spec, 2);
    _exit(0);
  }
  close(fds[1]);
  std::string err;
  char buf[256];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) err.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0 || err.find(expectedMsg) == std::string::npos) {
    std::fprintf(stderr, "spec='%s': status=%d err='%s' expected='%s'\n", spec, status, err.c_str(), expectedMsg);
    assert(false);
  }
}

static void expectRunRefuse(const char* jsonBody, const char* expectedMsg) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("lf_rfd_rec_test_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const fs::path spec = dir / "spec.json";
  const fs::path cfg = dir / "config.json";
  { std::ofstream(spec) << jsonBody; }
  { std::ofstream(cfg) << "{\"config\":{\"nn\":{},\"autoencoder_config\":{\"nn_ae\":{\"decoder\":{}}}}}"; }
  { std::ofstream(dir / "model.idx") << ""; }
  { std::ofstream(dir / "model.bin", std::ios::binary) << ""; }
  int fds[2];
  assert(pipe(fds) == 0);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDERR_FILENO);
    close(fds[1]);
    std::string specArg = "--spec=" + spec.string();
    std::string wArg = "--weights=" + dir.string();
    std::string cArg = "--config=" + cfg.string();
    char arg0[] = "rfd4p-featurise";
    char arg4[] = "/tmp/unused_out";
    char* argv[] = {arg0, specArg.data(), wArg.data(), cArg.data(), arg4};
    _exit(rfd4p::featurise::run(5, argv));
  }
  close(fds[1]);
  std::string err;
  char buf[256];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) err.append(buf, (size_t)n);
  close(fds[0]);
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  fs::remove_all(dir, ec);
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0 || err.find(expectedMsg) == std::string::npos) {
    std::fprintf(stderr, "json='%s': status=%d err='%s' expected='%s'\n", jsonBody, status, err.c_str(), expectedMsg);
    assert(false);
  }
}

int main() {
  using rfd4p::featurise::recycleDepths;
  assert((recycleDepths("0", 2) == std::vector<int>{1, 1}));
  assert((recycleDepths("1", 3) == std::vector<int>{1, 1, 1}));
  assert((recycleDepths("4", 2) == std::vector<int>{4, 4}));
  assert((recycleDepths("1024", 2) == std::vector<int>{1024, 1024}));
  assert((recycleDepths("low", 2) == std::vector<int>{4, 1}));
  assert((recycleDepths("1025", 2) == std::vector<int>{1025, 1025}));
  assert((recycleDepths("2147483647", 1) == std::vector<int>{2147483647}));
  expectRefuse("2147483648", "integer in [0, 2147483647]");
  expectRefuse("99999999999999999", "integer in [0, 2147483647]");
  expectRefuse("99999999999999999999999999", "integer in [0, 2147483647]");
  expectRefuse("unknown_sched", "unknown recycle schedule");
  expectRunRefuse(R"({"contig":"10-10","recycleSchedule":true})", "recycleSchedule must be a string or integer");
  expectRunRefuse(R"({"contig":"10-10","recycle_schedule":[]})", "recycle_schedule must be a string or integer");
  expectRunRefuse(R"({"contig":"10-10","recycleSchedule":{}})", "recycleSchedule must be a string or integer");
  std::printf("recycle_depths_test: ok\n");
  return 0;
}
