// CPU-only offline regression test for featurise/standalone.cpp:
//   1. --batch with closed stdout (fd 1) must fail cleanly (rc=1, error on stderr) instead of SIGSEGV on fdopen(dup(1)).
//   2. weightsFor() multi-GPU fetch lock must be released and closed via RAII if fetch::model() throws.
//
// Compile & run:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread
//       -I featurise featurise/standalone_fd_lock_test.cpp featurise/standalone.cpp -ldl -o /tmp/standalone_fd_lock_test
#include "rank.h"
#include "standalone_api.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

int spyFold(int, char**) { return 0; }

void writeTextFile(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(text.data(), (std::streamsize)text.size());
}

void testBatchClosedStdout(const fs::path& tmpDir) {
  const fs::path weightsDir = tmpDir / "weights";
  const fs::path outPdb = tmpDir / "out.pdb";
  const fs::path batchFile = tmpDir / "batch.txt";
  fs::create_directories(weightsDir);
  writeTextFile(batchFile, outPdb.string() + " --sequence=AAAA\n");

  int pipefd[2];
  if (pipe(pipefd) != 0) {
    check(false, "pipe() failed");
    return;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    check(false, "fork() failed");
    return;
  }
  if (pid == 0) {
    alarm(15);
    close(pipefd[0]);
    dup2(pipefd[1], 2);
    close(pipefd[1]);
    // Close stdout (fd 1) before entering --batch so dup(1) fails with EBADF.
    close(1);
    std::vector<std::string> args = {
        "cf-af3",
        "--weights=" + weightsDir.string(),
        "--batch=" + batchFile.string(),
    };
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    const int rc = lf::standalone::main("af3", (int)args.size(), argv.data(), spyFold);
    _exit(rc);
  }
  close(pipefd[1]);
  std::string errOut;
  char buf[512];
  for (;;) {
    const ssize_t n = read(pipefd[0], buf, sizeof(buf));
    if (n <= 0) break;
    errOut.append(buf, (size_t)n);
  }
  close(pipefd[0]);

  int status = 0;
  waitpid(pid, &status, 0);
  const bool exitedCleanly = WIFEXITED(status) && WEXITSTATUS(status) == 1;
  check(exitedCleanly, "--batch with closed fd 1 exits cleanly with rc=1 (no SIGSEGV/signal)");
  check(errOut.find("cannot duplicate stdout") != std::string::npos ||
            errOut.find("cannot open batch console stream") != std::string::npos,
        "--batch with closed fd 1 reports console dup/fdopen failure on stderr");
}

void testWeightsLockReleasedOnThrow(const fs::path& tmpDir) {
  const fs::path homeDir = tmpDir / "home";
  const fs::path outPdb = tmpDir / "out2.pdb";
  fs::create_directories(homeDir);
  const fs::path lockPath = homeDir / ".localfold-fetch.lock";

  // Trigger weightsFor() under multi-GPU rank 0 with a model that throws offline
  // (alphafold3 requires terms acceptance before any download).
  const int prevRank = lf::standalone::multiGpu().rank;
  lf::standalone::multiGpu().rank = 0;
  int savedErr = dup(2);
  int devNull = open("/dev/null", O_WRONLY);
  if (devNull >= 0) {
    dup2(devNull, 2);
    close(devNull);
  }
  std::vector<std::string> args = {
      "cf-af3",
      "--model=af3",
      "--weights-dir=" + homeDir.string(),
      "--sequence=AAAA",
      "--out=" + outPdb.string(),
  };
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  const int rc = lf::standalone::main("af3", (int)args.size(), argv.data(), spyFold);
  if (savedErr >= 0) {
    dup2(savedErr, 2);
    close(savedErr);
  }
  lf::standalone::multiGpu().rank = prevRank;

  check(rc != 0, "weightsFor throws when alphafold3 terms are not accepted");
  check(fs::exists(lockPath), "multi-GPU weightsFor created .localfold-fetch.lock");

  // Fork a child to probe whether the parent still holds LOCK_EX on lockPath.
  // (flock locks are per-open-file-description, so a separate open() in a child detects a leaked lock.)
  const pid_t pid = fork();
  if (pid < 0) {
    check(false, "fork() failed for lock probe");
    return;
  }
  if (pid == 0) {
    const int fd = open(lockPath.c_str(), O_RDWR);
    if (fd < 0) _exit(2);
    const int got = flock(fd, LOCK_EX | LOCK_NB);
    if (got == 0) {
      flock(fd, LOCK_UN);
      close(fd);
      _exit(0);
    }
    close(fd);
    _exit(1);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
        "fetch lock is unlocked and closed on exception (child acquires LOCK_EX|LOCK_NB)");
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--case=", 7) == 0) only = argv[i] + 7;
  }
  const fs::path tmpDir = fs::temp_directory_path() / ("standalone_fd_lock_test_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  if (only.empty() || only == "batch-closed-fd1") testBatchClosedStdout(tmpDir);
  if (only.empty() || only == "weights-lock-raii") testWeightsLockReleasedOnThrow(tmpDir);

  fs::remove_all(tmpDir, ec);
  if (gFails) {
    std::cerr << "standalone_fd_lock_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "standalone_fd_lock_test PASSED\n";
  return 0;
}
