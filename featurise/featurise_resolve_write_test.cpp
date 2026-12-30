// Offline regression test for resolveMain write-error handling in featurise/featurise.cpp.
// Usage: featurise_resolve_write_test <path-to-featurise-binary>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/resource.h>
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

void writeFile(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(text.data(), (std::streamsize)text.size());
}

std::string readFileStr(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct ProcResult {
  int exitCode = -1;
  std::string out;
  std::string err;
};

ProcResult runResolve(const std::string& bin, const std::string& reqPath, const std::string& outDir,
                      rlim_t fsizeLimit = RLIM_INFINITY) {
  int outPipe[2], errPipe[2];
  ProcResult r;
  if (pipe(outPipe) != 0 || pipe(errPipe) != 0) return r;
  const pid_t pid = fork();
  if (pid == 0) {
    close(outPipe[0]);
    close(errPipe[0]);
    dup2(outPipe[1], 1);
    dup2(errPipe[1], 2);
    close(outPipe[1]);
    close(errPipe[1]);
    if (fsizeLimit != RLIM_INFINITY) {
      struct rlimit rl{fsizeLimit, fsizeLimit};
      setrlimit(RLIMIT_FSIZE, &rl);
    }
    std::vector<std::string> args = {"featurise", "resolve-templates", reqPath, outDir};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    execv(bin.c_str(), argv.data());
    _exit(127);
  }
  close(outPipe[1]);
  close(errPipe[1]);
  auto drain = [](int fd, std::string& dst) {
    char buf[512];
    for (;;) {
      const ssize_t n = read(fd, buf, sizeof(buf));
      if (n <= 0) break;
      dst.append(buf, (size_t)n);
    }
    close(fd);
  };
  drain(outPipe[0], r.out);
  drain(errPipe[0], r.err);
  int status = 0;
  waitpid(pid, &status, 0);
  if (WIFEXITED(status)) r.exitCode = WEXITSTATUS(status);
  else if (WIFSIGNALED(status)) r.exitCode = 128 + WTERMSIG(status);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string bin = argc > 1 ? argv[1] : "./featurise";
  const fs::path tmpDir = fs::temp_directory_path() / ("featurise_resolve_write_test_" + std::to_string(getpid()));
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  // Offline upload template payload (>100 bytes so both /dev/full and RLIMIT_FSIZE fail on write/close).
  const std::string pdbText =
      "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n"
      "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C\n"
      "END\n";
  const fs::path reqPath = tmpDir / "request.json";
  writeFile(reqPath,
            "{\"entities\":[{\"type\":\"protein\",\"copies\":1,\"template\":{"
            "\"kind\":\"upload\",\"filename\":\"t.pdb\",\"source\":\"A\",\"text\":\""
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\\n"
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C\\n"
            "END\\n\"}}]}\n");

  // 1. Negative control: symlink template-0.pdb -> /dev/full so fwrite/fclose fails with ENOSPC.
  if (fs::exists("/dev/full")) {
    const fs::path fullOut = tmpDir / "full_out";
    fs::create_directories(fullOut);
    fs::create_symlink("/dev/full", fullOut / "template-0.pdb");
    const auto res = runResolve(bin, reqPath.string(), fullOut.string());
    check(res.exitCode == 1, "resolve-templates exits 1 when writing to /dev/full");
    check(res.err.find("cannot write") != std::string::npos,
          "resolve-templates reports 'cannot write' on stderr for /dev/full");
  } else {
    const fs::path limOut = tmpDir / "lim_out";
    fs::create_directories(limOut);
    const auto res = runResolve(bin, reqPath.string(), limOut.string(), 16);
    check(res.exitCode != 0, "resolve-templates exits non-zero under RLIMIT_FSIZE=16");
    check(res.err.find("cannot write") != std::string::npos,
          "resolve-templates reports 'cannot write' on stderr under RLIMIT_FSIZE=16");
  }

  // 2. Positive control: normal writable output directory succeeds and writes exact template bytes.
  {
    const fs::path okOut = tmpDir / "ok_out";
    const auto res = runResolve(bin, reqPath.string(), okOut.string());
    check(res.exitCode == 0, "resolve-templates succeeds on writable output directory");
    check(res.out.find("template-0.pdb") != std::string::npos,
          "resolve-templates prints JSON referencing template-0.pdb");
    check(readFileStr(okOut / "template-0.pdb") == pdbText,
          "resolve-templates writes exact uploaded template bytes");
  }

  fs::remove_all(tmpDir, ec);
  if (gFails) {
    std::cerr << "featurise_resolve_write_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "featurise_resolve_write_test PASSED\n";
  return 0;
}
