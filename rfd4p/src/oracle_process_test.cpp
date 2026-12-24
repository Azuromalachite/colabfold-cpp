// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Irfd4p/src rfd4p/src/oracle_process_test.cpp -o /tmp/oracle_process_test && /tmp/oracle_process_test
#include "oracle.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

int main() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "lf_oracle_proc_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const fs::path marker = dir / "injected";
  const fs::path logPath = dir / "out.log";

  // Argument contains single quotes + shell command substitution; execvp must pass it literally.
  const std::string hostile = "a'; touch " + marker.string() + "; echo '$(uname)'";
  int rc = rfd4p::oracle::runProcess({"/bin/echo", hostile}, logPath.string());
  assert(rc == 0);
  assert(!fs::exists(marker));

  std::ifstream in(logPath);
  std::string line;
  std::getline(in, line);
  assert(line == hostile);

  fs::remove_all(dir, ec);
  std::printf("oracle_process_test: ok\n");
  return 0;
}
