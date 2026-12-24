#include "entries.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>

int main() {
  namespace fs = std::filesystem;
  fs::path base = fs::temp_directory_path() / "lf_entries_mkdir_test";
  std::error_code ec;
  fs::remove_all(base, ec);

  // Single quote in the output path previously broke `system("mkdir -p '" + dir + "'")`
  // and allowed shell metacharacter injection.
  fs::path quoted = base / "dir'with_quote";
  lf::Entries e;
  e.m("meta/tokens", 3);
  e.t("x", std::vector<float>{1.f, 2.f, 3.f});
  e.write(quoted.string());

  assert(fs::exists(quoted / "model.idx"));
  assert(fs::exists(quoted / "model.bin"));

  fs::remove_all(base, ec);
  std::printf("entries_mkdir_test: ok\n");
  return 0;
}
