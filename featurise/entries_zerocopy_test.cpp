// Standalone regression & parity test for zero-copy Entries/af3_extras moves
// and std::filesystem helpers in standalone.{h,cpp}.
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "af3_extras.h"
#include "entries.h"

static std::string readAll(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int main() {
  namespace fs = std::filesystem;
  const fs::path base = fs::temp_directory_path() / "cf_entries_zerocopy_test";
  std::error_code ec;
  fs::remove_all(base, ec);
  fs::create_directories(base, ec);
  assert(!ec);

  // 1. Entries::t(vector<double>) and addGather(Gather&&) produce byte-identical output to const& path
  {
    lf::Entries eCopy, eMove;
    std::vector<double> dvals = {1.5, -2.25, 0.0, 42.0};
    lf::Gather g1{{0, 3, 7, 1}, {1.0f, 0.0f, 1.0f, 1.0f}, 4};
    lf::Gather g2 = g1;

    eCopy.t("d", dvals);
    lf::addGather(eCopy, "g", static_cast<const lf::Gather&>(g1));

    eMove.t("d", dvals);
    lf::addGather(eMove, "g", std::move(g2));

    const fs::path d1 = base / "copy", d2 = base / "move";
    eCopy.write(d1.string());
    eMove.write(d2.string());
    assert(readAll(d1 / "model.idx") == readAll(d2 / "model.idx"));
    assert(readAll(d1 / "model.bin") == readAll(d2 / "model.bin"));
    assert(g2.indices.empty() && g2.mask.empty());
  }

  // 2. addChiralCentres preserves chiral.count after moving angles & centers
  {
    lf::Batch b{};
    b.refPos = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
    };
    b.chiralKeys = {0, 1, 2, 3, 0, 1, 3, 2};

    lf::Entries e;
    lf::addChiralCentres(e, b);
    bool sawCount = false, sawAngles = false, sawCenters = false;
    for (const auto& item : e.list) {
      if (item.name == "chiral.count") { assert(item.value == "2"); sawCount = true; }
      if (item.name == "chiral.angles") { assert(item.size() == 2); sawAngles = true; }
      if (item.name == "chiral.centers") { assert(item.size() == 8); sawCenters = true; }
    }
    assert(sawCount && sawAngles && sawCenters);
  }

  // 3. std::filesystem copy_file overwrite & remove_all semantics (mirrors standalone.{h,cpp})
  {
    const fs::path work = base / "fs_dir" / "sub";
    fs::create_directories(work, ec);
    assert(!ec);
    const fs::path src = work / "search.a3m";
    const fs::path dst = base / "out.a3m";
    { std::ofstream f(src, std::ios::binary); f << ">q\nACDE\n"; }
    { std::ofstream f(dst, std::ios::binary); f << "old\n"; }
    assert(fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec) && !ec);
    assert(readAll(dst) == ">q\nACDE\n");
    fs::remove_all(base / "fs_dir", ec);
    assert(!ec && !fs::exists(base / "fs_dir", ec));
  }

  fs::remove_all(base, ec);
  std::puts("entries_zerocopy_test: PASS");
  return 0;
}
