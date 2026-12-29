// Standalone ASan/UBSan test for Entries::zeroFloat/zeroInt and OFold move/zero-template streaming.
// Build and run from repository root:
//   g++ -std=c++17 -O1 -g -ffp-contract=off -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread -I. -Ifeaturise -Irfd4p/featurise featurise/ofold_zero_templates_test.cpp -ldl -o /tmp/ofold_zero_templates_test && /tmp/ofold_zero_templates_test
#include "ofold_features.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::string slurp(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  assert(f.good());
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void testEntriesZeroWords() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("ofold-zero-entries-" + std::to_string((long)getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);

  lf::Entries e;
  e.m("k", 7);
  e.zeroFloat("zf0", 0);
  e.zeroFloat("zf1", 1);
  e.zeroInt("ziChunk", 65536);
  e.zeroFloat("zfMulti", 140000);
  e.i("tail", std::vector<int>{123, -456});

  assert(e.list[1].isZero() && e.list[1].size() == 0 && e.list[1].bytes() == 0);
  assert(e.list[1].data() == nullptr && e.list[1].asFloat() == nullptr);
  assert(e.list[2].isZero() && e.list[2].size() == 1 && e.list[2].bytes() == 4);
  assert(e.list[3].isZero() && e.list[3].isInt() && e.list[3].size() == 65536);
  assert(e.list[3].asInt() == nullptr);
  assert(e.list[4].isZero() && e.list[4].isFloat() && e.list[4].size() == 140000);
  assert(!e.list[5].isZero() && e.list[5].data() != nullptr);

  // Copy and move preserve ZeroWords state and length.
  lf::Entries::E copied = e.list[4];
  assert(copied.isZero() && copied.size() == 140000);
  lf::Entries::E moved = std::move(copied);
  assert(moved.isZero() && moved.size() == 140000);

  const size_t totalWords = 1 + 65536 + 140000 + 2;
  assert(e.words() == totalWords);
  e.write(dir.string());

  const std::string bin = slurp(dir / "model.bin");
  assert(bin.size() == totalWords * 4);
  const size_t zeroBytes = (totalWords - 2) * 4;
  for (size_t i = 0; i < zeroBytes; ++i) assert(bin[i] == 0);
  int tail[2] = {};
  std::memcpy(tail, bin.data() + zeroBytes, 8);
  assert(tail[0] == 123 && tail[1] == -456);

  const std::string idx = slurp(dir / "model.idx");
  assert(idx ==
         "m k 7\n"
         "t zf0 0 0\n"
         "t zf1 0 1\n"
         "i ziChunk 1 65536\n"
         "t zfMulti 65537 140000\n"
         "i tail 205537 2\n");
  fs::remove_all(dir);
}

std::string quoteJson(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o + "\"";
}

void testOfoldStreamParity() {
  namespace fs = std::filesystem;
  const fs::path base = fs::temp_directory_path() / ("ofold-zero-parity-" + std::to_string((long)getpid()));
  fs::remove_all(base);
  const fs::path dMem = base / "mem";
  const fs::path dStream = base / "stream";
  const fs::path dInto = base / "into";
  fs::create_directories(dMem);
  fs::create_directories(dStream);

  // Use bundled GLY/GOL CCD entries in userCCD so the test runs fully offline with a clean $HOME.
  fs::path fixtures = fs::path(__FILE__).parent_path() / "fixtures/ccd";
  if (!fs::is_directory(fixtures)) fixtures = fs::is_directory("fixtures/ccd") ? "fixtures/ccd" : "featurise/fixtures/ccd";
  const std::string ccd = slurp(fixtures / "GLY.cif") + slurp(fixtures / "GOL.cif");
  assert(!ccd.empty());
  const fs::path jobPath = base / "job.json";
  {
    std::ofstream jf(jobPath);
    jf << R"({"name":"z","dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[)"
       << R"({"protein":{"id":"A","sequence":"GGG"}},{"ligand":{"id":"L","ccdCodes":["GOL"]}}],"userCCD":)"
       << quoteJson(ccd) << "}";
  }

  const std::vector<std::string> argv = {
      dInto.string(), "--no-weights", "--family=ofold", "--job=" + jobPath.string()};
  const lf::OfoldExport mem = lf::exportOfold(lf::Args(argv), /*streamZeroTemplates=*/false);
  const lf::OfoldExport stream = lf::exportOfold(lf::Args(argv), /*streamZeroTemplates=*/true);

  int memZeroCount = 0, streamZeroCount = 0;
  for (const auto& item : mem.entries.list) {
    if (item.isZero()) ++memZeroCount;
    if (item.name.rfind("ofold.template.", 0) == 0 && item.name != "ofold.template.residue_type_ids") {
      assert(!item.isZero() && item.data() != nullptr);
    }
  }
  for (const auto& item : stream.entries.list) {
    if (item.isZero()) ++streamZeroCount;
    if (item.name.rfind("ofold.template.", 0) == 0 && item.name != "ofold.template.residue_type_ids") {
      assert(item.isZero() && item.data() == nullptr);
    }
  }
  assert(memZeroCount == 0 && streamZeroCount == 4);

  mem.entries.write(dMem.string());
  stream.entries.write(dStream.string());
  assert(slurp(dMem / "model.bin") == slurp(dStream / "model.bin"));
  assert(slurp(dMem / "model.idx") == slurp(dStream / "model.idx"));
  assert(mem.pdb == stream.pdb);
  assert(mem.confidence == stream.confidence);
  assert(mem.chainIds == stream.chainIds);

  lf::featuriseOfoldInto(lf::Args(argv), dInto.string());
  assert(slurp(dMem / "model.bin") == slurp(dInto / "model.bin"));
  assert(slurp(dMem / "model.idx") == slurp(dInto / "model.idx"));
  assert(slurp(dInto / "pdb.template") == mem.pdb);
  assert(slurp(dInto / "confidence.template.json") == mem.confidence);

  fs::remove_all(base);
}

}  // namespace

int main() {
  testEntriesZeroWords();
  testOfoldStreamParity();
  puts("ofold_zero_templates_test: ok");
  return 0;
}
