// CPU regression for scalar mmCIF lookup. Define CCD_BENCH to time the job reader
// with its normal allocator and pass additional CCD fixtures on the command line.
#include "ccd.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef CCD_BENCH
#include "job.h"
#include <filesystem>
#else
// Measure the allocation delta for identical prefixes, independent of the
// std::string capacity and vector growth policy.
static std::size_t allocatedBytes = 0;
void* operator new(std::size_t n) {
  allocatedBytes += n;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {
const std::string key = "_chem_comp.id";

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void checkValues() {
  auto expect = [](const std::string& text, const std::string& want) {
    if (lf::cifValue(text, key) != want) throw std::runtime_error("wrong scalar value for " + text);
  };
  expect("", "");
  expect("_chem_comp.id", "");
  expect("_chem_comp.id\r\n# comment\r\n \t\r\n 'A B' # tail\r", "A B");
  expect(" # ignored\n_chem_comp.id2 wrong\n_chem_comp.id C1'\n_chem_comp.id later", "C1'");
  expect("_chem_comp.id 'C1'' # prime", "C1'");
  expect("_chem_comp.id \"# in quotes\" more", "# in quotes");
  expect("_chem_comp.id # comment\n_other.tag v\n_chem_comp.id found", "found");
  expect("_chem_comp.id\nLoOp_ # header\n_chem_comp.id\n_other.x\nX Y\n", "");
  expect("loop_\n_chem_comp.id\n# comment\n;decoy\n;\n_chem_comp.id real", "real");
  expect("loop_\n_x.a\n_chem_comp.id inline", "inline");
  expect("_chem_comp.id\nDaTa_B\n_chem_comp.id\nloop_suffix", "loop_suffix");
  expect("_other.note\n;decoy\n_chem_comp.id wrong\n;\n_chem_comp.id right", "right");
  expect("_chem_comp.id\r\n# skip\r\n; first\r\n\r\n second \r\n;\r\n", "first\n\n second");
  expect("_chem_comp.id\n;\n;\n_chem_comp.id later", "");
  expect("_chem_comp.id \v\fX\t# tail", "X");
  expect("_chem_comp.id 'unclosed value", "unclosed");
  expect("_chem_comp.id\n_chem_comp.id again", "again");
  expect("_chem_comp.id \"\"\n_chem_comp.id later", "");
  expect("_chem_comp.id first\n_other.text\n;unterminated", "first");
  expect("_chem_comp.id\n ;indented\n", ";indented");
  expect("_chem_comp.id " + std::string("a\0b", 3), std::string("a\0b", 3));
  expect("_other.note\n;unclosed\n_chem_comp.id hidden", "");
  bool threw = false;
  try {
    (void)lf::cifValue("_chem_comp.id\n;unclosed\n", key);
  } catch (const std::runtime_error& e) {
    threw = e.what() == key + " has an unterminated mmCIF semicolon text block";
  }
  check(threw, "wrong unterminated block diagnostic");
  for (const auto& entry : lf::standardComponentTexts()) {
    expect(entry.second, entry.first);
    check(lf::cifValue(entry.second, "_absent.tag").empty(), "unexpected tag");
  }
}

#ifndef CCD_BENCH
// --dump writes length-prefixed values and errors for a byte comparison of two builds.
void dumpCases() {
  const std::vector<std::string> lines = {
    "", " ", "# skip", "loop_", " LoOp_ # comment", "data_1", "Data_B", ";", ";first",
    " ;indented", "_other.tag", "_other.tag v", key, key + " # comment", key + " v",
    "  " + key + " 'v v'", "_chem_comp.id2 x", "OK", "'X X'", "\"Q\"", "C1'", "' #",
    "loop_suffix", "##", std::string("a\0b", 3), "\t\r\v\f "
  };
  auto emit = [](const std::string& text, const std::string& tag) {
    std::string result;
    try { result = "v" + lf::cifValue(text, tag); }
    catch (const std::runtime_error& e) { result = "e" + std::string(e.what()); }
    std::cout << result.size() << ':' << result;
  };
  for (const auto& a : lines) for (const auto& b : lines)
    for (const auto& c : lines) for (const auto& d : lines)
      emit(a + "\n" + b + "\r\n" + c + "\n" + d, key);

  std::mt19937 gen(7791);
  for (int i = 0; i < 100000; ++i) {
    std::string text;
    const int n = gen() % 18;
    for (int j = 0; j < n; ++j) {
      text += lines[gen() % lines.size()];
      const int bytes = gen() % 3 == 0 ? gen() % 10 : 0;
      for (int k = 0; k < bytes; ++k) text += char(gen() % 256);
      if (j + 1 < n || gen() % 2) text += gen() % 2 ? "\n" : "\r\n";
    }
    emit(text, i % 3 == 0 ? "_other.tag" : key);
  }
}

std::size_t lookupBytes(const std::string& text) {
  const auto before = allocatedBytes;
  const auto value = lf::cifValue(text, key);
  const auto bytes = allocatedBytes - before;
  check(value == "TST", "wrong ID before atom rows");
  return bytes;
}

void checkAllocations() {
  const std::string prefix = "data_TST\n_chem_comp.id TST\n";
  std::string full = prefix + "loop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n";
  for (int i = 0; i < 4096; ++i) full += "C" + std::to_string(i) + " C\n";
  const auto shortBytes = lookupBytes(prefix), fullBytes = lookupBytes(full);
  std::cout << "lookup bytes " << shortBytes << " " << fullBytes << '\n';
  check(shortBytes == fullBytes, "allocation grew with unread atom rows");
}
#else
void benchmark(int argc, char** argv) {
  std::string text;
  std::vector<std::string> want;
  for (const auto& entry : lf::standardComponentTexts()) {
    text += entry.second + "\n";
    want.push_back(entry.first);
  }
  for (int i = 1; i < argc; ++i) {
    text += lf::readFile(argv[i]) + "\n";
    want.push_back(std::filesystem::path(argv[i]).stem().string());
  }
  for (int i = 0; i < 20; ++i) check(lf::userCcdCodes(text) == want, "warmup mismatch");
  using Clock = std::chrono::steady_clock;
  std::uint64_t hash = 14695981039346656037ULL;
  const auto start = Clock::now();
  for (int i = 0; i < 4000; ++i) {
    const auto codes = lf::userCcdCodes(text);
    check(codes == want, "userCCD code mismatch");
    for (const auto& code : codes) {
      for (unsigned char c : code) hash = (hash ^ c) * 1099511628211ULL;
      hash = (hash ^ 0xff) * 1099511628211ULL;
    }
  }
  const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
  std::cout << elapsed.count() << " ns " << want.size() << " codes " << text.size()
            << " bytes " << std::hex << hash << '\n';
}
#endif
}  // namespace

int main(int argc, char** argv) try {
  checkValues();
#ifdef CCD_BENCH
  benchmark(argc, argv);
#else
  if (argc == 2 && std::string(argv[1]) == "--dump") {
    dumpCases();
    return std::cout ? 0 : 1;
  }
  check(argc == 1, "expected no arguments or --dump");
  checkAllocations();
  std::cout << "cifValue OK\n";
#endif
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
