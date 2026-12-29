// Regression and benchmark test for input_files.h, json.h, and checkpoint.h:
// 1. Refuse directory inputs in input_files.h::read / fileField without mutating the job.
// 2. Reject CIF fields/loops before the first data_ block while keeping leading comments valid.
// 3. Strip CR from CRLF .source files in checkpoint.h.
// 4. Re-escape lone UTF-16 surrogates when dumping JSON strings (keys and values) and verify 16-byte scan edges.
// c++ -std=c++17 -O2 -ffp-contract=off -Ifeaturise featurise/input_files_json_checkpoint_test.cpp -o /tmp/io_json_test
#include "checkpoint.h"
#include "input_files.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace in = lf::input;
namespace fs = std::filesystem;
using std::string;

void check(bool ok, const char* label) {
  if (!ok) throw std::runtime_error(label);
}

template <class F>
void refused(F f, const char* msg) {
  try { f(); } catch (const std::runtime_error&) { return; }
  throw std::runtime_error(msg);
}

// (the refusal by its sentence: a later guard throwing for another reason is not the one a case is for)
template <class F>
void refusedWith(F f, const char* reason, const char* msg) {
  try { f(); }
  catch (const std::runtime_error& e) {
    if (string(e.what()).rfind(reason, 0) == 0) return;
    throw std::runtime_error(string(msg) + " (refused, but as: " + e.what() + ")");
  }
  throw std::runtime_error(msg);
}

void testCheckpoint(const fs::path& root) {
  in::write(root / "a.bin.zst", "");
  in::write(root / "b.fp16.bin.zst", "");
  for (const char* eol : {"", " \n", "\r\n"}) {
    in::write(root / ".source", string("https://example.invalid/b.fp16.bin.zst") + eol);
    check(lf::checkpointName(root.string()) == "b", "wrong checkpoint stem");
  }
  in::write(root / ".source", "missing.bin.zst\r\n");
  refused([&] { lf::checkpointPath(root.string()); }, "ambiguous checkpoint accepted");
}

void testFileFields(const fs::path& root) {
  in::write(root / "empty.a3m", "");
  const auto expand = [&](lf::Json& j) {
    in::fileField(j, "unpairedMsa", "unpairedMsaPath", root / "job.json");
  };
  auto empty = in::json(R"({"unpairedMsaPath":"empty.a3m"})");
  expand(empty);
  check(in::dump(empty) == R"({"unpairedMsa":""})", "empty file changed");
  const std::pair<const char*, const char*> bad[] = {
      {".", "Cannot read "}, {"", "unpairedMsaPath must be a non-empty valid path"}, {"missing.a3m", "Cannot read "}};
  for (const auto& [path, reason] : bad) {
    auto j = in::object();
    in::field(j, "unpairedMsaPath") = in::value(path);
    const string original = in::dump(j);
    refusedWith([&] { expand(j); }, reason, "bad path silently replaced with inline text");
    check(in::dump(j) == original, "request mutated on failed read");
  }
}

void testCifBlockStart() {
  const string valid = "data_m\n_meta.a inside\n";
  check(in::cif("# header\n" + valid).at("meta").at("a").at(0) == "inside", "comment before block");
  for (const char* prefix : {"_meta.val before\n", "loop_\n_entry.id\nx\ny\n", "data_first\n"})
    refused([&] { in::cif(prefix + valid); }, "CIF content outside the sole block accepted");
}

void testSurrogates() {
  for (const char* escaped : {R"("\ud800")", R"("\udfff")", R"({"\ud83d":"\udc00"})", R"("\ud800A")"})
    check(in::dump(in::json(escaped)) == escaped, "unpaired surrogate emitted as non-UTF-8");
  check(in::dump(in::json(R"("\ud800\u0041")")) == R"("\ud800A")", "lost next escape");
  for (int n = 0; n <= 32; ++n) {
    const string s = '"' + string(n, 'a') + "\\udc00" + string(32, 'b') + '"';
    check(in::dump(in::json(s)) == s, "surrogate across a scan boundary");
  }
}

void testScanEdges() {
  // Valid UTF-8 sequences U+D55C (ED 95 9C), U+D7FF (ED 9F BF), U+1F600 (F0 9F 98 80).
  const string utf8 = "\xed\x95\x9c\xed\x9f\xbf\xf0\x9f\x98\x80";
  for (int n = 0; n <= 65; ++n) {
    const string pre(n, 'x'), post(65 - n, 'y');
    const string plain = pre + utf8 + post;
    const string raw = pre + R"(\n\t\"\\\ud83d\ude00)" + post;
    for (int pad = 0; pad < 16; ++pad) {
      const string q = string(pad, ' ') + '"';
      check(lf::parseJson(q + pre + '"').s == pre, "closing quote");
      check(lf::parseJson(q + raw + '"').s == pre + "\n\t\"\\\xf0\x9f\x98\x80" + post, "escaped string");
      check(in::dump(in::json(q + plain + '"')) == '"' + plain + '"', "UTF-8 changed");
    }
    const string punct = pre + "\"" + "\\" + post;
    check(in::dump(in::value(punct)) == '"' + pre + R"(\"\\)" + post + '"', "quote or backslash");
    for (unsigned c = 0; c < 32; ++c) {
      const string bad = pre + (char)c + post;
      refused([&] { lf::parseJson('"' + bad + '"'); }, "raw control accepted");
      char esc[7];
      std::snprintf(esc, sizeof esc, "\\u%04x", c);
      check(in::dump(in::value(bad)) == '"' + pre + esc + post + '"', "control escape changed");
    }
    for (const char* tail : {"", "\\", "\\u0", "\\x\""}) {
      refused([&] { lf::parseJson('"' + pre + tail); }, "invalid string accepted");
    }
  }
}

template <class F, class Verify>
void measure(const string& label, int reps, F run, Verify verify) {
  using Clock = std::chrono::steady_clock;
  double us = 0;
  for (int i = 0; i <= reps; ++i) {
    const auto t0 = Clock::now();
    const auto got = run();
    const auto t1 = Clock::now();
    verify(got);
    if (i) us += std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  if (reps) std::printf("%s %.4f us\n", label.c_str(), us / reps);
}

void testJsonWorkload(bool crlf, int reps) {
  const string suffix = crlf ? "-crlf" : "-lf";
  string text = ">101\n";
  for (int row = 0; row < 1024; ++row) {
    if (row) text += ">hit_" + std::to_string(row) + "\n";
    for (int j = 0; j < 384; ++j)
      text += "ACDEFGHIKLMNPQRSTVWY-"[(row + j + j * row % 13) % (row ? 21 : 20)];
    if (crlf) text += '\r';
    text += '\n';
  }
  string encoded = R"({"unpairedMsa":")";
  for (char c : text) {
    if (c == '\n') encoded += "\\u000a";
    else if (c == '\r') encoded += "\\u000d";
    else encoded += c;
  }
  encoded += R"("})";
  auto body = in::object();
  in::field(body, "unpairedMsa") = in::value(text);
  measure("dump" + suffix, reps, [&] { return in::dump(body); },
          [&](const auto& x) { check(x == encoded, "dump bytes"); });
  measure("parse" + suffix, reps, [&] { return lf::parseJson(encoded); }, [&](const auto& j) {
    const auto* v = j.get("unpairedMsa");
    check(j.o.size() == 1 && v && v->isString() && v->s == text, "parsed bytes");
  });
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && string(argv[1]) == "--bench") {
    testJsonWorkload(false, 12);
    testJsonWorkload(true, 12);
    return 0;
  }
  if (argc != 1) return 2;
  const fs::path root = fs::temp_directory_path() /
      ("lf_io_json_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(root);
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
  } guard{root};

  int failures = 0;
  auto test = [&](const char* name, auto f) {
    try { f(); std::cout << "PASS " << name << '\n'; }
    catch (const std::exception& e) { ++failures; std::cerr << "FAIL " << name << ": " << e.what() << '\n'; }
  };
  test("checkpoint", [&] { testCheckpoint(root); });
  test("file fields", [&] { testFileFields(root); });
  test("CIF block start", testCifBlockStart);
  test("surrogate escapes", testSurrogates);
  test("scan edges", testScanEdges);
  test("json workloads", [] { testJsonWorkload(false, 0); testJsonWorkload(true, 0); });
  if (failures) return 1;
  std::cout << "input_files_json_checkpoint_test: ok\n";
  return 0;
}
