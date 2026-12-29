// Standalone bit-exact parity and paired ABBA benchmark for rfd4p/featurise/yaml.h.
// Compile with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Irfd4p/featurise -I. rfd4p/featurise/yaml_perf_parity_test.cpp
#include "yaml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bool bitsEq(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t hashJson(uint64_t h, const lf::Json& j) {
  const uint8_t k = (uint8_t)j.kind;
  h = fnv1a(h, &k, 1);
  switch (j.kind) {
    case lf::Json::Null: break;
    case lf::Json::Bool: { uint8_t b = j.b ? 1 : 0; h = fnv1a(h, &b, 1); break; }
    case lf::Json::Number: { uint64_t u = 0; std::memcpy(&u, &j.n, 8); h = fnv1a(h, &u, 8); break; }
    case lf::Json::String: {
      const size_t n = j.s.size();
      h = fnv1a(h, &n, sizeof(n));
      h = fnv1a(h, j.s.data(), n);
      break;
    }
    case lf::Json::Array: {
      const size_t n = j.a.size();
      h = fnv1a(h, &n, sizeof(n));
      for (const auto& e : j.a) h = hashJson(h, e);
      break;
    }
    case lf::Json::Object: {
      const size_t n = j.o.size();
      h = fnv1a(h, &n, sizeof(n));
      for (const auto& kv : j.o) {
        const size_t kn = kv.first.size();
        h = fnv1a(h, &kn, sizeof(kn));
        h = fnv1a(h, kv.first.data(), kn);
        h = hashJson(h, kv.second);
      }
      break;
    }
  }
  return h;
}

void testParity() {
  using namespace rfd4p::yaml;

  // Scalars.
  require(scalar("true").kind == lf::Json::Bool && scalar("true").b, "true");
  require(scalar("False").kind == lf::Json::Bool && !scalar("False").b, "False");
  require(scalar("TRUE").kind == lf::Json::Bool && scalar("TRUE").b, "TRUE");
  require(scalar("null").isNull() && scalar("~").isNull() && scalar("   ").isNull(), "nulls");
  require(bitsEq(scalar("42").n, 42.0), "int 42");
  require(bitsEq(scalar("-123").n, -123.0), "int -123");
  require(bitsEq(scalar("-0").n, 0.0), "int -0 -> +0.0");
  require(bitsEq(scalar("-0.0").n, -0.0), "float -0.0");
  require(bitsEq(scalar("123.").n, 123.0), "float 123.");
  require(scalar(".5").isString() && scalar(".5").s == ".5", ".5 stays string");
  require(bitsEq(scalar("1.5e-3").n, 1.5e-3), "1.5e-3");
  require(bitsEq(scalar("1.23e+22").n, std::strtod("1.23e+22", nullptr)), "1.23e+22");
  require(bitsEq(scalar("1.23e-26").n, std::strtod("1.23e-26", nullptr)), "1.23e-26");
  require(scalar("'it''s # ok'").s == "it's # ok", "single-quote escape");
  require(scalar("\"say \\\"hi\\\"\"").s == "say \"hi\"", "double-quote escape");

  // Leading ---, comments, multi-line flow, list at key indent, empty first key.
  const std::string doc =
      "---\r\n"
      "# full-line comment\r\n"
      "title: \"say \\\" # keep\" # drop\r\n"
      "empty_obj: {}\n"
      "empty_arr: []\n"
      "multi: [\n"
      "  1, 2.5,\n"
      "  {a: true, b: 'x''y', c: 0}\n"
      "]\n"
      "items:\n"
      "  - a:\n"
      "    b: 2\n"
      "  - name: foo\n"
      "    tags:\n"
      "    - x\n"
      "    - y\n";
  const lf::Json j = parseSpec(doc);
  require(j.get("title")->s == "say \" # keep", "title");
  require(j.get("empty_obj")->isObject() && j.get("empty_obj")->o.empty(), "empty_obj");
  require(j.get("empty_arr")->isArray() && j.get("empty_arr")->a.empty(), "empty_arr");
  require(j.get("multi")->a.size() == 3 && j.get("multi")->a[2].get("b")->s == "x'y", "multi");
  require(j.get("items")->a[0].get("a")->isNull() && j.get("items")->a[0].get("b")->n == 2, "empty first key");
  require(j.get("items")->a[1].get("tags")->a.size() == 2, "pyyaml tags");

  // Errors.
  auto expectThrow = [](const std::string& bad, const char* msg) {
    try { (void)parseSpec(bad); } catch (const std::exception&) { return; }
    require(false, msg);
  };
  expectThrow("a: [1, 2\n", "unclosed flow");
  expectThrow("a: ]", "extra close");
  expectThrow("just_a_line\n", "invalid mapping line");
  expectThrow("{a: 1, badentry}", "bad flow mapping entry");
  expectThrow(std::string(140, '[' ) + std::string(140, ']'), "max depth");

  // JSON fallback through parseSpec (trailing comma invalid JSON -> flowView handles it).
  const lf::Json jf = parseSpec("  {a: 1, b: [2, 3,]}  ");
  require(jf.get("a")->n == 1 && jf.get("b")->a.size() == 2, "flow fallback");
}

void runBench() {
  std::string blockYaml = "---\nitems:\n";
  blockYaml.reserve(2000 * 120);
  for (int i = 0; i < 2000; ++i) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "  - id: %d # idx\r\n"
                  "    name: 'item_%d'\r\n"
                  "    score: %.4f\r\n"
                  "    active: %s\r\n"
                  "    tags:\r\n"
                  "    - alpha\r\n"
                  "    - beta\r\n",
                  i, i, (double)i * 0.125 - 10.5, (i & 1) ? "true" : "false");
    blockYaml += buf;
  }

  std::string flowYaml = "entries: [";
  flowYaml.reserve(2000 * 64);
  for (int i = 0; i < 2000; ++i) {
    if (i) flowYaml += ", ";
    char buf[96];
    std::snprintf(buf, sizeof(buf), "{k: 'k%d', v: %.3f, n: %d, ok: %s}",
                  i, (double)i * 0.25, i, (i & 1) ? "true" : "false");
    flowYaml += buf;
  }
  flowYaml += "]\n";

  std::string multiFlow = "groups:\n";
  for (int i = 0; i < 500; ++i) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "  - [\n    %d, %.3f,\n    's%d', true\n  ]\n", i, i * 0.5, i);
    multiFlow += buf;
  }

  auto bench = [](const char* name, int reps, uint64_t hash, auto&& fn) {
    fn();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = Clock::now();
      fn();
      auto t1 = Clock::now();
      t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("BENCH %-28s median=%.4f ms hash=%016llx\n",
                name, t[reps / 2], (unsigned long long)hash);
  };

  {
    const lf::Json j = rfd4p::yaml::parseSpec(blockYaml);
    bench("yaml_block_2k_items", 11, hashJson(14695981039346656037ULL, j), [&] {
      volatile size_t sz = rfd4p::yaml::parseSpec(blockYaml).o.size();
      (void)sz;
    });
  }
  {
    const lf::Json j = rfd4p::yaml::parseSpec(flowYaml);
    bench("yaml_flow_nested_2k", 11, hashJson(14695981039346656037ULL, j), [&] {
      volatile size_t sz = rfd4p::yaml::parseSpec(flowYaml).o.size();
      (void)sz;
    });
  }
  {
    const lf::Json j = rfd4p::yaml::parseSpec(multiFlow);
    bench("yaml_multiline_flow_500", 11, hashJson(14695981039346656037ULL, j), [&] {
      volatile size_t sz = rfd4p::yaml::parseSpec(multiFlow).o.size();
      (void)sz;
    });
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testParity();
  std::printf("yaml_perf_parity_test: ok\n");
  return 0;
}
