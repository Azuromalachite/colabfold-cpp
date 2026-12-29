// Standalone parity and paired ABBA benchmark for featurise/helico_contacts.h.
// Compile with: c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise -I. featurise/helico_contacts_perf_parity_test.cpp
#include "helico_contacts.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

template <class Fn>
void requireThrowsContains(Fn&& fn, const char* needle, const char* label) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s]: expected '%s', got '%s'\n", label, needle, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL [%s]: did not throw\n", label);
  std::exit(1);
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t hashPairs(const std::vector<lf::ContactPair>& pairs) {
  uint64_t h = 14695981039346656037ULL;
  const size_t n = pairs.size();
  h = fnv1a(h, &n, sizeof(n));
  for (const auto& p : pairs) {
    int arr[5] = {p.chainA, p.resA, p.chainB, p.resB, p.state};
    h = fnv1a(h, arr, sizeof(arr));
  }
  return h;
}

void testReadContactFileParity() {
  const std::string text =
      "# header comment\r\n"
      "   \t\r\n"
      "1 10\r\n"
      "  +2\t009   present#inline\n"
      "A:3 B:15 absent\n"
      "Z:1 C:20 2\n"
      "4 12 1\n"
      "5 25";
  const auto ps = lf::readContactFile("t.txt", text);
  require(ps.size() == 6, "readContactFile count");
  require(ps[0].chainA == 0 && ps[0].resA == 1 && ps[0].chainB == 0 && ps[0].resB == 10 && ps[0].state == 2, "p0");
  require(ps[1].chainA == 0 && ps[1].resA == 2 && ps[1].chainB == 0 && ps[1].resB == 9 && ps[1].state == 2, "p1");
  require(ps[2].chainA == 0 && ps[2].resA == 3 && ps[2].chainB == 1 && ps[2].resB == 15 && ps[2].state == 1, "p2");
  require(ps[3].chainA == 25 && ps[3].resA == 1 && ps[3].chainB == 2 && ps[3].resB == 20 && ps[3].state == 2, "p3");
  require(ps[4].chainA == 0 && ps[4].resA == 4 && ps[4].chainB == 0 && ps[4].resB == 12 && ps[4].state == 1, "p4");
  require(ps[5].chainA == 0 && ps[5].resA == 5 && ps[5].chainB == 0 && ps[5].resB == 25 && ps[5].state == 2, "p5");

  // Boundary INT_MAX accepted, INT_MAX+1 / overflow / malformed rejected.
  const auto mx = lf::readContactFile("m.txt", "2147483647 1\n");
  require(mx.size() == 1 && mx[0].resA == 2147483647 && mx[0].resB == 1, "INT_MAX accepted");
  for (const char* bad : {"0 1\n", "-1 2\n", "+ 2\n", "2147483648 1\n", "99999999999999999999 1\n",
                          "12a 1\n", "A:0 1\n", "A: 1\n", "A:1:2 1\n"}) {
    requireThrowsContains([&] { (void)lf::readContactFile("bad.txt", bad); }, "not a residue number", bad);
  }
  for (const char* bad : {"AA:1 2\n", "a:1 2\n", "1:1 2\n", ":1 2\n"}) {
    requireThrowsContains([&] { (void)lf::readContactFile("bad.txt", bad); }, "a chain is one letter", bad);
  }
  requireThrowsContains([] { (void)lf::readContactFile("bad.txt", "1 2 present extra\n"); }, "want `i j", "4 fields");
  requireThrowsContains([] { (void)lf::readContactFile("bad.txt", "1\n"); }, "want `i j", "1 field");
  requireThrowsContains([] { (void)lf::readContactFile("bad.txt", "1 2 maybe\n"); }, "state is present or absent", "bad state");
  requireThrowsContains([] { (void)lf::readContactFile("bad.json", "{\"pairs\":[[0,1]]}"); }, "positive 32-bit integers", "json 0");
}

void testFromJobParity() {
  require(!lf::helicoContactsFromJob(lf::parseJson("{}"), "helico").has_value(), "absent returns nullopt");
  requireThrowsContains([] {
    (void)lf::helicoContactsFromJob(lf::parseJson(R"({"helicoContacts":{"pairs":[]}})"), "alphafold3");
  }, "only supported by helico", "non-helico");

  const lf::Json job = lf::parseJson(R"({
    "sequences":[
      {"protein":{"id":["A","B"],"sequence":"ACDEFGHIKLMN"}},
      {"ligand":{"id":"L","ccdCodes":["ATP"]}}
    ],
    "helicoContacts":{
      "pairs":[
        {"residue1":["A",1],"residue2":["A",10],"state":"present"},
        {"residue1":["A",10],"residue2":["A",1],"state":"present"},
        {"residue1":["A",2],"residue2":["B",5],"state":"absent"}
      ],
      "sequencePositions":{"A":[1,2,3,4,5,6,7,8,9,10,11,12]}
    }
  })");
  const auto hc = lf::helicoContactsFromJob(job, "helico");
  require(hc.has_value(), "has_value");
  require(hc->sequencePositions.size() == 2, "2 polymer chains");
  require(hc->pairs.size() == 2, "reversed duplicate deduped");
  require(hc->pairs[0].chainA == 0 && hc->pairs[0].resA == 1 && hc->pairs[0].chainB == 0 && hc->pairs[0].resB == 10 && hc->pairs[0].state == 2, "pair0");
  require(hc->pairs[1].chainA == 0 && hc->pairs[1].resA == 2 && hc->pairs[1].chainB == 1 && hc->pairs[1].resB == 5 && hc->pairs[1].state == 1, "pair1");

  // Contradictory reversed pair must throw.
  const lf::Json bad = lf::parseJson(R"({
    "sequences":[{"protein":{"id":"A","sequence":"ACDEFGHIKLMN"}}],
    "helicoContacts":{"pairs":[
      {"residue1":["A",1],"residue2":["A",10],"state":"present"},
      {"residue1":["A",10],"residue2":["A",1],"state":"absent"}
    ]}
  })");
  requireThrowsContains([&] { (void)lf::helicoContactsFromJob(bad, "helico"); }, "contradictory states", "contradictory");

  // Duplicate key: first occurrence wins (matching Json::get()).
  lf::Json dupPair;
  dupPair.kind = lf::Json::Object;
  auto mkEnd = [](const char* ch, int pos) {
    lf::Json e; e.kind = lf::Json::Array;
    lf::Json s; s.kind = lf::Json::String; s.s = ch;
    lf::Json n; n.kind = lf::Json::Number; n.n = pos;
    e.a.push_back(s); e.a.push_back(n);
    return e;
  };
  lf::Json st1; st1.kind = lf::Json::String; st1.s = "present";
  lf::Json st2; st2.kind = lf::Json::String; st2.s = "absent";
  dupPair.o.push_back({"residue1", mkEnd("A", 1)});
  dupPair.o.push_back({"residue2", mkEnd("A", 10)});
  dupPair.o.push_back({"state", st1});
  dupPair.o.push_back({"state", st2});
  lf::Json dupKey = lf::parseJson(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEFGHIKLMN"}}],"helicoContacts":{"pairs":[]}})");
  dupKey.getMut("helicoContacts")->getMut("pairs")->a.push_back(dupPair);
  const auto dkhc = lf::helicoContactsFromJob(dupKey, "helico");
  require(dkhc.has_value() && dkhc->pairs.size() == 1 && dkhc->pairs[0].state == 2, "duplicate key first wins");

  // Check helicoContactState summary and matrix symmetry.
  lf::Batch b;
  b.tokens = 24;
  b.chains = {"ACDEFGHIKLMN", "ACDEFGHIKLMN"};
  b.residueOfToken.resize(24);
  for (int i = 0; i < 24; ++i) b.residueOfToken[(size_t)i] = i;
  const std::string s = lf::helicoContactState(b, *hc);
  require(s.find("2 pairs") != std::string::npos && s.find("1 present, 1 absent") != std::string::npos, "summary");
  require(b.contactState[0 * 24 + 9] == 2.f && b.contactState[9 * 24 + 0] == 2.f, "sym present");
  require(b.contactState[1 * 24 + 16] == 1.f && b.contactState[16 * 24 + 1] == 1.f, "sym absent");
}

void runBench() {
  std::mt19937_64 rng(77);
  std::string txtContacts;
  txtContacts.reserve(50000 * 20);
  for (int i = 0; i < 50000; ++i) {
    if (i % 20 == 0) txtContacts += "# comment line\r\n";
    int c0 = (int)(rng() % 2), c1 = (int)(rng() % 2);
    int r0 = 1 + (int)(rng() % 256), r1 = 1 + (int)(rng() % 256);
    char buf[64];
    if (i % 3 == 0) {
      std::snprintf(buf, sizeof(buf), "%c:%d %c:%d %s\r\n", 'A' + c0, r0, 'A' + c1, r1, (i & 1) ? "present" : "absent");
    } else {
      std::snprintf(buf, sizeof(buf), "%d %d\n", r0, r1);
    }
    txtContacts += buf;
  }

  std::string jsonContacts = "{\"pairs\":[";
  for (int i = 0; i < 20000; ++i) {
    if (i) jsonContacts += ',';
    int r0 = 1 + (int)(rng() % 256), r1 = 1 + (int)(rng() % 256);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "[%d,%d]", r0, r1);
    jsonContacts += buf;
  }
  jsonContacts += "]}";

  std::string jobStr = R"({"sequences":[{"protein":{"id":["A","B"],"sequence":")" + std::string(256, 'A') +
                       R"("}}],"helicoContacts":{"pairs":[)";
  for (int i = 0; i < 20000; ++i) {
    if (i) jobStr += ',';
    int c0 = (int)(rng() % 2), c1 = (int)(rng() % 2);
    int r0 = 1 + (int)(rng() % 256), r1 = 1 + (int)(rng() % 256);
    const char* st = (((c0 * 256 + r0) + (c1 * 256 + r1)) & 1) ? "present" : "absent";
    char buf[96];
    std::snprintf(buf, sizeof(buf), "{\"residue1\":[\"%c\",%d],\"residue2\":[\"%c\",%d],\"state\":\"%s\"}",
                  'A' + c0, r0, 'A' + c1, r1, st);
    jobStr += buf;
  }
  jobStr += "]}}";
  const lf::Json job = lf::parseJson(jobStr);
  const auto pairs50k = lf::readContactFile("p.txt", txtContacts);

  lf::Batch b;
  b.tokens = 512;
  b.chains = {std::string(256, 'A'), std::string(256, 'A')};
  b.residueOfToken.resize(512);
  for (int i = 0; i < 512; ++i) b.residueOfToken[(size_t)i] = i;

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

  bench("readContactFile_text_50k", 15, hashPairs(pairs50k), [&] {
    volatile size_t sz = lf::readContactFile("t.txt", txtContacts).size();
    (void)sz;
  });
  const auto jp = lf::readContactFile("j.json", jsonContacts);
  bench("readContactFile_json_20k", 11, hashPairs(jp), [&] {
    volatile size_t sz = lf::readContactFile("j.json", jsonContacts).size();
    (void)sz;
  });
  const auto hc = lf::helicoContactsFromJob(job, "helico").value();
  bench("helicoContactsFromJob_20k", 11, hashPairs(hc.pairs), [&] {
    volatile size_t sz = lf::helicoContactsFromJob(job, "helico")->pairs.size();
    (void)sz;
  });
  std::string sumRef = lf::helicoContactPairs(b, pairs50k, pairs50k.size(), "p.txt");
  uint64_t hp = fnv1a(14695981039346656037ULL, b.contactState.data(), b.contactState.size() * sizeof(float));
  hp = fnv1a(hp, sumRef.data(), sumRef.size());
  bench("helicoContactPairs_50k", 15, hp, [&] {
    volatile size_t sz = lf::helicoContactPairs(b, pairs50k, pairs50k.size(), "p.txt").size();
    (void)sz;
  });
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    runBench();
    return 0;
  }
  testReadContactFileParity();
  testFromJobParity();
  std::printf("helico_contacts_perf_parity_test: ok\n");
  return 0;
}
