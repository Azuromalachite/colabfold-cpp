// Regression test: BioEmu2 refuses wrong-type and unsupported AF3 job fields instead of dropping them in silence.
// Complements #385 (constraints/templates shapes and self-bonds).
// g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -Ifeaturise featurise/bioemu2_field_types_test.cpp -ldl -o /tmp/bioemu2_field_types_test && /tmp/bioemu2_field_types_test
#include "bioemu2_features.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

static void expectThrows(const std::string& json, const std::string& want, const char* label) {
  bool hit = false;
  try {
    (void)lf::bioemu2::jobFromAf3Json(lf::parseJson(json));
  } catch (const std::runtime_error& e) {
    hit = std::string(e.what()).find(want) != std::string::npos;
    if (!hit) std::fprintf(stderr, "Case %s wrong message: %s (expected substring: %s)\n", label, e.what(), want.c_str());
  }
  if (!hit) {
    std::fprintf(stderr, "FAIL: %s\n", label);
    std::exit(1);
  }
}

int main() {
  // Positive control: omitted/empty optional fields and count=1 pass.
  (void)lf::bioemu2::jobFromAf3Json(lf::parseJson(R"({
    "name": "ok",
    "constraints": [],
    "sequences": [{"protein": {"id": "A", "count": 1, "sequence": "ACDEF", "cyclic": false, "templates": [], "unpairedMsa": "", "pairedMsa": ""}}]
  })"));

  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}],"userCCDPath":999})", "userCCDPath", "userCCDPath_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF"}}],"userCCD":999})", "userCCD", "userCCD_int");
  expectThrows(R"({"sequences":[{"protein":{"id":123,"sequence":"ACDEF"}}]})", "chain id must be a string", "id_int");
  expectThrows(R"({"sequences":[{"protein":{"id":[123],"sequence":"ACDEF"}}]})", "chain id must be a string", "id_arr_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":123}}]})", "sequence", "sequence_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","cyclic":"true"}}]})", "cyclic", "cyclic_str");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","unpairedMsa":123}}]})", "unpairedMsa", "unpairedMsa_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","pairedMsa":123}}]})", "pairedMsa", "pairedMsa_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","unpairedMsaPath":123}}]})", "unpairedMsaPath", "unpairedMsaPath_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","pairedMsaPath":123}}]})", "pairedMsaPath", "pairedMsaPath_int");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","count":0}}]})", "count", "count_zero");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","count":1.5}}]})", "count", "count_float");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","count":2}}]})", "count", "count_two");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","count":1e30}}]})", "count", "count_huge");
  expectThrows(R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEF","proteinContext":"bad"}}]})", "proteinContext", "proteinContext");

  std::printf("bioemu2_field_types_test: ok\n");
  return 0;
}
