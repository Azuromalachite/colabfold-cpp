// g++ -std=c++17 -O1 -g -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -Ifeaturise featurise/bioemu2_bounds_test.cpp -o /tmp/bioemu2_bounds_test && /tmp/bioemu2_bounds_test
#include "bioemu2_export.h"
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "bioemu2_bounds_test failed: %s\n", what);
    std::exit(1);
  }
}

static void expectThrows(void (*fn)(), const char* what) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "expected throw for %s\n", what);
    std::exit(1);
  }
}

int main() {
  // 1. addPropagation with more atoms than F.atomsPadded previously caused a heap buffer overflow in cond[i*3+a].
  expectThrows([]() {
    lf::bioemu2::Features F;
    F.atoms = 2;
    F.atomsPadded = 4;
    std::vector<double> big(100 * 3, 1.0);
    lf::bioemu2::addPropagation(F, big, 1.0);
  }, "addPropagation oversized x0");

  // 2. parseContacts with res_id=1e20 previously caused float-cast-overflow UB.
  expectThrows([]() {
    auto j = lf::parseJson(
        R"([{"token1":{"asym_id":"A","res_id":1e20},"token2":{"asym_id":"A","res_id":2},"max_distance":8.0}])");
    (void)lf::bioemu2::parseContacts(j);
  }, "parseContacts res_id 1e20");

  // 3. bondedAtomPairs with overflowing residue (1e20) or wrong JSON type must throw cleanly.
  expectThrows([]() {
    auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDE"}}],"bondedAtomPairs":[[["A",1e20,"CA"],["A",1,"CA"]]]})");
    (void)lf::bioemu2::jobFromAf3Json(j);
  }, "jobFromAf3Json bondedAtomPairs 1e20");

  // 4. Short MSA row in unpairedMsa previously caused heap-buffer-overflow in msaFeatures (row.res[r]).
  expectThrows([]() {
    auto j = lf::parseJson(
        R"({"sequences":[{"protein":{"id":"A","sequence":"ACDEFG","unpairedMsa":">q\nACDEFG\n>short\nAC\n"}}]})");
    auto job = lf::bioemu2::jobFromAf3Json(j);
    lf::bioemu2::CcdReader ccd = [](const std::string&) { return std::string{}; };
    (void)lf::bioemu2::featurise(job, ccd, "structure", nullptr, {});
  }, "short MSA row heap over-read");

  // 5. >26 colon-separated chains previously emitted invalid ASCII chain IDs like '\\' corrupting JSON.
  {
    std::string seq;
    for (int i = 0; i < 28; ++i) {
      if (i) seq += ":";
      seq += "AC";
    }
    lf::Args a({"out", "--sequence=" + seq});
    auto exp = lf::exportBioemu2(a);
    require(!exp.pdb.empty(), "empty PDB output");
    // A non-empty PDB says nothing of the ids: 'A' + 26 ('[') and 'A' + 27 ('\\') export one just as well.
    // The ids themselves: A..Z then AA, AB, one per chain, in the JSON that is read back.
    const lf::Json conf = lf::parseJson(exp.confidence);
    const lf::Json* ids = conf.get("token_chain_ids");
    require(ids && ids->isArray(), "token_chain_ids missing or not an array");
    std::vector<std::string> seen;
    for (const auto& id : ids->a) {
      require(id.isString(), "non-string entry in token_chain_ids");
      if (seen.empty() || seen.back() != id.s) seen.push_back(id.s);
    }
    require(seen.size() == 28, "expected 28 successive chain IDs");
    for (int i = 0; i < 28; ++i) {
      const std::string want = i < 26 ? std::string(1, (char)('A' + i)) : std::string("A") + (char)('A' + i - 26);
      if (seen[i] != want) {
        std::fprintf(stderr, "chain %d: id '%s', want '%s'\n", i, seen[i].c_str(), want.c_str());
        std::exit(1);
      }
    }
    // and the one-character PDB chain column: positional letters A..Z then a, b, never a punctuation mark.
    std::string letters;
    for (size_t at = 0; at < exp.pdb.size();) {
      size_t e = exp.pdb.find('\n', at);
      if (e == std::string::npos) e = exp.pdb.size();
      if (e - at >= 22 && exp.pdb.compare(at, 6, "ATOM  ") == 0 && (letters.empty() || letters.back() != exp.pdb[at + 21]))
        letters.push_back(exp.pdb[at + 21]);
      at = e + 1;
    }
    if (letters != "ABCDEFGHIJKLMNOPQRSTUVWXYZab") {
      std::fprintf(stderr, "PDB chain letters '%s'\n", letters.c_str());
      std::exit(1);
    }
  }

  std::printf("bioemu2_bounds_test: ok\n");
  return 0;
}
