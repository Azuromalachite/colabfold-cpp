// Standalone bit-exact parity, determinism, and safety test for:
//   - chem.h: hybrid deterministic parallel 16-attempt conformer refinement in smilesComponent
//   - af3_extras.h: parallel addStructural with role LUTs and sparse bondMatrix parent-row skip
//   - json.h: SSE2 / scalar scanPlainString in JsonReader::string()
//   - job.h: zero-alloc isBlankText and entity/MSA std::move semantics in jobFromJson
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I featurise featurise/chem_structural_json_test.cpp -o /tmp/chem_structural_json_test && /tmp/chem_structural_json_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "af3_extras.h"
#include "chem.h"
#include "job.h"
#include "json.h"

namespace {

static int gChecks = 0;

static void check(bool ok, const char* msg) {
  ++gChecks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

template <class Fn>
static void expectThrows(Fn&& fn, const char* substr, const char* label) {
  ++gChecks;
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(substr) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: expected '%s', got '%s'\n", label, substr, e.what());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: did not throw\n", label);
  std::exit(1);
}

static bool floatBitEq(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  return ua == ub;
}

static void testChemSmilesDeterminism() {
  // Small molecule (<12 atoms -> inline path)
  const lf::Component small = lf::chem::smilesComponent("OCC(O)CO", "GOL");
  check(small.atoms.size() == 6, "small ligand atom count");

  // Drug-like molecule (>=12 atoms -> parallel attempt pool with deterministic 1..15 reduction)
  const std::string drug = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1";
  const lf::Component ref = lf::chem::smilesComponent(drug, "LIG");
  check(ref.atoms.size() >= 30, "drug ligand atom count");

  std::vector<lf::Component> comps(4);
  std::vector<std::thread> ths;
  for (int i = 0; i < 4; ++i)
    ths.emplace_back([&, i]() { comps[(size_t)i] = lf::chem::smilesComponent(drug, "LIG"); });
  for (auto& th : ths) th.join();
  for (int i = 0; i < 4; ++i) {
    check(comps[(size_t)i].atoms.size() == ref.atoms.size(), "parallel smiles atom count");
    for (size_t a = 0; a < ref.atoms.size(); ++a) {
      check(comps[(size_t)i].atoms[a].name == ref.atoms[a].name, "parallel smiles atom name");
      check(comps[(size_t)i].atoms[a].x == ref.atoms[a].x &&
            comps[(size_t)i].atoms[a].y == ref.atoms[a].y &&
            comps[(size_t)i].atoms[a].z == ref.atoms[a].z,
            "parallel smiles bit-exact coordinates");
    }
  }

  // Invalid SMILES still throws cleanly without leaking threads
  expectThrows([] { (void)lf::chem::smilesComponent("C(((", "BAD"); }, "", "bad_smiles_throws");
}

static void testJsonScanPlainString() {
  // Exercise every boundary around 16-byte SSE2 chunks (lengths 0..64)
  for (size_t len = 0; len <= 64; ++len) {
    const std::string pre(len, 'A');
    const std::string post(64 - len, 'Z');
    const std::string raw = "\"" + pre + "\\n\\t\\\"\\\\\xC3\xA9" + post + "\"";
    const lf::Json j = lf::parseJson(raw);
    check(j.isString(), "json string type");
    check(j.s == pre + "\n\t\"\\\xC3\xA9" + post, "json SSE2/scalar string parity");
  }
  // Plain unescaped long string spanning multiple 16-byte blocks
  {
    const std::string longStr(1000, 'x');
    const lf::Json j = lf::parseJson("\"" + longStr + "\"");
    check(j.isString() && j.s == longStr, "json long plain string");
  }
  // Unicode escape + surrogate pair + empty string
  check(lf::parseJson("\"\"").s.empty(), "json empty string");
  check(lf::parseJson("\"abc\\u0041def\"").s == "abcAdef", "json unicode escape");
  // Control characters at byte offsets 0, 15, 16, 17, 31
  for (size_t off : {size_t(0), size_t(15), size_t(16), size_t(17), size_t(31)}) {
    const std::string bad = "\"" + std::string(off, 'a') + "\x01z\"";
    expectThrows([&] { (void)lf::parseJson(bad); }, "Bad control character", "json_ctrl_char");
  }
  // Unterminated string
  expectThrows([] { (void)lf::parseJson("\"0123456789abcdef"); }, "", "json_unterminated");
}

static void testJobFromJsonBlankAndMove() {
  const std::string msa = ">q\nACDE\n>h1\nACDF\n";
  const std::string jsonText =
      "{\"name\":\"job_test\",\"dialect\":\"alphafold3\",\"version\":1,\"modelSeeds\":[9],"
      "\"userCCD\":\"   \\t\\n  \","
      "\"sequences\":["
      "{\"protein\":{\"id\":[\"A\",\"B\"],\"sequence\":\"ACDE\",\"unpairedMsa\":\">q\\nACDE\\n>h1\\nACDF\\n\",\"pairedMsa\":\"  \\n  \",\"templates\":[]}},"
      "{\"protein\":{\"id\":\"C\",\"sequence\":\"FGHI\",\"unpairedMsa\":\"   \",\"templates\":[]}}"
      "]}";
  lf::Json doc = lf::parseJson(jsonText);
  lf::Job job = lf::jobFromJson(doc);
  check(job.userCcd.empty(), "blank userCCD ignored");
  check(job.unpaired.size() == 3 && job.paired.size() == 3, "job inline MSA count");
  // Multi-copy move semantics: copy 0 (A) and final copy (B) must both retain full MSA text
  check(job.unpaired[0].present && job.unpaired[0].text == msa, "copy 0 unpairedMsa intact");
  check(job.unpaired[1].present && job.unpaired[1].text == msa, "last copy unpairedMsa intact (moved)");
  check(job.paired[0].present && job.paired[0].text.empty(), "blank pairedMsa cleared");
  check(job.paired[1].present && job.paired[1].text.empty(), "blank pairedMsa copy cleared");
  check(job.unpaired[2].present && job.unpaired[2].text.empty(), "blank unpairedMsa cleared");

  // Non-blank userCCD preserved
  lf::Json doc2 = lf::parseJson(
      "{\"name\":\"ccd\",\"dialect\":\"alphafold3\",\"version\":1,\"sequences\":["
      "{\"protein\":{\"id\":\"A\",\"sequence\":\"ACDE\",\"templates\":[]}}],"
      "\"userCCD\":\"data_LIG\\n_chem_comp.id LIG\\n\"}");
  lf::Job job2 = lf::jobFromJson(doc2);
  check(job2.userCcd.find("data_LIG") != std::string::npos, "non-blank userCCD preserved");

  // Blank template mmcif refused
  expectThrows([] {
    lf::Json d = lf::parseJson(
        "{\"name\":\"bad\",\"dialect\":\"alphafold3\",\"version\":1,\"sequences\":["
        "{\"protein\":{\"id\":\"A\",\"sequence\":\"ACDE\",\"templates\":[{\"mmcif\":\" \\t\\n \"}]}}]}");
    (void)lf::jobFromJson(d);
  }, "no mmcif", "blank_template_mmcif");
}

static const lf::Entries::E* findEntry(const lf::Entries& e, const std::string& name) {
  for (const auto& item : e.list)
    if (item.name == name) return &item;
  return nullptr;
}

static void checkStructuralParity(const std::string& seq, const std::vector<std::string>& kinds,
                                  const std::vector<lf::DeclaredBond>& bonds, const char* label) {
  lf::FeaturiseOptions o;
  o.chainKinds = kinds;
  o.conformerSeed = 42.0;
  std::vector<lf::DeclaredBond> bs = bonds;
  const lf::Batch b = lf::featuriseProtein(seq, o, bs.empty() ? nullptr : &bs);
  lf::Entries e;
  lf::addStructural(e, b);

  // Reference structuralLayout + naive O(N^2) structuralPairFeatures / bondMatrix
  const lf::StructuralLayout L = lf::structuralLayout(b);
  const int n = (int)L.parent.size();
  const size_t nn = (size_t)n * (size_t)n;
  std::vector<float> refBond(nn, 0.0f);
  if (b.hasBonds && !b.bondMatrix.empty()) {
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (b.bondMatrix[(size_t)L.parent[(size_t)i] * (size_t)b.tokens + (size_t)L.parent[(size_t)j]] != 0)
          refBond[(size_t)i * (size_t)n + (size_t)j] = 1.0f;
    if (!refBond.empty()) refBond[0] = 0.0f;
  }
  std::vector<int> refSame(nn), refTwin(nn), refPrev(nn), refNext(nn), refRole(nn);
  auto bb = [&](int i) { return L.role[(size_t)i] == 1 || L.role[(size_t)i] == 3 || L.role[(size_t)i] == 5; };
  auto sc = [&](int i) { return L.role[(size_t)i] == 2; };
  auto base = [&](int i) { return L.role[(size_t)i] == 4 || L.role[(size_t)i] == 6; };
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const size_t at = (size_t)i * (size_t)n + (size_t)j;
      const bool same = L.parent[(size_t)i] == L.parent[(size_t)j];
      refSame[at] = same ? 1 : 0;
      const bool sameChain = b.asymId[(size_t)L.parent[(size_t)i]] == b.asymId[(size_t)L.parent[(size_t)j]];
      refTwin[at] = (same && ((bb(i) && (sc(j) || base(j))) || (bb(j) && (sc(i) || base(i))))) ? 1 : 0;
      refPrev[at] = (bb(i) && bb(j) && sameChain && L.prevParent[(size_t)i] == L.parent[(size_t)j]) ? 1 : 0;
      refNext[at] = (bb(i) && bb(j) && sameChain && L.nextParent[(size_t)i] == L.parent[(size_t)j]) ? 1 : 0;
      int type = 7;
      if (bb(i) && bb(j)) type = 0;
      else if (bb(i) && sc(j)) type = 1;
      else if (sc(i) && bb(j)) type = 2;
      else if (sc(i) && sc(j)) type = 3;
      else if (bb(i) && base(j)) type = 4;
      else if (base(i) && bb(j)) type = 5;
      else if (base(i) && base(j)) type = 6;
      refRole[at] = type;
    }
  }

  const auto* eBond = findEntry(e, "sbatch.bondMatrix");
  const auto* eSame = findEntry(e, "structural.sameParent");
  const auto* eTwin = findEntry(e, "structural.twin");
  const auto* ePrev = findEntry(e, "structural.prevBackbone");
  const auto* eNext = findEntry(e, "structural.nextBackbone");
  const auto* eRole = findEntry(e, "structural.rolePairType");
  check(eBond && eSame && eTwin && ePrev && eNext && eRole, label);
  check(eBond->size() == nn && eSame->size() == nn && eTwin->size() == nn &&
        ePrev->size() == nn && eNext->size() == nn && eRole->size() == nn, label);
  const float* gotBond = reinterpret_cast<const float*>(eBond->data());
  for (size_t k = 0; k < nn; ++k) check(floatBitEq(gotBond[k], refBond[k]), label);
  check(std::memcmp(eSame->data(), refSame.data(), nn * sizeof(int)) == 0, label);
  check(std::memcmp(eTwin->data(), refTwin.data(), nn * sizeof(int)) == 0, label);
  check(std::memcmp(ePrev->data(), refPrev.data(), nn * sizeof(int)) == 0, label);
  check(std::memcmp(eNext->data(), refNext.data(), nn * sizeof(int)) == 0, label);
  check(std::memcmp(eRole->data(), refRole.data(), nn * sizeof(int)) == 0, label);
}

static void testAddStructuralParity() {
  // Serial path (< 262144 pairs): multi-chain protein + RNA + DNA + covalent disulfide bond
  std::vector<lf::DeclaredBond> bonds;
  bonds.push_back({{0, 4, true, "SG"}, {0, 8, true, "SG"}, 1});
  checkStructuralParity("ACDEFCHICLMN:ACGUAC:ACGTAC", {"protein", "rna", "dna"}, bonds, "structural_serial_complex");

  // Parallel path (n >= 512 -> nn >= 262144): ~280 protein residues (~560 structural tokens) + nucleic
  std::string longProt;
  const char* aa = "ACDEFGHIKLMNPQRSTVWY";
  for (int i = 0; i < 280; ++i) longProt.push_back(aa[i % 20]);
  std::vector<lf::DeclaredBond> ds2;
  ds2.push_back({{0, 1, true, "SG"}, {0, 21, true, "SG"}, 1});
  checkStructuralParity(longProt + ":ACGUACGU", {"protein", "rna"}, ds2, "structural_parallel_complex");
}

}  // namespace

int main() {
  testChemSmilesDeterminism();
  testJsonScanPlainString();
  testJobFromJsonBlankAndMove();
  testAddStructuralParity();
  std::printf("chem_structural_json_test: OK (%d checks)\n", gChecks);
  return 0;
}
