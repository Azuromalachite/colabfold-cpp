// Offline regression test for OFold A3M/CCD/JSON safety and Nucleo Windows template path parsing:
//   1. ofold_features.h: readA3m / readA3mFlat treat ASCII > 'Z' non-lowercase symbols (e.g. '|') as aligned, not insertions.
//   2. ofold_features.h: parseEntry rejects non-finite CCD charge and falls back from non-finite ideal coords to finite model coords.
//   3. ofold_features.h: inputFromJob accepts whole-number seeds as text and requires numeric modification positions.
//   4. nucleo_templates.h: rnaTemplateSpecs handles Windows '\' separators, '#'/'@' in directories, and drive colons ('C:...').
//   5. helico_contacts.h: builds on Windows/MinGW, mfoldBinary returns given/default path, and predictedContacts refuses cleanly on Windows.
//
// Build and run (Linux/macOS):
//   c++ -std=c++20 -O1 -ffp-contract=off -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread -I. -Ifeaturise featurise/ofold_nucleo_helico_templates_safety_test.cpp -ldl -o /tmp/ofold_nucleo_helico_templates_safety_test
//   /tmp/ofold_nucleo_helico_templates_safety_test
#include "nucleo_templates.h"
#include "ofold_features.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
static int testPid() { return _getpid(); }
#else
#include <unistd.h>
static int testPid() { return (int)getpid(); }
#endif

namespace {

std::string slurp(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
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

std::string loadFixture(const char* name) {
  namespace fs = std::filesystem;
  fs::path dir = fs::path(__FILE__).parent_path() / "fixtures/ccd";
  if (!fs::is_directory(dir))
    dir = fs::is_directory("fixtures/ccd") ? fs::path("fixtures/ccd") : fs::path("featurise/fixtures/ccd");
  const std::string text = slurp(dir / name);
  if (text.empty()) throw std::runtime_error(std::string("missing CCD fixture: ") + name);
  return text;
}

template <class Fn>
std::string expectThrow(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  std::cerr << "FAIL [" << label << "]: expected std::runtime_error, got none\n";
  std::exit(1);
}

void check(bool cond, const char* label) {
  if (!cond) {
    std::cerr << "FAIL [" << label << "]\n";
    std::exit(1);
  }
}

std::string replaceFirst(std::string s, const std::string& from, const std::string& to) {
  const size_t pos = s.find(from);
  if (pos == std::string::npos) throw std::runtime_error("test setup failed: missing token " + from);
  s.replace(pos, from.size(), to);
  return s;
}

// Case 1 (Bug #2): readA3m and readA3mFlat must only treat ASCII 'a'..'z' as insertions, not ASCII > 'Z' such as '|'.
void testOfoldA3mAlignedSymbols(const std::string& glyCif) {
  const std::string a3m = ">q\nGGGGG\n>h1\nGG|GG\n>h2\nGaGb|cGdG\n>h3\nG.G.G.G.G\n";
  const lf::ofold::A3m parsed = lf::ofold::readA3m(a3m);
  check(parsed.seqs.size() == 4, "readA3m_row_count");
  check(parsed.seqs[0] == "GGGGG", "readA3m_q");
  check(parsed.seqs[1] == "GG|GG", "readA3m_pipe_aligned");
  check(parsed.dels[1] == std::vector<int>({0, 0, 0, 0, 0}), "readA3m_pipe_zero_dels");
  check(parsed.seqs[2] == "GG|GG", "readA3m_pipe_with_ins");
  check(parsed.dels[2] == std::vector<int>({0, 1, 1, 1, 1}), "readA3m_pipe_ins_dels");
  check(parsed.seqs[3] == "GGGGG", "readA3m_dot_skipped");
  check(parsed.dels[3] == std::vector<int>({0, 0, 0, 0, 0}), "readA3m_dot_zero_dels");

  const lf::ofold::FlatA3m flat = lf::ofold::readA3mFlat(a3m);
  check(flat.rows == 4 && flat.width == 5, "readA3mFlat_shape");
  check(flat.rowView(1) == "GG|GG", "readA3mFlat_pipe_aligned");
  check(flat.rowView(2) == "GG|GG", "readA3mFlat_pipe_with_ins");
  for (size_t c = 0; c < 5; ++c) {
    check(flat.delAt(1 * 5 + c) == 0, "readA3mFlat_pipe_zero_dels");
    check(flat.delAt(2 * 5 + c) == (c == 0 ? 0 : 1), "readA3mFlat_pipe_ins_dels");
  }

  // Query row with '|' must not be misclassified as carrying lowercase insertions.
  const lf::ofold::A3m qPipe = lf::ofold::readA3m(">q\nGG|GG\n");
  check(qPipe.seqs.size() == 1 && qPipe.seqs[0] == "GG|GG", "readA3m_query_pipe");
  const lf::ofold::FlatA3m qPipeFlat = lf::ofold::readA3mFlat(">q\nGG|GG\n");
  check(qPipeFlat.rows == 1 && qPipeFlat.width == 5 && qPipeFlat.rowView(0) == "GG|GG", "readA3mFlat_query_pipe");

  // Boundary lowercase 'a' and 'z' remain insertions; query row with lowercase still throws.
  const lf::ofold::A3m az = lf::ofold::readA3m(">q\nGGGGG\n>h\nGaGzGGG\n");
  check(az.seqs[1] == "GGGGG" && az.dels[1] == std::vector<int>({0, 1, 1, 0, 0}), "readA3m_az_ins");
  expectThrow([] { (void)lf::ofold::readA3m(">q\nGGaGG\n"); }, "readA3m_query_ins_throws");
  expectThrow([] { (void)lf::ofold::readA3mFlat(">q\nGGzGG\n"); }, "readA3mFlat_query_ins_throws");
  expectThrow([] { (void)lf::ofold::readA3m(">q\nGG\x80GG\n"); }, "readA3m_non_ascii_throws");
  expectThrow([] { (void)lf::ofold::readA3mFlat(">q\nGG\x80GG\n"); }, "readA3mFlat_non_ascii_throws");

  // End-to-end featurise(): '|' in homolog row decodes to OFold's '|' token with deletion count 0.
  const std::string jobJson =
      R"({"dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[)"
      R"({"protein":{"id":"A","sequence":"GGGGG","unpairedMsa":">q\nGGGGG\n>h\nGG|GG\n"}}],"userCCD":)" +
      quoteJson(glyCif) + "}";
  const lf::ofold::Input in = lf::ofold::inputFromJob(jobJson);
  lf::ofold::CcdSource ccd(lf::Args({"out"}));
  ccd.addUser(in.userCcd);
  const lf::ofold::Features F = lf::ofold::featurise(in, ccd, 4);
  check(F.S == 2 && F.T == 5, "featurise_pipe_shape");
  check(F.msaTokens[1 * F.T + 2] == lf::ofold::tok("|"), "featurise_pipe_token");
  check(F.msaDeletions[1 * F.T + 2] == 0, "featurise_pipe_del_zero");
}

// Case 2 (Bug #3): parseEntry must reject non-finite charge and fall back from non-finite ideal coords to finite model coords.
void testOfoldParseEntryNonFinite(const std::string& golCif) {
  // 2a. Non-finite charge literals and overflowed exponents must throw.
  for (const char* badCharge : {"nan", "NaN", "inf", "-inf", "infinity", "1e400", "-1e400"}) {
    const std::string broken = replaceFirst(golCif, "GOL C1  C1  C 0 ", std::string("GOL C1  C1  C ") + badCharge + " ");
    expectThrow([&] { (void)lf::ofold::parseEntry("GOL", broken); }, badCharge);
  }

  // 2b. Non-finite ideal coordinates must fall back to finite model_Cartn_* coordinates (not poison referencePositions/frameMask).
  for (const char* badCoord : {"nan", "inf", "-infinity", "1e400"}) {
    const std::string brokenIdeal = replaceFirst(golCif, "-1.249 -0.665 0.295", std::string(badCoord) + " -0.665 0.295");
    const lf::ofold::Entry e = lf::ofold::parseEntry("GOL", brokenIdeal);
    check(e.hasRef && e.ref.size() == e.names.size(), "fallback_has_ref");
    for (const auto& p : e.ref)
      for (double v : p) check(std::isfinite(v), "fallback_ref_finite");
    // Atom 0 (C1) model_Cartn is (29.490, 2.376, 31.160).
    check(std::fabs(e.ref[0][0] - 29.490) < 1e-6 && std::fabs(e.ref[0][1] - 2.376) < 1e-6 && std::fabs(e.ref[0][2] - 31.160) < 1e-6,
          "fallback_uses_model_coords");

    const std::string jobJson =
        R"({"dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[{"ligand":{"id":"L","ccdCodes":["GOL"]}}],"userCCD":)" +
        quoteJson(brokenIdeal) + "}";
    const lf::ofold::Input in = lf::ofold::inputFromJob(jobJson);
    lf::ofold::CcdSource ccd(lf::Args({"out"}));
    ccd.addUser(in.userCcd);
    const lf::ofold::Features F = lf::ofold::featurise(in, ccd, 1);
    for (float v : F.referencePositions) check(std::isfinite(v), "featurise_ref_pos_finite");
    int validFrames = 0;
    for (int m : F.frameMask) validFrames += (m != 0);
    check(validFrames == F.T, "featurise_frames_not_poisoned");
  }

  // 2c. Non-finite ideal AND non-finite model coordinates must yield hasRef == false and be refused by featurise().
  {
    std::string bothBad = replaceFirst(golCif, "-1.249 -0.665 0.295", "nan -0.665 0.295");
    bothBad = replaceFirst(bothBad, "29.490 2.376 31.160", "1e400 2.376 31.160");
    const lf::ofold::Entry e = lf::ofold::parseEntry("GOL", bothBad);
    check(!e.hasRef, "both_nonfinite_no_ref");
    const std::string jobJson =
        R"({"dialect":"alphafold3","version":2,"modelSeeds":[1],"sequences":[{"ligand":{"id":"L","ccdCodes":["GOL"]}}],"userCCD":)" +
        quoteJson(bothBad) + "}";
    const lf::ofold::Input in = lf::ofold::inputFromJob(jobJson);
    lf::ofold::CcdSource ccd(lf::Args({"out"}));
    ccd.addUser(in.userCcd);
    const std::string msg = expectThrow([&] { (void)lf::ofold::featurise(in, ccd, 1); }, "both_nonfinite_featurise");
    check(msg.find("states no ideal or model coordinates") != std::string::npos, "both_nonfinite_msg");
  }

  // 2d. Positive control: valid finite charge and ideal coords still select ideal coords.
  {
    const lf::ofold::Entry ok = lf::ofold::parseEntry("GOL", golCif);
    check(ok.hasRef && std::fabs(ok.ref[0][0] - (-1.249)) < 1e-6, "valid_gol_uses_ideal");
  }
}

// Case 3 (Bug #4): Seeds can be text. Modification positions must be JSON numbers.
void testOfoldJsonNumericStrictness() {
  for (const char* badSeeds : {
           "[null]", "[false]", "[true]", "[\"\"]", "[\"  \"]", "[\"-1\"]", "[\"1.5\"]", "[[]]", "[[1]]",
           "true", "false", "\"\"", "\"x\""}) {
    const std::string j = std::string(R"({"dialect":"alphafold3","version":2,"modelSeeds":)") + badSeeds +
                          R"(,"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(j); }, badSeeds);
  }

  // Positive controls for modelSeeds.
  {
    const auto z = lf::ofold::inputFromJob(
        R"({"dialect":"alphafold3","version":2,"modelSeeds":[0],"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    check(z.hasSeed && z.seed == 0.0, "seed_zero_ok");
    const auto arrayText = lf::ofold::inputFromJob(
        R"({"dialect":"alphafold3","version":2,"modelSeeds":["42"],"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    check(arrayText.hasSeed && arrayText.seed == 42.0, "seed_array_text_ok");
    const auto scalarText = lf::ofold::inputFromJob(
        R"({"dialect":"alphafold3","version":2,"modelSeeds":"7","sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    check(scalarText.hasSeed && scalarText.seed == 7.0, "seed_scalar_text_ok");
    const auto empty = lf::ofold::inputFromJob(
        R"({"dialect":"alphafold3","version":2,"modelSeeds":[],"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    check(!empty.hasSeed, "seed_empty_ok");
    const auto nullTop = lf::ofold::inputFromJob(
        R"({"dialect":"alphafold3","version":2,"modelSeeds":null,"sequences":[{"protein":{"id":"A","sequence":"GGG"}}]})");
    check(!nullTop.hasSeed, "seed_null_absent_ok");
  }

  // Non-numeric ptmPosition on protein.
  for (const char* badPos : {"null", "true", "false", "\"\"", "\"1\"", "\"2\"", "[]", "[1]", "[2]"}) {
    const std::string j =
        std::string(R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"SS","modifications":[{"ptmType":"SEP","ptmPosition":)") +
        badPos + R"(}]}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(j); }, badPos);
  }

  // Non-numeric basePosition on RNA and DNA.
  for (const char* badPos : {"null", "true", "false", "\"\"", "\"1\"", "[]", "[1]"}) {
    const std::string jRna =
        std::string(R"({"dialect":"alphafold3","version":2,"sequences":[{"rna":{"id":"R","sequence":"AA","modifications":[{"modificationType":"PSU","basePosition":)") +
        badPos + R"(}]}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(jRna); }, badPos);

    const std::string jDna =
        std::string(R"({"dialect":"alphafold3","version":2,"sequences":[{"dna":{"id":"D","sequence":"AA","modifications":[{"modificationType":"5CM","basePosition":)") +
        badPos + R"(}]}}]})";
    expectThrow([&] { (void)lf::ofold::inputFromJob(jDna); }, badPos);
  }

  // Positive control: numeric ptmPosition succeeds.
  {
    const auto ok = lf::ofold::inputFromJob(
        R"({"dialect":"alphafold3","version":2,"sequences":[{"protein":{"id":"A","sequence":"AS","modifications":[{"ptmType":"SEP","ptmPosition":2}]}}]})");
    check(ok.chains.size() == 1 && ok.chains[0].codes[1] == "SEP", "numeric_ptmPosition_ok");
  }
}

// Case 4 (Bug #5): rnaTemplateSpecs must handle Windows '\' separators, '#'/'@' in directories, and drive colons.
void testNucleoWindowsTemplateSpecs() {
  namespace fs = std::filesystem;

  // 4a. Cross-platform parsing checks (even on non-Windows, readFile() reports the exact parsed path in "cannot read <path>").
  auto expectParsedPath = [](const std::string& arg, const std::string& wantPath, const char* label) {
    const std::string msg = expectThrow([&] { (void)lf::rnaTemplateSpecs(arg); }, label);
    if (msg != "cannot read " + wantPath) {
      std::cerr << "FAIL [" << label << "]: expected \"cannot read " << wantPath << "\", got \"" << msg << "\"\n";
      std::exit(1);
    }
  };
  expectParsedPath(R"(C:\nonexistent_lf_tmp\rna.cif)", R"(C:\nonexistent_lf_tmp\rna.cif)", "win_drive_backslash");
  expectParsedPath(R"(C:\nonexistent_lf_dir#1\rna.cif)", R"(C:\nonexistent_lf_dir#1\rna.cif)", "win_dir_hash");
  expectParsedPath(R"(C:\nonexistent_lf_dir@1\rna.cif)", R"(C:\nonexistent_lf_dir@1\rna.cif)", "win_dir_at");
  expectParsedPath(R"(C:\nonexistent_lf_dir#1\dir@2\rna.cif:A@0#1-4)", R"(C:\nonexistent_lf_dir#1\dir@2\rna.cif)", "win_dir_all_suffixes");
  expectParsedPath("C:nonexistent_lf_rna.cif", "C:nonexistent_lf_rna.cif", "win_drive_relative");
  expectParsedPath("C:nonexistent_lf_rna.cif:A@0#1-4", "C:nonexistent_lf_rna.cif", "win_drive_relative_with_chain");
  expectParsedPath("/nonexistent_lf_dir#1/dir@2/rna.cif:B@1#2-5", "/nonexistent_lf_dir#1/dir@2/rna.cif", "posix_dir_all_suffixes");
  expectParsedPath("nonexistent_lf_rna.cif:A", "nonexistent_lf_rna.cif", "rel_chain");

  // 4b. Live file-read checks with real directories containing '#' and '@'.
  const fs::path base = fs::temp_directory_path() / ("nucleo_win_specs_" + std::to_string(testPid()));
  std::error_code ec;
  fs::remove_all(base, ec);
  const fs::path nested = base / "dir#1" / "dir@2";
  fs::create_directories(nested);
  struct Cleanup { fs::path p; ~Cleanup() { std::error_code e; fs::remove_all(p, e); } } guard{base};

  const fs::path cifPath = nested / "rna.cif";
  const std::string dummy = "data_dummy\n";
  {
    std::ofstream out(cifPath, std::ios::binary);
    out << dummy;
    check(out.good(), "write_dummy_cif");
  }

  const std::string nativePath = cifPath.string();
  {
    const auto specs = lf::rnaTemplateSpecs(nativePath);
    check(specs.size() == 1 && specs[0].text == dummy && specs[0].options.o.empty(), "native_path_no_options");
  }
  {
    const auto specs = lf::rnaTemplateSpecs(nativePath + ":A@1#2-5+7-9");
    check(specs.size() == 1 && specs[0].text == dummy, "native_path_all_options_text");
    const lf::Json* ch = specs[0].options.get("chain");
    const lf::Json* qc = specs[0].options.get("queryChain");
    const lf::Json* rg = specs[0].options.get("ranges");
    check(ch && ch->isString() && ch->s == "A", "native_path_chain");
    check(qc && qc->isNumber() && qc->n == 1.0, "native_path_queryChain");
    check(rg && rg->isArray() && rg->a.size() == 2 &&
          rg->a[0].a[0].n == 2.0 && rg->a[0].a[1].n == 5.0 &&
          rg->a[1].a[0].n == 7.0 && rg->a[1].a[1].n == 9.0, "native_path_ranges");
  }
  {
    const auto specs = lf::rnaTemplateSpecs(nativePath + "@0#1-3");
    check(specs.size() == 1 && specs[0].text == dummy, "native_path_no_chain_text");
    check(specs[0].options.get("chain") == nullptr, "native_path_no_chain_opt");
    const lf::Json* qc = specs[0].options.get("queryChain");
    check(qc && qc->isNumber() && qc->n == 0.0, "native_path_no_chain_qc");
  }
  // Forward-slash form also works identically.
  {
    const std::string fwdPath = cifPath.generic_string();
    const auto specs = lf::rnaTemplateSpecs(fwdPath + ":B");
    check(specs.size() == 1 && specs[0].text == dummy, "fwd_path_text");
    const lf::Json* ch = specs[0].options.get("chain");
    check(ch && ch->isString() && ch->s == "B", "fwd_path_chain");
  }
}

// Case 5 (Bug #6): helico_contacts.h Windows portability (mfoldBinary fallback and clean Windows refusal).
void testHelicoContactsWindows() {
  check(lf::mfoldBinary("/custom/cf-mfold") == "/custom/cf-mfold", "mfold_binary_given");
  check(!lf::mfoldBinary("").empty(), "mfold_binary_default_nonempty");
#ifdef _WIN32
  check(lf::mfoldBinary("") == "cf-mfold", "mfold_binary_win_default");
  lf::Batch b;
  b.tokens = 10;
  b.chains = {"ACDEFGHIKL"};
  b.chainKinds = {"protein"};
  b.residueOfToken = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::string said;
  const std::string badEns = expectThrow([&] {
    (void)lf::predictedContacts(b, "", "", "99999999999999999999", 1, said);
  }, "win_mfold_ensemble_validated_first");
  check(badEns.find("--mfold-ensemble=") != std::string::npos, "win_mfold_ensemble_msg");
  const std::string winMsg = expectThrow([&] {
    (void)lf::predictedContacts(b, "", "", "8", 1, said);
  }, "win_mfold_unsupported");
  check(winMsg.find("not supported on Windows") != std::string::npos, "win_mfold_unsupported_msg");
#endif
}

}  // namespace

int main(int argc, char** argv) {
  const int only = argc > 1 ? std::atoi(argv[1]) : 0;
  auto run = [&](int id) { return only == 0 || only == id; };

  const std::string gly = loadFixture("GLY.cif");
  const std::string gol = loadFixture("GOL.cif");

  if (run(1)) testOfoldA3mAlignedSymbols(gly);
  if (run(2)) testOfoldParseEntryNonFinite(gol);
  if (run(3)) testOfoldJsonNumericStrictness();
  if (run(4)) testNucleoWindowsTemplateSpecs();
  if (run(5)) testHelicoContactsWindows();

  std::cout << "ofold_nucleo_helico_templates_safety_test: ok\n";
  return 0;
}
