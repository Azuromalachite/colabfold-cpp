// CPU-only. This test calls lf::standalone::main, so link standalone.cpp beside it:
//   c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/standalone_and_featurise_safety_test.cpp featurise/standalone.cpp \
//       -ldl -o /tmp/standalone_and_featurise_safety_test && /tmp/standalone_and_featurise_safety_test
// Offline regression tests for standalone CLI flag validation and featurise bounds safety:
//   1. --model=ofold CIF / --prepared refusal in single-run, --batch, and --server modes.
//   2. --max-msa= and --max-extra= validation (reject empty/whitespace/negative/overflow; allow >=1 / >=0).
//   3. --batch line --use-dropout validation aligned with main() (!AF2_DROPOUT, --use-dropout=<val>, multimer).
//   4. Boltz-2 span->oneToken modified-residue named bond atom validation (including dropped >= DENSE atoms).
//   5. runProfTiles bounds guards for flat profile (col < pW) and vector profile (col < pRowLen).
//
// CPU-only. Compile and link with featurise/standalone.cpp and -pthread:
//   c++ -std=c++20 -O1 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_ASSERTIONS -pthread featurise/standalone_and_featurise_safety_test.cpp featurise/standalone.cpp -o /tmp/standalone_and_featurise_safety_test
#include "featurise.h"
#include "standalone_api.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static void writeFile(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + p.string());
  out << text;
  if (!out.good()) throw std::runtime_error("failed writing " + p.string());
}

static std::string readText(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

static std::atomic<bool> gFoldCalled{false};

static int spySingleFold(int, char**) {
  gFoldCalled = true;
  return 0;
}

static int spyBatchFold(int argc, char** argv) {
  gFoldCalled = true;
  std::string serveDir;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.compare(0, 8, "--serve=") == 0) serveDir = a.substr(8);
  }
  if (serveDir.empty()) return 0;
  const fs::path dir(serveDir);
  for (int i = 0; i < 5000; ++i) {
    if (fs::exists(dir / "zzzzzz.job")) return 0;
    for (int k = 0; k < 4; ++k) {
      char buf[16];
      std::snprintf(buf, sizeof buf, "%06d", k);
      fs::path job = dir / (std::string(buf) + ".job");
      if (fs::exists(job)) {
        fs::remove(job);
        fs::path ack = dir / (std::string(buf) + ".ack");
        fs::path done = dir / (std::string(buf) + ".done");
        writeFile(ack, "0\n");
        fs::rename(ack, done);
      }
    }
    usleep(1000);
  }
  return 1;
}

struct CliResult {
  int rc = 0;
  bool foldCalled = false;
  std::string err;
};

static CliResult runCliCaptured(const char* port, std::vector<std::string> args,
                                int (*fold)(int, char**) = spySingleFold,
                                const fs::path& errFile = "stderr.log") {
  gFoldCalled = false;
  std::fflush(stderr);
  int savedErr = dup(2);
  FILE* cap = std::fopen(errFile.string().c_str(), "wb");
  if (cap) dup2(fileno(cap), 2);
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  int rc = lf::standalone::main(port, (int)args.size(), argv.data(), fold);
  std::fflush(stderr);
  if (savedErr >= 0) {
    dup2(savedErr, 2);
    close(savedErr);
  }
  if (cap) std::fclose(cap);
  return {rc, gFoldCalled.load(), readText(errFile)};
}

static lf::CompAtom mkAtom(const char* name, int element, double x, double y, double z) {
  lf::CompAtom a;
  a.name = name;
  a.element = element;
  a.charge = 0;
  a.x = x;
  a.y = y;
  a.z = z;
  return a;
}

int main() {
  int failures = 0;
  auto check = [&](bool ok, const std::string& label, const std::string& detail = "") {
    if (!ok) {
      std::cerr << "[FAIL] " << label << (detail.empty() ? "" : (" :: " + detail)) << "\n";
      ++failures;
    } else {
      std::cout << "[PASS] " << label << "\n";
    }
  };

  const fs::path tmp = fs::temp_directory_path() / ("lf_standalone_feat_safety_" + std::to_string((long)getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  const fs::path origCwd = fs::current_path();
  fs::current_path(tmp);

  writeFile("empty_ccd.cif", "data_empty\n");
  writeFile("dummy.cif", "data_empty\n");
  writeFile("in.json", R"({"name":"demo","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"AG"}}]})");
  writeFile("model.idx", "m meta/multimer 0\n");

  // =========================================================================
  // 1. --model=ofold CIF and --prepared refusal in single, --batch, --server
  // =========================================================================
  {
    auto rSingleCif = runCliCaptured("af3", {"cf-af3", "--model=ofold", "--weights=.", "--job=dummy.cif", "--out=single.cif"});
    check(rSingleCif.rc == 1 && !rSingleCif.foldCalled &&
          rSingleCif.err.find("ofold reads an AlphaFold 3 JSON job") != std::string::npos,
          "1a. single-run ofold refuses CIF --job", rSingleCif.err);

    auto rSinglePrep = runCliCaptured("af3", {"cf-af3", "--model=ofold", "--weights=.", "--job=in.json",
                                              "--prepared=p_single.cif", "--out=single.cif"});
    check(rSinglePrep.rc == 1 && !rSinglePrep.foldCalled && !fs::exists("p_single.cif") &&
          rSinglePrep.err.find("ofold reads an AlphaFold 3 JSON job") != std::string::npos,
          "1b. single-run ofold refuses JSON --job with --prepared", rSinglePrep.err);

    writeFile("ofold_batch_cif.txt", "b_out.cif --job=dummy.cif\n");
    auto rBatchCif = runCliCaptured("af3", {"cf-af3", "--model=ofold", "--weights=.", "--ccd=empty_ccd.cif",
                                            "--batch=ofold_batch_cif.txt"}, spyBatchFold);
    check(rBatchCif.rc == 1 && !rBatchCif.foldCalled &&
          rBatchCif.err.find("ofold reads an AlphaFold 3 JSON job") != std::string::npos,
          "1c. --batch ofold refuses CIF --job line upfront", rBatchCif.err);

    writeFile("ofold_batch_prep.txt", "b_out.cif --job=in.json --prepared=p_batch.cif\n");
    auto rBatchPrep = runCliCaptured("af3", {"cf-af3", "--model=ofold", "--weights=.", "--ccd=empty_ccd.cif",
                                             "--batch=ofold_batch_prep.txt"}, spyBatchFold);
    check(rBatchPrep.rc == 1 && !rBatchPrep.foldCalled && !fs::exists("p_batch.cif") &&
          rBatchPrep.err.find("ofold reads an AlphaFold 3 JSON job") != std::string::npos,
          "1d. --batch ofold refuses --prepared line upfront", rBatchPrep.err);

    // Fake resident ofold server directory (current pid so kill(pid, 0) == 0).
    fs::create_directories("ofold_srv");
    writeFile("ofold_srv/port", "af3\n");
    writeFile("ofold_srv/model", "ofold\n");
    writeFile("ofold_srv/pid", std::to_string((long)getpid()) + "\n");
    writeFile("ofold_srv/featurise", "--no-weights\n--family=ofold\n");

    auto runServerCase = [&](std::vector<std::string> flags) {
      std::atomic<bool> stop{false};
      std::atomic<bool> jobSeen{false};
      std::thread responder([&] {
        while (!stop) {
          for (auto& entry : fs::directory_iterator("ofold_srv")) {
            if (entry.path().extension() == ".job") {
              jobSeen = true;
              fs::remove(entry.path());
              fs::path done = entry.path();
              done.replace_extension(".done");
              writeFile(done.string() + ".ack", "0\n");
              fs::rename(done.string() + ".ack", done);
              return;
            }
          }
          usleep(1000);
        }
      });
      auto res = runCliCaptured("af3", std::move(flags));
      stop = true;
      responder.join();
      res.foldCalled = jobSeen.load();
      return res;
    };

    auto rSrvCif = runServerCase({"cf-af3", "--server=ofold_srv", "--ccd=empty_ccd.cif",
                                  "--job=dummy.cif", "--out=srv_out.cif"});
    check(rSrvCif.rc == 1 && !rSrvCif.foldCalled &&
          rSrvCif.err.find("ofold reads an AlphaFold 3 JSON job") != std::string::npos,
          "1e. --server ofold refuses CIF --job", rSrvCif.err);

    auto rSrvPrep = runServerCase({"cf-af3", "--server=ofold_srv", "--ccd=empty_ccd.cif",
                                   "--job=in.json", "--prepared=p_srv.cif", "--out=srv_out.cif"});
    check(rSrvPrep.rc == 1 && !rSrvPrep.foldCalled && !fs::exists("p_srv.cif") &&
          rSrvPrep.err.find("ofold reads an AlphaFold 3 JSON job") != std::string::npos,
          "1f. --server ofold refuses JSON --job with --prepared", rSrvPrep.err);
  }

  // =========================================================================
  // 2. --max-msa= and --max-extra= validation in checkInputFlags
  // =========================================================================
  {
    const std::vector<std::string> badMsa = {"", "   ", "0", "-5", "3000000000", "2.5", "NaN", "Infinity"};
    bool allBadMsaRejected = true;
    std::string badMsaDetail;
    for (const auto& v : badMsa) {
      auto r = runCliCaptured("af3", {"cf-af3", "--weights=.", "--ccd=empty_ccd.cif",
                                      "--sequence=ACDE", "--max-msa=" + v, "--out=m.pdb"});
      if (r.rc != 1 || r.foldCalled || r.err.find("want one whole number") == std::string::npos) {
        allBadMsaRejected = false;
        badMsaDetail += "[--max-msa='" + v + "' rc=" + std::to_string(r.rc) +
                        " fold=" + std::to_string(r.foldCalled) + " err=" + r.err + "] ";
      }
    }
    check(allBadMsaRejected, "2a. --max-msa rejects empty/whitespace/<=0/overflow/non-int", badMsaDetail);

    const std::vector<std::string> badExtra = {"", "   ", "-1", "-5", "3000000000", "1.5", "NaN", "Infinity"};
    bool allBadExtraRejected = true;
    std::string badExtraDetail;
    for (const auto& v : badExtra) {
      auto r = runCliCaptured("af2", {"cf-af2", "--weights=.", "--ccd=empty_ccd.cif",
                                      "--sequence=ACDE", "--max-extra=" + v, "--out=m.pdb"});
      if (r.rc != 1 || r.foldCalled || r.err.find("want one whole number") == std::string::npos) {
        allBadExtraRejected = false;
        badExtraDetail += "[--max-extra='" + v + "' rc=" + std::to_string(r.rc) +
                          " fold=" + std::to_string(r.foldCalled) + " err=" + r.err + "] ";
      }
    }
    check(allBadExtraRejected, "2b. --max-extra rejects empty/whitespace/<0/overflow/non-int", badExtraDetail);

    // Batch-line validation too.
    writeFile("bad_max_batch.txt", "out1.pdb --sequence=ACDE --max-extra=\n");
    auto rBatchExtra = runCliCaptured("af2", {"cf-af2", "--weights=.", "--ccd=empty_ccd.cif",
                                              "--batch=bad_max_batch.txt"}, spyBatchFold);
    check(rBatchExtra.rc == 1 && !rBatchExtra.foldCalled &&
          rBatchExtra.err.find("want one whole number") != std::string::npos,
          "2c. --batch line refuses empty --max-extra= upfront", rBatchExtra.err);

    // Positive controls: --max-msa=1 (AF3 & AF2) and --max-extra=0 (AF2) must still pass checkInputFlags.
    // Note: use --serve=<dir> with non-input? No, single run with spySingleFold checks checkInputFlags cleanly
    // when we refuse downstream? Even cleaner: use --batch with valid line + spyBatchFold!
    writeFile("ok_max_batch.txt", "ok_af2.pdb --sequence=ACDE --max-msa=1 --max-extra=0\n");
    auto rOkAf2 = runCliCaptured("af2", {"cf-af2", "--weights=.", "--ccd=empty_ccd.cif",
                                         "--batch=ok_max_batch.txt"}, spyBatchFold);
    check(rOkAf2.rc == 0 && rOkAf2.foldCalled,
          "2d. valid --max-msa=1 and --max-extra=0 accepted on AF2", rOkAf2.err);
  }

  // =========================================================================
  // 3. --batch line --use-dropout validation aligned with main()
  // =========================================================================
  {
    // 3a. AF2_DROPOUT == false must reject --use-dropout on a batch line upfront.
    lf::standalone::AF2_DROPOUT = false;
    writeFile("drop_bare.txt", "d1.pdb --sequence=ACDE --use-dropout --seed=7\n");
    auto rNoSupport = runCliCaptured("af2", {"cf-af2", "--model=model_1_ptm", "--weights=.",
                                             "--ccd=empty_ccd.cif", "--batch=drop_bare.txt"}, spyBatchFold);
    check(rNoSupport.rc == 1 && !rNoSupport.foldCalled &&
          rNoSupport.err.find("use --use-dropout with a supporting AF2 monomer backend") != std::string::npos,
          "3a. --batch refuses --use-dropout when !AF2_DROPOUT", rNoSupport.err);

    // 3b. AF2_DROPOUT == true must reject --use-dropout=false / =1 / = on monomer and multimer.
    lf::standalone::AF2_DROPOUT = true;
    bool allValRejected = true;
    std::string valDetail;
    for (const char* flag : {"--use-dropout=false", "--use-dropout=1", "--use-dropout="}) {
      writeFile("drop_val.txt", std::string("d2.pdb --sequence=ACDE ") + flag + " --seed=7\n");
      for (const char* model : {"model_1_ptm", "model_1_multimer_v3"}) {
        auto r = runCliCaptured("af2", {"cf-af2", std::string("--model=") + model, "--weights=.",
                                        "--ccd=empty_ccd.cif", "--batch=drop_val.txt"}, spyBatchFold);
        if (r.rc != 1 || r.foldCalled || r.err.find("use-dropout") == std::string::npos) {
          allValRejected = false;
          valDetail += std::string("[") + model + " " + flag + " rc=" + std::to_string(r.rc) +
                       " fold=" + std::to_string(r.foldCalled) + " err=" + r.err + "] ";
        }
      }
    }
    check(allValRejected, "3b. --batch refuses --use-dropout=<value> upfront (monomer & multimer)", valDetail);

    // 3c. Multimer refuses bare --use-dropout.
    auto rMultimer = runCliCaptured("af2", {"cf-af2", "--model=model_1_multimer_v3", "--weights=.",
                                            "--ccd=empty_ccd.cif", "--batch=drop_bare.txt"}, spyBatchFold);
    check(rMultimer.rc == 1 && !rMultimer.foldCalled &&
          rMultimer.err.find("AF2 monomers") != std::string::npos,
          "3c. --batch refuses bare --use-dropout on AF2 multimer", rMultimer.err);

    // 3d. Positive control: AF2_DROPOUT == true + monomer + bare --use-dropout succeeds.
    auto rOkDrop = runCliCaptured("af2", {"cf-af2", "--model=model_1_ptm", "--weights=.",
                                          "--ccd=empty_ccd.cif", "--batch=drop_bare.txt"}, spyBatchFold);
    check(rOkDrop.rc == 0 && rOkDrop.foldCalled,
          "3d. --batch accepts bare --use-dropout on supporting AF2 monomer", rOkDrop.err);
  }

  // =========================================================================
  // 4. Boltz-2 span->oneToken named bond endpoint atom validation
  // =========================================================================
  {
    lf::Component sep;
    sep.code = "SEP";
    sep.type = "L-PEPTIDE LINKING";
    sep.atoms = {
        mkAtom("N", 7, -1.0, 0.0, 0.0),
        mkAtom("CA", 6, 0.0, 0.0, 0.0),
        mkAtom("C", 6, 1.0, 0.0, 0.0),
        mkAtom("O", 8, 1.0, 1.0, 0.0),
        mkAtom("CB", 6, 0.0, -1.0, 0.0),
        mkAtom("OG", 8, 0.0, -2.0, 0.0),
    };
    sep.bonds = {{0, 1, 1}, {1, 2, 1}, {2, 3, 2}, {1, 4, 1}, {4, 5, 1}};

    // 4a. Nonexistent named atom on covalent bond must throw.
    {
      lf::FeaturiseOptions o;
      o.modifiedAsOneToken = true;
      o.modifications = {{0, 1, sep}};
      o.bonds = {{{0, 1, true, "NO_SUCH_ATOM"}, {0, 2, true, "SG"}, 1}};
      bool threw = false;
      std::string msg;
      try { (void)lf::featuriseProtein("AC", o); }
      catch (const std::runtime_error& e) { threw = true; msg = e.what(); }
      check(threw && msg.find("SEP has no atom NO_SUCH_ATOM") != std::string::npos,
            "4a. oneToken covalent bond rejects unknown named atom", msg);
    }

    // 4b. Nonexistent named atom on coordination bond must throw.
    {
      lf::FeaturiseOptions o;
      o.modifiedAsOneToken = true;
      o.modifications = {{0, 1, sep}};
      o.coordinationBonds = {{{0, 1, true, "BOGUS"}, {0, 2, true, "SG"}, 1}};
      bool threw = false;
      std::string msg;
      try { (void)lf::featuriseProtein("AC", o); }
      catch (const std::runtime_error& e) { threw = true; msg = e.what(); }
      check(threw && msg.find("SEP has no atom BOGUS") != std::string::npos,
            "4b. oneToken coordination bond rejects unknown named atom", msg);
    }

    // 4c. Atom past DENSE (24) slots (dropped when building token) must throw; in-range atom succeeds.
    {
      lf::Component big;
      big.code = "BIG";
      big.type = "L-PEPTIDE LINKING";
      for (int i = 0; i < 26; ++i) {
        std::string nm = "A" + std::to_string(i);
        lf::CompAtom a;
        a.name = nm;
        a.element = 6;
        a.x = (double)i;
        big.atoms.push_back(a);
        if (i > 0) big.bonds.push_back({i - 1, i, 1});
      }
      lf::FeaturiseOptions o;
      o.modifiedAsOneToken = true;
      o.wideTokens = false;
      o.modifications = {{0, 1, big}};
      o.bonds = {{{0, 1, true, "A25"}, {0, 2, true, "SG"}, 1}};
      bool threw = false;
      std::string msg;
      try { (void)lf::featuriseProtein("AC", o); }
      catch (const std::runtime_error& e) { threw = true; msg = e.what(); }
      check(threw && msg.find("BIG has no atom A25") != std::string::npos,
            "4c. oneToken bond rejects atom dropped past DENSE slots", msg);

      o.bonds = {{{0, 1, true, "A0"}, {0, 2, true, "SG"}, 1}};
      bool okInRange = true;
      try { (void)lf::featuriseProtein("AC", o); }
      catch (const std::exception&) { okInRange = false; }
      check(okInRange, "4d. oneToken bond accepts retained atom within DENSE slots");
    }

    // 4e. Positive controls: valid named atom, omitted atom, empty atom all succeed.
    {
      bool okAll = true;
      std::string errMsg;
      for (const lf::BondEnd& end : std::vector<lf::BondEnd>{
               {0, 1, true, "OG"}, {0, 1, false, ""}, {0, 1, true, ""}}) {
        lf::FeaturiseOptions o;
        o.modifiedAsOneToken = true;
        o.modifications = {{0, 1, sep}};
        o.bonds = {{end, {0, 2, true, "SG"}, 1}};
        try {
          auto b = lf::featuriseProtein("AC", o);
          if (b.tokens != 2) okAll = false;
        } catch (const std::exception& e) {
          okAll = false;
          errMsg = e.what();
        }
      }
      check(okAll, "4e. oneToken bond accepts valid atom and omitted/empty atom", errMsg);
    }
  }

  // =========================================================================
  // 5. runProfTiles bounds guards (flat profile col < pW & vector col < pRowLen)
  // =========================================================================
  {
    auto approx = [](float a, float b) { return std::fabs(a - b) < 1e-5f; };

    // 5a. Flat profile with profileWidth (2) < token MSA column count (4).
    {
      lf::FeaturiseOptions o;
      o.useFlatMsa = true;
      o.flatMsa.width = 4;
      o.flatMsa.rows = 0;
      o.flatMsa.profileWidth = 2;
      o.flatMsa.profileRows = 3;
      const int8_t rawMsa[6] = {0, 1, 2, 3, 4, 5};
      const uint8_t rawDel[6] = {0, 0, 0, 0, 0, 0};
      o.flatMsa.profileMsa.assign(rawMsa, rawMsa + 6);
      o.flatMsa.profileDel8.assign(rawDel, rawDel + 6);

      auto b = lf::featuriseProtein("ACDE", o);
      bool ok = b.tokens == 4 &&
                approx(b.profile[0 * lf::RESTYPES + 0], 1.f / 3.f) &&
                approx(b.profile[0 * lf::RESTYPES + 2], 1.f / 3.f) &&
                approx(b.profile[0 * lf::RESTYPES + 4], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 1], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 3], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 5], 1.f / 3.f);
      for (int t : {2, 3}) {
        for (int j = 0; j < lf::RESTYPES; ++j) {
          const float want = (j == lf::MSA_GAP) ? 1.f : 0.f;
          if (!approx(b.profile[(size_t)t * lf::RESTYPES + j], want)) ok = false;
        }
        if (!approx(b.deletionMean[t], 0.f)) ok = false;
      }
      std::ostringstream detail;
      detail << "t2[GAP]=" << b.profile[2 * lf::RESTYPES + lf::MSA_GAP]
             << " t2[2]=" << b.profile[2 * lf::RESTYPES + 2]
             << " t2[4]=" << b.profile[2 * lf::RESTYPES + 4];
      check(ok, "5a. flat profile col >= pW yields MSA_GAP without OOB read", detail.str());
    }

    // 5b. Vector profile with short/jagged rows (col >= pRowLen) and an empty row.
    {
      lf::FeaturiseOptions o;
      o.useFlatMsa = false;
      o.profileMsa = {{0, 1}, {2, 3}, {4}, {}};
      o.profileDeletionMatrix = {{0.f, 0.f}, {0.f, 0.f}, {0.f}, {}};

      auto b = lf::featuriseProtein("ACDE", o);
      // Note: depthOfChain scans backwards for non-gap -> row 2 has code 4 at col 0, so deepest = 3 (rows 0, 1, 2).
      bool ok = b.tokens == 4 &&
                approx(b.profile[0 * lf::RESTYPES + 0], 1.f / 3.f) &&
                approx(b.profile[0 * lf::RESTYPES + 2], 1.f / 3.f) &&
                approx(b.profile[0 * lf::RESTYPES + 4], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 1], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 3], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + lf::MSA_GAP], 1.f / 3.f);
      for (int t : {2, 3}) {
        for (int j = 0; j < lf::RESTYPES; ++j) {
          const float want = (j == lf::MSA_GAP) ? 1.f : 0.f;
          if (!approx(b.profile[(size_t)t * lf::RESTYPES + j], want)) ok = false;
        }
        if (!approx(b.deletionMean[t], 0.f)) ok = false;
      }
      std::ostringstream detail;
      detail << "t1[GAP]=" << b.profile[1 * lf::RESTYPES + lf::MSA_GAP]
             << " t2[GAP]=" << b.profile[2 * lf::RESTYPES + lf::MSA_GAP]
             << " t3[GAP]=" << b.profile[3 * lf::RESTYPES + lf::MSA_GAP];
      check(ok, "5b. vector profile col >= pRowLen yields MSA_GAP without OOB read", detail.str());
    }

    // 5c. Vector profile with an empty middle row inside depth.
    {
      lf::FeaturiseOptions o;
      o.useFlatMsa = false;
      o.profileMsa = {{0, 1}, {}, {2, 3}};
      o.profileDeletionMatrix = {{0.f, 0.f}, {}, {0.f, 0.f}};

      auto b = lf::featuriseProtein("AC", o);
      bool ok = b.tokens == 2 &&
                approx(b.profile[0 * lf::RESTYPES + 0], 1.f / 3.f) &&
                approx(b.profile[0 * lf::RESTYPES + 2], 1.f / 3.f) &&
                approx(b.profile[0 * lf::RESTYPES + lf::MSA_GAP], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 1], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + 3], 1.f / 3.f) &&
                approx(b.profile[1 * lf::RESTYPES + lf::MSA_GAP], 1.f / 3.f);
      check(ok, "5c. vector profile handles empty middle row cleanly");
    }
  }

  fs::current_path(origCwd);
  fs::remove_all(tmp, ec);

  if (failures != 0) {
    std::cerr << "FAILED: " << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "All standalone & featurise safety checks passed!\n";
  return 0;
}
