// CPU-only. This test calls lf::standalone::main, so link standalone.cpp beside it:
//   c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/standalone_cif_test.cpp featurise/standalone.cpp \
//       -ldl -o /tmp/standalone_cif_test && /tmp/standalone_cif_test
#include <chrono>
#include "chem.h"
#include "folding_output.h"
#include "standalone_api.h"
#include "standalone.h"
#include <cstdlib>
#include <fcntl.h>
#include <iostream>

static int unusedFold(int, char**) { return 0; }
// Stop after preparation: no neural weights or GPU are needed for this boundary check.
static int preparedFold(int argc, char** argv) {
  while (!lf::standalone::FEATURISED) usleep(1000);
  const lf::Args args(std::vector<std::string>(argv + 2, argv + argc));
  return args.option("confidence") == "prepared-summary" &&
         std::filesystem::is_directory(std::filesystem::path(argv[1]) / "confidence") ? 17 : 1;
}

// Check the last flag as delivered to the resident fold, then acknowledge the job.
static int batchFold(int argc, char** argv) {
  using namespace lf::input;
  const fs::path dir = lf::Args(std::vector<std::string>(argv + 2, argv + argc)).option("serve");
  bool ok = false;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(dir / "zzzzzz.job")) return ok ? 0 : 1;
    if (fs::exists(dir / "000000.job")) {
      const auto flags = read(dir / "000000.job");
      ok = flags.find("\n--samples=1\n") != std::string::npos &&
           flags.find("\n--max-parallel-samples=3\n") != std::string::npos;
      fs::remove(dir / "000000.job");
      write(dir / "000000.done", "0\n");
    }
    usleep(1000);
  }
  return 1;
}

int main() {
  lf::standalone::AF3_SAMPLE_CAP = true;
  using namespace lf::input;
  try {
    // 1. Path and canonical family mapping (including .zst / .xz and double-extension stems).
    if (!isCifPath("a.cif") || !isCifPath("A.MMCIF.GZ") || !isCifPath("b.cif.zst") ||
        !isCifPath("c.mmcif.xz") || isCifPath("job.json"))
      throw std::runtime_error("isCifPath failed");
    if (pathStem("dir/target.cif.gz") != "target" || pathStem("target.cif.zst") != "target")
      throw std::runtime_error("pathStem failed on compressed CIF");
    if (canonicalFamily("af3", "af3") != "alphafold3" ||
        canonicalFamily("af2", "model_2_ptm") != "af2_ptm" ||
        canonicalFamily("af2", "model_1_multimer_v3") != "af2_multimer" ||
        canonicalFamily("ef2", "ef2-fast-600m") != "esmfold2_lm600m" ||
        canonicalFamily("ef2", "ef2.1") != "esmfold2_1" ||
        canonicalFamily("bioemu2", "bioemu2") != "bioemu2")
      throw std::runtime_error("canonicalFamily mapping failed");

    // 2. prepareToDir supports multi-seed on AF3, creates --prepared parent dirs, and refuses bad seeds.
    const fs::path tmp = fs::temp_directory_path() / ("lf_standalone_cif_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // A symlink can drop the .gz extension. Try the alias before the index is cached.
    const auto compressed = tmp / "sample.gz", alias = tmp / "alias";
    if (std::system(("printf 'data_Z\n' | gzip -c > " + lf::ccdQuote(compressed.string())).c_str()))
      throw std::runtime_error("could not write gzip fixture");
    fs::create_symlink(compressed.filename(), alias);
    if (lf::ccdFileText(alias.string(), "Z") != "data_Z\n" || &lf::ccdFile(alias.string()) != &lf::ccdFile(compressed.string()))
      throw std::runtime_error("compressed file alias failed");

    const fs::path inputJson = tmp / "in.json";
    write(inputJson, R"({"name":"demo","modelSeeds":[1,2],"sequences":[{"protein":{"id":"A","sequence":"AG"}}]})");
    lf::Args af3Args(std::vector<std::string>{"--family=alphafold3"});
    const fs::path nestedPrepared = tmp / "nested/dir/prepared_input.cif";
    auto info = prepareToDir(inputJson, tmp / "af3_out", af3Args, nestedPrepared.string());
    if (info.seeds != std::vector<int>({1, 2}) || !fs::exists(nestedPrepared))
      throw std::runtime_error("AF3 multi-seed prepareToDir failed");
    // Each seed case names the sentence that must refuse it: parseSeedToken has two throws and the
    // stoll catch between them, so "something threw" passes with the token guard deleted.
    auto expectPrepareFail = [&](const std::vector<std::string>& flagList, const std::string& reason,
                                 const std::string& label) {
      try { prepareToDir(inputJson, tmp / "bad_out", lf::Args(flagList)); }
      catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        throw std::runtime_error("Expected refusal naming \"" + reason + "\" for " + label +
                                 ", got: " + e.what());
      }
      throw std::runtime_error("Expected refusal: " + label);
    };
    expectPrepareFail({"--family=af2_ptm"}, "Give one seed per native fold", "AF2 multi-seed");
    expectPrepareFail({"--family=alphafold3", "--seeds=1, ,2"}, "seeds must be a whole number >= 0", "whitespace seed token");
    expectPrepareFail({"--family=alphafold3", "--seeds=1,,2"}, "seeds must be a whole number >= 0", "empty seed token");
    expectPrepareFail({"--family=alphafold3", "--seeds=-1"}, "seeds must be a whole number >= 0", "negative seed");
    expectPrepareFail({"--family=alphafold3", "--seeds=2,2"}, "Duplicate model seed", "duplicate seeds");
    expectPrepareFail({"--family=alphafold3", "--seed=1", "--seeds=2,3"}, "Pass either --seed or --seeds, not both", "seed + seeds conflict");

    // 3. finalizeAll publishes main CIF and AF3 sidecars while ignoring unrelated files,
    //    and handles BioEmu2 _sample-<k>.cif sidecars without per-sample confidences JSON.
    const fs::path pubDir = tmp / "pub";
    fs::create_directories(pubDir);
    write(pubDir / "job.json", R"({"name":"demo","modelSeeds":[1,2],"sequences":[{"protein":{"id":"X","sequence":"A"}}],"residueNumbering":{"X":[42]}})");
    const std::string rawCif =
        "data_pred\nloop_\n"
        "_atom_site.id\n_atom_site.label_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n"
        "_atom_site.label_comp_id\n_atom_site.label_atom_id\n_atom_site.type_symbol\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "1 A 1 42 ALA CA C 1.0 2.0 3.0 90.0\n";
    const std::string rawConf = R"({"token_chain_ids":["A"],"token_res_ids":[1],"pae":[[0.5]]})";
    for (const std::string stem : {"fold", "fold_seed1_sample0", "fold_seed2_sample0"}) {
      write(pubDir / (stem + ".cif"), rawCif);
      write(pubDir / (stem + "_confidences.json"), rawConf);
      write(pubDir / (stem + "_summary_confidences.json"), "{}");
    }
    write(pubDir / "fold_sample_ctrl.cif", "UNRELATED_SENTINEL\n");
    // a previous run's sample, older than the job this fold was prepared from: left as it is, never finalised again
    write(pubDir / "fold_seed9_sample0.cif", "STALE_SENTINEL\n");
    fs::last_write_time(pubDir / "fold_seed9_sample0.cif", fs::last_write_time(pubDir / "job.json") - std::chrono::hours(1));
    finalizeAll(pubDir / "job.json", pubDir / "fold.cif", "alphafold3");
    if (read(pubDir / "fold_seed9_sample0.cif") != "STALE_SENTINEL\n")
      throw std::runtime_error("finalizeAll finalised a previous run's sample fold_seed9_sample0.cif");
    if (read(pubDir / "fold_sample_ctrl.cif") != "UNRELATED_SENTINEL\n")
      throw std::runtime_error("finalizeAll touched unrelated file fold_sample_ctrl.cif");
    for (const std::string stem : {"fold", "fold_seed1_sample0", "fold_seed2_sample0"}) {
      auto conf = json(read(pubDir / (stem + "_confidences.json")));
      if (conf.get("token_chain_ids")->a.at(0).s != "X" || conf.get("token_res_ids")->a.at(0).n != 42)
        throw std::runtime_error("finalizeAll did not publish " + stem);
    }
    const auto scratch = pubDir / "confidence";
    fs::create_directories(scratch);
    write(pubDir / "raw_sample7.cif", rawCif);
    fs::create_symlink("raw_sample7.cif", pubDir / "raw_sample8.cif");
    for (const std::string stem : {"raw", "raw_sample0"}) write(scratch / (stem + ".cif"), rawCif);
    finalizeAll(pubDir / "job.json", pubDir / "raw.cif", "alphafold3", "high_quality", lf::ConfidenceMode::None);
    for (const std::string stem : {"raw", "raw_sample0"}) {
      auto sites = cif(read(pubDir / (stem + ".cif"))).at("atom_site");
      if (sites.at("label_asym_id").at(0) != "X" || sites.at("auth_seq_id").at(0) != "42")
        throw std::runtime_error("Missing chain or residue mapping for " + stem);
    }
    if (read(pubDir / "raw_sample7.cif") != rawCif) throw std::runtime_error("Rewrote unrelated sample");
    write(pubDir / "brief_sample7.cif", rawCif);
    for (const std::string stem : {"brief", "brief_sample0"}) {
      write(scratch / (stem + ".cif"), rawCif);
      write(scratch / (stem + "_confidences.json"), rawConf);
      write(scratch / (stem + "_summary_confidences.json"), "{}");
    }
    const auto ranking = pubDir / "brief_ranking_scores.csv";
    write(scratch / ranking.filename(), "new ranking");
    write(ranking, "old ranking");
    write(scratch / "brief_affinity.json", "new affinity");
    write(pubDir / "brief_affinity.json", "old affinity");
    write(pubDir / "brief.cif", "unchanged");
    fs::rename(scratch / "brief_sample0_confidences.json", scratch / "held");
    bool missing = false;
    try { finalizeAll(pubDir / "job.json", pubDir / "brief.cif", "alphafold3", "high_quality", lf::ConfidenceMode::Summary); }
    catch (const std::exception&) { missing = true; }
    if (!missing || read(pubDir / "brief.cif") != "unchanged")
      throw std::runtime_error("Published a partial summary before checking all samples");
    fs::rename(scratch / "held", scratch / "brief_sample0_confidences.json");
    const auto blocked = pubDir / "brief_sample0_summary_confidences.json";
    for (bool fifo : {false, true}) {
      if (fifo) {
        if (mkfifo(blocked.c_str(), 0600)) throw std::runtime_error("mkfifo failed");
      } else fs::create_directory(blocked);
      bool rejected = false;
      try { finalizeAll(pubDir / "job.json", pubDir / "brief.cif", "alphafold3", "high_quality", lf::ConfidenceMode::Summary); }
      catch (const std::exception& e) { rejected = std::string(e.what()).find(blocked.string()) != std::string::npos; }
      if (!rejected || read(pubDir / "brief.cif") != "unchanged" || read(ranking) != "old ranking" ||
          read(pubDir / "brief_affinity.json") != "old affinity" ||
          fs::exists(pubDir / "brief_sample0.cif"))
        throw std::runtime_error("Published a partial summary with a non-regular destination");
      fs::remove(blocked);
    }
    finalizeAll(pubDir / "job.json", pubDir / "brief.cif", "alphafold3", "high_quality", lf::ConfidenceMode::Summary);
    for (const std::string stem : {"brief", "brief_sample0"}) {
      if (fs::exists(pubDir / (stem + "_confidences.json")) ||
          fs::exists(pubDir / "confidence" / (stem + "_confidences.json")) ||
          read(pubDir / (stem + "_summary_confidences.json")) != read(pubDir / "fold_summary_confidences.json") ||
          read(pubDir / (stem + ".cif")) != read(pubDir / "fold.cif"))
        throw std::runtime_error("Summary publication differs from full for " + stem);
    }
    if (read(pubDir / "brief_affinity.json") != "new affinity") throw std::runtime_error("Missing affinity");
    if (read(ranking) != "new ranking") throw std::runtime_error("Missing summary ranking");
    if (read(pubDir / "brief_sample7.cif") != rawCif) throw std::runtime_error("Summary changed unrelated sample");
    // Private detail has been consumed. Never fall back to a stale public file.
    write(pubDir / "brief_confidences.json", rawConf);
    bool refused = false;
    try { finalizeAll(pubDir / "job.json", pubDir / "brief.cif", "alphafold3", "high_quality", lf::ConfidenceMode::Summary); }
    catch (const std::exception&) { refused = true; }
    if (!refused || read(pubDir / "brief_confidences.json") != rawConf ||
        read(pubDir / "brief_summary_confidences.json") != read(pubDir / "fold_summary_confidences.json") ||
        read(pubDir / "brief.cif") != read(pubDir / "fold.cif"))
      throw std::runtime_error("Missing private detail changed previously published files");

    const fs::path bioDir = tmp / "bio";
    fs::create_directories(bioDir);
    write(bioDir / "job.json", R"({"name":"demo","modelSeeds":[1],"sequences":[{"protein":{"id":"A","sequence":"A"}}],"residueNumbering":{"A":[42]}})");
    write(bioDir / "confidence.template.json",
          R"({"physicality":{"names":["CA"],"labels":["ALA"],"residueIdx":[1],"atomAsym":[0],"element":[6],"bonds":[],"declared":[],"atomKeys":[["A",42,"CA"]]}})");
    write(bioDir / "ens.cif", rawCif);
    write(bioDir / "ens_sample-1.cif", rawCif);
    write(bioDir / "ens_confidences.json", rawConf);
    write(bioDir / "ens_summary_confidences.json", "{}");
    finalizeAll(bioDir / "job.json", bioDir / "ens.cif", "bioemu2");
    if (read(bioDir / "ens_sample-1.cif").find("42") == std::string::npos)
      throw std::runtime_error("BioEmu2 sidecar finalizeAll failed");

    // 4. Standalone CLI refusals (CIF flags, non-CIF flags, empty stem, non-AF3 --seeds).
    const fs::path dummyCif = tmp / "input.cif";
    write(dummyCif, "data_empty\n");
    auto runCli = [](const char* port, std::vector<std::string> args, int (*fold)(int, char**) = unusedFold) {
      std::vector<char*> argv;
      for (auto& a : args) argv.push_back(a.data());
      argv.push_back(nullptr);
      return lf::standalone::main(port, (int)args.size(), argv.data(), fold);
    };
    // A refusal is a non-zero exit AND the sentence that names it. The exit code alone pins nothing here: every
    // command below also fails without its guard - on the weights terms, or on the dummy CIF carrying no
    // folding_input - so `== 0` would still hold with the guard deleted. Each needle is a fixed literal from
    // standalone.cpp, never a whole sentence: those messages are built as "--" + flagName + <fixed tail>.
    auto expectRefusal = [&](const char* port, std::vector<std::string> args, const std::string& needle,
                             const std::string& label) {
      const fs::path log = tmp / "refusal.txt";
      fflush(stderr);
      const int saved = dup(2);
      const int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (saved < 0 || fd < 0 || dup2(fd, 2) < 0) throw std::runtime_error("cannot capture stderr for " + label);
      close(fd);
      int code = 1;
      try { code = runCli(port, args); } catch (...) {}
      fflush(stderr);
      if (dup2(saved, 2) < 0) throw std::runtime_error("cannot restore stderr after " + label);
      close(saved);
      const std::string said = read(log);
      fs::remove(log);
      if (code == 0 || said.find(needle) == std::string::npos)
        throw std::runtime_error(label + ": expected a refusal naming \"" + needle + "\", got exit " +
                                 std::to_string(code) + " saying: " + said);
    };
    auto serve = [&](const std::string& mode) {
      return runCli("af3", {"cf-af3", "--serve=" + (tmp / "af3-server").string(), "--weights=" + tmp.string(),
                            "--confidence=" + mode});
    };
    write(tmp / "empty_ccd.cif", "data_empty\n");
    if (serve("none") == 0) throw std::runtime_error("Accepted --confidence without backend support");
    lf::standalone::CONFIDENCE_OUTPUT = true;
    if (serve("prepared-none") == 0 || serve("prepared-summary") == 0)
      throw std::runtime_error("Accepted an internal confidence mode from the command line");
    {
      fs::create_directories(tmp / "af3-server");
      write(tmp / "sentinel", "keep");
      fs::create_symlink(tmp / "sentinel", tmp / "af3-server/flags");
      if (serve("summary") == 0 || fs::exists(tmp / "af3-server/pid") || read(tmp / "sentinel") != "keep")
        throw std::runtime_error("Published the server PID despite a failed metadata write");
      fs::remove(tmp / "af3-server/flags");
    }
    if (serve("none") != 0 || read(tmp / "af3-server/flags") != "--confidence=none\n")
      throw std::runtime_error("Missing server confidence default");
    // standalone.cpp: "a CIF --job requires a single --out"
    expectRefusal("ef2", {"cf-ef2", "--job=" + dummyCif.string(), "--confidence=none", "--out=a.cif", "--out=b.cif"},
                  "requires a single --out", "Conflicting CIF destinations");
    // standalone.cpp: "a CIF --job writes a named .cif structure (--out=<name>.cif)" - the suffix half of
    // structure.h cifPath()
    expectRefusal("af3", {"cf-af3", "--job=" + dummyCif.string(), "--out=" + (tmp / "out.pdb").string()},
                  "writes a named .cif structure", "Non-.cif --out with CIF --job");
    // the same sentence, reached by cifPath()'s size() > 4 half: a suffix with no stem before it
    expectRefusal("af3", {"cf-af3", "--job=" + dummyCif.string(), "--out=.cif"},
                  "writes a named .cif structure", "Bare --out=.cif with CIF --job");
    // standalone.cpp: "--" + n + " cannot be combined with a CIF --job (put controls inside folding_input)"
    expectRefusal("af3", {"cf-af3", "--job=" + dummyCif.string(), "--sequence=ACDE", "--out=" + (tmp / "out.cif").string()},
                  "cannot be combined with a CIF --job", "--sequence with CIF --job");
    // standalone.cpp: "--" + n + " requires a CIF --job or JSON --job with --prepared"
    expectRefusal("af3", {"cf-af3", "--job=" + inputJson.string(), "--max-template-date=2025-01-01",
                          "--out=" + (tmp / "out.cif").string()},
                  "requires a CIF --job or JSON --job with --prepared", "--max-template-date with JSON --job");
    if (runCli("af3", {"cf-af3", "--confidence=summary", "--job=" + inputJson.string(), "--prepared=" + (tmp / "p.cif").string(),
                      "--out=" + (tmp / "out.cif").string(), "--weights=" + tmp.string(),
                      "--ccd=" + (tmp / "empty_ccd.cif").string()}, preparedFold) != 17 || !fs::exists(tmp / "p.cif"))
      throw std::runtime_error("--prepared JSON did not reach native preparation");
    if (runCli("af2", {"cf-af2", "--model=model_1_ptm", "--weights=" + tmp.string(),
                      "--serve=" + (tmp / "server").string(), "--recycles=7", "--seed=11"}) != 0 ||
        read(tmp / "server/featurise").find("--recycles=7\n--seed=11\n") == std::string::npos)
      throw std::runtime_error("AF2 resident feature defaults were lost");
    // standalone.cpp: "--seeds is only supported for af3-family models"
    expectRefusal("ef2", {"cf-ef2", "--job=" + dummyCif.string(), "--seeds=1,2", "--out=" + (tmp / "out.cif").string()},
                  "--seeds is only supported", "--seeds on ef2");

    write(tmp / "jobs.txt", "fold.cif --sequence=AG --samples=1 --max-parallel-samples=3\r\n");
    if (runCli("af3", {"cf-af3", "--batch=" + (tmp / "jobs.txt").string(), "--weights=" + tmp.string(),
                       "--ccd=" + (tmp / "empty_ccd.cif").string()}, batchFold) != 0)
      throw std::runtime_error("CRLF batch did not forward --samples=1 intact");

    fs::remove_all(tmp);
    std::cout << "Standalone CIF prepareToDir, multi-seed, finalizeAll and refusals passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
