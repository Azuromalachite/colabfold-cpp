#include <chrono>
#include "chem.h"
#include "folding_output.h"
#include "standalone_api.h"
#include "standalone.h"
#include <cstdlib>
#include <iostream>

static int unusedFold(int, char**) { return 0; }
// Stop after preparation: no neural weights or GPU are needed for this boundary check.
static int preparedFold(int, char**) {
  while (!lf::standalone::FEATURISED) usleep(1000);
  return 17;
}

// Check the last flag as delivered to the resident fold, then acknowledge the job.
static int batchFold(int argc, char** argv) {
  using namespace lf::input;
  const fs::path dir = lf::Args(std::vector<std::string>(argv + 2, argv + argc)).option("serve");
  bool ok = false;
  for (int i = 0; i < 10000; ++i) {
    if (fs::exists(dir / "zzzzzz.job")) return ok ? 0 : 1;
    if (fs::exists(dir / "000000.job")) {
      ok = read(dir / "000000.job").find("\n--samples=1\n") != std::string::npos;
      fs::remove(dir / "000000.job");
      write(dir / "000000.done", "0\n");
    }
    usleep(1000);
  }
  return 1;
}

int main() {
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
    auto expectPrepareFail = [&](const std::vector<std::string>& flagList, const std::string& label) {
      bool threw = false;
      try { prepareToDir(inputJson, tmp / "bad_out", lf::Args(flagList)); }
      catch (const std::runtime_error&) { threw = true; }
      if (!threw) throw std::runtime_error("Expected refusal: " + label);
    };
    expectPrepareFail({"--family=af2_ptm"}, "AF2 multi-seed");
    expectPrepareFail({"--family=alphafold3", "--seeds=1, ,2"}, "whitespace seed token");
    expectPrepareFail({"--family=alphafold3", "--seeds=1,,2"}, "empty seed token");
    expectPrepareFail({"--family=alphafold3", "--seeds=-1"}, "negative seed");
    expectPrepareFail({"--family=alphafold3", "--seeds=2,2"}, "duplicate seeds");
    expectPrepareFail({"--family=alphafold3", "--seed=1", "--seeds=2,3"}, "seed + seeds conflict");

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
    if (runCli("af3", {"cf-af3", "--job=" + dummyCif.string(), "--out=" + (tmp / "out.pdb").string()}) == 0)
      throw std::runtime_error("Non-.cif --out with CIF --job was not refused");
    if (runCli("af3", {"cf-af3", "--job=" + dummyCif.string(), "--out=.cif"}) == 0)
      throw std::runtime_error("Bare --out=.cif with CIF --job was not refused");
    if (runCli("af3", {"cf-af3", "--job=" + dummyCif.string(), "--sequence=ACDE", "--out=" + (tmp / "out.cif").string()}) == 0)
      throw std::runtime_error("--sequence with CIF --job was not refused");
    if (runCli("af3", {"cf-af3", "--job=" + inputJson.string(), "--max-template-date=2025-01-01", "--out=" + (tmp / "out.cif").string()}) == 0)
      throw std::runtime_error("--max-template-date with JSON --job was not refused");
    write(tmp / "empty_ccd.cif", "data_empty\n");
    if (runCli("af3", {"cf-af3", "--job=" + inputJson.string(), "--prepared=" + (tmp / "p.cif").string(),
                      "--out=" + (tmp / "out.cif").string(), "--weights=" + tmp.string(),
                      "--ccd=" + (tmp / "empty_ccd.cif").string()}, preparedFold) != 17 || !fs::exists(tmp / "p.cif"))
      throw std::runtime_error("--prepared JSON did not reach native preparation");
    if (runCli("af2", {"cf-af2", "--model=model_1_ptm", "--weights=" + tmp.string(),
                      "--serve=" + (tmp / "server").string(), "--recycles=7", "--seed=11"}) != 0 ||
        read(tmp / "server/featurise").find("--recycles=7\n--seed=11\n") == std::string::npos)
      throw std::runtime_error("AF2 resident feature defaults were lost");
    if (runCli("ef2", {"cf-ef2", "--job=" + dummyCif.string(), "--seeds=1,2", "--out=" + (tmp / "out.cif").string()}) == 0)
      throw std::runtime_error("--seeds on ef2 was not refused");

    write(tmp / "jobs.txt", "fold.cif --sequence=AG --samples=1\r\n");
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
